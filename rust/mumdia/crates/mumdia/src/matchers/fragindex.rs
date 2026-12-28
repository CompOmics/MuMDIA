//! `fragindex`: log-space-binned CSR inverted fragment index with an epoch-stamped
//! dense accumulator (docs/06_predict_frag_index_matchers.md). Clean-room reimplementation
//! from the spec; no code or constants copied from Sage/MSFragger.
//!
//! Posting m/z is stored f32 (adequate for MuMDIA's 20-50 ppm regime: f32 ULP is
//! ~0.12 ppm, 200-400x below the tolerance window) and widened to f64 for the
//! canonical [`within_ppm`] verify. The equivalence gate (tests) compares against the
//! `naive` band-join under the SAME f32-stored / f64-verify predicate, so the storage
//! precision is not a source of gate disagreement.
//!
//! Single global index over all candidates. The precursor-window narrowing that a
//! per-block index would give for free is recovered here by binary-searching the
//! candidate-id sub-range WITHIN each probed bin: build scatters candidates in id
//! order, so `post_cand` is ascending within every bin.

use crate::index::Library;
use crate::matchers::binning::LogBins;
use crate::stages::rt_im_train::RtWindows;
use mumdia_core::constants::within_ppm;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU8, Ordering};

/// Postings per chunk below which a build does not bother splitting: each chunk carries a
/// histogram of every bin, so a chunk must be worth more than its histogram.
const MIN_CHUNK_POSTINGS: usize = 1 << 16;

/// Bin count threshold for switching `FragIndex::build_chunked` to the parallel blocked
/// prefix sum.
const PREFIX_BLOCK: usize = 4096;

/// Entries staged per coarse super-bin during `FragIndex::build_chunked`'s 2-level scatter.
const SUPER_BUF_CAP: usize = 128;

/// Maximum retained capacity (elements) of `SeedScratch::hits` after outlier scans.
const HITS_RETAIN_CAP: usize = 1 << 16;

/// Candidate-local fragment ordinals, stored as `u8` when every candidate has at most
/// 256 fragments (ordinals `0..=255`), `u16` otherwise, or `None` when omitted.
#[derive(Debug, PartialEq, Eq)]
enum FragOrdinals {
    None,
    U8(Vec<u8>),
    U16(Vec<u16>),
}

impl FragOrdinals {
    #[inline]
    fn has_ordinals(&self) -> bool {
        !matches!(self, FragOrdinals::None)
    }

    #[cfg(test)]
    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            FragOrdinals::None => true,
            FragOrdinals::U8(v) => v.is_empty(),
            FragOrdinals::U16(v) => v.is_empty(),
        }
    }

    #[inline]
    fn bytes_cap(&self) -> usize {
        match self {
            FragOrdinals::None => 0,
            FragOrdinals::U8(v) => crate::memlog::bytes_of_cap(v),
            FragOrdinals::U16(v) => crate::memlog::bytes_of_cap(v),
        }
    }

    #[inline]
    fn bytes_len(&self) -> usize {
        match self {
            FragOrdinals::None => 0,
            FragOrdinals::U8(v) => v.len(),
            FragOrdinals::U16(v) => v.len() * 2,
        }
    }
}

/// Candidate ids in a `LocalIndex`, stored relative to `cand_lo` as `u16` when
/// `cand_hi - cand_lo <= 65_536`, else absolute `u32`.
#[derive(Debug, PartialEq, Eq)]
enum LocalCands {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl LocalCands {
    #[inline]
    fn bytes_len(&self) -> usize {
        match self {
            LocalCands::U16(v) => v.len() * 2,
            LocalCands::U32(v) => v.len() * 4,
        }
    }
}

enum OrdAtomics {
    None,
    U8(Vec<AtomicU8>),
    U16(Vec<AtomicU16>),
}

impl OrdAtomics {
    fn into_ordinals(self) -> FragOrdinals {
        match self {
            OrdAtomics::None => FragOrdinals::None,
            OrdAtomics::U8(v) => {
                FragOrdinals::U8(v.into_iter().map(AtomicU8::into_inner).collect())
            }
            OrdAtomics::U16(v) => {
                FragOrdinals::U16(v.into_iter().map(AtomicU16::into_inner).collect())
            }
        }
    }
}

/// Exact closed `f32` interval `[lo, hi]` matching `within_ppm(x as f64, peak_mz, tol_ppm)`
/// with zero ULP error across all IEEE-754 `f32` values (including subnormals, `±0.0`,
/// `f32::MAX`, `±inf`, and `NaN`).
#[inline]
fn exact_f32_ppm_bounds_pre(
    peak_mz: f64,
    tol_ppm: f64,
    delta: f64,
    inv_one_plus_delta: f64,
) -> Option<(f32, f32)> {
    if !peak_mz.is_finite() || tol_ppm.is_nan() || tol_ppm < 0.0 {
        return None;
    }
    let min_pos = f32::from_bits(1);
    if !tol_ppm.is_finite() {
        return if peak_mz > 0.0 {
            Some((min_pos, f32::MAX))
        } else {
            None
        };
    }
    if peak_mz == 0.0 {
        return Some((0.0f32, 0.0f32));
    }
    if peak_mz < 0.0 {
        let x = peak_mz as f32;
        return if x.is_finite() && within_ppm(x as f64, peak_mz, tol_ppm) {
            Some((x, x))
        } else {
            None
        };
    }
    let lo_f64 = peak_mz * inv_one_plus_delta;
    let hi_f64 = peak_mz + delta * peak_mz;
    let mut lo = (lo_f64 as f32).clamp(min_pos, f32::MAX);
    let mut hi = (hi_f64 as f32).clamp(min_pos, f32::MAX);

    if within_ppm(lo as f64, peak_mz, tol_ppm) {
        while lo > min_pos {
            let prev = lo.next_down();
            if within_ppm(prev as f64, peak_mz, tol_ppm) {
                lo = prev;
            } else {
                break;
            }
        }
    } else {
        loop {
            if lo >= hi {
                return None;
            }
            lo = lo.next_up();
            if within_ppm(lo as f64, peak_mz, tol_ppm) {
                break;
            }
        }
    }

    if hi < lo {
        hi = lo;
    }
    if within_ppm(hi as f64, peak_mz, tol_ppm) {
        while hi < f32::MAX {
            let next = hi.next_up();
            if within_ppm(next as f64, peak_mz, tol_ppm) {
                hi = next;
            } else {
                break;
            }
        }
    } else {
        loop {
            hi = hi.next_down();
            if hi <= lo || within_ppm(hi as f64, peak_mz, tol_ppm) {
                break;
            }
        }
    }
    Some((lo, hi))
}

#[cfg(test)]
#[inline]
fn exact_f32_ppm_bounds(peak_mz: f64, tol_ppm: f64) -> Option<(f32, f32)> {
    let delta = tol_ppm * 1e-6;
    let inv_one_plus_delta = 1.0 / (1.0 + delta);
    exact_f32_ppm_bounds_pre(peak_mz, tol_ppm, delta, inv_one_plus_delta)
}

/// Branch-free 8-lane chunked `f32` interval scan invoking `on_match(idx, mz)` in
/// strictly ascending index order.
#[inline(always)]
fn scan_mz_range(mzs: &[f32], mz_lo: f32, mz_hi: f32, mut on_match: impl FnMut(usize, f32)) {
    let mut base = 0usize;
    let len = mzs.len();
    while base + 8 <= len {
        let chunk: [f32; 8] = [
            mzs[base],
            mzs[base + 1],
            mzs[base + 2],
            mzs[base + 3],
            mzs[base + 4],
            mzs[base + 5],
            mzs[base + 6],
            mzs[base + 7],
        ];
        let mut mask = 0u8;
        for (k, &m) in chunk.iter().enumerate() {
            if m >= mz_lo && m <= mz_hi {
                mask |= 1u8 << k;
            }
        }
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            on_match(base + k, chunk[k]);
        }
        base += 8;
    }
    for (off, &m) in mzs[base..len].iter().enumerate() {
        if m >= mz_lo && m <= mz_hi {
            on_match(base + off, m);
        }
    }
}

/// In-place CSR offset construction helper: computes exclusive prefix sums directly
/// into `start[..span]` so scatter uses `start[b]` as its write cursor without a
/// duplicate cursor allocation.
#[inline]
fn prefix_sum_in_place(start: &mut [u32], span: usize) {
    let mut acc = 0u32;
    for s in &mut start[..span] {
        let c = *s;
        *s = acc;
        acc += c;
    }
}

#[inline]
fn finish_csr_offsets(start: &mut [u32], span: usize) {
    start.copy_within(0..span, 1);
    start[0] = 0;
}

/// `n` zeroed atomics, allocated and touched in parallel (the pages are first written here,
/// so a serial fill would be a serial page-fault pass over the whole posting array).
fn atomic_u32_zeroed(n: usize) -> Vec<AtomicU32> {
    (0..n).into_par_iter().map(|_| AtomicU32::new(0)).collect()
}

/// The CSR inverted fragment index. Structure-of-arrays so the verify hot loop
/// decides on `post_mz` alone and `post_cand`/`post_int`/`post_frag` are wanted only
/// where a posting verifies (their loads sit under the predicate's branch, so the
/// compiler is free to sink them there). Built once per tolerance (seed at
/// `fragment_tol_ppm`, extract at the learned masscal tolerance).
pub struct FragIndex {
    bins: LogBins,
    /// CSR row offsets, length `n_bins + 1`; split only when the postings exceed u32
    /// (`crate::offsets::Offsets`).
    bin_start: crate::offsets::Offsets,
    /// Owning candidate id per posting (== dense candidate index, precondition).
    post_cand: Vec<u32>,
    /// Predicted m/z per posting, f32.
    post_mz: Vec<f32>,
    /// Predicted intensity per posting. Empty on an m/z-only index
    /// ([`FragIndex::build_mz_only`]).
    post_int: Vec<f32>,
    /// Candidate-local fragment ordinal per posting. `None` on an m/z-only index unless it
    /// was built with them ([`FragIndex::build_mz_only_with_ordinals`]); `U8` when every
    /// candidate has at most 256 fragments, else `U16`.
    post_frag: FragOrdinals,
    /// Precursor m/z indexed by candidate id (ascending); for `candidate_range`. The
    /// library's own array, shared rather than copied.
    prec_mz: std::sync::Arc<[f64]>,
    n_cand: usize,
    tol_ppm: f64,
    delta: f64,
    inv_one_plus_delta: f64,
}

impl FragIndex {
    /// Build the CSR index from a loaded library at a fixed tolerance
    /// (docs/06_predict_frag_index_matchers.md, two-pass counting sort).
    ///
    /// Deterministic and parallel, with arrays bit-identical to the serial counting sort
    /// (`FragIndex::build_serial`, kept under `cfg(test)` as the reference):
    ///
    /// - the m/z range is a parallel min/max over the finite fragment m/z, which is exact;
    /// - the fragments are cut into chunks at candidate boundaries (the library is CSR in
    ///   candidate order, so a chunk is a contiguous run of candidates), and pass 1 counts
    ///   one bin histogram per chunk, concurrently;
    /// - chunk `j`'s slots in bin `b` start at `bin_start[b]` plus the counts of chunks
    ///   `0..j` in that bin (the cursor holds the second term, so it stays `u32` when
    ///   `bin_start` is split). Every chunk therefore owns disjoint slots, and within a bin
    ///   the chunks follow each other in candidate order, so `post_cand` is ascending
    ///   within every bin exactly as the serial candidate-order scatter leaves it;
    /// - pass 2 scatters every chunk concurrently. Safe Rust: the posting arrays are
    ///   atomics during the scatter, written with relaxed stores (plain moves on x86 and
    ///   ARM; every slot is written exactly once, by one chunk), and are turned into plain
    ///   arrays in place afterwards. Binning calls the same [`LogBins::bin`] as the serial
    ///   build, so m/z on a bin edge, below the range, above it (the top bin) and NaN
    ///   (bin 0) land where they always did.
    pub fn build(lib: &Library, tol_ppm: f64) -> FragIndex {
        assert!(
            !lib.fragment_payload_released(),
            "FragIndex::build needs the library's fragment payload (predicted intensities); \
             an m/z-only library indexes with FragIndex::build_mz_only"
        );
        Self::build_chunked(lib, tol_ppm, None, true, true)
    }

    /// The seed's index: postings of candidate and m/z only, no predicted intensity and no
    /// fragment ordinal (6 bytes per posting less). The seed never reads either -- its
    /// accumulator counts matches and sums OBSERVED intensity
    /// ([`SeedScratch::accumulate`], through [`FragIndex::probe_peak_cand`]) -- and this is
    /// what an m/z-only library ([`Library::load_mz_only_for_stage`]) can be indexed with. The
    /// geometry, `bin_start`, `post_cand` and `post_mz` are the full index's bit for bit.
    ///
    /// The entry points that hand out a posting's intensity or ordinal
    /// ([`FragIndex::probe_peak`], [`FragIndex::window_narrow`]) refuse an index built this
    /// way rather than returning zeros.
    ///
    /// [`Library::load_mz_only_for_stage`]: crate::index::Library::load_mz_only_for_stage
    pub fn build_mz_only(lib: &Library, tol_ppm: f64) -> FragIndex {
        Self::build_chunked(lib, tol_ppm, None, false, false)
    }

    /// The seed's index under `search_seed.count_fragments_once`: the m/z-only index plus
    /// each posting's candidate-local fragment ordinal, which
    /// [`SeedScratch::accumulate_count_once`] keys on (through
    /// [`FragIndex::probe_peak_cand_frag`]). Still no predicted intensity, so an m/z-only
    /// library indexes with it, at 2 bytes per posting more than [`FragIndex::build_mz_only`].
    /// The geometry, `bin_start`, `post_cand`, `post_mz` and `post_frag` are the full
    /// index's bit for bit, and the entry points that hand out a posting's intensity refuse
    /// it as they refuse an m/z-only index.
    pub fn build_mz_only_with_ordinals(lib: &Library, tol_ppm: f64) -> FragIndex {
        Self::build_chunked(lib, tol_ppm, None, false, true)
    }

    /// Whether the postings carry their intensity and ordinal (a [`FragIndex::build`]
    /// index) or not ([`FragIndex::build_mz_only`]).
    pub fn has_payload(&self) -> bool {
        self.post_int.len() == self.post_mz.len()
    }

    /// Whether the postings carry their candidate-local fragment ordinal: a
    /// [`FragIndex::build`] or a [`FragIndex::build_mz_only_with_ordinals`] index.
    pub fn has_ordinals(&self) -> bool {
        self.post_frag.has_ordinals()
    }

    /// [`FragIndex::build`] with an explicit chunk count (tests drive many chunks over a
    /// small library through this); `None` picks it. `payload` false builds the m/z-only
    /// index. `ordinals` fills the fragment ordinals on an m/z-only build
    /// ([`FragIndex::build_mz_only_with_ordinals`]); a payload build carries them whatever
    /// it says, so the ordinal array is allocated only when one of the two asks for it.
    fn build_chunked(
        lib: &Library,
        tol_ppm: f64,
        n_chunks: Option<usize>,
        payload: bool,
        ordinals: bool,
    ) -> FragIndex {
        let t0 = std::time::Instant::now();
        let n_cand = lib.n_candidates();
        let total = lib.frag_mz.len();
        assert_eq!(
            lib.frag_offsets.last(),
            total,
            "the library's fragment offsets must tile its fragment arrays"
        );
        let bins = Self::geometry(lib, tol_ppm);
        let n_bins = bins.n_bins;

        let n_chunks = n_chunks
            .unwrap_or_else(|| {
                rayon::current_num_threads()
                    .min(total / MIN_CHUNK_POSTINGS)
                    .min(total / (2 * n_bins).max(1))
            })
            .clamp(1, n_cand.max(1));
        let mut bounds: Vec<usize> = (0..=n_chunks)
            .map(|j| {
                let target = (total as u128 * j as u128 / n_chunks as u128) as usize;
                lib.frag_offsets.partition_point(target).min(n_cand)
            })
            .collect();
        bounds[0] = 0;
        bounds[n_chunks] = n_cand;
        bounds.dedup();
        let chunks: Vec<(usize, usize)> = bounds.windows(2).map(|w| (w[0], w[1])).collect();

        // Pre-scan max fragments per candidate only when ordinals are stored so we can
        // select `u8` (<= 256 fragments/cand) vs `u16` up front.
        let with_ordinals = payload || ordinals;
        let use_u8_ord = if with_ordinals {
            let max_frags = (0..n_cand)
                .into_par_iter()
                .map(|c| lib.frag_range(c as u32).len())
                .max()
                .unwrap_or(0);
            max_frags <= (u8::MAX as usize + 1)
        } else {
            false
        };

        // Pass 1: per-chunk bin occupancy binned by the stored f32 m/z.
        let mut cursors: Vec<Vec<u32>> = chunks
            .par_iter()
            .map(|&(c0, c1)| {
                let mut h = vec![0u32; n_bins];
                let (a, z) = (lib.frag_offsets.get(c0), lib.frag_offsets.get(c1));
                for &mz in &lib.frag_mz[a..z] {
                    h[bins.bin(mz as f64)] += 1;
                }
                h
            })
            .collect();

        // Fused parallel blocked prefix sum: computes CSR `bin_start` offsets and
        // converts each chunk's histogram into relative cursors in a single sweep.
        let bin_start = if n_bins <= PREFIX_BLOCK || cursors.len() == 1 {
            let mut starts: Vec<u64> = vec![0; n_bins + 1];
            for b in 0..n_bins {
                let mut run = 0u64;
                for h in cursors.iter_mut() {
                    let n = h[b] as u64;
                    h[b] = run as u32;
                    run += n;
                }
                assert!(run <= u32::MAX as u64, "a fragment bin holds 2^32 postings");
                starts[b + 1] = starts[b] + run;
            }
            crate::offsets::Offsets::from_values(starts)
        } else {
            let num_blocks = n_bins.div_ceil(PREFIX_BLOCK);
            let n_chunks_eff = cursors.len();
            let mut starts: Vec<u64> = vec![0; n_bins + 1];
            let block_sums: Vec<u64> = {
                let per_chunk: Vec<Vec<&mut [u32]>> = cursors
                    .iter_mut()
                    .map(|h| h.chunks_mut(PREFIX_BLOCK).collect())
                    .collect();
                let mut block_iters: Vec<_> = per_chunk.into_iter().map(Vec::into_iter).collect();
                let mut blocks: Vec<Vec<&mut [u32]>> = (0..num_blocks)
                    .map(|_| {
                        let mut v = Vec::with_capacity(n_chunks_eff);
                        for it in &mut block_iters {
                            if let Some(s) = it.next() {
                                v.push(s);
                            }
                        }
                        v
                    })
                    .collect();
                blocks
                    .par_iter_mut()
                    .zip(starts[1..].par_chunks_mut(PREFIX_BLOCK))
                    .map(|(slices, start_chunk)| {
                        let mut block_sum = 0u64;
                        for (i, s_out) in start_chunk.iter_mut().enumerate() {
                            let mut run = 0u64;
                            for slice in slices.iter_mut() {
                                let n = slice[i] as u64;
                                slice[i] = run as u32;
                                run += n;
                            }
                            assert!(run <= u32::MAX as u64, "a fragment bin holds 2^32 postings");
                            block_sum += run;
                            *s_out = block_sum;
                        }
                        block_sum
                    })
                    .collect()
            };
            let mut block_bases = Vec::with_capacity(num_blocks);
            let mut running = 0u64;
            for &bs in &block_sums {
                block_bases.push(running);
                running += bs;
            }
            starts[1..]
                .par_chunks_mut(PREFIX_BLOCK)
                .zip(block_bases.par_iter())
                .enumerate()
                .for_each(|(blk, (start_chunk, &base))| {
                    if blk == 0 {
                        return;
                    }
                    for s in start_chunk.iter_mut() {
                        *s += base;
                    }
                });
            crate::offsets::Offsets::from_values(starts)
        };

        // Pass 2: scatter every chunk in candidate order into its disjoint slots.
        let post_cand: Vec<AtomicU32> = atomic_u32_zeroed(total);
        let post_mz: Vec<AtomicU32> = atomic_u32_zeroed(total);
        let n_payload = if payload { total } else { 0 };
        let post_int: Vec<AtomicU32> = atomic_u32_zeroed(n_payload);
        let post_frag = if !with_ordinals {
            OrdAtomics::None
        } else if use_u8_ord {
            OrdAtomics::U8(
                (0..total)
                    .into_par_iter()
                    .map(|_| AtomicU8::new(0))
                    .collect(),
            )
        } else {
            OrdAtomics::U16(
                (0..total)
                    .into_par_iter()
                    .map(|_| AtomicU16::new(0))
                    .collect(),
            )
        };

        let use_super = n_bins >= 2048 && total >= MIN_CHUNK_POSTINGS;
        if use_super {
            let super_shift = (usize::BITS - (n_bins - 1).leading_zeros()).saturating_sub(7);
            let n_super = ((n_bins - 1) >> super_shift) + 1;
            match (payload, &post_frag) {
                (false, OrdAtomics::None) => {
                    cursors
                        .par_iter_mut()
                        .zip(chunks.par_iter())
                        .for_each(|(cur, &(c0, c1))| {
                            let mut bufs: Vec<Vec<(u32, u32, u32)>> = (0..n_super)
                                .map(|_| Vec::with_capacity(SUPER_BUF_CAP))
                                .collect();
                            for c in c0..c1 {
                                for gi in lib.frag_range(c as u32) {
                                    let mz = lib.frag_mz[gi];
                                    let b = bins.bin(mz as f64);
                                    let sb = b >> super_shift;
                                    let buf = &mut bufs[sb];
                                    buf.push((b as u32, c as u32, mz.to_bits()));
                                    if buf.len() == SUPER_BUF_CAP {
                                        for &(eb, ec, emz) in buf.iter() {
                                            let bi = eb as usize;
                                            let slot = bin_start.get(bi) + cur[bi] as usize;
                                            cur[bi] += 1;
                                            post_cand[slot].store(ec, Ordering::Relaxed);
                                            post_mz[slot].store(emz, Ordering::Relaxed);
                                        }
                                        buf.clear();
                                    }
                                }
                            }
                            for buf in &bufs {
                                for &(eb, ec, emz) in buf.iter() {
                                    let bi = eb as usize;
                                    let slot = bin_start.get(bi) + cur[bi] as usize;
                                    cur[bi] += 1;
                                    post_cand[slot].store(ec, Ordering::Relaxed);
                                    post_mz[slot].store(emz, Ordering::Relaxed);
                                }
                            }
                        });
                }
                (false, OrdAtomics::U8(pfrag)) => {
                    cursors
                        .par_iter_mut()
                        .zip(chunks.par_iter())
                        .for_each(|(cur, &(c0, c1))| {
                            let mut bufs: Vec<Vec<(u32, u32, u32, u16)>> = (0..n_super)
                                .map(|_| Vec::with_capacity(SUPER_BUF_CAP))
                                .collect();
                            for c in c0..c1 {
                                for (k, gi) in lib.frag_range(c as u32).enumerate() {
                                    let mz = lib.frag_mz[gi];
                                    let b = bins.bin(mz as f64);
                                    let sb = b >> super_shift;
                                    let buf = &mut bufs[sb];
                                    buf.push((b as u32, c as u32, mz.to_bits(), k as u16));
                                    if buf.len() == SUPER_BUF_CAP {
                                        for &(eb, ec, emz, ek) in buf.iter() {
                                            let bi = eb as usize;
                                            let slot = bin_start.get(bi) + cur[bi] as usize;
                                            cur[bi] += 1;
                                            post_cand[slot].store(ec, Ordering::Relaxed);
                                            post_mz[slot].store(emz, Ordering::Relaxed);
                                            pfrag[slot].store(ek as u8, Ordering::Relaxed);
                                        }
                                        buf.clear();
                                    }
                                }
                            }
                            for buf in &bufs {
                                for &(eb, ec, emz, ek) in buf.iter() {
                                    let bi = eb as usize;
                                    let slot = bin_start.get(bi) + cur[bi] as usize;
                                    cur[bi] += 1;
                                    post_cand[slot].store(ec, Ordering::Relaxed);
                                    post_mz[slot].store(emz, Ordering::Relaxed);
                                    pfrag[slot].store(ek as u8, Ordering::Relaxed);
                                }
                            }
                        });
                }
                (false, OrdAtomics::U16(pfrag)) => {
                    cursors
                        .par_iter_mut()
                        .zip(chunks.par_iter())
                        .for_each(|(cur, &(c0, c1))| {
                            let mut bufs: Vec<Vec<(u32, u32, u32, u16)>> = (0..n_super)
                                .map(|_| Vec::with_capacity(SUPER_BUF_CAP))
                                .collect();
                            for c in c0..c1 {
                                for (k, gi) in lib.frag_range(c as u32).enumerate() {
                                    let mz = lib.frag_mz[gi];
                                    let b = bins.bin(mz as f64);
                                    let sb = b >> super_shift;
                                    let buf = &mut bufs[sb];
                                    buf.push((b as u32, c as u32, mz.to_bits(), k as u16));
                                    if buf.len() == SUPER_BUF_CAP {
                                        for &(eb, ec, emz, ek) in buf.iter() {
                                            let bi = eb as usize;
                                            let slot = bin_start.get(bi) + cur[bi] as usize;
                                            cur[bi] += 1;
                                            post_cand[slot].store(ec, Ordering::Relaxed);
                                            post_mz[slot].store(emz, Ordering::Relaxed);
                                            pfrag[slot].store(ek, Ordering::Relaxed);
                                        }
                                        buf.clear();
                                    }
                                }
                            }
                            for buf in &bufs {
                                for &(eb, ec, emz, ek) in buf.iter() {
                                    let bi = eb as usize;
                                    let slot = bin_start.get(bi) + cur[bi] as usize;
                                    cur[bi] += 1;
                                    post_cand[slot].store(ec, Ordering::Relaxed);
                                    post_mz[slot].store(emz, Ordering::Relaxed);
                                    pfrag[slot].store(ek, Ordering::Relaxed);
                                }
                            }
                        });
                }
                (true, OrdAtomics::U8(pfrag)) => {
                    type SuperBuf = Vec<(u32, u32, u32, u32, u16)>;
                    cursors
                        .par_iter_mut()
                        .zip(chunks.par_iter())
                        .for_each(|(cur, &(c0, c1))| {
                            let mut bufs: Vec<SuperBuf> = (0..n_super)
                                .map(|_| Vec::with_capacity(SUPER_BUF_CAP))
                                .collect();
                            for c in c0..c1 {
                                for (k, gi) in lib.frag_range(c as u32).enumerate() {
                                    let mz = lib.frag_mz[gi];
                                    let b = bins.bin(mz as f64);
                                    let sb = b >> super_shift;
                                    let buf = &mut bufs[sb];
                                    buf.push((
                                        b as u32,
                                        c as u32,
                                        mz.to_bits(),
                                        lib.frag_int[gi].to_bits(),
                                        k as u16,
                                    ));
                                    if buf.len() == SUPER_BUF_CAP {
                                        for &(eb, ec, emz, eint, ek) in buf.iter() {
                                            let bi = eb as usize;
                                            let slot = bin_start.get(bi) + cur[bi] as usize;
                                            cur[bi] += 1;
                                            post_cand[slot].store(ec, Ordering::Relaxed);
                                            post_mz[slot].store(emz, Ordering::Relaxed);
                                            post_int[slot].store(eint, Ordering::Relaxed);
                                            pfrag[slot].store(ek as u8, Ordering::Relaxed);
                                        }
                                        buf.clear();
                                    }
                                }
                            }
                            for buf in &bufs {
                                for &(eb, ec, emz, eint, ek) in buf.iter() {
                                    let bi = eb as usize;
                                    let slot = bin_start.get(bi) + cur[bi] as usize;
                                    cur[bi] += 1;
                                    post_cand[slot].store(ec, Ordering::Relaxed);
                                    post_mz[slot].store(emz, Ordering::Relaxed);
                                    post_int[slot].store(eint, Ordering::Relaxed);
                                    pfrag[slot].store(ek as u8, Ordering::Relaxed);
                                }
                            }
                        });
                }
                (true, OrdAtomics::U16(pfrag)) => {
                    type SuperBuf = Vec<(u32, u32, u32, u32, u16)>;
                    cursors
                        .par_iter_mut()
                        .zip(chunks.par_iter())
                        .for_each(|(cur, &(c0, c1))| {
                            let mut bufs: Vec<SuperBuf> = (0..n_super)
                                .map(|_| Vec::with_capacity(SUPER_BUF_CAP))
                                .collect();
                            for c in c0..c1 {
                                for (k, gi) in lib.frag_range(c as u32).enumerate() {
                                    let mz = lib.frag_mz[gi];
                                    let b = bins.bin(mz as f64);
                                    let sb = b >> super_shift;
                                    let buf = &mut bufs[sb];
                                    buf.push((
                                        b as u32,
                                        c as u32,
                                        mz.to_bits(),
                                        lib.frag_int[gi].to_bits(),
                                        k as u16,
                                    ));
                                    if buf.len() == SUPER_BUF_CAP {
                                        for &(eb, ec, emz, eint, ek) in buf.iter() {
                                            let bi = eb as usize;
                                            let slot = bin_start.get(bi) + cur[bi] as usize;
                                            cur[bi] += 1;
                                            post_cand[slot].store(ec, Ordering::Relaxed);
                                            post_mz[slot].store(emz, Ordering::Relaxed);
                                            post_int[slot].store(eint, Ordering::Relaxed);
                                            pfrag[slot].store(ek, Ordering::Relaxed);
                                        }
                                        buf.clear();
                                    }
                                }
                            }
                            for buf in &bufs {
                                for &(eb, ec, emz, eint, ek) in buf.iter() {
                                    let bi = eb as usize;
                                    let slot = bin_start.get(bi) + cur[bi] as usize;
                                    cur[bi] += 1;
                                    post_cand[slot].store(ec, Ordering::Relaxed);
                                    post_mz[slot].store(emz, Ordering::Relaxed);
                                    post_int[slot].store(eint, Ordering::Relaxed);
                                    pfrag[slot].store(ek, Ordering::Relaxed);
                                }
                            }
                        });
                }
                (true, OrdAtomics::None) => unreachable!("payload build always stores ordinals"),
            }
        } else {
            match (payload, &post_frag) {
                (false, OrdAtomics::None) => {
                    cursors
                        .par_iter_mut()
                        .zip(chunks.par_iter())
                        .for_each(|(cur, &(c0, c1))| {
                            for c in c0..c1 {
                                for gi in lib.frag_range(c as u32) {
                                    let mz = lib.frag_mz[gi];
                                    let b = bins.bin(mz as f64);
                                    let slot = bin_start.get(b) + cur[b] as usize;
                                    cur[b] += 1;
                                    post_cand[slot].store(c as u32, Ordering::Relaxed);
                                    post_mz[slot].store(mz.to_bits(), Ordering::Relaxed);
                                }
                            }
                        });
                }
                (false, OrdAtomics::U8(pfrag)) => {
                    cursors
                        .par_iter_mut()
                        .zip(chunks.par_iter())
                        .for_each(|(cur, &(c0, c1))| {
                            for c in c0..c1 {
                                for (k, gi) in lib.frag_range(c as u32).enumerate() {
                                    let mz = lib.frag_mz[gi];
                                    let b = bins.bin(mz as f64);
                                    let slot = bin_start.get(b) + cur[b] as usize;
                                    cur[b] += 1;
                                    post_cand[slot].store(c as u32, Ordering::Relaxed);
                                    post_mz[slot].store(mz.to_bits(), Ordering::Relaxed);
                                    pfrag[slot].store(k as u8, Ordering::Relaxed);
                                }
                            }
                        });
                }
                (false, OrdAtomics::U16(pfrag)) => {
                    cursors
                        .par_iter_mut()
                        .zip(chunks.par_iter())
                        .for_each(|(cur, &(c0, c1))| {
                            for c in c0..c1 {
                                for (k, gi) in lib.frag_range(c as u32).enumerate() {
                                    let mz = lib.frag_mz[gi];
                                    let b = bins.bin(mz as f64);
                                    let slot = bin_start.get(b) + cur[b] as usize;
                                    cur[b] += 1;
                                    post_cand[slot].store(c as u32, Ordering::Relaxed);
                                    post_mz[slot].store(mz.to_bits(), Ordering::Relaxed);
                                    pfrag[slot].store(k as u16, Ordering::Relaxed);
                                }
                            }
                        });
                }
                (true, OrdAtomics::U8(pfrag)) => {
                    cursors
                        .par_iter_mut()
                        .zip(chunks.par_iter())
                        .for_each(|(cur, &(c0, c1))| {
                            for c in c0..c1 {
                                for (k, gi) in lib.frag_range(c as u32).enumerate() {
                                    let mz = lib.frag_mz[gi];
                                    let b = bins.bin(mz as f64);
                                    let slot = bin_start.get(b) + cur[b] as usize;
                                    cur[b] += 1;
                                    post_cand[slot].store(c as u32, Ordering::Relaxed);
                                    post_mz[slot].store(mz.to_bits(), Ordering::Relaxed);
                                    post_int[slot]
                                        .store(lib.frag_int[gi].to_bits(), Ordering::Relaxed);
                                    pfrag[slot].store(k as u8, Ordering::Relaxed);
                                }
                            }
                        });
                }
                (true, OrdAtomics::U16(pfrag)) => {
                    cursors
                        .par_iter_mut()
                        .zip(chunks.par_iter())
                        .for_each(|(cur, &(c0, c1))| {
                            for c in c0..c1 {
                                for (k, gi) in lib.frag_range(c as u32).enumerate() {
                                    let mz = lib.frag_mz[gi];
                                    let b = bins.bin(mz as f64);
                                    let slot = bin_start.get(b) + cur[b] as usize;
                                    cur[b] += 1;
                                    post_cand[slot].store(c as u32, Ordering::Relaxed);
                                    post_mz[slot].store(mz.to_bits(), Ordering::Relaxed);
                                    post_int[slot]
                                        .store(lib.frag_int[gi].to_bits(), Ordering::Relaxed);
                                    pfrag[slot].store(k as u16, Ordering::Relaxed);
                                }
                            }
                        });
                }
                (true, OrdAtomics::None) => unreachable!("payload build always stores ordinals"),
            }
        }
        drop(cursors);

        let post_cand: Vec<u32> = post_cand.into_iter().map(AtomicU32::into_inner).collect();
        let post_mz: Vec<f32> = post_mz
            .into_iter()
            .map(|a| f32::from_bits(a.into_inner()))
            .collect();
        let post_int: Vec<f32> = post_int
            .into_iter()
            .map(|a| f32::from_bits(a.into_inner()))
            .collect();
        let post_frag = post_frag.into_ordinals();
        let delta = tol_ppm * 1e-6;
        let inv_one_plus_delta = 1.0 / (1.0 + delta);

        tracing::info!(
            postings = total,
            bins = n_bins,
            chunks = chunks.len(),
            payload,
            tol_ppm,
            elapsed_ms = t0.elapsed().as_millis() as u64,
            "fragindex: built"
        );
        FragIndex {
            bins,
            bin_start,
            post_cand,
            post_mz,
            post_int,
            post_frag,
            prec_mz: lib.prec_mz.clone(),
            n_cand,
            tol_ppm,
            delta,
            inv_one_plus_delta,
        }
    }

    /// The bin geometry for `lib` at `tol_ppm`: log-space bins over the finite fragment
    /// m/z range. It is what [`FragIndex::build`] bins with, and what a [`LocalIndex`]
    /// must be built with to probe the same bins in the same order.
    pub fn geometry(lib: &Library, tol_ppm: f64) -> LogBins {
        // m/z range from the library fragments (guard > 0), spec geometry in f64.
        //
        // Skip non-finite values rather than letting one of them decide the range. A single
        // +inf fragment m/z used to make `mz_max` infinite, which tripped the fallback
        // below and collapsed the range for the WHOLE library to [1.0, 2.0]: `LogBins`
        // then clamps every real fragment into one bin and the +/-1 probe degenerates into
        // a linear scan of the entire posting list per peak. No panic and no wrong answer,
        // just an unbounded hang. Library load rejects non-finite m/z now, so this is the
        // second line of defence; dropping the offending value is the right shape either
        // way, because the range is a property of the real fragments.
        //
        // A parallel min/max. The minimum and maximum of a set do not depend on the order
        // they are taken in; the one tie that could (0.0 against -0.0) is clamped to 1.0
        // by the `max(1.0)` below either way.
        let (mut mz_min, mut mz_max) = lib
            .frag_mz
            .par_iter()
            .fold(
                || (f64::INFINITY, f64::NEG_INFINITY),
                |(lo, hi), &mz| {
                    let mz = mz as f64;
                    if !mz.is_finite() {
                        return (lo, hi);
                    }
                    (if mz < lo { mz } else { lo }, if mz > hi { mz } else { hi })
                },
            )
            .reduce(
                || (f64::INFINITY, f64::NEG_INFINITY),
                |a, b| {
                    (
                        if b.0 < a.0 { b.0 } else { a.0 },
                        if b.1 > a.1 { b.1 } else { a.1 },
                    )
                },
            );
        // Reached only when the library has no finite fragment m/z at all (in practice: no
        // fragments). A placeholder range keeps `LogBins::new` well-defined; `page_search`
        // early-returns on the resulting empty index.
        if !mz_min.is_finite() || !mz_max.is_finite() {
            mz_min = 1.0;
            mz_max = 2.0;
        }
        LogBins::new(tol_ppm, mz_min.max(1.0), mz_max.max(mz_min.max(1.0) + 1e-6))
    }

    /// The serial two-pass counting sort the parallel [`FragIndex::build`] replaced, kept
    /// verbatim as the reference its arrays are compared against bit for bit.
    #[cfg(test)]
    fn build_serial(lib: &Library, tol_ppm: f64) -> FragIndex {
        let n_cand = lib.n_candidates();
        let total = lib.frag_mz.len();
        let mut mz_min = f64::INFINITY;
        let mut mz_max = f64::NEG_INFINITY;
        for &mz in &lib.frag_mz {
            let mz = mz as f64;
            if !mz.is_finite() {
                continue;
            }
            if mz < mz_min {
                mz_min = mz;
            }
            if mz > mz_max {
                mz_max = mz;
            }
        }
        if !mz_min.is_finite() || !mz_max.is_finite() {
            mz_min = 1.0;
            mz_max = 2.0;
        }
        let bins = LogBins::new(tol_ppm, mz_min.max(1.0), mz_max.max(mz_min.max(1.0) + 1e-6));
        let mut counts = vec![0u32; bins.n_bins + 1];
        for &mz in &lib.frag_mz {
            counts[bins.bin(mz as f64) + 1] += 1;
        }
        let bin_start = crate::offsets::Offsets::from_counts(counts);
        let mut post_cand = vec![0u32; total];
        let mut post_mz = vec![0f32; total];
        let mut post_int = vec![0f32; total];
        let max_frags = (0..n_cand)
            .map(|c| lib.frag_range(c as u32).len())
            .max()
            .unwrap_or(0);
        let use_u8_ord = max_frags <= (u8::MAX as usize + 1);
        let mut post_frag_u8 = if use_u8_ord {
            vec![0u8; total]
        } else {
            Vec::new()
        };
        let mut post_frag_u16 = if use_u8_ord {
            Vec::new()
        } else {
            vec![0u16; total]
        };
        let mut cursor = bin_start.cursors();
        for c in 0..n_cand {
            for (k, gi) in lib.frag_range(c as u32).enumerate() {
                let mz = lib.frag_mz[gi];
                let b = bins.bin(mz as f64);
                let slot = cursor.next(b);
                post_cand[slot] = c as u32;
                post_mz[slot] = mz;
                post_int[slot] = lib.frag_int[gi];
                if use_u8_ord {
                    post_frag_u8[slot] = k as u8;
                } else {
                    post_frag_u16[slot] = k as u16;
                }
            }
        }
        let post_frag = if use_u8_ord {
            FragOrdinals::U8(post_frag_u8)
        } else {
            FragOrdinals::U16(post_frag_u16)
        };
        let delta = tol_ppm * 1e-6;
        let inv_one_plus_delta = 1.0 / (1.0 + delta);
        FragIndex {
            bins,
            bin_start,
            post_cand,
            post_mz,
            post_int,
            post_frag,
            prec_mz: lib.prec_mz.clone(),
            n_cand,
            tol_ppm,
            delta,
            inv_one_plus_delta,
        }
    }

    pub fn n_cand(&self) -> usize {
        self.n_cand
    }

    /// The bin geometry this index was built with ([`FragIndex::geometry`]).
    pub fn bins(&self) -> &LogBins {
        &self.bins
    }

    /// Owned heap bytes (allocated capacity) held by this index.
    /// Excludes `prec_mz`, which is a shared `Arc<[f64]>` owned with the library.
    pub fn resident_bytes(&self) -> usize {
        use crate::memlog::bytes_of_cap;
        self.bin_start
            .bytes()
            .saturating_add(bytes_of_cap(&self.post_cand))
            .saturating_add(bytes_of_cap(&self.post_mz))
            .saturating_add(bytes_of_cap(&self.post_int))
            .saturating_add(self.post_frag.bytes_cap())
    }

    /// Candidate-id half-open range `[lo, hi)` whose precursor m/z lies in the
    /// isolation window `[win_lo, win_hi]` (prec_mz ascending). Matches the
    /// bucketed `Library::candidate_range` semantics.
    #[inline]
    pub fn candidate_range(&self, win_lo: f64, win_hi: f64) -> (u32, u32) {
        let lo = self.prec_mz.partition_point(|&p| p < win_lo) as u32;
        let hi = self.prec_mz.partition_point(|&p| p <= win_hi) as u32;
        (lo, hi)
    }

    /// Probe one experimental peak: for every predicted posting within tolerance
    /// whose candidate lies in `[cand_lo, cand_hi)`, call `f(cid, post_mz_f64,
    /// post_int, post_frag)`. This is the primitive both the seed accumulator and
    /// the extract per-peak claimant loop use (a drop-in for `Library::page_search`).
    ///
    /// Probes bins `bin(peak)-1 ..= bin(peak)+1` (clamped) and verifies each posting
    /// with the exact f64 predicate. Within each bin, `post_cand` is ascending, so
    /// the precursor-window sub-range is found by binary search rather than scanned.
    #[inline]
    pub fn probe_peak<F: FnMut(u32, f64, f32, u16)>(
        &self,
        peak_mz: f64,
        cand_lo: u32,
        cand_hi: u32,
        mut f: F,
    ) {
        assert!(
            self.has_payload(),
            "probe_peak hands out posting intensities, which an m/z-only index does not hold"
        );
        if cand_hi <= cand_lo {
            return;
        }
        let Some((mz_lo, mz_hi)) =
            exact_f32_ppm_bounds_pre(peak_mz, self.tol_ppm, self.delta, self.inv_one_plus_delta)
        else {
            return;
        };
        let b = self.bins.bin(peak_mz);
        let lo_bin = b.saturating_sub(1);
        let hi_bin = (b + 1).min(self.bins.n_bins - 1);
        for nb in lo_bin..=hi_bin {
            let (a, z) = self.narrow_bin(nb, cand_lo, cand_hi);
            self.emit_range(a, z, mz_lo, mz_hi, &mut f);
        }
    }

    /// [`FragIndex::probe_peak`] for a caller that needs only the matching CANDIDATE of each
    /// posting: the same bins, the same narrowing, the same exact f64 predicate and the
    /// same posting order, calling `f(cid)` where `probe_peak` calls
    /// `f(cid, pmz, pint, pfrag)`. Works on an m/z-only index ([`FragIndex::build_mz_only`])
    /// as well as a full one, because it never touches the payload arrays.
    #[inline]
    pub fn probe_peak_cand<F: FnMut(u32)>(
        &self,
        peak_mz: f64,
        cand_lo: u32,
        cand_hi: u32,
        mut f: F,
    ) {
        if cand_hi <= cand_lo {
            return;
        }
        let Some((mz_lo, mz_hi)) =
            exact_f32_ppm_bounds_pre(peak_mz, self.tol_ppm, self.delta, self.inv_one_plus_delta)
        else {
            return;
        };
        let b = self.bins.bin(peak_mz);
        let lo_bin = b.saturating_sub(1);
        let hi_bin = (b + 1).min(self.bins.n_bins - 1);
        for nb in lo_bin..=hi_bin {
            let (a, z) = self.narrow_bin(nb, cand_lo, cand_hi);
            self.emit_range_cand(a, z, mz_lo, mz_hi, &mut f);
        }
    }

    /// [`FragIndex::probe_peak_cand`] that also hands out each posting's candidate-local
    /// fragment ordinal: the same bins, narrowing, predicate and posting order, calling
    /// `f(cid, pfrag)`. The probe of [`SeedScratch::accumulate_count_once`]. It needs the
    /// ordinals ([`FragIndex::has_ordinals`]) and not the predicted intensities, so it works
    /// on a [`FragIndex::build_mz_only_with_ordinals`] index as well as a full one, and it
    /// refuses a plain m/z-only index rather than handing out zeros.
    #[inline]
    pub fn probe_peak_cand_frag<F: FnMut(u32, u16)>(
        &self,
        peak_mz: f64,
        cand_lo: u32,
        cand_hi: u32,
        mut f: F,
    ) {
        assert!(
            self.has_ordinals(),
            "probe_peak_cand_frag hands out fragment ordinals, which an m/z-only index does \
             not hold (build it with FragIndex::build_mz_only_with_ordinals)"
        );
        if cand_hi <= cand_lo {
            return;
        }
        let Some((mz_lo, mz_hi)) =
            exact_f32_ppm_bounds_pre(peak_mz, self.tol_ppm, self.delta, self.inv_one_plus_delta)
        else {
            return;
        };
        let b = self.bins.bin(peak_mz);
        let lo_bin = b.saturating_sub(1);
        let hi_bin = (b + 1).min(self.bins.n_bins - 1);
        for nb in lo_bin..=hi_bin {
            let (a, z) = self.narrow_bin(nb, cand_lo, cand_hi);
            self.emit_range_cand_frag(a, z, mz_lo, mz_hi, &mut f);
        }
    }

    /// The fragment bin a query m/z probes, as [`FragIndex::probe_peak_win`] would
    /// compute it. Exposed so a caller can compute the bin in a pass of its own and
    /// hand it to [`FragIndex::probe_peak_win_binned`]; the computation is a `ln()`,
    /// and taking it off the probe's dependency chain is worth 7-17% of the probe
    /// depending on the shape, even when the count of `ln()` calls is unchanged (see
    /// extract's per-scan setup scratch). It is NOT here to be cached across calls:
    /// buffering bins per window so
    /// several tasks can share one fill was tried and reverted, because the fill is
    /// serial and the work it removes was parallel.
    #[inline]
    pub fn bin_of(&self, mz: f64) -> u32 {
        self.bins.bin(mz) as u32
    }

    /// Probe one peak using a per-window narrowing cache. Identical semantics and
    /// identical callback order to [`FragIndex::probe_peak`] for the `(cand_lo,
    /// cand_hi)` the cache was built with; the only difference is that the two
    /// binary searches per bin are amortized (see [`WindowNarrow`]).
    #[inline]
    pub fn probe_peak_win<F: FnMut(u32, f64, f32, u16)>(
        &self,
        nw: &mut WindowNarrow,
        peak_mz: f64,
        f: F,
    ) {
        self.probe_peak_win_binned(nw, peak_mz, self.bin_of(peak_mz), f);
    }

    /// [`FragIndex::probe_peak_win`] with the bin already computed.
    ///
    /// `bin` must be `self.bin_of(peak_mz)`. It is clamped into range, so a wrong
    /// value cannot index out of bounds, but it WILL probe the wrong bins and drop
    /// matches, silently. That is why the only caller computes `peak_mz` and `bin`
    /// from one expression into one scratch entry and reads both back from it
    /// (`extract.rs`, `setup`): the pairing is structural there, not asserted, so
    /// there is no second evaluation that could drift. A caller that stores the two
    /// apart must assert it itself.
    #[inline]
    pub fn probe_peak_win_binned<F: FnMut(u32, f64, f32, u16)>(
        &self,
        nw: &mut WindowNarrow,
        peak_mz: f64,
        bin: u32,
        mut f: F,
    ) {
        assert!(
            self.has_payload(),
            "probe_peak_win hands out posting intensities, which an m/z-only index does not hold"
        );
        assert_eq!(
            nw.entries.len(),
            self.bins.n_bins,
            "WindowNarrow was built for {} bins, index has {}",
            nw.entries.len(),
            self.bins.n_bins
        );
        if nw.cand_hi <= nw.cand_lo {
            return;
        }
        let Some((mz_lo, mz_hi)) =
            exact_f32_ppm_bounds_pre(peak_mz, self.tol_ppm, self.delta, self.inv_one_plus_delta)
        else {
            return;
        };
        self.for_each_win_range(nw, bin, |a, z| self.emit_range(a, z, mz_lo, mz_hi, &mut f));
    }

    /// Candidate-only probe using a per-window narrowing cache ([`FragIndex::window_narrow_any`]).
    /// Identical semantics and callback order to [`FragIndex::probe_peak_cand`].
    #[inline]
    pub fn probe_peak_cand_win<F: FnMut(u32)>(&self, nw: &mut WindowNarrow, peak_mz: f64, f: F) {
        self.probe_peak_cand_win_binned(nw, peak_mz, self.bin_of(peak_mz), f);
    }

    /// [`FragIndex::probe_peak_cand_win`] with the bin already computed (`self.bin_of(peak_mz)`).
    #[inline]
    pub fn probe_peak_cand_win_binned<F: FnMut(u32)>(
        &self,
        nw: &mut WindowNarrow,
        peak_mz: f64,
        bin: u32,
        mut f: F,
    ) {
        assert_eq!(
            nw.entries.len(),
            self.bins.n_bins,
            "WindowNarrow was built for {} bins, index has {}",
            nw.entries.len(),
            self.bins.n_bins
        );
        if nw.cand_hi <= nw.cand_lo {
            return;
        }
        let Some((mz_lo, mz_hi)) =
            exact_f32_ppm_bounds_pre(peak_mz, self.tol_ppm, self.delta, self.inv_one_plus_delta)
        else {
            return;
        };
        self.for_each_win_range(nw, bin, |a, z| {
            self.emit_range_cand(a, z, mz_lo, mz_hi, &mut f)
        });
    }

    /// Candidate + fragment-ordinal probe using a per-window narrowing cache
    /// ([`FragIndex::window_narrow_any`]). Identical semantics and callback order to
    /// [`FragIndex::probe_peak_cand_frag`].
    #[inline]
    pub fn probe_peak_cand_frag_win<F: FnMut(u32, u16)>(
        &self,
        nw: &mut WindowNarrow,
        peak_mz: f64,
        f: F,
    ) {
        self.probe_peak_cand_frag_win_binned(nw, peak_mz, self.bin_of(peak_mz), f);
    }

    /// [`FragIndex::probe_peak_cand_frag_win`] with the bin already computed
    /// (`self.bin_of(peak_mz)`). Requires [`FragIndex::has_ordinals`].
    #[inline]
    pub fn probe_peak_cand_frag_win_binned<F: FnMut(u32, u16)>(
        &self,
        nw: &mut WindowNarrow,
        peak_mz: f64,
        bin: u32,
        mut f: F,
    ) {
        assert!(
            self.has_ordinals(),
            "probe_peak_cand_frag_win hands out fragment ordinals, which an m/z-only index does \
             not hold (build it with FragIndex::build_mz_only_with_ordinals)"
        );
        assert_eq!(
            nw.entries.len(),
            self.bins.n_bins,
            "WindowNarrow was built for {} bins, index has {}",
            nw.entries.len(),
            self.bins.n_bins
        );
        if nw.cand_hi <= nw.cand_lo {
            return;
        }
        let Some((mz_lo, mz_hi)) =
            exact_f32_ppm_bounds_pre(peak_mz, self.tol_ppm, self.delta, self.inv_one_plus_delta)
        else {
            return;
        };
        self.for_each_win_range(nw, bin, |a, z| {
            self.emit_range_cand_frag(a, z, mz_lo, mz_hi, &mut f)
        });
    }

    /// Fragment tolerance (ppm) this index was built with.
    #[inline]
    pub fn tol_ppm(&self) -> f64 {
        self.tol_ppm
    }

    /// Candidate-only windowed probe at an explicit `tol_ppm` (with precomputed
    /// `delta = tol_ppm * 1e-6` and `inv_one_plus_delta = 1.0 / (1.0 + delta)`),
    /// reusing this index's existing CSR arrays and `WindowNarrow` cache with zero
    /// extra index allocation. Works for any finite or infinite `tol_ppm >= 0.0`
    /// (wider or narrower than `self.tol_ppm()`).
    #[inline]
    pub fn probe_peak_cand_win_tol<F: FnMut(u32)>(
        &self,
        nw: &mut WindowNarrow,
        peak_mz: f64,
        tol_ppm: f64,
        delta: f64,
        inv_one_plus_delta: f64,
        mut f: F,
    ) {
        assert_eq!(
            nw.entries.len(),
            self.bins.n_bins,
            "WindowNarrow was built for {} bins, index has {}",
            nw.entries.len(),
            self.bins.n_bins
        );
        if nw.cand_hi <= nw.cand_lo {
            return;
        }
        let Some((mz_lo, mz_hi)) =
            exact_f32_ppm_bounds_pre(peak_mz, tol_ppm, delta, inv_one_plus_delta)
        else {
            return;
        };
        let lo_bin = self.bins.bin(mz_lo as f64);
        let hi_bin = self.bins.bin(mz_hi as f64);
        self.for_each_win_range_bounds(nw, lo_bin, hi_bin, |a, z| {
            self.emit_range_cand(a, z, mz_lo, mz_hi, &mut f)
        });
    }

    /// Candidate + fragment-ordinal windowed probe at an explicit `tol_ppm` on this
    /// existing index. Requires [`FragIndex::has_ordinals`].
    #[inline]
    pub fn probe_peak_cand_frag_win_tol<F: FnMut(u32, u16)>(
        &self,
        nw: &mut WindowNarrow,
        peak_mz: f64,
        tol_ppm: f64,
        delta: f64,
        inv_one_plus_delta: f64,
        mut f: F,
    ) {
        assert!(
            self.has_ordinals(),
            "probe_peak_cand_frag_win_tol hands out fragment ordinals, which an m/z-only index \
             does not hold (build it with FragIndex::build_mz_only_with_ordinals)"
        );
        assert_eq!(
            nw.entries.len(),
            self.bins.n_bins,
            "WindowNarrow was built for {} bins, index has {}",
            nw.entries.len(),
            self.bins.n_bins
        );
        if nw.cand_hi <= nw.cand_lo {
            return;
        }
        let Some((mz_lo, mz_hi)) =
            exact_f32_ppm_bounds_pre(peak_mz, tol_ppm, delta, inv_one_plus_delta)
        else {
            return;
        };
        let lo_bin = self.bins.bin(mz_lo as f64);
        let hi_bin = self.bins.bin(mz_hi as f64);
        self.for_each_win_range_bounds(nw, lo_bin, hi_bin, |a, z| {
            self.emit_range_cand_frag(a, z, mz_lo, mz_hi, &mut f)
        });
    }

    /// Visit the narrowed `[a, z)` posting ranges of bins `bin - 1 ..= bin + 1` (clamped),
    /// matching offset width once per peak and monomorphising the cached hit loop on it.
    #[inline(always)]
    fn for_each_win_range(
        &self,
        nw: &mut WindowNarrow,
        bin: u32,
        on_range: impl FnMut(usize, usize),
    ) {
        let b = (bin as usize).min(self.bins.n_bins - 1);
        let lo_bin = b.saturating_sub(1);
        let hi_bin = (b + 1).min(self.bins.n_bins - 1);
        self.for_each_win_range_bounds(nw, lo_bin, hi_bin, on_range);
    }

    /// Visit the narrowed `[a, z)` posting ranges of bins `lo_bin ..= hi_bin` (clamped),
    /// matching offset width once per peak and monomorphising the cached hit loop on it.
    #[inline(always)]
    fn for_each_win_range_bounds(
        &self,
        nw: &mut WindowNarrow,
        lo_bin: usize,
        hi_bin: usize,
        mut on_range: impl FnMut(usize, usize),
    ) {
        assert_eq!(
            nw.entries.len(),
            self.bins.n_bins,
            "WindowNarrow was built for {} bins, index has {}",
            nw.entries.len(),
            self.bins.n_bins
        );
        if nw.cand_hi <= nw.cand_lo || lo_bin > hi_bin {
            return;
        }
        let top = self.bins.n_bins - 1;
        let lo_bin = lo_bin.min(top);
        let hi_bin = hi_bin.min(top);
        // A cached range is a u32 pair relative to a base: 0 on a narrow index, the bin's
        // start on a wide one (no bin holds 2^32 postings), so it fits whatever the size of
        // the index. The width is matched once per peak and the bin loop is monomorphised
        // for each, so a narrow index's cached hit reads nothing but the cache. Measured on
        // `bench_probe` (one pinned core, 12 alternating rounds, against 32-bit offsets):
        // narrow-window arms +0.2% / +3.7%, where matching per bin was +1.3% / +5.4% and an
        // absolute u64 cache +4.5% / +8.4%.
        match &self.bin_start {
            crate::offsets::Offsets::Narrow(_) => {
                self.visit_win_bins(nw, lo_bin, hi_bin, |_| 0, &mut on_range);
            }
            crate::offsets::Offsets::Split { .. } => {
                let base = |nb| self.bin_start.get(nb);
                self.visit_win_bins(nw, lo_bin, hi_bin, base, &mut on_range);
            }
        }
    }

    /// The bin loop of [`FragIndex::for_each_win_range`] for one offset width, `base(nb)`
    /// being what bin `nb`'s cached range is relative to.
    #[inline(always)]
    fn visit_win_bins(
        &self,
        nw: &mut WindowNarrow,
        lo_bin: usize,
        hi_bin: usize,
        base: impl Fn(usize) -> usize,
        on_range: &mut impl FnMut(usize, usize),
    ) {
        let epoch = nw.epoch;
        for nb in lo_bin..=hi_bin {
            let e = nw.entries[nb];
            let (a, z) = if e.epoch == epoch {
                let s = base(nb);
                (s + e.a as usize, s + e.z as usize)
            } else {
                self.fill_window_range(nw, nb)
            };
            on_range(a, z);
        }
    }

    /// First probe of bin `nb` in an epoch: narrow it and cache the range. Out of line, so
    /// the cached-hit loop stays small.
    #[cold]
    #[inline(never)]
    fn fill_window_range(&self, nw: &mut WindowNarrow, nb: usize) -> (usize, usize) {
        let r = self.narrow_bin(nb, nw.cand_lo, nw.cand_hi);
        let s = self.cache_base(nb);
        nw.entries[nb] = WindowNarrowEntry {
            epoch: nw.epoch,
            a: (r.0 - s) as u32,
            z: (r.1 - s) as u32,
        };
        r
    }

    /// What a [`WindowNarrow`] range of bin `nb` is stored relative to: nothing (0) while
    /// the posting indices fit `u32`, the bin's start once they do not (no single bin holds
    /// 2^32 postings, so the relative pair always fits).
    #[inline]
    fn cache_base(&self, nb: usize) -> usize {
        match &self.bin_start {
            crate::offsets::Offsets::Narrow(_) => 0,
            crate::offsets::Offsets::Split { .. } => self.bin_start.get(nb),
        }
    }

    /// Sub-range `[a, z)` of bin `nb`'s postings whose candidate lies in
    /// `[cand_lo, cand_hi)`. Within a bin `post_cand` is ascending, so this is a
    /// binary search rather than a scan; exits after the first search when the window
    /// misses the bin (the dominant case in narrow DIA windows), and searches only the
    /// remaining tail for the upper bound otherwise.
    #[inline]
    fn narrow_bin(&self, nb: usize, cand_lo: u32, cand_hi: u32) -> (usize, usize) {
        let (s, e) = (self.bin_start.get(nb), self.bin_start.get(nb + 1));
        if e <= s || cand_hi <= cand_lo {
            return (s, s);
        }
        let slice = &self.post_cand[s..e];
        let lo_off = slice.partition_point(|&c| c < cand_lo);
        let a = s + lo_off;
        if a == e || slice[lo_off] >= cand_hi {
            return (a, a);
        }
        let z = a + 1 + slice[lo_off + 1..].partition_point(|&c| c < cand_hi);
        (a, z)
    }

    /// Verify each posting in `[a, z)` against the exact ULP-verified `f32` tolerance
    /// interval `[mz_lo, mz_hi]` (computed once per peak via [`exact_f32_ppm_bounds_pre`])
    /// and emit the survivors in ascending posting order.
    ///
    /// Because `within_ppm(x as f64, peak_mz, tol_ppm)` is monotone on `(0, peak_mz]` and
    /// `[peak_mz, +inf)`, the exact set of matching finite `f32` postings is a single closed
    /// interval `[mz_lo, mz_hi]`. Stepping both endpoints with `next_down`/`next_up` and
    /// verifying against `within_ppm` guarantees zero ULP error and 100% bit-identity with
    /// the per-posting `f64` predicate, while `scan_mz_range` lets LLVM auto-vectorize the
    /// filter in 8-lane chunks and skip loading `post_cand`/`post_int`/`post_frag` on
    /// empty chunks.
    #[inline]
    fn emit_range<F: FnMut(u32, f64, f32, u16)>(
        &self,
        a: usize,
        z: usize,
        mz_lo: f32,
        mz_hi: f32,
        f: &mut F,
    ) {
        if z <= a {
            return;
        }
        let mzs = &self.post_mz[a..z];
        let cands = &self.post_cand[a..z];
        let ints = &self.post_int[a..z];
        match &self.post_frag {
            FragOrdinals::U8(pf) => {
                let frags = &pf[a..z];
                scan_mz_range(mzs, mz_lo, mz_hi, |i, mz| {
                    f(cands[i], mz as f64, ints[i], frags[i] as u16);
                });
            }
            FragOrdinals::U16(pf) => {
                let frags = &pf[a..z];
                scan_mz_range(mzs, mz_lo, mz_hi, |i, mz| {
                    f(cands[i], mz as f64, ints[i], frags[i]);
                });
            }
            FragOrdinals::None => unreachable!("has_payload() verified before emit_range"),
        }
    }

    #[inline]
    fn emit_range_cand<F: FnMut(u32)>(
        &self,
        a: usize,
        z: usize,
        mz_lo: f32,
        mz_hi: f32,
        f: &mut F,
    ) {
        if z <= a {
            return;
        }
        let mzs = &self.post_mz[a..z];
        let cands = &self.post_cand[a..z];
        scan_mz_range(mzs, mz_lo, mz_hi, |i, _| f(cands[i]));
    }

    #[inline]
    fn emit_range_cand_frag<F: FnMut(u32, u16)>(
        &self,
        a: usize,
        z: usize,
        mz_lo: f32,
        mz_hi: f32,
        f: &mut F,
    ) {
        if z <= a {
            return;
        }
        let mzs = &self.post_mz[a..z];
        let cands = &self.post_cand[a..z];
        match &self.post_frag {
            FragOrdinals::U8(pf) => {
                let frags = &pf[a..z];
                scan_mz_range(mzs, mz_lo, mz_hi, |i, _| f(cands[i], frags[i] as u16));
            }
            FragOrdinals::U16(pf) => {
                let frags = &pf[a..z];
                scan_mz_range(mzs, mz_lo, mz_hi, |i, _| f(cands[i], frags[i]));
            }
            FragOrdinals::None => {
                unreachable!("has_ordinals() verified before emit_range_cand_frag")
            }
        }
    }

    /// Build an empty narrowing cache for the candidate window `[cand_lo, cand_hi)`.
    /// Refuses an m/z-only index because [`FragIndex::probe_peak_win`] hands out posting
    /// intensities and ordinals; use [`FragIndex::window_narrow_any`] for the seed's
    /// candidate/ordinal probes.
    pub fn window_narrow(&self, cand_lo: u32, cand_hi: u32) -> WindowNarrow {
        // The windowed probes hand out posting intensities and ordinals.
        assert!(
            self.has_payload(),
            "the windowed probes hand out posting intensities, which an m/z-only index \
             does not hold"
        );
        self.window_narrow_any(cand_lo, cand_hi)
    }

    /// Build an empty epoch-stamped narrowing cache for `[cand_lo, cand_hi)` on any
    /// [`FragIndex`] (full, m/z-only, or m/z-only with ordinals). Reuse across windows
    /// with [`WindowNarrow::set_window`] or [`WindowNarrow::reset`].
    pub fn window_narrow_any(&self, cand_lo: u32, cand_hi: u32) -> WindowNarrow {
        WindowNarrow {
            cand_lo,
            cand_hi,
            epoch: 1,
            entries: vec![WindowNarrowEntry::default(); self.bins.n_bins],
        }
    }
}

/// One bin's epoch-stamped narrowed posting sub-range (12 bytes).
#[derive(Clone, Copy, Default)]
struct WindowNarrowEntry {
    /// Epoch in which `(a, z)` was computed; 0 is never a live epoch.
    epoch: u32,
    a: u32,
    z: u32,
}

const _: () = assert!(std::mem::size_of::<WindowNarrowEntry>() == 12);

/// Per-isolation-window cache of each fragment bin's `[cand_lo, cand_hi)` posting
/// sub-range.
///
/// `probe_peak` spends two binary searches per probed bin (six per peak) narrowing
/// a bin's postings to the precursor window. Those searches dominate the useful
/// work: an isolation window holds well under 1% of the library's candidates, so a
/// bin of a few dozen postings typically narrows to none or one. Since `cand_lo`
/// and `cand_hi` are fixed for a whole isolation window and every scan of that
/// window revisits the same bins, the searches only need to happen once per
/// `(window, bin)` instead of once per peak.
///
/// Entries are filled lazily and invalidated in O(1) by advancing `epoch` (with a
/// wrap-around clear at `u32::MAX`), so one table is allocated per worker and reused
/// across windows without zeroing per window. Each range is a `u32` pair: absolute
/// posting indices on a narrow index, relative to the bin's start on a wide one (no
/// bin holds 2^32 postings).
///
/// Cost is 12 bytes per bin (1.38 MB at 20 ppm over 200-2000 m/z), held by one worker
/// and reused across windows via [`WindowNarrow::set_window`] / [`WindowNarrow::reset`].
pub struct WindowNarrow {
    cand_lo: u32,
    cand_hi: u32,
    /// Current live epoch (always >= 1).
    epoch: u32,
    entries: Vec<WindowNarrowEntry>,
}

impl WindowNarrow {
    /// Current candidate window `[cand_lo, cand_hi)` cached by this table.
    #[inline]
    pub fn cand_range(&self) -> (u32, u32) {
        (self.cand_lo, self.cand_hi)
    }

    /// Retarget this cache to `[cand_lo, cand_hi)` in O(1) by advancing its epoch
    /// (invalidating all cached bin ranges without zeroing the table). On `u32::MAX`
    /// wrap-around (~4.29 billion resets), zeroes all entry epochs and restarts at 1.
    #[inline]
    pub fn reset(&mut self, cand_lo: u32, cand_hi: u32) {
        self.cand_lo = cand_lo;
        self.cand_hi = cand_hi;
        self.advance_epoch();
    }

    /// Retarget this cache to `[cand_lo, cand_hi)`, keeping already-cached bins warm
    /// when the candidate range is unchanged (e.g. consecutive scan chunks of one window
    /// on the same worker).
    #[inline]
    pub fn set_window(&mut self, cand_lo: u32, cand_hi: u32) {
        if self.cand_lo == cand_lo && self.cand_hi == cand_hi {
            return;
        }
        self.reset(cand_lo, cand_hi);
    }

    /// Heap bytes held by the narrowing table (`12 * n_bins`).
    pub fn heap_bytes(&self) -> usize {
        self.entries.len() * std::mem::size_of::<WindowNarrowEntry>()
    }

    #[inline]
    fn advance_epoch(&mut self) {
        match self.epoch.checked_add(1) {
            Some(next) => self.epoch = next,
            None => {
                for e in &mut self.entries {
                    e.epoch = 0;
                }
                self.epoch = 1;
            }
        }
    }
}

/// One probe of a fixed candidate window with the bin already computed: the entry point a
/// probing task calls per peak, whether it probes the global index through a
/// [`WindowNarrow`] ([`NarrowedProbe`]) or a [`LocalIndex`] of its own. Both call
/// `f(cid, post_mz_f64, post_int, post_frag)` for the same postings in the same order
/// (`a_local_index_probes_exactly_what_the_narrowed_global_index_probes`).
pub trait BinnedProbe {
    /// `bin` must be the whole-library geometry's bin of `peak_mz`
    /// ([`FragIndex::bin_of`], or [`LogBins::bin`] of [`FragIndex::geometry`]).
    fn probe_binned<F: FnMut(u32, f64, f32, u16)>(&mut self, peak_mz: f64, bin: u32, f: F);
}

/// The global index probed through a per-window narrowing cache: the probe extract's
/// streamed accumulation made before [`LocalIndex`], and the reference it is tested
/// against.
pub struct NarrowedProbe<'a> {
    pub idx: &'a FragIndex,
    pub nw: WindowNarrow,
}

impl BinnedProbe for NarrowedProbe<'_> {
    #[inline]
    fn probe_binned<F: FnMut(u32, f64, f32, u16)>(&mut self, peak_mz: f64, bin: u32, f: F) {
        self.idx
            .probe_peak_win_binned(&mut self.nw, peak_mz, bin, f)
    }
}

/// Conservative RT interval overlap test matching `RtWindows::admits` (`!(rt < cand_lo || rt > cand_hi)`).
/// Returns `false` ONLY when every `rt` in `[slab_lo, slab_hi]` is guaranteed rejected.
/// Touching endpoints (`slab_hi == cand_lo` or `slab_lo == cand_hi`), infinite bounds
/// (`-inf`/`+inf`), and any `NaN` bound all return `true` (recall-safe).
#[inline]
pub fn rt_interval_overlaps(cand_lo: f64, cand_hi: f64, slab_lo: f64, slab_hi: f64) -> bool {
    !(slab_hi < cand_lo || slab_lo > cand_hi)
}

/// [`rt_interval_overlaps`] with `pad` applied via the exact IEEE-754 expression of
/// `Guard::pads` / `RtWindows::admits_padded` (`pad > 0.0` -> `cand_lo - pad`, `cand_hi + pad`).
#[inline]
pub fn rt_window_overlaps_padded(
    cand_lo: f64,
    cand_hi: f64,
    pad: f64,
    slab_lo: f64,
    slab_hi: f64,
) -> bool {
    let (eff_lo, eff_hi) = if pad > 0.0 {
        (cand_lo - pad, cand_hi + pad)
    } else {
        (cand_lo, cand_hi)
    };
    rt_interval_overlaps(eff_lo, eff_hi, slab_lo, slab_hi)
}

/// Conservative 1/K0 interval overlap test matching `RtWindows::admits` (`!(x < cand_lo || x > cand_hi)`).
/// `cand_lo`/`cand_hi` (`f32`) widen losslessly to `f64` (strictly order-preserving for all IEEE-754
/// `f32` values), so `f64` slot bounds never suffer narrowing rounding error.
#[inline]
pub fn im_interval_overlaps(cand_lo: f32, cand_hi: f32, slot_lo: f64, slot_hi: f64) -> bool {
    !(slot_hi < cand_lo as f64 || slot_lo > cand_hi as f64)
}

/// Geometry and candidate-range specification for building one or more [`LocalIndex`]es.
#[derive(Clone, Copy)]
pub struct LocalIndexSpec<'a> {
    pub lib: &'a Library,
    pub bins: &'a LogBins,
    pub tol_ppm: f64,
    pub cand_lo: u32,
    pub cand_hi: u32,
    pub with_intensity: bool,
}

/// Candidate-level RT/IM window filter matching `extract::Guard` conservatively.
#[derive(Clone, Copy)]
pub struct LocalWindowFilter<'a> {
    pub windows: &'a RtWindows,
    pub im_gate: bool,
    pub pad: f64,
    /// Inclusive `[im_lo, im_hi]` covering every peak's `scan.im[j]` in the probed scans,
    /// or `None` to disable 1/K0 pre-filtering. MUST be `None` if ANY probed scan lacks IM
    /// (`im.is_none()`) or contains ANY `NaN` peak IM.
    pub slot_im: Option<(f64, f64)>,
}

impl LocalWindowFilter<'_> {
    /// Whether candidate `cid`'s 1/K0 window overlaps `self.slot_im` (or `true` when IM
    /// pre-filtering is disabled because `!im_gate`, `slot_im` is `None`, or `windows` lacks IM).
    #[inline]
    pub fn admits_im(&self, cid: u32) -> bool {
        if !self.im_gate {
            return true;
        }
        if let (Some((slot_lo, slot_hi)), Some((lo, hi))) =
            (self.slot_im, self.windows.im_bounds(cid as usize))
        {
            im_interval_overlaps(lo, hi, slot_lo, slot_hi)
        } else {
            true
        }
    }

    /// Effective `(rt_lo, rt_hi)` bounds of candidate `cid` after applying `self.pad` with
    /// the exact IEEE-754 expression of `Guard::pads` / `RtWindows::admits_padded`.
    #[inline]
    pub fn effective_rt_bounds(&self, cid: u32) -> (f64, f64) {
        let (lo, hi) = self.windows.rt_bounds(cid as usize);
        if self.pad > 0.0 {
            (lo - self.pad, hi + self.pad)
        } else {
            (lo, hi)
        }
    }

    /// Whether candidate `cid` can be admitted by `extract::Guard` anywhere in `rt_slab`
    /// (with RT pre-filtering disabled when `rt_slab` is `None`).
    #[inline]
    pub fn admits_candidate(&self, cid: u32, rt_slab: Option<(f64, f64)>) -> bool {
        if !self.admits_im(cid) {
            return false;
        }
        match rt_slab {
            Some((slab_lo, slab_hi)) => {
                let (eff_lo, eff_hi) = self.effective_rt_bounds(cid);
                rt_interval_overlaps(eff_lo, eff_hi, slab_lo, slab_hi)
            }
            None => true,
        }
    }
}

/// A compact inverted index over the postings of ONE candidate sub-range `[cand_lo,
/// cand_hi)`, built by the probing task that owns the sub-range.
///
/// Extract's streamed accumulation used to build the global [`FragIndex`] over every
/// library fragment, then give each probing task a [`WindowNarrow`] that binary-searched
/// every bin it touched down to the task's candidates. The task only ever sees its own
/// sub-range, so this indexes just those postings: a counting sort of the sub-range's
/// fragments by bin, scattered in candidate order and, within a candidate, in fragment
/// order. Within a bin that is exactly the order the global build leaves them in
/// (`post_cand` ascending, then the fragment ordinal), and a narrowed global bin is a
/// contiguous run of it, so the postings of every bin are the narrowed global ones in the
/// same order. The bins are the WHOLE LIBRARY's geometry ([`FragIndex::geometry`]): a
/// sub-range geometry would be a different partition of m/z and would emit the same
/// matches in a different order across the three probed bins.
///
/// The global index is then not needed for this path at all, which removes its build and
/// its 14 bytes per library fragment. What a task holds instead is 14 bytes per posting of
/// its own sub-range (10 without predicted intensities, 8 without intensities or fragment
/// ordinals via [`LocalIndex::build_seed`]) plus 4 bytes per bin between the first and the
/// last occupied one, less than the 12 bytes per bin of the narrowing cache it replaces.
pub struct LocalIndex {
    /// Bins of the whole-library geometry (the probe clamps into `0..n_bins`).
    n_bins: usize,
    /// First bin holding a posting; `start` covers bins `bin0..bin0 + start.len() - 1`.
    bin0: usize,
    /// CSR offsets over the occupied bin span; empty when the sub-range has no postings.
    start: Vec<u32>,
    post_cand: LocalCands,
    post_mz: Vec<f32>,
    /// Empty when `!with_intensity`: `BinnedProbe::probe_binned` then reports 0.0 per posting.
    post_int: Vec<f32>,
    /// `None` when `!with_ordinals`; `U8` when max fragments/cand <= 256, else `U16`.
    post_frag: FragOrdinals,
    tol_ppm: f64,
    delta: f64,
    inv_one_plus_delta: f64,
    /// Candidate range `[cand_lo, cand_hi)` this index was built for (`cand_lo <= cand_hi`).
    cand_lo: u32,
    cand_hi: u32,
    with_intensity: bool,
    with_ordinals: bool,
}

#[inline]
fn local_cands_use_u16(cand_lo: u32, cand_hi: u32) -> bool {
    cand_hi.saturating_sub(cand_lo) <= (u16::MAX as u32 + 1)
}

#[inline]
fn frag_ord_use_u8(max_frags: usize) -> bool {
    max_frags <= (u8::MAX as usize + 1)
}

impl LocalIndex {
    /// Maximum postings a single `LocalIndex` can store (`start` offsets are `u32`).
    pub const MAX_POSTINGS: usize = u32::MAX as usize;

    fn empty(
        n_bins: usize,
        tol_ppm: f64,
        cand_lo: u32,
        cand_hi: u32,
        with_intensity: bool,
        with_ordinals: bool,
    ) -> LocalIndex {
        let cand_hi = cand_hi.max(cand_lo);
        let delta = tol_ppm * 1e-6;
        let inv_one_plus_delta = 1.0 / (1.0 + delta);
        let post_cand = if local_cands_use_u16(cand_lo, cand_hi) {
            LocalCands::U16(Vec::new())
        } else {
            LocalCands::U32(Vec::new())
        };
        let post_frag = if with_ordinals {
            FragOrdinals::U8(Vec::new())
        } else {
            FragOrdinals::None
        };
        LocalIndex {
            n_bins,
            bin0: 0,
            start: Vec::new(),
            post_cand,
            post_mz: Vec::new(),
            post_int: Vec::new(),
            post_frag,
            tol_ppm,
            delta,
            inv_one_plus_delta,
            cand_lo,
            cand_hi,
            with_intensity,
            with_ordinals,
        }
    }

    fn alloc_storage(
        n: usize,
        use_u16_cand: bool,
        with_intensity: bool,
        with_ordinals: bool,
        use_u8_ord: bool,
    ) -> (LocalCands, Vec<f32>, Vec<f32>, FragOrdinals) {
        let post_cand = if use_u16_cand {
            LocalCands::U16(vec![0u16; n])
        } else {
            LocalCands::U32(vec![0u32; n])
        };
        let post_mz = vec![0f32; n];
        let post_int = if with_intensity {
            vec![0f32; n]
        } else {
            Vec::new()
        };
        let post_frag = if !with_ordinals {
            FragOrdinals::None
        } else if use_u8_ord {
            FragOrdinals::U8(vec![0u8; n])
        } else {
            FragOrdinals::U16(vec![0u16; n])
        };
        (post_cand, post_mz, post_int, post_frag)
    }

    fn build_unfiltered_inner(spec: LocalIndexSpec<'_>, with_ordinals: bool) -> LocalIndex {
        let LocalIndexSpec {
            lib,
            bins,
            tol_ppm,
            cand_lo,
            cand_hi,
            with_intensity,
        } = spec;
        assert!(
            !with_intensity || !lib.fragment_payload_released(),
            "LocalIndex::build with intensities needs the library's fragment payload \
             (predicted intensities)"
        );
        let mut out = Self::empty(
            bins.n_bins,
            tol_ppm,
            cand_lo,
            cand_hi,
            with_intensity,
            with_ordinals,
        );
        if cand_hi <= cand_lo {
            return out;
        }
        let a = lib.frag_offsets.get(cand_lo as usize);
        let z = lib.frag_offsets.get(cand_hi as usize);
        let n = z - a;
        if n == 0 {
            return out;
        }
        assert!(
            n <= Self::MAX_POSTINGS,
            "a LocalIndex over {n} postings exceeds u32"
        );
        let max_frags = if with_ordinals {
            (cand_lo..cand_hi)
                .map(|c| lib.frag_range(c).len())
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        let use_u16_cand = local_cands_use_u16(cand_lo, cand_hi);
        let use_u8_ord = frag_ord_use_u8(max_frags);
        let bin: Vec<u32> = lib.frag_mz[a..z]
            .iter()
            .map(|&mz| bins.bin(mz as f64) as u32)
            .collect();
        let (lo_b, hi_b) = bin
            .iter()
            .fold((u32::MAX, 0u32), |(l, h), &b| (l.min(b), h.max(b)));
        let span = (hi_b - lo_b) as usize + 1;
        let mut start = vec![0u32; span + 1];
        for &b in &bin {
            start[(b - lo_b) as usize] += 1;
        }
        prefix_sum_in_place(&mut start, span);
        let (mut post_cand, mut post_mz, mut post_int, mut post_frag) =
            Self::alloc_storage(n, use_u16_cand, with_intensity, with_ordinals, use_u8_ord);
        for c in cand_lo..cand_hi {
            for (k, gi) in lib.frag_range(c).enumerate() {
                let b = (bin[gi - a] - lo_b) as usize;
                let slot = start[b] as usize;
                start[b] += 1;
                match &mut post_cand {
                    LocalCands::U16(v) => v[slot] = (c - cand_lo) as u16,
                    LocalCands::U32(v) => v[slot] = c,
                }
                post_mz[slot] = lib.frag_mz[gi];
                if with_intensity {
                    post_int[slot] = lib.frag_int[gi];
                }
                match &mut post_frag {
                    FragOrdinals::None => {}
                    FragOrdinals::U8(v) => v[slot] = k as u8,
                    FragOrdinals::U16(v) => v[slot] = k as u16,
                }
            }
        }
        finish_csr_offsets(&mut start, span);
        out.bin0 = lo_b as usize;
        out.start = start;
        out.post_cand = post_cand;
        out.post_mz = post_mz;
        out.post_int = post_int;
        out.post_frag = post_frag;
        out
    }

    /// Index the fragments of candidates `cand_lo..cand_hi` of `lib`, binned by `bins`
    /// (which must be [`FragIndex::geometry`] of `lib` at `tol_ppm`). `with_intensity`
    /// false leaves out the predicted intensities (4 of the 14 bytes a posting costs): the
    /// probe then reports 0.0 for each, which only a per-peak claim would read, and an
    /// m/z-only library (`lib.fragment_payload_released() == true`) is accepted.
    pub fn build(
        lib: &Library,
        bins: &LogBins,
        tol_ppm: f64,
        cand_lo: u32,
        cand_hi: u32,
        with_intensity: bool,
    ) -> LocalIndex {
        Self::build_unfiltered_inner(
            LocalIndexSpec {
                lib,
                bins,
                tol_ppm,
                cand_lo,
                cand_hi,
                with_intensity,
            },
            true,
        )
    }

    /// Seed-oriented local index over `cand_lo..cand_hi`: never reads predicted fragment
    /// intensities (works on [`Library::load_mz_only_for_stage`]), and allocates fragment
    /// ordinals only when `with_ordinals` is true (compact `u16`/`u32` candidates and
    /// `u8`/`u16` ordinals).
    ///
    /// [`Library::load_mz_only_for_stage`]: crate::index::Library::load_mz_only_for_stage
    pub fn build_seed(
        lib: &Library,
        bins: &LogBins,
        tol_ppm: f64,
        cand_lo: u32,
        cand_hi: u32,
        with_ordinals: bool,
    ) -> LocalIndex {
        Self::build_unfiltered_inner(
            LocalIndexSpec {
                lib,
                bins,
                tol_ppm,
                cand_lo,
                cand_hi,
                with_intensity: false,
            },
            with_ordinals,
        )
    }

    /// Index only the candidates in `cand_lo..cand_hi` for which `keep(cid)` returns `true`.
    /// Calls `keep` once per candidate and never bins rejected or zero-fragment candidates;
    /// emits the exact subsequence of [`LocalIndex::build`]'s postings in identical order.
    pub fn build_filtered(
        lib: &Library,
        bins: &LogBins,
        tol_ppm: f64,
        cand_lo: u32,
        cand_hi: u32,
        with_intensity: bool,
        mut keep: impl FnMut(u32) -> bool,
    ) -> LocalIndex {
        assert!(
            !with_intensity || !lib.fragment_payload_released(),
            "LocalIndex::build_filtered with intensities needs the library's fragment payload \
             (predicted intensities)"
        );
        let mut out = Self::empty(bins.n_bins, tol_ppm, cand_lo, cand_hi, with_intensity, true);
        if cand_hi <= cand_lo {
            return out;
        }
        let mut kept_cands: Vec<u32> = Vec::new();
        let mut kept_bins: Vec<u32> = Vec::new();
        let mut lo_b = u32::MAX;
        let mut hi_b = 0u32;
        let mut max_frags = 0usize;
        for c in cand_lo..cand_hi {
            if !keep(c) {
                continue;
            }
            let r = lib.frag_range(c);
            if r.is_empty() {
                continue;
            }
            max_frags = max_frags.max(r.len());
            kept_cands.push(c);
            for &mz in &lib.frag_mz[r] {
                let b = bins.bin(mz as f64) as u32;
                lo_b = lo_b.min(b);
                hi_b = hi_b.max(b);
                kept_bins.push(b);
            }
        }
        let n = kept_bins.len();
        if n == 0 {
            return out;
        }
        assert!(
            n <= Self::MAX_POSTINGS,
            "a LocalIndex over {n} postings exceeds u32"
        );
        let use_u16_cand = local_cands_use_u16(cand_lo, cand_hi);
        let use_u8_ord = frag_ord_use_u8(max_frags);
        let span = (hi_b - lo_b) as usize + 1;
        let mut start = vec![0u32; span + 1];
        for &b in &kept_bins {
            start[(b - lo_b) as usize] += 1;
        }
        prefix_sum_in_place(&mut start, span);
        let (mut post_cand, mut post_mz, mut post_int, mut post_frag) =
            Self::alloc_storage(n, use_u16_cand, with_intensity, true, use_u8_ord);
        let mut bi = 0usize;
        for &c in &kept_cands {
            for (k, gi) in lib.frag_range(c).enumerate() {
                let b = (kept_bins[bi] - lo_b) as usize;
                bi += 1;
                let slot = start[b] as usize;
                start[b] += 1;
                match &mut post_cand {
                    LocalCands::U16(v) => v[slot] = (c - cand_lo) as u16,
                    LocalCands::U32(v) => v[slot] = c,
                }
                post_mz[slot] = lib.frag_mz[gi];
                if with_intensity {
                    post_int[slot] = lib.frag_int[gi];
                }
                match &mut post_frag {
                    FragOrdinals::None => unreachable!(),
                    FragOrdinals::U8(v) => v[slot] = k as u8,
                    FragOrdinals::U16(v) => v[slot] = k as u16,
                }
            }
        }
        debug_assert_eq!(bi, n);
        finish_csr_offsets(&mut start, span);
        out.bin0 = lo_b as usize;
        out.start = start;
        out.post_cand = post_cand;
        out.post_mz = post_mz;
        out.post_int = post_int;
        out.post_frag = post_frag;
        out
    }

    /// Build a [`LocalIndex`] filtered conservatively by `filter` (for optional `rt_slab`)
    /// and `restrict_keep`.
    pub fn build_for_windows(
        spec: LocalIndexSpec<'_>,
        filter: &LocalWindowFilter<'_>,
        rt_slab: Option<(f64, f64)>,
        mut restrict_keep: impl FnMut(u32) -> bool,
    ) -> LocalIndex {
        Self::build_filtered(
            spec.lib,
            spec.bins,
            spec.tol_ppm,
            spec.cand_lo,
            spec.cand_hi,
            spec.with_intensity,
            |c| restrict_keep(c) && filter.admits_candidate(c, rt_slab),
        )
    }

    /// Build one [`LocalIndex`] per RT slab in `slabs` in a single pass over
    /// `spec.cand_lo..spec.cand_hi`, binning each surviving candidate's fragments only once,
    /// and streaming each completed slab index to `visit(slab_idx, index)` in slab order.
    pub fn for_each_rt_slab(
        spec: LocalIndexSpec<'_>,
        slabs: &[(f64, f64)],
        pad: f64,
        mut keep: impl FnMut(u32) -> bool,
        mut cand_rt: impl FnMut(u32) -> (f64, f64),
        mut visit: impl FnMut(usize, LocalIndex),
    ) {
        let LocalIndexSpec {
            lib,
            bins,
            tol_ppm,
            cand_lo,
            cand_hi,
            with_intensity,
        } = spec;
        assert!(
            !with_intensity || !lib.fragment_payload_released(),
            "LocalIndex::for_each_rt_slab with intensities needs the library's fragment payload \
             (predicted intensities)"
        );
        if slabs.is_empty() {
            return;
        }
        if cand_hi <= cand_lo {
            for s in 0..slabs.len() {
                visit(
                    s,
                    Self::empty(bins.n_bins, tol_ppm, cand_lo, cand_hi, with_intensity, true),
                );
            }
            return;
        }
        if slabs.len() == 1 {
            let (slab_lo, slab_hi) = slabs[0];
            let ix =
                Self::build_filtered(lib, bins, tol_ppm, cand_lo, cand_hi, with_intensity, |c| {
                    if !keep(c) {
                        return false;
                    }
                    let (rlo, rhi) = cand_rt(c);
                    rt_window_overlaps_padded(rlo, rhi, pad, slab_lo, slab_hi)
                });
            visit(0, ix);
            return;
        }

        let slabs_monotonic = slabs
            .iter()
            .all(|&(a, b)| a.is_finite() && b.is_finite() && a <= b)
            && slabs
                .windows(2)
                .all(|w| w[0].0 <= w[1].0 && w[0].1 <= w[1].1);

        struct SlabAccum {
            members: Vec<u32>,
            n_postings: usize,
            max_frags: usize,
            lo_b: u32,
            hi_b: u32,
        }

        let mut slab_accums: Vec<SlabAccum> = (0..slabs.len())
            .map(|_| SlabAccum {
                members: Vec::new(),
                n_postings: 0,
                max_frags: 0,
                lo_b: u32::MAX,
                hi_b: 0,
            })
            .collect();
        let mut kept_cands: Vec<u32> = Vec::new();
        let mut kept_frag_off: Vec<usize> = vec![0];
        let mut kept_bins: Vec<u32> = Vec::new();
        let mut hit_slabs: Vec<usize> = Vec::new();
        let pad_pos = pad > 0.0;

        // Pass 1: evaluate `keep` and `cand_rt` once per candidate, find all overlapping slabs,
        // and bin each candidate that hits at least one slab exactly once.
        for c in cand_lo..cand_hi {
            if !keep(c) {
                continue;
            }
            let r = lib.frag_range(c);
            let n_frag = r.len();
            if n_frag == 0 {
                continue;
            }
            let (rlo, rhi) = cand_rt(c);
            let (eff_lo, eff_hi) = if pad_pos {
                (rlo - pad, rhi + pad)
            } else {
                (rlo, rhi)
            };
            if slabs_monotonic {
                let s_lo = if eff_lo.is_nan() {
                    0
                } else {
                    slabs.partition_point(|&(_, hi)| hi < eff_lo)
                };
                let s_hi = if eff_hi.is_nan() {
                    slabs.len()
                } else {
                    slabs.partition_point(|&(lo, _)| lo <= eff_hi)
                };
                if s_lo >= s_hi {
                    continue;
                }
                let mut c_lo_b = u32::MAX;
                let mut c_hi_b = 0u32;
                for &mz in &lib.frag_mz[r] {
                    let b = bins.bin(mz as f64) as u32;
                    c_lo_b = c_lo_b.min(b);
                    c_hi_b = c_hi_b.max(b);
                    kept_bins.push(b);
                }
                let idx = kept_cands.len() as u32;
                kept_cands.push(c);
                kept_frag_off.push(kept_bins.len());
                for acc in &mut slab_accums[s_lo..s_hi] {
                    acc.members.push(idx);
                    acc.n_postings += n_frag;
                    acc.max_frags = acc.max_frags.max(n_frag);
                    acc.lo_b = acc.lo_b.min(c_lo_b);
                    acc.hi_b = acc.hi_b.max(c_hi_b);
                }
            } else {
                hit_slabs.clear();
                for (s, &(slab_lo, slab_hi)) in slabs.iter().enumerate() {
                    if rt_interval_overlaps(eff_lo, eff_hi, slab_lo, slab_hi) {
                        hit_slabs.push(s);
                    }
                }
                if hit_slabs.is_empty() {
                    continue;
                }
                let mut c_lo_b = u32::MAX;
                let mut c_hi_b = 0u32;
                for &mz in &lib.frag_mz[r] {
                    let b = bins.bin(mz as f64) as u32;
                    c_lo_b = c_lo_b.min(b);
                    c_hi_b = c_hi_b.max(b);
                    kept_bins.push(b);
                }
                let idx = kept_cands.len() as u32;
                kept_cands.push(c);
                kept_frag_off.push(kept_bins.len());
                for &s in &hit_slabs {
                    let acc = &mut slab_accums[s];
                    acc.members.push(idx);
                    acc.n_postings += n_frag;
                    acc.max_frags = acc.max_frags.max(n_frag);
                    acc.lo_b = acc.lo_b.min(c_lo_b);
                    acc.hi_b = acc.hi_b.max(c_hi_b);
                }
            }
        }
        drop(hit_slabs);

        // Pass 2: materialize one slab at a time with in-place CSR shift (no cursor Vec).
        let use_u16_cand = local_cands_use_u16(cand_lo, cand_hi);
        let delta = tol_ppm * 1e-6;
        let inv_one_plus_delta = 1.0 / (1.0 + delta);
        for (s, acc) in slab_accums.into_iter().enumerate() {
            let n = acc.n_postings;
            if n == 0 {
                visit(
                    s,
                    Self::empty(bins.n_bins, tol_ppm, cand_lo, cand_hi, with_intensity, true),
                );
                continue;
            }
            assert!(
                n <= Self::MAX_POSTINGS,
                "a LocalIndex over {n} postings exceeds u32"
            );
            let use_u8_ord = frag_ord_use_u8(acc.max_frags);
            let lo_b = acc.lo_b;
            let span = (acc.hi_b - lo_b) as usize + 1;
            let mut start = vec![0u32; span + 1];
            for &m in &acc.members {
                let mi = m as usize;
                for &b in &kept_bins[kept_frag_off[mi]..kept_frag_off[mi + 1]] {
                    start[(b - lo_b) as usize] += 1;
                }
            }
            prefix_sum_in_place(&mut start, span);
            let (mut post_cand, mut post_mz, mut post_int, mut post_frag) =
                Self::alloc_storage(n, use_u16_cand, with_intensity, true, use_u8_ord);
            for &m in &acc.members {
                let mi = m as usize;
                let c = kept_cands[mi];
                let mut bi = kept_frag_off[mi];
                for (k, gi) in lib.frag_range(c).enumerate() {
                    let b = (kept_bins[bi] - lo_b) as usize;
                    bi += 1;
                    let slot = start[b] as usize;
                    start[b] += 1;
                    match &mut post_cand {
                        LocalCands::U16(v) => v[slot] = (c - cand_lo) as u16,
                        LocalCands::U32(v) => v[slot] = c,
                    }
                    post_mz[slot] = lib.frag_mz[gi];
                    if with_intensity {
                        post_int[slot] = lib.frag_int[gi];
                    }
                    match &mut post_frag {
                        FragOrdinals::None => unreachable!(),
                        FragOrdinals::U8(v) => v[slot] = k as u8,
                        FragOrdinals::U16(v) => v[slot] = k as u16,
                    }
                }
                debug_assert_eq!(bi, kept_frag_off[mi + 1]);
            }
            finish_csr_offsets(&mut start, span);
            drop(acc);
            visit(
                s,
                LocalIndex {
                    n_bins: bins.n_bins,
                    bin0: lo_b as usize,
                    start,
                    post_cand,
                    post_mz,
                    post_int,
                    post_frag,
                    tol_ppm,
                    delta,
                    inv_one_plus_delta,
                    cand_lo,
                    cand_hi,
                    with_intensity,
                    with_ordinals: true,
                },
            );
        }
    }

    /// Collect all slab indexes produced by [`LocalIndex::for_each_rt_slab`].
    pub fn build_rt_slabs(
        spec: LocalIndexSpec<'_>,
        slabs: &[(f64, f64)],
        pad: f64,
        keep: impl FnMut(u32) -> bool,
        cand_rt: impl FnMut(u32) -> (f64, f64),
    ) -> Vec<LocalIndex> {
        let mut out = Vec::with_capacity(slabs.len());
        Self::for_each_rt_slab(spec, slabs, pad, keep, cand_rt, |_s, ix| out.push(ix));
        out
    }

    /// [`LocalIndex::for_each_rt_slab`] driven by a [`LocalWindowFilter`]: combines
    /// `restrict_keep` with the conservative IM pre-filter once per candidate, then bins
    /// and distributes surviving candidates across `slabs` in one pass.
    pub fn for_each_rt_slab_for_windows(
        spec: LocalIndexSpec<'_>,
        slabs: &[(f64, f64)],
        filter: &LocalWindowFilter<'_>,
        mut restrict_keep: impl FnMut(u32) -> bool,
        visit: impl FnMut(usize, LocalIndex),
    ) {
        let win = filter.windows;
        Self::for_each_rt_slab(
            spec,
            slabs,
            filter.pad,
            |c| restrict_keep(c) && filter.admits_im(c),
            |c| win.rt_bounds(c as usize),
            visit,
        );
    }

    /// [`LocalIndex::build_rt_slabs`] driven by a [`LocalWindowFilter`].
    pub fn build_rt_slabs_for_windows(
        spec: LocalIndexSpec<'_>,
        slabs: &[(f64, f64)],
        filter: &LocalWindowFilter<'_>,
        restrict_keep: impl FnMut(u32) -> bool,
    ) -> Vec<LocalIndex> {
        let mut out = Vec::with_capacity(slabs.len());
        Self::for_each_rt_slab_for_windows(spec, slabs, filter, restrict_keep, |_s, ix| {
            out.push(ix)
        });
        out
    }

    /// Postings held (the sub-range's fragment count).
    pub fn len(&self) -> usize {
        self.post_mz.len()
    }

    pub fn is_empty(&self) -> bool {
        self.post_mz.is_empty()
    }

    /// Bytes this index holds, for the memory accounting of its callers.
    pub fn heap_bytes(&self) -> usize {
        self.start.len() * 4
            + self.post_cand.bytes_len()
            + self.post_mz.len() * 4
            + self.post_int.len() * 4
            + self.post_frag.bytes_len()
    }

    /// Candidate range `[cand_lo, cand_hi)` this index was built for.
    #[inline]
    pub fn cand_range(&self) -> (u32, u32) {
        (self.cand_lo, self.cand_hi)
    }

    /// Whether this index holds predicted fragment intensities.
    #[inline]
    pub fn has_payload(&self) -> bool {
        self.with_intensity
    }

    /// Whether this index holds candidate-local fragment ordinals.
    #[inline]
    pub fn has_ordinals(&self) -> bool {
        self.with_ordinals
    }

    #[inline(always)]
    fn bin_posting_range(&self, bin: u32) -> Option<(usize, usize)> {
        if self.start.is_empty() {
            return None;
        }
        let b = (bin as usize).min(self.n_bins - 1);
        let lo_bin = b.saturating_sub(1).max(self.bin0);
        let hi_bin = (b + 1)
            .min(self.n_bins - 1)
            .min(self.bin0 + self.start.len() - 2);
        if hi_bin < lo_bin {
            return None;
        }
        let a = self.start[lo_bin - self.bin0] as usize;
        let z = self.start[hi_bin - self.bin0 + 1] as usize;
        (z > a).then_some((a, z))
    }

    /// Candidate-only probe over this local index with precomputed whole-library `bin`.
    /// Works on both full and payload-free / ordinal-free indexes.
    #[inline]
    pub fn probe_cand_binned<F: FnMut(u32)>(&self, peak_mz: f64, bin: u32, mut f: F) {
        let Some((a, z)) = self.bin_posting_range(bin) else {
            return;
        };
        let Some((mz_lo, mz_hi)) =
            exact_f32_ppm_bounds_pre(peak_mz, self.tol_ppm, self.delta, self.inv_one_plus_delta)
        else {
            return;
        };
        let mzs = &self.post_mz[a..z];
        match &self.post_cand {
            LocalCands::U16(pc) => {
                let cands = &pc[a..z];
                let base = self.cand_lo;
                scan_mz_range(mzs, mz_lo, mz_hi, |i, _| f(base + cands[i] as u32));
            }
            LocalCands::U32(pc) => {
                let cands = &pc[a..z];
                scan_mz_range(mzs, mz_lo, mz_hi, |i, _| f(cands[i]));
            }
        }
    }

    /// Candidate + fragment-ordinal probe over this local index with precomputed
    /// whole-library `bin`. Requires [`LocalIndex::has_ordinals`].
    #[inline]
    pub fn probe_cand_frag_binned<F: FnMut(u32, u16)>(&self, peak_mz: f64, bin: u32, mut f: F) {
        assert!(
            self.with_ordinals,
            "probe_cand_frag_binned hands out fragment ordinals, which an ordinal-free \
             LocalIndex does not hold"
        );
        let Some((a, z)) = self.bin_posting_range(bin) else {
            return;
        };
        let Some((mz_lo, mz_hi)) =
            exact_f32_ppm_bounds_pre(peak_mz, self.tol_ppm, self.delta, self.inv_one_plus_delta)
        else {
            return;
        };
        let mzs = &self.post_mz[a..z];
        let base = self.cand_lo;
        match (&self.post_cand, &self.post_frag) {
            (LocalCands::U16(pc), FragOrdinals::U8(pf)) => {
                let (cands, frags) = (&pc[a..z], &pf[a..z]);
                scan_mz_range(mzs, mz_lo, mz_hi, |i, _| {
                    f(base + cands[i] as u32, frags[i] as u16)
                });
            }
            (LocalCands::U16(pc), FragOrdinals::U16(pf)) => {
                let (cands, frags) = (&pc[a..z], &pf[a..z]);
                scan_mz_range(mzs, mz_lo, mz_hi, |i, _| {
                    f(base + cands[i] as u32, frags[i])
                });
            }
            (LocalCands::U32(pc), FragOrdinals::U8(pf)) => {
                let (cands, frags) = (&pc[a..z], &pf[a..z]);
                scan_mz_range(mzs, mz_lo, mz_hi, |i, _| f(cands[i], frags[i] as u16));
            }
            (LocalCands::U32(pc), FragOrdinals::U16(pf)) => {
                let (cands, frags) = (&pc[a..z], &pf[a..z]);
                scan_mz_range(mzs, mz_lo, mz_hi, |i, _| f(cands[i], frags[i]));
            }
            (_, FragOrdinals::None) => {
                unreachable!("with_ordinals verified before probe_cand_frag_binned")
            }
        }
    }
}

/// Implemented on a shared reference: the probe reads the index only, so the tasks of
/// several windows over one candidate range can probe one index at once.
impl BinnedProbe for &LocalIndex {
    /// [`FragIndex::probe_peak_win_binned`] over the sub-range: bins `bin - 1 ..= bin + 1`
    /// clamped to the whole-library geometry, each bin's postings in index order, every
    /// posting verified with the exact ULP-adjusted `f32` tolerance interval.
    #[inline]
    fn probe_binned<F: FnMut(u32, f64, f32, u16)>(&mut self, peak_mz: f64, bin: u32, mut f: F) {
        assert!(
            self.with_ordinals,
            "BinnedProbe::probe_binned hands out fragment ordinals, which an ordinal-free \
             LocalIndex does not hold"
        );
        let Some((a, z)) = self.bin_posting_range(bin) else {
            return;
        };
        let Some((mz_lo, mz_hi)) =
            exact_f32_ppm_bounds_pre(peak_mz, self.tol_ppm, self.delta, self.inv_one_plus_delta)
        else {
            return;
        };
        let mzs = &self.post_mz[a..z];
        let base = self.cand_lo;
        if self.post_int.is_empty() {
            match (&self.post_cand, &self.post_frag) {
                (LocalCands::U16(pc), FragOrdinals::U8(pf)) => {
                    let (cands, frags) = (&pc[a..z], &pf[a..z]);
                    scan_mz_range(mzs, mz_lo, mz_hi, |i, mz| {
                        f(base + cands[i] as u32, mz as f64, 0.0, frags[i] as u16)
                    });
                }
                (LocalCands::U16(pc), FragOrdinals::U16(pf)) => {
                    let (cands, frags) = (&pc[a..z], &pf[a..z]);
                    scan_mz_range(mzs, mz_lo, mz_hi, |i, mz| {
                        f(base + cands[i] as u32, mz as f64, 0.0, frags[i])
                    });
                }
                (LocalCands::U32(pc), FragOrdinals::U8(pf)) => {
                    let (cands, frags) = (&pc[a..z], &pf[a..z]);
                    scan_mz_range(mzs, mz_lo, mz_hi, |i, mz| {
                        f(cands[i], mz as f64, 0.0, frags[i] as u16)
                    });
                }
                (LocalCands::U32(pc), FragOrdinals::U16(pf)) => {
                    let (cands, frags) = (&pc[a..z], &pf[a..z]);
                    scan_mz_range(mzs, mz_lo, mz_hi, |i, mz| {
                        f(cands[i], mz as f64, 0.0, frags[i])
                    });
                }
                (_, FragOrdinals::None) => unreachable!("with_ordinals verified"),
            }
            return;
        }
        let ints = &self.post_int[a..z];
        match (&self.post_cand, &self.post_frag) {
            (LocalCands::U16(pc), FragOrdinals::U8(pf)) => {
                let (cands, frags) = (&pc[a..z], &pf[a..z]);
                scan_mz_range(mzs, mz_lo, mz_hi, |i, mz| {
                    f(base + cands[i] as u32, mz as f64, ints[i], frags[i] as u16)
                });
            }
            (LocalCands::U16(pc), FragOrdinals::U16(pf)) => {
                let (cands, frags) = (&pc[a..z], &pf[a..z]);
                scan_mz_range(mzs, mz_lo, mz_hi, |i, mz| {
                    f(base + cands[i] as u32, mz as f64, ints[i], frags[i])
                });
            }
            (LocalCands::U32(pc), FragOrdinals::U8(pf)) => {
                let (cands, frags) = (&pc[a..z], &pf[a..z]);
                scan_mz_range(mzs, mz_lo, mz_hi, |i, mz| {
                    f(cands[i], mz as f64, ints[i], frags[i] as u16)
                });
            }
            (LocalCands::U32(pc), FragOrdinals::U16(pf)) => {
                let (cands, frags) = (&pc[a..z], &pf[a..z]);
                scan_mz_range(mzs, mz_lo, mz_hi, |i, mz| {
                    f(cands[i], mz as f64, ints[i], frags[i])
                });
            }
            (_, FragOrdinals::None) => unreachable!("with_ordinals verified"),
        }
    }
}

/// Epoch-stamped dense accumulator for the seed's fused `(count, obs_sum)` semiring
/// (docs/06_predict_frag_index_matchers.md). `obs_sum` sums the OBSERVED peak
/// intensity per matched posting (predicted intensity deliberately dropped,
/// reproducing the seed's existing `_pi` discard); `count` is the per-posting match
/// count. Reused across all scans of a block; the accumulator is reset lazily via
/// `epoch`, so only touched candidates are ever written or read.
///
/// Array-of-structs: a candidate's stamp, count and observed sum sit in one 16-byte slot,
/// so a matched posting updates one cache line instead of three (the three arrays used to
/// be separate, and in a dense window the posting stream reaches slots at random). Also
/// kept, beside the first-touch list: the QUALIFIED list, the candidates whose count has
/// reached the caller's `min_count`, appended at the moment they reach it, so a scan's
/// scoring walks only the candidates it can report instead of filtering every candidate
/// the scan touched.
pub struct SeedScratch {
    slots: Vec<SeedSlot>,
    touched: Vec<u32>,
    qualified: Vec<u32>,
    /// Count at which a candidate enters `qualified` (at least 1).
    min_count: u32,
    epoch: u32,
    /// `candidate_id` that maps to slot 0. The arrays are indexed WINDOW-RELATIVE, so
    /// they only need to span the widest isolation window rather than the whole library:
    /// sized by `n_cand` they cost 16 B x n_cand PER rayon worker (877 MB per worker on
    /// the profiled 54.8M-candidate library), almost all of it never touched because a
    /// worker only ever sees candidates inside one window.
    base: u32,
    /// `(candidate, fragment ordinal, peak intensity)` hits of the current scan, for
    /// [`SeedScratch::accumulate_count_once`] and its windowed/local siblings. Empty and
    /// unallocated otherwise.
    hits: Vec<(u32, u16, f32)>,
    /// Reusable precomputed bin buffer for the windowed and local `accumulate_*` entry points.
    peak_bins: Vec<u32>,
}

/// One candidate's accumulator slot (16 bytes).
#[derive(Clone, Copy, Default)]
struct SeedSlot {
    /// Epoch of the scan that last touched it; 0 is never a live epoch.
    stamp: u32,
    count: u32,
    obs_sum: f64,
}

impl SeedScratch {
    /// `cap` is the expected maximum candidate-window width, not the library size.
    /// Passing a smaller value is safe: the arrays grow on demand. The qualified list
    /// holds every touched candidate (a `min_count` of 1).
    pub fn new(cap: usize) -> SeedScratch {
        SeedScratch::with_min_count(cap, 1)
    }

    /// As [`SeedScratch::new`], with the count at which a candidate is QUALIFIED
    /// ([`SeedScratch::qualified`]): the seed's `min_matched_peaks`. Zero behaves as one,
    /// since every touched candidate has matched at least once.
    pub fn with_min_count(cap: usize, min_count: usize) -> SeedScratch {
        SeedScratch {
            slots: vec![SeedSlot::default(); cap],
            touched: Vec::new(),
            qualified: Vec::new(),
            min_count: u32::try_from(min_count).unwrap_or(u32::MAX).max(1),
            epoch: 0,
            base: 0,
            hits: Vec::new(),
            peak_bins: Vec::new(),
        }
    }

    /// Ensure the window-relative slots span `width`.
    fn ensure(&mut self, width: usize) {
        if self.slots.len() < width {
            // New slots must not appear stamped for the current epoch.
            self.slots.resize(width, SeedSlot::default());
        }
    }

    #[inline]
    fn advance_epoch(&mut self) {
        match self.epoch.checked_add(1) {
            Some(next) => self.epoch = next,
            None => {
                for s in &mut self.slots {
                    s.stamp = 0;
                }
                self.epoch = 1;
            }
        }
    }

    #[inline]
    fn begin_scan(&mut self, cand_lo: u32, cand_hi: u32) {
        self.advance_epoch();
        self.touched.clear();
        self.qualified.clear();
        // Index relative to this window's first candidate.
        self.base = cand_lo;
        self.ensure((cand_hi.saturating_sub(cand_lo)) as usize + 1);
    }

    fn reduce_count_once_hits(&mut self) {
        let (epoch, base, min_count) = (self.epoch, self.base, self.min_count);
        let SeedScratch {
            slots,
            touched,
            qualified,
            hits,
            ..
        } = self;
        hits.sort_unstable_by_key(|h| (h.0, h.1));
        let mut i = 0;
        while i < hits.len() {
            let (cid, frag, mut top) = hits[i];
            i += 1;
            while i < hits.len() && hits[i].0 == cid && hits[i].1 == frag {
                top = top.max(hits[i].2);
                i += 1;
            }
            let s = &mut slots[(cid - base) as usize];
            if s.stamp != epoch {
                *s = SeedSlot {
                    stamp: epoch,
                    count: 0,
                    obs_sum: 0.0,
                };
                touched.push(cid);
            }
            s.count += 1;
            s.obs_sum += top as f64;
            if s.count == min_count {
                qualified.push(cid);
            }
        }
        hits.clear();
        if hits.capacity() > HITS_RETAIN_CAP {
            hits.shrink_to(HITS_RETAIN_CAP);
        }
    }

    fn reduce_count_once_hits_qualified(&mut self, prefiltered: bool) {
        let (epoch, base, min_count) = (self.epoch, self.base, self.min_count);
        let SeedScratch {
            slots,
            qualified,
            hits,
            ..
        } = self;
        if prefiltered {
            hits.retain(|h| slots[(h.0 - base) as usize].count >= min_count);
        }
        if hits.is_empty() {
            hits.clear();
            if hits.capacity() > HITS_RETAIN_CAP {
                hits.shrink_to(HITS_RETAIN_CAP);
            }
            return;
        }
        hits.sort_unstable_by_key(|h| (h.0, h.1));
        let mut i = 0;
        while i < hits.len() {
            let cid = hits[i].0;
            let mut distinct = 0u32;
            let mut obs_sum = 0.0f64;
            while i < hits.len() && hits[i].0 == cid {
                let frag = hits[i].1;
                let mut top = hits[i].2;
                i += 1;
                while i < hits.len() && hits[i].0 == cid && hits[i].1 == frag {
                    top = top.max(hits[i].2);
                    i += 1;
                }
                distinct += 1;
                obs_sum += top as f64;
            }
            if distinct >= min_count {
                slots[(cid - base) as usize] = SeedSlot {
                    stamp: epoch,
                    count: distinct,
                    obs_sum,
                };
                qualified.push(cid);
            }
        }
        hits.clear();
        if hits.capacity() > HITS_RETAIN_CAP {
            hits.shrink_to(HITS_RETAIN_CAP);
        }
    }

    /// Accumulate one scan's peaks over the candidate window. Peaks must already be
    /// in the caller's fixed order (e.g. m/z ascending, or the top-N re-sorted
    /// order) so `obs_sum` is summed deterministically. After the call, `touched()`
    /// lists the hit candidates, `qualified()` those among them that reached the minimum
    /// count, and `count`/`obs_sum` hold their values.
    pub fn accumulate(
        &mut self,
        idx: &FragIndex,
        peaks: &[(f64, f32)],
        cand_lo: u32,
        cand_hi: u32,
    ) {
        self.begin_scan(cand_lo, cand_hi);
        let (epoch, base, min_count) = (self.epoch, self.base, self.min_count);
        let SeedScratch {
            slots,
            touched,
            qualified,
            ..
        } = self;
        for &(mz, inten) in peaks {
            idx.probe_peak_cand(mz, cand_lo, cand_hi, |cid| {
                let s = &mut slots[(cid - base) as usize];
                if s.stamp != epoch {
                    *s = SeedSlot {
                        stamp: epoch,
                        count: 0,
                        obs_sum: 0.0,
                    };
                    touched.push(cid);
                }
                s.count += 1;
                s.obs_sum += inten as f64;
                if s.count == min_count {
                    qualified.push(cid);
                }
            });
        }
    }

    /// [`SeedScratch::accumulate`] using a reusable [`WindowNarrow`] cache and precomputed
    /// peak bins (lifting `ln()` off the probe dependency chain).
    pub fn accumulate_win(&mut self, idx: &FragIndex, nw: &mut WindowNarrow, peaks: &[(f64, f32)]) {
        let (cand_lo, cand_hi) = nw.cand_range();
        self.begin_scan(cand_lo, cand_hi);
        self.peak_bins.clear();
        self.peak_bins
            .extend(peaks.iter().map(|&(mz, _)| idx.bin_of(mz)));
        let (epoch, base, min_count) = (self.epoch, self.base, self.min_count);
        let SeedScratch {
            slots,
            touched,
            qualified,
            peak_bins,
            ..
        } = self;
        for (&(mz, inten), &bin) in peaks.iter().zip(peak_bins.iter()) {
            idx.probe_peak_cand_win_binned(nw, mz, bin, |cid| {
                let s = &mut slots[(cid - base) as usize];
                if s.stamp != epoch {
                    *s = SeedSlot {
                        stamp: epoch,
                        count: 0,
                        obs_sum: 0.0,
                    };
                    touched.push(cid);
                }
                s.count += 1;
                s.obs_sum += inten as f64;
                if s.count == min_count {
                    qualified.push(cid);
                }
            });
        }
    }

    /// [`SeedScratch::accumulate_win`] verified at an explicit `tol_ppm` against an
    /// existing `FragIndex` (zero duplicate index allocation).
    pub fn accumulate_win_tol(
        &mut self,
        idx: &FragIndex,
        nw: &mut WindowNarrow,
        peaks: &[(f64, f32)],
        tol_ppm: f64,
    ) {
        let (cand_lo, cand_hi) = nw.cand_range();
        self.begin_scan(cand_lo, cand_hi);
        let delta = tol_ppm * 1e-6;
        let inv_one_plus_delta = 1.0 / (1.0 + delta);
        let (epoch, base, min_count) = (self.epoch, self.base, self.min_count);
        let SeedScratch {
            slots,
            touched,
            qualified,
            ..
        } = self;
        for &(mz, inten) in peaks {
            idx.probe_peak_cand_win_tol(nw, mz, tol_ppm, delta, inv_one_plus_delta, |cid| {
                let s = &mut slots[(cid - base) as usize];
                if s.stamp != epoch {
                    *s = SeedSlot {
                        stamp: epoch,
                        count: 0,
                        obs_sum: 0.0,
                    };
                    touched.push(cid);
                }
                s.count += 1;
                s.obs_sum += inten as f64;
                if s.count == min_count {
                    qualified.push(cid);
                }
            });
        }
    }

    /// [`SeedScratch::accumulate`] over a [`LocalIndex`] (such as a payload-free,
    /// ordinal-free index from [`LocalIndex::build_seed`]) with precomputed peak bins.
    pub fn accumulate_local(&mut self, local: &LocalIndex, bins: &LogBins, peaks: &[(f64, f32)]) {
        assert_eq!(
            bins.n_bins, local.n_bins,
            "LogBins has {} bins, LocalIndex was built for {}",
            bins.n_bins, local.n_bins
        );
        let (cand_lo, cand_hi) = local.cand_range();
        self.begin_scan(cand_lo, cand_hi);
        self.peak_bins.clear();
        self.peak_bins
            .extend(peaks.iter().map(|&(mz, _)| bins.bin(mz) as u32));
        let (epoch, base, min_count) = (self.epoch, self.base, self.min_count);
        let SeedScratch {
            slots,
            touched,
            qualified,
            peak_bins,
            ..
        } = self;
        for (&(mz, inten), &bin) in peaks.iter().zip(peak_bins.iter()) {
            local.probe_cand_binned(mz, bin, |cid| {
                let s = &mut slots[(cid - base) as usize];
                if s.stamp != epoch {
                    *s = SeedSlot {
                        stamp: epoch,
                        count: 0,
                        obs_sum: 0.0,
                    };
                    touched.push(cid);
                }
                s.count += 1;
                s.obs_sum += inten as f64;
                if s.count == min_count {
                    qualified.push(cid);
                }
            });
        }
    }

    /// [`SeedScratch::accumulate`] with each predicted fragment of a candidate counted at
    /// most once per scan, with the intensity of its most intense matching peak, instead of
    /// once per matching peak (`search_seed.count_fragments_once`). Two peaks at one m/z (the
    /// mobility pieces of one fragment ion in a diaPASEF slot spectrum) then count as one
    /// fragment in the hyperscore's `ln(matched!)`. The index must carry the fragment
    /// ordinals ([`FragIndex::has_ordinals`]).
    ///
    /// The hits of the scan are collected, sorted by (candidate, fragment) and reduced to
    /// one maximum per pair, and the maxima are added in that order, so `obs_sum` does not
    /// depend on the peak order and `touched` comes out in candidate order. With no fragment
    /// matched twice, the counts and the qualified set are those of
    /// [`SeedScratch::accumulate`].
    pub fn accumulate_count_once(
        &mut self,
        idx: &FragIndex,
        peaks: &[(f64, f32)],
        cand_lo: u32,
        cand_hi: u32,
    ) {
        self.begin_scan(cand_lo, cand_hi);
        self.hits.clear();
        let SeedScratch { hits, .. } = self;
        for &(mz, inten) in peaks {
            idx.probe_peak_cand_frag(mz, cand_lo, cand_hi, |cid, pfrag| {
                hits.push((cid, pfrag, inten));
            });
        }
        self.reduce_count_once_hits();
    }

    /// [`SeedScratch::accumulate_count_once`] using a reusable [`WindowNarrow`] cache and
    /// precomputed peak bins.
    pub fn accumulate_count_once_win(
        &mut self,
        idx: &FragIndex,
        nw: &mut WindowNarrow,
        peaks: &[(f64, f32)],
    ) {
        assert!(
            idx.has_ordinals(),
            "accumulate_count_once_win needs fragment ordinals, which an m/z-only index does \
             not hold (build it with FragIndex::build_mz_only_with_ordinals)"
        );
        let (cand_lo, cand_hi) = nw.cand_range();
        self.begin_scan(cand_lo, cand_hi);
        self.hits.clear();
        self.peak_bins.clear();
        self.peak_bins
            .extend(peaks.iter().map(|&(mz, _)| idx.bin_of(mz)));
        let SeedScratch {
            hits, peak_bins, ..
        } = self;
        for (&(mz, inten), &bin) in peaks.iter().zip(peak_bins.iter()) {
            idx.probe_peak_cand_frag_win_binned(nw, mz, bin, |cid, pfrag| {
                hits.push((cid, pfrag, inten));
            });
        }
        self.reduce_count_once_hits();
    }

    /// [`SeedScratch::accumulate_count_once`] over an ordinal-bearing [`LocalIndex`]
    /// (such as [`LocalIndex::build_seed`] with `with_ordinals = true`) with precomputed
    /// peak bins.
    pub fn accumulate_count_once_local(
        &mut self,
        local: &LocalIndex,
        bins: &LogBins,
        peaks: &[(f64, f32)],
    ) {
        assert!(
            local.has_ordinals(),
            "accumulate_count_once_local needs fragment ordinals, which an ordinal-free \
             LocalIndex does not hold"
        );
        assert_eq!(
            bins.n_bins, local.n_bins,
            "LogBins has {} bins, LocalIndex was built for {}",
            bins.n_bins, local.n_bins
        );
        let (cand_lo, cand_hi) = local.cand_range();
        self.begin_scan(cand_lo, cand_hi);
        self.hits.clear();
        self.peak_bins.clear();
        self.peak_bins
            .extend(peaks.iter().map(|&(mz, _)| bins.bin(mz) as u32));
        let SeedScratch {
            hits, peak_bins, ..
        } = self;
        for (&(mz, inten), &bin) in peaks.iter().zip(peak_bins.iter()) {
            local.probe_cand_frag_binned(mz, bin, |cid, pfrag| {
                hits.push((cid, pfrag, inten));
            });
        }
        self.reduce_count_once_hits();
    }

    /// Pre-filtered [`SeedScratch::accumulate_count_once`]: counts raw hits per candidate
    /// when `min_count > 1` and discards candidates with `raw_hits < min_count` before
    /// sorting. Leaves `touched()` empty; `qualified()`, `count(c)`, and `obs_sum(c)` for
    /// `c in qualified()` are bit-identical to [`SeedScratch::accumulate_count_once`].
    pub fn accumulate_count_once_qualified(
        &mut self,
        idx: &FragIndex,
        peaks: &[(f64, f32)],
        cand_lo: u32,
        cand_hi: u32,
    ) {
        assert!(
            idx.has_ordinals(),
            "accumulate_count_once_qualified needs fragment ordinals, which an m/z-only index \
             does not hold (build it with FragIndex::build_mz_only_with_ordinals)"
        );
        self.begin_scan(cand_lo, cand_hi);
        self.hits.clear();
        let (epoch, base, prefilter) = (self.epoch, self.base, self.min_count > 1);
        let SeedScratch { slots, hits, .. } = self;
        if prefilter {
            for &(mz, inten) in peaks {
                idx.probe_peak_cand_frag(mz, cand_lo, cand_hi, |cid, pfrag| {
                    let s = &mut slots[(cid - base) as usize];
                    if s.stamp != epoch {
                        s.stamp = epoch;
                        s.count = 1;
                    } else {
                        s.count = s.count.saturating_add(1);
                    }
                    hits.push((cid, pfrag, inten));
                });
            }
        } else {
            for &(mz, inten) in peaks {
                idx.probe_peak_cand_frag(mz, cand_lo, cand_hi, |cid, pfrag| {
                    hits.push((cid, pfrag, inten));
                });
            }
        }
        self.reduce_count_once_hits_qualified(prefilter);
    }

    /// Pre-filtered [`SeedScratch::accumulate_count_once_win`]. Leaves `touched()` empty;
    /// `qualified()`, `count(c)`, and `obs_sum(c)` for `c in qualified()` are bit-identical
    /// to [`SeedScratch::accumulate_count_once_win`].
    pub fn accumulate_count_once_win_qualified(
        &mut self,
        idx: &FragIndex,
        nw: &mut WindowNarrow,
        peaks: &[(f64, f32)],
    ) {
        assert!(
            idx.has_ordinals(),
            "accumulate_count_once_win_qualified needs fragment ordinals, which an m/z-only \
             index does not hold (build it with FragIndex::build_mz_only_with_ordinals)"
        );
        let (cand_lo, cand_hi) = nw.cand_range();
        self.begin_scan(cand_lo, cand_hi);
        self.hits.clear();
        self.peak_bins.clear();
        self.peak_bins
            .extend(peaks.iter().map(|&(mz, _)| idx.bin_of(mz)));
        let (epoch, base, prefilter) = (self.epoch, self.base, self.min_count > 1);
        let SeedScratch {
            slots,
            hits,
            peak_bins,
            ..
        } = self;
        if prefilter {
            for (&(mz, inten), &bin) in peaks.iter().zip(peak_bins.iter()) {
                idx.probe_peak_cand_frag_win_binned(nw, mz, bin, |cid, pfrag| {
                    let s = &mut slots[(cid - base) as usize];
                    if s.stamp != epoch {
                        s.stamp = epoch;
                        s.count = 1;
                    } else {
                        s.count = s.count.saturating_add(1);
                    }
                    hits.push((cid, pfrag, inten));
                });
            }
        } else {
            for (&(mz, inten), &bin) in peaks.iter().zip(peak_bins.iter()) {
                idx.probe_peak_cand_frag_win_binned(nw, mz, bin, |cid, pfrag| {
                    hits.push((cid, pfrag, inten));
                });
            }
        }
        self.reduce_count_once_hits_qualified(prefilter);
    }

    /// [`SeedScratch::accumulate_count_once_win_qualified`] verified at an explicit
    /// `tol_ppm` against an existing ordinal-bearing `FragIndex`.
    pub fn accumulate_count_once_win_qualified_tol(
        &mut self,
        idx: &FragIndex,
        nw: &mut WindowNarrow,
        peaks: &[(f64, f32)],
        tol_ppm: f64,
    ) {
        assert!(
            idx.has_ordinals(),
            "accumulate_count_once_win_qualified_tol needs fragment ordinals, which an m/z-only \
             index does not hold (build it with FragIndex::build_mz_only_with_ordinals)"
        );
        let (cand_lo, cand_hi) = nw.cand_range();
        self.begin_scan(cand_lo, cand_hi);
        self.hits.clear();
        let delta = tol_ppm * 1e-6;
        let inv_one_plus_delta = 1.0 / (1.0 + delta);
        let (epoch, base, prefilter) = (self.epoch, self.base, self.min_count > 1);
        let SeedScratch { slots, hits, .. } = self;
        if prefilter {
            for &(mz, inten) in peaks {
                idx.probe_peak_cand_frag_win_tol(
                    nw,
                    mz,
                    tol_ppm,
                    delta,
                    inv_one_plus_delta,
                    |cid, pfrag| {
                        let s = &mut slots[(cid - base) as usize];
                        if s.stamp != epoch {
                            s.stamp = epoch;
                            s.count = 1;
                        } else {
                            s.count = s.count.saturating_add(1);
                        }
                        hits.push((cid, pfrag, inten));
                    },
                );
            }
        } else {
            for &(mz, inten) in peaks {
                idx.probe_peak_cand_frag_win_tol(
                    nw,
                    mz,
                    tol_ppm,
                    delta,
                    inv_one_plus_delta,
                    |cid, pfrag| {
                        hits.push((cid, pfrag, inten));
                    },
                );
            }
        }
        self.reduce_count_once_hits_qualified(prefilter);
    }

    /// Pre-filtered [`SeedScratch::accumulate_count_once_local`]. Leaves `touched()` empty;
    /// `qualified()`, `count(c)`, and `obs_sum(c)` for `c in qualified()` are bit-identical
    /// to [`SeedScratch::accumulate_count_once_local`].
    pub fn accumulate_count_once_local_qualified(
        &mut self,
        local: &LocalIndex,
        bins: &LogBins,
        peaks: &[(f64, f32)],
    ) {
        assert!(
            local.has_ordinals(),
            "accumulate_count_once_local_qualified needs fragment ordinals, which an ordinal-free \
             LocalIndex does not hold"
        );
        assert_eq!(
            bins.n_bins, local.n_bins,
            "LogBins has {} bins, LocalIndex was built for {}",
            bins.n_bins, local.n_bins
        );
        let (cand_lo, cand_hi) = local.cand_range();
        self.begin_scan(cand_lo, cand_hi);
        self.hits.clear();
        self.peak_bins.clear();
        self.peak_bins
            .extend(peaks.iter().map(|&(mz, _)| bins.bin(mz) as u32));
        let (epoch, base, prefilter) = (self.epoch, self.base, self.min_count > 1);
        let SeedScratch {
            slots,
            hits,
            peak_bins,
            ..
        } = self;
        if prefilter {
            for (&(mz, inten), &bin) in peaks.iter().zip(peak_bins.iter()) {
                local.probe_cand_frag_binned(mz, bin, |cid, pfrag| {
                    let s = &mut slots[(cid - base) as usize];
                    if s.stamp != epoch {
                        s.stamp = epoch;
                        s.count = 1;
                    } else {
                        s.count = s.count.saturating_add(1);
                    }
                    hits.push((cid, pfrag, inten));
                });
            }
        } else {
            for (&(mz, inten), &bin) in peaks.iter().zip(peak_bins.iter()) {
                local.probe_cand_frag_binned(mz, bin, |cid, pfrag| {
                    hits.push((cid, pfrag, inten));
                });
            }
        }
        self.reduce_count_once_hits_qualified(prefilter);
    }

    /// Candidates hit in the last `accumulate`, in first-touch (probe) order (candidate
    /// order after [`SeedScratch::accumulate_count_once`]).
    /// Callers that need determinism across a float reduction sort this first.
    pub fn touched(&self) -> &[u32] {
        &self.touched
    }

    /// Candidates of the last `accumulate` whose count reached the minimum count, in the
    /// order they reached it: exactly the touched candidates with `count >= min_count`,
    /// in a different order, so a caller that sorts them (the seed sorts by score, then
    /// candidate id) gets the list it got by filtering `touched`.
    pub fn qualified(&self) -> &[u32] {
        &self.qualified
    }

    /// Valid only for candidate ids from the most recent [`SeedScratch::accumulate`]
    /// window (which is what [`SeedScratch::touched`] returns).
    #[inline]
    pub fn count(&self, cid: u32) -> u32 {
        self.slots[(cid - self.base) as usize].count
    }

    /// See [`SeedScratch::count`] for the validity window.
    #[inline]
    pub fn obs_sum(&self, cid: u32) -> f64 {
        self.slots[(cid - self.base) as usize].obs_sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::{Candidate, Library};
    use crate::matchers::naive;

    /// Score one scan under both the Count and Dot semirings
    /// (docs/06_predict_frag_index_matchers.md), returning `(candidate_id, count, dot)`
    /// for every touched candidate: the fragindex side of the equivalence gate against
    /// `naive`. Dot = sum over matched postings of `predicted_intensity * peak_intensity`
    /// (both widened to f64).
    fn score_scan_count_dot(
        idx: &FragIndex,
        peaks: &[(f64, f32)],
        cand_lo: u32,
        cand_hi: u32,
    ) -> Vec<(u32, u32, f64)> {
        use std::collections::HashMap;
        let mut acc: HashMap<u32, (u32, f64)> = HashMap::new();
        for &(mz, inten) in peaks {
            idx.probe_peak(mz, cand_lo, cand_hi, |cid, _pmz, pint, _pfrag| {
                let e = acc.entry(cid).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += pint as f64 * inten as f64;
            });
        }
        let mut out: Vec<(u32, u32, f64)> = acc.into_iter().map(|(c, (n, d))| (c, n, d)).collect();
        out.sort_by_key(|r| r.0);
        out
    }

    /// Build a tiny in-memory Library from per-candidate (fragments, precursor_mz).
    /// precursor_mz values must be passed ascending (candidate_range precondition).
    fn lib_from(cands: &[(Vec<(f64, f32)>, f64)]) -> Library {
        let mut frag_mz = Vec::new();
        let mut frag_int = Vec::new();
        let mut frag_name_id: Vec<u16> = Vec::new();
        let mut cs = Vec::new();
        for (i, (frags, pmz)) in cands.iter().enumerate() {
            let start = frag_mz.len();
            for &(mz, int) in frags {
                // the library stores fragment m/z as f32
                frag_mz.push(mz as f32);
                frag_int.push(int);
                frag_name_id.push(0);
            }
            cs.push(Candidate {
                candidate_id: i as u32,
                base_peptide_id: i as u32,
                peptidoform: String::new(),
                charge: 2,
                precursor_mz: *pmz,
                predicted_irt: 0.0,
                is_decoy: false,
                protein: String::new(),
                frag_start: start,
                n_frag: frags.len(),
            });
        }
        Library::from_candidates(cs, frag_mz, frag_int, frag_name_id, vec!["f".to_string()])
    }

    #[test]
    fn probe_peak_win_matches_probe_peak_callback_for_callback() {
        // The cached probe must be a drop-in: same postings, same order, same values,
        // including on repeat probes (which is where the cache is actually exercised)
        // and on empty / out-of-window bins.
        let tol = 20.0;
        let mut cands: Vec<(Vec<(f64, f32)>, f64)> = Vec::new();
        let mut pmz = 400.0f64;
        for i in 0..40 {
            let base = 300.0 + (i as f64) * 17.3;
            cands.push((
                vec![
                    (base, 1.0 + i as f32),
                    (base + 0.0004, 0.5),  // same bin as `base`
                    (base * 1.00001, 0.7), // adjacent bin
                    (900.0 + i as f64, 0.3),
                ],
                pmz,
            ));
            pmz += 3.0;
        }
        let lib = lib_from(&cands);
        let idx = FragIndex::build(&lib, tol);

        for &(win_lo, win_hi) in &[(400.0, 520.0), (0.0, 1e9), (401.5, 402.5), (1e9, 2e9)] {
            let (lo, hi) = idx.candidate_range(win_lo, win_hi);
            let mut nw = idx.window_narrow(lo, hi);
            // Two passes over the same peaks: pass 2 reads the filled cache.
            for _pass in 0..2 {
                let mut probes: Vec<f64> = Vec::new();
                for i in 0..40 {
                    let base = 300.0 + (i as f64) * 17.3;
                    probes.push(base);
                    probes.push(base * (1.0 + tol * 1e-6 * 0.98)); // just inside tol
                    probes.push(base * (1.0 + tol * 1e-6 * 4.0)); // outside tol
                    probes.push(900.0 + i as f64);
                }
                probes.push(50.0); // below the indexed range
                probes.push(5000.0); // above it
                for &q in &probes {
                    let mut a: Vec<(u32, u64, u32, u16)> = Vec::new();
                    idx.probe_peak(q, lo, hi, |c, m, it, fr| {
                        a.push((c, m.to_bits(), it.to_bits(), fr))
                    });
                    let mut b: Vec<(u32, u64, u32, u16)> = Vec::new();
                    idx.probe_peak_win(&mut nw, q, |c, m, it, fr| {
                        b.push((c, m.to_bits(), it.to_bits(), fr))
                    });
                    assert_eq!(
                        a, b,
                        "cached probe diverged at q={q} window=({win_lo},{win_hi})"
                    );
                    // The precomputed-bin entry point must be the same drop-in: same
                    // postings, same order, same bits, whenever `bin` came from `bin_of`.
                    let mut c: Vec<(u32, u64, u32, u16)> = Vec::new();
                    idx.probe_peak_win_binned(&mut nw, q, idx.bin_of(q), |c_, m, it, fr| {
                        c.push((c_, m.to_bits(), it.to_bits(), fr))
                    });
                    assert_eq!(
                        a, c,
                        "binned probe diverged at q={q} window=({win_lo},{win_hi})"
                    );
                }
            }
        }
    }

    /// `bin_of` is the bin the probe would have computed, for every m/z including the
    /// ones the geometry clamps (at or below `mz_min`, above `mz_max`, zero, negative).
    ///
    /// A modest test, and it was once described here as the one the whole contract
    /// rests on, which it is not: `bin_of` is `self.bins.bin(mz) as u32`, so this can
    /// only fail on a `u32` truncation, which needs more than 2^32 bins (there are
    /// about 115k at 20 ppm over 200-2000). What it does pin is that the cast is the
    /// only thing between the two and that the clamped edges agree. The equality that
    /// matters -- that the bin handed to `probe_peak_win_binned` belongs to the m/z
    /// handed with it -- is structural at the only call site: extract computes both in
    /// one expression into one scratch entry and reads both out of it.
    #[test]
    fn bin_of_is_the_bin_the_probe_uses() {
        let tol = 20.0;
        let lib = lib_from(&[
            (vec![(300.0, 1.0), (900.0, 1.0)], 400.0),
            (vec![(1800.0, 1.0)], 500.0),
        ]);
        let idx = FragIndex::build(&lib, tol);
        // A peak the probe finds nothing for still has to agree, because extract buffers
        // the bin for every peak of the scan, hit or not.
        let mut mz = 1.0f64;
        while mz < 5000.0 {
            assert_eq!(
                idx.bin_of(mz) as usize,
                idx.bins.bin(mz),
                "bin_of disagrees with the probe's own binning at {mz}"
            );
            mz *= 1.013;
        }
        for &q in &[0.0f64, -1.0, f64::MIN_POSITIVE, 1e12] {
            assert_eq!(idx.bin_of(q) as usize, idx.bins.bin(q), "edge m/z {q}");
        }
    }

    /// A bin past the top of the geometry is clamped rather than indexing out of
    /// bounds. `bin_of` can never produce one, so this pins the defensive clamp that
    /// keeps the public entry point total for a caller that hands over a stale bin.
    #[test]
    fn a_bin_past_the_top_is_clamped_not_a_panic() {
        let tol = 20.0;
        // The indexed range has to be wide, or the clamped top bin is still the peak's.
        let lib = lib_from(&[(vec![(700.0, 1.0)], 400.0), (vec![(1800.0, 1.0)], 500.0)]);
        let idx = FragIndex::build(&lib, tol);
        let mut nw = idx.window_narrow(0, 2);
        let mut n = 0usize;
        idx.probe_peak_win_binned(&mut nw, 700.0, u32::MAX, |_, _, _, _| n += 1);
        // Wrong bin, so the match is missed -- but nothing panics, and the correct bin
        // still finds it.
        assert_eq!(
            n, 0,
            "a bogus bin probes the top of the index, not the peak"
        );
        let mut nw = idx.window_narrow(0, 2);
        let mut m = 0usize;
        idx.probe_peak_win_binned(&mut nw, 700.0, idx.bin_of(700.0), |_, _, _, _| m += 1);
        assert_eq!(m, 1);
    }

    /// `emit_range` walks four parallel arrays. Whatever way it is written, every
    /// posting within tolerance must be emitted exactly once and carry ITS OWN
    /// candidate, intensity and fragment ordinal: a mis-sliced or mis-zipped array
    /// would pair a posting's m/z with a neighbour's candidate, which no small fixture
    /// and no count-only assertion would notice. The fixture puts hundreds of postings
    /// in the probed bins so the verify loop actually runs long.
    #[test]
    fn emit_range_pairs_every_posting_with_its_own_columns() {
        let tol = 20.0;
        let n_cand = 400usize;
        let n_frag = 4usize;
        // All fragments within a few ppm of 600, so they crowd into a handful of bins;
        // intensity and ordinal identify the posting uniquely.
        let mut cands: Vec<(Vec<(f64, f32)>, f64)> = Vec::new();
        for i in 0..n_cand {
            let frags: Vec<(f64, f32)> = (0..n_frag)
                .map(|k| {
                    let ppm = (i * n_frag + k) as f64 * 0.11 - 40.0; // -40..+136 ppm
                    (600.0 * (1.0 + ppm * 1e-6), (i * n_frag + k) as f32)
                })
                .collect();
            cands.push((frags, 400.0 + i as f64 * 1e-3));
        }
        let lib = lib_from(&cands);
        let idx = FragIndex::build(&lib, tol);
        let (lo, hi) = idx.candidate_range(400.0, 400.0 + (n_cand as f64 - 1.0) * 1e-3);
        assert_eq!((lo, hi), (0, n_cand as u32));

        let q = 600.0f64;
        let mut got: Vec<(u32, u64, u32, u16)> = Vec::new();
        idx.probe_peak(q, lo, hi, |c, m, it, fr| {
            got.push((c, m.to_bits(), it.to_bits(), fr))
        });
        // Reference: the same predicate, over the library itself.
        let mut want: Vec<(u32, u64, u32, u16)> = Vec::new();
        for c in 0..lib.n_candidates() {
            for (k, gi) in lib.frag_range(c as u32).enumerate() {
                let pmz = lib.frag_mz[gi] as f64;
                if within_ppm(pmz, q, tol) {
                    want.push((
                        c as u32,
                        pmz.to_bits(),
                        lib.frag_int[gi].to_bits(),
                        k as u16,
                    ));
                }
            }
        }
        assert!(
            want.len() > 100,
            "the fixture must put a long run of postings in the probed bins, got {}",
            want.len()
        );
        let mut a = got.clone();
        let mut b = want.clone();
        a.sort_unstable();
        b.sort_unstable();
        let mut once = a.clone();
        once.dedup();
        assert_eq!(once.len(), got.len(), "no posting may be emitted twice");
        assert_eq!(a, b, "emitted postings, or their columns, differ");
        // And the intensity really identifies the posting: cand*n_frag + frag.
        for &(cid, _, int_bits, frag) in &got {
            assert_eq!(
                f32::from_bits(int_bits),
                (cid as usize * n_frag + frag as usize) as f32,
                "posting columns are out of step for cand {cid} frag {frag}"
            );
        }
        // The cached and binned entry points see the same thing.
        let mut nw = idx.window_narrow(lo, hi);
        let mut cached: Vec<(u32, u64, u32, u16)> = Vec::new();
        idx.probe_peak_win_binned(&mut nw, q, idx.bin_of(q), |c, m, it, fr| {
            cached.push((c, m.to_bits(), it.to_bits(), fr))
        });
        assert_eq!(got, cached);
    }

    /// Every array of a parallel build equals the serial build's, bit for bit.
    fn assert_same_index(a: &FragIndex, b: &FragIndex, what: &str) {
        assert_eq!(
            format!("{:?}", a.bins),
            format!("{:?}", b.bins),
            "{what}: geometry"
        );
        assert_eq!(a.bin_start, b.bin_start, "{what}: bin_start");
        assert_eq!(a.post_cand, b.post_cand, "{what}: post_cand");
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a.post_mz), bits(&b.post_mz), "{what}: post_mz");
        assert_eq!(bits(&a.post_int), bits(&b.post_int), "{what}: post_int");
        assert_eq!(a.post_frag, b.post_frag, "{what}: post_frag");
        assert_eq!(a.prec_mz, b.prec_mz, "{what}: prec_mz");
        assert_eq!(a.n_cand, b.n_cand, "{what}: n_cand");
    }

    /// A library of `n` candidates with 0..=11 fragments each, spread over 100-2000 m/z
    /// so every bin range is populated and many candidates share bins.
    fn random_lib(n: usize, seed: u64) -> Library {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let cands: Vec<(Vec<(f64, f32)>, f64)> = (0..n)
            .map(|i| {
                let k = (next() * 12.0) as usize;
                let frags = (0..k)
                    .map(|_| (100.0 + 1900.0 * next(), next() as f32))
                    .collect();
                (frags, 400.0 + i as f64 * 0.01)
            })
            .collect();
        lib_from(&cands)
    }

    /// The parallel build (chunked histograms, per-chunk cursors, atomic scatter) against
    /// the serial counting sort it replaced, over chunk counts from one to one per
    /// candidate, at two tolerances.
    #[test]
    fn the_parallel_build_reproduces_the_serial_index_bit_for_bit() {
        let lib = random_lib(3_000, 0x5eed);
        for tol in [20.0, 7.5] {
            let serial = FragIndex::build_serial(&lib, tol);
            for chunks in [1usize, 2, 3, 7, 64] {
                let par = FragIndex::build_chunked(&lib, tol, Some(chunks), true, true);
                assert_same_index(&par, &serial, &format!("tol {tol} chunks {chunks}"));
            }
            assert_same_index(&FragIndex::build(&lib, tol), &serial, "build");
        }
        // Empty candidates at the ends and in the middle, so chunk boundaries fall on runs
        // of candidates without fragments.
        let mut cands: Vec<(Vec<(f64, f32)>, f64)> = Vec::new();
        for i in 0..200 {
            let frags = if i % 3 == 0 || !(5..=190).contains(&i) {
                Vec::new()
            } else {
                vec![(300.0 + i as f64, 1.0), (900.0 - i as f64, 0.5)]
            };
            cands.push((frags, 400.0 + i as f64));
        }
        let lib = lib_from(&cands);
        let serial = FragIndex::build_serial(&lib, 20.0);
        for chunks in [1usize, 4, 50, 200] {
            let par = FragIndex::build_chunked(&lib, 20.0, Some(chunks), true, true);
            assert_same_index(&par, &serial, &format!("gappy chunks {chunks}"));
        }
    }

    /// Above 2^32 - 1 fragments the library's offsets and the index's bin offsets are
    /// split (`crate::offsets`). Forced wide on a small library, the index must hold the
    /// same postings at the same offsets and every probe, plain and windowed, must find
    /// the same matches as the narrow one.
    #[test]
    fn a_wide_index_finds_what_the_narrow_index_finds() {
        let lib = random_lib(3_000, 0xb16);
        let wlib = crate::offsets::force_wide(|| random_lib(3_000, 0xb16));
        assert!(!lib.frag_offsets.is_wide() && wlib.frag_offsets.is_wide());
        assert!(lib.frag_offsets.iter().eq(wlib.frag_offsets.iter()));
        let narrow = FragIndex::build(&lib, 20.0);
        let wide = crate::offsets::force_wide(|| FragIndex::build(&wlib, 20.0));
        assert!(wide.bin_start.is_wide() && !narrow.bin_start.is_wide());
        assert!(narrow.bin_start.iter().eq(wide.bin_start.iter()));
        assert_eq!(narrow.post_cand, wide.post_cand);
        assert_eq!(narrow.post_frag, wide.post_frag);
        let hits = |idx: &FragIndex, mz: f64| {
            let mut v = Vec::new();
            idx.probe_peak(mz, 0, 3_000, |c: u32, d: f64, i: f32, k: u16| {
                v.push((c, d.to_bits(), i.to_bits(), k))
            });
            v
        };
        let win_hits = |idx: &FragIndex, mz: f64| {
            let mut nw = idx.window_narrow(500, 2_500);
            let mut v = Vec::new();
            idx.probe_peak_win(&mut nw, mz, |c, d, i, k| {
                v.push((c, d.to_bits(), i.to_bits(), k))
            });
            // Twice, so the second probe reads the cached (relative) ranges.
            idx.probe_peak_win(&mut nw, mz, |c, d, i, k| {
                v.push((c, d.to_bits(), i.to_bits(), k))
            });
            v
        };
        let mut found = 0;
        for i in 0..400 {
            let mz = 100.0 + 1900.0 * i as f64 / 400.0;
            let (a, b) = (hits(&narrow, mz), hits(&wide, mz));
            assert_eq!(a, b, "probe at {mz}");
            assert_eq!(
                win_hits(&narrow, mz),
                win_hits(&wide, mz),
                "windowed probe at {mz}"
            );
            found += a.len();
        }
        assert!(
            found > 0,
            "the probes found nothing, so they compared nothing"
        );
    }

    /// The m/z that the bin geometry treats specially must land in the same bins through
    /// the parallel build: values exactly on bin edges and one f32 ULP either side, values
    /// below the range (zero, negative, subnormal, below 1.0 where the range is clamped),
    /// the top of the range, and the non-finite values the range skips (NaN to bin 0,
    /// +inf clamped to the top bin, -inf to bin 0).
    #[test]
    fn edge_mz_bins_identically_in_the_parallel_build() {
        let tol = 20.0;
        // Geometry of a plain 150-1800 library, to place values on its bin edges.
        let probe = lib_from(&[(vec![(150.0, 1.0), (1800.0, 1.0)], 400.0)]);
        let g = FragIndex::build_serial(&probe, tol).bins;
        let mut special: Vec<f64> = Vec::new();
        for k in [0usize, 1, 2, 1_000, 50_000, g.n_bins - 3, g.n_bins - 2] {
            // The m/z of edge k: exp(ln_min + k w), with ln_min = ln(150).
            let e = ((150.0f64).ln() + k as f64 * g.w).exp() as f32;
            for d in [-1i32, 0, 1] {
                special.push(f32::from_bits((e.to_bits() as i32 + d) as u32) as f64);
            }
        }
        special.extend([
            150.0,
            1800.0,
            0.0,
            -0.0,
            -5.0,
            f32::MIN_POSITIVE as f64,
            0.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ]);
        let mut cands: Vec<(Vec<(f64, f32)>, f64)> = Vec::new();
        for (i, chunk) in special.chunks(3).enumerate() {
            cands.push((
                chunk.iter().map(|&m| (m, i as f32)).collect(),
                400.0 + i as f64,
            ));
        }
        let lib = lib_from(&cands);
        let serial = FragIndex::build_serial(&lib, tol);
        for chunks in [1usize, 2, 5, cands.len()] {
            let par = FragIndex::build_chunked(&lib, tol, Some(chunks), true, true);
            assert_same_index(&par, &serial, &format!("edges chunks {chunks}"));
        }
        // And the clamping is what it claims: NaN and -inf in bin 0, +inf in the top bin.
        assert_eq!(serial.bins.bin(f64::NAN), 0);
        assert_eq!(serial.bins.bin(f64::NEG_INFINITY), 0);
        assert_eq!(serial.bins.bin(f64::INFINITY), serial.bins.n_bins - 1);
    }

    /// A [`LocalIndex`] over any candidate sub-range probes exactly what the global index,
    /// narrowed to that sub-range, probes: the same postings in the same order with the same
    /// bits, for every probe m/z. The sub-ranges include the empty one, single candidates,
    /// runs of candidates without fragments, the whole library and ragged cuts; the probes
    /// include every third fragment m/z nudged inside and outside the tolerance, the
    /// geometry's clamped edges and non-finite values. Two tolerances, so the bin width
    /// differs.
    #[test]
    fn a_local_index_probes_exactly_what_the_narrowed_global_index_probes() {
        let mut libs = vec![random_lib(1_500, 0x10ca1)];
        // Candidates without fragments at the ends and in the middle.
        let mut gappy: Vec<(Vec<(f64, f32)>, f64)> = Vec::new();
        for i in 0..120 {
            let frags = if i % 4 == 0 || !(3..=110).contains(&i) {
                Vec::new()
            } else {
                vec![(300.0 + i as f64 * 1.7, 1.0), (900.0 - i as f64, 0.5)]
            };
            gappy.push((frags, 400.0 + i as f64));
        }
        libs.push(lib_from(&gappy));
        for lib in &libs {
            let n = lib.n_candidates() as u32;
            for tol in [20.0, 7.5] {
                let idx = FragIndex::build(lib, tol);
                let bins = FragIndex::geometry(lib, tol);
                assert_eq!(format!("{bins:?}"), format!("{:?}", idx.bins()));
                let mut ranges: Vec<(u32, u32)> = vec![(0, n), (0, 0), (0, 1), (n - 1, n)];
                for &(a, b) in &[(3u32, 17u32), (100, 101), (5, 5), (40, n / 2)] {
                    ranges.push((a.min(n), b.min(n)));
                }
                let step = (n / 9).max(1);
                let mut lo = 0u32;
                while lo < n {
                    ranges.push((lo, (lo + step + 3).min(n)));
                    lo += step;
                }
                let mut probes: Vec<f64> = Vec::new();
                for (i, &m) in lib.frag_mz.iter().enumerate().step_by(3) {
                    let f = [0.0, 0.97, -0.97, 1.02, -1.5][i % 5];
                    probes.push(m as f64 * (1.0 + f * tol * 1e-6));
                }
                probes.extend([0.0, -1.0, 1.0, 50.0, 1e6, f64::NAN, f64::INFINITY]);
                let mut n_emitted = 0usize;
                for &(lo, hi) in &ranges {
                    let local = LocalIndex::build(lib, &bins, tol, lo, hi, true);
                    // Without intensities: the same postings, each reported with 0.0.
                    let bare = LocalIndex::build(lib, &bins, tol, lo, hi, false);
                    let want_len = lib.frag_offsets.get(hi.max(lo) as usize)
                        - lib.frag_offsets.get(lo as usize);
                    assert_eq!(local.len(), want_len, "postings of {lo}..{hi}");
                    assert_eq!(bare.len(), want_len, "bare postings of {lo}..{hi}");
                    assert_eq!(
                        bare.heap_bytes() + 4 * want_len,
                        local.heap_bytes(),
                        "{lo}..{hi}: 4 bytes a posting fewer"
                    );
                    let mut narrowed = NarrowedProbe {
                        idx: &idx,
                        nw: idx.window_narrow(lo, hi),
                    };
                    for &q in &probes {
                        let bin = idx.bin_of(q);
                        assert_eq!(bin as usize, bins.bin(q));
                        let (mut a, mut b) = (Vec::new(), Vec::new());
                        (&local).probe_binned(q, bin, |c, m, it, f| {
                            a.push((c, m.to_bits(), it.to_bits(), f))
                        });
                        narrowed.probe_binned(q, bin, |c, m, it, f| {
                            b.push((c, m.to_bits(), it.to_bits(), f))
                        });
                        assert_eq!(a, b, "tol {tol} range {lo}..{hi} q {q}");
                        let mut c = Vec::new();
                        (&bare).probe_binned(q, bin, |cid, m, it, f| {
                            c.push((cid, m.to_bits(), it.to_bits(), f))
                        });
                        let zeroed: Vec<_> = a
                            .iter()
                            .map(|&(cid, m, _, f)| (cid, m, 0f32.to_bits(), f))
                            .collect();
                        assert_eq!(c, zeroed, "bare: tol {tol} range {lo}..{hi} q {q}");
                        n_emitted += a.len();
                    }
                }
                assert!(
                    n_emitted > lib.frag_mz.len() / 4,
                    "tol {tol}: too little traffic ({n_emitted})"
                );
            }
        }
    }

    /// The seed's m/z-only index is the full index without its payload: the same geometry,
    /// CSR offsets, candidates and m/z, bit for bit, and `probe_peak_cand` reports exactly
    /// the candidates `probe_peak` reports, in the same order, on either index.
    #[test]
    fn the_mz_only_index_is_the_full_index_without_its_payload() {
        let lib = random_lib(2_000, 0xfeed);
        for tol in [20.0, 7.5] {
            let full = FragIndex::build(&lib, tol);
            for chunks in [None, Some(1usize), Some(5)] {
                let mz = FragIndex::build_chunked(&lib, tol, chunks, false, false);
                assert!(full.has_payload() && !mz.has_payload());
                assert!(mz.post_int.is_empty() && mz.post_frag.is_empty());
                assert_eq!(format!("{:?}", mz.bins), format!("{:?}", full.bins));
                assert_eq!(mz.bin_start, full.bin_start);
                assert_eq!(mz.post_cand, full.post_cand);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&mz.post_mz), bits(&full.post_mz));
                assert_eq!(mz.prec_mz, full.prec_mz);
                // Probe every fragment m/z, nudged inside and outside the tolerance, over a
                // narrow and the full candidate window.
                for &(lo, hi) in &[(0u32, 2_000u32), (300, 900), (1_999, 2_000), (5, 5)] {
                    for (i, &m) in lib.frag_mz.iter().enumerate().step_by(7) {
                        let q = m as f64 * (1.0 + [0.0, 0.9, -0.9, 1.3][i % 4] * tol * 1e-6);
                        let mut want = Vec::new();
                        full.probe_peak(q, lo, hi, |c, _, _, _| want.push(c));
                        let mut got_full = Vec::new();
                        full.probe_peak_cand(q, lo, hi, |c| got_full.push(c));
                        let mut got_mz = Vec::new();
                        mz.probe_peak_cand(q, lo, hi, |c| got_mz.push(c));
                        assert_eq!(got_full, want, "q={q} window=({lo},{hi})");
                        assert_eq!(got_mz, want, "q={q} window=({lo},{hi})");
                    }
                }
            }
        }
    }

    /// The payload entry points refuse an m/z-only index rather than handing out zeros.
    #[test]
    #[should_panic(expected = "m/z-only index")]
    fn an_mz_only_index_refuses_the_windowed_probe() {
        let lib = random_lib(50, 3);
        let _ = FragIndex::build_mz_only(&lib, 20.0).window_narrow(0, 50);
    }

    #[test]
    #[should_panic(expected = "m/z-only index")]
    fn an_mz_only_index_refuses_probe_peak() {
        let lib = random_lib(50, 3);
        FragIndex::build_mz_only(&lib, 20.0).probe_peak(500.0, 0, 50, |_, _, _, _| {});
    }

    /// The seed accumulator reads through `probe_peak_cand`, so it must see the same counts
    /// and observed sums over an m/z-only index as over a full one.
    #[test]
    fn the_seed_accumulator_is_the_same_over_the_mz_only_index() {
        let lib = random_lib(1_500, 0xabc);
        let full = FragIndex::build(&lib, 20.0);
        let mz = FragIndex::build_mz_only(&lib, 20.0);
        let peaks: Vec<(f64, f32)> = lib
            .frag_mz
            .iter()
            .step_by(3)
            .enumerate()
            .map(|(i, &m)| (m as f64 * (1.0 + 3e-6), 1.0 + i as f32 * 0.5))
            .collect();
        let (mut a, mut b) = (SeedScratch::new(8), SeedScratch::new(8));
        for &(lo, hi) in &[(0u32, 1_500u32), (200, 700)] {
            a.accumulate(&full, &peaks, lo, hi);
            b.accumulate(&mz, &peaks, lo, hi);
            assert_eq!(a.touched(), b.touched());
            for &c in a.touched() {
                assert_eq!(a.count(c), b.count(c));
                assert_eq!(a.obs_sum(c).to_bits(), b.obs_sum(c).to_bits());
            }
        }
    }

    #[test]
    fn count_once_counts_a_fragment_once_at_its_most_intense_peak() {
        let tol = 20.0;
        // Candidate 0: fragments at 600 and 800. Two peaks at 600 (one ion cut in two
        // along mobility) and one at 800.
        let lib = lib_from(&[(vec![(600.00, 1.0), (800.00, 1.0)], 400.0)]);
        let idx = FragIndex::build(&lib, tol);
        let peaks = [(600.00, 5.0), (600.001, 3.0), (800.00, 2.0)];
        let mut sc = SeedScratch::new(idx.n_cand());
        sc.accumulate(&idx, &peaks, 0, 1);
        assert_eq!(
            (sc.count(0), sc.obs_sum(0)),
            (3, 10.0),
            "the plain accumulation counts peaks"
        );
        let mut sc = SeedScratch::new(idx.n_cand());
        sc.accumulate_count_once(&idx, &peaks, 0, 1);
        assert_eq!(
            (sc.count(0), sc.obs_sum(0)),
            (2, 7.0),
            "count-once counts fragments"
        );
        // The next scan starts clean.
        sc.accumulate_count_once(&idx, &[(800.00, 4.0)], 0, 1);
        assert_eq!((sc.count(0), sc.obs_sum(0)), (1, 4.0));
        assert_eq!(sc.touched(), &[0]);
        // The seed's own index, m/z and ordinals only, gives the same.
        let seed_idx = FragIndex::build_mz_only_with_ordinals(&lib, tol);
        let mut sc = SeedScratch::new(seed_idx.n_cand());
        sc.accumulate_count_once(&seed_idx, &peaks, 0, 1);
        assert_eq!((sc.count(0), sc.obs_sum(0)), (2, 7.0));
    }

    /// With no predicted fragment matched by two peaks, counting each fragment once is the
    /// plain accumulation: the same candidates, counts and qualified set, and the same
    /// observed sums (bit for bit where the peaks meet each candidate's fragments in ordinal
    /// order, as they do in the hand-built library).
    #[test]
    fn count_once_is_the_plain_accumulation_when_no_fragment_repeats() {
        let tol = 20.0;
        let lib = lib_from(&[
            (vec![(300.0, 1.0), (450.0, 1.0), (700.0, 1.0)], 400.0),
            (vec![(310.0, 1.0), (455.0, 1.0), (720.0, 1.0)], 401.0),
            (vec![(300.0, 1.0), (460.0, 1.0)], 402.0),
        ]);
        let idx = FragIndex::build_mz_only_with_ordinals(&lib, tol);
        let peaks = [
            (300.0, 2.5),
            (310.0, 1.25),
            (450.0, 7.0),
            (455.0, 0.5),
            (700.0, 3.0),
            (720.0, 9.0),
        ];
        let (mut plain, mut once) = (
            SeedScratch::with_min_count(4, 2),
            SeedScratch::with_min_count(4, 2),
        );
        plain.accumulate(&idx, &peaks, 0, 3);
        once.accumulate_count_once(&idx, &peaks, 0, 3);
        let sorted = |v: &[u32]| {
            let mut v = v.to_vec();
            v.sort_unstable();
            v
        };
        assert_eq!(sorted(plain.touched()), sorted(once.touched()));
        assert_eq!(sorted(plain.qualified()), sorted(once.qualified()));
        for &c in plain.touched() {
            assert_eq!(plain.count(c), once.count(c), "cand {c}");
            assert_eq!(
                plain.obs_sum(c).to_bits(),
                once.obs_sum(c).to_bits(),
                "cand {c}"
            );
        }

        // A random library, with peaks spaced well beyond twice the tolerance so that no
        // fragment can be matched twice in a scan.
        let lib = random_lib(2_000, 0x0ce0);
        let idx = FragIndex::build_mz_only_with_ordinals(&lib, tol);
        let mut mzs: Vec<f64> = lib.frag_mz.iter().map(|&m| m as f64).collect();
        mzs.sort_by(|a, b| a.total_cmp(b));
        let mut peaks: Vec<(f64, f32)> = Vec::new();
        for m in mzs {
            if peaks
                .last()
                .is_none_or(|&(p, _)| (m - p) / p * 1e6 > 3.0 * tol)
            {
                peaks.push((m, 1.0 + (peaks.len() % 13) as f32));
            }
        }
        let (mut plain, mut once) = (
            SeedScratch::with_min_count(4, 3),
            SeedScratch::with_min_count(4, 3),
        );
        for &(lo, hi) in &[(0u32, 2_000u32), (300, 1_100)] {
            plain.accumulate(&idx, &peaks, lo, hi);
            once.accumulate_count_once(&idx, &peaks, lo, hi);
            assert!(!plain.touched().is_empty());
            assert_eq!(sorted(plain.touched()), sorted(once.touched()));
            assert_eq!(sorted(plain.qualified()), sorted(once.qualified()));
            for &c in plain.touched() {
                assert_eq!(plain.count(c), once.count(c), "cand {c}");
                let (a, b) = (plain.obs_sum(c), once.obs_sum(c));
                assert!(
                    (a - b).abs() <= 1e-9 * a.abs().max(1.0),
                    "cand {c}: {a} {b}"
                );
            }
        }
    }

    /// The seed's ordinal index (`build_mz_only_with_ordinals`, for
    /// `search_seed.count_fragments_once`) is the full index without its intensities: the
    /// same geometry, offsets, candidates, m/z and ordinals, bit for bit, and
    /// `probe_peak_cand_frag` reports exactly the `(cid, pfrag)` pairs of `probe_peak`, in
    /// the same order, on either index. A plain m/z-only index holds no ordinals.
    #[test]
    fn the_ordinal_index_is_the_full_index_without_its_intensities() {
        let lib = random_lib(2_000, 0x0d1a);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for tol in [20.0, 7.5] {
            let full = FragIndex::build(&lib, tol);
            assert!(full.has_ordinals());
            assert!(!FragIndex::build_mz_only(&lib, tol).has_ordinals());
            for chunks in [None, Some(1usize), Some(5)] {
                let ord = FragIndex::build_chunked(&lib, tol, chunks, false, true);
                assert!(ord.has_ordinals() && !ord.has_payload());
                assert!(ord.post_int.is_empty());
                assert_eq!(format!("{:?}", ord.bins), format!("{:?}", full.bins));
                assert_eq!(ord.bin_start, full.bin_start);
                assert_eq!(ord.post_cand, full.post_cand);
                assert_eq!(bits(&ord.post_mz), bits(&full.post_mz));
                assert_eq!(ord.post_frag, full.post_frag);
                assert_eq!(ord.prec_mz, full.prec_mz);
                for &(lo, hi) in &[(0u32, 2_000u32), (300, 900), (1_999, 2_000), (5, 5)] {
                    for (i, &m) in lib.frag_mz.iter().enumerate().step_by(7) {
                        let q = m as f64 * (1.0 + [0.0, 0.9, -0.9, 1.3][i % 4] * tol * 1e-6);
                        let mut want = Vec::new();
                        full.probe_peak(q, lo, hi, |c, _, _, f| want.push((c, f)));
                        let mut got_full = Vec::new();
                        full.probe_peak_cand_frag(q, lo, hi, |c, f| got_full.push((c, f)));
                        let mut got_ord = Vec::new();
                        ord.probe_peak_cand_frag(q, lo, hi, |c, f| got_ord.push((c, f)));
                        assert_eq!(got_full, want, "q={q} window=({lo},{hi})");
                        assert_eq!(got_ord, want, "q={q} window=({lo},{hi})");
                    }
                }
            }
            let public = FragIndex::build_mz_only_with_ordinals(&lib, tol);
            assert_eq!(public.post_frag, full.post_frag);
            assert!(public.post_int.is_empty());
        }
    }

    #[test]
    #[should_panic(expected = "m/z-only index")]
    fn a_plain_mz_only_index_refuses_the_ordinal_probe() {
        let lib = random_lib(50, 3);
        FragIndex::build_mz_only(&lib, 20.0).probe_peak_cand_frag(500.0, 0, 50, |_, _| {});
    }

    /// Count-once against a reference built from the full index's `(cid, pfrag)` postings:
    /// per scan, each (candidate, fragment) counts once, at its most intense matching peak,
    /// and a candidate's observed sum adds those maxima in (candidate, fragment) order, bit
    /// for bit. Over the seed's ordinal index the scratch sees the same; its touched list is
    /// in candidate order and its qualified list is exactly the touched candidates at or
    /// above the minimum count. Every peak comes twice (the copy 1 ppm higher), so there
    /// are duplicates to remove.
    #[test]
    fn count_once_is_the_per_fragment_maximum_summed_in_fragment_order() {
        use std::collections::BTreeMap;
        let lib = random_lib(3_000, 0x0f1a);
        let full = FragIndex::build(&lib, 20.0);
        let ord = FragIndex::build_mz_only_with_ordinals(&lib, 20.0);
        let scans: Vec<Vec<(f64, f32)>> = dense_scans(&lib, 30, 300)
            .into_iter()
            .map(|s| {
                let mut v: Vec<(f64, f32)> = s
                    .iter()
                    .flat_map(|&(m, i)| [(m, i), (m * (1.0 + 1e-6), i * 0.5 + 1.0)])
                    .collect();
                v.sort_by(|a, b| a.0.total_cmp(&b.0));
                v
            })
            .collect();
        let min = 3usize;
        let mut a = SeedScratch::with_min_count(4, min);
        let mut b = SeedScratch::with_min_count(4, min);
        for (k, peaks) in scans.iter().enumerate() {
            let (lo, hi) = if k % 3 == 0 { (0, 3_000) } else { (500, 2_100) };
            let mut top: BTreeMap<(u32, u16), f32> = BTreeMap::new();
            for &(mz, inten) in peaks {
                full.probe_peak(mz, lo, hi, |cid, _, _, pfrag| {
                    let e = top.entry((cid, pfrag)).or_insert(inten);
                    *e = e.max(inten);
                });
            }
            let mut want: BTreeMap<u32, (u32, f64)> = BTreeMap::new();
            for (&(cid, _), &t) in &top {
                let e = want.entry(cid).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += t as f64;
            }
            a.accumulate_count_once(&full, peaks, lo, hi);
            b.accumulate_count_once(&ord, peaks, lo, hi);
            let want_ids: Vec<u32> = want.keys().copied().collect();
            assert!(!want_ids.is_empty(), "scan {k}: the fixture must match");
            assert_eq!(
                a.touched(),
                &want_ids[..],
                "scan {k}: touched, candidate order"
            );
            assert_eq!(b.touched(), a.touched(), "scan {k}: ordinal index");
            for (&cid, &(n, s)) in &want {
                assert_eq!(a.count(cid), n, "scan {k} cand {cid}");
                assert_eq!(a.obs_sum(cid).to_bits(), s.to_bits(), "scan {k} cand {cid}");
                assert_eq!(b.count(cid), n, "scan {k} cand {cid}");
                assert_eq!(b.obs_sum(cid).to_bits(), s.to_bits(), "scan {k} cand {cid}");
            }
            let mut q: Vec<u32> = a.qualified().to_vec();
            q.sort_unstable();
            let want_q: Vec<u32> = want
                .iter()
                .filter(|(_, v)| v.0 as usize >= min)
                .map(|(c, _)| *c)
                .collect();
            assert_eq!(q, want_q, "scan {k}: qualified");
            assert_eq!(b.qualified(), a.qualified(), "scan {k}: qualified order");
        }
    }

    /// The three-array accumulator the slot accumulator replaced, verbatim, as the
    /// reference it is compared against.
    struct SoaScratch {
        count: Vec<u32>,
        obs_sum: Vec<f64>,
        stamp: Vec<u32>,
        touched: Vec<u32>,
        epoch: u32,
        base: u32,
    }

    impl SoaScratch {
        fn new(cap: usize) -> SoaScratch {
            SoaScratch {
                count: vec![0; cap],
                obs_sum: vec![0.0; cap],
                stamp: vec![0; cap],
                touched: Vec::new(),
                epoch: 0,
                base: 0,
            }
        }
        fn accumulate(&mut self, idx: &FragIndex, peaks: &[(f64, f32)], lo: u32, hi: u32) {
            self.epoch += 1;
            self.touched.clear();
            self.base = lo;
            let width = (hi.saturating_sub(lo)) as usize + 1;
            if self.count.len() < width {
                self.count.resize(width, 0);
                self.obs_sum.resize(width, 0.0);
                self.stamp.resize(width, 0);
            }
            let (epoch, base) = (self.epoch, self.base);
            for &(mz, inten) in peaks {
                idx.probe_peak_cand(mz, lo, hi, |cid| {
                    let cc = (cid - base) as usize;
                    if self.stamp[cc] != epoch {
                        self.stamp[cc] = epoch;
                        self.count[cc] = 0;
                        self.obs_sum[cc] = 0.0;
                        self.touched.push(cid);
                    }
                    self.count[cc] += 1;
                    self.obs_sum[cc] += inten as f64;
                });
            }
        }
    }

    /// Dense scans over a crowded window: peaks drawn from the library's own fragment m/z,
    /// so most candidates are touched and many several times.
    fn dense_scans(lib: &Library, n_scans: usize, per_scan: usize) -> Vec<Vec<(f64, f32)>> {
        let mut state = 0x51ce_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        (0..n_scans)
            .map(|_| {
                let mut v: Vec<(f64, f32)> = (0..per_scan)
                    .map(|_| {
                        let m = lib.frag_mz[next() % lib.frag_mz.len()] as f64;
                        (m * (1.0 + 2e-6), (next() % 1000) as f32 / 7.0)
                    })
                    .collect();
                v.sort_by(|a, b| a.0.total_cmp(&b.0));
                v
            })
            .collect()
    }

    /// The slot accumulator touches the same candidates in the same order, with the same
    /// counts and the same observed sums bit for bit, as the three-array one, scan after
    /// scan over one reused scratch (so the epoch reset is exercised); and its qualified
    /// list is exactly the touched candidates at or above the minimum count.
    #[test]
    fn the_slot_accumulator_matches_the_three_array_one() {
        let lib = random_lib(3_000, 0x9e37);
        let idx = FragIndex::build_mz_only(&lib, 20.0);
        let scans = dense_scans(&lib, 40, 400);
        for min in [0usize, 1, 2, 3, 6] {
            let mut new = SeedScratch::with_min_count(4, min);
            let mut old = SoaScratch::new(4);
            for (k, peaks) in scans.iter().enumerate() {
                let (lo, hi) = if k % 3 == 0 { (0, 3_000) } else { (500, 2_100) };
                new.accumulate(&idx, peaks, lo, hi);
                old.accumulate(&idx, peaks, lo, hi);
                assert_eq!(new.touched(), &old.touched[..], "scan {k}");
                for &c in new.touched() {
                    let cc = (c - old.base) as usize;
                    assert_eq!(new.count(c), old.count[cc]);
                    assert_eq!(new.obs_sum(c).to_bits(), old.obs_sum[cc].to_bits());
                }
                let mut want: Vec<u32> = old
                    .touched
                    .iter()
                    .copied()
                    .filter(|&c| old.count[(c - old.base) as usize] as usize >= min)
                    .collect();
                let mut got = new.qualified().to_vec();
                assert_eq!(
                    got.len(),
                    want.len(),
                    "scan {k} min {min}: a candidate twice?"
                );
                want.sort_unstable();
                got.sort_unstable();
                assert_eq!(got, want, "scan {k} min {min}");
            }
        }
    }

    /// The atomic posting arrays become plain arrays IN PLACE: an atomic has its integer's
    /// size and alignment, so `into_iter().map(..).collect()` reuses the allocation rather
    /// than holding two copies of a posting array at the build's peak.
    #[test]
    fn the_posting_arrays_are_converted_in_place() {
        let a = atomic_u32_zeroed(10_000);
        let p = a.as_ptr() as usize;
        let b: Vec<u32> = a.into_iter().map(AtomicU32::into_inner).collect();
        assert_eq!(b.as_ptr() as usize, p, "u32 conversion reallocated");
        let a = atomic_u32_zeroed(10_000);
        let p = a.as_ptr() as usize;
        let f: Vec<f32> = a
            .into_iter()
            .map(|x| f32::from_bits(x.into_inner()))
            .collect();
        assert_eq!(f.as_ptr() as usize, p, "f32 conversion reallocated");
        let h: Vec<AtomicU16> = (0..10_000).map(|_| AtomicU16::new(0)).collect();
        let p = h.as_ptr() as usize;
        let h: Vec<u16> = h.into_iter().map(AtomicU16::into_inner).collect();
        assert_eq!(h.as_ptr() as usize, p, "u16 conversion reallocated");
        let u: Vec<AtomicU8> = (0..10_000).map(|_| AtomicU8::new(0)).collect();
        let p = u.as_ptr() as usize;
        let u: Vec<u8> = u.into_iter().map(AtomicU8::into_inner).collect();
        assert_eq!(u.as_ptr() as usize, p, "u8 conversion reallocated");
    }

    // docs/06_predict_frag_index_matchers.md: fragindex == naive at K=C, same
    // predicate.
    #[test]
    fn equivalence_gate_vs_naive() {
        let tol = 20.0;
        // a spread of candidates with overlapping and distinct fragment m/z
        let lib = lib_from(&[
            (vec![(200.10, 1.0), (500.20, 2.0), (800.30, 0.5)], 400.0),
            (vec![(500.205, 3.0), (900.40, 1.0)], 405.0), // 500.20 vs 500.205 within 20ppm
            (vec![(1200.50, 2.0), (1200.51, 1.5)], 410.0), // two near-identical frags
            (vec![(1500.60, 1.0)], 800.0),
        ]);
        let idx = FragIndex::build(&lib, tol);
        // peaks that hit several candidates, some within tol of multiple frags
        let peaks = vec![
            (500.202f64, 10.0f32),
            (1200.505f64, 5.0f32), // within tol of BOTH 1200.50 and 1200.51 -> count 2 for cand 2
            (900.40f64, 4.0f32),
            (200.10f64, 1.0f32),
            (1500.605f64, 3.0f32),
        ];
        let (lo, hi) = (0u32, lib.n_candidates() as u32);
        let fi = score_scan_count_dot(&idx, &peaks, lo, hi);
        let nv = naive::score_scan_count_dot(&lib, &peaks, lo, hi, tol);
        assert_eq!(fi.len(), nv.len(), "matched-candidate set size differs");
        for ((fc, fn_, fd), (nc, nn, nd)) in fi.iter().zip(nv.iter()) {
            assert_eq!(fc, nc, "candidate id mismatch");
            assert_eq!(
                fn_, nn,
                "count (matched-posting multiplicity) mismatch for cand {fc}"
            );
            assert!(
                (fd - nd).abs() <= 1e-6 * (1.0 + fd.abs().max(nd.abs())),
                "dot mismatch for cand {fc}: {fd} vs {nd}"
            );
        }
        // and the double-frag candidate really counted both postings
        let c2 = fi.iter().find(|r| r.0 == 2).expect("cand 2 hit");
        assert_eq!(c2.1, 2, "cand 2 must count both near-identical fragments");
    }

    #[test]
    fn two_frags_one_peak_counts_both() {
        let tol = 20.0;
        let lib = lib_from(&[(vec![(700.00, 2.0), (700.005, 3.0)], 400.0)]);
        let idx = FragIndex::build(&lib, tol);
        let peaks = vec![(700.002f64, 10.0f32)]; // within tol of both fragments
        let r = score_scan_count_dot(&idx, &peaks, 0, 1);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].1, 2, "both fragment-peak pairs counted (no dedup)");
        // dot = (2.0 + 3.0) * 10.0
        assert!((r[0].2 - 50.0).abs() < 1e-9);
    }

    #[test]
    fn epoch_reset_no_carry_across_scans() {
        let tol = 20.0;
        let lib = lib_from(&[(vec![(600.00, 1.0)], 400.0), (vec![(800.00, 1.0)], 405.0)]);
        let idx = FragIndex::build(&lib, tol);
        let mut sc = SeedScratch::new(idx.n_cand());
        // scan 1 hits cand 0 only
        sc.accumulate(&idx, &[(600.00, 5.0)], 0, 2);
        assert_eq!(sc.touched().len(), 1);
        assert_eq!(sc.count(0), 1);
        // scan 2 hits cand 1 only; cand 0 must NOT carry a score
        sc.accumulate(&idx, &[(800.00, 7.0)], 0, 2);
        assert_eq!(sc.touched(), &[1u32]);
        assert_eq!(sc.count(1), 1);
        assert!((sc.obs_sum(1) - 7.0).abs() < 1e-9);
    }

    #[test]
    fn tolerance_edge_inside_matches_outside_does_not() {
        let tol = 10.0;
        let lib = lib_from(&[(vec![(1000.0, 1.0)], 400.0)]);
        let idx = FragIndex::build(&lib, tol);
        let inside = 1000.0 + 10.0 * 1e-6 * 1000.0 * 0.99; // just inside 10 ppm
        let outside = 1000.0 + 10.0 * 1e-6 * 1000.0 * 1.01; // just outside
        assert_eq!(score_scan_count_dot(&idx, &[(inside, 1.0)], 0, 1).len(), 1);
        assert_eq!(score_scan_count_dot(&idx, &[(outside, 1.0)], 0, 1).len(), 0);
    }

    #[test]
    fn precursor_window_gate_excludes_out_of_range() {
        let tol = 20.0;
        // three candidates at prec_mz 400/500/600; a peak matches a frag in each
        let lib = lib_from(&[
            (vec![(700.0, 1.0)], 400.0),
            (vec![(700.0, 1.0)], 500.0),
            (vec![(700.0, 1.0)], 600.0),
        ]);
        let idx = FragIndex::build(&lib, tol);
        let (lo, hi) = idx.candidate_range(450.0, 550.0); // only cand 1 (prec 500)
        assert_eq!((lo, hi), (1, 2));
        let r = score_scan_count_dot(&idx, &[(700.0, 1.0)], lo, hi);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].0, 1);
    }

    #[test]
    fn probe_finds_within_tol_across_bin_boundaries() {
        // Sweep fragment m/z across the range; for each, a peak just inside tol on
        // both the low and high side must be found by probe_peak. This exercises many
        // bin positions including boundary straddles and guards the build-bins-f32 /
        // verify-f32 consistency (a raw-f64 bin would miss a boundary-straddling pair).
        let tol = 20.0;
        let mut mz = 250.0f64;
        while mz < 1900.0 {
            let lib = lib_from(&[(vec![(mz, 1.0)], 400.0)]);
            let idx = FragIndex::build(&lib, tol);
            for sign in [-1.0f64, 1.0] {
                let peak = mz + sign * tol * 1e-6 * mz * 0.98; // just inside tolerance
                let r = score_scan_count_dot(&idx, &[(peak, 1.0)], 0, 1);
                assert_eq!(
                    r.len(),
                    1,
                    "missed within-tol peak: frag mz={mz} sign={sign}"
                );
            }
            mz *= 1.0009;
        }
    }

    fn assert_panics_with(expected: &str, f: impl FnOnce()) {
        let err =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("expected panic");
        let msg = if let Some(s) = err.downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = err.downcast_ref::<String>() {
            s.clone()
        } else {
            String::new()
        };
        assert!(
            msg.contains(expected),
            "panic message {msg:?} does not contain {expected:?}"
        );
    }

    fn release_payload(mut lib: Library) -> Library {
        lib.frag_int.clear();
        lib.frag_name_id = Default::default();
        lib.frag_name_dict.clear();
        assert!(lib.fragment_payload_released());
        lib
    }

    fn assert_same_local(a: &LocalIndex, b: &LocalIndex, what: &str) {
        assert_eq!(a.n_bins, b.n_bins, "{what}: n_bins");
        assert_eq!(a.bin0, b.bin0, "{what}: bin0");
        assert_eq!(a.start, b.start, "{what}: start");
        assert_eq!(a.post_cand, b.post_cand, "{what}: post_cand");
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a.post_mz), bits(&b.post_mz), "{what}: post_mz");
        assert_eq!(bits(&a.post_int), bits(&b.post_int), "{what}: post_int");
        assert_eq!(a.post_frag, b.post_frag, "{what}: post_frag");
        assert_eq!(a.tol_ppm.to_bits(), b.tol_ppm.to_bits(), "{what}: tol_ppm");
        assert_eq!(a.cand_lo, b.cand_lo, "{what}: cand_lo");
        assert_eq!(a.cand_hi, b.cand_hi, "{what}: cand_hi");
        assert_eq!(a.with_intensity, b.with_intensity, "{what}: with_intensity");
        assert_eq!(a.with_ordinals, b.with_ordinals, "{what}: with_ordinals");
    }

    #[test]
    fn narrow_bin_fast_path_matches_naive_partition_bounds() {
        // Custom library with empty bins, single-posting bins, and duplicate-candidate bins.
        let custom = lib_from(&[
            (Vec::new(), 350.0),
            (vec![(400.0, 1.0), (400.0001, 2.0), (900.0, 3.0)], 400.0),
            (vec![(400.0, 4.0)], 410.0),
            (vec![(400.0, 5.0), (1500.0, 6.0)], 420.0),
            (Vec::new(), 430.0),
            (vec![(400.0, 7.0)], 440.0),
        ]);
        let rand_lib = random_lib(1_500, 0x1a57);
        let naive_narrow = |idx: &FragIndex, nb: usize, lo: u32, hi: u32| -> (usize, usize) {
            let (s, e) = (idx.bin_start.get(nb), idx.bin_start.get(nb + 1));
            if e <= s || hi <= lo {
                return (s, s);
            }
            let slice = &idx.post_cand[s..e];
            (
                s + slice.partition_point(|&c| c < lo),
                s + slice.partition_point(|&c| c < hi),
            )
        };

        for (label, lib) in [("custom", &custom), ("random", &rand_lib)] {
            let n = lib.n_candidates() as u32;
            let narrow_idx = FragIndex::build(lib, 20.0);
            let wide_idx = crate::offsets::force_wide(|| FragIndex::build(lib, 20.0));
            let base_windows = [
                (0u32, 0u32),
                (5.min(n), 5.min(n)),
                (n, 0),
                (n, n + 10),
                (0, 1),
                (n.saturating_sub(1), n),
                (0, n),
                (n / 4, n / 2),
            ];
            for (kind, idx) in [("narrow", &narrow_idx), ("wide", &wide_idx)] {
                for nb in 0..idx.bins().n_bins {
                    for &(lo, hi) in &base_windows {
                        assert_eq!(
                            idx.narrow_bin(nb, lo, hi),
                            naive_narrow(idx, nb, lo, hi),
                            "{label} {kind} bin {nb} window {lo}..{hi}"
                        );
                    }
                    let (s, e) = (idx.bin_start.get(nb), idx.bin_start.get(nb + 1));
                    if e > s {
                        let cmin = idx.post_cand[s];
                        let cmax = idx.post_cand[e - 1];
                        let mut edge_wins = vec![
                            (cmin.saturating_sub(1), cmin),
                            (cmin, cmin + 1),
                            (cmax, cmax + 1),
                            (cmax + 1, cmax + 5),
                            (cmin, cmax),
                            (cmin, cmax + 1),
                        ];
                        for w in idx.post_cand[s..e].windows(2) {
                            if w[1] > w[0] + 1 {
                                edge_wins.push((w[0] + 1, w[1]));
                                edge_wins.push((w[0], w[0] + 1));
                                break;
                            }
                        }
                        for (lo, hi) in edge_wins {
                            assert_eq!(
                                idx.narrow_bin(nb, lo, hi),
                                naive_narrow(idx, nb, lo, hi),
                                "{label} {kind} occupied bin {nb} edge window {lo}..{hi}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn window_narrow_any_and_seed_win_probes_match_uncached_callback_for_callback() {
        let tol = 20.0;
        let lib = random_lib(1_000, 0x5eed1);
        let n = lib.n_candidates() as u32;
        let probes: Vec<f64> = lib
            .frag_mz
            .iter()
            .step_by(11)
            .enumerate()
            .map(|(i, &m)| m as f64 * (1.0 + [0.0, 0.95, -0.95, 1.4][i % 4] * tol * 1e-6))
            .chain([0.0, 50.0, 5000.0, f64::NAN, f64::INFINITY])
            .collect();
        let windows = [
            (0u32, 0u32),
            (5, 5),
            (100, 50),
            (200, 260),
            (240, 320),
            (500, 501),
            (0, n),
        ];

        let variants = [
            ("full_narrow", FragIndex::build(&lib, tol)),
            ("mz_narrow", FragIndex::build_mz_only(&lib, tol)),
            (
                "ord_narrow",
                FragIndex::build_mz_only_with_ordinals(&lib, tol),
            ),
            (
                "full_wide",
                crate::offsets::force_wide(|| FragIndex::build(&lib, tol)),
            ),
            (
                "mz_wide",
                crate::offsets::force_wide(|| FragIndex::build_mz_only(&lib, tol)),
            ),
            (
                "ord_wide",
                crate::offsets::force_wide(|| FragIndex::build_mz_only_with_ordinals(&lib, tol)),
            ),
        ];

        for (label, idx) in &variants {
            let mut nw = idx.window_narrow_any(0, 0);
            assert_eq!(nw.heap_bytes(), 12 * idx.bins().n_bins, "{label}");
            assert_eq!(nw.cand_range(), (0, 0), "{label}");
            let mut total_hits = 0usize;

            for &(lo, hi) in &windows {
                nw.reset(lo, hi);
                assert_eq!(nw.cand_range(), (lo, hi), "{label}");
                let epoch_after_reset = nw.epoch;
                for pass in 0..2 {
                    if pass == 1 {
                        nw.set_window(lo, hi);
                        assert_eq!(
                            nw.epoch, epoch_after_reset,
                            "{label}: set_window with same range must keep cache warm"
                        );
                    }
                    for &q in &probes {
                        let bin = idx.bin_of(q);
                        let mut want_c = Vec::new();
                        idx.probe_peak_cand(q, lo, hi, |c| want_c.push(c));
                        let mut got_cw = Vec::new();
                        idx.probe_peak_cand_win(&mut nw, q, |c| got_cw.push(c));
                        let mut got_cb = Vec::new();
                        idx.probe_peak_cand_win_binned(&mut nw, q, bin, |c| got_cb.push(c));
                        assert_eq!(got_cw, want_c, "{label} pass {pass} win {lo}..{hi} q {q}");
                        assert_eq!(got_cb, want_c, "{label} pass {pass} win {lo}..{hi} q {q}");
                        total_hits += want_c.len();

                        if idx.has_ordinals() {
                            let mut want_f = Vec::new();
                            idx.probe_peak_cand_frag(q, lo, hi, |c, fr| want_f.push((c, fr)));
                            let mut got_fw = Vec::new();
                            idx.probe_peak_cand_frag_win(&mut nw, q, |c, fr| got_fw.push((c, fr)));
                            let mut got_fb = Vec::new();
                            idx.probe_peak_cand_frag_win_binned(&mut nw, q, bin, |c, fr| {
                                got_fb.push((c, fr))
                            });
                            assert_eq!(
                                got_fw, want_f,
                                "{label} frag pass {pass} win {lo}..{hi} q {q}"
                            );
                            assert_eq!(
                                got_fb, want_f,
                                "{label} frag pass {pass} win {lo}..{hi} q {q}"
                            );
                        }
                    }
                }
            }
            assert!(total_hits > 0, "{label}: fixture emitted no hits");
        }
    }

    #[test]
    fn window_narrow_epoch_wraparound_invalidates_stale_entries() {
        let lib = random_lib(1_200, 0xe90c);
        let idx = FragIndex::build_mz_only(&lib, 20.0);
        let probes: Vec<f64> = lib.frag_mz.iter().step_by(9).map(|&m| m as f64).collect();
        let (a_lo, a_hi) = (100u32, 600u32);
        let (b_lo, b_hi) = (600u32, 1_100u32);

        let collect_uncached = |lo: u32, hi: u32| -> Vec<Vec<u32>> {
            probes
                .iter()
                .map(|&q| {
                    let mut v = Vec::new();
                    idx.probe_peak_cand(q, lo, hi, |c| v.push(c));
                    v
                })
                .collect()
        };
        let want_a = collect_uncached(a_lo, a_hi);
        let want_b = collect_uncached(b_lo, b_hi);
        assert_ne!(want_a, want_b, "windows A and B must differ");

        // Warm window A at epoch == 1 so a broken wrap-around resetting to 1 without
        // clearing entries would collide with A's cached ranges.
        let mut nw = idx.window_narrow_any(a_lo, a_hi);
        assert_eq!(nw.epoch, 1);
        for (&q, want) in probes.iter().zip(&want_a) {
            let mut got = Vec::new();
            idx.probe_peak_cand_win(&mut nw, q, |c| got.push(c));
            assert_eq!(&got, want);
        }

        nw.epoch = u32::MAX;
        nw.reset(b_lo, b_hi);
        assert_eq!(nw.epoch, 1);
        assert!(nw.entries.iter().all(|e| e.epoch == 0));
        for (&q, want) in probes.iter().zip(&want_b) {
            let mut got = Vec::new();
            idx.probe_peak_cand_win(&mut nw, q, |c| got.push(c));
            assert_eq!(&got, want);
        }

        // Return to window A and confirm no stale entries survive either.
        nw.reset(a_lo, a_hi);
        for (&q, want) in probes.iter().zip(&want_a) {
            let mut got = Vec::new();
            idx.probe_peak_cand_win(&mut nw, q, |c| got.push(c));
            assert_eq!(&got, want);
        }

        // Warm B at epoch == u32::MAX, then wrap into A.
        nw.epoch = u32::MAX;
        nw.cand_lo = b_lo;
        nw.cand_hi = b_hi;
        for &q in &probes {
            idx.probe_peak_cand_win(&mut nw, q, |_| {});
        }
        nw.reset(a_lo, a_hi);
        assert_eq!(nw.epoch, 1);
        assert!(nw.entries.iter().all(|e| e.epoch == 0));
        for (&q, want) in probes.iter().zip(&want_a) {
            let mut got = Vec::new();
            idx.probe_peak_cand_win(&mut nw, q, |c| got.push(c));
            assert_eq!(&got, want);
        }
    }

    #[test]
    fn mz_only_index_with_window_narrow_any_still_refuses_payload_and_missing_ordinal_probes() {
        let lib = random_lib(50, 3);
        let mz_idx = FragIndex::build_mz_only(&lib, 20.0);
        let ord_idx = FragIndex::build_mz_only_with_ordinals(&lib, 20.0);
        assert_panics_with("m/z-only index", || {
            let mut nw = mz_idx.window_narrow_any(0, 50);
            mz_idx.probe_peak_win(&mut nw, 500.0, |_, _, _, _| {});
        });
        assert_panics_with("m/z-only index", || {
            let mut nw = mz_idx.window_narrow_any(0, 50);
            mz_idx.probe_peak_win_binned(&mut nw, 500.0, mz_idx.bin_of(500.0), |_, _, _, _| {});
        });
        assert_panics_with("m/z-only index", || {
            let mut nw = mz_idx.window_narrow_any(0, 50);
            mz_idx.probe_peak_cand_frag_win(&mut nw, 500.0, |_, _| {});
        });
        assert_panics_with("m/z-only index", || {
            let mut nw = mz_idx.window_narrow_any(0, 50);
            mz_idx.probe_peak_cand_frag_win_binned(&mut nw, 500.0, mz_idx.bin_of(500.0), |_, _| {});
        });
        assert_panics_with("m/z-only index", || {
            let mut nw = ord_idx.window_narrow_any(0, 50);
            ord_idx.probe_peak_win(&mut nw, 500.0, |_, _, _, _| {});
        });
        // Ordinal-bearing m/z-only index permits candidate+ordinal windowed probes.
        let mut nw = ord_idx.window_narrow_any(0, 50);
        ord_idx.probe_peak_cand_frag_win(&mut nw, 500.0, |_, _| {});
    }

    #[test]
    fn seed_scratch_accumulate_win_and_local_match_global_bit_for_bit() {
        let lib = random_lib(1_500, 0x5eed2);
        let mz_only_lib = release_payload(random_lib(1_500, 0x5eed2));
        assert!(mz_only_lib.fragment_payload_released());
        let mz = FragIndex::build_mz_only(&mz_only_lib, 20.0);
        let ord = FragIndex::build_mz_only_with_ordinals(&mz_only_lib, 20.0);
        let bins = FragIndex::geometry(&mz_only_lib, 20.0);

        // Dense scans with duplicate peaks (1 ppm copy) to exercise count-once reduction.
        let scans: Vec<Vec<(f64, f32)>> = dense_scans(&lib, 16, 250)
            .into_iter()
            .map(|s| {
                let mut v: Vec<(f64, f32)> = s
                    .iter()
                    .flat_map(|&(m, i)| [(m, i), (m * (1.0 + 1e-6), i * 0.5 + 1.0)])
                    .collect();
                v.sort_by(|a, b| a.0.total_cmp(&b.0));
                v
            })
            .collect();
        let windows = [
            (0u32, 1_500u32),
            (200, 900),
            (200, 900),
            (500, 500),
            (900, 1_200),
            (1_499, 1_500),
            (1_200, 400),
        ];

        for &min_count in &[0usize, 1, 2, 3, 6] {
            let mut sc_ref = SeedScratch::with_min_count(8, min_count);
            let mut sc_win = SeedScratch::with_min_count(8, min_count);
            let mut sc_loc = SeedScratch::with_min_count(8, min_count);
            let mut sc_once_ref = SeedScratch::with_min_count(8, min_count);
            let mut sc_once_win = SeedScratch::with_min_count(8, min_count);
            let mut sc_once_loc = SeedScratch::with_min_count(8, min_count);
            let mut nw = mz.window_narrow_any(0, 0);
            let mut nw_ord = ord.window_narrow_any(0, 0);

            for &(lo, hi) in &windows {
                nw.set_window(lo, hi);
                nw_ord.set_window(lo, hi);
                let local_plain = LocalIndex::build_seed(&mz_only_lib, &bins, 20.0, lo, hi, false);
                let local_ord = LocalIndex::build_seed(&mz_only_lib, &bins, 20.0, lo, hi, true);
                assert!(!local_plain.has_payload() && !local_plain.has_ordinals());
                assert!(!local_ord.has_payload() && local_ord.has_ordinals());
                assert_eq!(local_plain.cand_range(), (lo, hi.max(lo)));
                assert_eq!(local_ord.cand_range(), (lo, hi.max(lo)));
                assert_eq!(
                    local_plain.heap_bytes(),
                    local_plain.start.len() * 4 + local_plain.len() * 6
                );
                assert_eq!(
                    local_ord.heap_bytes(),
                    local_ord.start.len() * 4 + local_ord.len() * 7
                );

                for (k, peaks) in scans.iter().enumerate() {
                    sc_ref.accumulate(&mz, peaks, lo, hi);
                    sc_win.accumulate_win(&mz, &mut nw, peaks);
                    sc_loc.accumulate_local(&local_plain, &bins, peaks);
                    assert_eq!(
                        sc_win.touched(),
                        sc_ref.touched(),
                        "min {min_count} scan {k}"
                    );
                    assert_eq!(
                        sc_win.qualified(),
                        sc_ref.qualified(),
                        "min {min_count} scan {k}"
                    );
                    assert_eq!(
                        sc_loc.touched(),
                        sc_ref.touched(),
                        "min {min_count} scan {k}"
                    );
                    assert_eq!(
                        sc_loc.qualified(),
                        sc_ref.qualified(),
                        "min {min_count} scan {k}"
                    );
                    for &c in sc_ref.touched() {
                        assert_eq!(sc_win.count(c), sc_ref.count(c));
                        assert_eq!(sc_win.obs_sum(c).to_bits(), sc_ref.obs_sum(c).to_bits());
                        assert_eq!(sc_loc.count(c), sc_ref.count(c));
                        assert_eq!(sc_loc.obs_sum(c).to_bits(), sc_ref.obs_sum(c).to_bits());
                    }

                    sc_once_ref.accumulate_count_once(&ord, peaks, lo, hi);
                    sc_once_win.accumulate_count_once_win(&ord, &mut nw_ord, peaks);
                    sc_once_loc.accumulate_count_once_local(&local_ord, &bins, peaks);
                    assert_eq!(
                        sc_once_win.touched(),
                        sc_once_ref.touched(),
                        "once min {min_count} scan {k}"
                    );
                    assert_eq!(
                        sc_once_win.qualified(),
                        sc_once_ref.qualified(),
                        "once min {min_count} scan {k}"
                    );
                    assert_eq!(
                        sc_once_loc.touched(),
                        sc_once_ref.touched(),
                        "once min {min_count} scan {k}"
                    );
                    assert_eq!(
                        sc_once_loc.qualified(),
                        sc_once_ref.qualified(),
                        "once min {min_count} scan {k}"
                    );
                    for &c in sc_once_ref.touched() {
                        assert_eq!(sc_once_win.count(c), sc_once_ref.count(c));
                        assert_eq!(
                            sc_once_win.obs_sum(c).to_bits(),
                            sc_once_ref.obs_sum(c).to_bits()
                        );
                        assert_eq!(sc_once_loc.count(c), sc_once_ref.count(c));
                        assert_eq!(
                            sc_once_loc.obs_sum(c).to_bits(),
                            sc_once_ref.obs_sum(c).to_bits()
                        );
                    }
                }
            }
        }

        // SeedScratch epoch wrap-around leaves no stale counts or stamps.
        let mut sc_wrap = SeedScratch::with_min_count(8, 2);
        let mut sc_fresh = SeedScratch::with_min_count(8, 2);
        sc_wrap.accumulate(&mz, &scans[0], 0, 1_500);
        sc_wrap.epoch = u32::MAX;
        sc_wrap.accumulate(&mz, &scans[1], 0, 1_500);
        sc_wrap.accumulate(&mz, &scans[2], 200, 900);
        sc_fresh.accumulate(&mz, &scans[2], 200, 900);
        assert_eq!(sc_wrap.epoch, 2);
        assert_eq!(sc_wrap.touched(), sc_fresh.touched());
        assert_eq!(sc_wrap.qualified(), sc_fresh.qualified());
        for &c in sc_fresh.touched() {
            assert_eq!(sc_wrap.count(c), sc_fresh.count(c));
            assert_eq!(sc_wrap.obs_sum(c).to_bits(), sc_fresh.obs_sum(c).to_bits());
        }
    }

    #[test]
    fn local_index_ordinal_free_refuses_ordinal_probes_even_when_empty() {
        let lib = random_lib(50, 0xbad);
        let mz_only_lib = release_payload(random_lib(50, 0xbad));
        let bins = FragIndex::geometry(&lib, 20.0);
        let empty_seed = LocalIndex::build_seed(&lib, &bins, 20.0, 0, 0, false);
        assert!(!empty_seed.has_ordinals() && !empty_seed.has_payload() && empty_seed.is_empty());
        assert_panics_with("ordinal-free", || {
            empty_seed.probe_cand_frag_binned(500.0, bins.bin(500.0) as u32, |_, _| {});
        });
        assert_panics_with("ordinal-free", || {
            let mut probe = &empty_seed;
            probe.probe_binned(500.0, bins.bin(500.0) as u32, |_, _, _, _| {});
        });
        assert_panics_with("ordinal-free", || {
            let mut sc = SeedScratch::new(4);
            sc.accumulate_count_once_local(&empty_seed, &bins, &[]);
        });
        assert_panics_with("fragment payload", || {
            let _ = LocalIndex::build(&mz_only_lib, &bins, 20.0, 0, 10, true);
        });
    }

    #[test]
    fn local_index_build_filtered_matches_unfiltered_subsequence_callback_for_callback() {
        let tol = 20.0;
        let rand_lib = random_lib(600, 0xf117);
        let rand_mz_only = release_payload(random_lib(600, 0xf117));
        let mut gappy_cands: Vec<(Vec<(f64, f32)>, f64)> = Vec::new();
        for i in 0..80usize {
            let frags = if i.is_multiple_of(4) || !(3..=74).contains(&i) {
                Vec::new()
            } else {
                vec![
                    (300.0 + i as f64 * 1.9, i as f32 + 1.0),
                    (900.0 - i as f64, 0.5),
                ]
            };
            gappy_cands.push((frags, 400.0 + i as f64));
        }
        let gappy = lib_from(&gappy_cands);

        for (label, lib) in [("random", &rand_lib), ("gappy", &gappy)] {
            let bins = FragIndex::geometry(lib, tol);
            let n = lib.n_candidates() as u32;
            let probes: Vec<f64> = lib
                .frag_mz
                .iter()
                .step_by(3)
                .enumerate()
                .map(|(i, &m)| m as f64 * (1.0 + [0.0, 0.9, -0.9, 1.3][i % 4] * tol * 1e-6))
                .chain([0.0, 50.0, 1e5, f64::NAN, f64::INFINITY])
                .collect();

            for &with_intensity in &[true, false] {
                for &(lo, hi) in &[(0u32, n), (10, n - 5), (20, 20)] {
                    let full = LocalIndex::build(lib, &bins, tol, lo, hi, with_intensity);
                    let all_kept =
                        LocalIndex::build_filtered(lib, &bins, tol, lo, hi, with_intensity, |_| {
                            true
                        });
                    assert_same_local(
                        &all_kept,
                        &full,
                        &format!("{label} keep_all int={with_intensity} {lo}..{hi}"),
                    );

                    let none_kept =
                        LocalIndex::build_filtered(lib, &bins, tol, lo, hi, with_intensity, |_| {
                            false
                        });
                    assert!(none_kept.is_empty());
                    assert_eq!(none_kept.heap_bytes(), 0);
                    for &q in &probes {
                        let mut p = &none_kept;
                        p.probe_binned(q, bins.bin(q) as u32, |_, _, _, _| {
                            panic!("empty filtered index must emit nothing");
                        });
                    }

                    let keep = |c: u32| c.is_multiple_of(7) || c == lo || (hi > lo && c == hi - 1);
                    let filtered =
                        LocalIndex::build_filtered(lib, &bins, tol, lo, hi, with_intensity, keep);
                    let mut n_full = 0usize;
                    let mut n_filt = 0usize;
                    for &q in &probes {
                        let bin = bins.bin(q) as u32;
                        let mut want = Vec::new();
                        let mut pf = &full;
                        pf.probe_binned(q, bin, |c, m, it, fr| {
                            n_full += 1;
                            if keep(c) {
                                want.push((c, m.to_bits(), it.to_bits(), fr));
                            }
                        });
                        let mut got = Vec::new();
                        let mut p = &filtered;
                        p.probe_binned(q, bin, |c, m, it, fr| {
                            got.push((c, m.to_bits(), it.to_bits(), fr));
                        });
                        n_filt += got.len();
                        assert_eq!(
                            got, want,
                            "{label} sparse int={with_intensity} {lo}..{hi} q={q}"
                        );
                    }
                    if hi > lo {
                        assert!(
                            n_filt > 0 && n_filt < n_full,
                            "{label}: {n_filt} vs {n_full}"
                        );
                    }
                }
            }
        }

        // Payload-released library works with `with_intensity = false`.
        let bins = FragIndex::geometry(&rand_mz_only, tol);
        let keep = |c: u32| c.is_multiple_of(7);
        let from_full = LocalIndex::build_filtered(&rand_lib, &bins, tol, 0, 600, false, keep);
        let from_mz = LocalIndex::build_filtered(&rand_mz_only, &bins, tol, 0, 600, false, keep);
        assert_same_local(&from_mz, &from_full, "payload_released filtered");
    }

    #[test]
    fn local_index_build_rt_slabs_and_window_filter_match_guard_in_3d_and_4d() {
        let tol = 20.0;
        let mut cands: Vec<(Vec<(f64, f32)>, f64)> = Vec::new();
        for i in 0..240usize {
            let frags = if i == 0 || i == 119 || i == 239 {
                Vec::new()
            } else {
                vec![
                    (250.0 + (i % 40) as f64 * 12.5, (i + 1) as f32),
                    (900.0 + (i % 30) as f64 * 8.0, 0.25 + (i % 7) as f32),
                ]
            };
            cands.push((frags, 400.0 + i as f64 * 0.5));
        }
        let lib = lib_from(&cands);
        let bins = FragIndex::geometry(&lib, tol);
        let n = lib.n_candidates();

        // Direct IEEE-754 interval boundary checks (touching vs 1-ULP gap, f32->f64 exactness).
        let base_im = 1.0f32;
        let next_im = f32::from_bits(base_im.to_bits() + 1);
        let prev_im_f64 = f64::from_bits((base_im as f64).to_bits() - 1);
        let just_above_f64 = f64::from_bits((base_im as f64).to_bits() + 1);
        let mid_im = 0.5 * (base_im as f64 + next_im as f64);
        assert!(im_interval_overlaps(
            base_im,
            base_im,
            base_im as f64,
            base_im as f64
        ));
        assert!(im_interval_overlaps(
            base_im,
            base_im,
            prev_im_f64,
            base_im as f64
        ));
        assert!(!im_interval_overlaps(
            base_im,
            base_im,
            just_above_f64,
            next_im as f64
        ));
        assert!(!im_interval_overlaps(
            base_im,
            base_im,
            mid_im,
            next_im as f64
        ));
        assert!(!im_interval_overlaps(f32::NAN, base_im, 5.0, 6.0));
        assert!(im_interval_overlaps(f32::NAN, f32::NAN, 5.0, 6.0));
        assert!(im_interval_overlaps(
            f32::NEG_INFINITY,
            f32::INFINITY,
            0.5,
            0.6
        ));
        assert!(rt_interval_overlaps(100.0, 200.0, 200.0, 300.0));
        assert!(rt_interval_overlaps(100.0, 200.0, 50.0, 100.0));
        assert!(!rt_interval_overlaps(100.0, 200.0, 200.0 + 1e-12, 300.0));
        assert!(rt_window_overlaps_padded(100.0, 200.0, 15.0, 215.0, 300.0));
        assert!(!rt_window_overlaps_padded(
            100.0, 200.0, -15.0, 205.0, 300.0
        ));
        assert!(!rt_window_overlaps_padded(
            100.0,
            200.0,
            f64::NAN,
            205.0,
            300.0
        ));

        // Build RtWindows covering every RT and IM edge case.
        let mut rt_lo = Vec::with_capacity(n);
        let mut rt_hi = Vec::with_capacity(n);
        let mut im_lo = Vec::with_capacity(n);
        let mut im_hi = Vec::with_capacity(n);
        for i in 0..n {
            let (rlo, rhi) = match i % 14 {
                0 => (120.0, 140.0),                     // inside slab 0
                1 => (200.0, 250.0),                     // touches slab 0 hi / inside slab 1
                2 => (150.0, 200.0),                     // touches slab 1 lo
                3 => (180.0, 420.0),                     // multi-slab
                4 => (950.0, 990.0),                     // zero-slab (above all slabs)
                5 => (f64::NEG_INFINITY, f64::INFINITY), // unbounded
                6 => (f64::NEG_INFINITY, 300.0),         // half-unbounded low
                7 => (600.0, f64::INFINITY),             // half-unbounded high
                8 => (f64::NAN, f64::NAN),               // NaN RT both
                9 => (f64::NAN, 300.0),                  // NaN RT lo
                10 => (500.0, f64::NAN),                 // NaN RT hi
                11 => (600.0, 500.0),                    // inverted RT
                12 => (550.0, 450.0),                    // inverted RT inside slab
                _ => (308.0, 312.0),                     // trace-pad test around 300.0
            };
            let (ilo, ihi) = match i % 7 {
                0 => (0.75f32, 0.85f32),                 // disjoint below slot [0.90, 1.05]
                1 => (0.85, 0.90),                       // touches slot_lo
                2 => (1.05, 1.15),                       // touches slot_hi
                3 => (0.95, 1.00),                       // strictly inside slot
                4 => (f32::NEG_INFINITY, f32::INFINITY), // unbounded IM
                5 => (f32::NAN, 0.80),                   // NaN IM
                _ => (1.10, 1.25),                       // disjoint above slot
            };
            rt_lo.push(rlo);
            rt_hi.push(rhi);
            im_lo.push(ilo);
            im_hi.push(ihi);
        }
        let win_3d =
            RtWindows::from_vecs(vec![0.0; n], rt_lo.clone(), rt_hi.clone(), None, None, None);
        let win_4d =
            RtWindows::from_vecs(vec![0.0; n], rt_lo, rt_hi, Some(im_lo), Some(im_hi), None);

        let spec = LocalIndexSpec {
            lib: &lib,
            bins: &bins,
            tol_ppm: tol,
            cand_lo: 0,
            cand_hi: n as u32,
            with_intensity: true,
        };
        let unfiltered = LocalIndex::build(&lib, &bins, tol, 0, n as u32, true);
        let restrict_keep = |c: u32| !c.is_multiple_of(5);
        let probes: Vec<f64> = (0..40)
            .map(|k| 250.0 + k as f64 * 12.5)
            .chain((0..30).map(|k| 900.0 + k as f64 * 8.0))
            .collect();

        let mono_slabs: Vec<(f64, f64)> = (0..8)
            .map(|s| (100.0 + s as f64 * 100.0, 200.0 + s as f64 * 100.0))
            .collect();
        let weird_slabs = vec![
            (500.0, 700.0),
            (100.0, 300.0),
            (200.0, 600.0),
            (f64::NEG_INFINITY, f64::INFINITY),
            (f64::NAN, f64::NAN),
        ];
        let single_slab = vec![(200.0, 300.0)];
        let empty_slabs: Vec<(f64, f64)> = Vec::new();
        let slab_sets: &[(&str, &[(f64, f64)])] = &[
            ("empty", &empty_slabs),
            ("single", &single_slab),
            ("mono8", &mono_slabs),
            ("weird", &weird_slabs),
        ];

        let configs = [
            ("3d", &win_3d, false, None),
            (
                "4d_gated",
                &win_4d,
                true,
                Some((0.90f32 as f64, 1.05f32 as f64)),
            ),
            (
                "4d_ungated",
                &win_4d,
                false,
                Some((0.90f32 as f64, 1.05f32 as f64)),
            ),
            ("4d_no_slot", &win_4d, true, None),
            ("4d_nan_slot", &win_4d, true, Some((f64::NAN, f64::NAN))),
        ];

        for &(cfg_name, win, im_gate, slot_im) in &configs {
            for &pad in &[0.0f64, 15.0, -5.0, f64::NAN] {
                let filter = LocalWindowFilter {
                    windows: win,
                    im_gate,
                    pad,
                    slot_im,
                };
                for &(slab_name, slabs) in slab_sets {
                    let built = LocalIndex::build_rt_slabs(
                        spec,
                        slabs,
                        pad,
                        |c| restrict_keep(c) && filter.admits_im(c),
                        |c| win.rt_bounds(c as usize),
                    );
                    let built_win =
                        LocalIndex::build_rt_slabs_for_windows(spec, slabs, &filter, restrict_keep);
                    assert_eq!(built.len(), slabs.len());
                    assert_eq!(built_win.len(), slabs.len());
                    let mut streamed: Vec<(usize, LocalIndex)> = Vec::new();
                    LocalIndex::for_each_rt_slab_for_windows(
                        spec,
                        slabs,
                        &filter,
                        restrict_keep,
                        |s, ix| streamed.push((s, ix)),
                    );
                    assert_eq!(streamed.len(), slabs.len());

                    for (s, &(slab_lo, slab_hi)) in slabs.iter().enumerate() {
                        let ref_ix = LocalIndex::build_for_windows(
                            spec,
                            &filter,
                            Some((slab_lo, slab_hi)),
                            restrict_keep,
                        );
                        assert_same_local(
                            &built[s],
                            &ref_ix,
                            &format!("{cfg_name} pad={pad} {slab_name} slab {s} raw"),
                        );
                        assert_same_local(
                            &built_win[s],
                            &ref_ix,
                            &format!("{cfg_name} pad={pad} {slab_name} slab {s} win"),
                        );
                        assert_eq!(streamed[s].0, s);
                        assert_same_local(
                            &streamed[s].1,
                            &ref_ix,
                            &format!("{cfg_name} pad={pad} {slab_name} slab {s} stream"),
                        );

                        // Simulate extract::Guard over boundary, midpoint, and (when unbounded) NaN RTs.
                        let mut test_rts: Vec<f64> = Vec::new();
                        if slab_lo.is_finite() && slab_hi.is_finite() {
                            test_rts.extend([slab_lo, 0.5 * (slab_lo + slab_hi), slab_hi]);
                        } else {
                            test_rts.extend([150.0, 300.0, 500.0, f64::NAN]);
                        }
                        let test_ims: &[Option<f32>] = match (im_gate, slot_im) {
                            (true, Some((lo, hi))) if lo.is_finite() && hi.is_finite() => {
                                &[Some(0.90), Some(0.97), Some(1.05)]
                            }
                            _ => &[Some(0.80), Some(0.97), Some(1.20), Some(f32::NAN), None],
                        };
                        for &rt in &test_rts {
                            for &pim in test_ims {
                                let eff_im = if im_gate { pim } else { None };
                                let guard_ok = |cid: u32| -> bool {
                                    let ci = cid as usize;
                                    restrict_keep(cid)
                                        && (win.admits(ci, rt, eff_im)
                                            || (pad > 0.0
                                                && win.admits_padded(ci, rt, eff_im, pad)))
                                };
                                for &q in &probes {
                                    let bin = bins.bin(q) as u32;
                                    let mut want = Vec::new();
                                    let mut pu = &unfiltered;
                                    pu.probe_binned(q, bin, |cid, m, it, fr| {
                                        if guard_ok(cid) {
                                            want.push((cid, m.to_bits(), it.to_bits(), fr));
                                        }
                                    });
                                    let mut got = Vec::new();
                                    let mut ps = &built_win[s];
                                    ps.probe_binned(q, bin, |cid, m, it, fr| {
                                        if guard_ok(cid) {
                                            got.push((cid, m.to_bits(), it.to_bits(), fr));
                                        }
                                    });
                                    assert_eq!(
                                        got, want,
                                        "{cfg_name} pad={pad} {slab_name} s={s} rt={rt} pim={pim:?} q={q}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // Verify strict posting reduction on a clean calibrated 4D cohort over 8 slabs.
        let cal_rt_lo: Vec<f64> = (0..n).map(|i| 110.0 + (i % 8) as f64 * 100.0).collect();
        let cal_rt_hi: Vec<f64> = cal_rt_lo.iter().map(|&x| x + 20.0).collect();
        let cal_im_lo: Vec<f32> = (0..n)
            .map(|i| if i.is_multiple_of(2) { 0.92 } else { 0.70 })
            .collect();
        let cal_im_hi: Vec<f32> = cal_im_lo.iter().map(|&x| x + 0.06).collect();
        let cal_win = RtWindows::from_vecs(
            vec![0.0; n],
            cal_rt_lo,
            cal_rt_hi,
            Some(cal_im_lo),
            Some(cal_im_hi),
            None,
        );
        let cal_filter = LocalWindowFilter {
            windows: &cal_win,
            im_gate: true,
            pad: 5.0,
            slot_im: Some((0.90, 1.00)),
        };
        let cal_slabs =
            LocalIndex::build_rt_slabs_for_windows(spec, &mono_slabs, &cal_filter, |_| true);
        let sum_postings: usize = cal_slabs.iter().map(LocalIndex::len).sum();
        assert!(
            sum_postings * 4 < mono_slabs.len() * unfiltered.len(),
            "expected strict posting reduction: sum={sum_postings} vs {}*{}",
            mono_slabs.len(),
            unfiltered.len()
        );
    }

    #[test]
    fn exact_f32_ppm_bounds_matches_within_ppm_exhaustively_at_boundaries() {
        let tols = [
            0.0,
            1e-4,
            0.01,
            0.1,
            5.0,
            7.5,
            20.0,
            50.0,
            1000.0,
            1e6,
            f64::INFINITY,
            f64::NAN,
        ];
        for peak in [500.0, 0.0, -500.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                exact_f32_ppm_bounds(peak, -1.0),
                None,
                "negative tol must return None at peak={peak}"
            );
        }
        let min_pos = f32::from_bits(1);
        let mut peaks: Vec<f64> = vec![
            0.0,
            -0.0,
            -500.0,
            -f64::MIN_POSITIVE,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            min_pos as f64,
            min_pos as f64 * 0.5,
            f32::from_bits(5) as f64,
            1e-46,
            1e-40,
            f32::MAX as f64,
            f32::MAX as f64 * (1.0 + 1e-5),
            1e40,
        ];
        let mut base = 100.0f32;
        while base <= 2000.0 {
            let next = base.next_up();
            let mid = 0.5 * (base as f64 + next as f64);
            peaks.push(base as f64);
            peaks.push(mid);
            for d in [-3i64, -2, -1, 1, 2, 3] {
                let bits = (base as f64).to_bits() as i64 + d;
                if bits >= 0 {
                    peaks.push(f64::from_bits(bits as u64));
                }
            }
            base = f32::from_bits(base.to_bits() + 400_000);
        }

        let specials = [
            0.0f32,
            -0.0,
            min_pos,
            -min_pos,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];

        let check_x = |x: f32, peak_mz: f64, tol: f64, bounds: Option<(f32, f32)>| {
            let want = within_ppm(x as f64, peak_mz, tol);
            let got = bounds.is_some_and(|(lo, hi)| x >= lo && x <= hi);
            assert_eq!(
                got, want,
                "mismatch at peak_mz={peak_mz:e} tol={tol} x={x:e} bounds={bounds:?}"
            );
        };

        for &tol in &tols {
            for &peak_mz in &peaks {
                let bounds = exact_f32_ppm_bounds(peak_mz, tol);
                for &x in &specials {
                    check_x(x, peak_mz, tol, bounds);
                }
                match bounds {
                    Some((lo, hi)) => {
                        let mut cur = lo;
                        for _ in 0..8 {
                            check_x(cur, peak_mz, tol, bounds);
                            cur = cur.next_down();
                        }
                        let mut cur = lo;
                        for _ in 0..8 {
                            check_x(cur, peak_mz, tol, bounds);
                            cur = cur.next_up();
                        }
                        let mut cur = hi;
                        for _ in 0..8 {
                            check_x(cur, peak_mz, tol, bounds);
                            cur = cur.next_down();
                        }
                        let mut cur = hi;
                        for _ in 0..8 {
                            check_x(cur, peak_mz, tol, bounds);
                            cur = cur.next_up();
                        }
                    }
                    None => {
                        let center = (peak_mz as f32).clamp(-f32::MAX, f32::MAX);
                        if center.is_finite() {
                            let mut cur = center;
                            for _ in 0..8 {
                                check_x(cur, peak_mz, tol, bounds);
                                cur = cur.next_down();
                            }
                            let mut cur = center;
                            for _ in 0..8 {
                                check_x(cur, peak_mz, tol, bounds);
                                cur = cur.next_up();
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn scan_mz_range_matches_scalar_across_lengths_0_to_67() {
        let lens = [0usize, 1, 7, 8, 9, 15, 16, 17, 63, 64, 67];
        let (lo, hi) = (100.0f32, 100.002f32);
        let run_cmp = |mzs: &[f32], what: &str| {
            let mut got = Vec::new();
            scan_mz_range(mzs, lo, hi, |i, m| got.push((i, m.to_bits())));
            let mut want = Vec::new();
            for (i, &m) in mzs.iter().enumerate() {
                if m >= lo && m <= hi {
                    want.push((i, m.to_bits()));
                }
            }
            assert_eq!(got, want, "{what}");
        };
        for &len in &lens {
            run_cmp(&vec![50.0f32; len], &format!("all_miss len={len}"));
            run_cmp(&vec![100.001f32; len], &format!("all_hit len={len}"));
            let alt: Vec<f32> = (0..len)
                .map(|i| if i.is_multiple_of(2) { 100.001 } else { 200.0 })
                .collect();
            run_cmp(&alt, &format!("alt len={len}"));
            let specials: Vec<f32> = (0..len)
                .map(|i| match i % 5 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    3 => lo,
                    _ => hi,
                })
                .collect();
            run_cmp(&specials, &format!("specials len={len}"));
        }
        // Single-lane hit at every bit position `0..8` inside a chunk and across multiple chunks.
        for bit in 0..8 {
            let mut v = vec![50.0f32; 17];
            v[bit] = 100.0005;
            v[8 + bit] = 100.0015;
            run_cmp(&v, &format!("single_lane bit={bit}"));
        }
    }

    #[test]
    fn accumulate_count_once_qualified_matches_full_count_once_bit_for_bit() {
        let tol = 20.0;
        let lib = random_lib(1_500, 0x11aa);
        let ord = FragIndex::build_mz_only_with_ordinals(&lib, tol);
        let bins = FragIndex::geometry(&lib, tol);
        // Duplicate peaks (1 ppm apart) create candidates where raw_hits >= min_count > distinct.
        let mut scans: Vec<Vec<(f64, f32)>> = dense_scans(&lib, 16, 250)
            .into_iter()
            .map(|s| {
                let mut v: Vec<(f64, f32)> = s
                    .iter()
                    .flat_map(|&(m, i)| {
                        [
                            (m, i),
                            (m * (1.0 + 1e-6), i * 0.5 + 1.0),
                            (m * (1.0 - 1e-6), i * 0.25 + 2.0),
                        ]
                    })
                    .collect();
                v.sort_by(|a, b| a.0.total_cmp(&b.0));
                v
            })
            .collect();
        // Add an empty scan to exercise the empty-hits reduction path.
        scans.push(Vec::new());

        let windows = [(0u32, 1_500u32), (200, 900), (500, 500), (1_499, 1_500)];
        for &min_count in &[0usize, 1, 2, 3, 4, 6] {
            let mut sc_ref = SeedScratch::with_min_count(8, min_count);
            let mut sc_q = SeedScratch::with_min_count(8, min_count);
            let mut sc_wq = SeedScratch::with_min_count(8, min_count);
            let mut sc_lq = SeedScratch::with_min_count(8, min_count);
            let mut nw = ord.window_narrow_any(0, 0);
            for &(lo, hi) in &windows {
                nw.set_window(lo, hi);
                let local = LocalIndex::build_seed(&lib, &bins, tol, lo, hi, true);
                for (k, peaks) in scans.iter().enumerate() {
                    sc_ref.accumulate_count_once(&ord, peaks, lo, hi);
                    sc_q.accumulate_count_once_qualified(&ord, peaks, lo, hi);
                    sc_wq.accumulate_count_once_win_qualified(&ord, &mut nw, peaks);
                    sc_lq.accumulate_count_once_local_qualified(&local, &bins, peaks);

                    let mut want_q = sc_ref.qualified().to_vec();
                    want_q.sort_unstable();
                    for (label, sc) in [("global", &sc_q), ("win", &sc_wq), ("local", &sc_lq)] {
                        assert_eq!(
                            sc.qualified(),
                            &want_q[..],
                            "{label} min={min_count} win={lo}..{hi} scan={k}"
                        );
                        assert!(sc.touched().is_empty(), "{label}: touched must stay empty");
                        for &c in sc.qualified() {
                            assert_eq!(sc.count(c), sc_ref.count(c));
                            assert_eq!(sc.obs_sum(c).to_bits(), sc_ref.obs_sum(c).to_bits());
                        }
                    }
                }
            }
        }

        // Epoch wrap-around (`epoch = u32::MAX`) stays exact.
        let mut sc_wrap = SeedScratch::with_min_count(8, 3);
        let mut sc_fresh = SeedScratch::with_min_count(8, 3);
        sc_wrap.accumulate_count_once_qualified(&ord, &scans[0], 0, 1_500);
        sc_wrap.epoch = u32::MAX;
        sc_wrap.accumulate_count_once_qualified(&ord, &scans[1], 0, 1_500);
        sc_wrap.accumulate_count_once_qualified(&ord, &scans[2], 200, 900);
        sc_fresh.accumulate_count_once(&ord, &scans[2], 200, 900);
        let mut want_q = sc_fresh.qualified().to_vec();
        want_q.sort_unstable();
        assert_eq!(sc_wrap.qualified(), &want_q[..]);
        for &c in sc_wrap.qualified() {
            assert_eq!(sc_wrap.count(c), sc_fresh.count(c));
            assert_eq!(sc_wrap.obs_sum(c).to_bits(), sc_fresh.obs_sum(c).to_bits());
        }

        // Outlier scan >100k hits shrinks `hits` capacity back to <= HITS_RETAIN_CAP.
        let mut sc_cap = SeedScratch::with_min_count(16, 4);
        let mut many_peaks: Vec<(f64, f32)> = Vec::new();
        for i in 0..400 {
            let m = lib.frag_mz[i % lib.frag_mz.len()] as f64;
            many_peaks.push((m, 1.0 + i as f32 * 0.1));
        }
        sc_cap.hits.reserve(120_000);
        assert!(sc_cap.hits.capacity() > HITS_RETAIN_CAP);
        sc_cap.accumulate_count_once_qualified(&ord, &many_peaks, 0, 1_500);
        assert!(
            sc_cap.hits.capacity() <= HITS_RETAIN_CAP,
            "capacity {} exceeded HITS_RETAIN_CAP {}",
            sc_cap.hits.capacity(),
            HITS_RETAIN_CAP
        );
    }

    #[test]
    fn compact_ordinals_and_local_cands_handle_u8_u16_and_u16_u32_thresholds() {
        let tol = 20.0;
        let mk_lib_with_max_frags = |n_frags: usize| -> Library {
            let mut frags = Vec::with_capacity(n_frags);
            for k in 0..n_frags {
                frags.push((200.0 + k as f64 * 5.0, (k + 1) as f32));
            }
            lib_from(&[(frags, 400.0), (vec![(500.0, 1.0)], 500.0)])
        };

        // 256 fragments -> FragOrdinals::U8 (max ordinal 255).
        let lib256 = mk_lib_with_max_frags(256);
        let ser256 = FragIndex::build_serial(&lib256, tol);
        let par256 = FragIndex::build_chunked(&lib256, tol, Some(2), true, true);
        assert!(matches!(ser256.post_frag, FragOrdinals::U8(_)));
        assert_same_index(&par256, &ser256, "256 frags U8");
        let bins256 = FragIndex::geometry(&lib256, tol);
        let loc256 = LocalIndex::build(&lib256, &bins256, tol, 0, 2, true);
        assert!(matches!(loc256.post_frag, FragOrdinals::U8(_)));
        let q255 = 200.0 + 255.0 * 5.0;
        let mut g_hits = Vec::new();
        par256.probe_peak_cand_frag(q255, 0, 2, |c, f| g_hits.push((c, f)));
        let mut l_hits = Vec::new();
        loc256.probe_cand_frag_binned(q255, bins256.bin(q255) as u32, |c, f| l_hits.push((c, f)));
        assert_eq!(g_hits, vec![(0, 255)]);
        assert_eq!(l_hits, g_hits);

        // 257 fragments -> FragOrdinals::U16 (max ordinal 256).
        let lib257 = mk_lib_with_max_frags(257);
        let ser257 = FragIndex::build_serial(&lib257, tol);
        let par257 = FragIndex::build_chunked(&lib257, tol, Some(2), true, true);
        assert!(matches!(ser257.post_frag, FragOrdinals::U16(_)));
        assert_same_index(&par257, &ser257, "257 frags U16");
        let bins257 = FragIndex::geometry(&lib257, tol);
        let loc257 = LocalIndex::build(&lib257, &bins257, tol, 0, 2, true);
        assert!(matches!(loc257.post_frag, FragOrdinals::U16(_)));
        let q256 = 200.0 + 256.0 * 5.0;
        let mut g_hits = Vec::new();
        par257.probe_peak_cand_frag(q256, 0, 2, |c, f| g_hits.push((c, f)));
        let mut l_hits = Vec::new();
        loc257.probe_cand_frag_binned(q256, bins257.bin(q256) as u32, |c, f| l_hits.push((c, f)));
        assert_eq!(g_hits, vec![(0, 256)]);
        assert_eq!(l_hits, g_hits);

        // LocalCands threshold: 65_536 -> U16, 65_537 -> U32.
        let n_wide = 65_537usize;
        let mut cs = Vec::with_capacity(n_wide);
        let mut frag_mz = Vec::new();
        let mut frag_int = Vec::new();
        let mut frag_name_id = Vec::new();
        for i in 0..n_wide {
            let start = frag_mz.len();
            let nf = if i == 1 || i == 65_535 || i == 65_536 {
                frag_mz.push(500.0 + (i % 3) as f32);
                frag_int.push(1.0 + (i % 5) as f32);
                frag_name_id.push(0);
                1
            } else {
                0
            };
            cs.push(Candidate {
                candidate_id: i as u32,
                base_peptide_id: i as u32,
                peptidoform: String::new(),
                charge: 2,
                precursor_mz: 400.0 + i as f64 * 1e-4,
                predicted_irt: 0.0,
                is_decoy: false,
                protein: String::new(),
                frag_start: start,
                n_frag: nf,
            });
        }
        let lib_w =
            Library::from_candidates(cs, frag_mz, frag_int, frag_name_id, vec!["f".to_string()]);
        let bins_w = FragIndex::geometry(&lib_w, tol);
        let idx_w = FragIndex::build(&lib_w, tol);

        let loc_u16 = LocalIndex::build(&lib_w, &bins_w, tol, 0, 65_536, true);
        let loc_u32 = LocalIndex::build(&lib_w, &bins_w, tol, 0, 65_537, true);
        assert!(matches!(loc_u16.post_cand, LocalCands::U16(_)));
        assert!(matches!(loc_u32.post_cand, LocalCands::U32(_)));
        assert_eq!(
            loc_u16.heap_bytes(),
            loc_u16.start.len() * 4 + loc_u16.len() * (2 + 4 + 4 + 1)
        );
        assert_eq!(
            loc_u32.heap_bytes(),
            loc_u32.start.len() * 4 + loc_u32.len() * (4 + 4 + 4 + 1)
        );

        for (lo, hi, loc) in [(0u32, 65_536u32, &loc_u16), (0u32, 65_537u32, &loc_u32)] {
            for &q in &[500.0f64, 501.0, 502.0] {
                let mut want = Vec::new();
                idx_w.probe_peak(q, lo, hi, |c, m, it, f| {
                    want.push((c, m.to_bits(), it.to_bits(), f))
                });
                let mut got = Vec::new();
                let mut p = loc;
                p.probe_binned(q, idx_w.bin_of(q), |c, m, it, f| {
                    got.push((c, m.to_bits(), it.to_bits(), f))
                });
                assert_eq!(got, want, "range {lo}..{hi} q={q}");
            }
        }
    }

    #[test]
    fn build_chunked_super_bin_scatter_reproduces_serial_bit_for_bit() {
        // >= 65_536 postings and >= 4096 bins (tol = 7.5 ppm over 150..2000 m/z) so BOTH
        // parallel blocked prefix sum AND 2-level super-bin buffered scatter run.
        let n_cand = 14_000usize;
        let mut state = 0x509e_4b1a_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let cands: Vec<(Vec<(f64, f32)>, f64)> = (0..n_cand)
            .map(|i| {
                let frags: Vec<(f64, f32)> = (0..5)
                    .map(|_| (150.0 + 1850.0 * next(), next() as f32))
                    .collect();
                (frags, 400.0 + i as f64 * 0.01)
            })
            .collect();
        let lib = lib_from(&cands);
        assert!(lib.frag_mz.len() >= MIN_CHUNK_POSTINGS);
        let tol = 7.5;
        let serial = FragIndex::build_serial(&lib, tol);
        assert!(serial.bins.n_bins > PREFIX_BLOCK);
        for chunks in [1usize, 2, 7, 16] {
            let par = FragIndex::build_chunked(&lib, tol, Some(chunks), true, true);
            assert_same_index(&par, &serial, &format!("super_bin chunks={chunks}"));
            let mz_only = FragIndex::build_chunked(&lib, tol, Some(chunks), false, false);
            assert!(!mz_only.has_payload() && !mz_only.has_ordinals());
            assert_eq!(mz_only.bin_start, serial.bin_start);
            assert_eq!(mz_only.post_cand, serial.post_cand);
            let ord_only = FragIndex::build_chunked(&lib, tol, Some(chunks), false, true);
            assert!(!ord_only.has_payload() && ord_only.has_ordinals());
            assert_eq!(ord_only.post_frag, serial.post_frag);
        }
        // Forced wide offsets parity.
        let wide =
            crate::offsets::force_wide(|| FragIndex::build_chunked(&lib, tol, Some(7), true, true));
        assert!(wide.bin_start.is_wide());
        assert!(wide.bin_start.iter().eq(serial.bin_start.iter()));
        assert_eq!(wide.post_cand, serial.post_cand);
        assert_eq!(wide.post_frag, serial.post_frag);
    }

    #[test]
    fn probe_win_tol_matches_fresh_wide_index_callback_set() {
        // Include one candidate with > 256 fragments to exercise FragOrdinals::U16 as well as U8.
        let mut cands_u8: Vec<(Vec<(f64, f32)>, f64)> = (0..24)
            .map(|i| {
                let frags: Vec<(f64, f32)> = (0..8)
                    .map(|k| {
                        (
                            200.0 + i as f64 * 11.3 + k as f64 * 23.7 + 1e-4 * (i * k) as f64,
                            1.0,
                        )
                    })
                    .collect();
                (frags, 400.0 + i as f64 * 0.5)
            })
            .collect();
        // Add tight edge-case fragments near low/high m/z.
        cands_u8.push((
            vec![(150.0, 1.0), (150.005, 1.0), (1999.95, 1.0), (2000.0, 1.0)],
            420.0,
        ));
        let mut cands_u16 = cands_u8.clone();
        let big_frags: Vec<(f64, f32)> = (0..270).map(|k| (220.0 + k as f64 * 1.5, 1.0)).collect();
        cands_u16.push((big_frags, 425.0));

        let lib_u8 = lib_from(&cands_u8);
        let lib_u16 = lib_from(&cands_u16);
        let peaks: Vec<f64> = vec![
            0.0,
            -1.0,
            f64::NAN,
            f64::INFINITY,
            150.0,
            150.0 * (1.0 + 30.0e-6),
            200.0 * (1.0 + 18.0e-6),
            200.0 * (1.0 + 35.0e-6),
            223.7 * (1.0 - 45.0e-6),
            350.0 * (1.0 + 120.0e-6),
            1999.95 * (1.0 + 50.0e-6),
            2000.0,
        ];
        let windows: &[(u32, u32)] = &[(0, 4), (3, 18), (0, 26), (5, 5)];
        for (tag, lib) in [("u8", &lib_u8), ("u16", &lib_u16)] {
            for &base_tol in &[0.01f64, 20.0] {
                let base_idx = FragIndex::build_mz_only_with_ordinals(lib, base_tol);
                assert_eq!(base_idx.tol_ppm().to_bits(), base_tol.to_bits());
                assert!(base_idx.has_ordinals());
                let mut nw_base = base_idx.window_narrow_any(0, 0);
                let factors = [0.5f64, 1.0, 1.5, 2.0, 3.7, 10.0, f64::INFINITY];
                for factor in factors {
                    let wide_tol = base_tol * factor;
                    let delta = wide_tol * 1e-6;
                    let inv = 1.0 / (1.0 + delta);
                    // Build fresh reference index only for finite tolerances; for infinite tolerance,
                    // compare against scanning all postings in [cand_lo, cand_hi) directly.
                    let wide_idx = wide_tol
                        .is_finite()
                        .then(|| FragIndex::build_mz_only_with_ordinals(lib, wide_tol));
                    let mut nw_wide = wide_idx.as_ref().map(|w| w.window_narrow_any(0, 0));
                    for &(lo, hi) in windows {
                        let hi = hi.min(lib.n_candidates() as u32);
                        let lo = lo.min(hi);
                        nw_base.set_window(lo, hi);
                        if let Some(ref mut nw) = nw_wide {
                            nw.set_window(lo, hi);
                        }
                        for &peak_mz in &peaks {
                            let mut got_c = Vec::new();
                            base_idx.probe_peak_cand_win_tol(
                                &mut nw_base,
                                peak_mz,
                                wide_tol,
                                delta,
                                inv,
                                |c| got_c.push(c),
                            );
                            got_c.sort_unstable();
                            let mut got_cf = Vec::new();
                            base_idx.probe_peak_cand_frag_win_tol(
                                &mut nw_base,
                                peak_mz,
                                wide_tol,
                                delta,
                                inv,
                                |c, p| got_cf.push((c, p)),
                            );
                            got_cf.sort_unstable();

                            let mut want_c = Vec::new();
                            let mut want_cf = Vec::new();
                            if let (Some(ref widx), Some(ref mut nww)) = (&wide_idx, &mut nw_wide) {
                                widx.probe_peak_cand_win(nww, peak_mz, |c| want_c.push(c));
                                widx.probe_peak_cand_frag_win(nww, peak_mz, |c, p| {
                                    want_cf.push((c, p))
                                });
                            } else if peak_mz.is_finite() && peak_mz > 0.0 {
                                for cid in lo..hi {
                                    for (ord, &fmz) in lib.cand_frags(cid).0.iter().enumerate() {
                                        if fmz.is_finite() && fmz > 0.0 {
                                            want_c.push(cid);
                                            want_cf.push((cid, ord as u16));
                                        }
                                    }
                                }
                            }
                            want_c.sort_unstable();
                            want_cf.sort_unstable();
                            assert_eq!(
                                got_c, want_c,
                                "cand mismatch tag={tag} base={base_tol} wide={wide_tol} win=({lo},{hi}) mz={peak_mz}"
                            );
                            assert_eq!(
                                got_cf, want_cf,
                                "cand_frag mismatch tag={tag} base={base_tol} wide={wide_tol} win=({lo},{hi}) mz={peak_mz}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn accumulate_win_tol_and_count_once_tol_match_fresh_wide_index_bits() {
        let cands: Vec<(Vec<(f64, f32)>, f64)> = (0..40)
            .map(|i| {
                let frags: Vec<(f64, f32)> = (0..8)
                    .map(|k| (250.0 + i as f64 * 0.7 + k as f64 * 17.3, 1.0))
                    .collect();
                (frags, 400.0 + i as f64 * 0.25)
            })
            .collect();
        let lib = lib_from(&cands);
        let base_idx = FragIndex::build_mz_only_with_ordinals(&lib, 20.0);
        let wide_tol = 40.0;
        let wide_idx = FragIndex::build_mz_only_with_ordinals(&lib, wide_tol);
        // Include duplicate/overlapping peaks shifted by +30 ppm (missed at 20 ppm, hit at 40 ppm).
        let mut peaks: Vec<(f64, f32)> = Vec::new();
        for i in (0..40).step_by(4) {
            for k in 0..5 {
                let mz = 250.0 + i as f64 * 0.7 + k as f64 * 17.3;
                peaks.push((mz * (1.0 + 30.0e-6), 100.0 + k as f32 * 13.5));
                if k % 2 == 0 {
                    peaks.push((mz * (1.0 + 28.0e-6), 55.25));
                }
            }
        }
        for &min_count in &[1usize, 3] {
            let mut nw_base = base_idx.window_narrow_any(0, 40);
            let mut nw_wide = wide_idx.window_narrow_any(0, 40);
            let mut sc_base = SeedScratch::with_min_count(40, min_count);
            let mut sc_wide = SeedScratch::with_min_count(40, min_count);

            sc_base.accumulate_win_tol(&base_idx, &mut nw_base, &peaks, wide_tol);
            sc_wide.accumulate_win(&wide_idx, &mut nw_wide, &peaks);
            let mut qb = sc_base.qualified().to_vec();
            let mut qw = sc_wide.qualified().to_vec();
            qb.sort_unstable();
            qw.sort_unstable();
            assert!(!qb.is_empty());
            assert_eq!(qb, qw);
            for &c in &qb {
                assert_eq!(sc_base.count(c), sc_wide.count(c));
                assert_eq!(sc_base.obs_sum(c).to_bits(), sc_wide.obs_sum(c).to_bits());
            }

            sc_base.accumulate_count_once_win_qualified_tol(
                &base_idx,
                &mut nw_base,
                &peaks,
                wide_tol,
            );
            sc_wide.accumulate_count_once_win_qualified(&wide_idx, &mut nw_wide, &peaks);
            let mut qb = sc_base.qualified().to_vec();
            let mut qw = sc_wide.qualified().to_vec();
            qb.sort_unstable();
            qw.sort_unstable();
            assert!(!qb.is_empty());
            assert_eq!(qb, qw);
            for &c in &qb {
                assert_eq!(sc_base.count(c), sc_wide.count(c));
                assert_eq!(sc_base.obs_sum(c).to_bits(), sc_wide.obs_sum(c).to_bits());
            }
        }
    }
}
