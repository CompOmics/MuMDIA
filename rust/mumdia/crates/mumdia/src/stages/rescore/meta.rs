//! Compact metadata columns, bit-packed row masks, deferred metadata loaders,
//! and streamed elution reader for Stage F `mumdia rescore` (`RS-02`).

use anyhow::{anyhow, Result};
use arrow::array::{Array, ArrayRef, Float32Array, Float64Array, Int32Array, UInt32Array};
use mumdia_core::config::RescoreConfig;
use mumdia_io::table::{require_no_nulls, BatchReader, StrBatch, StrInterner, TableFile};

use crate::stages::quant_pattern::FastSet;

use super::{refuse_row_disagreement, FlatStr, QMode, SCORED_CHUNK_ROWS, UNIQUE_BITSET_MAX_ID};

/// Bit-packed row selection mask (0.125 B/uncut row).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct KeepMask {
    bits: Vec<u64>,
    len: usize,
    kept: usize,
}

impl KeepMask {
    #[cfg(test)]
    pub(super) fn from_bools(mask: &[bool]) -> KeepMask {
        let mut bits = vec![0u64; mask.len().div_ceil(64)];
        let mut kept = 0usize;
        for (i, &k) in mask.iter().enumerate() {
            if k {
                bits[i / 64] |= 1u64 << (i % 64);
                kept += 1;
            }
        }
        KeepMask {
            bits,
            len: mask.len(),
            kept,
        }
    }

    /// Build a bit-packed [`KeepMask`] in parallel directly from a predicate (0.125 B/row,
    /// zero intermediate `Vec<bool>`).
    pub(super) fn from_predicate_par(len: usize, pred: impl Fn(usize) -> bool + Sync) -> KeepMask {
        use rayon::prelude::*;
        let mut bits = vec![0u64; len.div_ceil(64)];
        let kept: usize = bits
            .par_chunks_mut(1024)
            .enumerate()
            .map(|(ci, chunk)| {
                let w_base = ci * 1024;
                let mut ones = 0usize;
                for (wk, word_slot) in chunk.iter_mut().enumerate() {
                    let base = (w_base + wk) * 64;
                    let lim = 64.min(len - base);
                    let mut w = 0u64;
                    for b in 0..lim {
                        if pred(base + b) {
                            w |= 1u64 << b;
                        }
                    }
                    *word_slot = w;
                    ones += w.count_ones() as usize;
                }
                ones
            })
            .sum();
        KeepMask { bits, len, kept }
    }

    #[cfg(test)]
    pub(super) fn from_kept_indices(uncut_len: usize, keep: &[usize]) -> KeepMask {
        let mut bits = vec![0u64; uncut_len.div_ceil(64)];
        for &i in keep {
            debug_assert!(i < uncut_len);
            bits[i / 64] |= 1u64 << (i % 64);
        }
        KeepMask {
            bits,
            len: uncut_len,
            kept: keep.len(),
        }
    }

    pub(super) fn from_kept_u32(uncut_len: usize, keep: &[u32]) -> KeepMask {
        let mut bits = vec![0u64; uncut_len.div_ceil(64)];
        for &i in keep {
            let idx = i as usize;
            debug_assert!(idx < uncut_len);
            bits[idx / 64] |= 1u64 << (idx % 64);
        }
        KeepMask {
            bits,
            len: uncut_len,
            kept: keep.len(),
        }
    }

    pub(super) fn from_raw_bits(bits: Vec<u64>, len: usize, kept: usize) -> KeepMask {
        debug_assert_eq!(bits.len(), len.div_ceil(64));
        debug_assert_eq!(
            bits.iter().map(|w| w.count_ones() as usize).sum::<usize>(),
            kept
        );
        KeepMask { bits, len, kept }
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn kept(&self) -> usize {
        self.kept
    }

    #[inline]
    pub(super) fn get(&self, i: usize) -> bool {
        (self.bits[i / 64] >> (i % 64)) & 1 != 0
    }

    /// Number of set bits in `lo..hi`, counted word by word.
    pub(super) fn count_range(&self, lo: usize, hi: usize) -> usize {
        if lo >= hi {
            return 0;
        }
        debug_assert!(hi <= self.len);
        let w0 = lo / 64;
        let w1 = (hi - 1) / 64;
        let lo_mask = !0u64 << (lo % 64);
        let hi_shift = hi % 64;
        let hi_mask = if hi_shift == 0 {
            !0u64
        } else {
            (1u64 << hi_shift) - 1
        };
        if w0 == w1 {
            return (self.bits[w0] & lo_mask & hi_mask).count_ones() as usize;
        }
        let mut count = (self.bits[w0] & lo_mask).count_ones() as usize;
        for &w in &self.bits[w0 + 1..w1] {
            count += w.count_ones() as usize;
        }
        count + (self.bits[w1] & hi_mask).count_ones() as usize
    }

    pub(super) fn all_true_in(&self, lo: usize, hi: usize) -> bool {
        self.count_range(lo, hi) == hi - lo
    }

    pub(super) fn all_false_in(&self, lo: usize, hi: usize) -> bool {
        self.count_range(lo, hi) == 0
    }

    /// Push batch-local kept row offsets in `lo..hi` (relative to `lo`) into `out`.
    pub(super) fn push_kept_indices(&self, lo: usize, hi: usize, out: &mut Vec<u32>) {
        out.clear();
        if lo >= hi {
            return;
        }
        let w0 = lo / 64;
        let w1 = (hi - 1) / 64;
        let lo_mask = !0u64 << (lo % 64);
        let hi_shift = hi % 64;
        let hi_mask = if hi_shift == 0 {
            !0u64
        } else {
            (1u64 << hi_shift) - 1
        };
        for wi in w0..=w1 {
            let mut w = self.bits[wi];
            if wi == w0 {
                w &= lo_mask;
            }
            if wi == w1 {
                w &= hi_mask;
            }
            let base = wi * 64;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                w &= w - 1;
                out.push((base + tz - lo) as u32);
            }
        }
    }

    /// Compose sorted indices `keep` (into `0..self.kept`) back onto `0..self.len`.
    #[cfg(test)]
    pub(super) fn compose_kept(&self, keep: &[usize]) -> KeepMask {
        let mut bits = vec![0u64; self.bits.len()];
        let mut kept_pos = 0usize;
        let mut next_k = 0usize;
        for (wi, &word) in self.bits.iter().enumerate() {
            if next_k >= keep.len() {
                break;
            }
            let ones = word.count_ones() as usize;
            if kept_pos + ones <= keep[next_k] {
                kept_pos += ones;
                continue;
            }
            let mut w = word;
            while w != 0 && next_k < keep.len() {
                let tz = w.trailing_zeros() as usize;
                w &= w - 1;
                if kept_pos == keep[next_k] {
                    bits[wi] |= 1u64 << tz;
                    next_k += 1;
                }
                kept_pos += 1;
            }
        }
        debug_assert_eq!(next_k, keep.len(), "compose_kept: keep index out of range");
        KeepMask {
            bits,
            len: self.len,
            kept: keep.len(),
        }
    }

    /// Compose strictly ascending `u32` indices `keep` (into `0..self.kept`) back onto `0..self.len`.
    pub(super) fn compose_kept_u32(&self, keep: &[u32]) -> KeepMask {
        let mut bits = vec![0u64; self.bits.len()];
        let mut kept_pos = 0usize;
        let mut next_k = 0usize;
        for (wi, &word) in self.bits.iter().enumerate() {
            if next_k >= keep.len() {
                break;
            }
            let ones = word.count_ones() as usize;
            if kept_pos + ones <= keep[next_k] as usize {
                kept_pos += ones;
                continue;
            }
            let mut w = word;
            while w != 0 && next_k < keep.len() {
                let tz = w.trailing_zeros() as usize;
                w &= w - 1;
                if kept_pos == keep[next_k] as usize {
                    bits[wi] |= 1u64 << tz;
                    next_k += 1;
                }
                kept_pos += 1;
            }
        }
        debug_assert_eq!(
            next_k,
            keep.len(),
            "compose_kept_u32: keep index out of range"
        );
        KeepMask {
            bits,
            len: self.len,
            kept: keep.len(),
        }
    }

    /// Compose this mask (over uncut rows) with `sub` (over the rows `self` kept).
    /// Requires `sub.len() == self.kept()`.
    pub(super) fn compose_kept_mask(&self, sub: &KeepMask) -> KeepMask {
        debug_assert_eq!(sub.len(), self.kept());
        let mut bits = vec![0u64; self.bits.len()];
        let mut kept = 0usize;
        let mut sub_i = 0usize;
        for (wi, &word) in self.bits.iter().enumerate() {
            let mut w = word;
            let mut out_w = 0u64;
            while w != 0 {
                let tz = w.trailing_zeros();
                if sub.get(sub_i) {
                    out_w |= 1u64 << tz;
                    kept += 1;
                }
                sub_i += 1;
                w &= w - 1;
            }
            bits[wi] = out_w;
        }
        debug_assert_eq!(sub_i, self.kept());
        KeepMask {
            bits,
            len: self.len,
            kept,
        }
    }

    pub(super) fn bytes(&self) -> usize {
        self.bits.capacity() * std::mem::size_of::<u64>()
    }
}

/// Borrowed view over a bit-packed [`KeepMask`], or in tests over a plain `&[bool]` mask.
#[derive(Clone, Copy)]
pub(super) enum MaskRef<'a> {
    Bits(&'a KeepMask),
    #[cfg(test)]
    Bools(&'a [bool]),
}

impl MaskRef<'_> {
    pub(super) fn len(&self) -> usize {
        match self {
            MaskRef::Bits(m) => m.len(),
            #[cfg(test)]
            MaskRef::Bools(b) => b.len(),
        }
    }

    pub(super) fn all_true_in(&self, lo: usize, hi: usize) -> bool {
        match self {
            MaskRef::Bits(m) => m.all_true_in(lo, hi),
            #[cfg(test)]
            MaskRef::Bools(b) => b[lo..hi].iter().all(|&k| k),
        }
    }

    pub(super) fn all_false_in(&self, lo: usize, hi: usize) -> bool {
        match self {
            MaskRef::Bits(m) => m.all_false_in(lo, hi),
            #[cfg(test)]
            MaskRef::Bools(b) => b[lo..hi].iter().all(|&k| !k),
        }
    }

    pub(super) fn push_kept_indices(self, lo: usize, hi: usize, out: &mut Vec<u32>) {
        match self {
            MaskRef::Bits(m) => m.push_kept_indices(lo, hi, out),
            #[cfg(test)]
            MaskRef::Bools(b) => {
                out.clear();
                for (k, &keep) in b[lo..hi].iter().enumerate() {
                    if keep {
                        out.push(k as u32);
                    }
                }
            }
        }
    }
}

/// Coalesced file-local row-group spans `(offset, len)` that contain at least one kept row.
pub(super) fn active_rg_spans(
    t: &TableFile,
    file_start: usize,
    mask: MaskRef<'_>,
) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut off = 0usize;
    for rg_len in t.row_group_rows() {
        if rg_len > 0 && !mask.all_false_in(file_start + off, file_start + off + rg_len) {
            match spans.last_mut() {
                Some((sp_off, sp_len)) if *sp_off + *sp_len == off => *sp_len += rg_len,
                _ => spans.push((off, rg_len)),
            }
        }
        off += rg_len;
    }
    spans
}

/// Compact `v` in place over strictly ascending `u32` row indices `keep` and shrink capacity.
pub(super) fn compact_by_u32<T: Copy>(v: &mut Vec<T>, keep: &[u32]) {
    for (w, &r) in keep.iter().enumerate() {
        let r = r as usize;
        debug_assert!(r >= w);
        v[w] = v[r];
    }
    v.truncate(keep.len());
    v.shrink_to_fit();
}

/// Compact `v` in place according to `mask` and release unused capacity.
pub(super) fn compact_in_place<T>(v: &mut Vec<T>, mask: &KeepMask) {
    debug_assert_eq!(v.len(), mask.len());
    let mut i = 0usize;
    v.retain(|_| {
        let keep = mask.get(i);
        i += 1;
        keep
    });
    v.shrink_to_fit();
}

/// Dictionary-interned string column with dense first-appearance `u32` ids.
#[derive(Default)]
pub(super) struct InternedStr {
    ids: Vec<u32>,
    values: Vec<String>,
}

impl InternedStr {
    pub(super) fn from_parts(ids: Vec<u32>, values: Vec<String>) -> InternedStr {
        InternedStr { ids, values }
    }

    pub(super) fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub(super) fn get(&self, i: usize) -> &str {
        &self.values[self.ids[i] as usize]
    }

    pub(super) fn range(&self, lo: usize, hi: usize) -> impl ExactSizeIterator<Item = &str> {
        (lo..hi).map(|i| self.get(i))
    }

    pub(super) fn ids(&self) -> &[u32] {
        &self.ids
    }

    pub(super) fn values(&self) -> &[String] {
        &self.values
    }

    pub(super) fn bytes(&self) -> usize {
        self.ids.capacity() * std::mem::size_of::<u32>()
            + self.values.capacity() * std::mem::size_of::<String>()
            + self.values.iter().map(|s| s.capacity()).sum::<usize>()
    }

    pub(super) fn shrink(&mut self) {
        self.ids.shrink_to_fit();
        self.values.shrink_to_fit();
    }

    #[cfg(test)]
    pub(super) fn gather(&self, keep: &[usize]) -> InternedStr {
        let ids: Vec<u32> = keep.iter().map(|&i| self.ids[i]).collect();
        InternedStr {
            ids,
            values: self.values.clone(),
        }
    }

    #[cfg(test)]
    pub(super) fn gather_in_place(&mut self, keep: &[usize]) {
        let mut ids: Vec<u32> = keep.iter().map(|&i| self.ids[i]).collect();
        ids.shrink_to_fit();
        self.ids = ids;
    }

    pub(super) fn compact_in_place(&mut self, keep: &[u32]) {
        compact_by_u32(&mut self.ids, keep);
    }
}

/// String column stored either flat (single-run `peptidoform`) or interned (multi-run / `protein`).
pub(super) enum StrCol {
    Flat(FlatStr),
    Interned(InternedStr),
}

impl StrCol {
    pub(super) fn len(&self) -> usize {
        match self {
            StrCol::Flat(f) => f.len(),
            StrCol::Interned(i) => i.len(),
        }
    }

    #[inline]
    pub(super) fn get(&self, i: usize) -> &str {
        match self {
            StrCol::Flat(f) => f.get(i),
            StrCol::Interned(d) => d.get(i),
        }
    }

    pub(super) fn range(&self, lo: usize, hi: usize) -> impl ExactSizeIterator<Item = &str> {
        (lo..hi).map(|i| self.get(i))
    }

    pub(super) fn bytes(&self) -> usize {
        match self {
            StrCol::Flat(f) => f.bytes(),
            StrCol::Interned(d) => d.bytes(),
        }
    }

    pub(super) fn compact_in_place(&mut self, keep: &[u32]) {
        match self {
            StrCol::Flat(f) => f.compact_in_place(keep),
            StrCol::Interned(d) => d.compact_in_place(keep),
        }
    }
}

/// Charge column stored as 1 B/row when all values fit in `i8`, auto-widening to `i32`.
pub(super) enum ChargeCol {
    I8(Vec<i8>),
    I32(Vec<i32>),
}

impl ChargeCol {
    pub(super) fn with_capacity(cap: usize) -> ChargeCol {
        ChargeCol::I8(Vec::with_capacity(cap))
    }

    pub(super) fn push_i32(&mut self, v: i32) {
        match self {
            ChargeCol::I8(vec) => {
                if let Ok(b) = i8::try_from(v) {
                    vec.push(b);
                } else {
                    let mut wide = Vec::with_capacity(vec.len() + 1);
                    wide.extend(vec.iter().map(|&x| i32::from(x)));
                    wide.push(v);
                    *self = ChargeCol::I32(wide);
                }
            }
            ChargeCol::I32(vec) => vec.push(v),
        }
    }

    #[inline]
    pub(super) fn get(&self, i: usize) -> i32 {
        match self {
            ChargeCol::I8(v) => i32::from(v[i]),
            ChargeCol::I32(v) => v[i],
        }
    }

    pub(super) fn len(&self) -> usize {
        match self {
            ChargeCol::I8(v) => v.len(),
            ChargeCol::I32(v) => v.len(),
        }
    }

    #[cfg(test)]
    pub(super) fn gather(&self, keep: &[usize]) -> ChargeCol {
        match self {
            ChargeCol::I8(v) => ChargeCol::I8(keep.iter().map(|&i| v[i]).collect()),
            ChargeCol::I32(v) => ChargeCol::I32(keep.iter().map(|&i| v[i]).collect()),
        }
    }

    pub(super) fn compact_in_place(&mut self, keep: &[u32]) {
        match self {
            ChargeCol::I8(v) => compact_by_u32(v, keep),
            ChargeCol::I32(v) => compact_by_u32(v, keep),
        }
    }

    #[cfg(test)]
    pub(super) fn bytes(&self) -> usize {
        match self {
            ChargeCol::I8(v) => v.capacity() * std::mem::size_of::<i8>(),
            ChargeCol::I32(v) => v.capacity() * std::mem::size_of::<i32>(),
        }
    }

    pub(super) fn shrink(&mut self) {
        match self {
            ChargeCol::I8(v) => v.shrink_to_fit(),
            ChargeCol::I32(v) => v.shrink_to_fit(),
        }
    }
}

/// Top-K peak rank column: 0 B/row when all zero, auto-promoting to `u8` then `i32`.
pub(super) enum PeakRankCol {
    AllZero(usize),
    U8(Vec<u8>),
    I32(Vec<i32>),
}

impl Default for PeakRankCol {
    fn default() -> Self {
        PeakRankCol::AllZero(0)
    }
}

impl PeakRankCol {
    pub(super) fn push_zeros(&mut self, k: usize) {
        match self {
            PeakRankCol::AllZero(n) => *n += k,
            PeakRankCol::U8(v) => v.resize(v.len() + k, 0),
            PeakRankCol::I32(v) => v.resize(v.len() + k, 0),
        }
    }

    pub(super) fn push_i32(&mut self, val: i32) {
        match self {
            PeakRankCol::AllZero(n) => {
                if val == 0 {
                    *n += 1;
                } else if let Ok(b) = u8::try_from(val) {
                    let mut v = vec![0u8; *n];
                    v.push(b);
                    *self = PeakRankCol::U8(v);
                } else {
                    let mut v = vec![0i32; *n];
                    v.push(val);
                    *self = PeakRankCol::I32(v);
                }
            }
            PeakRankCol::U8(v) => {
                if let Ok(b) = u8::try_from(val) {
                    v.push(b);
                } else {
                    let mut wide = Vec::with_capacity(v.len() + 1);
                    wide.extend(v.iter().map(|&x| i32::from(x)));
                    wide.push(val);
                    *self = PeakRankCol::I32(wide);
                }
            }
            PeakRankCol::I32(v) => v.push(val),
        }
    }

    #[inline]
    pub(super) fn get(&self, i: usize) -> i32 {
        match self {
            PeakRankCol::AllZero(_) => 0,
            PeakRankCol::U8(v) => i32::from(v[i]),
            PeakRankCol::I32(v) => v[i],
        }
    }

    pub(super) fn len(&self) -> usize {
        match self {
            PeakRankCol::AllZero(n) => *n,
            PeakRankCol::U8(v) => v.len(),
            PeakRankCol::I32(v) => v.len(),
        }
    }

    #[cfg(test)]
    pub(super) fn gather(&self, keep: &[usize]) -> PeakRankCol {
        match self {
            PeakRankCol::AllZero(_) => PeakRankCol::AllZero(keep.len()),
            PeakRankCol::U8(v) => PeakRankCol::U8(keep.iter().map(|&i| v[i]).collect()),
            PeakRankCol::I32(v) => PeakRankCol::I32(keep.iter().map(|&i| v[i]).collect()),
        }
    }

    pub(super) fn compact_in_place(&mut self, keep: &[u32]) {
        match self {
            PeakRankCol::AllZero(n) => *n = keep.len(),
            PeakRankCol::U8(v) => compact_by_u32(v, keep),
            PeakRankCol::I32(v) => compact_by_u32(v, keep),
        }
    }

    pub(super) fn to_i32_vec(&self) -> Vec<i32> {
        match self {
            PeakRankCol::AllZero(n) => vec![0i32; *n],
            PeakRankCol::U8(v) => v.iter().map(|&x| i32::from(x)).collect(),
            PeakRankCol::I32(v) => v.clone(),
        }
    }

    #[cfg(test)]
    pub(super) fn bytes(&self) -> usize {
        match self {
            PeakRankCol::AllZero(_) => 0,
            PeakRankCol::U8(v) => v.capacity() * std::mem::size_of::<u8>(),
            PeakRankCol::I32(v) => v.capacity() * std::mem::size_of::<i32>(),
        }
    }

    pub(super) fn shrink(&mut self) {
        match self {
            PeakRankCol::AllZero(_) => {}
            PeakRankCol::U8(v) => v.shrink_to_fit(),
            PeakRankCol::I32(v) => v.shrink_to_fit(),
        }
    }
}

/// Run-length encoded `source` column (~16 B per contiguous run instead of 4 B/row).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SourceRuns {
    runs: Vec<(u32, usize)>,
    total: usize,
}

impl SourceRuns {
    pub(super) fn from_files(
        file_rows: &[usize],
        source_of: impl Fn(usize) -> u32,
        mask: Option<&KeepMask>,
    ) -> SourceRuns {
        let mut runs: Vec<(u32, usize)> = Vec::new();
        let mut off = 0usize;
        let mut total = 0usize;
        for (k, &len) in file_rows.iter().enumerate() {
            let kept = match mask {
                Some(m) => m.count_range(off, off + len),
                None => len,
            };
            off += len;
            if kept == 0 {
                continue;
            }
            let src = source_of(k);
            match runs.last_mut() {
                Some((prev_src, prev_len)) if *prev_src == src => *prev_len += kept,
                _ => runs.push((src, kept)),
            }
            total += kept;
        }
        SourceRuns { runs, total }
    }

    #[cfg(test)]
    pub(super) fn from_slice(source: &[u32]) -> SourceRuns {
        let mut runs: Vec<(u32, usize)> = Vec::new();
        for &src in source {
            match runs.last_mut() {
                Some((prev_src, prev_len)) if *prev_src == src => *prev_len += 1,
                _ => runs.push((src, 1)),
            }
        }
        SourceRuns {
            runs,
            total: source.len(),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.total
    }

    pub(super) fn is_single_source(&self) -> bool {
        self.runs.windows(2).all(|w| w[0].0 == w[1].0)
    }

    pub(super) fn runs_are_non_decreasing(&self) -> bool {
        self.runs.windows(2).all(|w| w[0].0 <= w[1].0)
    }

    pub(super) fn iter_runs(&self) -> impl Iterator<Item = (u32, usize, usize)> + '_ {
        let mut off = 0usize;
        self.runs.iter().map(move |&(src, len)| {
            let lo = off;
            off += len;
            (src, lo, off)
        })
    }

    #[cfg(test)]
    pub(super) fn gather(&self, keep: &[usize]) -> SourceRuns {
        let mut runs: Vec<(u32, usize)> = Vec::new();
        let mut run_idx = 0usize;
        let mut run_lo = 0usize;
        for &i in keep {
            if i < run_lo {
                run_idx = 0;
                run_lo = 0;
            }
            while run_idx < self.runs.len() && i >= run_lo + self.runs[run_idx].1 {
                run_lo += self.runs[run_idx].1;
                run_idx += 1;
            }
            let src = self.runs[run_idx].0;
            match runs.last_mut() {
                Some((ps, pl)) if *ps == src => *pl += 1,
                _ => runs.push((src, 1)),
            }
        }
        SourceRuns {
            runs,
            total: keep.len(),
        }
    }

    pub(super) fn gather_u32(&self, keep: &[u32]) -> SourceRuns {
        let mut runs: Vec<(u32, usize)> = Vec::new();
        let mut run_idx = 0usize;
        let mut run_lo = 0usize;
        for &r in keep {
            let i = r as usize;
            if i < run_lo {
                run_idx = 0;
                run_lo = 0;
            }
            while run_idx < self.runs.len() && i >= run_lo + self.runs[run_idx].1 {
                run_lo += self.runs[run_idx].1;
                run_idx += 1;
            }
            let src = self.runs[run_idx].0;
            match runs.last_mut() {
                Some((ps, pl)) if *ps == src => *pl += 1,
                _ => runs.push((src, 1)),
            }
        }
        SourceRuns {
            runs,
            total: keep.len(),
        }
    }

    pub(super) fn fill_range(&self, lo: usize, hi: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(hi.saturating_sub(lo));
        for (src, rlo, rhi) in self.iter_runs() {
            let a = rlo.max(lo);
            let b = rhi.min(hi);
            if a < b {
                out.resize(out.len() + (b - a), src);
            }
        }
        out
    }

    pub(super) fn to_vec(&self) -> Vec<u32> {
        self.fill_range(0, self.total)
    }
}

/// [`super::every_candidate_is_unique`] over run-length encoded [`SourceRuns`].
pub(super) fn every_candidate_is_unique_runs(source: &SourceRuns, cid: &[u32]) -> bool {
    let Some(&max) = cid.iter().max() else {
        return true;
    };
    let mut current: Option<u32> = None;
    if max > UNIQUE_BITSET_MAX_ID {
        let mut seen: FastSet<u32> = FastSet::default();
        for (s, lo, hi) in source.iter_runs() {
            if let Some(prev) = current {
                if s < prev {
                    return false;
                }
                if s != prev {
                    seen.clear();
                    current = Some(s);
                }
            } else {
                current = Some(s);
            }
            for &c in &cid[lo..hi] {
                if !seen.insert(c) {
                    return false;
                }
            }
        }
        return true;
    }
    let mut seen = vec![0u64; max as usize / 64 + 1];
    let mut touched: Vec<usize> = Vec::new();
    let mut dirty_full = false;
    for (s, lo, hi) in source.iter_runs() {
        if let Some(prev) = current {
            if s < prev {
                return false;
            }
            if s != prev {
                if dirty_full {
                    seen.fill(0);
                    touched.clear();
                    dirty_full = false;
                } else {
                    for w in touched.drain(..) {
                        seen[w] = 0;
                    }
                }
                current = Some(s);
            }
        } else {
            current = Some(s);
        }
        for &c in &cid[lo..hi] {
            let (word, bit) = (c as usize / 64, 1u64 << (c % 64));
            let old = seen[word];
            if old & bit != 0 {
                return false;
            }
            if old == 0 && !dirty_full {
                if touched.len() * 8 < seen.len() {
                    touched.push(word);
                } else {
                    dirty_full = true;
                }
            }
            seen[word] = old | bit;
        }
    }
    true
}

/// [`super::per_source_q`] over run-length encoded [`SourceRuns`].
#[allow(clippy::too_many_arguments)]
pub(super) fn per_source_q_runs(
    source: &SourceRuns,
    scores: &[f64],
    is_decoy: &[bool],
    is_entrapment: &[bool],
    is_real: &[bool],
    qmode: QMode,
    ratio: f64,
    pooled: &[f64],
) -> Vec<f64> {
    let n = scores.len();
    if source.is_single_source() {
        return pooled.to_vec();
    }
    assert!(
        source.runs.windows(2).all(|w| w[0].0 <= w[1].0),
        "per_source_q: the source column decreases"
    );
    let mut rq = vec![1.0f64; n];
    for (_s, lo, hi) in source.iter_runs() {
        let q = match qmode {
            QMode::Decoy => crate::fdr::target_decoy_q_split(&scores[lo..hi], &is_decoy[lo..hi]),
            QMode::Entrapment => crate::fdr::entrapment_q(
                &scores[lo..hi],
                &is_entrapment[lo..hi],
                &is_real[lo..hi],
                ratio,
            ),
        };
        rq[lo..hi].copy_from_slice(&q);
    }
    rq
}

/// O(distinct proteins) entrapment classification over an [`InternedStr`] protein column.
pub(super) fn classify_entrapment_interned(
    cfg: &RescoreConfig,
    protein: &InternedStr,
    is_decoy: &[bool],
) -> (Vec<bool>, Vec<bool>) {
    let marker = cfg.entrapment_marker.as_deref();
    let exclude = cfg.entrapment_exclude.as_deref();
    let contaminants = &cfg.entrapment_contaminant_markers;
    let dict_is_ent: Vec<bool> = protein
        .values()
        .iter()
        .map(|acc| match marker {
            Some(m) => {
                acc.contains(m)
                    && exclude.is_none_or(|e| !acc.contains(e))
                    && !contaminants.iter().any(|c| acc.contains(c.as_str()))
            }
            None => false,
        })
        .collect();
    let n = protein.len();
    let mut ent = vec![false; n];
    let mut real = vec![false; n];
    for (i, (&decoy, &pid)) in is_decoy.iter().zip(protein.ids()).enumerate() {
        if decoy {
            continue;
        }
        let is_ent = dict_is_ent[pid as usize];
        ent[i] = is_ent;
        real[i] = !is_ent;
    }
    (ent, real)
}

/// Source of `elution_lo` and `elution_hi` for [`super::write_scored`].
pub(super) enum ElutionSource<'a> {
    StreamedOpen {
        tables: &'a [TableFile],
        uncut_rows: usize,
        mask: Option<&'a KeepMask>,
    },
    #[cfg(test)]
    Streamed {
        competed: &'a [String],
        uncut_rows: usize,
        mask: Option<&'a KeepMask>,
    },
    #[cfg(test)]
    InMemory { lo: Vec<f64>, hi: Vec<f64> },
}

enum ElutionTables<'a> {
    Open(&'a [TableFile]),
    #[cfg(test)]
    Paths(&'a [String]),
}

impl<'a> ElutionTables<'a> {
    fn len(&self) -> usize {
        match self {
            ElutionTables::Open(t) => t.len(),
            #[cfg(test)]
            ElutionTables::Paths(p) => p.len(),
        }
    }

    fn open_at(&self, idx: usize) -> Result<TableHandle<'a>> {
        match self {
            ElutionTables::Open(t) => Ok(TableHandle::Borrowed(&t[idx])),
            #[cfg(test)]
            ElutionTables::Paths(p) => Ok(TableHandle::Owned(TableFile::open(&p[idx])?)),
        }
    }
}

enum TableHandle<'a> {
    Borrowed(&'a TableFile),
    #[cfg(test)]
    Owned(TableFile),
}

impl TableHandle<'_> {
    fn as_table(&self) -> &TableFile {
        match self {
            TableHandle::Borrowed(t) => t,
            #[cfg(test)]
            TableHandle::Owned(t) => t,
        }
    }
}

/// Streaming reader over `elution_lo` / `elution_hi` projecting only those two columns, with
/// file-level and row-group-level mask pruning.
pub(super) struct ElutionStream<'a> {
    tables: ElutionTables<'a>,
    file_idx: usize,
    cur_table: Option<TableHandle<'a>>,
    cur_spans: Vec<(usize, usize)>,
    cur_span_idx: usize,
    cur_file_start: usize,
    cur_file_end: usize,
    cur_whole_file: bool,
    reader: Option<BatchReader>,
    lo_idx: usize,
    hi_idx: usize,
    pending_lo: Vec<f64>,
    pending_hi: Vec<f64>,
    pending_pos: usize,
    read_rows: usize,
    uncut_rows: usize,
    mask: Option<&'a KeepMask>,
}

impl<'a> ElutionStream<'a> {
    fn new(tables: ElutionTables<'a>, uncut_rows: usize, mask: Option<&'a KeepMask>) -> Self {
        ElutionStream {
            tables,
            file_idx: 0,
            cur_table: None,
            cur_spans: Vec::new(),
            cur_span_idx: 0,
            cur_file_start: 0,
            cur_file_end: 0,
            cur_whole_file: true,
            reader: None,
            lo_idx: 0,
            hi_idx: 0,
            pending_lo: Vec::new(),
            pending_hi: Vec::new(),
            pending_pos: 0,
            read_rows: 0,
            uncut_rows,
            mask,
        }
    }

    fn open_next_reader(&mut self) -> Result<bool> {
        loop {
            if let Some(ref handle) = self.cur_table {
                if self.cur_span_idx < self.cur_spans.len() {
                    let (sp_off, sp_len) = self.cur_spans[self.cur_span_idx];
                    self.cur_span_idx += 1;
                    let t = handle.as_table();
                    let path = t.path();
                    let span_h = if self.cur_whole_file {
                        None
                    } else {
                        Some(t.span(sp_off, sp_len)?)
                    };
                    let target = span_h.as_ref().unwrap_or(t);
                    let r =
                        target.batches(Some(&["elution_lo", "elution_hi"]), SCORED_CHUNK_ROWS)?;
                    let sch = r.schema();
                    self.lo_idx = sch
                        .index_of("elution_lo")
                        .map_err(|_| anyhow!("competed table {path} has no column 'elution_lo'"))?;
                    self.hi_idx = sch
                        .index_of("elution_hi")
                        .map_err(|_| anyhow!("competed table {path} has no column 'elution_hi'"))?;
                    self.read_rows = self.cur_file_start + sp_off;
                    self.reader = Some(r);
                    return Ok(true);
                }
                self.read_rows = self.cur_file_end;
                self.cur_table = None;
                self.cur_spans.clear();
                self.cur_span_idx = 0;
            }
            if self.file_idx >= self.tables.len() {
                return Ok(false);
            }
            let handle = self.tables.open_at(self.file_idx)?;
            self.file_idx += 1;
            let t = handle.as_table();
            let file_start = self.read_rows;
            let file_end = file_start + t.nrows;
            let spans = if let Some(m) = self.mask {
                if file_end > m.len() {
                    return Err(anyhow!(
                        "rescore: the elution mask is shorter than the competed rows"
                    ));
                }
                if t.nrows == 0 || m.all_false_in(file_start, file_end) {
                    self.read_rows = file_end;
                    continue;
                }
                let sp = active_rg_spans(t, file_start, MaskRef::Bits(m));
                if sp.is_empty() {
                    self.read_rows = file_end;
                    continue;
                }
                sp
            } else {
                vec![(0, t.nrows)]
            };
            self.cur_file_start = file_start;
            self.cur_file_end = file_end;
            self.cur_whole_file = spans.len() == 1 && spans[0] == (0, t.nrows);
            self.cur_spans = spans;
            self.cur_span_idx = 0;
            self.cur_table = Some(handle);
        }
    }

    fn refill(&mut self) -> Result<bool> {
        self.pending_lo.clear();
        self.pending_hi.clear();
        self.pending_pos = 0;
        loop {
            if self.reader.is_none() && !self.open_next_reader()? {
                return Ok(false);
            }
            let next = self.reader.as_mut().expect("reader opened").next();
            let Some(batch_res) = next else {
                self.reader = None;
                continue;
            };
            let b = batch_res?;
            let n_read = b.num_rows();
            let start = self.read_rows;
            let end = start + n_read;
            if let Some(m) = self.mask {
                if end > m.len() {
                    return Err(anyhow!(
                        "rescore: the elution mask is shorter than the competed rows"
                    ));
                }
                if m.all_false_in(start, end) {
                    self.read_rows = end;
                    continue;
                }
            }
            let lo_arr = b
                .column(self.lo_idx)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("column 'elution_lo' is not f64"))?;
            let hi_arr = b
                .column(self.hi_idx)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("column 'elution_hi' is not f64"))?;
            match self.mask {
                Some(m) if !m.all_true_in(start, end) => {
                    for k in 0..n_read {
                        if m.get(start + k) {
                            self.pending_lo.push(if lo_arr.is_null(k) {
                                f64::NAN
                            } else {
                                lo_arr.value(k)
                            });
                            self.pending_hi.push(if hi_arr.is_null(k) {
                                f64::NAN
                            } else {
                                hi_arr.value(k)
                            });
                        }
                    }
                }
                _ => {
                    push_f64_allow_null(&mut self.pending_lo, lo_arr);
                    push_f64_allow_null(&mut self.pending_hi, hi_arr);
                }
            }
            self.read_rows = end;
            if !self.pending_lo.is_empty() {
                return Ok(true);
            }
        }
    }

    fn next_chunk(&mut self, k: usize) -> Result<(Vec<f64>, Vec<f64>)> {
        let mut lo = Vec::with_capacity(k);
        let mut hi = Vec::with_capacity(k);
        while lo.len() < k {
            if self.pending_pos >= self.pending_lo.len() && !self.refill()? {
                anyhow::bail!(
                    "rescore: elution stream ended after {} kept rows in chunk, expected {k}",
                    lo.len()
                );
            }
            let take = (k - lo.len()).min(self.pending_lo.len() - self.pending_pos);
            let p = self.pending_pos;
            lo.extend_from_slice(&self.pending_lo[p..p + take]);
            hi.extend_from_slice(&self.pending_hi[p..p + take]);
            self.pending_pos = p + take;
        }
        Ok((lo, hi))
    }

    fn finish(mut self) -> Result<()> {
        if self.pending_pos < self.pending_lo.len() {
            anyhow::bail!("rescore: elution stream had more kept rows than psms_scored");
        }
        if self.refill()? {
            anyhow::bail!("rescore: elution stream had more kept rows than psms_scored");
        }
        refuse_row_disagreement("the elution stream", self.read_rows, self.uncut_rows)?;
        Ok(())
    }
}

#[allow(clippy::large_enum_variant)]
pub(super) enum ElutionReader<'a> {
    Streamed(ElutionStream<'a>),
    #[cfg(test)]
    InMemory {
        lo: Vec<f64>,
        hi: Vec<f64>,
        pos: usize,
    },
}

impl<'a> ElutionReader<'a> {
    pub(super) fn open(src: ElutionSource<'a>) -> ElutionReader<'a> {
        match src {
            ElutionSource::StreamedOpen {
                tables,
                uncut_rows,
                mask,
            } => ElutionReader::Streamed(ElutionStream::new(
                ElutionTables::Open(tables),
                uncut_rows,
                mask,
            )),
            #[cfg(test)]
            ElutionSource::Streamed {
                competed,
                uncut_rows,
                mask,
            } => ElutionReader::Streamed(ElutionStream::new(
                ElutionTables::Paths(competed),
                uncut_rows,
                mask,
            )),
            #[cfg(test)]
            ElutionSource::InMemory { lo, hi } => ElutionReader::InMemory { lo, hi, pos: 0 },
        }
    }

    pub(super) fn next_chunk(&mut self, k: usize) -> Result<(Vec<f64>, Vec<f64>)> {
        match self {
            ElutionReader::Streamed(s) => s.next_chunk(k),
            #[cfg(test)]
            ElutionReader::InMemory { lo, hi, pos } => {
                let p = *pos;
                let end = p + k;
                *pos = end;
                Ok((lo[p..end].to_vec(), hi[p..end].to_vec()))
            }
        }
    }

    pub(super) fn finish(self) -> Result<()> {
        match self {
            ElutionReader::Streamed(s) => s.finish(),
            #[cfg(test)]
            ElutionReader::InMemory { lo, pos, .. } => {
                anyhow::ensure!(
                    pos == lo.len(),
                    "rescore: in-memory elution columns had {} rows, expected {pos}",
                    lo.len()
                );
                Ok(())
            }
        }
    }
}

pub(super) fn push_f64_allow_null(out: &mut Vec<f64>, a: &Float64Array) {
    if a.null_count() == 0 {
        out.extend_from_slice(a.values());
    } else {
        out.extend((0..a.len()).map(|k| if a.is_null(k) { f64::NAN } else { a.value(k) }));
    }
}

enum StrColBuilder {
    Flat(FlatStr),
    Interned {
        ids: Vec<u32>,
        interner: StrInterner,
    },
}

impl StrColBuilder {
    fn new(interned: bool, cap: usize) -> StrColBuilder {
        if interned {
            StrColBuilder::Interned {
                ids: Vec::with_capacity(cap),
                interner: StrInterner::new(),
            }
        } else {
            let mut f = FlatStr::default();
            f.reserve_rows(cap);
            f.reserve_data(cap.saturating_mul(24));
            StrColBuilder::Flat(f)
        }
    }

    fn begin(&mut self, view: &StrBatch<'_>) {
        if let StrColBuilder::Interned { interner, .. } = self {
            interner.begin(view);
        }
    }

    fn push(&mut self, view: &StrBatch<'_>, k: usize, name: &str, row: usize) -> Result<()> {
        match self {
            StrColBuilder::Flat(f) => {
                let s = match view {
                    StrBatch::Plain(a) => {
                        if a.is_null(k) {
                            return Err(anyhow!("column '{name}' has a NULL at row {row}"));
                        }
                        a.value(k)
                    }
                    StrBatch::Dict {
                        keys,
                        key_nulls,
                        values,
                    } => {
                        if key_nulls.is_some_and(|n| n.is_null(k)) {
                            return Err(anyhow!("column '{name}' has a NULL at row {row}"));
                        }
                        let key = usize::try_from(keys[k])
                            .ok()
                            .filter(|&i| i < values.len())
                            .ok_or_else(|| {
                                anyhow!(
                                    "column '{name}' has an invalid dictionary key at row {row}"
                                )
                            })?;
                        if values.is_null(key) {
                            return Err(anyhow!("column '{name}' has a NULL at row {row}"));
                        }
                        values.value(key)
                    }
                };
                f.push(s);
                Ok(())
            }
            StrColBuilder::Interned { ids, interner } => {
                let id = interner
                    .row(view, k)
                    .ok_or_else(|| anyhow!("column '{name}' has a NULL at row {row}"))?;
                ids.push(id);
                Ok(())
            }
        }
    }

    fn finish(self) -> StrCol {
        match self {
            StrColBuilder::Flat(mut f) => {
                f.finish_init();
                f.shrink();
                StrCol::Flat(f)
            }
            StrColBuilder::Interned { ids, interner } => {
                let mut col = InternedStr::from_parts(ids, interner.into_values());
                col.shrink();
                StrCol::Interned(col)
            }
        }
    }

    fn finish_interned(self) -> InternedStr {
        match self {
            StrColBuilder::Interned { ids, interner } => {
                let mut col = InternedStr::from_parts(ids, interner.into_values());
                col.shrink();
                col
            }
            StrColBuilder::Flat(_) => unreachable!("protein builder is always interned"),
        }
    }
}

enum ChargeBatch<'a> {
    F64(&'a Float64Array),
    F32(&'a Float32Array),
}

impl<'a> ChargeBatch<'a> {
    fn of(col: &'a ArrayRef) -> Result<ChargeBatch<'a>> {
        let a = col.as_any();
        if let Some(c) = a.downcast_ref::<Float64Array>() {
            Ok(ChargeBatch::F64(c))
        } else if let Some(c) = a.downcast_ref::<Float32Array>() {
            Ok(ChargeBatch::F32(c))
        } else {
            Err(anyhow!("column 'charge' is not f64"))
        }
    }

    #[inline]
    fn get(&self, k: usize) -> i32 {
        match self {
            ChargeBatch::F64(c) => {
                if c.is_null(k) {
                    // matches legacy opt_f64 NAN as i32 == 0
                    0
                } else {
                    c.value(k) as i32
                }
            }
            ChargeBatch::F32(c) => {
                if c.is_null(k) {
                    // matches legacy opt_f64 NAN as i32 == 0
                    0
                } else {
                    f64::from(c.value(k)) as i32
                }
            }
        }
    }
}

/// Decode a `label` batch (`Plain` or `Dict`) into `out`, checking NULLs and capturing
/// the first unknown label verbatim. When `mask` is `Some((m, mask_off))`, only rows
/// for which `m.get(mask_off + r)` is true are pushed to `out`; `read_off` stays
/// file-local for error messages.
pub(super) fn decode_label_batch(
    col: &ArrayRef,
    path: &str,
    read_off: usize,
    mask: Option<(&KeepMask, usize)>,
    dec_memo: &mut Vec<u8>,
    out: &mut Vec<bool>,
    bad_label: &mut Option<String>,
) -> Result<()> {
    require_no_nulls(col.as_ref(), "label", path, read_off)?;
    let view = StrBatch::of(col).ok_or_else(|| anyhow!("column 'label' is not utf8"))?;
    match view {
        StrBatch::Plain(a) => {
            for r in 0..a.len() {
                if mask.is_some_and(|(m, off)| !m.get(off + r)) {
                    continue;
                }
                match a.value(r) {
                    "decoy" => out.push(true),
                    "target" => out.push(false),
                    other => {
                        out.push(false);
                        if bad_label.is_none() {
                            *bad_label = Some(other.to_string());
                        }
                    }
                }
            }
        }
        StrBatch::Dict {
            keys,
            key_nulls,
            values,
        } => {
            dec_memo.clear();
            dec_memo.resize(values.len(), 0);
            for (r, &raw_key) in keys.iter().enumerate() {
                if key_nulls.is_some_and(|n| n.is_null(r)) {
                    return Err(anyhow!(
                        "column 'label' has a NULL at row {} in {path}",
                        read_off + r
                    ));
                }
                let key = usize::try_from(raw_key)
                    .ok()
                    .filter(|&i| i < values.len())
                    .ok_or_else(|| {
                        anyhow!(
                            "column 'label' has an invalid dictionary key at row {} in {path}",
                            read_off + r
                        )
                    })?;
                let tag = match dec_memo[key] {
                    0 => {
                        if values.is_null(key) {
                            return Err(anyhow!(
                                "column 'label' has a NULL at row {} in {path}",
                                read_off + r
                            ));
                        }
                        let t = match values.value(key) {
                            "target" => 1u8,
                            "decoy" => 2u8,
                            _ => 3u8,
                        };
                        dec_memo[key] = t;
                        t
                    }
                    t => t,
                };
                if mask.is_some_and(|(m, off)| !m.get(off + r)) {
                    continue;
                }
                match tag {
                    2 => out.push(true),
                    1 => out.push(false),
                    _ => {
                        out.push(false);
                        if bad_label.is_none() {
                            *bad_label = Some(values.value(key).to_string());
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Temporary metadata loaded only for `Parquet` / `Pin` sidecar handoffs (`RS-02`).
pub(super) struct PinHandoffMeta {
    pub(super) pform: StrCol,
    pub(super) protein: StrCol,
    pub(super) mz: Vec<f64>,
}

impl PinHandoffMeta {
    pub(super) fn bytes(&self) -> usize {
        self.pform.bytes() + self.protein.bytes() + std::mem::size_of_val(self.mz.as_slice())
    }
}

fn check_mask_range(mask: Option<&KeepMask>, end: usize) -> Result<()> {
    if let Some(m) = mask {
        anyhow::ensure!(
            end <= m.len(),
            "rescore: the prefilter mask is shorter than the competed rows"
        );
    }
    Ok(())
}

/// Load kept rows only of `peptidoform`, `protein` (interned), and `precursor_mz` from
/// already-open [`TableFile`] handles (preserving whole-column NULL rejection).
pub(super) fn load_pin_handoff_meta_open(
    tables: &[TableFile],
    uncut_rows: usize,
    kept_rows: usize,
    mask: Option<&KeepMask>,
) -> Result<PinHandoffMeta> {
    let intern_pform = tables.len() > 1;
    let dict_cols: &[&str] = if intern_pform {
        &["peptidoform", "protein"]
    } else {
        &["protein"]
    };
    let mut pform_b = StrColBuilder::new(intern_pform, kept_rows);
    let mut prot_b = StrColBuilder::new(true, kept_rows);
    let mut mz = Vec::with_capacity(kept_rows);
    let mut read_rows = 0usize;
    let mut kept_seen = 0usize;
    for t in tables {
        let path = t.path();
        let reader = t.batches_dict(
            Some(&["peptidoform", "protein", "precursor_mz"]),
            SCORED_CHUNK_ROWS,
            dict_cols,
        )?;
        let sch = reader.schema();
        let pf_i = sch.index_of("peptidoform")?;
        let pr_i = sch.index_of("protein")?;
        let mz_i = sch.index_of("precursor_mz")?;
        for b in reader {
            let b = b?;
            let n_read = b.num_rows();
            let pf_col = b.column(pf_i);
            let pr_col = b.column(pr_i);
            require_no_nulls(pf_col.as_ref(), "peptidoform", path, read_rows)?;
            require_no_nulls(pr_col.as_ref(), "protein", path, read_rows)?;
            let start = read_rows;
            let end = start + n_read;
            check_mask_range(mask, end)?;
            read_rows = end;
            if mask.is_some_and(|m| m.all_false_in(start, end)) {
                continue;
            }
            let pf_view =
                StrBatch::of(pf_col).ok_or_else(|| anyhow!("column 'peptidoform' is not utf8"))?;
            let pr_view =
                StrBatch::of(pr_col).ok_or_else(|| anyhow!("column 'protein' is not utf8"))?;
            let mz_arr = b
                .column(mz_i)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("column 'precursor_mz' is not f64"))?;
            pform_b.begin(&pf_view);
            prot_b.begin(&pr_view);
            for k in 0..n_read {
                if mask.is_some_and(|m| !m.get(start + k)) {
                    continue;
                }
                pform_b.push(&pf_view, k, "peptidoform", start + k)?;
                prot_b.push(&pr_view, k, "protein", start + k)?;
                mz.push(if mz_arr.is_null(k) {
                    f64::NAN
                } else {
                    mz_arr.value(k)
                });
                kept_seen += 1;
            }
        }
    }
    refuse_row_disagreement("the sidecar metadata", read_rows, uncut_rows)?;
    refuse_row_disagreement("the kept sidecar metadata", kept_seen, kept_rows)?;
    mz.shrink_to_fit();
    Ok(PinHandoffMeta {
        pform: pform_b.finish(),
        protein: StrCol::Interned(prot_b.finish_interned()),
        mz,
    })
}

/// Load kept rows of `protein` (interned) for `RescorerKind::Entrapment` from open handles.
pub(super) fn load_interned_protein_open(
    tables: &[TableFile],
    uncut_rows: usize,
    kept_rows: usize,
    mask: Option<&KeepMask>,
) -> Result<InternedStr> {
    let mut prot_b = StrColBuilder::new(true, kept_rows);
    let mut read_rows = 0usize;
    let mut kept_seen = 0usize;
    for t in tables {
        let path = t.path();
        let reader = t.batches_dict(Some(&["protein"]), SCORED_CHUNK_ROWS, &["protein"])?;
        for b in reader {
            let b = b?;
            let n_read = b.num_rows();
            let pr_col = b.column(0);
            require_no_nulls(pr_col.as_ref(), "protein", path, read_rows)?;
            let start = read_rows;
            let end = start + n_read;
            check_mask_range(mask, end)?;
            read_rows = end;
            if mask.is_some_and(|m| m.all_false_in(start, end)) {
                continue;
            }
            let pr_view =
                StrBatch::of(pr_col).ok_or_else(|| anyhow!("column 'protein' is not utf8"))?;
            prot_b.begin(&pr_view);
            for k in 0..n_read {
                if mask.is_some_and(|m| !m.get(start + k)) {
                    continue;
                }
                prot_b.push(&pr_view, k, "protein", start + k)?;
                kept_seen += 1;
            }
        }
    }
    refuse_row_disagreement("the protein metadata", read_rows, uncut_rows)?;
    refuse_row_disagreement("the kept protein metadata", kept_seen, kept_rows)?;
    Ok(prot_b.finish_interned())
}

/// Load kept rows of `candidate_id` (used in Pass 1b only by `Entrapment` with Python).
pub(super) fn load_kept_cid_open(
    tables: &[TableFile],
    uncut_rows: usize,
    kept_rows: usize,
    mask: Option<&KeepMask>,
) -> Result<Vec<u32>> {
    let mut cid = Vec::with_capacity(kept_rows);
    let mut read_rows = 0usize;
    for t in tables {
        let path = t.path();
        for b in t.batches(Some(&["candidate_id"]), SCORED_CHUNK_ROWS)? {
            let b = b?;
            let n_read = b.num_rows();
            let col = b.column(0);
            require_no_nulls(col.as_ref(), "candidate_id", path, read_rows)?;
            let start = read_rows;
            let end = start + n_read;
            check_mask_range(mask, end)?;
            read_rows = end;
            if mask.is_some_and(|m| m.all_false_in(start, end)) {
                continue;
            }
            let arr = col
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow!("column 'candidate_id' is not u32"))?;
            for k in 0..n_read {
                if mask.is_some_and(|m| !m.get(start + k)) {
                    continue;
                }
                cid.push(arr.value(k));
            }
        }
    }
    refuse_row_disagreement("the competed column 'candidate_id'", read_rows, uncut_rows)?;
    refuse_row_disagreement("the kept 'candidate_id' rows", cid.len(), kept_rows)?;
    cid.shrink_to_fit();
    Ok(cid)
}

/// Load kept rows of `prelim_score` (used only when `NoTrainingSignal` fires after releasing
/// Pass 1a vectors prior to spawning the sidecar).
#[cfg(test)]
pub(super) fn load_kept_prelim(
    competed: &[String],
    uncut_rows: usize,
    kept_rows: usize,
    mask: Option<&KeepMask>,
) -> Result<Vec<f64>> {
    let tables: Vec<TableFile> = competed
        .iter()
        .map(|p| TableFile::open(p))
        .collect::<Result<_>>()?;
    load_kept_prelim_open(&tables, uncut_rows, kept_rows, mask)
}

/// [`load_kept_prelim`] over already-open [`TableFile`] handles.
pub(super) fn load_kept_prelim_open(
    tables: &[TableFile],
    uncut_rows: usize,
    kept_rows: usize,
    mask: Option<&KeepMask>,
) -> Result<Vec<f64>> {
    let mut prelim = Vec::with_capacity(kept_rows);
    let mut read_rows = 0usize;
    for t in tables {
        t.visit_f64("prelim_score", |_first, vals| {
            check_mask_range(mask, read_rows + vals.len())?;
            for &v in vals {
                if mask.is_some_and(|m| !m.get(read_rows)) {
                    read_rows += 1;
                    continue;
                }
                prelim.push(v);
                read_rows += 1;
            }
            Ok(())
        })?;
    }
    refuse_row_disagreement("the competed column 'prelim_score'", read_rows, uncut_rows)?;
    refuse_row_disagreement("the kept 'prelim_score' rows", prelim.len(), kept_rows)?;
    prelim.shrink_to_fit();
    Ok(prelim)
}

/// Which optional columns [`load_post_meta_open`] needs to decode in Phase 3.
#[derive(Clone, Copy)]
pub(super) struct PostMetaNeed {
    pub(super) cid: bool,
    pub(super) protein: bool,
    pub(super) label_base_prelim: bool,
    pub(super) mz: bool,
}

/// Phase 3 post-classifier metadata columns for the kept rows.
pub(super) struct PostMeta {
    pub(super) cid: Option<Vec<u32>>,
    pub(super) charge: ChargeCol,
    pub(super) peak_rank: PeakRankCol,
    pub(super) apex_rt: Vec<f64>,
    pub(super) pform: StrCol,
    pub(super) protein: Option<InternedStr>,
    pub(super) is_decoy: Option<Vec<bool>>,
    pub(super) base: Option<Vec<u32>>,
    pub(super) prelim: Option<Vec<f64>>,
    pub(super) mz: Option<Vec<f64>>,
    pub(super) bad_label: Option<String>,
}

/// Single-pass deferred loader for post-classifier metadata (kept rows only) from open handles.
pub(super) fn load_post_meta_open(
    tables: &[TableFile],
    uncut_rows: usize,
    kept_rows: usize,
    mask: Option<&KeepMask>,
    need: PostMetaNeed,
) -> Result<PostMeta> {
    let intern_pform = tables.len() > 1;
    let mut cols: Vec<&str> = vec!["charge", "apex_rt", "peptidoform"];
    if need.cid {
        cols.push("candidate_id");
    }
    if need.protein {
        cols.push("protein");
    }
    if need.label_base_prelim {
        cols.push("label");
        cols.push("base_peptide_id");
        cols.push("prelim_score");
    }
    if need.mz {
        cols.push("precursor_mz");
    }
    let mut dict_cols: Vec<&str> = Vec::new();
    if intern_pform {
        dict_cols.push("peptidoform");
    }
    if need.protein {
        dict_cols.push("protein");
    }
    if need.label_base_prelim {
        dict_cols.push("label");
    }

    let mut cid = need.cid.then(|| Vec::with_capacity(kept_rows));
    let mut charge = ChargeCol::with_capacity(kept_rows);
    let mut peak_rank = PeakRankCol::default();
    let mut apex_rt = Vec::with_capacity(kept_rows);
    let mut pform_b = StrColBuilder::new(intern_pform, kept_rows);
    let mut prot_b = need.protein.then(|| StrColBuilder::new(true, kept_rows));
    let mut is_decoy = need
        .label_base_prelim
        .then(|| Vec::with_capacity(kept_rows));
    let mut base = need
        .label_base_prelim
        .then(|| Vec::with_capacity(kept_rows));
    let mut prelim = need
        .label_base_prelim
        .then(|| Vec::with_capacity(kept_rows));
    let mut mz = need.mz.then(|| Vec::with_capacity(kept_rows));
    let mut bad_label: Option<String> = None;
    let mut dec_memo: Vec<u8> = Vec::new();
    let mut read_rows = 0usize;
    let mut kept_seen = 0usize;

    for t in tables {
        let path = t.path();
        let has_peak_rank = t.has_column("peak_rank");
        let mut file_cols = cols.clone();
        if has_peak_rank {
            file_cols.push("peak_rank");
        }
        let reader = t.batches_dict(Some(&file_cols), SCORED_CHUNK_ROWS, &dict_cols)?;
        let sch = reader.schema();
        let charge_i = sch.index_of("charge")?;
        let apex_i = sch.index_of("apex_rt")?;
        let pf_i = sch.index_of("peptidoform")?;
        let cid_i = need.cid.then(|| sch.index_of("candidate_id")).transpose()?;
        let pr_i = need.protein.then(|| sch.index_of("protein")).transpose()?;
        let lab_i = need
            .label_base_prelim
            .then(|| sch.index_of("label"))
            .transpose()?;
        let base_i = need
            .label_base_prelim
            .then(|| sch.index_of("base_peptide_id"))
            .transpose()?;
        let pl_i = need
            .label_base_prelim
            .then(|| sch.index_of("prelim_score"))
            .transpose()?;
        let mz_i = need.mz.then(|| sch.index_of("precursor_mz")).transpose()?;
        let pkr_i = has_peak_rank
            .then(|| sch.index_of("peak_rank"))
            .transpose()?;

        for b in reader {
            let b = b?;
            let n_read = b.num_rows();
            let start = read_rows;
            let end = start + n_read;

            // Check NULLs on every required column before skipping all-false masked batches,
            // matching TableFile's whole-column null rejection contract.
            let pf_col = b.column(pf_i);
            require_no_nulls(pf_col.as_ref(), "peptidoform", path, start)?;
            if let Some(i) = cid_i {
                require_no_nulls(b.column(i).as_ref(), "candidate_id", path, start)?;
            }
            if let Some(i) = pr_i {
                require_no_nulls(b.column(i).as_ref(), "protein", path, start)?;
            }
            if let Some(i) = lab_i {
                require_no_nulls(b.column(i).as_ref(), "label", path, start)?;
            }
            if let Some(i) = base_i {
                require_no_nulls(b.column(i).as_ref(), "base_peptide_id", path, start)?;
            }
            if let Some(i) = pkr_i {
                require_no_nulls(b.column(i).as_ref(), "peak_rank", path, start)?;
            }

            check_mask_range(mask, end)?;
            read_rows = end;
            if mask.is_some_and(|m| m.all_false_in(start, end)) {
                continue;
            }
            let all_true = mask.is_none_or(|m| m.all_true_in(start, end));
            let batch_kept = match mask {
                Some(m) if !all_true => m.count_range(start, end),
                _ => n_read,
            };

            let charge_b = ChargeBatch::of(b.column(charge_i))?;
            let apex_arr = b
                .column(apex_i)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("column 'apex_rt' is not f64"))?;
            let pf_view =
                StrBatch::of(pf_col).ok_or_else(|| anyhow!("column 'peptidoform' is not utf8"))?;
            pform_b.begin(&pf_view);

            let pr_view = match (pr_i, prot_b.as_mut()) {
                (Some(i), Some(pb)) => {
                    let v = StrBatch::of(b.column(i))
                        .ok_or_else(|| anyhow!("column 'protein' is not utf8"))?;
                    pb.begin(&v);
                    Some(v)
                }
                _ => None,
            };
            let cid_arr = cid_i
                .map(|i| {
                    b.column(i)
                        .as_any()
                        .downcast_ref::<UInt32Array>()
                        .ok_or_else(|| anyhow!("column 'candidate_id' is not u32"))
                })
                .transpose()?;
            let base_arr = base_i
                .map(|i| {
                    b.column(i)
                        .as_any()
                        .downcast_ref::<UInt32Array>()
                        .ok_or_else(|| anyhow!("column 'base_peptide_id' is not u32"))
                })
                .transpose()?;
            let pl_arr = pl_i
                .map(|i| {
                    b.column(i)
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .ok_or_else(|| anyhow!("column 'prelim_score' is not f64"))
                })
                .transpose()?;
            let mz_arr = mz_i
                .map(|i| {
                    b.column(i)
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .ok_or_else(|| anyhow!("column 'precursor_mz' is not f64"))
                })
                .transpose()?;
            let pkr_arr = pkr_i
                .map(|i| {
                    b.column(i)
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .ok_or_else(|| anyhow!("column 'peak_rank' is not i32"))
                })
                .transpose()?;

            if let (Some(i), Some(out)) = (lab_i, is_decoy.as_mut()) {
                decode_label_batch(
                    b.column(i),
                    path,
                    start,
                    if all_true {
                        None
                    } else {
                        mask.map(|m| (m, start))
                    },
                    &mut dec_memo,
                    out,
                    &mut bad_label,
                )?;
            }

            if pkr_arr.is_none() {
                peak_rank.push_zeros(batch_kept);
            }

            for k in 0..n_read {
                if !all_true && mask.is_some_and(|m| !m.get(start + k)) {
                    continue;
                }
                charge.push_i32(charge_b.get(k));
                apex_rt.push(if apex_arr.is_null(k) {
                    f64::NAN
                } else {
                    apex_arr.value(k)
                });
                pform_b.push(&pf_view, k, "peptidoform", start + k)?;
                if let (Some(pb), Some(pv)) = (prot_b.as_mut(), pr_view.as_ref()) {
                    pb.push(pv, k, "protein", start + k)?;
                }
                if let (Some(out), Some(arr)) = (cid.as_mut(), cid_arr) {
                    out.push(arr.value(k));
                }
                if let (Some(out), Some(arr)) = (base.as_mut(), base_arr) {
                    out.push(arr.value(k));
                }
                if let (Some(out), Some(arr)) = (prelim.as_mut(), pl_arr) {
                    out.push(if arr.is_null(k) {
                        f64::NAN
                    } else {
                        arr.value(k)
                    });
                }
                if let (Some(out), Some(arr)) = (mz.as_mut(), mz_arr) {
                    out.push(if arr.is_null(k) {
                        f64::NAN
                    } else {
                        arr.value(k)
                    });
                }
                if let Some(arr) = pkr_arr {
                    peak_rank.push_i32(arr.value(k));
                }
                kept_seen += 1;
            }
        }
    }
    refuse_row_disagreement("the post-classifier metadata", read_rows, uncut_rows)?;
    refuse_row_disagreement("the kept post-classifier metadata", kept_seen, kept_rows)?;
    charge.shrink();
    peak_rank.shrink();
    apex_rt.shrink_to_fit();
    if let Some(v) = cid.as_mut() {
        v.shrink_to_fit();
    }
    if let Some(v) = is_decoy.as_mut() {
        v.shrink_to_fit();
    }
    if let Some(v) = base.as_mut() {
        v.shrink_to_fit();
    }
    if let Some(v) = prelim.as_mut() {
        v.shrink_to_fit();
    }
    if let Some(v) = mz.as_mut() {
        v.shrink_to_fit();
    }
    Ok(PostMeta {
        cid,
        charge,
        peak_rank,
        apex_rt,
        pform: pform_b.finish(),
        protein: prot_b.map(StrColBuilder::finish_interned),
        is_decoy,
        base,
        prelim,
        mz,
        bad_label,
    })
}
