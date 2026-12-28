//! Shared spectrum reading: load the normalized spectra artifacts (Stage 0
//! output) back into memory for the seed search and extractor. Downstream
//! stages consume this artifact set, never the raw vendor file (docs/04_convert.md).
//!
//! Both loaders stream: the scalar columns are decoded one column at a time and the
//! two peak-list columns one batch of scans at a time, so nothing but the scans being
//! built is resident. The old `Table::read` path held the whole artifact as Arrow
//! batches (the peak lists twice: Arrow plus the `Vec<Peak>`s) until the function
//! returned.

use std::borrow::Cow;
use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::sync::atomic::{AtomicU16, AtomicU32, Ordering};

use anyhow::{anyhow, bail, Context, Result};
use arrow::array::Array;
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak, WindowKey};
use mumdia_io::table::{ListF32, ListRowGroupStats, ScanOptions, TableFile};
use rayon::prelude::*;

/// Most parts a spectra table is decoded in at once ([`TableFile::row_parts`]).
///
/// Every concurrent part decoder costs working set of its own: its page and dictionary
/// buffers, and the allocator's per-thread pages for the peak lists it builds, which stay
/// with the scans for the whole stage. Measured on the AIF MS2 table (465,806 scans, 39.6M
/// peaks) inside a 16-thread seed: 1 part 534-575 ms decode and 1,098-1,108 MB seed peak,
/// 4 parts 256-274 ms and 1,137-1,179 MB, 8 parts 171 ms and 1,239 MB, 16 parts 123-140
/// ms and 1,334-1,341 MB, so about 14 MB per part. Eight keeps most of the speed-up at a
/// bounded cost on any host; the thread count alone would put it at 1.8 GB on 128 threads.
/// The extract stage's peak did not move (its own parallel allocations reuse those pages).
const DECODE_PARTS_MAX: usize = 8;

/// Scans per decoded batch of the peak-list columns. Scan rows are long lists (thousands
/// of peaks), so keep this small: 1024 scans x ~2,000 peaks x 4 B is ~8 MB per column.
const SCAN_BATCH_ROWS: usize = 1024;

/// Peak-byte budget per bounded decode wave (`T1.5`).
const WAVE_PEAK_BYTES_BUDGET: usize = 128 * 1024 * 1024;
/// Target number of peaks per decoded Arrow batch when dynamically scaling `batch_rows`.
const TARGET_ARROW_BATCH_PEAKS: usize = 2_000_000;
/// Maximum estimated peak bytes allowed in the 1-pass unsorted chunk scatter path.
const UNSORTED_ONE_PASS_MAX_BYTES: usize = 256 * 1024 * 1024;
/// Default raw peak-byte budget per wave for [`for_each_ms2_top_n_wave`].
pub(crate) const STREAM_RAW_PEAK_BUDGET: usize = 64 * 1024 * 1024;
/// Only shrink slightly over-estimated flat peak vectors up to this buffer size (64 MiB).
const SMALL_SHRINK_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Maximum quantized 1/K0 code (`65534`); `65535` is reserved for `NaN`.
pub const IM_Q16_MAX: u16 = u16::MAX - 1;
/// Reserved 1/K0 code representing `f32::NAN`.
pub const IM_Q16_NAN: u16 = u16::MAX;

/// Linear affine codec packing per-peak 1/K0 (`f32`) into `u16` (`ZTS-11`).
///
/// Reserves `IM_Q16_NAN` (`0xFFFF`) for `NaN`. Non-finite non-NaN values (`±Inf`) or values
/// outside `[min, max]` return `None` from [`Self::try_encode`], promoting the buffer to
/// exact `PeakIm::F32` instead of panicking or silently clamping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImCodec {
    min: f32,
    max: f32,
    step: f32,
    inv_step: f64,
}

impl ImCodec {
    /// Fallback range `[0.0, 3.0]` V s cm^-2 when a Parquet footer omits float min/max stats.
    pub const FALLBACK_RANGE: Self = Self {
        min: 0.0,
        max: 3.0,
        step: (3.0f64 / 65534.0) as f32,
        inv_step: 65534.0 / 3.0,
    };

    /// Construct a codec covering `[min, max]`, rejecting non-finite bounds, `max < min`,
    /// or non-zero spans whose `f32` step underflows to `0.0`.
    pub fn from_range(min: f32, max: f32) -> Option<Self> {
        if !min.is_finite() || !max.is_finite() || max < min {
            return None;
        }
        let span = max as f64 - min as f64;
        if span == 0.0 {
            return Some(Self {
                min,
                max,
                step: 0.0,
                inv_step: 0.0,
            });
        }
        let step = (span / IM_Q16_MAX as f64) as f32;
        if !step.is_finite() || step == 0.0 {
            return None;
        }
        let inv_step = IM_Q16_MAX as f64 / span;
        Some(Self {
            min,
            max,
            step,
            inv_step,
        })
    }

    #[inline]
    pub fn min(&self) -> f32 {
        self.min
    }

    #[inline]
    pub fn max(&self) -> f32 {
        self.max
    }

    #[inline]
    pub fn step(&self) -> f32 {
        self.step
    }

    #[inline]
    pub fn try_encode(&self, v: f32) -> Option<u16> {
        if v.is_nan() {
            return Some(IM_Q16_NAN);
        }
        if !v.is_finite() || v < self.min || v > self.max {
            return None;
        }
        if self.inv_step == 0.0 {
            return Some(0);
        }
        let q = ((v as f64 - self.min as f64) * self.inv_step).round();
        Some(q.clamp(0.0, IM_Q16_MAX as f64) as u16)
    }

    #[inline]
    pub fn decode(&self, q: u16) -> f32 {
        if q == IM_Q16_NAN {
            f32::NAN
        } else {
            self.min + (q as f32) * self.step
        }
    }
}

/// Owned per-peak 1/K0 storage for [`Ms2Run`] and [`Ms1Run`] (`2 B/peak` Q16 or `4 B/peak` F32
/// fallback on `±Inf` / out-of-range values).
#[derive(Clone, Debug)]
pub enum PeakIm {
    Q16 { vals: Vec<u16>, codec: ImCodec },
    F32(Vec<f32>),
}

impl PeakIm {
    pub fn empty_q16(codec: ImCodec) -> Self {
        Self::Q16 {
            vals: Vec::new(),
            codec,
        }
    }

    pub fn with_capacity_q16(cap: usize, codec: ImCodec) -> Self {
        Self::Q16 {
            vals: Vec::with_capacity(cap),
            codec,
        }
    }

    #[inline]
    pub fn codec(&self) -> Option<ImCodec> {
        match self {
            Self::Q16 { codec, .. } => Some(*codec),
            Self::F32(_) => None,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Q16 { vals, .. } => vals.len(),
            Self::F32(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn bytes_used(&self) -> usize {
        match self {
            Self::Q16 { vals, .. } => crate::memlog::bytes_of(vals),
            Self::F32(v) => crate::memlog::bytes_of(v),
        }
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        match self {
            Self::Q16 { vals, .. } => vals.capacity() * std::mem::size_of::<u16>(),
            Self::F32(v) => v.capacity() * std::mem::size_of::<f32>(),
        }
    }

    #[inline]
    pub fn slice_view(&self, range: std::ops::Range<usize>) -> ScanIm<'_> {
        match self {
            Self::Q16 { vals, codec } => ScanIm::Q16 {
                vals: &vals[range],
                codec: *codec,
            },
            Self::F32(v) => ScanIm::F32(&v[range]),
        }
    }

    pub fn shrink_to_fit(&mut self) {
        match self {
            Self::Q16 { vals, .. } => vals.shrink_to_fit(),
            Self::F32(v) => v.shrink_to_fit(),
        }
    }

    fn maybe_shrink_small(&mut self) {
        match self {
            Self::Q16 { vals, .. } => {
                if vals.capacity() != vals.len()
                    && vals.capacity() * std::mem::size_of::<u16>() <= SMALL_SHRINK_MAX_BYTES
                {
                    vals.shrink_to_fit();
                }
            }
            Self::F32(v) => {
                if v.capacity() != v.len()
                    && v.capacity() * std::mem::size_of::<f32>() <= SMALL_SHRINK_MAX_BYTES
                {
                    v.shrink_to_fit();
                }
            }
        }
    }

    fn promote_to_f32(&mut self, extra_cap: usize) {
        if let Self::Q16 { vals, codec } = self {
            let c = *codec;
            let mut f = Vec::with_capacity(vals.len() + extra_cap);
            f.extend(vals.iter().map(|&q| c.decode(q)));
            *self = Self::F32(f);
        }
    }

    fn extend_wave(&mut self, buf: WaveImBuf, codec: ImCodec) {
        match (self, buf) {
            (_, WaveImBuf::None) => {}
            (Self::Q16 { vals, .. }, WaveImBuf::Q16(q)) => vals.extend_from_slice(&q),
            (Self::F32(out), WaveImBuf::F32(f)) => out.extend_from_slice(&f),
            (Self::F32(out), WaveImBuf::Q16(q)) => {
                out.reserve(q.len());
                out.extend(q.into_iter().map(|x| codec.decode(x)));
            }
            (this, WaveImBuf::F32(f)) => {
                this.promote_to_f32(f.len());
                if let Self::F32(out) = this {
                    out.extend_from_slice(&f);
                }
            }
        }
    }

    fn pack_from_f32_slices<'a>(
        total_peaks: usize,
        mut visit: impl FnMut(&mut dyn FnMut(&'a [f32], usize)),
    ) -> Self {
        if total_peaks == 0 {
            return Self::empty_q16(ImCodec::FALLBACK_RANGE);
        }
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        let mut has_inf = false;
        visit(&mut |src, pad_nan| {
            let _ = pad_nan;
            for &v in src {
                if v.is_nan() {
                    continue;
                }
                if !v.is_finite() {
                    has_inf = true;
                    break;
                }
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
        });
        let codec_opt = if has_inf {
            None
        } else if lo <= hi {
            ImCodec::from_range(lo, hi)
        } else {
            Some(ImCodec::FALLBACK_RANGE)
        };
        if let Some(codec) = codec_opt {
            let mut vals = Vec::with_capacity(total_peaks);
            let mut overflow: Option<Vec<f32>> = None;
            visit(&mut |src, pad_nan| {
                if let Some(f) = overflow.as_mut() {
                    f.extend_from_slice(src);
                    f.resize(f.len() + pad_nan, f32::NAN);
                    return;
                }
                for (k, &v) in src.iter().enumerate() {
                    if let Some(q) = codec.try_encode(v) {
                        vals.push(q);
                    } else {
                        let mut f = Vec::with_capacity(total_peaks);
                        f.extend(vals.iter().map(|&q| codec.decode(q)));
                        f.extend_from_slice(&src[k..]);
                        f.resize(f.len() + pad_nan, f32::NAN);
                        overflow = Some(f);
                        return;
                    }
                }
                vals.resize(vals.len() + pad_nan, IM_Q16_NAN);
            });
            match overflow {
                None => Self::Q16 { vals, codec },
                Some(f) => Self::F32(f),
            }
        } else {
            let mut out = Vec::with_capacity(total_peaks);
            visit(&mut |src, pad_nan| {
                out.extend_from_slice(src);
                out.resize(out.len() + pad_nan, f32::NAN);
            });
            Self::F32(out)
        }
    }
}

/// Borrowed per-scan 1/K0 view unifying exact `f32` slices and quantized `Q16` buffers.
#[derive(Clone, Copy, Debug)]
pub enum ScanIm<'a> {
    F32(&'a [f32]),
    Q16 { vals: &'a [u16], codec: ImCodec },
}

impl<'a> ScanIm<'a> {
    #[inline]
    pub fn len(&self) -> usize {
        match *self {
            Self::F32(s) => s.len(),
            Self::Q16 { vals, .. } => vals.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(&self, j: usize) -> f32 {
        match *self {
            Self::F32(s) => s[j],
            Self::Q16 { vals, codec } => codec.decode(vals[j]),
        }
    }

    #[inline]
    pub fn iter(&self) -> ScanImIter<'a> {
        ScanImIter { im: *self, pos: 0 }
    }

    pub fn to_vec(&self) -> Vec<f32> {
        match *self {
            Self::F32(s) => s.to_vec(),
            Self::Q16 { vals, codec } => vals.iter().map(|&q| codec.decode(q)).collect(),
        }
    }
}

/// Exact-size iterator yielding decoded `f32` 1/K0 values from a [`ScanIm`].
pub struct ScanImIter<'a> {
    im: ScanIm<'a>,
    pos: usize,
}

impl<'a> Iterator for ScanImIter<'a> {
    type Item = f32;

    #[inline]
    fn next(&mut self) -> Option<f32> {
        if self.pos < self.im.len() {
            let v = self.im.get(self.pos);
            self.pos += 1;
            Some(v)
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.im.len() - self.pos;
        (rem, Some(rem))
    }
}

impl<'a> ExactSizeIterator for ScanImIter<'a> {}

/// Bijective, `Ord + Hash` bit representation of all 5 fields of [`IsolationWindow`].
///
/// Field order matches [`IsolationWindow::key`] first (`lower_mz`, `upper_mz`, `im_lower`,
/// `im_upper`), so sorting unique windows by `WindowBits` produces the exact same ascending
/// m/z (then 1/K0) order that `BTreeMap<WindowKey, _>` produces across `extract`,
/// `search_seed`, and `localise`, while still keeping windows with distinct `target_mz`
/// (or `Some(f32::from_bits(u32::MAX))` vs `None`) distinct and bit-exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct WindowBits {
    lower_mz: u64,
    upper_mz: u64,
    im_lower_key: u32,
    im_upper_key: u32,
    target_mz: u64,
    im_lower_none: bool,
    im_upper_none: bool,
}

impl WindowBits {
    #[inline]
    fn of(w: &IsolationWindow) -> Self {
        Self {
            lower_mz: w.lower_mz.to_bits(),
            upper_mz: w.upper_mz.to_bits(),
            im_lower_key: w.im_lower.map_or(u32::MAX, f32::to_bits),
            im_upper_key: w.im_upper.map_or(u32::MAX, f32::to_bits),
            target_mz: w.target_mz.to_bits(),
            im_lower_none: w.im_lower.is_none(),
            im_upper_none: w.im_upper.is_none(),
        }
    }
}

/// Sort unique windows by [`WindowBits`] and remap `window_id` in place so the window table
/// and ids are deterministic regardless of thread count or part boundaries.
fn canonicalize_windows(
    mut windows: Vec<IsolationWindow>,
    window_id: &mut [u32],
) -> Vec<IsolationWindow> {
    let mut order: Vec<(WindowBits, u32)> = windows
        .iter()
        .enumerate()
        .map(|(i, w)| (WindowBits::of(w), i as u32))
        .collect();
    if order.windows(2).all(|p| p[0].0 < p[1].0) {
        windows.shrink_to_fit();
        return windows;
    }
    order.sort_unstable_by_key(|a| a.0);
    let mut remap = vec![0u32; windows.len()];
    let mut canon = Vec::with_capacity(windows.len());
    for (new_id, &(_, old_id)) in order.iter().enumerate() {
        remap[old_id as usize] = new_id as u32;
        canon.push(windows[old_id as usize]);
    }
    for id in window_id.iter_mut() {
        *id = remap[*id as usize];
    }
    canon
}

/// CSR peak offsets for [`Ms2Run`] and [`Ms1Run`]: `range(si)` is the contiguous peak slice
/// of scan `si`.
///
/// Uses 32-bit offsets whenever total peaks fit in `u32::MAX` (4 B/scan) and switches to
/// 64-bit offsets automatically above `u32::MAX` (8 B/scan). Always holds `n_scans + 1`
/// monotonically non-decreasing entries starting at `0` (so an empty run holds `[0]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PeakOffsets {
    U32(Vec<u32>),
    U64(Vec<u64>),
}

#[cfg(test)]
thread_local! {
    static FORCE_U64_OFFSETS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
struct ForceU64Guard(bool);

#[cfg(test)]
impl ForceU64Guard {
    fn new() -> Self {
        let prev = FORCE_U64_OFFSETS.with(|f| f.replace(true));
        Self(prev)
    }
}

#[cfg(test)]
impl Drop for ForceU64Guard {
    fn drop(&mut self) {
        FORCE_U64_OFFSETS.with(|f| f.set(self.0));
    }
}

#[inline]
fn use_u32_offsets(total_peaks: usize) -> bool {
    #[cfg(test)]
    if FORCE_U64_OFFSETS.with(|f| f.get()) {
        return false;
    }
    u32::try_from(total_peaks).is_ok()
}

impl Default for PeakOffsets {
    fn default() -> Self {
        Self::empty()
    }
}

impl PeakOffsets {
    /// Empty offset vector (`[0]`, zero scans, zero peaks).
    pub fn empty() -> Self {
        PeakOffsets::U32(vec![0])
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            PeakOffsets::U32(v) => v.len(),
            PeakOffsets::U64(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn num_scans(&self) -> usize {
        self.len().saturating_sub(1)
    }

    #[inline]
    pub fn get(&self, i: usize) -> usize {
        match self {
            PeakOffsets::U32(v) => v[i] as usize,
            PeakOffsets::U64(v) => v[i] as usize,
        }
    }

    #[inline]
    pub fn range(&self, si: usize) -> std::ops::Range<usize> {
        match self {
            PeakOffsets::U32(v) => (v[si] as usize)..(v[si + 1] as usize),
            PeakOffsets::U64(v) => (v[si] as usize)..(v[si + 1] as usize),
        }
    }

    #[inline]
    pub fn total(&self) -> usize {
        if self.is_empty() {
            0
        } else {
            self.get(self.len() - 1)
        }
    }

    #[inline]
    pub fn is_u64(&self) -> bool {
        matches!(self, PeakOffsets::U64(_))
    }

    pub fn bytes_used(&self) -> usize {
        match self {
            PeakOffsets::U32(v) => crate::memlog::bytes_of(v),
            PeakOffsets::U64(v) => crate::memlog::bytes_of(v),
        }
    }

    pub fn capacity_bytes(&self) -> usize {
        match self {
            PeakOffsets::U32(v) => v.capacity() * std::mem::size_of::<u32>(),
            PeakOffsets::U64(v) => v.capacity() * std::mem::size_of::<u64>(),
        }
    }

    fn from_lens(lens: &[u32], total_peaks: usize) -> Self {
        if use_u32_offsets(total_peaks) {
            let mut offs = Vec::with_capacity(lens.len() + 1);
            let mut acc = 0u32;
            offs.push(0);
            for &n in lens {
                acc += n;
                offs.push(acc);
            }
            assert_eq!(acc as usize, total_peaks);
            PeakOffsets::U32(offs)
        } else {
            let mut offs = Vec::with_capacity(lens.len() + 1);
            let mut acc = 0u64;
            offs.push(0);
            for &n in lens {
                acc += n as u64;
                offs.push(acc);
            }
            assert_eq!(acc as usize, total_peaks);
            PeakOffsets::U64(offs)
        }
    }

    fn from_perm_lens(perm: &[u32], raw_lens: &[u32], total_peaks: usize) -> Self {
        if use_u32_offsets(total_peaks) {
            let mut offs = Vec::with_capacity(perm.len() + 1);
            let mut acc = 0u32;
            offs.push(0);
            for &p in perm {
                acc += raw_lens[p as usize];
                offs.push(acc);
            }
            assert_eq!(acc as usize, total_peaks);
            PeakOffsets::U32(offs)
        } else {
            let mut offs = Vec::with_capacity(perm.len() + 1);
            let mut acc = 0u64;
            offs.push(0);
            for &p in perm {
                acc += raw_lens[p as usize] as u64;
                offs.push(acc);
            }
            assert_eq!(acc as usize, total_peaks);
            PeakOffsets::U64(offs)
        }
    }
}

/// Flat Structure-of-Arrays (SoA) CSR store of MS2 scans (`ZTS-01`).
///
/// Replaces `Vec<Ms2Scan>` (104 B/scan + 1-2 heap allocations per scan) with 6-7 flat
/// buffers total (20 B/scan spine + 8-10 B/peak with Q16 1/K0, exact pre-sized capacity,
/// zero per-scan allocator slack).
#[derive(Clone, Debug)]
pub struct Ms2Run {
    scan_index: Vec<u32>,
    rt_seconds: Vec<f64>,
    window_id: Vec<u32>,
    windows: Vec<IsolationWindow>,
    peak_offsets: PeakOffsets,
    peak_mz: Vec<f32>,
    peak_intensity: Vec<f32>,
    /// `Some` iff the run has >= 1 scan and carries per-peak 1/K0 (`len == peak_mz.len()`).
    peak_im: Option<PeakIm>,
}

impl Default for Ms2Run {
    fn default() -> Self {
        Self::empty()
    }
}

impl Ms2Run {
    /// Empty MS2 run with zero scans and zero peaks (`has_im() == false`).
    pub fn empty() -> Self {
        Self {
            scan_index: Vec::new(),
            rt_seconds: Vec::new(),
            window_id: Vec::new(),
            windows: Vec::new(),
            peak_offsets: PeakOffsets::empty(),
            peak_mz: Vec::new(),
            peak_intensity: Vec::new(),
            peak_im: None,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.scan_index.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.scan_index.is_empty()
    }

    #[inline]
    pub fn total_peaks(&self) -> usize {
        self.peak_mz.len()
    }

    #[inline]
    pub fn has_im(&self) -> bool {
        self.peak_im.is_some()
    }

    #[inline]
    pub fn scan_index(&self, si: usize) -> u32 {
        self.scan_index[si]
    }

    #[inline]
    pub fn rt(&self, si: usize) -> f64 {
        self.rt_seconds[si]
    }

    #[inline]
    pub fn window_id(&self, si: usize) -> u32 {
        self.window_id[si]
    }

    #[inline]
    pub fn window(&self, si: usize) -> &IsolationWindow {
        &self.windows[self.window_id[si] as usize]
    }

    #[inline]
    pub fn windows(&self) -> &[IsolationWindow] {
        &self.windows
    }

    #[inline]
    pub fn scan_indices(&self) -> &[u32] {
        &self.scan_index
    }

    #[inline]
    pub fn rt_seconds(&self) -> &[f64] {
        &self.rt_seconds
    }

    #[inline]
    pub fn window_ids(&self) -> &[u32] {
        &self.window_id
    }

    #[inline]
    pub fn peak_offsets(&self) -> &PeakOffsets {
        &self.peak_offsets
    }

    #[inline]
    pub fn peak_range(&self, si: usize) -> std::ops::Range<usize> {
        self.peak_offsets.range(si)
    }

    #[inline]
    pub fn n_peaks(&self, si: usize) -> usize {
        let r = self.peak_offsets.range(si);
        r.end - r.start
    }

    #[inline]
    pub fn mz(&self, si: usize) -> &[f32] {
        let r = self.peak_offsets.range(si);
        &self.peak_mz[r]
    }

    #[inline]
    pub fn intensity(&self, si: usize) -> &[f32] {
        let r = self.peak_offsets.range(si);
        &self.peak_intensity[r]
    }

    #[inline]
    pub fn im(&self, si: usize) -> Option<ScanIm<'_>> {
        let r = self.peak_offsets.range(si);
        self.peak_im.as_ref().map(|v| v.slice_view(r))
    }

    #[inline]
    pub fn im_codec(&self) -> Option<ImCodec> {
        self.peak_im.as_ref().and_then(PeakIm::codec)
    }

    #[inline]
    pub fn all_mz(&self) -> &[f32] {
        &self.peak_mz
    }

    #[inline]
    pub fn all_intensity(&self) -> &[f32] {
        &self.peak_intensity
    }

    #[inline]
    pub fn im_bytes(&self) -> usize {
        self.peak_im.as_ref().map_or(0, PeakIm::bytes_used)
    }

    #[inline]
    pub fn im_capacity_bytes(&self) -> usize {
        self.peak_im.as_ref().map_or(0, PeakIm::capacity_bytes)
    }

    pub fn bytes_used(&self) -> usize {
        crate::memlog::bytes_of(&self.scan_index)
            + crate::memlog::bytes_of(&self.rt_seconds)
            + crate::memlog::bytes_of(&self.window_id)
            + crate::memlog::bytes_of(&self.windows)
            + self.peak_offsets.bytes_used()
            + crate::memlog::bytes_of(&self.peak_mz)
            + crate::memlog::bytes_of(&self.peak_intensity)
            + self.im_bytes()
    }

    pub fn capacity_bytes(&self) -> usize {
        self.scan_index.capacity() * std::mem::size_of::<u32>()
            + self.rt_seconds.capacity() * std::mem::size_of::<f64>()
            + self.window_id.capacity() * std::mem::size_of::<u32>()
            + self.windows.capacity() * std::mem::size_of::<IsolationWindow>()
            + self.peak_offsets.capacity_bytes()
            + self.peak_mz.capacity() * std::mem::size_of::<f32>()
            + self.peak_intensity.capacity() * std::mem::size_of::<f32>()
            + self.im_capacity_bytes()
    }

    /// Pack `scans` into a flat [`Ms2Run`], preserving caller scan order and canonicalizing
    /// `windows` by `WindowBits`.
    pub fn from_scans(scans: &[Ms2Scan]) -> Self {
        if scans.is_empty() {
            return Self::empty();
        }
        let n = scans.len();
        let has_im = scans.iter().any(|s| s.im.is_some());
        let total_peaks: usize = scans.iter().map(|s| s.peaks.len()).sum();
        let mut scan_index = Vec::with_capacity(n);
        let mut rt_seconds = Vec::with_capacity(n);
        let mut window_id = Vec::with_capacity(n);
        let mut windows: Vec<IsolationWindow> = Vec::new();
        let mut intern: HashMap<WindowBits, u32> = HashMap::new();
        let mut lens = Vec::with_capacity(n);
        let mut peak_mz = Vec::with_capacity(total_peaks);
        let mut peak_intensity = Vec::with_capacity(total_peaks);
        for s in scans {
            scan_index.push(s.scan_index);
            rt_seconds.push(s.rt_seconds);
            let key = WindowBits::of(&s.window);
            let id = match intern.entry(key) {
                Entry::Occupied(e) => *e.get(),
                Entry::Vacant(e) => {
                    let id = u32::try_from(windows.len())
                        .expect("distinct isolation windows fit in u32");
                    windows.push(s.window);
                    *e.insert(id)
                }
            };
            window_id.push(id);
            lens.push(u32::try_from(s.peaks.len()).expect("scan peak count fits in u32"));
            for p in &s.peaks {
                peak_mz.push(p.mz);
                peak_intensity.push(p.intensity);
            }
        }
        let peak_im = has_im.then(|| {
            PeakIm::pack_from_f32_slices(total_peaks, |emit| {
                for s in scans {
                    match &s.im {
                        Some(v) => {
                            let k = v.len().min(s.peaks.len());
                            emit(&v[..k], s.peaks.len() - k);
                        }
                        None => emit(&[], s.peaks.len()),
                    }
                }
            })
        });
        let windows = canonicalize_windows(windows, &mut window_id);
        let peak_offsets = PeakOffsets::from_lens(&lens, total_peaks);
        Self {
            scan_index,
            rt_seconds,
            window_id,
            windows,
            peak_offsets,
            peak_mz,
            peak_intensity,
            peak_im,
        }
    }

    /// Materialize the flat store back into `Vec<Ms2Scan>`.
    pub fn to_scans(&self) -> Vec<Ms2Scan> {
        let mut out = Vec::with_capacity(self.len());
        for si in 0..self.len() {
            let r = self.peak_offsets.range(si);
            let peaks = self.peak_mz[r.clone()]
                .iter()
                .zip(&self.peak_intensity[r.clone()])
                .map(|(&mz, &intensity)| Peak { mz, intensity })
                .collect();
            let im = self.im(si).map(|s| s.to_vec());
            out.push(Ms2Scan {
                scan_index: self.scan_index[si],
                rt_seconds: self.rt_seconds[si],
                window: *self.window(si),
                peaks,
                im,
            });
        }
        out
    }
}

/// Borrowed view over a single MS2 scan's peaks, unifying AoS (`&[Peak]`) and SoA
/// (`mz`, `intensity` slices from [`Ms2Run`]) without copying or allocation.
#[derive(Clone, Copy, Debug)]
pub enum ScanPeaks<'a> {
    AoS(&'a [Peak]),
    SoA { mz: &'a [f32], intensity: &'a [f32] },
}

impl<'a> ScanPeaks<'a> {
    #[inline]
    pub fn len(&self) -> usize {
        match *self {
            Self::AoS(p) => p.len(),
            Self::SoA { mz, .. } => mz.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn mz(&self, j: usize) -> f32 {
        match *self {
            Self::AoS(p) => p[j].mz,
            Self::SoA { mz, .. } => mz[j],
        }
    }

    #[inline]
    pub fn intensity(&self, j: usize) -> f32 {
        match *self {
            Self::AoS(p) => p[j].intensity,
            Self::SoA { intensity, .. } => intensity[j],
        }
    }

    #[inline]
    pub fn nearest_peak(&self, target: f64, tol_ppm: f64) -> Option<usize> {
        match *self {
            Self::AoS(p) => nearest_peak(p, target, tol_ppm),
            Self::SoA { mz, .. } => nearest_mz(mz, target, tol_ppm),
        }
    }
}

/// Borrowed view over an MS2 scan collection, unifying `&[Ms2Scan]` (AoS) and
/// `&Ms2Run` (flat SoA CSR) behind bit-identical accessors.
#[derive(Clone, Copy, Debug)]
pub enum Ms2View<'a> {
    Scans(&'a [Ms2Scan]),
    Run(&'a Ms2Run),
}

impl<'a> From<&'a [Ms2Scan]> for Ms2View<'a> {
    #[inline]
    fn from(s: &'a [Ms2Scan]) -> Self {
        Self::Scans(s)
    }
}

impl<'a> From<&'a Vec<Ms2Scan>> for Ms2View<'a> {
    #[inline]
    fn from(s: &'a Vec<Ms2Scan>) -> Self {
        Self::Scans(s.as_slice())
    }
}

impl<'a> From<&'a Ms2Run> for Ms2View<'a> {
    #[inline]
    fn from(r: &'a Ms2Run) -> Self {
        Self::Run(r)
    }
}

impl<'a> Ms2View<'a> {
    #[inline]
    pub fn len(&self) -> usize {
        match *self {
            Self::Scans(s) => s.len(),
            Self::Run(r) => r.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn has_im(&self) -> bool {
        match *self {
            Self::Scans(s) => s.iter().any(|x| x.im.is_some()),
            Self::Run(r) => r.has_im(),
        }
    }

    #[inline]
    pub fn scan_index(&self, si: usize) -> u32 {
        match *self {
            Self::Scans(s) => s[si].scan_index,
            Self::Run(r) => r.scan_index(si),
        }
    }

    #[inline]
    pub fn rt(&self, si: usize) -> f64 {
        match *self {
            Self::Scans(s) => s[si].rt_seconds,
            Self::Run(r) => r.rt(si),
        }
    }

    #[inline]
    pub fn window(&self, si: usize) -> &IsolationWindow {
        match *self {
            Self::Scans(s) => &s[si].window,
            Self::Run(r) => r.window(si),
        }
    }

    #[inline]
    pub fn n_peaks(&self, si: usize) -> usize {
        match *self {
            Self::Scans(s) => s[si].peaks.len(),
            Self::Run(r) => r.n_peaks(si),
        }
    }

    #[inline]
    pub fn im(&self, si: usize) -> Option<ScanIm<'a>> {
        match *self {
            Self::Scans(s) => s[si].im.as_deref().map(ScanIm::F32),
            Self::Run(r) => r.im(si),
        }
    }

    #[inline]
    pub fn peaks(&self, si: usize) -> ScanPeaks<'a> {
        match *self {
            Self::Scans(s) => ScanPeaks::AoS(&s[si].peaks),
            Self::Run(r) => ScanPeaks::SoA {
                mz: r.mz(si),
                intensity: r.intensity(si),
            },
        }
    }

    #[inline]
    pub fn nearest_peak(&self, si: usize, target: f64, tol_ppm: f64) -> Option<usize> {
        self.peaks(si).nearest_peak(target, tol_ppm)
    }

    #[inline]
    pub fn scan_at_rt(&self, rt: f64, pm: f64) -> Option<usize> {
        let first = match *self {
            Self::Scans(s) => s.partition_point(|x| x.rt_seconds < rt),
            Self::Run(r) => r.rt_seconds().partition_point(|&t| t < rt),
        };
        if first == self.len() || self.rt(first).to_bits() != rt.to_bits() {
            return None;
        }
        let mut i = first;
        while i < self.len() && self.rt(i).to_bits() == rt.to_bits() {
            let w = self.window(i);
            if w.lower_mz <= pm && pm <= w.upper_mz {
                return Some(i);
            }
            i += 1;
        }
        Some(first)
    }

    #[inline]
    pub fn bytes_used(&self) -> usize {
        match *self {
            Self::Scans(s) => {
                std::mem::size_of_val(s)
                    + s.iter()
                        .map(|x| {
                            x.peaks.len() * std::mem::size_of::<Peak>()
                                + x.im
                                    .as_ref()
                                    .map_or(0, |v| v.len() * std::mem::size_of::<f32>())
                        })
                        .sum::<usize>()
            }
            Self::Run(r) => r.bytes_used(),
        }
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        match *self {
            Self::Scans(s) => {
                std::mem::size_of_val(s)
                    + s.iter()
                        .map(|x| {
                            x.peaks.capacity() * std::mem::size_of::<Peak>()
                                + x.im
                                    .as_ref()
                                    .map_or(0, |v| v.capacity() * std::mem::size_of::<f32>())
                        })
                        .sum::<usize>()
            }
            Self::Run(r) => r.capacity_bytes(),
        }
    }
}

/// Flat Structure-of-Arrays (SoA) CSR store of MS1 scans (`ZTS-01`).
///
/// Replaces `Vec<Ms1Scan>` (88 B/scan + 2-3 heap allocations per scan) with 5-6 flat
/// buffers total (16 B/scan spine + 8-10 B/peak with Q16 1/K0).
#[derive(Clone, Debug)]
pub struct Ms1Run {
    scan_index: Vec<u32>,
    rt_seconds: Vec<f64>,
    peak_offsets: PeakOffsets,
    peak_mz: Vec<f32>,
    peak_intensity: Vec<f32>,
    /// `Some` iff the run has >= 1 scan and carries per-peak 1/K0 (`len == peak_mz.len()`).
    peak_im: Option<PeakIm>,
}

impl Default for Ms1Run {
    fn default() -> Self {
        Self::empty()
    }
}

impl Ms1Run {
    /// Empty MS1 run with zero scans and zero peaks (`has_im() == false`).
    pub fn empty() -> Self {
        Self {
            scan_index: Vec::new(),
            rt_seconds: Vec::new(),
            peak_offsets: PeakOffsets::empty(),
            peak_mz: Vec::new(),
            peak_intensity: Vec::new(),
            peak_im: None,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.scan_index.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.scan_index.is_empty()
    }

    #[inline]
    pub fn total_peaks(&self) -> usize {
        self.peak_mz.len()
    }

    #[inline]
    pub fn has_im(&self) -> bool {
        self.peak_im.is_some()
    }

    #[inline]
    pub fn scan_index(&self, si: usize) -> u32 {
        self.scan_index[si]
    }

    #[inline]
    pub fn rt(&self, si: usize) -> f64 {
        self.rt_seconds[si]
    }

    #[inline]
    pub fn scan_indices(&self) -> &[u32] {
        &self.scan_index
    }

    #[inline]
    pub fn rt_seconds(&self) -> &[f64] {
        &self.rt_seconds
    }

    #[inline]
    pub fn peak_offsets(&self) -> &PeakOffsets {
        &self.peak_offsets
    }

    #[inline]
    pub fn peak_range(&self, si: usize) -> std::ops::Range<usize> {
        self.peak_offsets.range(si)
    }

    #[inline]
    pub fn n_peaks(&self, si: usize) -> usize {
        let r = self.peak_offsets.range(si);
        r.end - r.start
    }

    #[inline]
    pub fn mz(&self, si: usize) -> &[f32] {
        let r = self.peak_offsets.range(si);
        &self.peak_mz[r]
    }

    #[inline]
    pub fn intensity(&self, si: usize) -> &[f32] {
        let r = self.peak_offsets.range(si);
        &self.peak_intensity[r]
    }

    #[inline]
    pub fn im(&self, si: usize) -> Option<ScanIm<'_>> {
        let r = self.peak_offsets.range(si);
        self.peak_im.as_ref().map(|v| v.slice_view(r))
    }

    #[inline]
    pub fn im_codec(&self) -> Option<ImCodec> {
        self.peak_im.as_ref().and_then(PeakIm::codec)
    }

    #[inline]
    pub fn all_mz(&self) -> &[f32] {
        &self.peak_mz
    }

    #[inline]
    pub fn all_intensity(&self) -> &[f32] {
        &self.peak_intensity
    }

    #[inline]
    pub fn im_bytes(&self) -> usize {
        self.peak_im.as_ref().map_or(0, PeakIm::bytes_used)
    }

    #[inline]
    pub fn im_capacity_bytes(&self) -> usize {
        self.peak_im.as_ref().map_or(0, PeakIm::capacity_bytes)
    }

    pub fn bytes_used(&self) -> usize {
        crate::memlog::bytes_of(&self.scan_index)
            + crate::memlog::bytes_of(&self.rt_seconds)
            + self.peak_offsets.bytes_used()
            + crate::memlog::bytes_of(&self.peak_mz)
            + crate::memlog::bytes_of(&self.peak_intensity)
            + self.im_bytes()
    }

    pub fn capacity_bytes(&self) -> usize {
        self.scan_index.capacity() * std::mem::size_of::<u32>()
            + self.rt_seconds.capacity() * std::mem::size_of::<f64>()
            + self.peak_offsets.capacity_bytes()
            + self.peak_mz.capacity() * std::mem::size_of::<f32>()
            + self.peak_intensity.capacity() * std::mem::size_of::<f32>()
            + self.im_capacity_bytes()
    }

    /// Pack `scans` into a flat [`Ms1Run`], preserving caller scan order and truncating each
    /// scan to `mz.len().min(intensity.len())` to match [`load_ms1`].
    pub fn from_scans(scans: &[Ms1Scan]) -> Self {
        if scans.is_empty() {
            return Self::empty();
        }
        let n = scans.len();
        let has_im = scans.iter().any(|s| s.im.is_some());
        let total_peaks: usize = scans
            .iter()
            .map(|s| s.mz.len().min(s.intensity.len()))
            .sum();
        let mut scan_index = Vec::with_capacity(n);
        let mut rt_seconds = Vec::with_capacity(n);
        let mut lens = Vec::with_capacity(n);
        let mut peak_mz = Vec::with_capacity(total_peaks);
        let mut peak_intensity = Vec::with_capacity(total_peaks);
        for s in scans {
            let np = s.mz.len().min(s.intensity.len());
            scan_index.push(s.scan_index);
            rt_seconds.push(s.rt_seconds);
            lens.push(u32::try_from(np).expect("scan peak count fits in u32"));
            peak_mz.extend_from_slice(&s.mz[..np]);
            peak_intensity.extend_from_slice(&s.intensity[..np]);
        }
        let peak_im = has_im.then(|| {
            PeakIm::pack_from_f32_slices(total_peaks, |emit| {
                for s in scans {
                    let np = s.mz.len().min(s.intensity.len());
                    match &s.im {
                        Some(v) => {
                            let k = v.len().min(np);
                            emit(&v[..k], np - k);
                        }
                        None => emit(&[], np),
                    }
                }
            })
        });
        let peak_offsets = PeakOffsets::from_lens(&lens, total_peaks);
        Self {
            scan_index,
            rt_seconds,
            peak_offsets,
            peak_mz,
            peak_intensity,
            peak_im,
        }
    }

    /// Materialize the flat store back into `Vec<Ms1Scan>`.
    pub fn to_scans(&self) -> Vec<Ms1Scan> {
        let mut out = Vec::with_capacity(self.len());
        for si in 0..self.len() {
            let r = self.peak_offsets.range(si);
            out.push(Ms1Scan {
                scan_index: self.scan_index[si],
                rt_seconds: self.rt_seconds[si],
                mz: self.peak_mz[r.clone()].to_vec(),
                intensity: self.peak_intensity[r.clone()].to_vec(),
                im: self.im(si).map(|s| s.to_vec()),
            });
        }
        out
    }
}

/// An MS1 scan with centroided peaks.
#[derive(Clone, Debug)]
pub struct Ms1Scan {
    pub scan_index: u32,
    pub rt_seconds: f64,
    /// Peak m/z, f32 exactly as the spectra artifact stores it. Consumers widen to f64 at
    /// the comparison (`extract::sum_near`), which yields the very values the previous
    /// `Vec<f64>` copy held, at two-thirds of the footprint.
    pub mz: Vec<f32>,
    pub intensity: Vec<f32>,
    /// Per-peak 1/K0 (V s cm^-2), parallel to `mz`, for spectra that carry ion mobility
    /// (spectra v2, the native diaPASEF reader). `None` on 3D spectra, where nothing is
    /// decoded or allocated for it.
    pub im: Option<Vec<f32>>,
}

/// The named peak-list column of one batch as a borrowed view ([`ListF32`]), whichever
/// offset width it was written with.
///
/// `convert` writes the peak columns as `LargeListF32` (64-bit offsets), because a
/// 32-bit arrow list offset saturates above 2^31-1 total values and the builder then
/// unwraps a `None` deep inside arrow. A reader that downcasts only to `ListArray`
/// therefore fails with `column 'mz' is not a list` -- which is exactly how this was
/// found, by CI, after the writer moved and the reader did not. Accepting both is the
/// right shape regardless: spectra artifacts written by an earlier version carry `List`,
/// and there is no reason to refuse them.
///
/// The view resolves the offsets and the child values once per batch; reaching a row
/// through `ListArray::value(k)` built an `Arc`'d `ArrayRef` per row per column and threw
/// it away after the copy (2x per row, measured in mumdia-io's
/// `bench_list_view_against_the_per_row_arrayref`).
pub(crate) fn list_col<'a>(b: &'a RecordBatch, name: &str) -> Result<ListF32<'a>> {
    let i = b
        .schema()
        .index_of(name)
        .map_err(|_| anyhow!("column '{name}' not found"))?;
    let col = b.column(i);
    if !matches!(col.data_type(), DataType::List(_) | DataType::LargeList(_)) {
        return Err(anyhow!(
            "column '{name}' is not a float list (arrow type {:?}); expected List or \
             LargeList of f32",
            col.data_type()
        ));
    }
    ListF32::of(col, name)
}

/// Footer key of a `spectra_ms2.parquet` that [`thin_ms2`] thinned (`output.retain =
/// evidence`), and its value: only the apex scans keep their peak lists.
pub const THINNED_KEY: &str = "mumdia.thinned";
pub const THINNED_APEX_SCANS: &str = "apex_scans";

/// Refuse a spectra table [`thin_ms2`] thinned. Its other scans read as empty spectra, which
/// a search or a localisation would take for scans without signal. Every reader of the peak
/// lists calls this; a reader of the scalar columns ([`load_q1_sweep`]) does not need to.
pub(crate) fn refuse_thinned(t: &TableFile) -> Result<()> {
    match t.metadata_value(THINNED_KEY) {
        None => Ok(()),
        Some(how) => Err(anyhow!(
            "{} was thinned by output.retain = evidence, the default tier of `run` and \
             `run-experiment` ({THINNED_KEY} = {how}): only the apex scans of the run's scored \
             rows keep their peaks, and every other scan is empty. `mumdia convert` on the \
             input writes the full table again, and a search run with `--retain viewer` or \
             `--retain all` keeps it",
            t.path()
        )),
    }
}

/// What [`thin_ms2`] did to a table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Thinned {
    /// The rows of the table, all kept.
    pub scans: u64,
    /// The rows that kept their peak lists.
    pub scans_kept: u64,
    pub peaks_before: u64,
    pub peaks_after: u64,
    /// Distinct apex retention times that no scan carried.
    pub apex_unmatched: u64,
}

/// Batch size for Pass-1 scalar `rt_seconds` scan in [`thin_ms2_sorted`] (512 KiB/batch).
const THIN_RT_BATCH_ROWS: usize = 65_536;
/// Cap rewritten row-group size in [`thin_ms2_sorted`] so huge external row groups
/// (e.g. pyarrow's 1M default) cannot spike `EncodingPlan::of` / writer buffers.
/// MuMDIA's `SPECTRA_CHUNK = 2048` and existing tests (`64`) are well below this cap.
const THIN_MAX_ROW_GROUP_ROWS: usize = 8_192;

#[derive(Clone, Copy)]
enum ThinColSrc {
    Scalar(usize),
    List(usize),
}

/// Build an Arrow `List` or `LargeList` column of `len` valid empty lists matching `field`.
fn empty_list_col(field: &arrow::datatypes::Field, len: usize) -> Result<arrow::array::ArrayRef> {
    use arrow::array::{new_empty_array, GenericListArray};
    use arrow::buffer::OffsetBuffer;
    match field.data_type() {
        DataType::List(item) => Ok(std::sync::Arc::new(GenericListArray::<i32>::try_new(
            item.clone(),
            OffsetBuffer::from_lengths(vec![0usize; len]),
            new_empty_array(item.data_type()),
            None,
        )?)),
        DataType::LargeList(item) => Ok(std::sync::Arc::new(GenericListArray::<i64>::try_new(
            item.clone(),
            OffsetBuffer::from_lengths(vec![0usize; len]),
            new_empty_array(item.data_type()),
            None,
        )?)),
        other => Err(anyhow!(
            "column '{}' is {other:?}, not a list",
            field.name()
        )),
    }
}

/// Streaming cursor over a `scan_selected` peak reader holding at most one batch in memory.
struct KeptPeakCursor {
    reader: mumdia_io::table::BatchReader,
    cur: Option<RecordBatch>,
    off: usize,
}

impl KeptPeakCursor {
    fn new(reader: mumdia_io::table::BatchReader) -> Self {
        Self {
            reader,
            cur: None,
            off: 0,
        }
    }

    fn take_rows(
        &mut self,
        mut need: usize,
        path: &str,
    ) -> Result<Vec<(RecordBatch, usize, usize)>> {
        let mut out = Vec::new();
        while need > 0 {
            let batch = match self.cur.take() {
                Some(b) => b,
                None => loop {
                    match self.reader.next() {
                        Some(Ok(b)) if b.num_rows() > 0 => {
                            self.off = 0;
                            break b;
                        }
                        Some(Ok(_)) => continue,
                        Some(Err(e)) => {
                            return Err(e).with_context(|| format!("thinning {path}"));
                        }
                        None => {
                            return Err(anyhow!(
                                "thinning {path}: selected peak stream ended {need} rows early"
                            ));
                        }
                    }
                },
            };
            let avail = batch.num_rows() - self.off;
            if avail == 0 {
                self.off = 0;
                continue;
            }
            let take = avail.min(need);
            let start = self.off;
            self.off += take;
            need -= take;
            if self.off < batch.num_rows() {
                out.push((batch.clone(), start, take));
                self.cur = Some(batch);
            } else {
                out.push((batch, start, take));
                self.off = 0;
            }
        }
        Ok(out)
    }

    fn finish(mut self, path: &str) -> Result<()> {
        if let Some(b) = self.cur.take() {
            if self.off < b.num_rows() {
                bail!(
                    "thinning {path}: selected peak stream had {} trailing rows",
                    b.num_rows() - self.off
                );
            }
        }
        for b in self.reader {
            let b = b.with_context(|| format!("thinning {path}"))?;
            if b.num_rows() > 0 {
                bail!(
                    "thinning {path}: selected peak stream had {} trailing rows",
                    b.num_rows()
                );
            }
        }
        Ok(())
    }
}

/// Scatter kept peak rows from `slices` back into a full batch of `batch_keep.len()` rows.
///
/// Dropped rows become valid empty lists `[]`, kept null list rows stay null, kept empty
/// rows stay valid empty lists `[]`, and kept non-empty rows preserve their child values
/// verbatim (including null `f32` items via a pre-sized `MutableArrayData` fallback).
fn scatter_kept_list<O: arrow::array::OffsetSizeTrait>(
    slices: &[(RecordBatch, usize, usize)],
    col_pos: usize,
    batch_keep: &[bool],
    field: &arrow::datatypes::Field,
) -> Result<(arrow::array::ArrayRef, u64)> {
    use arrow::array::{make_array, Float32Array, GenericListArray, MutableArrayData};
    use arrow::buffer::{NullBuffer, OffsetBuffer};
    let (DataType::List(item) | DataType::LargeList(item)) = field.data_type() else {
        return Err(anyhow!(
            "column '{}' is {:?}, not a list",
            field.name(),
            field.data_type()
        ));
    };
    let mut arrs: Vec<&GenericListArray<O>> = Vec::with_capacity(slices.len());
    for (batch, _, _) in slices {
        let a = batch
            .column(col_pos)
            .as_any()
            .downcast_ref::<GenericListArray<O>>()
            .ok_or_else(|| anyhow!("a peak column is not the list its type names"))?;
        arrs.push(a);
    }
    let fast_f32 = arrs.iter().all(|a| {
        a.values()
            .as_any()
            .downcast_ref::<Float32Array>()
            .is_some_and(|c| c.null_count() == 0)
    });

    let mut total_vals = 0usize;
    let mut any_kept_null = false;
    let mut si = 0usize;
    let mut local_row = 0usize;
    for &kept in batch_keep {
        if !kept {
            continue;
        }
        while si < slices.len() && local_row >= slices[si].2 {
            si += 1;
            local_row = 0;
        }
        let abs_row = slices[si].1 + local_row;
        let arr = arrs[si];
        if arr.is_null(abs_row) {
            any_kept_null = true;
        } else {
            let off = arr.value_offsets();
            total_vals += off[abs_row + 1].as_usize() - off[abs_row].as_usize();
        }
        local_row += 1;
    }

    let mut lens = Vec::with_capacity(batch_keep.len());
    let mut nulls_vec = if any_kept_null {
        Vec::with_capacity(batch_keep.len())
    } else {
        Vec::new()
    };

    let values_arr: arrow::array::ArrayRef = if fast_f32 {
        let f32_slices: Vec<&[f32]> = arrs
            .iter()
            .map(|a| -> &[f32] {
                a.values()
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .expect("checked fast_f32")
                    .values()
            })
            .collect();
        let mut vals: Vec<f32> = Vec::with_capacity(total_vals);
        si = 0;
        local_row = 0;
        for &kept in batch_keep {
            if !kept {
                lens.push(0);
                if any_kept_null {
                    nulls_vec.push(true);
                }
                continue;
            }
            while si < slices.len() && local_row >= slices[si].2 {
                si += 1;
                local_row = 0;
            }
            let abs_row = slices[si].1 + local_row;
            let arr = arrs[si];
            if arr.is_null(abs_row) {
                lens.push(0);
                nulls_vec.push(false);
            } else {
                let off = arr.value_offsets();
                let (a, b) = (off[abs_row].as_usize(), off[abs_row + 1].as_usize());
                let n = b - a;
                if n > 0 {
                    vals.extend_from_slice(&f32_slices[si][a..b]);
                }
                lens.push(n);
                if any_kept_null {
                    nulls_vec.push(true);
                }
            }
            local_row += 1;
        }
        std::sync::Arc::new(Float32Array::from(vals))
    } else {
        let data_vec: Vec<_> = arrs.iter().map(|a| a.values().to_data()).collect();
        let data_refs: Vec<_> = data_vec.iter().collect();
        let mut values = MutableArrayData::new(data_refs, false, total_vals);
        si = 0;
        local_row = 0;
        for &kept in batch_keep {
            if !kept {
                lens.push(0);
                if any_kept_null {
                    nulls_vec.push(true);
                }
                continue;
            }
            while si < slices.len() && local_row >= slices[si].2 {
                si += 1;
                local_row = 0;
            }
            let abs_row = slices[si].1 + local_row;
            let arr = arrs[si];
            if arr.is_null(abs_row) {
                lens.push(0);
                nulls_vec.push(false);
            } else {
                let off = arr.value_offsets();
                let (a, b) = (off[abs_row].as_usize(), off[abs_row + 1].as_usize());
                let n = b - a;
                if n > 0 {
                    values.try_extend(si, a, b)?;
                }
                lens.push(n);
                if any_kept_null {
                    nulls_vec.push(true);
                }
            }
            local_row += 1;
        }
        make_array(values.freeze())
    };

    let nulls = if any_kept_null {
        Some(NullBuffer::from_iter(nulls_vec))
    } else {
        None
    };
    let out = GenericListArray::<O>::try_new(
        item.clone(),
        OffsetBuffer::from_lengths(lens),
        values_arr,
        nulls,
    )?;
    Ok((std::sync::Arc::new(out), total_vals as u64))
}

/// One peak-list column with the list of every row `keep` rejects made empty. A kept row
/// keeps its list as stored, null included. Returns the column and its peaks before and
/// after.
fn thin_list<O: arrow::array::OffsetSizeTrait>(
    col: &arrow::array::ArrayRef,
    keep: &[bool],
) -> Result<(arrow::array::ArrayRef, u64, u64)> {
    use arrow::array::{make_array, Float32Array, GenericListArray, MutableArrayData};
    use arrow::buffer::{NullBuffer, OffsetBuffer};
    let l = col
        .as_any()
        .downcast_ref::<GenericListArray<O>>()
        .ok_or_else(|| anyhow!("a peak column is not the list its type names"))?;
    let (DataType::List(field) | DataType::LargeList(field)) = l.data_type() else {
        unreachable!("downcast above");
    };
    let off = l.value_offsets();
    let mut before = 0u64;
    let mut after = 0usize;
    let mut any_kept_null = false;
    for (k, &kept) in keep.iter().enumerate() {
        if l.is_null(k) {
            if kept {
                any_kept_null = true;
            }
            continue;
        }
        let n = off[k + 1].as_usize() - off[k].as_usize();
        before += n as u64;
        if kept {
            after += n;
        }
    }
    let mut lens = Vec::with_capacity(keep.len());
    let values_arr: arrow::array::ArrayRef =
        match l.values().as_any().downcast_ref::<Float32Array>() {
            Some(f32_child) if f32_child.null_count() == 0 => {
                let src: &[f32] = f32_child.values();
                let mut vals: Vec<f32> = Vec::with_capacity(after);
                for (k, &kept) in keep.iter().enumerate() {
                    let (a, b) = (off[k].as_usize(), off[k + 1].as_usize());
                    let n = if l.is_null(k) { 0 } else { b - a };
                    if kept && n > 0 {
                        vals.extend_from_slice(&src[a..b]);
                        lens.push(n);
                    } else {
                        lens.push(0);
                    }
                }
                std::sync::Arc::new(Float32Array::from(vals))
            }
            _ => {
                let child = l.values().to_data();
                let mut values = MutableArrayData::new(vec![&child], false, after);
                for (k, &kept) in keep.iter().enumerate() {
                    let (a, b) = (off[k].as_usize(), off[k + 1].as_usize());
                    let n = if l.is_null(k) { 0 } else { b - a };
                    if kept && n > 0 {
                        values.try_extend(0, a, b)?;
                        lens.push(n);
                    } else {
                        lens.push(0);
                    }
                }
                make_array(values.freeze())
            }
        };
    let nulls = if any_kept_null {
        l.nulls().map(|n| {
            NullBuffer::from_iter(
                keep.iter()
                    .enumerate()
                    .map(|(k, &kept)| !kept || n.is_valid(k)),
            )
        })
    } else {
        None
    };
    let out = GenericListArray::<O>::try_new(
        field.clone(),
        OffsetBuffer::from_lengths(lens),
        values_arr,
        nulls,
    )?;
    Ok((std::sync::Arc::new(out), before, after as u64))
}

/// Thin the MS2 spectra table `path` in place (`output.retain = evidence`): every row and
/// every scalar column stays as it is, in order, and the peak lists (`mz`, `intensity`, and
/// `im` when the table has it) are emptied for every row whose `rt_seconds` is not, bit for
/// bit, one of `apex_rt_bits`. A viewer can then still draw the spectrum at each scored
/// row's apex from a fraction of the bytes.
///
/// Uses a two-pass selective rewrite: Pass 1 reads only `rt_seconds`; Pass 2 skips peak
/// columns on zero-kept row groups, uses `scan_selected` with the footer offset index on
/// partially-kept row groups, and falls back to full-RG streaming when all rows are kept or
/// footer `null_count` stats are absent. The thinned table is written to a temporary file
/// beside `path` with the engine's writer defaults (row-group size capped at
/// `THIN_MAX_ROW_GROUP_ROWS`) and the source's list offset width, and renamed over it.
/// The footer gains [`THINNED_KEY`], which [`load_ms2`] refuses.
pub fn thin_ms2(path: &str, apex_rt_bits: &std::collections::BTreeSet<u64>) -> Result<Thinned> {
    // BTreeSet yields strictly ascending, unique u64 values.
    let apex_sorted: Vec<u64> = apex_rt_bits.iter().copied().collect();
    thin_ms2_sorted_unique(path, &apex_sorted)
}

/// [`thin_ms2`] over a flat slice of apex `rt_seconds` bit patterns (any order; duplicates allowed).
pub(crate) fn thin_ms2_sorted(path: &str, apex_rt_bits: &[u64]) -> Result<Thinned> {
    let mut apex_sorted = apex_rt_bits.to_vec();
    apex_sorted.sort_unstable();
    apex_sorted.dedup();
    thin_ms2_sorted_unique(path, &apex_sorted)
}

fn thin_ms2_sorted_unique(path: &str, apex_sorted: &[u64]) -> Result<Thinned> {
    use mumdia_io::table::{BatchWriter, WriteOptions};
    let t = TableFile::open(path).with_context(|| format!("thinning {path}"))?;
    refuse_thinned(&t)?;
    let idx = |name: &str| {
        t.schema
            .index_of(name)
            .map_err(|_| anyhow!("thinning {path}: no {name} column"))
    };
    let (_rt_i, mz_i) = (idx("rt_seconds")?, idx("mz")?);
    let mut list_cols = vec![mz_i, idx("intensity")?];
    list_cols.extend(idx("im").ok());
    list_cols.sort_unstable();
    let n_fields = t.schema.fields().len();
    for &i in &list_cols {
        let dt = t.schema.field(i).data_type();
        if !matches!(dt, DataType::List(_) | DataType::LargeList(_)) {
            return Err(anyhow!(
                "thinning {path}: column '{}' is {dt:?}, not a list",
                t.schema.field(i).name()
            ));
        }
    }
    let schema = t.schema.clone();
    let list_names: Vec<&str> = list_cols
        .iter()
        .map(|&i| schema.field(i).name().as_str())
        .collect();
    let scalar_cols: Vec<usize> = (0..n_fields).filter(|i| !list_cols.contains(i)).collect();
    let scalar_names: Vec<&str> = scalar_cols
        .iter()
        .map(|&i| schema.field(i).name().as_str())
        .collect();

    let rg_rows = t.row_group_rows();
    let mz_stats = t.row_group_list_stats("mz")?;
    let row_group_rows = rg_rows
        .iter()
        .copied()
        .max()
        .unwrap_or(1)
        .clamp(1, THIN_MAX_ROW_GROUP_ROWS);
    let mut w = BatchWriter::with_options(
        path,
        schema.clone(),
        WriteOptions::new()
            .row_group_rows(row_group_rows)
            .metadata(THINNED_KEY, THINNED_APEX_SCANS),
    )?;
    if t.nrows == 0 {
        drop(t);
        w.close().with_context(|| format!("thinning {path}"))?;
        return Ok(Thinned {
            apex_unmatched: apex_sorted.len() as u64,
            ..Default::default()
        });
    }

    // Pass 1: read only rt_seconds to decide kept rows and unmatched apexes.
    let mut keep: Vec<bool> = Vec::with_capacity(t.nrows);
    let mut matched: Vec<bool> = vec![false; apex_sorted.len()];
    let mut st = Thinned::default();
    t.for_each_batch(Some(&["rt_seconds"]), THIN_RT_BATCH_ROWS, |b| {
        let rt = b
            .column(0)
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .ok_or_else(|| anyhow!("thinning {path}: rt_seconds is not f64"))?;
        for k in 0..rt.len() {
            let hit = if rt.is_valid(k) {
                if let Ok(pos) = apex_sorted.binary_search(&rt.value(k).to_bits()) {
                    matched[pos] = true;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            keep.push(hit);
            if hit {
                st.scans_kept += 1;
            }
        }
        st.scans += rt.len() as u64;
        Ok(())
    })
    .with_context(|| format!("thinning {path}"))?;
    st.apex_unmatched = matched.iter().filter(|&&m| !m).count() as u64;

    let has_partial = {
        let mut off = 0usize;
        rg_rows.iter().enumerate().any(|(g, &rg_len)| {
            let rg_keep = &keep[off..off + rg_len];
            off += rg_len;
            if rg_len == 0 {
                return false;
            }
            let rg_kept = rg_keep.iter().filter(|&&k| k).count();
            0 < rg_kept
                && rg_kept < rg_len
                && mz_stats.get(g).is_some_and(|s| s.null_count.is_some())
        })
    };
    let src = if has_partial {
        t.with_offset_index()?
    } else {
        t
    };

    // Pass 2: rewrite one source row group at a time.
    let mut rg_start = 0usize;
    for (g, &rg_len) in rg_rows.iter().enumerate() {
        let rg_end = rg_start + rg_len;
        if rg_len == 0 {
            continue;
        }
        let rg_keep = &keep[rg_start..rg_end];
        let rg_kept = rg_keep.iter().filter(|&&k| k).count();
        let rg_span = src.span(rg_start, rg_len)?;
        let mz_stat = mz_stats.get(g).copied();
        let stats_ok = mz_stat.is_some_and(|s| s.null_count.is_some());

        if rg_kept == 0 && stats_ok {
            // Subcase 2A: skip all peak columns (zero peak page I/O).
            st.peaks_before += mz_stat.expect("checked").non_null_est();
            let scalar_reader = rg_span
                .scan(
                    Some(&scalar_names),
                    SCAN_BATCH_ROWS,
                    &ScanOptions::default(),
                )
                .with_context(|| format!("thinning {path}"))?;
            let scalar_schema = scalar_reader.schema();
            let mut col_map = Vec::with_capacity(n_fields);
            for orig_i in 0..n_fields {
                if let Some(li) = list_cols.iter().position(|&c| c == orig_i) {
                    col_map.push(ThinColSrc::List(li));
                } else {
                    let pos = scalar_schema
                        .index_of(schema.field(orig_i).name())
                        .map_err(|_| {
                            anyhow!(
                                "thinning {path}: column '{}' missing from scalar stream",
                                schema.field(orig_i).name()
                            )
                        })?;
                    col_map.push(ThinColSrc::Scalar(pos));
                }
            }
            for batch in scalar_reader {
                let sb = batch.with_context(|| format!("thinning {path}"))?;
                let rows = sb.num_rows();
                if rows == 0 {
                    continue;
                }
                let mut built_lists = Vec::with_capacity(list_cols.len());
                for &orig_i in &list_cols {
                    built_lists.push(empty_list_col(schema.field(orig_i), rows)?);
                }
                let mut out_cols = Vec::with_capacity(n_fields);
                for &src_col in &col_map {
                    match src_col {
                        ThinColSrc::Scalar(p) => out_cols.push(sb.column(p).clone()),
                        ThinColSrc::List(li) => out_cols.push(built_lists[li].clone()),
                    }
                }
                w.write(&RecordBatch::try_new(schema.clone(), out_cols)?)?;
            }
        } else if 0 < rg_kept && rg_kept < rg_len && stats_ok {
            // Subcase 2B: selective page decode via scan_selected + streaming cursor.
            let ms = mz_stat.expect("checked");
            st.peaks_before += ms.non_null_est();
            let kept_file_rows: Vec<usize> = (0..rg_len)
                .filter(|&i| rg_keep[i])
                .map(|i| rg_start + i)
                .collect();
            let runs = build_row_runs(rg_start, rg_len, &kept_file_rows);
            let peak_batch_rows = dynamic_batch_rows(ms.non_null_est(), rg_len);
            let scalar_reader = rg_span
                .scan(
                    Some(&scalar_names),
                    SCAN_BATCH_ROWS,
                    &ScanOptions::default(),
                )
                .with_context(|| format!("thinning {path}"))?;
            let peak_reader = rg_span
                .scan_selected(
                    Some(&list_names),
                    peak_batch_rows,
                    &runs,
                    &ScanOptions::default(),
                )
                .with_context(|| format!("thinning {path}"))?;
            let scalar_schema = scalar_reader.schema();
            let peak_schema = peak_reader.schema();
            let mut col_map = Vec::with_capacity(n_fields);
            for orig_i in 0..n_fields {
                if let Some(li) = list_cols.iter().position(|&c| c == orig_i) {
                    col_map.push(ThinColSrc::List(li));
                } else {
                    let pos = scalar_schema
                        .index_of(schema.field(orig_i).name())
                        .map_err(|_| {
                            anyhow!(
                                "thinning {path}: column '{}' missing from scalar stream",
                                schema.field(orig_i).name()
                            )
                        })?;
                    col_map.push(ThinColSrc::Scalar(pos));
                }
            }
            let mut peak_col_pos = Vec::with_capacity(list_cols.len());
            for &orig_i in &list_cols {
                let pos = peak_schema
                    .index_of(schema.field(orig_i).name())
                    .map_err(|_| {
                        anyhow!(
                            "thinning {path}: column '{}' missing from peak stream",
                            schema.field(orig_i).name()
                        )
                    })?;
                peak_col_pos.push(pos);
            }
            let mut cursor = KeptPeakCursor::new(peak_reader);
            let mut rg_pos = 0usize;
            for batch in scalar_reader {
                let sb = batch.with_context(|| format!("thinning {path}"))?;
                let rows = sb.num_rows();
                if rows == 0 {
                    continue;
                }
                let batch_keep = &rg_keep[rg_pos..rg_pos + rows];
                let k_need = batch_keep.iter().filter(|&&k| k).count();
                let mut built_lists = Vec::with_capacity(list_cols.len());
                if k_need == 0 {
                    for &orig_i in &list_cols {
                        built_lists.push(empty_list_col(schema.field(orig_i), rows)?);
                    }
                } else {
                    let slices = cursor.take_rows(k_need, path)?;
                    for (li, &orig_i) in list_cols.iter().enumerate() {
                        let field = schema.field(orig_i);
                        let (col, after) = match field.data_type() {
                            DataType::List(_) => scatter_kept_list::<i32>(
                                &slices,
                                peak_col_pos[li],
                                batch_keep,
                                field,
                            )?,
                            DataType::LargeList(_) => scatter_kept_list::<i64>(
                                &slices,
                                peak_col_pos[li],
                                batch_keep,
                                field,
                            )?,
                            other => {
                                return Err(anyhow!(
                                    "thinning {path}: column '{}' is {other:?}, not a list",
                                    field.name()
                                ))
                            }
                        };
                        if orig_i == mz_i {
                            st.peaks_after += after;
                        }
                        built_lists.push(col);
                    }
                }
                let mut out_cols = Vec::with_capacity(n_fields);
                for &src_col in &col_map {
                    match src_col {
                        ThinColSrc::Scalar(p) => out_cols.push(sb.column(p).clone()),
                        ThinColSrc::List(li) => out_cols.push(built_lists[li].clone()),
                    }
                }
                w.write(&RecordBatch::try_new(schema.clone(), out_cols)?)?;
                rg_pos += rows;
            }
            cursor.finish(path)?;
        } else {
            // Subcase 2C: 100%-kept RG or missing footer null_count stats.
            let batch_rows = mz_stat.map_or(SCAN_BATCH_ROWS, |s| {
                dynamic_batch_rows(s.non_null_est(), rg_len)
            });
            let mut rg_pos = 0usize;
            rg_span
                .for_each_batch(None, batch_rows, |b| {
                    let rows = b.num_rows();
                    let batch_keep = &rg_keep[rg_pos..rg_pos + rows];
                    rg_pos += rows;
                    let mut cols = b.columns().to_vec();
                    for &i in &list_cols {
                        let (col, before, after) = match cols[i].data_type() {
                            DataType::List(_) => thin_list::<i32>(&cols[i], batch_keep)?,
                            DataType::LargeList(_) => thin_list::<i64>(&cols[i], batch_keep)?,
                            other => {
                                return Err(anyhow!(
                                    "thinning {path}: column '{}' is {other:?}, not a list",
                                    b.schema().field(i).name()
                                ))
                            }
                        };
                        if i == mz_i {
                            st.peaks_before += before;
                            st.peaks_after += after;
                        }
                        cols[i] = col;
                    }
                    w.write(&RecordBatch::try_new(b.schema(), cols)?)
                })
                .with_context(|| format!("thinning {path}"))?;
        }
        rg_start = rg_end;
    }
    drop(src);
    // The batch reader (and its handle on `path`) is gone; publish over the full table.
    w.close().with_context(|| format!("thinning {path}"))?;
    Ok(st)
}

/// Load MS2 scans (spectra_ms2.parquet) into memory, RT-sorted.
///
/// Decoded in parallel: the table is cut into row-contiguous parts
/// ([`TableFile::row_parts`]; `convert` writes an offset index, so even its one row group
/// splits at page granularity), each part decodes its own rows, and the parts are
/// concatenated in order before the (stable) retention-time sort. Row order before the
/// sort is therefore file order, as in a serial decode, and the result is the same `Vec`
/// bit for bit at any thread count (`the_parallel_decode_returns_the_written_scans`).
pub fn load_ms2(path: &str) -> Result<Vec<Ms2Scan>> {
    let t0 = std::time::Instant::now();
    let t = TableFile::open(path).with_context(|| format!("loading ms2 {path}"))?;
    refuse_thinned(&t)?;
    let batch_rows = table_batch_rows(&t);
    let parts = t.row_parts(rayon::current_num_threads().min(DECODE_PARTS_MAX))?;
    let single_decode = parts.len() > 1;
    let decoded: Vec<Result<Vec<Ms2Scan>>> = parts
        .par_iter()
        .map(|p| decode_ms2(p, batch_rows, single_decode))
        .collect();
    let mut out = Vec::with_capacity(t.nrows);
    // The first error in part order is the one the serial decode would have hit first.
    for d in decoded {
        out.extend(d?);
    }
    out.sort_by(|a, b| a.rt_seconds.total_cmp(&b.rt_seconds));
    let peak_bytes: usize = out
        .iter()
        .map(|s| std::mem::size_of_val(s.peaks.as_slice()))
        .sum();
    let im_bytes: usize = out
        .iter()
        .filter_map(|s| s.im.as_deref())
        .map(std::mem::size_of_val)
        .sum();
    let mut parts_mem = vec![
        ("peaks", peak_bytes),
        ("scan_spine", std::mem::size_of_val(out.as_slice())),
    ];
    if im_bytes > 0 {
        parts_mem.push(("peak_im", im_bytes));
    }
    crate::memlog::report("ms2 scans", &parts_mem);
    // The decode's own wall time. The stage logs bracket it together with the library load
    // and the index build, so without this line no log could say which of the three a seed
    // or an extract spent its load phase on.
    tracing::info!(
        ms2 = path,
        scans = out.len(),
        peaks = peak_bytes / std::mem::size_of::<Peak>(),
        parts = parts.len(),
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "spectra: decoded MS2"
    );
    Ok(out)
}

/// The Q1 sweep a spectra_ms2 v3 table records (`convert.isolation_half_width` on a
/// scanning-quadrupole acquisition): per MS2 row, in file order, its `scan_index`, the cycle
/// (sweep) it belongs to and its step in that sweep.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Q1SweepCols {
    pub scan_index: Vec<u32>,
    pub cycle: Vec<u32>,
    pub step: Vec<u32>,
}

/// [`Q1SweepCols`] of `path`, or `None` for a v1 or v2 table, which records no sweep. Only
/// the three scalar columns are decoded. [`load_ms2`] ignores both columns, so every
/// spectra_ms2 version loads there.
pub fn load_q1_sweep(path: &str) -> Result<Option<Q1SweepCols>> {
    let t = TableFile::open(path).with_context(|| format!("loading ms2 {path}"))?;
    if !(t.has_column("q1_cycle") && t.has_column("q1_step")) {
        return Ok(None);
    }
    Ok(Some(Q1SweepCols {
        scan_index: t.u32("scan_index")?,
        cycle: t.u32("q1_cycle")?,
        step: t.u32("q1_step")?,
    }))
}

/// The MS2 scans of one part, in file order.
fn decode_ms2(t: &TableFile, batch_rows: usize, single_decode: bool) -> Result<Vec<Ms2Scan>> {
    let scan_index = t.u32("scan_index")?;
    let rt = t.f64("rt_seconds")?;
    let wlo = t.f64("window_lower")?;
    let whi = t.f64("window_upper")?;
    let wtarget = t.f64("window_target")?;
    // The window's 1/K0 bounds (spectra v2, a diaPASEF source), which tell apart slots that
    // share an m/z range (`IsolationWindow::key`). Absent in a v1 artifact: no mobility.
    let window_im = |name: &str| -> Result<Vec<Option<f32>>> {
        if t.has_column(name) {
            t.opt_f32(name)
        } else {
            Ok(vec![None; t.nrows])
        }
    };
    let (wim_lo, wim_hi) = (window_im("window_im_lower")?, window_im("window_im_upper")?);
    // The per-peak 1/K0 list of v2, decoded only when the artifact has it, so a 3D run
    // allocates nothing for it and every scan's `im` is `None`.
    let has_im = t.has_column("im");
    // The "id" column is NOT read. It stays in the artifact, where an external consumer can
    // find the mzML native id of any scan by `scan_index`, but decoding it here built one
    // String per scan (~72 B of header plus payload each, ~17 MB and 233 k allocations on
    // an AIF run) that no stage ever looked at.
    //
    // Build the per-scan peak lists in a single pass over the "mz"/"intensity" lists,
    // without the intermediate Vec<Vec<f32>> that list_f32() would materialize. m/z is
    // copied at the artifact's own f32 width and widened by the consumers at the
    // comparison, which is exact; the widening used to happen here and cost 8 B per peak
    // for nothing. The row counter `i` tracks the same batch-then-row order the scalar
    // getters used, so it stays aligned.
    let mut out = Vec::with_capacity(t.nrows);
    let mut i = 0usize;
    let lists: &[&str] = if has_im {
        &["mz", "intensity", "im"]
    } else {
        &["mz", "intensity"]
    };
    let opts = if single_decode {
        ScanOptions::default().with_decode_threads(1)
    } else {
        ScanOptions::default()
    };
    for batch in t.scan(Some(lists), batch_rows, &opts)? {
        let b = batch?;
        let mza = list_col(&b, "mz")?;
        let ina = list_col(&b, "intensity")?;
        let ima = if has_im {
            Some(list_col(&b, "im")?)
        } else {
            None
        };
        for k in 0..mza.len() {
            // A null list is an empty slice, so a scan with either list null is empty.
            let (mf, iff) = (mza.row_slice(k, "mz")?, ina.row_slice(k, "intensity")?);
            let n = mf.len().min(iff.len());
            let peaks: Vec<Peak> = mf[..n]
                .iter()
                .zip(&iff[..n])
                .map(|(&mz, &intensity)| Peak { mz, intensity })
                .collect();
            let im = match &ima {
                Some(a) => {
                    let v = a.row_slice(k, "im")?;
                    if v.len() < n {
                        return Err(anyhow!(
                            "scan {}: {} 1/K0 values for {n} peaks",
                            scan_index[i],
                            v.len()
                        ));
                    }
                    Some(v[..n].to_vec())
                }
                None => None,
            };
            out.push(Ms2Scan {
                scan_index: scan_index[i],
                rt_seconds: rt[i],
                window: IsolationWindow {
                    target_mz: wtarget[i],
                    lower_mz: wlo[i],
                    upper_mz: whi[i],
                    im_lower: wim_lo[i],
                    im_upper: wim_hi[i],
                },
                peaks,
                im,
            });
            i += 1;
        }
    }
    Ok(out)
}

/// Call `f(row, mz, intensity, out)` on the peaks of every row of the spectra table `t` (file
/// row positions, the table cut and decoded in parallel as [`load_ms2`] cuts it) and return
/// what the calls pushed, in row order. One batch per part is held at a time, never the run.
pub(crate) fn scan_ms2_peaks<T: Send>(
    t: &TableFile,
    f: impl Fn(usize, &[f32], &[f32], &mut Vec<T>) + Sync,
) -> Result<Vec<T>> {
    refuse_thinned(t)?;
    let batch_rows = table_batch_rows(t);
    let parts = t.row_parts(rayon::current_num_threads().min(DECODE_PARTS_MAX))?;
    let opts = if parts.len() > 1 {
        ScanOptions::default().with_decode_threads(1)
    } else {
        ScanOptions::default()
    };
    let mut first = Vec::with_capacity(parts.len());
    let mut acc = 0usize;
    for p in &parts {
        first.push(acc);
        acc += p.nrows;
    }
    let got: Vec<Result<Vec<T>>> = parts
        .par_iter()
        .zip(first)
        .map(|(p, mut row)| {
            let mut out = Vec::new();
            for batch in p.scan(Some(&["mz", "intensity"]), batch_rows, &opts)? {
                let b = batch?;
                let (mza, ina) = (list_col(&b, "mz")?, list_col(&b, "intensity")?);
                for k in 0..mza.len() {
                    let (mz, inten) = (mza.row_slice(k, "mz")?, ina.row_slice(k, "intensity")?);
                    let n = mz.len().min(inten.len());
                    f(row, &mz[..n], &inten[..n], &mut out);
                    row += 1;
                }
            }
            Ok(out)
        })
        .collect();
    let mut all = Vec::new();
    for g in got {
        all.extend(g?);
    }
    Ok(all)
}

/// The full peak lists of the rows `rows` (file row positions, ascending, distinct) of the
/// spectra table `ms2`, in that order.
#[cfg(test)]
pub(crate) fn read_ms2_rows(ms2: &str, rows: &[u32]) -> Result<Vec<Vec<Peak>>> {
    scan_ms2_peaks(&TableFile::open(ms2)?, |row, mz, inten, out| {
        if rows.binary_search(&(row as u32)).is_ok() {
            let peaks = mz.iter().zip(inten);
            out.push(
                peaks
                    .map(|(&mz, &intensity)| Peak { mz, intensity })
                    .collect(),
            );
        }
    })
}

/// Index of the peak of `peaks` (m/z ascending) nearest `target` within `tol_ppm`, or `None`
/// when no peak lies inside the window. A tie keeps the first, lower-m/z peak: only a
/// strictly smaller distance replaces the current best.
///
/// The one nearest-peak rule of the seed: its calibrant ppm deviations and its 1/K0 points
/// (`search_seed`) both take the peak this returns, so a 4D run's 1/K0 comes from the very
/// peak whose deviation calibrates the mass, and a 3D run's calibrants are what they were.
/// The m/z are widened from f32 once, which is exact, so the window bounds, the walk and the
/// distance are computed on the doubles a widened-at-load peak carried.
#[inline]
pub fn nearest_peak(peaks: &[Peak], target: f64, tol_ppm: f64) -> Option<usize> {
    nearest_by(peaks, |pk| pk.mz, target, tol_ppm, |_| true)
}

/// [`nearest_peak`] among the peaks `keep` admits (by peak index): a nearer peak it refuses
/// does not hide a farther one inside the tolerance. With `keep` always true it is
/// [`nearest_peak`].
#[inline]
pub fn nearest_peak_where(
    peaks: &[Peak],
    target: f64,
    tol_ppm: f64,
    keep: impl Fn(usize) -> bool,
) -> Option<usize> {
    nearest_by(peaks, |pk| pk.mz, target, tol_ppm, keep)
}

/// [`nearest_peak`] on a bare m/z list (ascending), as an artifact's list column holds it.
#[inline]
pub fn nearest_mz(mz: &[f32], target: f64, tol_ppm: f64) -> Option<usize> {
    nearest_by(mz, |&m| m, target, tol_ppm, |_| true)
}

/// [`nearest_peak_where`] on a bare m/z slice (ascending), for [`Ms2Run::mz`].
#[inline]
pub fn nearest_mz_where(
    mz: &[f32],
    target: f64,
    tol_ppm: f64,
    keep: impl Fn(usize) -> bool,
) -> Option<usize> {
    nearest_by(mz, |&m| m, target, tol_ppm, keep)
}

#[inline]
fn ceil_f32(x: f64) -> f32 {
    let f = x as f32;
    if (f as f64) < x {
        f.next_up()
    } else {
        f
    }
}

#[inline]
fn floor_f32(x: f64) -> f32 {
    let f = x as f32;
    if (f as f64) > x {
        f.next_down()
    } else {
        f
    }
}

/// Precomputed exact `f32` search bounds `(lo_f32, hi_f32)` for
/// [`mumdia_core::constants::ppm_bounds`].
///
/// Satisfies `(m as f64) < lo <=> m < lo_f32` and `(m as f64) <= hi <=> m <= hi_f32`
/// for every `m: f32` (finite, infinite, signed zero, and NaN).
#[inline]
pub fn ppm_f32_bounds(target: f64, tol_ppm: f64) -> (f32, f32) {
    let (lo, hi) = mumdia_core::constants::ppm_bounds(target, tol_ppm);
    (ceil_f32(lo), floor_f32(hi))
}

/// The rule of [`nearest_peak`] on any slice ascending in the m/z `mz` reads, over the
/// indices `keep` admits.
#[inline]
fn nearest_by<T>(
    xs: &[T],
    mz: impl Fn(&T) -> f32,
    target: f64,
    tol_ppm: f64,
    keep: impl Fn(usize) -> bool,
) -> Option<usize> {
    let (lo_f32, hi_f32) = ppm_f32_bounds(target, tol_ppm);
    if lo_f32 > hi_f32 || hi_f32.is_nan() {
        return None;
    }
    let mut j = xs.partition_point(|x| mz(x) < lo_f32);
    let (mut best_d, mut best) = (f64::MAX, None);
    while j < xs.len() {
        let m = mz(&xs[j]);
        if m <= hi_f32 {
            let d = (m as f64 - target).abs();
            if d < best_d && keep(j) {
                best_d = d;
                best = Some(j);
            }
            j += 1;
        } else {
            break;
        }
    }
    best
}

/// Batch nearest-peak lookup on a bare ascending `mz` slice for queries precomputed with
/// [`ppm_f32_bounds`] as `(lo_f32, hi_f32, target)`.
///
/// When `queries` is ordered by non-decreasing `lo_f32`, advances a monotonically narrowing
/// cursor `cur..mz.len()` to the lower bound of each query (never past `lo_f32`, so
/// overlapping tolerance windows stay 100% bit-identical to [`nearest_mz`]). Unsorted or
/// `NaN` `lo_f32` entries fall back cleanly to searching from `0`.
#[inline]
pub fn nearest_peaks_sorted(mz: &[f32], queries: &[(f32, f32, f64)], out: &mut [Option<usize>]) {
    assert_eq!(out.len(), queries.len());
    let mut cur = 0usize;
    let mut prev_lo = f32::NEG_INFINITY;
    for (&(lo_f32, hi_f32, target), slot) in queries.iter().zip(out.iter_mut()) {
        if lo_f32 > hi_f32 || hi_f32.is_nan() {
            *slot = None;
            continue;
        }
        if lo_f32.is_nan() {
            cur = 0;
            prev_lo = f32::NEG_INFINITY;
        } else {
            if lo_f32 < prev_lo {
                cur = 0;
            }
            prev_lo = lo_f32;
        }
        let start = cur + mz[cur..].partition_point(|&m| m < lo_f32);
        cur = start;
        let mut j = start;
        let (mut best_d, mut best) = (f64::MAX, None);
        while j < mz.len() && mz[j] <= hi_f32 {
            let d = (mz[j] as f64 - target).abs();
            if d < best_d {
                best_d = d;
                best = Some(j);
            }
            j += 1;
        }
        *slot = best;
    }
}

/// Core of [`ms1_peak_near`] on raw slices (`mz` ascending, `intensity` and `im` parallel).
#[inline]
pub fn ms1_peak_near_slices(
    mz: &[f32],
    intensity: &[f32],
    im: Option<ScanIm<'_>>,
    target: f64,
    tol_ppm: f64,
    near: Option<f64>,
) -> Option<usize> {
    let im = im?;
    let (lo_f32, hi_f32) = ppm_f32_bounds(target, tol_ppm);
    if lo_f32 > hi_f32 || hi_f32.is_nan() {
        return None;
    }
    let mut i = mz.partition_point(|&m| m < lo_f32);
    let mut best: Option<(f64, usize)> = None; // (cost, peak index)
    while i < mz.len() && mz[i] <= hi_f32 {
        let cost = match near {
            Some(n) => (im.get(i) as f64 - n).abs(),
            None => -(intensity[i] as f64),
        };
        if best.is_none_or(|(bc, _)| cost < bc) {
            best = Some((cost, i));
        }
        i += 1;
    }
    best.map(|b| b.1)
}

/// [`ms1_peak_near`] on scan `si` of an [`Ms1Run`].
#[inline]
pub fn ms1_run_peak_near(
    run: &Ms1Run,
    si: usize,
    target: f64,
    tol_ppm: f64,
    near: Option<f64>,
) -> Option<usize> {
    ms1_peak_near_slices(
        run.mz(si),
        run.intensity(si),
        run.im(si),
        target,
        tol_ppm,
        near,
    )
}

/// Index of the peak of the MS1 scan `scan` within `tol_ppm` of `target` whose 1/K0 lies
/// nearest `near`, or the most intense such peak when `near` is `None`. `None` on a scan
/// without per-peak 1/K0 or without an in-tolerance peak. A tie keeps the lower index: only
/// a strictly smaller distance, or a strictly larger intensity, replaces the best.
///
/// The one rule for picking a precursor's MS1 peak on 4D data, where the most intense peak
/// within a few ppm is often another ion in another mobility band: extract's
/// `ms1_apex_im` (nearest the apex 1/K0) and the MS1 mass calibration (`ms1cal`, nearest
/// the seed's `observed_im`). The m/z are widened from f32 once, which is exact.
#[inline]
pub fn ms1_peak_near(
    scan: &Ms1Scan,
    target: f64,
    tol_ppm: f64,
    near: Option<f64>,
) -> Option<usize> {
    ms1_peak_near_slices(
        &scan.mz,
        &scan.intensity,
        scan.im.as_deref().map(ScanIm::F32),
        target,
        tol_ppm,
        near,
    )
}

/// Load MS1 scans (spectra_ms1.parquet), RT-sorted. Decoded in parallel parts exactly as
/// [`load_ms2`] is.
pub fn load_ms1(path: &str) -> Result<Vec<Ms1Scan>> {
    let t0 = std::time::Instant::now();
    let t = TableFile::open(path).with_context(|| format!("loading ms1 {path}"))?;
    let batch_rows = table_batch_rows(&t);
    let parts = t.row_parts(rayon::current_num_threads().min(DECODE_PARTS_MAX))?;
    let single_decode = parts.len() > 1;
    let decoded: Vec<Result<Vec<Ms1Scan>>> = parts
        .par_iter()
        .map(|p| decode_ms1(p, batch_rows, single_decode))
        .collect();
    let mut out = Vec::with_capacity(t.nrows);
    for d in decoded {
        out.extend(d?);
    }
    out.sort_by(|a, b| a.rt_seconds.total_cmp(&b.rt_seconds));
    let mz_bytes: usize = out
        .iter()
        .map(|s| std::mem::size_of_val(s.mz.as_slice()))
        .sum();
    let int_bytes: usize = out
        .iter()
        .map(|s| std::mem::size_of_val(s.intensity.as_slice()))
        .sum();
    let im_bytes: usize = out
        .iter()
        .filter_map(|s| s.im.as_deref())
        .map(std::mem::size_of_val)
        .sum();
    let mut parts_mem = vec![
        ("mz", mz_bytes),
        ("intensity", int_bytes),
        ("scan_spine", std::mem::size_of_val(out.as_slice())),
    ];
    if im_bytes > 0 {
        parts_mem.push(("peak_im", im_bytes));
    }
    crate::memlog::report("ms1 scans", &parts_mem);
    tracing::info!(
        ms1 = path,
        scans = out.len(),
        peaks = mz_bytes / std::mem::size_of::<f32>(),
        parts = parts.len(),
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "spectra: decoded MS1"
    );
    Ok(out)
}

/// The MS1 scans of one part, in file order.
fn decode_ms1(t: &TableFile, batch_rows: usize, single_decode: bool) -> Result<Vec<Ms1Scan>> {
    let scan_index = t.u32("scan_index")?;
    let rt = t.f64("rt_seconds")?;
    // mz and intensity are copied straight out of each row's slice of the batch's values
    // (no widening, no intermediate Vec<Vec<f32>>).
    // The per-peak 1/K0 list of v2, decoded only when the artifact has it, so a 3D run
    // allocates nothing for it and every scan's `im` is `None`.
    let has_im = t.has_column("im");
    let lists: &[&str] = if has_im {
        &["mz", "intensity", "im"]
    } else {
        &["mz", "intensity"]
    };
    let mut out = Vec::with_capacity(t.nrows);
    let mut i = 0usize;
    let opts = if single_decode {
        ScanOptions::default().with_decode_threads(1)
    } else {
        ScanOptions::default()
    };
    for batch in t.scan(Some(lists), batch_rows, &opts)? {
        let b = batch?;
        let mza = list_col(&b, "mz")?;
        let ina = list_col(&b, "intensity")?;
        let ima = if has_im {
            Some(list_col(&b, "im")?)
        } else {
            None
        };
        for k in 0..mza.len() {
            // Truncate to the shorter list, as `load_ms2` does. The two list columns are
            // decoded independently and either can be null, so a spectra artifact whose
            // m/z and intensity lists disagree in length would otherwise be carried into
            // `sum_near` and the MS1 isotope features, where the loop bound comes from one
            // array and the body indexes the other. A null list is an empty slice.
            //
            // The length is taken from the decoded slices before either is copied: each
            // list was previously copied whole and then copied again truncated, which on a
            // run with MS1 scans of tens of thousands of peaks is two allocations per scan
            // per column that are freed immediately.
            let (mf, iff) = (mza.row_slice(k, "mz")?, ina.row_slice(k, "intensity")?);
            let n = mf.len().min(iff.len());
            let im = match &ima {
                Some(a) => {
                    let v = a.row_slice(k, "im")?;
                    if v.len() < n {
                        return Err(anyhow!(
                            "MS1 scan {}: {} 1/K0 values for {n} peaks",
                            scan_index[i],
                            v.len()
                        ));
                    }
                    Some(v[..n].to_vec())
                }
                None => None,
            };
            out.push(Ms1Scan {
                scan_index: scan_index[i],
                rt_seconds: rt[i],
                mz: mf[..n].to_vec(),
                intensity: iff[..n].to_vec(),
                im,
            });
            i += 1;
        }
    }
    Ok(out)
}

/// Decode and part-locally intern isolation windows from `t`, reading the optional 1/K0
/// bound columns only when present (zero `vec![None; t.nrows]` allocation on 3D).
fn decode_windows(t: &TableFile) -> Result<(Vec<IsolationWindow>, Vec<u32>)> {
    let wlo = t.f64("window_lower")?;
    let whi = t.f64("window_upper")?;
    let wtarget = t.f64("window_target")?;
    let wim_lo = if t.has_column("window_im_lower") {
        Some(t.opt_f32("window_im_lower")?)
    } else {
        None
    };
    let wim_hi = if t.has_column("window_im_upper") {
        Some(t.opt_f32("window_im_upper")?)
    } else {
        None
    };
    let mut windows: Vec<IsolationWindow> = Vec::new();
    let mut intern: HashMap<WindowBits, u32> = HashMap::new();
    let mut window_id = Vec::with_capacity(t.nrows);
    for i in 0..t.nrows {
        let w = IsolationWindow {
            target_mz: wtarget[i],
            lower_mz: wlo[i],
            upper_mz: whi[i],
            im_lower: wim_lo.as_ref().and_then(|v| v[i]),
            im_upper: wim_hi.as_ref().and_then(|v| v[i]),
        };
        let key = WindowBits::of(&w);
        let id = match intern.entry(key) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let id = u32::try_from(windows.len())
                    .map_err(|_| anyhow!("more than {} distinct isolation windows", u32::MAX))?;
                windows.push(w);
                *e.insert(id)
            }
        };
        window_id.push(id);
    }
    windows.shrink_to_fit();
    Ok((windows, window_id))
}

fn build_chunk_locs(chunk_scans: &[usize], raw_lens: &[u32]) -> Vec<(u32, usize)> {
    debug_assert!(u32::try_from(chunk_scans.len()).is_ok());
    let mut loc = Vec::with_capacity(raw_lens.len());
    let mut scan_pos = 0usize;
    for (ci, &count) in chunk_scans.iter().enumerate() {
        let mut off = 0usize;
        for _ in 0..count {
            loc.push((ci as u32, off));
            off += raw_lens[scan_pos] as usize;
            scan_pos += 1;
        }
    }
    debug_assert_eq!(scan_pos, raw_lens.len());
    loc
}

fn maybe_shrink_small_f32(v: &mut Vec<f32>) {
    if v.capacity() != v.len()
        && v.capacity() * std::mem::size_of::<f32>() <= SMALL_SHRINK_MAX_BYTES
    {
        v.shrink_to_fit();
    }
}

fn dynamic_batch_rows(est_peaks: u64, nrows: usize) -> usize {
    let avg = (est_peaks / nrows.max(1) as u64).max(1);
    (TARGET_ARROW_BATCH_PEAKS / avg as usize).clamp(16, SCAN_BATCH_ROWS)
}

pub(crate) fn table_batch_rows(t: &TableFile) -> usize {
    let (Ok(mz_stats), Ok(int_stats)) = (
        t.row_group_list_stats("mz"),
        t.row_group_list_stats("intensity"),
    ) else {
        return SCAN_BATCH_ROWS;
    };
    let est_peaks: u64 = rg_est_peaks_from_stats(&mz_stats, &int_stats)
        .into_iter()
        .sum();
    dynamic_batch_rows(est_peaks, t.nrows)
}

fn im_codec_from_stats(stats: &[ListRowGroupStats]) -> ImCodec {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for s in stats {
        if let Some(v) = s.min_f32 {
            if v.is_finite() && v < lo {
                lo = v;
            }
        }
        if let Some(v) = s.max_f32 {
            if v.is_finite() && v > hi {
                hi = v;
            }
        }
    }
    if lo <= hi {
        ImCodec::from_range(lo, hi).unwrap_or(ImCodec::FALLBACK_RANGE)
    } else {
        ImCodec::FALLBACK_RANGE
    }
}

fn rg_est_peaks_from_stats(
    mz_stats: &[ListRowGroupStats],
    int_stats: &[ListRowGroupStats],
) -> Vec<u64> {
    mz_stats
        .iter()
        .zip(int_stats)
        .map(|(m, i)| m.non_null_est().min(i.non_null_est()))
        .collect()
}

fn validate_peak_columns(t: &TableFile, has_im: bool) -> Result<()> {
    let required: &[&str] = if has_im {
        &["mz", "intensity", "im"]
    } else {
        &["mz", "intensity"]
    };
    for &name in required {
        let idx = t
            .schema
            .index_of(name)
            .map_err(|_| anyhow!("column '{name}' not found in {}", t.path()))?;
        let dt = t.schema.field(idx).data_type();
        if !matches!(dt, DataType::List(_) | DataType::LargeList(_)) {
            return Err(anyhow!(
                "column '{name}' is not a float list (arrow type {dt:?}); expected List or \
                 LargeList of f32"
            ));
        }
    }
    Ok(())
}

struct PlannedSpan {
    table: TableFile,
    start: usize,
    est_peaks: u64,
}

fn plan_decode_waves(
    t: &TableFile,
    rg_rows: &[usize],
    rg_est_peaks: &[u64],
    bytes_per_peak: usize,
    wave_budget: usize,
    max_parts: usize,
) -> Result<Vec<Vec<PlannedSpan>>> {
    if t.nrows == 0 {
        return Ok(Vec::new());
    }
    let max_parts = max_parts.max(1);
    let bpp = bytes_per_peak.max(1) as u64;
    let budget = wave_budget.max(1) as u64;
    if rg_rows.len() <= 1 {
        let parts = t.row_parts(max_parts)?;
        let total_peaks = rg_est_peaks.first().copied().unwrap_or(0);
        let mut waves: Vec<Vec<PlannedSpan>> = Vec::new();
        let mut cur: Vec<PlannedSpan> = Vec::new();
        let mut cur_bytes = 0u64;
        let mut start = 0usize;
        for p in parts {
            let len = p.nrows;
            let est_peaks = (total_peaks as u128 * len as u128 / t.nrows.max(1) as u128) as u64;
            let est_bytes = est_peaks.saturating_mul(bpp);
            if !cur.is_empty()
                && (cur.len() >= max_parts || cur_bytes.saturating_add(est_bytes) > budget)
            {
                waves.push(cur);
                cur = Vec::new();
                cur_bytes = 0;
            }
            cur.push(PlannedSpan {
                table: p,
                start,
                est_peaks,
            });
            cur_bytes = cur_bytes.saturating_add(est_bytes);
            start += len;
        }
        if !cur.is_empty() {
            waves.push(cur);
        }
        return Ok(waves);
    }
    let mut waves: Vec<Vec<PlannedSpan>> = Vec::new();
    let mut cur: Vec<PlannedSpan> = Vec::new();
    let mut cur_bytes = 0u64;
    let mut file_off = 0usize;
    for (g, &rows) in rg_rows.iter().enumerate() {
        let start = file_off;
        file_off += rows;
        if rows == 0 {
            continue;
        }
        let est_peaks = rg_est_peaks.get(g).copied().unwrap_or(0);
        let est_bytes = est_peaks.saturating_mul(bpp);
        if !cur.is_empty()
            && (cur.len() >= max_parts || cur_bytes.saturating_add(est_bytes) > budget)
        {
            waves.push(cur);
            cur = Vec::new();
            cur_bytes = 0;
        }
        cur.push(PlannedSpan {
            table: t.span(start, rows)?,
            start,
            est_peaks,
        });
        cur_bytes = cur_bytes.saturating_add(est_bytes);
    }
    if !cur.is_empty() {
        waves.push(cur);
    }
    Ok(waves)
}

enum WaveImBuf {
    None,
    Q16(Vec<u16>),
    F32(Vec<f32>),
}

impl WaveImBuf {
    fn new(has_im: bool, est_cap: usize) -> Self {
        if has_im {
            Self::Q16(Vec::with_capacity(est_cap))
        } else {
            Self::None
        }
    }

    fn reserve(&mut self, add: usize) {
        match self {
            Self::None => {}
            Self::Q16(v) => v.reserve(add),
            Self::F32(v) => v.reserve(add),
        }
    }

    fn extend_f32(&mut self, src: &[f32], codec: ImCodec) {
        if src.is_empty() {
            return;
        }
        match self {
            Self::None => {}
            Self::F32(v) => v.extend_from_slice(src),
            Self::Q16(vals) => {
                let base_len = vals.len();
                vals.reserve(src.len());
                for &x in src {
                    if let Some(q) = codec.try_encode(x) {
                        vals.push(q);
                    } else {
                        vals.truncate(base_len);
                        let mut f = Vec::with_capacity(base_len + src.len());
                        f.extend(vals.iter().map(|&q| codec.decode(q)));
                        f.extend_from_slice(src);
                        *self = Self::F32(f);
                        return;
                    }
                }
            }
        }
    }
}

struct WavePeakSpan {
    raw_peak_lens: Vec<u32>,
    mz: Vec<f32>,
    intensity: Vec<f32>,
    im: WaveImBuf,
}

fn short_im_err(is_ms1: bool, scan_idx: u32, got: usize, n: usize) -> anyhow::Error {
    if is_ms1 {
        anyhow!("MS1 scan {scan_idx}: {got} 1/K0 values for {n} peaks")
    } else {
        anyhow!("scan {scan_idx}: {got} 1/K0 values for {n} peaks")
    }
}

fn decode_wave_peaks(
    span: &PlannedSpan,
    scan_index: &[u32],
    has_im: bool,
    im_codec: ImCodec,
    batch_rows: usize,
    is_ms1: bool,
) -> Result<WavePeakSpan> {
    let lists: &[&str] = if has_im {
        &["mz", "intensity", "im"]
    } else {
        &["mz", "intensity"]
    };
    let opts = ScanOptions::default().with_decode_threads(1);
    let est_cap = usize::try_from(span.est_peaks).unwrap_or(0);
    let mut raw_peak_lens = Vec::with_capacity(span.table.nrows);
    let mut mz = Vec::with_capacity(est_cap);
    let mut intensity = Vec::with_capacity(est_cap);
    let mut im = WaveImBuf::new(has_im, est_cap);
    let mut i = span.start;
    for batch in span.table.scan(Some(lists), batch_rows, &opts)? {
        let b = batch?;
        let mza = list_col(&b, "mz")?;
        let ina = list_col(&b, "intensity")?;
        let ima = if has_im {
            Some(list_col(&b, "im")?)
        } else {
            None
        };
        let rows = mza.len();
        let mut batch_peaks = 0usize;
        for k in 0..rows {
            let mf = mza.row_slice(k, "mz")?;
            let iff = ina.row_slice(k, "intensity")?;
            let n = mf.len().min(iff.len());
            if let Some(a) = &ima {
                let v = a.row_slice(k, "im")?;
                if v.len() < n {
                    return Err(short_im_err(is_ms1, scan_index[i + k], v.len(), n));
                }
            }
            batch_peaks += n;
        }
        mz.reserve(batch_peaks);
        intensity.reserve(batch_peaks);
        if has_im {
            im.reserve(batch_peaks);
        }
        for k in 0..rows {
            let mf = mza.row_slice(k, "mz")?;
            let iff = ina.row_slice(k, "intensity")?;
            let n = mf.len().min(iff.len());
            mz.extend_from_slice(&mf[..n]);
            intensity.extend_from_slice(&iff[..n]);
            if let Some(a) = &ima {
                let v = a.row_slice(k, "im")?;
                im.extend_f32(&v[..n], im_codec);
            }
            raw_peak_lens.push(u32::try_from(n).context("scan peak count exceeds u32::MAX")?);
        }
        i += rows;
    }
    Ok(WavePeakSpan {
        raw_peak_lens,
        mz,
        intensity,
        im,
    })
}

fn count_wave_peaks(
    span: &PlannedSpan,
    scan_index: &[u32],
    has_im: bool,
    im_codec: ImCodec,
    batch_rows: usize,
    is_ms1: bool,
) -> Result<(Vec<u32>, bool)> {
    let lists: &[&str] = if has_im {
        &["mz", "intensity", "im"]
    } else {
        &["mz", "intensity"]
    };
    let opts = ScanOptions::default().with_decode_threads(1);
    let mut raw_peak_lens = Vec::with_capacity(span.table.nrows);
    let mut need_f32_im = false;
    let mut i = span.start;
    for batch in span.table.scan(Some(lists), batch_rows, &opts)? {
        let b = batch?;
        let mza = list_col(&b, "mz")?;
        let ina = list_col(&b, "intensity")?;
        let ima = if has_im {
            Some(list_col(&b, "im")?)
        } else {
            None
        };
        let rows = mza.len();
        for k in 0..rows {
            let mf = mza.row_slice(k, "mz")?;
            let iff = ina.row_slice(k, "intensity")?;
            let n = mf.len().min(iff.len());
            if let Some(a) = &ima {
                let v = a.row_slice(k, "im")?;
                if v.len() < n {
                    return Err(short_im_err(is_ms1, scan_index[i + k], v.len(), n));
                }
                if !need_f32_im && v[..n].iter().any(|&x| im_codec.try_encode(x).is_none()) {
                    need_f32_im = true;
                }
            }
            raw_peak_lens.push(u32::try_from(n).context("scan peak count exceeds u32::MAX")?);
        }
        i += rows;
    }
    Ok((raw_peak_lens, need_f32_im))
}

#[allow(clippy::too_many_arguments)]
fn scatter_wave_atomic(
    span: &PlannedSpan,
    dst_off: &[u64],
    has_im: bool,
    im_codec: ImCodec,
    batch_rows: usize,
    mz_atom: &[AtomicU32],
    int_atom: &[AtomicU32],
    im_q16_atom: Option<&[AtomicU16]>,
    im_f32_atom: Option<&[AtomicU32]>,
) -> Result<()> {
    let lists: &[&str] = if has_im {
        &["mz", "intensity", "im"]
    } else {
        &["mz", "intensity"]
    };
    let opts = ScanOptions::default().with_decode_threads(1);
    let mut i = span.start;
    for batch in span.table.scan(Some(lists), batch_rows, &opts)? {
        let b = batch?;
        let mza = list_col(&b, "mz")?;
        let ina = list_col(&b, "intensity")?;
        let ima = if has_im {
            Some(list_col(&b, "im")?)
        } else {
            None
        };
        let rows = mza.len();
        for k in 0..rows {
            let mf = mza.row_slice(k, "mz")?;
            let iff = ina.row_slice(k, "intensity")?;
            let n = mf.len().min(iff.len());
            if n > 0 {
                let base = dst_off[i + k] as usize;
                for p in 0..n {
                    mz_atom[base + p].store(mf[p].to_bits(), Ordering::Relaxed);
                    int_atom[base + p].store(iff[p].to_bits(), Ordering::Relaxed);
                }
                if let Some(a) = &ima {
                    let v = a.row_slice(k, "im")?;
                    if let Some(q_dst) = im_q16_atom {
                        for p in 0..n {
                            let q = im_codec
                                .try_encode(v[p])
                                .expect("Pass 1 verified Q16 range");
                            q_dst[base + p].store(q, Ordering::Relaxed);
                        }
                    } else if let Some(f_dst) = im_f32_atom {
                        for p in 0..n {
                            f_dst[base + p].store(v[p].to_bits(), Ordering::Relaxed);
                        }
                    }
                }
            }
        }
        i += rows;
    }
    Ok(())
}

fn scatter_wave_im(
    chunks: Vec<WaveImBuf>,
    perm: &[u32],
    loc: &[(u32, usize)],
    raw_lens: &[u32],
    total_peaks: usize,
    codec: ImCodec,
) -> PeakIm {
    if total_peaks == 0 {
        return PeakIm::empty_q16(codec);
    }
    let any_f32 = chunks.iter().any(|c| matches!(c, WaveImBuf::F32(_)));
    if !any_f32 {
        let mut vals = Vec::with_capacity(total_peaks);
        for &p in perm {
            let pi = p as usize;
            let (ci, off) = loc[pi];
            let len = raw_lens[pi] as usize;
            if len > 0 {
                if let WaveImBuf::Q16(q) = &chunks[ci as usize] {
                    vals.extend_from_slice(&q[off..off + len]);
                }
            }
        }
        PeakIm::Q16 { vals, codec }
    } else {
        let mut out = Vec::with_capacity(total_peaks);
        for &p in perm {
            let pi = p as usize;
            let (ci, off) = loc[pi];
            let len = raw_lens[pi] as usize;
            if len > 0 {
                match &chunks[ci as usize] {
                    WaveImBuf::F32(f) => out.extend_from_slice(&f[off..off + len]),
                    WaveImBuf::Q16(q) => {
                        out.extend(q[off..off + len].iter().map(|&x| codec.decode(x)));
                    }
                    WaveImBuf::None => {}
                }
            }
        }
        PeakIm::F32(out)
    }
}

fn zero_atomic_u32(len: usize) -> Vec<AtomicU32> {
    let mut v = Vec::with_capacity(len);
    v.resize_with(len, || AtomicU32::new(0));
    v
}

fn zero_atomic_u16(len: usize) -> Vec<AtomicU16> {
    let mut v = Vec::with_capacity(len);
    v.resize_with(len, || AtomicU16::new(0));
    v
}

fn decode_raw_im_f32_waves(
    waves: &[Vec<PlannedSpan>],
    raw_peak_lens: &[u32],
    perm: Option<&[u32]>,
    total_peaks: usize,
) -> Result<Vec<f32>> {
    let opts = ScanOptions::default().with_decode_threads(1);
    let read_span = |span: &PlannedSpan| -> Result<(usize, Vec<f32>)> {
        let mut out = Vec::with_capacity(usize::try_from(span.est_peaks).unwrap_or(0));
        let mut i = span.start;
        let span_batch_rows = dynamic_batch_rows(span.est_peaks, span.table.nrows);
        for batch in span.table.scan(Some(&["im"]), span_batch_rows, &opts)? {
            let b = batch?;
            let ima = list_col(&b, "im")?;
            let rows = ima.len();
            for k in 0..rows {
                let n = raw_peak_lens[i + k] as usize;
                let v = ima.row_slice(k, "im")?;
                out.extend_from_slice(&v[..n]);
            }
            i += rows;
        }
        Ok((i - span.start, out))
    };
    let Some(perm) = perm else {
        let mut out = Vec::with_capacity(total_peaks);
        for wave in waves {
            let decoded: Vec<Result<(usize, Vec<f32>)>> = wave.par_iter().map(read_span).collect();
            for d in decoded {
                out.extend_from_slice(&d?.1);
            }
        }
        maybe_shrink_small_f32(&mut out);
        return Ok(out);
    };
    let n_parts: usize = waves.iter().map(Vec::len).sum();
    let mut span_scans = Vec::with_capacity(n_parts);
    let mut chunks = Vec::with_capacity(n_parts);
    for wave in waves {
        let decoded: Vec<Result<(usize, Vec<f32>)>> = wave.par_iter().map(read_span).collect();
        for d in decoded {
            let (scans, vals) = d?;
            span_scans.push(scans);
            chunks.push(vals);
        }
    }
    let loc = build_chunk_locs(&span_scans, raw_peak_lens);
    Ok(scatter_chunks(
        chunks,
        perm,
        &loc,
        raw_peak_lens,
        total_peaks,
    ))
}

fn decode_raw_im_f32_select_spans(
    spans: &[SelectSpan],
    wave_ranges: &[std::ops::Range<usize>],
    sel_file_rows: &[usize],
    raw_peak_lens: &[u32],
    perm: Option<&[u32]>,
    total_peaks: usize,
) -> Result<Vec<f32>> {
    let read_span = |span: &SelectSpan| -> Result<(usize, Vec<f32>)> {
        let sel_slice = &sel_file_rows[span.sel_a..span.sel_b];
        let reader = select_span_reader(span, sel_slice, &["im"])?;
        let est_sel = ((span.est_raw_peaks as u128 * sel_slice.len() as u128)
            / span.table.nrows.max(1) as u128) as usize;
        let mut out = Vec::with_capacity(est_sel);
        let mut decoded_pos = 0usize;
        for batch in reader {
            let b = batch?;
            let ima = list_col(&b, "im")?;
            let rows = ima.len();
            for k in 0..rows {
                let n = raw_peak_lens[span.sel_a + decoded_pos + k] as usize;
                let v = ima.row_slice(k, "im")?;
                out.extend_from_slice(&v[..n]);
            }
            decoded_pos += rows;
        }
        Ok((decoded_pos, out))
    };
    let Some(perm) = perm else {
        let mut out = Vec::with_capacity(total_peaks);
        for wr in wave_ranges {
            let decoded: Vec<Result<(usize, Vec<f32>)>> =
                spans[wr.clone()].par_iter().map(read_span).collect();
            for d in decoded {
                out.extend_from_slice(&d?.1);
            }
        }
        maybe_shrink_small_f32(&mut out);
        return Ok(out);
    };
    let mut span_scans = Vec::with_capacity(spans.len());
    let mut chunks = Vec::with_capacity(spans.len());
    for wr in wave_ranges {
        let decoded: Vec<Result<(usize, Vec<f32>)>> =
            spans[wr.clone()].par_iter().map(read_span).collect();
        for d in decoded {
            let (scans, vals) = d?;
            span_scans.push(scans);
            chunks.push(vals);
        }
    }
    let loc = build_chunk_locs(&span_scans, raw_peak_lens);
    Ok(scatter_chunks(
        chunks,
        perm,
        &loc,
        raw_peak_lens,
        total_peaks,
    ))
}

#[allow(clippy::type_complexity)]
fn decode_run_peaks(
    t: &TableFile,
    scan_index: &[u32],
    has_im: bool,
    perm: Option<&[u32]>,
    is_ms1: bool,
    wave_budget: usize,
    one_pass_max_bytes: usize,
) -> Result<(PeakOffsets, Vec<f32>, Vec<f32>, Option<PeakIm>, usize)> {
    let mz_stats = t.row_group_list_stats("mz")?;
    let int_stats = t.row_group_list_stats("intensity")?;
    let rg_est_peaks = rg_est_peaks_from_stats(&mz_stats, &int_stats);
    let est_total_peaks: u64 = rg_est_peaks.iter().copied().sum();
    let im_codec = if has_im {
        let im_stats = t.row_group_list_stats("im")?;
        im_codec_from_stats(&im_stats)
    } else {
        ImCodec::FALLBACK_RANGE
    };
    let bytes_per_peak = if has_im { 10usize } else { 8usize };
    let max_parts = rayon::current_num_threads().clamp(1, DECODE_PARTS_MAX);
    let rg_rows = t.row_group_rows();
    let waves = plan_decode_waves(
        t,
        &rg_rows,
        &rg_est_peaks,
        bytes_per_peak,
        wave_budget,
        max_parts,
    )?;
    let n_parts: usize = waves.iter().map(Vec::len).sum();

    let Some(perm) = perm else {
        let est_cap = usize::try_from(est_total_peaks).unwrap_or(0);
        let mut raw_peak_lens = Vec::with_capacity(t.nrows);
        let mut peak_mz = Vec::with_capacity(est_cap);
        let mut peak_intensity = Vec::with_capacity(est_cap);
        let mut peak_im = has_im.then(|| PeakIm::with_capacity_q16(est_cap, im_codec));
        for wave in &waves {
            let decoded: Vec<Result<WavePeakSpan>> = wave
                .par_iter()
                .map(|span| {
                    decode_wave_peaks(
                        span,
                        scan_index,
                        has_im,
                        im_codec,
                        dynamic_batch_rows(span.est_peaks, span.table.nrows),
                        is_ms1,
                    )
                })
                .collect();
            for d in decoded {
                let sp = d?;
                raw_peak_lens.extend_from_slice(&sp.raw_peak_lens);
                peak_mz.extend_from_slice(&sp.mz);
                peak_intensity.extend_from_slice(&sp.intensity);
                if let Some(im) = peak_im.as_mut() {
                    im.extend_wave(sp.im, im_codec);
                }
            }
        }
        let total_peaks = peak_mz.len();
        if matches!(peak_im, Some(PeakIm::F32(_))) {
            drop(peak_im);
            peak_im = Some(PeakIm::F32(decode_raw_im_f32_waves(
                &waves,
                &raw_peak_lens,
                None,
                total_peaks,
            )?));
        }
        let peak_offsets = PeakOffsets::from_lens(&raw_peak_lens, total_peaks);
        maybe_shrink_small_f32(&mut peak_mz);
        maybe_shrink_small_f32(&mut peak_intensity);
        if let Some(im) = peak_im.as_mut() {
            im.maybe_shrink_small();
        }
        return Ok((peak_offsets, peak_mz, peak_intensity, peak_im, n_parts));
    };

    let est_bytes = est_total_peaks.saturating_mul(bytes_per_peak as u64);
    if est_bytes <= one_pass_max_bytes as u64 {
        let mut raw_peak_lens = Vec::with_capacity(t.nrows);
        let mut span_scans = Vec::with_capacity(n_parts);
        let mut chunks_mz = Vec::with_capacity(n_parts);
        let mut chunks_int = Vec::with_capacity(n_parts);
        let mut chunks_im = Vec::with_capacity(if has_im { n_parts } else { 0 });
        for wave in &waves {
            let decoded: Vec<Result<WavePeakSpan>> = wave
                .par_iter()
                .map(|span| {
                    decode_wave_peaks(
                        span,
                        scan_index,
                        has_im,
                        im_codec,
                        dynamic_batch_rows(span.est_peaks, span.table.nrows),
                        is_ms1,
                    )
                })
                .collect();
            for d in decoded {
                let sp = d?;
                span_scans.push(sp.raw_peak_lens.len());
                raw_peak_lens.extend_from_slice(&sp.raw_peak_lens);
                chunks_mz.push(sp.mz);
                chunks_int.push(sp.intensity);
                if has_im {
                    chunks_im.push(sp.im);
                }
            }
        }
        let total_peaks: usize = raw_peak_lens.iter().map(|&n| n as usize).sum();
        let peak_offsets = PeakOffsets::from_perm_lens(perm, &raw_peak_lens, total_peaks);
        let loc = build_chunk_locs(&span_scans, &raw_peak_lens);
        drop(span_scans);
        let peak_mz = scatter_chunks(chunks_mz, perm, &loc, &raw_peak_lens, total_peaks);
        let peak_intensity = scatter_chunks(chunks_int, perm, &loc, &raw_peak_lens, total_peaks);
        let peak_im = if has_im {
            if chunks_im.iter().any(|c| matches!(c, WaveImBuf::F32(_))) {
                drop(chunks_im);
                Some(PeakIm::F32(decode_raw_im_f32_waves(
                    &waves,
                    &raw_peak_lens,
                    Some(perm),
                    total_peaks,
                )?))
            } else {
                Some(scatter_wave_im(
                    chunks_im,
                    perm,
                    &loc,
                    &raw_peak_lens,
                    total_peaks,
                    im_codec,
                ))
            }
        } else {
            None
        };
        return Ok((peak_offsets, peak_mz, peak_intensity, peak_im, n_parts));
    }

    // 2-pass direct atomic scatter for large unsorted tables: never duplicates peak columns.
    let mut raw_peak_lens = Vec::with_capacity(t.nrows);
    let mut need_f32_im = false;
    for wave in &waves {
        let counted: Vec<Result<(Vec<u32>, bool)>> = wave
            .par_iter()
            .map(|span| {
                count_wave_peaks(
                    span,
                    scan_index,
                    has_im,
                    im_codec,
                    dynamic_batch_rows(span.est_peaks, span.table.nrows),
                    is_ms1,
                )
            })
            .collect();
        for c in counted {
            let (lens, f32_flag) = c?;
            raw_peak_lens.extend_from_slice(&lens);
            need_f32_im |= f32_flag;
        }
    }
    let total_peaks: usize = raw_peak_lens.iter().map(|&n| n as usize).sum();
    let peak_offsets = PeakOffsets::from_perm_lens(perm, &raw_peak_lens, total_peaks);
    if total_peaks == 0 {
        return Ok((
            peak_offsets,
            Vec::new(),
            Vec::new(),
            has_im.then(|| PeakIm::empty_q16(im_codec)),
            n_parts,
        ));
    }
    let mut dst_off = vec![0u64; perm.len()];
    for (out_si, &fr) in perm.iter().enumerate() {
        dst_off[fr as usize] = peak_offsets.get(out_si) as u64;
    }
    drop(raw_peak_lens);

    let mz_atom = zero_atomic_u32(total_peaks);
    let int_atom = zero_atomic_u32(total_peaks);
    let im_q16_atom = (has_im && !need_f32_im).then(|| zero_atomic_u16(total_peaks));
    let im_f32_atom = (has_im && need_f32_im).then(|| zero_atomic_u32(total_peaks));
    for wave in &waves {
        let res: Vec<Result<()>> = wave
            .par_iter()
            .map(|span| {
                scatter_wave_atomic(
                    span,
                    &dst_off,
                    has_im,
                    im_codec,
                    dynamic_batch_rows(span.est_peaks, span.table.nrows),
                    &mz_atom,
                    &int_atom,
                    im_q16_atom.as_deref(),
                    im_f32_atom.as_deref(),
                )
            })
            .collect();
        for r in res {
            r?;
        }
    }
    let peak_mz: Vec<f32> = mz_atom
        .into_iter()
        .map(|a| f32::from_bits(a.into_inner()))
        .collect();
    let peak_intensity: Vec<f32> = int_atom
        .into_iter()
        .map(|a| f32::from_bits(a.into_inner()))
        .collect();
    let peak_im = if let Some(q_atom) = im_q16_atom {
        let vals: Vec<u16> = q_atom.into_iter().map(AtomicU16::into_inner).collect();
        Some(PeakIm::Q16 {
            vals,
            codec: im_codec,
        })
    } else if let Some(f_atom) = im_f32_atom {
        let vals: Vec<f32> = f_atom
            .into_iter()
            .map(|a| f32::from_bits(a.into_inner()))
            .collect();
        Some(PeakIm::F32(vals))
    } else {
        None
    };
    Ok((peak_offsets, peak_mz, peak_intensity, peak_im, n_parts))
}

/// Flatten exact-sized per-batch chunks into one exact-capacity buffer, freeing each source
/// chunk as soon as it is copied (zero-copy when there is a single chunk).
fn flatten_chunks(mut chunks: Vec<Vec<f32>>, total_peaks: usize) -> Vec<f32> {
    if total_peaks == 0 {
        return Vec::new();
    }
    if chunks.len() == 1 {
        let mut single = chunks.pop().expect("len == 1");
        single.shrink_to_fit();
        return single;
    }
    let mut out = Vec::with_capacity(total_peaks);
    for chunk in chunks {
        out.extend_from_slice(&chunk);
    }
    out
}

/// Scatter exact-sized per-batch chunks into output order `perm`, dropping `chunks` when done
/// so at most one peak column is duplicated during assembly.
fn scatter_chunks(
    chunks: Vec<Vec<f32>>,
    perm: &[u32],
    loc: &[(u32, usize)],
    raw_lens: &[u32],
    total_peaks: usize,
) -> Vec<f32> {
    if total_peaks == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(total_peaks);
    for &p in perm {
        let pi = p as usize;
        let (ci, off) = loc[pi];
        let len = raw_lens[pi] as usize;
        if len > 0 {
            out.extend_from_slice(&chunks[ci as usize][off..off + len]);
        }
    }
    out
}

struct Ms2Part {
    scan_index: Vec<u32>,
    rt_seconds: Vec<f64>,
    window_id: Vec<u32>,
    windows: Vec<IsolationWindow>,
    raw_peak_lens: Vec<u32>,
    chunk_scans: Vec<usize>,
    chunks_mz: Vec<Vec<f32>>,
    chunks_int: Vec<Vec<f32>>,
    chunks_im: Vec<Vec<f32>>,
}

fn decode_ms2_part(t: &TableFile, batch_rows: usize, single_decode: bool) -> Result<Ms2Part> {
    let scan_index = t.u32("scan_index")?;
    let rt_seconds = t.f64("rt_seconds")?;
    let (windows, window_id) = decode_windows(t)?;
    let has_im = t.has_column("im");
    let lists: &[&str] = if has_im {
        &["mz", "intensity", "im"]
    } else {
        &["mz", "intensity"]
    };
    let mut raw_peak_lens = Vec::with_capacity(t.nrows);
    let mut chunk_scans = Vec::new();
    let mut chunks_mz = Vec::new();
    let mut chunks_int = Vec::new();
    let mut chunks_im = Vec::new();
    let mut i = 0usize;
    let opts = if single_decode {
        ScanOptions::default().with_decode_threads(1)
    } else {
        ScanOptions::default()
    };
    for batch in t.scan(Some(lists), batch_rows, &opts)? {
        let b = batch?;
        let mza = list_col(&b, "mz")?;
        let ina = list_col(&b, "intensity")?;
        let ima = if has_im {
            Some(list_col(&b, "im")?)
        } else {
            None
        };
        let rows = mza.len();
        let mut batch_peaks = 0usize;
        for k in 0..rows {
            let mf = mza.row_slice(k, "mz")?;
            let iff = ina.row_slice(k, "intensity")?;
            let n = mf.len().min(iff.len());
            if let Some(a) = &ima {
                let v = a.row_slice(k, "im")?;
                if v.len() < n {
                    return Err(anyhow!(
                        "scan {}: {} 1/K0 values for {n} peaks",
                        scan_index[i + k],
                        v.len()
                    ));
                }
            }
            batch_peaks += n;
        }
        let mut cmz = Vec::with_capacity(batch_peaks);
        let mut cint = Vec::with_capacity(batch_peaks);
        let mut cim = if has_im {
            Vec::with_capacity(batch_peaks)
        } else {
            Vec::new()
        };
        for k in 0..rows {
            let mf = mza.row_slice(k, "mz")?;
            let iff = ina.row_slice(k, "intensity")?;
            let n = mf.len().min(iff.len());
            cmz.extend_from_slice(&mf[..n]);
            cint.extend_from_slice(&iff[..n]);
            if let Some(a) = &ima {
                let v = a.row_slice(k, "im")?;
                cim.extend_from_slice(&v[..n]);
            }
            raw_peak_lens.push(u32::try_from(n).context("scan peak count exceeds u32::MAX")?);
        }
        chunk_scans.push(rows);
        chunks_mz.push(cmz);
        chunks_int.push(cint);
        if has_im {
            chunks_im.push(cim);
        }
        i += rows;
    }
    Ok(Ms2Part {
        scan_index,
        rt_seconds,
        window_id,
        windows,
        raw_peak_lens,
        chunk_scans,
        chunks_mz,
        chunks_int,
        chunks_im,
    })
}

fn assemble_ms2_parts(parts: Vec<Ms2Part>, has_im: bool, sort_by_rt: bool) -> Result<Ms2Run> {
    let n_scans: usize = parts.iter().map(|p| p.scan_index.len()).sum();
    if n_scans == 0 {
        return Ok(Ms2Run::empty());
    }
    let n_chunks: usize = parts.iter().map(|p| p.chunk_scans.len()).sum();
    let mut scan_index = Vec::with_capacity(n_scans);
    let mut rt_seconds = Vec::with_capacity(n_scans);
    let mut window_id = Vec::with_capacity(n_scans);
    let mut raw_peak_lens = Vec::with_capacity(n_scans);
    let mut all_chunk_scans = Vec::with_capacity(n_chunks);
    let mut all_mz = Vec::with_capacity(n_chunks);
    let mut all_int = Vec::with_capacity(n_chunks);
    let mut all_im = Vec::with_capacity(if has_im { n_chunks } else { 0 });
    let mut windows: Vec<IsolationWindow> = Vec::new();
    let mut intern: HashMap<WindowBits, u32> = HashMap::new();
    for part in parts {
        scan_index.extend_from_slice(&part.scan_index);
        rt_seconds.extend_from_slice(&part.rt_seconds);
        let mut remap = Vec::with_capacity(part.windows.len());
        for w in part.windows {
            let key = WindowBits::of(&w);
            let id = match intern.entry(key) {
                Entry::Occupied(e) => *e.get(),
                Entry::Vacant(e) => {
                    let id = u32::try_from(windows.len()).map_err(|_| {
                        anyhow!("more than {} distinct isolation windows", u32::MAX)
                    })?;
                    windows.push(w);
                    *e.insert(id)
                }
            };
            remap.push(id);
        }
        for old in part.window_id {
            window_id.push(remap[old as usize]);
        }
        raw_peak_lens.extend_from_slice(&part.raw_peak_lens);
        all_chunk_scans.extend(part.chunk_scans);
        all_mz.extend(part.chunks_mz);
        all_int.extend(part.chunks_int);
        if has_im {
            all_im.extend(part.chunks_im);
        }
    }
    drop(intern);
    let windows = canonicalize_windows(windows, &mut window_id);
    let total_peaks: usize = raw_peak_lens.iter().map(|&n| n as usize).sum();
    // Exact IEEE-754 sortedness check: `(+0.0 <= -0.0)` is true, while total_cmp orders -0.0 < +0.0.
    let needs_sort = sort_by_rt
        && !rt_seconds
            .windows(2)
            .all(|w| !w[0].total_cmp(&w[1]).is_gt());
    if !needs_sort {
        let peak_offsets = PeakOffsets::from_lens(&raw_peak_lens, total_peaks);
        drop(raw_peak_lens);
        drop(all_chunk_scans);
        let peak_mz = flatten_chunks(all_mz, total_peaks);
        let peak_intensity = flatten_chunks(all_int, total_peaks);
        let peak_im = has_im.then(|| {
            let flat = flatten_chunks(all_im, total_peaks);
            PeakIm::pack_from_f32_slices(total_peaks, |emit| emit(&flat, 0))
        });
        return Ok(Ms2Run {
            scan_index,
            rt_seconds,
            window_id,
            windows,
            peak_offsets,
            peak_mz,
            peak_intensity,
            peak_im,
        });
    }
    let mut perm: Vec<u32> = (0..n_scans as u32).collect();
    perm.sort_by(|&a, &b| rt_seconds[a as usize].total_cmp(&rt_seconds[b as usize]));
    let peak_offsets = PeakOffsets::from_perm_lens(&perm, &raw_peak_lens, total_peaks);
    let loc = build_chunk_locs(&all_chunk_scans, &raw_peak_lens);
    drop(all_chunk_scans);
    let scan_index = perm.iter().map(|&p| scan_index[p as usize]).collect();
    let rt_seconds = perm.iter().map(|&p| rt_seconds[p as usize]).collect();
    let window_id = perm.iter().map(|&p| window_id[p as usize]).collect();
    let peak_mz = scatter_chunks(all_mz, &perm, &loc, &raw_peak_lens, total_peaks);
    let peak_intensity = scatter_chunks(all_int, &perm, &loc, &raw_peak_lens, total_peaks);
    let peak_im = has_im.then(|| {
        let flat = scatter_chunks(all_im, &perm, &loc, &raw_peak_lens, total_peaks);
        PeakIm::pack_from_f32_slices(total_peaks, |emit| emit(&flat, 0))
    });
    Ok(Ms2Run {
        scan_index,
        rt_seconds,
        window_id,
        windows,
        peak_offsets,
        peak_mz,
        peak_intensity,
        peak_im,
    })
}

fn load_ms2_run_with_threshold(
    path: &str,
    wave_budget: usize,
    one_pass_max_bytes: usize,
) -> Result<Ms2Run> {
    let t0 = std::time::Instant::now();
    let t = TableFile::open(path).with_context(|| format!("loading ms2 {path}"))?;
    refuse_thinned(&t)?;
    let has_im = t.has_column("im");
    validate_peak_columns(&t, has_im)?;
    let raw_scan_index = t.u32("scan_index")?;
    let rt_seconds = t.f64("rt_seconds")?;
    let (windows, window_id) = decode_windows(&t)?;
    if t.nrows == 0 {
        return Ok(Ms2Run::empty());
    }
    let mut window_id = window_id;
    let windows = canonicalize_windows(windows, &mut window_id);
    // Exact IEEE-754 sortedness check: `(+0.0 <= -0.0)` is true, while total_cmp orders -0.0 < +0.0.
    let needs_sort = !rt_seconds
        .windows(2)
        .all(|w| !w[0].total_cmp(&w[1]).is_gt());
    let (scan_index, rt_seconds, window_id, perm) = if !needs_sort {
        (raw_scan_index.clone(), rt_seconds, window_id, None)
    } else {
        let mut perm: Vec<u32> = (0..t.nrows as u32).collect();
        perm.sort_by(|&a, &b| rt_seconds[a as usize].total_cmp(&rt_seconds[b as usize]));
        let scan_index = perm.iter().map(|&p| raw_scan_index[p as usize]).collect();
        let rt_seconds = perm.iter().map(|&p| rt_seconds[p as usize]).collect();
        let window_id = perm.iter().map(|&p| window_id[p as usize]).collect();
        (scan_index, rt_seconds, window_id, Some(perm))
    };
    let (peak_offsets, peak_mz, peak_intensity, peak_im, n_parts) = decode_run_peaks(
        &t,
        &raw_scan_index,
        has_im,
        perm.as_deref(),
        false,
        wave_budget,
        one_pass_max_bytes,
    )?;
    drop(raw_scan_index);
    let run = Ms2Run {
        scan_index,
        rt_seconds,
        window_id,
        windows,
        peak_offsets,
        peak_mz,
        peak_intensity,
        peak_im,
    };
    let spine_bytes = crate::memlog::bytes_of(&run.scan_index)
        + crate::memlog::bytes_of(&run.rt_seconds)
        + crate::memlog::bytes_of(&run.window_id)
        + crate::memlog::bytes_of(&run.windows);
    let mut parts_mem = vec![
        ("peak_mz", crate::memlog::bytes_of(&run.peak_mz)),
        (
            "peak_intensity",
            crate::memlog::bytes_of(&run.peak_intensity),
        ),
        ("peak_offsets", run.peak_offsets.bytes_used()),
        ("scan_spine", spine_bytes),
    ];
    let im_bytes = run.im_bytes();
    if im_bytes > 0 {
        parts_mem.push(("peak_im", im_bytes));
    }
    crate::memlog::report("ms2 run", &parts_mem);
    tracing::info!(
        ms2 = path,
        scans = run.len(),
        peaks = run.total_peaks(),
        parts = n_parts,
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "spectra: decoded MS2 run"
    );
    Ok(run)
}

/// Load MS2 scans (`spectra_ms2.parquet`) into a flat SoA CSR [`Ms2Run`], RT-sorted.
///
/// Decoded in bounded waves (single decode thread per Rayon worker, footer-sized exact
/// pre-allocation, `Q16` 1/K0 packing on 4D, and 2-pass direct atomic scatter for large
/// unsorted runs).
pub fn load_ms2_run(path: &str) -> Result<Ms2Run> {
    load_ms2_run_with_threshold(path, WAVE_PEAK_BYTES_BUDGET, UNSORTED_ONE_PASS_MAX_BYTES)
}

fn load_ms1_run_with_threshold(
    path: &str,
    wave_budget: usize,
    one_pass_max_bytes: usize,
) -> Result<Ms1Run> {
    let t0 = std::time::Instant::now();
    let t = TableFile::open(path).with_context(|| format!("loading ms1 {path}"))?;
    let has_im = t.has_column("im");
    validate_peak_columns(&t, has_im)?;
    let raw_scan_index = t.u32("scan_index")?;
    let rt_seconds = t.f64("rt_seconds")?;
    if t.nrows == 0 {
        return Ok(Ms1Run::empty());
    }
    let needs_sort = !rt_seconds
        .windows(2)
        .all(|w| !w[0].total_cmp(&w[1]).is_gt());
    let (scan_index, rt_seconds, perm) = if !needs_sort {
        (raw_scan_index.clone(), rt_seconds, None)
    } else {
        let mut perm: Vec<u32> = (0..t.nrows as u32).collect();
        perm.sort_by(|&a, &b| rt_seconds[a as usize].total_cmp(&rt_seconds[b as usize]));
        let scan_index = perm.iter().map(|&p| raw_scan_index[p as usize]).collect();
        let rt_seconds = perm.iter().map(|&p| rt_seconds[p as usize]).collect();
        (scan_index, rt_seconds, Some(perm))
    };
    let (peak_offsets, peak_mz, peak_intensity, peak_im, n_parts) = decode_run_peaks(
        &t,
        &raw_scan_index,
        has_im,
        perm.as_deref(),
        true,
        wave_budget,
        one_pass_max_bytes,
    )?;
    drop(raw_scan_index);
    let run = Ms1Run {
        scan_index,
        rt_seconds,
        peak_offsets,
        peak_mz,
        peak_intensity,
        peak_im,
    };
    let spine_bytes =
        crate::memlog::bytes_of(&run.scan_index) + crate::memlog::bytes_of(&run.rt_seconds);
    let mut parts_mem = vec![
        ("peak_mz", crate::memlog::bytes_of(&run.peak_mz)),
        (
            "peak_intensity",
            crate::memlog::bytes_of(&run.peak_intensity),
        ),
        ("peak_offsets", run.peak_offsets.bytes_used()),
        ("scan_spine", spine_bytes),
    ];
    let im_bytes = run.im_bytes();
    if im_bytes > 0 {
        parts_mem.push(("peak_im", im_bytes));
    }
    crate::memlog::report("ms1 run", &parts_mem);
    tracing::info!(
        ms1 = path,
        scans = run.len(),
        peaks = run.total_peaks(),
        parts = n_parts,
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "spectra: decoded MS1 run"
    );
    Ok(run)
}

/// Load MS1 scans (`spectra_ms1.parquet`) into a flat SoA CSR [`Ms1Run`], RT-sorted.
///
/// Decoded in bounded waves matching [`load_ms2_run`].
pub fn load_ms1_run(path: &str) -> Result<Ms1Run> {
    load_ms1_run_with_threshold(path, WAVE_PEAK_BYTES_BUDGET, UNSORTED_ONE_PASS_MAX_BYTES)
}

/// Build coalesced `(rows, keep)` run-length pairs covering `[span_start, span_start + span_nrows)`.
/// `sel_file_rows` must be strictly ascending and lie inside that range.
fn build_row_runs(
    span_start: usize,
    span_nrows: usize,
    sel_file_rows: &[usize],
) -> Vec<(usize, bool)> {
    let mut runs = Vec::new();
    let mut cur = span_start;
    let end = span_start + span_nrows;
    let mut i = 0usize;
    while i < sel_file_rows.len() {
        let r = sel_file_rows[i];
        if r > cur {
            runs.push((r - cur, false));
        }
        let run_start = r;
        i += 1;
        while i < sel_file_rows.len() && sel_file_rows[i] == sel_file_rows[i - 1] + 1 {
            i += 1;
        }
        let run_len = sel_file_rows[i - 1] - run_start + 1;
        runs.push((run_len, true));
        cur = run_start + run_len;
    }
    if cur < end {
        runs.push((end - cur, false));
    }
    runs
}

struct SelectSpan {
    table: TableFile,
    start: usize,
    sel_a: usize,
    sel_b: usize,
    est_raw_peaks: u64,
}

struct SelectPart {
    raw_peak_lens: Vec<u32>,
    mz: Vec<f32>,
    intensity: Vec<f32>,
    im: WaveImBuf,
}

fn select_span_reader(
    span: &SelectSpan,
    sel_slice: &[usize],
    lists: &[&str],
) -> Result<mumdia_io::table::BatchReader> {
    let sel_batch_rows = dynamic_batch_rows(span.est_raw_peaks, sel_slice.len());
    let opts = ScanOptions::default().with_decode_threads(1);
    if sel_slice.len() == span.table.nrows {
        span.table.scan(Some(lists), sel_batch_rows, &opts)
    } else {
        let runs = build_row_runs(span.start, span.table.nrows, sel_slice);
        span.table
            .scan_selected(Some(lists), sel_batch_rows, &runs, &opts)
    }
}

fn decode_ms2_select_span(
    span: &SelectSpan,
    sel_file_rows: &[usize],
    sorted_sis: &[usize],
    order_to_out: Option<&[u32]>,
    catalog_scan_index: &[u32],
    has_im: bool,
    im_codec: ImCodec,
) -> Result<SelectPart> {
    let lists: &[&str] = if has_im {
        &["mz", "intensity", "im"]
    } else {
        &["mz", "intensity"]
    };
    let sel_slice = &sel_file_rows[span.sel_a..span.sel_b];
    let reader = select_span_reader(span, sel_slice, lists)?;
    let est_sel = ((span.est_raw_peaks as u128 * sel_slice.len() as u128)
        / span.table.nrows.max(1) as u128) as usize;
    let mut raw_peak_lens = Vec::with_capacity(sel_slice.len());
    let mut mz = Vec::with_capacity(est_sel);
    let mut intensity = Vec::with_capacity(est_sel);
    let mut im = WaveImBuf::new(has_im, est_sel);
    let mut decoded_pos = 0usize;
    for batch in reader {
        let b = batch?;
        let mza = list_col(&b, "mz")?;
        let ina = list_col(&b, "intensity")?;
        let ima = if has_im {
            Some(list_col(&b, "im")?)
        } else {
            None
        };
        let rows = mza.len();
        let mut batch_peaks = 0usize;
        for k in 0..rows {
            let mf = mza.row_slice(k, "mz")?;
            let iff = ina.row_slice(k, "intensity")?;
            let n = mf.len().min(iff.len());
            if let Some(a) = &ima {
                let v = a.row_slice(k, "im")?;
                if v.len() < n {
                    let global_decoded = span.sel_a + decoded_pos + k;
                    let out_pos =
                        order_to_out.map_or(global_decoded, |m| m[global_decoded] as usize);
                    let si = sorted_sis[out_pos];
                    return Err(anyhow!(
                        "scan {}: {} 1/K0 values for {n} peaks",
                        catalog_scan_index[si],
                        v.len()
                    ));
                }
            }
            batch_peaks += n;
        }
        mz.reserve(batch_peaks);
        intensity.reserve(batch_peaks);
        if has_im {
            im.reserve(batch_peaks);
        }
        for k in 0..rows {
            let mf = mza.row_slice(k, "mz")?;
            let iff = ina.row_slice(k, "intensity")?;
            let n = mf.len().min(iff.len());
            mz.extend_from_slice(&mf[..n]);
            intensity.extend_from_slice(&iff[..n]);
            if let Some(a) = &ima {
                let v = a.row_slice(k, "im")?;
                im.extend_f32(&v[..n], im_codec);
            }
            raw_peak_lens.push(u32::try_from(n).context("scan peak count exceeds u32::MAX")?);
        }
        decoded_pos += rows;
    }
    if decoded_pos != sel_slice.len() {
        bail!(
            "selective MS2 decode returned {decoded_pos} rows, expected {}",
            sel_slice.len()
        );
    }
    Ok(SelectPart {
        raw_peak_lens,
        mz,
        intensity,
        im,
    })
}

fn count_ms2_select_span(
    span: &SelectSpan,
    sel_file_rows: &[usize],
    sorted_sis: &[usize],
    order_to_out: Option<&[u32]>,
    catalog_scan_index: &[u32],
    has_im: bool,
    im_codec: ImCodec,
) -> Result<(Vec<u32>, bool)> {
    let lists: &[&str] = if has_im {
        &["mz", "intensity", "im"]
    } else {
        &["mz", "intensity"]
    };
    let sel_slice = &sel_file_rows[span.sel_a..span.sel_b];
    let reader = select_span_reader(span, sel_slice, lists)?;
    let mut raw_peak_lens = Vec::with_capacity(sel_slice.len());
    let mut need_f32_im = false;
    let mut decoded_pos = 0usize;
    for batch in reader {
        let b = batch?;
        let mza = list_col(&b, "mz")?;
        let ina = list_col(&b, "intensity")?;
        let ima = if has_im {
            Some(list_col(&b, "im")?)
        } else {
            None
        };
        let rows = mza.len();
        for k in 0..rows {
            let mf = mza.row_slice(k, "mz")?;
            let iff = ina.row_slice(k, "intensity")?;
            let n = mf.len().min(iff.len());
            if let Some(a) = &ima {
                let v = a.row_slice(k, "im")?;
                if v.len() < n {
                    let global_decoded = span.sel_a + decoded_pos + k;
                    let out_pos =
                        order_to_out.map_or(global_decoded, |m| m[global_decoded] as usize);
                    let si = sorted_sis[out_pos];
                    return Err(anyhow!(
                        "scan {}: {} 1/K0 values for {n} peaks",
                        catalog_scan_index[si],
                        v.len()
                    ));
                }
                if !need_f32_im && v[..n].iter().any(|&x| im_codec.try_encode(x).is_none()) {
                    need_f32_im = true;
                }
            }
            raw_peak_lens.push(u32::try_from(n).context("scan peak count exceeds u32::MAX")?);
        }
        decoded_pos += rows;
    }
    if decoded_pos != sel_slice.len() {
        bail!(
            "selective MS2 decode returned {decoded_pos} rows, expected {}",
            sel_slice.len()
        );
    }
    Ok((raw_peak_lens, need_f32_im))
}

#[allow(clippy::too_many_arguments)]
fn scatter_ms2_select_atomic(
    span: &SelectSpan,
    sel_file_rows: &[usize],
    dst_off: &[u64],
    has_im: bool,
    im_codec: ImCodec,
    mz_atom: &[AtomicU32],
    int_atom: &[AtomicU32],
    im_q16_atom: Option<&[AtomicU16]>,
    im_f32_atom: Option<&[AtomicU32]>,
) -> Result<()> {
    let lists: &[&str] = if has_im {
        &["mz", "intensity", "im"]
    } else {
        &["mz", "intensity"]
    };
    let sel_slice = &sel_file_rows[span.sel_a..span.sel_b];
    let reader = select_span_reader(span, sel_slice, lists)?;
    let mut decoded_pos = 0usize;
    for batch in reader {
        let b = batch?;
        let mza = list_col(&b, "mz")?;
        let ina = list_col(&b, "intensity")?;
        let ima = if has_im {
            Some(list_col(&b, "im")?)
        } else {
            None
        };
        let rows = mza.len();
        for k in 0..rows {
            let mf = mza.row_slice(k, "mz")?;
            let iff = ina.row_slice(k, "intensity")?;
            let n = mf.len().min(iff.len());
            if n > 0 {
                let dec_pos = span.sel_a + decoded_pos + k;
                let base = dst_off[dec_pos] as usize;
                for p in 0..n {
                    mz_atom[base + p].store(mf[p].to_bits(), Ordering::Relaxed);
                    int_atom[base + p].store(iff[p].to_bits(), Ordering::Relaxed);
                }
                if let Some(a) = &ima {
                    let v = a.row_slice(k, "im")?;
                    if let Some(q_dst) = im_q16_atom {
                        for p in 0..n {
                            let q = im_codec
                                .try_encode(v[p])
                                .expect("Pass 1 verified Q16 range");
                            q_dst[base + p].store(q, Ordering::Relaxed);
                        }
                    } else if let Some(f_dst) = im_f32_atom {
                        for p in 0..n {
                            f_dst[base + p].store(v[p].to_bits(), Ordering::Relaxed);
                        }
                    }
                }
            }
        }
        decoded_pos += rows;
    }
    Ok(())
}

/// Lightweight metadata catalog of `spectra_ms2.parquet` (~16-20 MB for 1M scans vs 28 GiB
/// full peak decode), holding the parsed Parquet footer + offset index so subsets of
/// windows, scan indices, or RT ranges can be materialized on demand into compact [`Ms2Run`]s
/// while skipping non-matching row groups and data pages (`EI-02`).
pub struct Ms2Catalog {
    table: TableFile,
    /// RT-sorted scan metadata (exact same order as [`load_ms2_run`]).
    scan_index: Vec<u32>,
    rt_seconds: Vec<f64>,
    window_id: Vec<u32>,
    windows: Vec<IsolationWindow>,
    /// `None` when file order is already RT-sorted (`file_row(si) == si as u32`);
    /// `Some(perm)` where `perm[si]` is the original file row when unsorted.
    file_rows: Option<Vec<u32>>,
    /// Row counts per Parquet row group in file order, and prefix sums (`len == n_rg + 1`).
    row_group_rows: Vec<usize>,
    row_group_offsets: Vec<usize>,
    /// Whether the Parquet schema carries an `"im"` column.
    schema_has_im: bool,
    /// Quantization codec derived once from whole-file footer `"im"` stats.
    im_codec: ImCodec,
    /// Footer-estimated peak count per row group in file order.
    rg_est_peaks: Vec<u64>,
}

impl Ms2Catalog {
    /// Open `spectra_ms2.parquet`, refuse thinned tables, parse the offset index once, and
    /// decode only scalar metadata columns (never touches `mz`, `intensity`, or `im` pages).
    pub fn open(path: &str) -> Result<Self> {
        let t = TableFile::open(path).with_context(|| format!("opening ms2 catalog {path}"))?;
        refuse_thinned(&t)?;
        let table = t
            .with_offset_index()
            .with_context(|| format!("loading offset index for {path}"))?;
        let raw_scan_index = table.u32("scan_index")?;
        let raw_rt = table.f64("rt_seconds")?;
        let (windows, raw_window_id) = decode_windows(&table)?;
        let schema_has_im = table.has_column("im");
        validate_peak_columns(&table, schema_has_im)?;
        let mz_stats = table.row_group_list_stats("mz")?;
        let int_stats = table.row_group_list_stats("intensity")?;
        let rg_est_peaks = rg_est_peaks_from_stats(&mz_stats, &int_stats);
        let im_codec = if schema_has_im {
            let im_stats = table.row_group_list_stats("im")?;
            im_codec_from_stats(&im_stats)
        } else {
            ImCodec::FALLBACK_RANGE
        };
        let mut window_id = raw_window_id;
        let windows = canonicalize_windows(windows, &mut window_id);
        let already_sorted = raw_rt.windows(2).all(|w| !w[0].total_cmp(&w[1]).is_gt());
        let (scan_index, rt_seconds, window_id, file_rows) = if already_sorted {
            (raw_scan_index, raw_rt, window_id, None)
        } else {
            let mut perm: Vec<u32> = (0..raw_rt.len() as u32).collect();
            perm.sort_by(|&a, &b| raw_rt[a as usize].total_cmp(&raw_rt[b as usize]));
            let scan_index = perm.iter().map(|&p| raw_scan_index[p as usize]).collect();
            let rt_seconds = perm.iter().map(|&p| raw_rt[p as usize]).collect();
            let window_id = perm.iter().map(|&p| window_id[p as usize]).collect();
            (scan_index, rt_seconds, window_id, Some(perm))
        };
        let row_group_rows = table.row_group_rows();
        let mut row_group_offsets = Vec::with_capacity(row_group_rows.len() + 1);
        let mut acc = 0usize;
        row_group_offsets.push(0);
        for &r in &row_group_rows {
            acc += r;
            row_group_offsets.push(acc);
        }
        Ok(Self {
            table,
            scan_index,
            rt_seconds,
            window_id,
            windows,
            file_rows,
            row_group_rows,
            row_group_offsets,
            schema_has_im,
            im_codec,
            rg_est_peaks,
        })
    }

    #[inline]
    pub fn path(&self) -> &str {
        self.table.path()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.scan_index.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.scan_index.is_empty()
    }

    #[inline]
    pub fn has_im(&self) -> bool {
        self.schema_has_im && !self.scan_index.is_empty()
    }

    #[inline]
    pub fn schema_has_im(&self) -> bool {
        self.schema_has_im
    }

    #[inline]
    pub fn scan_index(&self, si: usize) -> u32 {
        self.scan_index[si]
    }

    #[inline]
    pub fn scan_indices(&self) -> &[u32] {
        &self.scan_index
    }

    #[inline]
    pub fn rt(&self, si: usize) -> f64 {
        self.rt_seconds[si]
    }

    #[inline]
    pub fn rt_seconds(&self) -> &[f64] {
        &self.rt_seconds
    }

    #[inline]
    pub fn window_id(&self, si: usize) -> u32 {
        self.window_id[si]
    }

    #[inline]
    pub fn window_ids(&self) -> &[u32] {
        &self.window_id
    }

    #[inline]
    pub fn window(&self, si: usize) -> &IsolationWindow {
        &self.windows[self.window_id[si] as usize]
    }

    #[inline]
    pub fn windows(&self) -> &[IsolationWindow] {
        &self.windows
    }

    #[inline]
    pub fn file_row(&self, si: usize) -> u32 {
        self.file_rows.as_ref().map_or(si as u32, |p| p[si])
    }

    #[inline]
    pub fn row_group_rows(&self) -> &[usize] {
        &self.row_group_rows
    }

    #[inline]
    pub fn row_group_of_file_row(&self, file_row: usize) -> usize {
        self.row_group_offsets
            .partition_point(|&off| off <= file_row)
            .saturating_sub(1)
    }

    #[inline]
    pub fn im_codec(&self) -> ImCodec {
        self.im_codec
    }

    /// Footer-estimated peak count for catalog scan `si`.
    #[inline]
    pub fn est_scan_peaks(&self, si: usize) -> u64 {
        let g = self.row_group_of_file_row(self.file_row(si) as usize);
        let rows = self.row_group_rows.get(g).copied().unwrap_or(0).max(1) as u64;
        self.rg_est_peaks.get(g).copied().unwrap_or(0) / rows
    }

    pub fn bytes_used(&self) -> usize {
        crate::memlog::bytes_of(&self.scan_index)
            + crate::memlog::bytes_of(&self.rt_seconds)
            + crate::memlog::bytes_of(&self.window_id)
            + crate::memlog::bytes_of(&self.windows)
            + self.file_rows.as_deref().map_or(0, crate::memlog::bytes_of)
            + crate::memlog::bytes_of(&self.row_group_rows)
            + crate::memlog::bytes_of(&self.row_group_offsets)
            + crate::memlog::bytes_of(&self.rg_est_peaks)
    }

    /// Ascending RT-sorted catalog indices belonging to any id in `window_ids` (ignores
    /// duplicate and out-of-range ids). Matches [`Self::load_windows`] 1-to-1.
    pub fn scan_indices_for_windows(&self, window_ids: &[u32]) -> Vec<usize> {
        if window_ids.is_empty() || self.windows.is_empty() {
            return Vec::new();
        }
        let mut keep = vec![false; self.windows.len()];
        let mut any = false;
        for &id in window_ids {
            if let Some(slot) = keep.get_mut(id as usize) {
                *slot = true;
                any = true;
            }
        }
        if !any {
            return Vec::new();
        }
        self.window_id
            .iter()
            .enumerate()
            .filter_map(|(si, &wid)| keep[wid as usize].then_some(si))
            .collect()
    }

    /// All RT-sorted catalog indices grouped by `window_id` in one O(N) pass.
    pub fn window_scan_indices(&self) -> Vec<Vec<usize>> {
        let mut groups: Vec<Vec<usize>> = vec![Vec::new(); self.windows.len()];
        for (si, &wid) in self.window_id.iter().enumerate() {
            groups[wid as usize].push(si);
        }
        groups
    }

    /// Materialize the selected catalog scan indices into a compact, RT-sorted [`Ms2Run`],
    /// deduplicating indices and skipping empty row groups and non-matching data pages.
    pub fn load_scans(&self, scan_indices: &[usize]) -> Result<Ms2Run> {
        self.load_scans_with_threshold(
            scan_indices,
            WAVE_PEAK_BYTES_BUDGET,
            UNSORTED_ONE_PASS_MAX_BYTES,
        )
    }

    fn load_scans_with_threshold(
        &self,
        scan_indices: &[usize],
        wave_budget: usize,
        one_pass_max_bytes: usize,
    ) -> Result<Ms2Run> {
        if scan_indices.is_empty() {
            return Ok(Ms2Run::empty());
        }
        if let Some(&bad) = scan_indices.iter().find(|&&si| si >= self.len()) {
            bail!(
                "Ms2Catalog::load_scans: scan index {bad} out of range for {} ({} scans)",
                self.path(),
                self.len()
            );
        }
        let is_strictly_asc = scan_indices.windows(2).all(|w| w[0] < w[1]);
        let sorted_sis: Cow<'_, [usize]> = if is_strictly_asc {
            Cow::Borrowed(scan_indices)
        } else {
            let mut v = scan_indices.to_vec();
            v.sort_unstable();
            v.dedup();
            Cow::Owned(v)
        };
        let k = sorted_sis.len();
        type SelectedFileRows<'a> = (Cow<'a, [usize]>, Option<Vec<u32>>, Option<Vec<u32>>);
        let (sel_file_rows, order_to_out, out_to_decoded): SelectedFileRows<'_> =
            if self.file_rows.is_none() {
                (Cow::Borrowed(sorted_sis.as_ref()), None, None)
            } else {
                let mut pairs: Vec<(usize, u32)> = sorted_sis
                    .iter()
                    .enumerate()
                    .map(|(out_pos, &si)| (self.file_row(si) as usize, out_pos as u32))
                    .collect();
                pairs.sort_unstable_by_key(|&(fr, _)| fr);
                let mut frs = Vec::with_capacity(k);
                let mut d2o = Vec::with_capacity(k);
                let mut o2d = vec![0u32; k];
                for (dec_pos, &(fr, out_pos)) in pairs.iter().enumerate() {
                    frs.push(fr);
                    d2o.push(out_pos);
                    o2d[out_pos as usize] = dec_pos as u32;
                }
                (Cow::Owned(frs), Some(d2o), Some(o2d))
            };

        let has_im = self.schema_has_im;
        let bpp = if has_im { 10u64 } else { 8u64 };
        let budget = wave_budget.max(1) as u64;
        let max_parts = rayon::current_num_threads().clamp(1, DECODE_PARTS_MAX);
        let mut spans: Vec<SelectSpan> = Vec::new();
        if self.row_group_rows.len() > 1 {
            let mut active_rgs: Vec<(usize, usize, usize)> = Vec::new();
            let mut pos = 0usize;
            while pos < sel_file_rows.len() {
                let g = self.row_group_of_file_row(sel_file_rows[pos]);
                let rg_end = self.row_group_offsets[g + 1];
                let end_pos = pos + sel_file_rows[pos..].partition_point(|&fr| fr < rg_end);
                active_rgs.push((g, pos, end_pos));
                pos = end_pos;
            }
            let target = sel_file_rows.len().div_ceil(max_parts).max(1);
            let mut idx = 0usize;
            while idx < active_rgs.len() {
                let (g0, a0, mut b_last) = active_rgs[idx];
                let mut g_last = g0;
                let mut sel_count = b_last - a0;
                let mut span_est_raw = self.rg_est_peaks.get(g0).copied().unwrap_or(0);
                let mut span_raw_bytes = span_est_raw.saturating_mul(bpp);
                idx += 1;
                while idx < active_rgs.len()
                    && active_rgs[idx].0 == g_last + 1
                    && sel_count + (active_rgs[idx].2 - active_rgs[idx].1) <= target
                {
                    let next_est = self
                        .rg_est_peaks
                        .get(active_rgs[idx].0)
                        .copied()
                        .unwrap_or(0);
                    let next_bytes = next_est.saturating_mul(bpp);
                    if span_raw_bytes.saturating_add(next_bytes) > budget {
                        break;
                    }
                    g_last = active_rgs[idx].0;
                    b_last = active_rgs[idx].2;
                    sel_count += active_rgs[idx].2 - active_rgs[idx].1;
                    span_est_raw = span_est_raw.saturating_add(next_est);
                    span_raw_bytes = span_raw_bytes.saturating_add(next_bytes);
                    idx += 1;
                }
                let span_start = self.row_group_offsets[g0];
                let span_len = self.row_group_offsets[g_last + 1] - span_start;
                spans.push(SelectSpan {
                    table: self.table.span(span_start, span_len)?,
                    start: span_start,
                    sel_a: a0,
                    sel_b: b_last,
                    est_raw_peaks: span_est_raw,
                });
            }
        } else {
            let total_raw = self.rg_est_peaks.first().copied().unwrap_or(0);
            let parts = self.table.row_parts(max_parts)?;
            let mut f0 = 0usize;
            for p in parts {
                let f1 = f0 + p.nrows;
                let a = sel_file_rows.partition_point(|&fr| fr < f0);
                let b = sel_file_rows.partition_point(|&fr| fr < f1);
                if a < b {
                    let est_raw_peaks = (total_raw as u128 * p.nrows as u128
                        / self.table.nrows.max(1) as u128)
                        as u64;
                    spans.push(SelectSpan {
                        table: p,
                        start: f0,
                        sel_a: a,
                        sel_b: b,
                        est_raw_peaks,
                    });
                }
                f0 = f1;
            }
        }

        // Partition spans into bounded waves by raw active-RG peak bytes and max_parts.
        let mut wave_ranges: Vec<std::ops::Range<usize>> = Vec::new();
        let mut w0 = 0usize;
        while w0 < spans.len() {
            let mut w1 = w0;
            let mut w_bytes = 0u64;
            while w1 < spans.len() {
                let sb = spans[w1].est_raw_peaks.saturating_mul(bpp);
                if w1 > w0 && (w1 - w0 >= max_parts || w_bytes.saturating_add(sb) > budget) {
                    break;
                }
                w_bytes = w_bytes.saturating_add(sb);
                w1 += 1;
            }
            wave_ranges.push(w0..w1);
            w0 = w1;
        }

        // Compact `self.windows` in O(W + K), preserving canonical WindowBits order.
        let mut used = vec![u32::MAX; self.windows.len()];
        for &si in sorted_sis.as_ref() {
            used[self.window_id[si] as usize] = 0;
        }
        let mut windows = Vec::new();
        for (old_id, slot) in used.iter_mut().enumerate() {
            if *slot == 0 {
                *slot = windows.len() as u32;
                windows.push(self.windows[old_id]);
            }
        }
        windows.shrink_to_fit();
        let mut scan_index_out = Vec::with_capacity(k);
        let mut rt_seconds = Vec::with_capacity(k);
        let mut window_id = Vec::with_capacity(k);
        for &si in sorted_sis.as_ref() {
            scan_index_out.push(self.scan_index[si]);
            rt_seconds.push(self.rt_seconds[si]);
            window_id.push(used[self.window_id[si] as usize]);
        }

        let est_sel_peaks: u64 = sorted_sis.iter().map(|&si| self.est_scan_peaks(si)).sum();
        let est_sel_bytes = est_sel_peaks.saturating_mul(bpp);
        let im_codec = self.im_codec;

        let Some(perm) = out_to_decoded else {
            let est_cap = usize::try_from(est_sel_peaks).unwrap_or(0);
            let mut raw_peak_lens = Vec::with_capacity(k);
            let mut peak_mz = Vec::with_capacity(est_cap);
            let mut peak_intensity = Vec::with_capacity(est_cap);
            let mut peak_im = has_im.then(|| PeakIm::with_capacity_q16(est_cap, im_codec));
            for wr in &wave_ranges {
                let decoded: Vec<Result<SelectPart>> = spans[wr.clone()]
                    .par_iter()
                    .map(|span| {
                        decode_ms2_select_span(
                            span,
                            sel_file_rows.as_ref(),
                            sorted_sis.as_ref(),
                            None,
                            &self.scan_index,
                            has_im,
                            im_codec,
                        )
                    })
                    .collect();
                for d in decoded {
                    let part = d?;
                    raw_peak_lens.extend_from_slice(&part.raw_peak_lens);
                    peak_mz.extend_from_slice(&part.mz);
                    peak_intensity.extend_from_slice(&part.intensity);
                    if let Some(im) = peak_im.as_mut() {
                        im.extend_wave(part.im, im_codec);
                    }
                }
            }
            let total_peaks = peak_mz.len();
            if matches!(peak_im, Some(PeakIm::F32(_))) {
                drop(peak_im);
                peak_im = Some(PeakIm::F32(decode_raw_im_f32_select_spans(
                    &spans,
                    &wave_ranges,
                    sel_file_rows.as_ref(),
                    &raw_peak_lens,
                    None,
                    total_peaks,
                )?));
            }
            let peak_offsets = PeakOffsets::from_lens(&raw_peak_lens, total_peaks);
            maybe_shrink_small_f32(&mut peak_mz);
            maybe_shrink_small_f32(&mut peak_intensity);
            if let Some(im) = peak_im.as_mut() {
                im.maybe_shrink_small();
            }
            return Ok(Ms2Run {
                scan_index: scan_index_out,
                rt_seconds,
                window_id,
                windows,
                peak_offsets,
                peak_mz,
                peak_intensity,
                peak_im,
            });
        };

        if est_sel_bytes <= one_pass_max_bytes as u64 {
            let mut raw_peak_lens = Vec::with_capacity(k);
            let mut span_scans = Vec::with_capacity(spans.len());
            let mut chunks_mz = Vec::with_capacity(spans.len());
            let mut chunks_int = Vec::with_capacity(spans.len());
            let mut chunks_im = Vec::with_capacity(if has_im { spans.len() } else { 0 });
            for wr in &wave_ranges {
                let decoded: Vec<Result<SelectPart>> = spans[wr.clone()]
                    .par_iter()
                    .map(|span| {
                        decode_ms2_select_span(
                            span,
                            sel_file_rows.as_ref(),
                            sorted_sis.as_ref(),
                            order_to_out.as_deref(),
                            &self.scan_index,
                            has_im,
                            im_codec,
                        )
                    })
                    .collect();
                for d in decoded {
                    let part = d?;
                    span_scans.push(part.raw_peak_lens.len());
                    raw_peak_lens.extend_from_slice(&part.raw_peak_lens);
                    chunks_mz.push(part.mz);
                    chunks_int.push(part.intensity);
                    if has_im {
                        chunks_im.push(part.im);
                    }
                }
            }
            let total_peaks: usize = raw_peak_lens.iter().map(|&n| n as usize).sum();
            let peak_offsets = PeakOffsets::from_perm_lens(&perm, &raw_peak_lens, total_peaks);
            let loc = build_chunk_locs(&span_scans, &raw_peak_lens);
            drop(span_scans);
            let peak_mz = scatter_chunks(chunks_mz, &perm, &loc, &raw_peak_lens, total_peaks);
            let peak_intensity =
                scatter_chunks(chunks_int, &perm, &loc, &raw_peak_lens, total_peaks);
            let peak_im = if has_im {
                if chunks_im.iter().any(|c| matches!(c, WaveImBuf::F32(_))) {
                    drop(chunks_im);
                    Some(PeakIm::F32(decode_raw_im_f32_select_spans(
                        &spans,
                        &wave_ranges,
                        sel_file_rows.as_ref(),
                        &raw_peak_lens,
                        Some(&perm),
                        total_peaks,
                    )?))
                } else {
                    Some(scatter_wave_im(
                        chunks_im,
                        &perm,
                        &loc,
                        &raw_peak_lens,
                        total_peaks,
                        im_codec,
                    ))
                }
            } else {
                None
            };
            return Ok(Ms2Run {
                scan_index: scan_index_out,
                rt_seconds,
                window_id,
                windows,
                peak_offsets,
                peak_mz,
                peak_intensity,
                peak_im,
            });
        }

        // Unsorted 2-pass direct atomic scatter.
        let mut raw_peak_lens = Vec::with_capacity(k);
        let mut need_f32_im = false;
        for wr in &wave_ranges {
            let counted: Vec<Result<(Vec<u32>, bool)>> = spans[wr.clone()]
                .par_iter()
                .map(|span| {
                    count_ms2_select_span(
                        span,
                        sel_file_rows.as_ref(),
                        sorted_sis.as_ref(),
                        order_to_out.as_deref(),
                        &self.scan_index,
                        has_im,
                        im_codec,
                    )
                })
                .collect();
            for c in counted {
                let (lens, f32_flag) = c?;
                raw_peak_lens.extend_from_slice(&lens);
                need_f32_im |= f32_flag;
            }
        }
        let total_peaks: usize = raw_peak_lens.iter().map(|&n| n as usize).sum();
        let peak_offsets = PeakOffsets::from_perm_lens(&perm, &raw_peak_lens, total_peaks);
        if total_peaks == 0 {
            return Ok(Ms2Run {
                scan_index: scan_index_out,
                rt_seconds,
                window_id,
                windows,
                peak_offsets,
                peak_mz: Vec::new(),
                peak_intensity: Vec::new(),
                peak_im: has_im.then(|| PeakIm::empty_q16(im_codec)),
            });
        }
        let mut dst_off = vec![0u64; k];
        for (out_pos, &dec_pos) in perm.iter().enumerate() {
            dst_off[dec_pos as usize] = peak_offsets.get(out_pos) as u64;
        }
        drop(raw_peak_lens);
        let mz_atom = zero_atomic_u32(total_peaks);
        let int_atom = zero_atomic_u32(total_peaks);
        let im_q16_atom = (has_im && !need_f32_im).then(|| zero_atomic_u16(total_peaks));
        let im_f32_atom = (has_im && need_f32_im).then(|| zero_atomic_u32(total_peaks));
        for wr in &wave_ranges {
            let res: Vec<Result<()>> = spans[wr.clone()]
                .par_iter()
                .map(|span| {
                    scatter_ms2_select_atomic(
                        span,
                        sel_file_rows.as_ref(),
                        &dst_off,
                        has_im,
                        im_codec,
                        &mz_atom,
                        &int_atom,
                        im_q16_atom.as_deref(),
                        im_f32_atom.as_deref(),
                    )
                })
                .collect();
            for r in res {
                r?;
            }
        }
        let peak_mz: Vec<f32> = mz_atom
            .into_iter()
            .map(|a| f32::from_bits(a.into_inner()))
            .collect();
        let peak_intensity: Vec<f32> = int_atom
            .into_iter()
            .map(|a| f32::from_bits(a.into_inner()))
            .collect();
        let peak_im = if let Some(q_atom) = im_q16_atom {
            let vals: Vec<u16> = q_atom.into_iter().map(AtomicU16::into_inner).collect();
            Some(PeakIm::Q16 {
                vals,
                codec: im_codec,
            })
        } else if let Some(f_atom) = im_f32_atom {
            let vals: Vec<f32> = f_atom
                .into_iter()
                .map(|a| f32::from_bits(a.into_inner()))
                .collect();
            Some(PeakIm::F32(vals))
        } else {
            None
        };
        Ok(Ms2Run {
            scan_index: scan_index_out,
            rt_seconds,
            window_id,
            windows,
            peak_offsets,
            peak_mz,
            peak_intensity,
            peak_im,
        })
    }

    /// Materialize all scans belonging to any id in `window_ids`, RT-sorted.
    pub fn load_windows(&self, window_ids: &[u32]) -> Result<Ms2Run> {
        self.load_scans(&self.scan_indices_for_windows(window_ids))
    }

    /// Materialize all scans matching any [`WindowKey`] in `keys`, RT-sorted.
    pub fn load_window_keys(&self, keys: &[WindowKey]) -> Result<Ms2Run> {
        if keys.is_empty() || self.windows.is_empty() {
            return Ok(Ms2Run::empty());
        }
        let want: HashSet<WindowKey> = keys.iter().copied().collect();
        let wids: Vec<u32> = self
            .windows
            .iter()
            .enumerate()
            .filter_map(|(i, w)| want.contains(&w.key()).then_some(i as u32))
            .collect();
        self.load_windows(&wids)
    }

    /// Materialize all scans with `rt_lo <= rt <= rt_hi` (under `total_cmp`), RT-sorted.
    /// Inverted or NaN bounds return an empty run.
    pub fn load_rt_range(&self, rt_lo: f64, rt_hi: f64) -> Result<Ms2Run> {
        if rt_lo.is_nan() || rt_hi.is_nan() || rt_lo > rt_hi {
            return Ok(Ms2Run::empty());
        }
        let a = self
            .rt_seconds
            .partition_point(|&rt| rt.total_cmp(&rt_lo).is_lt());
        let b = self
            .rt_seconds
            .partition_point(|&rt| !rt.total_cmp(&rt_hi).is_gt());
        if a >= b {
            return Ok(Ms2Run::empty());
        }
        let sis: Vec<usize> = (a..b).collect();
        self.load_scans(&sis)
    }

    /// Materialize all scans whose `scan_index` appears in `wanted_scan_indices`, RT-sorted.
    pub fn load_by_scan_index(&self, wanted_scan_indices: &[u32]) -> Result<Ms2Run> {
        if wanted_scan_indices.is_empty() {
            return Ok(Ms2Run::empty());
        }
        let want: HashSet<u32> = wanted_scan_indices.iter().copied().collect();
        let sis: Vec<usize> = (0..self.len())
            .filter(|&si| want.contains(&self.scan_index[si]))
            .collect();
        self.load_scans(&sis)
    }
}

/// One-shot convenience wrapper opening [`Ms2Catalog`] and loading scans matching `keys`.
pub fn load_ms2_windows_selected(path: &str, keys: &[WindowKey]) -> Result<Ms2Run> {
    Ms2Catalog::open(path)?.load_window_keys(keys)
}

struct Ms2RunBuilder {
    scan_index: Vec<u32>,
    rt_seconds: Vec<f64>,
    window_id: Vec<u32>,
    windows: Vec<IsolationWindow>,
    intern: HashMap<WindowBits, u32>,
    peak_lens: Vec<u32>,
    peak_mz: Vec<f32>,
    peak_intensity: Vec<f32>,
    peak_im: Vec<f32>,
    has_im: bool,
}

impl Ms2RunBuilder {
    fn new(has_im: bool) -> Self {
        Self {
            scan_index: Vec::new(),
            rt_seconds: Vec::new(),
            window_id: Vec::new(),
            windows: Vec::new(),
            intern: HashMap::new(),
            peak_lens: Vec::new(),
            peak_mz: Vec::new(),
            peak_intensity: Vec::new(),
            peak_im: Vec::new(),
            has_im,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.scan_index.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.scan_index.is_empty()
    }

    fn finish(mut self) -> Ms2Run {
        if self.scan_index.is_empty() {
            return Ms2Run::empty();
        }
        let total_peaks = self.peak_mz.len();
        let windows = canonicalize_windows(self.windows, &mut self.window_id);
        let peak_offsets = PeakOffsets::from_lens(&self.peak_lens, total_peaks);
        self.scan_index.shrink_to_fit();
        self.rt_seconds.shrink_to_fit();
        self.window_id.shrink_to_fit();
        self.peak_mz.shrink_to_fit();
        self.peak_intensity.shrink_to_fit();
        let peak_im = if self.has_im {
            Some(PeakIm::pack_from_f32_slices(total_peaks, |emit| {
                emit(&self.peak_im, 0)
            }))
        } else {
            None
        };
        Ms2Run {
            scan_index: self.scan_index,
            rt_seconds: self.rt_seconds,
            window_id: self.window_id,
            windows,
            peak_offsets,
            peak_mz: self.peak_mz,
            peak_intensity: self.peak_intensity,
            peak_im,
        }
    }
}

fn stream_ms2_batches(
    t: &TableFile,
    cols: &[&str],
    has_im: bool,
    has_wim_lo: bool,
    has_wim_hi: bool,
    batch_scans: usize,
    mut f: impl FnMut(Ms2Run) -> Result<()>,
) -> Result<()> {
    use arrow::array::{Float32Array, Float64Array, UInt32Array};
    let read_batch = batch_scans.min(table_batch_rows(t));
    let mut builder = Ms2RunBuilder::new(has_im);
    let mut row_base = 0usize;
    for batch in t.batches(Some(cols), read_batch)? {
        let b = batch?;
        let schema = b.schema();
        let col_idx = |name: &str| {
            schema
                .index_of(name)
                .map_err(|_| anyhow!("column '{name}' not found"))
        };
        let si_col = b.column(col_idx("scan_index")?);
        mumdia_io::table::require_no_nulls(si_col.as_ref(), "scan_index", t.path(), row_base)?;
        let si_arr = si_col
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow!("column 'scan_index' is not u32"))?;
        let f64_col = |name: &str| -> Result<&Float64Array> {
            b.column(col_idx(name)?)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("column '{name}' is not f64"))
        };
        let opt_f32_col = |name: &str, present: bool| -> Result<Option<&Float32Array>> {
            if !present {
                return Ok(None);
            }
            b.column(col_idx(name)?)
                .as_any()
                .downcast_ref::<Float32Array>()
                .map(Some)
                .ok_or_else(|| anyhow!("column '{name}' is not f32"))
        };
        let rt_arr = f64_col("rt_seconds")?;
        let wlo_arr = f64_col("window_lower")?;
        let whi_arr = f64_col("window_upper")?;
        let wtgt_arr = f64_col("window_target")?;
        let wim_lo_arr = opt_f32_col("window_im_lower", has_wim_lo)?;
        let wim_hi_arr = opt_f32_col("window_im_upper", has_wim_hi)?;
        let mza = list_col(&b, "mz")?;
        let ina = list_col(&b, "intensity")?;
        let ima = if has_im {
            Some(list_col(&b, "im")?)
        } else {
            None
        };
        let rows = si_arr.len();
        let mut pos = 0usize;
        while pos < rows {
            let take = (batch_scans - builder.len()).min(rows - pos);
            let end = pos + take;
            let mut add_peaks = 0usize;
            for k in pos..end {
                let mf = mza.row_slice(k, "mz")?;
                let iff = ina.row_slice(k, "intensity")?;
                let n = mf.len().min(iff.len());
                if let Some(a) = &ima {
                    let v = a.row_slice(k, "im")?;
                    if v.len() < n {
                        return Err(anyhow!(
                            "scan {}: {} 1/K0 values for {n} peaks",
                            si_arr.value(k),
                            v.len()
                        ));
                    }
                }
                add_peaks += n;
            }
            builder.peak_mz.reserve(add_peaks);
            builder.peak_intensity.reserve(add_peaks);
            if has_im {
                builder.peak_im.reserve(add_peaks);
            }
            let read_f64 = |a: &Float64Array, k: usize| {
                if a.is_null(k) {
                    f64::NAN
                } else {
                    a.value(k)
                }
            };
            for k in pos..end {
                let w = IsolationWindow {
                    target_mz: read_f64(wtgt_arr, k),
                    lower_mz: read_f64(wlo_arr, k),
                    upper_mz: read_f64(whi_arr, k),
                    im_lower: wim_lo_arr.and_then(|a| (!a.is_null(k)).then(|| a.value(k))),
                    im_upper: wim_hi_arr.and_then(|a| (!a.is_null(k)).then(|| a.value(k))),
                };
                let key = WindowBits::of(&w);
                let wid = match builder.intern.entry(key) {
                    Entry::Occupied(e) => *e.get(),
                    Entry::Vacant(e) => {
                        let id = u32::try_from(builder.windows.len()).map_err(|_| {
                            anyhow!("more than {} distinct isolation windows", u32::MAX)
                        })?;
                        builder.windows.push(w);
                        *e.insert(id)
                    }
                };
                let mf = mza.row_slice(k, "mz")?;
                let iff = ina.row_slice(k, "intensity")?;
                let n = mf.len().min(iff.len());
                builder.scan_index.push(si_arr.value(k));
                builder.rt_seconds.push(read_f64(rt_arr, k));
                builder.window_id.push(wid);
                builder
                    .peak_lens
                    .push(u32::try_from(n).context("scan peak count exceeds u32::MAX")?);
                builder.peak_mz.extend_from_slice(&mf[..n]);
                builder.peak_intensity.extend_from_slice(&iff[..n]);
                if let Some(a) = &ima {
                    let v = a.row_slice(k, "im")?;
                    builder.peak_im.extend_from_slice(&v[..n]);
                }
            }
            pos = end;
            if builder.len() == batch_scans {
                let run = std::mem::replace(&mut builder, Ms2RunBuilder::new(has_im)).finish();
                f(run)?;
            }
        }
        row_base += rows;
    }
    if !builder.is_empty() {
        f(builder.finish())?;
    }
    Ok(())
}

/// Stream `spectra_ms2.parquet` as bounded flat SoA [`Ms2Run`] batches (each up to
/// ~`batch_scans` scans, in file order) so `search_seed` (`EI-09`) never holds the full run
/// in RAM. Stops immediately if `f` returns `Err`.
pub fn for_each_ms2_batch(
    path: &str,
    batch_scans: usize,
    mut f: impl FnMut(Ms2Run) -> Result<()>,
) -> Result<()> {
    let batch_scans = batch_scans.max(1);
    let t = TableFile::open(path).with_context(|| format!("streaming ms2 {path}"))?;
    refuse_thinned(&t)?;
    let has_wim_lo = t.has_column("window_im_lower");
    let has_wim_hi = t.has_column("window_im_upper");
    let has_im = t.has_column("im");
    let mut cols = vec![
        "scan_index",
        "rt_seconds",
        "window_lower",
        "window_upper",
        "window_target",
        "mz",
        "intensity",
    ];
    if has_wim_lo {
        cols.push("window_im_lower");
    }
    if has_wim_hi {
        cols.push("window_im_upper");
    }
    if has_im {
        cols.push("im");
    }
    if t.nrows == 0 {
        let _ = t.batches(Some(&cols), 1)?;
        return Ok(());
    }
    let rg_rows = t.row_group_rows();
    let max_rg = rg_rows.iter().copied().max().unwrap_or(0);
    if !rg_rows.is_empty() && max_rg <= batch_scans {
        let batch_rows = table_batch_rows(&t);
        let mut g0 = 0usize;
        let mut file_off = 0usize;
        while g0 < rg_rows.len() {
            let chunk_start = file_off;
            let mut g1 = g0;
            let mut chunk_rows = 0usize;
            while g1 < rg_rows.len() && (g1 == g0 || chunk_rows + rg_rows[g1] <= batch_scans) {
                chunk_rows += rg_rows[g1];
                file_off += rg_rows[g1];
                g1 += 1;
            }
            let chunk_groups = g1 - g0;
            if chunk_rows > 0 {
                let max_parts = rayon::current_num_threads()
                    .min(DECODE_PARTS_MAX)
                    .min(chunk_groups)
                    .max(1);
                let target = chunk_rows.div_ceil(max_parts).max(1);
                let mut spans = Vec::with_capacity(max_parts);
                let mut sg = g0;
                let mut s_off = chunk_start;
                while sg < g1 {
                    let start = s_off;
                    let mut rows = 0usize;
                    if spans.len() + 1 == max_parts {
                        while sg < g1 {
                            rows += rg_rows[sg];
                            s_off += rg_rows[sg];
                            sg += 1;
                        }
                    } else {
                        while sg < g1 && (rows == 0 || rows + rg_rows[sg] <= target) {
                            rows += rg_rows[sg];
                            s_off += rg_rows[sg];
                            sg += 1;
                        }
                    }
                    if rows > 0 {
                        spans.push(t.span(start, rows)?);
                    }
                }
                let single_decode = spans.len() > 1;
                let decoded: Vec<Result<Ms2Part>> = spans
                    .par_iter()
                    .map(|s| decode_ms2_part(s, batch_rows, single_decode))
                    .collect();
                let mut ok_parts = Vec::with_capacity(decoded.len());
                for d in decoded {
                    ok_parts.push(d?);
                }
                let run = assemble_ms2_parts(ok_parts, has_im, false)?;
                f(run)?;
            }
            g0 = g1;
        }
        return Ok(());
    }
    stream_ms2_batches(&t, &cols, has_im, has_wim_lo, has_wim_hi, batch_scans, f)
}

/// Scalar metadata for a fused Top-N streaming wave span ([`for_each_ms2_top_n_wave`]).
pub struct TopNBatchMeta {
    pub scan_index: Vec<u32>,
    pub rt_seconds: Vec<f64>,
    pub window_id: Vec<u32>,
    pub windows: Vec<IsolationWindow>,
    pub win_used: Vec<bool>,
}

/// Selected Top-N `(mz, intensity)` peaks and metadata for one file-order wave span.
pub struct TopNWaveSpan {
    pub meta: TopNBatchMeta,
    pub lens: Vec<u32>,
    pub mz: Vec<f32>,
    pub intensity: Vec<f32>,
}

impl TopNWaveSpan {
    fn new() -> Self {
        Self {
            meta: TopNBatchMeta {
                scan_index: Vec::new(),
                rt_seconds: Vec::new(),
                window_id: Vec::new(),
                windows: Vec::new(),
                win_used: Vec::new(),
            },
            lens: Vec::new(),
            mz: Vec::new(),
            intensity: Vec::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_top_n_record_batch(
    b: &RecordBatch,
    path: &str,
    row_base: usize,
    has_wim_lo: bool,
    has_wim_hi: bool,
    top_n_fn: &(impl Fn(&[f32], &[f32], &mut Vec<usize>) + Sync),
    idx_buf: &mut Vec<usize>,
    intern: &mut HashMap<WindowBits, u32>,
    out: &mut TopNWaveSpan,
) -> Result<()> {
    use arrow::array::{Float32Array, Float64Array, UInt32Array};
    let schema = b.schema();
    let col_idx = |name: &str| {
        schema
            .index_of(name)
            .map_err(|_| anyhow!("column '{name}' not found"))
    };
    let si_col = b.column(col_idx("scan_index")?);
    mumdia_io::table::require_no_nulls(si_col.as_ref(), "scan_index", path, row_base)?;
    let si_arr = si_col
        .as_any()
        .downcast_ref::<UInt32Array>()
        .ok_or_else(|| anyhow!("column 'scan_index' is not u32"))?;
    let f64_col = |name: &str| -> Result<&Float64Array> {
        b.column(col_idx(name)?)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow!("column '{name}' is not f64"))
    };
    let opt_f32_col = |name: &str, present: bool| -> Result<Option<&Float32Array>> {
        if !present {
            return Ok(None);
        }
        b.column(col_idx(name)?)
            .as_any()
            .downcast_ref::<Float32Array>()
            .map(Some)
            .ok_or_else(|| anyhow!("column '{name}' is not f32"))
    };
    let rt_arr = f64_col("rt_seconds")?;
    let wlo_arr = f64_col("window_lower")?;
    let whi_arr = f64_col("window_upper")?;
    let wtgt_arr = f64_col("window_target")?;
    let wim_lo_arr = opt_f32_col("window_im_lower", has_wim_lo)?;
    let wim_hi_arr = opt_f32_col("window_im_upper", has_wim_hi)?;
    let mza = list_col(b, "mz")?;
    let ina = list_col(b, "intensity")?;
    let rows = si_arr.len();
    out.meta.scan_index.reserve(rows);
    out.meta.rt_seconds.reserve(rows);
    out.meta.window_id.reserve(rows);
    out.lens.reserve(rows);
    let read_f64 = |a: &Float64Array, k: usize| {
        if a.is_null(k) {
            f64::NAN
        } else {
            a.value(k)
        }
    };
    for k in 0..rows {
        let w = IsolationWindow {
            target_mz: read_f64(wtgt_arr, k),
            lower_mz: read_f64(wlo_arr, k),
            upper_mz: read_f64(whi_arr, k),
            im_lower: wim_lo_arr.and_then(|a| (!a.is_null(k)).then(|| a.value(k))),
            im_upper: wim_hi_arr.and_then(|a| (!a.is_null(k)).then(|| a.value(k))),
        };
        let key = WindowBits::of(&w);
        let wid = match intern.entry(key) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let id = u32::try_from(out.meta.windows.len())
                    .map_err(|_| anyhow!("more than {} distinct isolation windows", u32::MAX))?;
                out.meta.windows.push(w);
                out.meta.win_used.push(true);
                *e.insert(id)
            }
        };
        let mf = mza.row_slice(k, "mz")?;
        let iff = ina.row_slice(k, "intensity")?;
        let n = mf.len().min(iff.len());
        top_n_fn(&mf[..n], &iff[..n], idx_buf);
        let sel = idx_buf.len();
        out.meta.scan_index.push(si_arr.value(k));
        out.meta.rt_seconds.push(read_f64(rt_arr, k));
        out.meta.window_id.push(wid);
        out.lens
            .push(u32::try_from(sel).context("selected scan peak count exceeds u32::MAX")?);
        out.mz.reserve(sel);
        out.intensity.reserve(sel);
        for &pi in idx_buf.iter() {
            out.mz.push(mf[pi]);
            out.intensity.push(iff[pi]);
        }
    }
    Ok(())
}

fn decode_top_n_span(
    span: &PlannedSpan,
    cols: &[&str],
    has_wim_lo: bool,
    has_wim_hi: bool,
    top_n_fn: &(impl Fn(&[f32], &[f32], &mut Vec<usize>) + Sync),
) -> Result<TopNWaveSpan> {
    let batch_rows = dynamic_batch_rows(span.est_peaks, span.table.nrows);
    let opts = ScanOptions::default().with_decode_threads(1);
    let mut out = TopNWaveSpan::new();
    let mut intern: HashMap<WindowBits, u32> = HashMap::new();
    let mut idx_buf: Vec<usize> = Vec::new();
    let mut row_base = span.start;
    for batch in span.table.scan(Some(cols), batch_rows, &opts)? {
        let b = batch?;
        let rows = b.num_rows();
        append_top_n_record_batch(
            &b,
            span.table.path(),
            row_base,
            has_wim_lo,
            has_wim_hi,
            top_n_fn,
            &mut idx_buf,
            &mut intern,
            &mut out,
        )?;
        row_base += rows;
    }
    Ok(out)
}

/// Stream `spectra_ms2.parquet` in bounded raw-peak waves, skipping `"im"` page decode
/// entirely (reporting `has_im` from the footer) and running `top_n_fn` directly inside each
/// single-threaded Parquet worker before dropping each Arrow batch (`T1.5`).
///
/// Delivers spans in exact file order and stops immediately if `f` returns `Err`.
pub fn for_each_ms2_top_n_wave(
    path: &str,
    raw_peak_budget: usize,
    top_n_fn: impl Fn(&[f32], &[f32], &mut Vec<usize>) + Sync,
    mut f: impl FnMut(bool, TopNWaveSpan) -> Result<()>,
) -> Result<()> {
    let t = TableFile::open(path).with_context(|| format!("streaming ms2 top-n {path}"))?;
    refuse_thinned(&t)?;
    let has_wim_lo = t.has_column("window_im_lower");
    let has_wim_hi = t.has_column("window_im_upper");
    let has_im = t.has_column("im");
    let mut cols = vec![
        "scan_index",
        "rt_seconds",
        "window_lower",
        "window_upper",
        "window_target",
        "mz",
        "intensity",
    ];
    if has_wim_lo {
        cols.push("window_im_lower");
    }
    if has_wim_hi {
        cols.push("window_im_upper");
    }
    if t.nrows == 0 {
        let _ = t.batches(Some(&cols), 1)?;
        return Ok(());
    }
    let mz_stats = t.row_group_list_stats("mz")?;
    let int_stats = t.row_group_list_stats("intensity")?;
    let rg_est_peaks = rg_est_peaks_from_stats(&mz_stats, &int_stats);
    let total_est_peaks: u64 = rg_est_peaks.iter().copied().sum();
    let rg_rows = t.row_group_rows();
    let budget = raw_peak_budget.max(1);
    let total_est_bytes = total_est_peaks.saturating_mul(8);
    if rg_rows.len() <= 1 && total_est_bytes > budget as u64 {
        // Single-RG table larger than the raw peak budget: stream batches sequentially without
        // buffering the row group or decoding `"im"`.
        let batch_rows = dynamic_batch_rows(total_est_peaks, t.nrows);
        let opts = ScanOptions::default().with_decode_threads(1);
        let mut idx_buf: Vec<usize> = Vec::new();
        let mut row_base = 0usize;
        for batch in t.scan(Some(&cols), batch_rows, &opts)? {
            let b = batch?;
            let rows = b.num_rows();
            let mut out = TopNWaveSpan::new();
            let mut intern: HashMap<WindowBits, u32> = HashMap::new();
            append_top_n_record_batch(
                &b,
                t.path(),
                row_base,
                has_wim_lo,
                has_wim_hi,
                &top_n_fn,
                &mut idx_buf,
                &mut intern,
                &mut out,
            )?;
            row_base += rows;
            f(has_im, out)?;
        }
        return Ok(());
    }
    let max_parts = rayon::current_num_threads().clamp(1, DECODE_PARTS_MAX);
    let waves = plan_decode_waves(&t, &rg_rows, &rg_est_peaks, 8, budget, max_parts)?;
    for wave in &waves {
        let decoded: Vec<Result<TopNWaveSpan>> = wave
            .par_iter()
            .map(|span| decode_top_n_span(span, &cols, has_wim_lo, has_wim_hi, &top_n_fn))
            .collect();
        for d in decoded {
            f(has_im, d?)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ms1_apex_im`'s rule: the in-tolerance peak nearest the given 1/K0, the most intense
    /// without one, ties to the lower index, and nothing on a scan without 1/K0.
    #[test]
    fn ms1_peak_near_picks_the_peak_nearest_the_fragment_mobility() {
        let s = Ms1Scan {
            scan_index: 0,
            rt_seconds: 0.0,
            mz: vec![500.0, 500.0005, 500.001, 600.0],
            intensity: vec![1.0, 2.0, 4.0, 9.0],
            im: Some(vec![0.8, 1.0, 1.2, 0.95]),
        };
        let near = |n| ms1_peak_near(&s, 500.0005, 10.0, n);
        assert_eq!(near(Some(0.97)), Some(1));
        assert_eq!(near(None), Some(2), "the most intense in tolerance");
        assert_eq!(near(Some(0.6)), Some(0));
        assert_eq!(near(Some(1.1)), Some(1), "a tie keeps the lower index");
        assert_eq!(ms1_peak_near(&s, 700.0, 10.0, None), None);
        let flat = Ms1Scan { im: None, ..s };
        assert_eq!(ms1_peak_near(&flat, 500.0005, 10.0, None), None);
    }

    /// The 1/K0 gate's apex read (`extract::apex_im_stats`): an interferent nearer in m/z but
    /// outside the candidate's mobility window does not hide the fragment's own peak.
    #[test]
    fn a_refused_nearer_peak_does_not_hide_an_admitted_one() {
        let pk = |mz: f32| Peak { mz, intensity: 1.0 };
        // Target 500.000: the interferent at +1 ppm, the fragment's own peak at -6 ppm.
        let peaks = [pk(499.997), pk(500.0005), pk(500.02)];
        let im = [0.92f32, 1.30, 0.92];
        let in_window = |j: usize| (im[j] - 0.92).abs() <= 0.03;
        assert_eq!(nearest_peak(&peaks, 500.0, 10.0), Some(1));
        assert!(
            !in_window(1),
            "the nearest peak is in another mobility band"
        );
        assert_eq!(
            nearest_peak_where(&peaks, 500.0, 10.0, in_window),
            Some(0),
            "the in-window peak inside the tolerance is taken"
        );
        // Nothing admitted inside the tolerance: none, never a peak outside it.
        assert_eq!(nearest_peak_where(&peaks, 500.0, 2.0, in_window), None);
        // Without a refusal it is the plain nearest-peak rule, ties to the lower m/z included.
        assert_eq!(nearest_peak_where(&peaks, 500.0, 10.0, |_| true), Some(1));
        let tie = [pk(499.999), pk(500.001)];
        assert_eq!(
            nearest_peak_where(&tie, 500.0, 10.0, |_| true),
            nearest_peak(&tie, 500.0, 10.0)
        );
    }
    use mumdia_io::table::{write_table, Col};

    /// Scan `i` of [`write_spectra`]: its retention time (out of order, with ties), the
    /// lower bound of its 25 m/z isolation window, and its m/z (`which` 0) and intensity
    /// (`which` 1) lists, null for some scans and of unequal length for most.
    fn rt_of(i: usize) -> f64 {
        ((i * 7919) % 97) as f64 * 1.5
    }

    fn win_of(i: usize) -> f64 {
        400.0 + (i % 8) as f64 * 25.0
    }

    fn list_of(i: usize, which: usize) -> Option<Vec<f32>> {
        if i % 29 == 3 && which == 0 || i % 31 == 5 && which == 1 {
            return None;
        }
        let len = (i * 13 + which) % 9 + usize::from(i.is_multiple_of(17) && which == 1);
        Some(
            (0..len)
                .map(|k| 100.0 + i as f32 * 0.37 + k as f32 * 11.0)
                .collect(),
        )
    }

    /// A spectra table shaped like `convert`'s (LargeList peak columns), with the awkward
    /// rows the loaders must keep: null lists, lists of unequal length, empty lists, and
    /// retention times out of order with ties, written in `row_group` rows per group and
    /// small data pages, with or without an offset index. `list32` writes 32-bit list
    /// offsets, as an older convert did.
    fn write_spectra(path: &str, n: usize, row_group: usize, offset_index: bool, list32: bool) {
        use arrow::array::{
            Float32Builder, Float64Array, LargeListBuilder, ListBuilder, UInt32Array,
        };
        use arrow::datatypes::Field;
        use parquet::arrow::ArrowWriter;
        use parquet::file::properties::{EnabledStatistics, WriterProperties};
        use std::sync::Arc;
        let rt: Vec<f64> = (0..n).map(rt_of).collect();
        let fill = list_of;
        let list_field = Arc::new(Field::new_list_field(DataType::Float32, true));
        let lt = if list32 {
            DataType::List(list_field.clone())
        } else {
            DataType::LargeList(list_field.clone())
        };
        let mut lists: Vec<arrow::array::ArrayRef> = Vec::new();
        for which in 0..2 {
            if list32 {
                let mut b = ListBuilder::new(Float32Builder::new());
                for i in 0..n {
                    match fill(i, which) {
                        Some(v) => {
                            b.values().append_slice(&v);
                            b.append(true);
                        }
                        None => b.append(false),
                    }
                }
                lists.push(Arc::new(b.finish()));
            } else {
                let mut b = LargeListBuilder::new(Float32Builder::new());
                for i in 0..n {
                    match fill(i, which) {
                        Some(v) => {
                            b.values().append_slice(&v);
                            b.append(true);
                        }
                        None => b.append(false),
                    }
                }
                lists.push(Arc::new(b.finish()));
            }
        }
        let schema = Arc::new(arrow::datatypes::Schema::new(vec![
            Field::new("scan_index", DataType::UInt32, false),
            Field::new("rt_seconds", DataType::Float64, false),
            Field::new("window_lower", DataType::Float64, false),
            Field::new("window_upper", DataType::Float64, false),
            Field::new("window_target", DataType::Float64, false),
            Field::new("mz", lt.clone(), true),
            Field::new("intensity", lt, true),
        ]));
        let win = win_of;
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from((0..n as u32).collect::<Vec<_>>())),
                Arc::new(Float64Array::from(rt)),
                Arc::new(Float64Array::from((0..n).map(win).collect::<Vec<_>>())),
                Arc::new(Float64Array::from(
                    (0..n).map(|i| win(i) + 25.0).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    (0..n).map(|i| win(i) + 12.5).collect::<Vec<_>>(),
                )),
                lists[0].clone(),
                lists[1].clone(),
            ],
        )
        .unwrap();
        let mut props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(row_group))
            .set_data_page_row_count_limit(23)
            .set_write_batch_size(23);
        if !offset_index {
            props = props
                .set_statistics_enabled(EnabledStatistics::Chunk)
                .set_offset_index_disabled(true);
        }
        let mut w = ArrowWriter::try_new(
            std::fs::File::create(path).unwrap(),
            schema,
            Some(props.build()),
        )
        .unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
    }

    /// A scan as bits: index, RT, window (target, lower, upper), peaks.
    type ScanBits = (u32, u64, [u64; 3], Vec<(u32, u32)>);

    fn ms2_bits(v: &[Ms2Scan]) -> Vec<ScanBits> {
        v.iter()
            .map(|s| {
                (
                    s.scan_index,
                    s.rt_seconds.to_bits(),
                    [
                        s.window.target_mz.to_bits(),
                        s.window.lower_mz.to_bits(),
                        s.window.upper_mz.to_bits(),
                    ],
                    s.peaks
                        .iter()
                        .map(|p| (p.mz.to_bits(), p.intensity.to_bits()))
                        .collect(),
                )
            })
            .collect()
    }

    fn ms1_bits(v: &[Ms1Scan]) -> Vec<(u32, u64, Vec<u32>, Vec<u32>)> {
        v.iter()
            .map(|s| {
                (
                    s.scan_index,
                    s.rt_seconds.to_bits(),
                    s.mz.iter().map(|x| x.to_bits()).collect(),
                    s.intensity.iter().map(|x| x.to_bits()).collect(),
                )
            })
            .collect()
    }

    /// The parallel decode (row parts, the borrowed list view) returns the scans
    /// `write_spectra` wrote: scan `i` at `rt_of(i)` in window `win_of(i)`, a null list
    /// read as an empty scan, the peaks zipped and cut to the shorter list, in a stable
    /// retention-time sort (file order on ties). On many row groups, on one row group
    /// split at page granularity through its offset index, on one group without an index,
    /// and with 32-bit list offsets.
    #[test]
    fn the_parallel_decode_returns_the_written_scans() {
        let dir = std::env::temp_dir().join(format!("mumdia_spectra_par_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = 3_000usize;
        let mut want2: Vec<(f64, ScanBits)> = (0..n)
            .map(|i| {
                let peaks = match (list_of(i, 0), list_of(i, 1)) {
                    (Some(mz), Some(x)) => mz
                        .iter()
                        .zip(&x)
                        .map(|(m, x)| (m.to_bits(), x.to_bits()))
                        .collect(),
                    _ => Vec::new(),
                };
                let w = win_of(i);
                let window = [(w + 12.5).to_bits(), w.to_bits(), (w + 25.0).to_bits()];
                (rt_of(i), (i as u32, rt_of(i).to_bits(), window, peaks))
            })
            .collect();
        want2.sort_by(|a, b| a.0.total_cmp(&b.0));
        let want2: Vec<ScanBits> = want2.into_iter().map(|(_, s)| s).collect();
        let want1: Vec<(u32, u64, Vec<u32>, Vec<u32>)> = want2
            .iter()
            .map(|(i, rt, _, peaks)| {
                let (mz, intensity) = peaks.iter().copied().unzip();
                (*i, *rt, mz, intensity)
            })
            .collect();
        assert!(
            want2.iter().any(|s| s.3.is_empty()),
            "the fixture must hold empty scans"
        );
        for (tag, rg, oi, l32) in [
            ("many", 211usize, true, false),
            ("one_indexed", n, true, false),
            ("one_flat", n, false, false),
            ("list32", 500, true, true),
        ] {
            let p = dir
                .join(format!("{tag}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            write_spectra(&p, n, rg, oi, l32);
            for threads in [1usize, 3, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let (got2, got1) = pool.install(|| (load_ms2(&p).unwrap(), load_ms1(&p).unwrap()));
                assert_eq!(ms2_bits(&got2), want2, "{tag} ms2 @ {threads}");
                assert_eq!(ms1_bits(&got1), want1, "{tag} ms1 @ {threads}");
                // The streamed peaks are the same lists, in file order.
                let t = TableFile::open(&p).unwrap();
                let rows = pool.install(|| {
                    scan_ms2_peaks(&t, |row, mz, x, out| {
                        let bits = |(m, x): (&f32, &f32)| (m.to_bits(), x.to_bits());
                        out.push((row as u32, mz.iter().zip(x).map(bits).collect::<Vec<_>>()));
                    })
                });
                let mut in_file_order: Vec<_> = want2.iter().map(|s| (s.0, s.3.clone())).collect();
                in_file_order.sort_by_key(|r| r.0);
                assert_eq!(rows.unwrap(), in_file_order, "{tag} peaks @ {threads}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `thin_ms2` (`output.retain = evidence`) on a v3 table written by the engine's writer,
    /// in several row groups, at both list offset widths and with a per-peak `im` list: every
    /// scalar column is as written, an apex row keeps its lists, every other row's lists are
    /// empty, the list type is the source's, the footer carries the marker, `load_ms2`
    /// refuses the table and `load_q1_sweep` still reads it.
    #[test]
    fn thinning_keeps_the_rows_and_the_apex_scans_peaks_and_marks_the_table() {
        use mumdia_io::table::TableWriter;
        let dir = std::env::temp_dir().join(format!("mumdia_thin_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = 300usize;
        // Retention times in pairs, as the slots of one diaPASEF frame share one.
        let rt: Vec<f64> = (0..n).map(|i| (i / 2) as f64 * 0.37 + 0.1).collect();
        let peaks = |i: usize, which: usize| -> Vec<f32> {
            (0..(i * 5 + which) % 7)
                .map(|k| 100.0 + i as f32 + k as f32 * (which + 1) as f32)
                .collect()
        };
        let apex = |i: usize| (i / 2).is_multiple_of(5);
        let mut apex_bits: std::collections::BTreeSet<u64> = (0..n)
            .filter(|&i| apex(i))
            .map(|i| rt[i].to_bits())
            .collect();
        // An apex no scan carries, and one that differs from a scan's in the last bit.
        apex_bits.insert(12345.678f64.to_bits());
        apex_bits.insert(rt[3].to_bits() + 1);
        for large in [false, true] {
            let path = dir
                .join(format!("ms2_{large}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            let list = |name: &str, which: usize| {
                let v: Vec<Vec<f32>> = (0..n).map(|i| peaks(i, which)).collect();
                if large {
                    Col::LargeListF32(name.into(), v)
                } else {
                    Col::ListF32(name.into(), v)
                }
            };
            let mut cols = vec![
                Col::U32("scan_index".into(), (0..n as u32).rev().collect()),
                Col::Str("id".into(), (0..n).map(|i| format!("scan={i}")).collect()),
                Col::F64("rt_seconds".into(), rt.clone()),
                Col::F64("window_lower".into(), (0..n).map(win_of).collect()),
                Col::F64(
                    "window_upper".into(),
                    (0..n).map(|i| win_of(i) + 25.0).collect(),
                ),
                Col::F64(
                    "window_target".into(),
                    (0..n).map(|i| win_of(i) + 12.5).collect(),
                ),
                list("mz", 0),
                list("intensity", 0),
                Col::U32("q1_cycle".into(), (0..n as u32).map(|i| i / 8).collect()),
                Col::U32("q1_step".into(), (0..n as u32).map(|i| i % 8).collect()),
            ];
            if large {
                cols.push(list("im", 0));
            }
            let mut w = TableWriter::new(&path).with_row_group_rows(64);
            w.write_cols(cols).unwrap();
            w.close().unwrap();
            let scalars = |t: &TableFile| {
                (
                    t.u32("scan_index").unwrap(),
                    t.str("id").unwrap(),
                    [
                        "rt_seconds",
                        "window_lower",
                        "window_upper",
                        "window_target",
                    ]
                    .map(|c| {
                        t.f64(c)
                            .unwrap()
                            .into_iter()
                            .map(f64::to_bits)
                            .collect::<Vec<_>>()
                    }),
                )
            };
            let before = TableFile::open(&path).unwrap();
            let (want_scalars, want_sweep, want_schema) = (
                scalars(&before),
                load_q1_sweep(&path).unwrap().unwrap(),
                before.schema.clone(),
            );
            assert_eq!(before.row_group_rows().len(), 5);
            assert_eq!(load_ms2(&path).unwrap().len(), n);

            let st = thin_ms2(&path, &apex_bits).unwrap();
            let kept: Vec<usize> = (0..n).filter(|&i| apex(i)).collect();
            assert_eq!(
                st,
                Thinned {
                    scans: n as u64,
                    scans_kept: kept.len() as u64,
                    peaks_before: (0..n).map(|i| peaks(i, 0).len() as u64).sum(),
                    peaks_after: kept.iter().map(|&i| peaks(i, 0).len() as u64).sum(),
                    apex_unmatched: 2,
                }
            );
            assert!(st.scans_kept > 0 && st.peaks_after > 0 && st.peaks_after < st.peaks_before);

            let after = TableFile::open(&path).unwrap();
            assert_eq!(after.nrows, n);
            assert_eq!(
                after.schema.fields(),
                want_schema.fields(),
                "large = {large}"
            );
            assert_eq!(after.row_group_rows(), before.row_group_rows());
            assert_eq!(scalars(&after), want_scalars);
            assert_eq!(
                after.metadata_value(THINNED_KEY).as_deref(),
                Some(THINNED_APEX_SCANS)
            );
            let lists: &[&str] = if large {
                &["mz", "intensity", "im"]
            } else {
                &["mz", "intensity"]
            };
            for name in lists {
                let got = after.list_f32(name).unwrap();
                for (i, g) in got.iter().enumerate() {
                    let want = if apex(i) { peaks(i, 0) } else { Vec::new() };
                    assert_eq!(g, &want, "{name} row {i}, large = {large}");
                }
            }
            // The sweep is scalar columns: a `quant` re-run of a scanning-quadrupole run reads it.
            assert_eq!(load_q1_sweep(&path).unwrap().unwrap(), want_sweep);
            // Every reader of the peaks refuses the table, and so does a second thinning.
            for err in [
                load_ms2(&path).unwrap_err(),
                read_ms2_rows(&path, &[0]).unwrap_err(),
                thin_ms2(&path, &apex_bits).unwrap_err(),
            ] {
                let msg = format!("{err:#}");
                assert!(
                    msg.contains("was thinned by output.retain = evidence")
                        && msg.contains("only the apex scans")
                        && msg
                            .contains("`mumdia convert` on the input writes the full table again"),
                    "{msg}"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The MS1 loader truncates a scan to the shorter of its two peak lists and keeps the
    /// scans in retention-time order. Both are contracts the isotope features depend on:
    /// they take the loop bound from one array and index the other.
    #[test]
    fn ms1_scans_are_rt_sorted_and_truncated_to_the_shorter_list() {
        let dir = std::env::temp_dir().join(format!("mumdia_ms1_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ms1.parquet").to_str().unwrap().to_string();
        write_table(
            &path,
            vec![
                Col::U32("scan_index".into(), vec![7, 3]),
                Col::F64("rt_seconds".into(), vec![20.0, 10.0]),
                // The second scan carries one more intensity than it has m/z values.
                Col::ListF32("mz".into(), vec![vec![100.0, 200.0], vec![300.0]]),
                Col::ListF32("intensity".into(), vec![vec![1.0, 2.0], vec![3.0, 4.0]]),
            ],
        )
        .unwrap();
        let scans = load_ms1(&path).unwrap();
        assert_eq!(scans.len(), 2);
        assert_eq!(scans[0].scan_index, 3, "sorted by retention time");
        assert_eq!(scans[0].mz, vec![300.0]);
        assert_eq!(scans[0].intensity, vec![3.0], "truncated to the m/z count");
        assert_eq!(scans[1].mz, vec![100.0, 200.0]);
        assert_eq!(scans[1].intensity, vec![1.0, 2.0]);
    }

    /// The MS2 loader hands each peak m/z on at the artifact's own f32 width, and a
    /// consumer's `peak.mz as f64` is the same f64 the loader used to store in the peak.
    ///
    /// This pins the OLD behaviour of the narrowed field. The loader ran
    /// `mz: mf.value(j) as f64` and every consumer read that f64; it now runs
    /// `mz: mf.value(j)` and every consumer says `as f64`. The two differ only if
    /// `f32 -> f64` were lossy, so the assertion is written as the old expression against
    /// the new one, over values chosen to be awkward at f32: a decimal that is not
    /// representable, a value at the top of the fragment m/z range where f32 spacing is
    /// ~1.2e-4, and the subnormal boundary.
    #[test]
    fn ms2_peak_mz_is_the_artifact_f32_and_widens_to_the_f64_the_loader_used_to_store() {
        let dir = std::env::temp_dir().join(format!("mumdia_ms2_mz_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ms2.parquet").to_str().unwrap().to_string();
        let mzs: Vec<f32> = vec![0.1, 133.107_1, 1_999.999_9, f32::MIN_POSITIVE, 700.325_44];
        write_table(
            &path,
            vec![
                Col::U32("scan_index".into(), vec![1]),
                Col::Str("id".into(), vec!["controllerType=0 scan=1".into()]),
                Col::F64("rt_seconds".into(), vec![12.5]),
                Col::F64("window_lower".into(), vec![400.0]),
                Col::F64("window_upper".into(), vec![410.0]),
                Col::F64("window_target".into(), vec![405.0]),
                Col::ListF32("mz".into(), vec![mzs.clone()]),
                Col::ListF32("intensity".into(), vec![vec![1.0; mzs.len()]]),
            ],
        )
        .unwrap();
        let scans = load_ms2(&path).unwrap();
        assert_eq!(scans.len(), 1);
        assert_eq!(scans[0].scan_index, 1);
        assert_eq!(scans[0].peaks.len(), mzs.len());
        for (p, &m) in scans[0].peaks.iter().zip(&mzs) {
            assert_eq!(p.mz.to_bits(), m.to_bits(), "stored f32 was not preserved");
            // `m as f64` is exactly what the loader wrote into the old `mz: f64` field.
            assert_eq!(
                (p.mz as f64).to_bits(),
                (m as f64).to_bits(),
                "widening at the consumer does not reproduce the old stored f64"
            );
        }
        // The artifact still carries the native id; the in-memory scan no longer does.
        assert!(TableFile::open(&path).unwrap().str("id").is_ok());
    }

    type WinBits5 = (u64, u64, u64, Option<u32>, Option<u32>);
    type FullMs2Bits = (u32, u64, WinBits5, Vec<(u32, u32)>, Option<Vec<u32>>);

    fn win_bits5(w: &IsolationWindow) -> WinBits5 {
        (
            w.target_mz.to_bits(),
            w.lower_mz.to_bits(),
            w.upper_mz.to_bits(),
            w.im_lower.map(f32::to_bits),
            w.im_upper.map(f32::to_bits),
        )
    }

    fn full_ms2_bits(v: &[Ms2Scan]) -> Vec<FullMs2Bits> {
        v.iter()
            .map(|s| {
                (
                    s.scan_index,
                    s.rt_seconds.to_bits(),
                    win_bits5(&s.window),
                    s.peaks
                        .iter()
                        .map(|p| (p.mz.to_bits(), p.intensity.to_bits()))
                        .collect(),
                    s.im.as_ref()
                        .map(|im| im.iter().map(|x| x.to_bits()).collect()),
                )
            })
            .collect()
    }

    fn assert_im_q16_close(
        got: Option<ScanIm<'_>>,
        want: Option<&[f32]>,
        codec: Option<ImCodec>,
        ctx: &str,
    ) {
        match (got, want) {
            (None, None) => {}
            (Some(g), Some(w)) => {
                assert_eq!(g.len(), w.len(), "{ctx} im len");
                let tol = codec.map_or(0.0, |c| c.step() * 0.5 + 1e-6);
                for (j, (gv, &wv)) in g.iter().zip(w.iter()).enumerate() {
                    if wv.is_nan() {
                        assert!(gv.is_nan(), "{ctx} im[{j}] expected NaN, got {gv}");
                    } else if !wv.is_finite() {
                        assert_eq!(gv.to_bits(), wv.to_bits(), "{ctx} im[{j}] non-finite");
                    } else {
                        assert!(
                            (gv - wv).abs() <= tol,
                            "{ctx} im[{j}]: got {gv}, want {wv}, diff {}, tol {tol}",
                            (gv - wv).abs()
                        );
                    }
                }
            }
            (a, b) => panic!("{ctx} im presence mismatch: {a:?} vs {b:?}"),
        }
    }

    fn assert_ms2_run_matches_scans(run: &Ms2Run, want: &[Ms2Scan], ctx: &str) {
        assert_eq!(run.len(), want.len(), "{ctx}");
        assert_eq!(run.is_empty(), want.is_empty(), "{ctx}");
        let want_has_im = !want.is_empty() && want.iter().any(|s| s.im.is_some());
        assert_eq!(run.has_im(), want_has_im, "{ctx}");
        let codec = run.im_codec();
        let back = run.to_scans();
        assert_eq!(back.len(), want.len(), "{ctx}");
        let mut total = 0usize;
        for (si, s) in want.iter().enumerate() {
            assert_eq!(run.scan_index(si), s.scan_index, "{ctx} scan_index {si}");
            assert_eq!(
                run.rt(si).to_bits(),
                s.rt_seconds.to_bits(),
                "{ctx} rt {si}"
            );
            assert_eq!(
                win_bits5(run.window(si)),
                win_bits5(&s.window),
                "{ctx} win {si}"
            );
            assert_eq!(run.n_peaks(si), s.peaks.len(), "{ctx} n_peaks {si}");
            total += s.peaks.len();
            let got_mz: Vec<u32> = run.mz(si).iter().map(|x| x.to_bits()).collect();
            let want_mz: Vec<u32> = s.peaks.iter().map(|p| p.mz.to_bits()).collect();
            let got_in: Vec<u32> = run.intensity(si).iter().map(|x| x.to_bits()).collect();
            let want_in: Vec<u32> = s.peaks.iter().map(|p| p.intensity.to_bits()).collect();
            assert_eq!(got_mz, want_mz, "{ctx} mz {si}");
            assert_eq!(got_in, want_in, "{ctx} int {si}");
            if want_has_im {
                assert_im_q16_close(run.im(si), s.im.as_deref(), codec, &format!("{ctx} s={si}"));
                let back_im = back[si].im.as_deref().map(ScanIm::F32);
                assert_im_q16_close(
                    back_im,
                    s.im.as_deref(),
                    codec,
                    &format!("{ctx} back s={si}"),
                );
            } else {
                assert!(run.im(si).is_none(), "{ctx} unexpected im {si}");
                assert!(back[si].im.is_none(), "{ctx} unexpected back im {si}");
            }
        }
        assert_eq!(run.total_peaks(), total, "{ctx} total_peaks");
    }

    fn assert_ms1_run_matches_scans(run: &Ms1Run, want: &[Ms1Scan], ctx: &str) {
        assert_eq!(run.len(), want.len(), "{ctx}");
        assert_eq!(run.is_empty(), want.is_empty(), "{ctx}");
        let want_has_im = !want.is_empty() && want.iter().any(|s| s.im.is_some());
        assert_eq!(run.has_im(), want_has_im, "{ctx}");
        let codec = run.im_codec();
        let back = run.to_scans();
        assert_eq!(back.len(), want.len(), "{ctx}");
        let mut total = 0usize;
        for (si, s) in want.iter().enumerate() {
            assert_eq!(run.scan_index(si), s.scan_index, "{ctx} scan_index {si}");
            assert_eq!(
                run.rt(si).to_bits(),
                s.rt_seconds.to_bits(),
                "{ctx} rt {si}"
            );
            assert_eq!(run.n_peaks(si), s.mz.len(), "{ctx} n_peaks {si}");
            total += s.mz.len();
            let got_mz: Vec<u32> = run.mz(si).iter().map(|x| x.to_bits()).collect();
            let want_mz: Vec<u32> = s.mz.iter().map(|x| x.to_bits()).collect();
            let got_in: Vec<u32> = run.intensity(si).iter().map(|x| x.to_bits()).collect();
            let want_in: Vec<u32> = s.intensity.iter().map(|x| x.to_bits()).collect();
            assert_eq!(got_mz, want_mz, "{ctx} mz {si}");
            assert_eq!(got_in, want_in, "{ctx} int {si}");
            if want_has_im {
                assert_im_q16_close(run.im(si), s.im.as_deref(), codec, &format!("{ctx} s={si}"));
                let back_im = back[si].im.as_deref().map(ScanIm::F32);
                assert_im_q16_close(
                    back_im,
                    s.im.as_deref(),
                    codec,
                    &format!("{ctx} back s={si}"),
                );
            } else {
                assert!(run.im(si).is_none(), "{ctx} unexpected im {si}");
                assert!(back[si].im.is_none(), "{ctx} unexpected back im {si}");
            }
        }
        assert_eq!(run.total_peaks(), total, "{ctx} total_peaks");
    }

    fn assert_ms2_runs_bit_identical(a: &Ms2Run, b: &Ms2Run, ctx: &str) {
        assert_eq!(a.len(), b.len(), "{ctx} len");
        assert_eq!(a.has_im(), b.has_im(), "{ctx} has_im");
        assert_eq!(a.im_codec(), b.im_codec(), "{ctx} im_codec");
        assert_eq!(a.scan_indices(), b.scan_indices(), "{ctx} scan_indices");
        assert_eq!(
            a.rt_seconds()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            b.rt_seconds()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "{ctx} rt_seconds"
        );
        assert_eq!(
            a.windows().iter().map(win_bits5).collect::<Vec<_>>(),
            b.windows().iter().map(win_bits5).collect::<Vec<_>>(),
            "{ctx} windows"
        );
        assert_eq!(a.window_ids(), b.window_ids(), "{ctx} window_ids");
        assert_eq!(
            a.all_mz().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.all_mz().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "{ctx} mz"
        );
        assert_eq!(
            a.all_intensity()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            b.all_intensity()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "{ctx} intensity"
        );
        for si in 0..a.len() {
            match (a.im(si), b.im(si)) {
                (None, None) => {}
                (Some(ga), Some(gb)) => {
                    let va: Vec<u32> = ga.iter().map(|x| x.to_bits()).collect();
                    let vb: Vec<u32> = gb.iter().map(|x| x.to_bits()).collect();
                    assert_eq!(va, vb, "{ctx} im scan {si}");
                }
                (x, y) => panic!("{ctx} im presence mismatch at {si}: {x:?} vs {y:?}"),
            }
        }
    }

    fn assert_ms1_runs_bit_identical(a: &Ms1Run, b: &Ms1Run, ctx: &str) {
        assert_eq!(a.len(), b.len(), "{ctx} len");
        assert_eq!(a.has_im(), b.has_im(), "{ctx} has_im");
        assert_eq!(a.im_codec(), b.im_codec(), "{ctx} im_codec");
        assert_eq!(a.scan_indices(), b.scan_indices(), "{ctx} scan_indices");
        assert_eq!(
            a.rt_seconds()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            b.rt_seconds()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "{ctx} rt_seconds"
        );
        assert_eq!(
            a.all_mz().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.all_mz().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "{ctx} mz"
        );
        assert_eq!(
            a.all_intensity()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            b.all_intensity()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "{ctx} intensity"
        );
        for si in 0..a.len() {
            match (a.im(si), b.im(si)) {
                (None, None) => {}
                (Some(ga), Some(gb)) => {
                    let va: Vec<u32> = ga.iter().map(|x| x.to_bits()).collect();
                    let vb: Vec<u32> = gb.iter().map(|x| x.to_bits()).collect();
                    assert_eq!(va, vb, "{ctx} im scan {si}");
                }
                (x, y) => panic!("{ctx} im presence mismatch at {si}: {x:?} vs {y:?}"),
            }
        }
    }

    fn write_custom_ms2(
        path: &str,
        rts: &[f64],
        win_fn: impl Fn(usize) -> IsolationWindow,
        mz: Vec<Vec<f32>>,
        intensity: Vec<Vec<f32>>,
        im: Option<Vec<Vec<f32>>>,
        row_group: usize,
    ) {
        use mumdia_io::table::TableWriter;
        let n = rts.len();
        let mut wlo = Vec::with_capacity(n);
        let mut whi = Vec::with_capacity(n);
        let mut wtgt = Vec::with_capacity(n);
        let mut wim_lo = Vec::with_capacity(n);
        let mut wim_hi = Vec::with_capacity(n);
        let mut any_wim = false;
        for i in 0..n {
            let w = win_fn(i);
            wlo.push(w.lower_mz);
            whi.push(w.upper_mz);
            wtgt.push(w.target_mz);
            wim_lo.push(w.im_lower);
            wim_hi.push(w.im_upper);
            if w.im_lower.is_some() || w.im_upper.is_some() {
                any_wim = true;
            }
        }
        let mut cols = vec![
            Col::U32("scan_index".into(), (0..n as u32).collect()),
            Col::F64("rt_seconds".into(), rts.to_vec()),
            Col::F64("window_lower".into(), wlo),
            Col::F64("window_upper".into(), whi),
            Col::F64("window_target".into(), wtgt),
            Col::LargeListF32("mz".into(), mz),
            Col::LargeListF32("intensity".into(), intensity),
        ];
        if any_wim || im.is_some() {
            cols.push(Col::OptF32("window_im_lower".into(), wim_lo));
            cols.push(Col::OptF32("window_im_upper".into(), wim_hi));
        }
        if let Some(im_v) = im {
            cols.push(Col::LargeListF32("im".into(), im_v));
        }
        let mut w = TableWriter::new(path).with_row_group_rows(row_group.max(1));
        w.write_cols(cols).unwrap();
        w.close().unwrap();
    }

    #[test]
    fn ms2_run_and_ms1_run_match_legacy_loaders_bit_for_bit_across_layouts_and_threads() {
        let dir =
            std::env::temp_dir().join(format!("mumdia_spectra_run_eq_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = 1_500usize;
        for (tag, rg, oi, l32) in [
            ("many", 211usize, true, false),
            ("one_indexed", n, true, false),
            ("one_flat", n, false, false),
            ("list32", 500, true, true),
        ] {
            let p = dir
                .join(format!("{tag}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            write_spectra(&p, n, rg, oi, l32);
            for threads in [1usize, 3, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let (got2, run2, got1, run1) = pool.install(|| {
                    (
                        load_ms2(&p).unwrap(),
                        load_ms2_run(&p).unwrap(),
                        load_ms1(&p).unwrap(),
                        load_ms1_run(&p).unwrap(),
                    )
                });
                let ctx2 = format!("{tag} ms2 @ {threads}");
                assert_ms2_run_matches_scans(&run2, &got2, &ctx2);
                let from2 = Ms2Run::from_scans(&got2);
                assert_eq!(
                    run2.windows().iter().map(win_bits5).collect::<Vec<_>>(),
                    from2.windows().iter().map(win_bits5).collect::<Vec<_>>(),
                    "{ctx2} windows"
                );
                assert_eq!(run2.window_ids(), from2.window_ids(), "{ctx2} window_ids");
                assert_eq!(run2.capacity_bytes(), run2.bytes_used(), "{ctx2} exact cap");
                assert_eq!(
                    from2.capacity_bytes(),
                    from2.bytes_used(),
                    "{ctx2} from_scans exact cap"
                );

                let ctx1 = format!("{tag} ms1 @ {threads}");
                assert_ms1_run_matches_scans(&run1, &got1, &ctx1);
                let from1 = Ms1Run::from_scans(&got1);
                assert_ms1_run_matches_scans(&from1, &got1, &format!("{ctx1} from_scans"));
                assert_eq!(run1.capacity_bytes(), run1.bytes_used(), "{ctx1} exact cap");
                assert_eq!(
                    from1.capacity_bytes(),
                    from1.bytes_used(),
                    "{ctx1} from_scans exact cap"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ms2_run_and_ms1_run_preserve_4d_im_and_reject_short_im() {
        use mumdia_io::table::TableWriter;
        let dir = std::env::temp_dir().join(format!("mumdia_spectra_4d_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = 400usize;
        let rts: Vec<f64> = (0..n).map(rt_of).collect();
        let mzs: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                let len = if i.is_multiple_of(13) { 0 } else { (i * 5) % 9 };
                (0..len).map(|k| 200.0 + i as f32 + k as f32).collect()
            })
            .collect();
        let ints: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                let len = mzs[i].len() + usize::from(i.is_multiple_of(11));
                (0..len).map(|k| 10.0 + k as f32).collect()
            })
            .collect();
        let ims: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                let len = mzs[i].len() + usize::from(i.is_multiple_of(7));
                (0..len).map(|k| 0.7 + k as f32 * 0.05).collect()
            })
            .collect();
        let win_fn = |i: usize| {
            let slot = i % 4;
            let lo = 400.0 + ((i / 4) % 4) as f64 * 25.0;
            IsolationWindow {
                target_mz: lo + 12.5,
                lower_mz: lo,
                upper_mz: lo + 25.0,
                im_lower: Some(0.6 + slot as f32 * 0.2),
                im_upper: Some(0.8 + slot as f32 * 0.2),
            }
        };
        let p4 = dir.join("ms2_4d.parquet").to_str().unwrap().to_string();
        write_custom_ms2(
            &p4,
            &rts,
            win_fn,
            mzs.clone(),
            ints.clone(),
            Some(ims.clone()),
            97,
        );
        let legacy2 = load_ms2(&p4).unwrap();
        let run2 = load_ms2_run(&p4).unwrap();
        assert!(run2.has_im());
        assert_eq!(run2.im_bytes(), run2.total_peaks() * 2);
        assert_ms2_run_matches_scans(&run2, &legacy2, "4d ms2");
        assert_ms2_run_matches_scans(&Ms2Run::from_scans(&legacy2), &legacy2, "4d ms2 roundtrip");
        let legacy1 = load_ms1(&p4).unwrap();
        let run1 = load_ms1_run(&p4).unwrap();
        assert!(run1.has_im());
        assert_eq!(run1.im_bytes(), run1.total_peaks() * 2);
        assert_ms1_run_matches_scans(&run1, &legacy1, "4d ms1");
        assert_ms1_run_matches_scans(&Ms1Run::from_scans(&legacy1), &legacy1, "4d ms1 roundtrip");

        // Short `im` column: every MS2 and MS1 loader rejects with the exact message.
        let p_short_ms2 = dir.join("short_ms2.parquet").to_str().unwrap().to_string();
        write_custom_ms2(
            &p_short_ms2,
            &[1.0, 2.0, 3.0],
            win_fn,
            vec![vec![100.0, 200.0], vec![300.0, 400.0, 500.0], vec![600.0]],
            vec![vec![1.0, 2.0], vec![1.0, 2.0, 3.0], vec![1.0]],
            Some(vec![vec![0.8, 0.9], vec![0.8], vec![0.9]]),
            2,
        );
        let e_run2 = format!("{:#}", load_ms2_run(&p_short_ms2).unwrap_err());
        let e_cat = format!(
            "{:#}",
            Ms2Catalog::open(&p_short_ms2)
                .unwrap()
                .load_scans(&[1])
                .unwrap_err()
        );
        let e_stream = format!(
            "{:#}",
            for_each_ms2_batch(&p_short_ms2, 2, |_| Ok(())).unwrap_err()
        );
        for msg in [e_run2, e_cat, e_stream] {
            assert!(
                msg.contains("scan 1: 1 1/K0 values for 3 peaks"),
                "unexpected msg: {msg}"
            );
        }

        let p_short_ms1 = dir.join("short_ms1.parquet").to_str().unwrap().to_string();
        let mut w = TableWriter::new(&p_short_ms1).with_row_group_rows(2);
        w.write_cols(vec![
            Col::U32("scan_index".into(), vec![10, 20]),
            Col::F64("rt_seconds".into(), vec![1.0, 2.0]),
            Col::LargeListF32("mz".into(), vec![vec![100.0], vec![200.0, 300.0]]),
            Col::LargeListF32("intensity".into(), vec![vec![1.0], vec![1.0, 2.0]]),
            Col::LargeListF32("im".into(), vec![vec![0.9], vec![0.8]]),
        ])
        .unwrap();
        w.close().unwrap();
        let e_run1 = format!("{:#}", load_ms1_run(&p_short_ms1).unwrap_err());
        assert!(
            e_run1.contains("MS1 scan 20: 1 1/K0 values for 2 peaks"),
            "unexpected msg: {e_run1}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rt_sort_handles_already_sorted_ties_signed_zero_and_nan_identically() {
        let dir =
            std::env::temp_dir().join(format!("mumdia_spectra_rtsort_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let win_fn = |i: usize| IsolationWindow {
            target_mz: 412.5 + (i % 3) as f64 * 25.0,
            lower_mz: 400.0 + (i % 3) as f64 * 25.0,
            upper_mz: 425.0 + (i % 3) as f64 * 25.0,
            im_lower: None,
            im_upper: None,
        };
        let cases: [(&str, Vec<f64>); 2] = [
            ("sorted", (0..40).map(|i| (i / 2) as f64 * 1.25).collect()),
            (
                "tricky",
                vec![
                    0.0,
                    -0.0,
                    f64::NAN,
                    5.0,
                    5.0,
                    -1.0,
                    0.0,
                    -0.0,
                    2.5,
                    f64::NAN,
                    1.0,
                    2.5,
                ],
            ),
        ];
        for (name, rts) in cases {
            let n = rts.len();
            let p = dir
                .join(format!("{name}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            let mzs: Vec<Vec<f32>> = (0..n).map(|i| vec![100.0 + i as f32]).collect();
            let ints: Vec<Vec<f32>> = (0..n).map(|i| vec![1.0 + i as f32]).collect();
            write_custom_ms2(&p, &rts, win_fn, mzs, ints, None, 4);
            let want2 = load_ms2(&p).unwrap();
            let got2 = load_ms2_run(&p).unwrap();
            assert_ms2_run_matches_scans(&got2, &want2, name);
            let want1 = load_ms1(&p).unwrap();
            let got1 = load_ms1_run(&p).unwrap();
            assert_ms1_run_matches_scans(&got1, &want1, name);
            if name == "tricky" {
                // +0.0 before -0.0 must swap under total_cmp.
                assert_eq!(got2.rt(1).to_bits(), (-0.0f64).to_bits());
                assert_eq!(got2.rt(3).to_bits(), 0.0f64.to_bits());
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_run_and_all_zero_peak_scans_are_handled_cleanly() {
        use mumdia_io::table::TableWriter;
        let dir = std::env::temp_dir().join(format!("mumdia_spectra_empty_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for with_im in [false, true] {
            let p_empty = dir
                .join(format!("empty_{with_im}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            let mut cols = vec![
                Col::U32("scan_index".into(), Vec::new()),
                Col::F64("rt_seconds".into(), Vec::new()),
                Col::F64("window_lower".into(), Vec::new()),
                Col::F64("window_upper".into(), Vec::new()),
                Col::F64("window_target".into(), Vec::new()),
                Col::LargeListF32("mz".into(), Vec::new()),
                Col::LargeListF32("intensity".into(), Vec::new()),
            ];
            if with_im {
                cols.push(Col::OptF32("window_im_lower".into(), Vec::new()));
                cols.push(Col::OptF32("window_im_upper".into(), Vec::new()));
                cols.push(Col::LargeListF32("im".into(), Vec::new()));
            }
            let mut w = TableWriter::new(&p_empty).with_row_group_rows(16);
            w.write_cols(cols).unwrap();
            w.close().unwrap();

            let r2 = load_ms2_run(&p_empty).unwrap();
            assert_eq!(r2.len(), 0);
            assert!(r2.is_empty());
            assert_eq!(r2.total_peaks(), 0);
            assert!(!r2.has_im());
            assert_eq!(r2.peak_offsets().len(), 1);
            assert!(r2.to_scans().is_empty());

            let r1 = load_ms1_run(&p_empty).unwrap();
            assert_eq!(r1.len(), 0);
            assert!(r1.is_empty());
            assert_eq!(r1.total_peaks(), 0);
            assert!(!r1.has_im());
            assert_eq!(r1.peak_offsets().len(), 1);
            assert!(r1.to_scans().is_empty());

            let cat = Ms2Catalog::open(&p_empty).unwrap();
            assert!(cat.is_empty());
            assert!(!cat.has_im());

            let mut called = 0usize;
            for_each_ms2_batch(&p_empty, 16, |_| {
                called += 1;
                Ok(())
            })
            .unwrap();
            assert_eq!(called, 0);

            // Non-empty run where every scan has 0 peaks.
            let n = 12usize;
            let p_zero = dir
                .join(format!("zero_{with_im}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            let win_fn = |i: usize| IsolationWindow {
                target_mz: 412.5 + (i % 3) as f64 * 25.0,
                lower_mz: 400.0 + (i % 3) as f64 * 25.0,
                upper_mz: 425.0 + (i % 3) as f64 * 25.0,
                im_lower: with_im.then_some(0.7),
                im_upper: with_im.then_some(1.2),
            };
            write_custom_ms2(
                &p_zero,
                &(0..n).map(|i| i as f64).collect::<Vec<_>>(),
                win_fn,
                vec![Vec::new(); n],
                vec![Vec::new(); n],
                with_im.then(|| vec![Vec::new(); n]),
                5,
            );
            let z2 = load_ms2_run(&p_zero).unwrap();
            assert_eq!(z2.len(), n);
            assert_eq!(z2.total_peaks(), 0);
            assert_eq!(z2.has_im(), with_im);
            for si in 0..n {
                assert_eq!(z2.im(si).map(|v| v.len()), with_im.then_some(0));
            }
            let z1 = load_ms1_run(&p_zero).unwrap();
            assert_eq!(z1.len(), n);
            assert_eq!(z1.total_peaks(), 0);
            assert_eq!(z1.has_im(), with_im);
            for si in 0..n {
                assert_eq!(z1.im(si).map(|v| v.len()), with_im.then_some(0));
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn peak_offsets_u64_path_matches_u32_bit_for_bit() {
        let dir = std::env::temp_dir().join(format!("mumdia_spectra_u64_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = 600usize;
        let p_unsorted = dir.join("unsorted.parquet").to_str().unwrap().to_string();
        let p_sorted = dir.join("sorted.parquet").to_str().unwrap().to_string();
        write_spectra(&p_unsorted, n, 120, true, false);
        write_custom_ms2(
            &p_sorted,
            &(0..n).map(|i| i as f64 * 0.5).collect::<Vec<_>>(),
            |i| IsolationWindow {
                target_mz: 412.5 + (i % 4) as f64 * 25.0,
                lower_mz: 400.0 + (i % 4) as f64 * 25.0,
                upper_mz: 425.0 + (i % 4) as f64 * 25.0,
                im_lower: None,
                im_upper: None,
            },
            (0..n).map(|i| vec![100.0 + i as f32; i % 5]).collect(),
            (0..n).map(|i| vec![1.0 + i as f32; i % 5]).collect(),
            None,
            150,
        );
        for p in [&p_unsorted, &p_sorted] {
            let r2_32 = load_ms2_run(p).unwrap();
            let r1_32 = load_ms1_run(p).unwrap();
            let cat = Ms2Catalog::open(p).unwrap();
            let sel_32 = cat.load_windows(&[0, 2]).unwrap();
            assert!(!r2_32.peak_offsets().is_u64());
            assert!(!r1_32.peak_offsets().is_u64());

            let (r2_64, r1_64, from2_64, from1_64, sel_64, mut batches_64) = {
                let _guard = ForceU64Guard::new();
                let r2_64 = load_ms2_run(p).unwrap();
                let r1_64 = load_ms1_run(p).unwrap();
                let from2_64 = Ms2Run::from_scans(&r2_32.to_scans());
                let from1_64 = Ms1Run::from_scans(&r1_32.to_scans());
                let sel_64 = cat.load_windows(&[0, 2]).unwrap();
                let mut batches = Vec::new();
                for_each_ms2_batch(p, 1000, |b| {
                    assert!(b.peak_offsets().is_u64());
                    batches.push(b);
                    Ok(())
                })
                .unwrap();
                (r2_64, r1_64, from2_64, from1_64, sel_64, batches)
            };
            assert!(r2_64.peak_offsets().is_u64());
            assert!(r1_64.peak_offsets().is_u64());
            assert!(from2_64.peak_offsets().is_u64());
            assert!(from1_64.peak_offsets().is_u64());
            assert!(sel_64.peak_offsets().is_u64());
            assert_eq!(
                r2_64.peak_offsets().bytes_used(),
                (n + 1) * std::mem::size_of::<u64>()
            );
            assert_eq!(
                r2_64.bytes_used() - r2_32.bytes_used(),
                (n + 1) * (std::mem::size_of::<u64>() - std::mem::size_of::<u32>())
            );
            assert_ms2_run_matches_scans(&r2_64, &r2_32.to_scans(), p);
            assert_ms1_run_matches_scans(&r1_64, &r1_32.to_scans(), p);
            assert_ms2_run_matches_scans(&from2_64, &r2_32.to_scans(), p);
            assert_ms1_run_matches_scans(&from1_64, &r1_32.to_scans(), p);
            assert_ms2_run_matches_scans(&sel_64, &sel_32.to_scans(), p);
            let mut merged: Vec<Ms2Scan> =
                batches_64.drain(..).flat_map(|b| b.to_scans()).collect();
            merged.sort_by(|a, b| a.rt_seconds.total_cmp(&b.rt_seconds));
            assert_eq!(full_ms2_bits(&merged), full_ms2_bits(&r2_32.to_scans()));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ms2_run_handles_more_than_65535_distinct_windows() {
        let n = 70_000usize;
        let scans: Vec<Ms2Scan> = (0..n)
            .map(|i| {
                // Deliberately include pairs sharing (lower_mz, upper_mz) with distinct target_mz.
                let group = i / 2;
                let lo = 400.0 + group as f64 * 0.01;
                let tgt = lo + 0.005 + (i % 2) as f64 * 0.0001;
                Ms2Scan {
                    scan_index: i as u32,
                    rt_seconds: i as f64 * 0.01,
                    window: IsolationWindow {
                        target_mz: tgt,
                        lower_mz: lo,
                        upper_mz: lo + 0.01,
                        im_lower: None,
                        im_upper: None,
                    },
                    peaks: vec![Peak {
                        mz: 200.0 + (i % 100) as f32,
                        intensity: 1.0,
                    }],
                    im: None,
                }
            })
            .collect();
        let run = Ms2Run::from_scans(&scans);
        assert_eq!(run.windows().len(), n);
        assert_eq!(run.len(), n);
        for si in [0usize, 1, 32_768, 65_535, 65_536, 69_999] {
            assert_eq!(win_bits5(run.window(si)), win_bits5(&scans[si].window));
        }
        let back = run.to_scans();
        assert_eq!(back.len(), n);
        assert_eq!(
            win_bits5(&back[65_535].window),
            win_bits5(&scans[65_535].window)
        );
        assert_eq!(
            win_bits5(&back[65_536].window),
            win_bits5(&scans[65_536].window)
        );
        assert_eq!(
            win_bits5(&back[69_999].window),
            win_bits5(&scans[69_999].window)
        );
    }

    #[test]
    fn ms2_catalog_loads_windows_scans_and_rt_range_bit_identically() {
        let dir = std::env::temp_dir().join(format!("mumdia_spectra_cat_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = 1_200usize;
        let p_many = dir.join("many.parquet").to_str().unwrap().to_string();
        let p_one_idx = dir.join("one_idx.parquet").to_str().unwrap().to_string();
        let p_one_flat = dir.join("one_flat.parquet").to_str().unwrap().to_string();
        let p_list32 = dir.join("list32.parquet").to_str().unwrap().to_string();
        let p_4d_sorted = dir.join("d4_sorted.parquet").to_str().unwrap().to_string();
        write_spectra(&p_many, n, 173, true, false);
        write_spectra(&p_one_idx, n, n, true, false);
        write_spectra(&p_one_flat, n, n, false, false);
        write_spectra(&p_list32, n, 300, true, true);
        write_custom_ms2(
            &p_4d_sorted,
            &(0..n).map(|i| i as f64 * 0.25).collect::<Vec<_>>(),
            |i| {
                let slot = i % 3;
                let lo = 400.0 + ((i / 3) % 4) as f64 * 25.0;
                IsolationWindow {
                    target_mz: lo + 12.5,
                    lower_mz: lo,
                    upper_mz: lo + 25.0,
                    im_lower: Some(0.6 + slot as f32 * 0.2),
                    im_upper: Some(0.8 + slot as f32 * 0.2),
                }
            },
            (0..n).map(|i| vec![150.0 + i as f32; i % 6]).collect(),
            (0..n).map(|i| vec![5.0 + i as f32; i % 6]).collect(),
            Some(
                (0..n)
                    .map(|i| vec![0.75 + (i % 5) as f32 * 0.05; i % 6])
                    .collect(),
            ),
            200,
        );

        for p in [&p_many, &p_one_idx, &p_one_flat, &p_list32, &p_4d_sorted] {
            let full = load_ms2_run(p).unwrap();
            let full_scans = full.to_scans();
            let cat = Ms2Catalog::open(p).unwrap();
            assert_eq!(cat.len(), full.len(), "{p}");
            assert_eq!(cat.scan_indices(), full.scan_indices(), "{p}");
            assert_eq!(
                cat.rt_seconds()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                full.rt_seconds()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                "{p}"
            );
            assert_eq!(
                cat.windows().iter().map(win_bits5).collect::<Vec<_>>(),
                full.windows().iter().map(win_bits5).collect::<Vec<_>>(),
                "{p}"
            );
            assert_eq!(cat.window_ids(), full.window_ids(), "{p}");
            for fr in [0usize, 1, n / 2, n - 1] {
                let g = cat.row_group_of_file_row(fr);
                assert!(g < cat.row_group_rows().len(), "{p}");
            }

            // load_windows with duplicates and out-of-range id.
            let wids = [1u32, 3, 3, 9999];
            let sis = cat.scan_indices_for_windows(&wids);
            let want_win: Vec<Ms2Scan> = sis.iter().map(|&si| full_scans[si].clone()).collect();
            let got_win = cat.load_windows(&wids).unwrap();
            assert_ms2_run_matches_scans(&got_win, &want_win, p);

            // load_window_keys and one-shot wrapper.
            let keys: Vec<WindowKey> = [1usize, 3]
                .into_iter()
                .filter_map(|i| cat.windows().get(i).map(IsolationWindow::key))
                .collect();
            let got_keys = cat.load_window_keys(&keys).unwrap();
            let got_once = load_ms2_windows_selected(p, &keys).unwrap();
            assert_ms2_run_matches_scans(&got_keys, &want_win, p);
            assert_ms2_run_matches_scans(&got_once, &want_win, p);

            // load_scans with unsorted + duplicate indices, plus out-of-range error.
            let raw_idx = [50usize, 10, 50, 5, 999, 10];
            let want_sel: Vec<Ms2Scan> = [5usize, 10, 50, 999]
                .into_iter()
                .map(|si| full_scans[si].clone())
                .collect();
            assert_ms2_run_matches_scans(&cat.load_scans(&raw_idx).unwrap(), &want_sel, p);
            assert!(cat.load_scans(&[n]).is_err());

            // load_rt_range including inverted and NaN bounds.
            let (lo, hi) = (full.rt(100), full.rt(300));
            let want_rt: Vec<Ms2Scan> = full_scans
                .iter()
                .filter(|s| {
                    !s.rt_seconds.total_cmp(&lo).is_lt() && !s.rt_seconds.total_cmp(&hi).is_gt()
                })
                .cloned()
                .collect();
            assert_ms2_run_matches_scans(&cat.load_rt_range(lo, hi).unwrap(), &want_rt, p);
            assert!(cat.load_rt_range(hi, lo - 1.0).unwrap().is_empty());
            assert!(cat.load_rt_range(f64::NAN, hi).unwrap().is_empty());

            // load_by_scan_index.
            let wanted_ids: Vec<u32> = [0u32, 17, 42, 777, 1199, 99_999].to_vec();
            let id_set: HashSet<u32> = wanted_ids.iter().copied().collect();
            let want_ids: Vec<Ms2Scan> = full_scans
                .iter()
                .filter(|s| id_set.contains(&s.scan_index))
                .cloned()
                .collect();
            assert_ms2_run_matches_scans(
                &cat.load_by_scan_index(&wanted_ids).unwrap(),
                &want_ids,
                p,
            );
        }

        // Thinned tables must be refused by every new MS2 reader.
        let apex: std::collections::BTreeSet<u64> = [rt_of(0).to_bits()].into_iter().collect();
        thin_ms2(&p_many, &apex).unwrap();
        for err in [
            load_ms2_run(&p_many).unwrap_err(),
            Ms2Catalog::open(&p_many).err().expect("refuse thinned"),
            for_each_ms2_batch(&p_many, 100, |_| Ok(())).unwrap_err(),
        ] {
            assert!(
                format!("{err:#}").contains("was thinned by output.retain = evidence"),
                "{err:#}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn for_each_ms2_batch_streams_exact_file_order_across_batch_sizes_and_layouts() {
        let dir =
            std::env::temp_dir().join(format!("mumdia_spectra_stream_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = 1_100usize;
        let p_many = dir.join("many.parquet").to_str().unwrap().to_string();
        let p_one_idx = dir.join("one_idx.parquet").to_str().unwrap().to_string();
        let p_one_flat = dir.join("one_flat.parquet").to_str().unwrap().to_string();
        let p_list32 = dir.join("list32.parquet").to_str().unwrap().to_string();
        let p_4d = dir.join("d4.parquet").to_str().unwrap().to_string();
        write_spectra(&p_many, n, 211, true, false);
        write_spectra(&p_one_idx, n, n, true, false);
        write_spectra(&p_one_flat, n, n, false, false);
        write_spectra(&p_list32, n, 300, true, true);
        write_custom_ms2(
            &p_4d,
            &(0..n).map(rt_of).collect::<Vec<_>>(),
            |i| IsolationWindow {
                target_mz: 412.5 + (i % 5) as f64 * 25.0,
                lower_mz: 400.0 + (i % 5) as f64 * 25.0,
                upper_mz: 425.0 + (i % 5) as f64 * 25.0,
                im_lower: Some(0.7),
                im_upper: Some(1.3),
            },
            (0..n).map(|i| vec![120.0 + i as f32; i % 5]).collect(),
            (0..n).map(|i| vec![2.0 + i as f32; i % 5]).collect(),
            Some(
                (0..n)
                    .map(|i| vec![0.8 + (i % 4) as f32 * 0.1; i % 5])
                    .collect(),
            ),
            211,
        );

        for p in [&p_many, &p_one_idx, &p_one_flat, &p_list32, &p_4d] {
            let want_run = load_ms2_run(p).unwrap();
            let want_has_im = want_run.has_im();
            let want_codec = want_run.im_codec();
            let want_f32 = load_ms2(p).unwrap();
            let want_bits = full_ms2_bits(&want_run.to_scans());
            for threads in [1usize, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                for batch_scans in [1usize, 17, 211, 500, 1_000, 10_000] {
                    let mut all_scans = Vec::with_capacity(n);
                    pool.install(|| {
                        for_each_ms2_batch(p, batch_scans, |b| {
                            assert!(!b.is_empty() && b.len() <= batch_scans);
                            all_scans.extend(b.to_scans());
                            Ok(())
                        })
                    })
                    .unwrap();
                    assert_eq!(all_scans.len(), n, "{p} @ {batch_scans}/{threads}");
                    // File order check: scan_index was written as 0..n.
                    assert!(
                        all_scans
                            .iter()
                            .enumerate()
                            .all(|(i, s)| s.scan_index == i as u32),
                        "{p} file order broken @ {batch_scans}/{threads}"
                    );
                    all_scans.sort_by(|a, b| a.rt_seconds.total_cmp(&b.rt_seconds));
                    if want_has_im {
                        // Each streamed batch packs Q16 with its own batch min/max codec.
                        assert_eq!(all_scans.len(), want_f32.len());
                        for (si, (got_s, want_s)) in all_scans.iter().zip(&want_f32).enumerate() {
                            assert_eq!(got_s.scan_index, want_s.scan_index);
                            assert_eq!(got_s.rt_seconds.to_bits(), want_s.rt_seconds.to_bits());
                            assert_eq!(win_bits5(&got_s.window), win_bits5(&want_s.window));
                            assert_eq!(got_s.peaks.len(), want_s.peaks.len());
                            for (gp, wp) in got_s.peaks.iter().zip(&want_s.peaks) {
                                assert_eq!(gp.mz.to_bits(), wp.mz.to_bits());
                                assert_eq!(gp.intensity.to_bits(), wp.intensity.to_bits());
                            }
                            assert_im_q16_close(
                                got_s.im.as_deref().map(ScanIm::F32),
                                want_s.im.as_deref(),
                                want_codec,
                                &format!("{p} stream s={si} @{batch_scans}/{threads}"),
                            );
                        }
                    } else {
                        assert_eq!(
                            full_ms2_bits(&all_scans),
                            want_bits,
                            "{p} @ {batch_scans}/{threads}"
                        );
                    }
                }
            }
        }

        // Returning Err from callback stops streaming immediately.
        let mut seen = 0usize;
        let err = for_each_ms2_batch(&p_many, 211, |_| {
            seen += 1;
            if seen == 2 {
                bail!("stop early");
            }
            Ok(())
        })
        .unwrap_err();
        assert_eq!(seen, 2);
        assert!(format!("{err:#}").contains("stop early"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nearest_mz_where_and_ms1_run_peak_near_match_scan_helpers() {
        let peaks = [
            Peak {
                mz: 499.997,
                intensity: 1.0,
            },
            Peak {
                mz: 500.0005,
                intensity: 2.0,
            },
            Peak {
                mz: 500.02,
                intensity: 3.0,
            },
        ];
        let mz: Vec<f32> = peaks.iter().map(|p| p.mz).collect();
        let im = [0.92f32, 1.30, 0.92];
        let in_window = |j: usize| (im[j] - 0.92).abs() <= 0.03;
        assert_eq!(
            nearest_mz_where(&mz, 500.0, 10.0, in_window),
            nearest_peak_where(&peaks, 500.0, 10.0, in_window)
        );
        assert_eq!(
            nearest_mz_where(&mz, 500.0, 2.0, in_window),
            nearest_peak_where(&peaks, 500.0, 2.0, in_window)
        );
        let tie_peaks = [
            Peak {
                mz: 499.999,
                intensity: 1.0,
            },
            Peak {
                mz: 500.001,
                intensity: 1.0,
            },
        ];
        let tie_mz: Vec<f32> = tie_peaks.iter().map(|p| p.mz).collect();
        assert_eq!(
            nearest_mz_where(&tie_mz, 500.0, 10.0, |_| true),
            nearest_peak_where(&tie_peaks, 500.0, 10.0, |_| true)
        );

        let s4 = Ms1Scan {
            scan_index: 0,
            rt_seconds: 1.0,
            mz: vec![500.0, 500.0005, 500.001, 600.0],
            intensity: vec![1.0, 2.0, 4.0, 9.0],
            im: Some(vec![0.8, 1.0, 1.2, 0.95]),
        };
        let r4 = Ms1Run::from_scans(std::slice::from_ref(&s4));
        for near in [Some(0.97), None, Some(0.6), Some(1.1)] {
            assert_eq!(
                ms1_run_peak_near(&r4, 0, 500.0005, 10.0, near),
                ms1_peak_near(&s4, 500.0005, 10.0, near)
            );
        }
        assert_eq!(ms1_run_peak_near(&r4, 0, 700.0, 10.0, None), None);

        let s3 = Ms1Scan { im: None, ..s4 };
        let r3 = Ms1Run::from_scans(std::slice::from_ref(&s3));
        assert_eq!(
            ms1_run_peak_near(&r3, 0, 500.0005, 10.0, None),
            ms1_peak_near(&s3, 500.0005, 10.0, None)
        );
    }

    #[test]
    fn ms2_view_matches_scans_and_run_bit_for_bit() {
        let win = |lo: f64, hi: f64, target: f64, im_lo: Option<f32>, im_hi: Option<f32>| {
            IsolationWindow {
                lower_mz: lo,
                upper_mz: hi,
                target_mz: target,
                im_lower: im_lo,
                im_upper: im_hi,
            }
        };
        let assert_win_bits = |a: &IsolationWindow, b: &IsolationWindow| {
            assert_eq!(a.lower_mz.to_bits(), b.lower_mz.to_bits());
            assert_eq!(a.upper_mz.to_bits(), b.upper_mz.to_bits());
            assert_eq!(a.target_mz.to_bits(), b.target_mz.to_bits());
            assert_eq!(a.im_lower.map(f32::to_bits), b.im_lower.map(f32::to_bits));
            assert_eq!(a.im_upper.map(f32::to_bits), b.im_upper.map(f32::to_bits));
        };
        let run_codec_opt = |v: Ms2View<'_>| match v {
            Ms2View::Run(r) => r.im_codec(),
            Ms2View::Scans(_) => None,
        };
        let assert_views_equal = |v_scans: Ms2View<'_>, v_run: Ms2View<'_>| {
            assert_eq!(v_scans.len(), v_run.len());
            assert_eq!(v_scans.is_empty(), v_run.is_empty());
            assert_eq!(v_scans.has_im(), v_run.has_im());
            for si in 0..v_scans.len() {
                assert_eq!(v_scans.scan_index(si), v_run.scan_index(si));
                assert_eq!(v_scans.rt(si).to_bits(), v_run.rt(si).to_bits());
                assert_win_bits(v_scans.window(si), v_run.window(si));
                assert_eq!(v_scans.n_peaks(si), v_run.n_peaks(si));
                match (v_scans.im(si), v_run.im(si)) {
                    (None, None) => {}
                    (Some(a), Some(b)) => {
                        assert_eq!(a.len(), b.len());
                        let tol = run_codec_opt(v_run).map_or(0.0, |c| c.step() * 0.5 + 1e-6);
                        for (x, y) in a.iter().zip(b.iter()) {
                            if x.is_nan() {
                                assert!(y.is_nan());
                            } else {
                                assert!((x - y).abs() <= tol, "{x} vs {y} (tol {tol})");
                            }
                        }
                    }
                    (a, b) => panic!("im presence mismatch at scan {si}: {a:?} vs {b:?}"),
                }
                let ps = v_scans.peaks(si);
                let pr = v_run.peaks(si);
                assert_eq!(ps.len(), pr.len());
                assert_eq!(ps.is_empty(), pr.is_empty());
                assert_eq!(ps.len(), v_scans.n_peaks(si));
                for j in 0..ps.len() {
                    assert_eq!(ps.mz(j).to_bits(), pr.mz(j).to_bits());
                    assert_eq!(ps.intensity(j).to_bits(), pr.intensity(j).to_bits());
                }
                for &(target, tol) in &[(500.0, 10.0), (500.0, 1.0), (499.997, 2.0), (700.0, 10.0)]
                {
                    let hit_s = ps.nearest_peak(target, tol);
                    let hit_r = pr.nearest_peak(target, tol);
                    assert_eq!(hit_s, hit_r);
                    assert_eq!(v_scans.nearest_peak(si, target, tol), hit_s);
                    assert_eq!(v_run.nearest_peak(si, target, tol), hit_r);
                }
            }
        };

        // Empty collection via all three From impls.
        let empty_scans: Vec<Ms2Scan> = Vec::new();
        let empty_run = Ms2Run::empty();
        let v_empty_slice = Ms2View::from(empty_scans.as_slice());
        let v_empty_vec = Ms2View::from(&empty_scans);
        let v_empty_run = Ms2View::from(&empty_run);
        assert!(v_empty_slice.is_empty());
        assert_eq!(v_empty_slice.len(), 0);
        assert!(!v_empty_slice.has_im());
        assert_eq!(v_empty_slice.bytes_used(), 0);
        assert_eq!(v_empty_slice.capacity_bytes(), 0);
        assert_eq!(v_empty_vec.bytes_used(), 0);
        // `Ms2Run::empty()` stores the single CSR sentinel `[0u32]` (4 bytes).
        assert_eq!(v_empty_run.bytes_used(), empty_run.bytes_used());
        assert_eq!(v_empty_run.bytes_used(), 4);
        assert_eq!(v_empty_run.capacity_bytes(), empty_run.capacity_bytes());
        assert_eq!(v_empty_slice.scan_at_rt(10.0, 450.0), None);
        assert_eq!(v_empty_run.scan_at_rt(10.0, 450.0), None);
        assert_views_equal(v_empty_slice, v_empty_run);
        assert_views_equal(v_empty_vec, v_empty_run);

        // 3D dataset: sorted RTs with duplicates, an empty scan, and exact nearest_peak ties.
        let mut tie_peaks = vec![
            Peak {
                mz: 499.999,
                intensity: 10.0,
            },
            Peak {
                mz: 500.001,
                intensity: 20.0,
            },
        ];
        tie_peaks.reserve(4);
        let scans_3d = vec![
            Ms2Scan {
                scan_index: 10,
                rt_seconds: 10.0,
                window: win(400.0, 425.0, 412.5, None, None),
                peaks: vec![
                    Peak {
                        mz: 499.997,
                        intensity: 1.5,
                    },
                    Peak {
                        mz: 500.0005,
                        intensity: 2.5,
                    },
                    Peak {
                        mz: 500.02,
                        intensity: 3.5,
                    },
                ],
                im: None,
            },
            Ms2Scan {
                scan_index: 11,
                rt_seconds: 12.5,
                window: win(425.0, 450.0, 437.5, None, None),
                peaks: Vec::new(),
                im: None,
            },
            Ms2Scan {
                scan_index: 12,
                rt_seconds: 12.5,
                window: win(450.0, 475.0, 462.5, None, None),
                peaks: tie_peaks,
                im: None,
            },
            Ms2Scan {
                scan_index: 13,
                rt_seconds: 12.5,
                window: win(475.0, 500.0, 487.5, None, None),
                peaks: vec![Peak {
                    mz: 500.0,
                    intensity: 7.0,
                }],
                im: None,
            },
            Ms2Scan {
                scan_index: 14,
                rt_seconds: 20.0,
                window: win(400.0, 425.0, 412.5, None, None),
                peaks: vec![Peak {
                    mz: 600.25,
                    intensity: 9.0,
                }],
                im: None,
            },
        ];
        let run_3d = Ms2Run::from_scans(&scans_3d);
        let vs3 = Ms2View::from(&scans_3d);
        let vr3 = Ms2View::from(&run_3d);
        assert!(!vs3.has_im());
        assert!(!vr3.has_im());
        assert_views_equal(Ms2View::from(scans_3d.as_slice()), vr3);
        assert_views_equal(vs3, vr3);
        assert!(vs3.peaks(1).is_empty());
        assert!(vr3.peaks(1).is_empty());
        assert_eq!(vs3.nearest_peak(1, 500.0, 10.0), None);
        assert_eq!(vr3.nearest_peak(1, 500.0, 10.0), None);
        // Exact tie at 500.0 (+/- 0.001) keeps the lower index (0).
        let expected_tie = nearest_peak(&scans_3d[2].peaks, 500.0, 10.0);
        assert_eq!(expected_tie, Some(0));
        assert_eq!(vs3.nearest_peak(2, 500.0, 10.0), expected_tie);
        assert_eq!(vr3.nearest_peak(2, 500.0, 10.0), expected_tie);
        // scan_at_rt: duplicate RT covering hits, boundary hits, fallback to first, missing, past-end.
        for &(rt, pm, expected) in &[
            (10.0, 410.0, Some(0)),
            (10.0, 999.0, Some(0)),
            (12.5, 425.0, Some(1)),
            (12.5, 460.0, Some(2)),
            (12.5, 475.0, Some(2)),
            (12.5, 500.0, Some(3)),
            (12.5, 300.0, Some(1)),
            (12.5, 900.0, Some(1)),
            (5.0, 410.0, None),
            (15.0, 460.0, None),
            (25.0, 410.0, None),
        ] {
            assert_eq!(vs3.scan_at_rt(rt, pm), expected, "rt={rt} pm={pm}");
            assert_eq!(vr3.scan_at_rt(rt, pm), expected, "rt={rt} pm={pm}");
        }
        // bytes_used / capacity_bytes exact match.
        let expected_used_3d = scans_3d.len() * std::mem::size_of::<Ms2Scan>()
            + scans_3d
                .iter()
                .map(|x| x.peaks.len() * std::mem::size_of::<Peak>())
                .sum::<usize>();
        let expected_cap_3d = scans_3d.len() * std::mem::size_of::<Ms2Scan>()
            + scans_3d
                .iter()
                .map(|x| x.peaks.capacity() * std::mem::size_of::<Peak>())
                .sum::<usize>();
        assert_eq!(vs3.bytes_used(), expected_used_3d);
        assert_eq!(vs3.capacity_bytes(), expected_cap_3d);
        assert!(vs3.bytes_used() < vs3.capacity_bytes());
        assert_eq!(vr3.bytes_used(), run_3d.bytes_used());
        assert_eq!(vr3.capacity_bytes(), run_3d.capacity_bytes());

        // 4D dataset with per-peak ion mobility (including an empty scan with Some([])).
        let mut im0 = Vec::with_capacity(8);
        im0.extend_from_slice(&[0.85, 0.92, 1.15]);
        let scans_4d = vec![
            Ms2Scan {
                scan_index: 20,
                rt_seconds: 1.0,
                window: win(400.0, 450.0, 425.0, Some(0.8), Some(1.2)),
                peaks: vec![
                    Peak {
                        mz: 499.997,
                        intensity: 4.0,
                    },
                    Peak {
                        mz: 500.0005,
                        intensity: 5.0,
                    },
                    Peak {
                        mz: 500.02,
                        intensity: 6.0,
                    },
                ],
                im: Some(im0),
            },
            Ms2Scan {
                scan_index: 21,
                rt_seconds: 2.0,
                window: win(450.0, 500.0, 475.0, Some(0.9), Some(1.3)),
                peaks: Vec::new(),
                im: Some(Vec::new()),
            },
        ];
        let run_4d = Ms2Run::from_scans(&scans_4d);
        let vs4 = Ms2View::from(&scans_4d);
        let vr4 = Ms2View::from(&run_4d);
        assert!(vs4.has_im());
        assert!(vr4.has_im());
        assert_views_equal(vs4, vr4);
        assert_eq!(vr4.bytes_used(), run_4d.bytes_used());
        assert_eq!(vr4.capacity_bytes(), run_4d.capacity_bytes());
        assert!(vs4.bytes_used() < vs4.capacity_bytes());

        // Mixed 3D/4D scans report has_im() == true on both views.
        let mixed = vec![scans_3d[0].clone(), scans_4d[0].clone()];
        let mixed_run = Ms2Run::from_scans(&mixed);
        assert!(Ms2View::from(mixed.as_slice()).has_im());
        assert!(Ms2View::from(&mixed_run).has_im());

        // Exact RT bit equality: -0.0 does not match +0.0.
        let zero_scans = vec![Ms2Scan {
            scan_index: 30,
            rt_seconds: 0.0,
            window: win(400.0, 425.0, 412.5, None, None),
            peaks: Vec::new(),
            im: None,
        }];
        let zero_run = Ms2Run::from_scans(&zero_scans);
        assert_eq!(Ms2View::from(&zero_scans).scan_at_rt(0.0, 410.0), Some(0));
        assert_eq!(Ms2View::from(&zero_run).scan_at_rt(0.0, 410.0), Some(0));
        assert_eq!(Ms2View::from(&zero_scans).scan_at_rt(-0.0, 410.0), None);
        assert_eq!(Ms2View::from(&zero_run).scan_at_rt(-0.0, 410.0), None);
    }

    #[test]
    fn row_group_list_stats_matches_exact_peaks_and_im_minmax() {
        let dir =
            std::env::temp_dir().join(format!("mumdia_spectra_rgstats_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("stats.parquet").to_str().unwrap().to_string();
        let rts: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let mzs: Vec<Vec<f32>> = (0..12)
            .map(|i| (0..(i % 5)).map(|k| 100.0 + k as f32).collect())
            .collect();
        let ints: Vec<Vec<f32>> = (0..12)
            .map(|i| (0..(i % 5 + usize::from(i == 3))).map(|_| 10.0).collect())
            .collect();
        let ims: Vec<Vec<f32>> = (0..12)
            .map(|i| {
                (0..(i % 5 + usize::from(i == 3)))
                    .map(|k| 0.72 + (i as f32) * 0.04 + (k as f32) * 0.01)
                    .collect()
            })
            .collect();
        let win_fn = |_| IsolationWindow {
            target_mz: 450.0,
            lower_mz: 400.0,
            upper_mz: 500.0,
            im_lower: Some(0.6),
            im_upper: Some(1.4),
        };
        write_custom_ms2(
            &p,
            &rts,
            win_fn,
            mzs.clone(),
            ints.clone(),
            Some(ims.clone()),
            4,
        );
        let t = TableFile::open(&p).unwrap();
        let mz_s = t.row_group_list_stats("mz").unwrap();
        let im_s = t.row_group_list_stats("im").unwrap();
        assert_eq!(mz_s.len(), 3);
        assert_eq!(im_s.len(), 3);
        for g in 0..3 {
            let range = (g * 4)..((g + 1) * 4);
            let want_mz_n: u64 = mzs[range.clone()].iter().map(|v| v.len() as u64).sum();
            assert_eq!(mz_s[g].rows, 4);
            assert_eq!(mz_s[g].non_null_est(), want_mz_n);
            let mut want_lo = f32::INFINITY;
            let mut want_hi = f32::NEG_INFINITY;
            for v in &ims[range] {
                for &x in v {
                    want_lo = want_lo.min(x);
                    want_hi = want_hi.max(x);
                }
            }
            if want_lo <= want_hi {
                assert_eq!(im_s[g].min_f32.map(f32::to_bits), Some(want_lo.to_bits()));
                assert_eq!(im_s[g].max_f32.map(f32::to_bits), Some(want_hi.to_bits()));
            }
        }
        assert!(t.row_group_list_stats("no_such_col").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_ms2_run_and_ms1_run_wave_bit_identical_sorted_and_unsorted() {
        let dir = std::env::temp_dir().join(format!("mumdia_spectra_wave_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = 360usize;
        let win_fn = |i: usize| IsolationWindow {
            target_mz: 412.5 + (i % 4) as f64 * 25.0,
            lower_mz: 400.0 + (i % 4) as f64 * 25.0,
            upper_mz: 425.0 + (i % 4) as f64 * 25.0,
            im_lower: Some(0.7),
            im_upper: Some(1.3),
        };
        let mzs: Vec<Vec<f32>> = (0..n)
            .map(|i| (0..(i % 7)).map(|k| 200.0 + i as f32 + k as f32).collect())
            .collect();
        let ints: Vec<Vec<f32>> = (0..n)
            .map(|i| (0..(i % 7)).map(|k| 5.0 + k as f32).collect())
            .collect();
        let ims: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                (0..(i % 7))
                    .map(|k| {
                        if i == 17 && k == 0 {
                            f32::NAN
                        } else {
                            0.72 + (i % 19) as f32 * 0.02 + k as f32 * 0.003
                        }
                    })
                    .collect()
            })
            .collect();
        let sorted_rts: Vec<f64> = (0..n).map(|i| (i / 2) as f64 * 0.5).collect();
        let unsorted_rts: Vec<f64> = (0..n).map(rt_of).collect();
        for (name, rts, with_im) in [
            ("sorted_3d", sorted_rts.clone(), false),
            ("sorted_4d", sorted_rts, true),
            ("unsorted_3d", unsorted_rts.clone(), false),
            ("unsorted_4d", unsorted_rts.clone(), true),
        ] {
            let p = dir
                .join(format!("{name}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            write_custom_ms2(
                &p,
                &rts,
                win_fn,
                mzs.clone(),
                ints.clone(),
                with_im.then(|| ims.clone()),
                45,
            );
            let r2_1pass = load_ms2_run_with_threshold(&p, 256, usize::MAX).unwrap();
            let r2_2pass = load_ms2_run_with_threshold(&p, 256, 0).unwrap();
            assert_ms2_runs_bit_identical(&r2_1pass, &r2_2pass, &format!("{name} ms2 1p vs 2p"));

            let r1_1pass = load_ms1_run_with_threshold(&p, 256, usize::MAX).unwrap();
            let r1_2pass = load_ms1_run_with_threshold(&p, 256, 0).unwrap();
            assert_ms1_runs_bit_identical(&r1_1pass, &r1_2pass, &format!("{name} ms1 1p vs 2p"));

            let full_ms2 = load_ms2(&p).unwrap();
            assert_ms2_run_matches_scans(&r2_2pass, &full_ms2, &format!("{name} ms2 vs legacy"));
            let full_ms1 = load_ms1(&p).unwrap();
            assert_ms1_run_matches_scans(&r1_2pass, &full_ms1, &format!("{name} ms1 vs legacy"));
        }
        // Forced 2-pass atomic scatter with ±Inf fallback to PeakIm::F32.
        let p_inf = dir
            .join("unsorted_inf.parquet")
            .to_str()
            .unwrap()
            .to_string();
        let mut ims_inf = ims.clone();
        ims_inf[5].push(f32::INFINITY);
        let mut mzs_inf = mzs.clone();
        let mut ints_inf = ints.clone();
        mzs_inf[5].push(999.0);
        ints_inf[5].push(1.0);
        write_custom_ms2(
            &p_inf,
            &unsorted_rts,
            win_fn,
            mzs_inf,
            ints_inf,
            Some(ims_inf),
            45,
        );
        let r_inf_1 = load_ms2_run_with_threshold(&p_inf, 256, usize::MAX).unwrap();
        let r_inf_2 = load_ms2_run_with_threshold(&p_inf, 256, 0).unwrap();
        assert!(r_inf_1.im_codec().is_none(), "±Inf promotes to F32");
        assert!(r_inf_2.im_codec().is_none(), "2-pass ±Inf promotes to F32");
        assert_ms2_runs_bit_identical(&r_inf_1, &r_inf_2, "unsorted_inf 1p vs 2p");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ms2_catalog_load_scans_gapped_rgs_bounded_and_bit_identical() {
        let dir =
            std::env::temp_dir().join(format!("mumdia_spectra_gapcat_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = 400usize;
        let win_fn = |i: usize| IsolationWindow {
            target_mz: 412.5 + (i % 4) as f64 * 25.0,
            lower_mz: 400.0 + (i % 4) as f64 * 25.0,
            upper_mz: 425.0 + (i % 4) as f64 * 25.0,
            im_lower: Some(0.65),
            im_upper: Some(1.35),
        };
        let mzs: Vec<Vec<f32>> = (0..n)
            .map(|i| (0..(i % 8)).map(|k| 150.0 + i as f32 + k as f32).collect())
            .collect();
        let ints: Vec<Vec<f32>> = (0..n)
            .map(|i| (0..(i % 8)).map(|k| 2.0 + k as f32).collect())
            .collect();
        let ims: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                (0..(i % 8))
                    .map(|k| 0.70 + (i % 25) as f32 * 0.02 + k as f32 * 0.002)
                    .collect()
            })
            .collect();
        for (name, rts) in [
            ("sorted", (0..n).map(|i| i as f64 * 0.5).collect::<Vec<_>>()),
            ("unsorted", (0..n).map(rt_of).collect::<Vec<_>>()),
        ] {
            let p = dir
                .join(format!("{name}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            write_custom_ms2(
                &p,
                &rts,
                win_fn,
                mzs.clone(),
                ints.clone(),
                Some(ims.clone()),
                40,
            );
            let cat = Ms2Catalog::open(&p).unwrap();
            // Select from non-adjacent row groups (0, 2, 5, 9).
            let mut sis: Vec<usize> = (0..n)
                .filter(|&si| {
                    let g = cat.row_group_of_file_row(cat.file_row(si) as usize);
                    matches!(g, 0 | 2 | 5 | 9) && si % 3 == 0
                })
                .collect();
            assert!(!sis.is_empty());
            sis.reverse();
            let got_default = cat.load_scans(&sis).unwrap();
            let got_waved_1p = cat
                .load_scans_with_threshold(&sis, 128, usize::MAX)
                .unwrap();
            let got_waved_2p = cat.load_scans_with_threshold(&sis, 128, 0).unwrap();
            assert_ms2_runs_bit_identical(
                &got_default,
                &got_waved_1p,
                &format!("{name} default vs 1p"),
            );
            assert_ms2_runs_bit_identical(
                &got_default,
                &got_waved_2p,
                &format!("{name} default vs 2p"),
            );
            assert_eq!(got_default.im_codec(), Some(cat.im_codec()));
            assert!(cat.est_scan_peaks(0) > 0);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn im_codec_roundtrip_nan_constant_inf_and_fallback() {
        // Normal roundtrip and exact NaN.
        let codec = ImCodec::from_range(0.6, 1.4).unwrap();
        assert_eq!(codec.try_encode(f32::NAN), Some(IM_Q16_NAN));
        assert!(codec.decode(IM_Q16_NAN).is_nan());
        assert_eq!(codec.try_encode(f32::INFINITY), None);
        assert_eq!(codec.try_encode(f32::NEG_INFINITY), None);
        assert_eq!(codec.try_encode(0.59), None);
        assert_eq!(codec.try_encode(1.41), None);
        let tol = codec.step() * 0.5 + 1e-6;
        for &v in &[0.6_f32, 0.75, 0.9999, 1.2345, 1.4] {
            let q = codec.try_encode(v).unwrap();
            let d = codec.decode(q);
            assert!((d - v).abs() <= tol, "{v} -> {q} -> {d} (tol {tol})");
        }
        // Constant range.
        let c0 = ImCodec::from_range(0.95, 0.95).unwrap();
        assert_eq!(c0.step(), 0.0);
        assert_eq!(c0.try_encode(0.95), Some(0));
        assert_eq!(c0.decode(0).to_bits(), 0.95_f32.to_bits());
        assert!(c0.decode(c0.try_encode(f32::NAN).unwrap()).is_nan());
        assert_eq!(c0.try_encode(0.96), None);
        // Invalid ranges rejected.
        assert!(ImCodec::from_range(1.2, 0.8).is_none());
        assert!(ImCodec::from_range(f32::NAN, 1.0).is_none());
        assert!(ImCodec::from_range(0.0, f32::INFINITY).is_none());
        // Missing-footer fallback range promotes automatically when value exceeds [0, 3].
        let mut buf = PeakIm::empty_q16(ImCodec::FALLBACK_RANGE);
        buf.extend_wave(
            WaveImBuf::Q16(vec![ImCodec::FALLBACK_RANGE.try_encode(1.0).unwrap()]),
            ImCodec::FALLBACK_RANGE,
        );
        let mut w = WaveImBuf::new(true, 2);
        w.extend_f32(&[3.5, f32::NAN], ImCodec::FALLBACK_RANGE);
        buf.extend_wave(w, ImCodec::FALLBACK_RANGE);
        assert!(buf.codec().is_none(), "out-of-range promotes to F32");
        assert_eq!(buf.bytes_used(), 3 * 4);
        let view = buf.slice_view(0..3);
        assert_eq!(view.get(1).to_bits(), 3.5_f32.to_bits());
        assert!(view.get(2).is_nan());
    }

    #[test]
    fn ms2_run_4d_q16_bytes_used_and_catalog_codec_consistency() {
        let dir =
            std::env::temp_dir().join(format!("mumdia_spectra_q16cat_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("d4.parquet").to_str().unwrap().to_string();
        let n = 100usize;
        let rts: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let mzs: Vec<Vec<f32>> = (0..n).map(|i| vec![200.0 + i as f32; 4]).collect();
        let ints: Vec<Vec<f32>> = vec![vec![10.0; 4]; n];
        // Distinct IM ranges per row group: RG 0 in [0.6, 0.8], RG 1 in [1.2, 1.5].
        let ims: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                if i < 50 {
                    vec![0.6, 0.65, 0.7, 0.8]
                } else {
                    vec![1.2, 1.3, 1.4, 1.5]
                }
            })
            .collect();
        let win_fn = |_| IsolationWindow {
            target_mz: 450.0,
            lower_mz: 400.0,
            upper_mz: 500.0,
            im_lower: Some(0.6),
            im_upper: Some(1.5),
        };
        write_custom_ms2(&p, &rts, win_fn, mzs, ints, Some(ims), 50);
        let full = load_ms2_run(&p).unwrap();
        let cat = Ms2Catalog::open(&p).unwrap();
        let c0 = cat.load_scans(&(0..50).collect::<Vec<_>>()).unwrap();
        let c1 = cat.load_scans(&(50..100).collect::<Vec<_>>()).unwrap();
        assert_eq!(full.im_bytes(), full.total_peaks() * 2);
        assert_eq!(c0.im_bytes(), c0.total_peaks() * 2);
        assert_eq!(c1.im_bytes(), c1.total_peaks() * 2);
        assert_eq!(full.im_codec(), Some(cat.im_codec()));
        assert_eq!(c0.im_codec(), Some(cat.im_codec()));
        assert_eq!(c1.im_codec(), Some(cat.im_codec()));
        let full_c0: Vec<u32> = (0..50)
            .flat_map(|si| {
                full.im(si)
                    .unwrap()
                    .iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            })
            .collect();
        let got_c0: Vec<u32> = (0..50)
            .flat_map(|si| {
                c0.im(si)
                    .unwrap()
                    .iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(got_c0, full_c0);
        let full_c1: Vec<u32> = (50..100)
            .flat_map(|si| {
                full.im(si)
                    .unwrap()
                    .iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            })
            .collect();
        let got_c1: Vec<u32> = (0..50)
            .flat_map(|si| {
                c1.im(si)
                    .unwrap()
                    .iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(got_c1, full_c1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn zts10_table_batch_rows_and_legacy_loaders_bit_identical() {
        assert_eq!(dynamic_batch_rows(0, 100), SCAN_BATCH_ROWS);
        assert_eq!(dynamic_batch_rows(2_000 * 100, 100), 1_000);
        assert_eq!(dynamic_batch_rows(10_000 * 100, 100), 200);
        assert_eq!(dynamic_batch_rows(100_000 * 100, 100), 20);
        assert_eq!(dynamic_batch_rows(125_000 * 100, 100), 16);
        assert_eq!(dynamic_batch_rows(2_000_000 * 100, 100), 16);

        let dir = std::env::temp_dir().join(format!("mumdia_spectra_zts10_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let p_empty = dir.join("empty.parquet").to_str().unwrap().to_string();
        write_table(
            &p_empty,
            vec![
                Col::U32("scan_index".into(), Vec::new()),
                Col::F64("rt_seconds".into(), Vec::new()),
                Col::LargeListF32("mz".into(), Vec::new()),
                Col::LargeListF32("intensity".into(), Vec::new()),
            ],
        )
        .unwrap();
        assert_eq!(table_batch_rows(&TableFile::open(&p_empty).unwrap()), 1024);

        let p_sparse = dir.join("sparse.parquet").to_str().unwrap().to_string();
        write_table(
            &p_sparse,
            vec![
                Col::U32("scan_index".into(), (0..10).collect()),
                Col::F64("rt_seconds".into(), (0..10).map(|i| i as f64).collect()),
                Col::LargeListF32("mz".into(), vec![vec![100.0; 5]; 10]),
                Col::LargeListF32("intensity".into(), vec![vec![10.0; 5]; 10]),
            ],
        )
        .unwrap();
        assert_eq!(table_batch_rows(&TableFile::open(&p_sparse).unwrap()), 1024);

        let p_2k = dir.join("p2k.parquet").to_str().unwrap().to_string();
        write_table(
            &p_2k,
            vec![
                Col::U32("scan_index".into(), (0..4).collect()),
                Col::F64("rt_seconds".into(), (0..4).map(|i| i as f64).collect()),
                Col::LargeListF32("mz".into(), vec![vec![200.0; 2_000]; 4]),
                Col::LargeListF32("intensity".into(), vec![vec![5.0; 2_000]; 4]),
            ],
        )
        .unwrap();
        assert_eq!(table_batch_rows(&TableFile::open(&p_2k).unwrap()), 1_000);

        let p_nomz = dir.join("nomz.parquet").to_str().unwrap().to_string();
        write_table(&p_nomz, vec![Col::U32("scan_index".into(), vec![0, 1])]).unwrap();
        assert_eq!(
            table_batch_rows(&TableFile::open(&p_nomz).unwrap()),
            SCAN_BATCH_ROWS
        );

        // Skewed multi-RG (parts > 1) and single-RG (parts == 1) across 3D and 4D layouts.
        let n = 64usize;
        let rts: Vec<f64> = (0..n).map(|i| i as f64 * 0.25).collect();
        let peak_len = |i: usize| match i / 16 {
            0 => 5,
            1 => 50,
            2 => 0,
            _ => 150,
        };
        let mzs: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                (0..peak_len(i))
                    .map(|k| 100.0 + i as f32 + k as f32 * 0.5)
                    .collect()
            })
            .collect();
        let ints: Vec<Vec<f32>> = (0..n)
            .map(|i| (0..peak_len(i)).map(|k| 1.0 + k as f32).collect())
            .collect();
        let ims: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                (0..peak_len(i))
                    .map(|k| 0.70 + (k % 20) as f32 * 0.02 + (i % 5) as f32 * 0.005)
                    .collect()
            })
            .collect();
        let win_fn = |i: usize| IsolationWindow {
            target_mz: 412.5 + (i % 4) as f64 * 25.0,
            lower_mz: 400.0 + (i % 4) as f64 * 25.0,
            upper_mz: 425.0 + (i % 4) as f64 * 25.0,
            im_lower: None,
            im_upper: None,
        };
        for (name, with_im, rg) in [
            ("3d_multi", false, 16),
            ("3d_single", false, 64),
            ("4d_multi", true, 16),
            ("4d_single", true, 64),
        ] {
            let p = dir
                .join(format!("{name}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            write_custom_ms2(
                &p,
                &rts,
                win_fn,
                mzs.clone(),
                ints.clone(),
                with_im.then(|| ims.clone()),
                rg,
            );
            let want2 = load_ms2(&p).unwrap();
            let got2 = load_ms2_run(&p).unwrap();
            assert_ms2_run_matches_scans(&got2, &want2, name);
            let want1 = load_ms1(&p).unwrap();
            let got1 = load_ms1_run(&p).unwrap();
            assert_ms1_run_matches_scans(&got1, &want1, name);

            for batch_scans in [32usize, 8usize] {
                let mut streamed = Vec::new();
                for_each_ms2_batch(&p, batch_scans, |b| {
                    streamed.extend(b.to_scans());
                    Ok(())
                })
                .unwrap();
                assert_eq!(streamed.len(), want2.len(), "{name} bs={batch_scans}");
                for (si, (g, w)) in streamed.iter().zip(&want2).enumerate() {
                    assert_eq!(g.scan_index, w.scan_index, "{name} bs={batch_scans} s={si}");
                    assert_eq!(
                        g.rt_seconds.to_bits(),
                        w.rt_seconds.to_bits(),
                        "{name} bs={batch_scans} rt s={si}"
                    );
                    assert_eq!(
                        g.peaks.iter().map(|pk| pk.mz.to_bits()).collect::<Vec<_>>(),
                        w.peaks.iter().map(|pk| pk.mz.to_bits()).collect::<Vec<_>>(),
                        "{name} bs={batch_scans} mz s={si}"
                    );
                    assert_eq!(
                        g.peaks
                            .iter()
                            .map(|pk| pk.intensity.to_bits())
                            .collect::<Vec<_>>(),
                        w.peaks
                            .iter()
                            .map(|pk| pk.intensity.to_bits())
                            .collect::<Vec<_>>(),
                        "{name} bs={batch_scans} int s={si}"
                    );
                    if with_im {
                        let gi = g.im.as_deref().map(ScanIm::F32);
                        assert_im_q16_close(
                            gi,
                            w.im.as_deref(),
                            got2.im_codec(),
                            &format!("{name} bs={batch_scans} im s={si}"),
                        );
                    }
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn zts14_ppm_f32_bounds_and_nearest_peaks_sorted_exact_parity() {
        let ref_nearest_by =
            |mz: &[f32], target: f64, tol_ppm: f64, keep: &dyn Fn(usize) -> bool| {
                let (lo, hi) = mumdia_core::constants::ppm_bounds(target, tol_ppm);
                let mut j = mz.partition_point(|&m| (m as f64) < lo);
                let (mut best_d, mut best) = (f64::MAX, None);
                while j < mz.len() && (mz[j] as f64) <= hi {
                    let d = (mz[j] as f64 - target).abs();
                    if d < best_d && keep(j) {
                        best_d = d;
                        best = Some(j);
                    }
                    j += 1;
                }
                best
            };
        let ref_ms1_near = |mz: &[f32],
                            intensity: &[f32],
                            im: &[f32],
                            target: f64,
                            tol_ppm: f64,
                            near: Option<f64>| {
            let (lo, hi) = mumdia_core::constants::ppm_bounds(target, tol_ppm);
            let mut i = mz.partition_point(|&m| (m as f64) < lo);
            let mut best: Option<(f64, usize)> = None;
            while i < mz.len() && (mz[i] as f64) <= hi {
                let cost = match near {
                    Some(n) => (im[i] as f64 - n).abs(),
                    None => -(intensity[i] as f64),
                };
                if best.is_none_or(|(bc, _)| cost < bc) {
                    best = Some((cost, i));
                }
                i += 1;
            }
            best.map(|b| b.1)
        };

        // Direct discrete-bound equivalence over awkward f32 values.
        let sub_pos = f32::from_bits(1);
        let sub_neg = -sub_pos;
        let probe_mzs = [
            f32::NEG_INFINITY,
            f32::MIN,
            -500.0,
            sub_neg,
            -0.0,
            0.0,
            sub_pos,
            100.0,
            500.0_f32.next_down(),
            500.0,
            500.0_f32.next_up(),
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ];
        for &(target, tol) in &[
            (500.0, 20.0),
            (500.0, 0.0),
            (500.0, 1e-12),
            (500.0, -5.0),
            (0.0, 10.0),
            (-0.0, 10.0),
            (sub_pos as f64, 5.0),
            (sub_neg as f64, 5.0),
            (f32::MIN as f64, 1.0),
            (f32::MAX as f64, 1.0),
            (f64::INFINITY, 1.0),
            (f64::NEG_INFINITY, 1.0),
            (f64::NAN, 10.0),
            (500.0, f64::NAN),
        ] {
            let (lo, hi) = mumdia_core::constants::ppm_bounds(target, tol);
            let (lo_f, hi_f) = ppm_f32_bounds(target, tol);
            for &m in &probe_mzs {
                assert_eq!(
                    m < lo_f,
                    (m as f64) < lo,
                    "lo mismatch target={target} tol={tol} m={m:?}"
                );
                assert_eq!(
                    m <= hi_f,
                    (m as f64) <= hi,
                    "hi mismatch target={target} tol={tol} m={m:?}"
                );
            }
        }

        // Exact parity on boundary, tie-breaking, subnormal, signed-zero, Inf, and NaN cases.
        let target = 500.0_f64;
        let (lo_f, hi_f) = ppm_f32_bounds(target, 20.0);
        let mut mz = vec![
            f32::NEG_INFINITY,
            f32::MIN,
            sub_neg,
            -0.0,
            0.0,
            sub_pos,
            lo_f.next_down(),
            lo_f,
            lo_f.next_up(),
            500.0_f32.next_down(),
            500.0,
            500.0, // tie keeps lower index
            500.0_f32.next_up(),
            hi_f.next_down(),
            hi_f,
            hi_f.next_up(),
            f32::MAX,
            f32::INFINITY,
        ];
        mz.sort_by(|a, b| a.total_cmp(b));
        let intensity: Vec<f32> = (0..mz.len()).map(|i| (i * 7 % 19) as f32 + 1.0).collect();
        let im: Vec<f32> = (0..mz.len()).map(|i| 0.6 + i as f32 * 0.05).collect();
        let peaks: Vec<Peak> = mz
            .iter()
            .zip(&intensity)
            .map(|(&m, &int)| Peak {
                mz: m,
                intensity: int,
            })
            .collect();
        let odd_only = |i: usize| i % 2 == 1;
        for &(tgt, tol) in &[
            (500.0, 20.0),
            (500.0, 0.0),
            (500.0, 1e-12),
            (500.0, -10.0),
            (lo_f as f64, 0.0),
            (hi_f as f64, 0.0),
            (0.0, 5.0),
            (-0.0, 5.0),
            (sub_pos as f64, 0.0),
            (f32::MIN as f64, 1.0),
            (f32::MAX as f64, 1.0),
            (f64::INFINITY, 1.0),
            (f64::NEG_INFINITY, 1.0),
            (f64::NAN, 10.0),
        ] {
            let want_all = ref_nearest_by(&mz, tgt, tol, &|_| true);
            let want_odd = ref_nearest_by(&mz, tgt, tol, &odd_only);
            assert_eq!(nearest_mz(&mz, tgt, tol), want_all);
            assert_eq!(nearest_peak(&peaks, tgt, tol), want_all);
            assert_eq!(nearest_mz_where(&mz, tgt, tol, odd_only), want_odd);
            assert_eq!(nearest_peak_where(&peaks, tgt, tol, odd_only), want_odd);
            for near in [None, Some(0.95)] {
                let want_ms1 = ref_ms1_near(&mz, &intensity, &im, tgt, tol, near);
                let got_ms1 =
                    ms1_peak_near_slices(&mz, &intensity, Some(ScanIm::F32(&im)), tgt, tol, near);
                assert_eq!(
                    got_ms1, want_ms1,
                    "ms1_peak_near_slices tgt={tgt} tol={tol} near={near:?}"
                );
            }
        }
        // Explicitly assert target = +inf, tol = 1.0 (lo = NaN, hi = +inf) picks max intensity.
        let max_int_idx = intensity
            .iter()
            .enumerate()
            .fold((f64::MAX, 0usize), |(bc, bi), (i, &v)| {
                let c = -(v as f64);
                if c < bc {
                    (c, i)
                } else {
                    (bc, bi)
                }
            })
            .1;
        assert_eq!(
            ms1_peak_near_slices(
                &mz,
                &intensity,
                Some(ScanIm::F32(&im)),
                f64::INFINITY,
                1.0,
                None,
            ),
            Some(max_int_idx)
        );

        // nearest_peaks_sorted: sorted disjoint, overlapping windows, unsorted fallback,
        // NaN lo_f32 reset, empty mz, and empty queries.
        let smz: Vec<f32> = vec![100.0, 200.0, 200.002, 200.004, 350.0, 500.0, 500.005, 800.0];
        let spec_sorted: Vec<(f64, f64)> = vec![
            (100.0, 10.0),
            (200.001, 20.0), // overlaps next window on 200.002
            (200.0025, 20.0),
            (200.003, 5.0),
            (350.0, 10.0),
            (500.002, 30.0), // overlaps next window
            (500.004, 30.0),
            (800.0, 10.0),
        ];
        let q_sorted: Vec<(f32, f32, f64)> = spec_sorted
            .iter()
            .map(|&(t, tol)| {
                let (lo, hi) = ppm_f32_bounds(t, tol);
                (lo, hi, t)
            })
            .collect();
        let mut out_sorted = vec![None; q_sorted.len()];
        nearest_peaks_sorted(&smz, &q_sorted, &mut out_sorted);
        for (i, &(t, tol)) in spec_sorted.iter().enumerate() {
            assert_eq!(out_sorted[i], nearest_mz(&smz, t, tol), "sorted q={i}");
        }

        let spec_unsorted: Vec<(f64, f64)> = vec![
            (800.0, 10.0),
            (200.001, 20.0),
            (f64::INFINITY, 1.0), // lo = NaN, hi = +inf (resets cursor)
            (200.0025, 20.0),
            (500.002, -1.0), // empty window lo > hi
            (100.0, 10.0),
            (f64::NAN, 10.0), // NaN hi
            (500.004, 30.0),
        ];
        let q_unsorted: Vec<(f32, f32, f64)> = spec_unsorted
            .iter()
            .map(|&(t, tol)| {
                let (lo, hi) = ppm_f32_bounds(t, tol);
                (lo, hi, t)
            })
            .collect();
        let mut out_unsorted = vec![None; q_unsorted.len()];
        nearest_peaks_sorted(&smz, &q_unsorted, &mut out_unsorted);
        for (i, &(t, tol)) in spec_unsorted.iter().enumerate() {
            assert_eq!(
                out_unsorted[i],
                nearest_mz(&smz, t, tol),
                "unsorted q={i} t={t} tol={tol}"
            );
        }

        let mut out_empty_mz = vec![Some(0); q_sorted.len()];
        nearest_peaks_sorted(&[], &q_sorted, &mut out_empty_mz);
        assert!(out_empty_mz.iter().all(Option::is_none));
        let mut out_empty_q: Vec<Option<usize>> = Vec::new();
        nearest_peaks_sorted(&smz, &[], &mut out_empty_q);
        assert!(out_empty_q.is_empty());
    }

    #[test]
    fn zts15_thin_ms2_selective_skip_null_lists_and_null_items() {
        use arrow::array::{
            Float32Array, Float32Builder, Float64Array, GenericListArray, LargeListBuilder,
            ListBuilder, OffsetSizeTrait, UInt32Array,
        };
        use arrow::datatypes::{Field, Schema};
        use mumdia_io::table::BatchWriter;

        let dir = std::env::temp_dir().join(format!("mumdia_spectra_zts15_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        fn build_list_opt(
            rows: &[Option<Vec<Option<f32>>>],
            large: bool,
        ) -> arrow::array::ArrayRef {
            if large {
                let mut b = LargeListBuilder::new(Float32Builder::new());
                for r in rows {
                    match r {
                        None => b.append(false),
                        Some(vs) => {
                            for v in vs {
                                match v {
                                    None => b.values().append_null(),
                                    Some(x) => b.values().append_value(*x),
                                }
                            }
                            b.append(true);
                        }
                    }
                }
                std::sync::Arc::new(b.finish())
            } else {
                let mut b = ListBuilder::new(Float32Builder::new());
                for r in rows {
                    match r {
                        None => b.append(false),
                        Some(vs) => {
                            for v in vs {
                                match v {
                                    None => b.values().append_null(),
                                    Some(x) => b.values().append_value(*x),
                                }
                            }
                            b.append(true);
                        }
                    }
                }
                std::sync::Arc::new(b.finish())
            }
        }

        fn read_list_opt<O: OffsetSizeTrait>(
            col: &arrow::array::ArrayRef,
        ) -> Vec<Option<Vec<Option<u32>>>> {
            let l = col.as_any().downcast_ref::<GenericListArray<O>>().unwrap();
            let mut out = Vec::with_capacity(l.len());
            for i in 0..l.len() {
                if l.is_null(i) {
                    out.push(None);
                } else {
                    let v = l.value(i);
                    let fa = v.as_any().downcast_ref::<Float32Array>().unwrap();
                    let row = (0..fa.len())
                        .map(|j| {
                            if fa.is_null(j) {
                                None
                            } else {
                                Some(fa.value(j).to_bits())
                            }
                        })
                        .collect();
                    out.push(Some(row));
                }
            }
            out
        }

        fn read_all_lists(path: &str, name: &str, large: bool) -> Vec<Option<Vec<Option<u32>>>> {
            let t = TableFile::open(path).unwrap();
            let mut out = Vec::with_capacity(t.nrows);
            t.for_each_batch(Some(&[name]), 1024, |b| {
                if large {
                    out.extend(read_list_opt::<i64>(b.column(0)));
                } else {
                    out.extend(read_list_opt::<i32>(b.column(0)));
                }
                Ok(())
            })
            .unwrap();
            out
        }

        // 1) Multi-RG fixture: RG 0 = 0 kept (Subcase 2A), RG 1 = partial across pages
        // (Subcase 2B), RG 2 = 100% kept (Subcase 2C), with null list rows and empty lists.
        for large in [false, true] {
            let p = dir
                .join(format!("multi_rg_{large}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            let n = 192usize; // 3 RGs of 64 rows
            let scan_idx: Vec<u32> = (0..n as u32).collect();
            let rt: Vec<f64> = (0..n).map(|i| i as f64 * 0.5 + 1.0).collect();
            let keep_row = |i: usize| -> bool {
                if i < 64 {
                    false // RG 0: 0 kept
                } else if i < 128 {
                    matches!(i - 64, 1 | 2 | 17 | 40 | 41 | 42 | 60)
                } else {
                    true // RG 2: 100% kept
                }
            };
            let make_rows = |offset: f32| -> Vec<Option<Vec<Option<f32>>>> {
                (0..n)
                    .map(|i| match i {
                        // Dropped null list row -> must become valid [].
                        10 | 70 => None,
                        // Kept null list row -> must remain null.
                        65 | 130 => None,
                        // Kept empty list row and dropped empty list row -> valid [].
                        66 | 80 | 131 => Some(Vec::new()),
                        // Large rows in RG 1 to span multiple data pages.
                        _ if (64..128).contains(&i) && (i - 64) % 4 == 0 => Some(
                            (0..20_000)
                                .map(|k| Some(offset + i as f32 + k as f32 * 0.01))
                                .collect(),
                        ),
                        _ => Some(
                            (0..(i % 5 + 1))
                                .map(|k| Some(offset + i as f32 + k as f32))
                                .collect(),
                        ),
                    })
                    .collect()
            };
            let mz_rows = make_rows(100.0);
            let int_rows = make_rows(10.0);
            let im_rows = make_rows(0.7);
            let mz_arr = build_list_opt(&mz_rows, large);
            let int_arr = build_list_opt(&int_rows, large);
            let mut fields = vec![
                Field::new("scan_index", DataType::UInt32, false),
                Field::new("rt_seconds", DataType::Float64, false),
                Field::new("mz", mz_arr.data_type().clone(), true),
                Field::new("intensity", int_arr.data_type().clone(), true),
            ];
            let mut cols: Vec<arrow::array::ArrayRef> = vec![
                std::sync::Arc::new(UInt32Array::from(scan_idx.clone())),
                std::sync::Arc::new(Float64Array::from(rt.clone())),
                mz_arr,
                int_arr,
            ];
            if large {
                let im_arr = build_list_opt(&im_rows, true);
                fields.push(Field::new("im", im_arr.data_type().clone(), true));
                cols.push(im_arr);
            }
            let schema = std::sync::Arc::new(Schema::new(fields));
            let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
            let mut w = BatchWriter::with_row_group_rows(&p, schema.clone(), 64).unwrap();
            w.write(&batch).unwrap();
            w.close().unwrap();

            let before = TableFile::open(&p).unwrap();
            assert_eq!(before.row_group_rows(), vec![64, 64, 64]);
            let want_peaks_before: u64 = mz_rows
                .iter()
                .map(|r| r.as_ref().map_or(0, |v| v.len() as u64))
                .sum();
            let want_peaks_after: u64 = mz_rows
                .iter()
                .enumerate()
                .filter(|(i, _)| keep_row(*i))
                .map(|(_, r)| r.as_ref().map_or(0, |v| v.len() as u64))
                .sum();
            let want_scans_kept: u64 = (0..n).filter(|&i| keep_row(i)).count() as u64;
            let mut apex_unsorted: Vec<u64> = (0..n)
                .filter(|&i| keep_row(i))
                .map(|i| rt[i].to_bits())
                .collect();
            apex_unsorted.push(apex_unsorted[0]); // duplicate
            apex_unsorted.push(99999.0_f64.to_bits()); // unmatched
            apex_unsorted.reverse();

            let st = thin_ms2_sorted(&p, &apex_unsorted).unwrap();
            assert_eq!(
                st,
                Thinned {
                    scans: n as u64,
                    scans_kept: want_scans_kept,
                    peaks_before: want_peaks_before,
                    peaks_after: want_peaks_after,
                    apex_unmatched: 1,
                },
                "large={large}"
            );
            let after = TableFile::open(&p).unwrap();
            assert_eq!(after.schema.fields(), before.schema.fields());
            assert_eq!(after.row_group_rows(), vec![64, 64, 64]);
            assert_eq!(
                after.metadata_value(THINNED_KEY).as_deref(),
                Some(THINNED_APEX_SCANS)
            );
            assert_eq!(after.u32("scan_index").unwrap(), scan_idx);
            assert_eq!(
                after
                    .f64("rt_seconds")
                    .unwrap()
                    .into_iter()
                    .map(f64::to_bits)
                    .collect::<Vec<_>>(),
                rt.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            let check_list = |name: &str, src: &[Option<Vec<Option<f32>>>]| {
                let got = read_all_lists(&p, name, large);
                assert_eq!(got.len(), n);
                for i in 0..n {
                    let want = if !keep_row(i) {
                        Some(Vec::new())
                    } else {
                        src[i]
                            .as_ref()
                            .map(|vs| vs.iter().map(|v| v.map(f32::to_bits)).collect::<Vec<_>>())
                    };
                    assert_eq!(got[i], want, "large={large} col={name} row={i}");
                }
            };
            check_list("mz", &mz_rows);
            check_list("intensity", &int_rows);
            if large {
                check_list("im", &im_rows);
            }
        }

        // 2) Null f32 items inside kept lists (Subcase 2B scatter_kept_list + Subcase 2C thin_list
        // MutableArrayData fallbacks).
        let p_null_item = dir.join("null_item.parquet").to_str().unwrap().to_string();
        let ni_rt = vec![1.0, 2.0, 3.0, 4.0];
        let ni_mz = vec![
            Some(vec![Some(1.0), None, Some(2.0)]), // RG 0 kept (Subcase 2B)
            Some(vec![Some(3.0)]),                  // RG 0 dropped
            Some(vec![Some(4.0), None, Some(5.0)]), // RG 1 kept (Subcase 2C)
            Some(vec![Some(6.0)]),                  // RG 1 kept
        ];
        let ni_int = vec![
            Some(vec![Some(10.0), Some(20.0), Some(30.0)]),
            Some(vec![Some(40.0)]),
            Some(vec![Some(50.0), None, Some(60.0)]),
            Some(vec![Some(70.0)]),
        ];
        let mz_arr = build_list_opt(&ni_mz, true);
        let int_arr = build_list_opt(&ni_int, true);
        let ni_schema = std::sync::Arc::new(Schema::new(vec![
            Field::new("scan_index", DataType::UInt32, false),
            Field::new("rt_seconds", DataType::Float64, false),
            Field::new("mz", mz_arr.data_type().clone(), true),
            Field::new("intensity", int_arr.data_type().clone(), true),
        ]));
        let ni_batch = RecordBatch::try_new(
            ni_schema.clone(),
            vec![
                std::sync::Arc::new(UInt32Array::from(vec![0u32, 1, 2, 3])),
                std::sync::Arc::new(Float64Array::from(ni_rt.clone())),
                mz_arr,
                int_arr,
            ],
        )
        .unwrap();
        let mut w = BatchWriter::with_row_group_rows(&p_null_item, ni_schema, 2).unwrap();
        w.write(&ni_batch).unwrap();
        w.close().unwrap();
        let ni_apex: std::collections::BTreeSet<u64> =
            [1.0_f64, 3.0, 4.0].into_iter().map(f64::to_bits).collect();
        let st_ni = thin_ms2(&p_null_item, &ni_apex).unwrap();
        // Subcase 2B uses footer non_null_est() (3 non-null items in RG 0, not 4 slots);
        // Subcase 2C uses thin_list (4 slots in RG 1). peaks_after counts list slots across
        // kept rows (3 in row 0 + 3 in row 2 + 1 in row 3 = 7).
        assert_eq!(st_ni.scans, 4);
        assert_eq!(st_ni.scans_kept, 3);
        assert_eq!(st_ni.peaks_before, 7);
        assert_eq!(st_ni.peaks_after, 7);
        assert_eq!(st_ni.apex_unmatched, 0);
        let got_ni_mz = read_all_lists(&p_null_item, "mz", true);
        assert_eq!(
            got_ni_mz,
            vec![
                Some(vec![Some(1.0_f32.to_bits()), None, Some(2.0_f32.to_bits())]),
                Some(Vec::new()),
                Some(vec![Some(4.0_f32.to_bits()), None, Some(5.0_f32.to_bits())]),
                Some(vec![Some(6.0_f32.to_bits())]),
            ]
        );
        let got_ni_int = read_all_lists(&p_null_item, "intensity", true);
        assert_eq!(
            got_ni_int,
            vec![
                Some(vec![
                    Some(10.0_f32.to_bits()),
                    Some(20.0_f32.to_bits()),
                    Some(30.0_f32.to_bits()),
                ]),
                Some(Vec::new()),
                Some(vec![
                    Some(50.0_f32.to_bits()),
                    None,
                    Some(60.0_f32.to_bits()),
                ]),
                Some(vec![Some(70.0_f32.to_bits())]),
            ]
        );

        // 3) Single-RG table > THIN_MAX_ROW_GROUP_ROWS (10_000 rows) is split to <= 8_192 rows
        // and matches bit-for-bit across multiple scalar batches (including a 0-kept batch).
        let n_big = 10_000usize;
        let p_big = dir
            .join("big_single_rg.parquet")
            .to_str()
            .unwrap()
            .to_string();
        let big_rt: Vec<f64> = (0..n_big).map(|i| i as f64).collect();
        let big_keep = |i: usize| !(2_000..3_500).contains(&i) && i.is_multiple_of(7);
        let big_mz: Vec<Vec<f32>> = (0..n_big)
            .map(|i| (0..(i % 3)).map(|k| 100.0 + i as f32 + k as f32).collect())
            .collect();
        let big_int: Vec<Vec<f32>> = (0..n_big)
            .map(|i| (0..(i % 3)).map(|k| 5.0 + k as f32).collect())
            .collect();
        write_table(
            &p_big,
            vec![
                Col::U32("scan_index".into(), (0..n_big as u32).collect()),
                Col::F64("rt_seconds".into(), big_rt.clone()),
                Col::LargeListF32("mz".into(), big_mz.clone()),
                Col::LargeListF32("intensity".into(), big_int.clone()),
            ],
        )
        .unwrap();
        assert_eq!(
            TableFile::open(&p_big).unwrap().row_group_rows(),
            vec![n_big]
        );
        let big_apex: Vec<u64> = (0..n_big)
            .filter(|&i| big_keep(i))
            .map(|i| big_rt[i].to_bits())
            .collect();
        let st_big = thin_ms2_sorted(&p_big, &big_apex).unwrap();
        let after_big = TableFile::open(&p_big).unwrap();
        assert_eq!(
            after_big.row_group_rows(),
            vec![THIN_MAX_ROW_GROUP_ROWS, n_big - THIN_MAX_ROW_GROUP_ROWS]
        );
        assert_eq!(st_big.scans, n_big as u64);
        assert_eq!(st_big.scans_kept, big_apex.len() as u64);
        assert_eq!(st_big.apex_unmatched, 0);
        let got_big_mz = after_big.list_f32("mz").unwrap();
        let got_big_int = after_big.list_f32("intensity").unwrap();
        for i in 0..n_big {
            let wm = if big_keep(i) { &big_mz[i][..] } else { &[] };
            let wi = if big_keep(i) { &big_int[i][..] } else { &[] };
            assert_eq!(&got_big_mz[i][..], wm, "big mz row {i}");
            assert_eq!(&got_big_int[i][..], wi, "big int row {i}");
        }

        // 4) thin_ms2_sorted with unsorted duplicates equals thin_ms2.
        let p_a = dir.join("eq_a.parquet").to_str().unwrap().to_string();
        let p_b = dir.join("eq_b.parquet").to_str().unwrap().to_string();
        for p in [&p_a, &p_b] {
            write_table(
                p,
                vec![
                    Col::U32("scan_index".into(), vec![0, 1, 2, 3]),
                    Col::F64("rt_seconds".into(), vec![1.0, 2.0, 3.0, 4.0]),
                    Col::LargeListF32(
                        "mz".into(),
                        vec![vec![1.0], vec![2.0, 3.0], vec![4.0], vec![5.0]],
                    ),
                    Col::LargeListF32(
                        "intensity".into(),
                        vec![vec![9.0], vec![8.0, 7.0], vec![6.0], vec![5.0]],
                    ),
                ],
            )
            .unwrap();
        }
        let apex_set: std::collections::BTreeSet<u64> =
            [2.0_f64, 4.0, 99.0].into_iter().map(f64::to_bits).collect();
        let apex_vec = vec![
            99.0_f64.to_bits(),
            4.0_f64.to_bits(),
            2.0_f64.to_bits(),
            4.0_f64.to_bits(),
            99.0_f64.to_bits(),
        ];
        assert_eq!(
            thin_ms2(&p_a, &apex_set).unwrap(),
            thin_ms2_sorted(&p_b, &apex_vec).unwrap()
        );
        assert_eq!(
            TableFile::open(&p_a).unwrap().list_f32("mz").unwrap(),
            TableFile::open(&p_b).unwrap().list_f32("mz").unwrap()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
