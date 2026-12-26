//! Raw timsTOF frames held for event-level reads (docs/35_diapasef.md section 6).
//!
//! Convert centroids every frame once and keeps only the centroids. A stage that needs the
//! raw events afterwards (retrace) decodes the frames again through the same
//! [`super::RawTdf`] handle, so the events share convert's m/z and 1/K0 scales, and holds
//! them in a bucket-sorted packed form: 4 bytes per event when `n_scans <= 1024` (with a
//! lossless sorted overflow table for intensities `>= 65535`), or 8 bytes per event for
//! `1024 < n_scans < 4096`, indexed by a trimmed 64-TOF bucket lookup table. A TOF window
//! is then one short lookup inside its bucket(s), whatever the scan band.
//!
//! The module knows nothing about candidates or chromatograms: it answers "which events of
//! this frame lie in this TOF window, in these scans", and the stage that asks decides what
//! to sum. Retrace sums them per trace point ([`sum_events`] and its specialized
//! variants); `mumdia mobilogram` bins them in 1/K0 ([`bin_events`]). Both take the
//! scan -> 1/K0 table from [`scan_mobilities`] and the m/z -> TOF window from
//! [`tof_window`], so the two share one calibration, and both find the `.d`
//! ([`raw_of_spectra`]) and list its frames ([`FrameIndex`]) here.

use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use rayon::prelude::*;
use timsrust::{Frame, MSLevel, QuadrupoleSettings};

use super::RawTdf;

/// Wide 8-byte event packing (fallback when `1024 < n_scans < 4096`):
/// `tof << TOF_SHIFT | scan << SCAN_SHIFT | intensity`.
const TOF_SHIFT: u32 = 44;
const SCAN_SHIFT: u32 = 32;
pub(crate) const MAX_TOF: u32 = (1 << (64 - TOF_SHIFT)) - 1; // 1_048_575 (20 bits)
const MAX_SCANS: usize = 1 << (TOF_SHIFT - SCAN_SHIFT); // 4096 (12 bits)
const WIDE_SCAN_MASK: u64 = (MAX_SCANS - 1) as u64;
const WIDE_TOF_LO_MASK: u64 = (1u64 << TOF_SHIFT) - 1;

/// 64 TOF indices per LUT bucket.
const LUT_SHIFT: u32 = 6;
const TOF_LO_MASK: u32 = (1 << LUT_SHIFT) - 1; // 0x3F (6 bits)
const MAX_BUCKETS: usize = 1 << (64 - TOF_SHIFT - LUT_SHIFT); // 16_384

/// Compact 4-byte event packing inside bucket `k = tof >> 6` (used when `n_scans <= 1024`):
///   bits 26..32 (6 bits):  `tof & 63`
///   bits 16..26 (10 bits): `scan` (`0..1024`)
///   bits  0..16 (16 bits): `intensity` (`0..=65534`), or `0xFFFF` sentinel into `overflow`.
/// Note: 6 + 10 + 16 = 32 bits exact; sorting `u32` ascending preserves exact
/// `(tof, scan, inten)` order.
const COMPACT_TOF_SHIFT: u32 = 26;
const COMPACT_SCAN_SHIFT: u32 = 16;
const COMPACT_SCAN_BITS: u32 = 10;
const COMPACT_MAX_SCANS: usize = 1 << COMPACT_SCAN_BITS; // 1024
const COMPACT_SCAN_MASK: u32 = (1 << COMPACT_SCAN_BITS) - 1; // 0x3FF
const COMPACT_INTEN_MASK: u32 = 0xFFFF;
const COMPACT_OVERFLOW_SENTINEL: u32 = 0xFFFF;
const COMPACT_TOF_LO_MASK: u32 = (1u32 << COMPACT_TOF_SHIFT) - 1;

/// Binary-search threshold inside one 64-TOF bucket.
const LINEAR_SEARCH_CUTOFF: usize = 16;

/// Serialized header length for [`TofFrame::encode_to`] / [`TofFrame::decode_from`]:
/// `mode: u8`, `bucket_base: u32`, `n_lut: u32`, `n_ev: u32`, `n_ov: u32` (little-endian).
const ENCODE_HEADER_LEN: usize = 17;

enum Events {
    Compact {
        ev: Vec<u32>,
        /// Strictly ascending by event index in `ev`: `(event_idx, full_u32_intensity)`
        /// for every event with `intensity >= 0xFFFF`.
        overflow: Vec<(u32, u32)>,
    },
    Wide(Vec<u64>),
}

enum ScatteredEvents {
    Compact {
        ev: Vec<u32>,
        overflow_tmp: Vec<(u32, u32, u32)>,
    },
    Wide(Vec<u64>),
}

struct Scattered {
    events: ScatteredEvents,
    bucket_base: u32,
    lut: Vec<u32>,
}

impl Scattered {
    fn empty(compact: bool) -> Self {
        let events = if compact {
            ScatteredEvents::Compact {
                ev: Vec::new(),
                overflow_tmp: Vec::new(),
            }
        } else {
            ScatteredEvents::Wide(Vec::new())
        };
        Self {
            events,
            bucket_base: 0,
            lut: vec![0],
        }
    }
}

/// A held frame: its quad settings and its raw events bucket-sorted by TOF, with a trimmed
/// 64-TOF bucket lookup table (`lut[rel]` is the start index of bucket `bucket_base + rel`).
pub(crate) struct TofFrame {
    quad: Arc<QuadrupoleSettings>,
    events: Events,
    /// Bucket index corresponding to `lut[0]` (`min_tof >> 6`), or `0` when empty.
    /// Avoids leading-zero LUT bloat on narrow `new_tof_band` MS1 slabs.
    bucket_base: u32,
    /// `lut[rel]` is the start index in `events` of bucket `bucket_base + rel`.
    /// Length is `n_buckets + 1` (always `>= 1`; `[0]` when empty).
    lut: Vec<u32>,
}

/// Zero-allocation inline representation of merged scan ranges (0, 1, or rare >1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SmallScans {
    Empty,
    One(usize, usize),
    Many(Vec<(usize, usize)>),
}

impl SmallScans {
    pub(crate) fn is_empty(&self) -> bool {
        matches!(self, SmallScans::Empty)
    }

    pub(crate) fn as_slice<'a>(
        &'a self,
        one_buf: &'a mut [(usize, usize); 1],
    ) -> &'a [(usize, usize)] {
        match self {
            SmallScans::Empty => &[],
            SmallScans::One(a, b) => {
                one_buf[0] = (*a, *b);
                &one_buf[..]
            }
            SmallScans::Many(v) => v.as_slice(),
        }
    }
}

fn normalize_scans(scans: &[(usize, usize)], n_scans: usize) -> Vec<(usize, usize)> {
    let mut r: Vec<(usize, usize)> = scans
        .iter()
        .map(|&(a, b)| (a.min(n_scans), b.min(n_scans)))
        .filter(|&(a, b)| a < b)
        .collect();
    if r.len() <= 1 {
        return r;
    }
    r.sort_unstable();
    let mut write = 0usize;
    for i in 1..r.len() {
        let (x, y) = r[i];
        if x <= r[write].1 {
            r[write].1 = r[write].1.max(y);
        } else {
            write += 1;
            r[write] = (x, y);
        }
    }
    r.truncate(write + 1);
    r
}

fn scatter_events(
    index: usize,
    scan_offsets: &[usize],
    tof_indices: &[u32],
    intensities: &[u32],
    ranges: &[(usize, usize)],
    tof_band: Option<(u32, u32)>,
    compact: bool,
) -> Result<Scattered> {
    let (base_b, span_b) = match tof_band {
        Some((lo, hi)) => {
            if lo > hi || lo > MAX_TOF {
                return Ok(Scattered::empty(compact));
            }
            let base = lo >> LUT_SHIFT;
            let hi_cap = hi.min(MAX_TOF);
            (base, ((hi_cap >> LUT_SHIFT) - base + 1) as usize)
        }
        None => (0u32, MAX_BUCKETS),
    };
    let mut counts = vec![0u32; span_b];
    let (mut min_b, mut max_b) = (u32::MAX, 0u32);
    let mut total = 0usize;
    for &(s0, s1) in ranges {
        for sc in s0..s1 {
            let (a, b) = (scan_offsets[sc], scan_offsets[sc + 1]);
            for &t in &tof_indices[a..b] {
                if let Some((lo, hi)) = tof_band {
                    if !(lo..=hi).contains(&t) {
                        continue;
                    }
                }
                if t > MAX_TOF {
                    bail!("frame {index}: TOF index {t} does not fit the event packing");
                }
                let bk = t >> LUT_SHIFT;
                counts[(bk - base_b) as usize] += 1;
                min_b = min_b.min(bk);
                max_b = max_b.max(bk);
                total += 1;
            }
        }
    }
    if total == 0 {
        return Ok(Scattered::empty(compact));
    }
    if total > u32::MAX as usize {
        bail!("frame {index}: {total} events do not fit the event index");
    }
    let bucket_base = min_b;
    let n_buckets = (max_b - min_b + 1) as usize;
    let mut lut = Vec::with_capacity(n_buckets + 1);
    let mut acc = 0u32;
    let start_c = (min_b - base_b) as usize;
    for &c in &counts[start_c..start_c + n_buckets] {
        lut.push(acc);
        acc += c;
    }
    lut.push(acc);
    debug_assert_eq!(acc as usize, total);
    let mut cursor = lut[..n_buckets].to_vec();
    drop(counts);

    let events = if compact {
        let mut ev = vec![0u32; total];
        let mut overflow_tmp: Vec<(u32, u32, u32)> = Vec::new();
        for &(s0, s1) in ranges {
            for sc in s0..s1 {
                let (a, b) = (scan_offsets[sc], scan_offsets[sc + 1]);
                let sc_bits = (sc as u32) << COMPACT_SCAN_SHIFT;
                for (&t, &inten) in tof_indices[a..b].iter().zip(&intensities[a..b]) {
                    if let Some((lo, hi)) = tof_band {
                        if !(lo..=hi).contains(&t) {
                            continue;
                        }
                    }
                    let rel = ((t >> LUT_SHIFT) - bucket_base) as usize;
                    let inten_bits = if inten >= COMPACT_OVERFLOW_SENTINEL {
                        overflow_tmp.push((t, sc as u32, inten));
                        COMPACT_OVERFLOW_SENTINEL
                    } else {
                        inten
                    };
                    let pos = cursor[rel] as usize;
                    ev[pos] = ((t & TOF_LO_MASK) << COMPACT_TOF_SHIFT) | sc_bits | inten_bits;
                    cursor[rel] += 1;
                }
            }
        }
        ScatteredEvents::Compact { ev, overflow_tmp }
    } else {
        let mut ev = vec![0u64; total];
        for &(s0, s1) in ranges {
            for sc in s0..s1 {
                let (a, b) = (scan_offsets[sc], scan_offsets[sc + 1]);
                let sc_bits = (sc as u64) << SCAN_SHIFT;
                for (&t, &inten) in tof_indices[a..b].iter().zip(&intensities[a..b]) {
                    if let Some((lo, hi)) = tof_band {
                        if !(lo..=hi).contains(&t) {
                            continue;
                        }
                    }
                    let rel = ((t >> LUT_SHIFT) - bucket_base) as usize;
                    let pos = cursor[rel] as usize;
                    ev[pos] = ((t as u64) << TOF_SHIFT) | sc_bits | (inten as u64);
                    cursor[rel] += 1;
                }
            }
        }
        ScatteredEvents::Wide(ev)
    };
    drop(cursor);
    Ok(Scattered {
        events,
        bucket_base,
        lut,
    })
}

fn finish_scattered(quad: Arc<QuadrupoleSettings>, scattered: Scattered) -> TofFrame {
    let Scattered {
        events,
        bucket_base,
        lut,
    } = scattered;
    let events = match events {
        ScatteredEvents::Compact {
            mut ev,
            mut overflow_tmp,
        } => {
            for w in lut.windows(2) {
                let (a, z) = (w[0] as usize, w[1] as usize);
                if z - a > 1 {
                    ev[a..z].sort_unstable();
                }
            }
            let mut overflow = Vec::new();
            if !overflow_tmp.is_empty() {
                overflow_tmp.sort_unstable();
                overflow.reserve(overflow_tmp.len());
                let mut prev_ts: Option<(u32, u32)> = None;
                let mut next_pos = 0usize;
                for (t, sc, inten) in overflow_tmp {
                    let key = ((t & TOF_LO_MASK) << COMPACT_TOF_SHIFT)
                        | (sc << COMPACT_SCAN_SHIFT)
                        | COMPACT_OVERFLOW_SENTINEL;
                    let pos = if prev_ts == Some((t, sc)) {
                        next_pos
                    } else {
                        let rel = ((t >> LUT_SHIFT) - bucket_base) as usize;
                        let (a, z) = (lut[rel] as usize, lut[rel + 1] as usize);
                        a + ev[a..z].partition_point(|&e| e < key)
                    };
                    debug_assert_eq!(ev[pos], key);
                    overflow.push((pos as u32, inten));
                    prev_ts = Some((t, sc));
                    next_pos = pos + 1;
                }
            }
            Events::Compact { ev, overflow }
        }
        ScatteredEvents::Wide(mut ev) => {
            for w in lut.windows(2) {
                let (a, z) = (w[0] as usize, w[1] as usize);
                if z - a > 1 {
                    ev[a..z].sort_unstable();
                }
            }
            Events::Wide(ev)
        }
    };
    TofFrame {
        quad,
        events,
        bucket_base,
        lut,
    }
}

fn build_filtered(
    f: Frame,
    scan_filter: Option<&[(usize, usize)]>,
    tof_band: Option<(u32, u32)>,
) -> Result<TofFrame> {
    let Frame {
        index,
        scan_offsets,
        tof_indices,
        intensities,
        quadrupole_settings: quad,
        ..
    } = f;
    let n_scans = scan_offsets.len().saturating_sub(1);
    if n_scans >= MAX_SCANS {
        bail!("frame {index}: {n_scans} scans do not fit the event packing");
    }
    let compact = n_scans <= COMPACT_MAX_SCANS;
    let normalized;
    let full = [(0usize, n_scans)];
    let ranges: &[(usize, usize)] = match scan_filter {
        Some(s) => {
            normalized = normalize_scans(s, n_scans);
            &normalized
        }
        None if n_scans > 0 => &full,
        None => &[],
    };
    if ranges.is_empty() {
        drop((scan_offsets, tof_indices, intensities));
        return Ok(TofFrame::empty(quad, compact));
    }
    let scattered = scatter_events(
        index,
        &scan_offsets,
        &tof_indices,
        &intensities,
        ranges,
        tof_band,
        compact,
    )?;
    // Release raw frame buffers before intra-bucket sorting to minimize peak RAM.
    drop((scan_offsets, tof_indices, intensities));
    Ok(finish_scattered(quad, scattered))
}

#[inline]
fn bucket_range(lut: &[u32], base: u32, k: u32) -> (usize, usize) {
    if k < base {
        return (0, 0);
    }
    let rel = (k - base) as usize;
    if rel + 1 >= lut.len() {
        return (0, 0);
    }
    (lut[rel] as usize, lut[rel + 1] as usize)
}

fn upgrade_compact_to_wide(
    ev: &[u32],
    overflow: &[(u32, u32)],
    lut: &[u32],
    bucket_base: u32,
) -> Vec<u64> {
    let mut out = Vec::with_capacity(ev.len());
    let mut i_ov = 0usize;
    for (rel, w) in lut.windows(2).enumerate() {
        let tof_base = (bucket_base + rel as u32) << LUT_SHIFT;
        let (a, z) = (w[0] as usize, w[1] as usize);
        for (off, &e) in ev[a..z].iter().enumerate() {
            let idx = (a + off) as u32;
            let lo = e & COMPACT_INTEN_MASK;
            let inten = if lo == COMPACT_OVERFLOW_SENTINEL {
                debug_assert_eq!(overflow[i_ov].0, idx);
                let val = overflow[i_ov].1;
                i_ov += 1;
                val
            } else {
                lo
            };
            let tof = (tof_base | (e >> COMPACT_TOF_SHIFT)) as u64;
            let sc = ((e >> COMPACT_SCAN_SHIFT) & COMPACT_SCAN_MASK) as u64;
            out.push((tof << TOF_SHIFT) | (sc << SCAN_SHIFT) | (inten as u64));
        }
    }
    debug_assert_eq!(i_ov, overflow.len());
    out
}

#[allow(clippy::too_many_arguments)]
fn merge_wide(
    a_ev: &[u64],
    a_lut: &[u32],
    a_base: u32,
    b_ev: &[u64],
    b_lut: &[u32],
    b_base: u32,
    new_base: u32,
    new_max: u32,
) -> (Vec<u64>, Vec<u32>) {
    let n_buckets = (new_max - new_base + 1) as usize;
    let mut ev = Vec::with_capacity(a_ev.len() + b_ev.len());
    let mut lut = Vec::with_capacity(n_buckets + 1);
    for k in new_base..=new_max {
        lut.push(ev.len() as u32);
        let (a0, a1) = bucket_range(a_lut, a_base, k);
        let (b0, b1) = bucket_range(b_lut, b_base, k);
        let (mut i, mut j) = (a0, b0);
        while i < a1 && j < b1 {
            if a_ev[i] <= b_ev[j] {
                ev.push(a_ev[i]);
                i += 1;
            } else {
                ev.push(b_ev[j]);
                j += 1;
            }
        }
        ev.extend_from_slice(&a_ev[i..a1]);
        ev.extend_from_slice(&b_ev[j..b1]);
    }
    lut.push(ev.len() as u32);
    (ev, lut)
}

#[inline]
fn first_ge_u32(s: &[u32], key: u32) -> usize {
    if s.len() <= LINEAR_SEARCH_CUTOFF {
        s.iter().position(|&e| e >= key).unwrap_or(s.len())
    } else {
        s.partition_point(|&e| e < key)
    }
}

#[inline]
fn first_ge_u64(s: &[u64], key: u64) -> usize {
    if s.len() <= LINEAR_SEARCH_CUTOFF {
        s.iter().position(|&e| e >= key).unwrap_or(s.len())
    } else {
        s.partition_point(|&e| e < key)
    }
}

#[inline]
fn compact_inten(e: u32, idx: usize, overflow: &[(u32, u32)]) -> f64 {
    let lo = e & COMPACT_INTEN_MASK;
    if lo != COMPACT_OVERFLOW_SENTINEL {
        return lo as f64;
    }
    let i = overflow.partition_point(|&(p, _)| p < idx as u32);
    debug_assert_eq!(overflow[i].0, idx as u32);
    overflow[i].1 as f64
}

fn read_u32_le(bytes: &[u8], off: &mut usize) -> Result<u32> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| anyhow!("tof frame decode offset overflow"))?;
    let c = bytes
        .get(*off..end)
        .ok_or_else(|| anyhow!("tof frame encoding truncated"))?;
    *off = end;
    Ok(u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
}

impl TofFrame {
    fn empty(quad: Arc<QuadrupoleSettings>, compact: bool) -> TofFrame {
        TofFrame {
            quad,
            events: if compact {
                Events::Compact {
                    ev: Vec::new(),
                    overflow: Vec::new(),
                }
            } else {
                Events::Wide(Vec::new())
            },
            bucket_base: 0,
            lut: vec![0],
        }
    }

    pub(crate) fn len(&self) -> usize {
        match &self.events {
            Events::Compact { ev, .. } => ev.len(),
            Events::Wide(ev) => ev.len(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn max_bucket(&self) -> u32 {
        debug_assert!(!self.is_empty());
        self.bucket_base + (self.lut.len() as u32 - 2)
    }

    /// Pack and sort all events of a decoded frame.
    pub(crate) fn new(f: Frame) -> Result<TofFrame> {
        build_filtered(f, None, None)
    }

    /// Pack and sort only the events whose TOF index lies in `[tof_lo, tof_hi]`.
    pub(crate) fn new_tof_band(f: Frame, tof_lo: u32, tof_hi: u32) -> Result<TofFrame> {
        build_filtered(f, None, Some((tof_lo, tof_hi)))
    }

    /// Pack and sort only the events whose scan lies in `scans` (normalized internally).
    pub(crate) fn new_for_scans(f: Frame, scans: &[(usize, usize)]) -> Result<TofFrame> {
        build_filtered(f, Some(scans), None)
    }

    /// Pack and sort only the events of `f` whose scan lies in `scans`, borrowing `f` so
    /// multiple disjoint slots can be extracted from a single decode before dropping `f`.
    pub(crate) fn from_frame_scans_ref(f: &Frame, scans: &[(usize, usize)]) -> Result<TofFrame> {
        let n_scans = f.scan_offsets.len().saturating_sub(1);
        if n_scans >= MAX_SCANS {
            bail!(
                "frame {}: {n_scans} scans do not fit the event packing",
                f.index
            );
        }
        let compact = n_scans <= COMPACT_MAX_SCANS;
        let ranges = normalize_scans(scans, n_scans);
        if ranges.is_empty() {
            return Ok(TofFrame::empty(f.quadrupole_settings.clone(), compact));
        }
        let scattered = scatter_events(
            f.index,
            &f.scan_offsets,
            &f.tof_indices,
            &f.intensities,
            &ranges,
            None,
            compact,
        )?;
        Ok(finish_scattered(f.quadrupole_settings.clone(), scattered))
    }

    /// Merge two `TofFrame`s built from disjoint scan ranges of the same frame in
    /// O(|a| + |b|) time without re-sorting.
    pub(crate) fn merge(a: TofFrame, b: TofFrame) -> TofFrame {
        if a.is_empty() {
            return b;
        }
        if b.is_empty() {
            return a;
        }
        let new_base = a.bucket_base.min(b.bucket_base);
        let new_max = a.max_bucket().max(b.max_bucket());
        let n_buckets = (new_max - new_base + 1) as usize;
        let TofFrame {
            quad,
            events: a_events,
            bucket_base: a_base,
            lut: a_lut,
        } = a;
        let TofFrame {
            events: b_events,
            bucket_base: b_base,
            lut: b_lut,
            ..
        } = b;
        let (events, lut) = match (a_events, b_events) {
            (
                Events::Compact {
                    ev: a_ev,
                    overflow: a_ov,
                },
                Events::Compact {
                    ev: b_ev,
                    overflow: b_ov,
                },
            ) => {
                let mut ev = Vec::with_capacity(a_ev.len() + b_ev.len());
                let mut overflow = Vec::with_capacity(a_ov.len() + b_ov.len());
                let mut lut = Vec::with_capacity(n_buckets + 1);
                let (mut ia_ov, mut ib_ov) = (0usize, 0usize);
                for k in new_base..=new_max {
                    lut.push(ev.len() as u32);
                    let (a0, a1) = bucket_range(&a_lut, a_base, k);
                    let (b0, b1) = bucket_range(&b_lut, b_base, k);
                    let (mut i, mut j) = (a0, b0);
                    while i < a1 && j < b1 {
                        let (ea, eb) = (a_ev[i], b_ev[j]);
                        let take_a = if ea != eb {
                            ea < eb
                        } else if (ea & COMPACT_INTEN_MASK) == COMPACT_OVERFLOW_SENTINEL {
                            debug_assert_eq!(a_ov[ia_ov].0, i as u32);
                            debug_assert_eq!(b_ov[ib_ov].0, j as u32);
                            a_ov[ia_ov].1 <= b_ov[ib_ov].1
                        } else {
                            true
                        };
                        if take_a {
                            if (ea & COMPACT_INTEN_MASK) == COMPACT_OVERFLOW_SENTINEL {
                                debug_assert_eq!(a_ov[ia_ov].0, i as u32);
                                overflow.push((ev.len() as u32, a_ov[ia_ov].1));
                                ia_ov += 1;
                            }
                            ev.push(ea);
                            i += 1;
                        } else {
                            if (eb & COMPACT_INTEN_MASK) == COMPACT_OVERFLOW_SENTINEL {
                                debug_assert_eq!(b_ov[ib_ov].0, j as u32);
                                overflow.push((ev.len() as u32, b_ov[ib_ov].1));
                                ib_ov += 1;
                            }
                            ev.push(eb);
                            j += 1;
                        }
                    }
                    while i < a1 {
                        let ea = a_ev[i];
                        if (ea & COMPACT_INTEN_MASK) == COMPACT_OVERFLOW_SENTINEL {
                            debug_assert_eq!(a_ov[ia_ov].0, i as u32);
                            overflow.push((ev.len() as u32, a_ov[ia_ov].1));
                            ia_ov += 1;
                        }
                        ev.push(ea);
                        i += 1;
                    }
                    while j < b1 {
                        let eb = b_ev[j];
                        if (eb & COMPACT_INTEN_MASK) == COMPACT_OVERFLOW_SENTINEL {
                            debug_assert_eq!(b_ov[ib_ov].0, j as u32);
                            overflow.push((ev.len() as u32, b_ov[ib_ov].1));
                            ib_ov += 1;
                        }
                        ev.push(eb);
                        j += 1;
                    }
                }
                lut.push(ev.len() as u32);
                debug_assert_eq!(ia_ov, a_ov.len());
                debug_assert_eq!(ib_ov, b_ov.len());
                (Events::Compact { ev, overflow }, lut)
            }
            (Events::Wide(a_ev), Events::Wide(b_ev)) => {
                let (ev, lut) = merge_wide(
                    &a_ev, &a_lut, a_base, &b_ev, &b_lut, b_base, new_base, new_max,
                );
                (Events::Wide(ev), lut)
            }
            (
                Events::Compact {
                    ev: a_ev,
                    overflow: a_ov,
                },
                Events::Wide(b_ev),
            ) => {
                let a_wide = upgrade_compact_to_wide(&a_ev, &a_ov, &a_lut, a_base);
                let (ev, lut) = merge_wide(
                    &a_wide, &a_lut, a_base, &b_ev, &b_lut, b_base, new_base, new_max,
                );
                (Events::Wide(ev), lut)
            }
            (
                Events::Wide(a_ev),
                Events::Compact {
                    ev: b_ev,
                    overflow: b_ov,
                },
            ) => {
                let b_wide = upgrade_compact_to_wide(&b_ev, &b_ov, &b_lut, b_base);
                let (ev, lut) = merge_wide(
                    &a_ev, &a_lut, a_base, &b_wide, &b_lut, b_base, new_base, new_max,
                );
                (Events::Wide(ev), lut)
            }
        };
        TofFrame {
            quad,
            events,
            bucket_base: new_base,
            lut,
        }
    }

    /// Encode this frame's event arrays (without `quad`) in little-endian format.
    pub(crate) fn encode_to(&self, out: &mut Vec<u8>) {
        let (mode, n_ev, n_ov) = match &self.events {
            Events::Compact { ev, overflow } => (0u8, ev.len(), overflow.len()),
            Events::Wide(ev) => (1u8, ev.len(), 0usize),
        };
        let ev_bytes = if mode == 0 { n_ev * 4 } else { n_ev * 8 };
        out.reserve(ENCODE_HEADER_LEN + self.lut.len() * 4 + ev_bytes + n_ov * 8);
        out.push(mode);
        out.extend_from_slice(&self.bucket_base.to_le_bytes());
        out.extend_from_slice(&(self.lut.len() as u32).to_le_bytes());
        out.extend_from_slice(&(n_ev as u32).to_le_bytes());
        out.extend_from_slice(&(n_ov as u32).to_le_bytes());
        for &x in &self.lut {
            out.extend_from_slice(&x.to_le_bytes());
        }
        match &self.events {
            Events::Compact { ev, overflow } => {
                for &e in ev {
                    out.extend_from_slice(&e.to_le_bytes());
                }
                for &(idx, inten) in overflow {
                    out.extend_from_slice(&idx.to_le_bytes());
                    out.extend_from_slice(&inten.to_le_bytes());
                }
            }
            Events::Wide(ev) => {
                for &e in ev {
                    out.extend_from_slice(&e.to_le_bytes());
                }
            }
        }
    }

    /// Decode a frame encoded with [`TofFrame::encode_to`], re-attaching `quad`.
    pub(crate) fn decode_from(
        bytes: &[u8],
        quad: Arc<QuadrupoleSettings>,
    ) -> Result<(TofFrame, usize)> {
        if bytes.len() < ENCODE_HEADER_LEN {
            bail!("tof frame encoding shorter than header");
        }
        let mode = bytes[0];
        if mode != 0 && mode != 1 {
            bail!("tof frame encoding has invalid mode {mode}");
        }
        let mut off = 1usize;
        let bucket_base = read_u32_le(bytes, &mut off)?;
        let n_lut = read_u32_le(bytes, &mut off)? as usize;
        let n_ev = read_u32_le(bytes, &mut off)? as usize;
        let n_ov = read_u32_le(bytes, &mut off)? as usize;
        if n_lut == 0 {
            bail!("tof frame encoding has empty lut");
        }
        if n_lut > 1 && bucket_base.checked_add((n_lut - 2) as u32).is_none() {
            bail!("tof frame encoding bucket range overflow");
        }
        if mode == 1 && n_ov != 0 {
            bail!("wide tof frame encoding cannot have overflow entries");
        }
        let lut_bytes = n_lut
            .checked_mul(4)
            .ok_or_else(|| anyhow!("tof frame lut size overflow"))?;
        let ev_stride = if mode == 0 { 4usize } else { 8usize };
        let ev_bytes = n_ev
            .checked_mul(ev_stride)
            .ok_or_else(|| anyhow!("tof frame event size overflow"))?;
        let ov_bytes = n_ov
            .checked_mul(8)
            .ok_or_else(|| anyhow!("tof frame overflow size overflow"))?;
        let total = ENCODE_HEADER_LEN
            .checked_add(lut_bytes)
            .and_then(|x| x.checked_add(ev_bytes))
            .and_then(|x| x.checked_add(ov_bytes))
            .ok_or_else(|| anyhow!("tof frame total size overflow"))?;
        if bytes.len() < total {
            bail!("tof frame encoding truncated: {} < {total}", bytes.len());
        }
        let lut_slice = &bytes[off..off + lut_bytes];
        off += lut_bytes;
        let mut lut = Vec::with_capacity(n_lut);
        for c in lut_slice.chunks_exact(4) {
            lut.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        if lut[0] != 0
            || lut.last() != Some(&(n_ev as u32))
            || !lut.windows(2).all(|w| w[0] <= w[1])
        {
            bail!("tof frame encoding has invalid lut bounds");
        }
        let ev_slice = &bytes[off..off + ev_bytes];
        off += ev_bytes;
        let events = if mode == 0 {
            let mut ev = Vec::with_capacity(n_ev);
            for c in ev_slice.chunks_exact(4) {
                ev.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            let ov_slice = &bytes[off..off + ov_bytes];
            off += ov_bytes;
            let mut overflow = Vec::with_capacity(n_ov);
            let mut prev_idx: Option<u32> = None;
            for c in ov_slice.chunks_exact(8) {
                let idx = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let inten = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                if idx as usize >= n_ev || prev_idx.is_some_and(|p| idx <= p) {
                    bail!("tof frame encoding has invalid overflow index {idx}");
                }
                prev_idx = Some(idx);
                overflow.push((idx, inten));
            }
            Events::Compact { ev, overflow }
        } else {
            let mut ev = Vec::with_capacity(n_ev);
            for c in ev_slice.chunks_exact(8) {
                ev.push(u64::from_le_bytes([
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                ]));
            }
            Events::Wide(ev)
        };
        debug_assert_eq!(off, total);
        Ok((
            TofFrame {
                quad,
                events,
                bucket_base,
                lut,
            },
            total,
        ))
    }

    /// The frame's quadrupole settings (its diaPASEF slots).
    pub(crate) fn quad(&self) -> &QuadrupoleSettings {
        &self.quad
    }

    /// Index of the first event with TOF index `>= t`: the same index as a `partition_point`
    /// over the whole frame (pinned by `first_at_equals_the_whole_frame_search`).
    pub(crate) fn first_at(&self, t: u32) -> usize {
        if self.is_empty() {
            return 0;
        }
        let k = t >> LUT_SHIFT;
        if k < self.bucket_base {
            return 0;
        }
        let rel = (k - self.bucket_base) as usize;
        if rel + 1 >= self.lut.len() {
            return self.len();
        }
        let (a, b) = (self.lut[rel] as usize, self.lut[rel + 1] as usize);
        match &self.events {
            Events::Compact { ev, .. } => {
                let key = (t & TOF_LO_MASK) << COMPACT_TOF_SHIFT;
                a + first_ge_u32(&ev[a..b], key)
            }
            Events::Wide(ev) => {
                let key = (t as u64) << TOF_SHIFT;
                a + first_ge_u64(&ev[a..b], key)
            }
        }
    }

    #[inline(always)]
    fn visit_raw<const NEED_TOF: bool>(
        &self,
        scans: &[(usize, usize)],
        t_lo: u32,
        t_hi: u32,
        n_scans: usize,
        mut g: impl FnMut(usize, u32, f64),
    ) {
        if t_lo > t_hi || scans.is_empty() || self.is_empty() {
            return;
        }
        let single = if scans.len() == 1 {
            let a = scans[0].0.min(n_scans);
            let b = scans[0].1.min(n_scans);
            if a >= b {
                return;
            }
            Some((a, b - a))
        } else {
            None
        };
        match &self.events {
            Events::Compact { ev, overflow } => {
                let k_lo = t_lo >> LUT_SHIFT;
                let k_hi = t_hi >> LUT_SHIFT;
                let n_buckets = (self.lut.len() - 1) as u32;
                let max_bucket = self.bucket_base + n_buckets - 1;
                if k_hi < self.bucket_base || k_lo > max_bucket {
                    return;
                }
                let first_k = k_lo.max(self.bucket_base);
                let last_k = k_hi.min(max_bucket);
                for k in first_k..=last_k {
                    let rel = (k - self.bucket_base) as usize;
                    let (a_idx, b_idx) = (self.lut[rel] as usize, self.lut[rel + 1] as usize);
                    let start = if k == k_lo {
                        a_idx
                            + first_ge_u32(
                                &ev[a_idx..b_idx],
                                (t_lo & TOF_LO_MASK) << COMPACT_TOF_SHIFT,
                            )
                    } else {
                        a_idx
                    };
                    let max_key: u32 = if k == k_hi {
                        ((t_hi & TOF_LO_MASK) << COMPACT_TOF_SHIFT) | COMPACT_TOF_LO_MASK
                    } else {
                        u32::MAX
                    };
                    let tof_base = k << LUT_SHIFT;
                    if let Some((sa, span)) = single {
                        for (idx, &e) in ev[start..b_idx].iter().enumerate() {
                            if e > max_key {
                                break;
                            }
                            let sc = ((e >> COMPACT_SCAN_SHIFT) & COMPACT_SCAN_MASK) as usize;
                            if sc.wrapping_sub(sa) < span {
                                let w = compact_inten(e, start + idx, overflow);
                                let tof = if NEED_TOF {
                                    tof_base | (e >> COMPACT_TOF_SHIFT)
                                } else {
                                    0
                                };
                                g(sc, tof, w);
                            }
                        }
                    } else {
                        for (idx, &e) in ev[start..b_idx].iter().enumerate() {
                            if e > max_key {
                                break;
                            }
                            let sc = ((e >> COMPACT_SCAN_SHIFT) & COMPACT_SCAN_MASK) as usize;
                            if sc < n_scans && scans.iter().any(|&(a, b)| (a..b).contains(&sc)) {
                                let w = compact_inten(e, start + idx, overflow);
                                let tof = if NEED_TOF {
                                    tof_base | (e >> COMPACT_TOF_SHIFT)
                                } else {
                                    0
                                };
                                g(sc, tof, w);
                            }
                        }
                    }
                }
            }
            Events::Wide(ev) => {
                let start = self.first_at(t_lo);
                let max_key: u64 = if t_hi > MAX_TOF {
                    u64::MAX
                } else {
                    ((t_hi as u64) << TOF_SHIFT) | WIDE_TOF_LO_MASK
                };
                if let Some((sa, span)) = single {
                    for &e in &ev[start..] {
                        if e > max_key {
                            break;
                        }
                        let sc = ((e >> SCAN_SHIFT) & WIDE_SCAN_MASK) as usize;
                        if sc.wrapping_sub(sa) < span {
                            let tof = if NEED_TOF { (e >> TOF_SHIFT) as u32 } else { 0 };
                            g(sc, tof, (e & 0xffff_ffff) as f64);
                        }
                    }
                } else {
                    for &e in &ev[start..] {
                        if e > max_key {
                            break;
                        }
                        let sc = ((e >> SCAN_SHIFT) & WIDE_SCAN_MASK) as usize;
                        if sc < n_scans && scans.iter().any(|&(a, b)| (a..b).contains(&sc)) {
                            let tof = if NEED_TOF { (e >> TOF_SHIFT) as u32 } else { 0 };
                            g(sc, tof, (e & 0xffff_ffff) as f64);
                        }
                    }
                }
            }
        }
    }

    /// Call `g(scan, tof, intensity)` for every raw event with TOF index in `[t_lo, t_hi]`
    /// whose scan lies in one of `scans` (half-open ranges) and below `n_scans`, in TOF
    /// order.
    pub(crate) fn visit(
        &self,
        scans: &[(usize, usize)],
        t_lo: u32,
        t_hi: u32,
        n_scans: usize,
        g: impl FnMut(usize, u32, f64),
    ) {
        self.visit_raw::<true>(scans, t_lo, t_hi, n_scans, g);
    }

    /// Call `g(scan, intensity)` for every raw event with TOF index in `[t_lo, t_hi]`
    /// whose scan lies in one of `scans` (half-open ranges) and below `n_scans`, in TOF
    /// order, without reconstructing the TOF index.
    pub(crate) fn visit_no_tof(
        &self,
        scans: &[(usize, usize)],
        t_lo: u32,
        t_hi: u32,
        n_scans: usize,
        mut g: impl FnMut(usize, f64),
    ) {
        self.visit_raw::<false>(scans, t_lo, t_hi, n_scans, |sc, _, w| g(sc, w));
    }
}

/// The raw events of one TOF window in one frame: summed intensity, the intensity-weighted
/// sums of their 1/K0 and of their TOF index, and their count.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(crate) struct Sum {
    pub(crate) inten: f64,
    pub(crate) imw: f64,
    pub(crate) tofw: f64,
    pub(crate) n: u32,
}

/// Sum the raw events of `f` with TOF index in `[t_lo, t_hi]` whose scan lies in one of
/// `scans` (half-open ranges); `scan_im` is the 1/K0 of every scan of the run.
pub(crate) fn sum_events(
    f: &TofFrame,
    scans: &[(usize, usize)],
    t_lo: u32,
    t_hi: u32,
    scan_im: &[f64],
) -> Sum {
    let mut s = Sum::default();
    f.visit_raw::<true>(scans, t_lo, t_hi, scan_im.len(), |sc, tof, w| {
        s.inten += w;
        s.imw += w * scan_im[sc];
        s.tofw += w * tof as f64;
        s.n += 1;
    });
    s
}

/// Same as [`sum_events`] without reconstructing TOF or accumulating `tofw` (`tofw == 0.0`).
pub(crate) fn sum_events_no_tof(
    f: &TofFrame,
    scans: &[(usize, usize)],
    t_lo: u32,
    t_hi: u32,
    scan_im: &[f64],
) -> Sum {
    let mut s = Sum::default();
    f.visit_raw::<false>(scans, t_lo, t_hi, scan_im.len(), |sc, _, w| {
        s.inten += w;
        s.imw += w * scan_im[sc];
        s.n += 1;
    });
    s
}

/// Sum only `(inten, tofw, n)` without loading `scan_im` or accumulating `imw`.
pub(crate) fn sum_events_tof_n(
    f: &TofFrame,
    scans: &[(usize, usize)],
    t_lo: u32,
    t_hi: u32,
    n_scans: usize,
) -> (f64, f64, u32) {
    let (mut inten, mut tofw, mut n) = (0.0, 0.0, 0u32);
    f.visit_raw::<true>(scans, t_lo, t_hi, n_scans, |_, tof, w| {
        inten += w;
        tofw += w * tof as f64;
        n += 1;
    });
    (inten, tofw, n)
}

/// Sum only `(inten, n)` without loading `scan_im`, `imw`, `tof`, or `tofw`.
pub(crate) fn sum_events_inten_n(
    f: &TofFrame,
    scans: &[(usize, usize)],
    t_lo: u32,
    t_hi: u32,
    n_scans: usize,
) -> (f64, u32) {
    let (mut inten, mut n) = (0.0, 0u32);
    f.visit_raw::<false>(scans, t_lo, t_hi, n_scans, |_, _, w| {
        inten += w;
        n += 1;
    });
    (inten, n)
}

/// Bin the raw events of `f` with TOF index in `[t_lo, t_hi]` whose scan lies in one of
/// `scans` (half-open ranges) by their 1/K0: an event of scan `s` adds its intensity to
/// `out[k]`, `k = floor((scan_im[s] - im_lo) / bin)`, when `0 <= k < out.len()`; an event
/// outside that range is dropped, not clamped into an edge bin. Returns the intensity it
/// binned. With `scans` merged ([`slot_scans`]) every event is counted once, and over a bin
/// range that holds every scan of `scans` the binned intensity is the [`sum_events`]
/// intensity of the same window.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bin_events(
    f: &TofFrame,
    scans: &[(usize, usize)],
    t_lo: u32,
    t_hi: u32,
    scan_im: &[f64],
    im_lo: f64,
    bin: f64,
    out: &mut [f64],
) -> f64 {
    let mut binned = 0.0;
    // No bin width, no bins: a zero, negative or non-finite width has no bin an event is in.
    if !(bin.is_finite() && bin > 0.0) {
        return binned;
    }
    f.visit(scans, t_lo, t_hi, scan_im.len(), |sc, _, w| {
        let x = (scan_im[sc] - im_lo) / bin;
        if x >= 0.0 && (x as usize) < out.len() {
            out[x as usize] += w;
            binned += w;
        }
    });
    binned
}

/// The diaPASEF `.d` the spectra artifact `spectra` was read from by the native reader.
/// Refused, with the reason, for spectra from any other reader, for a report that does not
/// name the `.d`, and for a `.d` that is gone; each caller adds its own way out.
pub(crate) fn raw_of_spectra(spectra: &str) -> Result<String> {
    match crate::instrument::provenance(spectra) {
        Some(p) if p.has_im() => {
            let raw = p.source.ok_or_else(|| {
                anyhow!(
                    "{spectra} was read natively from a timsTOF .d, but its report does not \
                     name the .d (params.mzml)"
                )
            })?;
            if !std::path::Path::new(&raw).is_dir() {
                bail!("{spectra} was converted from {raw}, which is no longer there");
            }
            Ok(raw)
        }
        _ => bail!(
            "{spectra} was not read natively from a diaPASEF .d (an mzML input, including a \
             timsTOF mzML written by msconvert, has no raw events)"
        ),
    }
}

/// The frame index of a `.d`, from the frame headers alone (RT, MS level, quad settings):
/// the MS1 and MS2 frames in RT order, with their retention times.
pub(crate) struct FrameIndex {
    pub(crate) heads: Vec<Frame>,
    pub(crate) ms1: Vec<usize>,
    pub(crate) ms1_rt: Vec<f64>,
    pub(crate) ms2: Vec<usize>,
    pub(crate) ms2_rt: Vec<f64>,
}

impl FrameIndex {
    /// Refused when the MS1 or the MS2 frames are missing or out of RT order.
    pub(crate) fn read(raw: &RawTdf, path: &str) -> Result<FrameIndex> {
        let heads: Vec<Frame> = (0..raw.reader.len())
            .into_par_iter()
            .map(|i| {
                raw.reader
                    .get_frame_without_coordinates(i)
                    .map_err(|e| anyhow!("{path}: frame header {i}: {e}"))
            })
            .collect::<Result<_>>()?;
        let (mut ms1, mut ms1_rt, mut ms2, mut ms2_rt) = (vec![], vec![], vec![], vec![]);
        for (i, f) in heads.iter().enumerate() {
            match f.ms_level {
                MSLevel::MS1 => {
                    ms1.push(i);
                    ms1_rt.push(f.rt_in_seconds);
                }
                MSLevel::MS2 => {
                    ms2.push(i);
                    ms2_rt.push(f.rt_in_seconds);
                }
                MSLevel::Unknown => {}
            }
        }
        let ascending = |v: &[f64]| v.windows(2).all(|w| w[0] <= w[1]);
        if ms1.is_empty() || ms2.is_empty() || !ascending(&ms1_rt) || !ascending(&ms2_rt) {
            bail!("{path}: frames are not in RT order, or MS1/MS2 frames are missing");
        }
        Ok(FrameIndex {
            heads,
            ms1,
            ms1_rt,
            ms2,
            ms2_rt,
        })
    }

    /// The 1/K0 of every scan ([`scan_mobilities`]), the scan count read from the first
    /// MS1 frame.
    pub(crate) fn scan_im(&self, raw: &RawTdf, path: &str) -> Result<Vec<f64>> {
        let first = self.ms1[0];
        let n_scans = raw
            .frame(first)
            .map_err(|e| anyhow!("{path}: frame {first}: {e}"))?
            .scan_offsets
            .len()
            .saturating_sub(1);
        scan_mobilities(n_scans, |s| raw.im_of_scan(s), path)
    }
}

/// The 1/K0 of every scan `0..n_scans` through `im_of` (`RawTdf::im_of_scan`, the
/// calibration convert centroids with: Bruker's `TimsCalibration` model 2 when the `.d`
/// has one), refused unless strictly decreasing in the scan index, as TIMS mobility is and
/// as [`scan_band`] requires.
pub(crate) fn scan_mobilities(
    n_scans: usize,
    im_of: impl Fn(f64) -> f64,
    path: &str,
) -> Result<Vec<f64>> {
    let scan_im: Vec<f64> = (0..n_scans).map(|s| im_of(s as f64)).collect();
    if !scan_im.windows(2).all(|w| w[0] > w[1]) {
        bail!("{path}: 1/K0 is not strictly decreasing in the scan index");
    }
    Ok(scan_im)
}

/// Inclusive TOF index window of the m/z interval `[lo, hi]`, through the converter convert
/// uses.
pub(crate) fn tof_window(raw: &RawTdf, lo: f64, hi: f64) -> (u32, u32) {
    tof_window_of(raw.tof_of(lo), raw.tof_of(hi))
}

/// [`tof_window`] from the two converted bounds. An interval that holds no TOF index (a
/// bound that is not a number, an upper bound below 0, or no integer between the two) is
/// the empty window `(1, 0)`: clamping each bound to 0 by itself made it `(0, 0)`, which
/// is TOF index 0.
fn tof_window_of(lo_t: f64, hi_t: f64) -> (u32, u32) {
    if !lo_t.is_finite() || !hi_t.is_finite() || hi_t < 0.0 || lo_t.ceil() > hi_t.floor() {
        return (1, 0);
    }
    (lo_t.ceil().max(0.0) as u32, hi_t.floor() as u32)
}

/// First scan (inclusive) and last scan (exclusive) with 1/K0 in `[lo, hi]`, given
/// `scan_im` strictly decreasing in the scan index, as TIMS mobility is.
pub(crate) fn scan_band(scan_im: &[f64], lo: f64, hi: f64) -> (usize, usize) {
    let a = scan_im.partition_point(|&v| v > hi);
    let b = scan_im.partition_point(|&v| v >= lo);
    (a, b.max(a))
}

/// The scan ranges of the quad slots whose isolation window holds `pmz`, clipped to the
/// band `(a, b)` and merged, returned inline when 0 or 1 range remains.
pub(crate) fn slot_scans_small(
    q: &QuadrupoleSettings,
    pmz: f64,
    (a, b): (usize, usize),
) -> SmallScans {
    let mut first: Option<(usize, usize)> = None;
    let mut many: Vec<(usize, usize)> = Vec::new();
    for k in 0..q.len() {
        if (pmz - q.isolation_mz[k]).abs() <= q.isolation_width[k] / 2.0 {
            let (x, y) = (q.scan_starts[k].max(a), q.scan_ends[k].min(b));
            if x < y {
                if many.is_empty() {
                    match first {
                        None => first = Some((x, y)),
                        Some((fx, fy)) if x <= fy && fx <= y => {
                            first = Some((fx.min(x), fy.max(y)));
                        }
                        Some(f) => {
                            many.push(f);
                            many.push((x, y));
                        }
                    }
                } else {
                    many.push((x, y));
                }
            }
        }
    }
    if many.is_empty() {
        return match first {
            Some((x, y)) => SmallScans::One(x, y),
            None => SmallScans::Empty,
        };
    }
    many.sort_unstable();
    let mut write = 0usize;
    for i in 1..many.len() {
        let (x, y) = many[i];
        if x <= many[write].1 {
            many[write].1 = many[write].1.max(y);
        } else {
            write += 1;
            many[write] = (x, y);
        }
    }
    many.truncate(write + 1);
    if many.len() == 1 {
        SmallScans::One(many[0].0, many[0].1)
    } else {
        SmallScans::Many(many)
    }
}

/// The scan ranges of the quad slots whose isolation window holds `pmz`, clipped to the
/// band `(a, b)` and merged, so an event is never counted twice.
pub(crate) fn slot_scans(
    q: &QuadrupoleSettings,
    pmz: f64,
    band: (usize, usize),
) -> Vec<(usize, usize)> {
    match slot_scans_small(q, pmz, band) {
        SmallScans::Empty => Vec::new(),
        SmallScans::One(a, b) => vec![(a, b)],
        SmallScans::Many(v) => v,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Two slots: scans 0..4 isolate 500 +/- 10, scans 4..8 isolate 600 +/- 10. Scan `s`
    /// holds TOF indices 100, 200 and 300, each with intensity `s + 1`.
    pub(crate) fn frame() -> Frame {
        let mut f = Frame::default();
        let mut off = vec![0usize];
        for s in 0..8u32 {
            for t in [100u32, 200, 300] {
                f.tof_indices.push(t);
                f.intensities.push(s + 1);
            }
            off.push(f.tof_indices.len());
        }
        f.scan_offsets = off;
        f.quadrupole_settings = Arc::new(QuadrupoleSettings {
            index: 1,
            scan_starts: vec![0, 4],
            scan_ends: vec![4, 8],
            isolation_mz: vec![500.0, 600.0],
            isolation_width: vec![20.0, 20.0],
            collision_energy: vec![0.0, 0.0],
        });
        f
    }

    fn collect_events(
        fr: &TofFrame,
        scans: &[(usize, usize)],
        t_lo: u32,
        t_hi: u32,
        n_scans: usize,
    ) -> Vec<(usize, u32, u64)> {
        let mut out = Vec::new();
        fr.visit(scans, t_lo, t_hi, n_scans, |sc, tof, w| {
            out.push((sc, tof, w as u64));
        });
        out
    }

    #[test]
    fn first_at_equals_the_whole_frame_search() {
        let mut f = frame();
        // Events across several buckets, one on a bucket edge, and an empty bucket between.
        f.tof_indices[0] = 64;
        f.tof_indices[1] = 1000;
        let fr = TofFrame::new(f).unwrap();
        let all = collect_events(&fr, &[(0, 8)], 0, MAX_TOF, 8);
        for t in 0..1200u32 {
            let want = all.partition_point(|&(_, tof, _)| tof < t);
            assert_eq!(fr.first_at(t), want, "t = {t}");
        }
        let empty = TofFrame::new(Frame {
            scan_offsets: vec![0],
            ..Frame::default()
        })
        .unwrap();
        assert_eq!(empty.first_at(0), 0);
        assert_eq!(empty.first_at(500), 0);
    }

    #[test]
    fn a_tof_interval_without_an_index_is_the_empty_window() {
        // An ordinary interval: the indices inside it, as before.
        assert_eq!(tof_window_of(99.2, 103.7), (100, 103));
        assert_eq!(tof_window_of(-3.5, 7.9), (0, 7));
        assert_eq!(tof_window_of(100.0, 100.0), (100, 100));
        // Nothing inside: not a number, wholly below 0, or between two indices. `(1, 0)`
        // holds no index; `(0, 0)`, which the clamp gave, is TOF index 0.
        for (lo, hi) in [
            (f64::NAN, 5.0),
            (2.0, f64::NAN),
            (f64::NEG_INFINITY, f64::INFINITY),
            (-9.0, -1.0),
            (100.2, 100.8),
        ] {
            assert_eq!(tof_window_of(lo, hi), (1, 0), "{lo} {hi}");
        }
        // The empty window visits no event, TOF index 0 included.
        let mut f = frame();
        f.tof_indices[0] = 0;
        let fr = TofFrame::new(f).unwrap();
        let mut n = 0;
        fr.visit(&[(0, 8)], 1, 0, 8, |_, _, _| n += 1);
        assert_eq!(n, 0);
        // And a bin width that is no width bins nothing.
        let im: Vec<f64> = (0..8).map(|s| 1.5 - 0.1 * s as f64).collect();
        for bin in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            let mut out = vec![0.0; 8];
            assert_eq!(
                bin_events(&fr, &[(0, 8)], 200, 200, &im, 0.75, bin, &mut out),
                0.0
            );
            assert!(out.iter().all(|v| *v == 0.0));
        }
    }

    #[test]
    fn scan_band_takes_the_scans_inside_the_mobility_interval() {
        let im = [1.4, 1.3, 1.2, 1.1, 1.0, 0.9];
        assert_eq!(scan_band(&im, 1.05, 1.25), (2, 4));
        assert_eq!(scan_band(&im, 1.0, 1.1), (3, 5));
        assert_eq!(scan_band(&im, 2.0, 3.0), (0, 0));
        assert_eq!(scan_band(&im, 0.1, 0.2), (6, 6));
    }

    #[test]
    fn slot_scans_keeps_the_covering_slot_clipped_to_the_band() {
        let f = frame();
        let q = &f.quadrupole_settings;
        assert_eq!(slot_scans(q, 505.0, (0, 8)), vec![(0, 4)]);
        assert_eq!(slot_scans(q, 605.0, (2, 6)), vec![(4, 6)]);
        assert_eq!(slot_scans(q, 700.0, (0, 8)), vec![]);
        assert_eq!(slot_scans(q, 505.0, (5, 8)), vec![]);
    }

    #[test]
    fn slot_scans_merges_overlapping_slots() {
        let q = QuadrupoleSettings {
            index: 1,
            scan_starts: vec![0, 2],
            scan_ends: vec![4, 6],
            isolation_mz: vec![500.0, 505.0],
            isolation_width: vec![20.0, 20.0],
            collision_energy: vec![0.0, 0.0],
        };
        assert_eq!(slot_scans(&q, 502.0, (0, 8)), vec![(0, 6)]);
    }

    #[test]
    fn bin_events_bins_by_scan_mobility_and_conserves_the_window_sum() {
        let f = TofFrame::new(frame()).unwrap();
        // Scan s at 1/K0 1.5 - 0.1 s: scans 0..8 span 1.5 down to 0.8.
        let im: Vec<f64> = (0..8).map(|s| 1.5 - 0.1 * s as f64).collect();
        // One bin per scan, offset by half a bin so no 1/K0 sits on a bin edge.
        let (lo, bin) = (0.75, 0.1);
        let mut out = vec![0.0; 8];
        let got = bin_events(&f, &[(0, 8)], 200, 200, &im, lo, bin, &mut out);
        // TOF 200 in scan s has intensity s + 1, and scan s falls in bin 7 - s.
        assert_eq!(out, vec![8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]);
        let s = sum_events(&f, &[(0, 8)], 200, 200, &im);
        assert_eq!(got, s.inten);
        // The binned centre of mass is the weighted 1/K0 of sum_events (here exactly: one
        // scan per bin, at the bin centre).
        let com: f64 = out
            .iter()
            .enumerate()
            .map(|(k, w)| w * (lo + (k as f64 + 0.5) * bin))
            .sum::<f64>()
            / got;
        assert!((com - s.imw / s.inten).abs() < 1e-9);
        // Coarser bins, two scans per bin: the same total.
        let mut two = vec![0.0; 4];
        bin_events(&f, &[(0, 8)], 100, 300, &im, lo, 0.2, &mut two);
        let total = sum_events(&f, &[(0, 8)], 100, 300, &im).inten;
        assert_eq!(two.iter().sum::<f64>(), total);
    }

    #[test]
    fn bin_events_clips_to_the_slot_scans_and_counts_overlapping_slots_once() {
        let mut fr = frame();
        // Two overlapping slots that both hold 502: scans 0..5 and 3..8.
        fr.quadrupole_settings = Arc::new(QuadrupoleSettings {
            index: 1,
            scan_starts: vec![0, 3],
            scan_ends: vec![5, 8],
            isolation_mz: vec![500.0, 505.0],
            isolation_width: vec![20.0, 20.0],
            collision_energy: vec![0.0, 0.0],
        });
        let f = TofFrame::new(fr).unwrap();
        let im: Vec<f64> = (0..8).map(|s| 1.5 - 0.1 * s as f64).collect();
        let scans = slot_scans(f.quad(), 502.0, (0, 8));
        assert_eq!(scans, vec![(0, 8)]);
        let mut out = vec![0.0; 8];
        // Every scan once: 1 + 2 + ... + 8, though scans 3 and 4 lie in both slots.
        assert_eq!(
            bin_events(&f, &scans, 300, 300, &im, 0.75, 0.1, &mut out),
            36.0
        );
        // A precursor only the second slot holds: its scans 3..8 alone, bins 0..5.
        let scans = slot_scans(f.quad(), 514.0, (0, 8));
        assert_eq!(scans, vec![(3, 8)]);
        let mut out = vec![0.0; 8];
        bin_events(&f, &scans, 300, 300, &im, 0.75, 0.1, &mut out);
        assert_eq!(out, vec![8.0, 7.0, 6.0, 5.0, 4.0, 0.0, 0.0, 0.0]);
        // Events outside the bin range are dropped, not clamped into the edge bins: bins
        // [1.25, 1.35) and [1.35, 1.45) hold scans 2 and 1 only.
        let mut out = vec![0.0; 2];
        let got = bin_events(&f, &[(0, 8)], 300, 300, &im, 1.25, 0.1, &mut out);
        assert_eq!((out, got), (vec![3.0, 2.0], 5.0));
    }

    #[test]
    fn scan_mobilities_is_the_converter_per_scan_and_refuses_a_rising_axis() {
        let im_of = |s: f64| 1.6 - 0.001 * s;
        let v = scan_mobilities(900, im_of, "x.d").unwrap();
        assert_eq!(v.len(), 900);
        assert!(v.iter().enumerate().all(|(s, &x)| x == im_of(s as f64)));
        assert!(scan_mobilities(3, |s| 1.0 + s, "x.d").is_err());
        assert!(scan_mobilities(3, |_| 1.0, "x.d").is_err());
    }

    #[test]
    fn sum_events_sums_the_tof_window_over_the_scans_with_weighted_mobility() {
        let f = TofFrame::new(frame()).unwrap();
        let im: Vec<f64> = (0..8).map(|s| 1.5 - 0.1 * s as f64).collect();
        // Scans 1..3, TOF 150..=300: TOF 200 and 300 in scans 1 and 2, 2*2 + 2*3 = 10.
        let s = sum_events(&f, &[(1, 3)], 150, 300, &im);
        assert_eq!((s.inten, s.n), (10.0, 4));
        assert!((s.imw / s.inten - (4.0 * 1.4 + 6.0 * 1.3) / 10.0).abs() < 1e-12);
        assert!((s.tofw / s.inten - 250.0).abs() < 1e-12);
        // An empty TOF window and a band past the last scan sum to nothing.
        assert_eq!(sum_events(&f, &[(0, 8)], 101, 199, &im), Sum::default());
        assert_eq!(sum_events(&f, &[(9, 12)], 0, 999, &im), Sum::default());
    }

    fn build_synthetic_frame(n_scans: usize, events: &[(usize, u32, u32)]) -> Frame {
        let mut by_scan: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_scans];
        for &(sc, tof, inten) in events {
            by_scan[sc].push((tof, inten));
        }
        let mut f = Frame::default();
        let mut off = Vec::with_capacity(n_scans + 1);
        off.push(0);
        for sc_ev in by_scan {
            for (tof, inten) in sc_ev {
                f.tof_indices.push(tof);
                f.intensities.push(inten);
            }
            off.push(f.tof_indices.len());
        }
        f.scan_offsets = off;
        f.quadrupole_settings = Arc::new(QuadrupoleSettings {
            index: 1,
            scan_starts: vec![0, n_scans / 2],
            scan_ends: vec![n_scans / 2, n_scans],
            isolation_mz: vec![500.0, 600.0],
            isolation_width: vec![20.0, 20.0],
            collision_energy: vec![0.0, 0.0],
        });
        f
    }

    fn assert_sum_variants_match(
        fr: &TofFrame,
        scans: &[(usize, usize)],
        t_lo: u32,
        t_hi: u32,
        scan_im: &[f64],
        reference: &[(u32, usize, u32)],
    ) {
        let mut want = Sum::default();
        let mut want_ev = Vec::new();
        for &(tof, sc, inten) in reference {
            if (t_lo..=t_hi).contains(&tof)
                && sc < scan_im.len()
                && scans.iter().any(|&(a, b)| (a..b).contains(&sc))
            {
                let w = inten as f64;
                want.inten += w;
                want.imw += w * scan_im[sc];
                want.tofw += w * tof as f64;
                want.n += 1;
                want_ev.push((sc, tof, inten as u64));
            }
        }
        let got_ev = collect_events(fr, scans, t_lo, t_hi, scan_im.len());
        assert_eq!(got_ev, want_ev, "visit mismatch [{t_lo}, {t_hi}] {scans:?}");
        let s = sum_events(fr, scans, t_lo, t_hi, scan_im);
        assert_eq!(s.inten.to_bits(), want.inten.to_bits());
        assert_eq!(s.imw.to_bits(), want.imw.to_bits());
        assert_eq!(s.tofw.to_bits(), want.tofw.to_bits());
        assert_eq!(s.n, want.n);
        let s_nt = sum_events_no_tof(fr, scans, t_lo, t_hi, scan_im);
        assert_eq!(s_nt.inten.to_bits(), want.inten.to_bits());
        assert_eq!(s_nt.imw.to_bits(), want.imw.to_bits());
        assert_eq!(s_nt.tofw.to_bits(), 0.0f64.to_bits());
        assert_eq!(s_nt.n, want.n);
        let (ti, tofw, tn) = sum_events_tof_n(fr, scans, t_lo, t_hi, scan_im.len());
        assert_eq!(ti.to_bits(), want.inten.to_bits());
        assert_eq!(tofw.to_bits(), want.tofw.to_bits());
        assert_eq!(tn, want.n);
        let (ii, in_) = sum_events_inten_n(fr, scans, t_lo, t_hi, scan_im.len());
        assert_eq!(ii.to_bits(), want.inten.to_bits());
        assert_eq!(in_, want.n);
    }

    #[test]
    fn compact_and_wide_match_reference_across_overflows_and_edges() {
        let intens = [0u32, 1, 65_534, 65_535, 65_536, 1_000_000, u32::MAX];
        for (n_scans, expect_compact) in [(1024usize, true), (1025usize, false)] {
            let mut raw_ev: Vec<(usize, u32, u32)> = Vec::new();
            let tofs = [0u32, 63, 64, 127, 128, 500, MAX_TOF];
            for (ti, &tof) in tofs.iter().enumerate() {
                let sc = match ti {
                    0 => 0,
                    6 => n_scans - 1,
                    k => (k * 137) % n_scans,
                };
                for &inten in &intens {
                    raw_ev.push((sc, tof, inten));
                }
            }
            // Duplicate (tof, scan) overflowing events pushed in reversed intensity order.
            let dup_sc = n_scans - 1;
            raw_ev.push((dup_sc, 128, u32::MAX));
            raw_ev.push((dup_sc, 128, 65_536));
            raw_ev.push((dup_sc, 128, 65_535));
            raw_ev.push((dup_sc, 128, 17));
            let mut reference: Vec<(u32, usize, u32)> =
                raw_ev.iter().map(|&(sc, tof, i)| (tof, sc, i)).collect();
            reference.sort_unstable();
            let fr = TofFrame::new(build_synthetic_frame(n_scans, &raw_ev)).unwrap();
            assert_eq!(matches!(fr.events, Events::Compact { .. }), expect_compact);
            let mut check_tofs = vec![
                0u32, 1, 62, 63, 64, 65, 126, 127, 128, 129, 256, 499, 500, 501,
            ];
            check_tofs.extend([MAX_TOF - 1, MAX_TOF, MAX_TOF + 1]);
            for t in check_tofs {
                let want = reference.partition_point(|&(tof, _, _)| tof < t);
                assert_eq!(fr.first_at(t), want, "n_scans={n_scans} t={t}");
            }
            let scan_im: Vec<f64> = (0..n_scans).map(|s| 1.8 - 0.001 * s as f64).collect();
            for scans in [
                vec![(0, n_scans)],
                vec![(0, 1)],
                vec![(n_scans - 1, n_scans)],
                vec![(10, 300), (600, n_scans)],
            ] {
                for (lo, hi) in [
                    (0, 0),
                    (0, 63),
                    (63, 64),
                    (127, 128),
                    (0, MAX_TOF),
                    (64, 500),
                ] {
                    assert_sum_variants_match(&fr, &scans, lo, hi, &scan_im, &reference);
                }
            }
        }
    }

    #[test]
    fn new_tof_band_and_new_for_scans_are_bit_identical_to_full_frame() {
        let mut raw_ev = Vec::new();
        for sc in 0..16usize {
            for tof in [0u32, 63, 64, 200, 255, 256, 1024, 2048] {
                let inten = if tof == 200 {
                    70_000 + sc as u32
                } else {
                    (sc as u32 + 1) * 10
                };
                raw_ev.push((sc, tof, inten));
            }
        }
        let scan_im: Vec<f64> = (0..16).map(|s| 1.5 - 0.05 * s as f64).collect();
        let full = TofFrame::new(build_synthetic_frame(16, &raw_ev)).unwrap();
        let band = TofFrame::new_tof_band(build_synthetic_frame(16, &raw_ev), 64, 255).unwrap();
        assert_eq!(band.bucket_base, 1);
        assert!(band.lut.len() < full.lut.len());
        for (lo, hi) in [(64, 64), (64, 255), (150, 200), (199, 255)] {
            assert_eq!(
                collect_events(&band, &[(0, 16)], lo, hi, 16),
                collect_events(&full, &[(0, 16)], lo, hi, 16)
            );
            assert_eq!(
                sum_events(&band, &[(0, 16)], lo, hi, &scan_im),
                sum_events(&full, &[(0, 16)], lo, hi, &scan_im)
            );
        }
        let empty = TofFrame::new_tof_band(build_synthetic_frame(16, &raw_ev), 300, 100).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.bucket_base, 0);
        assert_eq!(empty.lut, vec![0]);

        // Unsorted, overlapping, and out-of-bounds scan ranges must never double-count.
        let scanned = TofFrame::new_for_scans(
            build_synthetic_frame(16, &raw_ev),
            &[(6, 12), (2, 8), (14, 99)],
        )
        .unwrap();
        assert_eq!(
            collect_events(&scanned, &[(0, 16)], 0, 4096, 16),
            collect_events(&full, &[(2, 12), (14, 16)], 0, 4096, 16)
        );
    }

    #[test]
    fn merge_and_roundtrip_encode_decode_preserve_exact_events_and_overflows() {
        for n_scans in [16usize, 1025usize] {
            let mut raw_ev = Vec::new();
            let slots = [(0, 4), (4, 8), (8, n_scans)];
            for sc in 0..n_scans {
                if sc < 8 || sc >= n_scans - 4 {
                    for (k, &tof) in [0u32, 63, 64, 192, 193, 2000].iter().enumerate() {
                        let inten = match (sc % 3, k % 2) {
                            (0, 0) => 65_535 + sc as u32,
                            (1, 0) => u32::MAX,
                            _ => 100 + k as u32,
                        };
                        raw_ev.push((sc, tof, inten));
                    }
                }
            }
            // Add identical (tof, scan) overflowing entries split across disjoint scan ranges.
            let full_frame = build_synthetic_frame(n_scans, &raw_ev);
            let full = TofFrame::new(build_synthetic_frame(n_scans, &raw_ev)).unwrap();
            let quad = full_frame.quadrupole_settings.clone();
            let mut merged: Option<TofFrame> = None;
            for &(a, b) in &slots {
                let part = TofFrame::from_frame_scans_ref(&full_frame, &[(a, b)]).unwrap();
                let mut buf = Vec::new();
                part.encode_to(&mut buf);
                let (decoded, consumed) = TofFrame::decode_from(&buf, quad.clone()).unwrap();
                assert_eq!(consumed, buf.len());
                merged = Some(match merged {
                    None => decoded,
                    Some(prev) => TofFrame::merge(prev, decoded),
                });
            }
            let merged = merged.unwrap();
            let scan_im: Vec<f64> = (0..n_scans).map(|s| 1.8 - 0.0005 * s as f64).collect();
            assert_eq!(
                collect_events(&merged, &[(0, n_scans)], 0, 5000, n_scans),
                collect_events(&full, &[(0, n_scans)], 0, 5000, n_scans)
            );
            assert_eq!(
                sum_events(&merged, &[(0, n_scans)], 0, 5000, &scan_im),
                sum_events(&full, &[(0, n_scans)], 0, 5000, &scan_im)
            );
        }
    }

    #[test]
    fn first_at_binary_search_matches_dense_bucket_reference() {
        let mut raw_ev = Vec::new();
        for off in 0..64u32 {
            for sc in 0..4usize {
                raw_ev.push((sc, 128 + off, 10 + off + sc as u32));
            }
        }
        assert!(raw_ev.len() > LINEAR_SEARCH_CUTOFF);
        let mut reference: Vec<(u32, usize, u32)> =
            raw_ev.iter().map(|&(sc, tof, i)| (tof, sc, i)).collect();
        reference.sort_unstable();
        let fr = TofFrame::new(build_synthetic_frame(8, &raw_ev)).unwrap();
        for t in 120..200u32 {
            let want = reference.partition_point(|&(tof, _, _)| tof < t);
            assert_eq!(fr.first_at(t), want, "t = {t}");
        }
    }

    #[test]
    fn slot_scans_small_matches_slot_scans() {
        let q = QuadrupoleSettings {
            index: 1,
            scan_starts: vec![0, 4, 6, 10],
            scan_ends: vec![4, 8, 9, 14],
            isolation_mz: vec![500.0, 600.0, 605.0, 700.0],
            isolation_width: vec![20.0, 20.0, 20.0, 20.0],
            collision_energy: vec![0.0; 4],
        };
        let mut one_buf = [(0usize, 0usize); 1];
        for (pmz, band) in [
            (400.0, (0, 14)),
            (500.0, (0, 14)),
            (500.0, (2, 10)),
            (602.0, (0, 14)),
            (700.0, (0, 14)),
        ] {
            let small = slot_scans_small(&q, pmz, band);
            assert_eq!(
                small.as_slice(&mut one_buf),
                slot_scans(&q, pmz, band).as_slice()
            );
        }
        // Two disjoint slots covering the same m/z produce SmallScans::Many.
        let disjoint = QuadrupoleSettings {
            index: 1,
            scan_starts: vec![0, 8],
            scan_ends: vec![3, 11],
            isolation_mz: vec![500.0, 500.0],
            isolation_width: vec![20.0, 20.0],
            collision_energy: vec![0.0; 2],
        };
        let small = slot_scans_small(&disjoint, 500.0, (0, 12));
        assert_eq!(small, SmallScans::Many(vec![(0, 3), (8, 11)]));
        assert_eq!(
            small.as_slice(&mut one_buf),
            slot_scans(&disjoint, 500.0, (0, 12)).as_slice()
        );
    }

    #[test]
    fn visit_no_tof_matches_visit_across_compact_and_wide() {
        for (n_scans, expect_compact) in [(1024usize, true), (1025usize, false)] {
            let mut raw_ev = Vec::new();
            for &tof in &[0u32, 63, 64, 128, 255, 256, 500, MAX_TOF] {
                for &inten in &[0u32, 1, 65_534, 65_535, 65_536, 1_000_000, u32::MAX] {
                    raw_ev.push((tof as usize % n_scans, tof, inten));
                }
            }
            raw_ev.push((n_scans - 1, 128, u32::MAX));
            raw_ev.push((n_scans - 1, 128, 65_535));
            raw_ev.push((n_scans - 1, 128, 17));
            let fr = TofFrame::new(build_synthetic_frame(n_scans, &raw_ev)).unwrap();
            assert_eq!(matches!(fr.events, Events::Compact { .. }), expect_compact);
            for scans in [
                vec![(0, n_scans)],
                vec![(0, 1)],
                vec![(n_scans - 1, n_scans)],
                vec![(10, 300), (600, n_scans)],
            ] {
                for (lo, hi) in [
                    (0, 0),
                    (63, 64),
                    (127, 128),
                    (64, 500),
                    (0, MAX_TOF),
                    (10, 5),
                ] {
                    let mut want = Vec::new();
                    fr.visit(&scans, lo, hi, n_scans, |sc, _, w| {
                        want.push((sc, w.to_bits()));
                    });
                    let mut got = Vec::new();
                    fr.visit_no_tof(&scans, lo, hi, n_scans, |sc, w| {
                        got.push((sc, w.to_bits()));
                    });
                    assert_eq!(got, want, "n_scans={n_scans} scans={scans:?} [{lo}, {hi}]");
                }
            }
        }
    }

    #[test]
    fn slot_scans_small_merges_overlapping_and_adjacent_inline() {
        let make_q = |starts: Vec<usize>, ends: Vec<usize>| QuadrupoleSettings {
            index: 1,
            scan_starts: starts,
            scan_ends: ends.clone(),
            isolation_mz: vec![500.0; ends.len()],
            isolation_width: vec![20.0; ends.len()],
            collision_energy: vec![0.0; ends.len()],
        };
        let mut one_buf = [(0usize, 0usize); 1];

        let overlapping = make_q(vec![0, 2], vec![5, 8]);
        let s = slot_scans_small(&overlapping, 500.0, (0, 12));
        assert_eq!(s, SmallScans::One(0, 8));
        assert_eq!(
            s.as_slice(&mut one_buf),
            slot_scans(&overlapping, 500.0, (0, 12)).as_slice()
        );

        let rev_overlap = make_q(vec![2, 0], vec![8, 5]);
        let s = slot_scans_small(&rev_overlap, 500.0, (0, 12));
        assert_eq!(s, SmallScans::One(0, 8));
        assert_eq!(
            s.as_slice(&mut one_buf),
            slot_scans(&rev_overlap, 500.0, (0, 12)).as_slice()
        );

        let touching = make_q(vec![0, 4], vec![4, 8]);
        let s = slot_scans_small(&touching, 500.0, (0, 12));
        assert_eq!(s, SmallScans::One(0, 8));
        assert_eq!(
            s.as_slice(&mut one_buf),
            slot_scans(&touching, 500.0, (0, 12)).as_slice()
        );

        let rev_touching = make_q(vec![4, 0], vec![8, 4]);
        let s = slot_scans_small(&rev_touching, 500.0, (0, 12));
        assert_eq!(s, SmallScans::One(0, 8));
        assert_eq!(
            s.as_slice(&mut one_buf),
            slot_scans(&rev_touching, 500.0, (0, 12)).as_slice()
        );

        let two_merge_one_disjoint = make_q(vec![0, 2, 10], vec![4, 6, 12]);
        let s = slot_scans_small(&two_merge_one_disjoint, 500.0, (0, 14));
        assert_eq!(s, SmallScans::Many(vec![(0, 6), (10, 12)]));
        assert_eq!(
            s.as_slice(&mut one_buf),
            slot_scans(&two_merge_one_disjoint, 500.0, (0, 14)).as_slice()
        );

        let bridged = make_q(vec![0, 6, 3], vec![3, 9, 6]);
        let s = slot_scans_small(&bridged, 500.0, (0, 12));
        assert_eq!(s, SmallScans::One(0, 9));
        assert_eq!(
            s.as_slice(&mut one_buf),
            slot_scans(&bridged, 500.0, (0, 12)).as_slice()
        );
    }
}
