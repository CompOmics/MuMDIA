//! Q1-deconvolved evidence of scanning-quadrupole spectra (`features.q1_deconvolved`).
//!
//! In a SCIEX ZT Scan DIA run the quadrupole sweeps the precursor range once a cycle in steps
//! far smaller than its window, so a fragment ion shows up at one m/z in a run of consecutive
//! steps of a cycle, centred where its precursor sits on the sweep. A peak can therefore be
//! given a Q1 position of its own, before any candidate is considered: the centroid of the
//! trace it belongs to along the Q1 axis. This module computes that position for every MS2
//! peak of a run ([`Q1Dec::build`]), and a peak is consistent with a candidate when its
//! position lies within a tolerance of the candidate's expected Q1 centre, so a fragment m/z
//! that another precursor shares, transmitted around that precursor's Q1 position, is told
//! apart ([`row_evidence`]). The hard counts that kept only the consistent peaks
//! (`extract.q1_deconvolved`, `search_seed.q1_deconvolved`) lost identifications and were
//! removed in 0.15.0 (docs/37_ztscan.md, section 10.3).
//!
//! **Traces.** Within one cycle, a peak of step `s` and a peak of step `s + 1` are linked when
//! each is the other's nearest within the fragment tolerance (mutual nearest neighbours, so a
//! trace is a chain and never branches). A chain is split where it falls below [`VALLEY`] of
//! the smaller of the maxima either side, so two precursors a few steps apart that share a
//! fragment m/z give two traces when the fragment's signal dips between them. Every peak of a
//! trace gets the trace's intensity-weighted mean step target; a peak linked to nothing is its
//! own trace, at its own step's target. Steps are kept apart throughout: nothing is summed
//! over a cycle (summing the steps of a cycle before deciding lost 13.7% of the
//! identifications, docs/09_extract.md, section 10).
//!
//! **Storage.** One signed byte per peak, the centroid minus the peak's own step target in
//! 1/[`UNITS_PER_STEP`] steps (+-15.9 steps), held beside the scans in memory by the stage
//! that reads it and never written: no spectra artifact changes, so with the keys off nothing
//! does.
//!
//! **The expected centre** of a candidate ([`expected_centre`]) is the mean m/z of its
//! precursor's averagine isotope envelope (the quadrupole transmits the whole envelope)
//! less the calibrated window offset (`rt_im_train.q1_calibrate`). The tolerance is learned
//! from the confident seed PSMs by the Q1 calibration (`q1_calibration.deconvolution`,
//! [`learn_tolerance`]), with [`SEED_TOL_STEPS`] as the nominal fallback.
//!
//! Deterministic: links, splits and centroids run in step and m/z order; ties keep the lower
//! index.

use mumdia_core::config::{interp_held, Q1FragModel};
use mumdia_core::constants::{ppm_bounds, AVERAGINE_LAMBDA_PER_DA, ISOTOPE_SPACING, PROTON};
use mumdia_core::types::{Ms2Scan, Peak};
use rayon::prelude::*;
use serde_json::json;

use super::q1frag::{isotope_weights, offset_mz, CandQ1, FragQ1, Q1Grid, ISOTOPES};
use crate::calibrate::{percentile, MAD_TO_SIGMA};
use crate::spectra::{Ms2View, ScanPeaks};

/// Units of a stored centroid offset per step.
pub const UNITS_PER_STEP: f64 = 8.0;
/// A trace is split where it falls below this share of the smaller of the maxima either side.
pub const VALLEY: f64 = 0.5;
/// The nominal tolerance (steps) on a peak's Q1 centroid against the candidate's expected
/// centre, which the Q1 calibration falls back to when it cannot learn one. The calibrated
/// offset of the K562 ZT Scan runs stays within 0.4 steps of the nominal window across the
/// precursor range (docs/08, section 4h).
pub const SEED_TOL_STEPS: f64 = 2.0;
/// The fallback tolerance rule without decoys: median plus this many robust standard
/// deviations of the anchors' peaks' centroid offsets.
pub const TOL_SIGMAS: f64 = 3.0;
/// The smallest tolerance learned (steps).
pub const MIN_TOL_STEPS: f64 = 0.5;
/// Most anchors, and most decoys, the tolerance is learned from (every k-th above it).
pub const LEARN_ANCHORS: usize = 3_000;
/// Steps read beyond the calibrated window's reach on each side when the tolerance is
/// learned, so the traces of the anchors' covering steps are not cut short.
pub const LEARN_MARGIN_STEPS: f64 = 6.0;

const NONE: u32 = u32::MAX;

#[inline]
fn nearest_all_indexed_into(
    na: usize,
    mz_a: impl Fn(usize) -> f32,
    nb: usize,
    mz_b: impl Fn(usize) -> f32,
    tol_ppm: f64,
    out: &mut Vec<u32>,
) {
    out.clear();
    if na == 0 {
        return;
    }
    out.resize(na, NONE);
    if nb == 0 {
        return;
    }
    let mut j = 0usize;
    for (i, slot) in out.iter_mut().enumerate() {
        let x = mz_a(i) as f64;
        let (lo, hi) = ppm_bounds(x, tol_ppm);
        while j < nb && (mz_b(j) as f64) < lo {
            j += 1;
        }
        let (mut k, mut best, mut bd) = (j, NONE, f64::MAX);
        while k < nb && (mz_b(k) as f64) <= hi {
            let d = (mz_b(k) as f64 - x).abs();
            if d < bd {
                bd = d;
                best = k as u32;
            }
            k += 1;
        }
        *slot = best;
    }
}

/// For every peak of `a` (m/z ascending), the index of the nearest peak of `b` (m/z
/// ascending) within `tol_ppm`, [`NONE`] without one; the lower index on a tie. Linear.
/// Matches `(a, b)` once outside the two-pointer loop and writes into `out`.
fn nearest_all_views_into(a: ScanPeaks<'_>, b: ScanPeaks<'_>, tol_ppm: f64, out: &mut Vec<u32>) {
    match (a, b) {
        (ScanPeaks::AoS(a), ScanPeaks::AoS(b)) => {
            nearest_all_indexed_into(a.len(), |i| a[i].mz, b.len(), |j| b[j].mz, tol_ppm, out)
        }
        (ScanPeaks::SoA { mz: a, .. }, ScanPeaks::SoA { mz: b, .. }) => {
            nearest_all_indexed_into(a.len(), |i| a[i], b.len(), |j| b[j], tol_ppm, out)
        }
        (ScanPeaks::AoS(a), ScanPeaks::SoA { mz: b, .. }) => {
            nearest_all_indexed_into(a.len(), |i| a[i].mz, b.len(), |j| b[j], tol_ppm, out)
        }
        (ScanPeaks::SoA { mz: a, .. }, ScanPeaks::AoS(b)) => {
            nearest_all_indexed_into(a.len(), |i| a[i], b.len(), |j| b[j].mz, tol_ppm, out)
        }
    }
}

/// Mutual-nearest links from `a` to `b`, written in place into `ab` reusing `ba` as scratch.
fn mutual_links_views_into(
    a: ScanPeaks<'_>,
    b: ScanPeaks<'_>,
    tol_ppm: f64,
    ab: &mut Vec<u32>,
    ba: &mut Vec<u32>,
) {
    nearest_all_views_into(a, b, tol_ppm, ab);
    if a.is_empty() || b.is_empty() {
        return;
    }
    nearest_all_views_into(b, a, tol_ppm, ba);
    for (i, slot) in ab.iter_mut().enumerate() {
        let k = *slot;
        if k == NONE || ba[k as usize] != i as u32 {
            *slot = NONE;
        }
    }
}

#[cfg(test)]
fn mutual_links(a: &[Peak], b: &[Peak], tol_ppm: f64) -> Vec<u32> {
    let (mut ab, mut ba) = (Vec::new(), Vec::new());
    mutual_links_views_into(
        ScanPeaks::AoS(a),
        ScanPeaks::AoS(b),
        tol_ppm,
        &mut ab,
        &mut ba,
    );
    ab
}

/// Zero-allocation callback equivalent of `segments_into`.
/// Yields `[a, b)` intervals in ascending order; yields `(0, 0)` when `v.is_empty()`.
#[inline]
fn for_each_segment(v: &[f64], mut f: impl FnMut(usize, usize)) {
    let n = v.len();
    let mut start = 0usize;
    // The maximum since the last split, over the points before `q`.
    let mut left = 0.0f64;
    for q in 0..n {
        if q >= 1 && q + 1 < n && v[q] < v[q - 1] && v[q] <= v[q + 1] {
            let mut k = q + 1;
            while k + 1 < n && v[k + 1] >= v[k] {
                k += 1;
            }
            if v[q] < VALLEY * left.min(v[k]) {
                f(start, q + 1);
                start = q + 1;
                left = 0.0;
                continue;
            }
        }
        left = left.max(v[q]);
    }
    f(start, n);
}

#[cfg(test)]
fn segments(v: &[f64]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for_each_segment(v, |a, b| out.push((a, b)));
    out
}

#[inline]
fn segment_centroid_steps<F: Fn(usize) -> usize>(
    v: &[f64],
    step_of: F,
    target: &[f64],
    a: usize,
    b: usize,
) -> f64 {
    let (mut sw, mut st) = (0.0f64, 0.0f64);
    for q in a..b {
        sw += v[q];
        st += v[q] * target[step_of(q)];
    }
    if sw > 0.0 {
        st / sw
    } else {
        (a..b).map(|q| target[step_of(q)]).sum::<f64>() / (b - a) as f64
    }
}

/// Reconstruct a peak's Q1 centroid (m/z) from `scan.window.target_mz` and its encoded offset.
#[inline]
pub fn centroid_from_offset(scan_target_mz: f64, off: i8, step_mz: f64) -> f64 {
    scan_target_mz + off as f64 / UNITS_PER_STEP * step_mz
}

/// Whether a peak with `scan.window.target_mz` and encoded offset `off` has its Q1 centroid
/// within `tol_mz` of `expected_centre`.
#[inline]
pub fn admits_offset(
    expected_centre: f64,
    tol_mz: f64,
    scan_target_mz: f64,
    off: i8,
    step_mz: f64,
) -> bool {
    (centroid_from_offset(scan_target_mz, off, step_mz) - expected_centre).abs() <= tol_mz
}

/// A centroid offset `dx` (m/z) at step spacing `step` as stored; 0 without a step to
/// measure it in (a sweep of one target).
#[inline]
fn encode(dx: f64, step: f64) -> i8 {
    if step.is_nan() || step <= 0.0 {
        return 0;
    }
    let u = (dx / step * UNITS_PER_STEP).round();
    u.clamp(-127.0, 127.0) as i8
}

#[derive(Clone, Copy)]
struct ChainNode {
    prev: u32,     // arena index of predecessor node, or NONE
    peak_idx: u32, // peak index within that node's step
}

#[derive(Default)]
struct AnnotateScratch {
    ab: Vec<u32>,
    ba: Vec<u32>,
    active_node: Vec<u32>,
    next_active: Vec<u32>,
    nodes: Vec<ChainNode>,
    free_list: Vec<u32>,
    chain_peaks: Vec<u32>,
    v: Vec<f64>,
}

impl AnnotateScratch {
    fn alloc_node(&mut self, prev: u32, peak_idx: u32) -> u32 {
        let node = ChainNode { prev, peak_idx };
        if let Some(id) = self.free_list.pop() {
            self.nodes[id as usize] = node;
            id
        } else {
            let id = self.nodes.len();
            assert!(
                id < NONE as usize,
                "q1dec chain arena exhausted u32 index space"
            );
            self.nodes.push(node);
            id as u32
        }
    }

    fn reset_cycle(&mut self) {
        self.nodes.clear();
        self.free_list.clear();
        self.active_node.clear();
        self.next_active.clear();
    }
}

fn annotate_run_views_with(
    peaks: &[ScanPeaks<'_>],
    target: &[f64],
    step: f64,
    tol_ppm: f64,
    scratch: &mut AnnotateScratch,
) -> Vec<Vec<i8>> {
    let n = peaks.len();
    if n == 0 {
        return Vec::new();
    }
    assert!(target.len() >= n, "q1dec target slice shorter than peaks");
    let mut out: Vec<Vec<i8>> = peaks.iter().map(|p| vec![0i8; p.len()]).collect();
    scratch.reset_cycle();
    scratch.active_node.resize(peaks[0].len(), NONE);

    for s in 0..n {
        let has_next = s + 1 < n;
        if has_next {
            mutual_links_views_into(
                peaks[s],
                peaks[s + 1],
                tol_ppm,
                &mut scratch.ab,
                &mut scratch.ba,
            );
            scratch.next_active.clear();
            scratch.next_active.resize(peaks[s + 1].len(), NONE);
        } else {
            scratch.next_active.clear();
        }
        let na = peaks[s].len();
        for i in 0..na {
            let head = scratch.active_node[i];
            let k = if has_next { scratch.ab[i] } else { NONE };
            if k == NONE {
                if head == NONE {
                    // Lone peak: output is already 0i8.
                    continue;
                }
                // Chain terminates at (s, i) with length >= 2.
                scratch.chain_peaks.clear();
                scratch.chain_peaks.push(i as u32);
                let mut cur = head;
                while cur != NONE {
                    let node = scratch.nodes[cur as usize];
                    scratch.chain_peaks.push(node.peak_idx);
                    scratch.free_list.push(cur);
                    cur = node.prev;
                }
                scratch.chain_peaks.reverse();
                let len = scratch.chain_peaks.len();
                debug_assert!(len >= 2 && len <= s + 1);
                let s0 = s + 1 - len;
                scratch.v.clear();
                scratch.v.extend(
                    scratch
                        .chain_peaks
                        .iter()
                        .enumerate()
                        .map(|(q, &pk_i)| peaks[s0 + q].intensity(pk_i as usize) as f64),
                );
                let v = &scratch.v;
                let chain_peaks = &scratch.chain_peaks;
                for_each_segment(v, |a, b| {
                    let cen = segment_centroid_steps(v, |q| s0 + q, target, a, b);
                    for (rel, &pk_i) in chain_peaks[a..b].iter().enumerate() {
                        let ss = s0 + a + rel;
                        out[ss][pk_i as usize] = encode(cen - target[ss], step);
                    }
                });
            } else {
                // Extend chain from (s, i) to (s + 1, k).
                let id = scratch.alloc_node(head, i as u32);
                debug_assert_eq!(scratch.next_active[k as usize], NONE);
                scratch.next_active[k as usize] = id;
            }
        }
        std::mem::swap(&mut scratch.active_node, &mut scratch.next_active);
    }
    out
}

/// The centroid offsets of a run of consecutive steps of one cycle over [`ScanPeaks`] views:
/// `peaks[s]` the peaks of step `s` (empty where the cycle has no scan of it), `target[s]` its
/// target. Returns, per step and peak, its trace's centroid minus the step's target, as stored.
pub fn annotate_run_views(
    peaks: &[ScanPeaks<'_>],
    target: &[f64],
    step: f64,
    tol_ppm: f64,
) -> Vec<Vec<i8>> {
    let mut scratch = AnnotateScratch::default();
    annotate_run_views_with(peaks, target, step, tol_ppm, &mut scratch)
}

/// The centroid offsets of a run of consecutive steps of one cycle: `peaks[s]` the peaks of
/// step `s` (empty where the cycle has no scan of it), `target[s]` its target. Returns, per
/// step and peak, its trace's centroid minus the step's target, as stored.
pub fn annotate_run(peaks: &[&[Peak]], target: &[f64], step: f64, tol_ppm: f64) -> Vec<Vec<i8>> {
    let views: Vec<ScanPeaks<'_>> = peaks.iter().map(|&p| ScanPeaks::AoS(p)).collect();
    annotate_run_views(&views, target, step, tol_ppm)
}

/// The step spacing of a sweep: the median spacing of its targets.
pub fn grid_step(target: &[f64]) -> f64 {
    let d: Vec<f64> = target.windows(2).map(|w| w[1] - w[0]).collect();
    if d.is_empty() {
        0.0
    } else {
        percentile(&d, 0.5)
    }
}

/// Every MS2 peak's Q1 centroid of one run's scans.
pub struct Q1Dec {
    /// By `scan_index`, per peak: its trace's centroid minus the scan's own step target, in
    /// 1/[`UNITS_PER_STEP`] steps; empty for a scan outside the sweep (and for the MS1 scan
    /// indices between the MS2 ones). Keyed by the scan's own index rather than its position
    /// in a stage's slice, so a lent slice and every probe site read it alike.
    off: Vec<Vec<i8>>,
    /// The sweep's step spacing (m/z).
    pub step_mz: f64,
}

impl Q1Dec {
    /// The centroids of every peak of `scans` on the sweep `grid` (its cycles in parallel),
    /// linking peaks within `tol_ppm`.
    pub fn build<'a>(scans: impl Into<Ms2View<'a>>, grid: &Q1Grid, tol_ppm: f64) -> Q1Dec {
        let scans: Ms2View<'a> = scans.into();
        let step = grid_step(&grid.target);
        let per_cycle: Vec<Vec<(u32, Vec<i8>)>> = (0..grid.n_cycles)
            .into_par_iter()
            .map_init(
                || (AnnotateScratch::default(), Vec::new(), Vec::new()),
                |(scratch, rows, peaks), c| {
                    rows.clear();
                    rows.extend((0..grid.n_steps).map(|s| grid.scan(c as u32, s as u32)));
                    peaks.clear();
                    peaks.extend(
                        rows.iter()
                            .map(|r| r.map_or(ScanPeaks::AoS(&[]), |si| scans.peaks(si))),
                    );
                    let off = annotate_run_views_with(peaks, &grid.target, step, tol_ppm, scratch);
                    rows.iter()
                        .zip(off)
                        .filter_map(|(r, o)| r.map(|si| (si as u32, o)))
                        .collect()
                },
            )
            .collect();
        let n = (0..scans.len())
            .map(|si| scans.scan_index(si) as usize + 1)
            .max()
            .unwrap_or(0);
        let mut off = vec![Vec::new(); n];
        for cyc in per_cycle {
            for (si, o) in cyc {
                off[scans.scan_index(si as usize) as usize] = o;
            }
        }
        Q1Dec { off, step_mz: step }
    }

    /// The Q1 centroid (target units, m/z) of peak `j` of `scan`.
    #[inline]
    pub fn centroid(&self, scan: &Ms2Scan, j: usize) -> f64 {
        let t = scan.window.target_mz;
        match self
            .off
            .get(scan.scan_index as usize)
            .and_then(|v| v.get(j))
        {
            Some(&o) => centroid_from_offset(t, o, self.step_mz),
            None => t,
        }
    }

    /// Whether peak `j` of `scan` has its Q1 centroid within `tol_mz` of `expected_centre`.
    #[inline]
    pub fn admits(&self, expected_centre: f64, tol_mz: f64, scan: &Ms2Scan, j: usize) -> bool {
        (self.centroid(scan, j) - expected_centre).abs() <= tol_mz
    }

    /// Bytes held (the offsets), for the log.
    pub fn bytes(&self) -> usize {
        self.off.iter().map(|v| v.len()).sum()
    }

    /// Payload bytes held by the centroid table (inner `i8` offsets plus the outer `Vec`
    /// spine), for extract's memory budget (`extract::loaded_bytes`).
    pub fn resident_bytes(&self) -> usize {
        crate::memlog::bytes_of_nested(&self.off)
    }

    /// The share of peaks that are linked to a neighbouring step (a nonzero offset or a
    /// trace centred on their own step cannot be told apart here, so this counts nonzero
    /// offsets), for the log.
    pub fn moved_share(&self) -> f64 {
        let (mut n, mut k) = (0usize, 0usize);
        for v in &self.off {
            n += v.len();
            k += v.iter().filter(|&&o| o != 0).count();
        }
        if n == 0 {
            0.0
        } else {
            k as f64 / n as f64
        }
    }
}

/// Borrowed inputs for on-demand Q1 trace deconvolution and evidence scoring.
#[derive(Clone, Copy)]
pub struct Q1DecCtx<'a> {
    pub grid: &'a Q1Grid,
    pub scans: Ms2View<'a>,
    pub step_mz: f64,
    pub tol_mz: f64,
    pub tol_ppm: f64,
}

impl<'a> Q1DecCtx<'a> {
    /// Build a context computing `step_mz = grid_step(&grid.target)` and
    /// `tol_mz = tol_steps * step_mz`.
    pub fn new(
        grid: &'a Q1Grid,
        scans: impl Into<Ms2View<'a>>,
        tol_steps: f64,
        tol_ppm: f64,
    ) -> Self {
        let step_mz = grid_step(&grid.target);
        let tol_mz = tol_steps * step_mz;
        Self {
            grid,
            scans: scans.into(),
            step_mz,
            tol_mz,
            tol_ppm,
        }
    }

    /// Build a context with precomputed `step_mz` and `tol_mz`.
    pub fn with_tol_mz(
        grid: &'a Q1Grid,
        scans: impl Into<Ms2View<'a>>,
        step_mz: f64,
        tol_mz: f64,
        tol_ppm: f64,
    ) -> Self {
        Self {
            grid,
            scans: scans.into(),
            step_mz,
            tol_mz,
            tol_ppm,
        }
    }
}

const CACHE_BUCKETS: usize = 1024;
const CACHE_WAYS: usize = 4;
#[cfg(test)]
const CACHE_SLOTS: usize = CACHE_BUCKETS * CACHE_WAYS; // 4096 * 16 B = 64 KiB

#[derive(Clone, Copy, Default)]
struct CacheSlot {
    key: u64,   // ((si as u64) << 32) | (peak_idx as u32 as u64)
    epoch: u32, // 0 = empty; live epoch is always >= 1
    off: i8,    // encoded offset in -127..=127
}

#[inline]
fn peak_cache_key(si: usize, peak_idx: usize) -> u64 {
    debug_assert!(si < u32::MAX as usize && peak_idx < u32::MAX as usize);
    ((si as u64) << 32) | (peak_idx as u32 as u64)
}

#[inline]
fn hash_peak_key(key: u64) -> usize {
    let mut x = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (x ^ (x >> 27)) as usize
}

struct PeakOffsetCache {
    slots: Vec<CacheSlot>,
    bucket_mask: usize, // power_of_two - 1
    epoch: u32,
    evict_cursor: u32,
}

impl Default for PeakOffsetCache {
    fn default() -> Self {
        Self::with_buckets(CACHE_BUCKETS) // 1024 * 4 = 4096 slots = 64 KiB
    }
}

impl PeakOffsetCache {
    fn with_buckets(buckets: usize) -> Self {
        debug_assert!(buckets.is_power_of_two() && buckets >= 1);
        Self {
            slots: Vec::new(),
            bucket_mask: buckets - 1,
            epoch: 1,
            evict_cursor: 0,
        }
    }

    #[inline]
    fn get(&self, key: u64) -> Option<i8> {
        if self.slots.is_empty() {
            return None;
        }
        let base = (hash_peak_key(key) & self.bucket_mask) * CACHE_WAYS;
        for slot in &self.slots[base..base + CACHE_WAYS] {
            if slot.epoch == self.epoch && slot.key == key {
                return Some(slot.off);
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, key: u64, off: i8) {
        if self.slots.is_empty() {
            let n_slots = (self.bucket_mask + 1) * CACHE_WAYS;
            self.slots.resize(n_slots, CacheSlot::default());
        }
        let base = (hash_peak_key(key) & self.bucket_mask) * CACHE_WAYS;
        for slot in &mut self.slots[base..base + CACHE_WAYS] {
            if slot.epoch != self.epoch || slot.key == key {
                slot.key = key;
                slot.epoch = self.epoch;
                slot.off = off;
                return;
            }
        }
        let v = (self.evict_cursor as usize) & (CACHE_WAYS - 1);
        self.evict_cursor = self.evict_cursor.wrapping_add(1);
        let slot = &mut self.slots[base + v];
        slot.key = key;
        slot.epoch = self.epoch;
        slot.off = off;
    }

    #[inline]
    fn clear(&mut self) {
        if self.slots.is_empty() {
            return;
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            for slot in &mut self.slots {
                slot.epoch = 0;
            }
            self.epoch = 1;
        }
    }
}

/// Reusable per-worker buffers and bounded 64 KiB (or 4 KiB via `Self::new_small`) 4-way
/// set-associative epoch-stamped cache for [`peak_offset_on_demand`],
/// `peak_offset_in_run_views`, and `row_evidence_*`.
///
/// Allocates lazily on first trace. `row_evidence_*` clears the cache on entry except
/// [`row_evidence_cand_from_patch_cached`], whose caller must keep `ctx` fixed and call
/// [`Self::clear_cache`] before switching runs; direct callers of [`peak_offset_on_demand`]
/// must also call [`Self::clear_cache`] before switching runs.
#[derive(Default)]
pub struct Q1DecScratch {
    left: Vec<(usize, usize, usize)>,  // (step, scan_idx, peak_idx)
    chain: Vec<(usize, usize, usize)>, // ascending step order
    v: Vec<f64>,
    cache: PeakOffsetCache,
}

impl Q1DecScratch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Smaller 4 KiB (64 x 4-way) lazy cache for short-lived parallel cycle workers in `q1cal`.
    pub(crate) fn new_small() -> Self {
        Self {
            left: Vec::new(),
            chain: Vec::new(),
            v: Vec::new(),
            cache: PeakOffsetCache::with_buckets(64),
        }
    }

    #[inline]
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Payload bytes currently allocated by the scratch buffers and peak-offset cache.
    pub fn resident_bytes(&self) -> usize {
        use crate::memlog::bytes_of;
        bytes_of(&self.left)
            + bytes_of(&self.chain)
            + bytes_of(&self.v)
            + bytes_of(&self.cache.slots)
    }
}

#[inline]
fn mutual_partner(
    from: ScanPeaks<'_>,
    to: ScanPeaks<'_>,
    from_idx: usize,
    tol_ppm: f64,
) -> Option<usize> {
    if to.is_empty() {
        return None;
    }
    let k = to.nearest_peak(from.mz(from_idx) as f64, tol_ppm)?;
    let back = from.nearest_peak(to.mz(k) as f64, tol_ppm)?;
    (back == from_idx).then_some(k)
}

/// Compute the encoded Q1 centroid offset (`-127..=127`) for peak `peak_idx` at `(cy, step)`
/// by walking its full mutual-nearest chain within cycle `cy`, matching [`Q1Dec::build`]
/// bit-for-bit. Returns `0` for out-of-sweep cells or out-of-bounds peak indices.
pub fn peak_offset_on_demand(
    ctx: &Q1DecCtx<'_>,
    cy: u32,
    step: u32,
    peak_idx: usize,
    scratch: &mut Q1DecScratch,
) -> i8 {
    let Some(si) = ctx.grid.scan(cy, step) else {
        return 0;
    };
    peak_offset_on_demand_scan(ctx, cy, step, si, peak_idx, scratch)
}

#[allow(clippy::too_many_arguments)]
fn peak_offset_trace<'a>(
    n_steps: usize,
    target: &[f64],
    step_mz: f64,
    tol_ppm: f64,
    step: usize,
    start_key: usize,
    start_peaks: ScanPeaks<'a>,
    peak_idx: usize,
    scratch: &mut Q1DecScratch,
    mut scan_at: impl FnMut(usize) -> Option<(usize, ScanPeaks<'a>)>,
) -> i8 {
    if peak_idx >= start_peaks.len() {
        return 0;
    }
    let key = peak_cache_key(start_key, peak_idx);
    if let Some(off) = scratch.cache.get(key) {
        return off;
    }

    // 1. Walk left within `0..step` along mutual-nearest links.
    scratch.left.clear();
    let (mut cur_s, mut cur_peaks, mut cur_i) = (step, start_peaks, peak_idx);
    while cur_s > 0 {
        let prev_s = cur_s - 1;
        let Some((prev_key, prev_peaks)) = scan_at(prev_s) else {
            break;
        };
        let Some(prev_i) = mutual_partner(cur_peaks, prev_peaks, cur_i, tol_ppm) else {
            break;
        };
        scratch.left.push((prev_s, prev_key, prev_i));
        cur_s = prev_s;
        cur_peaks = prev_peaks;
        cur_i = prev_i;
    }

    // 2. Assemble chain in strictly ascending step order.
    scratch.chain.clear();
    scratch.chain.extend(scratch.left.iter().rev().copied());
    let query_pos = scratch.chain.len();
    scratch.chain.push((step, start_key, peak_idx));

    // 3. Walk right within `(step + 1)..n_steps` along mutual-nearest links.
    let (mut cur_s, mut cur_peaks, mut cur_i) = (step, start_peaks, peak_idx);
    while cur_s + 1 < n_steps {
        let next_s = cur_s + 1;
        let Some((next_key, next_peaks)) = scan_at(next_s) else {
            break;
        };
        let Some(next_i) = mutual_partner(cur_peaks, next_peaks, cur_i, tol_ppm) else {
            break;
        };
        scratch.chain.push((next_s, next_key, next_i));
        cur_s = next_s;
        cur_peaks = next_peaks;
        cur_i = next_i;
    }

    // 4. Lone peak -> 0.
    if scratch.chain.len() == 1 {
        scratch.cache.insert(key, 0);
        return 0;
    }

    // 5. Split valleys via `for_each_segment`, compute exact centroids, cache all chain peaks.
    scratch.v.clear();
    for &(ss, _, pk_i) in &scratch.chain {
        let (_, pks) = scan_at(ss).expect("chain step visited earlier");
        scratch.v.push(pks.intensity(pk_i) as f64);
    }
    let mut answer = 0i8;
    let v = &scratch.v;
    let chain = &scratch.chain;
    let cache = &mut scratch.cache;
    for_each_segment(v, |a, b| {
        let cen = segment_centroid_steps(v, |q| chain[q].0, target, a, b);
        for (rel, &(ss, scan_key, pk_i)) in chain[a..b].iter().enumerate() {
            let off = encode(cen - target[ss], step_mz);
            cache.insert(peak_cache_key(scan_key, pk_i), off);
            if a + rel == query_pos {
                answer = off;
            }
        }
    });
    answer
}

fn peak_offset_on_demand_scan(
    ctx: &Q1DecCtx<'_>,
    cy: u32,
    step: u32,
    si: usize,
    peak_idx: usize,
    scratch: &mut Q1DecScratch,
) -> i8 {
    let start_peaks = ctx.scans.peaks(si);
    peak_offset_trace(
        ctx.grid.n_steps,
        &ctx.grid.target,
        ctx.step_mz,
        ctx.tol_ppm,
        step as usize,
        si,
        start_peaks,
        peak_idx,
        scratch,
        |s| {
            ctx.grid
                .scan(cy, s as u32)
                .map(|scan_i| (scan_i, ctx.scans.peaks(scan_i)))
        },
    )
}

/// On-demand counterpart to `annotate_run_views(peaks, target, step_mz, tol_ppm)[step][peak_idx]`,
/// tracing strictly within `0..peaks.len()` and memoizing chain peaks in `scratch`.
/// Callers MUST call `scratch.clear_cache()` whenever `(peaks, target, step_mz, tol_ppm)` changes.
pub(crate) fn peak_offset_in_run_views<'a>(
    peaks: &[ScanPeaks<'a>],
    target: &[f64],
    step_mz: f64,
    tol_ppm: f64,
    step: usize,
    peak_idx: usize,
    scratch: &mut Q1DecScratch,
) -> i8 {
    if step >= peaks.len() {
        return 0;
    }
    peak_offset_trace(
        peaks.len(),
        target,
        step_mz,
        tol_ppm,
        step,
        step,
        peaks[step],
        peak_idx,
        scratch,
        |s| peaks.get(s).map(|&p| (s, p)),
    )
}

/// Stack-allocated Poisson-averagine abundances for the first [`ISOTOPES`] peaks, matching
/// `mumdia_core::constants::averagine_isotopes(mass, ISOTOPES)` operation-for-operation.
#[inline]
fn averagine_isotopes_fixed(mass: f64) -> [f64; ISOTOPES] {
    let lambda = (AVERAGINE_LAMBDA_PER_DA * mass).max(0.0);
    let mut v = [0.0f64; ISOTOPES];
    let mut t = (-lambda).exp();
    for (k, slot) in v.iter_mut().enumerate() {
        if k > 0 {
            t *= lambda / k as f64;
        }
        *slot = t;
    }
    let s: f64 = v.iter().sum();
    if s > 0.0 {
        for x in &mut v {
            *x /= s;
        }
    }
    v
}

/// The expected Q1 centre (target units, m/z) of a precursor of m/z `pm` and charge `z`: the
/// mean m/z of its averagine isotope envelope, less the window offset of the calibrated model
/// `m` at `rt` (the nominal 0 without one). [`super::q1frag::CandQ1`] places its patch here.
pub fn expected_centre(m: Option<&Q1FragModel>, pm: f64, z: i32, rt: f64) -> f64 {
    let z = z.max(1);
    let sp = ISOTOPE_SPACING / z as f64;
    let pre = averagine_isotopes_fixed((pm - PROTON) * z as f64);
    let ipre: f64 = pre.iter().enumerate().map(|(i, w)| i as f64 * w).sum();
    pm + sp * ipre - m.map_or(0.0, |m| offset_mz(m, pm, None, rt))
}

/// The expected Q1 centre of fragment `fmz` (charge `fz`) of that precursor, the centre the
/// per-fragment decision ([`super::q1frag::CandQ1::new`]) reads it against: the precursor
/// isotopes that leave the fragment monoisotopic weigh more (a large fragment carries most
/// heavy atoms), so its centre lies below the envelope's, by up to about a step for a doubly
/// charged precursor of 2,000 Da.
pub fn fragment_centre(m: &Q1FragModel, pm: f64, z: i32, fmz: f64, fz: i32, rt: f64) -> f64 {
    fragment_centre_weights(m, pm, z, fmz, fz, rt).0
}

/// [`fragment_centre`], with the isotope weights it is computed from and their mean index.
pub(crate) fn fragment_centre_weights(
    m: &Q1FragModel,
    pm: f64,
    z: i32,
    fmz: f64,
    fz: i32,
    rt: f64,
) -> (f64, Vec<f64>, f64) {
    let z = z.max(1);
    let sp = ISOTOPE_SPACING / z as f64;
    let w = isotope_weights(pm, z, fmz, fz.max(1));
    let ibar: f64 = w.iter().enumerate().map(|(k, x)| k as f64 * x).sum();
    (pm + sp * ibar - offset_mz(m, pm, Some(fmz), rt), w, ibar)
}

/// Units of a stored fragment-centre shift per step.
pub const SHIFT_UNITS_PER_STEP: f64 = 16.0;

/// A fragment centre against its candidate's centre (m/z), as stored at step `step`; 0
/// without a step to measure it in.
pub fn encode_shift(dx: f64, step: f64) -> i8 {
    if step.is_nan() || step <= 0.0 {
        return 0;
    }
    (dx / step * SHIFT_UNITS_PER_STEP)
        .round()
        .clamp(-127.0, 127.0) as i8
}

const INLINE_OFFSET_TERMS: usize = 8;

/// Fill `out` with per-fragment expected Q1 centres (m/z) of one accepted candidate at
/// calibrated retention time `rt`, hoisting `"precursor_mz"` and `"rt"` offset-term
/// interpolations out of the fragment loop while preserving exact `0..m.offset_terms.len()`
/// summation order bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn candidate_fragment_centres_into(
    m: &Q1FragModel,
    cand: &CandQ1,
    pm: f64,
    z: i32,
    rt: f64,
    frag_mzs: &[f32],
    step: f64,
    out: &mut Vec<f64>,
) {
    debug_assert_eq!(cand.frags.len(), frag_mzs.len());
    let n_terms = m.offset_terms.len();
    let mut inline_terms = [0.0f64; INLINE_OFFSET_TERMS];
    let mut heap_terms = Vec::new();
    let terms: &mut [f64] = if n_terms <= INLINE_OFFSET_TERMS {
        &mut inline_terms[..n_terms]
    } else {
        heap_terms.resize(n_terms, 0.0);
        &mut heap_terms[..n_terms]
    };
    let mut base_off = 0.0f64;
    let mut has_frag_term = false;
    for (ti, t) in m.offset_terms.iter().enumerate() {
        let val = match t.var.as_str() {
            "precursor_mz" => interp_held(&t.grid, &t.offset_mz, pm),
            "fragment_mz" => {
                has_frag_term = true;
                0.0
            }
            "rt" => interp_held(&t.grid, &t.offset_mz, rt),
            _ => 0.0,
        };
        terms[ti] = val;
        base_off += val;
    }
    let z = z.max(1);
    let sp = ISOTOPE_SPACING / z as f64;
    let pre = averagine_isotopes_fixed((pm - PROTON) * z as f64);
    let ipre: f64 = pre.iter().enumerate().map(|(i, w)| i as f64 * w).sum();
    let cc = pm + sp * ipre - base_off;
    let c0 = (cc as f32) as f64;
    out.clear();
    out.reserve(cand.frags.len().min(frag_mzs.len()));
    for (fr, &fmz) in cand.frags.iter().zip(frag_mzs) {
        let off = if has_frag_term {
            let f = fmz as f64;
            let mut acc = 0.0f64;
            for (ti, t) in m.offset_terms.iter().enumerate() {
                let val = if t.var == "fragment_mz" {
                    interp_held(&t.grid, &t.offset_mz, f)
                } else {
                    terms[ti]
                };
                acc += val;
            }
            acc
        } else {
            base_off
        };
        let cf = pm + cand.sp * fr.ibar - off;
        let v = encode_shift(cf - cc, step);
        out.push(c0 + v as f64 / SHIFT_UNITS_PER_STEP * step);
    }
}

/// Per-fragment expected Q1 centres (m/z) of one accepted candidate at calibrated retention
/// time `rt`, reusing the precursor isotope spacing and per-fragment mean isotope index
/// already computed on `cand` ([`CandQ1::new`]). Each fragment's centre is encoded as a
/// 1/[`SHIFT_UNITS_PER_STEP`]-step shift against the candidate's `f32` expected centre at
/// `step`, matching the former precomputed `Q1Gate` table bit-for-bit without allocating
/// per-library arrays.
#[cfg(test)]
pub(crate) fn candidate_fragment_centres(
    m: &Q1FragModel,
    cand: &CandQ1,
    pm: f64,
    z: i32,
    rt: f64,
    frag_mzs: &[f32],
    step: f64,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(cand.frags.len().min(frag_mzs.len()));
    candidate_fragment_centres_into(m, cand, pm, z, rt, frag_mzs, step, &mut out);
    out
}

/// The `q1d_*` columns of psms_extracted v8 (`features.q1_deconvolved`), in the order
/// [`row_evidence`] returns them; also the feature names.
pub const Q1D_COLUMNS: &[&str] = &[
    "q1d_n_frag",
    "q1d_n_incons",
    "q1d_share",
    "q1d_pred_share",
    "q1d_apex_share",
];

/// Stack-allocated zero evidence returned when a row's apex is outside the sweep.
pub const EMPTY_EVIDENCE: [f64; 5] = [0.0; 5];
const _: () = assert!(Q1D_COLUMNS.len() == 5);

/// Cycles either side of the apex cycle [`row_evidence`] reads.
pub const EVIDENCE_CYCLES: u32 = 2;
/// Fewest steps either side of the step nearest the precursor [`row_evidence`] considers
/// (those whose window as read covers the precursor are read): enough for a window up to
/// four steps in half-width, and [`evidence_steps`] widens it for a wider one.
const EVIDENCE_STEPS: i64 = 4;

/// The steps either side of the step nearest the precursor that can cover it, for a window
/// of half-width `half_width` (m/z) on a sweep of `n_steps` steps `step` m/z apart: the
/// half-width in steps, rounded up, and at least [`EVIDENCE_STEPS`] (so every window that fits
/// in those reads exactly the scans it always did).
fn evidence_steps(half_width: f64, step: f64, n_steps: usize) -> i64 {
    let wide = half_width / step;
    if step > 0.0 && wide.is_finite() {
        (wide.ceil() as i64).clamp(EVIDENCE_STEPS, EVIDENCE_STEPS.max(n_steps as i64))
    } else {
        EVIDENCE_STEPS
    }
}

/// The `q1d_*` values of a row without evidence (its apex not in the sweep).
pub fn empty_evidence() -> Vec<f64> {
    vec![0.0; Q1D_COLUMNS.len()]
}

enum FragBits {
    Inline([u64; 2]),
    Heap(Vec<u64>),
}

impl FragBits {
    #[inline]
    fn new(nf: usize) -> Self {
        if nf <= 128 {
            Self::Inline([0; 2])
        } else {
            Self::Heap(vec![0u64; nf.div_ceil(64)])
        }
    }

    #[inline]
    fn words(&self) -> &[u64] {
        match self {
            Self::Inline(w) => w,
            Self::Heap(w) => w,
        }
    }

    #[inline]
    fn words_mut(&mut self) -> &mut [u64] {
        match self {
            Self::Inline(w) => w,
            Self::Heap(w) => w,
        }
    }

    #[inline]
    fn set(&mut self, i: usize) {
        self.words_mut()[i / 64] |= 1u64 << (i % 64);
    }

    #[inline]
    fn get(&self, i: usize) -> bool {
        (self.words()[i / 64] & (1u64 << (i % 64))) != 0
    }

    #[inline]
    fn count_ones(&self) -> usize {
        self.words().iter().map(|w| w.count_ones() as usize).sum()
    }

    #[inline]
    fn count_and_not(&self, other: &Self) -> usize {
        self.words()
            .iter()
            .zip(other.words())
            .map(|(&a, &b)| (a & !b).count_ones() as usize)
            .sum()
    }
}

/// Read-only view of a Q1 patch's pre-matched fragment peaks, decoupled from
/// `super::q1frag::Patch` internals.
pub trait PatchMatchSource {
    /// Strictly ascending cycle indices present in the patch.
    fn cycles(&self) -> &[u32];
    /// First sweep step index covered by the patch.
    fn s0(&self) -> u32;
    /// Number of consecutive sweep steps covered by the patch.
    fn ns(&self) -> usize;
    /// Number of fragments stored in the patch.
    fn nf(&self) -> usize;
    /// Matched `(intensity, peak_idx)` for fragment `f` at patch cycle slot `ci` and
    /// patch step offset `si`, or `None` when no peak matched.
    fn match_at(&self, f: usize, ci: usize, si: usize) -> Option<(f32, usize)>;
}

/// Borrowed slice-backed [`PatchMatchSource`] in `(f * cycles.len() + ci) * ns + si` layout.
#[derive(Clone, Copy)]
pub struct PatchMatches<'a> {
    pub cycles: &'a [u32],
    pub s0: u32,
    pub ns: usize,
    pub nf: usize,
    pub y: &'a [f32],
    pub peak_idx: &'a [u32],
}

impl PatchMatchSource for PatchMatches<'_> {
    #[inline]
    fn cycles(&self) -> &[u32] {
        self.cycles
    }

    #[inline]
    fn s0(&self) -> u32 {
        self.s0
    }

    #[inline]
    fn ns(&self) -> usize {
        self.ns
    }

    #[inline]
    fn nf(&self) -> usize {
        self.nf
    }

    #[inline]
    fn match_at(&self, f: usize, ci: usize, si: usize) -> Option<(f32, usize)> {
        let k = (f * self.cycles.len() + ci) * self.ns + si;
        let idx = self.peak_idx[k];
        (idx != u32::MAX).then(|| (self.y[k], idx as usize))
    }
}

struct NoPatch;

impl PatchMatchSource for NoPatch {
    #[inline]
    fn cycles(&self) -> &[u32] {
        &[]
    }

    #[inline]
    fn s0(&self) -> u32 {
        0
    }

    #[inline]
    fn ns(&self) -> usize {
        0
    }

    #[inline]
    fn nf(&self) -> usize {
        0
    }

    #[inline]
    fn match_at(&self, _f: usize, _ci: usize, _si: usize) -> Option<(f32, usize)> {
        None
    }
}

/// Slice-backed per-fragment inputs for [`row_evidence_on_demand`] and
/// [`row_evidence_from_patch`].
#[derive(Clone, Copy)]
pub struct CandEvidence<'a> {
    pub targets: &'a [f64],
    pub centres: &'a [f64],
    pub preds: &'a [f64],
}

trait FragSpec {
    fn nf(&self) -> usize;
    fn target(&self, f: usize) -> f64;
    fn centre(&self, f: usize) -> f64;
    fn pred(&self, f: usize) -> f64;
}

impl FragSpec for CandEvidence<'_> {
    #[inline]
    fn nf(&self) -> usize {
        debug_assert_eq!(self.centres.len(), self.targets.len());
        debug_assert_eq!(self.preds.len(), self.targets.len());
        self.targets
            .len()
            .min(self.centres.len())
            .min(self.preds.len())
    }

    #[inline]
    fn target(&self, f: usize) -> f64 {
        self.targets[f]
    }

    #[inline]
    fn centre(&self, f: usize) -> f64 {
        self.centres[f]
    }

    #[inline]
    fn pred(&self, f: usize) -> f64 {
        self.preds[f]
    }
}

impl FragSpec for (&[FragQ1], &[f64]) {
    #[inline]
    fn nf(&self) -> usize {
        debug_assert_eq!(self.1.len(), self.0.len());
        self.0.len().min(self.1.len())
    }

    #[inline]
    fn target(&self, f: usize) -> f64 {
        self.0[f].target_mz
    }

    #[inline]
    fn centre(&self, f: usize) -> f64 {
        self.1[f]
    }

    #[inline]
    fn pred(&self, f: usize) -> f64 {
        self.0[f].pred
    }
}

#[allow(clippy::too_many_arguments)]
fn row_evidence_impl<P: PatchMatchSource, F: FragSpec>(
    ctx: &Q1DecCtx<'_>,
    patch: &P,
    apex_scan: usize,
    pm: f64,
    frags: &F,
    scratch: &mut Q1DecScratch,
    clear_cache: bool,
) -> [f64; 5] {
    let Some(&c0) = ctx.grid.scan_cycle.get(apex_scan) else {
        return EMPTY_EVIDENCE;
    };
    if c0 == u32::MAX {
        return EMPTY_EVIDENCE;
    }
    if clear_cache {
        scratch.clear_cache();
    }
    let nf = frags.nf();
    let (mut cons, mut seen) = (FragBits::new(nf), FragBits::new(nf));
    let (mut all_i, mut cons_i, mut apex_all, mut apex_cons) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mid = ctx.grid.nearest_step(pm) as i64;
    let radius = if apex_scan < ctx.scans.len() {
        let w = ctx.scans.window(apex_scan);
        let half = 0.5 * (w.upper_mz - w.lower_mz);
        evidence_steps(half, ctx.step_mz, ctx.grid.n_steps)
    } else {
        EVIDENCE_STEPS
    };
    let first = c0.saturating_sub(EVIDENCE_CYCLES);
    let last = c0
        .saturating_add(EVIDENCE_CYCLES)
        .min(ctx.grid.n_cycles.saturating_sub(1) as u32);
    let p_cycles = patch.cycles();
    debug_assert!(p_cycles.windows(2).all(|w| w[0] < w[1]));
    let p_s0 = patch.s0() as i64;
    let p_s1 = p_s0 + patch.ns() as i64;
    let p_nf = patch.nf();
    let mut p_ci = 0usize;
    for cy in first..=last {
        while p_ci < p_cycles.len() && p_cycles[p_ci] < cy {
            p_ci += 1;
        }
        let cy_in_patch = (p_ci < p_cycles.len() && p_cycles[p_ci] == cy).then_some(p_ci);
        for s in (mid - radius)..=(mid + radius) {
            if s < 0 {
                continue;
            }
            let Ok(s_u32) = u32::try_from(s) else {
                continue;
            };
            let Some(si) = ctx.grid.scan(cy, s_u32) else {
                continue;
            };
            let window = ctx.scans.window(si);
            if !(window.lower_mz <= pm && pm <= window.upper_mz) {
                continue;
            }
            let patch_cell = cy_in_patch
                .and_then(|ci| (p_s0..p_s1).contains(&s).then(|| (ci, (s - p_s0) as usize)));
            let mut fallback_peaks: Option<ScanPeaks<'_>> = None;
            for f in 0..nf {
                let (v, j) = if let Some((ci, p_si)) = patch_cell.filter(|_| f < p_nf) {
                    let Some((y, idx)) = patch.match_at(f, ci, p_si) else {
                        continue;
                    };
                    (y as f64, idx)
                } else {
                    let peaks = *fallback_peaks.get_or_insert_with(|| ctx.scans.peaks(si));
                    let Some(idx) = peaks.nearest_peak(frags.target(f), ctx.tol_ppm) else {
                        continue;
                    };
                    (peaks.intensity(idx) as f64, idx)
                };
                seen.set(f);
                all_i += v;
                let off = peak_offset_on_demand_scan(ctx, cy, s_u32, si, j, scratch);
                let ok = admits_offset(
                    frags.centre(f),
                    ctx.tol_mz,
                    window.target_mz,
                    off,
                    ctx.step_mz,
                );
                if ok {
                    cons.set(f);
                    cons_i += v;
                }
                if cy == c0 {
                    apex_all += v;
                    if ok {
                        apex_cons += v;
                    }
                }
            }
        }
    }
    let n_cons = cons.count_ones() as f64;
    let n_incons = seen.count_and_not(&cons) as f64;
    let mut ptot = 0.0f64;
    let mut pcons = 0.0f64;
    for f in 0..nf {
        let p = frags.pred(f).max(0.0);
        ptot += p;
        if cons.get(f) {
            pcons += p;
        }
    }
    let ratio = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
    [
        n_cons,
        n_incons,
        ratio(cons_i, all_i),
        ratio(pcons, ptot),
        ratio(apex_cons, apex_all),
    ]
}

/// On-demand counterpart to [`row_evidence`], computing Q1 trace offsets lazily via
/// [`Q1DecScratch`] with bit-identical `[f64; 5]` output and zero heap allocation for
/// `nf <= 128`.
pub fn row_evidence_on_demand(
    ctx: &Q1DecCtx<'_>,
    apex_scan: usize,
    pm: f64,
    cand: CandEvidence<'_>,
    scratch: &mut Q1DecScratch,
) -> [f64; 5] {
    row_evidence_impl(ctx, &NoPatch, apex_scan, pm, &cand, scratch, true)
}

/// On-demand counterpart to [`row_evidence`] that reuses pre-matched `(intensity, peak_idx)`
/// entries from `patch` where covered and falls back to `nearest_peak` outside the patch.
pub fn row_evidence_from_patch<P: PatchMatchSource>(
    ctx: &Q1DecCtx<'_>,
    patch: &P,
    apex_scan: usize,
    pm: f64,
    cand: CandEvidence<'_>,
    scratch: &mut Q1DecScratch,
) -> [f64; 5] {
    row_evidence_impl(ctx, patch, apex_scan, pm, &cand, scratch, true)
}

/// Variant of [`row_evidence_from_patch`] that reads `target_mz` and `pred` directly from
/// `frags` without copying them into separate slices.
pub fn row_evidence_cand_from_patch<P: PatchMatchSource>(
    ctx: &Q1DecCtx<'_>,
    patch: &P,
    apex_scan: usize,
    pm: f64,
    frags: &[FragQ1],
    centres: &[f64],
    scratch: &mut Q1DecScratch,
) -> [f64; 5] {
    let spec = (frags, centres);
    row_evidence_impl(ctx, patch, apex_scan, pm, &spec, scratch, true)
}

/// Variant of [`row_evidence_cand_from_patch`] that keeps `scratch`'s 64 KiB 4-way peak-offset
/// cache warm across candidates sharing the same fixed `ctx`. Callers must call
/// [`Q1DecScratch::clear_cache`] before switching runs or `Q1DecCtx` parameters.
pub fn row_evidence_cand_from_patch_cached<P: PatchMatchSource>(
    ctx: &Q1DecCtx<'_>,
    patch: &P,
    apex_scan: usize,
    pm: f64,
    frags: &[FragQ1],
    centres: &[f64],
    scratch: &mut Q1DecScratch,
) -> [f64; 5] {
    let spec = (frags, centres);
    row_evidence_impl(ctx, patch, apex_scan, pm, &spec, scratch, false)
}

/// The Q1-deconvolved evidence of a row (`features.q1_deconvolved`), read from the spectra
/// at its apex scan `apex_scan` (an index into `scans`): for each library fragment of a
/// candidate (matched at `targets`, expected Q1 centres `centres`, predicted `preds`), the
/// nearest peak within `tol_ppm` in every scan of the apex cycle and the [`EVIDENCE_CYCLES`]
/// either side whose window as read covers the precursor m/z `pm`; a matched peak is
/// consistent when `dec` admits it within `tol_mz` of `centres[f]`. Returns [`Q1D_COLUMNS`]:
/// the fragments with a consistent match, the fragments matched only inconsistently, the
/// consistent share of the matched intensity, the predicted-intensity share of the fragments
/// with a consistent match, and the consistent share in the apex cycle alone.
#[allow(clippy::too_many_arguments)]
pub fn row_evidence(
    dec: &Q1Dec,
    tol_mz: f64,
    grid: &Q1Grid,
    scans: &[Ms2Scan],
    apex_scan: usize,
    pm: f64,
    targets: &[f64],
    centres: &[f64],
    preds: &[f64],
    tol_ppm: f64,
) -> Vec<f64> {
    let Some(&c0) = grid.scan_cycle.get(apex_scan) else {
        return empty_evidence();
    };
    if c0 == u32::MAX {
        return empty_evidence();
    }
    debug_assert_eq!(centres.len(), targets.len());
    debug_assert_eq!(preds.len(), targets.len());
    let nf = targets.len().min(centres.len()).min(preds.len());
    let (mut cons, mut seen) = (FragBits::new(nf), FragBits::new(nf));
    let (mut all_i, mut cons_i, mut apex_all, mut apex_cons) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mid = grid.nearest_step(pm) as i64;
    // The apex scan's window as read gives the half-width (`scan_cycle` is per scan, so the
    // index is in range).
    let radius = scans.get(apex_scan).map_or(EVIDENCE_STEPS, |s| {
        let half = 0.5 * (s.window.upper_mz - s.window.lower_mz);
        evidence_steps(half, dec.step_mz, grid.n_steps)
    });
    let first = c0.saturating_sub(EVIDENCE_CYCLES);
    let last = c0
        .saturating_add(EVIDENCE_CYCLES)
        .min(grid.n_cycles.saturating_sub(1) as u32);
    for cy in first..=last {
        for s in (mid - radius)..=(mid + radius) {
            if s < 0 {
                continue;
            }
            let Some(si) = grid.scan(cy, s as u32) else {
                continue;
            };
            let scan = &scans[si];
            if !(scan.window.lower_mz <= pm && pm <= scan.window.upper_mz) {
                continue;
            }
            for f in 0..nf {
                let Some(j) = crate::spectra::nearest_peak(&scan.peaks, targets[f], tol_ppm) else {
                    continue;
                };
                let v = scan.peaks[j].intensity as f64;
                seen.set(f);
                all_i += v;
                let ok = dec.admits(centres[f], tol_mz, scan, j);
                if ok {
                    cons.set(f);
                    cons_i += v;
                }
                if cy == c0 {
                    apex_all += v;
                    if ok {
                        apex_cons += v;
                    }
                }
            }
        }
    }
    let n_cons = cons.count_ones() as f64;
    let n_incons = seen.count_and_not(&cons) as f64;
    let mut ptot = 0.0f64;
    let mut pcons = 0.0f64;
    for (f, &pred) in preds[..nf].iter().enumerate() {
        let p = pred.max(0.0);
        ptot += p;
        if cons.get(f) {
            pcons += p;
        }
    }
    let ratio = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
    vec![
        n_cons,
        n_incons,
        ratio(cons_i, all_i),
        ratio(pcons, ptot),
        ratio(apex_cons, apex_all),
    ]
}

/// The tolerance grid of [`learn_tolerance`] (steps): 0.5 to 4 by 1/8.
fn tol_grid() -> Vec<f64> {
    (4..=32).map(|k| k as f64 / 8.0).collect()
}

/// The share of `abs` (sorted ascending) at or below `t`.
fn share_le(abs: &[f64], t: f64) -> f64 {
    if abs.is_empty() {
        0.0
    } else {
        abs.partition_point(|&x| x <= t) as f64 / abs.len() as f64
    }
}

/// The deconvolution tolerance (steps) from the centroid offsets (steps, against the expected
/// centres of the matched fragments) of the confident seed PSMs' peaks (`anchor`) and of
/// decoy seed PSMs' peaks (`decoy`, the null): the tolerance on a grid of 1/8 step from 0.5
/// to 4 where the share of anchor peaks kept most exceeds the share of decoy peaks kept (the
/// smaller on a tie), at least [`MIN_TOL_STEPS`]; without decoys, `|median| + TOL_SIGMAS`
/// robust standard deviations of the anchors'. Returns it and the `deconvolution` block of
/// `cal.json`.
pub fn learn_tolerance(
    anchor: &[f64],
    decoy: &[f64],
    n_anchors: usize,
    n_decoys: usize,
) -> (f64, serde_json::Value) {
    let med = if anchor.is_empty() {
        0.0
    } else {
        percentile(anchor, 0.5)
    };
    let dev: Vec<f64> = anchor.iter().map(|x| (x - med).abs()).collect();
    let sd = if dev.is_empty() {
        0.0
    } else {
        MAD_TO_SIGMA * percentile(&dev, 0.5)
    };
    let mut aa: Vec<f64> = anchor.iter().map(|x| x.abs()).collect();
    let mut da: Vec<f64> = decoy.iter().map(|x| x.abs()).collect();
    aa.sort_by(f64::total_cmp);
    da.sort_by(f64::total_cmp);
    let curve: Vec<(f64, f64, f64)> = tol_grid()
        .into_iter()
        .map(|t| (t, share_le(&aa, t), share_le(&da, t)))
        .collect();
    let (tol, rule) = if da.is_empty() || aa.is_empty() {
        (
            (med.abs() + TOL_SIGMAS * sd).max(MIN_TOL_STEPS),
            "robust_sd",
        )
    } else {
        let mut best = (MIN_TOL_STEPS, f64::NEG_INFINITY);
        for &(t, a, d) in &curve {
            if a - d > best.1 {
                best = (t, a - d);
            }
        }
        (best.0.max(MIN_TOL_STEPS), "anchor_minus_decoy")
    };
    let q = |v: &[f64], p: f64| if v.is_empty() { 0.0 } else { percentile(v, p) };
    let block = json!({
        "version": 1,
        "anchors": n_anchors,
        "decoys": n_decoys,
        "anchor_peaks": anchor.len(),
        "decoy_peaks": decoy.len(),
        "rule": rule,
        "valley": VALLEY,
        "tol_steps": tol,
        "anchor_offset_steps": {
            "median": med,
            "sd": sd,
            "p05": q(anchor, 0.05),
            "p25": q(anchor, 0.25),
            "p75": q(anchor, 0.75),
            "p95": q(anchor, 0.95),
        },
        "kept": curve
            .iter()
            .map(|&(t, a, d)| json!({"tol_steps": t, "anchor": a, "decoy": d}))
            .collect::<Vec<_>>(),
        "kept_at_tol": {"anchor": share_le(&aa, tol), "decoy": share_le(&da, tol)},
    });
    (tol, block)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_core::constants::averagine_isotopes;

    fn pk(mz: f32, i: f32) -> Peak {
        Peak { mz, intensity: i }
    }

    #[test]
    fn a_trace_over_steps_gets_its_centroid_and_a_lone_peak_its_own_step() {
        let step = 0.76;
        let target: Vec<f64> = (0..9).map(|s| 500.0 + s as f64 * step).collect();
        // One fragment m/z transmitted over steps 2..=6 peaking at 4, a lone random match in
        // step 1, and another m/z in step 7 only.
        let prof = [0.0, 0.0, 10.0, 50.0, 100.0, 50.0, 10.0, 0.0, 0.0];
        let mut steps: Vec<Vec<Peak>> = vec![Vec::new(); 9];
        for (s, &v) in prof.iter().enumerate() {
            if v > 0.0 {
                steps[s].push(pk(300.0 + 0.0001 * s as f32, v as f32));
            }
        }
        steps[1].push(pk(412.3, 5.0));
        steps[7].push(pk(650.0, 20.0));
        for s in &mut steps {
            s.sort_by(|a, b| a.mz.total_cmp(&b.mz));
        }
        let refs: Vec<&[Peak]> = steps.iter().map(|v| &v[..]).collect();
        let off = annotate_run(&refs, &target, step, 20.0);
        for s in 2..=6 {
            let j = steps[s].iter().position(|p| p.mz < 301.0).unwrap();
            let cen = target[s] + off[s][j] as f64 / UNITS_PER_STEP * step;
            assert!(
                (cen - target[4]).abs() < 1e-9 + step / UNITS_PER_STEP,
                "step {s}: {cen}"
            );
        }
        let j = steps[1].iter().position(|p| p.mz > 400.0).unwrap();
        assert_eq!(off[1][j], 0, "a lone peak is at its own step");
        assert_eq!(off[7][0], 0);
    }

    #[test]
    fn two_precursors_sharing_a_fragment_mz_split_at_the_valley() {
        let step = 0.76;
        let target: Vec<f64> = (0..12).map(|s| 500.0 + s as f64 * step).collect();
        // Two bumps of one m/z: centred at steps 3 and 8, with a dip between.
        let prof = [
            0.0, 10.0, 60.0, 100.0, 60.0, 10.0, 5.0, 60.0, 90.0, 60.0, 10.0, 0.0,
        ];
        let steps: Vec<Vec<Peak>> = prof
            .iter()
            .map(|&v| {
                if v > 0.0 {
                    vec![pk(450.0, v as f32)]
                } else {
                    Vec::new()
                }
            })
            .collect();
        let refs: Vec<&[Peak]> = steps.iter().map(|v| &v[..]).collect();
        let off = annotate_run(&refs, &target, step, 20.0);
        let cen = |s: usize| target[s] + off[s][0] as f64 / UNITS_PER_STEP * step;
        assert!((cen(3) - target[3]).abs() <= 0.25 * step, "{}", cen(3));
        assert!((cen(8) - target[8]).abs() <= 0.25 * step, "{}", cen(8));
        assert!((cen(2) - cen(4)).abs() < 1e-9);
        assert!((cen(7) - cen(9)).abs() < 1e-9);
        // Deterministic.
        assert_eq!(annotate_run(&refs, &target, step, 20.0), off);
    }

    /// A dip on the flank of a peak is measured against the bump right after it, not against
    /// a taller peak further on, so the flank stays with its peak; a real valley still cuts.
    #[test]
    fn a_flank_dip_before_a_taller_peak_is_not_a_valley() {
        assert_eq!(
            segments(&[100.0, 40.0, 45.0, 5.0, 100.0]),
            vec![(0, 4), (4, 5)]
        );
        // Two bumps with a dip between them, as before.
        let two = [10.0, 60.0, 100.0, 60.0, 10.0, 5.0, 60.0, 90.0, 60.0, 10.0];
        assert_eq!(segments(&two), vec![(0, 6), (6, 10)]);
        // The maximum before a dip is the one since the last split.
        assert_eq!(
            segments(&[100.0, 5.0, 20.0, 9.0, 30.0]),
            vec![(0, 2), (2, 4), (4, 5)]
        );
        assert_eq!(segments(&[5.0, 4.0, 3.0]), vec![(0, 3)]);
        assert_eq!(segments(&[]), vec![(0, 0)]);
    }

    /// The steps read either side of the precursor follow the window's width in steps, never
    /// fewer than the four every narrower window reads, and a sweep without a step stores 0.
    #[test]
    fn the_evidence_radius_follows_the_window_and_no_step_stores_zero() {
        assert_eq!(evidence_steps(1.9, 0.76, 663), EVIDENCE_STEPS);
        assert_eq!(evidence_steps(3.0, 0.76, 663), EVIDENCE_STEPS);
        assert_eq!(evidence_steps(5.0, 0.76, 663), 7);
        assert_eq!(evidence_steps(5.0, 0.76, 5), 5);
        assert_eq!(evidence_steps(5.0, 0.0, 663), EVIDENCE_STEPS);
        assert_eq!(evidence_steps(f64::NAN, 0.76, 663), EVIDENCE_STEPS);
        assert_eq!(encode(0.38, 0.76), 4);
        assert_eq!(encode(0.38, 0.0), 0);
        assert_eq!(encode_shift(0.38, 0.76), 8);
        assert_eq!(encode_shift(0.38, 0.0), 0);
        assert_eq!(encode_shift(0.38, f64::NAN), 0);
    }

    #[test]
    fn links_are_mutual_and_within_the_tolerance() {
        let a = [pk(100.0, 1.0), pk(200.0, 1.0), pk(200.003, 1.0)];
        let b = [pk(100.0015, 1.0), pk(200.0021, 1.0)];
        let l = mutual_links(&a, &b, 20.0);
        // 100.0 -> 100.0015 (15 ppm); 200.003 is nearer 200.0021 than 200.0 is, so only it
        // links.
        assert_eq!(l, vec![0, NONE, 1]);
        assert_eq!(mutual_links(&a, &b, 10.0), vec![NONE, NONE, 1]);
    }

    #[test]
    fn the_expected_centre_is_the_envelope_mean_less_the_offset() {
        let c = expected_centre(None, 600.0, 2, 100.0);
        let pre = averagine_isotopes((600.0 - PROTON) * 2.0, ISOTOPES);
        let ipre: f64 = pre.iter().enumerate().map(|(i, w)| i as f64 * w).sum();
        assert!((c - (600.0 + ISOTOPE_SPACING / 2.0 * ipre)).abs() < 1e-12);
        // Anchors near 0 and decoys spread: the tolerance separates them.
        let anchor: Vec<f64> = (0..200).map(|i| (i as f64 / 200.0 - 0.5) * 1.6).collect();
        let decoy: Vec<f64> = (0..200).map(|i| (i as f64 / 200.0 - 0.5) * 12.0).collect();
        let (tol, block) = learn_tolerance(&anchor, &decoy, 20, 20);
        assert!((0.75..=1.0).contains(&tol), "{tol}");
        assert_eq!(block["rule"], "anchor_minus_decoy");
        assert_eq!(block["anchor_peaks"], 200);
        let (tol0, b0) = learn_tolerance(&anchor, &[], 20, 0);
        assert_eq!(b0["rule"], "robust_sd");
        assert!(tol0 >= MIN_TOL_STEPS);
        // A fragment's centre lies at or below its envelope's.
        let m = mumdia_core::config::Q1FragModel {
            step_mz: 0.76,
            half_width_mz: 1.9,
            edge_width_mz: 1.5,
            offset_terms: Vec::new(),
            tolerances: Default::default(),
        };
        let cf = fragment_centre(&m, 1000.0, 2, 1500.0, 1, 0.0);
        assert!(cf < expected_centre(Some(&m), 1000.0, 2, 0.0));
        assert!(cf > 1000.0);
    }

    #[test]
    fn candidate_fragment_centres_matches_direct_fragment_centre_and_shift() {
        use mumdia_core::config::Q1OffsetTerm;
        let m = Q1FragModel {
            step_mz: 0.76,
            half_width_mz: 1.9,
            edge_width_mz: 1.5,
            offset_terms: vec![
                Q1OffsetTerm {
                    var: "precursor_mz".into(),
                    grid: vec![500.0, 1000.0],
                    offset_mz: vec![-0.12, 0.24],
                },
                Q1OffsetTerm {
                    var: "fragment_mz".into(),
                    grid: vec![200.0, 1600.0],
                    offset_mz: vec![0.08, -0.15],
                },
                Q1OffsetTerm {
                    var: "rt".into(),
                    grid: vec![0.0, 1000.0],
                    offset_mz: vec![-0.05, 0.19],
                },
            ],
            tolerances: Default::default(),
        };
        let (pm, z, apex_rt, rt_cal, step) = (820.5, 2, 310.0, 420.0, 0.76);
        let frag_mzs_f32: [f32; 4] = [300.25, 650.5, 980.75, 1400.125];
        let frag_mzs_f64: Vec<f64> = frag_mzs_f32.iter().map(|&v| v as f64).collect();
        let frag_zs = [1, 1, 2, 1];
        let preds = [1.0, 0.8, 0.5, 0.2];
        let cand = CandQ1::new(&m, pm, z, apex_rt, &frag_mzs_f64, &frag_zs, &preds, &|_| {
            1.0
        });
        let got = candidate_fragment_centres(&m, &cand, pm, z, rt_cal, &frag_mzs_f32, step);
        assert_eq!(got.len(), frag_mzs_f32.len());
        let cc = expected_centre(Some(&m), pm, z, rt_cal);
        let c0 = (cc as f32) as f64;
        for (i, (&fmz, &fz)) in frag_mzs_f32.iter().zip(&frag_zs).enumerate() {
            let cf = fragment_centre(&m, pm, z, fmz as f64, fz, rt_cal);
            let want = c0 + encode_shift(cf - cc, step) as f64 / SHIFT_UNITS_PER_STEP * step;
            assert_eq!(got[i].to_bits(), want.to_bits(), "fragment {i}: {got:?}");
        }
    }

    #[test]
    fn row_evidence_separates_consistent_and_interfered_fragments_and_counts_resident_bytes() {
        use mumdia_core::types::IsolationWindow;
        let (step, hw) = (0.76, 1.9);
        let (n_cycles, n_steps) = (3usize, 15usize);
        let t0 = 595.0;
        let target: Vec<f64> = (0..n_steps).map(|s| t0 + s as f64 * step).collect();
        let pm = target[6];
        let mut scans = Vec::with_capacity(n_cycles * n_steps);
        let mut sweep_cycle = Vec::with_capacity(n_cycles * n_steps);
        let mut sweep_step = Vec::with_capacity(n_cycles * n_steps);
        for cy in 0..n_cycles {
            for s in 0..n_steps {
                let mut peaks = Vec::new();
                // Fragment 0 (400.0 m/z): centred at step 6 (consistent with pm).
                let prof0 = [0.0, 20.0, 100.0, 20.0, 0.0];
                if (4..=8).contains(&s) && prof0[s - 4] > 0.0 {
                    peaks.push(pk(400.0, prof0[s - 4]));
                }
                // Fragment 1 (500.0 m/z): centred at step 9 (3 steps away, interfered).
                let prof1 = [0.0, 20.0, 100.0, 20.0, 0.0];
                if (7..=11).contains(&s) && prof1[s - 7] > 0.0 {
                    peaks.push(pk(500.0, prof1[s - 7]));
                }
                let t = target[s];
                scans.push(Ms2Scan {
                    scan_index: scans.len() as u32,
                    rt_seconds: cy as f64 + 0.001 * s as f64,
                    window: IsolationWindow {
                        target_mz: t,
                        lower_mz: t - hw,
                        upper_mz: t + hw,
                        im_lower: None,
                        im_upper: None,
                    },
                    peaks,
                    im: None,
                });
                sweep_cycle.push(cy as u32);
                sweep_step.push(s as u32);
            }
        }
        let sweep = crate::spectra::Q1SweepCols {
            scan_index: (0..scans.len() as u32).collect(),
            cycle: sweep_cycle,
            step: sweep_step,
        };
        let grid = Q1Grid::build(&scans, &sweep).unwrap();
        let dec = Q1Dec::build(&scans, &grid, 20.0);
        assert_eq!(
            dec.resident_bytes(),
            dec.bytes() + dec.off.len() * std::mem::size_of::<Vec<i8>>()
        );
        let apex_scan = grid.scan(1, 6).unwrap();
        let tol_mz = 1.0 * dec.step_mz;
        let targets = [400.0, 500.0];
        let centres = [pm, pm];
        let preds = [0.75, 0.25];
        let ev = row_evidence(
            &dec, tol_mz, &grid, &scans, apex_scan, pm, &targets, &centres, &preds, 20.0,
        );
        assert_eq!(ev.len(), Q1D_COLUMNS.len());
        assert_eq!(ev[0], 1.0, "one consistent fragment: {ev:?}");
        assert_eq!(ev[1], 1.0, "one interfered fragment: {ev:?}");
        assert!(
            ev[2] > 0.5 && ev[2] < 1.0,
            "consistent intensity share: {ev:?}"
        );
        assert!((ev[3] - 0.75).abs() < 1e-12, "predicted share: {ev:?}");
        assert_eq!(
            ev[4], ev[2],
            "identical cycles give same apex share: {ev:?}"
        );
        // Out-of-sweep apex scan returns empty evidence.
        assert_eq!(
            row_evidence(
                &dec,
                tol_mz,
                &grid,
                &scans,
                scans.len() + 5,
                pm,
                &targets,
                &centres,
                &preds,
                20.0,
            ),
            empty_evidence()
        );
    }

    fn make_scan(
        scan_index: u32,
        rt_seconds: f64,
        target_mz: f64,
        hw: f64,
        mut peaks: Vec<Peak>,
    ) -> Ms2Scan {
        peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
        Ms2Scan {
            scan_index,
            rt_seconds,
            window: mumdia_core::types::IsolationWindow {
                target_mz,
                lower_mz: target_mz - hw,
                upper_mz: target_mz + hw,
                im_lower: None,
                im_upper: None,
            },
            peaks,
            im: None,
        }
    }

    fn build_patch_matches(
        grid: &Q1Grid,
        scans: &[Ms2Scan],
        cycles: &[u32],
        s0: u32,
        ns: usize,
        targets: &[f64],
        tol_ppm: f64,
    ) -> (Vec<f32>, Vec<u32>) {
        let nf = targets.len();
        let total = nf * cycles.len() * ns;
        let mut y = vec![0.0f32; total];
        let mut peak_idx = vec![u32::MAX; total];
        for (f, &target) in targets.iter().enumerate() {
            for (ci, &cy) in cycles.iter().enumerate() {
                for si in 0..ns {
                    let Some(scan_i) = grid.scan(cy, s0 + si as u32) else {
                        continue;
                    };
                    if let Some(j) =
                        crate::spectra::nearest_peak(&scans[scan_i].peaks, target, tol_ppm)
                    {
                        let k = (f * cycles.len() + ci) * ns + si;
                        y[k] = scans[scan_i].peaks[j].intensity;
                        peak_idx[k] = j as u32;
                    }
                }
            }
        }
        (y, peak_idx)
    }

    fn assert_ev_bits(got: [f64; 5], want: &[f64], label: &str) {
        assert_eq!(want.len(), 5, "{label}: length mismatch");
        for (k, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{label}: col {k} got={g} want={w}"
            );
        }
    }

    struct XorShift64(u64);

    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_usize(&mut self, n: usize) -> usize {
            (self.next_u64() as usize) % n
        }
    }

    #[test]
    fn on_demand_peak_offsets_match_whole_run_build_on_every_edge_case() {
        let (step, hw, tol_ppm) = (0.76, 1.9, 1000.0);
        let (t0, n_steps) = (500.0, 60usize);
        let target_mz = |s: usize| {
            let skew = if s.is_multiple_of(2) {
                0.000_037
            } else {
                -0.000_041
            };
            t0 + s as f64 * step + skew
        };
        let lo_asym = 1000.0f32;
        let hi_asym = 1001.0f32 + 1.0f32 / 2048.0f32; // outside lo's 1000 ppm, lo inside hi's
        let triple = [
            10.0, 80.0, 100.0, 70.0, 5.0, 60.0, 95.0, 50.0, 3.0, 40.0, 85.0, 30.0, 5.0,
        ];
        let flank = [100.0, 40.0, 45.0, 5.0, 100.0];
        let cy1_prof = [5.0, 50.0, 100.0, 50.0, 5.0];

        let mut scans = Vec::new();
        let mut sweep_idx = Vec::new();
        let mut sweep_cy = Vec::new();
        let mut sweep_st = Vec::new();
        let mut raw_i = 0u32;

        // Cycle 0 packs every edge case; step 12 is omitted (cycle 1 supplies it so the grid
        // retains all 60 steps and grid.scan(0, 12) == None).
        for s in 0..n_steps {
            if s == 12 {
                continue;
            }
            let mut peaks = Vec::new();
            // Step 14 is an empty-peak scan separating step 13 and step 15.
            if s != 14 {
                if s == 0 {
                    peaks.push(pk(500.0, 10.0));
                }
                if s == 1 {
                    peaks.push(pk(500.0 - 0.003_906_25, 20.0));
                    peaks.push(pk(500.0 + 0.003_906_25, 90.0));
                }
                if s == 2 {
                    peaks.push(pk(350.0, 10.0));
                    peaks.push(pk(350.0, 90.0));
                }
                if s == 3 {
                    peaks.push(pk(350.0, 20.0));
                    peaks.push(pk(350.0, 80.0));
                }
                if s == 4 {
                    peaks.push(pk(lo_asym, 10.0));
                }
                if s == 5 {
                    peaks.push(pk(hi_asym, 90.0));
                }
                if s == 6 {
                    peaks.push(pk(lo_asym, 20.0));
                }
                if s == 8 {
                    peaks.push(pk(hi_asym, 70.0));
                }
                if s == 9 {
                    peaks.push(pk(lo_asym, 30.0));
                }
                if s == 10 {
                    peaks.push(pk(200.0, 15.0));
                    peaks.push(pk(200.04, 45.0));
                }
                if s == 11 {
                    peaks.push(pk(200.01, 60.0));
                    peaks.push(pk(250.0, 25.0));
                }
                if s == 13 {
                    peaks.push(pk(250.0, 35.0));
                    peaks.push(pk(260.0, 40.0));
                }
                if s == 15 {
                    peaks.push(pk(260.0, 50.0));
                }
                if s == 16 {
                    peaks.push(pk(777.0, 12.0));
                }
                if (15..=27).contains(&s) {
                    peaks.push(pk(410.0, triple[s - 15]));
                }
                if (15..=19).contains(&s) {
                    peaks.push(pk(420.0, flank[s - 15]));
                }
                if (18..=22).contains(&s) {
                    peaks.push(pk(430.0, 0.0));
                }
                if s >= 15 {
                    peaks.push(pk(800.0, 1.0));
                }
            }
            let scan_index = 10 + raw_i * 7;
            raw_i += 1;
            scans.push(make_scan(
                scan_index,
                0.01 * s as f64,
                target_mz(s),
                hw,
                peaks,
            ));
            sweep_idx.push(scan_index);
            sweep_cy.push(0);
            sweep_st.push(s as u32);
        }

        // Cycle 1 supplies step 12 and an independent short trace at 800.0 m/z.
        for s in 0..n_steps {
            let mut peaks = Vec::new();
            if s == 12 {
                peaks.push(pk(900.0, 11.0));
            }
            if (15..20).contains(&s) {
                peaks.push(pk(800.0, cy1_prof[s - 15]));
            }
            let scan_index = 10 + raw_i * 7;
            raw_i += 1;
            scans.push(make_scan(
                scan_index,
                1.0 + 0.01 * s as f64,
                target_mz(s),
                hw,
                peaks,
            ));
            sweep_idx.push(scan_index);
            sweep_cy.push(1);
            sweep_st.push(s as u32);
        }

        let sweep = crate::spectra::Q1SweepCols {
            scan_index: sweep_idx,
            cycle: sweep_cy,
            step: sweep_st,
        };
        let grid = Q1Grid::build(&scans, &sweep).unwrap();
        assert_eq!(grid.n_steps, n_steps);
        assert!(grid.scan(0, 12).is_none());
        assert!(grid.scan(1, 12).is_some());
        let dec = Q1Dec::build(&scans, &grid, tol_ppm);
        let ctx = Q1DecCtx::new(&grid, &scans, 1.0, tol_ppm);

        // Sanity-check key edge behaviors on the built reference.
        let mut saw_pos_sat = false;
        let mut saw_neg_sat = false;
        for s in 15..n_steps {
            let si = grid.scan(0, s as u32).unwrap();
            let scan = &scans[si];
            let j = scan.peaks.iter().position(|p| p.mz == 800.0).unwrap();
            let o = dec.off[scan.scan_index as usize][j];
            if o == 127 {
                saw_pos_sat = true;
            }
            if o == -127 {
                saw_neg_sat = true;
            }
        }
        assert!(saw_pos_sat && saw_neg_sat, "expected +/-127 saturation");
        for s in [4u32, 5, 6, 8, 9] {
            let si = grid.scan(0, s).unwrap();
            let scan = &scans[si];
            assert_eq!(dec.off[scan.scan_index as usize][0], 0, "asym step {s}");
        }
        // Equidistant tie: lower index (500.0 - 2^-8) links, higher stays 0.
        let s1 = &scans[grid.scan(0, 1).unwrap()];
        assert_ne!(dec.off[s1.scan_index as usize][0], 0);
        assert_eq!(dec.off[s1.scan_index as usize][1], 0);
        // Out-of-sweep / out-of-bounds return 0.
        let mut scratch = Q1DecScratch::new();
        assert_eq!(peak_offset_on_demand(&ctx, 0, 12, 0, &mut scratch), 0);
        assert_eq!(peak_offset_on_demand(&ctx, 0, 0, 999, &mut scratch), 0);

        // (a) Ascending step order with warm cache.
        scratch.clear_cache();
        for cy in 0..grid.n_cycles as u32 {
            for s in 0..grid.n_steps as u32 {
                let Some(si) = grid.scan(cy, s) else {
                    continue;
                };
                let scan = &scans[si];
                for j in 0..scan.peaks.len() {
                    let want = dec.off[scan.scan_index as usize][j];
                    let got = peak_offset_on_demand(&ctx, cy, s, j, &mut scratch);
                    assert_eq!(got, want, "asc cy={cy} s={s} j={j}");
                    assert_eq!(
                        centroid_from_offset(scan.window.target_mz, got, ctx.step_mz).to_bits(),
                        dec.centroid(scan, j).to_bits(),
                        "asc centroid cy={cy} s={s} j={j}"
                    );
                }
            }
        }

        // (b) Descending step order with fresh cache.
        let mut scratch_desc = Q1DecScratch::new();
        for cy in (0..grid.n_cycles as u32).rev() {
            for s in (0..grid.n_steps as u32).rev() {
                let Some(si) = grid.scan(cy, s) else {
                    continue;
                };
                let scan = &scans[si];
                for j in (0..scan.peaks.len()).rev() {
                    let want = dec.off[scan.scan_index as usize][j];
                    let got = peak_offset_on_demand(&ctx, cy, s, j, &mut scratch_desc);
                    assert_eq!(got, want, "desc cy={cy} s={s} j={j}");
                    assert_eq!(
                        centroid_from_offset(scan.window.target_mz, got, ctx.step_mz).to_bits(),
                        dec.centroid(scan, j).to_bits(),
                        "desc centroid cy={cy} s={s} j={j}"
                    );
                }
            }
        }

        // (c) Clearing cache before every single peak.
        for cy in 0..grid.n_cycles as u32 {
            for s in 0..grid.n_steps as u32 {
                let Some(si) = grid.scan(cy, s) else {
                    continue;
                };
                let scan = &scans[si];
                for j in 0..scan.peaks.len() {
                    scratch.clear_cache();
                    let want = dec.off[scan.scan_index as usize][j];
                    let got = peak_offset_on_demand(&ctx, cy, s, j, &mut scratch);
                    assert_eq!(got, want, "cold cy={cy} s={s} j={j}");
                    assert_eq!(
                        centroid_from_offset(scan.window.target_mz, got, ctx.step_mz).to_bits(),
                        dec.centroid(scan, j).to_bits(),
                        "cold centroid cy={cy} s={s} j={j}"
                    );
                }
            }
        }
    }

    #[test]
    fn on_demand_peak_offsets_fuzz_matches_whole_run_build() {
        let mut rng = XorShift64(0xD1B5_4A32_D192_ED03);
        let tols = [0.0, 5.0, 20.0, 500.0];
        let bases: [f32; 4] = [200.0, 400.0, 800.0, 1000.0];
        for case in 0..50usize {
            let tol_ppm = tols[case % tols.len()];
            let n_steps = 1 + rng.next_usize(35);
            let n_cycles = 1 + rng.next_usize(4);
            let step = 0.76;
            let hw = 1.9;
            let mut scans = Vec::new();
            let mut sweep_idx = Vec::new();
            let mut sweep_cy = Vec::new();
            let mut sweep_st = Vec::new();
            for cy in 0..n_cycles {
                for s in 0..n_steps {
                    if rng.next_usize(100) < 15 {
                        continue;
                    }
                    let n_peaks = if rng.next_usize(10) == 0 {
                        0
                    } else {
                        rng.next_usize(12)
                    };
                    let mut peaks = Vec::with_capacity(n_peaks);
                    for _ in 0..n_peaks {
                        let base = bases[rng.next_usize(bases.len())];
                        let mz = match rng.next_usize(6) {
                            0 => base,
                            1 => base + base * 0.000_005,
                            2 => base - base * 0.000_005,
                            3 => base + base * 0.000_500_25,
                            4 => base - base * 0.000_500_25,
                            _ => {
                                (base + ((rng.next_u64() % 2001) as f32 * 0.000_01 - 0.01)).max(1.0)
                            }
                        };
                        let intensity = if rng.next_usize(4) == 0 {
                            0.0
                        } else {
                            (rng.next_u64() % 1000) as f32
                        };
                        peaks.push(pk(mz, intensity));
                    }
                    let scan_index = scans.len() as u32 * 2 + 1;
                    let t = 500.0 + s as f64 * step + 0.000_03;
                    scans.push(make_scan(
                        scan_index,
                        cy as f64 + 0.01 * s as f64,
                        t,
                        hw,
                        peaks,
                    ));
                    sweep_idx.push(scan_index);
                    sweep_cy.push(cy as u32);
                    sweep_st.push(s as u32);
                }
            }
            if scans.is_empty() {
                continue;
            }
            let sweep = crate::spectra::Q1SweepCols {
                scan_index: sweep_idx,
                cycle: sweep_cy,
                step: sweep_st,
            };
            let grid = Q1Grid::build(&scans, &sweep).unwrap();
            let dec = Q1Dec::build(&scans, &grid, tol_ppm);
            let ctx = Q1DecCtx::new(&grid, &scans, 1.0, tol_ppm);
            let mut scratch = Q1DecScratch::new();
            for cy in 0..grid.n_cycles as u32 {
                for s in 0..grid.n_steps as u32 {
                    let Some(si) = grid.scan(cy, s) else {
                        continue;
                    };
                    let scan = &scans[si];
                    for j in 0..scan.peaks.len() {
                        let want = dec.off[scan.scan_index as usize][j];
                        let got = peak_offset_on_demand(&ctx, cy, s, j, &mut scratch);
                        assert_eq!(got, want, "case={case} tol={tol_ppm} cy={cy} s={s} j={j}");
                        assert_eq!(
                            centroid_from_offset(scan.window.target_mz, got, ctx.step_mz).to_bits(),
                            dec.centroid(scan, j).to_bits(),
                            "centroid case={case} tol={tol_ppm} cy={cy} s={s} j={j}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn row_evidence_on_demand_and_from_patch_bit_identical_to_row_evidence() {
        let (step, hw, tol_ppm) = (0.76, 1.9, 20.0);
        let (n_cycles, n_steps) = (5usize, 20usize);
        let t0 = 595.0;
        let target_mz = |s: usize| t0 + s as f64 * step + 0.000_029;
        let pm = (target_mz(10) * 1e4).round() / 1e4;
        let mut scans = Vec::new();
        let mut sweep_idx = Vec::new();
        let mut sweep_cy = Vec::new();
        let mut sweep_st = Vec::new();
        for cy in 0..n_cycles {
            for s in 0..n_steps {
                let mut peaks = Vec::new();
                let prof0 = [0.0, 20.0, 100.0, 20.0, 0.0];
                if (8..=12).contains(&s) && prof0[s - 8] > 0.0 {
                    peaks.push(pk(400.0, prof0[s - 8] * (cy + 1) as f32));
                }
                let prof1 = [0.0, 20.0, 100.0, 20.0, 0.0];
                if (11..=15).contains(&s) && prof1[s - 11] > 0.0 {
                    peaks.push(pk(500.0, prof1[s - 11]));
                }
                // Fragment 2: zero-intensity matched peak at step 10 (still counts in seen/cons).
                if s == 10 {
                    peaks.push(pk(600.0, 0.0));
                }
                // Fragment 4: consistent peak with negative pred.
                if s == 10 {
                    peaks.push(pk(800.0, 15.0));
                }
                let scan_index = 5 + scans.len() as u32 * 3;
                scans.push(make_scan(
                    scan_index,
                    cy as f64 + 0.01 * s as f64,
                    target_mz(s),
                    hw,
                    peaks,
                ));
                sweep_idx.push(scan_index);
                sweep_cy.push(cy as u32);
                sweep_st.push(s as u32);
            }
        }
        // Append an in-bounds scan recorded outside the sweep (cycle == u32::MAX).
        let out_si = scans.len();
        let out_scan_index = 5 + scans.len() as u32 * 3;
        scans.push(make_scan(
            out_scan_index,
            99.0,
            target_mz(10),
            hw,
            Vec::new(),
        ));
        sweep_idx.push(out_scan_index);
        sweep_cy.push(u32::MAX);
        sweep_st.push(u32::MAX);

        let sweep = crate::spectra::Q1SweepCols {
            scan_index: sweep_idx,
            cycle: sweep_cy,
            step: sweep_st,
        };
        let grid = Q1Grid::build(&scans, &sweep).unwrap();
        let dec = Q1Dec::build(&scans, &grid, tol_ppm);
        let tol_mz = 1.0 * dec.step_mz;
        let ctx = Q1DecCtx::new(&grid, &scans, 1.0, tol_ppm);
        let mut scratch = Q1DecScratch::new();

        let targets = [400.0, 500.0, 600.0, 700.0, 800.0];
        let centres = [pm; 5];
        let preds = [0.5, 0.3, 0.15, 0.05, -0.3];
        let fzs = [1i32; 5];
        let model = Q1FragModel {
            step_mz: step,
            half_width_mz: hw,
            edge_width_mz: 1.5,
            offset_terms: Vec::new(),
            tolerances: Default::default(),
        };
        let cand_q1 = CandQ1::new(&model, pm, 2, 1.0, &targets, &fzs, &preds, &|_| 1.0);
        let cand_ev = CandEvidence {
            targets: &targets,
            centres: &centres,
            preds: &preds,
        };
        let apex_scan = grid.scan(2, 10).unwrap();
        let want = row_evidence(
            &dec, tol_mz, &grid, &scans, apex_scan, pm, &targets, &centres, &preds, tol_ppm,
        );
        assert!(want[0] >= 3.0, "frags 0, 2 (y=0), 4 consistent: {want:?}");

        let got_od = row_evidence_on_demand(&ctx, apex_scan, pm, cand_ev, &mut scratch);
        assert_ev_bits(got_od, &want, "on_demand");

        let patch_configs: &[(&str, &[u32], u32, usize)] = &[
            ("full", &[0, 1, 2, 3, 4], 0, n_steps),
            ("rt_clipped", &[1, 2], 0, n_steps),
            ("step_clipped", &[0, 1, 2, 3, 4], 8, 3),
            ("empty", &[], 0, 0),
        ];
        for &(name, p_cycles, s0, ns) in patch_configs {
            let (py, pidx) =
                build_patch_matches(&grid, &scans, p_cycles, s0, ns, &targets, tol_ppm);
            let pm_src = PatchMatches {
                cycles: p_cycles,
                s0,
                ns,
                nf: targets.len(),
                y: &py,
                peak_idx: &pidx,
            };
            let got = row_evidence_from_patch(&ctx, &pm_src, apex_scan, pm, cand_ev, &mut scratch);
            assert_ev_bits(got, &want, name);
            let got_cand = row_evidence_cand_from_patch(
                &ctx,
                &pm_src,
                apex_scan,
                pm,
                &cand_q1.frags,
                &centres,
                &mut scratch,
            );
            assert_ev_bits(got_cand, &want, &format!("{name}_cand"));
        }

        // Out-of-sweep apex: out-of-bounds and in-bounds u32::MAX.
        let empty = empty_evidence();
        assert_ev_bits(
            row_evidence_on_demand(&ctx, scans.len() + 5, pm, cand_ev, &mut scratch),
            &empty,
            "oob_apex",
        );
        assert_eq!(grid.scan_cycle[out_si], u32::MAX);
        assert_ev_bits(
            row_evidence_on_demand(&ctx, out_si, pm, cand_ev, &mut scratch),
            &empty,
            "sentinel_apex",
        );
        assert_eq!(EMPTY_EVIDENCE.len(), Q1D_COLUMNS.len());

        // Single-step sweep (n_steps == 1, step_mz == 0.0).
        let s1_scans = [make_scan(
            0,
            0.0,
            500.0,
            2.0,
            vec![pk(400.0, 0.0), pk(500.0, 10.0)],
        )];
        let s1_sweep = crate::spectra::Q1SweepCols {
            scan_index: vec![0],
            cycle: vec![0],
            step: vec![0],
        };
        let s1_grid = Q1Grid::build(&s1_scans[..], &s1_sweep).unwrap();
        let s1_dec = Q1Dec::build(&s1_scans[..], &s1_grid, tol_ppm);
        assert_eq!(s1_dec.step_mz, 0.0);
        let s1_ctx = Q1DecCtx::new(&s1_grid, &s1_scans[..], 1.0, tol_ppm);
        let s1_targets = [400.0, 500.0];
        let s1_centres = [500.0, 500.0];
        let s1_preds = [0.6, 0.4];
        let s1_cand = CandEvidence {
            targets: &s1_targets,
            centres: &s1_centres,
            preds: &s1_preds,
        };
        let s1_want = row_evidence(
            &s1_dec,
            0.0,
            &s1_grid,
            &s1_scans,
            0,
            500.0,
            &s1_targets,
            &s1_centres,
            &s1_preds,
            tol_ppm,
        );
        assert_ev_bits(
            row_evidence_on_demand(&s1_ctx, 0, 500.0, s1_cand, &mut scratch),
            &s1_want,
            "single_step_od",
        );
        let (s1_py, s1_pidx) =
            build_patch_matches(&s1_grid, &s1_scans, &[0], 0, 1, &s1_targets, tol_ppm);
        let s1_patch = PatchMatches {
            cycles: &[0],
            s0: 0,
            ns: 1,
            nf: 2,
            y: &s1_py,
            peak_idx: &s1_pidx,
        };
        assert_ev_bits(
            row_evidence_from_patch(&s1_ctx, &s1_patch, 0, 500.0, s1_cand, &mut scratch),
            &s1_want,
            "single_step_patch",
        );
        let s1_cand_q1 = CandQ1::new(
            &model,
            500.0,
            2,
            0.0,
            &s1_targets,
            &[1, 1],
            &s1_preds,
            &|_| 1.0,
        );
        assert_ev_bits(
            row_evidence_cand_from_patch(
                &s1_ctx,
                &s1_patch,
                0,
                500.0,
                &s1_cand_q1.frags,
                &s1_centres,
                &mut scratch,
            ),
            &s1_want,
            "single_step_cand_patch",
        );
    }

    #[test]
    fn row_evidence_bitmask_matches_for_nf_0_64_65_128_129_200() {
        let (step, hw, tol_ppm) = (0.76, 1.9, 20.0);
        let (n_cycles, n_steps, max_nf) = (3usize, 13usize, 200usize);
        let t0 = 595.0;
        let pm = t0 + 6.0 * step;
        let mut scans = Vec::with_capacity(n_cycles * n_steps);
        let mut sweep_cy = Vec::with_capacity(n_cycles * n_steps);
        let mut sweep_st = Vec::with_capacity(n_cycles * n_steps);
        for cy in 0..n_cycles {
            for s in 0..n_steps {
                let mut peaks = Vec::new();
                for f in 0..max_nf {
                    let mz = (300.0 + f as f64 * 2.0) as f32;
                    if f.is_multiple_of(3) {
                        if (5..=7).contains(&s) {
                            let prof = [20.0, 100.0, 20.0];
                            peaks.push(pk(mz, prof[s - 5] + cy as f32));
                        }
                    } else if f % 3 == 1 && (8..=10).contains(&s) {
                        let prof = [20.0, 100.0, 20.0];
                        peaks.push(pk(mz, prof[s - 8]));
                    }
                }
                let scan_index = scans.len() as u32;
                scans.push(make_scan(
                    scan_index,
                    cy as f64 + 0.01 * s as f64,
                    t0 + s as f64 * step,
                    hw,
                    peaks,
                ));
                sweep_cy.push(cy as u32);
                sweep_st.push(s as u32);
            }
        }
        let sweep = crate::spectra::Q1SweepCols {
            scan_index: (0..scans.len() as u32).collect(),
            cycle: sweep_cy,
            step: sweep_st,
        };
        let grid = Q1Grid::build(&scans, &sweep).unwrap();
        let dec = Q1Dec::build(&scans, &grid, tol_ppm);
        let tol_mz = 1.0 * dec.step_mz;
        let ctx = Q1DecCtx::new(&grid, &scans, 1.0, tol_ppm);
        let apex_scan = grid.scan(1, 6).unwrap();
        let mut scratch = Q1DecScratch::new();

        for nf in [0usize, 64, 65, 128, 129, 200] {
            let targets: Vec<f64> = (0..nf).map(|f| 300.0 + f as f64 * 2.0).collect();
            let centres = vec![pm; nf];
            let preds: Vec<f64> = (0..nf)
                .map(|f| {
                    if f.is_multiple_of(5) {
                        -0.1
                    } else {
                        1.0 + f as f64 * 0.01
                    }
                })
                .collect();
            let want = row_evidence(
                &dec, tol_mz, &grid, &scans, apex_scan, pm, &targets, &centres, &preds, tol_ppm,
            );
            if nf == 0 {
                assert_eq!(want, empty_evidence());
            }
            let cand_ev = CandEvidence {
                targets: &targets,
                centres: &centres,
                preds: &preds,
            };
            let got_od = row_evidence_on_demand(&ctx, apex_scan, pm, cand_ev, &mut scratch);
            assert_ev_bits(got_od, &want, &format!("nf={nf}_od"));
            let p_cycles = [1u32, 2];
            let (py, pidx) = build_patch_matches(&grid, &scans, &p_cycles, 5, 4, &targets, tol_ppm);
            let pm_src = PatchMatches {
                cycles: &p_cycles,
                s0: 5,
                ns: 4,
                nf,
                y: &py,
                peak_idx: &pidx,
            };
            let got_patch =
                row_evidence_from_patch(&ctx, &pm_src, apex_scan, pm, cand_ev, &mut scratch);
            assert_ev_bits(got_patch, &want, &format!("nf={nf}_patch"));
        }
    }

    #[test]
    fn candidate_fragment_centres_into_matches_candidate_fragment_centres_bit_for_bit() {
        use mumdia_core::config::Q1OffsetTerm;
        let term_pm = Q1OffsetTerm {
            var: "precursor_mz".into(),
            grid: vec![500.0, 1000.0],
            offset_mz: vec![-0.123_456_7, 0.241_987_6],
        };
        let term_fm = Q1OffsetTerm {
            var: "fragment_mz".into(),
            grid: vec![200.0, 1600.0],
            offset_mz: vec![0.081_234_5, -0.153_219_8],
        };
        let term_rt = Q1OffsetTerm {
            var: "rt".into(),
            grid: vec![0.0, 1000.0],
            offset_mz: vec![-0.052_345_6, 0.197_654_3],
        };
        let base = [term_pm.clone(), term_fm.clone(), term_rt.clone()];
        let perms: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let mut models: Vec<(&str, Q1FragModel)> = perms
            .iter()
            .map(|&p| {
                (
                    "perm",
                    Q1FragModel {
                        step_mz: 0.76,
                        half_width_mz: 1.9,
                        edge_width_mz: 1.5,
                        offset_terms: vec![
                            base[p[0]].clone(),
                            base[p[1]].clone(),
                            base[p[2]].clone(),
                        ],
                        tolerances: Default::default(),
                    },
                )
            })
            .collect();
        models.push((
            "empty",
            Q1FragModel {
                step_mz: 0.76,
                half_width_mz: 1.9,
                edge_width_mz: 1.5,
                offset_terms: Vec::new(),
                tolerances: Default::default(),
            },
        ));
        let term_unk = Q1OffsetTerm {
            var: "other".into(),
            grid: vec![0.0, 1.0],
            offset_mz: vec![99.0, 99.0],
        };
        models.push((
            "heap_11_terms",
            Q1FragModel {
                step_mz: 0.76,
                half_width_mz: 1.9,
                edge_width_mz: 1.5,
                offset_terms: vec![
                    term_pm.clone(),
                    term_fm.clone(),
                    term_rt.clone(),
                    term_unk,
                    term_pm.clone(),
                    term_rt.clone(),
                    term_fm.clone(),
                    term_pm.clone(),
                    term_rt.clone(),
                    term_fm.clone(),
                    term_pm,
                ],
                tolerances: Default::default(),
            },
        ));

        let (pm, z, apex_rt, rt_cal, step) = (820.5, 2, 310.0, 420.0, 0.76);
        let mut buf = Vec::new();
        for &(label, ref m) in &models {
            for &nf in &[6usize, 2, 0, 8] {
                let frag_mzs_f32: Vec<f32> = (0..nf).map(|i| 250.25 + i as f32 * 155.125).collect();
                let frag_mzs_f64: Vec<f64> = frag_mzs_f32.iter().map(|&v| v as f64).collect();
                let frag_zs: Vec<i32> = (0..nf).map(|i| if i % 3 == 2 { 2 } else { 1 }).collect();
                let preds = vec![1.0; nf];
                let cand =
                    CandQ1::new(m, pm, z, apex_rt, &frag_mzs_f64, &frag_zs, &preds, &|_| 1.0);
                let want = candidate_fragment_centres(m, &cand, pm, z, rt_cal, &frag_mzs_f32, step);
                candidate_fragment_centres_into(
                    m,
                    &cand,
                    pm,
                    z,
                    rt_cal,
                    &frag_mzs_f32,
                    step,
                    &mut buf,
                );
                assert_eq!(buf.len(), want.len(), "{label} nf={nf}");
                let cc = expected_centre(Some(m), pm, z, rt_cal);
                let c0 = (cc as f32) as f64;
                for (i, (&fmz, &fz)) in frag_mzs_f32.iter().zip(&frag_zs).enumerate() {
                    assert_eq!(
                        buf[i].to_bits(),
                        want[i].to_bits(),
                        "{label} nf={nf} i={i} vs vec"
                    );
                    let cf = fragment_centre(m, pm, z, fmz as f64, fz, rt_cal);
                    let direct =
                        c0 + encode_shift(cf - cc, step) as f64 / SHIFT_UNITS_PER_STEP * step;
                    assert_eq!(
                        buf[i].to_bits(),
                        direct.to_bits(),
                        "{label} nf={nf} i={i} vs direct"
                    );
                }
            }
        }
    }

    #[test]
    fn scratch_cache_epoch_wrap_and_eviction_preserve_exact_results() {
        let (step, hw, tol_ppm) = (0.76, 1.9, 20.0);
        let (n_cycles, n_steps, peaks_per_scan) = (2usize, 15usize, 180usize);
        let t0 = 500.0;
        let mut scans = Vec::with_capacity(n_cycles * n_steps);
        let mut sweep_cy = Vec::with_capacity(n_cycles * n_steps);
        let mut sweep_st = Vec::with_capacity(n_cycles * n_steps);
        for cy in 0..n_cycles {
            for s in 0..n_steps {
                let mut peaks = Vec::with_capacity(peaks_per_scan);
                for p in 0..peaks_per_scan {
                    let mz = 200.0 + p as f32 * 0.5;
                    let w = 1.0 + ((s + p + cy * 3) % 11) as f32 * 10.0;
                    peaks.push(pk(mz, w));
                }
                let scan_index = scans.len() as u32;
                scans.push(make_scan(
                    scan_index,
                    cy as f64 + 0.01 * s as f64,
                    t0 + s as f64 * step,
                    hw,
                    peaks,
                ));
                sweep_cy.push(cy as u32);
                sweep_st.push(s as u32);
            }
        }
        let sweep = crate::spectra::Q1SweepCols {
            scan_index: (0..scans.len() as u32).collect(),
            cycle: sweep_cy,
            step: sweep_st,
        };
        let grid = Q1Grid::build(&scans, &sweep).unwrap();
        let dec = Q1Dec::build(&scans, &grid, tol_ppm);
        let ctx = Q1DecCtx::new(&grid, &scans, 1.0, tol_ppm);

        let mut scratch = Q1DecScratch::default();
        assert_eq!(scratch.resident_bytes(), 0);

        let si0 = grid.scan(0, 0).unwrap();
        let key0 = peak_cache_key(si0, 0);
        let true_off = dec.off[scans[si0].scan_index as usize][0];
        let bogus: i8 = if true_off == 127 { -127 } else { 127 };

        // Force epoch wrap across u32::MAX -> 0 -> 1.
        scratch.cache.epoch = u32::MAX - 1;
        scratch.cache.insert(key0, bogus);
        assert_eq!(scratch.cache.get(key0), Some(bogus));
        scratch.clear_cache();
        assert_eq!(scratch.cache.epoch, u32::MAX);
        assert_eq!(scratch.cache.get(key0), None);
        scratch.cache.insert(key0, bogus);
        assert_eq!(scratch.cache.get(key0), Some(bogus));
        scratch.clear_cache();
        assert_eq!(scratch.cache.epoch, 1);
        assert_eq!(scratch.cache.get(key0), None);
        assert_eq!(peak_offset_on_demand(&ctx, 0, 0, 0, &mut scratch), true_off);

        // Exceed CACHE_SLOTS (4096) in a single epoch to exercise 4-way eviction.
        scratch.clear_cache();
        let total_peaks = n_cycles * n_steps * peaks_per_scan;
        assert!(total_peaks > CACHE_SLOTS);
        for cy in 0..grid.n_cycles as u32 {
            for s in 0..grid.n_steps as u32 {
                let si = grid.scan(cy, s).unwrap();
                let scan = &scans[si];
                for j in 0..scan.peaks.len() {
                    let got = peak_offset_on_demand(&ctx, cy, s, j, &mut scratch);
                    let want = dec.off[scan.scan_index as usize][j];
                    assert_eq!(got, want, "fill cy={cy} s={s} j={j}");
                }
            }
        }
        assert!(
            scratch.resident_bytes() >= CACHE_SLOTS * std::mem::size_of::<CacheSlot>(),
            "resident_bytes={}",
            scratch.resident_bytes()
        );
        for cy in (0..grid.n_cycles as u32).rev() {
            for s in (0..grid.n_steps as u32).rev() {
                let si = grid.scan(cy, s).unwrap();
                let scan = &scans[si];
                for j in (0..scan.peaks.len()).rev() {
                    let got = peak_offset_on_demand(&ctx, cy, s, j, &mut scratch);
                    let want = dec.off[scan.scan_index as usize][j];
                    assert_eq!(got, want, "recheck cy={cy} s={s} j={j}");
                }
            }
        }
    }

    #[test]
    fn ms2_run_on_demand_and_cached_match_whole_run_build_bits() {
        let (step, hw, tol_ppm, tol_steps) = (0.76, 1.9, 20.0, 1.0);
        let (n_cycles, n_steps) = (6usize, 20usize);
        let t0 = 595.0;
        let target_mz = |s: usize| t0 + s as f64 * step + 0.000_029;
        let ubiq_valley = [
            15.0f32, 40.0, 80.0, 120.0, 80.0, 20.0, 5.0, 50.0, 110.0, 70.0, 10.0, 4.0, 60.0, 95.0,
            55.0, 12.0, 4.0, 45.0, 75.0, 25.0,
        ];
        let split_prof = [
            15.0f32, 60.0, 100.0, 120.0, 60.0, 5.0, 55.0, 90.0, 110.0, 60.0, 20.0, 8.0,
        ];
        let mut scans = Vec::with_capacity(n_cycles * n_steps);
        let mut sweep_idx = Vec::with_capacity(n_cycles * n_steps);
        let mut sweep_cy = Vec::with_capacity(n_cycles * n_steps);
        let mut sweep_st = Vec::with_capacity(n_cycles * n_steps);
        for cy in 0..n_cycles {
            for s in 0..n_steps {
                let mut peaks = Vec::new();
                // Ubiquitous chain spanning 0..n_steps with multiple valley splits.
                peaks.push(pk(300.0, ubiq_valley[s] + cy as f32 * 2.0));
                // Ubiquitous unbroken chain spanning 0..n_steps.
                peaks.push(pk(350.0, 10.0 + s as f32 * 2.0 + cy as f32));
                // Shared fragment m/z with a valley split between steps 8 and 9.
                if (3..=14).contains(&s) {
                    peaks.push(pk(450.0, split_prof[s - 3]));
                }
                // Candidate-specific bumps at steps 6 and 13.
                if (4..=8).contains(&s) {
                    let p = [10.0f32, 40.0, 100.0, 40.0, 10.0];
                    peaks.push(pk(550.0, p[s - 4] * (cy + 1) as f32));
                }
                if (11..=15).contains(&s) {
                    let p = [10.0f32, 40.0, 100.0, 40.0, 10.0];
                    peaks.push(pk(650.0, p[s - 11]));
                }
                if s == 6 || s == 13 {
                    peaks.push(pk(750.0, 0.0));
                }
                let scan_index = 3 + scans.len() as u32 * 5;
                scans.push(make_scan(
                    scan_index,
                    cy as f64 + 0.01 * s as f64,
                    target_mz(s),
                    hw,
                    peaks,
                ));
                sweep_idx.push(scan_index);
                sweep_cy.push(cy as u32);
                sweep_st.push(s as u32);
            }
        }
        let sweep = crate::spectra::Q1SweepCols {
            scan_index: sweep_idx,
            cycle: sweep_cy,
            step: sweep_st,
        };
        let grid = Q1Grid::build(&scans, &sweep).unwrap();
        let ms2_run = crate::spectra::Ms2Run::from_scans(&scans);

        let dec_aos = Q1Dec::build(&scans, &grid, tol_ppm);
        let dec_soa = Q1Dec::build(&ms2_run, &grid, tol_ppm);
        assert_eq!(dec_soa.step_mz.to_bits(), dec_aos.step_mz.to_bits());
        assert_eq!(dec_soa.off, dec_aos.off);

        let tol_mz = tol_steps * dec_soa.step_mz;
        let ctx_run = Q1DecCtx::new(&grid, &ms2_run, tol_steps, tol_ppm);
        let ctx_run_explicit =
            Q1DecCtx::with_tol_mz(&grid, &ms2_run, dec_soa.step_mz, tol_mz, tol_ppm);
        let model = Q1FragModel {
            step_mz: step,
            half_width_mz: hw,
            edge_width_mz: 1.5,
            offset_terms: Vec::new(),
            tolerances: Default::default(),
        };

        type CandCase<'a> = (u32, u32, &'a [f64], &'a [f64], &'a [u32], u32, usize);
        let candidates: &[CandCase<'_>] = &[
            (
                2,
                6,
                &[300.0, 350.0, 450.0, 550.0, 750.0],
                &[0.3, 0.25, 0.2, 0.25, -0.1],
                &[0, 1, 2, 3, 4],
                0,
                n_steps,
            ),
            (
                2,
                11,
                &[300.0, 350.0, 450.0, 650.0],
                &[0.2, 0.2, 0.35, 0.25],
                &[1, 2, 3],
                9,
                5,
            ),
            (
                3,
                13,
                &[300.0, 350.0, 450.0, 550.0, 650.0, 750.0],
                &[0.15, 0.15, 0.2, 0.15, 0.3, 0.05],
                &[1, 3, 5],
                10,
                4,
            ),
            (
                4,
                7,
                &[300.0, 350.0, 450.0, 550.0],
                &[0.4, 0.2, 0.2, 0.2],
                &[],
                0,
                0,
            ),
        ];

        // Reuse one Q1DecScratch across all candidates (forward and reversed) so the 64 KiB
        // cache stays warm across ubiquitous chains and valley splits.
        let mut scratch = Q1DecScratch::new();
        let order_fwd = [0usize, 1, 2, 3];
        let order_rev = [3usize, 2, 1, 0];
        for (pass, order) in [order_fwd, order_rev].iter().enumerate() {
            for &idx in order {
                let (cy, st, targets, preds, p_cycles, s0, ns) = candidates[idx];
                let pm = (target_mz(st as usize) * 1e4).round() / 1e4;
                let centres = vec![pm; targets.len()];
                let fzs = vec![1i32; targets.len()];
                let apex_scan = grid.scan(cy, st).unwrap();
                let cand_q1 = CandQ1::new(&model, pm, 2, 1.0, targets, &fzs, preds, &|_| 1.0);
                let (py, pidx) =
                    build_patch_matches(&grid, &scans, p_cycles, s0, ns, targets, tol_ppm);
                let pm_src = PatchMatches {
                    cycles: p_cycles,
                    s0,
                    ns,
                    nf: targets.len(),
                    y: &py,
                    peak_idx: &pidx,
                };
                let want = row_evidence(
                    &dec_aos, tol_mz, &grid, &scans, apex_scan, pm, targets, &centres, preds,
                    tol_ppm,
                );
                let got = row_evidence_cand_from_patch_cached(
                    &ctx_run,
                    &pm_src,
                    apex_scan,
                    pm,
                    &cand_q1.frags,
                    &centres,
                    &mut scratch,
                );
                assert_ev_bits(got, &want, &format!("run_cached_pass{pass}_cand{idx}"));
                let got_explicit = row_evidence_cand_from_patch_cached(
                    &ctx_run_explicit,
                    &pm_src,
                    apex_scan,
                    pm,
                    &cand_q1.frags,
                    &centres,
                    &mut scratch,
                );
                assert_ev_bits(
                    got_explicit,
                    &want,
                    &format!("run_cached_explicit_pass{pass}_cand{idx}"),
                );
            }
        }
        assert!(scratch.resident_bytes() >= CACHE_SLOTS * std::mem::size_of::<CacheSlot>());
    }

    #[test]
    fn q1dec_halo_truncation_counterexample_proves_full_cycle_needed() {
        // Truncating the left edge of this chain at s_lo = 1 drops the 100.0 peak that anchors
        // the valley at step 2 (4.0 < 0.5 * min(100.0, 50.0) == 25.0). Without 100.0 the dip
        // fails the valley test (4.0 >= 0.5 * min(7.0, 50.0) == 3.5), merging both segments
        // and shifting every remaining peak's centroid; thus q1_deconvolved requires full cycles.
        let step = 0.76;
        let prof = [100.0f64, 7.0, 4.0, 20.0, 30.0, 50.0];
        let target: Vec<f64> = (0..prof.len()).map(|s| 500.0 + s as f64 * step).collect();
        assert_eq!(segments(&prof), vec![(0, 3), (3, 6)]);
        assert_eq!(segments(&prof[1..]), vec![(0, 5)]);

        let full_steps: Vec<Vec<Peak>> = prof.iter().map(|&v| vec![pk(450.0, v as f32)]).collect();
        let full_refs: Vec<&[Peak]> = full_steps.iter().map(|v| v.as_slice()).collect();
        let full_off = annotate_run(&full_refs, &target, step, 20.0);
        let trunc_off = annotate_run(&full_refs[1..], &target[1..], step, 20.0);

        for (s, &tgt) in target.iter().enumerate().skip(1) {
            let full_cen = centroid_from_offset(tgt, full_off[s][0], step);
            let trunc_cen = centroid_from_offset(tgt, trunc_off[s - 1][0], step);
            assert_ne!(
                trunc_off[s - 1][0],
                full_off[s][0],
                "step {s}: truncated offset should differ from full cycle"
            );
            assert_ne!(
                trunc_cen.to_bits(),
                full_cen.to_bits(),
                "step {s}: truncated centroid {trunc_cen} should differ from full centroid {full_cen}"
            );
        }
    }

    fn nearest_all_ref(a: &[Peak], b: &[Peak], tol_ppm: f64) -> Vec<u32> {
        let mut out = vec![NONE; a.len()];
        let mut j = 0usize;
        for (i, slot) in out.iter_mut().enumerate() {
            let x = a[i].mz as f64;
            let (lo, hi) = ppm_bounds(x, tol_ppm);
            while j < b.len() && (b[j].mz as f64) < lo {
                j += 1;
            }
            let (mut k, mut best, mut bd) = (j, NONE, f64::MAX);
            while k < b.len() && (b[k].mz as f64) <= hi {
                let d = (b[k].mz as f64 - x).abs();
                if d < bd {
                    bd = d;
                    best = k as u32;
                }
                k += 1;
            }
            *slot = best;
        }
        out
    }

    fn segments_ref(v: &[f64]) -> Vec<(usize, usize)> {
        let n = v.len();
        let mut cuts = vec![0usize];
        let mut left = 0.0f64;
        for q in 0..n {
            if q >= 1 && q + 1 < n && v[q] < v[q - 1] && v[q] <= v[q + 1] {
                let mut k = q + 1;
                while k + 1 < n && v[k + 1] >= v[k] {
                    k += 1;
                }
                if v[q] < VALLEY * left.min(v[k]) {
                    cuts.push(q + 1);
                    left = 0.0;
                    continue;
                }
            }
            left = left.max(v[q]);
        }
        cuts.push(n);
        cuts.windows(2).map(|w| (w[0], w[1])).collect()
    }

    /// Reference implementation matching the pre-`ZTS-17` `next`/`has_prev`/`starts` algorithm.
    fn annotate_run_reference(
        peaks: &[&[Peak]],
        target: &[f64],
        step: f64,
        tol_ppm: f64,
    ) -> Vec<Vec<i8>> {
        let n = peaks.len();
        let next: Vec<Vec<u32>> = (0..n)
            .map(|s| {
                if s + 1 < n {
                    let ab = nearest_all_ref(peaks[s], peaks[s + 1], tol_ppm);
                    let ba = nearest_all_ref(peaks[s + 1], peaks[s], tol_ppm);
                    ab.iter()
                        .enumerate()
                        .map(|(i, &k)| {
                            if k != NONE && ba[k as usize] == i as u32 {
                                k
                            } else {
                                NONE
                            }
                        })
                        .collect()
                } else {
                    vec![NONE; peaks[s].len()]
                }
            })
            .collect();
        let mut has_prev: Vec<Vec<bool>> = peaks.iter().map(|p| vec![false; p.len()]).collect();
        for s in 0..n.saturating_sub(1) {
            for &k in &next[s] {
                if k != NONE {
                    has_prev[s + 1][k as usize] = true;
                }
            }
        }
        let mut out: Vec<Vec<i8>> = peaks.iter().map(|p| vec![0i8; p.len()]).collect();
        for s in 0..n {
            let starts: Vec<usize> = (0..peaks[s].len()).filter(|&i| !has_prev[s][i]).collect();
            for i in starts {
                let mut chain = Vec::new();
                let (mut ss, mut ii) = (s, i);
                loop {
                    chain.push((ss, ii));
                    let k = next[ss][ii];
                    if k == NONE {
                        break;
                    }
                    ss += 1;
                    ii = k as usize;
                }
                if chain.len() == 1 {
                    continue;
                }
                let v: Vec<f64> = chain
                    .iter()
                    .map(|&(ss, ii)| peaks[ss][ii].intensity as f64)
                    .collect();
                for (a, b) in segments_ref(&v) {
                    let cen = segment_centroid_steps(&v, |q| chain[q].0, target, a, b);
                    for &(ss, ii) in &chain[a..b] {
                        out[ss][ii] = encode(cen - target[ss], step);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn for_each_segment_matches_segments_into_on_edge_cases() {
        let cases: &[&[f64]] = &[
            &[],
            &[5.0],
            &[1.0, 2.0, 3.0, 4.0],
            &[4.0, 3.0, 2.0, 1.0],
            &[5.0, 5.0, 5.0, 5.0],
            &[100.0, 40.0, 45.0, 5.0, 100.0],
            &[10.0, 60.0, 100.0, 60.0, 10.0, 5.0, 60.0, 90.0, 60.0, 10.0],
            &[10.0, 80.0, 5.0, 70.0, 4.0, 60.0, 10.0],
            &[50.0, 10.0, 60.0],
            &[0.0, 0.0, 0.0, 0.0],
        ];
        for (ci, &v) in cases.iter().enumerate() {
            let mut got = Vec::new();
            for_each_segment(v, |a, b| got.push((a, b)));
            let want = segments_ref(v);
            assert_eq!(got, want, "case {ci}: {v:?}");
        }
        let mut empty = Vec::new();
        for_each_segment(&[], |a, b| empty.push((a, b)));
        assert_eq!(empty, vec![(0, 0)]);
    }

    #[test]
    fn streaming_annotate_run_matches_legacy_reference_and_empty_edges() {
        let step = 0.76;
        let check = |tag: &str, steps: &[Vec<Peak>], tol_ppm: f64| {
            let target: Vec<f64> = (0..steps.len()).map(|s| 500.0 + s as f64 * step).collect();
            let refs: Vec<&[Peak]> = steps.iter().map(Vec::as_slice).collect();
            let want = annotate_run_reference(&refs, &target, step, tol_ppm);
            let aos_views: Vec<ScanPeaks<'_>> =
                steps.iter().map(|s| ScanPeaks::AoS(s.as_slice())).collect();
            let got_aos = annotate_run_views(&aos_views, &target, step, tol_ppm);
            assert_eq!(got_aos, want, "{tag} AoS");
            let mzs: Vec<Vec<f32>> = steps
                .iter()
                .map(|s| s.iter().map(|p| p.mz).collect())
                .collect();
            let ints: Vec<Vec<f32>> = steps
                .iter()
                .map(|s| s.iter().map(|p| p.intensity).collect())
                .collect();
            let soa_views: Vec<ScanPeaks<'_>> = mzs
                .iter()
                .zip(&ints)
                .map(|(m, i)| ScanPeaks::SoA {
                    mz: m.as_slice(),
                    intensity: i.as_slice(),
                })
                .collect();
            let got_soa = annotate_run_views(&soa_views, &target, step, tol_ppm);
            assert_eq!(got_soa, want, "{tag} SoA");
        };

        check("empty", &[], 20.0);
        check(
            "single_step",
            &[vec![pk(200.0, 10.0), pk(300.0, 5.0)]],
            20.0,
        );
        check(
            "empty_interior_and_trailing",
            &[
                vec![pk(200.0, 10.0)],
                vec![pk(200.0, 50.0)],
                vec![],
                vec![pk(200.0, 40.0)],
                vec![pk(200.0, 20.0)],
                vec![],
            ],
            20.0,
        );
        // Ubiquitous chain with valley splits, flank dip, zero-intensity chain, tie, asymmetric ppm.
        let ubiq = [
            100.0f32, 40.0, 45.0, 5.0, 100.0, 8.0, 90.0, 70.0, 5.0, 80.0, 20.0, 4.0, 60.0,
        ];
        let mut rich = Vec::with_capacity(ubiq.len());
        for (s, &u) in ubiq.iter().enumerate() {
            let mut ps = vec![pk(150.0, 0.0), pk(300.0, u)];
            if s % 2 == 0 {
                ps.push(pk(400.0, 50.0));
                ps.push(pk(400.002, 20.0));
            } else {
                ps.push(pk(400.001, 25.0));
            }
            if s == 2 {
                ps.push(pk(500.0, 10.0));
            } else if s == 3 {
                ps.push(pk(500.009, 10.0));
            }
            ps.sort_by(|a, b| a.mz.total_cmp(&b.mz));
            rich.push(ps);
        }
        check("rich_edges", &rich, 20.0);

        // +/-127 saturation on a long monotone chain.
        let long: Vec<Vec<Peak>> = (0..40usize)
            .map(|s| vec![pk(250.0, if s == 0 { 1e9 } else { 1.0 })])
            .collect();
        check("saturation_low", &long, 20.0);
        let long_hi: Vec<Vec<Peak>> = (0..40usize)
            .map(|s| vec![pk(250.0, if s == 39 { 1e9 } else { 1.0 })])
            .collect();
        check("saturation_high", &long_hi, 20.0);

        // 50-case deterministic XorShift64 fuzz.
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..50usize {
            let n_steps = next() as usize % 14;
            let mut steps = Vec::with_capacity(n_steps);
            for _ in 0..n_steps {
                let np = next() as usize % 10;
                let mut ps = Vec::with_capacity(np);
                for _ in 0..np {
                    let base = 200.0f32 + (next() % 5) as f32 * 50.0;
                    let jitter = ((next() % 41) as f32 - 20.0) * 0.0004;
                    let inten = match next() % 12 {
                        0 => 0.0,
                        _ => (next() % 200) as f32 + 1.0,
                    };
                    ps.push(pk(base + jitter, inten));
                }
                ps.sort_by(|a, b| a.mz.total_cmp(&b.mz));
                steps.push(ps);
            }
            let tol = match case % 4 {
                0 => 0.0,
                1 => 5.0,
                2 => 20.0,
                _ => 50.0,
            };
            check(&format!("fuzz_{case}"), &steps, tol);
        }
    }

    #[test]
    fn peak_offset_in_run_views_matches_annotate_run_views_on_truncated_windows() {
        let step = 0.76;
        let tol_ppm = 20.0;
        // Halo-truncation counterexample: full cycle differs from truncated [1..6].
        let prof = [100.0f32, 7.0, 4.0, 20.0, 30.0, 50.0];
        let full_scans: Vec<Ms2Scan> = prof
            .iter()
            .enumerate()
            .map(|(s, &inten)| {
                make_scan(
                    s as u32,
                    s as f64 * 0.01,
                    500.0 + s as f64 * step,
                    1.9,
                    vec![pk(450.0, inten)],
                )
            })
            .collect();
        let target: Vec<f64> = full_scans.iter().map(|s| s.window.target_mz).collect();
        let sweep = crate::spectra::Q1SweepCols {
            scan_index: (0..full_scans.len() as u32).collect(),
            cycle: vec![0; full_scans.len()],
            step: (0..full_scans.len() as u32).collect(),
        };
        let grid = Q1Grid::build(&full_scans, &sweep).unwrap();
        let ctx = Q1DecCtx::new(&grid, &full_scans, 1.0, tol_ppm);
        let views: Vec<ScanPeaks<'_>> = full_scans
            .iter()
            .map(|s| ScanPeaks::AoS(s.peaks.as_slice()))
            .collect();
        let (s0, s1) = (1usize, 6usize);
        let trunc_ref = annotate_run_views(&views[s0..s1], &target[s0..s1], step, tol_ppm);
        let mut scratch = Q1DecScratch::new_small();
        let mut full_scratch = Q1DecScratch::new();
        for pass in 0..2 {
            // Do not clear between pass 0 (cold) and pass 1 (warm).
            for (si, want_row) in trunc_ref.iter().enumerate().take(s1 - s0) {
                let got = peak_offset_in_run_views(
                    &views[s0..s1],
                    &target[s0..s1],
                    step,
                    tol_ppm,
                    si,
                    0,
                    &mut scratch,
                );
                assert_eq!(got, want_row[0], "halo pass={pass} si={si}");
                let full_off =
                    peak_offset_on_demand(&ctx, 0, (s0 + si) as u32, 0, &mut full_scratch);
                assert_ne!(
                    got, full_off,
                    "truncated window must differ from full-cycle on halo counterexample si={si}"
                );
            }
        }

        // Multi-chain fixture with missing/empty steps and >256 peaks to force 4 KiB eviction.
        let n_steps = 12usize;
        let peaks_per = 32usize; // 12 * 32 = 384 > 64 * 4 = 256 small-cache slots
        let mut steps: Vec<Vec<Peak>> = Vec::with_capacity(n_steps);
        let t2: Vec<f64> = (0..n_steps).map(|s| 400.0 + s as f64 * step).collect();
        for s in 0..n_steps {
            if s == 5 || s == 9 {
                steps.push(Vec::new());
            } else {
                let ps: Vec<Peak> = (0..peaks_per)
                    .map(|j| {
                        let mz = 200.0 + j as f32 * 5.0;
                        let inten = match s {
                            2 | 7 => 4.0 + (j % 3) as f32,
                            _ => 20.0 + ((s * 13 + j * 7) % 90) as f32,
                        };
                        pk(mz, inten)
                    })
                    .collect();
                steps.push(ps);
            }
        }
        let v2: Vec<ScanPeaks<'_>> = steps.iter().map(|s| ScanPeaks::AoS(s.as_slice())).collect();
        let want2 = annotate_run_views(&v2, &t2, step, tol_ppm);
        scratch.clear_cache();
        for (s, want_row) in want2.iter().enumerate().take(n_steps) {
            for (j, &want) in want_row.iter().enumerate() {
                let got = peak_offset_in_run_views(&v2, &t2, step, tol_ppm, s, j, &mut scratch);
                assert_eq!(got, want, "asc s={s} j={j}");
            }
        }
        assert_eq!(
            scratch.cache.slots.len(),
            64 * CACHE_WAYS,
            "expected small 4 KiB cache"
        );
        for s in (0..n_steps).rev() {
            for j in (0..steps[s].len()).rev() {
                let got = peak_offset_in_run_views(&v2, &t2, step, tol_ppm, s, j, &mut scratch);
                assert_eq!(got, want2[s][j], "desc s={s} j={j}");
            }
        }
    }
}
