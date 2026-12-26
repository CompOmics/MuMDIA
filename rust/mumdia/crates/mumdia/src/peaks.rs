//! Top-K chromatographic peak enumeration (sensitivity program,
//! docs/11_compete_rescore_fdr.md, backlog P1).
//!
//! The central sensitivity hypothesis is that MuMDIA selects one chromatographic
//! apex too early, so the correct peak is discarded before the scorer ever sees it
//! (docs/20_sensitivity_and_quantification_playbook.md). This module is the
//! non-destructive alternative: given a candidate's consensus elution profile
//! (summed observed fragment intensity per acquisition-scan group, aligned to a
//! monotonic RT axis), it enumerates up to `K` local-maximum peak groups, each with
//! an apex, peak boundaries, an integrated evidence score, and a rank. Downstream
//! code can then compute features for every retained peak and let an out-of-fold
//! peak-selection model choose, instead of committing to one apex up front.
//!
//! This module is intentionally pure and side-effect free so it is cheap to unit
//! test with synthetic chromatograms (see the tests) and carries no dependency on
//! the extraction hot path. `enumerate_peaks(.., k = 1, ..)` returns the single
//! strongest peak group (the global-argmax apex with the same fractional-height
//! boundary walk the features stage uses), so callers can adopt it incrementally.

/// One retained chromatographic peak group for a candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct PeakGroup {
    /// Index of the apex within the input profile.
    pub apex_idx: usize,
    /// Inclusive left boundary index.
    pub start_idx: usize,
    /// Inclusive right boundary index.
    pub end_idx: usize,
    /// Intensity at the apex.
    pub apex_intensity: f32,
    /// Integrated intensity within `[start_idx, end_idx]` (the evidence score).
    pub area: f32,
    /// Rank by evidence (`area`), 0 = strongest. Assigned after sorting.
    pub rank: usize,
}

/// Reusable scratch buffers for [`enumerate_peaks_into`] so repeated calls in the
/// extraction hot loop perform zero heap allocations once warmed up.
#[derive(Clone, Debug, Default)]
pub struct PeakScratch {
    maxima: Vec<usize>,
    peaks: Vec<PeakGroup>,
}

/// Reusable result cache for [`enumerate_peaks_into`] (retains `Vec<PeakGroup>` capacity
/// across candidates when cleared).
#[derive(Clone, Debug, Default)]
pub struct PeakCache {
    /// Requested `k` for which `peaks` holds the exact prefix; `None` when empty/invalidated.
    k: Option<usize>,
    /// Cached peaks (empty when invalidated or when the profile had no qualifying maxima).
    peaks: Vec<PeakGroup>,
}

impl PeakCache {
    /// Invalidate the cached result while preserving its heap allocation.
    #[inline]
    pub fn clear(&mut self) {
        self.k = None;
        self.peaks.clear();
    }

    #[inline]
    pub fn k(&self) -> Option<usize> {
        self.k
    }

    #[inline]
    pub fn as_slice(&self) -> &[PeakGroup] {
        &self.peaks
    }

    /// Recompute up to `k` peaks from `profile` into this cache using `scratch` and record `k`.
    pub fn refill(
        &mut self,
        profile: &[f32],
        k: usize,
        bound_fraction: f32,
        min_prominence_frac: f32,
        scratch: &mut PeakScratch,
    ) {
        enumerate_peaks_into(
            profile,
            k,
            bound_fraction,
            min_prominence_frac,
            scratch,
            &mut self.peaks,
        );
        self.k = Some(k);
    }

    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.peaks.capacity()
    }
}

/// Enumerate up to `k` peak groups from `profile` into `out`, reusing `scratch` and `out`
/// allocations. Identical semantics and bit-exact output to [`enumerate_peaks`].
pub fn enumerate_peaks_into(
    profile: &[f32],
    k: usize,
    bound_fraction: f32,
    min_prominence_frac: f32,
    scratch: &mut PeakScratch,
    out: &mut Vec<PeakGroup>,
) {
    out.clear();
    if k == 0 || profile.is_empty() {
        return;
    }
    let n = profile.len();
    // A non-finite value is never a maximum, never inside a peak, and sets no scale.
    let global_max = profile
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0f32, f32::max);
    if global_max <= 0.0 {
        return;
    }
    let prom_floor = min_prominence_frac.max(0.0) * global_max;

    // 1) Local maxima, one per flat run `i..=r` of equal values, at its left edge `i`: the
    //    run is a maximum only when the profile is strictly lower on BOTH sides of it (an
    //    edge of the profile counts as lower). A step on a rising or falling flank
    //    (`[0, 1, 1, 6]`) is flat but not a maximum; taking it as one filled the top-K
    //    slots of an integer count profile with flank steps.
    let lower = |j: usize, v: f32| profile[j].is_nan() || profile[j] < v;
    scratch.maxima.clear();
    let mut i = 0;
    while i < n {
        let v = profile[i];
        let mut r = i;
        while r + 1 < n && profile[r + 1] == v {
            r += 1;
        }
        if v.is_finite()
            && v > 0.0
            && v >= prom_floor
            && (i == 0 || lower(i - 1, v))
            && (r + 1 == n || lower(r + 1, v))
        {
            scratch.maxima.push(i);
        }
        i = r + 1;
    }
    if scratch.maxima.is_empty() {
        return;
    }

    // 2) Boundaries for each maximum by the fractional-height descent walk.
    let bound_frac = bound_fraction.max(0.0);
    scratch.peaks.clear();
    scratch.peaks.reserve(scratch.maxima.len());
    for &apex in &scratch.maxima {
        let apex_v = profile[apex];
        let thr = bound_frac * apex_v;
        // walk left: stop below threshold, at a non-finite value, or when the profile
        // turns upward
        let mut start = apex;
        while start > 0 {
            let prev = profile[start - 1];
            if !prev.is_finite() || prev < thr || prev > profile[start] {
                break;
            }
            start -= 1;
        }
        // walk right
        let mut end = apex;
        while end + 1 < n {
            let next = profile[end + 1];
            if !next.is_finite() || next < thr || next > profile[end] {
                break;
            }
            end += 1;
        }
        let area: f32 = profile[start..=end].iter().sum();
        scratch.peaks.push(PeakGroup {
            apex_idx: apex,
            start_idx: start,
            end_idx: end,
            apex_intensity: apex_v,
            area,
            rank: 0,
        });
    }

    // 3) Deduplicate maxima that fall inside another (stronger) peak's envelope.
    //    Strict total order: every `apex_idx` in `scratch.maxima` is strictly unique, so
    //    `sort_unstable_by` produces the identical permutation as `sort_by` with zero
    //    auxiliary allocation.
    scratch.peaks.sort_unstable_by(|a, b| {
        crate::stats::cmp_desc_nan_last_f32(a.area, b.area)
            .then(crate::stats::cmp_desc_nan_last_f32(
                a.apex_intensity,
                b.apex_intensity,
            ))
            .then(a.apex_idx.cmp(&b.apex_idx))
    });
    out.reserve(k.min(scratch.peaks.len()));
    for p in scratch.peaks.iter() {
        let overlaps = out
            .iter()
            .any(|q| p.apex_idx >= q.start_idx && p.apex_idx <= q.end_idx);
        if !overlaps {
            let mut kept = p.clone();
            kept.rank = out.len();
            out.push(kept);
            if out.len() == k {
                break;
            }
        }
    }
}

/// Enumerate up to `k` peak groups from a chromatographic `profile`.
///
/// * `profile` — non-negative intensities per scan group along a monotonic RT axis.
/// * `k` — maximum peaks to return (>= 1; `k == 0` yields an empty vector).
/// * `bound_fraction` — peak-boundary threshold as a fraction of the local apex
///   height (matches `features.bound_peak_fraction`, default 1/3): the walk stops
///   when the profile drops below `bound_fraction * apex` or turns back upward
///   (a valley), whichever comes first.
/// * `min_prominence_frac` — a local maximum is ignored unless its height is at
///   least this fraction of the global maximum, suppressing noise flicker. Use
///   `0.0` to keep every local maximum.
///
/// Peaks are returned strongest-first by integrated `area`, deduplicated so two
/// maxima inside one peak envelope collapse to the stronger one. Determinism: ties
/// break by earlier `apex_idx`.
pub fn enumerate_peaks(
    profile: &[f32],
    k: usize,
    bound_fraction: f32,
    min_prominence_frac: f32,
) -> Vec<PeakGroup> {
    let mut scratch = PeakScratch::default();
    let mut out = Vec::new();
    enumerate_peaks_into(
        profile,
        k,
        bound_fraction,
        min_prominence_frac,
        &mut scratch,
        &mut out,
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const FR: f32 = 1.0 / 3.0;

    #[test]
    fn empty_or_zero_profile_yields_no_peaks() {
        assert!(enumerate_peaks(&[], 5, FR, 0.1).is_empty());
        assert!(enumerate_peaks(&[0.0, 0.0, 0.0], 5, FR, 0.1).is_empty());
    }

    #[test]
    fn single_true_peak() {
        // one clean triangular peak apexing at index 3
        let p = [0.0, 1.0, 4.0, 9.0, 4.0, 1.0, 0.0];
        let peaks = enumerate_peaks(&p, 5, FR, 0.1);
        assert_eq!(peaks.len(), 1);
        assert_eq!(peaks[0].apex_idx, 3);
        assert_eq!(peaks[0].rank, 0);
        // boundaries descend to >= 1/3 * 9 = 3.0: indices 2..=4 (value 4) are in,
        // 1 and 5 (value 1) are below threshold.
        assert_eq!(peaks[0].start_idx, 2);
        assert_eq!(peaks[0].end_idx, 4);
    }

    #[test]
    fn k1_returns_only_the_strongest() {
        // two peaks; K=1 keeps the strongest (area) one only
        let p = [0.0, 9.0, 0.0, 0.0, 5.0, 0.0];
        let peaks = enumerate_peaks(&p, 1, FR, 0.1);
        assert_eq!(peaks.len(), 1);
        assert_eq!(peaks[0].apex_idx, 1);
    }

    #[test]
    fn interference_dominant_but_true_peak_retained_with_topk() {
        // A dominant interference peak (broad+tall plateau, apex idx 1, largest
        // integrated area) and a genuine but weaker true peak (apex idx 8). K=1
        // keeps only the dominant interferent and DISCARDS the true peak; K>=2
        // RETAINS the true peak so the scorer can still choose it. This is the core
        // sensitivity behaviour: preserve the correct peak instead of discarding it
        // early (spec 01 §3.1).
        let p = [
            0.0, 20.0, 20.0, 20.0, 0.0, 0.0, 6.0, 8.0, 9.0, 8.0, 6.0, 0.0,
        ];
        let k1 = enumerate_peaks(&p, 1, FR, 0.05);
        assert_eq!(k1.len(), 1);
        assert_eq!(k1[0].apex_idx, 1, "K=1 keeps the dominant interferent");
        assert!(
            !k1.iter().any(|pk| pk.apex_idx == 8),
            "K=1 discards the true peak"
        );
        let k3 = enumerate_peaks(&p, 3, FR, 0.05);
        assert!(
            k3.iter().any(|pk| pk.apex_idx == 8),
            "K>1 must retain the true peak at idx 8"
        );
    }

    #[test]
    fn two_local_maxima_ranked_by_area() {
        // broad peak (apex 2, larger area) vs sharp peak (apex 6, smaller area)
        let p = [2.0, 5.0, 6.0, 5.0, 2.0, 3.0, 7.0, 3.0, 0.0];
        let peaks = enumerate_peaks(&p, 5, FR, 0.1);
        assert!(peaks.len() >= 2);
        // rank 0 is the larger-area (broad) peak around idx 2
        assert_eq!(peaks[0].rank, 0);
        assert_eq!(peaks[0].apex_idx, 2);
        assert!(peaks.iter().any(|pk| pk.apex_idx == 6));
    }

    #[test]
    fn truncated_peak_at_left_edge() {
        // apex at index 0 (peak truncated by the window start)
        let p = [9.0, 6.0, 3.0, 1.0, 0.0];
        let peaks = enumerate_peaks(&p, 5, FR, 0.1);
        assert_eq!(peaks.len(), 1);
        assert_eq!(peaks[0].apex_idx, 0);
        assert_eq!(peaks[0].start_idx, 0);
    }

    #[test]
    fn prominence_filter_suppresses_noise_flicker() {
        // one real peak (apex 3, height 10) plus a tiny noise bump (height 1)
        let p = [0.0, 0.0, 5.0, 10.0, 5.0, 0.0, 1.0, 0.0];
        // min_prominence_frac 0.2 -> floor 2.0 drops the height-1 bump
        let peaks = enumerate_peaks(&p, 5, FR, 0.2);
        assert_eq!(peaks.len(), 1);
        assert_eq!(peaks[0].apex_idx, 3);
        // with no prominence filter the noise bump is also returned
        let peaks_all = enumerate_peaks(&p, 5, FR, 0.0);
        assert!(peaks_all.iter().any(|pk| pk.apex_idx == 6));
    }

    #[test]
    fn overlapping_maxima_collapse_to_stronger() {
        // a shoulder (idx 2) on the side of a main peak (idx 4): the shoulder apex
        // falls inside the main peak envelope and must not become a second peak
        let p = [0.0, 3.0, 5.0, 7.0, 9.0, 6.0, 3.0, 0.0];
        let peaks = enumerate_peaks(&p, 5, FR, 0.1);
        assert_eq!(peaks.len(), 1);
        assert_eq!(peaks[0].apex_idx, 4);
    }

    #[test]
    fn a_flat_step_on_a_flank_is_not_a_peak() {
        // Integer count profiles step on their flanks. Neither an ascending nor a descending
        // step is a maximum, with every local maximum kept (no prominence floor).
        for p in [
            [0.0, 1.0, 1.0, 6.0, 3.0, 0.0],
            [0.0, 2.0, 2.0, 7.0, 3.0, 0.0],
            [0.0, 6.0, 3.0, 2.0, 2.0, 0.0],
        ] {
            let peaks = enumerate_peaks(&p, 5, FR, 0.0);
            let top = p.iter().position(|&v| v >= 6.0).unwrap();
            assert_eq!(peaks.len(), 1, "{p:?}: {peaks:?}");
            assert_eq!(peaks[0].apex_idx, top, "{p:?}");
        }
        // A step at either end of the profile is a flank step too.
        assert_eq!(enumerate_peaks(&[2.0, 2.0, 7.0, 0.0], 5, FR, 0.0).len(), 1);
        assert_eq!(enumerate_peaks(&[0.0, 7.0, 2.0, 2.0], 5, FR, 0.0).len(), 1);
    }

    #[test]
    fn a_true_plateau_is_one_peak_at_its_left_edge() {
        let peaks = enumerate_peaks(&[0.0, 5.0, 5.0, 5.0, 0.0], 5, FR, 0.0);
        assert_eq!(peaks.len(), 1);
        assert_eq!(
            (peaks[0].apex_idx, peaks[0].start_idx, peaks[0].end_idx),
            (1, 1, 3)
        );
        assert_eq!(peaks[0].area, 15.0);
        // A plateau that runs to the edge of the profile is still one.
        assert_eq!(enumerate_peaks(&[4.0, 4.0, 0.0], 5, FR, 0.0)[0].apex_idx, 0);
        assert_eq!(enumerate_peaks(&[0.0, 4.0, 4.0], 5, FR, 0.0)[0].apex_idx, 1);
    }

    #[test]
    fn non_finite_values_are_neither_peaks_nor_inside_one() {
        let nan = f32::NAN;
        // The NaN bounds the peak beside it and adds nothing to its area.
        let peaks = enumerate_peaks(&[0.0, 4.0, nan, 9.0, 4.0, 0.0], 5, 0.0, 0.0);
        assert_eq!(peaks.len(), 2);
        assert_eq!((peaks[0].apex_idx, peaks[0].start_idx), (3, 3));
        assert!(peaks.iter().all(|p| p.area.is_finite()));
        // An infinity sets no scale and is no peak.
        let inf = enumerate_peaks(&[0.0, f32::INFINITY, 0.0, 3.0, 0.0], 5, FR, 0.1);
        assert_eq!(inf.len(), 1);
        assert_eq!(inf[0].apex_idx, 3);
        assert!(enumerate_peaks(&[nan, nan], 5, FR, 0.1).is_empty());
    }

    #[test]
    fn determinism_ties_break_by_earlier_apex() {
        // two identical peaks; equal area -> earlier apex ranks first, stable
        let p = [0.0, 5.0, 0.0, 5.0, 0.0];
        let a = enumerate_peaks(&p, 5, FR, 0.1);
        let b = enumerate_peaks(&p, 5, FR, 0.1);
        assert_eq!(a, b);
        assert_eq!(a[0].apex_idx, 1);
    }

    #[test]
    fn enumerate_peaks_into_reuses_buffers_and_matches_ties_and_non_finite() {
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        let mut big = vec![0.0f32; 257];
        for p in (5..250).step_by(12) {
            big[p - 1] = 3.0;
            big[p] = 7.0 + (p % 3) as f32;
            big[p + 1] = 3.0;
        }
        let profiles: &[&[f32]] = &[
            &big,
            &[],
            &[0.0, 0.0, 0.0],
            &[0.0, 5.0, 5.0, 0.0, 5.0, 5.0, 0.0, 5.0, 5.0, 0.0],
            &[0.0, 4.0, 6.0, 4.0, 0.0, 4.0, 6.0, 4.0, 0.0, 14.0, 0.0],
            &[0.0, 4.0, nan, 9.0, 4.0, 0.0, inf, 0.0, 9.0, 0.0],
            &[nan, f32::NEG_INFINITY, nan],
            &[2.0, 2.0, 7.0, 3.0, 2.0, 2.0, 0.0, 7.0, 0.0],
        ];
        let mut scratch = PeakScratch::default();
        let mut cache = PeakCache::default();
        let mut max_cap = 0usize;
        for (pi, prof) in profiles.iter().enumerate() {
            for &k in &[0usize, 1, 3, 5, 10] {
                cache.clear();
                assert_eq!(cache.k(), None);
                assert_eq!(cache.capacity(), max_cap, "clear() must retain capacity");
                cache.refill(prof, k, FR, 0.1, &mut scratch);
                assert_eq!(cache.k(), Some(k));
                max_cap = max_cap.max(cache.capacity());
                let got = cache.as_slice();
                let want = enumerate_peaks(prof, k, FR, 0.1);
                assert_eq!(got.len(), want.len(), "profile={pi} k={k}");
                for (a, b) in got.iter().zip(&want) {
                    assert_eq!(a.apex_idx, b.apex_idx, "profile={pi} k={k}");
                    assert_eq!(a.start_idx, b.start_idx, "profile={pi} k={k}");
                    assert_eq!(a.end_idx, b.end_idx, "profile={pi} k={k}");
                    assert_eq!(
                        a.apex_intensity.to_bits(),
                        b.apex_intensity.to_bits(),
                        "profile={pi} k={k}"
                    );
                    assert_eq!(a.area.to_bits(), b.area.to_bits(), "profile={pi} k={k}");
                    assert_eq!(a.rank, b.rank, "profile={pi} k={k}");
                }
            }
        }
        assert!(max_cap > 0);
    }
}
