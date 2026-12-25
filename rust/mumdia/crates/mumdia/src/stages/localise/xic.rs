//! Fragment presence at the identification apex, read back from the MS2 spectra
//! (docs/36_ptm_localisation.md).
//!
//! The chromatograms extract writes hold only a candidate's top library fragments, and only
//! those of the peptidoform that was searched, so most site-determining ions, and every ion
//! of a placement the library does not carry, are not in them. The spectra are therefore
//! read again: the scans of the isolation windows that hold the precursor (and, on
//! diaPASEF, whose 1/K0 range holds its apex 1/K0), the `apex_scans` either side of the
//! scan nearest the apex, and an ion is present when any peak of those scans lies within
//! the fragment tolerance of its calibrated m/z (and, with 1/K0, inside the band around the
//! apex 1/K0).

use std::collections::BTreeMap;

use mumdia_core::types::{IsolationWindow, Ms2Scan, WindowKey};

use crate::masscal::MassOffset;

/// Slots whose 1/K0 range is widened by this much when deciding whether it holds the apex
/// 1/K0, so a precursor at a slot edge still reads its slot.
const SLOT_IM_SLACK: f64 = 0.02;

/// One isolation window and its scans.
struct Slot {
    lower_mz: f64,
    upper_mz: f64,
    im_lower: Option<f64>,
    im_upper: Option<f64>,
    /// Scan indices, ascending in retention time.
    scans: Vec<usize>,
}

/// The MS2 scans grouped by isolation window, in window-key order.
pub(crate) struct ScanIndex {
    slots: Vec<Slot>,
}

impl ScanIndex {
    /// Group `scans` (RT-sorted, as `spectra::load_ms2` returns them) by window.
    pub(crate) fn new(scans: &[Ms2Scan]) -> ScanIndex {
        ScanIndex::from_meta(scans.len(), |i| &scans[i].window)
    }

    /// Group `n` scans (RT-sorted) by the isolation window returned by `window(i)`.
    pub(crate) fn from_meta<'a>(
        n: usize,
        window: impl Fn(usize) -> &'a IsolationWindow,
    ) -> ScanIndex {
        let mut by: BTreeMap<WindowKey, Vec<usize>> = BTreeMap::new();
        for i in 0..n {
            by.entry(window(i).key()).or_default().push(i);
        }
        let slots = by
            .into_values()
            .map(|v| {
                let w = window(v[0]);
                Slot {
                    lower_mz: w.lower_mz,
                    upper_mz: w.upper_mz,
                    im_lower: w.im_lower.map(f64::from),
                    im_upper: w.im_upper.map(f64::from),
                    scans: v,
                }
            })
            .collect();
        ScanIndex { slots }
    }

    /// The scans the evidence of a precursor at `prec_mz` (apex `apex_rt`, apex 1/K0
    /// `apex_im` where known) is read from: the windows holding it, pooled, in retention-time
    /// order, and the `apex_scans` either side of the one nearest the apex.
    pub(crate) fn apex_scans(
        &self,
        scans: &[Ms2Scan],
        prec_mz: f64,
        apex_rt: f64,
        apex_im: Option<f64>,
        apex_scans: usize,
    ) -> Vec<usize> {
        self.apex_scans_with(
            |i| scans[i].rt_seconds,
            prec_mz,
            apex_rt,
            apex_im,
            apex_scans,
        )
    }

    /// [`ScanIndex::apex_scans`] reading retention times from scalar slice `rts`.
    pub(crate) fn apex_scans_by_rt(
        &self,
        rts: &[f64],
        prec_mz: f64,
        apex_rt: f64,
        apex_im: Option<f64>,
        apex_scans: usize,
    ) -> Vec<usize> {
        self.apex_scans_with(|i| rts[i], prec_mz, apex_rt, apex_im, apex_scans)
    }

    fn apex_scans_with(
        &self,
        rt: impl Fn(usize) -> f64,
        prec_mz: f64,
        apex_rt: f64,
        apex_im: Option<f64>,
        apex_scans: usize,
    ) -> Vec<usize> {
        let reach = apex_scans + 1;
        let mut pool: Vec<usize> = Vec::new();
        for slot in self.holding(prec_mz, apex_im) {
            let idx = &slot.scans;
            let at = idx.partition_point(|&i| rt(i) < apex_rt);
            let from = at.saturating_sub(reach);
            let to = (at + reach).min(idx.len());
            pool.extend_from_slice(&idx[from..to]);
        }
        if pool.is_empty() {
            return pool;
        }
        by_rt_fn(&rt, &mut pool);
        let mut k0 = 0;
        let mut best = f64::INFINITY;
        for (k, &i) in pool.iter().enumerate() {
            let d = (rt(i) - apex_rt).abs();
            if d < best {
                best = d;
                k0 = k;
            }
        }
        let lo = k0.saturating_sub(apex_scans);
        let hi = (k0 + apex_scans + 1).min(pool.len());
        pool[lo..hi].to_vec()
    }

    /// Every scan of the windows holding a precursor at `prec_mz` (and apex 1/K0 `apex_im`
    /// where known) from `rt_lo` to `rt_hi`, with one more scan of each window on either
    /// side, pooled in retention-time order.
    pub(crate) fn window_scans(
        &self,
        scans: &[Ms2Scan],
        prec_mz: f64,
        apex_im: Option<f64>,
        rt_lo: f64,
        rt_hi: f64,
    ) -> Vec<usize> {
        self.window_scans_with(|i| scans[i].rt_seconds, prec_mz, apex_im, rt_lo, rt_hi)
    }

    /// [`ScanIndex::window_scans`] reading retention times from scalar slice `rts`.
    pub(crate) fn window_scans_by_rt(
        &self,
        rts: &[f64],
        prec_mz: f64,
        apex_im: Option<f64>,
        rt_lo: f64,
        rt_hi: f64,
    ) -> Vec<usize> {
        self.window_scans_with(|i| rts[i], prec_mz, apex_im, rt_lo, rt_hi)
    }

    fn window_scans_with(
        &self,
        rt: impl Fn(usize) -> f64,
        prec_mz: f64,
        apex_im: Option<f64>,
        rt_lo: f64,
        rt_hi: f64,
    ) -> Vec<usize> {
        let mut pool: Vec<usize> = Vec::new();
        for slot in self.holding(prec_mz, apex_im) {
            let idx = &slot.scans;
            let from = idx.partition_point(|&i| rt(i) < rt_lo).saturating_sub(1);
            let to = (idx.partition_point(|&i| rt(i) <= rt_hi) + 1).min(idx.len());
            if from < to {
                pool.extend_from_slice(&idx[from..to]);
            }
        }
        by_rt_fn(&rt, &mut pool);
        pool
    }

    /// The slots whose m/z range holds `prec_mz` and, where both are known, whose 1/K0 range
    /// (widened by [`SLOT_IM_SLACK`]) holds `apex_im`.
    fn holding(&self, prec_mz: f64, apex_im: Option<f64>) -> impl Iterator<Item = &Slot> {
        self.slots.iter().filter(move |slot| {
            !(prec_mz < slot.lower_mz || prec_mz > slot.upper_mz)
                && match (apex_im, slot.im_lower, slot.im_upper) {
                    (Some(im), Some(a), Some(b)) => {
                        !(im < a - SLOT_IM_SLACK || im > b + SLOT_IM_SLACK)
                    }
                    _ => true,
                }
        })
    }
}

/// Sort scan indices by retention time, then scan position, so slots sharing a frame order
/// deterministically, and drop repeats.
fn by_rt_fn(rt: impl Fn(usize) -> f64, pool: &mut Vec<usize>) {
    pool.sort_by(|&a, &b| rt(a).total_cmp(&rt(b)).then(a.cmp(&b)));
    pool.dedup();
}

/// The lowest and highest peak m/z over `scans` (each scan's peaks ascend in m/z): the range
/// the run recorded fragments in. `None` without a peak.
pub(crate) fn mz_range(scans: &[Ms2Scan]) -> Option<(f64, f64)> {
    scans
        .iter()
        .filter_map(|s| Some((s.peaks.first()?.mz as f64, s.peaks.last()?.mz as f64)))
        .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
}

/// The m/z bounds `tol_ppm` around `mz` after the mass offset. Not `ppm_bounds`, whose
/// arithmetic rounds differently at the edge.
pub(crate) fn mz_bounds(mz: f64, mass: &MassOffset, tol_ppm: f64) -> (f64, f64) {
    let target = mz * mass.factor_at(mz);
    (
        target * (1.0 - tol_ppm * 1e-6),
        target * (1.0 + tol_ppm * 1e-6),
    )
}

/// The indices of the peaks of `s` inside the m/z bounds `(lo, hi)`.
fn peaks_within(s: &Ms2Scan, (lo, hi): (f64, f64)) -> impl Iterator<Item = usize> + '_ {
    let from = s.peaks.partition_point(|p| (p.mz as f64) < lo);
    (from..s.peaks.len()).take_while(move |&j| (s.peaks[j].mz as f64) <= hi)
}

#[inline]
fn peak_range(mz: &[f32], (lo, hi): (f64, f64)) -> std::ops::Range<usize> {
    let from = mz.partition_point(|&p| (p as f64) < lo);
    let len = mz[from..].iter().take_while(|&&p| (p as f64) <= hi).count();
    from..from + len
}

/// Whether peak `j` of `s` lies inside the 1/K0 band `im` (centre, half-width): always without
/// a band or without per-peak 1/K0.
fn in_band(s: &Ms2Scan, j: usize, im: Option<(f64, f64)>) -> bool {
    in_band_slice(s.im.as_deref(), j, im)
}

#[inline]
fn in_band_slice(im: Option<&[f32]>, j: usize, band: Option<(f64, f64)>) -> bool {
    match (band, im) {
        (Some((c, half)), Some(pim)) => ((pim[j] as f64) - c).abs() <= half,
        _ => true,
    }
}

/// The largest intensity of a peak of scan `i` within `tol_ppm` of `mz` after the mass
/// offset (and inside the 1/K0 band when given), 0 when there is none.
pub(crate) fn intensity(
    scans: &[Ms2Scan],
    i: usize,
    mz: f64,
    mass: &MassOffset,
    tol_ppm: f64,
    im: Option<(f64, f64)>,
) -> f64 {
    let s = &scans[i];
    peaks_within(s, mz_bounds(mz, mass, tol_ppm))
        .filter(|&j| in_band(s, j, im))
        .fold(0.0f64, |best, j| best.max(f64::from(s.peaks[j].intensity)))
}

/// Slice-based counterpart of [`intensity`] using precomputed `(lo, hi)` bounds.
pub(crate) fn intensity_scan(
    mz: &[f32],
    intensity: &[f32],
    im: Option<&[f32]>,
    bounds: (f64, f64),
    band: Option<(f64, f64)>,
) -> f64 {
    peak_range(mz, bounds)
        .filter(|&j| in_band_slice(im, j, band))
        .fold(0.0f64, |best, j| best.max(f64::from(intensity[j])))
}

/// Whether the profile `trace` (one value per scan, in retention-time order, at `rts`) falls
/// between the scans nearest `rt_a` and `rt_b` below `ratio` times the lower of the two
/// apexes, after a three-scan moving average. The apex heights are the largest smoothed value
/// within one scan of each; without a scan between the two, or without signal at either apex,
/// there is no valley.
pub(crate) fn has_valley(trace: &[f64], rts: &[f64], rt_a: f64, rt_b: f64, ratio: f64) -> bool {
    let n = trace.len();
    if n < 3 || ratio <= 0.0 {
        return false;
    }
    let smooth: Vec<f64> = (0..n)
        .map(|k| {
            let (lo, hi) = (k.saturating_sub(1), (k + 1).min(n - 1));
            trace[lo..=hi].iter().sum::<f64>() / (hi - lo + 1) as f64
        })
        .collect();
    let nearest = |rt: f64| {
        let mut best = (0, f64::INFINITY);
        for (k, &t) in rts.iter().enumerate() {
            let d = (t - rt).abs();
            if d < best.1 {
                best = (k, d);
            }
        }
        best.0
    };
    let (mut ka, mut kb) = (nearest(rt_a), nearest(rt_b));
    if ka > kb {
        std::mem::swap(&mut ka, &mut kb);
    }
    if kb < ka + 2 {
        return false;
    }
    let height = |k: usize| {
        smooth[k.saturating_sub(1)..=(k + 1).min(n - 1)]
            .iter()
            .cloned()
            .fold(0.0f64, f64::max)
    };
    let low = height(ka).min(height(kb));
    if low <= 0.0 {
        return false;
    }
    let valley = smooth[ka + 1..kb]
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    valley < ratio * low
}

/// Whether any peak of `scans[sel]` lies within precomputed `bounds`, and inside `im`.
pub(crate) fn present_bounds(
    scans: &[Ms2Scan],
    sel: &[usize],
    bounds: (f64, f64),
    im: Option<(f64, f64)>,
) -> bool {
    sel.iter().any(|&i| {
        let s = &scans[i];
        peaks_within(s, bounds).any(|j| s.peaks[j].intensity > 0.0 && in_band(s, j, im))
    })
}

/// Slice-based counterpart of [`present`] using precomputed `(lo, hi)` bounds.
pub(crate) fn present_scan(
    mz: &[f32],
    intensity: &[f32],
    im: Option<&[f32]>,
    bounds: (f64, f64),
    band: Option<(f64, f64)>,
) -> bool {
    peak_range(mz, bounds).any(|j| intensity[j] > 0.0 && in_band_slice(im, j, band))
}

/// Whether any peak of `scans[sel]` lies within `tol_ppm` of `mz` after the mass offset,
/// and inside `im +/- im_half` when a 1/K0 is given and the scan carries per-peak 1/K0.
#[cfg(test)]
pub(crate) fn present(
    scans: &[Ms2Scan],
    sel: &[usize],
    mz: f64,
    mass: &MassOffset,
    tol_ppm: f64,
    im: Option<(f64, f64)>,
) -> bool {
    present_bounds(scans, sel, mz_bounds(mz, mass, tol_ppm), im)
}

fn weighted_median_im(mut pts: Vec<(f64, f64)>) -> Option<f64> {
    if pts.is_empty() {
        return None;
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = pts.iter().map(|p| p.1).sum();
    let mut acc = 0.0;
    for (v, w) in &pts {
        acc += w;
        if acc >= total / 2.0 {
            return Some(*v);
        }
    }
    pts.last().map(|p| p.0)
}

/// The intensity-weighted median 1/K0 of the peaks matching `mzs` in `scans[sel]`, for a
/// row whose apex 1/K0 is not known. `None` without per-peak 1/K0 or without a match. A scan
/// without per-peak 1/K0 is passed over; it does not void the other scans' matches.
pub(crate) fn apex_im_of(
    scans: &[Ms2Scan],
    sel: &[usize],
    mzs: &[f64],
    mass: &MassOffset,
    tol_ppm: f64,
) -> Option<f64> {
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for &mz in mzs {
        let bounds = mz_bounds(mz, mass, tol_ppm);
        for &i in sel {
            let s = &scans[i];
            let Some(pim) = s.im.as_deref() else {
                continue;
            };
            pts.extend(
                peaks_within(s, bounds)
                    .filter(|&j| s.peaks[j].intensity > 0.0 && pim[j] > 0.0)
                    .map(|j| (pim[j] as f64, s.peaks[j].intensity as f64)),
            );
        }
    }
    weighted_median_im(pts)
}

/// Slice-based counterpart of [`apex_im_of`], preserving exact outer-`mzs` / inner-`sel` order.
pub(crate) fn apex_im_of_scans<'a>(
    sel_scans: impl Iterator<Item = (&'a [f32], &'a [f32], Option<&'a [f32]>)> + Clone,
    mzs: &[f64],
    mass: &MassOffset,
    tol_ppm: f64,
) -> Option<f64> {
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for &mz_t in mzs {
        let bounds = mz_bounds(mz_t, mass, tol_ppm);
        for (mz, intensity, im) in sel_scans.clone() {
            let Some(pim) = im else {
                continue;
            };
            for j in peak_range(mz, bounds) {
                if intensity[j] > 0.0 && pim[j] > 0.0 {
                    pts.push((pim[j] as f64, intensity[j] as f64));
                }
            }
        }
    }
    weighted_median_im(pts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_valley_needs_a_dip_between_two_apexes() {
        let rts: Vec<f64> = (0..11).map(f64::from).collect();
        // two peaks at 2 and 8 with a dip to 0 between them
        let two = [0., 5., 10., 5., 0., 0., 0., 5., 10., 5., 0.];
        assert!(has_valley(&two, &rts, 2.0, 8.0, 0.5));
        // one broad peak
        let one = [0., 5., 8., 9., 10., 10., 10., 9., 8., 5., 0.];
        assert!(!has_valley(&one, &rts, 2.0, 8.0, 0.5));
        // a shallow dip passes a strict ratio and fails a loose one
        let shallow = [0., 5., 10., 9., 7., 6., 7., 9., 10., 5., 0.];
        assert!(!has_valley(&shallow, &rts, 2.0, 8.0, 0.5));
        assert!(has_valley(&shallow, &rts, 2.0, 8.0, 0.9));
        // adjacent apexes have nothing between them; no signal is no valley
        assert!(!has_valley(&two, &rts, 2.0, 3.0, 0.5));
        assert!(!has_valley(&[0.0; 11], &rts, 2.0, 8.0, 0.5));
        assert!(!has_valley(&two, &rts, 2.0, 8.0, 0.0));
    }

    /// diaPASEF: two slots over the same m/z range and different 1/K0 ranges, each scan
    /// carrying the ion at its own 1/K0. A known apex 1/K0 reads its own slot's scans, the
    /// band keeps the other slot's peak out, and without a known 1/K0 the evidence's own
    /// median is the in-band one.
    #[test]
    fn the_apex_1k0_selects_the_slot_and_the_band() {
        use mumdia_core::types::{IsolationWindow, Peak};
        let ion = 650.0;
        let scan = |k: u32, rt: f64, im_range: (f32, f32), at: f32| Ms2Scan {
            scan_index: k,
            rt_seconds: rt,
            window: IsolationWindow {
                target_mz: 700.0,
                lower_mz: 675.0,
                upper_mz: 725.0,
                im_lower: Some(im_range.0),
                im_upper: Some(im_range.1),
            },
            peaks: vec![Peak {
                mz: ion as f32,
                intensity: 100.0,
            }],
            im: Some(vec![at]),
        };
        // slot A (0.80-0.90) holds the precursor's 1/K0 0.85; slot B (1.00-1.10) another ion
        let scans: Vec<Ms2Scan> = (0..10u32)
            .map(|k| {
                let rt = f64::from(k / 2);
                if k % 2 == 0 {
                    scan(k, rt, (0.80, 0.90), 0.85)
                } else {
                    scan(k, rt, (1.00, 1.10), 1.05)
                }
            })
            .collect();
        let index = ScanIndex::new(&scans);
        let mass = MassOffset {
            scalar_ppm: 0.0,
            grid_mz: Vec::new(),
            grid_ppm: Vec::new(),
        };
        let sel = index.apex_scans(&scans, 700.0, 2.0, Some(0.85), 1);
        assert_eq!(sel, vec![2, 4, 6]);
        // without a 1/K0 both slots are read
        let all = index.apex_scans(&scans, 700.0, 2.0, None, 1);
        assert_eq!(all, vec![3, 4, 5]);
        let band = Some((0.85, 0.05));
        assert!(present(&scans, &sel, ion, &mass, 20.0, band));
        assert!(!present(&scans, &[1, 3], ion, &mass, 20.0, band));
        assert!(present(&scans, &[1, 3], ion, &mass, 20.0, None));
        assert_eq!(intensity(&scans, 3, ion, &mass, 20.0, band), 0.0);
        assert_eq!(intensity(&scans, 4, ion, &mass, 20.0, band), 100.0);
        assert_eq!(
            apex_im_of(&scans, &sel, &[ion], &mass, 20.0),
            Some(f64::from(0.85f32))
        );
        let w = index.window_scans(&scans, 700.0, Some(1.05), 1.0, 2.0);
        assert!(w.iter().all(|&i| i % 2 == 1), "{w:?}");
        // one scan of the selection without per-peak 1/K0 does not void the others' median
        let mut mixed = scans.clone();
        mixed[4].im = None;
        assert_eq!(
            apex_im_of(&mixed, &sel, &[ion], &mass, 20.0),
            Some(f64::from(0.85f32))
        );
        mixed.iter_mut().for_each(|s| s.im = None);
        assert_eq!(apex_im_of(&mixed, &sel, &[ion], &mass, 20.0), None);
        // the recorded m/z range is the lowest and highest peak of any scan
        assert_eq!(mz_range(&scans), Some((650.0, 650.0)));
        assert_eq!(mz_range(&[]), None);
    }
}
