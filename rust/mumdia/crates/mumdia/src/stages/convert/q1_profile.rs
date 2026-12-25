//! The Q1 profile of fragment peaks over a sweep of isolation targets: how many neighbouring
//! targets one fragment is seen at, measured from the spectra (docs/37_ztscan.md, "Automatic
//! for ZT Scan files").
//!
//! A stepped isolation window puts the fragments of a precursor into the spectrum of each
//! window that contains it: one spectrum of a cycle when the windows abut. A scanning
//! quadrupole slides a window several times wider than the steps its sweep is written in, so
//! the same fragment is in the spectra of that many consecutive targets, whatever the file
//! states as offsets. The two are told apart here without the converter, the vendor or a
//! limit on the step: for each intense fragment peak that is not found everywhere in the
//! sweep, the sum of its intensities over its run of neighbouring targets over its apex
//! intensity is the width of the transmission window in steps (the area of the profile over
//! its plateau).
//!
//! Measured at the head of the file on 22 scanning-quadrupole runs of three methods (steps of
//! 0.92 to 1.96 m/z, windows of five steps): 5.2 to 6.6 targets. On 578 runs with stepped
//! windows of 2 to 8 m/z (16 sets, three instruments): 1.00 to 1.31. The measure runs about
//! one target above the method's five (edges of the transmission window and the precursor's
//! isotopes), so it decides what a file is and checks the five-step half-width; it does not
//! replace it (docs/37_ztscan.md, "The measured Q1 profile").

use std::collections::HashSet;

/// Peaks taken from each spectrum, by intensity.
const TOP_PEAKS: usize = 40;
/// A peak is measured when its intensity is at least this many times the intensity floor of
/// the sample (the 5th percentile of its peak intensities: one ion on a counting detector, the
/// noise threshold elsewhere). A peak of a few ions is in one spectrum by chance, whatever the
/// window, so on a low load the weak peaks would measure a sliding window as a stepped one;
/// a peak this strong is expected at every position that transmits its precursor.
const APEX_MIN_FLOORS: f32 = 16.0;
/// Half-width of the m/z match between two spectra, relative.
const TOL: f64 = 20e-6;
/// Targets this far from a spectrum, on both sides, decide whether a peak is everywhere in
/// the sweep (an ion that reaches the detector at every quadrupole position: found again in
/// at least half of them) and so says nothing about the window.
const FAR_LO: usize = 22;
const FAR_HI: usize = 30;
/// Complete cycles measured: the head of the file.
const CYCLES: usize = 5;
/// Peaks held while sampling (8 bytes each); sampling stops there.
const MAX_PEAKS: usize = 12_000_000;
/// A cycle of fewer targets is no sweep, and is not sampled.
pub(super) const MIN_TARGETS: usize = 50;
/// A measurement of fewer fragment peaks decides nothing.
pub(super) const MIN_FRAGMENTS: usize = 300;

/// The key two spectra of one target share (targets are distinct at 1e-4 m/z, as in
/// `target_layout`).
pub(super) fn target_key(target: f64) -> i64 {
    (target * 1e4).round() as i64
}

/// Cycles of a repeating list of targets: a cycle ends when a target of it comes again.
#[derive(Default)]
pub(super) struct Cycles {
    seen: HashSet<i64>,
    /// Complete cycles.
    pub(super) closed: usize,
    /// Targets of the first complete cycle (0 before it closes).
    pub(super) first_len: usize,
}

impl Cycles {
    /// Count one target; `true` when it opens a new cycle.
    pub(super) fn push(&mut self, target: f64) -> bool {
        let k = target_key(target);
        let wraps = self.seen.contains(&k);
        if wraps {
            if self.closed == 0 {
                self.first_len = self.seen.len();
            }
            self.closed += 1;
            self.seen.clear();
        }
        self.seen.insert(k);
        wraps
    }

    /// Targets of the cycle being read.
    pub(super) fn open_len(&self) -> usize {
        self.seen.len()
    }
}

/// The measured Q1 profile of a file's first cycles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q1Profile {
    /// The intensity-weighted median, over the fragment peaks, of the sum of a peak's
    /// intensities over its run of neighbouring targets over its apex intensity: the width of
    /// the transmission window in steps of the sweep. 1 for abutting stepped windows.
    pub equivalent_width: f64,
    /// Fragment peaks measured (each at the target of its apex).
    pub fragments: usize,
    /// Cycles they came from.
    pub cycles: usize,
}

struct Sampled {
    target: f64,
    /// Ascending.
    mz: Vec<f32>,
    inten: Vec<f32>,
}

enum State {
    Sampling,
    Done(Option<Q1Profile>),
}

/// Collects the MS2 spectra of a file's first [`CYCLES`] cycles and measures their
/// [`Q1Profile`]. Holds no peaks once it is done, and none at all for a file whose first
/// cycle has fewer than [`MIN_TARGETS`] targets.
pub(super) struct Sampler {
    cycles: Vec<Vec<Sampled>>,
    open: Vec<Sampled>,
    order: Cycles,
    peaks: usize,
    state: State,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            cycles: Vec::new(),
            open: Vec::new(),
            order: Cycles::default(),
            peaks: 0,
            state: State::Sampling,
        }
    }
}

impl Sampler {
    /// Whether another spectrum would still be used.
    pub(super) fn sampling(&self) -> bool {
        matches!(self.state, State::Sampling)
    }

    /// Add one MS2 spectrum, in file order: its isolation target and its peaks.
    pub(super) fn push(&mut self, target: f64, mz: &[f64], inten: &[f32]) {
        if !self.sampling() {
            return;
        }
        if self.order.push(target) {
            if self.open.len() < MIN_TARGETS {
                return self.finish(false);
            }
            self.cycles.push(std::mem::take(&mut self.open));
            if self.cycles.len() >= CYCLES {
                return self.finish(true);
            }
        }
        self.peaks += mz.len().min(inten.len());
        if self.peaks > MAX_PEAKS {
            return self.finish(true);
        }
        let n = mz.len().min(inten.len());
        let mut out_mz = Vec::with_capacity(n);
        let mut out_in = Vec::with_capacity(n);
        let mut sorted = true;
        let mut prev = f32::NEG_INFINITY;
        for (&m, &it) in mz[..n].iter().zip(&inten[..n]) {
            let mf = m as f32;
            if m.is_finite() && mf.is_finite() && it > 0.0 {
                if mf.total_cmp(&prev).is_lt() {
                    sorted = false;
                }
                prev = mf;
                out_mz.push(mf);
                out_in.push(it);
            }
        }
        if !sorted {
            let mut p: Vec<(f32, f32)> = out_mz.into_iter().zip(out_in).collect();
            p.sort_by(|a, b| a.0.total_cmp(&b.0));
            out_mz = p.iter().map(|x| x.0).collect();
            out_in = p.iter().map(|x| x.1).collect();
        }
        if out_mz.len() * 2 < out_mz.capacity() && out_mz.capacity() > 64 {
            out_mz.shrink_to_fit();
            out_in.shrink_to_fit();
        }
        self.open.push(Sampled {
            target,
            mz: out_mz,
            inten: out_in,
        });
    }

    fn finish(&mut self, measure: bool) {
        let p = measure.then(|| measure_cycles(&self.cycles)).flatten();
        self.cycles = Vec::new();
        self.open = Vec::new();
        self.peaks = 0;
        self.state = State::Done(p);
    }

    /// Measure what was buffered (including an open cycle if complete) and drop all peak buffers.
    /// Idempotent once finished.
    pub(super) fn finalize(&mut self) {
        if !self.sampling() {
            return;
        }
        let p = self.profile();
        self.cycles = Vec::new();
        self.open = Vec::new();
        self.peaks = 0;
        self.state = State::Done(p);
    }

    /// Release any buffered peak arrays without measuring (for non-sweep inputs).
    pub(super) fn discard(&mut self) {
        self.cycles = Vec::new();
        self.open = Vec::new();
        self.peaks = 0;
        self.state = State::Done(None);
    }

    /// The profile of what was sampled. For a file that ended while sampling, the cycle being
    /// read counts when it has as many targets as the first.
    pub(super) fn profile(&self) -> Option<Q1Profile> {
        match &self.state {
            State::Done(p) => *p,
            State::Sampling => {
                let whole = match self.cycles.first() {
                    Some(c) => self.open.len() == c.len(),
                    None => self.open.len() >= MIN_TARGETS,
                };
                let mut all: Vec<&[Sampled]> = self.cycles.iter().map(Vec::as_slice).collect();
                if whole {
                    all.push(&self.open);
                }
                measure(&all)
            }
        }
    }
}

fn measure_cycles(cycles: &[Vec<Sampled>]) -> Option<Q1Profile> {
    measure(&cycles.iter().map(Vec::as_slice).collect::<Vec<_>>())
}

/// The most intense peak of `s` within [`TOL`] of `m` (0 without one).
fn find(s: &Sampled, m: f32) -> f32 {
    let m64 = m as f64;
    let d = m64 * TOL;
    let lo = m64 - d;
    let hi = m64 + d;
    let mut i = s.mz.partition_point(|&x| (x as f64) < lo);
    let mut best = 0.0f32;
    while i < s.mz.len() && (s.mz[i] as f64) <= hi {
        best = best.max(s.inten[i]);
        i += 1;
    }
    best
}

/// The 5th percentile of the peak intensities of the sample (every 16th peak).
fn intensity_floor(cycles: &[&[Sampled]]) -> f32 {
    let mut v: Vec<f32> = cycles
        .iter()
        .flat_map(|c| c.iter())
        .flat_map(|s| s.inten.iter().copied())
        .step_by(16)
        .collect();
    if v.is_empty() {
        return 0.0;
    }
    let k = v.len() / 20;
    *v.select_nth_unstable_by(k, f32::total_cmp).1
}

fn measure(cycles: &[&[Sampled]]) -> Option<Q1Profile> {
    let min_apex = APEX_MIN_FLOORS * intensity_floor(cycles);
    // (equivalent width, apex intensity) of each fragment peak.
    let mut frags: Vec<(f64, f64)> = Vec::new();
    let mut used = 0usize;
    for cyc in cycles {
        let n = cyc.len();
        if n < 2 * FAR_HI + 1 {
            continue;
        }
        used += 1;
        // Neighbours are the adjacent targets of the cycle, whatever order it was acquired in.
        let mut by_target: Vec<&Sampled> = cyc.iter().collect();
        by_target.sort_by(|a, b| a.target.total_cmp(&b.target));
        for i in FAR_HI..n - FAR_HI {
            let s = by_target[i];
            let mut top: Vec<usize> = (0..s.mz.len()).collect();
            top.sort_by(|&a, &b| s.inten[b].total_cmp(&s.inten[a]).then(a.cmp(&b)));
            for &j in top.iter().take(TOP_PEAKS) {
                let (m, h) = (s.mz[j], s.inten[j]);
                if h < min_apex {
                    break;
                }
                let far = (FAR_LO..=FAR_HI)
                    .flat_map(|l| [by_target[i - l], by_target[i + l]])
                    .filter(|o| find(o, m) > 0.0)
                    .count();
                // In at least half of the far positions (two sides of FAR_LO..=FAR_HI).
                if far > FAR_HI - FAR_LO {
                    continue;
                }
                // The run of neighbouring targets the peak is seen at, and whether this
                // spectrum is its apex (the earlier target on a tie), so that each fragment
                // is measured once.
                let mut area = h as f64;
                let mut apex = true;
                'sides: for down in [true, false] {
                    for l in 1..FAR_HI {
                        let x = find(by_target[if down { i - l } else { i + l }], m);
                        if x <= 0.0 {
                            break;
                        }
                        if x > h || (x == h && down) {
                            apex = false;
                            break 'sides;
                        }
                        area += x as f64;
                    }
                }
                if apex {
                    frags.push((area / h as f64, h as f64));
                }
            }
        }
    }
    if frags.is_empty() {
        return None;
    }
    // Weighted by apex intensity: a noise peak is in one spectrum by nature, and must not
    // outvote the fragments.
    frags.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let total: f64 = frags.iter().map(|f| f.1).sum();
    let mut acc = 0.0;
    let mut median = frags[frags.len() - 1].0;
    for &(w, h) in &frags {
        acc += h;
        if acc >= 0.5 * total {
            median = w;
            break;
        }
    }
    Some(Q1Profile {
        equivalent_width: median,
        fragments: frags.len(),
        cycles: used,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sweep of `bins` targets `step` apart, `cycles` times: every target holds the
    /// fragments of the precursors a window of `width` targets transmits there, 60 weak peaks
    /// of its own, and one ion that is in every spectrum.
    fn sweep(cycles: usize, bins: usize, width: usize) -> Sampler {
        let mut s = Sampler::default();
        for c in 0..cycles {
            for b in 0..bins {
                let mut mz = vec![120.0];
                let mut inten = vec![5_000.0f32];
                // The fragments of the precursor first transmitted at target `p`.
                for p in (b + 1).saturating_sub(width)..=b {
                    for f in 0..45 {
                        mz.push(200.0 + 1.7 * p as f64 + 0.03 * f as f64);
                        inten.push(1_000.0 + f as f32);
                    }
                }
                for k in 0..60 {
                    mz.push(900.0 + 0.37 * ((b * 61 + k * 17 + c * 5) % 2_000) as f64);
                    inten.push(1.0);
                }
                s.push(400.0 + 1.964 * b as f64, &mz, &inten);
            }
        }
        s
    }

    #[test]
    fn a_sliding_window_is_measured_at_its_width_and_a_stepped_one_at_one() {
        let sliding = sweep(3, 200, 5).profile().expect("measured");
        assert!((sliding.equivalent_width - 5.0).abs() < 0.05, "{sliding:?}");
        assert!(sliding.fragments >= MIN_FRAGMENTS && sliding.cycles == 3);
        let stepped = sweep(3, 200, 1).profile().expect("measured");
        assert!((stepped.equivalent_width - 1.0).abs() < 0.05, "{stepped:?}");
    }

    #[test]
    fn sampling_ends_after_the_head_and_never_starts_on_a_short_cycle() {
        let mut long = sweep(CYCLES + 2, 80, 5);
        assert!(!long.sampling() && long.cycles.is_empty() && long.open.is_empty());
        assert_eq!(long.profile().map(|p| p.cycles), Some(CYCLES));
        long.push(400.0, &[100.0], &[1.0]);
        assert!(long.open.is_empty());
        // 24 windows a cycle: dropped when the first target comes again.
        let wide = sweep(3, 24, 1);
        assert!(!wide.sampling() && wide.profile().is_none());
        // A sweep too short to have targets far from a spectrum measures nothing.
        assert!(sweep(3, 55, 5).profile().is_none());
    }

    /// Peaks near the intensity floor are in one spectrum by chance: a sweep that holds
    /// nothing stronger is not measured, instead of being measured as stepped windows.
    #[test]
    fn a_sweep_of_weak_peaks_only_is_not_measured() {
        let mut s = Sampler::default();
        for c in 0..3 {
            for b in 0..200usize {
                let mz: Vec<f64> = (0..80)
                    .map(|k| 300.0 + 0.41 * ((b * 53 + k * 29 + c * 7) % 3_000) as f64)
                    .collect();
                let inten: Vec<f32> = (0..80).map(|k| 1.0 + (k % 3) as f32).collect();
                s.push(400.0 + 1.964 * b as f64, &mz, &inten);
            }
        }
        assert_eq!(s.profile(), None);
    }

    #[test]
    fn cycles_are_counted_by_the_return_of_a_target() {
        let mut c = Cycles::default();
        for t in [1.0, 3.0, 2.0, 1.0, 2.0, 3.0, 1.0] {
            c.push(t);
        }
        assert_eq!((c.closed, c.first_len, c.open_len()), (2, 3, 1));
    }

    #[test]
    fn unsorted_and_nonfinite_peaks_match_sorted_reference_and_reject_f32_overflow() {
        let build = |reverse: bool, add_bad: bool| {
            let mut s = Sampler::default();
            for c in 0..3 {
                for b in 0..200usize {
                    let mut mz = vec![120.0];
                    let mut inten = vec![5_000.0f32];
                    for p in (b + 1).saturating_sub(5)..=b {
                        for f in 0..45 {
                            mz.push(200.0 + 1.7 * p as f64 + 0.03 * f as f64);
                            inten.push(1_000.0 + f as f32);
                        }
                    }
                    for k in 0..60 {
                        mz.push(900.0 + 0.37 * ((b * 61 + k * 17 + c * 5) % 2_000) as f64);
                        inten.push(1.0);
                    }
                    if add_bad {
                        mz.extend_from_slice(&[f64::NAN, 1e300, f64::INFINITY, 250.0, 260.0]);
                        inten.extend_from_slice(&[9_000.0, 9_000.0, 9_000.0, 0.0, -5.0]);
                    }
                    if reverse {
                        mz.reverse();
                        inten.reverse();
                    }
                    s.push(400.0 + 1.964 * b as f64, &mz, &inten);
                }
            }
            s
        };
        let ref_s = build(false, false);
        let noisy_s = build(true, true);
        for spec in &noisy_s.cycles[0] {
            assert!(spec.mz.iter().all(|m| m.is_finite()));
            assert!(spec.inten.iter().all(|&it| it > 0.0));
            assert!(spec.mz.windows(2).all(|w| w[0].total_cmp(&w[1]).is_le()));
        }
        assert_eq!(noisy_s.profile(), ref_s.profile());

        // Single-spectrum check for -0.0 / +0.0 ordering and f32 overflow rejection.
        let mut s = Sampler::default();
        s.push(
            400.0,
            &[0.0, -0.0, 1e300, f64::NAN, 100.0, 50.0],
            &[2.0, 3.0, 10.0, 10.0, 4.0, 5.0],
        );
        let stored = &s.open[0];
        let bits: Vec<u32> = stored.mz.iter().map(|m| m.to_bits()).collect();
        assert_eq!(
            bits,
            vec![
                (-0.0f32).to_bits(),
                0.0f32.to_bits(),
                50.0f32.to_bits(),
                100.0f32.to_bits()
            ]
        );
        assert_eq!(stored.inten, vec![3.0, 2.0, 5.0, 4.0]);
    }

    #[test]
    fn finalize_and_discard_free_buffers_and_are_idempotent() {
        let mut s = sweep(3, 200, 5);
        let expected = s.profile();
        assert!(s.sampling());
        assert!(!s.cycles.is_empty());
        s.finalize();
        assert!(!s.sampling());
        assert_eq!(s.cycles.capacity(), 0);
        assert_eq!(s.open.capacity(), 0);
        assert_eq!(s.peaks, 0);
        assert_eq!(s.profile(), expected);
        // Calling finalize again is a no-op and preserves the measured profile.
        s.finalize();
        assert_eq!(s.profile(), expected);

        let mut d = sweep(2, 200, 5);
        assert!(d.sampling());
        d.discard();
        assert!(!d.sampling());
        assert_eq!(d.cycles.capacity(), 0);
        assert_eq!(d.open.capacity(), 0);
        assert_eq!(d.peaks, 0);
        assert_eq!(d.profile(), None);
        d.finalize();
        assert_eq!(d.profile(), None);
    }
}
