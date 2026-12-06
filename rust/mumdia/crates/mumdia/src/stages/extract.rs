//! Stage D `mumdia extract`: targeted 3D extraction (docs/09_extract.md).
//!
//! Data-driven and peak-major: observed peaks probe the inverted fragment index,
//! and a candidate hypothesis is materialized only where fragment evidence
//! exists (a sparse accumulator keyed by `candidate_id`, entries created on first
//! collision). Work scales with peak-candidate collisions, not library size.
//! RT is applied as a per-candidate window post-filter (the documented
//! fallback). On spectra that carry per-peak 1/K0 (a diaPASEF `.d` read by the native
//! reader) the same post-filter takes the candidate's 1/K0 window under `extract.im_gate`
//! (`RtWindows::admits`), the apex 1/K0 evidence goes into psms_extracted v4 and, while a
//! consumer of it is on, the per-point 1/K0 into chromatograms v3/v4. A 3D run takes none
//! of these paths and writes what it always wrote.
//!
//! The cascade: (a) isolation-window candidate range + RT window membership,
//! (b) cheap matched-fragment presence gate, (c) matched-fragment count + a
//! consecutive-scan co-elution run, (d) apex detection. Exact intensity scores
//! are computed in the features stage from the emitted chromatograms.

use crate::stats::fin as fin0;
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use anyhow::Result;
use mumdia_core::config::{ExtractConfig, GateMode, MemoryBudget, PeakClaim};
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{
    write_table, write_table_hashed, Col, TableFile, TableWriter, WRITE_TABLE_CHUNK_ROWS,
};
use serde_json::json;
use tracing::{debug, info, warn};

use mumdia_core::constants::{ppm_bounds, ISOTOPE_SPACING};

use crate::index::Library;
use crate::masscal::MassOffset;
use crate::matchers::binning::LogBins;
#[cfg(test)]
use crate::matchers::fragindex::NarrowedProbe;
use crate::matchers::fragindex::{BinnedProbe, FragIndex, LocalIndex, WindowNarrow};
use crate::spectra::{load_ms1, load_ms2, Ms1Scan};
use crate::stages::q1frag;
use crate::stages::q1trace;
use crate::stages::rt_im_train::RtWindows;
use mumdia_core::config::MatcherKind;
use mumdia_core::types::{Ms2Scan, WindowKey};
use rayon::prelude::*;

/// The matcher backend plus the values that never change across a probe: which
/// index is in use, the library, and the fragment tolerance. Bundling them keeps the
/// per-peak call down to what actually varies.
struct Prober<'a> {
    fidx: Option<&'a FragIndex>,
    lib: &'a Library,
    frag_tol: f64,
}

impl Prober<'_> {
    /// Probe one (offset-corrected) query m/z, invoking `f(candidate_id,
    /// candidate_local_fragment_ordinal, predicted_intensity)` for every verified
    /// match in the candidate window `[lo, hi)`. Bucketed resolves the fragment
    /// ordinal via `Library::local_frag_index` (nearest stored m/z); fragindex
    /// carries the true generating ordinal in `post_frag` (a semantic change for
    /// candidates with fragments at sub-f32-identical m/z, per the plan). Both apply
    /// the same tolerance; the fragindex index is already built at `frag_tol`.
    ///
    /// `nw` is an optional per-window narrowing cache for the fragindex path; it must
    /// have been built for this same `(lo, hi)`. Passing `None` is always correct and
    /// gives the uncached probe.
    #[inline]
    fn probe(
        &self,
        nw: Option<&mut WindowNarrow>,
        q_mz: f64,
        lo: u32,
        hi: u32,
        f: &mut dyn FnMut(u32, u16, f32),
    ) {
        match (self.fidx, nw) {
            (Some(idx), Some(nw)) => {
                idx.probe_peak_win(nw, q_mz, |cid, _pmz, pint, frag| f(cid, frag, pint))
            }
            (Some(idx), None) => {
                idx.probe_peak(q_mz, lo, hi, |cid, _pmz, pint, frag| f(cid, frag, pint))
            }
            (None, _) => {
                let lib = self.lib;
                lib.page_search(q_mz, self.frag_tol, lo, hi, |cid, frag_mz, pi| {
                    let frag = lib.local_frag_index(cid, frag_mz) as u16;
                    f(cid, frag, pi);
                })
            }
        }
    }
}

pub struct ExtractParams<'a> {
    pub ms2: &'a str,
    pub library_precursors: &'a str,
    pub library_fragments: &'a str,
    pub run_windows: &'a str,
    /// Optional MS1 spectra for precursor isotope-envelope features
    /// (docs/10_features.md). When absent, MS1 columns are null.
    pub ms1: Option<&'a str>,
    /// Optional per-run mass recalibration (search-seed `<seed>.masscal.json`):
    /// systematic fragment ppm offset + learned tolerance.
    pub mass_cal: Option<&'a str>,
    pub out_psms: &'a str,
    pub out_chrom: &'a str,
    /// Optional candidate allowlist (a prior run's `psms.parquet`): restrict
    /// extraction to these `candidate_id`s. Used for "gate first, then compete":
    /// run a cheap gate-on pass, then re-extract with a peak-claim strategy over
    /// only the accepted survivors, so the expensive two-pass profile map is built
    /// over ~10^5 candidates instead of ~10^7.
    pub restrict_candidates: Option<&'a str>,
    pub cfg: &'a ExtractConfig,
    pub config_hash: &'a str,
    /// The precursor table is one isolation-window group's band with local ids `0..n`, and
    /// its fragments sit in the library-wide fragment table at ids `offset..offset + n`.
    /// `run_windows` and the outputs are then in band-local ids; the spectra of every window
    /// are still read, and scans of other windows find no candidate. `None` is the ordinary
    /// whole-library extract.
    pub fragment_offset: Option<u32>,
    /// `library_precursors` is the WHOLE library and this stage searches its rows
    /// `[first, first + n)`, loaded directly by row span (`Library::load_for_stage`):
    /// local ids `0..n`, fragments at library-wide ids `first..first + n`, outputs in local
    /// ids exactly as for a band file. A grouped run loads a band this way wherever nothing
    /// rewrites the band's precursor table, instead of writing the band out first.
    /// `fragment_offset` is then `None` (or `Some(first)`). `None` is the ordinary load.
    pub precursor_span: Option<(usize, usize)>,
    /// How many bands of the same run are being searched beside this one
    /// (`groups.parallel`). The probing fan-out is this band's share of the thread pool,
    /// not the whole pool, because every band in flight computes it independently.
    pub sibling_bands: usize,
    /// This run's MS2 and MS1 scans, already decoded. A grouped search
    /// (`groups.window_groups > 1`) decodes the run once in `run_groups` and lends the
    /// same buffers to every band, because every band re-reads the whole run and only the
    /// library differs. `None` loads them from `ms2` / `ms1`, which is what a standalone
    /// `mumdia extract` and an ungrouped `run` do.
    ///
    /// Borrowed, never owned, and the stage only reads them. What makes that safe is not
    /// that nothing here corrects the observed m/z -- the per-peak mass recalibration
    /// corrects exactly that, `peak.mz / mass_off.factor_at(peak.mz)`, and the bands need
    /// not share one factor (the removed `groups.calibration = per_group` gave each band its
    /// own). It is safe because
    /// the corrected value is computed into a LOCAL (`q_mz`) at every one of those call
    /// sites and never written back, the scans arrive as a shared slice that no stage can
    /// write through, and the loaders have already sorted by retention time so no stage
    /// re-sorts. The destructive peak-claim strategies likewise rewrite this band's own
    /// `Hit` intensities, never `scans`. So no band can leave a trace in the scans the
    /// next band sees.
    ///
    /// If you ever hoist `q_mz` out of the per-peak loop, hoist it into a side buffer.
    /// Writing it back into the scans was harmless when each band decoded its own copy
    /// and silently corrupts every later band now. See the note above the probe loop.
    ///
    /// A grouped search lends both, because every band would otherwise decode the MS1
    /// again. The ungrouped `run` lends only the MS2 its seed already decoded
    /// (`SharedScans::ms1 = None`): it has no MS1 decode to share, and letting extract
    /// decode it keeps that decode concurrent with the library load and after the
    /// library's errors, where a standalone extract has it.
    pub scans: Option<SharedScans<'a>>,
    /// The windows `rt-im-train` just fitted and wrote to `run_windows`, handed over in
    /// memory by an orchestrator (`rt_im_train::run_in_memory`) so the table is not
    /// decoded again. Used only when they were fitted on this `library_precursors` table,
    /// written to this `run_windows` path, and cover exactly this library's candidates
    /// (`RtWindows::mismatch`), and then they are what the file would have produced;
    /// otherwise, and whenever this is `None`, the `run_windows` file is read. A standalone
    /// `mumdia extract` always reads the file.
    pub rt_windows: Option<crate::stages::rt_im_train::RtWindows>,
    /// A consumer of the chromatograms' per-point 1/K0 list is on (the ion-mobility feature
    /// family, `features.im_features`, resolved by the caller; retrace reads it too once it
    /// lands). On spectra that carry 1/K0 the table then has the list (chromatograms v3 or
    /// v4); otherwise, and on every 3D run, it does not, and nothing is computed for it.
    pub chrom_im: bool,
    /// Record each candidate's traces beyond its RT window, for quantification
    /// ([`TracePad`]). `None`, everywhere but the second pass of match-between-runs (3D or
    /// 4D), records exactly the window.
    pub trace_pad: Option<TracePad>,
    /// Set when retrace rebuilds this table from the raw events right after extract
    /// (`chain::extract_to_compete` under `retrace.enabled`): every row retrace rebuilds is
    /// written with zeros on its axis, since retrace reads only the axis and the keys of
    /// those rows (`retrace::Skeleton`). `None` everywhere else, which writes every trace.
    pub retrace_skeleton: Option<crate::stages::retrace::Skeleton>,
    /// The library, loaded once by an orchestrator whose concurrent runs search the same
    /// tables ([`SharedLibrary`]). Used when it was loaded for this extract's tables and
    /// settings; otherwise, and whenever this is `None`, the stage loads its own.
    pub library: Option<&'a SharedLibrary>,
}

/// One whole-library load for several extracts on the same precursor and fragment tables
/// (`run-experiment`: the chains that run at once after one run adapted the library for
/// all). The library is read-only in extract, so the extracts see exactly what each would
/// have loaded.
pub struct SharedLibrary {
    precursors: String,
    fragments: String,
    bucket_size: usize,
    build_bucketed: bool,
    lib: std::sync::Arc<Library>,
}

impl SharedLibrary {
    /// Load `precursors` and `fragments` as an ungrouped extract under `cfg` does.
    pub fn load(precursors: &str, fragments: &str, cfg: &ExtractConfig) -> Result<Self> {
        let build_bucketed = !matches!(cfg.matcher, MatcherKind::Fragindex);
        let lib = Library::load_for_stage(
            precursors,
            fragments,
            None,
            None,
            cfg.bucket_size,
            build_bucketed,
        )?;
        Ok(Self {
            precursors: precursors.to_string(),
            fragments: fragments.to_string(),
            bucket_size: cfg.bucket_size,
            build_bucketed,
            lib: std::sync::Arc::new(lib),
        })
    }

    /// The library, when `p`'s own load would have produced it.
    fn for_extract(
        &self,
        p: &ExtractParams,
        build_bucketed: bool,
    ) -> Option<std::sync::Arc<Library>> {
        (self.precursors == p.library_precursors
            && self.fragments == p.library_fragments
            && p.fragment_offset.is_none()
            && p.precursor_span.is_none()
            && self.bucket_size == p.cfg.bucket_size
            && self.build_bucketed == build_bucketed)
            .then(|| std::sync::Arc::clone(&self.lib))
    }
}

/// How far beyond `[rt_lo, rt_hi]` extract records a candidate's traces: `scans` samples at
/// the run's cycle time (the median spacing of one isolation window's scans) plus `seconds`.
/// Apex choice, the gate, `psms_extracted` and the features all stay inside the window; only
/// the chromatogram traces cover the pad, so quantification can integrate a fixed window and
/// its baseline flanks around an apex near the window's edge. The second pass of
/// match-between-runs sets it from `quant` (`run_experiment::search_second_pass`), because its
/// windows are narrow around a consensus retention time.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TracePad {
    pub scans: usize,
    pub seconds: f64,
}

impl TracePad {
    /// The pad quantification needs under `quant`: the largest integration half-width
    /// (`fixed_window_s` in seconds when set, else `fixed_scan_halfwidth` scans) plus the
    /// baseline flanks when `baseline_subtract = true` (`"auto"` adds none: it was measured
    /// on traces padded by the half-width alone). `None` when that is 0, which is the
    /// walked integration window without a fixed half-width.
    pub fn for_quant(q: &mumdia_core::config::QuantConfig) -> Option<TracePad> {
        let (mut scans, seconds) = if q.fixed_window_s > 0.0 {
            (0, q.fixed_window_s)
        } else {
            (q.fixed_scan_halfwidth, 0.0)
        };
        if q.baseline_subtract.is_on() {
            scans += q.baseline_flank_scans;
        }
        (scans > 0 || seconds > 0.0).then_some(TracePad { scans, seconds })
    }
}

/// The f32 retention time a trace point is stored at. The features stage cuts a padded
/// table back to `[lo, hi]` in f32 (`chromatograms::window_span`), while extract decides
/// what is inside in f64, so a pad point just outside a bound whose RT rounds onto the f32
/// bound would be read back as inside the window, and a few features would differ from the
/// unpadded extraction's. Under a trace pad (`padded`) such a point is stored one f32 step
/// outside the bound instead (about 1e-4 s from its RT at 1,000 s); every other point,
/// and every point without a pad, is `t as f32`. Rounding is monotonic, so a point inside
/// `[lo, hi]` always rounds into `[lo as f32, hi as f32]` and is kept by the cut-back.
#[inline]
fn trace_rt(t: f64, lo: f64, hi: f64, padded: bool) -> f32 {
    let v = t as f32;
    if padded {
        if t < lo && v >= lo as f32 {
            return (lo as f32).next_down();
        }
        if t > hi && v <= hi as f32 {
            return (hi as f32).next_up();
        }
    }
    v
}

/// One run's decoded spectra, lent to a stage instead of being re-decoded by it.
///
/// An EMPTY slice here never means "this run has no such spectra". It means the caller
/// has nothing to lend, and the stage decodes the corresponding path itself. Saying "no
/// MS1" is `ExtractParams::ms1 = None`, as it always was. The two are not interchangeable:
/// an empty `ms1` believed over a named `ms1` path would drop every MS1 feature and every
/// `ms1_mono` / `ms1_iso1` / `ms1_iso2` chromatogram row, and write a plausible table
/// while doing it.
#[derive(Clone, Copy)]
pub struct SharedScans<'a> {
    pub ms2: &'a [Ms2Scan],
    /// `None`: the caller lends the MS2 only, and extract decodes the MS1 from
    /// `ExtractParams::ms1` itself, as it would with nothing lent. Not a warning case,
    /// unlike an empty slice, which says the caller meant to lend and had nothing.
    pub ms1: Option<&'a [Ms1Scan]>,
}

/// One observed hit: the scan it was observed in, candidate-local fragment index,
/// observed intensity and observed m/z (for mass-accuracy features).
///
/// 16 bytes. It used to be 24: the scan's RT as an f64 and the observed m/z widened to an
/// f64. Both were redundant. Every hit comes from one scan of the stage's `scans` slice, so
/// the scan index recovers the RT exactly (`scans[scan].rt_seconds`, the same f64 the hit
/// used to copy), and peaks are stored at f32 width, so the f32 m/z IS the value the f64
/// held, widened again where it is used. The hit payload is the stage's largest structure
/// (1.6 billion hits measured on one HYE run), so a third off it is a third off the
/// accumulator.
///
/// Order-sensitive code keeps reading the RT, not the index: the per-candidate pass sorts
/// and groups hits on the looked-up RT, and the two-pass elution profile keys on the RT's
/// bits, exactly as before. Scans are RT-sorted by the loaders, but a sort on the index
/// would still differ from one on the RT wherever two scans share an RT.
///
/// The peak's 1/K0 (4D data) is not recoverable from the scan index, because the hit does
/// not record which peak of the scan it came from. It fills the two bytes of padding the
/// other fields leave, so the hit stays 16 bytes on 3D and 4D data alike.
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq))]
struct Hit {
    /// Index into the stage's `scans` slice.
    scan: u32,
    frag: u16,
    inten: f32,
    obs_mz: f32,
    /// The peak's 1/K0 x 1e4 ([`hit_im`]), 0 on 3D data. A u16 keeps `Hit` at 16 bytes.
    im: u16,
}

const _: () = assert!(std::mem::size_of::<Hit>() == 16);

/// The retention time of `h`: the RT of the scan it was observed in.
#[inline]
fn hit_rt(scans: &[Ms2Scan], h: &Hit) -> f64 {
    scans[h.scan as usize].rt_seconds
}

/// The run's cycle time: the median spacing, in seconds, of consecutive scans of one
/// isolation window, over every window ([`IsolationWindow::key`]). 0 for fewer than two scans
/// of any window.
///
/// [`IsolationWindow::key`]: mumdia_core::types::IsolationWindow::key
fn cycle_time(scans: &[Ms2Scan]) -> f64 {
    let mut by_window: BTreeMap<WindowKey, Vec<f64>> = BTreeMap::new();
    for s in scans {
        by_window
            .entry(s.window.key())
            .or_default()
            .push(s.rt_seconds);
    }
    let mut gaps: Vec<f64> = Vec::new();
    for (_, mut rts) in by_window {
        rts.sort_by(f64::total_cmp);
        gaps.extend(rts.windows(2).map(|w| w[1] - w[0]).filter(|g| *g > 0.0));
    }
    if gaps.is_empty() {
        return 0.0;
    }
    gaps.sort_by(f64::total_cmp);
    gaps[gaps.len() / 2]
}

/// A peak's 1/K0 as a [`Hit`] carries it: x 1e4, rounded (the cast saturates). 1e-4
/// V s cm^-2 is 40x finer than the calibrated 1/K0 window.
#[inline]
fn hit_im(im: f32) -> u16 {
    (im * 1e4).round() as u16
}

/// The [`Hit::im`] of peak `j` of a scan whose per-peak 1/K0 is `sim`: 0 without one.
#[inline]
fn peak_hit_im(sim: Option<&[f32]>, j: usize) -> u16 {
    sim.map_or(0, |v| hit_im(v[j]))
}

/// The window test of every probe: the candidates' windows and whether the 1/K0 gate
/// (`extract.im_gate`, resolved for this run) applies. Every guard site asks
/// [`RtWindows::admits`] through it, with the peak's 1/K0 when the gate reads one.
#[derive(Clone, Copy)]
struct Guard<'a> {
    win: &'a RtWindows,
    im_gate: bool,
    /// The trace pad in seconds (`ExtractParams::trace_pad`), 0 without one.
    pad: f64,
}

impl<'a> Guard<'a> {
    /// The per-peak 1/K0 the test reads in `scan`: `Some` only when the gate is on and the
    /// scan carries 1/K0, so on a 3D scan, and with the gate off, the test is the RT test.
    #[inline]
    fn scan_im<'s>(&self, scan: &'s Ms2Scan) -> Option<&'s [f32]> {
        if self.im_gate {
            scan.im.as_deref()
        } else {
            None
        }
    }

    /// [`RtWindows::admits`] for candidate `c` at retention time `rt` and peak 1/K0 `pim`.
    #[inline]
    fn admits(&self, c: usize, rt: f64, pim: Option<f32>) -> bool {
        self.win.admits(c, rt, pim)
    }

    /// A peak the window does not admit but the trace pad does: it goes into the candidate's
    /// traces with its full intensity and takes no part in a peak claim, so the in-window
    /// hits of every candidate are what they are without the pad. Always false without one.
    #[inline]
    fn pads(&self, c: usize, rt: f64, pim: Option<f32>) -> bool {
        self.pad > 0.0 && self.win.admits_padded(c, rt, pim, self.pad)
    }

    /// Whether candidate `c` claims peak `j` of `scan` on the two-pass paths: the window
    /// admits the peak and the allowlist holds the candidate.
    #[inline]
    fn claims(&self, restrict: Option<&CandMask>, c: u32, scan: &Ms2Scan, j: usize) -> bool {
        let cu = c as usize;
        self.admits(cu, scan.rt_seconds, self.scan_im(scan).map(|v| v[j]))
            && restrict.is_none_or(|s| s.contains(c))
    }
}

/// Hits for many candidates in one flat buffer with per-candidate offsets (CSR).
///
/// The accumulator used to be a `HashMap<u32, Vec<Hit>>`: one heap block per candidate
/// with evidence, created on first collision and grown by doubling. A candidate with no
/// `run_windows` row gets infinite RT bounds and therefore collects hits across the whole
/// gradient -- 10^4 to 10^5 hits, i.e. 240 KB to 2.4 MB in a single block -- and mimalloc
/// maps blocks that size individually. Measured on a live grouped search: 129,393 mappings
/// at 180 GB resident, 92,030 of them 64-256 KB and 36,368 of them 256 KB-1 MB, with the
/// process dying at ~290 GB on the per-process mapping limit (`vm.max_map_count` =
/// 1,048,576) while 1.7 TB of RAM was free. The CSR layout holds the same hits, for the
/// same candidates, in the same per-candidate order, in three allocations per store.
struct HitStore {
    /// Candidate ids owning a slice of `hits`, strictly ascending.
    cids: Vec<u32>,
    /// `offs[i]..offs[i + 1]` is `cids[i]`'s slice of `hits`; length `cids.len() + 1` with
    /// `offs[0] == 0`. `usize` rather than `u32`: one run has been measured at 1.6 billion
    /// hits, past what a 32-bit offset can address.
    offs: Vec<usize>,
    hits: Vec<Hit>,
}

impl Default for HitStore {
    fn default() -> Self {
        HitStore {
            cids: Vec::new(),
            offs: vec![0],
            hits: Vec::new(),
        }
    }
}

impl HitStore {
    fn len(&self) -> usize {
        self.cids.len()
    }

    fn is_empty(&self) -> bool {
        self.cids.is_empty()
    }

    /// Heap bytes the store holds: the capacities, not the lengths, of its three vectors.
    fn capacity_bytes(&self) -> usize {
        self.cids.capacity() * std::mem::size_of::<u32>()
            + self.offs.capacity() * std::mem::size_of::<usize>()
            + self.hits.capacity() * std::mem::size_of::<Hit>()
    }

    fn clear(&mut self) {
        self.cids.clear();
        self.offs.clear();
        self.offs.push(0);
        self.hits.clear();
    }

    /// Candidate `i`'s hits.
    fn slice(&self, i: usize) -> &[Hit] {
        &self.hits[self.offs[i]..self.offs[i + 1]]
    }

    /// Append `hits` to candidate `cid`, which must be >= the last id pushed. When it is
    /// equal the hits extend that candidate's existing segment, which is how one
    /// candidate's hits from several windows end up contiguous and in window order.
    fn push_segment(&mut self, cid: u32, hits: &[Hit]) {
        if hits.is_empty() {
            return;
        }
        debug_assert!(self.cids.last().map(|&l| l <= cid).unwrap_or(true));
        if self.cids.last() != Some(&cid) {
            self.cids.push(cid);
            self.offs.push(0);
        }
        self.hits.extend_from_slice(hits);
        *self.offs.last_mut().expect("offs is never empty") = self.hits.len();
    }

    /// One disjoint `&mut [Hit]` per candidate, ascending by id: what the per-candidate
    /// pass consumes in place of the `Vec<Hit>` it used to be handed. The sort it runs is
    /// a slice sort either way, so the hits it sees and the order it sees them in are
    /// exactly those of the owned vector.
    fn slices_mut(&mut self) -> Vec<(u32, &mut [Hit])> {
        let n = self.cids.len();
        self.slices_mut_range(0, n)
    }

    /// [`HitStore::slices_mut`] for candidates `a..b` of the store only.
    fn slices_mut_range(&mut self, a: usize, b: usize) -> Vec<(u32, &mut [Hit])> {
        let HitStore { cids, offs, hits } = self;
        let mut out = Vec::with_capacity(b - a);
        let mut base = offs[a];
        let mut rest: &mut [Hit] = &mut hits[base..offs[b]];
        for i in a..b {
            let end = offs[i + 1];
            let (head, tail) = rest.split_at_mut(end - base);
            out.push((cids[i], head));
            rest = tail;
            base = end;
        }
        out
    }
}

/// Group `(cid, hit)` pairs by candidate with a STABLE counting sort applied in place,
/// and return the CSR spine (`cids`, `offs`) for the grouped `hits`.
///
/// Stability is the whole contract: each candidate's hits must come out in exactly the
/// order the probe produced them (ascending scan order, and within a scan the order the
/// posting list emitted), because that is the order the per-candidate `Vec<Hit>` held them
/// in and every float reduction downstream is order-sensitive.
///
/// The permutation is applied by cycle following rather than scattering into a second
/// buffer: a second buffer would double the stage's largest structure. `cid` is consumed
/// as scratch (it becomes the destination slot of each hit). Every `cid` must lie in
/// `[lo, hi)`.
fn group_hits_by_candidate(
    lo: u32,
    hi: u32,
    cid: &mut [u32],
    hits: &mut [Hit],
) -> (Vec<u32>, Vec<usize>) {
    debug_assert_eq!(cid.len(), hits.len());
    let n = hits.len();
    if n == 0 {
        return (Vec::new(), vec![0]);
    }
    assert!(
        n <= u32::MAX as usize,
        "a single probing task produced {n} hits, past the u32 slot index"
    );
    let span = (hi - lo) as usize;
    // `cum[c]` is first candidate `lo + c`'s hit count, then (after the prefix sum) its
    // first slot, and finally -- the scatter having advanced it once per hit -- one past
    // its last, i.e. the cumulative count through `c`. One span-sized u32 array, 4 bytes
    // per candidate of the sub-range, serves all three roles.
    let mut cum: Vec<u32> = vec![0; span];
    for &c in cid.iter() {
        debug_assert!(c >= lo && c < hi);
        cum[(c - lo) as usize] += 1;
    }
    let mut running = 0u32;
    for v in cum.iter_mut() {
        let k = *v;
        *v = running;
        running += k;
    }
    debug_assert_eq!(running as usize, n);
    // Walking in order is what makes the sort stable: `cid[i]` becomes the slot hit `i`
    // belongs in, and equal candidates take consecutive slots in arrival order.
    for c in cid.iter_mut() {
        let b = (*c - lo) as usize;
        *c = cum[b];
        cum[b] += 1;
    }
    // Each cycle of the permutation is rotated once: the displaced hit is carried to its slot
    // and the one it displaces picked up, one read and one write per hit where pairwise swaps
    // took two of each. The same permutation, so the same order.
    for i in 0..n {
        if cid[i] as usize == i {
            continue;
        }
        let mut carry = hits[i];
        let mut j = cid[i] as usize;
        while j != i {
            std::mem::swap(&mut hits[j], &mut carry);
            let next = cid[j] as usize;
            cid[j] = j as u32;
            j = next;
        }
        hits[i] = carry;
        cid[i] = i as u32;
    }
    // `cum[c]` now holds the cumulative count through candidate `c`, so a candidate is
    // occupied exactly where that count grew.
    let mut cids: Vec<u32> = Vec::new();
    let mut offs: Vec<usize> = vec![0];
    let mut prev = 0u32;
    for (c, &end) in cum.iter().enumerate() {
        if end > prev {
            cids.push(lo + c as u32);
            offs.push(end as usize);
        }
        prev = end;
    }
    (cids, offs)
}

/// One probed window's stores read as a single ascending candidate sequence. The
/// sub-range tasks of a window cover disjoint, ascending candidate spans, so their stores
/// concatenate without a merge.
struct HitRun {
    parts: Vec<HitStore>,
    pi: usize,
    ci: usize,
}

impl HitRun {
    fn new(parts: Vec<HitStore>) -> HitRun {
        let mut r = HitRun {
            parts,
            pi: 0,
            ci: 0,
        };
        r.settle();
        r
    }

    fn settle(&mut self) {
        while self.pi < self.parts.len() && self.ci >= self.parts[self.pi].len() {
            self.pi += 1;
            self.ci = 0;
        }
    }

    fn peek(&self) -> Option<u32> {
        self.parts.get(self.pi).map(|p| p.cids[self.ci])
    }

    fn current(&self) -> &[Hit] {
        self.parts[self.pi].slice(self.ci)
    }

    fn advance(&mut self) {
        self.ci += 1;
        self.settle();
    }

    /// Step past `m` candidates of the current part.
    fn advance_by(&mut self, m: usize) {
        self.ci += m;
        self.settle();
    }

    /// The next `m` candidates, all in the current part, as `(cid, hits)` slices into the
    /// run's own store: nothing is copied.
    fn span_mut(&mut self, m: usize) -> Vec<(u32, &mut [Hit])> {
        let ci = self.ci;
        self.parts[self.pi].slices_mut_range(ci, ci + m)
    }

    /// Hits not yet gathered out of this run.
    fn hits_left(&self) -> usize {
        match self.parts.get(self.pi) {
            None => 0,
            Some(p) => {
                (p.hits.len() - p.offs[self.ci])
                    + self.parts[self.pi + 1..]
                        .iter()
                        .map(|q| q.hits.len())
                        .sum::<usize>()
            }
        }
    }

    /// Free the stores already fully gathered.
    fn release_consumed(&mut self) {
        if self.pi > 0 {
            self.parts.drain(..self.pi);
            self.pi = 0;
        }
    }
}

/// Receive one probing result, executing pending pool work while waiting instead of
/// parking.
///
/// The consumer runs on the thread that called `accumulate_groups`, and under
/// `groups.parallel` that thread is itself a rayon worker: a plain blocking `recv` parks
/// one worker per band in flight, so 24 bands parked 24 of 32 threads and the pool ran on
/// what was left. `yield_now` executes one queued task instead, which is usually one of
/// this batch's own probes. When the pool has nothing queued it returns `Idle` (or `None`
/// off a worker thread), and a short blocking wait then avoids a spin.
///
/// Scheduling only: the results are still consumed in arrival order and reordered by
/// sub-range, so nothing about the output depends on this.
fn recv_participating<T>(rx: &std::sync::mpsc::Receiver<T>) -> T {
    use std::sync::mpsc::{RecvTimeoutError, TryRecvError};
    loop {
        match rx.try_recv() {
            Ok(v) => return v,
            Err(TryRecvError::Disconnected) => {
                panic!("every probing task sends exactly one store")
            }
            Err(TryRecvError::Empty) => {}
        }
        if let Some(rayon::Yield::Executed) = rayon::yield_now() {
            continue;
        }
        match rx.recv_timeout(std::time::Duration::from_millis(1)) {
            Ok(v) => return v,
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                panic!("every probing task sends exactly one store")
            }
        }
    }
}

/// Gather up to `max_cands` candidates below `bound` out of `runs`, ascending by candidate
/// id, appending each candidate's hits run by run. Runs are held in window order, so a
/// candidate seen in several windows keeps exactly the hit sequence the serial path
/// produced: ascending scan order within a window, windows concatenated.
///
/// `bound` is the first candidate a later window can still add hits to, and `u32::MAX`
/// when nothing is pending, which no real candidate id reaches (ids are dense `0..ncand`).
fn gather_chunk(runs: &mut [HitRun], bound: u32, max_cands: usize, out: &mut HitStore) {
    out.clear();
    while out.len() < max_cands {
        let mut min_cid: Option<u32> = None;
        for r in runs.iter() {
            if let Some(c) = r.peek() {
                if min_cid.map(|m| c < m).unwrap_or(true) {
                    min_cid = Some(c);
                }
            }
        }
        let cid = match min_cid {
            Some(c) if c < bound => c,
            _ => break,
        };
        for r in runs.iter_mut() {
            if r.peek() == Some(cid) {
                out.push_segment(cid, r.current());
                r.advance();
            }
        }
    }
}

/// When the next [`gather_chunk`] of `(bound, max_cands)` would copy the hits of candidates
/// that ALL sit in one run's current part, each as that candidate's only segment, return
/// `(run, m)`: that run and how many of its candidates the gather would take. Flushing
/// them straight out of the run's store then hands the flush exactly the batch the gather
/// would have built, candidate for candidate and hit for hit, without the copy.
///
/// The batch has to be the SAME batch, not merely the same candidates, because each flush
/// call becomes one chromatogram chunk and the parquet page framing follows the chunk
/// sizes. So a span is taken only when the gather could not have gone past it: it filled
/// `max_cands`, or nothing else below `bound` remains, in any run or in a later part of this
/// one. Otherwise `None`, and the caller gathers.
fn single_run_span(runs: &[HitRun], bound: u32, max_cands: usize) -> Option<(usize, usize)> {
    // The run holding the smallest pending candidate, and the smallest of every other run.
    let mut best: Option<(usize, u32)> = None;
    let mut other_min = u32::MAX;
    for (i, r) in runs.iter().enumerate() {
        let Some(c) = r.peek() else { continue };
        match best {
            None => best = Some((i, c)),
            Some((_, bc)) if c < bc => {
                other_min = other_min.min(bc);
                best = Some((i, c));
            }
            Some(_) => other_min = other_min.min(c),
        }
    }
    let (r, first) = best?;
    // Nothing flushable, or the first candidate has a segment in another run too.
    if first >= bound || other_min == first || max_cands == 0 {
        return None;
    }
    let run = &runs[r];
    let part = &run.parts[run.pi];
    let limit = bound.min(other_min);
    let m = part.cids[run.ci..]
        .partition_point(|&c| c < limit)
        .min(max_cands);
    if m == max_cands {
        return Some((r, m));
    }
    // A short span: the gather would go on to whatever else lies below `bound`.
    if other_min < bound {
        return None;
    }
    if run.ci + m == part.len() {
        let next = run.parts[run.pi + 1..]
            .iter()
            .find(|q| !q.is_empty())
            .map(|q| q.cids[0]);
        if next.is_some_and(|c| c < bound) {
            return None;
        }
    }
    Some((r, m))
}

/// Whether `runs` hold at least `want` distinct candidates below `bound`, counted on cursors
/// without moving the runs.
fn has_candidates_below(runs: &[HitRun], bound: u32, want: usize) -> bool {
    // The candidates of each run, counted by part: exact for one run, and an upper bound
    // otherwise (a candidate two windows reach counts twice), which settles most calls.
    let mut upper = 0usize;
    for r in runs {
        for (j, p) in r.parts.iter().enumerate().skip(r.pi) {
            let from = if j == r.pi { r.ci } else { 0 };
            let m = p.cids[from..].partition_point(|&c| c < bound);
            upper += m;
            if from + m < p.cids.len() {
                break;
            }
        }
    }
    if upper < want || runs.len() == 1 {
        return upper >= want;
    }
    let mut cur: Vec<(usize, usize)> = runs.iter().map(|r| (r.pi, r.ci)).collect();
    let peek = |r: &HitRun, (pi, ci): (usize, usize)| r.parts.get(pi).map(|p| p.cids[ci]);
    let mut n = 0usize;
    while n < want {
        let Some(cid) = runs
            .iter()
            .zip(&cur)
            .filter_map(|(r, &c)| peek(r, c))
            .min()
            .filter(|&c| c < bound)
        else {
            return false;
        };
        n += 1;
        for (r, c) in runs.iter().zip(cur.iter_mut()) {
            if peek(r, *c) == Some(cid) {
                c.1 += 1;
                while c.0 < r.parts.len() && c.1 >= r.parts[c.0].len() {
                    c.0 += 1;
                    c.1 = 0;
                }
            }
        }
    }
    true
}

/// A flush of finished candidates: `(cid, hits)` in ascending id, at most `CAND_CHUNK` of
/// them. Returns false when the consumer went away.
type FlushFn<'f> = dyn for<'h> FnMut(Vec<(u32, &'h mut [Hit])>) -> bool + Send + 'f;

/// Flush every candidate of `runs` below `bound`, `max_cands` at a time, in ascending id.
/// Returns true when `flush` asked to stop.
///
/// A batch whose candidates all come from one run's store, each as its only segment, is
/// flushed straight out of that store ([`single_run_span`]); every other batch is gathered
/// into `chunk` first. That is the common case by far: a sub-range reached by one window
/// and holding no leftovers from the batch before. `zero_copy = false` always gathers,
/// which is the reference the zero-copy batches are tested against.
///
/// `full_only` flushes full batches of `max_cands` only and leaves a shorter tail in `runs`:
/// what a piece of a sub-range flushes under the hit budget, so that the batches, and with
/// them the chromatogram chunks, are the ones the whole sub-range would have flushed.
fn flush_below(
    runs: &mut [HitRun],
    bound: u32,
    max_cands: usize,
    full_only: bool,
    zero_copy: bool,
    chunk: &mut HitStore,
    flush: &mut FlushFn<'_>,
) -> bool {
    loop {
        if full_only && !has_candidates_below(runs, bound, max_cands) {
            return false;
        }
        if zero_copy {
            if let Some((r, m)) = single_run_span(runs, bound, max_cands) {
                let ok = flush(runs[r].span_mut(m));
                runs[r].advance_by(m);
                if !ok {
                    return true;
                }
                continue;
            }
        }
        gather_chunk(runs, bound, max_cands, chunk);
        if chunk.is_empty() {
            return false;
        }
        if !flush(chunk.slices_mut()) {
            return true;
        }
    }
}

/// The streamed accumulator: one run per probed window, oldest first.
#[derive(Default)]
struct HitAcc {
    runs: Vec<HitRun>,
}

impl HitAcc {
    fn n_hits(&self) -> usize {
        self.runs.iter().map(|r| r.hits_left()).sum()
    }

    /// Free what has been gathered and fold whatever is left into a single run, so the
    /// number of live runs stays bounded however much the windows overlap.
    ///
    /// Runs that hold disjoint, ascending candidates, with nothing gathered yet out of any
    /// but the first, are chained part by part instead of copied: a candidate's hits then
    /// sit in one run, so the chain reads exactly as the merge would. That is what the hit
    /// budget's pieces leave (a tail and the next piece's fresh stores), and copying the tail
    /// at every piece made small pieces quadratic.
    fn compact(&mut self) {
        for r in self.runs.iter_mut() {
            r.release_consumed();
        }
        self.runs.retain(|r| r.peek().is_some());
        if self.runs.len() > 1 {
            // Window order is kept for the merge below; the chain reorders only runs that
            // share no candidate, where the order cannot matter.
            let mut order: Vec<usize> = (0..self.runs.len()).collect();
            order.sort_by_key(|&i| self.runs[i].peek());
            let last_cid = |r: &HitRun| {
                r.parts
                    .iter()
                    .rev()
                    .find_map(|p| p.cids.last().copied())
                    .expect("a run with a pending candidate")
            };
            let chainable = order.windows(2).all(|w| {
                let (a, b) = (&self.runs[w[0]], &self.runs[w[1]]);
                b.ci == 0 && last_cid(a) < b.peek().expect("non-empty")
            });
            if chainable {
                let mut runs: Vec<Option<HitRun>> = std::mem::take(&mut self.runs)
                    .into_iter()
                    .map(Some)
                    .collect();
                let mut first = runs[order[0]].take().expect("each run once");
                for &i in &order[1..] {
                    first
                        .parts
                        .extend(runs[i].take().expect("each run once").parts);
                }
                self.runs = vec![first];
            }
        }
        if self.runs.len() > 1 {
            let mut merged = HitStore::default();
            gather_chunk(&mut self.runs, u32::MAX, usize::MAX, &mut merged);
            self.runs = vec![HitRun::new(vec![merged])];
        }
    }
}

/// (cid, frag_name, frag_mz, frag_obs_mz, predicted_intensity, rt, intensity, im): `im` is
/// the per-point 1/K0, as long as `intensity`, when the table carries it, and empty
/// otherwise.
type ChromOutputRow = (u32, String, f64, f64, f32, Vec<f32>, Vec<f32>, Vec<f32>);

/// Candidates per parallel chunk of the per-candidate pass: large enough to keep every
/// core busy within a chunk, small enough that a chunk's chromatogram rows are tens of MB.
const CAND_CHUNK: usize = 8192;
/// Rows per parquet row group of the chromatogram table (~64k rows of two ~60-point traces
/// is ~30 MB uncompressed), which bounds the encoder's in-progress buffer. Defined with the
/// layouts in [`crate::chromatograms`], because the v2 axis rule restarts at these
/// boundaries; the writer takes [`crate::chromatograms::row_group_rows`], which is this
/// unless the test knob moves it.
const CHROM_ROW_GROUP_ROWS: usize = crate::chromatograms::ROW_GROUP_ROWS;

/// One chunk of chromatogram rows, drained into the column set of the configured layout
/// (`extract.chromatogram_schema`, [`crate::chromatograms::Layout`]).
#[derive(Default)]
struct ChromChunk {
    rows: crate::chromatograms::Rows,
}

impl ChromChunk {
    /// `offset` is the library row of this band's local id 0 (`Library::global_offset`),
    /// so the table carries library-wide ids even when the stage searched one band.
    /// `with_im` adds the per-point 1/K0 list (`im` in v1, `im_trimmed` in v2); without it
    /// the columns are exactly those of the layout.
    fn cols(
        mut self,
        offset: u32,
        layout: crate::chromatograms::Layout,
        with_im: bool,
        with_q1_class: bool,
    ) -> Vec<Col> {
        if offset != 0 {
            for c in &mut self.rows.cid {
                *c += offset;
            }
        }
        let opt = crate::chromatograms::Optional {
            im: with_im,
            q1_class: with_q1_class,
            ..crate::chromatograms::Optional::ALL
        };
        self.rows.into_cols(layout, opt)
    }
}

/// One observed peak for the per-scan demix: (observed intensity, observed m/z at the
/// artifact's f32 width, claimants as (candidate_id, fragment_ordinal,
/// predicted_intensity), the peak's 1/K0 as a [`Hit`] carries it).
type DemixRow = (f32, f32, Vec<(u32, u16, f32)>, u16);

/// Per-candidate contested-peak statistics from the co-elution arbitration
/// (two-pass path). `won`/`lost` are the summed observed intensity of shared peaks
/// this candidate won (was the most-eluting claimant) or lost to a better
/// co-eluter; `n_won`/`n_lost` are the corresponding peak-instance counts; and
/// `apportioned` is the candidate's co-elution-weighted proportional share of the
/// contested intensity (what it would keep under `CoelutionProportional`). These
/// feed the soft competition features (`contested_frac`, `contested_count_frac`,
/// `apportioned_frac`) without removing any candidate.
#[derive(Default, Clone, Copy)]
struct Contested {
    won: f64,
    lost: f64,
    n_won: u32,
    n_lost: u32,
    apportioned: f64,
}

/// The `--restrict-candidates` allowlist, as a bitset over the dense candidate id range.
///
/// The allowlist used to be a `HashSet<u32>` probed once per VERIFIED POSTING, inside the
/// probe callback: a hash and a bucket load for every fragment match of every peak of
/// every scan. Candidate ids are dense `0..ncand` (`index.rs`), so one bit per candidate
/// answers the same question with a shift and a load, and it is one allocation of
/// `ncand / 8` bytes instead of a hash table of the allowlist -- smaller as soon as the
/// allowlist holds more than about a sixty-fourth of the library, which is the case the
/// allowlist exists for (a prior gate-on pass over a 35M-83M candidate library).
struct CandMask {
    bits: Vec<u64>,
    n: usize,
}

impl CandMask {
    fn new(n: usize) -> CandMask {
        CandMask {
            bits: vec![0; n.div_ceil(64)],
            n,
        }
    }

    fn insert(&mut self, c: u32) {
        let i = c as usize;
        if i < self.n {
            self.bits[i >> 6] |= 1u64 << (i & 63);
        }
    }

    /// Ids outside `0..n` are absent. The probe only ever asks about ids it produced, so
    /// they are in range by construction; an out-of-range id in the allowlist file could
    /// not have matched the hash set either, because no probe would ask for it.
    #[inline]
    fn contains(&self, c: u32) -> bool {
        let i = c as usize;
        i < self.n && self.bits[i >> 6] & (1u64 << (i & 63)) != 0
    }

    fn len(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }
}

/// Ordinals a [`FragSet`] holds in its inline bitmask; above this it spills to a sorted
/// vector. A candidate carries a few dozen predicted fragments (6 by default, 12 in the
/// shipped DIA-NN library), so the spill is unreachable in practice and costs nothing when
/// it is not used (an empty `Vec` does not allocate).
const FRAG_SET_BITS: usize = 512;

/// A set of a candidate's local fragment ordinals.
///
/// This replaces `hits.iter().map(|h| h.frag).collect::<Vec<u16>>()` followed by a sort and
/// a dedup, which allocated one `u16` per HIT and sorted it: a candidate with no
/// `run_windows` row collects 10^4-10^5 hits, so that was a 20-200 KB allocation and an
/// `n log n` sort to recover at most a few dozen distinct values.
#[derive(Default)]
struct FragSet {
    bits: [u64; FRAG_SET_BITS / 64],
    spill: Vec<u16>,
}

impl FragSet {
    #[inline]
    fn insert(&mut self, f: u16) {
        let i = f as usize;
        if i < FRAG_SET_BITS {
            self.bits[i >> 6] |= 1u64 << (i & 63);
        } else if let Err(p) = self.spill.binary_search(&f) {
            self.spill.insert(p, f);
        }
    }

    #[inline]
    fn contains(&self, f: u16) -> bool {
        let i = f as usize;
        if i < FRAG_SET_BITS {
            self.bits[i >> 6] & (1u64 << (i & 63)) != 0
        } else {
            self.spill.binary_search(&f).is_ok()
        }
    }

    fn len(&self) -> usize {
        self.bits
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum::<usize>()
            + self.spill.len()
    }

    /// The ordinals, ascending: exactly what the sorted, deduplicated vector held.
    fn to_vec(&self) -> Vec<u16> {
        let mut v = Vec::with_capacity(self.len());
        for (w, &word) in self.bits.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                let b = word.trailing_zeros() as usize;
                v.push((w * 64 + b) as u16);
                word &= word - 1;
            }
        }
        v.extend_from_slice(&self.spill);
        v
    }
}

/// One candidate's scan groups: per group its RT and, for each fragment ordinal
/// `0..width`, the observed intensity when the fragment was seen in that group.
///
/// This replaces `Vec<(f64, BTreeMap<u16, f32>)>`, one tree per scan group, which on the
/// window grid meant one tree per grid scan and a node allocation for every group that
/// held a fragment. Here the whole candidate is three flat buffers: the RTs, a dense
/// `groups x width` value array and a presence bitmask of the same shape. `width` is one
/// past the largest ordinal among the candidate's hits, not the number of fragments it
/// observed, so the buffers are `groups x (max observed ordinal + 1)` f32 values plus
/// `groups x ceil(width / 64)` presence words. Ordinals are candidate-local, so that is
/// at most `groups x n_predicted_fragments` values. It can exceed what the candidate
/// emits: one that observed only ordinal 11 holds 12 values per group against one trace,
/// and in sparse (non-grid) mode a trace covers only the groups where its fragment
/// occurs.
///
/// It answers every question the trees answered with the same values in the same order:
/// `count` is the tree's `len`, `frags` its keys ascending, `sum` its values summed in key
/// order through the same `Iterator::sum`, `get` its lookup (`None` for an absent
/// fragment, including one past `width`). Presence is a bit, not a sentinel value, because
/// an observed intensity can be 0.0 (or negative in a hand-made artifact) and must still
/// count as present.
struct ScanGroups {
    rt: Vec<f64>,
    width: usize,
    /// `u64` words of presence per group.
    words: usize,
    val: Vec<f32>,
    bits: Vec<u64>,
}

impl ScanGroups {
    /// No groups yet, room for ordinals `0..width`.
    fn new(width: usize) -> ScanGroups {
        ScanGroups {
            rt: Vec::new(),
            width,
            words: width.div_ceil(64),
            val: Vec::new(),
            bits: Vec::new(),
        }
    }

    /// One empty group per RT of `rts`.
    fn empty_on(rts: &[f64], width: usize) -> ScanGroups {
        let words = width.div_ceil(64);
        ScanGroups {
            rt: rts.to_vec(),
            width,
            words,
            val: vec![0.0; rts.len() * width],
            bits: vec![0; rts.len() * words],
        }
    }

    fn len(&self) -> usize {
        self.rt.len()
    }

    fn is_empty(&self) -> bool {
        self.rt.is_empty()
    }

    #[inline]
    fn rt(&self, i: usize) -> f64 {
        self.rt[i]
    }

    /// Open a new, empty group at `rt`.
    fn push_group(&mut self, rt: f64) {
        self.rt.push(rt);
        self.val.resize(self.val.len() + self.width, 0.0);
        self.bits.resize(self.bits.len() + self.words, 0);
    }

    #[inline]
    fn present(&self, i: usize, f: usize) -> bool {
        f < self.width && self.bits[i * self.words + f / 64] >> (f % 64) & 1 == 1
    }

    /// Fragment `f`'s intensity in group `i`, if it was observed there.
    #[inline]
    fn get(&self, i: usize, f: u16) -> Option<f32> {
        let f = f as usize;
        self.present(i, f).then(|| self.val[i * self.width + f])
    }

    /// [`ScanGroups::get`], 0.0 when absent: the tree's `get(..).unwrap_or(0.0)`.
    #[inline]
    fn or_zero(&self, i: usize, f: u16) -> f32 {
        self.get(i, f).unwrap_or(0.0)
    }

    /// Distinct fragments observed in group `i`.
    fn count(&self, i: usize) -> usize {
        self.bits[i * self.words..(i + 1) * self.words]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum()
    }

    /// The fragments observed in group `i`, ascending.
    fn frags(&self, i: usize) -> impl Iterator<Item = u16> + '_ {
        let row = &self.bits[i * self.words..(i + 1) * self.words];
        row.iter().enumerate().flat_map(|(w, &word)| {
            let mut word = word;
            std::iter::from_fn(move || {
                (word != 0).then(|| {
                    let b = word.trailing_zeros() as usize;
                    word &= word - 1;
                    (w * 64 + b) as u16
                })
            })
        })
    }

    /// The observed intensities of group `i` summed in ascending fragment order: the tree's
    /// `values().sum()`.
    fn sum(&self, i: usize) -> f32 {
        let base = i * self.width;
        self.frags(i)
            .map(|f| self.val[base + f as usize])
            .sum::<f32>()
    }

    /// The first hit of a new group: the tree's `insert(frag, inten)`.
    #[inline]
    fn insert(&mut self, i: usize, f: u16, v: f32) {
        let f = f as usize;
        self.bits[i * self.words + f / 64] |= 1u64 << (f % 64);
        self.val[i * self.width + f] = v;
    }

    /// A later hit of the same group: the tree's `entry(frag).or_insert(0.0)` followed by
    /// `if v > *e { *e = v }`. A fragment first seen here therefore starts from 0.0, not
    /// from `v`, exactly as the tree did.
    #[inline]
    fn merge_max(&mut self, i: usize, f: u16, v: f32) {
        let fu = f as usize;
        if !self.present(i, fu) {
            self.insert(i, f, 0.0);
        }
        let e = &mut self.val[i * self.width + fu];
        if v > *e {
            *e = v;
        }
    }

    /// Replace group `j` with group `i` of `src` (same width).
    fn copy_group(&mut self, j: usize, src: &ScanGroups, i: usize) {
        debug_assert_eq!(self.width, src.width);
        let (w, k) = (self.width, self.words);
        self.val[j * w..(j + 1) * w].copy_from_slice(&src.val[i * w..(i + 1) * w]);
        self.bits[j * k..(j + 1) * k].copy_from_slice(&src.bits[i * k..(i + 1) * k]);
    }

    /// Distinct fragments observed anywhere in groups `lo..=hi`.
    fn count_union(&self, lo: usize, hi: usize) -> usize {
        (0..self.words)
            .map(|w| {
                (lo..=hi)
                    .map(|i| self.bits[i * self.words + w])
                    .fold(0u64, |a, b| a | b)
                    .count_ones() as usize
            })
            .sum()
    }

    /// Build from `(rt, [(frag, intensity)])` rows, each fragment inserted once: the
    /// fixtures of the gate-score tests, which were written against the tree form.
    #[cfg(test)]
    fn from_rows(rows: &[(f64, &[(u16, f32)])]) -> ScanGroups {
        let width = rows
            .iter()
            .flat_map(|(_, fs)| fs.iter().map(|(f, _)| *f as usize + 1))
            .max()
            .unwrap_or(0);
        let mut g = ScanGroups::new(width);
        for (rt, fs) in rows {
            g.push_group(*rt);
            let i = g.len() - 1;
            for &(f, v) in fs.iter() {
                g.insert(i, f, v);
            }
        }
        g
    }
}

/// One candidate's groups on Q1 cycles (`extract.q1_traces`, [`q1trace`]): one group per cycle
/// at the retention time of the cycle's representative step, and the cycle of each group.
struct CycleGroups {
    groups: ScanGroups,
    rt: Vec<f64>,
    /// The cycle of each group (read by the tests; the traces need only the retention times).
    #[cfg_attr(not(test), allow(dead_code))]
    cycle: Vec<u32>,
}

/// `groups` (ascending in retention time, each a scan of the candidate's grid) collapsed to
/// one group per Q1 cycle ([`q1trace`]): a fragment's value in a cycle is the least-squares
/// amplitude of its values in the cycle's groups (0 where it is absent) under its expected Q1
/// profile at each group's step target and the expected centre (`cand`, `model`), and it is
/// present when it is present in any of them. The cycle's group sits at the retention time of
/// its step nearest the expected centre. `None` when a group is not a scan of the sweep.
fn cycle_groups(
    groups: &ScanGroups,
    scans: &[Ms2Scan],
    grid: &q1frag::Q1Grid,
    pm: f64,
    cand: &q1frag::CandQ1,
    model: &mumdia_core::config::Q1FragModel,
) -> Option<CycleGroups> {
    let mut place: Vec<(u32, f64)> = Vec::with_capacity(groups.len());
    for i in 0..groups.len() {
        let si = scan_at_rt(scans, groups.rt(i), pm)?;
        let c = *grid.scan_cycle.get(si)?;
        place.push((c, scans[si].window.target_mz));
    }
    let spans = q1trace::CycleSpans::of(&place, cand.centre)?;
    let width = groups.width;
    // The weights, once per distinct step target and fragment.
    let mut keys: Vec<i64> = place.iter().map(|p| q1frag::step_key(p.1)).collect();
    keys.sort_unstable();
    keys.dedup();
    let key_of: Vec<usize> = place
        .iter()
        .map(|p| {
            keys.binary_search(&q1frag::step_key(p.1))
                .expect("the key of every place")
        })
        .collect();
    let mut wtab = vec![0.0f64; keys.len() * width];
    for (k, &key) in keys.iter().enumerate() {
        let t = key as f64 / 1e4;
        for f in 0..width.min(cand.frags.len()) {
            wtab[k * width + f] = cand.expected(model, f, t, 0.0, 1.0);
        }
    }
    let rt: Vec<f64> = spans.rep.iter().map(|&i| groups.rt(i)).collect();
    let mut out = ScanGroups::empty_on(&rt, width);
    for (k, &(a, b)) in spans.spans.iter().enumerate() {
        for f in 0..width {
            let mut any = false;
            let v = q1trace::ls_amplitude((a..b).map(|i| {
                let w = wtab[key_of[i] * width + f];
                let x = match groups.get(i, f as u16) {
                    Some(x) => {
                        any = true;
                        x as f64
                    }
                    None => 0.0,
                };
                (x, w)
            }));
            if any {
                out.insert(k, f as u16, v as f32);
            }
        }
    }
    let cycle = spans.spans.iter().map(|&(a, _)| place[a].0).collect();
    Some(CycleGroups {
        groups: out,
        rt,
        cycle,
    })
}

/// The path of the cycle-trace table (`extract.q1_traces`) beside a run's chromatogram table:
/// `chromatograms_q1.parquet` in the same directory.
pub fn q1_trace_path(out_chrom: &str) -> String {
    let p = std::path::Path::new(out_chrom);
    match p.parent() {
        Some(d) if !d.as_os_str().is_empty() => {
            d.join(Q1_TRACE_TABLE).to_string_lossy().to_string()
        }
        _ => Q1_TRACE_TABLE.to_string(),
    }
}

/// The file name of the cycle-trace table (`extract.q1_traces`).
pub const Q1_TRACE_TABLE: &str = "chromatograms_q1.parquet";

/// The manifest record of the cycle-trace table extract wrote beside `out_chrom`, from its
/// report (rows and content hash); `None` when there is none.
pub fn q1_trace_record(
    out_chrom: &str,
    config_hash: &str,
) -> Result<Option<mumdia_core::manifest::ArtifactRecord>> {
    let path = q1_trace_path(out_chrom);
    let report = format!("{path}.report.json");
    if !std::path::Path::new(&path).exists() || !std::path::Path::new(&report).exists() {
        return Ok(None);
    }
    let r: serde_json::Value = mumdia_io::json::read_json(&report)?;
    let rows = r["rows"].as_u64().unwrap_or(0);
    let hash = r["content_hash"].as_str().unwrap_or("").to_string();
    let version = r["schema_version"].as_u64().unwrap_or(0) as u32;
    Ok(Some(mumdia_io::record_artifact_with_hash(
        "chromatograms_q1",
        (artifact::CHROMATOGRAMS.0, version),
        &path,
        rows,
        "extract",
        config_hash,
        hash,
    )))
}

/// Index of the value in ascending `rts` nearest to `t` (binary search), the earlier one
/// on a tie.
pub(crate) fn nearest_index(rts: &[f64], t: f64) -> usize {
    if rts.is_empty() {
        return 0;
    }
    let p = rts.partition_point(|&r| r < t);
    if p == 0 {
        0
    } else if p >= rts.len() {
        rts.len() - 1
    } else if (t - rts[p - 1]).abs() <= (rts[p] - t).abs() {
        p - 1
    } else {
        p
    }
}

/// Composite per-claimant weight-cue multiplier for `PeakClaim::CoelutionMultiCue`
/// (modular fragment-competition framework). Each enabled [`ClaimCues`] cue contributes
/// a factor in [0,1]; disabled cues contribute 1.0, so the product is 1.0 when no cue
/// is on and the arbitration reduces exactly to the elution-profile-height weight.
/// Label-blind (reads only observed/predicted fragment m/z), so target/decoy
/// exchangeability is preserved.
#[inline]
#[allow(clippy::too_many_arguments)]
fn claim_cue_multiplier(
    cfg: &ExtractConfig,
    lib: &Library,
    cid: u32,
    frag: u16,
    obs_mz: f64,
    rt: f64,
    rt_cal: &[f64],
    ms1_scans: &[Ms1Scan],
    ms1_rts: &[f64],
) -> f32 {
    let mut w = 1.0f32;
    if cfg.claim_cues.mz_close {
        // Sub-tolerance m/z proximity (S3): the observed peak sits at the true owner's
        // m/z, so a claimant whose predicted fragment m/z is closer wins more weight.
        let (mzs, _, _) = lib.cand_frags(cid);
        let pred_mz = mzs.get(frag as usize).map(|m| *m as f64).unwrap_or(obs_mz);
        let ppm = mumdia_core::constants::ppm_diff(obs_mz, pred_mz) as f32;
        let sigma = (cfg.claim_cues.mz_close_sigma_ppm as f32).max(1e-6);
        w *= (-(ppm / sigma).powi(2)).exp();
    }
    if cfg.claim_cues.rt_prior {
        // DeepLC RT prior (S3): down-weight a claimant whose calibrated predicted RT is
        // far from the current scan (a briefly-co-eluting interferent). No-op when the
        // predicted RT is unset (0).
        let rt_pred = rt_cal.get(cid as usize).copied().unwrap_or(0.0);
        if rt_pred > 0.0 {
            let tau = (cfg.claim_cues.rt_prior_tau_s as f32).max(1e-3);
            let d = (rt - rt_pred) as f32;
            w *= (-(d * d) / (2.0 * tau * tau)).exp();
        }
    }
    if cfg.claim_cues.ms1_support && !ms1_scans.is_empty() {
        // MS1 precursor-envelope support (S4): the claimant's OWN precursor isotope
        // envelope at the nearest MS1 scan. Absent mono precursor -> down-weight; a
        // present mono with an implausible +1/mono ratio -> mild down-weight. A decoy's
        // precursor m/z is well-defined but has no real co-eluting MS1 signal.
        let cand = lib.cand(cid);
        let j = nearest_index(ms1_rts, rt);
        let s = &ms1_scans[j];
        let z = (cand.charge.max(1)) as f64;
        let sp = ISOTOPE_SPACING / z;
        let tol = prec_tol(cfg);
        let mono = sum_near(&s.mz, &s.intensity, cand.precursor_mz, tol);
        if mono <= 0.0 {
            w *= 0.5;
        } else {
            let i1 = sum_near(&s.mz, &s.intensity, cand.precursor_mz + sp, tol);
            let ratio = i1 / mono;
            if !(0.05..=2.0).contains(&ratio) {
                w *= 0.75;
            }
        }
    }
    w
}

/// Everything the spectrum-centric NNLS demix (D2, fragment-competition report) derives
/// from an apex SCAN alone: the co-isolated candidate x fragment-channel design matrix
/// (rows = the scan's observed peaks, columns = candidates that claim a peak,
/// `A[peak,cand]` = the candidate's predicted intensity for its matching fragment), the
/// observed vector, the NNLS solution of `min_{beta>=0} ||A beta - y||^2`, and the
/// quantities computed from those that do not depend on which candidate is asked about.
///
/// This used to be recomputed per CANDIDATE even though the candidate id only selects a
/// column and gates an early return, so every candidate re-probed every peak of its apex
/// scan and re-ran the NNLS. Solving once per scan and reading each candidate's column out
/// is exactly equivalent: nothing above the column read depends on the candidate. The
/// apex-scan lookup keys on the candidate's `apex_rt`, and the scan it resolves to has
/// `scan.rt_seconds == apex_rt` by construction, so the RT admission test is
/// scan-determined too.
///
/// Deterministic: peaks in scan order, candidate columns in sorted `cid` order, ordered
/// reductions.
struct DemixScan {
    /// candidate id -> design-matrix column, ascending by id.
    col_of: std::collections::BTreeMap<u32, usize>,
    /// Row-major `m x n` design matrix.
    a: Vec<f64>,
    /// Observed intensity per row.
    y: Vec<f64>,
    m: usize,
    n: usize,
    /// NNLS solution, one coefficient per column.
    beta: Vec<f64>,
    sum_beta: f64,
    /// Joint residual-explained fraction `1 - ||y - A beta||^2 / ||y||^2`.
    explained: f64,
    /// Per-column abundance seeded from the channels that column claims ALONE (its unique
    /// ions), NaN where it has none. Feeds the D1 shadow subtraction.
    a_p: Vec<f64>,
}

/// The acquisition scan at `apex_rt` whose isolation window covers `prec_mz`, if any.
/// Two candidates sharing an apex RT but sitting in different windows resolve to
/// different scans, so this index -- not the RT -- is what a solved problem is keyed by.
fn demix_apex_scan(
    scans: &[Ms2Scan],
    rt_scan: &HashMap<u64, Vec<u32>>,
    apex_rt: f64,
    prec_mz: f64,
) -> Option<usize> {
    rt_scan.get(&apex_rt.to_bits()).and_then(|v| {
        v.iter()
            .copied()
            .find(|&s| {
                let w = &scans[s as usize].window;
                w.lower_mz <= prec_mz && prec_mz <= w.upper_mz
            })
            .map(|s| s as usize)
    })
}

/// Assemble and solve the demix problem for one apex scan. `None` when the scan yields no
/// usable channels or columns.
#[allow(clippy::too_many_arguments)]
fn demix_solve_scan(
    idx: Option<&FragIndex>,
    lib: &Library,
    scan: &Ms2Scan,
    mass_off: &MassOffset,
    frag_tol: f64,
    apex_rt: f64,
    guard: Guard<'_>,
    cfg: &ExtractConfig,
) -> Option<DemixScan> {
    let pr = Prober {
        fidx: idx,
        lib,
        frag_tol,
    };
    let (lo, hi) = lib.candidate_range(scan.window.lower_mz, scan.window.upper_mz);
    // Column set (candidates), deterministic by sorted cid. Rows carry (obs, claimants).
    let mut col_of: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
    let mut rows: Vec<(f64, Vec<(u32, f32)>)> = Vec::new();
    let mut claimants: Vec<(u32, u16, f32)> = Vec::new();
    let gim = guard.scan_im(scan);
    for (j, peak) in scan.peaks.iter().enumerate() {
        let pim = gim.map(|v| v[j]);
        // Peaks are stored at the artifact's f32 width; widen once per peak. Exact, so
        // `mz` is the value the peak used to carry in an f64 field.
        let mz = peak.mz as f64;
        let q_mz = mz / mass_off.factor_at(mz);
        claimants.clear();
        {
            let mut push = |c: u32, frag: u16, pi: f32| {
                let cc = c as usize;
                if !guard.admits(cc, apex_rt, pim) {
                    return;
                }
                claimants.push((c, frag, pi));
            };
            pr.probe(None, q_mz, lo, hi, &mut push);
        }
        if claimants.is_empty() {
            continue;
        }
        let mut entry: Vec<(u32, f32)> = Vec::with_capacity(claimants.len());
        for &(c, _f, pi) in &claimants {
            if col_of.len() < cfg.demix_max_candidates || col_of.contains_key(&c) {
                col_of.entry(c).or_insert(0);
                entry.push((c, pi));
            }
        }
        if !entry.is_empty() {
            rows.push((peak.intensity as f64, entry));
        }
    }
    let n = col_of.len();
    let m = rows.len();
    if n == 0 || m == 0 {
        return None;
    }
    for (k, v) in col_of.values_mut().enumerate() {
        *v = k;
    }
    let mut a = vec![0.0f64; m * n];
    let mut y = vec![0.0f64; m];
    for (r, (obs, ents)) in rows.iter().enumerate() {
        y[r] = *obs;
        for &(c, pi) in ents {
            if let Some(&col) = col_of.get(&c) {
                // A candidate matching a peak via >1 fragment keeps its largest predicted
                // intensity for that channel (deterministic, order-independent).
                let cell = &mut a[r * n + col];
                if (pi as f64) > *cell {
                    *cell = pi as f64;
                }
            }
        }
    }
    let lambda = cfg.demix_lambda.max(1e-9);
    let beta = crate::solve::nnls(&a, m, n, &y, lambda, 200 * n.max(1));
    let sum_beta: f64 = beta.iter().sum();
    // Explained fraction = 1 - ||y - A beta||^2 / ||y||^2.
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (r, &yr) in y.iter().enumerate() {
        let mut pred = 0.0;
        for col in 0..n {
            pred += a[r * n + col] * beta[col];
        }
        let d = yr - pred;
        num += d * d;
        den += yr * yr;
    }
    let explained = if den > 0.0 {
        (1.0 - num / den).clamp(0.0, 1.0)
    } else {
        0.0
    };
    // Per-column abundance from the rows it claims ALONE: collect the unique-row ratios per
    // column, then take the median deterministically.
    let mut a_p = vec![f64::NAN; n];
    {
        let mut ratios: Vec<Vec<f64>> = vec![Vec::new(); n];
        for r in 0..m {
            let mut nz = 0usize;
            let mut col = 0usize;
            for j in 0..n {
                if a[r * n + j] > 0.0 {
                    nz += 1;
                    col = j;
                }
            }
            if nz == 1 && a[r * n + col] > 0.0 {
                ratios[col].push(y[r] / a[r * n + col]);
            }
        }
        for (j, rs) in ratios.iter_mut().enumerate() {
            if !rs.is_empty() {
                rs.sort_by(|x, z| x.total_cmp(z));
                a_p[j] = rs[rs.len() / 2];
            }
        }
    }
    Some(DemixScan {
        col_of,
        a,
        y,
        m,
        n,
        beta,
        sum_beta,
        explained,
        a_p,
    })
}

/// `(deconv_explained_frac, deconv_active, deconv_share, deconv_max_collinearity,
/// shadow_kept_frac)` for one candidate.
type DemixFeatures = (f64, f64, f64, f64, f64);

/// Read candidate `cid`'s demix features out of its apex scan's solved problem:
/// `(deconv_explained_frac, deconv_active, deconv_share, deconv_max_collinearity,
/// shadow_kept_frac)`. Zeros when the candidate is not one of the scan's columns.
fn demix_features_for(d: &DemixScan, cid: u32) -> DemixFeatures {
    let c_col = match d.col_of.get(&cid) {
        Some(&c) => c,
        None => return (0.0, 0.0, 0.0, 0.0, 0.0),
    };
    let (a, y, m, n) = (&d.a, &d.y, d.m, d.n);
    let coef = d.beta[c_col].max(0.0);
    let share = if d.sum_beta > 0.0 {
        coef / d.sum_beta
    } else {
        0.0
    };
    let active = if coef > 1e-6 { 1.0 } else { 0.0 };
    // D1 shadow-spectrum: subtract every OTHER candidate's unique-ion-seeded contribution
    // from candidate c's channels and measure how much of c's observed intensity survives.
    // A real second peptide keeps most of its signal; a pure borrower is subtracted away.
    // This sidesteps the shared-peak circularity by seeding abundances from unique ions
    // only. 1.0 (kept all) when c has no interfering neighbor with unique ions.
    let shadow_kept = {
        let (mut kept, mut total) = (0.0f64, 0.0f64);
        for r in 0..m {
            let dc = a[r * n + c_col];
            if dc <= 0.0 {
                continue;
            }
            total += y[r];
            let mut sub = 0.0;
            for j in 0..n {
                if j != c_col && d.a_p[j].is_finite() {
                    sub += d.a_p[j] * a[r * n + j];
                }
            }
            kept += (y[r] - sub).max(0.0);
        }
        if total > 0.0 {
            (kept / total).clamp(0.0, 1.0)
        } else {
            1.0
        }
    };
    // Identifiability (D3): the maximum cosine similarity of candidate c's design column
    // with any other column. Near 1 = c is near-degenerate with a rival, so its
    // coefficient is an essentially arbitrary split (distrust the demix). No incumbent
    // engine emits this. O(m n), reuses the assembled matrix.
    let norm_c = {
        let mut s = 0.0;
        for r in 0..m {
            let v = a[r * n + c_col];
            s += v * v;
        }
        s.sqrt()
    };
    let mut max_collin = 0.0f64;
    if norm_c > 0.0 {
        for j in 0..n {
            if j == c_col {
                continue;
            }
            let (mut dot, mut nj) = (0.0f64, 0.0f64);
            for r in 0..m {
                let vc = a[r * n + c_col];
                let vj = a[r * n + j];
                dot += vc * vj;
                nj += vj * vj;
            }
            let nj = nj.sqrt();
            if nj > 0.0 {
                max_collin = max_collin.max(dot / (norm_c * nj));
            }
        }
    }
    (
        d.explained,
        active,
        share,
        max_collin.clamp(0.0, 1.0),
        shadow_kept,
    )
}

/// Weights of the apex intensity and MS1 terms of the support gate
/// (`extract.gate_support_min`), on `ln(1 + intensity)`: the combination that, on a HYE
/// diaPASEF run, ranked the candidates passing the window-mean gate at 0.6 so that the top
/// 60% held 99.5% of the 1% identifications (docs/35_diapasef.md section 16).
const GATE_SUPPORT_INTENSITY_WEIGHT: f64 = 0.05;
const GATE_SUPPORT_MS1_WEIGHT: f64 = 0.02;

/// The support gate on spectra that carry 1/K0 (diaPASEF), on the window-mean scale: the
/// window-mean score, plus 0.023 ln(1 + apex intensity) and 0.009 ln(1 + MS1 mono), minus
/// 1.23 |apex_im - im_pred_cal|, 7.44 apex_im_mad and 0.18 |ms1_apex_im - apex_im| (1/K0 in
/// Vs/cm2). Fitted by logistic regression on the gate-time quantities of two HYE diaPASEF
/// runs (standalone extract with the gate diagnostics), on targets only, identified at 1%
/// against not identified; each run's weights tested on the other run's candidates, the two
/// fits averaged. A missing 1/K0 value takes the 99th percentile of the observed ones there
/// (docs/35_diapasef.md section 16).
const GATE_IM_INTENSITY_WEIGHT: f64 = 0.023;
const GATE_IM_MS1_WEIGHT: f64 = 0.009;
const GATE_IM_ERR_WEIGHT: f64 = 1.23;
const GATE_IM_MAD_WEIGHT: f64 = 7.44;
const GATE_IM_MS1_ERR_WEIGHT: f64 = 0.18;
const GATE_IM_ERR_MISSING: f64 = 0.039;
const GATE_IM_MAD_MISSING: f64 = 0.024;
const GATE_IM_MS1_ERR_MISSING: f64 = 0.265;

/// `extract.prec_tol_ppm` as [`run_hashed`] resolved it for this run's spectra. Unset only
/// when a test calls a helper directly with a bare configuration, which is then 3D.
fn prec_tol(cfg: &ExtractConfig) -> f64 {
    cfg.prec_tol_ppm
        .unwrap_or(mumdia_core::config::PREC_TOL_PPM)
}

/// [`sum_near`] in the MS1 scan nearest `j` and its `half` neighbours either side: the
/// maximum over those scans (`extract.ms1_scan_halfwidth`; 0 reads scan `j` only).
fn ms1_near(scans: &[Ms1Scan], j: usize, half: usize, target: f64, tol_ppm: f64) -> f32 {
    ms1_neighbours(j, half, scans.len())
        .map(|k| sum_near(&scans[k].mz, &scans[k].intensity, target, tol_ppm))
        .fold(0.0f32, f32::max)
}

/// [`ms1_near`] of one target at each MS1 scan of `js` (the scan nearest each point of a
/// trace): the same values, with every scan summed once. Neighbouring points read
/// overlapping scans (`2 * half + 1` each), which `ms1_near` per point summed again.
fn ms1_xic(scans: &[Ms1Scan], js: &[usize], half: usize, target: f64, tol_ppm: f64) -> Vec<f32> {
    let (Some(&j_min), Some(&j_max)) = (js.iter().min(), js.iter().max()) else {
        return Vec::new();
    };
    let base = *ms1_neighbours(j_min, half, scans.len()).start();
    let top = *ms1_neighbours(j_max, half, scans.len()).end();
    let mut memo: Vec<Option<f32>> = vec![None; (top + 1).saturating_sub(base)];
    js.iter()
        .map(|&j| {
            ms1_neighbours(j, half, scans.len())
                .map(|k| {
                    *memo[k - base].get_or_insert_with(|| {
                        sum_near(&scans[k].mz, &scans[k].intensity, target, tol_ppm)
                    })
                })
                .fold(0.0f32, f32::max)
        })
        .collect()
}

/// The MS1 scans an MS1 read takes the maximum over: scan `j`, the one nearest the time
/// read ([`nearest_index`]), and its `half` neighbours either side, clipped to the `n`
/// scans of the run (`extract.ms1_scan_halfwidth`; 0 is scan `j` alone). The one frame
/// selection of extract's MS1 reads ([`ms1_near`]) and retrace's raw MS1 sums.
pub(crate) fn ms1_neighbours(j: usize, half: usize, n: usize) -> std::ops::RangeInclusive<usize> {
    if n == 0 {
        // No scan at all: an empty range, where `0..=0` named scan 0 of none.
        #[allow(clippy::reversed_empty_ranges)]
        return 1..=0;
    }
    j.saturating_sub(half)..=(j + half).min(n - 1)
}

/// The per-scan fragment counts under a Gaussian matched filter of `sigma` scans
/// (`extract.apex_gaussian_sigma_scans`), taps out to three sigma and none past either end
/// of the profile.
///
/// No tap further than the profile is long lands on a scan, so the radius stops there: the
/// same terms in the same order as with the whole kernel, and a kernel no longer than twice
/// the profile whatever sigma is configured. Unbounded, `2 * radius` overflowed for a very
/// large sigma, and a merely large one allocated gigabytes per candidate.
fn gaussian_smoothed(counts: &[usize], sigma: f64) -> Vec<f64> {
    let radius = ((sigma * 3.0).ceil() as usize).min(counts.len().saturating_sub(1));
    let kernel: Vec<f64> = (0..=2 * radius)
        .map(|k| {
            let d = k as f64 - radius as f64;
            (-0.5 * (d / sigma).powi(2)).exp()
        })
        .collect();
    (0..counts.len())
        .map(|i| {
            let mut acc = 0.0;
            for (k, &wt) in kernel.iter().enumerate() {
                let idx = i as isize + k as isize - radius as isize;
                if idx >= 0 && (idx as usize) < counts.len() {
                    acc += counts[idx as usize] as f64 * wt;
                }
            }
            acc
        })
        .collect()
}

/// Sum intensities of peaks within `tol_ppm` of `target` (m/z-sorted arrays).
fn sum_near(mz: &[f32], inten: &[f32], target: f64, tol_ppm: f64) -> f32 {
    if mz.is_empty() {
        return 0.0;
    }
    let (lo, hi) = ppm_bounds(target, tol_ppm);
    // MS1 m/z is stored as f32 (the artifact's precision); widening at the comparison
    // yields exactly the values the previous `Vec<f64>` copy held.
    let s = mz.partition_point(|&m| (m as f64) < lo);
    let mut acc = 0.0f32;
    let mut i = s;
    while i < mz.len() && (mz[i] as f64) <= hi {
        acc += inten[i];
        i += 1;
    }
    acc
}

/// Contiguous elution-peak scan indices `[lo, hi]` around the signature-ion apex
/// (scans above 10% of the reference apex height) plus the reference profile.
/// `None` when there are too few scans, no reference signal, or a < 3-scan peak.
/// Over the full (wide) extraction window the traces are mostly zeros and any
/// correlation is noise; the spectral/co-elution gates are only meaningful across
/// the elution peak itself.
fn peak_window(groups: &ScanGroups, sig: &[u16]) -> Option<(usize, usize, Vec<f64>)> {
    if groups.len() < 3 {
        return None;
    }
    let refp: Vec<f64> = (0..groups.len())
        .map(|i| {
            sig.iter()
                .map(|&o| groups.or_zero(i, o) as f64)
                .sum::<f64>()
        })
        .collect();
    let (apex, apex_v) =
        refp.iter().enumerate().fold(
            (0usize, 0.0f64),
            |(bi, bv), (i, v)| if *v > bv { (i, *v) } else { (bi, bv) },
        );
    if apex_v <= 0.0 {
        return None;
    }
    let thr = 0.1 * apex_v;
    let (mut lo, mut hi) = (apex, apex);
    while lo > 0 && refp[lo - 1] >= thr {
        lo -= 1;
    }
    while hi + 1 < refp.len() && refp[hi + 1] >= thr {
        hi += 1;
    }
    if hi - lo + 1 < 3 {
        return None;
    }
    Some((lo, hi, refp))
}

/// Peak-integrated spectral Pearson: correlate the PEAK-SUMMED observed spectrum
/// (each predicted fragment integrated over the elution-peak scans) with the
/// predicted intensities. Averaging over the peak removes the single-interfered-
/// scan fragility of the apex-only Pearson. Returns 1.0 when no peak is resolved.
fn peak_spectral_score(groups: &ScanGroups, sig: &[u16], fints0: &[f32]) -> f64 {
    let (lo, hi, _refp) = match peak_window(groups, sig) {
        Some(w) => w,
        None => return 1.0,
    };
    let obs: Vec<f64> = (0..fints0.len())
        .map(|f| {
            (lo..=hi)
                .map(|i| groups.or_zero(i, f as u16) as f64)
                .sum::<f64>()
        })
        .collect();
    let pred: Vec<f64> = fints0.iter().map(|x| *x as f64).collect();
    crate::stats::pearson(&obs, &pred)
}

/// Co-elution acceptance score (temporal): predicted-intensity-weighted mean
/// Pearson correlation of each matched fragment's XIC to the signature-ion
/// reference profile, over the elution peak. High when the peptide's own fragments
/// co-elute; low when a matched fragment only coincides at the apex. Orthogonal to
/// the intensity-agreement of `peak_spectral_score`.
fn coelution_gate_score(groups: &ScanGroups, distinct: &[u16], sig: &[u16], fints0: &[f32]) -> f64 {
    let (lo, hi, refp) = match peak_window(groups, sig) {
        Some(w) => w,
        None => return 1.0,
    };
    let refw = &refp[lo..=hi];
    let (mut wsum, mut wtot) = (0.0f64, 0.0f64);
    for &f in distinct {
        let tr: Vec<f64> = (lo..=hi).map(|i| groups.or_zero(i, f) as f64).collect();
        if tr.iter().any(|x| *x > 0.0) {
            let c = crate::stats::pearson(&tr, refw).max(0.0);
            let w = *fints0.get(f as usize).unwrap_or(&0.0) as f64 + 1e-9;
            wsum += c * w;
            wtot += w;
        }
    }
    if wtot > 0.0 {
        wsum / wtot
    } else {
        1.0
    }
}

/// The apex of one candidate's scan groups, or `None` when no group qualifies (the caller
/// then keeps the first group's RT and an apex intensity of 0).
///
/// A group qualifies when it holds a matched fragment and its smoothed distinct-fragment
/// count (`smoothed`, `apex_count_window`) is at least `thresh` (the maximum less
/// `apex_count_tol`). The qualifying group with the highest score wins, the earliest on a
/// tie: `(count + sig / (sig + 1)) * prior` (`apex_evidence_rank`), so the count
/// dominates and the signature intensity (`sig_at`, the observed intensity of the top
/// predicted fragments) breaks ties within a count.
/// `prior_at` is the RT prior (`apex_rt_prior_s`), 1 when off. The score is f32: once `sig`
/// passes about 2e6 to 8e6 (by count), `count + sig / (sig + 1)` rounds to `count + 1`,
/// equal-count groups tie, and without the prior the earliest of them wins.
///
/// `refine_reach` (`apex_refine_intensity`: the rolling half-width) then moves the apex to
/// the group with the largest `sig * prior` among the qualifying groups widened by that
/// reach. A group without signature intensity never moves it.
fn pick_apex(
    counts: &[usize],
    smoothed: &[f64],
    thresh: f64,
    sig_at: impl Fn(usize) -> f32,
    prior_at: impl Fn(usize) -> f32,
    refine_reach: Option<usize>,
) -> Option<usize> {
    let qualifies = |i: usize| counts[i] > 0 && smoothed[i] >= thresh;
    let mut apex = None;
    let mut best = f32::NEG_INFINITY;
    for i in (0..counts.len()).filter(|&i| qualifies(i)) {
        let (sig, prior) = (sig_at(i), prior_at(i));
        let score = (counts[i] as f32 + sig / (sig + 1.0)) * prior;
        if score > best {
            best = score;
            apex = Some(i);
        }
    }
    if let Some(reach) = refine_reach {
        let mut best = 0.0f32;
        for i in 0..counts.len() {
            let (lo, hi) = (i.saturating_sub(reach), (i + reach).min(counts.len() - 1));
            if counts[i] == 0 || !(lo..=hi).any(qualifies) {
                continue;
            }
            let score = sig_at(i) * prior_at(i);
            if score > best {
                best = score;
                apex = Some(i);
            }
        }
    }
    apex
}

/// The spectrum summed over the apex +-2 scans of the acquisition grid `grid` (empty scans
/// included in the count), one value per predicted fragment (`n_frag`), from the hit groups:
/// what the window gates read. Without a grid, the groups at the apex RT.
fn window_summed(groups: &ScanGroups, grid: &[f64], apex_rt: f64, n_frag: usize) -> Vec<f64> {
    let (lo_rt, hi_rt) = if grid.is_empty() {
        (apex_rt, apex_rt)
    } else {
        let j = grid.partition_point(|&r| r < apex_rt).min(grid.len() - 1);
        let ia = if j > 0 && (apex_rt - grid[j - 1]).abs() < (grid[j] - apex_rt).abs() {
            j - 1
        } else {
            j
        };
        (
            grid[ia.saturating_sub(2)],
            grid[(ia + 2).min(grid.len() - 1)],
        )
    };
    let mut summed = vec![0.0f64; n_frag];
    for i in 0..groups.len() {
        let rt = groups.rt(i);
        if rt >= lo_rt - 1e-9 && rt <= hi_rt + 1e-9 {
            for (k, s) in summed.iter_mut().enumerate() {
                *s += groups.or_zero(i, k as u16) as f64;
            }
        }
    }
    summed
}

/// The window-mean gate score (`extract.gate_mode = window_mean`, the default gate): the mean
/// of the sqrt entropy similarity, the observed share of the predicted intensity and the
/// cosine of the square-rooted spectra, between the window-summed spectrum `summed`
/// ([`window_summed`]) and the prediction `pred`, less `rt_weight` times the apex RT error
/// over the RT window's half-width on its side of `rt_cal` (capped at 1; no RT term when the
/// window or the apex is not finite). 0 when nothing was observed.
fn window_mean_score(
    summed: &[f64],
    pred: &[f64],
    apex_rt: f64,
    rt_cal: f64,
    rt_lo: f64,
    rt_hi: f64,
    rt_weight: f64,
) -> f64 {
    if summed.iter().all(|&v| v <= 0.0) {
        return 0.0;
    }
    let ent = crate::stages::features::entropy::spectral_entropy_similarity_sqrt(summed, pred);
    let psum: f64 = pred.iter().map(|x| x.max(0.0)).sum();
    let cov = if psum > 0.0 {
        summed
            .iter()
            .zip(pred)
            .filter(|(o, _)| **o > 0.0)
            .map(|(_, p)| p.max(0.0))
            .sum::<f64>()
            / psum
    } else {
        0.0
    };
    let so: Vec<f64> = summed.iter().map(|x| x.max(0.0).sqrt()).collect();
    let sp: Vec<f64> = pred.iter().map(|x| x.max(0.0).sqrt()).collect();
    let cos = crate::stats::cosine(&so, &sp);
    let mean = (fin0(ent) + fin0(cov) + fin0(cos)) / 3.0;
    let rtw = if apex_rt.is_finite() && rt_cal.is_finite() && rt_lo.is_finite() && rt_hi.is_finite()
    {
        let err = apex_rt - rt_cal;
        let side = if err < 0.0 {
            rt_cal - rt_lo
        } else {
            rt_hi - rt_cal
        };
        if side > 0.0 {
            (err.abs() / side).min(1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };
    mean - rt_weight * rtw
}

// fragindex non-two-pass accumulation over isolation-window groups, in parallel.
// Each scan belongs to exactly one window, so the groups are independent; the
// per-candidate hit lists are merged by concatenating in (window-sorted) group
// order. Bit-identical to serial accumulation: the per-candidate cascade rt-sorts
// hits before the apex sum, and same-rt hits for a candidate all come from one
// window, so the concatenation order does not affect the rt-sorted result. Only
// the PeakClaim::None / Winner / Proportional (non-two-pass) strategies use this;
// the co-elution two-pass path stays serial.

/// One isolation window and the scans acquired in it, with the candidate range that
/// window can match. Ascending by window m/z, which (precursors being sorted by m/z)
/// makes the candidate ranges ascending too: that is what lets the driver decide a
/// candidate is final and flush it (see `GROUPS_IN_FLIGHT`).
struct WinGroup {
    lo_cid: u32,
    hi_cid: u32,
    scans: Vec<usize>,
}

/// Group the run's scans by isolation window ([`IsolationWindow::key`]), ascending in m/z.
/// diaPASEF slots that share an m/z range are separate groups, adjacent in the order.
///
/// [`IsolationWindow::key`]: mumdia_core::types::IsolationWindow::key
fn window_groups(lib: &Library, scans: &[Ms2Scan]) -> Vec<WinGroup> {
    use std::collections::BTreeMap;
    let mut groups: BTreeMap<WindowKey, Vec<usize>> = BTreeMap::new();
    for (si, scan) in scans.iter().enumerate() {
        groups.entry(scan.window.key()).or_default().push(si);
    }
    groups
        .into_values()
        .filter_map(|ids| {
            let w = &scans[*ids.first()?].window;
            let (lo, hi) = lib.candidate_range(w.lower_mz, w.upper_mz);
            (hi > lo).then_some(WinGroup {
                lo_cid: lo,
                hi_cid: hi,
                scans: ids,
            })
        })
        .collect()
}

/// Fewest distinct isolation windows a scanning-quadrupole layout has (a ZT Scan DIA method
/// writes 663), the widest median step between consecutive window targets, in m/z (0.76
/// there; the narrowest fixed-window methods step 2), and how much wider than the step a
/// window must be (3.8 against 0.76 there): the windows of a sweep overlap. The thresholds
/// of `convert`'s scanning-quadrupole diagnosis.
pub(crate) const Q1_MIN_WINDOWS: usize = 50;
pub(crate) const Q1_MAX_STEP: f64 = 1.5;
pub(crate) const Q1_MIN_OVERLAP: f64 = 1.5;
/// Fewest fragments that belong at the chosen peak for `retrace.q1_repick` to move the apex:
/// a candidate with fewer has no 2D apex of its own to move to.
const Q1_REPICK_MIN_BELONG: usize = 3;

/// The scan at retention time `rt` (exactly) whose isolation window covers `pm`, or the
/// first scan at that RT. The scans are RT-sorted.
fn scan_at_rt(scans: &[Ms2Scan], rt: f64, pm: f64) -> Option<usize> {
    let a = scans.partition_point(|s| s.rt_seconds < rt);
    let mut first = None;
    for (i, s) in scans.iter().enumerate().skip(a) {
        if s.rt_seconds.to_bits() != rt.to_bits() {
            break;
        }
        first.get_or_insert(i);
        if s.window.lower_mz <= pm && pm <= s.window.upper_mz {
            return Some(i);
        }
    }
    first
}

/// The scan group at retention time `rt` (exactly), on RT-ascending groups.
fn group_at(groups: &ScanGroups, rt: f64) -> Option<usize> {
    let (mut lo, mut hi) = (0usize, groups.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        if groups.rt(mid) < rt {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    (lo < groups.len() && groups.rt(lo).to_bits() == rt.to_bits()).then_some(lo)
}

/// Bytes a fragment-peak match costs while a probing task holds it: the 16-byte [`Hit`]
/// and its 4-byte candidate id, which the task keeps beside it until it groups its hits.
const FOOTPRINT_HIT_BYTES: f64 = 20.0;
/// Candidates per window the footprint estimate reads at most; past it every k-th is read
/// and the sum scaled by k.
const FOOTPRINT_CANDIDATES: usize = 1 << 16;
/// Scans per window whose peaks the footprint estimate matches against the fragment sample.
const FOOTPRINT_SAMPLE_SCANS: usize = 16;
/// Candidates per window whose fragments the footprint estimate matches against the peaks.
const FOOTPRINT_FRAG_CANDIDATES: usize = 2048;

/// The chance that one peak of a scan falls within `tol_ppm` of one fragment, counted: every
/// peak of a sample of scans against the sorted fragment m/z of a sample of candidates.
/// `(matches, pairs)`; the rate is their ratio. A model of evenly spread peaks
/// (`2 tol / ln(hi / lo)` per peak) read 3 to 8 times low on real spectra, and one of two
/// log m/z histograms at 0.5% still 3 times: library fragments repeat exact values (the
/// y1 ions of every tryptic peptide, the b2 ions of each residue pair), and real spectra
/// carry peaks at those values.
fn sampled_collision_rate(frags: &mut [f32], peaks: &[f32], tol_ppm: f64) -> (u64, f64) {
    frags.sort_by(f32::total_cmp);
    let mut matches = 0u64;
    for &q in peaks {
        let (lo, hi) = ppm_bounds(q as f64, tol_ppm);
        let a = frags.partition_point(|&f| (f as f64) < lo);
        let b = frags.partition_point(|&f| (f as f64) <= hi);
        matches += (b - a) as u64;
    }
    (matches, frags.len() as f64 * peaks.len() as f64)
}
/// Below this estimate the `auto` ceiling is not looked up: no machine that runs a search
/// has less memory, and on Windows the lookup starts a process.
const FOOTPRINT_AUTO_FLOOR_GIB: f64 = 4.0;
/// A window holding more MS2 spectra than this is called out in the refusal as an all-ion
/// layout: a DIA window is sampled once a cycle, and 100,000 cycles are a day of gradient at
/// one second a cycle.
const FOOTPRINT_ALL_ION_SCANS: usize = 100_000;
const GIB: f64 = (1u64 << 30) as f64;

/// One isolation window's share of the footprint estimate ([`window_loads`]).
#[derive(Clone, Debug, PartialEq)]
struct WindowLoad {
    lower_mz: f64,
    upper_mz: f64,
    scans: usize,
    candidates: u32,
    /// Estimated fragment-peak matches the window collects over the run.
    hits: f64,
}

/// The estimated fragment-peak matches of each window group, in group order: for every
/// candidate the window reaches (every k-th past [`FOOTPRINT_CANDIDATES`], scaled by k), its
/// fragment count times the peaks of the window's scans inside its RT window (widened by the
/// trace pad) times the chance that one peak falls within the tolerance of one fragment.
///
/// That chance is counted on the peaks of a sample of [`FOOTPRINT_SAMPLE_SCANS`] scans and
/// the fragments of a sample of [`FOOTPRINT_FRAG_CANDIDATES`] candidates
/// ([`sampled_collision_rate`]). Under the 1/K0 gate only the share of the slot's
/// 1/K0 range the candidate's window overlaps counts. An allowlist drops the candidates it
/// excludes. The fragments of the peptides present match their own peaks more often than
/// chance, so this still reads low on a dense run, which is the side a guard for 100-fold
/// excesses can afford.
fn window_loads(
    groups: &[WinGroup],
    scans: &[Ms2Scan],
    lib: &Library,
    guard: Guard<'_>,
    restrict: Option<&CandMask>,
    frag_tol_ppm: f64,
) -> Vec<WindowLoad> {
    let win = guard.win;
    groups
        .par_iter()
        .map(|g| {
            let w = &scans[g.scans[0]].window;
            // The window's scans on the RT axis, with the peaks before each.
            let mut by_rt: Vec<(f64, usize)> = g
                .scans
                .iter()
                .map(|&si| (scans[si].rt_seconds, scans[si].peaks.len()))
                .collect();
            if !by_rt.windows(2).all(|p| p[0].0 <= p[1].0) {
                by_rt.sort_by(|a, b| a.0.total_cmp(&b.0));
            }
            let rts: Vec<f64> = by_rt.iter().map(|x| x.0).collect();
            let mut cum: Vec<u64> = Vec::with_capacity(by_rt.len() + 1);
            cum.push(0);
            for &(_, n) in &by_rt {
                cum.push(cum.last().copied().unwrap_or(0) + n as u64);
            }
            // The chance that a peak meets a fragment, counted on samples of both.
            let step = (g.scans.len() / FOOTPRINT_SAMPLE_SCANS).max(1);
            let peaks: Vec<f32> = g
                .scans
                .iter()
                .step_by(step)
                .flat_map(|&si| scans[si].peaks.iter().map(|pk| pk.mz))
                .collect();
            let fstep = ((g.hi_cid - g.lo_cid) as usize / FOOTPRINT_FRAG_CANDIDATES).max(1);
            let mut frags: Vec<f32> = (g.lo_cid..g.hi_cid)
                .step_by(fstep)
                .flat_map(|c| lib.cand_frag_mz(c).iter().copied())
                .collect();
            let (matches, pairs) = sampled_collision_rate(&mut frags, &peaks, frag_tol_ppm);
            let rate = if pairs > 0.0 {
                matches as f64 / pairs
            } else {
                0.0
            };
            let slot_im = match (w.im_lower, w.im_upper, &win.im_lo, &win.im_hi) {
                (Some(a), Some(b), Some(lo), Some(hi)) if guard.im_gate && b > a => {
                    Some((a, b, lo, hi))
                }
                _ => None,
            };
            let n = (g.hi_cid - g.lo_cid) as usize;
            let stride = n.div_ceil(FOOTPRINT_CANDIDATES).max(1);
            let mut hits = 0.0f64;
            for c in (g.lo_cid..g.hi_cid).step_by(stride) {
                if restrict.is_some_and(|m| !m.contains(c)) {
                    continue;
                }
                let ci = c as usize;
                let (t0, t1) = (win.rt_lo[ci] - guard.pad, win.rt_hi[ci] + guard.pad);
                let a = rts.partition_point(|&t| t < t0);
                let b = rts.partition_point(|&t| t <= t1);
                if b <= a {
                    continue;
                }
                let im_share = match slot_im {
                    Some((s0, s1, lo, hi)) if lo[ci].is_finite() && hi[ci].is_finite() => {
                        let o = hi[ci].min(s1) - lo[ci].max(s0);
                        (o.max(0.0) / (s1 - s0)) as f64
                    }
                    _ => 1.0,
                };
                let peaks = (cum[b] - cum[a]) as f64;
                hits += lib.frag_range(c).len() as f64 * peaks * rate * im_share;
            }
            WindowLoad {
                lower_mz: w.lower_mz,
                upper_mz: w.upper_mz,
                scans: g.scans.len(),
                candidates: g.hi_cid - g.lo_cid,
                hits: hits * stride as f64,
            }
        })
        .collect()
}

/// What extract's hit store is estimated to hold ([`window_loads`]), and the whole stage
/// beside it.
#[derive(Clone, Debug)]
struct Footprint {
    loads: Vec<WindowLoad>,
    /// Matches held at once: the largest batch of `in_flight` consecutive windows on the
    /// streamed path (under the hit budget, at most about the budget), every window's on the
    /// paths that accumulate the whole run.
    resident_hits: f64,
    /// The same with every window's estimate read [`FOOTPRINT_UNDERREAD`] times higher, in
    /// matches the probing actually collects.
    corrected_hits: f64,
    total_hits: f64,
    streamed: bool,
    in_flight: usize,
    ms2_scans: usize,
    /// The streamed path's hit budget in matches ([`hit_budget`]), `None` without one.
    budget_hits: Option<f64>,
    /// What is loaded before the probing starts ([`loaded_bytes`]).
    loaded: f64,
    /// The memory budget, in bytes, and whether it is `"auto"` ([`memory_budget`]).
    memory: Option<(f64, bool)>,
}

/// The matches the probing holds at once over `loads` with every window's estimate times
/// `scale`: the largest batch of `in_flight` consecutive window groups on the streamed path,
/// every window's otherwise. A batch past `budget_hits` holds the budget, or its widest task
/// when that cannot be cut (a whole window under a per-peak claim), plus the short tail of up
/// to `CAND_CHUNK` candidates a piece leaves for the next (`accumulate_groups`).
fn resident_hits_of(
    loads: &[WindowLoad],
    streamed: bool,
    in_flight: usize,
    budget_hits: Option<f64>,
    per_peak_claim: bool,
    scale: f64,
) -> f64 {
    if !streamed {
        return scale * loads.iter().map(|l| l.hits).sum::<f64>();
    }
    loads
        .chunks(in_flight.max(1))
        .map(|b| {
            let sum = scale * b.iter().map(|l| l.hits).sum::<f64>();
            match budget_hits {
                Some(h) if sum > h => {
                    let per_cand = |l: &WindowLoad| l.hits / l.candidates.max(1) as f64;
                    let widest = if per_peak_claim {
                        b.iter().map(|l| l.hits).fold(0.0, f64::max)
                    } else {
                        0.0
                    };
                    let tail = CAND_CHUNK as f64 * b.iter().map(per_cand).fold(0.0, f64::max);
                    h.max(scale * widest) + scale * tail
                }
                _ => sum,
            }
        })
        .fold(0.0, f64::max)
}

impl Footprint {
    #[allow(clippy::too_many_arguments)]
    fn of(
        loads: Vec<WindowLoad>,
        streamed: bool,
        in_flight: usize,
        ms2_scans: usize,
        budget_hits: Option<f64>,
        per_peak_claim: bool,
        loaded: f64,
        memory: Option<(f64, bool)>,
    ) -> Self {
        let total_hits: f64 = loads.iter().map(|l| l.hits).sum();
        let at = |scale| {
            resident_hits_of(
                &loads,
                streamed,
                in_flight,
                budget_hits,
                per_peak_claim,
                scale,
            )
        };
        let (resident_hits, corrected_hits) = (at(1.0), at(FOOTPRINT_UNDERREAD));
        Footprint {
            loads,
            resident_hits,
            corrected_hits,
            total_hits,
            streamed,
            in_flight,
            ms2_scans,
            budget_hits,
            loaded,
            memory,
        }
    }

    /// The whole stage, corrected: what is loaded plus the matches the probing is expected
    /// to hold at once (docs/09_extract.md, "Memory budget").
    fn corrected_bytes(&self) -> f64 {
        self.loaded + self.corrected_hits * FOOTPRINT_HIT_BYTES
    }

    fn resident_bytes(&self) -> f64 {
        self.resident_hits * FOOTPRINT_HIT_BYTES
    }

    /// The window that holds the most MS2 spectra.
    fn busiest(&self) -> Option<&WindowLoad> {
        self.loads.iter().max_by_key(|l| l.scans)
    }
}

/// The ceiling `extract.max_footprint_gib` sets, in bytes, and how to name it: `None` when
/// the check is off (0), or under `auto` while the estimate is below
/// [`FOOTPRINT_AUTO_FLOOR_GIB`] or the machine's memory cannot be read.
fn footprint_ceiling(cfg: &ExtractConfig, estimate: f64) -> Option<(f64, String)> {
    match cfg.max_footprint_gib {
        Some(v) if v <= 0.0 => None,
        Some(v) => Some((v * GIB, format!("extract.max_footprint_gib ({v} GiB)"))),
        None if estimate < FOOTPRINT_AUTO_FLOOR_GIB * GIB => None,
        None => crate::memlog::total_memory().map(|b| {
            (
                b as f64,
                format!(
                    "this machine's memory ({:.1} GiB; extract.max_footprint_gib unset)",
                    b as f64 / GIB
                ),
            )
        }),
    }
}

/// The streamed path's hit budget in matches, this band's share of `sibling_bands`: the
/// smaller of `extract.hit_budget_gib` and what `memory` (the memory budget, in bytes, this
/// band's share already) leaves beside the `loaded` bytes, never below
/// [`MEMORY_BUDGET_MIN_HITS_GIB`]. `None` when neither is set.
fn hit_budget(
    cfg: &ExtractConfig,
    sibling_bands: usize,
    memory: Option<f64>,
    loaded: f64,
) -> Option<f64> {
    let own = cfg
        .hit_budget_gib
        .filter(|&v| v > 0.0)
        .map(|v| v * GIB / sibling_bands.max(1) as f64);
    let left = memory.map(|m| (m - loaded).max(MEMORY_BUDGET_MIN_HITS_GIB * GIB));
    let bytes = match (own, left) {
        (Some(a), Some(b)) => a.min(b),
        (a, b) => a.or(b)?,
    };
    Some(bytes / FOOTPRINT_HIT_BYTES)
}

/// How many times the estimate's matches a batch is assumed to collect until one has been
/// measured (`extract.memory_budget_gib`). The estimate reads low wherever the peptides
/// present match their own fragments more often than chance: the largest batch of an
/// extract against the estimate's, median per experiment, was 1.67 (41 single cells),
/// 2.07 (27 single cells) and 1.73 (20 bulk runs), all diaPASEF, and 2.5 on one 50 ng run.
const FOOTPRINT_UNDERREAD: f64 = 2.0;

/// The least hit store a memory budget leaves the probing, in GiB, when what is loaded
/// already fills the budget: one candidate per task and one task per wave would leave the
/// pool idle for no memory worth having. The footprint guard reports the shortfall.
const MEMORY_BUDGET_MIN_HITS_GIB: f64 = 0.5;

/// The share of the memory this process can count on that an `"auto"` memory budget takes,
/// before the chains and bands in flight divide it: the share `parallel_runs = "auto"`
/// fills ([`crate::sched::AUTO_MEMORY_FRACTION`]).
const MEMORY_BUDGET_AUTO_SHARE: f64 = crate::sched::AUTO_MEMORY_FRACTION;

/// The extraction's memory budget (`extract.memory_budget_gib`) in bytes, and whether it is
/// `"auto"`: the budget is the process's extractions together, so this extraction takes its
/// share of the run-experiment chains and the `groups.parallel` bands in flight. `"auto"` is
/// [`MEMORY_BUDGET_AUTO_SHARE`] of what the process holds plus what the system (or its
/// cgroup) still has, the machine's memory where that cannot be read. `None` when off, or
/// `"auto"` with no reading.
fn memory_budget(cfg: &ExtractConfig, sibling_bands: usize) -> Option<(f64, bool)> {
    let countable = || match crate::sched::memory_reading() {
        Some(m) => Some(m.resident.saturating_add(m.available)),
        None => crate::memlog::total_memory(),
    };
    memory_budget_of(
        cfg.memory_budget_gib,
        sibling_bands,
        crate::sched::chains_in_flight(),
        countable,
    )
}

/// [`memory_budget`] on a given count of chains in flight and memory reading.
fn memory_budget_of(
    setting: MemoryBudget,
    sibling_bands: usize,
    chains: usize,
    countable: impl FnOnce() -> Option<u64>,
) -> Option<(f64, bool)> {
    let share = (sibling_bands.max(1) * chains.max(1)) as f64;
    match setting {
        MemoryBudget::Off => None,
        MemoryBudget::Gib(v) => Some((v * GIB / share, false)),
        MemoryBudget::Auto => Some((countable()? as f64 * MEMORY_BUDGET_AUTO_SHARE / share, true)),
    }
}

/// What the extraction holds before it probes a peak, in payload bytes: the library, the
/// MS2 and MS1 spectra, the RT and 1/K0 windows and the allowlist. Spectra lent to several
/// bands are counted by each, which errs towards a smaller hit budget.
fn loaded_bytes(
    lib: &Library,
    scans: &[Ms2Scan],
    ms1: &[Ms1Scan],
    win: &RtWindows,
    restrict: Option<&CandMask>,
) -> f64 {
    use crate::memlog::bytes_of;
    let ms2: usize = scans
        .iter()
        .map(|s| bytes_of(&s.peaks) + s.im.as_deref().map_or(0, bytes_of))
        .sum::<usize>()
        + bytes_of(scans);
    let ms1: usize = ms1
        .iter()
        .map(|s| bytes_of(&s.mz) + bytes_of(&s.intensity) + s.im.as_deref().map_or(0, bytes_of))
        .sum::<usize>()
        + bytes_of(ms1);
    let windows = bytes_of(&win.rt_cal)
        + bytes_of(&win.rt_lo)
        + bytes_of(&win.rt_hi)
        + win.im_lo.as_deref().map_or(0, bytes_of)
        + win.im_hi.as_deref().map_or(0, bytes_of)
        + win.im_cal.as_deref().map_or(0, bytes_of);
    let mask = restrict.map_or(0, |m| bytes_of(&m.bits));
    (lib.resident_bytes() + ms2 + ms1 + windows + mask) as f64
}

/// The isolation-window groups remedy, which the refusals below name only on spectra without
/// 1/K0 (`has_im`): grouped runs are refused on diaPASEF input (`run::refuse_unsupported_on_4d`).
fn band_remedy(has_im: bool) -> Option<&'static str> {
    (!has_im).then_some(
        "search the run in isolation-window groups (groups.window_groups), each of which holds \
         a band of the library",
    )
}

/// Log the estimate, and refuse when it passes the ceiling (divided among `sibling_bands`
/// bands in flight). `has_im`: the spectra carry 1/K0, where the refusals do not suggest
/// isolation-window groups ([`band_remedy`]).
fn check_footprint(
    fp: &Footprint,
    cfg: &ExtractConfig,
    sibling_bands: usize,
    has_im: bool,
) -> Result<()> {
    let bands_hint = band_remedy(has_im);
    let busiest = fp.busiest();
    info!(
        resident_gib = format!("{:.2}", fp.resident_bytes() / GIB),
        run_gib = format!("{:.2}", fp.total_hits * FOOTPRINT_HIT_BYTES / GIB),
        resident_hits = fp.resident_hits.round() as u64,
        windows = fp.loads.len(),
        streamed = fp.streamed,
        windows_in_flight = fp.in_flight,
        hit_budget_gib = fp.budget_hits.map_or("off".to_string(), |h| format!(
            "{:.2}",
            h * FOOTPRINT_HIT_BYTES / GIB
        )),
        busiest_window_scans = busiest.map_or(0, |l| l.scans),
        loaded_gib = format!("{:.2}", fp.loaded / GIB),
        corrected_gib = format!("{:.2}", fp.corrected_bytes() / GIB),
        memory_budget_gib = fp.memory.map_or("off".to_string(), |(b, auto)| format!(
            "{:.2}{}",
            b / GIB,
            if auto { " (auto)" } else { "" }
        )),
        "extract: estimated hit store"
    );
    // The memory budget (`extract.memory_budget_gib`): the corrected estimate of the whole
    // stage against it. Under the budget the hit store is bounded to what the loaded bytes
    // leave, so only a library and spectra that fill the budget themselves, or a window a
    // per-peak claim cannot cut, or a path that holds the whole run, can pass it.
    if let Some((budget, auto)) = fp.memory {
        // A budget the hit budget was derived from is met to the last bit: allow the rounding.
        if fp.corrected_bytes() > budget * (1.0 + 1e-9) {
            let msg = format!(
                "extract: this extraction is estimated to hold {:.1} GiB at once ({:.1} GiB \
                 loaded: the library, the spectra and the RT windows; {:.1} GiB of \
                 fragment-peak matches), more than extract.memory_budget_gib ({:.1} GiB{}{})",
                fp.corrected_bytes() / GIB,
                fp.loaded / GIB,
                fp.corrected_hits * FOOTPRINT_HIT_BYTES / GIB,
                budget / GIB,
                if auto {
                    ", this extraction's share of the memory the process can count on"
                } else {
                    ""
                },
                if sibling_bands > 1 {
                    format!(", this band's share of {sibling_bands} bands in flight")
                } else {
                    String::new()
                },
            );
            if auto {
                warn!("{msg}; extracting with the smallest hit budget");
            } else {
                anyhow::bail!(
                    "{msg}. Raise the budget, {}or set extract.memory_budget_gib to \"auto\" to \
                     run past it with a warning (docs/09_extract.md, \"Memory budget\").",
                    bands_hint.map_or(String::new(), |b| format!("{b}, "))
                );
            }
        }
    }
    let bands = sibling_bands.max(1) as f64;
    let Some((ceiling, what)) = footprint_ceiling(cfg, fp.resident_bytes() * bands) else {
        return Ok(());
    };
    let share = ceiling / bands;
    if fp.resident_bytes() <= share {
        return Ok(());
    }
    let why = match busiest {
        Some(l) if l.scans > FOOTPRINT_ALL_ION_SCANS || l.scans == fp.ms2_scans => format!(
            "One isolation window, m/z {:.1} to {:.1}, holds {} of the run's {} MS2 spectra and \
             reaches {} candidates: an all-ion layout, in which every spectrum reaches every \
             candidate and nothing can be written before the end of the run. A SCIEX ZT Scan \
             DIA run converted without isolation offsets looks like this; convert such a run \
             again with convert.isolation_half_width set (docs/04_convert.md, \"SCIEX ZT Scan \
             DIA\").",
            l.lower_mz, l.upper_mz, l.scans, fp.ms2_scans, l.candidates
        ),
        // The paths that hold the whole run, which `windows_in_flight` does not bound.
        _ if !fp.streamed => {
            let single_pass = matches!(
                cfg.peak_claim,
                PeakClaim::None | PeakClaim::WinnerPredictedIntensity | PeakClaim::Proportional
            );
            let causes: Vec<&str> = [
                (!single_pass, "a co-elution extract.peak_claim"),
                (
                    cfg.emit_contested_features,
                    "extract.emit_contested_features",
                ),
                (
                    matches!(cfg.matcher, MatcherKind::Bucketed),
                    "extract.matcher = bucketed",
                ),
            ]
            .into_iter()
            .filter_map(|(on, what)| on.then_some(what))
            .collect();
            format!(
                "This extraction holds the whole run's matches at once ({}), which \
                 extract.windows_in_flight does not bound: leave that off{}.",
                causes.join(", "),
                bands_hint.map_or(String::new(), |b| format!(", or {b}"))
            )
        }
        _ => format!(
            "Lower extract.hit_budget_gib or extract.windows_in_flight (now {}), or {}.",
            fp.in_flight,
            bands_hint.unwrap_or(
                "set extract.memory_budget_gib, which bounds the whole extraction \
                 (docs/09_extract.md, \"Memory budget\")"
            )
        ),
    };
    let band_note = if sibling_bands > 1 {
        format!(", this band's share of {sibling_bands} bands in flight")
    } else {
        String::new()
    };
    anyhow::bail!(
        "extract: the fragment-peak matches this extraction holds at once are estimated at \
         {:.1} GiB ({:.1} GiB over the run, {} windows{}), more than {what}{band_note}. {why} \
         The estimate is an order of magnitude, not a prediction (docs/09_extract.md, \"The \
         footprint guard\"); set extract.max_footprint_gib to a ceiling of your own, or to 0 \
         to run without the check.",
        fp.resident_bytes() / GIB,
        fp.total_hits * FOOTPRINT_HIT_BYTES / GIB,
        fp.loads.len(),
        if fp.streamed {
            format!(", {} in flight", fp.in_flight)
        } else {
            ", the whole run at once".to_string()
        },
    )
}

/// Hand `sink` each candidate's hit of one peak under a single-pass claim
/// (`extract.peak_claim`): its `claimants` are `(candidate, fragment, predicted intensity)`,
/// and `hit` is the peak's hit, given each claimant's fragment and share.
fn apply_claim(
    claim: PeakClaim,
    claimants: &[(u32, u16, f32)],
    hit: Hit,
    mut sink: impl FnMut(u32, Hit),
) {
    match claim {
        // The highest predicted intensity keeps the peak; the lowest id on a tie.
        PeakClaim::WinnerPredictedIntensity => {
            let mut best = 0usize;
            for i in 1..claimants.len() {
                let (a, b) = (claimants[i], claimants[best]);
                if a.2 > b.2 || (a.2 == b.2 && a.0 < b.0) {
                    best = i;
                }
            }
            let (cid, frag, _) = claimants[best];
            sink(cid, Hit { frag, ..hit });
        }
        PeakClaim::Proportional => {
            let sump: f32 = claimants.iter().map(|c| c.2.max(0.0)).sum();
            for &(cid, frag, pi) in claimants {
                let inten = if sump > 0.0 {
                    hit.inten * (pi.max(0.0) / sump)
                } else {
                    hit.inten / claimants.len() as f32
                };
                sink(cid, Hit { frag, inten, ..hit });
            }
        }
        // None (the co-elution claims take the two-pass path and never reach here).
        _ => {
            for &(cid, frag, _) in claimants {
                sink(cid, Hit { frag, ..hit });
            }
        }
    }
}

/// One probing task of the streamed accumulation: the scans of one window against the
/// candidates of one sub-range `[lo, hi)`.
#[derive(Clone, Copy)]
struct ProbeTask<'a> {
    ids: &'a [usize],
    scans: &'a [Ms2Scan],
    guard: Guard<'a>,
    mass_off: &'a MassOffset,
    cfg: &'a ExtractConfig,
    restrict: Option<&'a CandMask>,
    /// The whole-library bin geometry the index `run` is handed was built with.
    bins: &'a LogBins,
    lo: u32,
    hi: u32,
    /// Collect each peak's claimants before handing them out: needed by a per-peak claim
    /// only. Without one every match is pushed as the probe reports it, which reorders hits
    /// of DIFFERENT candidates within a peak only, and the stable grouping by candidate
    /// undoes that: a candidate is inside or in the pad for all its postings at one peak.
    per_peak: bool,
}

impl ProbeTask<'_> {
    /// Probe every peak of the task's scans through `ix` and return the task's hits grouped
    /// by candidate. Generic over the index so the production [`LocalIndex`] and the
    /// reference [`NarrowedProbe`] run the same code, monomorphised, with nothing but the
    /// index between them.
    fn run<I: BinnedProbe>(&self, ix: &mut I) -> HitStore {
        let ProbeTask {
            ids,
            scans,
            guard,
            mass_off,
            cfg,
            restrict,
            bins,
            lo,
            hi,
            per_peak,
        } = *self;
        // Flat `(cid, hit)` pairs in probe order, grouped by candidate at the end of
        // the task with a stable counting sort. The task-local `HashMap<u32,
        // Vec<Hit>>` this replaces was one of the two populations of medium heap
        // blocks that exhausted the mapping table.
        let mut flat_cid: Vec<u32> = Vec::new();
        let mut flat_hit: Vec<Hit> = Vec::new();
        let mut claimants: Vec<(u32, u16, f32)> = Vec::new();
        // The peak's candidates in a trace pad only (`Guard::pads`): empty without a pad.
        let mut trace_only: Vec<(u32, u16)> = Vec::new();
        // One scan's `(q_mz, bin)`, refilled per scan and reused. A few KB at 300-2000
        // peaks a scan, task-local, so it is not the per-window buffer that the comment in
        // `accumulate_groups` records as tried and reverted: nothing
        // is shared, nothing is filled before the pool starts, and no thread waits.
        //
        // It still pays, with exactly the same number of `ln()` calls the probe made
        // per peak, because a separate pass takes the `ln()` off the dependency chain
        // that the bin-cache load and then the posting loads hang from. Measured over
        // rayon at this task shape (`tests/bench_fragindex.rs` `bench_wall`, 32
        // threads, min of 9, two independent passes): -11.7 / -6.4% on the default
        // shape, -15.1 / -17.9% with smaller windows, -17.4 / -18.6% with one wide
        // window in the batch. Single thread, sorted production-shaped peaks
        // (`bench_probe`): -9.1 / -12.7 / -6.7% for a narrow / medium / wide
        // candidate window.
        //
        // It carries `q_mz` and not just the bin so `factor_at` still runs ONCE per
        // peak. That is free here and is not free for the caller: under
        // `search_seed.mass_cal_loess` the offset is a ~74-point grid and `factor_at`
        // is a binary search plus an interpolation, measured 8.3 ns/peak against
        // 0.725 for the scalar default, and a bin-only scratch (which recomputes
        // `q_mz` in the peak loop) turned that arm from -1.7% into +5.6%.
        let mut setup: Vec<(f64, u32)> = Vec::new();
        for &si in ids {
            let scan = &scans[si];
            // The 1/K0 the window test reads (`None` with the gate off or on a 3D scan), and
            // the 1/K0 each hit carries.
            let (gim, sim) = (guard.scan_im(scan), scan.im.as_deref());
            let rt = scan.rt_seconds;
            let hs = si as u32;
            setup.clear();
            setup.extend(scan.peaks.iter().map(|p| {
                let mz = p.mz as f64;
                let q = mz / mass_off.factor_at(mz);
                (q, bins.bin(q) as u32)
            }));
            for (j, (peak, &(q_mz, bin))) in scan.peaks.iter().zip(&setup).enumerate() {
                let pim = gim.map(|v| v[j]);
                let him = peak_hit_im(sim, j);
                let inten = peak.intensity;
                let obs_mz = peak.mz;
                if !per_peak {
                    // What `apply_claim` hands out without a claim, pushed as it is found.
                    ix.probe_binned(q_mz, bin, |cid, _pmz, _pint, frag| {
                        let c = cid as usize;
                        if !guard.admits(c, rt, pim) && !guard.pads(c, rt, pim) {
                            return;
                        }
                        if restrict.is_some_and(|s| !s.contains(cid)) {
                            return;
                        }
                        flat_cid.push(cid);
                        flat_hit.push(Hit {
                            scan: hs,
                            frag,
                            inten,
                            obs_mz,
                            im: him,
                        });
                    });
                    continue;
                }
                claimants.clear();
                trace_only.clear();
                ix.probe_binned(q_mz, bin, |cid, _pmz, pint, frag| {
                    let c = cid as usize;
                    let inside = guard.admits(c, rt, pim);
                    if !inside && !guard.pads(c, rt, pim) {
                        return;
                    }
                    // The allowlist is applied here, before the claim, exactly where the
                    // serial path applies it: a candidate outside the list neither
                    // collects hits nor competes for a shared peak.
                    if let Some(s) = restrict {
                        if !s.contains(cid) {
                            return;
                        }
                    }
                    if inside {
                        claimants.push((cid, frag, pint));
                    } else {
                        trace_only.push((cid, frag));
                    }
                });
                // Peaks in a trace pad only: full intensity, no claim.
                for &(cid, frag) in &trace_only {
                    flat_cid.push(cid);
                    flat_hit.push(Hit {
                        scan: hs,
                        frag,
                        inten,
                        obs_mz,
                        im: him,
                    });
                }
                if claimants.is_empty() {
                    continue;
                }
                let hit = Hit {
                    scan: hs,
                    frag: 0,
                    inten,
                    obs_mz,
                    im: him,
                };
                apply_claim(cfg.peak_claim, &claimants, hit, |cid, h| {
                    flat_cid.push(cid);
                    flat_hit.push(h);
                });
            }
        }
        let (cids, offs) = group_hits_by_candidate(lo, hi, &mut flat_cid, &mut flat_hit);
        drop(flat_cid);
        // Not shrunk: the buffer's doubling slack is the same slack the per-candidate
        // vectors carried, and `shrink_to_fit` here measured 2,520-2,560 MB of peak
        // RSS against 2,456-2,505 MB without it on the AIF fixture, i.e. its copy
        // costs more than the slack it returns.
        HitStore {
            cids,
            offs,
            hits: flat_hit,
        }
    }
}

/// How the probing tasks of the streamed accumulation reach the fragment index.
#[derive(Clone, Copy)]
enum TaskProbe<'a> {
    /// Each task builds a [`LocalIndex`] over its own candidate sub-range, binned with the
    /// whole library's geometry. The default, and the only production path.
    Local {
        lib: &'a Library,
        bins: &'a LogBins,
        tol_ppm: f64,
        stats: &'a LocalIndexStats,
    },
    /// Each task probes the global [`FragIndex`] through a [`WindowNarrow`]: the path this
    /// replaced, kept as the reference the local index is compared against.
    #[cfg(test)]
    Global(&'a FragIndex),
}

impl TaskProbe<'_> {
    fn bins(&self) -> &LogBins {
        match self {
            TaskProbe::Local { bins, .. } => bins,
            #[cfg(test)]
            TaskProbe::Global(idx) => idx.bins(),
        }
    }
}

/// What the task-local indexes of one extract cost, summed over every task: logged once
/// at the end of the accumulation.
#[derive(Default)]
struct LocalIndexStats {
    tasks: std::sync::atomic::AtomicU64,
    /// Indexes built: fewer than `tasks` where windows share a candidate range.
    builds: std::sync::atomic::AtomicU64,
    postings: std::sync::atomic::AtomicU64,
    largest_bytes: std::sync::atomic::AtomicUsize,
    /// Fragment-peak matches the tasks returned, which the footprint estimate predicts.
    hits: std::sync::atomic::AtomicU64,
}

/// The finished stores of one [`accumulate_groups`] call that were handed off but not yet
/// merged: queued in the channel, or parked in the consumer's map until their sub-range
/// completes. Measurement only; it changes nothing the stage does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct HitBacklog {
    /// Most capacity bytes waiting at once.
    high_water_bytes: usize,
    /// Capacity bytes of the largest single store.
    largest_store_bytes: usize,
}

impl HitBacklog {
    fn max(self, o: Self) -> Self {
        HitBacklog {
            high_water_bytes: self.high_water_bytes.max(o.high_water_bytes),
            largest_store_bytes: self.largest_store_bytes.max(o.largest_store_bytes),
        }
    }
}

impl LocalIndexStats {
    fn record(&self, ix: &LocalIndex) {
        use std::sync::atomic::Ordering::Relaxed;
        self.builds.fetch_add(1, Relaxed);
        self.postings.fetch_add(ix.len() as u64, Relaxed);
        self.largest_bytes.fetch_max(ix.heap_bytes(), Relaxed);
    }
}

/// The hit budget of one batch (`extract.hit_budget_gib`): the estimated matches of each of
/// its windows ([`window_loads`]), in batch order, and the matches it may hold at once.
#[derive(Clone, Copy)]
struct HitBudget<'a> {
    loads: &'a [f64],
    hits: f64,
}

/// Probe one batch of isolation windows and flush what each candidate sub-range finalises,
/// in ascending candidate order.
///
/// Two axes are cut. Across WINDOWS, because each scan belongs to exactly one of them. And
/// across a shared, GLOBAL grid of candidate sub-ranges, because a batch of `step` windows
/// on `t` threads leaves `t - step` threads idle whenever the batch is smaller than the
/// pool (measured at 4 in flight on 24 threads: 3.2-3.7 cores busy for the whole stage),
/// and because a candidate is final once every window of the batch has passed it, which is
/// a statement about a boundary all the windows share. Per-window sub-ranges would
/// parallelise just as well and could not be flushed.
///
/// That matters most exactly where the stage hurts. `window_groups` drops the windows that
/// select no candidate of the band, so a band of a 63-band grouped plan overlaps only 1-3
/// windows, the whole band is one batch, the flush bound is `u32::MAX` and nothing was ever
/// flushed early: the accumulator held the entire band. Cutting on the candidate axis makes
/// the flush unit a sub-range of it instead, at no extra probing, because the sub-ranges
/// are the tasks that already existed.
///
/// Order is the contract. A candidate is flushed only once every window that can reach it
/// has reported, its hits are gathered run by run in window order, and sub-ranges are
/// flushed in ascending index, so the per-candidate hit sequence and the ascending PSM row
/// order are exactly what the serial path produced. Chromatogram parquet row-group
/// boundaries can move, because the flush is now cut on sub-ranges rather than on the
/// batch; no row and no value moves with them.
///
/// Under a hit budget ([`HitBudget`]) a batch estimated past it is cut further: each
/// sub-range into pieces, the tasks into waves that fit the budget, each wave probed and
/// flushed before the next starts. A piece that does not close its sub-range flushes full
/// batches of [`CAND_CHUNK`] only, so the flush calls, and with them every byte of every
/// table, are those of the uncut batch (docs/09_extract.md, "Bounded hit memory").
///
/// Returns true when `flush` asked to stop (the chromatogram writer went away), and the
/// call's [`HitBacklog`].
#[allow(clippy::too_many_arguments)]
fn accumulate_groups(
    probe: TaskProbe<'_>,
    sibling_bands: usize,
    groups: &[WinGroup],
    scans: &[Ms2Scan],
    guard: Guard<'_>,
    mass_off: &MassOffset,
    cfg: &ExtractConfig,
    restrict: Option<&CandMask>,
    // First candidate a window of a LATER batch can still add hits to; nothing at or above
    // it may be flushed here.
    bound: u32,
    budget: Option<HitBudget<'_>>,
    acc: &mut HitAcc,
    chunk: &mut HitStore,
    flush: &mut FlushFn<'_>,
) -> (bool, HitBacklog) {
    if groups.is_empty() {
        return (false, HitBacklog::default());
    }
    // `current_num_threads()` is the whole pool, and under `groups.parallel` every band in
    // flight computes this independently: 24 bands each fanning out to twice the pool gave
    // thousands of live narrowed-bin caches (1-2 MB each) allocated in lockstep, which is
    // what a task's local index is now (4 bytes per occupied bin plus its postings). Divide
    // by the bands beside this one so the fan-out describes this band's share.
    let threads = (rayon::current_num_threads() / sibling_bands.max(1)).max(1);
    let tasks_per_window = (threads * 2).div_ceil(groups.len()).max(1);
    // The sub-range WIDTH is taken from the mean window span divided by
    // `tasks_per_window`, not from the global span divided by a task count, so each window
    // still splits into about `tasks_per_window` pieces and the batch still runs about
    // 2x threads of them -- the same parallelism as before, on a shared grid.
    let g_lo = groups.iter().map(|g| g.lo_cid).min().expect("non-empty");
    let g_hi = groups.iter().map(|g| g.hi_cid).max().expect("non-empty");
    let mean_span = groups
        .iter()
        .map(|g| (g.hi_cid - g.lo_cid) as usize)
        .sum::<usize>()
        / groups.len();
    // A per-peak claim compares all of a peak's claimants, so under one each window is one
    // task: cut into sub-ranges, each would take its own winner or normalise its own shares,
    // and the hits would follow the thread count.
    let per_peak = matches!(
        cfg.peak_claim,
        PeakClaim::WinnerPredictedIntensity | PeakClaim::Proportional
    );
    let width = if per_peak {
        (g_hi - g_lo).max(1) as u64
    } else {
        mean_span
            .div_ceil(tasks_per_window)
            .max(MIN_CANDIDATES_PER_TASK)
            .min(u32::MAX as usize) as u64
    };
    let n_sub = ((g_hi - g_lo) as u64).div_ceil(width).max(1) as usize;
    let sub_bounds = |k: usize| -> (u32, u32) {
        let hi = g_hi as u64;
        let s = (g_lo as u64 + k as u64 * width).min(hi);
        ((s) as u32, (s + width).min(hi) as u32)
    };
    // The estimated matches of a window's candidates `lo..hi`: its share of the window's
    // estimate, read as spread evenly over its candidates.
    let est = |gi: usize, lo: u32, hi: u32| -> f64 {
        let (g, load) = (&groups[gi], budget.map_or(0.0, |b| b.loads[gi]));
        load * (hi - lo) as f64 / (g.hi_cid - g.lo_cid).max(1) as f64
    };
    // The hit budget (`extract.hit_budget_gib`) binds only on a batch estimated past it;
    // every other batch is planned exactly as without one.
    let over = budget.filter(|b| b.loads.iter().sum::<f64>() > b.hits);
    // The flush units: the sub-ranges, each cut under the budget into pieces of about
    // `hits / (2 * threads)` estimated matches, so a wave of the budget still runs about
    // two tasks a thread. A per-peak claim is never cut (see `width`). `(lo, hi, last)`:
    // `last` closes its sub-range.
    let piece_hits = over.map(|b| (b.hits / (2 * threads) as f64).max(1.0));
    let mut units: Vec<(u32, u32, bool)> = Vec::with_capacity(n_sub);
    for k in 0..n_sub {
        let (s, e) = sub_bounds(k);
        let pieces = match piece_hits {
            Some(ph) if !per_peak => {
                let sub_est: f64 = (0..groups.len())
                    .map(|gi| {
                        let g = &groups[gi];
                        let (lo, hi) = (g.lo_cid.max(s), g.hi_cid.min(e));
                        if hi > lo {
                            est(gi, lo, hi)
                        } else {
                            0.0
                        }
                    })
                    .sum();
                ((sub_est / ph).ceil() as u64).clamp(1, (e - s).max(1) as u64)
            }
            _ => 1,
        };
        let cut = |p: u64| (s as u64 + (e - s) as u64 * p / pieces) as u32;
        for p in 0..pieces {
            units.push((cut(p), cut(p + 1), p + 1 == pieces));
        }
    }
    // One task per (unit, window) pair that actually intersects, unit-major so the pool
    // starts on the units that will be flushed first. `expected[u]` is how many windows
    // must report before unit `u` is final.
    //
    // A task's index is a function of its candidate range alone, and the mobility slots of a
    // diaPASEF window group share one m/z range, so 2-4 tasks would build the same index and
    // hold it at once. Each distinct range of a unit gets one slot instead (the last element
    // of a task): the first task to reach it builds the index, the others probe the same one,
    // and the last to finish drops it, in whichever wave that is.
    let mut tasks: Vec<(usize, usize, u32, u32, usize)> = Vec::new();
    let mut task_est: Vec<f64> = Vec::new();
    let mut slot_ranges: Vec<(u32, u32)> = Vec::new();
    let mut slot_users: Vec<usize> = Vec::new();
    let mut expected: Vec<usize> = vec![0; units.len()];
    for (u, exp) in expected.iter_mut().enumerate() {
        let (s, e, _) = units[u];
        let first_slot = slot_ranges.len();
        for (gi, g) in groups.iter().enumerate() {
            let (lo, hi) = (g.lo_cid.max(s), g.hi_cid.min(e));
            if hi > lo {
                let slot = match slot_ranges[first_slot..]
                    .iter()
                    .position(|&r| r == (lo, hi))
                {
                    Some(i) => first_slot + i,
                    None => {
                        slot_ranges.push((lo, hi));
                        slot_users.push(0);
                        slot_ranges.len() - 1
                    }
                };
                slot_users[slot] += 1;
                tasks.push((u, gi, lo, hi, slot));
                task_est.push(est(gi, lo, hi));
                *exp += 1;
            }
        }
    }
    // The waves: consecutive tasks whose estimates fit the budget (at least one task each),
    // each probed and flushed before the next starts. Without the budget, one wave.
    let mut waves: Vec<std::ops::Range<usize>> = Vec::new();
    match over {
        None => waves.push(0..tasks.len()),
        Some(b) => {
            let (mut start, mut sum) = (0usize, 0.0f64);
            for (i, &t) in task_est.iter().enumerate() {
                if i > start && sum + t > b.hits {
                    waves.push(start..i);
                    (start, sum) = (i, 0.0);
                }
                sum += t;
            }
            waves.push(start..tasks.len());
            info!(
                estimated_hits = task_est.iter().sum::<f64>().round() as u64,
                budget_hits = b.hits.round() as u64,
                sub_ranges = n_sub,
                pieces = units.len(),
                waves = waves.len(),
                "extract: batch cut to the hit budget"
            );
        }
    }
    // (index, tasks still to probe it)
    type Slot = std::sync::Mutex<(Option<std::sync::Arc<LocalIndex>>, usize)>;
    let slots: Vec<Slot> = slot_users
        .into_iter()
        .map(|n| std::sync::Mutex::new((None, n)))
        .collect();
    // Note on the per-peak setup `(peak.mz / mass_off.factor_at(peak.mz), bin_of(q_mz))`:
    // the tasks of one window each recompute it for every peak of the window, so a window
    // split into `t` tasks computes it `t` times. Hoisting it into a PER-WINDOW buffer,
    // shared by those tasks, has now been tried twice and reverted twice.
    //
    // The m/z half was reverted first: 8 B/peak, +200 MB of peak RSS on the AIF fixture
    // (317 MB with the whole run in one batch), no measurable time.
    //
    // The `ln()` bin half was reverted in the same place for a different reason. The
    // buffer has to be filled before the pool starts, so it converts per-task work that
    // was SPREAD ACROSS THE POOL into serial work on one thread, and the default shape
    // does not have enough tasks per window to pay that back: `tasks_per_window` is
    // `(2 * threads).div_ceil(groups.len())`, which is 4 at 32 threads and the default
    // 16 windows in flight, so the fill costs one pass per peak to save three thirty-
    // seconds of one; break-even needs `tasks_per_window >= threads`, i.e. a batch of one
    // or two windows. Measured on `tests/bench_fragindex.rs` `bench_wall`, which runs this
    // task shape over rayon (32 threads, min of 9, two independent passes): against the
    // in-probe baseline the serial fill is +8.5 / +22.1% on the default shape and
    // +38.9 / +30.0% with smaller windows (1-2 tasks each), where the scratch below is
    // -11.7 / -6.4% and -15.1 / -17.9%. Only a batch of one wide window pays the fill
    // back (-23.7 / -19.0%, against the scratch's -17.4 / -18.6%). A fill spread over the
    // POOL removes the regression and is still not worth it: against the scratch it is
    // -5.6 / -2.3% on the default shape and +5.7 / +3.2% -- a loss -- on the second, for
    // 4 B/peak of every window in flight, about half of what got the m/z hoist reverted,
    // in extract, the tallest stage.
    //
    // End to end, `mumdia extract` on the AIF run (152 windows, 1.69M candidates,
    // 465,806 scans, 32 threads, three binaries interleaved over ~24 reps each, timing
    // the accumulation phase alone): against the in-probe baseline's 3,274 ms min /
    // 3,360 mean-of-3-fastest / 4,233 median, the serial-fill buffer is +14.0 / +13.2 /
    // +9.3% and the scratch below -0.3 / -1.9 / -4.5%. The regression is the size the
    // model predicts: one serial pass over the in-flight peaks, 39.6M x 5.4 ns = 430 ms
    // of a 3.3 s phase. Byte-identical artifacts in all 69 runs. See docs/09_extract.md.

    //
    // The memory-cheap version of that hoist -- writing the corrected value back into
    // `scan.peaks` instead of into a side buffer -- is now FORBIDDEN, not merely
    // unmeasured. Under `groups.window_groups > 1` the scans are one buffer lent to every
    // band (`ExtractParams::scans`), and a band that applied its own `MassOffset` to it
    // (as the removed `groups.calibration = per_group` did) would bake band g00's factor
    // into the peaks band g01 reads. The borrow checker stops it today, because `scans` arrives as
    // a shared slice; do not reach for `&mut` to get around that.
    // Capacity bytes handed off and not yet merged (`HitBacklog`): added by the worker before
    // it sends, taken off when the consumer moves the store into the accumulator.
    let waiting = std::sync::atomic::AtomicUsize::new(0);
    let waiting_max = std::sync::atomic::AtomicUsize::new(0);
    let largest_store = std::sync::atomic::AtomicUsize::new(0);
    let (waiting, waiting_max, largest_store) = (&waiting, &waiting_max, &largest_store);
    let stopped = {
        let probe_range = |gi: usize, lo: u32, hi: u32, slot: usize| -> HitStore {
            let task = ProbeTask {
                ids: &groups[gi].scans,
                scans,
                guard,
                mass_off,
                cfg,
                restrict,
                bins: probe.bins(),
                lo,
                hi,
                per_peak,
            };
            match probe {
                // The task indexes its own sub-range: the postings the narrowed global
                // index would have handed it, in the same order, and nothing else.
                TaskProbe::Local {
                    lib,
                    bins,
                    tol_ppm,
                    stats,
                } => {
                    let ix = {
                        let mut s = slots[slot].lock().expect("index slot");
                        match &s.0 {
                            Some(ix) => ix.clone(),
                            None => {
                                let ix = std::sync::Arc::new(LocalIndex::build(
                                    lib, bins, tol_ppm, lo, hi, per_peak,
                                ));
                                stats.record(&ix);
                                s.0 = Some(ix.clone());
                                ix
                            }
                        }
                    };
                    stats
                        .tasks
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let store = task.run(&mut &*ix);
                    {
                        let mut s = slots[slot].lock().expect("index slot");
                        s.1 -= 1;
                        if s.1 == 0 {
                            s.0 = None;
                        }
                    }
                    stats.hits.fetch_add(
                        store.hits.len() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    store
                }
                #[cfg(test)]
                TaskProbe::Global(idx) => task.run(&mut NarrowedProbe {
                    idx,
                    nw: idx.window_narrow(lo, hi),
                }),
            }
        };
        let probe_range = &probe_range;
        // Stores wait here, keyed by `(unit, window)`, until their whole unit has reported.
        // `next_u` is the lowest unit not yet flushed, so the map's first keys are always
        // that unit's.
        let mut pending: std::collections::BTreeMap<(usize, usize), HitStore> =
            std::collections::BTreeMap::new();
        let mut arrived: Vec<usize> = vec![0; units.len()];
        let mut next_u = 0usize;
        let mut stopped = false;
        for wave in waves {
            if stopped {
                break;
            }
            let wave_tasks = &tasks[wave];
            let n = wave_tasks.len();
            // `None` from a task that panicked.
            let (tx, rx) = std::sync::mpsc::channel::<(usize, usize, Option<HitStore>)>();
            let (pending, arrived, next_u, stopped) =
                (&mut pending, &mut arrived, &mut next_u, &mut stopped);
            let (acc, chunk, flush) = (&mut *acc, &mut *chunk, &mut *flush);
            let (units, expected) = (&units, &expected);
            // `move`: the receiver is Send but not Sync, so it has to be owned by the scope
            // closure (the consumer) rather than borrowed into it.
            rayon::scope(move |sc| {
                // The workers run under rayon; this thread is the single consumer. A task is
                // released only once its unit is fewer than `lookahead` past the lowest one
                // not yet merged (`release`), because a store waits for every unit below it:
                // released all at once, a diaPASEF batch held every store of the batch at the
                // same time (`HitBacklog`). The tasks, their stores and the merge below are
                // what they were; only when a task starts moves.
                let lookahead = threads;
                let mut tx = Some(tx);
                let mut cursor = 0usize;
                // `received`: stores taken so far. With none outstanding the next task goes
                // whatever its unit, so a run of units no window reaches cannot stall.
                let mut release = |upto: usize, received: usize| {
                    let upto = match wave_tasks.get(cursor) {
                        Some(t) if cursor == received => upto.max(t.0 + lookahead),
                        _ => upto,
                    };
                    while cursor < n && wave_tasks[cursor].0 < upto {
                        let (u, gi, lo, hi, slot) = wave_tasks[cursor];
                        let tx = tx.clone().expect("the sender lives until the last release");
                        sc.spawn(move |_| {
                            use std::sync::atomic::Ordering::Relaxed;
                            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                probe_range(gi, lo, hi, slot)
                            }));
                            // A closed receiver only happens if the consumer panicked.
                            match r {
                                Ok(store) => {
                                    let b = store.capacity_bytes();
                                    largest_store.fetch_max(b, Relaxed);
                                    waiting_max
                                        .fetch_max(waiting.fetch_add(b, Relaxed) + b, Relaxed);
                                    let _ = tx.send((u, gi, Some(store)));
                                }
                                // Tell the consumer, which would otherwise wait forever.
                                Err(e) => {
                                    let _ = tx.send((u, gi, None));
                                    std::panic::resume_unwind(e);
                                }
                            }
                        });
                        cursor += 1;
                    }
                    if cursor == n {
                        tx = None;
                    }
                };
                release(*next_u + lookahead, 0);
                for received in 1..=n {
                    let (u, gi, store) = recv_participating(&rx);
                    let store = store.expect("a probing task panicked");
                    arrived[u] += 1;
                    pending.insert((u, gi), store);
                    while *next_u < units.len() && arrived[*next_u] == expected[*next_u] {
                        let mut runs = std::mem::take(&mut acc.runs);
                        for _ in 0..expected[*next_u] {
                            let key = *pending.keys().next().expect("the unit is complete");
                            debug_assert_eq!(key.0, *next_u);
                            let store = pending.remove(&key).expect("key came from the map");
                            waiting.fetch_sub(
                                store.capacity_bytes(),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            // One run per window, appended in window order, after whatever
                            // earlier windows already left in the accumulator.
                            runs.push(HitRun::new(vec![store]));
                        }
                        // Everything this unit owns is final, except what a later batch can
                        // still reach. A piece that does not close its sub-range flushes
                        // full batches only, so the batches are the sub-range's.
                        let (_, hi, last) = units[*next_u];
                        if !*stopped
                            && flush_below(
                                &mut runs,
                                hi.min(bound),
                                CAND_CHUNK,
                                !last,
                                true,
                                chunk,
                                flush,
                            )
                        {
                            *stopped = true;
                        }
                        acc.runs = runs;
                        acc.compact();
                        *next_u += 1;
                    }
                    release(*next_u + lookahead, received);
                }
            });
        }
        debug_assert!(stopped || (pending.is_empty() && next_u == units.len()));
        stopped
    };
    use std::sync::atomic::Ordering::Relaxed;
    debug_assert_eq!(waiting.load(Relaxed), 0, "every store was merged");
    (
        stopped,
        HitBacklog {
            high_water_bytes: waiting_max.load(Relaxed),
            largest_store_bytes: largest_store.load(Relaxed),
        },
    )
}

/// Isolation windows probed before the driver flushes the candidates that are now final.
/// It is neither the unit of parallelism nor, since the sub-range flush, the unit of
/// memory: each window is probed in parallel over a shared grid of candidate sub-ranges,
/// and `accumulate_groups` flushes a sub-range as soon as every window of the batch has
/// passed it, so the accumulator holds a sub-range of the batch rather than the batch.
/// The batch still bounds how much of the precursor axis is open at once, because a
/// candidate is not final until the last window that can reach it has run. Measured on the
/// HYE benchmark at 32 threads before either change (docs/27 section 3.10): 32 in flight
/// 24.65 GiB / 5:00, 16 in flight 16.57 GiB / 5:04, 8 in flight 12.31 GiB / 5:26,
/// identical output throughout.
const DEFAULT_MAX_WINDOWS_IN_FLIGHT: usize = 16;

/// The default number of windows in flight on spectra with ion mobility (diaPASEF). Such a
/// run has few window groups (24 on the ProteoBench HYE runs), each matched against dense
/// spectra, so 16 in flight kept two thirds of a run's fragment-peak matches resident.
/// Measured on one 60 min HYE diaPASEF run at 20 threads, standalone: 16 in flight
/// 45.1 GiB, 8 31.9 GiB, 4 21.4 GiB, with identical accepted candidates and chromatogram
/// rows, and 4 the fastest (154 s against 194 s at 8); on the six-run experiment the peak
/// fell from 181 to 94 GiB at bit-identical identifications and 50 against 51 minutes.
const DEFAULT_MAX_WINDOWS_IN_FLIGHT_IM: usize = 4;

/// Fewest candidates a probing task takes: below this the per-task narrowed bin cache (one
/// entry per fragment bin) costs more than the posting-list work it divides.
const MIN_CANDIDATES_PER_TASK: usize = 4096;

/// The diaPASEF gate's default threshold on spectra that carry 1/K0
/// (`extract.gate_support_min` unset; docs/35_diapasef.md section 16).
const DEFAULT_GATE_SUPPORT_MIN_IM: f64 = 0.845;

/// `extract.gate_support_min`, or its default: [`DEFAULT_GATE_SUPPORT_MIN_IM`] on spectra that
/// carry 1/K0, off (0) otherwise. The gate is defined on the window-mean score, so under any
/// other `gate_mode` it is off whatever the setting, and the report does not name it.
fn support_gate_min(cfg: &ExtractConfig, has_im: bool) -> f64 {
    if !matches!(cfg.gate_mode, GateMode::WindowMean) {
        return 0.0;
    }
    cfg.gate_support_min.unwrap_or(if has_im {
        DEFAULT_GATE_SUPPORT_MIN_IM
    } else {
        0.0
    })
}

/// `extract.windows_in_flight`, or its default: the rayon thread count capped at 16, and
/// at [`DEFAULT_MAX_WINDOWS_IN_FLIGHT_IM`] on spectra that carry 1/K0, halved when the RT
/// windows are the library-range fallback of a run without anchors (`library_fallback`,
/// `RtWindows::library_fallback`). Those windows span half the gradient, and the matches
/// of a whole batch are held at once (126 against 74 GiB at 4 and 2 on single-cell
/// diaPASEF, docs/08 section 4i); the batch only bounds memory, so the output is the same
/// at any setting. An explicit value is kept.
fn groups_in_flight(cfg: &ExtractConfig, has_im: bool, library_fallback: bool) -> usize {
    let cap = if has_im {
        DEFAULT_MAX_WINDOWS_IN_FLIGHT_IM
    } else {
        DEFAULT_MAX_WINDOWS_IN_FLIGHT
    };
    cfg.windows_in_flight
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            let n = rayon::current_num_threads().min(cap);
            if library_fallback {
                n / 2
            } else {
                n
            }
        })
        .max(1)
}

/// Parallel two-pass co-elution peak-claim. Each isolation-window group is
/// processed independently (a candidate's precursor m/z places it in one window,
/// and a peak's claimants come only from that window via `candidate_range`), so
/// both the base accumulation (pass 1, for elution profiles) and the arbitration
/// (pass 2) fan out across the ~150 windows. Returns the (possibly reassigned)
/// accumulation and per-candidate (won, lost) contested intensity. Mirrors the
/// serial two-pass exactly, window-partitioned; merge is disjoint across windows
/// (extend/sum is overlap-safe if windows ever overlap in m/z). `groups` are the run's
/// [`window_groups`].
#[allow(clippy::too_many_arguments)]
fn extract_twopass_windows(
    idx: Option<&FragIndex>,
    lib: &Library,
    scans: &[Ms2Scan],
    groups: &[WinGroup],
    guard: Guard<'_>,
    rt_cal: &[f64],
    ms1_scans: &[Ms1Scan],
    ms1_rts: &[f64],
    mass_off: &MassOffset,
    frag_tol: f64,
    cfg: &ExtractConfig,
    restrict: Option<&CandMask>,
    reassign: bool,
    claim_margin: f32,
) -> (HashMap<u32, Vec<Hit>>, HashMap<u32, Contested>) {
    let pr = Prober {
        fidx: idx,
        lib,
        frag_tol,
    };

    type Part = (Vec<(u32, Vec<Hit>)>, Vec<(u32, Contested)>);
    let partials: Vec<Part> = groups
        .par_iter()
        .map(|g| {
            let (ids, lo, hi) = (&g.scans, g.lo_cid, g.hi_cid);
            let mut claimants: Vec<(u32, u16, f32)> = Vec::new();
            // `(lo, hi)` is fixed for this whole isolation window and both passes
            // reprobe the same bins across every scan of it, so narrow each bin once.
            let mut nw = idx.map(|i| i.window_narrow(lo, hi));
            // PASS 1: base accumulation (full peak intensity) for elution profiles.
            let mut acc1: HashMap<u32, Vec<Hit>> = HashMap::new();
            for &si in ids {
                let scan = &scans[si];
                let sim = scan.im.as_deref();
                let hs = si as u32;
                for (j, peak) in scan.peaks.iter().enumerate() {
                    let him = peak_hit_im(sim, j);
                    let inten = peak.intensity;
                    let obs_mz = peak.mz;
                    let q_mz = obs_mz as f64 / mass_off.factor_at(obs_mz as f64);
                    claimants.clear();
                    {
                        let mut push = |cid: u32, frag: u16, pi: f32| {
                            if guard.claims(restrict, cid, scan, j) {
                                claimants.push((cid, frag, pi));
                            }
                        };
                        pr.probe(nw.as_mut(), q_mz, lo, hi, &mut push);
                    }
                    for &(cid, frag, _) in &claimants {
                        acc1.entry(cid).or_default().push(Hit {
                            scan: hs,
                            frag,
                            inten,
                            obs_mz,
                            im: him,
                        });
                    }
                }
            }
            let mut profile: HashMap<u32, HashMap<u64, f32>> = HashMap::new();
            for (cid, hits) in &acc1 {
                let m = profile.entry(*cid).or_default();
                for h in hits {
                    *m.entry(hit_rt(scans, h).to_bits()).or_insert(0.0) += h.inten;
                }
            }
            // S2 uniqueness-seeded EM: re-seed each candidate's elution profile from its
            // cue-weighted APPORTIONED intensity (not the full peak) for a fixed number of
            // iterations, so a borrowing candidate's profile is no longer inflated by the
            // peaks it borrows. A single-claimant (uncontested) peak contributes its full
            // intensity every iteration -> an immovable anchor. Deterministic (fixed N,
            // ordered f32 reductions). Only under CoelutionMultiCue; 0 iters = no-op.
            let em_iters = if matches!(cfg.peak_claim, PeakClaim::CoelutionMultiCue) {
                cfg.claim_cues.apportion_em_iters
            } else {
                0
            };
            for _ in 0..em_iters {
                let mut next: HashMap<u32, HashMap<u64, f32>> = HashMap::new();
                for &si in ids {
                    let scan = &scans[si];
                    let rt = scan.rt_seconds;
                    let rtb = rt.to_bits();
                    for (j, peak) in scan.peaks.iter().enumerate() {
                        let inten = peak.intensity;
                        let obs_mz = peak.mz as f64;
                        let q_mz = obs_mz / mass_off.factor_at(obs_mz);
                        claimants.clear();
                        {
                            let mut push = |cid: u32, frag: u16, pi: f32| {
                                if guard.claims(restrict, cid, scan, j) {
                                    claimants.push((cid, frag, pi));
                                }
                            };
                            pr.probe(nw.as_mut(), q_mz, lo, hi, &mut push);
                        }
                        if claimants.is_empty() {
                            continue;
                        }
                        let weights: Vec<f32> = claimants
                            .iter()
                            .map(|&(cid, frag, _)| {
                                let h = profile
                                    .get(&cid)
                                    .and_then(|m| m.get(&rtb))
                                    .copied()
                                    .unwrap_or(0.0);
                                if h > 0.0 {
                                    h * claim_cue_multiplier(
                                        cfg, lib, cid, frag, obs_mz, rt, rt_cal, ms1_scans, ms1_rts,
                                    )
                                } else {
                                    h
                                }
                            })
                            .collect();
                        let sum_w: f32 = weights.iter().copied().sum();
                        for (i, &(cid, _, _)) in claimants.iter().enumerate() {
                            let share = if sum_w > 0.0 {
                                inten * (weights[i] / sum_w)
                            } else {
                                inten / claimants.len() as f32
                            };
                            *next.entry(cid).or_default().entry(rtb).or_insert(0.0) += share;
                        }
                    }
                }
                profile = next;
            }
            // PASS 2: arbitrate each shared peak by which claimant is most eluting.
            let mut acc2: HashMap<u32, Vec<Hit>> = HashMap::new();
            let mut contested: HashMap<u32, Contested> = HashMap::new();
            let demix_mode = matches!(cfg.peak_claim, PeakClaim::CoelutionDemix);
            let shadow_mode = matches!(cfg.peak_claim, PeakClaim::CoelutionShadow);
            let demix_stride = cfg.demix_scan_stride.max(1);
            let mut demix_abund: BTreeMap<u32, f64> = BTreeMap::new();
            let mut demix_scratch = crate::solve::NnlsScratch::new();
            let mut demix_ctr = 0usize;
            for &si in ids {
                let scan = &scans[si];
                let sim = scan.im.as_deref();
                let rt = scan.rt_seconds;
                let rtb = rt.to_bits();
                let hs = si as u32;
                // Spectrum-centric demix redistribution (CoelutionDemix): solve one NNLS
                // over this scan's co-isolated candidate x fragment matrix and split each
                // shared peak by beta_c * D[peak,c] (smooth joint deconvolution) rather than
                // the per-peak profile-height arbitration below.
                if demix_mode {
                    let mut cand: std::collections::BTreeSet<u32> =
                        std::collections::BTreeSet::new();
                    let mut prows: Vec<DemixRow> = Vec::new();
                    for (j, peak) in scan.peaks.iter().enumerate() {
                        let him = peak_hit_im(sim, j);
                        let obs_mz = peak.mz as f64;
                        let q_mz = obs_mz / mass_off.factor_at(obs_mz);
                        claimants.clear();
                        {
                            let mut push = |cid: u32, frag: u16, pi: f32| {
                                if guard.claims(restrict, cid, scan, j) {
                                    claimants.push((cid, frag, pi));
                                }
                            };
                            pr.probe(nw.as_mut(), q_mz, lo, hi, &mut push);
                        }
                        if claimants.is_empty() {
                            continue;
                        }
                        // At most `demix_max_candidates` columns, as in the features' solve
                        // (`demix_solve_scan`): a claimant past the cap gets no abundance.
                        for &(cid, _, _) in &claimants {
                            if cand.len() < cfg.demix_max_candidates || cand.contains(&cid) {
                                cand.insert(cid);
                            }
                        }
                        prows.push((peak.intensity, peak.mz, claimants.clone(), him));
                    }
                    if prows.is_empty() {
                        continue;
                    }
                    // Solve the NNLS every `demix_stride` scans or whenever a new candidate
                    // enters the co-isolated set; reuse the stored abundances otherwise. The
                    // abundances change slowly across a few scans (elution is gradual), while
                    // each scan's own peaks + predicted intensities still drive the split.
                    let new_cand = cand.iter().any(|c| !demix_abund.contains_key(c));
                    if demix_abund.is_empty() || demix_ctr.is_multiple_of(demix_stride) || new_cand
                    {
                        let cols: Vec<u32> = cand.iter().copied().collect();
                        let n = cols.len();
                        let col_of: BTreeMap<u32, usize> =
                            cols.iter().enumerate().map(|(i, &c)| (c, i)).collect();
                        let m = prows.len();
                        let mut amat = vec![0.0f64; m * n];
                        let mut yv = vec![0.0f64; m];
                        for (r, (obs, _, cl, _)) in prows.iter().enumerate() {
                            yv[r] = *obs as f64;
                            for &(cid, _, pi) in cl {
                                let Some(&col) = col_of.get(&cid) else {
                                    continue;
                                };
                                let cell = &mut amat[r * n + col];
                                if (pi as f64) > *cell {
                                    *cell = pi as f64;
                                }
                            }
                        }
                        let beta = crate::solve::nnls_with(
                            &mut demix_scratch,
                            &amat,
                            m,
                            n,
                            &yv,
                            cfg.demix_lambda.max(1e-9),
                            200 * n.max(1),
                        );
                        demix_abund.clear();
                        for (&c, &col) in &col_of {
                            demix_abund.insert(c, beta[col]);
                        }
                    }
                    demix_ctr += 1;
                    // Apportion each peak by abundance_c * predicted_c (the joint split).
                    for (obs, obs_mz, cl, him) in &prows {
                        let mut denom = 0.0f64;
                        let mut winner = cl[0].0;
                        let mut best_bd = f64::NEG_INFINITY;
                        for &(cid, _, pi) in cl {
                            let bd = demix_abund.get(&cid).copied().unwrap_or(0.0) * pi as f64;
                            denom += bd;
                            if bd > best_bd || (bd == best_bd && cid < winner) {
                                best_bd = bd;
                                winner = cid;
                            }
                        }
                        for &(cid, frag, pi) in cl {
                            let bd = demix_abund.get(&cid).copied().unwrap_or(0.0) * pi as f64;
                            let share = if denom > 0.0 {
                                *obs as f64 * (bd / denom)
                            } else {
                                *obs as f64 / cl.len() as f64
                            };
                            let e = contested.entry(cid).or_default();
                            e.apportioned += share;
                            if cid == winner {
                                e.won += *obs as f64;
                                e.n_won += 1;
                            } else {
                                e.lost += *obs as f64;
                                e.n_lost += 1;
                            }
                            acc2.entry(cid).or_default().push(Hit {
                                scan: hs,
                                frag,
                                inten: share as f32,
                                obs_mz: *obs_mz,
                                im: *him,
                            });
                        }
                    }
                    continue;
                }
                if shadow_mode {
                    // Shadow subtraction: estimate each candidate's abundance from its UNIQUE
                    // channels, then clean every candidate's channels by subtracting the other
                    // claimants' estimated contributions. No solve; several real co-eluters can
                    // both keep signal at a shared peak.
                    let mut prows: Vec<DemixRow> = Vec::new();
                    for (j, peak) in scan.peaks.iter().enumerate() {
                        let him = peak_hit_im(sim, j);
                        let obs_mz = peak.mz as f64;
                        let q_mz = obs_mz / mass_off.factor_at(obs_mz);
                        claimants.clear();
                        {
                            let mut push = |cid: u32, frag: u16, pi: f32| {
                                if guard.claims(restrict, cid, scan, j) {
                                    claimants.push((cid, frag, pi));
                                }
                            };
                            pr.probe(nw.as_mut(), q_mz, lo, hi, &mut push);
                        }
                        if claimants.is_empty() {
                            continue;
                        }
                        prows.push((peak.intensity, peak.mz, claimants.clone(), him));
                    }
                    if prows.is_empty() {
                        continue;
                    }
                    // Per-candidate abundance from unique (single-claimant) channels, median of
                    // observed/predicted. Deterministic (sorted cid, median of sorted ratios).
                    let mut uniq: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
                    for (obs, _, cl, _) in &prows {
                        if cl.len() == 1 {
                            let (cid, _, pi) = cl[0];
                            if pi > 0.0 {
                                uniq.entry(cid).or_default().push(*obs as f64 / pi as f64);
                            }
                        }
                    }
                    let mut a_p: BTreeMap<u32, f64> = BTreeMap::new();
                    for (cid, mut v) in uniq {
                        v.sort_by(|x, z| x.total_cmp(z));
                        a_p.insert(cid, v[v.len() / 2]);
                    }
                    for (obs, obs_mz, cl, him) in &prows {
                        for &(cid, frag, _) in cl {
                            let mut sub = 0.0f64;
                            for &(pj, _, pij) in cl {
                                if pj != cid {
                                    sub += a_p.get(&pj).copied().unwrap_or(0.0) * pij as f64;
                                }
                            }
                            let cleaned = (*obs as f64 - sub).max(0.0);
                            let e = contested.entry(cid).or_default();
                            e.apportioned += cleaned;
                            if cleaned >= 0.5 * *obs as f64 {
                                e.won += *obs as f64;
                                e.n_won += 1;
                            } else {
                                e.lost += *obs as f64;
                                e.n_lost += 1;
                            }
                            acc2.entry(cid).or_default().push(Hit {
                                scan: hs,
                                frag,
                                inten: cleaned as f32,
                                obs_mz: *obs_mz,
                                im: *him,
                            });
                        }
                    }
                    continue;
                }
                for (j, peak) in scan.peaks.iter().enumerate() {
                    let him = peak_hit_im(sim, j);
                    let inten = peak.intensity;
                    let obs_mz = peak.mz as f64;
                    let hit_mz = peak.mz;
                    let q_mz = obs_mz / mass_off.factor_at(obs_mz);
                    claimants.clear();
                    {
                        let mut push = |cid: u32, frag: u16, pi: f32| {
                            if guard.claims(restrict, cid, scan, j) {
                                claimants.push((cid, frag, pi));
                            }
                        };
                        pr.probe(nw.as_mut(), q_mz, lo, hi, &mut push);
                    }
                    if claimants.is_empty() {
                        continue;
                    }
                    let ph = |cid: u32| -> f32 {
                        profile
                            .get(&cid)
                            .and_then(|m| m.get(&rtb))
                            .copied()
                            .unwrap_or(0.0)
                    };
                    // Modular per-claimant competition weight (fragment-competition
                    // framework): the elution profile height, optionally multiplied by
                    // the composable ClaimCues under CoelutionMultiCue. For every other
                    // method the cue is 1.0, so `weights` reduces EXACTLY to `ph` and the
                    // arbitration below is bit-identical to the profile-height version.
                    let multicue = matches!(cfg.peak_claim, PeakClaim::CoelutionMultiCue);
                    let weights: Vec<f32> = claimants
                        .iter()
                        .map(|&(cid, frag, _pi)| {
                            let h = ph(cid);
                            if multicue && h > 0.0 {
                                h * claim_cue_multiplier(
                                    cfg, lib, cid, frag, obs_mz, rt, rt_cal, ms1_scans, ms1_rts,
                                )
                            } else {
                                h
                            }
                        })
                        .collect();
                    let mut best = 0usize;
                    for i in 1..claimants.len() {
                        let (ci, _, pii) = claimants[i];
                        let (cb, _, pib) = claimants[best];
                        let (wi, wb) = (weights[i], weights[best]);
                        if wi > wb || (wi == wb && (pii > pib || (pii == pib && ci < cb))) {
                            best = i;
                        }
                    }
                    let win = claimants[best].0;
                    let sum_w: f32 = weights.iter().copied().sum();
                    let top_w = weights[best];
                    let second_w = claimants
                        .iter()
                        .enumerate()
                        .filter(|&(_, c)| c.0 != win)
                        .map(|(i, _)| weights[i])
                        .fold(0.0f32, f32::max);
                    let dominant =
                        top_w > 0.0 && (second_w <= 0.0 || top_w >= claim_margin * second_w);
                    for (i, &(cid, frag, _pi)) in claimants.iter().enumerate() {
                        let e = contested.entry(cid).or_default();
                        // Weight-proportional share (retained intensity under a
                        // proportional split), tracked for every claimant.
                        let share = if sum_w > 0.0 {
                            inten * (weights[i] / sum_w)
                        } else {
                            inten / claimants.len() as f32
                        };
                        e.apportioned += share as f64;
                        if cid == win {
                            e.won += inten as f64;
                            e.n_won += 1;
                        } else {
                            e.lost += inten as f64;
                            e.n_lost += 1;
                        }
                        if reassign {
                            match cfg.peak_claim {
                                // Destructive MultiCue: winner-take-all on the composite
                                // cue weight (only the best-cue-weighted claimant keeps
                                // the peak). CoelutionWinner is the same rule on the plain
                                // profile height.
                                PeakClaim::CoelutionWinner | PeakClaim::CoelutionMultiCue => {
                                    if cid == win {
                                        acc2.entry(cid).or_default().push(Hit {
                                            scan: hs,
                                            frag,
                                            inten,
                                            obs_mz: hit_mz,
                                            im: him,
                                        });
                                    }
                                }
                                PeakClaim::CoelutionProportional => {
                                    acc2.entry(cid).or_default().push(Hit {
                                        scan: hs,
                                        frag,
                                        inten: share,
                                        obs_mz: hit_mz,
                                        im: him,
                                    });
                                }
                                PeakClaim::CoelutionWinnerMargin if !dominant || cid == win => {
                                    acc2.entry(cid).or_default().push(Hit {
                                        scan: hs,
                                        frag,
                                        inten,
                                        obs_mz: hit_mz,
                                        im: him,
                                    });
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            let out_acc = if reassign { acc2 } else { acc1 };
            (
                out_acc.into_iter().collect(),
                contested.into_iter().collect(),
            )
        })
        .collect();

    let mut acc: HashMap<u32, Vec<Hit>> = HashMap::new();
    let mut contested: HashMap<u32, Contested> = HashMap::new();
    for (a, c) in partials {
        for (cid, hits) in a {
            acc.entry(cid).or_default().extend(hits);
        }
        for (cid, s) in c {
            let e = contested.entry(cid).or_default();
            e.won += s.won;
            e.lost += s.lost;
            e.n_won += s.n_won;
            e.n_lost += s.n_lost;
            e.apportioned += s.apportioned;
        }
    }
    (acc, contested)
}

/// Decode the spectra the caller did not lend: `(ms2, ms1)`, each `None` when the lent
/// buffer is used instead.
///
/// An empty lent slice is never believed over a named path. A caller that lends
/// `SharedScans { ms2, ms1: Some(&[]) }` while still passing `ms1: Some(path)` would
/// otherwise lose every MS1 feature and every MS1 chromatogram row with no error and no
/// warning, because both are guarded on `!ms1_scans.is_empty()` and simply write nothing.
/// Decoding the named artifact instead costs nothing when the run really has no MS1 rows
/// (the decode is then empty too) and makes the silent version impossible. A lent MS1 of
/// `None` is the caller saying it lends the MS2 only; the MS1 is then decoded without a
/// warning.
#[allow(clippy::type_complexity)]
fn decode_unlent(p: &ExtractParams) -> Result<(Option<Vec<Ms2Scan>>, Option<Vec<Ms1Scan>>)> {
    match p.scans {
        Some(shared) => {
            let ms2 = if shared.ms2.is_empty() {
                let owned = load_ms2(p.ms2)?;
                if !owned.is_empty() {
                    warn!(
                        ms2 = p.ms2,
                        scans = owned.len(),
                        "extract: the caller lent an empty MS2 buffer for a run that has \
                         scans; decoding the artifact instead of searching nothing"
                    );
                }
                Some(owned)
            } else {
                None
            };
            let ms1 = match (p.ms1, shared.ms1) {
                (Some(path), None) => Some(load_ms1(path)?),
                (Some(path), Some([])) => {
                    let owned = load_ms1(path)?;
                    if !owned.is_empty() {
                        warn!(
                            ms1 = path,
                            scans = owned.len(),
                            "extract: the caller lent an empty MS1 buffer while naming an \
                             MS1 artifact; decoding it instead of dropping every MS1 feature"
                        );
                    }
                    Some(owned)
                }
                _ => None,
            };
            Ok((ms2, ms1))
        }
        None => {
            // The two artifacts are independent; the MS2 error, if any, is reported first.
            let (ms2, ms1) = rayon::join(
                || load_ms2(p.ms2),
                || match p.ms1 {
                    Some(path) => load_ms1(path),
                    None => Ok(Vec::new()),
                },
            );
            let ms2 = ms2?;
            Ok((Some(ms2), Some(ms1?)))
        }
    }
}

/// The (name, version) a `psms_extracted` table on disk records: v4 when it carries the
/// 1/K0 evidence (`ms1_apex_im`), else v2 (`artifact::psms_extracted`). Read from the
/// parquet footer, so an orchestrator records the version the stage actually wrote.
pub fn psms_schema(path: &str) -> Result<(&'static str, u32)> {
    let cols = mumdia_io::table::column_names(path)?;
    let has_im = cols.iter().any(|c| c == "ms1_apex_im");
    let q1 = cols.iter().any(|c| c == "q1_corr");
    let q1f = cols.iter().any(|c| c == "q1f_n_belong");
    let ms1e = cols.iter().any(|c| c == "ms1e_i_0");
    let q1s = cols
        .iter()
        .any(|c| c == "q1p_n_iso" || c == "q1m3_corr_best" || c == "q1d_n_frag");
    let sep = cols.iter().any(|c| c == "q1s_r2");
    Ok(artifact::psms_extracted_sep(
        has_im, q1, q1f, ms1e, q1s, sep,
    ))
}

/// The apex 1/K0 of every row of a `psms_extracted` table that has one, keyed by
/// `(candidate_id, peak_rank)`: the key a scored row's `(candidate_id, selected_peak_rank)`
/// finds its extracted row by. An ordered map, so any walk over it is deterministic. Empty
/// for a table without the 1/K0 evidence (v2, every 3D run). The shadow demotion's 1/K0 term
/// reads it, and the second pass's consensus 1/K0 reads its filtered form
/// ([`apex_im_where`]).
pub(crate) fn apex_im_by_peak(path: &str) -> Result<BTreeMap<(u32, i32), f64>> {
    apex_im_where(path, |_, _| true)
}

/// [`apex_im_by_peak`] restricted to the keys `keep` accepts, so a caller that needs a few
/// rows of a large table holds only those.
pub(crate) fn apex_im_where(
    path: &str,
    keep: impl Fn(u32, i32) -> bool,
) -> Result<BTreeMap<(u32, i32), f64>> {
    let t = TableFile::open(path)?;
    let mut out = BTreeMap::new();
    if !t.has_column("apex_im") {
        return Ok(out);
    }
    let im = t.opt_f64("apex_im")?;
    if im.iter().all(Option::is_none) {
        return Ok(out);
    }
    let cid = t.u32("candidate_id")?;
    let rank = if t.has_column("peak_rank") {
        t.i32("peak_rank")?
    } else {
        vec![0; t.nrows]
    };
    for i in 0..t.nrows {
        if let Some(v) = im[i] {
            if keep(cid[i], rank[i]) {
                out.insert((cid[i], rank[i]), v);
            }
        }
    }
    Ok(out)
}

/// Read `run_windows` and scatter it into the dense per-candidate arrays extract uses,
/// `rt_cal[c]`, `rt_lo[c]` and `rt_hi[c]`, for a library of `ncand` candidates, and on a
/// run with 1/K0 windows the same for `im_lo`, `im_hi` and `im_pred_cal` (the one reader of
/// `run_windows`; [`RtWindows`] says when the 1/K0 fields are `None`).
///
/// The decoded columns (`candidate_id`, `rt_pred_cal`, `rt_lo`, `rt_hi`: 28 bytes per
/// row) are dropped when this returns, rather than living until the end of the stage
/// beside the 24-byte-per-candidate dense copy they were scattered into. On an unbounded
/// 203M-candidate library that is 5.7 GB that used to sit through the whole extraction.
pub(crate) fn read_run_windows(path: &str, ncand: usize) -> Result<RtWindows> {
    let rw = TableFile::open(path)?;
    let rw_cid = rw.u32("candidate_id")?;
    let rw_cal = rw.f64_widening("rt_pred_cal")?;
    let rw_lo = rw.f64_widening("rt_lo")?;
    let rw_hi = rw.f64_widening("rt_hi")?;
    let mut rt_lo = vec![f64::NEG_INFINITY; ncand];
    let mut rt_hi = vec![f64::INFINITY; ncand];
    // NaN, not 0.0, for a candidate with no `run_windows` row. Stage B already uses NaN
    // as the explicit "calibration unavailable" sentinel (`candidate_window`), and
    // `calibrated_rt_error` maps a non-finite value to 0.0, i.e. no RT evidence. A 0.0
    // here is *finite*, so it used to produce `rt_error_abs = apex_rt`, the worst possible
    // value, for exactly the candidates the other path gives the best value to. That made
    // the feature a proxy for "was this candidate in the window table", which is not a
    // property of the spectrum. One sentinel, one meaning.
    let mut rt_cal = vec![f64::NAN; ncand];
    for i in 0..rw.nrows {
        let c = rw_cid[i] as usize;
        if c < ncand {
            // The eight RT-window guards downstream are all `rt < rt_lo || rt > rt_hi`,
            // which is false for NaN, so a NaN bound does not reject the scan, it accepts
            // *every* scan: the candidate is searched across the whole gradient with no RT
            // prior and no warning. The legitimate unbounded case is written as explicit
            // -inf/+inf by `candidate_window`, so a NaN here can only mean a corrupt or
            // externally-written window table. Reject it while the row can be named.
            if rw_lo[i].is_nan() || rw_hi[i].is_nan() {
                anyhow::bail!(
                    "run_windows row {i} (candidate_id {c}) has a NaN RT bound \
                     (rt_lo={}, rt_hi={}); an unbounded window must be written as \
                     -inf/+inf, because a NaN bound silently matches every scan instead \
                     of being rejected. Re-run rt-im-train to regenerate {}",
                    rw_lo[i],
                    rw_hi[i],
                    path
                );
            }
            rt_lo[c] = rw_lo[i];
            rt_hi[c] = rw_hi[i];
            rt_cal[c] = rw_cal[i];
        }
    }
    let (im_lo, im_hi, im_cal) = read_im_windows(&rw, &rw_cid, ncand, path)?;
    Ok(RtWindows {
        rt_cal,
        rt_lo,
        rt_hi,
        im_lo,
        im_hi,
        im_cal,
        fitted_for: None,
        library_fallback: false,
    })
}

/// The 1/K0 half of [`read_run_windows`]: `im_lo`, `im_hi` (`-inf`/`+inf` without a window)
/// and `im_pred_cal` per candidate, scattered as the RT columns are, last row winning. All
/// three are `None` when the table has no such columns (written before they existed) or
/// no row carries a 1/K0 window, which is every 3D run, so a 3D extract holds nothing for
/// them. A NaN bound is refused with its row named, as a NaN RT bound is.
#[allow(clippy::type_complexity)]
fn read_im_windows(
    rw: &TableFile,
    rw_cid: &[u32],
    ncand: usize,
    path: &str,
) -> Result<(Option<Vec<f32>>, Option<Vec<f32>>, Option<Vec<Option<f64>>>)> {
    if !(rw.has_column("im_lo") && rw.has_column("im_hi") && rw.has_column("im_pred_cal")) {
        return Ok((None, None, None));
    }
    let (lo, hi) = (rw.opt_f64_widening("im_lo")?, rw.opt_f64_widening("im_hi")?);
    if !lo.iter().zip(&hi).any(|(l, h)| l.is_some() && h.is_some()) {
        return Ok((None, None, None));
    }
    let pred = rw.opt_f64_widening("im_pred_cal")?;
    let mut im_lo = vec![f32::NEG_INFINITY; ncand];
    let mut im_hi = vec![f32::INFINITY; ncand];
    let mut im_cal = vec![None; ncand];
    for (i, &cid) in rw_cid.iter().enumerate() {
        let c = cid as usize;
        if c >= ncand {
            continue;
        }
        im_cal[c] = pred[i];
        if let (Some(l), Some(h)) = (lo[i], hi[i]) {
            // A NaN bound would admit every peak, as a NaN RT bound would.
            if l.is_nan() || h.is_nan() {
                anyhow::bail!(
                    "run_windows row {i} (candidate_id {c}) has a NaN 1/K0 bound (im_lo={l}, \
                     im_hi={h}); re-run rt-im-train to regenerate {path}"
                );
            }
            im_lo[c] = l as f32;
            im_hi[c] = h as f32;
        }
    }
    Ok((Some(im_lo), Some(im_hi), Some(im_cal)))
}

/// Extract's ion-mobility evidence for one `psms_extracted` row (v4), every one `None`
/// where it is missing. Computed at the row's own apex ([`apex_im_stats`]), so a promoted
/// alternative peak carries the values of its own apex.
#[derive(Clone, Copy, Default)]
#[cfg_attr(test, derive(Debug, PartialEq))]
struct ApexIm {
    /// `apex_im`: the intensity-weighted median 1/K0 of the candidate's matched fragment
    /// peaks in its apex scan.
    apex_im: Option<f64>,
    /// `apex_im_mad`: their intensity-weighted mean absolute deviation from `apex_im`.
    apex_im_mad: Option<f64>,
    /// `ms1_apex_im`: the 1/K0 of the MS1 precursor peak nearest `apex_im`.
    ms1_apex_im: Option<f64>,
    /// `im_pred_cal`: the candidate's calibrated 1/K0 from `run_windows`.
    im_pred_cal: Option<f64>,
}

/// The apex 1/K0 evidence of a row of candidate `cid` whose apex is at `apex_rt`, on 4D
/// data (`im_pred_cal` is the caller's).
///
/// `apex_im` is the seed's `observed_im` definition at the extraction apex: in the apex
/// scan (the one the demix resolves, [`demix_apex_scan`]), each library fragment takes its
/// nearest peak within `frag_tol` of its offset-corrected m/z (`spectra::nearest_peak`, the
/// rule the seed's calibrants and 1/K0 points use), and the median of their 1/K0 weighted
/// by intensity. Under the 1/K0 gate the nearest peak is taken among those inside the
/// candidate's window (`spectra::nearest_peak_where`), as the probe skipped the others: a
/// nearer peak in another mobility band does not cost the fragment its own.
/// `apex_im_mad` is their intensity-weighted mean absolute deviation from `apex_im`.
///
/// `ms1_apex_im`: in the MS1 scan nearest the apex, the 1/K0 of the peak within
/// `prec_tol_ppm` of the precursor m/z (shifted by the learned `ms1_ppm_offset`, as the MS1
/// reads are) whose 1/K0 lies nearest `apex_im`, or the most intense one without an
/// `apex_im` ([`crate::spectra::ms1_peak_near`]). Ungated: nearest rather than most
/// intense, because at low load the most intense in-tolerance MS1 peak is often another ion
/// in another mobility band.
#[allow(clippy::too_many_arguments)]
fn apex_im_stats(
    lib: &Library,
    scans: &[Ms2Scan],
    rt_scan: &HashMap<u64, Vec<u32>>,
    ms1_scans: &[Ms1Scan],
    ms1_rts: &[f64],
    guard: Guard<'_>,
    mass_off: &MassOffset,
    frag_tol: f64,
    cfg: &ExtractConfig,
    cid: u32,
    apex_rt: f64,
    prec_mz: f64,
) -> ApexIm {
    let c = cid as usize;
    let (med, mad) = demix_apex_scan(scans, rt_scan, apex_rt, prec_mz)
        .and_then(|si| {
            let scan = &scans[si];
            let im = scan.im.as_deref()?;
            let gim = guard.scan_im(scan);
            let mut pts: Vec<(f64, f64)> = Vec::new();
            for &f in lib.cand_frag_mz(cid) {
                let f = f as f64;
                let target = f * mass_off.factor_at(f);
                // The nearest peak the window admits: an interferent nearer in m/z in
                // another mobility band must not cost the fragment its own peak. With the
                // gate off every peak is admitted alike and this is `nearest_peak`.
                let Some(j) =
                    crate::spectra::nearest_peak_where(&scan.peaks, target, frag_tol, |j| {
                        guard.admits(c, apex_rt, gim.map(|v| v[j]))
                    })
                else {
                    continue;
                };
                pts.push((im[j] as f64, scan.peaks[j].intensity as f64));
            }
            let med = crate::stats::weighted_median(&mut pts);
            let mad = med.and_then(|m| crate::stats::weighted_mean_abs_dev(&pts, m));
            Some((med, mad))
        })
        .unwrap_or((None, None));
    let ms1_apex_im = if ms1_scans.is_empty() {
        None
    } else {
        let s1 = &ms1_scans[nearest_index(ms1_rts, apex_rt)];
        let target = prec_mz * cfg.ms1_shift();
        crate::spectra::ms1_peak_near(s1, target, prec_tol(cfg), med)
            .and_then(|k| s1.im.as_ref().map(|v| v[k] as f64))
    };
    ApexIm {
        apex_im: med,
        apex_im_mad: mad,
        ms1_apex_im,
        im_pred_cal: None,
    }
}

/// One accepted candidate peak of `extract::run`: its `psms_extracted` row, its
/// chromatogram rows and its retained alternative peaks.
struct CandOut {
    cid: u32,
    /// Chromatographic peak rank (0 = selected apex). Top-K promotion (#7).
    peak_rank: u8,
    apex_rt: f64,
    apex_int: f32,
    n_match: i32,
    corun: i32,
    npred: i32,
    calrt: f64,
    win_lo: f64,
    win_hi: f64,
    mz: f64,
    contested: f64,
    contested_count_frac: f64,
    apportioned_frac: f64,
    z: i32,
    label: String,
    base: u32,
    pform: String,
    prot: String,
    irt: f32,
    ms1_m1: Option<f64>,
    ms1_mono: Option<f64>,
    ms1_i1: Option<f64>,
    ms1_i2: Option<f64>,
    /// Gate diagnostic scores, computed for EVERY accepted candidate regardless
    /// of `gate_mode` (sensitivity program): the single-apex-scan intensity
    /// Pearson, the peak-integrated spectral Pearson, and the temporal co-elution
    /// score. Emitted so an offline analysis can compare gate metrics (and their
    /// combination) at matched pool size, without re-extraction.
    gate_apex: f32,
    gate_peak_spectral: f32,
    gate_coelution: f32,
    gate_spectral_entropy: f32,
    /// The window-mean score (`GateMode::WindowMean`) of the candidate, whatever the gate
    /// mode, for the offline design of a gate (`emit_gate_diagnostics` only).
    gate_window_mean: f32,
    /// Spectrum-centric demix features (D2), all 0 unless `emit_demix_features`:
    /// residual-explained fraction, active-set survival flag, and this candidate's
    /// fraction of the total demixed abundance at its apex.
    deconv_explained: f32,
    deconv_active: f32,
    deconv_share: f32,
    deconv_collin: f32,
    deconv_shadow: f32,
    /// The 1/K0 evidence (psms_extracted v4); all `None` on 3D data.
    im: ApexIm,
    /// The per-fragment Q1 decision (psms_extracted v6, `extract.q1_fragments`).
    q1f: Option<q1frag::Q1fRow>,
    /// (cid, frag_name, frag_mz, frag_obs_mz, predicted_intensity, rt, intensity, im)
    chrom: Vec<ChromOutputRow>,
    /// Under `extract.q1_traces`: the same rows on Q1 cycles (`chromatograms_q1.parquet`), and
    /// one Q1 class per row (the fragment's decision at the row's apex, NaN on the MS1 rows);
    /// empty otherwise.
    chrom_q1: Vec<ChromOutputRow>,
    chrom_q1_class: Vec<f32>,
    /// Top-K retained peak groups (sensitivity_plan P1.1/P1.2), populated only
    /// when `retain_top_peaks > 1`. Each: (rank, apex_rt, start_rt, end_rt,
    /// evidence_count, area). Ranked by co-eluting fragment breadth (not
    /// intensity). The main PSM above still reports the single selected apex,
    /// so FDR is unaffected; these are candidate peaks for an offline peak-
    /// selection model. Empty for K=1.
    peaks: Vec<(u8, f64, f64, f64, f64, f64)>,
}

/// The `psms_extracted` rows not yet written, as the columns the table has always had.
///
/// The table used to be held whole, 21 to 32 column vectors for every accepted row, and
/// written once at the end through `write_table`, which cut it into 65,536-row chunks.
/// Now `PsmStream` writes a full chunk as soon as it fills, through the same writer, so
/// the writer sees the same chunks and the file is byte-identical (`write_table_chunked_hashed`
/// states why the chunk sequence is what matters). Only the demix features need the
/// whole table, because they are patched in after the loop; with
/// `emit_demix_features` the rows are kept and written at the end as before.
///
/// On spectra that carry 1/K0 (`has_im`) the rows also keep their [`ApexIm`], and the table
/// is v4: `apex_im` filled, then `apex_im_mad`, `ms1_apex_im` and `im_pred_cal`. Otherwise it
/// is the v2 table with its always-null `apex_im`, byte for byte.
#[derive(Default)]
struct PsmRows {
    /// The spectra carry 1/K0: `im` holds one [`ApexIm`] per row.
    has_im: bool,
    im: Vec<ApexIm>,
    cid: Vec<u32>,
    peak_rank: Vec<i32>,
    apex_rt: Vec<f64>,
    apex_int: Vec<f32>,
    n_match: Vec<i32>,
    npred: Vec<i32>,
    corun: Vec<i32>,
    calrt: Vec<f64>,
    win_lo: Vec<f64>,
    win_hi: Vec<f64>,
    mz: Vec<f64>,
    z: Vec<i32>,
    label: Vec<String>,
    base: Vec<u32>,
    pform: Vec<String>,
    prot: Vec<String>,
    irt: Vec<f32>,
    contested: Vec<f64>,
    ms1_m1: Vec<Option<f64>>,
    ms1_mono: Vec<Option<f64>>,
    ms1_i1: Vec<Option<f64>>,
    ms1_i2: Vec<Option<f64>>,
    contested_count: Vec<f64>,
    apportioned: Vec<f64>,
    gate_apex: Vec<f32>,
    gate_peakspec: Vec<f32>,
    gate_coel: Vec<f32>,
    gate_se: Vec<f32>,
    gate_wm: Vec<f32>,
    deconv_expl: Vec<f32>,
    deconv_act: Vec<f32>,
    deconv_share: Vec<f32>,
    deconv_collin: Vec<f32>,
    deconv_shadow: Vec<f32>,
    /// One per row under `extract.q1_fragments`, empty otherwise.
    q1f: Vec<q1frag::Q1fRow>,
}

impl PsmRows {
    fn len(&self) -> usize {
        self.cid.len()
    }

    /// Append one row; its chromatogram rows are the caller's.
    fn push(&mut self, r: CandOut, cfg: &ExtractConfig) {
        if self.has_im {
            self.im.push(r.im);
        }
        self.cid.push(r.cid);
        self.peak_rank.push(r.peak_rank as i32);
        self.apex_rt.push(r.apex_rt);
        self.apex_int.push(r.apex_int);
        self.n_match.push(r.n_match);
        self.corun.push(r.corun);
        self.npred.push(r.npred);
        self.calrt.push(r.calrt);
        if cfg.emit_rt_window {
            self.win_lo.push(r.win_lo);
            self.win_hi.push(r.win_hi);
        }
        self.mz.push(r.mz);
        self.contested.push(r.contested);
        if cfg.emit_contested_features {
            self.contested_count.push(r.contested_count_frac);
            self.apportioned.push(r.apportioned_frac);
        }
        self.z.push(r.z);
        self.label.push(r.label);
        self.base.push(r.base);
        self.pform.push(r.pform);
        self.prot.push(r.prot);
        self.irt.push(r.irt);
        self.ms1_m1.push(r.ms1_m1);
        self.ms1_mono.push(r.ms1_mono);
        self.ms1_i1.push(r.ms1_i1);
        self.ms1_i2.push(r.ms1_i2);
        if cfg.emit_gate_diagnostics {
            self.gate_apex.push(r.gate_apex);
            self.gate_peakspec.push(r.gate_peak_spectral);
            self.gate_coel.push(r.gate_coelution);
            self.gate_se.push(r.gate_spectral_entropy);
            self.gate_wm.push(r.gate_window_mean);
        }
        if cfg.emit_demix_features {
            self.deconv_expl.push(r.deconv_explained);
            self.deconv_act.push(r.deconv_active);
            self.deconv_share.push(r.deconv_share);
            self.deconv_collin.push(r.deconv_collin);
            self.deconv_shadow.push(r.deconv_shadow);
        }
        if cfg.q1_fragments.on() {
            self.q1f.push(r.q1f.unwrap_or_default());
        }
    }

    /// Move the pending rows out as the table's columns, in the table's column order,
    /// with library-wide candidate ids (`offset` is `Library::global_offset`).
    fn take_cols(&mut self, offset: u32, cfg: &ExtractConfig) -> Vec<Col> {
        use std::mem::take;
        let n = self.len();
        // The 1/K0 columns: read off the stored rows on 4D data (v4); on 3D data the one
        // always-null `apex_im` of v2.
        let im = take(&mut self.im);
        debug_assert!(
            !self.has_im || im.len() == n,
            "one ApexIm per row on 4D data"
        );
        let im_col =
            |f: fn(&ApexIm) -> Option<f64>| -> Vec<Option<f64>> { im.iter().map(f).collect() };
        let mut im_cols = if self.has_im {
            vec![
                Col::OptF64("apex_im".into(), im_col(|a| a.apex_im)),
                Col::OptF64("apex_im_mad".into(), im_col(|a| a.apex_im_mad)),
                Col::OptF64("ms1_apex_im".into(), im_col(|a| a.ms1_apex_im)),
                Col::OptF64("im_pred_cal".into(), im_col(|a| a.im_pred_cal)),
            ]
        } else {
            vec![Col::OptF64("apex_im".into(), vec![None; n])]
        };
        let mut cols = vec![
            Col::U32(
                "candidate_id".into(),
                self.cid.iter().map(|c| c + offset).collect(),
            ),
            Col::I32("peak_rank".into(), take(&mut self.peak_rank)),
            Col::F64("apex_rt".into(), take(&mut self.apex_rt)),
        ];
        cols.append(&mut im_cols);
        cols.extend([
            Col::F32("apex_intensity".into(), take(&mut self.apex_int)),
            Col::I32("n_matched_fragments".into(), take(&mut self.n_match)),
            Col::I32("n_predicted_fragments".into(), take(&mut self.npred)),
            Col::I32("coelution_run".into(), take(&mut self.corun)),
            Col::F64("rt_pred_cal".into(), take(&mut self.calrt)),
            Col::F64("precursor_mz".into(), take(&mut self.mz)),
            Col::I32("charge".into(), take(&mut self.z)),
            Col::Str("label".into(), take(&mut self.label)),
            Col::U32("base_peptide_id".into(), take(&mut self.base)),
            Col::Str("peptidoform".into(), take(&mut self.pform)),
            Col::Str("protein".into(), take(&mut self.prot)),
            Col::F32("predicted_irt".into(), take(&mut self.irt)),
            Col::F64("contested_frac".into(), take(&mut self.contested)),
            Col::OptF64("ms1_isom1".into(), take(&mut self.ms1_m1)),
            Col::OptF64("ms1_mono".into(), take(&mut self.ms1_mono)),
            Col::OptF64("ms1_iso1".into(), take(&mut self.ms1_i1)),
            Col::OptF64("ms1_iso2".into(), take(&mut self.ms1_i2)),
        ]);
        self.cid.clear();
        // Richer soft-competition columns only when emit_contested_features (default-off
        // keeps the schema byte-identical; contested_frac above is the pre-existing one).
        if cfg.emit_contested_features {
            cols.push(Col::F64(
                "contested_count_frac".into(),
                take(&mut self.contested_count),
            ));
            cols.push(Col::F64(
                "apportioned_frac".into(),
                take(&mut self.apportioned),
            ));
        }
        // Diagnostic gate-score columns only when enabled (default-off keeps the schema
        // byte-identical to the production chain).
        if cfg.emit_gate_diagnostics {
            cols.push(Col::F32("gate_apex".into(), take(&mut self.gate_apex)));
            cols.push(Col::F32(
                "gate_peak_spectral".into(),
                take(&mut self.gate_peakspec),
            ));
            cols.push(Col::F32("gate_coelution".into(), take(&mut self.gate_coel)));
            cols.push(Col::F32(
                "gate_spectral_entropy".into(),
                take(&mut self.gate_se),
            ));
            cols.push(Col::F32("gate_window_mean".into(), take(&mut self.gate_wm)));
        }
        if cfg.emit_rt_window {
            cols.push(Col::F64("rt_lo".into(), take(&mut self.win_lo)));
            cols.push(Col::F64("rt_hi".into(), take(&mut self.win_hi)));
        }
        if cfg.emit_demix_features {
            cols.push(Col::F32(
                "deconv_explained_frac".into(),
                take(&mut self.deconv_expl),
            ));
            cols.push(Col::F32("deconv_active".into(), take(&mut self.deconv_act)));
            cols.push(Col::F32(
                "deconv_share".into(),
                take(&mut self.deconv_share),
            ));
            cols.push(Col::F32(
                "deconv_max_collinearity".into(),
                take(&mut self.deconv_collin),
            ));
            cols.push(Col::F32(
                "shadow_kept_frac".into(),
                take(&mut self.deconv_shadow),
            ));
        }
        // The unfragmented-precursor and multi-scale Q1 values of the rows (v8), taken out of
        // the decision rows below and written last.
        let mut q1p_rows: Vec<Vec<f64>> = Vec::new();
        let mut q1m_rows: Vec<Vec<f64>> = Vec::new();
        let mut q1d_rows: Vec<Vec<f64>> = Vec::new();
        // psms_extracted v6: the per-fragment Q1 decision, appended last, only under
        // `extract.q1_fragments`: the row's summary, then one list per decision with an entry
        // per library fragment.
        if cfg.q1_fragments.on() {
            let q = take(&mut self.q1f);
            let col = |f: fn(&q1frag::Q1fRow) -> f64| -> Vec<f64> { q.iter().map(f).collect() };
            cols.push(Col::F64(
                "q1f_n_present".into(),
                col(|r| r.summary.n_present),
            ));
            cols.push(Col::F64("q1f_n_belong".into(), col(|r| r.summary.n_belong)));
            cols.push(Col::F64(
                "q1f_n_interfered".into(),
                col(|r| r.summary.n_interfered),
            ));
            cols.push(Col::F64(
                "q1f_belong_share".into(),
                col(|r| r.summary.belong_share),
            ));
            cols.push(Col::F64(
                "q1f_interfered_share".into(),
                col(|r| r.summary.interfered_share),
            ));
            cols.push(Col::F64(
                "q1f_offset_median".into(),
                col(|r| r.summary.offset_median),
            ));
            cols.push(Col::F64(
                "q1f_offset_mad".into(),
                col(|r| r.summary.offset_mad),
            ));
            cols.push(Col::F64("q1f_corr2d".into(), col(|r| r.summary.corr2d)));
            cols.push(Col::F64(
                "q1f_fit_resid".into(),
                col(|r| r.summary.fit_resid),
            ));
            cols.push(Col::F64("q1f_centre".into(), col(|r| r.summary.centre)));
            cols.push(Col::F64("q1f_width".into(), col(|r| r.summary.width)));
            cols.push(Col::F64(
                "q1f_apex_shift_cycles".into(),
                col(|r| r.apex_shift_cycles),
            ));
            if cfg.q1_repick {
                cols.push(Col::F64("q1f_apex_moved_s".into(), col(|r| r.moved_s)));
            }
            let (mut cl, mut of, mut rs, mut cr) = (
                Vec::with_capacity(q.len()),
                Vec::with_capacity(q.len()),
                Vec::with_capacity(q.len()),
                Vec::with_capacity(q.len()),
            );
            for r in q {
                cl.push(r.class);
                of.push(r.offset);
                rs.push(r.resid);
                cr.push(r.corr2d);
                if cfg.q1_precursor {
                    q1p_rows.push(r.q1p);
                }
                if cfg.q1_multiscale {
                    q1m_rows.push(r.q1m);
                }
                if cfg.q1_dec_features {
                    q1d_rows.push(r.q1d);
                }
            }
            cols.push(Col::ListF32("q1f_frag_class".into(), cl));
            cols.push(Col::ListF32("q1f_frag_offset".into(), of));
            cols.push(Col::ListF32("q1f_frag_resid".into(), rs));
            cols.push(Col::ListF32("q1f_frag_corr2d".into(), cr));
        }
        // psms_extracted v8: the unfragmented-precursor evidence and the multi-scale Q1
        // scores, appended last, each only under its key (`stages::q1score`).
        if cfg.q1_precursor && cfg.q1_fragments.on() {
            for (k, name) in crate::stages::q1score::Q1P_COLUMNS.iter().enumerate() {
                cols.push(Col::F64(
                    (*name).into(),
                    q1p_rows.iter().map(|v| v[k]).collect(),
                ));
            }
        }
        if cfg.q1_multiscale && cfg.q1_fragments.on() {
            let names = crate::stages::q1score::q1m_columns(cfg.q1_precursor);
            for (k, name) in names.iter().enumerate() {
                cols.push(Col::F64(
                    (*name).into(),
                    q1m_rows.iter().map(|v| v[k]).collect(),
                ));
            }
        }
        if cfg.q1_dec_features && cfg.q1_fragments.on() {
            for (k, name) in crate::stages::q1dec::Q1D_COLUMNS.iter().enumerate() {
                cols.push(Col::F64(
                    (*name).into(),
                    q1d_rows.iter().map(|v| v[k]).collect(),
                ));
            }
        }
        cols
    }
}

/// `psms_extracted` as the candidate loop produces it (X7).
///
/// Streamed, every `WRITE_TABLE_CHUNK_ROWS` pushed rows are written as one chunk through a
/// `TableWriter` opened as `write_table_hashed` opens it, and `finish` writes the short
/// tail, or the one empty chunk that fixes the schema of an empty table, then the footer.
/// That is the chunk sequence `write_table` cuts from the whole table, so the file is the
/// `write_table` file (`the_streamed_psms_table_is_the_write_table_file`). Unstreamed, the
/// rows are kept whole and `finish` hands them to `write_table_hashed`; the demix pass
/// needs that, because it patches rows after the loop. Either way the file is hashed as it
/// is written, so its report needs no read-back (docs/03_io_layer.md, "Hash on write").
struct PsmStream {
    /// The rows not yet written; unstreamed, every row.
    rows: PsmRows,
    /// `None` on the unstreamed path.
    writer: Option<TableWriter>,
    path: String,
    /// `Library::global_offset`, added to every written candidate id.
    offset: u32,
    /// Time spent writing, for the `extract: psms_extracted writer` log line.
    busy: std::time::Duration,
}

impl PsmStream {
    /// `has_im`: the spectra carry 1/K0, so the rows keep their 1/K0 columns ([`PsmRows`]).
    fn new(path: &str, streamed: bool, offset: u32, has_im: bool) -> PsmStream {
        PsmStream {
            rows: PsmRows {
                has_im,
                ..PsmRows::default()
            },
            writer: streamed.then(|| TableWriter::new(path).with_content_hash()),
            path: path.to_string(),
            offset,
            busy: std::time::Duration::ZERO,
        }
    }

    /// Append one row, and write the pending rows when they make a full chunk. An error is
    /// the chunk's write failing; the rows it held are gone, so the caller stops.
    fn push(&mut self, r: CandOut, cfg: &ExtractConfig) -> Result<()> {
        self.rows.push(r, cfg);
        if let Some(w) = self.writer.as_mut() {
            if self.rows.len() == WRITE_TABLE_CHUNK_ROWS {
                let t = Instant::now();
                let written = w.write_cols(self.rows.take_cols(self.offset, cfg));
                self.busy += t.elapsed();
                written?;
            }
        }
        Ok(())
    }

    /// Write what is pending and publish the table: its rows and content hash, and the
    /// total write time.
    fn finish(mut self, cfg: &ExtractConfig) -> Result<(Written, std::time::Duration)> {
        let t = Instant::now();
        let n = match self.writer.take() {
            Some(mut w) => {
                // The tail, unless the rows were an exact multiple of the chunk, whose last
                // full chunk was written by `push`; an empty table still writes its one
                // empty chunk.
                if self.rows.len() > 0 || w.rows() == 0 {
                    w.write_cols(self.rows.take_cols(self.offset, cfg))?;
                }
                w.close_hashed()?
            }
            None => write_table_hashed(&self.path, self.rows.take_cols(self.offset, cfg))?,
        };
        self.busy += t.elapsed();
        Ok((n, self.busy))
    }
}

/// Publish the chromatogram table the writer thread was fed once the `psms_extracted` table
/// it belongs with is published, or abandon it.
///
/// `psms` is how the `psms_extracted` write ended ([`PsmStream::finish`]). After a failure
/// the table is not published: the writer is dropped unclosed, which removes its temporary
/// file (`AtomicPath`), and a chromatograms table already at the path stays as it was, as
/// the `psms_extracted` one does. Publishing it would put a new table beside an older
/// `psms_extracted`, a pair no extract wrote together. A chunk write that fails inside the
/// candidate loop abandons it the same way, where the loop stops. Published, the table's
/// rows and content hash are returned beside the psms outcome; the writer must have been
/// built [`TableWriter::with_content_hash`].
fn close_chromatograms<T>(w: TableWriter, psms: Result<T>) -> Result<(T, Written)> {
    match psms {
        Ok(t) => Ok((t, w.close_hashed()?)),
        Err(e) => {
            drop(w);
            Err(e)
        }
    }
}

pub fn run(p: ExtractParams) -> Result<(u64, u64)> {
    run_hashed(p).map(|(psms, chrom)| (psms.rows, chrom.rows))
}

/// [`run`], returning each output's row count and the content hash its report records
/// (`psms_extracted`, then `chromatograms`), so an orchestrator can record both artifacts
/// without reading and hashing them again.
pub fn run_hashed(p: ExtractParams) -> Result<(Written, Written)> {
    let t0 = Instant::now();
    // Settings left to the engine are resolved here, from the instrument `convert` recorded
    // beside the spectra, so every orchestrator and a standalone `extract` agree.
    let instrument = crate::instrument::recorded(p.ms2);
    let astral = instrument.as_ref().is_some_and(|i| i.is_astral());
    let apex_count_window = p.cfg.apex_count_window_for(astral);
    // `extract.prec_tol_ppm` unset: 10 ppm on spectra `convert` read with per-peak 1/K0,
    // 3 otherwise (`run` and `run-experiment` have usually resolved it already).
    let prec_tol_ppm = p
        .cfg
        .prec_tol_ppm_for(crate::instrument::spectra_has_im(p.ms2));
    let resolved_cfg;
    let mut p = p;
    if p.cfg.apex_count_window != apex_count_window || p.cfg.prec_tol_ppm.is_none() {
        if p.cfg.apex_count_window != apex_count_window {
            info!(
                instrument = %instrument.as_ref().map_or("unknown".to_string(), |i| i.describe()),
                apex_count_window,
                "extract: apex_count_window \"auto\" resolved for this instrument"
            );
        }
        resolved_cfg = ExtractConfig {
            apex_count_window,
            prec_tol_ppm: Some(prec_tol_ppm),
            ..p.cfg.clone()
        };
        p.cfg = &resolved_cfg;
    }
    // Taken out before the closures below borrow `p`; consumed where the file is read.
    let handed_windows = p.rt_windows.take();
    // Neither output may be one of the inputs (docs/31 F6).
    let inputs = [
        ("--ms2", p.ms2),
        ("--lib-precursors", p.library_precursors),
        ("--lib-fragments", p.library_fragments),
    ];
    mumdia_io::refuse_output_over_input(p.out_psms, &inputs)?;
    mumdia_io::refuse_output_over_input(p.out_chrom, &inputs)?;
    // Skip the bucketed page_search index when the fragindex backend is selected (the
    // default): it is never read on that path and costs a full sort plus several full
    // copies of every library fragment.
    let fragindex = matches!(p.cfg.matcher, MatcherKind::Fragindex);
    let build_bucketed = !fragindex;
    // The two co-elution strategies and the contested feature need a first pass to
    // build per-candidate elution profiles before shared peaks can be arbitrated.
    let two_pass = matches!(
        p.cfg.peak_claim,
        PeakClaim::CoelutionWinner
            | PeakClaim::CoelutionProportional
            | PeakClaim::CoelutionWinnerMargin
            | PeakClaim::CoelutionMultiCue
            | PeakClaim::CoelutionDemix
            | PeakClaim::CoelutionShadow
    ) || p.cfg.emit_contested_features;
    // The GLOBAL fragment index is needed only by the paths that probe arbitrary candidate
    // windows through it: the two-pass arbitration and the per-apex-scan demix. The
    // default streamed accumulation gives each probing task a `LocalIndex` of its own
    // sub-range instead, and needs only the whole library's bin geometry.
    let global_index = fragindex && (two_pass || p.cfg.emit_demix_features);
    // The mass calibration is read FIRST: it is one small JSON file, and its learned
    // tolerance is what the fragment index is built at, so building the index while the
    // spectra decode needs it up front. Its errors and its log lines stay where they were,
    // after the spectra (`mass?` below).
    let mass = crate::masscal::read_mass_cal(p.mass_cal, p.cfg.frag_tol_ppm);
    let load_indexed =
        || -> Result<(std::sync::Arc<Library>, Option<FragIndex>, Option<LogBins>)> {
            let lib = match p.library.and_then(|s| s.for_extract(&p, build_bucketed)) {
                Some(lib) => {
                    info!("extract: searching the library the orchestrator loaded for its runs");
                    lib
                }
                None => std::sync::Arc::new(Library::load_for_stage(
                    p.library_precursors,
                    p.library_fragments,
                    p.fragment_offset,
                    p.precursor_span,
                    p.cfg.bucket_size,
                    build_bucketed,
                )?),
            };
            // fragindex backend, built once at the learned fragment tolerance when a path
            // needs the global index; otherwise the bucketed `Library::page_search` path is
            // used. `Prober::probe` dispatches on this per peak. The geometry is the global
            // index's own when it is built, and computed on its own when it is not; either
            // way it is `FragIndex::geometry` at the learned tolerance.
            let (fidx, bins) = match (&mass, fragindex, global_index) {
                (Ok((_, tol)), true, true) => {
                    let f = FragIndex::build(&lib, *tol);
                    let b = f.bins().clone();
                    (Some(f), Some(b))
                }
                (Ok((_, tol)), true, false) => (None, Some(FragIndex::geometry(&lib, *tol))),
                _ => (None, None),
            };
            Ok((lib, fidx, bins))
        };
    // On the fragindex path the spectra decode runs concurrently with the library load and
    // the index build: they are independent, and the scans are resident during the index
    // build either way, so the overlap does not raise the peak. The bucketed path keeps them
    // in sequence, because its library load builds a full sorted copy of every fragment and
    // holding the scans through that transient would. Errors are reported in the old order:
    // the library's, then the allowlist's and the RT windows', then the spectra's.
    let (loaded, decoded) = if fragindex {
        let (l, d) = rayon::join(load_indexed, || decode_unlent(&p));
        (l, Some(d))
    } else {
        (load_indexed(), None)
    };
    let (lib, prebuilt_fidx, prebuilt_bins) = loaded?;

    // Optional candidate allowlist (gate-first-then-compete): restrict extraction to
    // the accepted survivors of a prior gate-on run so the two-pass peak-claim profile
    // map stays small.
    let restrict: Option<CandMask> = match p.restrict_candidates {
        Some(path) => {
            let t = TableFile::open(path)?;
            let mut s = CandMask::new(lib.n_candidates());
            // The file's ids are library-wide, as every table extract writes; a band
            // (`--fragment-offset`) masks its own, band-local ids.
            for c in t.u32("candidate_id")? {
                if let Some(c) = c.checked_sub(lib.global_offset) {
                    s.insert(c);
                }
            }
            info!(
                restrict_candidates = s.len(),
                "extract: restricting to candidate allowlist"
            );
            Some(s)
        }
        None => None,
    };

    // run windows indexed by candidate_id: the orchestrator's in-memory copy when it was
    // fitted for this library and this run_windows file (`rt_im_train::RtWindows` says why
    // that is the same arrays), the file otherwise.
    let ncand = lib.n_candidates();
    let handed_windows = match handed_windows {
        Some(w) => match w.mismatch(p.library_precursors, p.run_windows, ncand) {
            None => Some(w),
            Some(why) => {
                warn!(
                    handed = w.len(),
                    candidates = ncand,
                    run_windows = p.run_windows,
                    "extract: the RT windows handed over are not this extract's ({why}); \
                     reading the run_windows file instead"
                );
                None
            }
        },
        None => None,
    };
    let win: RtWindows = match handed_windows {
        Some(w) => {
            info!(
                candidates = ncand,
                "extract: RT windows handed over in memory; run_windows is not re-read"
            );
            w
        }
        None => read_run_windows(p.run_windows, ncand)?,
    };
    let (rt_cal, rt_lo, rt_hi) = (&win.rt_cal[..], &win.rt_lo[..], &win.rt_hi[..]);

    // Decoded here unless the caller lent its own copies (see `ExtractParams::scans` and
    // `decode_unlent`); on the fragindex path the decode already ran, concurrently with the
    // library load.
    let (owned_ms2, owned_ms1) = match decoded {
        Some(d) => d?,
        None => decode_unlent(&p)?,
    };
    let (scans, ms1_scans): (&[Ms2Scan], &[Ms1Scan]) = (
        owned_ms2
            .as_deref()
            .unwrap_or_else(|| p.scans.map(|s| s.ms2).unwrap_or(&[])),
        owned_ms1
            .as_deref()
            .unwrap_or_else(|| p.scans.and_then(|s| s.ms1).unwrap_or(&[])),
    );
    let ms1_rts: Vec<f64> = ms1_scans.iter().map(|s| s.rt_seconds).collect();
    info!(
        candidates = ncand,
        scans = scans.len(),
        ms1 = ms1_scans.len(),
        "extract: loaded; probing peaks"
    );
    // 4D data: the spectra carry per-peak 1/K0, which is what `instrument::spectra_has_im`
    // reads from convert's record, decided here on the scans themselves so lent scans answer
    // for themselves. Every 1/K0 path below is keyed on it or on the resolved gate, so a 3D
    // run takes main's path unchanged.
    let has_im = scans.iter().any(|s| s.im.is_some());
    let support_min = support_gate_min(p.cfg, has_im);
    // `extract.im_gate`: `auto` takes the gate when both the spectra and the windows carry
    // 1/K0. An explicit `fragments` without either runs ungated and says so.
    let mut im_gate = p.cfg.im_gate.resolve(has_im, win.has_im());
    if im_gate && !(has_im && win.has_im()) {
        warn!(
            spectra_have_im = has_im,
            windows_have_im = win.has_im(),
            run_windows = p.run_windows,
            "extract: im_gate is on, but the spectra or run_windows carry no 1/K0 (3D data, or \
             no ion-mobility calibration); extracting without the 1/K0 gate"
        );
        im_gate = false;
    }
    if im_gate {
        let gated = win
            .im_lo
            .as_ref()
            .map_or(0, |lo| lo.iter().filter(|v| v.is_finite()).count());
        info!(gated_candidates = gated, "extract: 1/K0 gate on");
    }
    // `ExtractParams::trace_pad` in seconds at this run's cycle time. The two-pass claims
    // build their elution profiles from the guarded hits, so they take no pad.
    let trace_pad_s = match p.trace_pad {
        Some(_) if two_pass => {
            warn!(
                "extract: the trace pad is not applied under a two-pass co-elution peak claim; \
                 the traces cover the RT window only"
            );
            0.0
        }
        Some(tp) => {
            let cycle = cycle_time(scans);
            let v = tp.scans as f64 * cycle + tp.seconds;
            let v = if v.is_finite() && v > 0.0 { v } else { 0.0 };
            info!(
                pad_scans = tp.scans,
                pad_extra_s = tp.seconds,
                cycle_s = cycle,
                pad_s = v,
                "extract: traces recorded beyond the RT window for quantification"
            );
            v
        }
        None => 0.0,
    };
    // The features stage cuts padded traces back to the window, and reads the window from
    // `psms_extracted`'s `rt_lo` and `rt_hi`.
    if trace_pad_s > 0.0 && !p.cfg.emit_rt_window {
        anyhow::bail!(
            "extract: a trace pad needs extract.emit_rt_window, which tells the features stage \
             where each candidate's RT window ends"
        );
    }
    // The sweep's Q1 grid, built once for the gate below and the per-fragment decision.
    let mut q1_grid: Option<q1frag::Q1Grid> = None;
    // `features.q1_deconvolved`: every MS2 peak's Q1 centroid (`stages::q1dec`) and each
    // candidate's calibrated expected centre, which the evidence at each row's apex reads.
    let q1_gate: Option<crate::stages::q1dec::Q1Gate> = if p.cfg.q1_dec_features
        && p.cfg.q1_fragments.on()
    {
        if has_im {
            anyhow::bail!(
                "extract: features.q1_deconvolved reads a scanning \
                 quadrupole's Q1 steps, and these spectra carry 1/K0 (diaPASEF); unset it"
            );
        }
        let (Some(m), Some(tol_steps)) = (p.cfg.q1_model.as_ref(), p.cfg.q1_dec_tol_steps) else {
            anyhow::bail!(
                "extract: features.q1_deconvolved needs the run's Q1 calibration with its \
                 deconvolution tolerance (cal.json q1_calibration.deconvolution, from \
                 rt_im_train.q1_calibrate); `mumdia run` reads it, `mumdia extract` takes it \
                 as --q1-cal"
            );
        };
        let sweep = crate::spectra::load_q1_sweep(p.ms2)?.ok_or_else(|| {
            anyhow::anyhow!(
                "extract: features.q1_deconvolved needs the Q1 sweep spectra_ms2 v3 records \
                 (q1_cycle, q1_step), and {} has none: convert it again with \
                 convert.isolation_half_width",
                p.ms2
            )
        })?;
        let t0 = std::time::Instant::now();
        let grid = q1frag::Q1Grid::build(scans, &sweep)?;
        // Peaks of adjacent steps link within the run's learned fragment tolerance (the
        // mass calibration is resolved below; an error there is reported there).
        let link_tol = match &mass {
            Ok((_, t)) => *t,
            Err(_) => p.cfg.frag_tol_ppm,
        };
        let dec = crate::stages::q1dec::Q1Dec::build(scans, &grid, link_tol);
        q1_grid = Some(grid);
        let centre: Vec<f32> = (0..ncand)
            .map(|c| {
                let cd = lib.cand(c as u32);
                crate::stages::q1dec::expected_centre(
                    Some(m),
                    cd.precursor_mz,
                    cd.charge,
                    win.rt_cal[c],
                ) as f32
            })
            .collect();
        // Each library fragment's expected centre against its candidate's (the isotopes that
        // keep it monoisotopic), so a hit is compared with where that fragment is expected.
        let step = dec.step_mz;
        let frag_first: Vec<u32> = (0..ncand)
            .map(|c| lib.frag_range(c as u32).start as u32)
            .collect();
        let frag_shift: Vec<i8> = (0..ncand)
            .into_par_iter()
            .flat_map_iter(|c| {
                let cd = lib.cand(c as u32);
                let (pm, z, rt) = (cd.precursor_mz, cd.charge, win.rt_cal[c]);
                let cc = crate::stages::q1dec::expected_centre(Some(m), pm, z, rt);
                let (fm, _, fnm) = lib.cand_frags(c as u32);
                fm.iter()
                    .zip(fnm)
                    .map(|(&fmz, &n)| {
                        let fz = q1frag::frag_charge_of(lib.frag_name_str(n));
                        let cf =
                            crate::stages::q1dec::fragment_centre(m, pm, z, fmz as f64, fz, rt);
                        crate::stages::q1dec::encode_shift(cf - cc, step)
                    })
                    .collect::<Vec<i8>>()
            })
            .collect();
        let tol_mz = tol_steps * dec.step_mz;
        info!(
            elapsed_ms = t0.elapsed().as_millis() as u64,
            bytes = dec.bytes(),
            moved_share = dec.moved_share(),
            tol_steps,
            tol_mz,
            "extract: Q1-deconvolved evidence (per-peak Q1 centroids)"
        );
        Some(crate::stages::q1dec::Q1Gate {
            dec,
            centre,
            frag_first,
            frag_shift,
            tol_mz,
        })
    } else {
        None
    };
    let guard = Guard {
        win: &win,
        im_gate,
        pad: trace_pad_s,
    };
    // The per-point 1/K0 of the traces is written only on 4D data with a consumer on.
    let chrom_im = has_im && p.chrom_im;

    // Isolation-window -> sorted scan RTs, for zero-filled chromatogram grids. An ordered
    // map on the window key ([`IsolationWindow::key`]), so the windows come out ascending
    // by lower then upper m/z (then by 1/K0 bounds for diaPASEF slots) with no hash order
    // left to break a tie: a 3D grid is the one the previous lower-bound sort produced,
    // and slots that share an m/z range keep a fixed order. The coverage test below is on
    // m/z only, so every slot covering a precursor contributes its scan times.
    //
    // [`IsolationWindow::key`]: mumdia_core::types::IsolationWindow::key
    let windows: Vec<(f64, f64, Vec<f64>)> = if p.cfg.emit_window_grid {
        let mut tmp: std::collections::BTreeMap<WindowKey, Vec<f64>> = Default::default();
        for s in scans {
            tmp.entry(s.window.key()).or_default().push(s.rt_seconds);
        }
        tmp.into_iter()
            .map(|((lb, ub, _, _), mut v)| {
                v.sort_by(|a, b| a.total_cmp(b));
                (f64::from_bits(lb), f64::from_bits(ub), v)
            })
            .collect()
    } else {
        Vec::new()
    };
    // Widest isolation window, so the per-candidate scan over `windows` (sorted by lower
    // m/z) can binary-search the span that can possibly cover a precursor instead of
    // walking all of them: a window covering `pm` has `lower_mz <= pm` and
    // `lower_mz >= upper_mz - max_width >= pm - max_width`.
    let window_max_width =
        windows
            .iter()
            .map(|w| w.1 - w.0)
            .fold(0.0f64, |a, b| if b > a { b } else { a });

    // Per-run mass recalibration (optional): the scalar offset + learned tolerance, plus
    // an optional m/z-dependent correction grid (mass_cal_loess), read at the top of the
    // stage (`read_mass_cal`) and reported here, where it always was.
    let (mass_off, frag_tol) = mass?;
    let frag_offset = mass_off.scalar_ppm;
    if let Some(path) = crate::masscal::existing(p.mass_cal) {
        info!(
            frag_ppm_offset = frag_offset,
            frag_tol_ppm = frag_tol,
            mz_cal_grid = mass_off.grid_len(),
            "extract: using mass recalibration"
        );
        // `extract.frag_tol_ppm` is a FALLBACK, not a setting, in any orchestrated
        // run: search-seed always writes `frag_tol_ppm` into masscal.json --
        // including in its calibration-failure branch, where it writes
        // `search_seed.fragment_tol_ppm` -- and both orchestrators always pass
        // `--mass-cal`. So a config carrying `extract.frag_tol_ppm = 40` extracted at
        // the learned value with nothing said about it. Say it, because a config key
        // that is read and then ignored is worse than one that is absent.
        if (frag_tol - p.cfg.frag_tol_ppm).abs() > 1e-9 {
            warn!(
                configured_frag_tol_ppm = p.cfg.frag_tol_ppm,
                learned_frag_tol_ppm = frag_tol,
                mass_cal = path,
                "extract: extract.frag_tol_ppm is overridden by the learned tolerance \
                     from mass calibration. It applies only when no --mass-cal is passed; \
                     to widen the search tolerance, set search_seed.fragment_tol_ppm"
            );
        }
    }

    // The unfragmented-precursor and multi-scale Q1 scores (`features.q1_precursor`,
    // `features.q1_multiscale`) are read on the per-fragment decision's patches.
    if (p.cfg.q1_precursor || p.cfg.q1_multiscale) && !p.cfg.q1_fragments.on() {
        anyhow::bail!(
            "extract: features.q1_precursor and features.q1_multiscale are read on the RT x \
             step patches of extract.q1_fragments; set it as well"
        );
    }
    // The per-fragment Q1 decision (`extract.q1_fragments`): the sweep spectra_ms2 v3
    // recorded as a cycle x step grid of this stage's scans, and the run's calibrated model.
    let q1f_grid: Option<q1frag::Q1Grid> = if p.cfg.q1_fragments.on() {
        if has_im {
            anyhow::bail!(
                "extract: extract.q1_fragments decides on a scanning quadrupole's Q1 steps, and \
                 these spectra carry 1/K0 (diaPASEF); unset it for them"
            );
        }
        if p.cfg.q1_model.is_none() {
            anyhow::bail!(
                "extract: extract.q1_fragments needs the run's Q1 calibration (cal.json \
                 q1_calibration with its fragment_decision, from rt_im_train.q1_calibrate); \
                 `mumdia run` reads it, `mumdia extract` takes it as --q1-cal"
            );
        }
        let g = match q1_grid.take() {
            Some(g) => g,
            None => {
                let sweep = crate::spectra::load_q1_sweep(p.ms2)?.ok_or_else(|| {
                    anyhow::anyhow!(
                        "extract: extract.q1_fragments needs the Q1 sweep spectra_ms2 v3 records \
                         (q1_cycle, q1_step), and {} has none: convert it again with \
                         convert.isolation_half_width",
                        p.ms2
                    )
                })?;
                q1frag::Q1Grid::build(scans, &sweep)?
            }
        };
        let m = p.cfg.q1_model.as_ref().expect("checked above");
        info!(
            cycles = g.n_cycles,
            steps = g.n_steps,
            reach_mz = q1frag::reach_mz(m),
            offset_tol_steps = m.tolerances.offset_steps,
            centre_tol_steps = m.tolerances.centre_steps,
            corr2d_min = m.tolerances.corr2d_min,
            q1_repick = p.cfg.q1_repick,
            q1_precursor = p.cfg.q1_precursor,
            q1_multiscale = p.cfg.q1_multiscale,
            "extract: per-fragment Q1 decisions"
        );
        Some(g)
    } else {
        None
    };
    let q1f_ctx: Option<q1frag::DecideAt> = q1f_grid.as_ref().map(|grid| q1frag::DecideAt {
        grid,
        model: p.cfg.q1_model.as_ref().expect("checked above"),
        scans,
        tol_ppm: frag_tol,
    });
    // `extract.q1_traces` (`stages::q1trace`): every accepted candidate's traces once more on Q1
    // cycles, into `chromatograms_q1.parquet`, collapsed with the decision's calibrated model
    // and grid.
    if p.cfg.q1_traces.on() && q1f_ctx.is_none() {
        anyhow::bail!(
            "extract: extract.q1_traces reads the Q1 sweep through the \
             per-fragment decision's grid and calibrated model; set extract.q1_fragments as well"
        );
    }
    let q1t = p.cfg.q1_traces.on();
    let q1t_path = q1_trace_path(p.out_chrom);
    if q1t {
        mumdia_io::refuse_output_over_input(&q1t_path, &inputs)?;
        info!(path = %q1t_path, "extract: traces on Q1 cycles (extract.q1_traces)");
    }
    let q1t_failed = std::sync::atomic::AtomicU64::new(0);

    // The fragment index, built with the library above at this same learned tolerance,
    // when a path needs the global one; and the geometry the streamed path's task-local
    // indexes bin with.
    let fidx = match (global_index, prebuilt_fidx) {
        (true, Some(f)) => Some(f),
        (true, None) => Some(FragIndex::build(&lib, frag_tol)),
        (false, _) => None,
    };
    let stream_bins: Option<LogBins> = match (fragindex, prebuilt_bins) {
        (true, Some(b)) => Some(b),
        (true, None) => Some(match &fidx {
            Some(f) => f.bins().clone(),
            None => FragIndex::geometry(&lib, frag_tol),
        }),
        (false, _) => None,
    };
    let local_stats = LocalIndexStats::default();

    // The window groups, for the footprint guard and, on the streamed path, for the driver.
    let mut wgroups = Some(window_groups(&lib, scans));
    let streamed = !two_pass && stream_bins.is_some();
    // The footprint guard (`extract.max_footprint_gib`): estimate what the hit store will
    // hold at once, and refuse a layout that cannot fit before anything is probed.
    // The streamed path's hit budget (`extract.hit_budget_gib`, or what the memory budget
    // `extract.memory_budget_gib` leaves beside what is loaded) and the estimate per window it
    // plans the batches with.
    let memory = memory_budget(p.cfg, p.sibling_bands);
    let (budget_hits, load_hits) = {
        let groups = wgroups.as_deref().expect("just built");
        let loads = window_loads(groups, scans, &lib, guard, restrict.as_ref(), frag_tol);
        if win.library_fallback && p.cfg.windows_in_flight.is_none() {
            info!(
                windows_in_flight = groups_in_flight(p.cfg, has_im, true),
                "extract: the RT windows are the library fallback of a run without anchors; \
                 half the default windows in flight"
            );
        }
        let in_flight = groups_in_flight(p.cfg, has_im, win.library_fallback);
        let loaded = loaded_bytes(&lib, scans, ms1_scans, &win, restrict.as_ref());
        // The short tail a piece leaves for the next (`Footprint::of`) sits beside the bounded
        // waves, so a memory budget reserves it with the loaded bytes.
        let tail = FOOTPRINT_UNDERREAD
            * CAND_CHUNK as f64
            * loads
                .iter()
                .map(|l| l.hits / l.candidates.max(1) as f64)
                .fold(0.0, f64::max)
            * FOOTPRINT_HIT_BYTES;
        let budget_hits = streamed
            .then(|| hit_budget(p.cfg, p.sibling_bands, memory.map(|m| m.0), loaded + tail))
            .flatten();
        let load_hits: Vec<f64> = loads.iter().map(|l| l.hits).collect();
        let per_peak_claim = matches!(
            p.cfg.peak_claim,
            PeakClaim::WinnerPredictedIntensity | PeakClaim::Proportional
        );
        let fp = Footprint::of(
            loads,
            streamed,
            in_flight,
            scans.len(),
            budget_hits,
            per_peak_claim,
            loaded,
            memory,
        );
        check_footprint(&fp, p.cfg, p.sibling_bands, has_im)?;
        (budget_hits, load_hits)
    };
    if !streamed && !two_pass {
        wgroups = None;
    }

    // Peak-major accumulation. The fast path (single pass, fragment index, no candidate
    // allowlist) leaves `acc` empty and fills `stream_groups` instead; every other path
    // materialises the whole run here and is handed to the driver as one batch.
    let mut acc: HashMap<u32, Vec<Hit>> = HashMap::new();
    let mut stream_groups: Option<Vec<WinGroup>> = None;
    // Reused per-peak buffer of (candidate_id, local_frag_index, predicted_intensity).
    let mut claimants: Vec<(u32, u16, f32)> = Vec::new();
    // The same peak's candidates in a trace pad only (`Guard::pads`): empty without a pad.
    let mut trace_only: Vec<(u32, u16)> = Vec::new();
    // Per-candidate contested-peak stats under the co-elution arbitration, for the
    // non-destructive soft competition features. Populated only on the two-pass path.
    let mut contested: HashMap<u32, Contested> = HashMap::new();
    let claim_margin = p.cfg.peak_claim_margin as f32;

    if !two_pass {
        if stream_bins.is_some() {
            // Parallel across isolation-window groups (bit-identical to serial: the
            // cascade rt-sorts each candidate's hits before summing), with or without a
            // candidate allowlist: the allowlist is applied inside the probe, before the
            // peak claim, as on the serial path. Until 2026-09-18 an allowlist routed to
            // the serial path below, whose whole-run accumulator ignores
            // `windows_in_flight`; on a 35M-candidate immunopeptidomics library that was
            // a 325 GB, 2-hour extract, and on 83M candidates it aborted at 471 GB.
            // Streamed: the driver below probes the windows in batches and writes each
            // candidate out as soon as no later window can add a hit to it, so the whole
            // run's hits are never resident. Measured at 1.6 billion hits (35.9 GiB of
            // payload) on the HYE benchmark, which was 60% of extract's 61.3 GiB peak.
            stream_groups = wgroups.take();
        } else {
            let pr = Prober {
                fidx: fidx.as_ref(),
                lib: &lib,
                frag_tol,
            };
            for (si, scan) in scans.iter().enumerate() {
                let (lo, hi) = lib.candidate_range(scan.window.lower_mz, scan.window.upper_mz);
                if hi <= lo {
                    continue;
                }
                let (gim, sim) = (guard.scan_im(scan), scan.im.as_deref());
                let rt = scan.rt_seconds;
                let hs = si as u32;
                for (j, peak) in scan.peaks.iter().enumerate() {
                    let pim = gim.map(|v| v[j]);
                    let him = peak_hit_im(sim, j);
                    let inten = peak.intensity;
                    let obs_mz = peak.mz;
                    let q_mz = obs_mz as f64 / mass_off.factor_at(obs_mz as f64);
                    // Collect every co-isolated, in-RT-window candidate matching this
                    // peak, then apportion per the claim strategy. In wide DIA one peak
                    // matches many candidates (~98% of fragments collide).
                    claimants.clear();
                    trace_only.clear();
                    {
                        let mut push = |cid: u32, frag: u16, pi: f32| {
                            let c = cid as usize;
                            let inside = guard.admits(c, rt, pim);
                            if !inside && !guard.pads(c, rt, pim) {
                                return;
                            }
                            if let Some(s) = &restrict {
                                if !s.contains(cid) {
                                    return;
                                }
                            }
                            if inside {
                                claimants.push((cid, frag, pi));
                            } else {
                                trace_only.push((cid, frag));
                            }
                        };
                        pr.probe(None, q_mz, lo, hi, &mut push);
                    }
                    // Peaks in a trace pad only: full intensity, no claim.
                    for &(cid, frag) in &trace_only {
                        acc.entry(cid).or_default().push(Hit {
                            scan: hs,
                            frag,
                            inten,
                            obs_mz,
                            im: him,
                        });
                    }
                    if claimants.is_empty() {
                        continue;
                    }
                    let hit = Hit {
                        scan: hs,
                        frag: 0,
                        inten,
                        obs_mz,
                        im: him,
                    };
                    apply_claim(p.cfg.peak_claim, &claimants, hit, |cid, h| {
                        acc.entry(cid).or_default().push(h)
                    });
                }
            }
        }
    } else {
        // Two-pass co-elution peak-claim, parallelized across isolation windows
        // (each window's candidates interact only within it, so the two expensive
        // probing passes fan out over the ~150 windows).
        // CoelutionMultiCue ships non-destructive by default (cue-weighted split flows
        // into the contested/apportioned FEATURES only). It becomes destructive, rewriting
        // the extracted intensities so ALL downstream features recompute on the competed
        // evidence, only when `claim_cues.reassign` is set (entrapment-gated).
        let reassign = matches!(
            p.cfg.peak_claim,
            PeakClaim::CoelutionWinner
                | PeakClaim::CoelutionProportional
                | PeakClaim::CoelutionWinnerMargin
                | PeakClaim::CoelutionDemix
                | PeakClaim::CoelutionShadow
        ) || (matches!(p.cfg.peak_claim, PeakClaim::CoelutionMultiCue)
            && p.cfg.claim_cues.reassign);
        let (a, c) = extract_twopass_windows(
            fidx.as_ref(),
            &lib,
            scans,
            &wgroups.take().expect("kept for the two-pass path"),
            guard,
            rt_cal,
            ms1_scans,
            &ms1_rts,
            &mass_off,
            frag_tol,
            p.cfg,
            restrict.as_ref(),
            reassign,
            claim_margin,
        );
        acc = a;
        contested = c;
    }
    if stream_groups.is_none() {
        info!(
            materialized = acc.len(),
            "extract: candidates with evidence"
        );
    }
    if stream_groups.is_none() {
        // The whole-run hit accumulator is the largest unattributed structure of the
        // stage: extract's sampled peak was 61.38 GiB against 3.8 GiB of named buffers
        // (docs/27 section 0). Payload, growth slack and the per-candidate spine are
        // reported apart because every hit arrives through `entry().or_default().push()`,
        // which grows geometrically, so the slack is not a rounding error.
        let (mut hits, mut cap) = (0usize, 0usize);
        for v in acc.values() {
            hits += v.len();
            cap += v.capacity();
        }
        let sz = std::mem::size_of::<Hit>();
        crate::memlog::report(
            "extract hit accumulator",
            &[
                ("hits_payload", hits * sz),
                ("growth_slack", cap.saturating_sub(hits) * sz),
                ("vec_spine", acc.len() * std::mem::size_of::<Vec<Hit>>()),
                (
                    "hashmap_table",
                    acc.capacity() * (std::mem::size_of::<(u32, Vec<Hit>)>() + 1),
                ),
            ],
        );
        info!(
            hits,
            candidates = acc.len(),
            hit_bytes = sz,
            hits_per_candidate = hits as f64 / acc.len().max(1) as f64,
            "mem: extract hit accumulator shape"
        );
    }

    // Cascade + apex per candidate.
    let scan_window = p.cfg.fixed_scan_window.max(1);

    // Chromatogram rows stream to parquet chunk by chunk (see the candidate loop below).
    // Hashed as it is written: the report's content hash then needs no read-back of the
    // run's largest artifact (docs/03_io_layer.md, "Hash on write"). The layout and the
    // encodings are the shared ones ([`crate::chromatograms::writer`]: the axis PLAIN).
    // Under v2 every row passes through one `Encoder` in table order, which counts the rows
    // to know where each row group starts, so it and the writer take the same row-group
    // size.
    let chrom_layout =
        crate::chromatograms::Layout::from_schema_version(p.cfg.chromatogram_schema)?;
    let chrom_rg_rows = crate::chromatograms::row_group_rows();
    if chrom_rg_rows != CHROM_ROW_GROUP_ROWS {
        info!(
            rows = chrom_rg_rows,
            "extract: chromatogram row groups resized by {}",
            crate::chromatograms::ROW_GROUP_ROWS_ENV
        );
    }
    // On 4D data the writer encodes whole row groups as codec-pool jobs while the next fills
    // (`TableWriter::with_row_groups_in_flight`, bounded by the codec pool; same bytes): the
    // one writer thread was the whole of a HYE diaPASEF extract after its first 20 s
    // (docs/35_diapasef.md). A 3D table is written as it always was.
    let mut chrom_writer =
        crate::chromatograms::writer(p.out_chrom, chrom_rg_rows, chrom_layout).with_content_hash();
    if has_im {
        chrom_writer =
            chrom_writer.with_row_groups_in_flight(crate::chromatograms::ROW_GROUPS_IN_FLIGHT);
    }
    let mut chrom_encoder = crate::chromatograms::Encoder::new(chrom_rg_rows);
    // `extract.q1_traces`: the cycle-trace table, in the same layout, through its own writer
    // and encoder.
    let q1t_writer = q1t.then(|| {
        crate::chromatograms::writer(&q1t_path, chrom_rg_rows, chrom_layout).with_content_hash()
    });
    let mut q1t_encoder = crate::chromatograms::Encoder::new(chrom_rg_rows);

    // Deterministic output order (a HashMap's iteration order is randomized,
    // and downstream floating-point sums in the rescorer are order-sensitive).
    // Empty on the streamed path, where the driver gathers each flush's candidates out of
    // the CSR accumulator in ascending order instead.
    let mut cand_ids: Vec<u32> = acc.keys().cloned().collect();
    cand_ids.sort_unstable();

    // The eager accumulator is drained into CSR stores of `CAND_CHUNK` candidates at a
    // time, in the deterministic sorted order, and candidates are then processed in
    // parallel. Each candidate's work depends only on its own hits plus read-only
    // library/window/MS1 data, and every float reduction (apex sum, wsum, chromatogram
    // grids) is self-contained, so collecting the results in cand_ids order and appending
    // them serially below yields output (PSM rows and chromatogram rows) byte-identical to
    // the serial loop. The optional Pearson gate now allocates its two scratch vectors per
    // candidate (was a hoisted reused buffer) because buffers cannot be shared across
    // parallel candidates.

    // psms_extracted rows, streamed in `write_table`'s own chunks unless the demix pass
    // needs the whole table (see `PsmStream`). A chunk write that fails inside the loop
    // stops it; the error is kept here and returned once the chromatogram writer has been
    // stopped without publishing (`close_chromatograms`).
    let stream_psms = !p.cfg.emit_demix_features;
    let mut psms = PsmStream::new(p.out_psms, stream_psms, lib.global_offset, has_im);
    let mut psms_err: Option<anyhow::Error> = None;

    // Apex-scan lookup for spectrum-centric demixing (D2) and, on 4D data, for the apex
    // 1/K0 evidence (`apex_im_stats`): rt_bits -> scan indices. A lookup-only map, never
    // iterated. Built only when one of them needs it, so the default 3D path pays nothing.
    let rt_scan: HashMap<u64, Vec<u32>> = if p.cfg.emit_demix_features || has_im {
        let mut m: HashMap<u64, Vec<u32>> = HashMap::new();
        for (si, s) in scans.iter().enumerate() {
            m.entry(s.rt_seconds.to_bits()).or_default().push(si as u32);
        }
        m
    } else {
        HashMap::new()
    };

    // The scan groups of one candidate's hits, projected onto the covering windows' scan grid
    // within `[lo, hi]` when there is a grid: `(groups, their per-point 1/K0, grid, width)`.
    // Called once on the hits inside the candidate's RT window, which every score reads, and
    // under a trace pad once more on all its hits over the padded range, which only the
    // chromatogram traces read.
    let scan_groups =
        |cid: u32, hits: &mut [Hit], lo: f64, hi: f64| -> (ScanGroups, Vec<u16>, Vec<f64>, usize) {
            // Group hits into scan groups by RT (dedupe same fragment in a scan by max).
            // Probing walks a window's scans in ascending index, so the hits of a candidate are
            // already rt-ascending in the ordinary case; the sort then allocates scratch as large
            // as the vector itself for nothing. Equal-rt hits collapse to `max` per (rt, frag)
            // below either way, so skipping a sort that would not move anything is exact.
            if !hits
                .windows(2)
                .all(|w| hit_rt(scans, &w[0]) <= hit_rt(scans, &w[1]))
            {
                hits.sort_by(|a, b| hit_rt(scans, a).total_cmp(&hit_rt(scans, b)));
            }
            // Scan groups, dense (`ScanGroups`): per group its RT and each fragment's max
            // observed intensity. The per-group fragment order is the ordinal order, as the
            // `BTreeMap` per group this replaces fixed it, so the f32 apex sum is
            // deterministic and unchanged.
            let width = hits.iter().map(|h| h.frag as usize + 1).max().unwrap_or(0);
            let mut groups = ScanGroups::new(width);
            // With the per-point 1/K0 written: the 1/K0 (`Hit::im`, x 1e4) of the hit each
            // (scan group, fragment) intensity came from, `groups x width`, laid out as the group
            // values and moved with them, 0 where no hit set it. Empty otherwise, and nothing
            // below touches it.
            let mut group_im: Vec<u16> = Vec::new();
            for h in hits.iter() {
                let h_rt = hit_rt(scans, h);
                match groups.rt.last() {
                    Some(&rt) if (rt - h_rt).abs() < 1e-9 => {
                        let i = groups.len() - 1;
                        // The 1/K0 follows the kept intensity: it is replaced exactly when
                        // `merge_max` replaces the value, which for a fragment first seen in this
                        // group means against 0.0.
                        if chrom_im && h.inten > groups.or_zero(i, h.frag) {
                            group_im[i * width + h.frag as usize] = h.im;
                        }
                        groups.merge_max(i, h.frag, h.inten);
                    }
                    _ => {
                        groups.push_group(h_rt);
                        let i = groups.len() - 1;
                        groups.insert(i, h.frag, h.inten);
                        if chrom_im {
                            group_im.resize(group_im.len() + width, 0);
                            group_im[i * width + h.frag as usize] = h.im;
                        }
                    }
                }
            }

            // Acquisition scan grid: the covering isolation-window scans within the
            // RT window. Project the sparse hit-groups onto it so apex counting and
            // the co-elution run see MISSING acquisition scans (count 0, and they
            // break a run) rather than only scans that happened to carry a hit. When
            // no covering-window grid is available, fall back to the sparse groups.
            let grid: Vec<f64> = if !windows.is_empty() {
                let pm = lib.prec_mz[cid as usize];
                // `windows` is sorted by lower m/z, so a covering window has
                // `lower_mz <= pm` AND, since its width is at most `window_max_width`,
                // `lower_mz >= pm - window_max_width`. Binary-search that span instead of
                // scanning all ~150 windows per candidate; the membership test inside the
                // span is unchanged, so the same windows contribute in the same order.
                let s = windows.partition_point(|w| w.0 < pm - window_max_width);
                let e = windows.partition_point(|w| w.0 <= pm);
                let mut g: Vec<f64> = Vec::new();
                let mut covering = 0usize;
                for (wl, wu, rts) in &windows[s..e] {
                    if *wl <= pm && pm <= *wu {
                        let a = rts.partition_point(|&r| r < lo);
                        let b = rts.partition_point(|&r| r <= hi);
                        g.extend_from_slice(&rts[a..b]);
                        covering += 1;
                    }
                }
                // One covering window contributes one already-ascending slice of its own
                // sorted scan RTs, which is the overwhelmingly common case; only an overlap
                // of two windows needs the merge sorting.
                if covering > 1 {
                    g.sort_by(|a, b| a.total_cmp(b));
                }
                // By bit pattern, which is what the merge below matches on: `dedup()` (`==`)
                // dropped +0.0 after -0.0 and kept every NaN.
                g.dedup_by(|a, b| a.to_bits() == b.to_bits());
                g
            } else {
                Vec::new()
            };
            if !grid.is_empty() {
                let mut aligned = ScanGroups::empty_on(&grid, width);
                // The 1/K0 moves with its group, a whole row at a time.
                let mut aligned_im: Vec<u16> = if chrom_im {
                    vec![0; grid.len() * width]
                } else {
                    Vec::new()
                };
                // Both sides are ascending (`grid` is sorted and deduplicated; the scan groups
                // were built from rt-sorted hits), so this is a merge rather than a per-
                // candidate `HashMap` of the grid. The match is still on the exact bit
                // pattern, so a group whose RT is not a grid RT is dropped exactly as before.
                let mut j = 0usize;
                for i in 0..groups.len() {
                    let rt = groups.rt(i);
                    // `total_cmp`, the order `grid` is sorted in: `<` does not step from
                    // -0.0 to +0.0 and never steps over a NaN.
                    while j < grid.len() && grid[j].total_cmp(&rt).is_lt() {
                        j += 1;
                    }
                    if j < grid.len() && grid[j].to_bits() == rt.to_bits() {
                        aligned.copy_group(j, &groups, i);
                        if chrom_im {
                            aligned_im[j * width..(j + 1) * width]
                                .copy_from_slice(&group_im[i * width..(i + 1) * width]);
                        }
                        j += 1;
                    }
                }
                groups = aligned;
                group_im = aligned_im;
            }
            (groups, group_im, grid, width)
        };

    // Rows of a skeleton table left as zeros for retrace (`ExtractParams::retrace_skeleton`).
    let skeleton_rows = std::sync::atomic::AtomicU64::new(0);
    // Candidates the support gate kept at another of their peaks (`extract.gate_support_peaks`).
    let support_moved = std::sync::atomic::AtomicU64::new(0);
    let per_candidate = |cid: u32, hits: &mut [Hit]| -> Vec<CandOut> {
        // Under a trace pad the candidate's hits reach `trace_pad_s` beyond its window. Every
        // score below reads only the hits inside the window, which are exactly the hits the
        // unpadded extraction collects (the pad admits no peak to a claim, `Guard::pads`);
        // all of them are kept for the chromatogram traces.
        let (lo_c, hi_c) = (rt_lo[cid as usize], rt_hi[cid as usize]);
        let mut inner: Vec<Hit>;
        let (hits, padded_hits): (&mut [Hit], Option<&mut [Hit]>) = if trace_pad_s > 0.0 {
            inner = hits
                .iter()
                .filter(|h| {
                    let t = hit_rt(scans, h);
                    !(t < lo_c || t > hi_c)
                })
                .copied()
                .collect();
            (&mut inner[..], Some(hits))
        } else {
            (hits, None)
        };
        // distinct matched fragments (tier b), as a bitmask over the candidate's local
        // fragment ordinals rather than a sorted, deduplicated `u16` per hit.
        let mut distinct = FragSet::default();
        for h in hits.iter() {
            distinct.insert(h.frag);
        }
        let n_distinct = distinct.len();
        if n_distinct < p.cfg.presence_min_matched.max(1) {
            return Vec::new();
        }

        let (groups, group_im, grid, width) = scan_groups(cid, hits, lo_c, hi_c);

        let (fmzs0, fints0, _) = lib.cand_frags(cid);

        // Apex: the scan group with the most distinct matched fragments, allowing
        // scans within `apex_count_tol` of that maximum (so a slightly-lower-count
        // but much more intense scan can still win), then the one maximizing the
        // summed intensity of its 3 most intense fragments. This is the diagnostic-
        // plot apex; robust to a bright single-fragment interferent that would win a
        // pure max-summed-intensity apex in chimeric DIA.
        // Distinct-fragment count per scan group, optionally smoothed by a centered
        // rolling SUM (`apex_count_window`). Low-intensity fragments flicker in/out
        // scan-to-scan; a single-scan count then spikes at noise scans and misplaces
        // the apex. The rolling sum makes the apex land in the region of *sustained*
        // fragment presence. It is deliberately a sum, not a mean: the window is
        // truncated at the profile edges, so interior positions accumulate more than
        // edge positions, which center-weights the apex toward the RT-window centre
        // (~= the predicted RT). That mild RT-prior steers off off-centre interfering
        // peaks; measured, sum beats mean by ~+300 IDs on the AIF file. Window 1
        // reproduces the exact per-scan-count behavior.
        let counts: Vec<usize> = (0..groups.len()).map(|i| groups.count(i)).collect();
        let w = p.cfg.apex_count_window.max(1);
        let r = w / 2;
        let sigma = p.cfg.apex_gaussian_sigma_scans;
        // Smoothed per-scan fragment-count score. Default is the truncated
        // rolling SUM (`apex_count_window`); with `apex_gaussian_sigma_scans` > 0
        // a Gaussian matched filter (radius 3*sigma) is used instead. Both are
        // deterministic and reduce to the raw per-scan count when disabled.
        let smoothed: Vec<f64> = if sigma > 0.0 {
            gaussian_smoothed(&counts, sigma)
        } else if w <= 1 {
            counts.iter().map(|&c| c as f64).collect()
        } else {
            (0..counts.len())
                .map(|i| {
                    let lo = i.saturating_sub(r);
                    let hi = (i + r).min(counts.len() - 1);
                    counts[lo..=hi].iter().sum::<usize>() as f64
                })
                .collect()
        };
        let maxc = smoothed.iter().copied().fold(0.0f64, f64::max);
        let thresh = (maxc - p.cfg.apex_count_tol as f64).max(0.0);
        // Optional Gaussian RT prior on the apex tiebreak: among count-qualified
        // scans, multiply the top-3 intensity by exp(-0.5*((rt - rt_pred_cal)/sigma)^2)
        // so a distant-from-prediction interferent inside a wide RT window cannot
        // define the apex. sigma = `apex_rt_prior_s`; 0 (or an unset rt_cal) disables it.
        let rt_prior_sigma = p.cfg.apex_rt_prior_s;
        let rt_cal_c = rt_cal[cid as usize];
        let use_prior = rt_prior_sigma > 0.0 && rt_cal_c > 0.0;
        // Signature-ion apex tiebreak: sum the OBSERVED intensity of the top-K
        // PREDICTED fragments (`apex_top_fragments`; 0 -> a default of 3) at each
        // qualifying scan, instead of the 3 brightest observed peaks. A bright
        // interferent on a non-signature ion can then no longer define the apex.
        let k_sig = if p.cfg.apex_top_fragments > 0 {
            p.cfg.apex_top_fragments
        } else {
            3
        };
        let sig: Vec<u16> = {
            let mut ord: Vec<usize> = (0..fints0.len()).collect();
            ord.sort_by(|&a, &b| crate::stats::cmp_desc_nan_last_f32(fints0[a], fints0[b]));
            ord.into_iter().take(k_sig).map(|o| o as u16).collect()
        };
        let prior_at = |i: usize| -> f32 {
            if use_prior {
                (-0.5 * ((groups.rt(i) - rt_cal_c) / rt_prior_sigma).powi(2)).exp() as f32
            } else {
                1.0
            }
        };
        // Breadth of evidence (`apex_evidence_rank`): a chimeric-intensity spike cannot
        // outvote a scan where more of the peptide's own fragments co-elute. Under
        // `apex_refine_intensity` the count picks the region and intensity the scan: on a
        // tailing peak the rolling count peaks after the intensity maximum, so the count
        // alone puts the apex a scan late (docs/09, section 4 "Apex selection").
        let (apex_rt, apex_sum) = match pick_apex(
            &counts,
            &smoothed,
            thresh,
            |i| sig.iter().map(|&o| groups.or_zero(i, o)).sum(),
            prior_at,
            p.cfg.apex_refine_intensity.then_some(r),
        ) {
            // The apex reports the group's full intensity.
            Some(i) => (groups.rt(i), groups.sum(i)),
            None => (groups.rt(0), 0.0),
        };

        // Co-elution run: max consecutive scan groups with >= min_coelution frags.
        let mut best_run = 0usize;
        let mut cur = 0usize;
        for &n_here in &counts {
            if n_here >= p.cfg.presence_min_coelution.max(1) {
                cur += 1;
                best_run = best_run.max(cur);
            } else {
                cur = 0;
            }
        }

        // Acceptance (tier c): presence, consecutive-scan run, and matched
        // fraction of the predicted fragments (symmetric discriminator).
        let matched_fraction = n_distinct as f64 / (fmzs0.len().max(1) as f64);
        if n_distinct < p.cfg.presence_min_fragments.max(1)
            || best_run < scan_window
            || best_run < p.cfg.min_coelution_run
            || matched_fraction < p.cfg.min_matched_fraction
        {
            return Vec::new();
        }

        let c = lib.cand(cid);

        // MS1 apex isotope intensities at a given RT (nearest MS1 scan). Factored
        // so both the selected apex (rank 0) and any promoted alternate peak (#7)
        // compute their own MS1 evidence at their own apex RT. Computed BEFORE the
        // acceptance gate so MS1 evidence can rescue a candidate the single-scan
        // fragment-Pearson gate would otherwise reject.
        let ms1_at = |rt: f64| -> (Option<f64>, Option<f64>, Option<f64>, Option<f64>) {
            if ms1_scans.is_empty() {
                return (None, None, None, None);
            }
            let j = nearest_index(&ms1_rts, rt);
            let h = p.cfg.ms1_scan_halfwidth;
            let z = c.charge as f64;
            let sp = ISOTOPE_SPACING / z;
            let tol = prec_tol(p.cfg);
            let at = |mz: f64| Some(ms1_near(ms1_scans, j, h, mz * p.cfg.ms1_shift(), tol) as f64);
            (
                at(c.precursor_mz - sp),
                at(c.precursor_mz),
                at(c.precursor_mz + sp),
                at(c.precursor_mz + 2.0 * sp),
            )
        };
        let (o_ms1_m1, o_ms1_mono, o_ms1_i1, o_ms1_i2) = ms1_at(apex_rt);
        // Cheap MS1 support: mono present and the +1/mono ratio in a plausible
        // averagine band. Used only as the rescue signal for the Pearson gate.
        let ms1_support = {
            let mono = o_ms1_mono.unwrap_or(0.0);
            let i1 = o_ms1_i1.unwrap_or(0.0);
            mono > 0.0 && i1 > 0.0 && {
                let r = i1 / mono;
                (0.1..=1.5).contains(&r)
            }
        };

        // Optional tier-d Pearson gate (kept for configurability; matched fraction
        // above is the primary symmetric discriminator). With `ms1_rescue`, a
        // candidate that fails the single-scan fragment Pearson is kept when it has
        // adequate matched fragments AND MS1 isotope-pattern support.
        // The first group within 1e-9 s of the apex RT: the group the apex was read from.
        let apex_gi: Option<usize> =
            (0..groups.len()).find(|&i| (groups.rt(i) - apex_rt).abs() < 1e-9);
        // Spectral-agreement score closures, evaluated lazily: the acceptance gate
        // needs only the ACTIVE `gate_mode`'s score, and the four diagnostic scores
        // are computed only when `emit_gate_diagnostics` is set (see below), so the
        // default chain pays the same per-candidate cost as before this feature.
        // Built on first use: the default `window_mean` gate reads neither score.
        let apex_obs = std::cell::LazyCell::new(|| -> Option<Vec<f64>> {
            apex_gi.map(|gi| {
                (0..fmzs0.len())
                    .map(|k| groups.or_zero(gi, k as u16) as f64)
                    .collect()
            })
        });
        let pred_f64: Vec<f64> = fints0.iter().map(|x| *x as f64).collect();
        // Single-apex-scan intensity Pearson (1.0 when no apex scan resolved -> do
        // not reject on spectral agreement).
        let apex_pearson = || match &*apex_obs {
            Some(obs) => crate::stats::pearson(obs, &pred_f64),
            None => 1.0,
        };
        // spectral_entropy_similarity_sqrt of the apex spectrum (shared kernel in
        // features::entropy; best single target/decoy gate discriminator).
        let apex_entropy = || match &*apex_obs {
            Some(obs) => {
                crate::stages::features::entropy::spectral_entropy_similarity_sqrt(obs, &pred_f64)
            }
            None => 1.0,
        };
        let peak_spec = || peak_spectral_score(&groups, &sig, fints0);
        // Entropy similarity of the spectrum summed over the apex +-2 scans.
        let window_entropy = || {
            let summed = window_summed(&groups, &grid, apex_rt, fints0.len());
            if summed.iter().all(|&v| v <= 0.0) {
                0.0
            } else {
                crate::stages::features::entropy::spectral_entropy_similarity_sqrt(
                    &summed, &pred_f64,
                )
            }
        };
        let window_mean = || {
            window_mean_score(
                &window_summed(&groups, &grid, apex_rt, fints0.len()),
                &pred_f64,
                apex_rt,
                rt_cal[cid as usize],
                rt_lo[cid as usize],
                rt_hi[cid as usize],
                p.cfg.gate_rt_weight,
            )
        };
        // Computed at most once: the acceptance gate and the support gate both read it.
        let window_mean_once = std::cell::OnceCell::new();
        let window_mean = || *window_mean_once.get_or_init(window_mean);
        // `to_vec` only where the co-elution score is actually asked for (a non-default
        // gate mode, or the diagnostics), so the default chain never materialises it.
        let coel = || coelution_gate_score(&groups, &distinct.to_vec(), &sig, fints0);

        // A gate passes on `score >= minimum` and on nothing else: `score < minimum` is false
        // for a NaN score, which then passed every gate.
        let below = |score: f64, min: f64| {
            !matches!(
                score.partial_cmp(&min),
                Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
            )
        };
        if p.cfg.gate_min_score > 0.0 {
            // Acceptance gate. `gate_min_score` thresholds the ACTIVE gate_mode's
            // spectral-agreement score (plan Section 9): the legacy single-apex-scan
            // Pearson (one chimeric scan can dominate), the peak-integrated spectral
            // Pearson, the apex spectral-entropy similarity, the temporal co-elution
            // score, or Combined (both, more specific). Only the active score computes.
            let rejected = match p.cfg.gate_mode {
                GateMode::ApexPearson => below(apex_pearson(), p.cfg.gate_min_score),
                GateMode::PeakSpectral => below(peak_spec(), p.cfg.gate_min_score),
                GateMode::SpectralEntropy => below(apex_entropy(), p.cfg.gate_min_score),
                GateMode::Coelution => below(coel(), p.cfg.gate_min_score),
                GateMode::WindowEntropy => below(window_entropy(), p.cfg.gate_min_score),
                GateMode::WindowMean => below(window_mean(), p.cfg.gate_min_score),
                GateMode::Combined => {
                    below(peak_spec(), p.cfg.gate_min_score)
                        || below(coel(), p.cfg.gate_coelution_min)
                }
            };
            // The rescue needs no fragment floor of its own: `presence_min_fragments`
            // already held at the acceptance above.
            if rejected && !(p.cfg.ms1_rescue && ms1_support) {
                return Vec::new();
            }
        }
        // The 1/K0 evidence (psms_extracted v4) of a row with its apex at `rt`, the selected
        // apex and every promoted alternative alike. It depends only on the candidate, the
        // row's apex RT and the precursor m/z, so it is computed here, per accepted row,
        // rather than in a pass over the finished table, which is streamed out in chunks.
        // All `None` on 3D data.
        let im_at = |rt: f64| -> ApexIm {
            if !has_im {
                return ApexIm::default();
            }
            ApexIm {
                im_pred_cal: win
                    .im_cal
                    .as_ref()
                    .and_then(|v| v.get(cid as usize).copied().flatten()),
                ..apex_im_stats(
                    &lib,
                    scans,
                    &rt_scan,
                    ms1_scans,
                    &ms1_rts,
                    guard,
                    &mass_off,
                    frag_tol,
                    p.cfg,
                    cid,
                    rt,
                    c.precursor_mz,
                )
            }
        };

        // The selected apex's 1/K0 evidence, computed once: the support gate reads it on 1/K0
        // data, and the rank-0 row carries it.
        let im0_once = std::cell::OnceCell::new();
        let im0_of = || *im0_once.get_or_init(|| im_at(apex_rt));

        // The support gate (`extract.gate_support_min`): the window-mean score plus the
        // apex intensity and MS1 terms the `log_apex_intensity` and `log_mono_ms1` features
        // carry and, on spectra that carry 1/K0, three 1/K0 terms, without the MS1 rescue.
        // `support_base` is the first part, `support_im` subtracts the 1/K0 terms in the order
        // of the one expression they were, so the score keeps its bits; the 1/K0 terms are
        // never negative, so `support_base` bounds the score from above.
        let support_base =
            |wm: f64, sum: f32, mono: Option<f64>, i1: Option<f64>, i2: Option<f64>| {
                // `max(0.0)`: a negative or NaN intensity is no intensity, where
                // `ln(1 + x)` made the whole score NaN. The expression is otherwise the one
                // it was, so the score keeps its bits.
                let ms1 = match (mono, i1, i2) {
                    (Some(mono), Some(_), Some(_)) => (1.0 + mono.max(0.0)).ln(),
                    _ => 0.0,
                };
                let ln_apex = (1.0 + (sum as f64).max(0.0)).ln();
                if has_im {
                    wm + GATE_IM_INTENSITY_WEIGHT * ln_apex + GATE_IM_MS1_WEIGHT * ms1
                } else {
                    wm + GATE_SUPPORT_INTENSITY_WEIGHT * ln_apex + GATE_SUPPORT_MS1_WEIGHT * ms1
                }
            };
        let support_im = |base: f64, e: &ApexIm| {
            let abs_diff = |a: Option<f64>, b: Option<f64>, missing: f64| match (a, b) {
                (Some(a), Some(b)) if (a - b).is_finite() => (a - b).abs(),
                _ => missing,
            };
            base - GATE_IM_ERR_WEIGHT * abs_diff(e.apex_im, e.im_pred_cal, GATE_IM_ERR_MISSING)
                - GATE_IM_MAD_WEIGHT
                    * e.apex_im_mad
                        .filter(|v| v.is_finite())
                        .unwrap_or(GATE_IM_MAD_MISSING)
                - GATE_IM_MS1_ERR_WEIGHT
                    * abs_diff(e.ms1_apex_im, e.apex_im, GATE_IM_MS1_ERR_MISSING)
        };
        // The peak the support gate moved the apex to (`extract.gate_support_peaks`): its
        // group, MS1 isotopes and 1/K0 evidence. `None` keeps the selected apex.
        type Moved = (
            usize,
            (Option<f64>, Option<f64>, Option<f64>, Option<f64>),
            ApexIm,
        );
        let mut moved: Option<Moved> = None;
        if support_min > 0.0 {
            let base = support_base(window_mean(), apex_sum, o_ms1_mono, o_ms1_i1, o_ms1_i2);
            let support = if has_im {
                support_im(base, &im0_of())
            } else {
                base
            };
            if below(support, support_min) {
                if p.cfg.gate_support_peaks <= 1 || groups.is_empty() {
                    return Vec::new();
                }
                // The K best peaks of the count profile, judged at their own apexes; each
                // must pass the acceptance gate there as well, without the MS1 rescue.
                let count_prof: Vec<f32> = counts.iter().map(|&n| n as f32).collect();
                let mut best: Option<(f64, Moved)> = None;
                for pk in crate::peaks::enumerate_peaks(
                    &count_prof,
                    p.cfg.gate_support_peaks,
                    1.0 / 3.0,
                    0.1,
                ) {
                    let (gi, rt) = (pk.apex_idx, groups.rt(pk.apex_idx));
                    if rt.to_bits() == apex_rt.to_bits() {
                        continue;
                    }
                    let wm = window_mean_score(
                        &window_summed(&groups, &grid, rt, fints0.len()),
                        &pred_f64,
                        rt,
                        rt_cal[cid as usize],
                        rt_lo[cid as usize],
                        rt_hi[cid as usize],
                        p.cfg.gate_rt_weight,
                    );
                    if below(wm, p.cfg.gate_min_score) {
                        continue;
                    }
                    let ms1 = ms1_at(rt);
                    let base = support_base(wm, groups.sum(gi), ms1.1, ms1.2, ms1.3);
                    if below(base, support_min) {
                        continue;
                    }
                    let e = im_at(rt);
                    let sc = if has_im { support_im(base, &e) } else { base };
                    if sc >= support_min && best.as_ref().is_none_or(|b| sc > b.0) {
                        best = Some((sc, (gi, ms1, e)));
                    }
                }
                match best {
                    Some((_, m)) => moved = Some(m),
                    None => return Vec::new(),
                }
                support_moved.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        // Everything below reads the moved apex. The gate diagnostics
        // (`emit_gate_diagnostics`) stay those of the selected apex the gates judged first.
        let (apex_rt, apex_sum, apex_gi, (o_ms1_m1, o_ms1_mono, o_ms1_i1, o_ms1_i2)) = match &moved
        {
            Some((gi, ms1, _)) => (groups.rt(*gi), groups.sum(*gi), Some(*gi), *ms1),
            None => (
                apex_rt,
                apex_sum,
                apex_gi,
                (o_ms1_m1, o_ms1_mono, o_ms1_i1, o_ms1_i2),
            ),
        };

        // The per-fragment Q1 decision (`extract.q1_fragments`, `stages::q1frag`): the
        // candidate's library fragments as the decision reads them, and the decision of a row
        // with its apex at `rt` (the patch, the decision and the apex scan). `None` with the
        // key off.
        let q1f_cand: Option<q1frag::CandQ1> = q1f_ctx.as_ref().map(|x| {
            let (fm, fi, fnm) = lib.cand_frags(cid);
            let mzs: Vec<f64> = fm.iter().map(|&v| v as f64).collect();
            let preds: Vec<f64> = fi.iter().map(|&v| v as f64).collect();
            let zs: Vec<i32> = fnm
                .iter()
                .map(|&n| q1frag::frag_charge_of(lib.frag_name_str(n)))
                .collect();
            q1frag::CandQ1::new(
                x.model,
                c.precursor_mz,
                c.charge,
                apex_rt,
                &mzs,
                &zs,
                &preds,
                &|mz| mass_off.factor_at(mz),
            )
        });
        // `features.q1_precursor`: the unfragmented precursor's isotopes as the decision reads
        // them (`stages::q1score`).
        let q1p_cand: Option<q1frag::CandQ1> =
            q1f_ctx.as_ref().filter(|_| p.cfg.q1_precursor).map(|x| {
                q1frag::CandQ1::precursor(
                    x.model,
                    c.precursor_mz,
                    c.charge,
                    apex_rt,
                    crate::stages::q1score::PREC_ISOTOPES,
                    &|mz| mass_off.factor_at(mz),
                )
            });
        type Q1fAt = (q1frag::Patch, q1frag::Decision, usize);
        let q1f_at = |rt: f64| -> Option<Q1fAt> {
            let (x, cand) = (q1f_ctx.as_ref()?, q1f_cand.as_ref()?);
            let si = scan_at_rt(scans, rt, c.precursor_mz)?;
            let (pt, d) = x.at(cand, si, lo_c, hi_c)?;
            Some((pt, d, si))
        };
        let q1f_row = |r: Option<&Q1fAt>| -> Option<q1frag::Q1fRow> {
            let x = q1f_ctx.as_ref()?;
            let cand = q1f_cand.as_ref()?;
            use crate::stages::q1score;
            Some(match r {
                Some((pt, d, si)) => {
                    let mut row = q1frag::Q1fRow::of(d, cand, pt, x.grid.scan_cycle[*si]);
                    // The precursor's isotopes on the patch's own cells, then the scores.
                    let env = q1p_cand.as_ref().map(|pc| {
                        let pp = q1frag::read_patch(
                            x.grid,
                            x.scans,
                            pc,
                            pt.cycles.clone(),
                            pt.s0,
                            pt.ns(),
                            x.tol_ppm,
                        );
                        let (v, env) = q1score::precursor_scores(pt, d, &pp, pc, x.model);
                        row.q1p = v;
                        env
                    });
                    if p.cfg.q1_multiscale {
                        row.q1m = q1score::multiscale(pt, cand, d, x.model, env.as_deref());
                    }
                    // `features.q1_deconvolved`: the deconvolved evidence at the apex scan.
                    if let (true, Some(g)) = (p.cfg.q1_dec_features, q1_gate.as_ref()) {
                        let targets: Vec<f64> = cand.frags.iter().map(|f| f.target_mz).collect();
                        let preds: Vec<f64> = cand.frags.iter().map(|f| f.pred).collect();
                        row.q1d = crate::stages::q1dec::row_evidence(
                            g,
                            x.grid,
                            x.scans,
                            cid as usize,
                            *si,
                            c.precursor_mz,
                            &targets,
                            &preds,
                            x.tol_ppm,
                        );
                    }
                    row
                }
                None => {
                    let mut row = q1frag::Q1fRow::empty(cand.frags.len(), cand);
                    if p.cfg.q1_precursor {
                        row.q1p = q1score::empty_precursor();
                    }
                    if p.cfg.q1_multiscale {
                        row.q1m = q1score::empty_multiscale(p.cfg.q1_precursor);
                    }
                    if p.cfg.q1_dec_features {
                        row.q1d = crate::stages::q1dec::empty_evidence();
                    }
                    row
                }
            })
        };
        let q1f_0 = q1f_at(apex_rt);
        // `retrace.q1_repick`: extract's apex and the next peaks of the count profile (those
        // whose envelope does not hold the apex) are scored by the fragments that belong at
        // each (`q1frag::repick_score`), and the apex moves to the best one's 2D apex: the
        // cycle where its fragments that belong peak, at the step nearest their fitted Q1
        // centre whose window covers the precursor, when at least `Q1_REPICK_MIN_BELONG` of
        // them belong there. The apex scalars are read again there.
        let (mut row_apex_rt, mut row_apex_sum) = (apex_rt, apex_sum);
        let mut row_ms1 = (o_ms1_m1, o_ms1_mono, o_ms1_i1, o_ms1_i2);
        let mut q1f_out = q1f_row(q1f_0.as_ref());
        if p.cfg.q1_repick {
            if let (Some(x), Some(cand), Some(gi0), Some(own)) =
                (q1f_ctx.as_ref(), q1f_cand.as_ref(), apex_gi, q1f_0.as_ref())
            {
                let count_prof: Vec<f32> = counts.iter().map(|&n| n as f32).collect();
                // `retrace.q1_repick_peaks` peaks of the count profile (the `enumerate_peaks`
                // that `retain_top_peaks` writes; 0 compares none).
                let alts = crate::peaks::enumerate_peaks(
                    &count_prof,
                    p.cfg.q1_repick_peaks,
                    1.0 / 3.0,
                    0.1,
                );
                let mut best_score = q1frag::repick_score(&own.0, &own.1, cand);
                let mut best: Option<Q1fAt> = None;
                for pk in &alts {
                    if pk.start_idx <= gi0 && gi0 <= pk.end_idx {
                        continue;
                    }
                    if let Some(r) = q1f_at(groups.rt(pk.apex_idx)) {
                        let sc = q1frag::repick_score(&r.0, &r.1, cand);
                        if sc > best_score {
                            best_score = sc;
                            best = Some(r);
                        }
                    }
                }
                let chosen = best.as_ref().unwrap_or(own);
                let belong = chosen
                    .1
                    .class
                    .iter()
                    .filter(|&&k| k == q1frag::BELONGS)
                    .count();
                let target = (belong >= Q1_REPICK_MIN_BELONG)
                    .then(|| x.apex_scan(cand, &chosen.0, &chosen.1, c.precursor_mz))
                    .flatten()
                    .map(|si| scans[si].rt_seconds)
                    .and_then(|rt| group_at(&groups, rt).map(|gi| (rt, gi)));
                if let Some((rt, gi)) = target {
                    if rt.to_bits() != apex_rt.to_bits() {
                        row_apex_rt = rt;
                        row_apex_sum = groups.sum(gi);
                        row_ms1 = ms1_at(rt);
                        // The decision at the new apex (the patch centred on it).
                        let at_new = q1f_at(rt);
                        q1f_out = q1f_row(at_new.as_ref().or(Some(chosen)));
                        if let Some(r) = q1f_out.as_mut() {
                            r.moved_s = rt - apex_rt;
                        }
                    }
                }
            }
        }

        // Diagnostic scores (all four metrics, for the offline gate-metric
        // comparison). Computed and emitted ONLY when `emit_gate_diagnostics` is set,
        // so the default psms.parquet schema and per-candidate compute are unchanged
        // (sensitivity-program: default-off, byte-identical). Zero when off (the four
        // columns are not written).
        let (gate_apex, gate_peak_spectral, gate_coelution, gate_spectral_entropy) =
            if p.cfg.emit_gate_diagnostics {
                (apex_pearson(), peak_spec(), coel(), apex_entropy())
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
        let gate_window_mean = if p.cfg.emit_gate_diagnostics {
            window_mean()
        } else {
            0.0
        };

        // Soft competition features from the co-elution arbitration (all 0 when the
        // two-pass path did not run). contested_frac: fraction of contested INTENSITY
        // lost to better co-eluters. contested_count_frac: fraction of contested
        // fragment-PEAKS lost. apportioned_frac: fraction of contested intensity the
        // candidate retains under proportional apportionment (1 = keeps all, ~0 = a
        // peak-borrower stripped by its co-eluting competitors).
        let cst = contested.get(&cid).copied().unwrap_or_default();
        let contested_val = {
            let t = cst.won + cst.lost;
            if t > 0.0 {
                cst.lost / t
            } else {
                0.0
            }
        };
        let contested_count_frac = {
            let n = cst.n_won + cst.n_lost;
            if n > 0 {
                cst.n_lost as f64 / n as f64
            } else {
                0.0
            }
        };
        let apportioned_frac = {
            let t = cst.won + cst.lost;
            if t > 0.0 {
                cst.apportioned / t
            } else {
                0.0
            }
        };

        let (fmzs, fints, fnames) = lib.cand_frags(cid);

        // Per-fragment intensity-weighted observed m/z (for mass accuracy). Indexed by
        // the candidate-local ordinal rather than hashed: a fragment ordinal is
        // `0..n_frag` by construction, so the map was a hash table over a dense range.
        // An untouched entry keeps `sum_w == 0`, which takes the same theoretical-m/z
        // fallback the absent map entry took.
        let mut wsum: Vec<(f64, f64)> = vec![(0.0, 0.0); fmzs.len()]; // (sum w*mz, sum w)
        for h in hits.iter() {
            if let Some(e) = wsum.get_mut(h.frag as usize) {
                e.0 += h.obs_mz as f64 * h.inten as f64;
                e.1 += h.inten as f64;
            }
        }

        // The selected apex's 1/K0 evidence, computed once, before the traces: the rank-0 row
        // carries it, and a skeleton table (`ExtractParams::retrace_skeleton`) needs the
        // centre retrace will use to know which rows it rebuilds: this `apex_im`, or
        // `im_pred_cal` where that is not finite (`retrace::Skeleton`).
        let im0 = moved.map_or_else(im0_of, |m| m.2);
        let skel_centre = match im0.apex_im.filter(|v| v.is_finite()) {
            Some(v) => v,
            None => im0.im_pred_cal.unwrap_or(f64::NAN),
        };
        let mut skel_rows = 0u64;

        let mut chrom_rows: Vec<ChromOutputRow> = Vec::new();
        // The traces: from every hit over the padded range under a trace pad, otherwise the
        // groups every score read. Which fragments carry a trace is decided inside the window
        // either way (`observed` below), so a fragment seen only in the pad keeps the empty
        // trace of a never-observed one.
        let padded =
            padded_hits.map(|h| scan_groups(cid, h, lo_c - trace_pad_s, hi_c + trace_pad_s));
        let (t_groups, t_group_im, t_grid, t_width) = match &padded {
            Some((g, gi, gr, w)) => (g, &gi[..], &gr[..], *w),
            None => (&groups, &group_im[..], &grid[..], width),
        };

        // Emit chromatograms. When emit_window_grid is set, each fragment is sampled
        // on the full isolation-window scan grid (all scans of the covering window(s)
        // within the RT window), with 0.0 where the fragment is absent, so the elution
        // profile drops to zero between peaks (correct boundary calling downstream).
        //
        // The traces are read straight off the scan groups. In grid mode `groups` IS the
        // grid (it was rebuilt on it above, one entry per grid RT in the same order), so a
        // fragment's grid-sampled trace is its value in each group, and the RT axis is the
        // grid itself and the same for every fragment and for the MS1 XICs below: one
        // conversion instead of one per fragment. That replaces a `HashMap<u16,
        // Vec<(f64, f32)>>` over the whole candidate plus a `HashMap<u64, f32>` per
        // fragment, and produces the same values in the same order.
        let mut observed = FragSet::default();
        for i in 0..groups.len() {
            for f in groups.frags(i) {
                observed.insert(f);
            }
        }
        // Pad points on the f32 window bound are stored just outside it (`trace_rt`).
        let is_padded = padded.is_some();
        let grid_rt: Vec<f32> = t_grid
            .iter()
            .map(|&r| trace_rt(r, lo_c, hi_c, is_padded))
            .collect();
        // Emit a row for EVERY predicted transition so the feature families see the
        // full predicted set (a missing strong ion is penalized). An OBSERVED
        // fragment carries its grid-sampled (or sorted) trace; a NEVER-OBSERVED one
        // carries an EMPTY trace, NOT a grid-length zero vector. The empty trace
        // still yields obs_apex = 0 downstream, and keeps the total chromatogram
        // list-value count down (a grid-length zero per absent fragment would
        // bloat it needlessly; the column itself is now a 64-bit LargeList, so the
        // old ~2.1B 32-bit offset ceiling no longer applies).
        // obs m/z falls back to theoretical; harmless since mass-accuracy counts
        // only fragments with obs_apex > 0.
        for fi in 0..fmzs.len() {
            let frag = fi as u16;
            let (sm, sw) = wsum[fi];
            let obs_mz = if sw > 0.0 { sm / sw } else { fmzs[fi] as f64 };
            // A grid row retrace rebuilds from the raw events keeps its axis and gets zeros:
            // decided first, so its values are never read. The decision reads the row's
            // identity only (its grid axis is never empty), so the row is the one reading
            // then zeroing wrote. Sparse rows take the check below.
            let skeleton_grid = observed.contains(frag)
                && !t_grid.is_empty()
                && p.retrace_skeleton.is_some_and(|k| {
                    k.zeroes(
                        true,
                        c.precursor_mz,
                        skel_centre,
                        fmzs[fi] as f64,
                        lib.frag_name_str(fnames[fi]),
                        fints[fi],
                    )
                });
            let (rts, mut ints): (Vec<f32>, Vec<f32>) = if !observed.contains(frag) {
                (Vec::new(), Vec::new()) // absent predicted transition
            } else if skeleton_grid {
                (grid_rt.clone(), vec![0.0; t_groups.len()])
            } else if !t_grid.is_empty() {
                (
                    grid_rt.clone(),
                    (0..t_groups.len())
                        .map(|i| t_groups.or_zero(i, frag))
                        .collect(),
                )
            } else {
                // Sparse mode: the groups are already ascending in RT, so the trace is
                // the fragment's entries read in group order -- what the per-fragment
                // vector held before its (already-sorted) stable sort.
                let mut rts: Vec<f32> = Vec::new();
                let mut ints: Vec<f32> = Vec::new();
                for i in 0..t_groups.len() {
                    if let Some(v) = t_groups.get(i, frag) {
                        rts.push(trace_rt(t_groups.rt(i), lo_c, hi_c, is_padded));
                        ints.push(v);
                    }
                }
                (rts, ints)
            };
            // The per-point 1/K0, parallel to `ints` and read in the same group order in
            // both modes: the 1/K0 of the hit each intensity came from, and +0.0 wherever the
            // trace is +0.0 (an absent fragment in grid mode, or a hit of zero intensity), so
            // the v2 trim of the trace loses no 1/K0 and both layouts decode to the same list.
            // Empty for a never-observed fragment, as its trace is, and without `chrom_im`.
            let mut ims: Vec<f32> = if !chrom_im || !observed.contains(frag) {
                Vec::new()
            } else if skeleton_grid {
                vec![0.0; t_groups.len()]
            } else {
                let im_of = |gi: usize, v: f32| -> f32 {
                    if v.to_bits() == 0 {
                        0.0
                    } else {
                        t_group_im[gi * t_width + fi] as f32 * 1e-4
                    }
                };
                if !t_grid.is_empty() {
                    (0..t_groups.len())
                        .map(|gi| im_of(gi, t_groups.or_zero(gi, frag)))
                        .collect()
                } else {
                    (0..t_groups.len())
                        .filter_map(|gi| t_groups.get(gi, frag).map(|v| im_of(gi, v)))
                        .collect()
                }
            };
            // A row retrace rebuilds from the raw events keeps its axis and gets zeros: the
            // centroid values would be decoded only to be replaced.
            if skeleton_grid {
                skel_rows += 1;
            } else if let Some(k) = p.retrace_skeleton {
                let name = lib.frag_name_str(fnames[fi]);
                if k.zeroes(
                    !rts.is_empty(),
                    c.precursor_mz,
                    skel_centre,
                    fmzs[fi] as f64,
                    name,
                    fints[fi],
                ) {
                    ints.iter_mut().for_each(|x| *x = 0.0);
                    ims.iter_mut().for_each(|x| *x = 0.0);
                    skel_rows += 1;
                }
            }
            chrom_rows.push((
                cid,
                // Fragment names are interned in the library (a u16 dictionary id per
                // fragment instead of a String); materialise the String only here, for
                // the emitted chromatogram row.
                lib.frag_name_str(fnames[fi]).to_string(),
                fmzs[fi] as f64,
                obs_mz,
                fints[fi],
                rts,
                ints,
                ims,
            ));
        }

        // MS1 isotope XICs (mono/+1/+2) sampled on the same scan grid as the
        // fragments, so the features stage can correlate the MS1 precursor
        // envelope against the MS2 fragments over the elution peak (DIA-NN
        // Ms1.Profile.Corr class). Grid mode only; nearest MS1 scan per grid RT.
        if !ms1_scans.is_empty() && !t_grid.is_empty() {
            let sp = ISOTOPE_SPACING / c.charge as f64;
            let tol = prec_tol(p.cfg);
            // The MS1 scan nearest each grid point, the same for the three isotopes.
            let mut js: Option<Vec<usize>> = None;
            for (nm, dmz) in [("ms1_mono", 0.0), ("ms1_iso1", sp), ("ms1_iso2", 2.0 * sp)] {
                let lib_mz = c.precursor_mz + dmz;
                let mz = lib_mz * p.cfg.ms1_shift();
                // A row the retrace skeleton zeroes is rebuilt by retrace from the raw events
                // and its centroid values are never read, so they are not summed: the MS1
                // reads of these XICs were about half of extract's busy time on a HYE
                // diaPASEF run (gdb samples in `ms1_near`), every one of them then zeroed.
                // The decision reads the row's identity only, never its values, so the
                // table is the one the summing-then-zeroing wrote.
                let skeleton = p
                    .retrace_skeleton
                    .is_some_and(|k| k.zeroes(true, c.precursor_mz, skel_centre, mz, nm, 0.0));
                let ints: Vec<f32> = if skeleton {
                    skel_rows += 1;
                    vec![0.0; t_grid.len()]
                } else {
                    let js = js.get_or_insert_with(|| {
                        t_grid.iter().map(|&r| nearest_index(&ms1_rts, r)).collect()
                    });
                    ms1_xic(ms1_scans, js, p.cfg.ms1_scan_halfwidth, mz, tol)
                };
                // The MS1 XICs carry no per-point 1/K0. With the list written every row's list is
                // as long as its trace, so these hold +0.0, "no 1/K0", at every point.
                let ims: Vec<f32> = if chrom_im {
                    vec![0.0; ints.len()]
                } else {
                    Vec::new()
                };
                chrom_rows.push((cid, nm.to_string(), mz, mz, 0.0, grid_rt.clone(), ints, ims));
            }
        }

        // `extract.q1_traces`: the same rows on Q1 cycles (`chromatograms_q1.parquet`), from the
        // groups the traces read (padded or not), with each fragment's Q1 class at the row's
        // apex. The weights come from the candidate's calibrated model at its predicted
        // retention time; a candidate whose grid is not in the sweep (none on a regular sweep)
        // writes no cycle rows and is counted.
        let (mut chrom_q1, mut chrom_q1_class): (Vec<ChromOutputRow>, Vec<f32>) =
            (Vec::new(), Vec::new());
        if let (true, Some(x)) = (q1t, q1f_ctx.as_ref()) {
            let (fm, fi, fnm) = lib.cand_frags(cid);
            let mzs: Vec<f64> = fm.iter().map(|&v| v as f64).collect();
            let preds: Vec<f64> = fi.iter().map(|&v| v as f64).collect();
            let zs: Vec<i32> = fnm
                .iter()
                .map(|&n| q1frag::frag_charge_of(lib.frag_name_str(n)))
                .collect();
            let rc = rt_cal[cid as usize];
            let rt_ref = if rc.is_finite() && rc > 0.0 {
                rc
            } else {
                0.5 * (lo_c + hi_c)
            };
            let cw = q1frag::CandQ1::new(
                x.model,
                c.precursor_mz,
                c.charge,
                rt_ref,
                &mzs,
                &zs,
                &preds,
                &|mz| mass_off.factor_at(mz),
            );
            match cycle_groups(t_groups, scans, x.grid, c.precursor_mz, &cw, x.model) {
                Some(cg) => {
                    let crt: Vec<f32> = cg
                        .rt
                        .iter()
                        .map(|&r| trace_rt(r, lo_c, hi_c, is_padded))
                        .collect();
                    let cls = q1f_out.as_ref().map(|r| &r.class);
                    for fi in 0..fmzs.len() {
                        let frag = fi as u16;
                        let (sm, sw) = wsum[fi];
                        let obs_mz = if sw > 0.0 { sm / sw } else { fmzs[fi] as f64 };
                        let (rts, ints): (Vec<f32>, Vec<f32>) = if observed.contains(frag) {
                            (
                                crt.clone(),
                                (0..cg.groups.len())
                                    .map(|i| cg.groups.or_zero(i, frag))
                                    .collect(),
                            )
                        } else {
                            (Vec::new(), Vec::new())
                        };
                        chrom_q1.push((
                            cid,
                            lib.frag_name_str(fnames[fi]).to_string(),
                            fmzs[fi] as f64,
                            obs_mz,
                            fints[fi],
                            rts,
                            ints,
                            Vec::new(),
                        ));
                        chrom_q1_class
                            .push(cls.and_then(|v| v.get(fi).copied()).unwrap_or(f32::NAN));
                    }
                    if !ms1_scans.is_empty() {
                        let sp = ISOTOPE_SPACING / c.charge as f64;
                        let tol = prec_tol(p.cfg);
                        let js: Vec<usize> =
                            cg.rt.iter().map(|&r| nearest_index(&ms1_rts, r)).collect();
                        for (nm, dmz) in
                            [("ms1_mono", 0.0), ("ms1_iso1", sp), ("ms1_iso2", 2.0 * sp)]
                        {
                            let lib_mz = c.precursor_mz + dmz;
                            let mz = lib_mz * p.cfg.ms1_shift();
                            let ints = ms1_xic(ms1_scans, &js, p.cfg.ms1_scan_halfwidth, mz, tol);
                            chrom_q1.push((
                                cid,
                                nm.to_string(),
                                mz,
                                mz,
                                0.0,
                                crt.clone(),
                                ints,
                                Vec::new(),
                            ));
                            chrom_q1_class.push(f32::NAN);
                        }
                    }
                }
                None => {
                    q1t_failed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }

        // Top-K peak retention (opt-in; sensitivity_plan P1.1/P1.2). Enumerate peak
        // groups over the per-scan distinct-fragment COUNT profile (co-eluting
        // breadth, interference-resistant per the intensity-is-chimeric argument),
        // ranked by breadth-area. The PSM above still carries the selected apex, so
        // FDR is unchanged; these are extra candidate peaks for an offline peak-
        // selection model. Empty for K=1 (the default).
        let peaks: Vec<(u8, f64, f64, f64, f64, f64)> =
            if p.cfg.retain_top_peaks > 1 && !groups.is_empty() {
                let count_prof: Vec<f32> = counts.iter().map(|&c| c as f32).collect();
                crate::peaks::enumerate_peaks(&count_prof, p.cfg.retain_top_peaks, 1.0 / 3.0, 0.1)
                    .into_iter()
                    .map(|pk| {
                        (
                            pk.rank as u8,
                            groups.rt(pk.apex_idx),
                            groups.rt(pk.start_idx),
                            groups.rt(pk.end_idx),
                            counts[pk.apex_idx] as f64,
                            pk.area as f64,
                        )
                    })
                    .collect()
            } else {
                Vec::new()
            };

        // Spectrum-centric NNLS demixing at the selected apex (D2). Non-destructive:
        // emits interference-corrected features only. Gated; zero when off.
        //
        // Filled in a second pass below, not here: the whole problem is a function of
        // the apex SCAN, so solving it inside this per-candidate loop re-probed every
        // peak of that scan and re-ran the NNLS once per candidate sharing it.
        let (deconv_explained, deconv_active, deconv_share, deconv_collin, deconv_shadow) =
            (0.0, 0.0, 0.0, 0.0, 0.0);

        let rank0 = CandOut {
            cid,
            peak_rank: 0, // selected apex; ranks >= 1 added when promote_top_peaks > 1
            apex_rt: row_apex_rt,
            apex_int: row_apex_sum,
            n_match: n_distinct as i32,
            corun: best_run as i32,
            npred: fmzs0.len() as i32,
            calrt: rt_cal[cid as usize],
            win_lo: rt_lo[cid as usize],
            win_hi: rt_hi[cid as usize],
            mz: c.precursor_mz,
            contested: contested_val,
            contested_count_frac,
            apportioned_frac,
            z: c.charge,
            label: if c.is_decoy { "decoy" } else { "target" }.to_string(),
            base: c.base_peptide_id,
            pform: c.peptidoform.to_string(),
            prot: c.protein.to_string(),
            irt: c.predicted_irt,
            ms1_m1: row_ms1.0,
            ms1_mono: row_ms1.1,
            ms1_i1: row_ms1.2,
            ms1_i2: row_ms1.3,
            gate_apex: gate_apex as f32,
            gate_peak_spectral: gate_peak_spectral as f32,
            gate_coelution: gate_coelution as f32,
            gate_spectral_entropy: gate_spectral_entropy as f32,
            gate_window_mean: gate_window_mean as f32,
            deconv_explained: deconv_explained as f32,
            deconv_active: deconv_active as f32,
            deconv_share: deconv_share as f32,
            deconv_collin: deconv_collin as f32,
            deconv_shadow: deconv_shadow as f32,
            im: im0,
            q1f: q1f_out,
            chrom: chrom_rows,
            chrom_q1,
            chrom_q1_class,
            peaks,
        };
        skeleton_rows.fetch_add(skel_rows, std::sync::atomic::Ordering::Relaxed);
        if p.cfg.promote_top_peaks <= 1 || groups.is_empty() {
            return vec![rank0];
        }
        // Promote alternate chromatographic peaks (#7). Enumerate on the same
        // distinct-fragment COUNT profile as the diagnostic peaks (breadth of
        // co-elution, interference-resistant), exclude the envelope holding the
        // selected apex, gate each candidate peak by area fraction + apex-RT
        // separation + matched-fragment floor, and emit up to promote_top_peaks - 1
        // extra records. Each shares the candidate's chromatograms (emitted once on
        // rank 0, looked up by candidate_id downstream) and re-slices only its own
        // apex-dependent scalars + MS1; the features stage recomputes peak-shape and
        // co-elution features from the shared chrom windowed to each row's own apex.
        let count_prof: Vec<f32> = counts.iter().map(|&c| c as f32).collect();
        let alt_peaks =
            crate::peaks::enumerate_peaks(&count_prof, p.cfg.promote_top_peaks, 1.0 / 3.0, 0.1);
        // Reference area for the area gate: the enumerated envelope holding the
        // selected apex (0 disables the area gate if the apex is not a counted peak).
        let rank0_area = apex_gi
            .and_then(|gi| {
                alt_peaks
                    .iter()
                    .find(|pk| pk.start_idx <= gi && gi <= pk.end_idx)
            })
            .map(|pk| pk.area as f64)
            .unwrap_or(0.0);
        let mut out = vec![rank0];
        let mut rank: u8 = 1;
        for pk in &alt_peaks {
            if out.len() >= p.cfg.promote_top_peaks {
                break;
            }
            // Exclude the envelope containing the selected apex (rank 0).
            if let Some(gi) = apex_gi {
                if pk.start_idx <= gi && gi <= pk.end_idx {
                    continue;
                }
            }
            let alt_apex_rt = groups.rt(pk.apex_idx);
            if (alt_apex_rt - apex_rt).abs() < p.cfg.alt_peak_min_separation_s {
                continue;
            }
            if rank0_area > 0.0 && (pk.area as f64) < p.cfg.alt_peak_min_area_frac * rank0_area {
                continue;
            }
            // Distinct fragments across the alternate envelope: the size of the union of
            // its groups' fragment sets.
            let alt_distinct = groups.count_union(pk.start_idx, pk.end_idx);
            if alt_distinct < p.cfg.presence_min_matched.max(1) {
                continue;
            }
            let alt_apex_int: f32 = groups.sum(pk.apex_idx);
            let (a_m1, a_mono, a_i1, a_i2) = ms1_at(alt_apex_rt);
            let a_q1f = q1f_row(q1f_at(alt_apex_rt).as_ref());
            out.push(CandOut {
                cid,
                peak_rank: rank,
                apex_rt: alt_apex_rt,
                apex_int: alt_apex_int,
                n_match: alt_distinct as i32,
                corun: best_run as i32,
                npred: fmzs0.len() as i32,
                calrt: rt_cal[cid as usize],
                win_lo: rt_lo[cid as usize],
                win_hi: rt_hi[cid as usize],
                mz: c.precursor_mz,
                contested: contested_val,
                contested_count_frac,
                apportioned_frac,
                z: c.charge,
                label: if c.is_decoy { "decoy" } else { "target" }.to_string(),
                base: c.base_peptide_id,
                pform: c.peptidoform.to_string(),
                prot: c.protein.to_string(),
                irt: c.predicted_irt,
                ms1_m1: a_m1,
                ms1_mono: a_mono,
                ms1_i1: a_i1,
                ms1_i2: a_i2,
                gate_apex: gate_apex as f32,
                gate_peak_spectral: gate_peak_spectral as f32,
                gate_coelution: gate_coelution as f32,
                gate_spectral_entropy: gate_spectral_entropy as f32,
                gate_window_mean: gate_window_mean as f32,
                // Demix is a rank-0 apex feature; alternate peaks carry 0.
                deconv_explained: 0.0,
                deconv_active: 0.0,
                deconv_share: 0.0,
                deconv_collin: 0.0,
                deconv_shadow: 0.0,
                im: im_at(alt_apex_rt),
                q1f: a_q1f,
                chrom: Vec::new(), // shared per-candidate via the rank-0 row
                chrom_q1: Vec::new(),
                chrom_q1_class: Vec::new(),
                peaks: Vec::new(),
            });
            rank += 1;
        }
        out
    };

    // Process candidates in cid-ordered chunks: each chunk is parallel over its candidates
    // and, once collected (order-preserving), appended serially -- PSM scalars to the column
    // Vecs, chromatogram rows to a parquet writer running on its own thread. Output order is
    // exactly the old "collect everything, then flatten" order, but a chunk's trace payload
    // is freed as soon as it is encoded, instead of every trace of the run (plus a second
    // copy in the Arrow builders) being resident at one final write. The bounded channel
    // keeps at most a few chunks in flight between the extraction threads and the encoder.
    let mut n_accepted = 0u64;
    // The per-fragment Q1 decisions written (`extract.q1_fragments`): fragments by class, and
    // the rows whose apex `retrace.q1_repick` moved.
    let mut q1f_classes = [0u64; 3];
    let mut q1f_moved = 0u64;
    // Candidates that had at least one hit; counted as they are flushed on the streamed
    // path, where no whole-run accumulator exists to size.
    let mut n_materialized = 0u64;
    // Trace payload accounting: what one chunk holds between extraction and encoding is
    // the whole point of the incremental writer, so record the largest chunk alongside
    // the run total that the old "accumulate everything, then write" path held at once.
    let mut chrom_bytes_total = 0usize;
    let mut chrom_bytes_max_chunk = 0usize;
    // Top-K retained peaks (opt-in; empty for K=1).
    let (mut pk_cid, mut pk_rank): (Vec<u32>, Vec<i32>) = (Vec::new(), Vec::new());
    let (mut pk_apex, mut pk_start, mut pk_end): (Vec<f64>, Vec<f64>, Vec<f64>) =
        (Vec::new(), Vec::new(), Vec::new());
    let (mut pk_ev, mut pk_area): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    // The chromatogram writer runs on its own thread and cannot borrow the library, so the
    // band's offset travels with the chunks.
    let chrom_offset = lib.global_offset;
    // Writer-side timing (P0 instrumentation, log lines only): how long the extraction
    // side sat blocked in `tx.send` because both channel slots were full, against how long
    // the writer thread spent encoding. A large blocked time with a writer busy for most of
    // the stage means the serial encoder bounds extract; a small one means it does not.
    let mut chrom_send_blocked = std::time::Duration::ZERO;
    let mut chrom_chunks_sent = 0u64;
    // The streamed path's largest hand-off backlog over every batch (`HitBacklog`).
    let mut hit_backlog: Option<HitBacklog> = None;
    let (chrom_w, q1t_w) = std::thread::scope(|sc| -> Result<_> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<Col>>(2);
        // `extract.q1_traces`: the cycle-trace table's writer, on a thread of its own.
        let (qtx, qrx) = std::sync::mpsc::sync_channel::<Vec<Col>>(2);
        let q1t_thread = q1t_writer.map(|w0| {
            sc.spawn(move || -> Result<TableWriter> {
                let mut w = w0;
                for cols in qrx {
                    w.write_cols(cols)?;
                }
                Ok(w)
            })
        });
        // The writer is handed back unclosed: whether the table is published depends on
        // how the loop ended (`close_chromatograms`), which only this side knows.
        let writer = sc.spawn(move || -> Result<(TableWriter, std::time::Duration)> {
            let mut w = chrom_writer;
            let mut busy = std::time::Duration::ZERO;
            for cols in rx {
                let t = Instant::now();
                w.write_cols(cols)?;
                busy += t.elapsed();
            }
            Ok((w, busy))
        });
        // One flush of finished candidates: score them in parallel, append their PSM
        // rows, and hand their chromatogram rows to the writer thread. Called once per
        // window batch on the streamed path and once on the eager paths, so the code
        // that produces a row is the same either way. Returns false when the writer has
        // gone away; its error surfaces at the join below.
        let mut emit_batch = |mut cand_hits: Vec<(u32, &mut [Hit])>| -> bool {
            for chunk in cand_hits.chunks_mut(CAND_CHUNK) {
                let outs: Vec<Vec<CandOut>> = chunk
                    .par_iter_mut()
                    .map(|(cid, hits)| per_candidate(*cid, hits))
                    .collect();
                let mut ch = ChromChunk::default();
                let mut chq = ChromChunk::default();
                for mut r in outs.into_iter().flatten() {
                    n_accepted += 1;
                    let rcid = r.cid;
                    for (rank, apex, start, end, ev, area) in &r.peaks {
                        pk_cid.push(rcid);
                        pk_rank.push(*rank as i32);
                        pk_apex.push(*apex);
                        pk_start.push(*start);
                        pk_end.push(*end);
                        pk_ev.push(*ev);
                        pk_area.push(*area);
                    }
                    if let Some(q) = &r.q1f {
                        for &c in &q.class {
                            if let Some(n) = q1f_classes.get_mut(c as usize) {
                                *n += 1;
                            }
                        }
                        if q.moved_s != 0.0 {
                            q1f_moved += 1;
                        }
                    }
                    let chrom = std::mem::take(&mut r.chrom);
                    let chrom_q1 = std::mem::take(&mut r.chrom_q1);
                    let chrom_q1_class = std::mem::take(&mut r.chrom_q1_class);
                    if let Err(e) = psms.push(r, p.cfg) {
                        psms_err = Some(e);
                        return false;
                    }
                    // The cycle rows, in the sidecar's layout.
                    let qrows = &mut chq.rows;
                    for ((cc, nm, fmz, omz, pint, rt, it, _), cl) in
                        chrom_q1.into_iter().zip(chrom_q1_class)
                    {
                        qrows.cid.push(cc);
                        qrows.name.push(nm);
                        qrows.frag_mz.push(fmz);
                        qrows.frag_obs_mz.push(omz);
                        qrows.predicted_intensity.push(pint);
                        qrows.q1_class.push(cl);
                        if chrom_layout == crate::chromatograms::Layout::V2 {
                            match q1t_encoder.encode(cc, rt, it) {
                                Ok(e) => {
                                    qrows.rt.push(e.rt);
                                    qrows.intensity.push(e.intensity);
                                    qrows.trace_offset.push(e.trace_offset);
                                    qrows.trace_len.push(e.trace_len);
                                }
                                Err(e) => {
                                    psms_err = Some(e);
                                    return false;
                                }
                            }
                        } else {
                            qrows.rt.push(rt);
                            qrows.intensity.push(it);
                        }
                    }
                    let rows = &mut ch.rows;
                    for (cc, nm, fmz, omz, pint, rt, it, im) in chrom {
                        rows.cid.push(cc);
                        rows.name.push(nm);
                        rows.frag_mz.push(fmz);
                        rows.frag_obs_mz.push(omz);
                        rows.predicted_intensity.push(pint);
                        if chrom_layout == crate::chromatograms::Layout::V2 {
                            // The band-local id: the offset is added to every row alike,
                            // so it cannot change which rows share a candidate. With the
                            // per-point 1/K0 it is cut to the run its trace keeps;
                            // `encode_im(.., None)` is `encode`.
                            let im = chrom_im.then_some(im);
                            match chrom_encoder.encode_im(cc, rt, it, im) {
                                Ok(e) => {
                                    rows.rt.push(e.rt);
                                    rows.intensity.push(e.intensity);
                                    rows.trace_offset.push(e.trace_offset);
                                    rows.trace_len.push(e.trace_len);
                                    if chrom_im {
                                        rows.im.push(e.im);
                                    }
                                }
                                // A row the encoder refuses stops the loop like a failed
                                // psms write, and the table is abandoned the same way.
                                Err(e) => {
                                    psms_err = Some(e);
                                    return false;
                                }
                            }
                        } else {
                            rows.rt.push(rt);
                            rows.intensity.push(it);
                            if chrom_im {
                                rows.im.push(im);
                            }
                        }
                    }
                }
                let r = &ch.rows;
                let chunk_bytes = r.trace_bytes()
                    + crate::memlog::bytes_of(&r.cid)
                    + crate::memlog::bytes_of(&r.frag_mz)
                    + crate::memlog::bytes_of(&r.frag_obs_mz)
                    + crate::memlog::bytes_of(&r.predicted_intensity)
                    + crate::memlog::bytes_of(&r.trace_offset)
                    + crate::memlog::bytes_of(&r.trace_len)
                    + r.name.iter().map(|s| s.len()).sum::<usize>();
                chrom_bytes_total += chunk_bytes;
                chrom_bytes_max_chunk = chrom_bytes_max_chunk.max(chunk_bytes);
                // Hand the chunk's chromatogram rows to the writer thread. A send error means
                // the writer failed; its error surfaces at the join below. The columns are
                // built before the clock starts, so the timer holds only the wait for a
                // free channel slot.
                if q1t {
                    let qcols = chq.cols(chrom_offset, chrom_layout, false, true);
                    if qtx.send(qcols).is_err() {
                        return false;
                    }
                }
                let cols = ch.cols(chrom_offset, chrom_layout, chrom_im, false);
                let t_send = Instant::now();
                let sent = tx.send(cols);
                chrom_send_blocked += t_send.elapsed();
                chrom_chunks_sent += 1;
                if sent.is_err() {
                    return false;
                }
            }
            true
        };

        // Streamed path: probe a batch of windows, then flush everything the next batch
        // cannot touch. `acc_stream` therefore holds the hits of the windows in flight
        // rather than the hits of the run. `chunk` is the reusable gather buffer the
        // candidates are flushed through; it grows to one chunk's hits and is then reused,
        // so the flat accumulator is never copied whole.
        let mut acc_stream = HitAcc::default();
        let mut chunk = HitStore::default();
        let mut open_hits_max = 0usize;
        let mut batch_hits_max = 0u64;
        if let Some(groups) = stream_groups.as_ref() {
            // Counting the flushed candidates here rather than inside `emit_batch` keeps
            // the eager path below able to borrow `emit_batch` on its own.
            let mut flush = |c: Vec<(u32, &mut [Hit])>| -> bool {
                n_materialized += c.len() as u64;
                emit_batch(c)
            };
            let step = groups_in_flight(p.cfg, has_im, win.library_fallback);
            let mut gi = 0usize;
            // Matches collected per estimated match: under a memory budget assumed
            // `FOOTPRINT_UNDERREAD` until a batch has measured it, then the most seen so far
            // (never below 1, as the hit budget alone has always read it).
            let prior = if memory.is_some() {
                FOOTPRINT_UNDERREAD
            } else {
                1.0
            };
            let mut seen_scale: Option<f64> = None;
            let mut batch_no = 0usize;
            while gi < groups.len() {
                let est_scale = seen_scale.unwrap_or(prior).max(1.0);
                let upto = (gi + step).min(groups.len());
                // Everything below the next batch's first candidate is final: windows are
                // processed in ascending m/z and precursors are sorted by m/z, so no later
                // window can add a hit below `bound`. Within the batch, `accumulate_groups`
                // flushes each candidate sub-range as soon as every window has passed it,
                // so the accumulator holds a sub-range of the band rather than the band.
                let bound = groups.get(upto).map(|g| g.lo_cid).unwrap_or(u32::MAX);
                let hits_before = local_stats.hits.load(std::sync::atomic::Ordering::Relaxed);
                let (mut stopped, backlog) = accumulate_groups(
                    TaskProbe::Local {
                        lib: &lib,
                        bins: stream_bins
                            .as_ref()
                            .expect("the streamed path implies the fragindex geometry"),
                        tol_ppm: frag_tol,
                        stats: &local_stats,
                    },
                    p.sibling_bands,
                    &groups[gi..upto],
                    scans,
                    guard,
                    &mass_off,
                    p.cfg,
                    restrict.as_ref(),
                    bound,
                    budget_hits.map(|hits| HitBudget {
                        loads: &load_hits[gi..upto],
                        hits: hits / est_scale,
                    }),
                    &mut acc_stream,
                    &mut chunk,
                    &mut flush,
                );
                let batch_hits =
                    local_stats.hits.load(std::sync::atomic::Ordering::Relaxed) - hits_before;
                // The estimate reads low on dense spectra (0.39 on one diaPASEF run), so the
                // budget is read against the most matches per estimated match seen so far.
                let est: f64 = load_hits[gi..upto].iter().sum();
                if est > 0.0 {
                    let r = batch_hits as f64 / est;
                    seen_scale = Some(seen_scale.map_or(r, |s| s.max(r)));
                }
                // Under a budget, per batch, what the estimate said against what the probing
                // collected, and the process's resident memory after it (Linux): what the
                // budget planned against what it held.
                batch_no += 1;
                if budget_hits.is_some() {
                    let mem = crate::sched::memory_reading();
                    let gib = |b: u64| format!("{:.2}", b as f64 / GIB);
                    info!(
                        batch = batch_no,
                        windows = upto - gi,
                        estimated_hits = est.round() as u64,
                        hits = batch_hits,
                        hit_budget = budget_hits.map_or(0, |h| (h / est_scale).round() as u64),
                        rss_gib = mem.map_or("-".to_string(), |m| gib(m.resident)),
                        peak_rss_gib = mem.map_or("-".to_string(), |m| gib(m.peak)),
                        "extract: batch probed"
                    );
                }
                // Per batch at debug; the run's largest goes to the info line below.
                debug!(
                    windows = %format!("{gi}..{upto}"),
                    backlog_high_water_bytes = backlog.high_water_bytes,
                    largest_store_bytes = backlog.largest_store_bytes,
                    "extract: finished hit stores waiting to be merged, this batch"
                );
                hit_backlog = Some(hit_backlog.unwrap_or_default().max(backlog));
                gi = upto;
                open_hits_max = open_hits_max.max(acc_stream.n_hits());
                batch_hits_max = batch_hits_max.max(batch_hits);
                // Candidates past the batch's own sub-range grid (a window of this batch
                // can reach past the last window's range when the windows differ in width)
                // are final too, and the sub-range loop cannot have reached them.
                if !stopped
                    && flush_below(
                        &mut acc_stream.runs,
                        bound,
                        CAND_CHUNK,
                        false,
                        true,
                        &mut chunk,
                        &mut flush,
                    )
                {
                    stopped = true;
                }
                acc_stream.compact();
                if stopped {
                    break;
                }
            }
            crate::memlog::report(
                "extract hit accumulator (streamed)",
                &[
                    (
                        "largest_open_payload",
                        open_hits_max * std::mem::size_of::<Hit>(),
                    ),
                    (
                        "largest_handoff_backlog",
                        hit_backlog.unwrap_or_default().high_water_bytes,
                    ),
                ],
            );
            info!(
                materialized = n_materialized,
                windows = groups.len(),
                windows_in_flight = step,
                "extract: candidates with evidence"
            );
            {
                use std::sync::atomic::Ordering::Relaxed;
                info!(
                    tasks = local_stats.tasks.load(Relaxed),
                    index_builds = local_stats.builds.load(Relaxed),
                    hits = local_stats.hits.load(Relaxed),
                    largest_batch_hits = batch_hits_max,
                    postings = local_stats.postings.load(Relaxed),
                    library_fragments = lib.frag_mz.len(),
                    largest_task_index_bytes = local_stats.largest_bytes.load(Relaxed),
                    bins = stream_bins.as_ref().map(|b| b.n_bins).unwrap_or(0),
                    "extract: task-local fragment indexes"
                );
            }
        } else {
            // Eager paths: move each chunk of candidates out of the whole-run
            // `HashMap<u32, Vec<Hit>>` into the CSR buffer in ascending id order, freeing
            // the map's per-candidate vectors as they are consumed, so the flat copy never
            // coexists with the whole map.
            let mut i = 0usize;
            while i < cand_ids.len() {
                let end = (i + CAND_CHUNK).min(cand_ids.len());
                chunk.clear();
                for &cid in &cand_ids[i..end] {
                    let hits = acc.remove(&cid).expect("id came from the map");
                    chunk.push_segment(cid, &hits);
                }
                i = end;
                if !emit_batch(chunk.slices_mut()) {
                    break;
                }
            }
        }
        // A final empty chunk fixes the schema when no candidate was accepted at all. Not
        // after a failed psms_extracted write, whose table is abandoned below.
        if psms_err.is_none() {
            let _ = tx.send(ChromChunk::default().cols(0, chrom_layout, chrom_im, false));
            if q1t {
                let _ = qtx.send(ChromChunk::default().cols(0, chrom_layout, false, true));
            }
        }
        drop(tx);
        drop(qtx);
        let (w, writer_busy) = writer
            .join()
            .map_err(|_| anyhow::anyhow!("chromatogram writer thread panicked"))??;
        // The cycle-trace table is published (or abandoned) exactly as the chromatograms are.
        let qw = match q1t_thread {
            Some(h) => Some(
                h.join()
                    .map_err(|_| anyhow::anyhow!("cycle-trace writer thread panicked"))??,
            ),
            None => None,
        };
        // Neither is published here (`close_chromatograms`): after a failed psms_extracted
        // write both are dropped unclosed.
        if let Some(e) = psms_err.take() {
            return Err(e);
        }
        crate::memlog::report(
            "extract chromatogram traces",
            &[
                ("largest_chunk_in_flight", chrom_bytes_max_chunk),
                ("run_total_streamed", chrom_bytes_total),
            ],
        );
        info!(
            chunks = chrom_chunks_sent,
            send_blocked_ms = chrom_send_blocked.as_millis() as u64,
            writer_busy_ms = writer_busy.as_millis() as u64,
            "extract: chromatogram writer"
        );
        Ok((w, qw))
    })?;

    // Spectrum-centric NNLS demixing (D2), second pass: solve ONCE PER APEX SCAN.
    //
    // The design matrix, the observed vector and the NNLS solution depend only on the apex
    // scan; the candidate id merely selects a column. Solving inside the per-candidate loop
    // above therefore re-probed every peak of a scan, and re-ran the NNLS, once for every
    // candidate that apexed in it -- on a wide-window run that is a second full pass over
    // the spectra. Grouping by resolved scan index collapses it to one solve per scan.
    //
    // Exactly the same numbers as the per-candidate version: `demix_solve_scan` reproduces
    // the assembly verbatim, `demix_features_for` reproduces the per-candidate reads, and
    // the group key is the same scan the old code resolved from `(apex_rt, precursor_mz)`.
    // Rows are patched by candidate id in the output columns, so row order is untouched.
    if p.cfg.emit_demix_features {
        // Which candidates need a demix, grouped by the scan that serves them. BTreeMap so
        // the scan iteration order is deterministic.
        let mut by_scan: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        for i in 0..psms.rows.len() {
            if psms.rows.peak_rank[i] != 0 {
                continue;
            }
            if let Some(si) =
                demix_apex_scan(scans, &rt_scan, psms.rows.apex_rt[i], psms.rows.mz[i])
            {
                by_scan.entry(si).or_default().push(psms.rows.cid[i]);
            }
        }
        let n_scans = by_scan.len();
        let n_cands: usize = by_scan.values().map(|v| v.len()).sum();
        let scan_jobs: Vec<(usize, Vec<u32>)> = by_scan.into_iter().collect();
        let solved: Vec<Vec<(u32, DemixFeatures)>> = scan_jobs
            .par_iter()
            .map(|(si, cids)| {
                let scan = &scans[*si];
                match demix_solve_scan(
                    fidx.as_ref(),
                    &lib,
                    scan,
                    &mass_off,
                    frag_tol,
                    scan.rt_seconds,
                    guard,
                    p.cfg,
                ) {
                    Some(d) => cids
                        .iter()
                        .map(|&cid| (cid, demix_features_for(&d, cid)))
                        .collect(),
                    None => Vec::new(),
                }
            })
            .collect();
        let feats: HashMap<u32, (f64, f64, f64, f64, f64)> = solved.into_iter().flatten().collect();
        info!(
            scans_solved = n_scans,
            candidates = n_cands,
            "extract: demix features (one NNLS per apex scan)"
        );
        // Patch the rank-0 rows in place; the columns were filled in the chunk loop above.
        for i in 0..psms.rows.len() {
            if psms.rows.peak_rank[i] != 0 {
                continue;
            }
            if let Some(&(expl, act, share, collin, shadow)) = feats.get(&psms.rows.cid[i]) {
                psms.rows.deconv_expl[i] = expl as f32;
                psms.rows.deconv_act[i] = act as f32;
                psms.rows.deconv_share[i] = share as f32;
                psms.rows.deconv_collin[i] = collin as f32;
                psms.rows.deconv_shadow[i] = shadow as f32;
            }
        }
    }

    // The last, short chunk (or the one empty chunk that fixes the schema of an empty
    // table), then the footer. Unstreamed, the whole table goes through `write_table`,
    // which cuts the same chunks. The chromatograms, streamed to `p.out_chrom` during the
    // candidate loop, and the cycle traces are published after it (`close_chromatograms`).
    let ((psms_written, psms_write_busy), chrom_written) =
        close_chromatograms(chrom_w, psms.finish(p.cfg))?;
    let q1t_written = q1t_w.map(TableWriter::close_hashed).transpose()?;
    info!(
        rows = psms_written.rows,
        streamed = stream_psms,
        writer_busy_ms = psms_write_busy.as_millis() as u64,
        "extract: psms_extracted writer"
    );

    // Top-K retained peaks (opt-in, sensitivity_plan P1.1/P1.2). Written next to
    // the psms table only when retain_top_peaks > 1; one row per (candidate, peak).
    if !pk_cid.is_empty() {
        let pk_path = format!("{}.peaks.parquet", p.out_psms);
        let n_peaks = write_table(
            &pk_path,
            vec![
                Col::U32(
                    "candidate_id".into(),
                    pk_cid.iter().map(|c| c + lib.global_offset).collect(),
                ),
                Col::I32("peak_rank".into(), pk_rank),
                Col::F64("apex_rt".into(), pk_apex),
                Col::F64("start_rt".into(), pk_start),
                Col::F64("end_rt".into(), pk_end),
                Col::F64("evidence_count".into(), pk_ev),
                Col::F64("area".into(), pk_area),
            ],
        )?;
        info!(peaks = n_peaks, path = %pk_path, "extract: wrote top-K peak table");
    }

    let elapsed = t0.elapsed().as_millis();
    let mut stats = std::collections::BTreeMap::new();
    stats.insert("accepted".to_string(), json!(n_accepted));
    stats.insert("scan_window".to_string(), json!(scan_window));
    // Timing-dependent, like `elapsed_ms`; absent on the eager paths, which hand nothing off,
    // and on spectra without 1/K0, whose reports keep their keys (the log line has it).
    if let (Some(b), true) = (hit_backlog, has_im) {
        stats.insert(
            "hit_backlog".to_string(),
            json!({
                "high_water_bytes": b.high_water_bytes,
                "largest_store_bytes": b.largest_store_bytes,
            }),
        );
    }
    if q1f_ctx.is_some() {
        stats.insert(
            "q1_fragments".to_string(),
            json!({
                "fragments_absent": q1f_classes[q1frag::ABSENT as usize],
                "fragments_belong": q1f_classes[q1frag::BELONGS as usize],
                "fragments_interfered": q1f_classes[q1frag::INTERFERED as usize],
                "rows_repicked": q1f_moved,
            }),
        );
        info!(
            absent = q1f_classes[0],
            belong = q1f_classes[1],
            interfered = q1f_classes[2],
            repicked_rows = q1f_moved,
            "extract: per-fragment Q1 decisions written"
        );
    }
    let n_chrom = chrom_written.rows;
    let mut written: Vec<Written> = Vec::with_capacity(2);
    for (path, schema, file) in [
        (
            p.out_psms,
            artifact::psms_extracted_sep(
                has_im,
                false,
                p.cfg.q1_fragments.on(),
                false,
                p.cfg.q1_fragments.on()
                    && (p.cfg.q1_precursor || p.cfg.q1_multiscale || p.cfg.q1_dec_features),
                false,
            ),
            psms_written,
        ),
        (
            p.out_chrom,
            artifact::chromatograms(chrom_layout.version(), chrom_im),
            chrom_written,
        ),
    ] {
        let mut params = json!({
            "frag_tol_ppm": p.cfg.frag_tol_ppm,
            "effective_frag_tol_ppm": frag_tol,
            "frag_ppm_offset": frag_offset,
            "presence_min_fragments": p.cfg.presence_min_fragments,
            "presence_min_coelution": p.cfg.presence_min_coelution,
            "gate_min_score": p.cfg.gate_min_score,
            "gate_mode": p.cfg.gate_mode,
            "gate_coelution_min": p.cfg.gate_coelution_min,
            "scan_window": scan_window,
            "apex_count_window": p.cfg.apex_count_window,
            "instrument": instrument,
        });
        // On 4D data the reports carry convert's reader, so a stage that reads only these
        // artifacts (features, quant) resolves the TIMS predicate from them
        // (`instrument::spectra_has_im` on the artifact's path), and the resolved 1/K0
        // gate. A 3D report is what it always was.
        if has_im {
            if let Some(obj) = params.as_object_mut() {
                obj.insert("reader".into(), json!(crate::instrument::READER_TIMSRUST));
                obj.insert("im_gate".into(), json!(im_gate));
                obj.insert("prec_tol_ppm".into(), json!(prec_tol(p.cfg)));
            }
        }
        // The per-fragment Q1 decision's model, only under `extract.q1_fragments`, so a report
        // without it is unchanged; rescore's `shadow_q1` reads the reach, the step and the
        // offset tolerance from here.
        if let Some(x) = &q1f_ctx {
            if let Some(obj) = params.as_object_mut() {
                obj.insert(
                    "q1_fragments".into(),
                    json!({
                        "step_mz": x.model.step_mz,
                        "half_width_mz": x.model.half_width_mz,
                        "edge_width_mz": x.model.edge_width_mz,
                        "reach_mz": q1frag::reach_mz(x.model),
                        "offset_terms": x.model.offset_terms,
                        "tolerances": x.model.tolerances,
                        "patch_cycles": 2 * q1frag::PATCH_CYCLES + 1,
                        "profile_cycles": 2 * q1frag::PROFILE_CYCLES + 1,
                        "margin_steps": q1frag::MARGIN_STEPS,
                        "q1_repick": p.cfg.q1_repick,
                        "repick_peaks": p.cfg.q1_repick_peaks,
                    }),
                );
                // The unfragmented-precursor and multi-scale scores, only when one is on.
                if p.cfg.q1_precursor || p.cfg.q1_multiscale || p.cfg.q1_dec_features {
                    obj.insert(
                        "q1_scores".into(),
                        json!({
                            "precursor": p.cfg.q1_precursor,
                            "precursor_isotopes": crate::stages::q1score::PREC_ISOTOPES,
                            "multiscale": p.cfg.q1_multiscale,
                            "scales_steps": crate::stages::q1score::SCALES,
                            "deconvolved_evidence": p.cfg.q1_dec_features,
                        }),
                    );
                }
                // The cycle-trace table (`extract.q1_traces`), only when on.
                if q1t {
                    obj.insert(
                        "q1_traces".into(),
                        json!({
                            "table": Q1_TRACE_TABLE,
                            "candidates_without_cycles": q1t_failed
                                .load(std::sync::atomic::Ordering::Relaxed),
                        }),
                    );
                }
            }
        }
        // The Q1-deconvolved evidence (`features.q1_deconvolved`),
        // only then.
        if let Some(g) = &q1_gate {
            if let Some(obj) = params.as_object_mut() {
                obj.insert(
                    "q1_deconvolved".into(),
                    json!({
                        // The hard count went in 0.15.0; the key stays so reports keep their bytes.
                        "gate": false,
                        "features": p.cfg.q1_dec_features,
                        "tol_mz": g.tol_mz,
                        "step_mz": g.dec.step_mz,
                        "valley": crate::stages::q1dec::VALLEY,
                        "evidence_cycles": 2 * crate::stages::q1dec::EVIDENCE_CYCLES + 1,
                    }),
                );
            }
        }
        // The support gate, only when it is on, so a report without it is unchanged.
        if support_min > 0.0 {
            if let Some(obj) = params.as_object_mut() {
                obj.insert("gate_support_min".into(), json!(support_min));
                // The peaks it judges and the candidates it moved, only when K > 1.
                if p.cfg.gate_support_peaks > 1 {
                    obj.insert(
                        "gate_support_peaks".into(),
                        json!({
                            "k": p.cfg.gate_support_peaks,
                            "moved": support_moved.load(std::sync::atomic::Ordering::Relaxed),
                        }),
                    );
                }
            }
        }
        // A skeleton table says so in its own report, with the rows it left for retrace;
        // retrace refuses one it would not rebuild in full (`retrace::Skeleton`).
        if let (Some(k), true) = (p.retrace_skeleton, path == p.out_chrom) {
            if let Some(obj) = params.as_object_mut() {
                obj.insert(
                    crate::stages::retrace::Skeleton::PARAM.into(),
                    json!({
                        "ms1": k.ms1,
                        "rows": skeleton_rows.load(std::sync::atomic::Ordering::Relaxed),
                    }),
                );
            }
        }
        // The traces reach this far beyond each candidate's RT window
        // (`ExtractParams::trace_pad`); the features stage reads it from the chromatograms'
        // report and cuts every trace back to the window. Absent without a pad.
        if trace_pad_s > 0.0 {
            if let Some(obj) = params.as_object_mut() {
                obj.insert(
                    crate::chromatograms::TRACE_PAD_PARAM.into(),
                    json!(trace_pad_s),
                );
            }
        }
        let report = ArtifactReport {
            logical_name: schema.0.to_string(),
            schema_name: schema.0.to_string(),
            schema_version: schema.1,
            stage: "extract".to_string(),
            rows: file.rows,
            // Both files were hashed while they were written.
            content_hash: file.content_hash,
            params,
            stats: stats.clone(),
            model_identity: None,
            elapsed_ms: elapsed,
        };
        report.write_for(path)?;
        written.push(report.written());
    }

    // `extract.q1_traces`: the cycle-trace table's report (chromatograms v5 or v6).
    if let Some(qw) = &q1t_written {
        let report = ArtifactReport {
            logical_name: "chromatograms_q1".to_string(),
            schema_name: artifact::CHROMATOGRAMS.0.to_string(),
            schema_version: artifact::chromatograms_q1t(chrom_layout.version(), false, true).1,
            stage: "extract".to_string(),
            rows: qw.rows,
            content_hash: qw.content_hash.clone(),
            params: json!({
                "q1_traces": {
                    "of": p.out_chrom,
                    "candidates_without_cycles": q1t_failed.load(std::sync::atomic::Ordering::Relaxed),
                    "estimator": "least-squares amplitude of the covering steps under the calibrated Q1 profile at the expected centre",
                    "trace_pad_s": trace_pad_s,
                },
            }),
            stats: stats.clone(),
            model_identity: None,
            elapsed_ms: elapsed,
        };
        report.write_for(&q1t_path)?;
        info!(rows = qw.rows, path = %q1t_path, "extract: cycle-trace table written");
    }
    info!(
        accepted = n_accepted,
        chromatograms = n_chrom,
        elapsed_ms = elapsed,
        "extract: done"
    );
    let chrom = written.pop().expect("two reports written");
    let psms = written.pop().expect("two reports written");
    Ok((psms, chrom))
}

#[cfg(test)]
mod cand_mask_tests {
    use super::CandMask;

    /// The allowlist bitset must answer exactly what the `HashSet<u32>` answered for every
    /// id the probe can produce, which is every id in `0..ncand`.
    #[test]
    fn answers_the_same_as_the_hash_set() {
        let n = 1000usize;
        let ids: Vec<u32> = vec![0, 1, 63, 64, 65, 127, 128, 500, 999, 500];
        let reference: std::collections::HashSet<u32> = ids.iter().copied().collect();
        let mut mask = CandMask::new(n);
        for &c in &ids {
            mask.insert(c);
        }
        assert_eq!(
            mask.len(),
            reference.len(),
            "duplicates must not be counted"
        );
        for c in 0..n as u32 {
            assert_eq!(mask.contains(c), reference.contains(&c), "id {c}");
        }
    }

    /// An id past the library's candidate count cannot be asked about by the probe, so it
    /// must not panic and must not be stored.
    #[test]
    fn ids_outside_the_library_are_absent() {
        let mut mask = CandMask::new(64);
        mask.insert(5);
        mask.insert(64);
        mask.insert(u32::MAX);
        assert_eq!(mask.len(), 1);
        assert!(mask.contains(5));
        assert!(!mask.contains(64) && !mask.contains(u32::MAX));
    }

    /// An empty library gives an empty mask rather than an out-of-bounds write.
    #[test]
    fn an_empty_library_gives_an_empty_mask() {
        let mut mask = CandMask::new(0);
        mask.insert(0);
        assert_eq!(mask.len(), 0);
        assert!(!mask.contains(0));
    }
}

#[cfg(test)]
mod frag_set_tests {
    use super::{FragSet, FRAG_SET_BITS};

    /// The bitmask replaces "collect every hit's ordinal, sort, dedup", so it has to
    /// produce that vector, and its length, for any input.
    #[test]
    fn reproduces_sort_and_dedup() {
        for &case in &[
            &[][..],
            &[0][..],
            &[7, 7, 7][..],
            &[5, 1, 9, 1, 63, 64, 0, 9][..],
            &[511, 510, 0, 1, 64, 65, 128, FRAG_SET_BITS as u16 - 1][..],
        ] {
            let mut set = FragSet::default();
            for &f in case {
                set.insert(f);
            }
            let mut reference: Vec<u16> = case.to_vec();
            reference.sort_unstable();
            reference.dedup();
            assert_eq!(set.len(), reference.len(), "{case:?}");
            assert_eq!(set.to_vec(), reference, "{case:?}");
            for f in 0..600u16 {
                assert_eq!(set.contains(f), reference.contains(&f), "{case:?} frag {f}");
            }
        }
    }

    /// Ordinals past the inline mask spill to a sorted vector rather than panicking, and
    /// the two halves still read back as one ascending set.
    #[test]
    fn ordinals_past_the_mask_spill_in_order() {
        let case: Vec<u16> = vec![900, 3, 512, 900, 1200, 511, 512];
        let mut set = FragSet::default();
        for &f in &case {
            set.insert(f);
        }
        let mut reference = case.clone();
        reference.sort_unstable();
        reference.dedup();
        assert_eq!(set.to_vec(), reference);
        assert_eq!(set.len(), reference.len());
        assert!(set.contains(1200) && set.contains(3) && !set.contains(4));
    }
}

#[cfg(test)]
mod trace_rt_tests {
    use super::trace_rt;

    /// Under a trace pad, a point outside the window never rounds into the f32 window the
    /// features stage cuts back to, and a point inside always does; without a pad every point
    /// is its plain f32 value.
    #[test]
    fn pad_points_stay_outside_the_f32_window() {
        let (lo, hi) = (658.011151_f64, 667.565473_f64);
        let span = |v: f32| crate::chromatograms::window_span(&[v], lo, hi).len() == 1;
        // just outside each bound, within f32 rounding of it
        for t in [lo - 1e-9, hi + 1e-9] {
            assert!(t as f32 == lo as f32 || t as f32 == hi as f32, "{t}");
            assert!(
                !span(trace_rt(t, lo, hi, true)),
                "pad point {t} read as inside"
            );
            assert!(
                span(trace_rt(t, lo, hi, false)),
                "unpadded value of {t} changed"
            );
            assert!((trace_rt(t, lo, hi, true) as f64 - t).abs() < 2e-4);
        }
        // bounds that are exact f32 values, with points a few microseconds outside
        let (lo2, hi2) = (658.0_f64, 667.5_f64);
        for t in [lo2 - 4e-6, hi2 + 4e-6] {
            assert!(t as f32 == lo2 as f32 || t as f32 == hi2 as f32, "{t}");
            let v = trace_rt(t, lo2, hi2, true);
            assert!(
                crate::chromatograms::window_span(&[v], lo2, hi2).is_empty(),
                "{t}"
            );
        }
        // inside, at and near the bounds, and well outside
        for t in [lo, lo + 1e-9, 662.0, hi - 1e-9, hi] {
            assert!(span(trace_rt(t, lo, hi, true)), "in-window point {t} cut");
            assert_eq!(trace_rt(t, lo, hi, true), t as f32);
        }
        for t in [lo - 1.6, hi + 1.6] {
            assert_eq!(trace_rt(t, lo, hi, true), t as f32);
        }
        // unbounded windows
        assert_eq!(trace_rt(5.0, f64::NEG_INFINITY, f64::INFINITY, true), 5.0);
    }
}

#[cfg(test)]
mod covering_window_tests {
    /// The per-candidate grid used to scan every isolation window. The binary-searched
    /// span must select exactly the windows the scan did, for uneven widths and for
    /// precursors falling in a gap, or a candidate silently loses part of its scan grid.
    #[test]
    fn the_searched_span_holds_every_covering_window() {
        // Deliberately uneven: overlapping wide and narrow windows, plus a gap.
        let mut windows: Vec<(f64, f64)> = vec![
            (400.0, 404.0),
            (402.0, 426.0),
            (404.0, 408.0),
            (408.0, 412.0),
            (412.0, 413.0),
            (420.0, 430.0),
            (430.0, 470.0),
            (460.0, 461.0),
        ];
        windows.sort_by(|a, b| a.0.total_cmp(&b.0));
        let max_width = windows
            .iter()
            .map(|w| w.1 - w.0)
            .fold(0.0f64, |a, b| if b > a { b } else { a });
        let mut pms: Vec<f64> = Vec::new();
        for i in 0..2000 {
            pms.push(395.0 + i as f64 * 0.05);
        }
        for &w in &windows {
            pms.push(w.0);
            pms.push(w.1);
        }
        for pm in pms {
            let full: Vec<usize> = (0..windows.len())
                .filter(|&i| windows[i].0 <= pm && pm <= windows[i].1)
                .collect();
            let s = windows.partition_point(|w| w.0 < pm - max_width);
            let e = windows.partition_point(|w| w.0 <= pm);
            let span: Vec<usize> = (s..e)
                .filter(|&i| windows[i].0 <= pm && pm <= windows[i].1)
                .collect();
            assert_eq!(span, full, "pm {pm}");
        }
    }
}

#[cfg(test)]
mod mass_offset_tests {
    use super::MassOffset;

    #[test]
    fn scalar_and_grid_interpolation() {
        // Scalar offset: constant factor regardless of m/z.
        let s = MassOffset {
            scalar_ppm: 5.0,
            grid_mz: vec![],
            grid_ppm: vec![],
        };
        assert!((s.factor_at(500.0) - (1.0 + 5e-6)).abs() < 1e-12);
        // Grid: linear interpolation between points, clamped past the ends.
        let g = MassOffset {
            scalar_ppm: 0.0,
            grid_mz: vec![200.0, 400.0, 600.0],
            grid_ppm: vec![2.0, 4.0, 0.0],
        };
        assert!((g.factor_at(300.0) - (1.0 + 3e-6)).abs() < 1e-12); // 200->400: 2->4, mid = 3
        assert!((g.factor_at(400.0) - (1.0 + 4e-6)).abs() < 1e-12); // exact grid point
        assert!((g.factor_at(100.0) - (1.0 + 2e-6)).abs() < 1e-12); // clamp low
        assert!((g.factor_at(900.0) - 1.0).abs() < 1e-12); // clamp high (ppm 0)
    }
}

#[cfg(test)]
mod scan_group_tests {
    use super::ScanGroups;
    use std::collections::BTreeMap;

    type TreeGroups = Vec<(f64, BTreeMap<u16, f32>)>;

    /// The per-group trees `ScanGroups` replaced, built verbatim from `(rt, frag, inten)`
    /// hits in the order the per-candidate pass builds them.
    fn tree_groups(hits: &[(f64, u16, f32)]) -> TreeGroups {
        let mut groups: TreeGroups = Vec::new();
        for &(h_rt, frag, inten) in hits {
            match groups.last_mut() {
                Some((rt, map)) if (*rt - h_rt).abs() < 1e-9 => {
                    let e = map.entry(frag).or_insert(0.0);
                    if inten > *e {
                        *e = inten;
                    }
                }
                _ => {
                    let mut m = BTreeMap::new();
                    m.insert(frag, inten);
                    groups.push((h_rt, m));
                }
            }
        }
        groups
    }

    fn dense_groups(hits: &[(f64, u16, f32)]) -> ScanGroups {
        let width = hits.iter().map(|h| h.1 as usize + 1).max().unwrap_or(0);
        let mut groups = ScanGroups::new(width);
        for &(h_rt, frag, inten) in hits {
            match groups.rt.last() {
                Some(&rt) if (rt - h_rt).abs() < 1e-9 => {
                    let i = groups.len() - 1;
                    groups.merge_max(i, frag, inten);
                }
                _ => {
                    groups.push_group(h_rt);
                    let i = groups.len() - 1;
                    groups.insert(i, frag, inten);
                }
            }
        }
        groups
    }

    /// Every question the per-candidate pass asks of a scan group, asked of both forms.
    fn assert_same(tree: &TreeGroups, dense: &ScanGroups, what: &str) {
        assert_eq!(tree.len(), dense.len(), "{what}: group count");
        for (i, (rt, map)) in tree.iter().enumerate() {
            assert_eq!(rt.to_bits(), dense.rt(i).to_bits(), "{what}: rt {i}");
            assert_eq!(map.len(), dense.count(i), "{what}: count {i}");
            let keys: Vec<u16> = map.keys().copied().collect();
            assert_eq!(
                keys,
                dense.frags(i).collect::<Vec<_>>(),
                "{what}: frags {i}"
            );
            let tree_sum: f32 = map.values().sum();
            assert_eq!(
                tree_sum.to_bits(),
                dense.sum(i).to_bits(),
                "{what}: sum {i}"
            );
            for f in 0..(dense.width as u16 + 70) {
                assert_eq!(
                    map.get(&f).map(|v| v.to_bits()),
                    dense.get(i, f).map(f32::to_bits),
                    "{what}: group {i} frag {f}"
                );
            }
        }
    }

    /// Randomised hit lists with repeated RTs, RTs within 1e-9 s of each other (which the
    /// grouping merges), repeated fragments in a group, and intensities that are zero,
    /// negative, negative zero and NaN: the cases where "first hit inserts, later hits take
    /// the max starting from 0.0" differs from "take the max".
    #[test]
    fn dense_groups_answer_what_the_trees_answered() {
        let mut state = 0x5ca9_u64;
        let mut next = move |m: u64| -> u64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % m.max(1)
        };
        let specials = [0.0f32, -0.0, -3.5, f32::NAN, 1e-40, 7.25];
        for case in 0..300 {
            let width = 1 + next(if case % 5 == 0 { 140 } else { 14 }) as u16;
            let mut rt = 100.0f64;
            let mut hits: Vec<(f64, u16, f32)> = Vec::new();
            for _ in 0..next(80) {
                match next(4) {
                    0 => rt += 1.0 + next(3) as f64,
                    1 => rt += 1e-10, // same group
                    _ => {}
                }
                let inten = if next(6) == 0 {
                    specials[next(specials.len() as u64) as usize]
                } else {
                    next(1000) as f32 * 0.5
                };
                hits.push((rt, next(width as u64) as u16, inten));
            }
            let tree = tree_groups(&hits);
            let dense = dense_groups(&hits);
            assert_same(&tree, &dense, &format!("case {case}"));

            // The grid projection: a grid holding some of the group RTs and some others.
            let mut grid: Vec<f64> = tree
                .iter()
                .map(|(r, _)| *r)
                .filter(|_| next(3) != 0)
                .collect();
            for _ in 0..next(5) {
                grid.push(95.0 + next(200) as f64 * 0.5);
            }
            grid.sort_by(|a, b| a.total_cmp(b));
            grid.dedup();
            let mut aligned: TreeGroups = grid.iter().map(|&r| (r, BTreeMap::new())).collect();
            let mut j = 0usize;
            for (r, map) in tree.clone() {
                while j < grid.len() && grid[j] < r {
                    j += 1;
                }
                if j < grid.len() && grid[j].to_bits() == r.to_bits() {
                    aligned[j].1 = map;
                    j += 1;
                }
            }
            let mut dense_aligned = ScanGroups::empty_on(&grid, dense.width);
            let mut j = 0usize;
            for i in 0..dense.len() {
                let r = dense.rt(i);
                while j < grid.len() && grid[j] < r {
                    j += 1;
                }
                if j < grid.len() && grid[j].to_bits() == r.to_bits() {
                    dense_aligned.copy_group(j, &dense, i);
                    j += 1;
                }
            }
            assert_same(
                &aligned,
                &dense_aligned,
                &format!("case {case} on the grid"),
            );
            // The union count the promoted-peak gate takes over an envelope.
            if !aligned.is_empty() {
                let lo = next(aligned.len() as u64) as usize;
                let hi = lo + next((aligned.len() - lo) as u64) as usize;
                let mut set = std::collections::HashSet::new();
                for (_, m) in &aligned[lo..=hi] {
                    set.extend(m.keys().copied());
                }
                assert_eq!(set.len(), dense_aligned.count_union(lo, hi), "case {case}");
            }
        }
    }
}

#[cfg(test)]
mod coelution_tests {
    use super::{coelution_gate_score, peak_spectral_score, ScanGroups};

    fn g(rows: &[(f64, &[(u16, f32)])]) -> ScanGroups {
        ScanGroups::from_rows(rows)
    }

    #[test]
    fn coeluting_fragments_score_high() {
        // frags 0,1,2 all peak together at group index 2
        let groups = g(&[
            (0.0, &[(0, 1.0), (1, 1.0), (2, 1.0)]),
            (1.0, &[(0, 4.0), (1, 3.0), (2, 2.0)]),
            (2.0, &[(0, 9.0), (1, 8.0), (2, 5.0)]),
            (3.0, &[(0, 4.0), (1, 3.0), (2, 2.0)]),
            (4.0, &[(0, 1.0), (1, 1.0), (2, 1.0)]),
        ]);
        let s = coelution_gate_score(&groups, &[0, 1, 2], &[0, 1], &[10.0, 8.0, 5.0]);
        assert!(s > 0.95, "co-eluting fragments should score high, got {s}");
    }

    #[test]
    fn non_coeluting_interferent_drops_the_score() {
        // frags 0,1 co-elute; frag 2 (a strong-predicted interferent) sits off-peak
        let groups = g(&[
            (0.0, &[(0, 1.0), (1, 1.0), (2, 9.0)]),
            (1.0, &[(0, 4.0), (1, 3.0), (2, 0.0)]),
            (2.0, &[(0, 9.0), (1, 8.0), (2, 0.0)]),
            (3.0, &[(0, 4.0), (1, 3.0), (2, 0.0)]),
            (4.0, &[(0, 1.0), (1, 1.0), (2, 0.0)]),
        ]);
        let s = coelution_gate_score(&groups, &[0, 1, 2], &[0, 1], &[10.0, 8.0, 9.0]);
        assert!(
            s < 0.8,
            "a strong non-co-eluting interferent should lower the score, got {s}"
        );
    }

    #[test]
    fn too_few_scans_does_not_reject() {
        let groups = g(&[(0.0, &[(0, 5.0)]), (1.0, &[(0, 9.0)])]);
        assert_eq!(coelution_gate_score(&groups, &[0], &[0], &[10.0]), 1.0);
    }

    #[test]
    fn peak_spectral_high_when_integrated_pattern_matches() {
        // observed peak-summed spectrum (9:8:5 at apex, tails scale) matches predicted
        let groups = g(&[
            (0.0, &[(0, 1.0), (1, 1.0), (2, 1.0)]),
            (1.0, &[(0, 4.0), (1, 3.0), (2, 2.0)]),
            (2.0, &[(0, 9.0), (1, 8.0), (2, 5.0)]),
            (3.0, &[(0, 4.0), (1, 3.0), (2, 2.0)]),
            (4.0, &[(0, 1.0), (1, 1.0), (2, 1.0)]),
        ]);
        let s = peak_spectral_score(&groups, &[0, 1], &[19.0, 16.0, 11.0]);
        assert!(s > 0.99, "integrated pattern matches predicted, got {s}");
    }

    #[test]
    fn peak_spectral_recovers_fragment_absent_at_apex_scan() {
        // A real strong-predicted fragment (2) is momentarily unsampled at the apex
        // scan (DIA scan gap) but present across the rest of the peak. The single-scan
        // apex Pearson would see obs=0 for it and collapse; integrating over the peak
        // recovers its true contribution and matches the predicted 19:16:16.
        let groups = g(&[
            (0.0, &[(0, 1.0), (1, 1.0), (2, 2.0)]),
            (1.0, &[(0, 4.0), (1, 3.0), (2, 6.0)]),
            (2.0, &[(0, 9.0), (1, 8.0), (2, 0.0)]), // frag 2 unsampled at apex scan
            (3.0, &[(0, 4.0), (1, 3.0), (2, 6.0)]),
            (4.0, &[(0, 1.0), (1, 1.0), (2, 2.0)]),
        ]);
        let s = peak_spectral_score(&groups, &[0, 1], &[19.0, 16.0, 16.0]);
        assert!(
            s > 0.99,
            "peak integration should recover the off-apex fragment, got {s}"
        );
    }
}

/// The default acceptance gate (`window_mean`) and apex rule (`apex_evidence_rank`), and the
/// opt-in `apex_refine_intensity`, as tables.
#[cfg(test)]
mod apex_gate_tests {
    use super::*;

    /// [`pick_apex`] on unsmoothed counts (`apex_count_window` 1), within `tol` of the
    /// largest count, without an RT prior.
    fn apex(counts: &[usize], tol: usize, sig: &[f32], refine: Option<usize>) -> Option<usize> {
        let smoothed: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
        let thresh = (smoothed.iter().copied().fold(0.0, f64::max) - tol as f64).max(0.0);
        pick_apex(counts, &smoothed, thresh, |i| sig[i], |_| 1.0, refine)
    }

    #[test]
    fn the_count_picks_the_apex_and_intensity_breaks_its_ties() {
        // Equal counts: the signature intensity.
        assert_eq!(apex(&[3, 3, 3], 0, &[10.0, 50.0, 20.0], None), Some(1));
        // One fragment more outweighs any intensity.
        assert_eq!(apex(&[3, 4], 1, &[1e3, 1.0], None), Some(1));
        // Below the count tolerance a scan does not qualify, however bright.
        assert_eq!(apex(&[2, 4, 4], 1, &[1e6, 5.0, 6.0], None), Some(2));
        // Saturated f32: 6 + 5e6/(5e6 + 1) and 6 + 1e7/(1e7 + 1) both round to 7, so the
        // earlier scan wins at half the intensity. Pinned as it is: an f64 score would pick
        // the later one, and that change waits for its own measurement.
        assert_eq!(apex(&[6, 6], 0, &[5e6, 1e7], None), Some(0));
        // No qualifying scan.
        assert_eq!(apex(&[0, 0], 0, &[0.0, 0.0], None), None);
        // The RT prior decides between equal counts and intensities.
        let prior = [0.2f32, 0.9, 0.5];
        assert_eq!(
            pick_apex(&[3; 3], &[3.0; 3], 3.0, |_| 10.0, |i| prior[i], None),
            Some(1)
        );
    }

    #[test]
    fn intensity_picks_the_scan_inside_the_count_region() {
        // Counts within 1 of the maximum 4 form the region 1-4 (reach 0). The count's apex
        // is 2; the region's most intense scan, 1, takes it.
        let counts = [0, 3, 4, 4, 3, 0];
        assert_eq!(
            apex(&counts, 1, &[0.0, 9.0, 2.0, 1.0, 0.0, 0.0], None),
            Some(2)
        );
        assert_eq!(
            apex(&counts, 1, &[0.0, 9.0, 2.0, 1.0, 0.0, 0.0], Some(0)),
            Some(1)
        );
        // No signature fragment seen in the region: the count's apex stands (the region's
        // first scan used to take it).
        assert_eq!(apex(&counts, 1, &[0.0; 6], Some(0)), Some(2));
    }

    #[test]
    fn the_window_sums_the_apex_and_two_grid_scans_either_side() {
        // Hits at 100, 103 and 106 s on a 1 s acquisition grid: the scans between were
        // acquired and saw nothing, and they still count towards the +-2.
        let groups = ScanGroups::from_rows(&[
            (100.0, &[(0, 1.0), (1, 0.0)]),
            (103.0, &[(0, 1.0), (1, 10.0)]),
            (106.0, &[(0, 1.0), (1, 0.0)]),
        ]);
        let grid: Vec<f64> = (0..7).map(|k| 100.0 + k as f64).collect();
        assert_eq!(window_summed(&groups, &grid, 103.0, 2), vec![1.0, 10.0]);
        // An apex between grid scans takes the nearer one (102: 100-104) ...
        assert_eq!(window_summed(&groups, &grid, 101.6, 2), vec![2.0, 10.0]);
        // ... and at the edge of the grid the window is clipped (100-102).
        assert_eq!(window_summed(&groups, &grid, 100.0, 2), vec![1.0, 0.0]);
        // Without a grid, the apex group alone.
        assert_eq!(window_summed(&groups, &[], 106.0, 2), vec![1.0, 0.0]);
    }

    #[test]
    fn the_gaussian_filter_is_bounded_by_the_profile_and_unchanged_within_it() {
        // The filter as it stood, with the whole kernel.
        fn whole_kernel(counts: &[usize], sigma: f64) -> Vec<f64> {
            let radius = (sigma * 3.0).ceil() as usize;
            let kernel: Vec<f64> = (0..=2 * radius)
                .map(|k| {
                    let d = k as f64 - radius as f64;
                    (-0.5 * (d / sigma).powi(2)).exp()
                })
                .collect();
            (0..counts.len())
                .map(|i| {
                    let mut acc = 0.0;
                    for (k, &wt) in kernel.iter().enumerate() {
                        let idx = i as isize + k as isize - radius as isize;
                        if idx >= 0 && (idx as usize) < counts.len() {
                            acc += counts[idx as usize] as f64 * wt;
                        }
                    }
                    acc
                })
                .collect()
        }
        let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
        let counts: Vec<usize> = (0..23).map(|i| (i * 7 + 3) % 11).collect();
        // Narrower than the profile, as wide, and far wider (radius 3, 30, 300 and 3000
        // against 23 scans): the same bits.
        for sigma in [0.4, 1.0, 2.5, 10.0, 100.0, 1000.0] {
            for n in [0usize, 1, 2, 23] {
                assert_eq!(
                    bits(gaussian_smoothed(&counts[..n], sigma)),
                    bits(whole_kernel(&counts[..n], sigma)),
                    "sigma {sigma}, {n} scans"
                );
            }
        }
        // A sigma no kernel could be allocated for: every tap that lands has a weight of 1
        // to within rounding, so every scan reads the profile's total.
        for sigma in [1e8, 1e18, f64::MAX] {
            let got = gaussian_smoothed(&counts, sigma);
            let total = counts.iter().sum::<usize>() as f64;
            assert!(
                got.iter().all(|v| (v - total).abs() < 1e-6),
                "sigma {sigma}: {got:?}"
            );
        }
    }

    #[test]
    fn no_ms1_scan_has_no_neighbours() {
        assert_eq!(ms1_neighbours(0, 1, 0).count(), 0);
        assert_eq!(ms1_neighbours(5, 0, 0).count(), 0);
        assert_eq!(ms1_neighbours(0, 1, 3), 0..=1);
        assert_eq!(ms1_neighbours(2, 1, 3), 1..=2);
        assert_eq!(ms1_near(&[], 0, 1, 500.0, 10.0), 0.0);
    }

    #[test]
    fn the_window_mean_score() {
        let pred = [1.0, 0.5, 0.25];
        let score = |obs: &[f64], apex_rt: f64, cal: f64| {
            window_mean_score(obs, &pred, apex_rt, cal, 80.0, 140.0, 0.2)
        };
        let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
        // The prediction itself, at the calibrated RT: all three terms are 1.
        assert!(close(score(&pred, 100.0, 100.0), 1.0));
        // The RT term: the apex error over the half-width on its side, capped at 1, and
        // none without a finite window.
        assert!(close(score(&pred, 95.0, 100.0), 1.0 - 0.2 * 0.25));
        assert!(close(score(&pred, 120.0, 100.0), 1.0 - 0.2 * 0.5));
        assert!(close(score(&pred, 200.0, 100.0), 1.0 - 0.2));
        assert!(close(score(&pred, 200.0, f64::NAN), 1.0));
        // A non-finite apex has no RT error to weigh either; the score stays a number.
        assert!(close(score(&pred, f64::NAN, 100.0), 1.0));
        assert!(close(score(&pred, f64::INFINITY, 100.0), 1.0));
        // One fragment seen: the mean of its entropy similarity, coverage 1/1.75 and the
        // cosine of the square roots, 1/sqrt(1.75).
        let obs = [1.0, 0.0, 0.0];
        let ent = crate::stages::features::entropy::spectral_entropy_similarity_sqrt(&obs, &pred);
        let want = (ent + 1.0 / 1.75 + 1.0 / 1.75f64.sqrt()) / 3.0;
        assert!(close(score(&obs, 100.0, 100.0), want));
        // Nothing seen.
        assert_eq!(score(&[0.0; 3], 100.0, 100.0), 0.0);
    }
}

#[cfg(test)]
mod accumulate_tests {
    use super::*;
    use crate::index::{Candidate, Library};
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};

    /// `n` candidates in one isolation window, each with two fragments, m/z ascending.
    fn lib(n: usize) -> Library {
        let mut frag_mz = Vec::with_capacity(2 * n);
        let mut frag_int = Vec::with_capacity(2 * n);
        let mut frag_name_id = Vec::with_capacity(2 * n);
        let mut cands = Vec::with_capacity(n);
        for i in 0..n {
            let start = frag_mz.len();
            // Fragments are shared across candidates on purpose (300.0 + i % 97 * 1.37),
            // so a peak has many claimants and the sub-ranges all see work.
            for k in 0..2 {
                frag_mz.push((300.0 + ((i + 13 * k) % 97) as f64 * 1.37) as f32);
                frag_int.push(0.5 + 0.1 * k as f32);
                frag_name_id.push(k as u16);
            }
            let pmz = 400.0 + i as f64 * 1e-3;
            cands.push(Candidate {
                candidate_id: i as u32,
                base_peptide_id: i as u32,
                peptidoform: String::new(),
                charge: 2,
                precursor_mz: pmz,
                predicted_irt: 0.0,
                is_decoy: false,
                protein: String::new(),
                frag_start: start,
                n_frag: 2,
            });
        }
        Library::from_candidates(
            cands,
            frag_mz,
            frag_int,
            frag_name_id,
            vec!["b".to_string(), "y".to_string()],
        )
    }

    /// RT-only windows over `n` candidates: what a 3D `run_windows` reads back as.
    fn rt_windows(rt_lo: Vec<f64>, rt_hi: Vec<f64>) -> RtWindows {
        RtWindows {
            rt_cal: vec![f64::NAN; rt_lo.len()],
            rt_lo,
            rt_hi,
            im_lo: None,
            im_hi: None,
            im_cal: None,
            fitted_for: None,
            library_fallback: false,
        }
    }

    fn scans(n_scans: usize, window: IsolationWindow, base: usize) -> Vec<Ms2Scan> {
        (0..n_scans)
            .map(|si| Ms2Scan {
                scan_index: (base + si) as u32,
                rt_seconds: 100.0 + (base + si) as f64,
                window,
                peaks: (0..97)
                    .map(|k| Peak {
                        mz: 300.0 + k as f32 * 1.37,
                        intensity: 10.0 + (si + k) as f32,
                    })
                    .collect(),
                im: None,
            })
            .collect()
    }

    /// The 1/K0 gate removes exactly the hits whose peak 1/K0 lies outside the candidate's
    /// window, leaves every other candidate's hits untouched, and is inert on 3D scans and
    /// with the gate off, on the task-local index the streamed path probes and on the global
    /// reference alike. The hits carry their peak's 1/K0 (0 on 3D scans).
    #[test]
    fn the_im_gate_drops_out_of_window_peaks_only() {
        let n = 50;
        let lib = lib(n);
        let idx = FragIndex::build(&lib, 20.0);
        let bins = FragIndex::geometry(&lib, 20.0);
        let stats = LocalIndexStats::default();
        let local = TaskProbe::Local {
            lib: &lib,
            bins: &bins,
            tol_ppm: 20.0,
            stats: &stats,
        };
        let global = TaskProbe::Global(&idx);
        let w = IsolationWindow {
            target_mz: 400.0,
            lower_mz: 400.0 - 1e-9,
            upper_mz: 400.0 + (n - 1) as f64 * 1e-3 + 1e-9,
            im_lower: None,
            im_upper: None,
        };
        let plain = scans(3, w, 0);
        let mut mob = plain.clone();
        for s in &mut mob {
            s.im = Some(vec![1.0; s.peaks.len()]);
        }
        let (lo, hi) = idx.candidate_range(w.lower_mz, w.upper_mz);
        let groups = vec![WinGroup {
            lo_cid: lo,
            hi_cid: hi,
            scans: vec![0, 1, 2],
        }];
        // Candidate 0's 1/K0 window excludes every peak; every other candidate has none.
        let mut win = rt_windows(vec![0.0; n], vec![1e9; n]);
        let mut im_lo = vec![f32::NEG_INFINITY; n];
        let mut im_hi = vec![f32::INFINITY; n];
        (im_lo[0], im_hi[0]) = (0.5, 0.9);
        win.im_lo = Some(im_lo);
        win.im_hi = Some(im_hi);
        win.im_cal = Some(vec![None; n]);
        let mass_off = MassOffset {
            scalar_ppm: 0.0,
            grid_mz: Vec::new(),
            grid_ppm: Vec::new(),
        };
        let cfg = ExtractConfig::default();
        let run = |probe: TaskProbe<'_>, sc: &[Ms2Scan], im_gate: bool| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap();
            let mut acc = HitAcc::default();
            let mut chunk = HitStore::default();
            let guard = Guard {
                win: &win,
                im_gate,
                pad: 0.0,
            };
            pool.install(|| {
                // `bound = 0` flushes nothing, so the comparison is over the accumulator.
                let mut sink = |_: Vec<(u32, &mut [Hit])>| -> bool { true };
                accumulate_groups(
                    probe, 1, &groups, sc, guard, &mass_off, &cfg, None, 0, None, &mut acc,
                    &mut chunk, &mut sink,
                );
            });
            materialize(acc)
        };
        for (probe, what) in [(local, "local"), (global, "global")] {
            let ungated = run(probe, &mob, false);
            assert!(
                ungated.contains_key(&0),
                "{what}: candidate 0 must match ungated"
            );
            assert!(
                ungated.values().flatten().all(|h| h.im == 10_000),
                "{what}: a hit carries its peak's 1/K0 x 1e4"
            );
            let gated = run(probe, &mob, true);
            assert!(
                !gated.contains_key(&0),
                "{what}: candidate 0's window excludes every peak"
            );
            let mut rest = ungated.clone();
            rest.remove(&0);
            assert_eq!(gated, rest, "{what}: other candidates keep their hits");
            let flat = run(probe, &plain, false);
            assert!(
                flat.values().flatten().all(|h| h.im == 0),
                "{what}: 3D hits carry no 1/K0"
            );
            assert_eq!(
                run(probe, &plain, true),
                flat,
                "{what}: 3D scans are not gated"
            );
        }
    }

    /// The peak's 1/K0 rides in the padding: `Hit` stays 16 bytes, since the hit
    /// accumulator is extract's largest transient buffer.
    #[test]
    fn a_hit_carries_its_mobility_at_no_size_cost() {
        assert_eq!(std::mem::size_of::<Hit>(), 16);
        let im = [0.91234f32, 7.0];
        assert_eq!(peak_hit_im(Some(&im), 0), 9123);
        assert_eq!(
            peak_hit_im(Some(&im), 1),
            u16::MAX,
            "saturates, never wraps"
        );
        assert_eq!(peak_hit_im(None, 0), 0);
    }

    /// Four isolation windows of `3 * MIN_CANDIDATES_PER_TASK` candidates, three scans each:
    /// a two-thread pool probes each window whole, a sixteen-thread pool cuts each into three
    /// candidate sub-ranges.
    fn four_windows() -> (Library, Vec<Ms2Scan>, Vec<WinGroup>) {
        let per_window = 3 * MIN_CANDIDATES_PER_TASK;
        let lib = lib(4 * per_window);
        let windows: Vec<IsolationWindow> = (0..4)
            .map(|w| {
                let lo = 400.0 + (w * per_window) as f64 * 1e-3;
                IsolationWindow {
                    target_mz: lo,
                    lower_mz: lo - 1e-9,
                    upper_mz: lo + (per_window - 1) as f64 * 1e-3 + 1e-9,
                    im_lower: None,
                    im_upper: None,
                }
            })
            .collect();
        let mut sc: Vec<Ms2Scan> = Vec::new();
        for w in &windows {
            sc.extend(scans(3, *w, sc.len()));
        }
        let groups: Vec<WinGroup> = windows
            .iter()
            .enumerate()
            .map(|(wi, w)| {
                let (lo, hi) = lib.candidate_range(w.lower_mz, w.upper_mz);
                assert_eq!(
                    (hi - lo) as usize,
                    per_window,
                    "window {wi} must select its own candidates only"
                );
                WinGroup {
                    lo_cid: lo,
                    hi_cid: hi,
                    scans: (wi * 3..wi * 3 + 3).collect(),
                }
            })
            .collect();
        (lib, sc, groups)
    }

    /// A per-peak claim weighs every claimant of a peak, whatever the pool size: under
    /// `winner_predicted_intensity` and `proportional` the streamed path probes each window
    /// whole, so sixteen threads hand back what two threads and the global index do, each
    /// peak goes to one candidate under the winner, and its shares add up to it under
    /// `proportional`. Cut into sub-ranges, each sub-range took a winner and a full set of
    /// shares of its own.
    #[test]
    fn a_per_peak_claim_does_not_depend_on_the_thread_count() {
        let (lib, sc, groups) = four_windows();
        let n = lib.n_candidates();
        let idx = FragIndex::build(&lib, 20.0);
        let bins = FragIndex::geometry(&lib, 20.0);
        let stats = LocalIndexStats::default();
        let local = TaskProbe::Local {
            lib: &lib,
            bins: &bins,
            tol_ppm: 20.0,
            stats: &stats,
        };
        let win = rt_windows(vec![0.0; n], vec![1e9; n]);
        let guard = Guard {
            win: &win,
            im_gate: false,
            pad: 0.0,
        };
        let mass_off = MassOffset {
            scalar_ppm: 0.0,
            grid_mz: Vec::new(),
            grid_ppm: Vec::new(),
        };
        // Each peak's intensity, keyed as a hit records its peak.
        let peak_inten: BTreeMap<(u32, u32), f32> = sc
            .iter()
            .enumerate()
            .flat_map(|(si, s)| {
                s.peaks
                    .iter()
                    .map(move |pk| ((si as u32, pk.mz.to_bits()), pk.intensity))
            })
            .collect();
        for claim in [PeakClaim::WinnerPredictedIntensity, PeakClaim::Proportional] {
            let cfg = ExtractConfig {
                peak_claim: claim,
                ..ExtractConfig::default()
            };
            let run = |probe: TaskProbe<'_>, threads: usize| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("thread pool");
                let mut acc = HitAcc::default();
                let mut chunk = HitStore::default();
                pool.install(|| {
                    let mut sink = |_: Vec<(u32, &mut [Hit])>| -> bool { true };
                    accumulate_groups(
                        probe, 1, &groups, &sc, guard, &mass_off, &cfg, None, 0, None, &mut acc,
                        &mut chunk, &mut sink,
                    );
                });
                materialize(acc)
            };
            let whole = run(TaskProbe::Global(&idx), 2);
            let mut per_peak: BTreeMap<(u32, u32), (usize, f32)> = BTreeMap::new();
            for h in whole.values().flatten() {
                let e = per_peak.entry((h.scan, h.obs_mz.to_bits())).or_default();
                e.0 += 1;
                e.1 += h.inten;
            }
            assert!(
                per_peak.len() > 100,
                "{claim:?}: the fixture must claim peaks"
            );
            for (pk, &(hits, sum)) in &per_peak {
                if claim == PeakClaim::WinnerPredictedIntensity {
                    assert_eq!(hits, 1, "{claim:?}: peak {pk:?} has one winner");
                } else {
                    let i = peak_inten[pk];
                    assert!(
                        (sum - i).abs() <= 1e-3 * i,
                        "{claim:?}: peak {pk:?} shares {sum} of {i}"
                    );
                }
            }
            for threads in [2, 16] {
                assert_eq!(run(local, threads), whole, "{claim:?}, {threads} threads");
            }
        }
    }

    /// The destructive `coelution_demix` solves over at most `demix_max_candidates`
    /// candidates, as the features' solve does. With a cap of one, the first claimant of the
    /// shared peak takes all of it in every scan; without the cap the solve gave every
    /// claimant an abundance, and the two twins no peak tells apart split it.
    #[test]
    fn the_destructive_demix_keeps_to_its_candidate_cap() {
        // Candidates 0 and 1 carry the same two fragments; 2 shares the first one.
        let frag_mz: Vec<f32> = vec![300.0, 310.0, 300.0, 310.0, 300.0, 320.0];
        let cands: Vec<Candidate> = (0..3u32)
            .map(|i| Candidate {
                candidate_id: i,
                base_peptide_id: i,
                peptidoform: String::new(),
                charge: 2,
                precursor_mz: 400.0 + i as f64 * 1e-3,
                predicted_irt: 0.0,
                is_decoy: false,
                protein: String::new(),
                frag_start: 2 * i as usize,
                n_frag: 2,
            })
            .collect();
        let lib = Library::from_candidates(
            cands,
            frag_mz,
            vec![1.0, 0.5, 1.0, 0.5, 1.0, 0.5],
            vec![0, 1, 0, 1, 0, 1],
            vec!["b".to_string(), "y".to_string()],
        );
        let w = IsolationWindow {
            target_mz: 400.0,
            lower_mz: 399.9,
            upper_mz: 400.1,
            im_lower: None,
            im_upper: None,
        };
        let sc: Vec<Ms2Scan> = (0..3)
            .map(|si| Ms2Scan {
                scan_index: si,
                rt_seconds: 100.0 + si as f64,
                window: w,
                peaks: [300.0f32, 310.0, 320.0]
                    .iter()
                    .map(|&mz| Peak {
                        mz,
                        intensity: 100.0,
                    })
                    .collect(),
                im: None,
            })
            .collect();
        let idx = FragIndex::build(&lib, 20.0);
        let win = rt_windows(vec![0.0; 3], vec![1e9; 3]);
        let guard = Guard {
            win: &win,
            im_gate: false,
            pad: 0.0,
        };
        let mass_off = MassOffset {
            scalar_ppm: 0.0,
            grid_mz: Vec::new(),
            grid_ppm: Vec::new(),
        };
        let cfg = ExtractConfig {
            peak_claim: PeakClaim::CoelutionDemix,
            demix_max_candidates: 1,
            ..ExtractConfig::default()
        };
        let (acc, _) = extract_twopass_windows(
            Some(&idx),
            &lib,
            &sc,
            &window_groups(&lib, &sc),
            guard,
            &[f64::NAN; 3],
            &[],
            &[],
            &mass_off,
            20.0,
            &cfg,
            None,
            true,
            2.0,
        );
        for si in 0..3u32 {
            let shares: Vec<f32> = acc
                .values()
                .flatten()
                .filter(|h| h.scan == si && h.obs_mz == 300.0)
                .map(|h| h.inten)
                .collect();
            assert_eq!(shares.len(), 3, "scan {si}: three claimants");
            assert_eq!(
                shares.iter().filter(|&&v| v > 0.0).collect::<Vec<_>>(),
                vec![&100.0],
                "scan {si}: one column takes the whole peak, {shares:?}"
            );
        }
    }

    /// The contested features take the two-pass path, which applies the co-elution claims
    /// only, so a per-peak claim beside them is refused instead of dropped.
    #[test]
    fn a_per_peak_claim_with_the_contested_features_is_refused() {
        use mumdia_core::config::Config;
        let cfg = |claim: &str, contested: bool| {
            Config::from_json(&format!(
                r#"{{"extract": {{"peak_claim": "{claim}", "emit_contested_features": {contested}}}}}"#
            ))
        };
        for claim in ["winner_predicted_intensity", "proportional"] {
            let err = cfg(claim, true).unwrap_err().to_string();
            assert!(err.contains("emit_contested_features"), "{claim}: {err}");
            assert!(cfg(claim, false).is_ok(), "{claim} alone");
        }
        assert!(cfg("none", true).is_ok());
        assert!(cfg("coelution_winner", true).is_ok());
    }

    /// The candidate-range split inside a window is a partition, so the accumulator it
    /// produces must not depend on how many sub-ranges ran: same candidates, same hits, and
    /// the same order within each candidate, which is what keeps every downstream float
    /// reduction identical.
    ///
    /// The number of sub-ranges per window is `2 * threads / windows`, capped by the band's
    /// candidate count, so four windows on a two-thread pool probe each window whole (the
    /// pre-change behaviour) and on a sixteen-thread pool split each into three. Note the
    /// pool must have at least two threads here: `accumulate_groups` spawns its producer
    /// into the pool and consumes on the calling thread, and under `install` that calling
    /// thread is one of the pool's own. The engine calls it from the main thread, which is
    /// never a pool worker (`build_global`), so a one-thread engine is unaffected.
    #[test]
    fn candidate_range_split_reproduces_the_unsplit_accumulation() {
        let (lib, sc, groups) = four_windows();
        let n = lib.n_candidates();
        let idx = FragIndex::build(&lib, 20.0);
        let win = rt_windows(vec![0.0; n], vec![1e9; n]);
        let guard = Guard {
            win: &win,
            im_gate: false,
            pad: 0.0,
        };
        let mass_off = MassOffset {
            scalar_ppm: 0.0,
            grid_mz: Vec::new(),
            grid_ppm: Vec::new(),
        };
        let cfg = ExtractConfig::default();
        let bins = FragIndex::geometry(&lib, 20.0);
        let stats = LocalIndexStats::default();
        let local = TaskProbe::Local {
            lib: &lib,
            bins: &bins,
            tol_ppm: 20.0,
            stats: &stats,
        };
        let global = TaskProbe::Global(&idx);

        // Callback for callback: every task shape this fixture produces (each window whole,
        // and cut into 2, 3 and 7 sub-ranges, which covers the grids of the pool sizes
        // below), every scan of the window, every peak. The task-local index must hand the
        // probe exactly the postings the narrowed global index handed it, in the same order,
        // with the same m/z, intensity and ordinal bits.
        let mut n_callbacks = 0usize;
        for g in &groups {
            for pieces in [1u32, 2, 3, 7] {
                let span = g.hi_cid - g.lo_cid;
                for k in 0..pieces {
                    let lo = g.lo_cid + span * k / pieces;
                    let hi = g.lo_cid + span * (k + 1) / pieces;
                    let li = LocalIndex::build(&lib, &bins, 20.0, lo, hi, true);
                    let mut np = NarrowedProbe {
                        idx: &idx,
                        nw: idx.window_narrow(lo, hi),
                    };
                    for &si in &g.scans {
                        for peak in &sc[si].peaks {
                            let mz = peak.mz as f64;
                            let q = mz / mass_off.factor_at(mz);
                            let bin = bins.bin(q) as u32;
                            assert_eq!(bin, idx.bin_of(q), "one geometry");
                            let (mut a, mut b) = (Vec::new(), Vec::new());
                            (&li).probe_binned(q, bin, |c, m, it, f| {
                                a.push((c, m.to_bits(), it.to_bits(), f))
                            });
                            np.probe_binned(q, bin, |c, m, it, f| {
                                b.push((c, m.to_bits(), it.to_bits(), f))
                            });
                            assert_eq!(a, b, "sub-range {lo}..{hi} scan {si} peak m/z {q}");
                            n_callbacks += a.len();
                        }
                    }
                }
            }
        }
        assert!(n_callbacks > 10_000, "the comparison must see real traffic");

        // `bound = 0` flushes nothing, so the whole batch stays in the accumulator and the
        // comparison is over the accumulation itself. `flush_all` below runs the same
        // fixture with the flush live.
        let run =
            |probe: TaskProbe<'_>, threads: usize, bound: u32| -> (HitAcc, Vec<(u32, Vec<Hit>)>) {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("thread pool");
                let mut acc = HitAcc::default();
                let mut chunk = HitStore::default();
                let mut flushed: Vec<(u32, Vec<Hit>)> = Vec::new();
                pool.install(|| {
                    let mut sink = |c: Vec<(u32, &mut [Hit])>| -> bool {
                        for (cid, hits) in c {
                            flushed.push((cid, hits.to_vec()));
                        }
                        true
                    };
                    let (_, backlog) = accumulate_groups(
                        // One band in this test, so the probing fan-out is the whole pool.
                        probe, 1, &groups, &sc, guard, &mass_off, &cfg, None, bound, None, &mut acc,
                        &mut chunk, &mut sink,
                    );
                    // Every store waits at least from its send to its merge.
                    assert!(backlog.largest_store_bytes > 0, "{backlog:?}");
                    assert!(
                        backlog.high_water_bytes >= backlog.largest_store_bytes,
                        "{backlog:?}"
                    );
                });
                (acc, flushed)
            };
        // Two threads: 2 * 2 / 4 windows = one sub-range per window, the unsplit path, over
        // the global index: the reference both probes are held to.
        let (acc, empty) = run(global, 2, 0);
        assert!(empty.is_empty(), "bound 0 must flush nothing");
        let unsplit = materialize(acc);
        assert!(!unsplit.is_empty(), "the fixture must produce hits");
        assert!(
            unsplit.values().any(|v| v.len() > 1),
            "candidates must collect several hits, or hit order proves nothing"
        );
        for (probe, what) in [(global, "global"), (local, "local")] {
            // Up to 2 x threads sub-ranges against a release window of `threads`, so every
            // count but 2 starts most tasks only after earlier sub-ranges merged.
            for threads in [1, 2, 3, 8, 16] {
                let split = materialize(run(probe, threads, 0).0);
                assert_eq!(
                    split.len(),
                    unsplit.len(),
                    "{what}, {threads} threads: candidate count"
                );
                for (cid, hits) in &unsplit {
                    assert_eq!(
                        split.get(cid),
                        Some(hits),
                        "{what}, {threads} threads: candidate {cid} hits differ"
                    );
                }
            }
        }
        // Flushing per candidate sub-range instead of per batch must deliver exactly the
        // same candidates, ascending, with the same hits in the same order: the sub-range
        // grid is where a candidate becomes final, not where its evidence changes.
        for (probe, threads) in [
            (global, 2),
            (global, 16),
            (local, 2),
            (local, 8),
            (local, 16),
        ] {
            let (acc, flushed) = run(probe, threads, u32::MAX);
            assert_eq!(acc.n_hits(), 0, "{threads} threads: nothing may stay open");
            assert!(
                flushed.windows(2).all(|w| w[0].0 < w[1].0),
                "{threads} threads: flushed candidates must be strictly ascending"
            );
            assert_eq!(
                flushed.len(),
                unsplit.len(),
                "{threads} threads: flushed candidate count"
            );
            for (cid, hits) in &flushed {
                assert_eq!(
                    unsplit.get(cid),
                    Some(hits),
                    "{threads} threads: flushed candidate {cid} hits differ"
                );
            }
        }
    }

    /// The hit budget (`extract.hit_budget_gib`) moves the schedule and never a flush: at
    /// every budget, from one that cuts each sub-range into single candidates probed one task
    /// a wave to one past the batch, the flush calls are the unbudgeted ones, call for call,
    /// candidate for candidate and hit for hit, and so are the candidates left for a later
    /// batch. The flush calls are what the chromatogram chunks, and so the file's bytes,
    /// follow.
    #[test]
    fn the_hit_budget_flushes_the_unbudgeted_batches() {
        let (lib, sc, groups) = four_windows();
        let n = lib.n_candidates();
        let win = rt_windows(vec![0.0; n], vec![1e9; n]);
        let guard = Guard {
            win: &win,
            im_gate: false,
            pad: 0.0,
        };
        let mass_off = MassOffset {
            scalar_ppm: 0.0,
            grid_mz: Vec::new(),
            grid_ppm: Vec::new(),
        };
        let cfg = ExtractConfig::default();
        let bins = FragIndex::geometry(&lib, 20.0);
        let stats = LocalIndexStats::default();
        let probe = TaskProbe::Local {
            lib: &lib,
            bins: &bins,
            tol_ppm: 20.0,
            stats: &stats,
        };
        // One estimated match per candidate: the batch is 4 * 12,288 = 49,152.
        let loads: Vec<f64> = groups
            .iter()
            .map(|g| (g.hi_cid - g.lo_cid) as f64)
            .collect();
        let batch: f64 = loads.iter().sum();
        type Batches = Vec<Vec<(u32, Vec<Hit>)>>;
        let run = |threads: usize, bound: u32, budget: Option<f64>| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("thread pool");
            let mut acc = HitAcc::default();
            let mut chunk = HitStore::default();
            let mut batches: Batches = Vec::new();
            pool.install(|| {
                let mut sink = |c: Vec<(u32, &mut [Hit])>| -> bool {
                    batches.push(c.into_iter().map(|(cid, h)| (cid, h.to_vec())).collect());
                    true
                };
                accumulate_groups(
                    probe,
                    1,
                    &groups,
                    &sc,
                    guard,
                    &mass_off,
                    &cfg,
                    None,
                    bound,
                    budget.map(|hits| HitBudget {
                        loads: &loads,
                        hits,
                    }),
                    &mut acc,
                    &mut chunk,
                    &mut sink,
                );
            });
            (batches, materialize(acc))
        };
        // Everything final, and a bound inside the last window that keeps 5,000 of its
        // candidates for a later batch.
        let mid = groups[3].lo_cid + 7_000;
        for threads in [2, 16] {
            for bound in [u32::MAX, mid] {
                let (want, left) = run(threads, bound, None);
                let sizes: Vec<usize> = want.iter().map(|b| b.len()).collect();
                assert!(want.len() >= 4, "{threads} threads: chunks {sizes:?}");
                // Two threads probe each window whole: a full batch and a short tail each.
                assert!(
                    threads != 2
                        || (want.iter().any(|b| b.len() == CAND_CHUNK)
                            && want.iter().any(|b| b.len() < CAND_CHUNK)),
                    "{threads} threads: full batches and short tails, {sizes:?}"
                );
                assert_eq!(left.is_empty(), bound == u32::MAX);
                // A budget of one match cuts every sub-range into single candidates, one
                // task a wave (49,152 of them): run it once, it is the slow one.
                let single = (threads == 2 && bound == mid).then_some(1.0);
                for budget in single
                    .into_iter()
                    .chain([777.0, 5_000.0, batch - 1.0, batch, 1e12])
                {
                    let (got, got_left) = run(threads, bound, Some(budget));
                    assert!(
                        got == want,
                        "{threads} threads, bound {bound}, budget {budget}: the flush calls differ"
                    );
                    assert!(
                        got_left == left,
                        "{threads} threads, bound {bound}, budget {budget}: the open candidates differ"
                    );
                }
            }
        }
    }

    /// Footprint under the hit budget: a batch within it holds what it estimates, a batch
    /// past it the budget plus the tail of `CAND_CHUNK` candidates a piece may leave, or a
    /// whole window under a per-peak claim when that is wider; the auto budget is off below
    /// the floor and a set one is split among the bands in flight.
    #[test]
    fn the_footprint_holds_the_hit_budget() {
        let load = |hits: f64| WindowLoad {
            lower_mz: 400.0,
            upper_mz: 410.0,
            scans: 100,
            candidates: 100_000,
            hits,
        };
        let loads = || vec![load(4e8), load(2e8), load(1e8), load(1e8)];
        let fp = |budget: Option<f64>, per_peak: bool| {
            Footprint::of(loads(), true, 2, 400, budget, per_peak, 0.0, None)
        };
        assert_eq!(
            fp(None, false).resident_hits,
            6e8,
            "the largest batch of two"
        );
        assert_eq!(fp(Some(1e9), false).resident_hits, 6e8, "within the budget");
        let tail = CAND_CHUNK as f64 * 4e8 / 1e5;
        assert_eq!(
            fp(Some(1e8), false).resident_hits,
            1e8 + tail,
            "the budget plus a tail"
        );
        assert_eq!(
            fp(Some(1e8), true).resident_hits,
            4e8 + tail,
            "a window is not cut"
        );
        let unbudgeted = Footprint::of(loads(), false, 2, 400, Some(1e8), false, 0.0, None);
        assert_eq!(
            unbudgeted.resident_hits, 8e8,
            "the whole run off the streamed path"
        );
        // The corrected estimate reads every window `FOOTPRINT_UNDERREAD` times higher, and
        // the budget, in collected matches, then binds on the corrected batch.
        let u = FOOTPRINT_UNDERREAD;
        assert_eq!(fp(None, false).corrected_hits, u * 6e8);
        assert_eq!(fp(Some(1e10), false).corrected_hits, u * 6e8);
        assert_eq!(fp(Some(5e8), false).corrected_hits, 5e8 + u * tail);
        let with_loaded = Footprint::of(loads(), true, 2, 400, None, false, 3.0 * GIB, None);
        assert_eq!(
            with_loaded.corrected_bytes(),
            3.0 * GIB + u * 6e8 * FOOTPRINT_HIT_BYTES
        );

        let cfg = |gib: Option<f64>| ExtractConfig {
            hit_budget_gib: gib,
            ..ExtractConfig::default()
        };
        assert_eq!(hit_budget(&cfg(None), 1, None, 0.0), None, "off by default");
        assert_eq!(hit_budget(&cfg(Some(0.0)), 1, None, 0.0), None, "0 is off");
        assert_eq!(
            hit_budget(&cfg(Some(10.0)), 4, None, 0.0),
            Some(10.0 * GIB / 4.0 / FOOTPRINT_HIT_BYTES),
            "a band's share"
        );
        // A memory budget leaves the hit store what the loaded bytes do not take.
        assert_eq!(
            hit_budget(&cfg(None), 1, Some(40.0 * GIB), 15.0 * GIB),
            Some(25.0 * GIB / FOOTPRINT_HIT_BYTES)
        );
        assert_eq!(
            hit_budget(&cfg(Some(8.0)), 1, Some(40.0 * GIB), 15.0 * GIB),
            Some(8.0 * GIB / FOOTPRINT_HIT_BYTES),
            "the smaller of the two"
        );
        assert_eq!(
            hit_budget(&cfg(None), 1, Some(10.0 * GIB), 15.0 * GIB),
            Some(MEMORY_BUDGET_MIN_HITS_GIB * GIB / FOOTPRINT_HIT_BYTES),
            "never below the floor"
        );
    }

    /// `extract.memory_budget_gib`: off unless set; a number is this extraction's, split
    /// among the bands in flight; `"auto"` a share of the memory the process can count on,
    /// split among the chains in flight as well.
    #[test]
    fn the_memory_budget_is_a_share() {
        let gib = |n: u64| Some(n << 30);
        assert_eq!(memory_budget_of(MemoryBudget::Off, 1, 1, || gib(100)), None);
        assert_eq!(
            memory_budget_of(MemoryBudget::Gib(48.0), 4, 3, || gib(100)),
            Some((4.0 * GIB, false)),
            "a number is split among the bands and the chains"
        );
        assert_eq!(
            memory_budget_of(MemoryBudget::Auto, 2, 3, || gib(600)),
            Some((600.0 * GIB * MEMORY_BUDGET_AUTO_SHARE / 6.0, true))
        );
        assert_eq!(memory_budget_of(MemoryBudget::Auto, 1, 1, || None), None);

        // The guard: past an explicit budget a refusal, past `auto` a warning.
        let load = WindowLoad {
            lower_mz: 400.0,
            upper_mz: 410.0,
            scans: 100,
            candidates: 100_000,
            hits: 1e6,
        };
        let fp = |memory| {
            Footprint::of(
                vec![load.clone()],
                true,
                1,
                100,
                None,
                false,
                4.0 * GIB,
                memory,
            )
        };
        // The machine-memory ceiling of `max_footprint_gib` off, so a small CI runner does not
        // refuse the 36 GiB hit store below.
        let c = ExtractConfig {
            max_footprint_gib: Some(0.0),
            ..ExtractConfig::default()
        };
        assert!(check_footprint(&fp(Some((8.0 * GIB, false))), &c, 1, false).is_ok());
        // A hit budget derived from the budget beside the loaded bytes and the tail fits it.
        let big = WindowLoad {
            hits: 4e9,
            ..load.clone()
        };
        let tail = FOOTPRINT_UNDERREAD * CAND_CHUNK as f64 * 4e9 / 1e5 * FOOTPRINT_HIT_BYTES;
        let budget = 40.0 * GIB;
        let h = hit_budget(&c, 1, Some(budget), 4.0 * GIB + tail);
        let fit = Footprint::of(
            vec![big],
            true,
            1,
            100,
            h,
            false,
            4.0 * GIB,
            Some((budget, false)),
        );
        assert!(fit.corrected_bytes() <= budget * (1.0 + 1e-9));
        assert!(check_footprint(&fit, &c, 1, false).is_ok());
        let err = check_footprint(&fp(Some((2.0 * GIB, false))), &c, 1, false).unwrap_err();
        assert!(
            err.to_string().contains("extract.memory_budget_gib"),
            "{err}"
        );
        assert!(check_footprint(&fp(Some((2.0 * GIB, true))), &c, 1, false).is_ok());
    }

    /// Every footprint refusal names isolation-window groups on spectra without 1/K0, with
    /// the wording it always had, and never on spectra that carry 1/K0, where grouped runs are
    /// refused (issue #350).
    #[test]
    fn footprint_refusals_name_bands_only_without_im() {
        let load = WindowLoad {
            lower_mz: 400.0,
            upper_mz: 410.0,
            scans: 100,
            candidates: 100_000,
            hits: 1e9,
        };
        let fp = |streamed, memory| {
            Footprint::of(
                vec![load.clone()],
                streamed,
                4,
                1000,
                None,
                false,
                4.0 * GIB,
                memory,
            )
        };
        const BANDS: &str = "search the run in isolation-window groups (groups.window_groups), \
                             each of which holds a band of the library";
        let err = |fp: &Footprint, c: &ExtractConfig, has_im| {
            check_footprint(fp, c, 1, has_im).unwrap_err().to_string()
        };
        // Past an explicit memory budget.
        let off = ExtractConfig {
            max_footprint_gib: Some(0.0),
            ..ExtractConfig::default()
        };
        let budget = fp(true, Some((2.0 * GIB, false)));
        assert!(err(&budget, &off, false).contains(&format!(
            "Raise the budget, {BANDS}, or set extract.memory_budget_gib to \"auto\""
        )));
        let e = err(&budget, &off, true);
        assert!(!e.contains("window_groups"), "{e}");
        assert!(
            e.contains("Raise the budget, or set extract.memory_budget_gib to \"auto\""),
            "{e}"
        );
        // Past the ceiling on the streamed path.
        let ceiling = ExtractConfig {
            max_footprint_gib: Some(1.0),
            ..ExtractConfig::default()
        };
        assert!(err(&fp(true, None), &ceiling, false).contains(&format!(
            "Lower extract.hit_budget_gib or extract.windows_in_flight (now 4), or {BANDS}."
        )));
        let e = err(&fp(true, None), &ceiling, true);
        assert!(!e.contains("window_groups"), "{e}");
        assert!(e.contains("or set extract.memory_budget_gib"), "{e}");
        // Past the ceiling on a path that holds the whole run.
        let whole = ExtractConfig {
            emit_contested_features: true,
            ..ceiling
        };
        assert!(err(&fp(false, None), &whole, false)
            .contains(&format!("does not bound: leave that off, or {BANDS}.")));
        let e = err(&fp(false, None), &whole, true);
        assert!(!e.contains("window_groups"), "{e}");
        assert!(e.contains("does not bound: leave that off."), "{e}");
    }

    /// diaPASEF slots share an m/z range, so several windows cover one candidate range and
    /// their tasks share one index. The hits must be those of the global reference, which
    /// narrows per task, at every pool size, and fewer indexes are built than tasks run.
    #[test]
    fn windows_over_one_candidate_range_share_an_index() {
        let (lib, sc, four) = four_windows();
        // Each window split into two slots of the same m/z range, scans 1 and 2 apart.
        let groups: Vec<WinGroup> = four
            .iter()
            .flat_map(|g| {
                [
                    WinGroup {
                        lo_cid: g.lo_cid,
                        hi_cid: g.hi_cid,
                        scans: vec![g.scans[0]],
                    },
                    WinGroup {
                        lo_cid: g.lo_cid,
                        hi_cid: g.hi_cid,
                        scans: g.scans[1..].to_vec(),
                    },
                ]
            })
            .collect();
        let n = lib.n_candidates();
        let idx = FragIndex::build(&lib, 20.0);
        let bins = FragIndex::geometry(&lib, 20.0);
        let win = rt_windows(vec![0.0; n], vec![1e9; n]);
        let guard = Guard {
            win: &win,
            im_gate: false,
            pad: 0.0,
        };
        let mass_off = MassOffset {
            scalar_ppm: 0.0,
            grid_mz: Vec::new(),
            grid_ppm: Vec::new(),
        };
        let cfg = ExtractConfig::default();
        // One estimated match per candidate, so a budget below the batch cuts it into waves.
        let loads: Vec<f64> = groups
            .iter()
            .map(|g| (g.hi_cid - g.lo_cid) as f64)
            .collect();
        let run = |probe: TaskProbe<'_>, threads: usize, budget: Option<f64>| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("thread pool");
            let mut acc = HitAcc::default();
            let mut chunk = HitStore::default();
            pool.install(|| {
                let mut sink = |_: Vec<(u32, &mut [Hit])>| -> bool { true };
                accumulate_groups(
                    probe,
                    1,
                    &groups,
                    &sc,
                    guard,
                    &mass_off,
                    &cfg,
                    None,
                    0,
                    budget.map(|hits| HitBudget {
                        loads: &loads,
                        hits,
                    }),
                    &mut acc,
                    &mut chunk,
                    &mut sink,
                );
            });
            materialize(acc)
        };
        let want = run(TaskProbe::Global(&idx), 2, None);
        assert!(want.values().any(|v| v.len() > 1));
        // Unbudgeted, and under a hit budget that cuts the batch into pieces and waves: a
        // slot's tasks can then straddle two waves.
        for budget in [None, Some(777.0), Some(5_000.0)] {
            for threads in [2, 8, 16] {
                let stats = LocalIndexStats::default();
                let local = TaskProbe::Local {
                    lib: &lib,
                    bins: &bins,
                    tol_ppm: 20.0,
                    stats: &stats,
                };
                assert_eq!(
                    run(local, threads, budget),
                    want,
                    "{threads} threads, budget {budget:?}"
                );
                use std::sync::atomic::Ordering::Relaxed;
                let (tasks, builds) = (stats.tasks.load(Relaxed), stats.builds.load(Relaxed));
                assert_eq!(
                    tasks,
                    2 * builds,
                    "{threads} threads, budget {budget:?}: two slots per index"
                );
            }
        }
    }

    /// Without a per-peak claim a task pushes each match as the probe reports it instead of
    /// collecting a peak's claimants and trace-pad matches first. The candidates' hits, and
    /// their order within each candidate, are the same, with a trace pad that puts some
    /// candidates' matches in the pad and others' in the window at the same peak.
    #[test]
    fn pushing_matches_directly_groups_to_the_same_hits() {
        let n = 50;
        let lib = lib(n);
        let bins = FragIndex::geometry(&lib, 20.0);
        let w = IsolationWindow {
            target_mz: 400.0,
            lower_mz: 400.0 - 1e-9,
            upper_mz: 400.0 + (n - 1) as f64 * 1e-3 + 1e-9,
            im_lower: None,
            im_upper: None,
        };
        let sc = scans(4, w, 0);
        // Even candidates admit scan 1 only (RT 101), odd ones every scan, so with a 1.5 s pad
        // the even candidates take scans 0 and 2 from the pad.
        let rt_lo: Vec<f64> = (0..n)
            .map(|c| if c % 2 == 0 { 100.5 } else { 0.0 })
            .collect();
        let rt_hi: Vec<f64> = (0..n)
            .map(|c| if c % 2 == 0 { 101.5 } else { 1e9 })
            .collect();
        let win = rt_windows(rt_lo, rt_hi);
        let guard = Guard {
            win: &win,
            im_gate: false,
            pad: 1.5,
        };
        let mass_off = MassOffset {
            scalar_ppm: 0.0,
            grid_mz: Vec::new(),
            grid_ppm: Vec::new(),
        };
        let cfg = ExtractConfig::default();
        let mut restrict = CandMask::new(n);
        for c in (0..n as u32).filter(|c| c % 5 != 3) {
            restrict.insert(c);
        }
        let ids: Vec<usize> = (0..sc.len()).collect();
        for allow in [None, Some(&restrict)] {
            let ix = LocalIndex::build(&lib, &bins, 20.0, 0, n as u32, true);
            let task = |per_peak: bool| ProbeTask {
                ids: &ids,
                scans: &sc,
                guard,
                mass_off: &mass_off,
                cfg: &cfg,
                restrict: allow,
                bins: &bins,
                lo: 0,
                hi: n as u32,
                per_peak,
            };
            let buffered = task(true).run(&mut &ix);
            let direct = task(false).run(&mut &ix);
            assert_eq!(direct.cids, buffered.cids);
            assert_eq!(direct.offs, buffered.offs);
            assert_eq!(direct.hits, buffered.hits);
            assert!(buffered.cids.len() > 10 && buffered.hits.len() > 100);
            // The pad is in play: an even candidate holds hits of scans its window excludes.
            assert!(buffered
                .cids
                .iter()
                .enumerate()
                .any(|(i, &c)| c % 2 == 0 && buffered.slice(i).iter().any(|h| h.scan != 1)));
        }
    }

    /// Flush the whole accumulator through the chunked gather the driver uses, and read the
    /// CSR back as the `HashMap<u32, Vec<Hit>>` the accumulator used to be. This is the
    /// assertion that the flat layout hands the per-candidate pass the same sequences: the
    /// gather, the CSR spine and `slices_mut` all sit between `accumulate_groups` and
    /// `per_candidate` in production.
    fn materialize(mut acc: HitAcc) -> BTreeMap<u32, Vec<Hit>> {
        let mut out: BTreeMap<u32, Vec<Hit>> = BTreeMap::new();
        let mut chunk = HitStore::default();
        let mut last: Option<u32> = None;
        loop {
            // A small chunk on purpose, so several gathers run and their boundaries are
            // exercised against a fixture with far more candidates than that.
            gather_chunk(&mut acc.runs, u32::MAX, 512, &mut chunk);
            if chunk.is_empty() {
                break;
            }
            assert_eq!(
                chunk.offs.len(),
                chunk.cids.len() + 1,
                "the CSR spine must have one offset per candidate plus the terminator"
            );
            assert_eq!(
                *chunk.offs.last().expect("offs is never empty"),
                chunk.hits.len(),
                "the last offset must be the hit count"
            );
            for (cid, hits) in chunk.slices_mut() {
                assert!(
                    last.map(|l| l < cid).unwrap_or(true),
                    "candidates must be gathered strictly ascending"
                );
                last = Some(cid);
                assert!(!hits.is_empty(), "an empty segment must not be emitted");
                out.insert(cid, hits.to_vec());
            }
            acc.compact();
        }
        out
    }

    /// The counting sort is the step that replaces "push onto this candidate's Vec", so it
    /// must reproduce that exactly: same candidates, and each candidate's hits in arrival
    /// order. Built here against the naive per-candidate accumulation it replaced.
    #[test]
    fn grouping_reproduces_per_candidate_push_order() {
        let (lo, hi) = (10u32, 23u32);
        let mut cid: Vec<u32> = Vec::new();
        let mut hits: Vec<Hit> = Vec::new();
        let mut reference: BTreeMap<u32, Vec<Hit>> = BTreeMap::new();
        // Interleaved candidates, several repeats, and some candidates of the span never
        // touched (11, 12 and 22 stay empty), which is what the occupancy scan must skip.
        for i in 0..200u32 {
            let c = lo + ((i * 7) % 11) + if i % 5 == 0 { 2 } else { 0 };
            let c = c.min(hi - 1);
            let h = Hit {
                scan: i,
                frag: (i % 6) as u16,
                inten: 1.0 + i as f32,
                obs_mz: 300.0 + i as f32 * 0.01,
                im: 0,
            };
            cid.push(c);
            hits.push(h);
            reference.entry(c).or_default().push(h);
        }
        let (cids, offs) = group_hits_by_candidate(lo, hi, &mut cid, &mut hits);
        let store = HitStore { cids, offs, hits };
        assert_eq!(
            store.len(),
            reference.len(),
            "every candidate with a hit must own a segment, and no other"
        );
        for (i, (&rc, rhits)) in reference.iter().enumerate() {
            assert_eq!(store.cids[i], rc, "segment {i} candidate");
            assert_eq!(store.slice(i), rhits.as_slice(), "candidate {rc} hit order");
        }
    }

    /// A candidate seen in several windows keeps window order: the windows' runs are
    /// appended to the accumulator in window order, and the gather concatenates a
    /// candidate's segments run by run.
    #[test]
    fn gather_concatenates_a_candidate_across_runs_in_window_order() {
        let h = |scan: u32| Hit {
            scan,
            frag: 0,
            inten: 1.0,
            obs_mz: 300.0,
            im: 0,
        };
        let mut a = HitStore::default();
        a.push_segment(4, &[h(1), h(2)]);
        a.push_segment(9, &[h(3)]);
        let mut b = HitStore::default();
        b.push_segment(4, &[h(4)]);
        b.push_segment(7, &[h(5)]);
        let mut acc = HitAcc {
            runs: vec![HitRun::new(vec![a]), HitRun::new(vec![b])],
        };
        let mut out = HitStore::default();
        gather_chunk(&mut acc.runs, u32::MAX, usize::MAX, &mut out);
        assert_eq!(out.cids, vec![4, 7, 9]);
        assert_eq!(
            out.slice(0).iter().map(|x| x.scan).collect::<Vec<_>>(),
            vec![1, 2, 4],
            "the earlier window's hits must come first"
        );
        assert_eq!(out.slice(1).iter().map(|x| x.scan).collect::<Vec<_>>(), [5]);
        assert_eq!(out.slice(2).iter().map(|x| x.scan).collect::<Vec<_>>(), [3]);
    }

    /// `bound` is the only thing holding a candidate back, and what it holds back must
    /// still be there, in order, for the next flush.
    #[test]
    fn gather_stops_at_the_bound_and_keeps_the_rest() {
        let h = |scan: u32| Hit {
            scan,
            frag: 0,
            inten: 1.0,
            obs_mz: 300.0,
            im: 0,
        };
        let mut a = HitStore::default();
        for c in [2u32, 5, 8, 11] {
            a.push_segment(c, &[h(c)]);
        }
        let mut acc = HitAcc {
            runs: vec![HitRun::new(vec![a])],
        };
        let mut out = HitStore::default();
        gather_chunk(&mut acc.runs, 8, usize::MAX, &mut out);
        assert_eq!(out.cids, vec![2, 5]);
        assert_eq!(acc.n_hits(), 2, "8 and 11 stay open");
        acc.compact();
        gather_chunk(&mut acc.runs, u32::MAX, usize::MAX, &mut out);
        assert_eq!(out.cids, vec![8, 11]);
        assert_eq!(acc.n_hits(), 0);
    }

    /// The zero-copy flush hands over exactly the batches the gathering flush builds: the
    /// same candidates in the same calls, the same hits in the same order, and it leaves the
    /// runs holding the same remainder. Randomised over runs with disjoint and overlapping
    /// candidates, several parts, empty stores, bounds inside and past the runs and small
    /// chunk caps, so every branch of `single_run_span` is taken.
    #[test]
    fn the_zero_copy_flush_hands_over_the_batches_the_gather_builds() {
        let mut state = 0x2e40_u64;
        let mut next = move |m: u64| -> u64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % m.max(1)
        };
        let mut n_zero_copy_batches = 0usize;
        for case in 0..400 {
            // One recipe, built twice: `HitStore` is not `Clone`, on purpose.
            let n_runs = 1 + next(4) as usize;
            let mut recipe: Vec<Vec<Vec<(u32, u32)>>> = Vec::new(); // run -> part -> (cid, n)
            for _ in 0..n_runs {
                let n_parts = 1 + next(3) as usize;
                let mut c = next(20) as u32;
                let mut parts = Vec::new();
                for _ in 0..n_parts {
                    let mut part = Vec::new();
                    for _ in 0..next(12) {
                        part.push((c, 1 + next(3) as u32));
                        c += 1 + next(3) as u32;
                    }
                    parts.push(part);
                }
                recipe.push(parts);
            }
            let build = || -> Vec<HitRun> {
                let mut scan = 0u32;
                recipe
                    .iter()
                    .map(|parts| {
                        let stores = parts
                            .iter()
                            .map(|part| {
                                let mut st = HitStore::default();
                                for &(cid, n) in part {
                                    let hits: Vec<Hit> = (0..n)
                                        .map(|_| {
                                            scan += 1;
                                            Hit {
                                                scan,
                                                frag: (scan % 7) as u16,
                                                inten: scan as f32,
                                                obs_mz: 300.0,
                                                im: 0,
                                            }
                                        })
                                        .collect();
                                    st.push_segment(cid, &hits);
                                }
                                st
                            })
                            .collect();
                        HitRun::new(stores)
                    })
                    .collect()
            };
            let bound = [u32::MAX, next(60) as u32, 0][case % 3];
            let cap = 1 + next(6) as usize;
            let outcome = |zero_copy: bool| {
                let mut runs = build();
                let mut chunk = HitStore::default();
                let mut batches: Vec<Vec<(u32, Vec<Hit>)>> = Vec::new();
                let mut sink = |c: Vec<(u32, &mut [Hit])>| -> bool {
                    batches.push(c.into_iter().map(|(cid, h)| (cid, h.to_vec())).collect());
                    true
                };
                let stopped = flush_below(
                    &mut runs, bound, cap, false, zero_copy, &mut chunk, &mut sink,
                );
                assert!(!stopped);
                let mut rest = HitStore::default();
                gather_chunk(&mut runs, u32::MAX, usize::MAX, &mut rest);
                let rest: Vec<(u32, Vec<Hit>)> = rest
                    .slices_mut()
                    .into_iter()
                    .map(|(c, h)| (c, h.to_vec()))
                    .collect();
                (batches, rest)
            };
            let reference = outcome(false);
            let candidate = outcome(true);
            assert_eq!(
                candidate, reference,
                "case {case}: bound {bound}, cap {cap}"
            );
            // Whether the first batch of this case is one the zero-copy path takes.
            if single_run_span(&build(), bound, cap).is_some() {
                n_zero_copy_batches += 1;
            }
        }
        assert!(
            n_zero_copy_batches > 50,
            "the zero-copy branch must be exercised ({n_zero_copy_batches} cases)"
        );
    }

    /// Compaction chains runs that share no candidate and merges the rest in window order:
    /// either way the accumulator reads as before, candidate for candidate and hit for hit.
    #[test]
    fn compaction_keeps_every_candidates_hit_order() {
        let h = |scan: u32| Hit {
            scan,
            frag: 0,
            inten: 1.0,
            obs_mz: 300.0,
            im: 0,
        };
        let store = |cids: &[u32], base: u32| {
            let mut s = HitStore::default();
            for &c in cids {
                s.push_segment(c, &[h(base + c), h(base + c + 1000)]);
            }
            s
        };
        // Disjoint: a partly gathered tail, then a later window's runs out of order.
        // Overlapping: candidate 5 in both windows, whose order must hold.
        for (a, b, chained) in [
            (vec![1u32, 2, 3, 5], vec![7u32, 9], true),
            (vec![7, 9], vec![1, 2, 3, 5], true),
            (vec![1, 2, 3, 5], vec![5, 9], false),
        ] {
            let build = || {
                let mut acc = HitAcc {
                    runs: vec![
                        HitRun::new(vec![store(&a, 0)]),
                        HitRun::new(vec![store(&b, 100)]),
                    ],
                };
                let mut first = HitStore::default();
                gather_chunk(&mut acc.runs, 2, usize::MAX, &mut first);
                acc
            };
            let want = materialize(build());
            let mut acc = build();
            acc.compact();
            assert_eq!(acc.runs.len(), 1, "{a:?} {b:?}");
            assert_eq!(acc.runs[0].parts.len() > 1, chained, "{a:?} {b:?}");
            assert_eq!(materialize(acc), want, "{a:?} {b:?}");
        }
    }

    /// The chunk cap is a flush-size limit, not a filter: chunking must not lose or
    /// reorder a candidate.
    #[test]
    fn gather_chunking_partitions_the_accumulator() {
        let h = |scan: u32| Hit {
            scan,
            frag: 0,
            inten: 1.0,
            obs_mz: 300.0,
            im: 0,
        };
        let mut a = HitStore::default();
        for c in 0..50u32 {
            a.push_segment(c, &[h(2 * c), h(2 * c + 1)]);
        }
        let mut acc = HitAcc {
            runs: vec![HitRun::new(vec![a])],
        };
        let mut seen: Vec<u32> = Vec::new();
        let mut out = HitStore::default();
        loop {
            gather_chunk(&mut acc.runs, u32::MAX, 7, &mut out);
            if out.is_empty() {
                break;
            }
            assert!(out.len() <= 7, "the chunk cap must bind");
            seen.extend_from_slice(&out.cids);
            acc.compact();
        }
        assert_eq!(seen, (0..50u32).collect::<Vec<_>>());
    }
}

#[cfg(test)]
mod psms_stream_tests {
    use super::*;

    /// A per-process scratch path; tests in this module run concurrently.
    fn scratch(name: &str) -> String {
        let dir = std::env::temp_dir().join(format!("mumdia_psms_stream_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name).to_str().unwrap().to_string()
    }

    /// One accepted row whose every column varies with `i`, with nulls in the MS1 columns.
    fn row(i: usize) -> CandOut {
        let f = i as f64;
        CandOut {
            cid: i as u32,
            peak_rank: (i % 3) as u8,
            apex_rt: 100.0 + f * 0.25,
            apex_int: 1.0 + (i % 97) as f32,
            n_match: (i % 7) as i32,
            corun: (i % 5) as i32,
            npred: 6,
            calrt: if i.is_multiple_of(11) {
                f64::NAN
            } else {
                f * 0.5
            },
            win_lo: 0.0,
            win_hi: 0.0,
            mz: 400.0 + (i % 1000) as f64 * 0.01,
            contested: (i % 4) as f64 * 0.25,
            contested_count_frac: (i % 3) as f64 / 3.0,
            apportioned_frac: (i % 2) as f64,
            z: 2 + (i % 2) as i32,
            label: if i.is_multiple_of(2) {
                "target"
            } else {
                "decoy"
            }
            .to_string(),
            base: (i / 2) as u32,
            pform: format!("PEPT{}IDEK", i % 50),
            prot: format!("P{}", i % 13),
            irt: (i % 200) as f32 * 0.1,
            ms1_m1: i.is_multiple_of(3).then_some(f),
            ms1_mono: (!i.is_multiple_of(5)).then_some(f * 2.0),
            ms1_i1: None,
            ms1_i2: (i % 7 == 1).then_some(-f),
            gate_apex: (i % 10) as f32 * 0.1,
            gate_peak_spectral: 0.5,
            gate_coelution: -0.25,
            gate_spectral_entropy: (i % 9) as f32,
            gate_window_mean: 0.0,
            deconv_explained: 0.0,
            deconv_active: 1.0,
            deconv_share: 0.5,
            deconv_collin: 0.125,
            deconv_shadow: 0.0,
            im: ApexIm {
                apex_im: i.is_multiple_of(4).then_some(0.8 + f * 1e-4),
                apex_im_mad: (i % 3 == 1).then_some(f * 1e-5),
                ms1_apex_im: (!i.is_multiple_of(6)).then_some(0.9 - f * 1e-5),
                im_pred_cal: (!i.is_multiple_of(13)).then_some(1.0 + f * 1e-6),
            },
            q1f: None,
            chrom: Vec::new(),
            chrom_q1: Vec::new(),
            chrom_q1_class: Vec::new(),
            peaks: Vec::new(),
        }
    }

    /// The streamed table is the `write_table` file: at 0 rows (the one empty chunk), one
    /// row, exactly one chunk (whose last chunk `push` wrote, so `finish` writes no tail),
    /// one past it, and two chunks plus a short tail. The unstreamed arm is `write_table`
    /// over the whole table, which is how the table was written before it was streamed.
    /// Every optional column group is covered by the second configuration, and the 1/K0
    /// columns of v4 by the 4D cases (`has_im`), which store them per row. A 3D table has
    /// main's v2 column set, its `apex_im` null whatever the rows carry.
    #[test]
    fn the_streamed_psms_table_is_the_write_table_file() {
        let c = WRITE_TABLE_CHUNK_ROWS;
        let wide = ExtractConfig {
            emit_contested_features: true,
            emit_gate_diagnostics: true,
            emit_demix_features: true,
            ..ExtractConfig::default()
        };
        let cases: [(&str, &ExtractConfig, usize, bool); 10] = [
            ("default", &ExtractConfig::default(), 0, false),
            ("default", &ExtractConfig::default(), 1, false),
            ("default", &ExtractConfig::default(), c, false),
            ("default", &ExtractConfig::default(), c + 1, false),
            ("default", &ExtractConfig::default(), 2 * c + 3, false),
            ("wide", &wide, 0, false),
            ("wide", &wide, c + 1, false),
            ("im", &ExtractConfig::default(), 0, true),
            ("im", &ExtractConfig::default(), 2 * c + 3, true),
            ("wide_im", &wide, c + 1, true),
        ];
        for (tag, cfg, n, has_im) in cases {
            let streamed = scratch(&format!("streamed_{tag}_{n}.parquet"));
            let whole = scratch(&format!("whole_{tag}_{n}.parquet"));
            let (mut s, mut w) = (
                PsmStream::new(&streamed, true, 7, has_im),
                PsmStream::new(&whole, false, 7, has_im),
            );
            for i in 0..n {
                s.push(row(i), cfg).unwrap();
                w.push(row(i), cfg).unwrap();
                // Streamed, a full chunk leaves nothing pending; whole, nothing is written.
                assert_eq!(s.rows.len(), (i + 1) % c, "{tag} {n}: pending rows");
                assert_eq!(w.rows.len(), i + 1);
            }
            let (s_written, _) = s.finish(cfg).unwrap();
            let (w_written, _) = w.finish(cfg).unwrap();
            assert_eq!(s_written.rows, n as u64, "{tag} {n}");
            assert_eq!(w_written.rows, n as u64, "{tag} {n}");
            assert_eq!(
                std::fs::read(&streamed).unwrap(),
                std::fs::read(&whole).unwrap(),
                "{tag}, {n} rows: streamed psms_extracted differs from write_table's"
            );
            // The hash taken while writing is the hash of the published file.
            assert_eq!(
                s_written.content_hash,
                mumdia_io::hash::blake3_file(&streamed).unwrap(),
                "{tag} {n}: streamed hash"
            );
            assert_eq!(s_written.content_hash, w_written.content_hash, "{tag} {n}");
            let t = TableFile::open(&streamed).unwrap();
            assert_eq!(t.nrows, n);
            if n > 0 {
                // The global offset is applied to every chunk, not only the first.
                assert_eq!(t.u32("candidate_id").unwrap()[n - 1], (n - 1) as u32 + 7);
            }
            // The 1/K0 columns: v4 reads back row for row; v2 is main's column set with
            // its one null `apex_im`.
            let names = t.column_names();
            let im_names = ["apex_im_mad", "ms1_apex_im", "im_pred_cal"];
            let ims: Vec<ApexIm> = (0..n).map(|i| row(i).im).collect();
            if has_im {
                assert_eq!(psms_schema(&streamed).unwrap(), ("psms_extracted", 4));
                assert_eq!(
                    &names[3..7],
                    ["apex_im", "apex_im_mad", "ms1_apex_im", "im_pred_cal"]
                );
                for (name, f) in [
                    (
                        "apex_im",
                        (|a: &ApexIm| a.apex_im) as fn(&ApexIm) -> Option<f64>,
                    ),
                    ("apex_im_mad", |a: &ApexIm| a.apex_im_mad),
                    ("ms1_apex_im", |a: &ApexIm| a.ms1_apex_im),
                    ("im_pred_cal", |a: &ApexIm| a.im_pred_cal),
                ] {
                    let want: Vec<Option<f64>> = ims.iter().map(f).collect();
                    assert_eq!(t.opt_f64(name).unwrap(), want, "{tag} {n} {name}");
                }
            } else {
                assert_eq!(psms_schema(&streamed).unwrap(), ("psms_extracted", 2));
                assert_eq!(names[3], "apex_im");
                assert!(t.opt_f64("apex_im").unwrap().iter().all(Option::is_none));
                assert!(im_names.iter().all(|c| !names.iter().any(|x| x == c)));
            }
        }
    }

    /// A chunk that cannot be written is an error from the push that fills it, not before
    /// and not later, and nothing is published at the path.
    #[test]
    fn a_failed_chunk_write_is_the_error_of_the_push_that_filled_it() {
        // The parent of the output is a FILE, so the writer cannot create its temp file.
        let parent = scratch("not_a_directory");
        std::fs::write(&parent, b"a file").unwrap();
        let out = format!("{parent}/psms_extracted.parquet");
        let cfg = ExtractConfig::default();
        let mut s = PsmStream::new(&out, true, 0, false);
        for i in 0..WRITE_TABLE_CHUNK_ROWS - 1 {
            s.push(row(i), &cfg).unwrap();
        }
        assert!(
            s.push(row(0), &cfg).is_err(),
            "the full chunk's write must fail"
        );
        drop(s);
        assert!(!std::path::Path::new(&out).exists());
    }

    /// Temp files a writer left next to `path` (`AtomicPath` names them `<path>.tmp-*`).
    fn leftovers(path: &str) -> Vec<String> {
        let p = std::path::Path::new(path);
        let stem = format!("{}.tmp-", p.file_name().unwrap().to_str().unwrap());
        std::fs::read_dir(p.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_str().unwrap().to_string())
            .filter(|n| n.starts_with(&stem))
            .collect()
    }

    /// After a failed psms_extracted write the chromatogram table the writer thread was
    /// fed is not published: the call returns that error, the chromatograms table already
    /// at the path is untouched and no temp file is left. Without a failure it is published.
    #[test]
    fn a_failed_psms_write_leaves_the_previous_chromatograms_in_place() {
        let path = scratch("chromatograms.parquet");
        let table = |v: Vec<u32>| vec![Col::U32("candidate_id".into(), v)];
        write_table(&path, table(vec![1, 2, 3])).unwrap();
        let before = std::fs::read(&path).unwrap();

        let mut w = TableWriter::new(&path).with_content_hash();
        w.write_cols(table(vec![9])).unwrap();
        let err =
            close_chromatograms(w, Err::<(), _>(anyhow::anyhow!("psms write failed"))).unwrap_err();
        assert!(err.to_string().contains("psms write failed"), "{err}");
        assert_eq!(
            std::fs::read(&path).unwrap(),
            before,
            "replaced after a failure"
        );
        assert!(leftovers(&path).is_empty(), "{:?}", leftovers(&path));

        let mut w = TableWriter::new(&path).with_content_hash();
        w.write_cols(table(vec![9])).unwrap();
        let ((), published) = close_chromatograms(w, Ok(())).unwrap();
        assert_eq!(published.rows, 1);
        assert_eq!(
            published.content_hash,
            mumdia_io::hash::blake3_file(&path).unwrap()
        );
        assert_eq!(
            TableFile::open(&path).unwrap().u32("candidate_id").unwrap(),
            vec![9]
        );
        assert!(leftovers(&path).is_empty());
    }
}

#[cfg(test)]
mod ms1_near_tests {
    use super::ms1_near;
    use crate::spectra::Ms1Scan;

    #[test]
    fn a_mono_missing_from_the_nearest_scan_is_read_from_its_neighbours() {
        let scan = |i: u32, ints: f32| Ms1Scan {
            scan_index: i,
            rt_seconds: i as f64,
            mz: vec![500.0, 600.001],
            intensity: vec![10.0, ints],
            im: None,
        };
        // mono at 600.0 present in scans 0 and 2 (within 5 ppm), absent in scan 1
        let mut s1 = scan(1, 0.0);
        s1.mz = vec![500.0];
        s1.intensity = vec![10.0];
        let scans = vec![scan(0, 300.0), s1, scan(2, 700.0)];
        assert_eq!(ms1_near(&scans, 1, 0, 600.0, 5.0), 0.0);
        assert_eq!(ms1_near(&scans, 1, 1, 600.0, 5.0), 700.0);
        // the window is clipped at both ends
        assert_eq!(ms1_near(&scans, 0, 1, 600.0, 5.0), 300.0);
        assert_eq!(ms1_near(&scans, 2, 5, 600.0, 5.0), 700.0);
    }

    /// `ms1_xic` is `ms1_near` at every point, bit for bit, whatever the points' order,
    /// repeats and half-width.
    #[test]
    fn an_ms1_xic_is_ms1_near_at_each_point() {
        use super::ms1_xic;
        let scans: Vec<Ms1Scan> = (0..9u32)
            .map(|i| Ms1Scan {
                scan_index: i,
                rt_seconds: i as f64,
                mz: vec![500.0, 600.001, 600.002],
                intensity: vec![10.0, ((i * 7) % 5) as f32 * 100.0, 0.5 + i as f32],
                im: None,
            })
            .collect();
        for js in [vec![], vec![4], vec![0, 1, 2, 3, 8], vec![6, 2, 2, 7, 0]] {
            for half in [0, 1, 2, 20] {
                let want: Vec<u32> = js
                    .iter()
                    .map(|&j| ms1_near(&scans, j, half, 600.0, 5.0).to_bits())
                    .collect();
                let got: Vec<u32> = ms1_xic(&scans, &js, half, 600.0, 5.0)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(got, want, "js {js:?} half {half}");
            }
        }
    }

    /// The default windows in flight halve on library-fallback RT windows and nowhere else,
    /// never below one; an explicit `extract.windows_in_flight` is kept as given.
    #[test]
    fn windows_in_flight_halve_on_library_fallback_windows_only() {
        use super::{groups_in_flight, ExtractConfig};
        let d = ExtractConfig::default();
        let set = ExtractConfig {
            windows_in_flight: Some(3),
            ..ExtractConfig::default()
        };
        let pool = |n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
        };
        pool(16).install(|| {
            assert_eq!(groups_in_flight(&d, true, false), 4);
            assert_eq!(groups_in_flight(&d, true, true), 2);
            assert_eq!(groups_in_flight(&d, false, false), 16);
            assert_eq!(groups_in_flight(&d, false, true), 8);
            assert_eq!(groups_in_flight(&set, true, true), 3);
            assert_eq!(groups_in_flight(&set, false, false), 3);
        });
        pool(1).install(|| {
            assert_eq!(groups_in_flight(&d, true, true), 1);
            assert_eq!(groups_in_flight(&d, false, true), 1);
        });
    }

    /// The diaPASEF gate is on by default on 1/K0 spectra only, an explicit setting wins
    /// (0 turns it off), and it never applies outside the window-mean gate.
    #[test]
    fn the_support_gate_defaults_on_for_ion_mobility_spectra_only() {
        use super::{support_gate_min, ExtractConfig, GateMode, DEFAULT_GATE_SUPPORT_MIN_IM};
        let mut cfg = ExtractConfig::default();
        assert_eq!(support_gate_min(&cfg, true), DEFAULT_GATE_SUPPORT_MIN_IM);
        assert_eq!(support_gate_min(&cfg, false), 0.0);
        cfg.gate_support_min = Some(0.0);
        assert_eq!(support_gate_min(&cfg, true), 0.0);
        cfg.gate_support_min = Some(1.215);
        assert_eq!(support_gate_min(&cfg, false), 1.215);
        cfg.gate_mode = GateMode::ApexPearson;
        assert_eq!(support_gate_min(&cfg, true), 0.0);
    }
}

#[cfg(test)]
mod run_windows_f32_tests {
    use super::*;
    use mumdia_io::table::{write_table, Col};

    /// `run_windows` v2 (`rt_im_train.run_windows_f32`) reads back as v1 widened: the same
    /// rows, each bound within float32 rounding of the f64 it was written from.
    #[test]
    fn a_float32_run_windows_table_reads_like_the_float64_one() {
        let dir = std::env::temp_dir().join(format!("mumdia_rw_f32_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (cal, lo, hi) = (
            vec![123.456789_f64, 2400.5, f64::NAN],
            vec![100.25_f64, 2380.125, f64::NEG_INFINITY],
            vec![146.75_f64, 2420.0625, f64::INFINITY],
        );
        let im = vec![Some(0.912345_f64), None, Some(1.25)];
        let write = |path: &str, f32: bool| {
            let cols = if f32 {
                let f = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
                let o = |v: &[Option<f64>]| v.iter().map(|x| x.map(|y| y as f32)).collect();
                vec![
                    Col::U32("candidate_id".into(), vec![0, 1, 2]),
                    Col::F32("rt_pred_cal".into(), f(&cal)),
                    Col::F32("rt_lo".into(), f(&lo)),
                    Col::F32("rt_hi".into(), f(&hi)),
                    Col::OptF32("im_pred_cal".into(), o(&im)),
                    Col::OptF32("im_lo".into(), o(&im)),
                    Col::OptF32("im_hi".into(), o(&im)),
                ]
            } else {
                vec![
                    Col::U32("candidate_id".into(), vec![0, 1, 2]),
                    Col::F64("rt_pred_cal".into(), cal.clone()),
                    Col::F64("rt_lo".into(), lo.clone()),
                    Col::F64("rt_hi".into(), hi.clone()),
                    Col::OptF64("im_pred_cal".into(), im.clone()),
                    Col::OptF64("im_lo".into(), im.clone()),
                    Col::OptF64("im_hi".into(), im.clone()),
                ]
            };
            write_table(path, cols).unwrap();
        };
        let (p64, p32) = (
            dir.join("w64.parquet").to_string_lossy().into_owned(),
            dir.join("w32.parquet").to_string_lossy().into_owned(),
        );
        write(&p64, false);
        write(&p32, true);
        let (a, b) = (
            read_run_windows(&p64, 3).unwrap(),
            read_run_windows(&p32, 3).unwrap(),
        );
        for i in 0..3 {
            for (x, y) in [
                (a.rt_lo[i], b.rt_lo[i]),
                (a.rt_hi[i], b.rt_hi[i]),
                (a.rt_cal[i], b.rt_cal[i]),
            ] {
                assert!(
                    (x.is_nan() && y.is_nan()) || x == y || ((x - y) / x).abs() < 1e-7,
                    "{x} {y}"
                );
            }
        }
        assert_eq!(a.im_lo, b.im_lo);
        assert_eq!(a.im_cal.as_ref().unwrap()[1], None);
        assert_eq!(b.im_cal.as_ref().unwrap()[1], None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(test)]
mod q1_tests {
    use super::*;
    use mumdia_core::types::{IsolationWindow, Peak};

    const STEP: f64 = 0.7614;
    const HW: f64 = 1.9;

    fn target(b: usize) -> f64 {
        394.256 + STEP * b as f64
    }

    /// `cycles` sweeps of `bins` ZT Scan bins (targets `STEP` apart, +-`HW`), 1 s a cycle,
    /// the bins 1.3 ms apart, in acquisition order.
    fn sweep(cycles: usize, bins: usize) -> Vec<Ms2Scan> {
        let mut out = Vec::new();
        for c in 0..cycles {
            for b in 0..bins {
                let t = target(b);
                out.push(Ms2Scan {
                    scan_index: out.len() as u32,
                    rt_seconds: c as f64 + 0.0013 * b as f64,
                    window: IsolationWindow {
                        target_mz: t,
                        lower_mz: t - HW,
                        upper_mz: t + HW,
                        im_lower: None,
                        im_upper: None,
                    },
                    peaks: vec![Peak {
                        mz: 500.0,
                        intensity: 1.0,
                    }],
                    im: None,
                });
            }
        }
        out
    }

    /// The re-pick's lookups: the scan at an exact retention time whose window covers the
    /// precursor (the first at that time otherwise, none off the axis), and the scan group at
    /// an exact retention time.
    #[test]
    fn the_repick_finds_its_scan_and_group_by_exact_rt() {
        let mut scans = sweep(2, 60);
        // A second scan at the RT of scan 70 whose window does not cover 420.
        let mut twin = scans[70].clone();
        twin.window.lower_mz = 300.0;
        twin.window.upper_mz = 301.0;
        scans.insert(70, twin);
        let rt = scans[71].rt_seconds;
        let pm = scans[71].window.target_mz;
        assert_eq!(scan_at_rt(&scans, rt, pm), Some(71));
        assert_eq!(scan_at_rt(&scans, rt, 1.0), Some(70));
        assert_eq!(scan_at_rt(&scans, rt + 1e-7, pm), None);
        let g = ScanGroups::empty_on(&[1.0, 2.0, 3.5], 4);
        assert_eq!(group_at(&g, 2.0), Some(1));
        assert_eq!(group_at(&g, 3.5), Some(2));
        assert_eq!(group_at(&g, 2.5), None);
        assert_eq!(group_at(&g, 9.0), None);
    }

    /// `extract.q1_traces`: a candidate's groups on the covering steps of every cycle become one
    /// group per cycle, at the retention time of the step nearest the expected Q1 centre, each
    /// fragment the least-squares amplitude of its steps under its expected profile (exact for a
    /// trace that is the profile times a height) and present when any step had it.
    #[test]
    fn the_steps_of_a_cycle_collapse_to_one_group_at_its_central_step() {
        let scans = sweep(3, 60);
        let sweep_cols = crate::spectra::Q1SweepCols {
            scan_index: (0..scans.len() as u32).collect(),
            cycle: (0..scans.len()).map(|i| (i / 60) as u32).collect(),
            step: (0..scans.len()).map(|i| (i % 60) as u32).collect(),
        };
        let grid = q1frag::Q1Grid::build(&scans, &sweep_cols).unwrap();
        let model = mumdia_core::config::Q1FragModel {
            step_mz: STEP,
            half_width_mz: 2.57,
            edge_width_mz: 4.0,
            offset_terms: Vec::new(),
            tolerances: Default::default(),
        };
        let pm = target(20) + 0.1;
        let cand = q1frag::CandQ1::new(
            &model,
            pm,
            2,
            1.0,
            &[300.0, 450.0],
            &[1, 1],
            &[1.0, 0.5],
            &|_| 1.0,
        );
        // The covering steps 18..=22 of each cycle, as extract's grid holds them.
        let s = |c: usize, b: usize| c * 60 + b;
        let rts: Vec<f64> = (0..3)
            .flat_map(|c| (18..=22).map(move |b| (c, b)))
            .map(|(c, b)| scans[s(c, b)].rt_seconds)
            .collect();
        let mut g = ScanGroups::empty_on(&rts, 2);
        // Fragment 0 in every step of cycle 1 at ten times its profile; fragment 1 in step 20 of
        // cycle 2 alone.
        for (k, b) in (18..=22).enumerate() {
            let w = cand.expected(&model, 0, target(b), 0.0, 1.0);
            g.insert(5 + k, 0, (10.0 * w) as f32);
        }
        g.insert(12, 1, 4.0);
        let cg = cycle_groups(&g, &scans, &grid, pm, &cand, &model).expect("cycles");
        assert_eq!(cg.cycle, vec![0, 1, 2]);
        assert_eq!(cg.groups.len(), 3);
        // The representative step is the one nearest the expected centre.
        let rep = grid.nearest_step(cand.centre) as usize;
        assert_eq!(cg.rt[1], scans[s(1, rep)].rt_seconds);
        assert!(cg.groups.get(0, 0).is_none() && cg.groups.get(0, 1).is_none());
        let v = cg.groups.get(1, 0).expect("present in cycle 1");
        assert!((v - 10.0).abs() < 1e-4, "{v}");
        assert!(cg.groups.get(1, 1).is_none());
        // One step of five: present, at the least-squares amplitude of a lone sample.
        let w: Vec<f64> = (18..=22)
            .map(|b| cand.expected(&model, 1, target(b), 0.0, 1.0))
            .collect();
        let want = 4.0 * w[2] / w.iter().map(|x| x * x).sum::<f64>();
        let v = cg.groups.get(2, 1).expect("present in cycle 2");
        assert!((v as f64 - want).abs() < 1e-5, "{v} {want}");
        // A group that is not a scan of the sweep: no cycles.
        let off = ScanGroups::empty_on(&[0.123456], 2);
        assert!(cycle_groups(&off, &scans, &grid, pm, &cand, &model).is_none());
    }
}
