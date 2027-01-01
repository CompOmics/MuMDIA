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
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use arrow::array::{
    Array, ArrayRef, Float32Array, Float64Array, Int32Array, ListArray, StringBuilder, UInt32Array,
};
use arrow::buffer::{OffsetBuffer, ScalarBuffer};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use mumdia_core::config::{ExtractConfig, GateMode, GridSlots, MemoryBudget, PeakClaim};
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{
    BatchWriter, Col, TableFile, TableWriter, WriteOptions, WRITE_TABLE_CHUNK_ROWS,
};
use serde_json::json;
use tracing::{debug, info, warn};

use mumdia_core::constants::{ppm_bounds, ISOTOPE_SPACING};

use crate::index::{Library, WriterCursor};
use crate::masscal::MassOffset;
use crate::matchers::binning::LogBins;
#[cfg(test)]
use crate::matchers::fragindex::NarrowedProbe;
use crate::matchers::fragindex::{
    BinnedProbe, FragIndex, LocalIndex, LocalIndexSpec, LocalWindowFilter, WindowNarrow,
};
use crate::spectra::{
    load_ms1_run, load_ms2_run, Ms1Run, Ms1Scan, Ms2Catalog, Ms2Run, Ms2View, ScanIm, ScanPeaks,
};
use crate::stages::q1frag;
use crate::stages::q1trace;
use crate::stages::quant_pattern::{FastMap, FastSet};
use crate::stages::rt_im_train::{Bounds4D, RtWindows, WindowBounds, WindowHit};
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
        let lib = Library::load_for_extract(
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

    /// Owned heap capacity bytes held by the shared library.
    pub fn resident_bytes(&self) -> usize {
        self.lib.resident_bytes()
    }
}

/// One run's flat SoA spectra ([`Ms2Run`] / [`Ms1Run`]), lent to a stage instead of being
/// re-decoded by it. Each field is independent: `ms1: Some(&run)` works with `ms2: None`.
/// An empty lent `&Ms2Run` or `&Ms1Run` never means "this run has no such spectra": extract
/// falls back to decoding the named path with a warning, matching [`SharedScans`].
#[derive(Clone, Copy, Default)]
pub struct SharedRuns<'a> {
    pub ms2: Option<&'a Ms2Run>,
    pub ms1: Option<&'a Ms1Run>,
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

/// Unified read-only view over MS1 spectra (AoS `&[Ms1Scan]` / `Vec<Ms1Scan>`, flat SoA
/// `Ms1Run`, or [`Ms1Store`]).
trait Ms1View {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn mz(&self, si: usize) -> &[f32];
    fn intensity(&self, si: usize) -> &[f32];
    fn im(&self, si: usize) -> Option<ScanIm<'_>>;
    fn capacity_bytes(&self) -> usize;
}

impl Ms1View for [Ms1Scan] {
    #[inline]
    fn len(&self) -> usize {
        self.len()
    }
    #[inline]
    fn mz(&self, si: usize) -> &[f32] {
        &self[si].mz
    }
    #[inline]
    fn intensity(&self, si: usize) -> &[f32] {
        &self[si].intensity
    }
    #[inline]
    fn im(&self, si: usize) -> Option<ScanIm<'_>> {
        self[si].im.as_deref().map(ScanIm::F32)
    }
    fn capacity_bytes(&self) -> usize {
        use crate::memlog::bytes_of_cap;
        std::mem::size_of_val(self)
            + self
                .iter()
                .map(|s| {
                    bytes_of_cap(&s.mz)
                        + bytes_of_cap(&s.intensity)
                        + s.im.as_ref().map_or(0, bytes_of_cap)
                })
                .sum::<usize>()
    }
}

impl Ms1View for Vec<Ms1Scan> {
    #[inline]
    fn len(&self) -> usize {
        self.as_slice().len()
    }
    #[inline]
    fn mz(&self, si: usize) -> &[f32] {
        Ms1View::mz(self.as_slice(), si)
    }
    #[inline]
    fn intensity(&self, si: usize) -> &[f32] {
        Ms1View::intensity(self.as_slice(), si)
    }
    #[inline]
    fn im(&self, si: usize) -> Option<ScanIm<'_>> {
        Ms1View::im(self.as_slice(), si)
    }
    fn capacity_bytes(&self) -> usize {
        self.capacity() * std::mem::size_of::<Ms1Scan>()
            + self
                .iter()
                .map(|s| {
                    crate::memlog::bytes_of_cap(&s.mz)
                        + crate::memlog::bytes_of_cap(&s.intensity)
                        + s.im.as_ref().map_or(0, crate::memlog::bytes_of_cap)
                })
                .sum::<usize>()
    }
}

impl Ms1View for Ms1Run {
    #[inline]
    fn len(&self) -> usize {
        Ms1Run::len(self)
    }
    #[inline]
    fn mz(&self, si: usize) -> &[f32] {
        Ms1Run::mz(self, si)
    }
    #[inline]
    fn intensity(&self, si: usize) -> &[f32] {
        Ms1Run::intensity(self, si)
    }
    #[inline]
    fn im(&self, si: usize) -> Option<ScanIm<'_>> {
        Ms1Run::im(self, si)
    }
    fn capacity_bytes(&self) -> usize {
        Ms1Run::capacity_bytes(self)
    }
}

/// Owned or borrowed MS1 spectrum backing for one extract call.
enum Ms1Store<'a> {
    Run(Ms1Run),
    LentRun(&'a Ms1Run),
    Slice(&'a [Ms1Scan]),
}

impl Ms1Store<'_> {
    fn rts(&self) -> Cow<'_, [f64]> {
        match self {
            Ms1Store::Run(r) => Cow::Borrowed(r.rt_seconds()),
            Ms1Store::LentRun(r) => Cow::Borrowed(r.rt_seconds()),
            Ms1Store::Slice(s) => Cow::Owned(s.iter().map(|x| x.rt_seconds).collect()),
        }
    }

    fn is_lent(&self) -> bool {
        matches!(self, Ms1Store::LentRun(_) | Ms1Store::Slice(_))
    }

    fn peak_near_dir(
        &self,
        dir: &Ms1MzDir,
        si: usize,
        target: f64,
        tol_ppm: f64,
        near: Option<f64>,
    ) -> Option<usize> {
        let im = self.im(si)?;
        let mz = self.mz(si);
        let intensity = self.intensity(si);
        let (lo, hi) = ppm_bounds(target, tol_ppm);
        let mut i = dir.lower_bound(si, mz, lo);
        let mut best: Option<(f64, usize)> = None;
        while i < mz.len() && (mz[i] as f64) <= hi {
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
}

impl Ms1View for Ms1Store<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Ms1Store::Run(r) => r.len(),
            Ms1Store::LentRun(r) => r.len(),
            Ms1Store::Slice(s) => s.len(),
        }
    }
    #[inline]
    fn mz(&self, si: usize) -> &[f32] {
        match self {
            Ms1Store::Run(r) => r.mz(si),
            Ms1Store::LentRun(r) => r.mz(si),
            Ms1Store::Slice(s) => &s[si].mz,
        }
    }
    #[inline]
    fn intensity(&self, si: usize) -> &[f32] {
        match self {
            Ms1Store::Run(r) => r.intensity(si),
            Ms1Store::LentRun(r) => r.intensity(si),
            Ms1Store::Slice(s) => &s[si].intensity,
        }
    }
    #[inline]
    fn im(&self, si: usize) -> Option<ScanIm<'_>> {
        match self {
            Ms1Store::Run(r) => r.im(si),
            Ms1Store::LentRun(r) => r.im(si),
            Ms1Store::Slice(s) => s[si].im.as_deref().map(ScanIm::F32),
        }
    }
    fn capacity_bytes(&self) -> usize {
        match self {
            Ms1Store::Run(r) => r.capacity_bytes(),
            Ms1Store::LentRun(r) => r.capacity_bytes(),
            Ms1Store::Slice(s) => Ms1View::capacity_bytes(*s),
        }
    }
}

/// Unified read-only view over MS2 spectra (AoS slices, flat SoA [`Ms2Run`], [`Ms2View`], or
/// catalog-backed [`CatalogMs2Source`]).
trait Ms2Source: Sync {
    fn len(&self) -> usize;
    fn rt(&self, si: usize) -> f64;
    fn window(&self, si: usize) -> &mumdia_core::types::IsolationWindow;
    fn im(&self, si: usize) -> Option<ScanIm<'_>>;
    fn peaks(&self, si: usize) -> ScanPeaks<'_>;
}

impl Ms2Source for [Ms2Scan] {
    #[inline]
    fn len(&self) -> usize {
        self.len()
    }
    #[inline]
    fn rt(&self, si: usize) -> f64 {
        self[si].rt_seconds
    }
    #[inline]
    fn window(&self, si: usize) -> &mumdia_core::types::IsolationWindow {
        &self[si].window
    }
    #[inline]
    fn im(&self, si: usize) -> Option<ScanIm<'_>> {
        self[si].im.as_deref().map(ScanIm::F32)
    }
    #[inline]
    fn peaks(&self, si: usize) -> ScanPeaks<'_> {
        ScanPeaks::AoS(&self[si].peaks)
    }
}

impl Ms2Source for Vec<Ms2Scan> {
    #[inline]
    fn len(&self) -> usize {
        self.as_slice().len()
    }
    #[inline]
    fn rt(&self, si: usize) -> f64 {
        Ms2Source::rt(self.as_slice(), si)
    }
    #[inline]
    fn window(&self, si: usize) -> &mumdia_core::types::IsolationWindow {
        Ms2Source::window(self.as_slice(), si)
    }
    #[inline]
    fn im(&self, si: usize) -> Option<ScanIm<'_>> {
        Ms2Source::im(self.as_slice(), si)
    }
    #[inline]
    fn peaks(&self, si: usize) -> ScanPeaks<'_> {
        Ms2Source::peaks(self.as_slice(), si)
    }
}

impl Ms2Source for Ms2Run {
    #[inline]
    fn len(&self) -> usize {
        Ms2Run::len(self)
    }
    #[inline]
    fn rt(&self, si: usize) -> f64 {
        Ms2Run::rt(self, si)
    }
    #[inline]
    fn window(&self, si: usize) -> &mumdia_core::types::IsolationWindow {
        Ms2Run::window(self, si)
    }
    #[inline]
    fn im(&self, si: usize) -> Option<ScanIm<'_>> {
        Ms2Run::im(self, si)
    }
    #[inline]
    fn peaks(&self, si: usize) -> ScanPeaks<'_> {
        ScanPeaks::SoA {
            mz: self.mz(si),
            intensity: self.intensity(si),
        }
    }
}

impl Ms2Source for Ms2View<'_> {
    #[inline]
    fn len(&self) -> usize {
        Ms2View::len(self)
    }
    #[inline]
    fn rt(&self, si: usize) -> f64 {
        Ms2View::rt(self, si)
    }
    #[inline]
    fn window(&self, si: usize) -> &mumdia_core::types::IsolationWindow {
        Ms2View::window(self, si)
    }
    #[inline]
    fn im(&self, si: usize) -> Option<ScanIm<'_>> {
        Ms2View::im(self, si)
    }
    #[inline]
    fn peaks(&self, si: usize) -> ScanPeaks<'_> {
        Ms2View::peaks(self, si)
    }
}

const NO_CHUNK: u32 = u32::MAX;

struct CachedChunk {
    max_hi_cid: u32,
    wids: Vec<u32>,
    run: Ms2Run,
}

/// Active-window peak cache for catalog-backed MS2 streaming (`EI-02`).
/// Indexed by global catalog scan index so `Hit::scan` is always the global catalog index.
struct LoadedBatch {
    scan_loc: Vec<(u32, u32)>,
    wid_chunk: Vec<Option<u32>>,
    chunks: Vec<Option<CachedChunk>>,
}

impl LoadedBatch {
    fn new(n_scans: usize, n_windows: usize) -> Self {
        Self {
            scan_loc: vec![(NO_CHUNK, 0); n_scans],
            wid_chunk: vec![None; n_windows],
            chunks: Vec::new(),
        }
    }

    fn capacity_bytes(&self) -> usize {
        use crate::memlog::bytes_of_cap;
        let chunks_bytes: usize = self
            .chunks
            .iter()
            .filter_map(Option::as_ref)
            .map(|c| c.run.capacity_bytes() + bytes_of_cap(&c.wids))
            .sum();
        bytes_of_cap(&self.scan_loc)
            + bytes_of_cap(&self.wid_chunk)
            + self.chunks.capacity() * std::mem::size_of::<Option<CachedChunk>>()
            + chunks_bytes
    }

    fn prepare_batch(
        &mut self,
        catalog: &Ms2Catalog,
        want_wids: &[u32],
        wid_hi_cid: &[u32],
        evict_le_cid: u32,
    ) -> Result<()> {
        let n_w = self.wid_chunk.len();
        let mut wanted = vec![false; n_w];
        for &w in want_wids {
            if let Some(slot) = wanted.get_mut(w as usize) {
                *slot = true;
            }
        }
        for chunk_slot in 0..self.chunks.len() {
            let evict = match &self.chunks[chunk_slot] {
                Some(c) => {
                    c.max_hi_cid <= evict_le_cid && c.wids.iter().all(|&w| !wanted[w as usize])
                }
                None => false,
            };
            if evict {
                if let Some(c) = self.chunks[chunk_slot].take() {
                    for &w in &c.wids {
                        if self.wid_chunk[w as usize] == Some(chunk_slot as u32) {
                            self.wid_chunk[w as usize] = None;
                        }
                    }
                    let slot_u32 = chunk_slot as u32;
                    for loc in &mut self.scan_loc {
                        if loc.0 == slot_u32 {
                            *loc = (NO_CHUNK, 0);
                        }
                    }
                }
            }
        }
        let mut missing_wids: Vec<u32> = want_wids
            .iter()
            .copied()
            .filter(|&w| (w as usize) < n_w && self.wid_chunk[w as usize].is_none())
            .collect();
        missing_wids.sort_unstable();
        missing_wids.dedup();
        if missing_wids.is_empty() {
            return Ok(());
        }
        let missing_sis = catalog.scan_indices_for_windows(&missing_wids);
        let run = catalog.load_scans(&missing_sis)?;
        debug_assert_eq!(run.len(), missing_sis.len());
        let max_hi_cid = missing_wids
            .iter()
            .map(|&w| wid_hi_cid[w as usize])
            .max()
            .unwrap_or(0);
        let slot_idx = match self.chunks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.chunks.push(None);
                self.chunks.len() - 1
            }
        };
        let slot_u32 = slot_idx as u32;
        for (local_si, &global_si) in missing_sis.iter().enumerate() {
            self.scan_loc[global_si] = (slot_u32, local_si as u32);
        }
        for &w in &missing_wids {
            self.wid_chunk[w as usize] = Some(slot_u32);
        }
        self.chunks[slot_idx] = Some(CachedChunk {
            max_hi_cid,
            wids: missing_wids,
            run,
        });
        Ok(())
    }

    #[inline]
    fn locate(&self, si: usize) -> (&Ms2Run, usize) {
        let (slot, local) = self.scan_loc[si];
        debug_assert_ne!(
            slot, NO_CHUNK,
            "catalog scan {si} is not resident in active batch"
        );
        let chunk = self.chunks[slot as usize]
            .as_ref()
            .expect("active batch chunk slot");
        (&chunk.run, local as usize)
    }
}

struct CatalogStream {
    catalog: Ms2Catalog,
    loaded: LoadedBatch,
    wid_hi_cid: Vec<u32>,
    est_full_ms2_bytes: f64,
    max_batch_bytes: usize,
}

struct CatalogMs2Source<'a> {
    catalog: &'a Ms2Catalog,
    loaded: &'a LoadedBatch,
}

impl Ms2Source for CatalogMs2Source<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.catalog.len()
    }
    #[inline]
    fn rt(&self, si: usize) -> f64 {
        self.catalog.rt(si)
    }
    #[inline]
    fn window(&self, si: usize) -> &mumdia_core::types::IsolationWindow {
        self.catalog.window(si)
    }
    #[inline]
    fn im(&self, si: usize) -> Option<ScanIm<'_>> {
        if !self.catalog.has_im() {
            return None;
        }
        let (run, local) = self.loaded.locate(si);
        run.im(local)
    }
    #[inline]
    fn peaks(&self, si: usize) -> ScanPeaks<'_> {
        let (run, local) = self.loaded.locate(si);
        ScanPeaks::SoA {
            mz: run.mz(local),
            intensity: run.intensity(local),
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum Ms2Backing<'a> {
    Lent(Ms2View<'a>),
    FullRun(Ms2Run),
    Catalog(Box<CatalogStream>),
}

/// The retention time of `h`: the RT of the scan it was observed in.
#[inline]
fn hit_rt<S: Ms2Source + ?Sized>(scans: &S, h: &Hit) -> f64 {
    scans.rt(h.scan as usize)
}

/// One isolation window of the chromatogram grid: its m/z bounds and its sorted scan RTs.
type GridWindow = (f64, f64, Vec<f64>);

/// `extract.grid_slots`: of the slots in `cover` (indices into `slot_im`, each slot's 1/K0
/// bounds), those whose 1/K0 range overlaps `[lo, hi]`, or when none does, those at the
/// smallest 1/K0 distance from it (ties all stay). A slot without 1/K0 bounds always stays,
/// and `cover` comes back whole when none of its slots has bounds. Order is kept.
fn im_matched_slots_into(
    cover: &[usize],
    slot_im: &[Option<(f32, f32)>],
    lo: f32,
    hi: f32,
    out: &mut Vec<usize>,
) {
    out.clear();
    let gap = |k: usize| -> Option<f32> {
        slot_im[k].map(|(a, b)| {
            if b < lo {
                lo - b
            } else if a > hi {
                a - hi
            } else {
                0.0
            }
        })
    };
    let best = cover
        .iter()
        .filter_map(|&k| gap(k))
        .fold(f32::INFINITY, f32::min);
    out.extend(
        cover
            .iter()
            .copied()
            .filter(|&k| gap(k).is_none_or(|g| g <= best)),
    );
}

/// The share of the m/z range covered by the grid windows that lies in two or more of them:
/// 1 on a method that acquires every m/z range in two 1/K0 slots, a few percent where
/// neighbouring windows only overlap at their edges.
fn two_slot_share(windows: &[GridWindow]) -> f64 {
    let mut edges: Vec<(f64, i32)> = windows.iter().flat_map(|w| [(w.0, 1), (w.1, -1)]).collect();
    edges.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut depth, mut any, mut two) = (0i32, 0.0f64, 0.0f64);
    for pair in edges.windows(2) {
        depth += pair[0].1;
        let width = pair[1].0 - pair[0].0;
        if depth >= 1 {
            any += width;
        }
        if depth >= 2 {
            two += width;
        }
    }
    if any > 0.0 {
        two / any
    } else {
        0.0
    }
}

/// `extract.grid_slots = auto` takes the 1/K0-matched slots from this [`two_slot_share`] on.
/// The public methods measured lie at 1.0 (two slots per m/z range) or at most 0.06 (one).
const TWO_SLOT_MIN_SHARE: f64 = 0.5;

#[cfg(test)]
fn im_matched_slots(
    cover: &[usize],
    slot_im: &[Option<(f32, f32)>],
    lo: f32,
    hi: f32,
) -> Vec<usize> {
    let mut out = Vec::new();
    im_matched_slots_into(cover, slot_im, lo, hi, &mut out);
    out
}

/// The run's cycle time: the median spacing, in seconds, of consecutive scans of one
/// isolation window, over every window ([`IsolationWindow::key`]). 0 for fewer than two scans
/// of any window.
///
/// [`IsolationWindow::key`]: mumdia_core::types::IsolationWindow::key
fn cycle_time_from<'a>(
    n_scans: usize,
    rt_of: impl Fn(usize) -> f64,
    window_of: impl Fn(usize) -> &'a mumdia_core::types::IsolationWindow,
) -> f64 {
    let mut by_window: BTreeMap<WindowKey, Vec<f64>> = BTreeMap::new();
    for si in 0..n_scans {
        by_window
            .entry(window_of(si).key())
            .or_default()
            .push(rt_of(si));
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
fn peak_hit_im(sim: Option<ScanIm<'_>>, j: usize) -> u16 {
    sim.map_or(0, |v| hit_im(v.get(j)))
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
    /// The per-peak 1/K0 the test reads for a scan whose IM slice is `sim`: `Some` only when
    /// the gate is on and the scan carries 1/K0.
    #[inline]
    fn scan_im<'s>(&self, sim: Option<ScanIm<'s>>) -> Option<ScanIm<'s>> {
        if self.im_gate {
            sim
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
    #[cfg(test)]
    #[inline]
    fn pads(&self, c: usize, rt: f64, pim: Option<f32>) -> bool {
        self.pad > 0.0 && self.win.admits_padded(c, rt, pim, self.pad)
    }

    /// Single-load classification into `Reject | Inside | Pad`.
    #[inline]
    fn classify(&self, c: usize, rt: f64, pim: Option<f32>) -> WindowHit {
        self.win.classify(c, rt, pim, self.pad)
    }

    /// Whether candidate `c` claims a peak at `(rt, pim)` on the two-pass paths: checks the
    /// L2-resident 1-bit `CandMask` before the DRAM-backed [`RtWindows`] bounds.
    #[inline]
    fn claims(&self, restrict: Option<&CandMask>, c: u32, rt: f64, pim: Option<f32>) -> bool {
        restrict.is_none_or(|s| s.contains(c)) && self.admits(c as usize, rt, pim)
    }
}

/// Monotonic cursor counterpart of [`MassOffset::factor_at`] for ascending-m/z peak lists
/// (`grid_mz.len() >= 2`). Uses `total_cmp` to match `binary_search_by(|g| g.total_cmp(&mz))`
/// bit-for-bit across `-0.0`, `+0.0`, `±inf`, `NaN`, and out-of-order peaks.
#[inline]
fn factor_at_cursor(mass_off: &MassOffset, mz: f64, idx: &mut usize) -> f64 {
    let gm = &mass_off.grid_mz;
    let gp = &mass_off.grid_ppm;
    if !mz.is_finite() || (*idx > 0 && mz.total_cmp(&gm[*idx - 1]).is_lt()) {
        return mass_off.factor_at(mz);
    }
    let n = gm.len();
    while *idx < n && gm[*idx].total_cmp(&mz).is_lt() {
        *idx += 1;
    }
    let ppm = if *idx < n && gm[*idx].total_cmp(&mz).is_eq() {
        gp[*idx]
    } else if *idx > 0 && gm[*idx - 1].total_cmp(&mz).is_eq() {
        gp[*idx - 1]
    } else if *idx == 0 {
        gp[0]
    } else if *idx >= n {
        gp[n - 1]
    } else {
        let (x0, x1) = (gm[*idx - 1], gm[*idx]);
        let (y0, y1) = (gp[*idx - 1], gp[*idx]);
        y0 + (y1 - y0) * (mz - x0) / (x1 - x0)
    };
    1.0 + ppm * 1e-6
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
    fn with_capacity(n_cands: usize, n_hits: usize) -> HitStore {
        let mut offs = Vec::with_capacity(n_cands + 1);
        offs.push(0);
        HitStore {
            cids: Vec::with_capacity(n_cands),
            offs,
            hits: Vec::with_capacity(n_hits),
        }
    }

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

    /// Drop the first `consumed` candidates and their hits, reallocating to exact remaining
    /// size so dead prefix memory is returned to the allocator.
    fn trim_prefix(&mut self, consumed: usize) {
        if consumed == 0 {
            return;
        }
        if consumed >= self.len() {
            self.clear();
            return;
        }
        let cut = self.offs[consumed];
        let rem_cands = self.cids.len() - consumed;
        let rem_hits = self.hits.len() - cut;
        let mut cids = Vec::with_capacity(rem_cands);
        cids.extend_from_slice(&self.cids[consumed..]);
        let mut offs = Vec::with_capacity(rem_cands + 1);
        offs.extend(self.offs[consumed..].iter().map(|&o| o - cut));
        let mut hits = Vec::with_capacity(rem_hits);
        hits.extend_from_slice(&self.hits[cut..]);
        self.cids = cids;
        self.offs = offs;
        self.hits = hits;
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
#[cfg(test)]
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
    if n.saturating_mul(4) < span {
        let mut order: Vec<(u32, u32)> = cid
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                debug_assert!(c >= lo && c < hi);
                (c, i as u32)
            })
            .collect();
        order.sort_unstable();
        let mut n_occ = 1usize;
        for w in order.windows(2) {
            if w[0].0 != w[1].0 {
                n_occ += 1;
            }
        }
        let mut cids = Vec::with_capacity(n_occ);
        let mut offs = Vec::with_capacity(n_occ + 1);
        let mut out_hits = Vec::with_capacity(n);
        let mut prev: Option<u32> = None;
        for (c, idx) in order {
            if prev != Some(c) {
                cids.push(c);
                offs.push(out_hits.len());
                prev = Some(c);
            }
            out_hits.push(hits[idx as usize]);
        }
        offs.push(n);
        hits.copy_from_slice(&out_hits);
        return (cids, offs);
    }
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
    let mut n_occ = 0usize;
    for v in cum.iter_mut() {
        let k = *v;
        *v = running;
        if k > 0 {
            n_occ += 1;
            running += k;
        }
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
    let mut cids: Vec<u32> = Vec::with_capacity(n_occ);
    let mut offs: Vec<usize> = Vec::with_capacity(n_occ + 1);
    offs.push(0);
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

struct HitBucket {
    cids: Vec<u16>,
    hits: Vec<Hit>,
}

/// 2-level coarse candidate bucketing (`EI-19`): stores 2-byte local candidate ids (`u16`,
/// `shift` clamped to `<= 16`) and finalizes one bucket at a time into exact-capacity
/// [`HitStore`] parts with zero doubling slack and zero cycle-following pointer chasing.
struct BucketedHits {
    lo: u32,
    hi: u32,
    shift: u32,
    mask: u32,
    buckets: Vec<HitBucket>,
}

impl BucketedHits {
    fn new(lo: u32, hi: u32) -> Self {
        let span = hi.saturating_sub(lo);
        if span == 0 {
            return Self {
                lo,
                hi,
                shift: 12,
                mask: (1u32 << 12) - 1,
                buckets: Vec::new(),
            };
        }
        let mut shift = if (4096..=16_384).contains(&span) {
            10
        } else {
            12
        };
        while (span as u64).div_ceil(1u64 << shift) > 256 && shift < 16 {
            shift += 1;
        }
        let n_buckets = (span as u64).div_ceil(1u64 << shift) as usize;
        let mask = (1u32 << shift) - 1;
        let buckets = (0..n_buckets)
            .map(|_| HitBucket {
                cids: Vec::new(),
                hits: Vec::new(),
            })
            .collect();
        Self {
            lo,
            hi,
            shift,
            mask,
            buckets,
        }
    }

    #[inline]
    fn push(&mut self, cid: u32, hit: Hit) {
        debug_assert!(cid >= self.lo && cid < self.hi);
        let rel = cid - self.lo;
        let b = (rel >> self.shift) as usize;
        let bucket = &mut self.buckets[b];
        bucket.cids.push((rel & self.mask) as u16);
        bucket.hits.push(hit);
    }

    fn into_stores(self) -> Vec<HitStore> {
        let mut parts = Vec::new();
        let mut cum: Vec<u32> = Vec::new();
        let zero_hit = Hit {
            scan: 0,
            frag: 0,
            inten: 0.0,
            obs_mz: 0.0,
            im: 0,
        };
        for (bi, bucket) in self.buckets.into_iter().enumerate() {
            let HitBucket {
                cids: b_cids,
                hits: b_hits,
            } = bucket;
            let bn = b_hits.len();
            if bn == 0 {
                continue;
            }
            assert!(
                bn <= u32::MAX as usize,
                "a single bucket produced {bn} hits, past the u32 slot index"
            );
            let b_lo = self.lo + ((bi as u32) << self.shift);
            let b_span = (self.hi - b_lo).min(1u32 << self.shift) as usize;
            if bn.saturating_mul(4) < b_span {
                // Sparse path: skip touching `cum`. Tie-break on arrival index `i` for stability.
                let mut order: Vec<(u16, u32)> = b_cids
                    .iter()
                    .enumerate()
                    .map(|(i, &lc)| (lc, i as u32))
                    .collect();
                drop(b_cids);
                order.sort_unstable();
                let mut n_occ = 1usize;
                for w in order.windows(2) {
                    if w[0].0 != w[1].0 {
                        n_occ += 1;
                    }
                }
                let mut cids = Vec::with_capacity(n_occ);
                let mut offs = Vec::with_capacity(n_occ + 1);
                let mut out_hits = Vec::with_capacity(bn);
                let mut prev_lc: Option<u16> = None;
                for (lc, idx) in order {
                    if prev_lc != Some(lc) {
                        cids.push(b_lo + u32::from(lc));
                        offs.push(out_hits.len());
                        prev_lc = Some(lc);
                    }
                    out_hits.push(b_hits[idx as usize]);
                }
                drop(b_hits);
                offs.push(bn);
                parts.push(HitStore {
                    cids,
                    offs,
                    hits: out_hits,
                });
            } else {
                // Dense path: L1/L2-local counting scatter (zero pointer-chasing cycles).
                cum.clear();
                cum.resize(b_span, 0);
                for &lc in &b_cids {
                    cum[lc as usize] += 1;
                }
                let mut running = 0u32;
                let mut n_occ = 0usize;
                for v in cum.iter_mut() {
                    let k = *v;
                    *v = running;
                    if k > 0 {
                        n_occ += 1;
                        running += k;
                    }
                }
                debug_assert_eq!(running as usize, bn);
                let mut out_hits = vec![zero_hit; bn];
                for (&lc, &h) in b_cids.iter().zip(b_hits.iter()) {
                    let slot = &mut cum[lc as usize];
                    out_hits[*slot as usize] = h;
                    *slot += 1;
                }
                drop(b_cids);
                drop(b_hits);
                let mut cids = Vec::with_capacity(n_occ);
                let mut offs = Vec::with_capacity(n_occ + 1);
                offs.push(0);
                let mut prev = 0u32;
                for (c, &end) in cum.iter().enumerate() {
                    if end > prev {
                        cids.push(b_lo + c as u32);
                        offs.push(end as usize);
                    }
                    prev = end;
                }
                parts.push(HitStore {
                    cids,
                    offs,
                    hits: out_hits,
                });
            }
        }
        parts
    }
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

    /// Candidates not yet gathered out of this run.
    fn cands_left(&self) -> usize {
        match self.parts.get(self.pi) {
            None => 0,
            Some(p) => {
                (p.len() - self.ci)
                    + self.parts[self.pi + 1..]
                        .iter()
                        .map(|q| q.len())
                        .sum::<usize>()
            }
        }
    }

    /// Highest pending candidate id in this run, or `None` when exhausted.
    #[cfg(test)]
    fn last_cid(&self) -> Option<u32> {
        for j in (self.pi..self.parts.len()).rev() {
            let from = if j == self.pi { self.ci } else { 0 };
            if self.parts[j].len() > from {
                return self.parts[j].cids.last().copied();
            }
        }
        None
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

/// [`gather_chunk`] using a min-heap for wide merges and freeing each source part as soon
/// as its last candidate is copied into `out`.
fn gather_chunk_releasing(runs: &mut [HitRun], bound: u32, max_cands: usize, out: &mut HitStore) {
    out.clear();
    if runs.len() <= 2 {
        while out.len() < max_cands {
            let mut min_cid: Option<u32> = None;
            for r in runs.iter() {
                if let Some(c) = r.peek() {
                    if min_cid.is_none_or(|m| c < m) {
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
                    r.release_consumed();
                }
            }
        }
        return;
    }
    let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(runs.len());
    for (ri, r) in runs.iter().enumerate() {
        if let Some(c) = r.peek() {
            if c < bound {
                heap.push(Reverse((c, ri)));
            }
        }
    }
    while out.len() < max_cands {
        let Some(Reverse((cid, _))) = heap.peek().copied() else {
            break;
        };
        while let Some(Reverse((c, ri))) = heap.peek().copied() {
            if c != cid {
                break;
            }
            heap.pop();
            let r = &mut runs[ri];
            out.push_segment(cid, r.current());
            r.advance();
            r.release_consumed();
            if let Some(next_cid) = r.peek() {
                if next_cid < bound {
                    heap.push(Reverse((next_cid, ri)));
                }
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
                runs[r].release_consumed();
                if !ok {
                    return true;
                }
                continue;
            }
        }
        gather_chunk(runs, bound, max_cands, chunk);
        for r in runs.iter_mut() {
            r.release_consumed();
        }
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
    /// Part-level connected-component sweep-line (`EI-04`): every live part across all runs
    /// is tagged with its original window order and grouped by overlapping `[first, last]`
    /// candidate ranges. Disjoint carryover parts stay zero-copy (exact existing `HitStore`
    /// allocation); only genuinely overlapping components are merged, in original window
    /// order, into a single exact-capacity `HitStore`.
    fn compact(&mut self) {
        const TRIM_PREFIX_MIN_BYTES: usize = 64 << 20;
        for r in self.runs.iter_mut() {
            r.release_consumed();
        }
        self.runs.retain(|r| r.peek().is_some());
        if self.runs.len() <= 1 {
            if let Some(r) = self.runs.first_mut() {
                if r.ci > 0 {
                    let p = &mut r.parts[r.pi];
                    let dead_hits = p.offs[r.ci];
                    let total_hits = p.hits.len();
                    if dead_hits * std::mem::size_of::<Hit>() >= TRIM_PREFIX_MIN_BYTES
                        && dead_hits.saturating_mul(2) >= total_hits
                    {
                        p.trim_prefix(r.ci);
                        r.ci = 0;
                    }
                }
            }
            return;
        }
        struct LivePart {
            order: usize,
            first: u32,
            last: u32,
            store: HitStore,
            ci: usize,
        }
        let mut live: Vec<Option<LivePart>> = Vec::new();
        let mut order = 0usize;
        for r in std::mem::take(&mut self.runs) {
            let r_pi = r.pi;
            let r_ci = r.ci;
            for (idx, store) in r.parts.into_iter().enumerate() {
                if idx < r_pi {
                    continue;
                }
                let ci = if idx == r_pi { r_ci } else { 0 };
                if ci >= store.len() {
                    continue;
                }
                let first = store.cids[ci];
                let last = *store.cids.last().expect("non-empty live part");
                live.push(Some(LivePart {
                    order,
                    first,
                    last,
                    store,
                    ci,
                }));
                order += 1;
            }
        }
        if live.is_empty() {
            return;
        }
        let mut sorted: Vec<usize> = (0..live.len()).collect();
        sorted.sort_by_key(|&i| {
            let p = live[i].as_ref().expect("present");
            (p.first, p.order)
        });
        let mut components: Vec<Vec<usize>> = Vec::new();
        let mut cur_comp = vec![sorted[0]];
        let mut cur_max = live[sorted[0]].as_ref().expect("present").last;
        for &idx in &sorted[1..] {
            let p = live[idx].as_ref().expect("present");
            if p.first <= cur_max {
                cur_comp.push(idx);
                cur_max = cur_max.max(p.last);
            } else {
                components.push(cur_comp);
                cur_comp = vec![idx];
                cur_max = p.last;
            }
        }
        components.push(cur_comp);

        let mut out_parts: Vec<HitStore> = Vec::with_capacity(components.len());
        let mut first_ci = 0usize;
        for mut comp in components {
            if comp.len() == 1 {
                let mut part = live[comp[0]].take().expect("taken once");
                if out_parts.is_empty() {
                    first_ci = part.ci;
                } else if part.ci > 0 {
                    part.store.trim_prefix(part.ci);
                }
                out_parts.push(part.store);
            } else {
                comp.sort_by_key(|&i| live[i].as_ref().expect("present").order);
                let mut comp_runs: Vec<HitRun> = Vec::with_capacity(comp.len());
                let mut est_cands = 0usize;
                let mut est_hits = 0usize;
                for i in comp {
                    let part = live[i].take().expect("taken once");
                    let mut r = HitRun {
                        parts: vec![part.store],
                        pi: 0,
                        ci: part.ci,
                    };
                    r.settle();
                    est_cands += r.cands_left();
                    est_hits += r.hits_left();
                    comp_runs.push(r);
                }
                let mut merged = HitStore::with_capacity(est_cands, est_hits);
                gather_chunk_releasing(&mut comp_runs, u32::MAX, usize::MAX, &mut merged);
                if !merged.is_empty() {
                    out_parts.push(merged);
                }
            }
        }
        let mut run = HitRun {
            parts: out_parts,
            pi: 0,
            ci: first_ci,
        };
        run.settle();
        if run.peek().is_some() {
            self.runs = vec![run];
        }
    }
}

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
    /// Pre-sized chunk for `n` chromatogram rows (`EI-16`).
    fn with_capacity(n: usize, is_v2: bool, with_im: bool, with_q1_class: bool) -> Self {
        Self {
            rows: crate::chromatograms::Rows {
                cid: Vec::with_capacity(n),
                name: Vec::with_capacity(n),
                frag_mz: Vec::with_capacity(n),
                frag_obs_mz: Vec::with_capacity(n),
                predicted_intensity: Vec::with_capacity(n),
                rt: Vec::with_capacity(n),
                intensity: Vec::with_capacity(n),
                trace_offset: if is_v2 {
                    Vec::with_capacity(n)
                } else {
                    Vec::new()
                },
                trace_len: if is_v2 {
                    Vec::with_capacity(n)
                } else {
                    Vec::new()
                },
                im: if with_im {
                    Vec::with_capacity(n)
                } else {
                    Vec::new()
                },
                q1_class: if with_q1_class {
                    Vec::with_capacity(n)
                } else {
                    Vec::new()
                },
            },
        }
    }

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

impl Default for ScanGroups {
    fn default() -> Self {
        Self::new(0)
    }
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
    #[cfg(test)]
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

    /// Reuse existing capacities as an empty sparse container for ordinals `0..width`.
    fn reset_sparse(&mut self, width: usize) {
        self.rt.clear();
        self.val.clear();
        self.bits.clear();
        self.width = width;
        self.words = width.div_ceil(64);
    }

    /// Reuse existing capacities as one empty group per RT of `rts`.
    fn reset_empty_on(&mut self, rts: &[f64], width: usize) {
        let words = width.div_ceil(64);
        let n = rts.len();
        self.rt.clear();
        self.rt.extend_from_slice(rts);
        self.width = width;
        self.words = words;
        self.val.clear();
        self.val.resize(n * width, 0.0);
        self.bits.clear();
        self.bits.resize(n * words, 0);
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
        if f >= self.width {
            return false;
        }
        if self.words == 1 {
            (self.bits[i] >> f) & 1 == 1
        } else {
            (self.bits[i * self.words + f / 64] >> (f % 64)) & 1 == 1
        }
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
    #[inline]
    fn count(&self, i: usize) -> usize {
        if self.words == 1 {
            self.bits[i].count_ones() as usize
        } else {
            self.bits[i * self.words..(i + 1) * self.words]
                .iter()
                .map(|w| w.count_ones() as usize)
                .sum()
        }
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
    #[inline]
    fn sum(&self, i: usize) -> f32 {
        let base = i * self.width;
        if self.words == 1 {
            let mut word = self.bits[i];
            let mut acc = -0.0f32;
            while word != 0 {
                let b = word.trailing_zeros() as usize;
                word &= word - 1;
                acc += self.val[base + b];
            }
            acc
        } else {
            self.frags(i)
                .map(|f| self.val[base + f as usize])
                .sum::<f32>()
        }
    }

    /// The first hit of a new group: the tree's `insert(frag, inten)`.
    #[inline]
    fn insert(&mut self, i: usize, f: u16, v: f32) {
        let f = f as usize;
        if self.words == 1 {
            self.bits[i] |= 1u64 << f;
        } else {
            self.bits[i * self.words + f / 64] |= 1u64 << (f % 64);
        }
        self.val[i * self.width + f] = v;
    }

    /// A later hit of the same group: the tree's `entry(frag).or_insert(0.0)` followed by
    /// `if v > *e { *e = v }`. A fragment first seen here therefore starts from 0.0, not
    /// from `v`, exactly as the tree did.
    #[inline]
    fn merge_max(&mut self, i: usize, f: u16, v: f32) {
        let fu = f as usize;
        let (bit_idx, mask) = if self.words == 1 {
            (i, 1u64 << fu)
        } else {
            (i * self.words + fu / 64, 1u64 << (fu % 64))
        };
        let val_idx = i * self.width + fu;
        if self.bits[bit_idx] & mask == 0 {
            self.bits[bit_idx] |= mask;
            self.val[val_idx] = 0.0;
        }
        let e = &mut self.val[val_idx];
        if v > *e {
            *e = v;
        }
    }

    /// Replace group `j` with group `i` of `src` (same width).
    #[cfg(test)]
    fn copy_group(&mut self, j: usize, src: &ScanGroups, i: usize) {
        debug_assert_eq!(self.width, src.width);
        let (w, k) = (self.width, self.words);
        self.val[j * w..(j + 1) * w].copy_from_slice(&src.val[i * w..(i + 1) * w]);
        self.bits[j * k..(j + 1) * k].copy_from_slice(&src.bits[i * k..(i + 1) * k]);
    }

    /// Distinct fragments observed anywhere in groups `lo..=hi`.
    fn count_union(&self, lo: usize, hi: usize) -> usize {
        if self.words == 1 {
            let mut u = 0u64;
            for i in lo..=hi {
                u |= self.bits[i];
            }
            u.count_ones() as usize
        } else {
            (0..self.words)
                .map(|w| {
                    (lo..=hi)
                        .map(|i| self.bits[i * self.words + w])
                        .fold(0u64, |a, b| a | b)
                        .count_ones() as usize
                })
                .sum()
        }
    }

    /// Single-read trimmed trace for fragment `frag`: returns `(lo, hi, values)` matching
    /// `chromatograms::stored_run` over the dense `+0.0`-filled trace, or `(0, 0, vec![])`
    /// when every point is absent or `+0.0`.
    fn trimmed_trace(&self, frag: u16) -> (usize, usize, Vec<f32>) {
        let fu = frag as usize;
        let n = self.rt.len();
        if n == 0 || fu >= self.width {
            return (0, 0, Vec::new());
        }
        let width = self.width;
        let (lo, hi) = if self.words == 1 {
            let mask = 1u64 << fu;
            let mut lo = None;
            for gi in 0..n {
                if (self.bits[gi] & mask) != 0 && self.val[gi * width + fu].to_bits() != 0 {
                    lo = Some(gi);
                    break;
                }
            }
            let Some(lo) = lo else {
                return (0, 0, Vec::new());
            };
            let mut hi = lo + 1;
            for gi in (lo + 1..n).rev() {
                if (self.bits[gi] & mask) != 0 && self.val[gi * width + fu].to_bits() != 0 {
                    hi = gi + 1;
                    break;
                }
            }
            (lo, hi)
        } else {
            let words = self.words;
            let word_off = fu / 64;
            let mask = 1u64 << (fu % 64);
            let mut lo = None;
            for gi in 0..n {
                if (self.bits[gi * words + word_off] & mask) != 0
                    && self.val[gi * width + fu].to_bits() != 0
                {
                    lo = Some(gi);
                    break;
                }
            }
            let Some(lo) = lo else {
                return (0, 0, Vec::new());
            };
            let mut hi = lo + 1;
            for gi in (lo + 1..n).rev() {
                if (self.bits[gi * words + word_off] & mask) != 0
                    && self.val[gi * width + fu].to_bits() != 0
                {
                    hi = gi + 1;
                    break;
                }
            }
            (lo, hi)
        };
        let mut ints = Vec::with_capacity(hi - lo);
        for gi in lo..hi {
            ints.push(if self.present(gi, fu) {
                self.val[gi * width + fu]
            } else {
                0.0
            });
        }
        (lo, hi, ints)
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
    /// The cycle of each group (the traces need only the retention times).
    #[cfg(test)]
    cycle: Vec<u32>,
}

/// `groups` (ascending in retention time, each a scan of the candidate's grid) collapsed to
/// one group per Q1 cycle ([`q1trace`]): a fragment's value in a cycle is the least-squares
/// amplitude of its values in the cycle's groups (0 where it is absent) under its expected Q1
/// profile at each group's step target and the expected centre (`cand`, `model`), and it is
/// present when it is present in any of them. The cycle's group sits at the retention time of
/// its step nearest the expected centre. `None` when a group is not a scan of the sweep.
fn cycle_groups<'a>(
    groups: &ScanGroups,
    scans: impl Into<Ms2View<'a>>,
    grid: &q1frag::Q1Grid,
    pm: f64,
    cand: &q1frag::CandQ1,
    model: &mumdia_core::config::Q1FragModel,
) -> Option<CycleGroups> {
    let scans = scans.into();
    let mut place: Vec<(u32, f64)> = Vec::with_capacity(groups.len());
    for i in 0..groups.len() {
        let si = scans.scan_at_rt(groups.rt(i), pm)?;
        let c = *grid.scan_cycle.get(si)?;
        place.push((c, scans.window(si).target_mz));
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
    let mut out = ScanGroups::default();
    out.reset_empty_on(&rt, width);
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
    Some(CycleGroups {
        groups: out,
        rt,
        #[cfg(test)]
        cycle: spans.spans.iter().map(|&(a, _)| place[a].0).collect(),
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
fn claim_cue_multiplier<M: Ms1View + ?Sized>(
    cfg: &ExtractConfig,
    lib: &Library,
    cid: u32,
    frag: u16,
    obs_mz: f64,
    rt: f64,
    rt_cal: &[f64],
    ms1_scans: &M,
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
        let cand = lib.ion(cid);
        let j = nearest_index(ms1_rts, rt);
        let z = (cand.charge.max(1)) as f64;
        let sp = ISOTOPE_SPACING / z;
        let tol = prec_tol(cfg);
        let mono = sum_near(
            ms1_scans.mz(j),
            ms1_scans.intensity(j),
            cand.precursor_mz,
            tol,
        );
        if mono <= 0.0 {
            w *= 0.5;
        } else {
            let i1 = sum_near(
                ms1_scans.mz(j),
                ms1_scans.intensity(j),
                cand.precursor_mz + sp,
                tol,
            );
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
    col_of: FastMap<u32, usize>,
    /// Observed intensity per row.
    y: Vec<f64>,
    #[allow(dead_code)]
    m: usize,
    n: usize,
    /// CSR sparse representation (strictly ascending col per row, entries > 0).
    row_offs: Vec<usize>,
    row_cols: Vec<u32>,
    row_vals: Vec<f64>,
    /// CSC sparse representation (strictly ascending row per col, entries > 0).
    col_offs: Vec<usize>,
    col_rows: Vec<u32>,
    col_vals: Vec<f64>,
    /// Precomputed L2 norm of each column (`sqrt(sum v*v)` in ascending row order).
    col_norm: Vec<f64>,
    /// NNLS solution, one coefficient per column.
    beta: Vec<f64>,
    sum_beta: f64,
    /// Joint residual-explained fraction `1 - ||y - A beta||^2 / ||y||^2`.
    explained: f64,
    /// Per-column abundance seeded from the channels that column claims ALONE (its unique
    /// ions), NaN where it has none. Feeds the D1 shadow subtraction.
    a_p: Vec<f64>,
}

impl DemixScan {
    #[inline]
    fn row_range(&self, r: usize) -> std::ops::Range<usize> {
        self.row_offs[r]..self.row_offs[r + 1]
    }

    #[inline]
    fn col_range(&self, c: usize) -> std::ops::Range<usize> {
        self.col_offs[c]..self.col_offs[c + 1]
    }
}

#[derive(Default)]
struct DemixScratch {
    nnls: crate::solve::NnlsScratch,
    nw_cache: Option<(u32, u32, WindowNarrow)>,
    a: Vec<f64>,
    y: Vec<f64>,
    col_set: FastSet<u32>,
    cols: Vec<u32>,
    claimants: Vec<(u32, u16, f32)>,
    row_meta: Vec<(f64, usize, usize)>,
    row_ents: Vec<(u32, f32)>,
    ratios: Vec<Vec<f64>>,
    dot_acc: Vec<f64>,
    touched: Vec<usize>,
}

/// Zero-alloc index mapping scan RT bit-patterns to acquisition scan indices (`EI-15`).
enum RtScanIndex<'a> {
    Empty,
    /// Non-decreasing under `f64::total_cmp`; equal-bit RTs are contiguous.
    Sorted(Cow<'a, [f64]>),
    /// Fallback for unsorted `SharedScans`: `(rt_bits, si)` sorted stably by `rt_bits`
    /// (ascending `si` on ties), single flat Vec (zero inner Vecs).
    Unsorted(Vec<(u64, u32)>),
}

impl<'a> RtScanIndex<'a> {
    fn from_rts(rts: Cow<'a, [f64]>) -> Self {
        if rts.is_empty() {
            return Self::Empty;
        }
        if rts.windows(2).all(|w| w[0].total_cmp(&w[1]).is_le()) {
            Self::Sorted(rts)
        } else {
            let mut pairs: Vec<(u64, u32)> = rts
                .iter()
                .enumerate()
                .map(|(si, &rt)| (rt.to_bits(), si as u32))
                .collect();
            pairs.sort_by_key(|&(b, _)| b);
            Self::Unsorted(pairs)
        }
    }

    fn from_ms2_view(v: Ms2View<'a>) -> Self {
        match v {
            Ms2View::Run(r) => Self::from_rts(Cow::Borrowed(r.rt_seconds())),
            Ms2View::Scans(s) => {
                if s.is_empty() {
                    return Self::Empty;
                }
                if s.windows(2)
                    .all(|w| w[0].rt_seconds.total_cmp(&w[1].rt_seconds).is_le())
                {
                    Self::Sorted(Cow::Owned(s.iter().map(|x| x.rt_seconds).collect()))
                } else {
                    let mut pairs: Vec<(u64, u32)> = s
                        .iter()
                        .enumerate()
                        .map(|(si, x)| (x.rt_seconds.to_bits(), si as u32))
                        .collect();
                    pairs.sort_by_key(|&(b, _)| b);
                    Self::Unsorted(pairs)
                }
            }
        }
    }
}

/// The acquisition scan at `apex_rt` whose isolation window covers `prec_mz`, if any.
/// Two candidates sharing an apex RT but sitting in different windows resolve to
/// different scans, so this index -- not the RT -- is what a solved problem is keyed by.
fn demix_apex_scan<S: Ms2Source + ?Sized>(
    scans: &S,
    rt_scan: &RtScanIndex<'_>,
    apex_rt: f64,
    prec_mz: f64,
) -> Option<usize> {
    let target_bits = apex_rt.to_bits();
    match rt_scan {
        RtScanIndex::Empty => None,
        RtScanIndex::Sorted(rts) => {
            let mut i = rts.partition_point(|r| r.total_cmp(&apex_rt).is_lt());
            while i < rts.len() && rts[i].to_bits() == target_bits {
                let w = scans.window(i);
                if w.lower_mz <= prec_mz && prec_mz <= w.upper_mz {
                    return Some(i);
                }
                i += 1;
            }
            None
        }
        RtScanIndex::Unsorted(pairs) => {
            let mut i = pairs.partition_point(|&(b, _)| b < target_bits);
            while i < pairs.len() && pairs[i].0 == target_bits {
                let s = pairs[i].1 as usize;
                let w = scans.window(s);
                if w.lower_mz <= prec_mz && prec_mz <= w.upper_mz {
                    return Some(s);
                }
                i += 1;
            }
            None
        }
    }
}

/// Assemble and solve the demix problem for one apex scan using reusable per-worker
/// [`DemixScratch`] buffers (`EI-25`). `None` when the scan yields no usable channels or columns.
#[allow(clippy::too_many_arguments)]
fn demix_solve_scan_with<S: Ms2Source + ?Sized>(
    idx: Option<&FragIndex>,
    lib: &Library,
    scans: &S,
    si: usize,
    mass_off: &MassOffset,
    frag_tol: f64,
    apex_rt: f64,
    guard: Guard<'_>,
    cfg: &ExtractConfig,
    scratch: &mut DemixScratch,
) -> Option<DemixScan> {
    let pr = Prober {
        fidx: idx,
        lib,
        frag_tol,
    };
    let w = scans.window(si);
    let (lo, hi) = lib.candidate_range(w.lower_mz, w.upper_mz);
    let mut nw: Option<&mut WindowNarrow> = match idx {
        Some(fidx) => {
            let needs_rebuild = match scratch.nw_cache.as_ref() {
                Some((clo, chi, _)) => *clo != lo || *chi != hi,
                None => true,
            };
            if needs_rebuild {
                scratch.nw_cache = Some((lo, hi, fidx.window_narrow(lo, hi)));
            }
            scratch.nw_cache.as_mut().map(|(_, _, n)| n)
        }
        None => None,
    };
    scratch.col_set.clear();
    scratch.row_meta.clear();
    scratch.row_ents.clear();
    let gim = guard.scan_im(scans.im(si));
    let peaks = scans.peaks(si);
    let use_grid = mass_off.grid_mz.len() >= 2;
    let scalar_factor = 1.0 + mass_off.scalar_ppm * 1e-6;
    let mut g_idx = 0usize;
    for j in 0..peaks.len() {
        let pim = gim.map(|v| v.get(j));
        // Peaks are stored at the artifact's f32 width; widen once per peak. Exact, so
        // `mz` is the value the peak used to carry in an f64 field.
        let mz = peaks.mz(j) as f64;
        let factor = if use_grid {
            factor_at_cursor(mass_off, mz, &mut g_idx)
        } else {
            scalar_factor
        };
        let q_mz = mz / factor;
        scratch.claimants.clear();
        {
            let claimants = &mut scratch.claimants;
            let mut push = |c: u32, frag: u16, pi: f32| {
                let cc = c as usize;
                if !guard.admits(cc, apex_rt, pim) {
                    return;
                }
                claimants.push((c, frag, pi));
            };
            pr.probe(nw.as_deref_mut(), q_mz, lo, hi, &mut push);
        }
        if scratch.claimants.is_empty() {
            continue;
        }
        let start = scratch.row_ents.len();
        for &(c, _f, pi) in &scratch.claimants {
            if scratch.col_set.len() < cfg.demix_max_candidates || scratch.col_set.contains(&c) {
                scratch.col_set.insert(c);
                scratch.row_ents.push((c, pi));
            }
        }
        let end = scratch.row_ents.len();
        if end > start {
            scratch
                .row_meta
                .push((peaks.intensity(j) as f64, start, end));
        }
    }
    let n = scratch.col_set.len();
    let m = scratch.row_meta.len();
    if n == 0 || m == 0 {
        return None;
    }
    scratch.cols.clear();
    scratch.cols.extend(scratch.col_set.iter().copied());
    scratch.cols.sort_unstable();
    let mut col_of: FastMap<u32, usize> = FastMap::with_capacity_and_hasher(n, Default::default());
    for (k, &c) in scratch.cols.iter().enumerate() {
        col_of.insert(c, k);
    }
    scratch.a.clear();
    scratch.a.resize(m * n, 0.0);
    scratch.y.clear();
    scratch.y.resize(m, 0.0);
    for (r, &(obs, start, end)) in scratch.row_meta.iter().enumerate() {
        scratch.y[r] = obs;
        let row_base = r * n;
        for &(c, pi) in &scratch.row_ents[start..end] {
            if let Some(&col) = col_of.get(&c) {
                // A candidate matching a peak via >1 fragment keeps its largest predicted
                // intensity for that channel (deterministic, order-independent).
                let cell = &mut scratch.a[row_base + col];
                if (pi as f64) > *cell {
                    *cell = pi as f64;
                }
            }
        }
    }
    let lambda = cfg.demix_lambda.max(1e-9);
    let beta = crate::solve::nnls_with(
        &mut scratch.nnls,
        &scratch.a,
        m,
        n,
        &scratch.y,
        lambda,
        200 * n.max(1),
    );
    let sum_beta: f64 = beta.iter().sum();
    // Build CSR (strictly ascending col per row, entries > 0).
    let mut row_offs = Vec::with_capacity(m + 1);
    row_offs.push(0);
    let mut row_cols: Vec<u32> = Vec::new();
    let mut row_vals: Vec<f64> = Vec::new();
    for r in 0..m {
        let row_base = r * n;
        for col in 0..n {
            let v = scratch.a[row_base + col];
            if v > 0.0 {
                row_cols.push(col as u32);
                row_vals.push(v);
            }
        }
        row_offs.push(row_vals.len());
    }
    // Build CSC (strictly ascending row per col, entries > 0) and column norms.
    let mut col_counts = vec![0usize; n];
    for &col in &row_cols {
        col_counts[col as usize] += 1;
    }
    let mut col_offs = Vec::with_capacity(n + 1);
    col_offs.push(0);
    let mut acc_off = 0usize;
    for &cnt in &col_counts {
        acc_off += cnt;
        col_offs.push(acc_off);
    }
    let nnz = row_vals.len();
    let mut col_rows = vec![0u32; nnz];
    let mut col_vals = vec![0.0f64; nnz];
    let mut cursor = col_offs[..n].to_vec();
    for r in 0..m {
        for k in row_offs[r]..row_offs[r + 1] {
            let col = row_cols[k] as usize;
            let dst = cursor[col];
            col_rows[dst] = r as u32;
            col_vals[dst] = row_vals[k];
            cursor[col] = dst + 1;
        }
    }
    let mut col_norm = vec![0.0f64; n];
    for j in 0..n {
        let mut s = 0.0f64;
        for &v in &col_vals[col_offs[j]..col_offs[j + 1]] {
            s += v * v;
        }
        col_norm[j] = s.sqrt();
    }
    // Explained fraction = 1 - ||y - A beta||^2 / ||y||^2 (from CSR, O(nnz)).
    let y = scratch.y.clone();
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (r, &yr) in y.iter().enumerate() {
        let mut pred = 0.0;
        for k in row_offs[r]..row_offs[r + 1] {
            pred += row_vals[k] * beta[row_cols[k] as usize];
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
    // Per-column abundance from the rows it claims ALONE (from CSR, O(nnz)).
    let mut a_p = vec![f64::NAN; n];
    if scratch.ratios.len() < n {
        scratch.ratios.resize_with(n, Vec::new);
    }
    for rs in &mut scratch.ratios[..n] {
        rs.clear();
    }
    for r in 0..m {
        if row_offs[r + 1] - row_offs[r] == 1 {
            let k = row_offs[r];
            let col = row_cols[k] as usize;
            let v = row_vals[k];
            if v > 0.0 {
                scratch.ratios[col].push(y[r] / v);
            }
        }
    }
    for (j, rs) in scratch.ratios[..n].iter_mut().enumerate() {
        if !rs.is_empty() {
            rs.sort_by(|x, z| x.total_cmp(z));
            a_p[j] = rs[rs.len() / 2];
        }
    }
    Some(DemixScan {
        col_of,
        y,
        m,
        n,
        row_offs,
        row_cols,
        row_vals,
        col_offs,
        col_rows,
        col_vals,
        col_norm,
        beta,
        sum_beta,
        explained,
        a_p,
    })
}

/// `(deconv_explained_frac, deconv_active, deconv_share, deconv_max_collinearity,
/// shadow_kept_frac)` for one candidate.
type DemixFeatures = (f64, f64, f64, f64, f64);

/// Read candidate `cid`'s demix features out of its apex scan's solved sparse problem using
/// reusable `dot_acc`/`touched` scratch buffers (`EI-25`). Bit-identical to the dense O(m*n)
/// reference in `O(nnz_c * avg_row_deg)`.
fn demix_features_for_with(
    d: &DemixScan,
    cid: u32,
    dot_acc: &mut Vec<f64>,
    touched: &mut Vec<usize>,
) -> DemixFeatures {
    let c_col = match d.col_of.get(&cid) {
        Some(&c) => c,
        None => return (0.0, 0.0, 0.0, 0.0, 0.0),
    };
    let coef = d.beta[c_col].max(0.0);
    let share = if d.sum_beta > 0.0 {
        coef / d.sum_beta
    } else {
        0.0
    };
    let active = if coef > 1e-6 { 1.0 } else { 0.0 };
    // D1 shadow-spectrum: iterate ascending rows of c_col and ascending cols of each row.
    let shadow_kept = {
        let (mut kept, mut total) = (0.0f64, 0.0f64);
        for kr in d.col_range(c_col) {
            let r = d.col_rows[kr] as usize;
            total += d.y[r];
            let mut sub = 0.0;
            for kj in d.row_range(r) {
                let j = d.row_cols[kj] as usize;
                if j != c_col && d.a_p[j].is_finite() {
                    sub += d.a_p[j] * d.row_vals[kj];
                }
            }
            kept += (d.y[r] - sub).max(0.0);
        }
        if total > 0.0 {
            (kept / total).clamp(0.0, 1.0)
        } else {
            1.0
        }
    };
    // Identifiability (D3): sparse column dot products in ascending row order.
    let norm_c = d.col_norm[c_col];
    let mut max_collin = 0.0f64;
    if norm_c > 0.0 {
        if dot_acc.len() < d.n {
            dot_acc.resize(d.n, 0.0);
        }
        touched.clear();
        for kr in d.col_range(c_col) {
            let r = d.col_rows[kr] as usize;
            let vc = d.col_vals[kr];
            for kj in d.row_range(r) {
                let j = d.row_cols[kj] as usize;
                if j == c_col {
                    continue;
                }
                if dot_acc[j] == 0.0 {
                    touched.push(j);
                }
                dot_acc[j] += vc * d.row_vals[kj];
            }
        }
        for &j in &*touched {
            let dot = dot_acc[j];
            dot_acc[j] = 0.0;
            let nj = d.col_norm[j];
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

#[cfg(test)]
fn demix_features_for(d: &DemixScan, cid: u32) -> DemixFeatures {
    let mut dot_acc = Vec::new();
    let mut touched = Vec::new();
    demix_features_for_with(d, cid, &mut dot_acc, &mut touched)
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

/// MS1 isotope envelope intensities, optional mono ppm error, and nearest MS1 scan index
/// returned by a single [`ms1_at_for`] lookup (`EI-12`).
#[derive(Clone, Copy, Default)]
struct Ms1Apex {
    m1: Option<f64>,
    mono: Option<f64>,
    i1: Option<f64>,
    i2: Option<f64>,
    mono_ppm: Option<f64>,
    /// Nearest MS1 scan index `j` at the queried RT (reused by `apex_im_stats`).
    scan_idx: Option<usize>,
}

const MS1_DIR_BIN_DA: f64 = 4.0;
const MS1_DIR_INV_BIN: f64 = 0.25; // exact 2^-2
const MS1_DIR_MAX_BINS: usize = 512; // covers 2048 Da -> <= 2052 B/scan
const MS1_RING_CAP: usize = 16; // power of 2; covers half <= 7 (2*7 + 1 = 15 <= 16)

/// Coarse 4-Da per-scan m/z offset directory accelerating MS1 binary searches (`EI-12`).
struct Ms1MzDir {
    base_mz: f64,
    n_bins: usize,
    stride: usize,  // n_bins + 1
    offs: Vec<u32>, // flat n_scans * stride
}

impl Ms1MzDir {
    fn empty() -> Self {
        Self {
            base_mz: 0.0,
            n_bins: 0,
            stride: 0,
            offs: Vec::new(),
        }
    }

    fn build<M: Ms1View + Sync + ?Sized>(scans: &M) -> Self {
        let n_scans = scans.len();
        if n_scans == 0 {
            return Self::empty();
        }
        let mut min_mz = f64::INFINITY;
        let mut max_mz = f64::NEG_INFINITY;
        let mut max_len = 0usize;
        for si in 0..n_scans {
            let mz = scans.mz(si);
            max_len = max_len.max(mz.len());
            if let Some(&f) = mz.first() {
                let f = f as f64;
                if f.is_finite() {
                    min_mz = min_mz.min(f);
                }
            }
            if let Some(&l) = mz.last() {
                let l = l as f64;
                if l.is_finite() {
                    max_mz = max_mz.max(l);
                }
            }
        }
        if min_mz > max_mz || max_len > u32::MAX as usize {
            return Self::empty();
        }
        let base_mz = (min_mz * MS1_DIR_INV_BIN).floor() * MS1_DIR_BIN_DA;
        let n_bins =
            (((max_mz - base_mz) * MS1_DIR_INV_BIN).ceil() as usize).clamp(1, MS1_DIR_MAX_BINS);
        let stride = n_bins + 1;
        let Some(total) = n_scans.checked_mul(stride) else {
            return Self::empty();
        };
        let mut offs = vec![0u32; total];
        offs.par_chunks_mut(stride)
            .enumerate()
            .for_each(|(si, row)| {
                let mz = scans.mz(si);
                let mut i = 0usize;
                if mz.len() <= 2048 {
                    for (b, slot) in row.iter_mut().enumerate() {
                        let edge = base_mz + (b as f64) * MS1_DIR_BIN_DA;
                        while i < mz.len() && (mz[i] as f64) < edge {
                            i += 1;
                        }
                        *slot = i as u32;
                    }
                } else {
                    for (b, slot) in row.iter_mut().enumerate() {
                        let edge = base_mz + (b as f64) * MS1_DIR_BIN_DA;
                        i += mz[i..].partition_point(|&m| (m as f64) < edge);
                        *slot = i as u32;
                    }
                }
            });
        Self {
            base_mz,
            n_bins,
            stride,
            offs,
        }
    }

    /// Exact `mz.partition_point(|&m| (m as f64) < lo)`, narrowed via the 4-Da directory.
    #[inline]
    fn lower_bound(&self, si: usize, mz: &[f32], lo: f64) -> usize {
        if self.n_bins == 0 || !lo.is_finite() {
            return mz.partition_point(|&m| (m as f64) < lo);
        }
        let row = &self.offs[si * self.stride..(si + 1) * self.stride];
        let top_edge = self.base_mz + (self.n_bins as f64) * MS1_DIR_BIN_DA;
        let (a, z) = if lo < self.base_mz {
            (0, row[0] as usize)
        } else if lo >= top_edge {
            (row[self.n_bins] as usize, mz.len())
        } else {
            let b = (((lo - self.base_mz) * MS1_DIR_INV_BIN) as usize).min(self.n_bins - 1);
            let a = if lo >= self.base_mz + (b as f64) * MS1_DIR_BIN_DA {
                row[b] as usize
            } else {
                0
            };
            let z = if lo <= self.base_mz + ((b + 1) as f64) * MS1_DIR_BIN_DA {
                row[b + 1] as usize
            } else {
                mz.len()
            };
            (a, z)
        };
        a + mz[a..z].partition_point(|&m| (m as f64) < lo)
    }

    /// O(1) upper bound guaranteed `>= mz.partition_point(|&m| (m as f64) <= hi)`.
    #[inline]
    fn upper_cap(&self, si: usize, mz_len: usize, hi: f64) -> usize {
        if self.n_bins == 0 || !hi.is_finite() {
            return mz_len;
        }
        let row = &self.offs[si * self.stride..(si + 1) * self.stride];
        if hi < self.base_mz {
            return row[0] as usize;
        }
        let top_edge = self.base_mz + (self.n_bins as f64) * MS1_DIR_BIN_DA;
        if hi >= top_edge {
            return mz_len;
        }
        let b = (((hi - self.base_mz) * MS1_DIR_INV_BIN) as usize).saturating_add(1);
        if b <= self.n_bins && hi < self.base_mz + (b as f64) * MS1_DIR_BIN_DA {
            row[b] as usize
        } else if b < self.n_bins && hi < self.base_mz + ((b + 1) as f64) * MS1_DIR_BIN_DA {
            row[b + 1] as usize
        } else {
            mz_len
        }
    }
}

/// [`sum_near`] in the MS1 scan nearest `j` and its `half` neighbours either side: the
/// maximum over those scans (`extract.ms1_scan_halfwidth`; 0 reads scan `j` only).
#[cfg(test)]
fn ms1_near_view<M: Ms1View + ?Sized>(
    scans: &M,
    j: usize,
    half: usize,
    target: f64,
    tol_ppm: f64,
) -> f32 {
    ms1_neighbours(j, half, scans.len())
        .map(|k| sum_near(scans.mz(k), scans.intensity(k), target, tol_ppm))
        .fold(0.0f32, f32::max)
}

#[cfg(test)]
fn ms1_near(scans: &[Ms1Scan], j: usize, half: usize, target: f64, tol_ppm: f64) -> f32 {
    ms1_near_view(scans, j, half, target, tol_ppm)
}

/// [`ms1_near_view`] of one target at each MS1 scan of `js` (the scan nearest each point of a
/// trace): the same values, with every scan summed once. Neighbouring points read
/// overlapping scans (`2 * half + 1` each), which `ms1_near_view` per point summed again.
#[cfg(test)]
fn ms1_xic<M: Ms1View + ?Sized>(
    scans: &M,
    js: &[usize],
    half: usize,
    target: f64,
    tol_ppm: f64,
) -> Vec<f32> {
    if js.is_empty() {
        return Vec::new();
    }
    if scans.is_empty() {
        return vec![0.0; js.len()];
    }
    let mut out = Vec::with_capacity(js.len());
    let mut prev_j = usize::MAX;
    let mut prev_val = 0.0f32;
    if half <= (MS1_RING_CAP - 1) / 2 {
        let mut ring: [(usize, f32); MS1_RING_CAP] = [(usize::MAX, 0.0); MS1_RING_CAP];
        for &j in js {
            if j == prev_j {
                out.push(prev_val);
                continue;
            }
            let mut best = 0.0f32;
            for k in ms1_neighbours(j, half, scans.len()) {
                let slot = &mut ring[k & (MS1_RING_CAP - 1)];
                if slot.0 != k {
                    *slot = (
                        k,
                        sum_near(scans.mz(k), scans.intensity(k), target, tol_ppm),
                    );
                }
                best = best.max(slot.1);
            }
            prev_j = j;
            prev_val = best;
            out.push(best);
        }
    } else {
        let (Some(&j_min), Some(&j_max)) = (js.iter().min(), js.iter().max()) else {
            return Vec::new();
        };
        let base = *ms1_neighbours(j_min, half, scans.len()).start();
        let top = *ms1_neighbours(j_max, half, scans.len()).end();
        let mut memo: Vec<Option<f32>> = vec![None; (top + 1).saturating_sub(base)];
        for &j in js {
            if j == prev_j {
                out.push(prev_val);
                continue;
            }
            let mut best = 0.0f32;
            for k in ms1_neighbours(j, half, scans.len()) {
                let v = *memo[k - base].get_or_insert_with(|| {
                    sum_near(scans.mz(k), scans.intensity(k), target, tol_ppm)
                });
                best = best.max(v);
            }
            prev_j = j;
            prev_val = best;
            out.push(best);
        }
    }
    out
}

/// Monotonic cursor version of mapping `rts` to nearest indices in ascending `ms1_rts`.
fn nearest_indices_monotonic(ms1_rts: &[f64], rts: &[f64], out: &mut Vec<usize>) {
    out.clear();
    if ms1_rts.is_empty() || rts.is_empty() {
        return;
    }
    out.reserve(rts.len());
    let n = ms1_rts.len();
    let mut p = ms1_rts.partition_point(|&m| m < rts[0]);
    let mut prev_r = rts[0];
    for &r in rts {
        if r < prev_r || r.is_nan() || prev_r.is_nan() {
            p = ms1_rts.partition_point(|&m| m < r);
        } else {
            while p < n && ms1_rts[p] < r {
                p += 1;
            }
        }
        prev_r = r;
        let idx = if p == 0 {
            0
        } else if p >= n {
            n - 1
        } else if (r - ms1_rts[p - 1]).abs() <= (ms1_rts[p] - r).abs() {
            p - 1
        } else {
            p
        };
        out.push(idx);
    }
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

/// Sum intensities of peaks within `tol_ppm` of `target` (m/z-sorted arrays), pure `f32`.
#[inline]
fn sum_near(mz: &[f32], inten: &[f32], target: f64, tol_ppm: f64) -> f32 {
    if mz.is_empty() || !(target.is_finite() && target > 0.0) {
        return 0.0;
    }
    let (lo, hi) = ppm_bounds(target, tol_ppm);
    // MS1 m/z is stored as f32 (the artifact's precision); widening at the comparison
    // yields exactly the values the previous `Vec<f64>` copy held.
    let mut i = mz.partition_point(|&m| (m as f64) < lo);
    let mut acc = 0.0f32;
    while i < mz.len() && (mz[i] as f64) <= hi {
        acc += inten[i];
        i += 1;
    }
    acc
}

/// Directory-narrowed pure-`f32` [`sum_near`].
#[inline]
fn sum_near_dir(
    dir: &Ms1MzDir,
    si: usize,
    mz: &[f32],
    inten: &[f32],
    target: f64,
    tol_ppm: f64,
) -> f32 {
    if mz.is_empty() || !(target.is_finite() && target > 0.0) {
        return 0.0;
    }
    let (lo, hi) = ppm_bounds(target, tol_ppm);
    let mut i = dir.lower_bound(si, mz, lo);
    let mut acc = 0.0f32;
    while i < mz.len() && (mz[i] as f64) <= hi {
        acc += inten[i];
        i += 1;
    }
    acc
}

/// Hybrid linear+binary cursor advance inside `mz[cur..hi_cap]` to first peak `>= lo`.
#[inline]
fn advance_to_lo(mz: &[f32], mut cur: usize, hi_cap: usize, lo: f64) -> usize {
    for _ in 0..8 {
        if cur >= hi_cap || (mz[cur] as f64) >= lo {
            return cur;
        }
        cur += 1;
    }
    cur + mz[cur..hi_cap].partition_point(|&m| (m as f64) < lo)
}

/// [`sum_near`] plus the intensity-weighted signed ppm error `(obs_mz - target) / target * 1e6`
/// over matched peaks when the summed intensity is positive.
#[cfg(test)]
fn sum_near_with_ppm(mz: &[f32], inten: &[f32], target: f64, tol_ppm: f64) -> (f32, Option<f64>) {
    if mz.is_empty() || !(target.is_finite() && target > 0.0) {
        return (0.0, None);
    }
    let (lo, hi) = ppm_bounds(target, tol_ppm);
    // MS1 m/z is stored as f32 (the artifact's precision); widening at the comparison
    // yields exactly the values the previous `Vec<f64>` copy held.
    let s = mz.partition_point(|&m| (m as f64) < lo);
    let mut acc = 0.0f32;
    let mut wsum = 0.0f64;
    let mut wzsum = 0.0f64;
    let mut i = s;
    while i < mz.len() && (mz[i] as f64) <= hi {
        let inten_f32 = inten[i];
        let inten_f64 = inten_f32 as f64;
        acc += inten_f32;
        if inten_f64 > 0.0 {
            wsum += inten_f64;
            wzsum += (mz[i] as f64) * inten_f64;
        }
        i += 1;
    }
    let ppm = (wsum > 0.0).then(|| (wzsum / wsum - target) / target * 1e6);
    (acc, ppm)
}

/// Directory-narrowed [`sum_near_with_ppm`].
#[inline]
fn sum_near_with_ppm_dir(
    dir: &Ms1MzDir,
    si: usize,
    mz: &[f32],
    inten: &[f32],
    target: f64,
    tol_ppm: f64,
) -> (f32, Option<f64>) {
    if mz.is_empty() || !(target.is_finite() && target > 0.0) {
        return (0.0, None);
    }
    let (lo, hi) = ppm_bounds(target, tol_ppm);
    let mut i = dir.lower_bound(si, mz, lo);
    let mut acc = 0.0f32;
    let mut wsum = 0.0f64;
    let mut wzsum = 0.0f64;
    while i < mz.len() && (mz[i] as f64) <= hi {
        let inten_f32 = inten[i];
        let inten_f64 = inten_f32 as f64;
        acc += inten_f32;
        if inten_f64 > 0.0 {
            wsum += inten_f64;
            wzsum += (mz[i] as f64) * inten_f64;
        }
        i += 1;
    }
    let ppm = (wsum > 0.0).then(|| (wzsum / wsum - target) / target * 1e6);
    (acc, ppm)
}

/// Joint 4-isotope MS1 lookup (`-1, mono, +1, +2`) with optional `mono_ppm` on isotope 1.
#[allow(clippy::too_many_arguments)]
fn sum_near_4_dir(
    dir: &Ms1MzDir,
    si: usize,
    mz: &[f32],
    inten: &[f32],
    targets: [f64; 4],
    tol_ppm: f64,
    emit_ppm: bool,
) -> ([f32; 4], Option<f64>) {
    if mz.is_empty() {
        return ([0.0; 4], None);
    }
    let bounds = [
        ppm_bounds(targets[0], tol_ppm),
        ppm_bounds(targets[1], tol_ppm),
        ppm_bounds(targets[2], tol_ppm),
        ppm_bounds(targets[3], tol_ppm),
    ];
    let fast = tol_ppm.is_finite()
        && tol_ppm >= 0.0
        && targets.iter().all(|&t| t.is_finite() && t > 0.0)
        && bounds.iter().all(|&(l, h)| l.is_finite() && h.is_finite())
        && bounds[0].0 <= bounds[1].0
        && bounds[1].0 <= bounds[2].0
        && bounds[2].0 <= bounds[3].0;
    if !fast {
        let s0 = sum_near_dir(dir, si, mz, inten, targets[0], tol_ppm);
        let (s1, ppm1) = if emit_ppm {
            sum_near_with_ppm_dir(dir, si, mz, inten, targets[1], tol_ppm)
        } else {
            (sum_near_dir(dir, si, mz, inten, targets[1], tol_ppm), None)
        };
        let s2 = sum_near_dir(dir, si, mz, inten, targets[2], tol_ppm);
        let s3 = sum_near_dir(dir, si, mz, inten, targets[3], tol_ppm);
        return ([s0, s1, s2, s3], ppm1);
    }
    let hi_cap = dir.upper_cap(si, mz.len(), bounds[3].1);
    let mut out = [0.0f32; 4];
    let mut ppm1 = None;
    let s0 = dir.lower_bound(si, mz, bounds[0].0);
    let mut i0 = s0;
    let mut acc0 = 0.0f32;
    while i0 < mz.len() && (mz[i0] as f64) <= bounds[0].1 {
        acc0 += inten[i0];
        i0 += 1;
    }
    out[0] = acc0;
    let mut prev_s = s0;
    let mut prev_end = i0;
    for m in 1..4 {
        let (lo, hi) = bounds[m];
        let start = if lo > bounds[m - 1].1 {
            prev_end
        } else {
            prev_s
        };
        let sm = advance_to_lo(mz, start, hi_cap, lo);
        let mut acc = 0.0f32;
        let mut i = sm;
        if m == 1 && emit_ppm {
            let mut wsum = 0.0f64;
            let mut wzsum = 0.0f64;
            while i < mz.len() && (mz[i] as f64) <= hi {
                let inten_f32 = inten[i];
                let inten_f64 = inten_f32 as f64;
                acc += inten_f32;
                if inten_f64 > 0.0 {
                    wsum += inten_f64;
                    wzsum += (mz[i] as f64) * inten_f64;
                }
                i += 1;
            }
            ppm1 = (wsum > 0.0).then(|| (wzsum / wsum - targets[1]) / targets[1] * 1e6);
        } else {
            while i < mz.len() && (mz[i] as f64) <= hi {
                acc += inten[i];
                i += 1;
            }
        }
        out[m] = acc;
        prev_s = sm;
        prev_end = i;
    }
    (out, ppm1)
}

/// Joint 3-isotope MS1 lookup (`mono, +1, +2`) honoring `active_mask` bits `0..3`.
#[allow(clippy::too_many_arguments)]
fn sum_near_3_dir(
    dir: &Ms1MzDir,
    si: usize,
    mz: &[f32],
    inten: &[f32],
    targets: [f64; 3],
    tol_ppm: f64,
    active_mask: u8,
) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    if mz.is_empty() || active_mask == 0 {
        return out;
    }
    let bounds = [
        ppm_bounds(targets[0], tol_ppm),
        ppm_bounds(targets[1], tol_ppm),
        ppm_bounds(targets[2], tol_ppm),
    ];
    let fast = tol_ppm.is_finite()
        && tol_ppm >= 0.0
        && targets.iter().all(|&t| t.is_finite() && t > 0.0)
        && bounds.iter().all(|&(l, h)| l.is_finite() && h.is_finite())
        && bounds[0].0 <= bounds[1].0
        && bounds[1].0 <= bounds[2].0;
    if !fast {
        for m in 0..3 {
            if (active_mask & (1 << m)) != 0 {
                out[m] = sum_near_dir(dir, si, mz, inten, targets[m], tol_ppm);
            }
        }
        return out;
    }
    let hi_cap = dir.upper_cap(si, mz.len(), bounds[2].1);
    let mut prev: Option<(usize, usize, f64)> = None;
    for m in 0..3 {
        if (active_mask & (1 << m)) == 0 {
            continue;
        }
        let (lo, hi) = bounds[m];
        let sm = match prev {
            None => dir.lower_bound(si, mz, lo),
            Some((prev_s, prev_end, prev_hi)) => {
                let start = if lo > prev_hi { prev_end } else { prev_s };
                advance_to_lo(mz, start, hi_cap, lo)
            }
        };
        let mut acc = 0.0f32;
        let mut i = sm;
        while i < mz.len() && (mz[i] as f64) <= hi {
            acc += inten[i];
            i += 1;
        }
        out[m] = acc;
        prev = Some((sm, i, hi));
    }
    out
}

/// Joint 3-isotope MS1 XICs written into reusable `out` buffers with stack ring memoization
/// and repeat-`j` short-circuiting (`EI-12`).
#[allow(clippy::too_many_arguments)]
fn ms1_xic_3_into<M: Ms1View + ?Sized>(
    scans: &M,
    dir: &Ms1MzDir,
    js: &[usize],
    half: usize,
    targets: [f64; 3],
    tol_ppm: f64,
    active_mask: u8,
    memo: &mut Vec<Option<[f32; 3]>>,
    out: &mut [Vec<f32>; 3],
) {
    for buf in out.iter_mut() {
        buf.clear();
    }
    if active_mask == 0 || js.is_empty() {
        return;
    }
    for (m, buf) in out.iter_mut().enumerate() {
        if (active_mask & (1 << m)) != 0 {
            buf.reserve(js.len());
        }
    }
    if scans.is_empty() {
        for (m, buf) in out.iter_mut().enumerate() {
            if (active_mask & (1 << m)) != 0 {
                buf.resize(js.len(), 0.0);
            }
        }
        return;
    }
    let mut prev_j = usize::MAX;
    let mut prev_vals = [0.0f32; 3];
    if half <= (MS1_RING_CAP - 1) / 2 {
        let mut ring: [(usize, [f32; 3]); MS1_RING_CAP] = [(usize::MAX, [0.0; 3]); MS1_RING_CAP];
        for &j in js {
            let vals = if j == prev_j {
                prev_vals
            } else {
                let mut best = [0.0f32; 3];
                for k in ms1_neighbours(j, half, scans.len()) {
                    let slot = &mut ring[k & (MS1_RING_CAP - 1)];
                    if slot.0 != k {
                        *slot = (
                            k,
                            sum_near_3_dir(
                                dir,
                                k,
                                scans.mz(k),
                                scans.intensity(k),
                                targets,
                                tol_ppm,
                                active_mask,
                            ),
                        );
                    }
                    for (m, bslot) in best.iter_mut().enumerate() {
                        if (active_mask & (1 << m)) != 0 {
                            *bslot = (*bslot).max(slot.1[m]);
                        }
                    }
                }
                prev_j = j;
                prev_vals = best;
                best
            };
            for (m, buf) in out.iter_mut().enumerate() {
                if (active_mask & (1 << m)) != 0 {
                    buf.push(vals[m]);
                }
            }
        }
    } else {
        let (Some(&j_min), Some(&j_max)) = (js.iter().min(), js.iter().max()) else {
            return;
        };
        let base = *ms1_neighbours(j_min, half, scans.len()).start();
        let top = *ms1_neighbours(j_max, half, scans.len()).end();
        memo.clear();
        memo.resize((top + 1).saturating_sub(base), None);
        for &j in js {
            let vals = if j == prev_j {
                prev_vals
            } else {
                let mut best = [0.0f32; 3];
                for k in ms1_neighbours(j, half, scans.len()) {
                    let v = *memo[k - base].get_or_insert_with(|| {
                        sum_near_3_dir(
                            dir,
                            k,
                            scans.mz(k),
                            scans.intensity(k),
                            targets,
                            tol_ppm,
                            active_mask,
                        )
                    });
                    for m in 0..3 {
                        if (active_mask & (1 << m)) != 0 {
                            best[m] = best[m].max(v[m]);
                        }
                    }
                }
                prev_j = j;
                prev_vals = best;
                best
            };
            for (m, buf) in out.iter_mut().enumerate() {
                if (active_mask & (1 << m)) != 0 {
                    buf.push(vals[m]);
                }
            }
        }
    }
}

/// Max-scan [`sum_near_with_ppm`] across `j` and its `half` neighbours either side.
#[cfg(test)]
fn ms1_near_with_ppm<M: Ms1View + ?Sized>(
    scans: &M,
    j: usize,
    half: usize,
    target: f64,
    tol_ppm: f64,
) -> (f32, Option<f64>) {
    let mut best_sum = 0.0f32;
    let mut best_ppm = None;
    for k in ms1_neighbours(j, half, scans.len()) {
        let (s, p) = sum_near_with_ppm(scans.mz(k), scans.intensity(k), target, tol_ppm);
        if s > best_sum {
            best_sum = s;
            best_ppm = p;
        }
    }
    (best_sum, best_ppm)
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

const GATE_STACK_FRAGS: usize = 32;

/// Predicted-spectrum statistics precomputed once per candidate for zero-alloc window scoring
/// (`EI-15`). Uses inline stack arrays for `<= 32` fragments and spills to reusable `Vec<f64>`
/// buffers otherwise.
struct PredWindowStats {
    n: usize,
    sp_stack: [f64; GATE_STACK_FRAGS],
    ln_stack: [f64; GATE_STACK_FRAGS],
    psum: f64,
    nb: f64,
    has_l: bool,
    h_l: f64,
}

impl PredWindowStats {
    fn from_f32(fints0: &[f32], sp_spill: &mut Vec<f64>, ln_spill: &mut Vec<f64>) -> Self {
        Self::build(fints0.len(), |k| fints0[k] as f64, sp_spill, ln_spill)
    }

    #[cfg(test)]
    fn from_f64(pred: &[f64], sp_spill: &mut Vec<f64>, ln_spill: &mut Vec<f64>) -> Self {
        Self::build(pred.len(), |k| pred[k], sp_spill, ln_spill)
    }

    fn build(
        n: usize,
        pred_at: impl Fn(usize) -> f64,
        sp_spill: &mut Vec<f64>,
        ln_spill: &mut Vec<f64>,
    ) -> Self {
        let mut sp_stack = [0.0f64; GATE_STACK_FRAGS];
        let mut ln_stack = [0.0f64; GATE_STACK_FRAGS];
        let sp: &mut [f64] = if n <= GATE_STACK_FRAGS {
            &mut sp_stack[..n]
        } else {
            sp_spill.clear();
            sp_spill.resize(n, 0.0);
            sp_spill.as_mut_slice()
        };
        let ln: &mut [f64] = if n <= GATE_STACK_FRAGS {
            &mut ln_stack[..n]
        } else {
            ln_spill.clear();
            ln_spill.resize(n, 0.0);
            ln_spill.as_mut_slice()
        };
        let mut psum = 0.0f64;
        let mut nb = 0.0f64;
        let mut sl_sum = 0.0f64;
        for (k, slot) in sp.iter_mut().enumerate() {
            let x = pred_at(k);
            let xm = x.max(0.0);
            psum += xm;
            let s = xm.sqrt();
            *slot = s;
            nb += s * s;
            if s.is_finite() && s > 0.0 {
                sl_sum += s;
            }
        }
        let has_l = sl_sum > 0.0;
        let mut h_l = 0.0f64;
        if has_l {
            for (slot, &s) in ln.iter_mut().zip(sp.iter()) {
                let lk = if s.is_finite() && s > 0.0 {
                    s / sl_sum
                } else {
                    0.0
                };
                *slot = lk;
                if lk > 0.0 {
                    h_l -= lk * lk.ln();
                }
            }
            h_l = fin0(h_l);
        }
        Self {
            n,
            sp_stack,
            ln_stack,
            psum,
            nb,
            has_l,
            h_l,
        }
    }

    #[inline]
    fn sp_slice<'a>(&'a self, sp_spill: &'a [f64]) -> &'a [f64] {
        if self.n <= GATE_STACK_FRAGS {
            &self.sp_stack[..self.n]
        } else {
            &sp_spill[..self.n]
        }
    }

    #[inline]
    fn ln_slice<'a>(&'a self, ln_spill: &'a [f64]) -> &'a [f64] {
        if self.n <= GATE_STACK_FRAGS {
            &self.ln_stack[..self.n]
        } else {
            &ln_spill[..self.n]
        }
    }
}

#[inline]
fn entropy_from_sqrt(so: &[f64], so_sum: f64, ln: &[f64], h_l: f64) -> f64 {
    let ln4 = 4.0_f64.ln();
    if ln4 <= 0.0 {
        return 0.0;
    }
    let mut h_o = 0.0f64;
    let mut h_m = 0.0f64;
    for (&sk, &lk) in so.iter().zip(ln.iter()) {
        let ok = if sk.is_finite() && sk > 0.0 {
            sk / so_sum
        } else {
            0.0
        };
        let mk = 0.5 * (ok + lk);
        if mk > 0.0 {
            h_m -= mk * mk.ln();
        }
        if ok > 0.0 {
            h_o -= ok * ok.ln();
        }
    }
    fin0(1.0 - (2.0 * fin0(h_m) - fin0(h_o) - h_l) / ln4).clamp(0.0, 1.0)
}

/// Zero-alloc `spectral_entropy_similarity_sqrt` reusing precomputed [`PredWindowStats`].
fn spectral_entropy_similarity_sqrt_fast(
    obs: &[f64],
    pred_stats: &PredWindowStats,
    pred_ln_spill: &[f64],
    obs_so_spill: &mut Vec<f64>,
) -> f64 {
    let n = obs.len();
    if n == 0 || n != pred_stats.n || !pred_stats.has_l {
        return 0.0;
    }
    let mut so_stack = [0.0f64; GATE_STACK_FRAGS];
    let so: &mut [f64] = if n <= GATE_STACK_FRAGS {
        &mut so_stack[..n]
    } else {
        obs_so_spill.clear();
        obs_so_spill.resize(n, 0.0);
        obs_so_spill.as_mut_slice()
    };
    let mut so_sum = 0.0f64;
    for (slot, &v) in so.iter_mut().zip(obs.iter()) {
        let s = if v > 0.0 { v.sqrt() } else { 0.0 };
        *slot = s;
        if s.is_finite() && s > 0.0 {
            so_sum += s;
        }
    }
    if so_sum <= 0.0 {
        return 0.0;
    }
    entropy_from_sqrt(
        so,
        so_sum,
        pred_stats.ln_slice(pred_ln_spill),
        pred_stats.h_l,
    )
}

/// Zero-alloc top-`k_sig` fragment ordinals sorted descending (NaN last, ascending ordinal
/// on ties), matching stable `sort_by(cmp_desc_nan_last_f32)`.
fn top_k_sig(fints0: &[f32], k_sig: usize, ord_spill: &mut Vec<usize>, out: &mut Vec<u16>) {
    out.clear();
    let k = k_sig.min(fints0.len());
    if k == 0 {
        return;
    }
    if k <= 8 {
        let mut top = [0u16; 8];
        let mut len = 0usize;
        for (idx, &v) in fints0.iter().enumerate() {
            let mut pos = len;
            if len < k {
                len += 1;
            } else if !crate::stats::cmp_desc_nan_last_f32(v, fints0[top[k - 1] as usize]).is_lt() {
                continue;
            } else {
                pos = k - 1;
            }
            while pos > 0
                && crate::stats::cmp_desc_nan_last_f32(v, fints0[top[pos - 1] as usize]).is_lt()
            {
                top[pos] = top[pos - 1];
                pos -= 1;
            }
            top[pos] = idx as u16;
        }
        out.extend_from_slice(&top[..len]);
    } else {
        ord_spill.clear();
        ord_spill.extend(0..fints0.len());
        ord_spill.sort_by(|&a, &b| crate::stats::cmp_desc_nan_last_f32(fints0[a], fints0[b]));
        out.extend(ord_spill.iter().take(k).map(|&o| o as u16));
    }
}

/// Fill `summed` with the spectrum summed over the apex +-2 scans of the acquisition grid
/// `grid` (empty scans included in the count). Uses O(1) indexing when `groups` is aligned
/// to `grid` and `known_gi` matches `apex_rt`.
fn window_summed_into(
    groups: &ScanGroups,
    grid: &[f64],
    apex_rt: f64,
    known_gi: Option<usize>,
    summed: &mut [f64],
) {
    summed.fill(0.0);
    let (lo_rt, hi_rt, ia_opt) = if grid.is_empty() {
        (apex_rt, apex_rt, None)
    } else {
        let ia = match known_gi {
            Some(gi)
                if groups.len() == grid.len()
                    && gi < grid.len()
                    && grid[gi].to_bits() == apex_rt.to_bits()
                    && (gi == 0 || grid[gi - 1] < apex_rt) =>
            {
                gi
            }
            _ => {
                let j = grid.partition_point(|&r| r < apex_rt).min(grid.len() - 1);
                if j > 0 && (apex_rt - grid[j - 1]).abs() < (grid[j] - apex_rt).abs() {
                    j - 1
                } else {
                    j
                }
            }
        };
        (
            grid[ia.saturating_sub(2)],
            grid[(ia + 2).min(grid.len() - 1)],
            Some(ia),
        )
    };
    let lo_lim = lo_rt - 1e-9;
    let hi_lim = hi_rt + 1e-9;
    if lo_lim.is_nan() || hi_lim.is_nan() || groups.is_empty() {
        return;
    }
    let (start, end) = match ia_opt {
        Some(ia) if groups.len() == grid.len() => {
            let l0 = ia.saturating_sub(2);
            let h0 = (ia + 2).min(groups.len() - 1);
            if groups.rt(l0) >= lo_lim && groups.rt(h0) <= hi_lim {
                let mut lo_i = l0;
                while lo_i > 0 && groups.rt(lo_i - 1) >= lo_lim {
                    lo_i -= 1;
                }
                let mut hi_i = h0;
                while hi_i + 1 < groups.len() && groups.rt(hi_i + 1) <= hi_lim {
                    hi_i += 1;
                }
                (lo_i, hi_i + 1)
            } else {
                let s = groups.rt.partition_point(|&rt| rt < lo_lim);
                let mut e = s;
                while e < groups.len() && groups.rt(e) <= hi_lim {
                    e += 1;
                }
                (s, e)
            }
        }
        _ => {
            let s = groups.rt.partition_point(|&rt| rt < lo_lim);
            let mut e = s;
            while e < groups.len() && groups.rt(e) <= hi_lim {
                e += 1;
            }
            (s, e)
        }
    };
    for i in start..end {
        let rt = groups.rt(i);
        if rt >= lo_lim && rt <= hi_lim {
            for (k, s) in summed.iter_mut().enumerate() {
                *s += groups.or_zero(i, k as u16) as f64;
            }
        }
    }
}

/// The spectrum summed over the apex +-2 scans of the acquisition grid `grid` (empty scans
/// included in the count), one value per predicted fragment (`n_frag`), from the hit groups:
/// what the window gates read. Without a grid, the groups at the apex RT.
#[cfg(test)]
fn window_summed(groups: &ScanGroups, grid: &[f64], apex_rt: f64, n_frag: usize) -> Vec<f64> {
    let mut summed = vec![0.0f64; n_frag];
    window_summed_into(groups, grid, apex_rt, None, &mut summed);
    summed
}

/// Fused zero-alloc window-mean gate score reusing [`PredWindowStats`] (`EI-15`).
#[allow(clippy::too_many_arguments)]
fn window_mean_score_fast(
    summed: &[f64],
    pred_at: impl Fn(usize) -> f64,
    pred_stats: &PredWindowStats,
    pred_sp_spill: &[f64],
    pred_ln_spill: &[f64],
    obs_so_spill: &mut Vec<f64>,
    apex_rt: f64,
    rt_cal: f64,
    rt_lo: f64,
    rt_hi: f64,
    rt_weight: f64,
) -> f64 {
    let n = summed.len();
    let mut any_not_le0 = false;
    for &v in summed {
        if v > 0.0 || v.is_nan() {
            any_not_le0 = true;
            break;
        }
    }
    if !any_not_le0 {
        return 0.0;
    }
    let mut so_stack = [0.0f64; GATE_STACK_FRAGS];
    let so: &mut [f64] = if n <= GATE_STACK_FRAGS {
        &mut so_stack[..n]
    } else {
        obs_so_spill.clear();
        obs_so_spill.resize(n, 0.0);
        obs_so_spill.as_mut_slice()
    };
    let sp = pred_stats.sp_slice(pred_sp_spill);
    let mut so_sum = 0.0f64;
    let mut cov_num = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    for k in 0..n {
        let v = summed[k];
        let s = v.max(0.0).sqrt();
        so[k] = s;
        if s.is_finite() && s > 0.0 {
            so_sum += s;
        }
        if v > 0.0 {
            cov_num += pred_at(k).max(0.0);
        }
        let spk = sp[k];
        dot += s * spk;
        na += s * s;
    }
    let ent = if n == pred_stats.n && so_sum > 0.0 && pred_stats.has_l {
        entropy_from_sqrt(
            so,
            so_sum,
            pred_stats.ln_slice(pred_ln_spill),
            pred_stats.h_l,
        )
    } else {
        0.0
    };
    let cov = if pred_stats.psum > 0.0 {
        cov_num / pred_stats.psum
    } else {
        0.0
    };
    let cos = if na <= 0.0 || pred_stats.nb <= 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * pred_stats.nb.sqrt())
    };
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

/// The window-mean gate score (`extract.gate_mode = window_mean`, the default gate): the mean
/// of the sqrt entropy similarity, the observed share of the predicted intensity and the
/// cosine of the square-rooted spectra, between the window-summed spectrum `summed`
/// ([`window_summed`]) and the prediction `pred`, less `rt_weight` times the apex RT error
/// over the RT window's half-width on its side of `rt_cal` (capped at 1; no RT term when the
/// window or the apex is not finite). 0 when nothing was observed.
#[cfg(test)]
fn window_mean_score(
    summed: &[f64],
    pred: &[f64],
    apex_rt: f64,
    rt_cal: f64,
    rt_lo: f64,
    rt_hi: f64,
    rt_weight: f64,
) -> f64 {
    let mut sp_spill = Vec::new();
    let mut ln_spill = Vec::new();
    let mut so_spill = Vec::new();
    let ps = PredWindowStats::from_f64(pred, &mut sp_spill, &mut ln_spill);
    window_mean_score_fast(
        summed,
        |k| pred[k],
        &ps,
        &sp_spill,
        &ln_spill,
        &mut so_spill,
        apex_rt,
        rt_cal,
        rt_lo,
        rt_hi,
        rt_weight,
    )
}

/// Expected averagine `+1 / mono` MS1 isotope ratio band `(lo, hi)` for a peptide of neutral
/// mass derived from `(precursor_mz, charge)` (clamped for extreme light/heavy peptides).
fn ms1_averagine_i1_band(precursor_mz: f64, charge: i32) -> (f64, f64) {
    let z = charge.max(1) as f64;
    let mass = (precursor_mz * z - z * mumdia_core::constants::PROTON).max(100.0);
    let expected = 0.000555 * mass;
    (
        (0.35 * expected).clamp(0.05, 1.5),
        (2.5 * expected).clamp(0.4, 3.0),
    )
}

/// Whether the MS1 apex isotope envelope (`mono`, `+1`) supports rescuing a candidate under
/// `extract.ms1_rescue`, using the mass-dependent averagine `+1 / mono` ratio band.
fn ms1_has_support(mono: Option<f64>, i1: Option<f64>, precursor_mz: f64, charge: i32) -> bool {
    let mono = mono.unwrap_or(0.0);
    let i1 = i1.unwrap_or(0.0);
    if !(mono > 0.0 && i1 > 0.0) {
        return false;
    }
    let (lo, hi) = ms1_averagine_i1_band(precursor_mz, charge);
    let r = i1 / mono;
    (lo..=hi).contains(&r)
}

/// Lazily enumerate count-profile peaks once at `k = k_need.max(k_max)` and return the first
/// `k_need` entries (`EI-26`; `peaks::enumerate_peaks` is strictly prefix-monotonic in `k`).
fn ensure_count_peaks<'a>(
    cache: &'a mut crate::peaks::PeakCache,
    scratch: &mut crate::peaks::PeakScratch,
    count_prof: &mut Vec<f32>,
    count_prof_ready: &mut bool,
    counts: &[usize],
    k_need: usize,
    k_max: usize,
) -> &'a [crate::peaks::PeakGroup] {
    if k_need == 0 || counts.is_empty() {
        return &[];
    }
    let target = k_need.max(k_max);
    if cache.k().is_none_or(|kc| kc < k_need) {
        if !*count_prof_ready {
            count_prof.clear();
            count_prof.extend(counts.iter().map(|&n| n as f32));
            *count_prof_ready = true;
        }
        cache.refill(count_prof, target, 1.0 / 3.0, 0.1, scratch);
    }
    let peaks = cache.as_slice();
    &peaks[..k_need.min(peaks.len())]
}

/// Re-evaluate the active `gate_min_score` criterion across pre-enumerated count-profile
/// peaks using reusable buffers (`EI-15`, `EI-26`).
#[allow(clippy::too_many_arguments)]
fn rescue_gate_min_score_with_peaks(
    groups: &ScanGroups,
    grid: &[f64],
    fints0: &[f32],
    pred_stats: &PredWindowStats,
    pred_sp_spill: &[f64],
    pred_ln_spill: &[f64],
    obs_so_spill: &mut Vec<f64>,
    summed: &mut [f64],
    pred_f64: &mut Vec<f64>,
    apex_rt: f64,
    rt_cal: f64,
    rt_lo: f64,
    rt_hi: f64,
    gate_mode: GateMode,
    gate_min_score: f64,
    gate_rt_weight: f64,
    peaks: &[crate::peaks::PeakGroup],
) -> Option<(usize, f64)> {
    if groups.is_empty()
        || peaks.is_empty()
        || matches!(
            gate_mode,
            GateMode::PeakSpectral | GateMode::Coelution | GateMode::Combined
        )
    {
        return None;
    }
    let mut best: Option<(usize, f64)> = None;
    for pk in peaks {
        let (gi, rt) = (pk.apex_idx, groups.rt(pk.apex_idx));
        if rt.to_bits() == apex_rt.to_bits() {
            continue;
        }
        let sc: Option<f64> = match gate_mode {
            GateMode::WindowMean => {
                window_summed_into(groups, grid, rt, Some(gi), summed);
                Some(window_mean_score_fast(
                    summed,
                    |k| fints0[k] as f64,
                    pred_stats,
                    pred_sp_spill,
                    pred_ln_spill,
                    obs_so_spill,
                    rt,
                    rt_cal,
                    rt_lo,
                    rt_hi,
                    gate_rt_weight,
                ))
            }
            GateMode::WindowEntropy => {
                window_summed_into(groups, grid, rt, Some(gi), summed);
                Some(if summed.iter().all(|&v| v <= 0.0) {
                    0.0
                } else {
                    spectral_entropy_similarity_sqrt_fast(
                        summed,
                        pred_stats,
                        pred_ln_spill,
                        obs_so_spill,
                    )
                })
            }
            GateMode::ApexPearson => {
                if pred_f64.len() != fints0.len() {
                    pred_f64.clear();
                    pred_f64.extend(fints0.iter().map(|&x| x as f64));
                }
                for (k, slot) in summed.iter_mut().enumerate() {
                    *slot = groups.or_zero(gi, k as u16) as f64;
                }
                Some(crate::stats::pearson(summed, pred_f64))
            }
            GateMode::SpectralEntropy => {
                for (k, slot) in summed.iter_mut().enumerate() {
                    *slot = groups.or_zero(gi, k as u16) as f64;
                }
                Some(spectral_entropy_similarity_sqrt_fast(
                    summed,
                    pred_stats,
                    pred_ln_spill,
                    obs_so_spill,
                ))
            }
            GateMode::PeakSpectral | GateMode::Coelution | GateMode::Combined => None,
        };
        if let Some(sc) = sc {
            let passes = matches!(
                sc.partial_cmp(&gate_min_score),
                Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
            );
            if passes && best.as_ref().is_none_or(|b| sc > b.1) {
                best = Some((gi, sc));
            }
        }
    }
    best
}

/// Re-evaluate the active `gate_min_score` criterion across up to `max_peaks` peaks of the
/// distinct-fragment count profile when the initially selected apex failed `gate_min_score`.
/// Returns `Some((group_idx, score))` for the passing alternate peak with the highest score.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn rescue_gate_min_score_peak(
    groups: &ScanGroups,
    grid: &[f64],
    counts: &[usize],
    pred_f64: &[f64],
    apex_rt: f64,
    rt_cal: f64,
    rt_lo: f64,
    rt_hi: f64,
    gate_mode: GateMode,
    gate_min_score: f64,
    gate_rt_weight: f64,
    max_peaks: usize,
) -> Option<(usize, f64)> {
    if max_peaks <= 1
        || groups.is_empty()
        || matches!(
            gate_mode,
            GateMode::PeakSpectral | GateMode::Coelution | GateMode::Combined
        )
    {
        return None;
    }
    let fints0: Vec<f32> = pred_f64.iter().map(|&x| x as f32).collect();
    let mut sp_spill = Vec::new();
    let mut ln_spill = Vec::new();
    let mut so_spill = Vec::new();
    let mut summed = vec![0.0f64; pred_f64.len()];
    let mut count_prof: Vec<f32> = counts.iter().map(|&n| n as f32).collect();
    let peaks = crate::peaks::enumerate_peaks(&count_prof, max_peaks, 1.0 / 3.0, 0.1);
    count_prof.clear();
    let mut pred_buf = pred_f64.to_vec();
    let ps = PredWindowStats::from_f64(pred_f64, &mut sp_spill, &mut ln_spill);
    rescue_gate_min_score_with_peaks(
        groups,
        grid,
        &fints0,
        &ps,
        &sp_spill,
        &ln_spill,
        &mut so_spill,
        &mut summed,
        &mut pred_buf,
        apex_rt,
        rt_cal,
        rt_lo,
        rt_hi,
        gate_mode,
        gate_min_score,
        gate_rt_weight,
        &peaks,
    )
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
#[derive(Clone)]
struct WinGroup {
    lo_cid: u32,
    hi_cid: u32,
    scans: Vec<usize>,
}

fn window_groups_from<'a>(
    lib: &Library,
    n_scans: usize,
    window_of: impl Fn(usize) -> &'a mumdia_core::types::IsolationWindow,
) -> Vec<WinGroup> {
    let mut groups: BTreeMap<WindowKey, Vec<usize>> = BTreeMap::new();
    for si in 0..n_scans {
        groups.entry(window_of(si).key()).or_default().push(si);
    }
    groups
        .into_values()
        .filter_map(|ids| {
            let w = window_of(*ids.first()?);
            let (lo, hi) = lib.candidate_range(w.lower_mz, w.upper_mz);
            (hi > lo).then_some(WinGroup {
                lo_cid: lo,
                hi_cid: hi,
                scans: ids,
            })
        })
        .collect()
}

/// Group the run's scans by isolation window ([`IsolationWindow::key`]), ascending in m/z.
/// diaPASEF slots that share an m/z range are separate groups, adjacent in the order.
///
/// [`IsolationWindow::key`]: mumdia_core::types::IsolationWindow::key
fn window_groups<S: Ms2Source + ?Sized>(lib: &Library, scans: &S) -> Vec<WinGroup> {
    window_groups_from(lib, scans.len(), |si| scans.window(si))
}

fn window_groups_catalog(lib: &Library, catalog: &Ms2Catalog) -> Vec<WinGroup> {
    window_groups_from(lib, catalog.len(), |si| catalog.window(si))
}

/// Coalesce consecutive window groups sharing identical `(lower_mz.to_bits(),
/// upper_mz.to_bits())` (`EI-06`), summing their parallel `WindowLoad`s and sorting merged
/// scan lists by `(rt(si).total_cmp, window(si).key(), si)`.
fn coalesce_slot_groups_with_loads<'a>(
    groups: Vec<WinGroup>,
    loads: Vec<WindowLoad>,
    rt_of: impl Fn(usize) -> f64,
    window_of: impl Fn(usize) -> &'a mumdia_core::types::IsolationWindow,
) -> (Vec<WinGroup>, Vec<WindowLoad>) {
    let mut out_g: Vec<WinGroup> = Vec::with_capacity(groups.len());
    let mut out_l: Vec<WindowLoad> = Vec::with_capacity(loads.len());
    let mut merged_flags: Vec<bool> = Vec::with_capacity(groups.len());
    let mut cur_key: Option<(u64, u64)> = None;
    for (g, l) in groups.into_iter().zip(loads) {
        let Some(&first) = g.scans.first() else {
            continue;
        };
        let w = window_of(first);
        let key = (w.lower_mz.to_bits(), w.upper_mz.to_bits());
        if cur_key == Some(key) {
            if let (Some(prev_g), Some(prev_l), Some(flag)) =
                (out_g.last_mut(), out_l.last_mut(), merged_flags.last_mut())
            {
                debug_assert_eq!(prev_g.lo_cid, g.lo_cid);
                debug_assert_eq!(prev_g.hi_cid, g.hi_cid);
                prev_g.scans.extend(g.scans);
                prev_l.scans += l.scans;
                prev_l.hits += l.hits;
                *flag = true;
                continue;
            }
        }
        cur_key = Some(key);
        out_g.push(g);
        out_l.push(l);
        merged_flags.push(false);
    }
    for (g, was_merged) in out_g.iter_mut().zip(merged_flags) {
        if was_merged && g.scans.len() > 1 {
            g.scans.sort_by(|&a, &b| {
                rt_of(a)
                    .total_cmp(&rt_of(b))
                    .then_with(|| window_of(a).key().cmp(&window_of(b).key()))
                    .then_with(|| a.cmp(&b))
            });
        }
    }
    (out_g, out_l)
}

/// Number of batches produced by stepping `groups` by `step` with the equal-`lo_cid`
/// batch-boundary advance guard.
fn count_batches(groups: &[WinGroup], step: usize) -> usize {
    let step = step.max(1);
    let mut gi = 0usize;
    let mut n = 0usize;
    while gi < groups.len() {
        let mut upto = (gi + step).min(groups.len());
        while upto < groups.len() && groups[upto].lo_cid == groups[gi].lo_cid {
            upto += 1;
        }
        gi = upto;
        n += 1;
    }
    n
}

/// Fewest distinct isolation windows a scanning-quadrupole layout has (a ZT Scan DIA method
/// writes 340 to 712), and how much wider than the step between consecutive window targets
/// a window must be (3.8 m/z against 0.76, 9.8 against 1.96): the windows of a sweep read
/// with a half-width overlap. The step itself is not limited here: a 9.8 m/z method steps
/// 1.96 m/z, as coarse as a method of stepped windows, and what a file is was decided on its
/// spectra before `convert` (`convert`'s isolation census, `mumdia::ztscan`).
pub(crate) const Q1_MIN_WINDOWS: usize = 50;
pub(crate) const Q1_MIN_OVERLAP: f64 = 1.5;
/// Fewest fragments that belong at the chosen peak for `retrace.q1_repick` to move the apex:
/// a candidate with fewer has no 2D apex of its own to move to.
const Q1_REPICK_MIN_BELONG: usize = 3;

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

/// Bytes a fragment-peak match costs while a probing task holds it: the 16-byte [`Hit`],
/// its 4-byte candidate id, and allocator / compaction working slack (`EI-05`).
const FOOTPRINT_HIT_BYTES: f64 = 28.0;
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
    lo_cid: u32,
    hi_cid: u32,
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
fn window_loads<S: Ms2Source + ?Sized>(
    groups: &[WinGroup],
    scans: &S,
    lib: &Library,
    guard: Guard<'_>,
    restrict: Option<&CandMask>,
    frag_tol_ppm: f64,
) -> Vec<WindowLoad> {
    let win = guard.win;
    groups
        .par_iter()
        .map(|g| {
            let w = scans.window(g.scans[0]);
            // The window's scans on the RT axis, with the peaks before each.
            let mut by_rt: Vec<(f64, usize)> = g
                .scans
                .iter()
                .map(|&si| (scans.rt(si), scans.peaks(si).len()))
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
            let mut peaks: Vec<f32> = Vec::new();
            for &si in g.scans.iter().step_by(step) {
                match scans.peaks(si) {
                    ScanPeaks::AoS(p) => peaks.extend(p.iter().map(|pk| pk.mz)),
                    ScanPeaks::SoA { mz, .. } => peaks.extend_from_slice(mz),
                }
            }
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
            let slot_im = match (w.im_lower, w.im_upper, win.bounds()) {
                (Some(a), Some(b), WindowBounds::D4(d4)) if guard.im_gate && b > a => {
                    Some((a, b, d4))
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
                let (rlo, rhi) = win.rt_bounds(ci);
                let (t0, t1) = (rlo - guard.pad, rhi + guard.pad);
                let a = rts.partition_point(|&t| t < t0);
                let b = rts.partition_point(|&t| t <= t1);
                if b <= a {
                    continue;
                }
                let im_share = match slot_im {
                    Some((s0, s1, d4)) if d4[ci].im_lo.is_finite() && d4[ci].im_hi.is_finite() => {
                        let o = d4[ci].im_hi.min(s1) - d4[ci].im_lo.max(s0);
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
                lo_cid: g.lo_cid,
                hi_cid: g.hi_cid,
                scans: g.scans.len(),
                candidates: g.hi_cid - g.lo_cid,
                hits: hits * stride as f64,
            }
        })
        .collect()
}

/// Sampled [`window_loads`] over an [`Ms2Catalog`] without decoding the full spectra table:
/// loads `FOOTPRINT_SAMPLE_SCANS` strided scans per `WinGroup` in one selective Parquet read
/// and returns `(loads, est_full_ms2_bytes)`.
fn window_loads_catalog(
    groups: &[WinGroup],
    catalog: &Ms2Catalog,
    lib: &Library,
    guard: Guard<'_>,
    restrict: Option<&CandMask>,
    frag_tol_ppm: f64,
) -> Result<(Vec<WindowLoad>, f64)> {
    if groups.is_empty() || catalog.is_empty() {
        return Ok((Vec::new(), 0.0));
    }
    let mut all_sis: Vec<usize> = Vec::new();
    for g in groups {
        let step = (g.scans.len() / FOOTPRINT_SAMPLE_SCANS).max(1);
        all_sis.extend(g.scans.iter().step_by(step).copied());
    }
    all_sis.sort_unstable();
    all_sis.dedup();
    let sample_run = catalog.load_scans(&all_sis)?;
    let win = guard.win;
    let results: Vec<(WindowLoad, f64)> = groups
        .par_iter()
        .map(|g| {
            let w = catalog.window(g.scans[0]);
            let step = (g.scans.len() / FOOTPRINT_SAMPLE_SCANS).max(1);
            let mut peaks: Vec<f32> = Vec::new();
            let mut sample_peaks = 0usize;
            let mut sample_scans = 0usize;
            for &si in g.scans.iter().step_by(step) {
                let local = all_sis.binary_search(&si).expect("sampled scan");
                let mz = sample_run.mz(local);
                peaks.extend_from_slice(mz);
                sample_peaks += mz.len();
                sample_scans += 1;
            }
            let avg_peaks = if sample_scans > 0 {
                sample_peaks as f64 / sample_scans as f64
            } else {
                0.0
            };
            let est_group_peaks = avg_peaks * g.scans.len() as f64;
            let mut rts: Vec<f64> = g.scans.iter().map(|&si| catalog.rt(si)).collect();
            if !rts.windows(2).all(|p| p[0] <= p[1]) {
                rts.sort_by(f64::total_cmp);
            }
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
            let slot_im = match (w.im_lower, w.im_upper, win.bounds()) {
                (Some(a), Some(b), WindowBounds::D4(d4)) if guard.im_gate && b > a => {
                    Some((a, b, d4))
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
                let (rlo, rhi) = win.rt_bounds(ci);
                let (t0, t1) = (rlo - guard.pad, rhi + guard.pad);
                let a = rts.partition_point(|&t| t < t0);
                let b = rts.partition_point(|&t| t <= t1);
                if b <= a {
                    continue;
                }
                let im_share = match slot_im {
                    Some((s0, s1, d4)) if d4[ci].im_lo.is_finite() && d4[ci].im_hi.is_finite() => {
                        let o = d4[ci].im_hi.min(s1) - d4[ci].im_lo.max(s0);
                        (o.max(0.0) / (s1 - s0)) as f64
                    }
                    _ => 1.0,
                };
                let est_peaks = (b - a) as f64 * avg_peaks;
                hits += lib.frag_range(c).len() as f64 * est_peaks * rate * im_share;
            }
            (
                WindowLoad {
                    lower_mz: w.lower_mz,
                    upper_mz: w.upper_mz,
                    lo_cid: g.lo_cid,
                    hi_cid: g.hi_cid,
                    scans: g.scans.len(),
                    candidates: g.hi_cid - g.lo_cid,
                    hits: hits * stride as f64,
                },
                est_group_peaks,
            )
        })
        .collect();
    let mut loads = Vec::with_capacity(results.len());
    let mut est_total_peaks = 0.0f64;
    for (l, p) in results {
        loads.push(l);
        est_total_peaks += p;
    }
    let bytes_per_peak = if catalog.has_im() { 12.0 } else { 8.0 };
    let est_full_ms2_bytes = catalog.len() as f64 * 20.0 + est_total_peaks * bytes_per_peak;
    Ok((loads, est_full_ms2_bytes))
}

/// Sweep-line peak estimated hit density per candidate across overlapping `[lo_cid, hi_cid)`
/// window loads (`EI-05`). Degenerate loads (`hi_cid <= lo_cid`) contribute standalone.
fn max_overlapping_hits_per_cand(loads: &[WindowLoad], scale: f64) -> f64 {
    let mut events: Vec<(u32, i8, f64)> = Vec::with_capacity(loads.len() * 2);
    let mut standalone = 0.0f64;
    for l in loads {
        let per_cand = l.hits / l.candidates.max(1) as f64;
        if per_cand <= 0.0 {
            continue;
        }
        if l.hi_cid <= l.lo_cid {
            standalone = standalone.max(per_cand);
            continue;
        }
        events.push((l.lo_cid, 1, per_cand));
        events.push((l.hi_cid, -1, per_cand));
    }
    events.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut cur = 0.0f64;
    let mut peak = standalone;
    for (_, kind, d) in events {
        if kind > 0 {
            cur += d;
            if cur > peak {
                peak = cur;
            }
        } else {
            cur = (cur - d).max(0.0);
        }
    }
    scale * peak
}

/// Peak carryover hits from earlier batches into any batch across `loads` stepped by
/// `in_flight` (with equal-`lo_cid` advance guard).
fn max_carryover_hits(loads: &[WindowLoad], in_flight: usize) -> f64 {
    let step = in_flight.max(1);
    let mut gi = 0usize;
    let mut peak = 0.0f64;
    while gi < loads.len() {
        let mut upto = (gi + step).min(loads.len());
        while upto < loads.len()
            && loads[upto].hi_cid > loads[upto].lo_cid
            && loads[gi].hi_cid > loads[gi].lo_cid
            && loads[upto].lo_cid == loads[gi].lo_cid
        {
            upto += 1;
        }
        let bound_prev = loads[gi].lo_cid;
        let carry: f64 = loads[..gi]
            .iter()
            .filter(|l| l.hi_cid > bound_prev && l.hi_cid > l.lo_cid)
            .map(|l| {
                let ov = l.hi_cid - bound_prev.max(l.lo_cid);
                l.hits * ov as f64 / l.candidates.max(1) as f64
            })
            .sum();
        if carry > peak {
            peak = carry;
        }
        gi = upto;
    }
    peak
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
    let step = in_flight.max(1);
    let mut gi = 0usize;
    let mut peak = 0.0f64;
    while gi < loads.len() {
        let mut upto = (gi + step).min(loads.len());
        while upto < loads.len()
            && loads[upto].hi_cid > loads[upto].lo_cid
            && loads[gi].hi_cid > loads[gi].lo_cid
            && loads[upto].lo_cid == loads[gi].lo_cid
        {
            upto += 1;
        }
        let b = &loads[gi..upto];
        let bound_prev = b[0].lo_cid;
        let carry: f64 = loads[..gi]
            .iter()
            .filter(|l| l.hi_cid > bound_prev && l.hi_cid > l.lo_cid)
            .map(|l| {
                let ov = l.hi_cid - bound_prev.max(l.lo_cid);
                l.hits * ov as f64 / l.candidates.max(1) as f64
            })
            .sum();
        let sum = scale * (b.iter().map(|l| l.hits).sum::<f64>() + carry);
        let held = match budget_hits {
            Some(h) if sum > h => {
                let widest = if per_peak_claim {
                    b.iter().map(|l| l.hits).fold(0.0, f64::max)
                } else {
                    0.0
                };
                let tail = CAND_CHUNK as f64 * max_overlapping_hits_per_cand(b, 1.0);
                h.max(scale * widest) + scale * (tail + carry)
            }
            _ => sum,
        };
        if held > peak {
            peak = held;
        }
        gi = upto;
    }
    peak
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
            let chains = crate::sched::chains_in_flight();
            let share = b as f64 / chains as f64;
            let note = if chains > 1 {
                format!(", share of {chains} chains in flight")
            } else {
                String::new()
            };
            (
                share,
                format!(
                    "this machine's memory ({:.1} GiB{note}; extract.max_footprint_gib unset)",
                    b as f64 / GIB
                ),
            )
        }),
    }
}

/// Dynamic step-down of `windows_in_flight` (`16 -> 8 -> 4 -> 2 -> 1`) under a tight memory
/// budget before hitting the `0.5 GiB` hit-store floor (`EI-05`). Never overrides an explicit
/// `extract.windows_in_flight`.
fn effective_windows_in_flight(
    cfg: &ExtractConfig,
    base_in_flight: usize,
    loads: &[WindowLoad],
    loaded: f64,
    memory: Option<f64>,
    per_peak_claim: bool,
) -> usize {
    if cfg.windows_in_flight.is_some() {
        return base_in_flight;
    }
    let Some(budget) = memory else {
        return base_in_flight;
    };
    let headroom = budget - loaded;
    let tail = FOOTPRINT_UNDERREAD * CAND_CHUNK as f64 * max_overlapping_hits_per_cand(loads, 1.0);
    let fits = |w: usize| -> bool {
        let hits = resident_hits_of(loads, true, w, None, per_peak_claim, FOOTPRINT_UNDERREAD);
        (hits + tail) * FOOTPRINT_HIT_BYTES <= headroom
    };
    let mut cur = base_in_flight.max(1);
    if fits(cur) {
        return cur;
    }
    for cand in [16usize, 8, 4, 2, 1] {
        if cand >= cur {
            continue;
        }
        cur = cand;
        if fits(cur) {
            return cur;
        }
    }
    cur
}

const SEEN_SCALE_MIN_EST_HITS: f64 = 100_000.0;
const SEEN_SCALE_MAX: f64 = 8.0;
const SEEN_SCALE_ALPHA_UP: f64 = 0.50;
const SEEN_SCALE_ALPHA_DOWN: f64 = 0.25;

/// Asymmetric EWMA tracker for observed-to-estimated hit-count ratio (`EI-05`).
struct ScaleTracker {
    prior: f64,
    scale: Option<f64>,
}

impl ScaleTracker {
    fn new(prior: f64) -> Self {
        Self { prior, scale: None }
    }

    fn current(&self) -> f64 {
        self.scale.unwrap_or(self.prior).max(1.0)
    }

    fn observe(&mut self, est_hits: f64, actual_hits: u64) {
        if est_hits < SEEN_SCALE_MIN_EST_HITS {
            return;
        }
        let r = (actual_hits as f64 / est_hits).clamp(1.0, SEEN_SCALE_MAX);
        self.scale = Some(match self.scale {
            None => r,
            Some(s) => {
                let alpha = if r > s {
                    SEEN_SCALE_ALPHA_UP
                } else {
                    SEEN_SCALE_ALPHA_DOWN
                };
                alpha * r + (1.0 - alpha) * s
            }
        });
    }
}

/// The streamed path's hit budget in matches, this band's share of `sibling_bands`: the
/// smaller of `extract.hit_budget_gib` and what `memory` ([`memory_budget`], this band's
/// share already) leaves beside the `loaded` bytes, never below
/// [`MEMORY_BUDGET_MIN_HITS_GIB`]. Where neither key sets a number, an `"auto"` memory budget
/// gives the hit store at most this extraction's share of [`AUTO_HIT_CAP_GIB`]. `None` when
/// neither is set.
fn hit_budget(
    cfg: &ExtractConfig,
    sibling_bands: usize,
    chains: usize,
    memory: Option<(f64, bool)>,
    loaded: f64,
) -> Option<f64> {
    let own = cfg
        .hit_budget_gib
        .filter(|&v| v > 0.0)
        .map(|v| v * GIB / sibling_bands.max(1) as f64);
    let left = memory.map(|(m, auto)| {
        let cap = if auto && own.is_none() {
            AUTO_HIT_CAP_GIB * GIB / (sibling_bands.max(1) * chains.max(1)) as f64
        } else {
            f64::INFINITY
        };
        (m - loaded).min(cap).max(MEMORY_BUDGET_MIN_HITS_GIB * GIB)
    });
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
/// already fills the budget: one candidate per task and one task at a time would leave the
/// pool idle for no memory worth having. The footprint guard reports the shortfall.
const MEMORY_BUDGET_MIN_HITS_GIB: f64 = 0.5;

/// The most an `"auto"` memory budget leaves the hit stores of the whole process, in GiB,
/// split among its chains and bands. Matches past it only queue in front of the one driver
/// that flushes them. A batch with many matches per candidate is cut finer under it, so it
/// walks its peaks more often.
const AUTO_HIT_CAP_GIB: f64 = 16.0;

/// The share of the memory this process can count on that an `"auto"` memory budget takes,
/// before the chains and bands in flight divide it: the share `parallel_runs = "auto"`
/// fills ([`crate::sched::AUTO_MEMORY_FRACTION`]).
const MEMORY_BUDGET_AUTO_SHARE: f64 = crate::sched::AUTO_MEMORY_FRACTION;

/// The extraction's memory budget (`extract.memory_budget_gib`) in bytes, and whether it is
/// `"auto"`: the budget is the process's extractions together, so this extraction takes its
/// share of the run-experiment chains and the `groups.parallel` bands in flight. `"auto"` is
/// [`MEMORY_BUDGET_AUTO_SHARE`] of what the process holds plus what the system (or its
/// cgroup) still has (clamped to `total_memory()`), the machine's memory where that cannot
/// be read. `None` when off, or `"auto"` with no reading.
fn memory_budget(cfg: &ExtractConfig, sibling_bands: usize) -> Option<(f64, bool)> {
    let countable = || {
        let total = crate::memlog::total_memory();
        match crate::sched::host_memory_reading() {
            Some(m) => {
                let sum = m.resident.saturating_add(m.available);
                Some(total.map_or(sum, |t| sum.min(t)))
            }
            None => total,
        }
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

/// Bounded row groups in flight for chromatogram writers (`EI-07`), shared across chains
/// and bands in flight on all modes (3D, 4D, and ZT Scan).
fn chrom_in_flight(sibling_bands: usize) -> usize {
    let denom = (crate::sched::chains_in_flight() * sibling_bands.max(1)).max(1);
    (4 / denom).max(1)
}

struct LoadedBytesCtx<'a, M: Ms1View + ?Sized> {
    lib: &'a Library,
    shared_library: bool,
    ms2_capacity_bytes: usize,
    ms2_lent: bool,
    ms2_extra_bytes: usize,
    ms2_scan_count: usize,
    ms1: &'a M,
    ms1_lent: bool,
    sibling_bands: usize,
    win: &'a RtWindows,
    restrict: Option<&'a CandMask>,
    q1_dec: Option<&'a crate::stages::q1dec::Q1Dec>,
    q1f_grid: Option<&'a q1frag::Q1Grid>,
    fidx: Option<&'a FragIndex>,
    grid_windows_bytes: usize,
    has_rt_scan: bool,
    writer_flight_bytes: usize,
    local_index_slots_bytes: usize,
}

/// Full resident-memory accounting before probing begins (`EI-05`), using allocated `Vec`
/// capacities (`bytes_of_cap`).
fn loaded_bytes_full<M: Ms1View + ?Sized>(ctx: LoadedBytesCtx<'_, M>) -> f64 {
    use crate::memlog::bytes_of_cap;
    let bands = ctx.sibling_bands.max(1);
    let chains = crate::sched::chains_in_flight();
    let lib_bytes = if ctx.shared_library {
        ctx.lib.resident_bytes() / chains
    } else {
        ctx.lib.resident_bytes()
    };
    let ms2_bytes = if ctx.ms2_lent {
        ctx.ms2_capacity_bytes / bands
    } else {
        ctx.ms2_capacity_bytes
    } + ctx.ms2_extra_bytes;
    let ms1_bytes = if ctx.ms1_lent {
        ctx.ms1.capacity_bytes() / bands
    } else {
        ctx.ms1.capacity_bytes()
    };
    let windows = ctx.win.capacity_bytes();
    let mask = ctx.restrict.map_or(0, |m| bytes_of_cap(&m.bits));
    let q1 = ctx.q1_dec.map_or(0, |d| d.resident_bytes()) + ctx.q1f_grid.map_or(0, |g| g.bytes());
    let fidx = ctx.fidx.map_or(0, |f| f.resident_bytes());
    let rt_scan = if ctx.has_rt_scan {
        ctx.ms2_scan_count
            .saturating_mul(std::mem::size_of::<f64>())
    } else {
        0
    };
    (lib_bytes
        + ms2_bytes
        + ms1_bytes
        + windows
        + mask
        + q1
        + fidx
        + ctx.grid_windows_bytes
        + rt_scan
        + ctx.writer_flight_bytes
        + ctx.local_index_slots_bytes) as f64
}

/// Legacy 7-arg wrapper kept for `q1_tests.rs`.
#[cfg(test)]
fn loaded_bytes(
    lib: &Library,
    scans: &[Ms2Scan],
    ms1: &[Ms1Scan],
    win: &RtWindows,
    restrict: Option<&CandMask>,
    q1_dec: Option<&crate::stages::q1dec::Q1Dec>,
    q1f_grid: Option<&q1frag::Q1Grid>,
) -> f64 {
    loaded_bytes_full(LoadedBytesCtx {
        lib,
        shared_library: false,
        ms2_capacity_bytes: Ms2View::Scans(scans).capacity_bytes(),
        ms2_lent: false,
        ms2_extra_bytes: 0,
        ms2_scan_count: scans.len(),
        ms1,
        ms1_lent: false,
        sibling_bands: 1,
        win,
        restrict,
        q1_dec,
        q1f_grid,
        fidx: None,
        grid_windows_bytes: 0,
        has_rt_scan: false,
        writer_flight_bytes: 0,
        local_index_slots_bytes: 0,
    })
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

const RT_SLAB_SAMPLE: usize = 256;
const RT_SLAB_MIN_SCANS: usize = 32;
const RT_SLAB_F_THRESHOLD: f64 = 0.35;
const RT_SLAB_MIN_BUCKETS: usize = 4;
const RT_SLAB_MAX_BUCKETS: usize = 32;

/// Recall-safe inclusive 1/K0 bounds observed across every peak of `ids` in `scans` (`EI-08`).
/// Returns `None` if `ids` is empty, ANY scan lacks per-peak 1/K0 (`im.is_none()`), or ANY
/// peak 1/K0 value is `NaN`. Never reads nominal `IsolationWindow::im_lower`/`im_upper`.
fn observed_slot_im<S: Ms2Source + ?Sized>(scans: &S, ids: &[usize]) -> Option<(f64, f64)> {
    if ids.is_empty() {
        return None;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &si in ids {
        let im = scans.im(si)?;
        for v in im.iter() {
            if v.is_nan() {
                return None;
            }
            let vf = v as f64;
            if vf < lo {
                lo = vf;
            }
            if vf > hi {
                hi = vf;
            }
        }
    }
    (lo <= hi).then_some((lo, hi))
}

/// Partition `ids` into adaptive contiguous RT slabs (`B` in `4..=32`) when mean candidate
/// RT coverage `f_rt < 0.35` and `ids` has at least 32 finite monotonically non-decreasing
/// scan times (`EI-08`). Returns empty `Vec` when a single unfiltered/slot-wide index is better.
fn plan_rt_slabs<S: Ms2Source + ?Sized>(
    ids: &[usize],
    scans: &S,
    lo: u32,
    hi: u32,
    filter: &LocalWindowFilter<'_>,
    restrict: Option<&CandMask>,
) -> Vec<(std::ops::Range<usize>, (f64, f64))> {
    if ids.len() < RT_SLAB_MIN_SCANS || hi <= lo {
        return Vec::new();
    }
    let mut prev = scans.rt(ids[0]);
    if !prev.is_finite() {
        return Vec::new();
    }
    for &si in &ids[1..] {
        let cur = scans.rt(si);
        if !cur.is_finite() || cur < prev {
            return Vec::new();
        }
        prev = cur;
    }
    let rt_lo = scans.rt(ids[0]);
    let rt_hi = prev;
    let span = rt_hi - rt_lo;
    if !(span > 0.0 && span.is_finite()) {
        return Vec::new();
    }
    let n_cand = (hi - lo) as usize;
    let stride = n_cand.div_ceil(RT_SLAB_SAMPLE).max(1);
    let mut frac_sum = 0.0f64;
    let mut sampled = 0usize;
    for c in (lo..hi).step_by(stride) {
        if restrict.is_some_and(|m| !m.contains(c)) || !filter.admits_im(c) {
            continue;
        }
        let (eff_lo, eff_hi) = filter.effective_rt_bounds(c);
        let frac = if !eff_lo.is_finite() || !eff_hi.is_finite() {
            1.0
        } else {
            let ov = (eff_hi.min(rt_hi) - eff_lo.max(rt_lo)).max(0.0);
            (ov / span).clamp(0.0, 1.0)
        };
        frac_sum += frac;
        sampled += 1;
    }
    if sampled == 0 {
        return Vec::new();
    }
    let f_rt = frac_sum / sampled as f64;
    if f_rt >= RT_SLAB_F_THRESHOLD {
        return Vec::new();
    }
    let b = ((1.0 / f_rt.max(1.0 / RT_SLAB_MAX_BUCKETS as f64)).round() as usize)
        .clamp(RT_SLAB_MIN_BUCKETS, RT_SLAB_MAX_BUCKETS)
        .min(ids.len() / 8)
        .max(RT_SLAB_MIN_BUCKETS);
    let mut out = Vec::with_capacity(b);
    for k in 0..b {
        let a = k * ids.len() / b;
        let z = (k + 1) * ids.len() / b;
        if z > a {
            out.push((a..z, (scans.rt(ids[a]), scans.rt(ids[z - 1]))));
        }
    }
    out
}

/// Conditional bin-only hoist shared across `>= 16` tasks of one window group (`EI-19`).
struct PrecomputedBins {
    scan_offs: Vec<usize>,
    bins: Vec<u32>,
}

impl PrecomputedBins {
    fn build<S: Ms2Source + ?Sized>(
        ids: &[usize],
        scans: &S,
        mass_off: &MassOffset,
        bins_geo: &LogBins,
    ) -> Self {
        let mut scan_offs = Vec::with_capacity(ids.len() + 1);
        scan_offs.push(0);
        let mut total = 0usize;
        for &si in ids {
            total += scans.peaks(si).len();
            scan_offs.push(total);
        }
        let mut bins = vec![0u32; total];
        let mut slices: Vec<&mut [u32]> = Vec::with_capacity(ids.len());
        let mut rest: &mut [u32] = &mut bins;
        for w in scan_offs.windows(2) {
            let len = w[1] - w[0];
            let (head, tail) = rest.split_at_mut(len);
            slices.push(head);
            rest = tail;
        }
        let use_grid = mass_off.grid_mz.len() >= 2;
        let scalar_factor = 1.0 + mass_off.scalar_ppm * 1e-6;
        slices
            .into_par_iter()
            .zip(ids.par_iter())
            .for_each(|(dst, &si)| {
                let pks = scans.peaks(si);
                let mut g_idx = 0usize;
                match pks {
                    ScanPeaks::AoS(ps) => {
                        for (j, p) in ps.iter().enumerate() {
                            let mz = p.mz as f64;
                            let factor = if use_grid {
                                factor_at_cursor(mass_off, mz, &mut g_idx)
                            } else {
                                scalar_factor
                            };
                            dst[j] = bins_geo.bin(mz / factor) as u32;
                        }
                    }
                    ScanPeaks::SoA { mz, .. } => {
                        for (j, &m) in mz.iter().enumerate() {
                            let mzf = m as f64;
                            let factor = if use_grid {
                                factor_at_cursor(mass_off, mzf, &mut g_idx)
                            } else {
                                scalar_factor
                            };
                            dst[j] = bins_geo.bin(mzf / factor) as u32;
                        }
                    }
                }
            });
        Self { scan_offs, bins }
    }

    #[inline]
    fn scan_bins(&self, idx: usize) -> &[u32] {
        &self.bins[self.scan_offs[idx]..self.scan_offs[idx + 1]]
    }
}

/// One probing task of the streamed accumulation: the scans of one window against the
/// candidates of one sub-range `[lo, hi)`.
struct ProbeTask<'a, S: Ms2Source + ?Sized> {
    ids: &'a [usize],
    scans: &'a S,
    guard: Guard<'a>,
    mass_off: &'a MassOffset,
    cfg: &'a ExtractConfig,
    restrict: Option<&'a CandMask>,
    /// The whole-library bin geometry the index `run` is handed was built with.
    bins: &'a LogBins,
    #[cfg(test)]
    lo: u32,
    #[cfg(test)]
    hi: u32,
    /// Collect each peak's claimants before handing them out: needed by a per-peak claim
    /// only. Without one every match is pushed as the probe reports it, which reorders hits
    /// of DIFFERENT candidates within a peak only, and the stable grouping by candidate
    /// undoes that: a candidate is inside or in the pad for all its postings at one peak.
    per_peak: bool,
}

impl<S: Ms2Source + ?Sized> Clone for ProbeTask<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: Ms2Source + ?Sized> Copy for ProbeTask<'_, S> {}

#[allow(clippy::too_many_arguments)]
#[inline]
fn probe_peak_no_per_peak<I: BinnedProbe, F: FnMut(u32) -> bool>(
    ix: &mut I,
    q_mz: f64,
    bin: u32,
    hs: u32,
    inten: f32,
    obs_mz: f32,
    sim: Option<ScanIm<'_>>,
    j: usize,
    restrict: Option<&CandMask>,
    buckets: &mut BucketedHits,
    mut admits: F,
) {
    let mut him_opt: Option<u16> = if sim.is_none() { Some(0) } else { None };
    ix.probe_binned(q_mz, bin, |cid, _pmz, _pint, frag| {
        if restrict.is_some_and(|s| !s.contains(cid)) {
            return;
        }
        if !admits(cid) {
            return;
        }
        let im = *him_opt.get_or_insert_with(|| peak_hit_im(sim, j));
        buckets.push(
            cid,
            Hit {
                scan: hs,
                frag,
                inten,
                obs_mz,
                im,
            },
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn probe_scan_no_per_peak<I: BinnedProbe>(
    ix: &mut I,
    pks: ScanPeaks<'_>,
    setup: &[(f64, u32)],
    pre_bins: Option<&[u32]>,
    mass_off: &MassOffset,
    use_grid: bool,
    scalar_factor: f64,
    hs: u32,
    rt: f64,
    sim: Option<ScanIm<'_>>,
    gim: Option<ScanIm<'_>>,
    guard: Guard<'_>,
    restrict: Option<&CandMask>,
    buckets: &mut BucketedHits,
) {
    let n_peaks = pks.len();
    let pad = guard.pad;
    let has_pad = pad > 0.0;
    let mut g_idx = 0usize;
    macro_rules! for_each_peak {
        (|$j:ident, $q_mz:ident, $bin:ident| $body:block) => {
            if let Some(sb) = pre_bins {
                for $j in 0..n_peaks {
                    let mz = pks.mz($j) as f64;
                    let factor = if use_grid {
                        factor_at_cursor(mass_off, mz, &mut g_idx)
                    } else {
                        scalar_factor
                    };
                    let $q_mz = mz / factor;
                    let $bin = sb[$j];
                    $body
                }
            } else {
                for ($j, &($q_mz, $bin)) in setup.iter().enumerate() {
                    $body
                }
            }
        };
    }
    match (guard.win.bounds(), gim, has_pad) {
        (WindowBounds::D3(d3), _, false) => {
            for_each_peak!(|j, q_mz, bin| {
                probe_peak_no_per_peak(
                    ix,
                    q_mz,
                    bin,
                    hs,
                    pks.intensity(j),
                    pks.mz(j),
                    sim,
                    j,
                    restrict,
                    buckets,
                    |cid| {
                        let [rlo, rhi] = d3[cid as usize];
                        !(rt < rlo || rt > rhi)
                    },
                );
            });
        }
        (WindowBounds::D4(d4), None, false) => {
            for_each_peak!(|j, q_mz, bin| {
                probe_peak_no_per_peak(
                    ix,
                    q_mz,
                    bin,
                    hs,
                    pks.intensity(j),
                    pks.mz(j),
                    sim,
                    j,
                    restrict,
                    buckets,
                    |cid| {
                        let b = d4[cid as usize];
                        !(rt < b.rt_lo || rt > b.rt_hi)
                    },
                );
            });
        }
        (WindowBounds::D4(d4), Some(im_slice), false) => {
            for_each_peak!(|j, q_mz, bin| {
                let pim = im_slice.get(j);
                probe_peak_no_per_peak(
                    ix,
                    q_mz,
                    bin,
                    hs,
                    pks.intensity(j),
                    pks.mz(j),
                    sim,
                    j,
                    restrict,
                    buckets,
                    |cid| {
                        let b = d4[cid as usize];
                        !(rt < b.rt_lo || rt > b.rt_hi || pim < b.im_lo || pim > b.im_hi)
                    },
                );
            });
        }
        (WindowBounds::D3(d3), _, true) => {
            for_each_peak!(|j, q_mz, bin| {
                probe_peak_no_per_peak(
                    ix,
                    q_mz,
                    bin,
                    hs,
                    pks.intensity(j),
                    pks.mz(j),
                    sim,
                    j,
                    restrict,
                    buckets,
                    |cid| {
                        let [rlo, rhi] = d3[cid as usize];
                        !(rt < rlo - pad || rt > rhi + pad)
                    },
                );
            });
        }
        (WindowBounds::D4(d4), None, true) => {
            for_each_peak!(|j, q_mz, bin| {
                probe_peak_no_per_peak(
                    ix,
                    q_mz,
                    bin,
                    hs,
                    pks.intensity(j),
                    pks.mz(j),
                    sim,
                    j,
                    restrict,
                    buckets,
                    |cid| {
                        let b = d4[cid as usize];
                        !(rt < b.rt_lo - pad || rt > b.rt_hi + pad)
                    },
                );
            });
        }
        (WindowBounds::D4(d4), Some(im_slice), true) => {
            for_each_peak!(|j, q_mz, bin| {
                let pim = im_slice.get(j);
                probe_peak_no_per_peak(
                    ix,
                    q_mz,
                    bin,
                    hs,
                    pks.intensity(j),
                    pks.mz(j),
                    sim,
                    j,
                    restrict,
                    buckets,
                    |cid| {
                        let b = d4[cid as usize];
                        !(rt < b.rt_lo - pad
                            || rt > b.rt_hi + pad
                            || pim < b.im_lo
                            || pim > b.im_hi)
                    },
                );
            });
        }
    }
}

impl<S: Ms2Source + ?Sized> ProbeTask<'_, S> {
    /// Probe every peak of `self.ids` through `ix` and append admitted `(cid, hit)` pairs into
    /// `buckets` (`EI-18`, `EI-19`).
    #[allow(clippy::too_many_arguments)]
    fn run_into<I: BinnedProbe>(
        &self,
        ix: &mut I,
        buckets: &mut BucketedHits,
        claimants: &mut Vec<(u32, u16, f32)>,
        trace_only: &mut Vec<(u32, u16)>,
        setup: &mut Vec<(f64, u32)>,
        pre_bins: Option<&PrecomputedBins>,
        scan_slice_offset: usize,
    ) {
        let ProbeTask {
            ids,
            scans,
            guard,
            mass_off,
            cfg,
            restrict,
            bins,
            per_peak,
            ..
        } = *self;
        let use_grid = mass_off.grid_mz.len() >= 2;
        let scalar_factor = 1.0 + mass_off.scalar_ppm * 1e-6;
        for (i_in_ids, &si) in ids.iter().enumerate() {
            let raw_im = scans.im(si);
            let (gim, sim) = (guard.scan_im(raw_im), raw_im);
            let rt = scans.rt(si);
            let hs = si as u32;
            let pks = scans.peaks(si);
            let scan_pre_bins = pre_bins.map(|pb| pb.scan_bins(scan_slice_offset + i_in_ids));
            if scan_pre_bins.is_none() {
                setup.clear();
                let mut g_idx = 0usize;
                match pks {
                    ScanPeaks::AoS(ps) => {
                        setup.extend(ps.iter().map(|p| {
                            let mz = p.mz as f64;
                            let factor = if use_grid {
                                factor_at_cursor(mass_off, mz, &mut g_idx)
                            } else {
                                scalar_factor
                            };
                            let q = mz / factor;
                            (q, bins.bin(q) as u32)
                        }));
                    }
                    ScanPeaks::SoA { mz, .. } => {
                        setup.extend(mz.iter().map(|&m| {
                            let mzf = m as f64;
                            let factor = if use_grid {
                                factor_at_cursor(mass_off, mzf, &mut g_idx)
                            } else {
                                scalar_factor
                            };
                            let q = mzf / factor;
                            (q, bins.bin(q) as u32)
                        }));
                    }
                }
            }
            if !per_peak {
                probe_scan_no_per_peak(
                    ix,
                    pks,
                    setup,
                    scan_pre_bins,
                    mass_off,
                    use_grid,
                    scalar_factor,
                    hs,
                    rt,
                    sim,
                    gim,
                    guard,
                    restrict,
                    buckets,
                );
                continue;
            }
            let n_peaks = pks.len();
            let mut g_idx = 0usize;
            for j in 0..n_peaks {
                let (q_mz, bin) = match scan_pre_bins {
                    Some(sb) => {
                        let mz = pks.mz(j) as f64;
                        let factor = if use_grid {
                            factor_at_cursor(mass_off, mz, &mut g_idx)
                        } else {
                            scalar_factor
                        };
                        (mz / factor, sb[j])
                    }
                    None => setup[j],
                };
                let pim = gim.map(|v| v.get(j));
                let inten = pks.intensity(j);
                let obs_mz = pks.mz(j);
                claimants.clear();
                trace_only.clear();
                ix.probe_binned(q_mz, bin, |cid, _pmz, pint, frag| {
                    if restrict.is_some_and(|s| !s.contains(cid)) {
                        return;
                    }
                    match guard.classify(cid as usize, rt, pim) {
                        WindowHit::Reject => {}
                        WindowHit::Inside => claimants.push((cid, frag, pint)),
                        WindowHit::Pad => trace_only.push((cid, frag)),
                    }
                });
                if trace_only.is_empty() && claimants.is_empty() {
                    continue;
                }
                let him = peak_hit_im(sim, j);
                for &(cid, frag) in trace_only.iter() {
                    buckets.push(
                        cid,
                        Hit {
                            scan: hs,
                            frag,
                            inten,
                            obs_mz,
                            im: him,
                        },
                    );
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
                apply_claim(cfg.peak_claim, claimants, hit, |cid, h| {
                    buckets.push(cid, h);
                });
            }
        }
    }

    /// Probe every peak of the task's scans through `ix` and return the task's hits grouped
    /// by candidate (via the production [`BucketedHits`] path).
    #[cfg(test)]
    fn run<I: BinnedProbe>(&self, ix: &mut I) -> HitStore {
        let mut buckets = BucketedHits::new(self.lo, self.hi);
        let mut claimants: Vec<(u32, u16, f32)> = Vec::new();
        let mut trace_only: Vec<(u32, u16)> = Vec::new();
        let mut setup: Vec<(f64, u32)> = Vec::new();
        self.run_into(
            ix,
            &mut buckets,
            &mut claimants,
            &mut trace_only,
            &mut setup,
            None,
            0,
        );
        let parts = buckets.into_stores();
        if parts.is_empty() {
            return HitStore::default();
        }
        if parts.len() == 1 {
            return parts.into_iter().next().expect("single part");
        }
        let n_cands: usize = parts.iter().map(|p| p.cids.len()).sum();
        let n_hits: usize = parts.iter().map(|p| p.hits.len()).sum();
        let mut cids = Vec::with_capacity(n_cands);
        let mut offs = Vec::with_capacity(n_cands + 1);
        offs.push(0);
        let mut hits = Vec::with_capacity(n_hits);
        for p in parts {
            let base = hits.len();
            cids.extend_from_slice(&p.cids);
            offs.extend(p.offs[1..].iter().map(|&o| base + o));
            hits.extend_from_slice(&p.hits);
        }
        HitStore { cids, offs, hits }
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

#[cfg(test)]
impl TaskProbe<'_> {
    fn bins(&self) -> &LogBins {
        match self {
            TaskProbe::Local { bins, .. } => bins,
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
/// its windows ([`window_loads`]), in batch order, the matches it may hold at once, and how
/// many matches an estimated one is taken to collect ([`ScaleTracker`]).
#[derive(Clone, Copy)]
struct HitBudget<'a> {
    loads: &'a [f64],
    hits: f64,
    scale: f64,
}

/// The share of the hit budget a batch commits before its first store has shown how far its
/// estimate is off. A batch estimated within half its budget launches every thread's first
/// task under it, so only a large one starts slower, for the length of one task.
const HIT_GATE_START_SHARE: f64 = 0.25;

/// Which probing tasks of a batch may start under its hit budget: those whose expected
/// matches fit beside the stores that wait to be flushed (measured) and the tasks still
/// running (estimated, at the ratio the batch has shown so far). Without a budget every one.
struct HitGate {
    budget_bytes: f64,
    scale: f64,
    /// Estimated matches of the tasks released and not yet returned.
    released_est: f64,
    /// Bytes of the stores returned and not yet merged for their flush.
    held_bytes: usize,
    /// Estimated and collected matches of every task returned.
    seen_est: f64,
    seen_hits: f64,
}

impl HitGate {
    fn new(budget: Option<HitBudget<'_>>) -> Self {
        HitGate {
            budget_bytes: budget.map_or(f64::INFINITY, |b| b.hits * FOOTPRINT_HIT_BYTES),
            scale: budget.map_or(1.0, |b| b.scale),
            released_est: 0.0,
            held_bytes: 0,
            seen_est: 0.0,
            seen_hits: 0.0,
        }
    }

    fn allows(&self, est: f64) -> bool {
        let (ratio, share) = if self.seen_est > 0.0 {
            ((self.seen_hits / self.seen_est).max(self.scale), 1.0)
        } else {
            (self.scale, HIT_GATE_START_SHARE)
        };
        let running = (self.released_est + est) * ratio * FOOTPRINT_HIT_BYTES;
        self.held_bytes as f64 + running <= share * self.budget_bytes
    }

    fn returned(&mut self, est: f64, hits: usize, bytes: usize) {
        self.released_est -= est;
        self.held_bytes += bytes;
        self.seen_est += est;
        self.seen_hits += hits as f64;
    }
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
/// Under a hit budget ([`HitBudget`]) a task starts only while the matches held and expected
/// fit it ([`HitGate`]), except the tasks of the next unit to flush, which always may: the
/// flush waits for them. A batch estimated past the budget is cut further, each sub-range
/// into pieces. A piece that does not close its sub-range flushes full batches of
/// [`CAND_CHUNK`] only, so the flush calls, and with them every byte of every table, are
/// those of the uncut batch (docs/09_extract.md, "Bounded hit memory").
///
/// Returns true when `flush` asked to stop (the chromatogram writer went away), and the
/// call's [`HitBacklog`].
#[allow(clippy::too_many_arguments)]
fn accumulate_groups<S: Ms2Source + ?Sized>(
    probe: TaskProbe<'_>,
    sibling_bands: usize,
    groups: &[WinGroup],
    scans: &S,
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
    // Only a batch estimated past the hit budget (`extract.hit_budget_gib`) is cut further;
    // every other batch is planned exactly as without one. In estimated matches.
    let over = budget
        .map(|b| b.hits / b.scale)
        .filter(|&h| budget.is_some_and(|b| b.loads.iter().sum::<f64>() > h));
    // The flush units: the sub-ranges, each cut under the budget into pieces of about
    // `budget / (2 * threads)` estimated matches, so the budget still holds about two tasks
    // a thread. A per-peak claim is never cut (see `width`). `(lo, hi, last)`: `last` closes
    // its sub-range.
    let piece_hits = over.map(|h| (h / (2 * threads) as f64).max(1.0));
    let mut units: Vec<(u32, u32, bool)> = Vec::with_capacity(n_sub);
    for k in 0..n_sub {
        let (s, e) = sub_bounds(k);
        let pieces = match (over, piece_hits) {
            (Some(h), Some(ph)) if !per_peak => {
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
                let span = (e - s).max(1) as u64;
                let raw_pieces = ((sub_est / ph).ceil() as u64).clamp(1, span);
                let max_by_chunk = span.div_ceil(CAND_CHUNK as u64).max(1);
                let chunk_est = sub_est / max_by_chunk as f64;
                // Whole chunks spare re-walking the peaks, but only while a budget of them
                // still keeps every thread busy.
                if chunk_est <= h / threads as f64 {
                    raw_pieces.min(max_by_chunk)
                } else {
                    raw_pieces
                }
            }
            _ => 1,
        };
        let cut = |p: u64| (s as u64 + (e - s) as u64 * p / pieces) as u32;
        for p in 0..pieces {
            units.push((cut(p), cut(p + 1), p + 1 == pieces));
        }
    }
    // Recall-safe observed 1/K0 bounds per group (computed only when IM gate is active).
    let use_slot_im = guard.im_gate && guard.win.has_im();
    let group_slot_im: Vec<Option<(f64, f64)>> = groups
        .iter()
        .map(|g| {
            if use_slot_im {
                observed_slot_im(scans, &g.scans)
            } else {
                None
            }
        })
        .collect();
    // Slot key: `(lo, hi, observed_slot_im_bits)`. Unshared slots (`slot_users[slot] == 1`)
    // skip `Mutex`/`Arc` and stream adaptive RT slabs (`EI-08`); shared slots keep an `Arc`
    // built once via `build_for_windows`.
    type SlotKey = (u32, u32, Option<(u64, u64)>);
    let mut tasks: Vec<(usize, usize, u32, u32, usize)> = Vec::new();
    let mut task_est: Vec<f64> = Vec::new();
    let mut slot_ranges: Vec<SlotKey> = Vec::new();
    let mut slot_users: Vec<usize> = Vec::new();
    let mut expected: Vec<usize> = vec![0; units.len()];
    for (u, exp) in expected.iter_mut().enumerate() {
        let (s, e, _) = units[u];
        let first_slot = slot_ranges.len();
        for (gi, g) in groups.iter().enumerate() {
            let (lo, hi) = (g.lo_cid.max(s), g.hi_cid.min(e));
            if hi > lo {
                let im_bits = group_slot_im[gi].map(|(a, b)| (a.to_bits(), b.to_bits()));
                let key = (lo, hi, im_bits);
                let slot = match slot_ranges[first_slot..].iter().position(|&r| r == key) {
                    Some(i) => first_slot + i,
                    None => {
                        slot_ranges.push(key);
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
    let mut shared_slot_idx: Vec<Option<usize>> = vec![None; slot_users.len()];
    let mut shared_inits: Vec<usize> = Vec::new();
    for (slot, &users) in slot_users.iter().enumerate() {
        if users > 1 {
            shared_slot_idx[slot] = Some(shared_inits.len());
            shared_inits.push(users);
        }
    }
    if let Some(h) = over {
        info!(
            estimated_hits = task_est.iter().sum::<f64>().round() as u64,
            budget_hits = h.round() as u64,
            sub_ranges = n_sub,
            pieces = units.len(),
            "extract: batch cut to the hit budget"
        );
    }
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
    // Conditional bin-only hoisting (`EI-19`): only when a group has `>= 16` tasks AND at most
    // `8_000_000` peaks (capping side memory at <= 32 MB/group).
    let mut group_task_count = vec![0usize; groups.len()];
    for &(_, gi, _, _, _) in &tasks {
        group_task_count[gi] += 1;
    }
    let pre_bins_by_group: Vec<Option<PrecomputedBins>> = match probe {
        TaskProbe::Local { bins, .. } => (0..groups.len())
            .map(|gi| {
                if group_task_count[gi] < 16 {
                    return None;
                }
                let total_peaks: usize = groups[gi]
                    .scans
                    .iter()
                    .map(|&si| scans.peaks(si).len())
                    .sum();
                if total_peaks == 0 || total_peaks > 8_000_000 {
                    return None;
                }
                Some(PrecomputedBins::build(
                    &groups[gi].scans,
                    scans,
                    mass_off,
                    bins,
                ))
            })
            .collect(),
        #[cfg(test)]
        TaskProbe::Global(_) => (0..groups.len()).map(|_| None).collect(),
    };
    let pre_bins_by_group = &pre_bins_by_group;
    let waiting = std::sync::atomic::AtomicUsize::new(0);
    let waiting_max = std::sync::atomic::AtomicUsize::new(0);
    let largest_store = std::sync::atomic::AtomicUsize::new(0);
    let (waiting, waiting_max, largest_store) = (&waiting, &waiting_max, &largest_store);
    let stopped = {
        let is_local = matches!(probe, TaskProbe::Local { .. });
        let build_slot = |gi: usize, lo: u32, hi: u32| -> std::sync::Arc<LocalIndex> {
            match probe {
                TaskProbe::Local {
                    lib,
                    bins,
                    tol_ppm,
                    stats,
                } => {
                    let spec = LocalIndexSpec {
                        lib,
                        bins,
                        tol_ppm,
                        cand_lo: lo,
                        cand_hi: hi,
                        with_intensity: per_peak,
                    };
                    let filter = LocalWindowFilter {
                        windows: guard.win,
                        im_gate: guard.im_gate,
                        pad: guard.pad,
                        slot_im: group_slot_im[gi],
                    };
                    let restrict_keep = |c: u32| restrict.is_none_or(|m| m.contains(c));
                    let ix = std::sync::Arc::new(LocalIndex::build_for_windows(
                        spec,
                        &filter,
                        None,
                        restrict_keep,
                    ));
                    stats.record(&ix);
                    ix
                }
                #[cfg(test)]
                TaskProbe::Global(_) => unreachable!("BuildSlot is only spawned for Local probes"),
            }
        };
        let probe_range = |gi: usize,
                           lo: u32,
                           hi: u32,
                           shared_ix: Option<std::sync::Arc<LocalIndex>>|
         -> Vec<HitStore> {
            match probe {
                TaskProbe::Local {
                    lib,
                    bins,
                    tol_ppm,
                    stats,
                } => {
                    use std::sync::atomic::Ordering::Relaxed;
                    let spec = LocalIndexSpec {
                        lib,
                        bins,
                        tol_ppm,
                        cand_lo: lo,
                        cand_hi: hi,
                        with_intensity: per_peak,
                    };
                    let filter = LocalWindowFilter {
                        windows: guard.win,
                        im_gate: guard.im_gate,
                        pad: guard.pad,
                        slot_im: group_slot_im[gi],
                    };
                    let restrict_keep = |c: u32| restrict.is_none_or(|m| m.contains(c));
                    // `restrict` is already enforced by `build_for_windows` /
                    // `for_each_rt_slab_for_windows`, so `ProbeTask` skips checking it per hit.
                    let task = ProbeTask {
                        ids: &groups[gi].scans,
                        scans,
                        guard,
                        mass_off,
                        cfg,
                        restrict: None,
                        bins,
                        #[cfg(test)]
                        lo,
                        #[cfg(test)]
                        hi,
                        per_peak,
                    };
                    let pre_bins = pre_bins_by_group[gi].as_ref();
                    let mut buckets = BucketedHits::new(lo, hi);
                    let mut claimants: Vec<(u32, u16, f32)> = Vec::new();
                    let mut trace_only: Vec<(u32, u16)> = Vec::new();
                    let mut setup: Vec<(f64, u32)> = Vec::new();
                    match shared_ix {
                        None => {
                            let slabs = plan_rt_slabs(task.ids, scans, lo, hi, &filter, restrict);
                            if slabs.len() > 1 {
                                let rt_slabs: Vec<(f64, f64)> =
                                    slabs.iter().map(|&(_, r)| r).collect();
                                let mut max_bytes = 0usize;
                                let mut max_postings = 0u64;
                                LocalIndex::for_each_rt_slab_for_windows(
                                    spec,
                                    &rt_slabs,
                                    &filter,
                                    restrict_keep,
                                    |s, ix| {
                                        max_bytes = max_bytes.max(ix.heap_bytes());
                                        max_postings = max_postings.max(ix.len() as u64);
                                        let slab_range = slabs[s].0.clone();
                                        let slab_off = slab_range.start;
                                        let sub_task = ProbeTask {
                                            ids: &task.ids[slab_range],
                                            ..task
                                        };
                                        sub_task.run_into(
                                            &mut &ix,
                                            &mut buckets,
                                            &mut claimants,
                                            &mut trace_only,
                                            &mut setup,
                                            pre_bins,
                                            slab_off,
                                        );
                                    },
                                );
                                stats.builds.fetch_add(1, Relaxed);
                                stats.postings.fetch_add(max_postings, Relaxed);
                                stats.largest_bytes.fetch_max(max_bytes, Relaxed);
                            } else {
                                let ix = LocalIndex::build_for_windows(
                                    spec,
                                    &filter,
                                    None,
                                    restrict_keep,
                                );
                                stats.record(&ix);
                                task.run_into(
                                    &mut &ix,
                                    &mut buckets,
                                    &mut claimants,
                                    &mut trace_only,
                                    &mut setup,
                                    pre_bins,
                                    0,
                                );
                            }
                            stats.tasks.fetch_add(1, Relaxed);
                        }
                        Some(ix) => {
                            stats.tasks.fetch_add(1, Relaxed);
                            task.run_into(
                                &mut &*ix,
                                &mut buckets,
                                &mut claimants,
                                &mut trace_only,
                                &mut setup,
                                pre_bins,
                                0,
                            );
                        }
                    }
                    let parts = buckets.into_stores();
                    let n_hits: u64 = parts.iter().map(|s| s.hits.len() as u64).sum();
                    stats.hits.fetch_add(n_hits, Relaxed);
                    parts
                }
                #[cfg(test)]
                TaskProbe::Global(idx) => {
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
                    vec![task.run(&mut NarrowedProbe {
                        idx,
                        nw: idx.window_narrow(lo, hi),
                    })]
                }
            }
        };
        let build_slot = &build_slot;
        let probe_range = &probe_range;
        let shared_slot_idx = &shared_slot_idx;
        let shared_inits = &shared_inits;
        enum TaskMsg {
            /// Task index, and its window's matches in its sub-range.
            Store(usize, Vec<HitStore>),
            SlotReady(usize, std::sync::Arc<LocalIndex>),
            Panicked,
        }
        enum SlotState {
            Unbuilt,
            Building,
            Ready(std::sync::Arc<LocalIndex>),
            Done,
        }
        let in_flight_cap = threads.max(1);
        let outstanding_cap = (2 * threads).max(2);
        let n = tasks.len();
        let (tasks, task_est, units, expected) = (&tasks, &task_est, &units, &expected);
        // Bounded to `in_flight_cap`: every spawned job sends at most one message and
        // `in_flight < in_flight_cap` gates spawning, so `tx.send(...)` never blocks.
        let (tx, rx) = std::sync::mpsc::sync_channel::<TaskMsg>(in_flight_cap);
        rayon::scope(move |sc| {
            // Stores wait here, keyed by `(unit, window)`, until their whole unit has
            // reported. `next_u` is the lowest unit not yet flushed, so the map's first keys
            // are always that unit's.
            let mut pending: std::collections::BTreeMap<(usize, usize), Vec<HitStore>> =
                std::collections::BTreeMap::new();
            let mut arrived: Vec<usize> = vec![0; units.len()];
            let mut next_u = 0usize;
            let mut gate = HitGate::new(budget);
            let mut slot_state: Vec<SlotState> =
                shared_inits.iter().map(|_| SlotState::Unbuilt).collect();
            let mut waiters: Vec<Vec<usize>> = vec![Vec::new(); shared_inits.len()];
            let mut remaining_users: Vec<usize> = shared_inits.clone();
            let mut ready_queue: std::collections::VecDeque<usize> =
                std::collections::VecDeque::new();
            let mut in_flight = 0usize;
            let mut queued_waiting = 0usize;
            let mut cursor = 0usize;
            let mut stores_received = 0usize;
            let spawn_probe = |ti: usize, ix: Option<std::sync::Arc<LocalIndex>>| {
                let tx = tx.clone();
                let (_, gi, lo, hi, _) = tasks[ti];
                sc.spawn(move |_| {
                    use std::sync::atomic::Ordering::Relaxed;
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        probe_range(gi, lo, hi, ix)
                    }));
                    match r {
                        Ok(parts) => {
                            let b: usize = parts.iter().map(HitStore::capacity_bytes).sum();
                            largest_store.fetch_max(b, Relaxed);
                            waiting_max.fetch_max(waiting.fetch_add(b, Relaxed) + b, Relaxed);
                            let _ = tx.send(TaskMsg::Store(ti, parts));
                        }
                        Err(e) => {
                            let _ = tx.send(TaskMsg::Panicked);
                            std::panic::resume_unwind(e);
                        }
                    }
                });
            };
            let release = |cur_next_u: usize,
                           pending_len: usize,
                           gate: &mut HitGate,
                           in_flight: &mut usize,
                           cursor: &mut usize,
                           queued_waiting: &mut usize,
                           slot_state: &mut [SlotState],
                           waiters: &mut [Vec<usize>],
                           ready_queue: &mut std::collections::VecDeque<usize>,
                           remaining_users: &mut [usize]| {
                while *in_flight < in_flight_cap {
                    let Some(ti) = ready_queue.pop_front() else {
                        break;
                    };
                    *queued_waiting -= 1;
                    let si = shared_slot_idx[tasks[ti].4].expect("ready_queue holds shared slots");
                    let arc = match &slot_state[si] {
                        SlotState::Ready(a) => std::sync::Arc::clone(a),
                        _ => unreachable!("ready_queue task slot must be Ready"),
                    };
                    remaining_users[si] -= 1;
                    if remaining_users[si] == 0 {
                        slot_state[si] = SlotState::Done;
                    }
                    spawn_probe(ti, Some(arc));
                    *in_flight += 1;
                }
                while *cursor < n && *in_flight < in_flight_cap {
                    let ti = *cursor;
                    let (u, gi, lo, hi, slot) = tasks[ti];
                    // The first two always hold for some task when nothing runs, whatever
                    // the budget, so the batch cannot stall.
                    let allow = (*in_flight == 0 && ready_queue.is_empty())
                        || u <= cur_next_u
                        || ((*in_flight + pending_len + *queued_waiting) < outstanding_cap
                            && gate.allows(task_est[ti]));
                    if !allow {
                        break;
                    }
                    *cursor += 1;
                    gate.released_est += task_est[ti];
                    if is_local {
                        if let Some(si) = shared_slot_idx[slot] {
                            match &slot_state[si] {
                                SlotState::Unbuilt => {
                                    slot_state[si] = SlotState::Building;
                                    waiters[si].push(ti);
                                    *queued_waiting += 1;
                                    let tx = tx.clone();
                                    sc.spawn(move |_| {
                                        let r = std::panic::catch_unwind(
                                            std::panic::AssertUnwindSafe(|| build_slot(gi, lo, hi)),
                                        );
                                        match r {
                                            Ok(ix) => {
                                                let _ = tx.send(TaskMsg::SlotReady(si, ix));
                                            }
                                            Err(e) => {
                                                let _ = tx.send(TaskMsg::Panicked);
                                                std::panic::resume_unwind(e);
                                            }
                                        }
                                    });
                                    *in_flight += 1;
                                }
                                SlotState::Building => {
                                    waiters[si].push(ti);
                                    *queued_waiting += 1;
                                }
                                SlotState::Ready(a) => {
                                    let arc = std::sync::Arc::clone(a);
                                    remaining_users[si] -= 1;
                                    if remaining_users[si] == 0 {
                                        slot_state[si] = SlotState::Done;
                                    }
                                    spawn_probe(ti, Some(arc));
                                    *in_flight += 1;
                                }
                                SlotState::Done => {
                                    unreachable!("shared slot Done before last user")
                                }
                            }
                            continue;
                        }
                    }
                    spawn_probe(ti, None);
                    *in_flight += 1;
                }
            };
            loop {
                release(
                    next_u,
                    pending.len(),
                    &mut gate,
                    &mut in_flight,
                    &mut cursor,
                    &mut queued_waiting,
                    &mut slot_state,
                    &mut waiters,
                    &mut ready_queue,
                    &mut remaining_users,
                );
                // One unit a turn, so its bytes are given to new tasks before the next flush.
                if next_u < units.len() && arrived[next_u] == expected[next_u] {
                    let mut runs = std::mem::take(&mut acc.runs);
                    for _ in 0..expected[next_u] {
                        let (key, parts) = pending.pop_first().expect("the unit is complete");
                        debug_assert_eq!(key.0, next_u);
                        let b: usize = parts.iter().map(HitStore::capacity_bytes).sum();
                        waiting.fetch_sub(b, std::sync::atomic::Ordering::Relaxed);
                        gate.held_bytes -= b;
                        // One run per window, appended in window order, after whatever
                        // earlier windows already left in the accumulator.
                        runs.push(HitRun::new(parts));
                    }
                    // Everything this unit owns is final, except what a later batch can
                    // still reach. A piece that does not close its sub-range flushes
                    // full batches only, so the batches are the sub-range's.
                    let (_, hi, last) = units[next_u];
                    let stop = flush_below(
                        &mut runs,
                        hi.min(bound),
                        CAND_CHUNK,
                        !last,
                        true,
                        chunk,
                        flush,
                    );
                    acc.runs = runs;
                    if stop {
                        // Nothing reads the rest: the tasks still running end unheard.
                        return true;
                    }
                    acc.compact();
                    next_u += 1;
                    continue;
                }
                if stores_received == n {
                    debug_assert!(pending.is_empty() && next_u == units.len());
                    return false;
                }
                match recv_participating(&rx) {
                    TaskMsg::Panicked => panic!("a probing task panicked"),
                    TaskMsg::SlotReady(si, arc) => {
                        in_flight -= 1;
                        slot_state[si] = SlotState::Ready(arc);
                        ready_queue.extend(waiters[si].drain(..));
                    }
                    TaskMsg::Store(ti, parts) => {
                        in_flight -= 1;
                        stores_received += 1;
                        let (u, gi, ..) = tasks[ti];
                        arrived[u] += 1;
                        gate.returned(
                            task_est[ti],
                            parts.iter().map(|p| p.hits.len()).sum(),
                            parts.iter().map(HitStore::capacity_bytes).sum(),
                        );
                        pending.insert((u, gi), parts);
                    }
                }
            }
        })
    };
    use std::sync::atomic::Ordering::Relaxed;
    debug_assert!(
        stopped || waiting.load(Relaxed) == 0,
        "every store was merged"
    );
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
fn extract_twopass_windows<S: Ms2Source + ?Sized, M: Ms1View + Sync + ?Sized>(
    idx: Option<&FragIndex>,
    lib: &Library,
    scans: &S,
    groups: &[WinGroup],
    guard: Guard<'_>,
    rt_cal: &[f64],
    ms1_scans: &M,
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
    let demix_mode = matches!(cfg.peak_claim, PeakClaim::CoelutionDemix);
    let shadow_mode = matches!(cfg.peak_claim, PeakClaim::CoelutionShadow);
    let multicue = matches!(cfg.peak_claim, PeakClaim::CoelutionMultiCue);
    let skip_pass1 = reassign && (demix_mode || shadow_mode);
    let use_grid = mass_off.grid_mz.len() >= 2;
    let scalar_factor = 1.0 + mass_off.scalar_ppm * 1e-6;
    let em_iters = if multicue {
        cfg.claim_cues.apportion_em_iters
    } else {
        0
    };
    let demix_stride = cfg.demix_scan_stride.max(1);
    let pack_key = |cid: u32, rt_id: u32| (u64::from(cid) << 32) | u64::from(rt_id);

    type Part = (Vec<(u32, Vec<Hit>)>, Vec<(u32, Contested)>);
    let partials: Vec<Part> = groups
        .par_iter()
        .map(|g| {
            let (ids, lo, hi) = (&g.scans, g.lo_cid, g.hi_cid);
            let mut claimants: Vec<(u32, u16, f32)> = Vec::new();
            let mut weights: Vec<f32> = Vec::new();
            let mut nw = idx.map(|i| i.window_narrow(lo, hi));
            let mut rt_id_of: FastMap<u64, u32> = FastMap::default();
            let mut scan_rt_id: Vec<u32> = Vec::with_capacity(ids.len());
            for &si in ids {
                let rtb = scans.rt(si).to_bits();
                let next_id = rt_id_of.len() as u32;
                let id = *rt_id_of.entry(rtb).or_insert(next_id);
                scan_rt_id.push(id);
            }
            drop(rt_id_of);
            // PASS 1: base accumulation (full peak intensity) for elution profiles.
            // Skipped entirely for reassigning Demix/Shadow; writes directly into flat `profile`
            // (zero `acc1`) when `reassign == true` for co-elution modes (`EI-25`).
            let mut acc1: FastMap<u32, Vec<Hit>> = FastMap::default();
            let mut profile: FastMap<u64, f32> = FastMap::default();
            if !skip_pass1 {
                for (i_in_ids, &si) in ids.iter().enumerate() {
                    let sim = scans.im(si);
                    let gim = guard.scan_im(sim);
                    let rt = scans.rt(si);
                    let rt_id = scan_rt_id[i_in_ids];
                    let pks = scans.peaks(si);
                    let hs = si as u32;
                    let mut g_idx = 0usize;
                    for j in 0..pks.len() {
                        let pim = gim.map(|v| v.get(j));
                        let inten = pks.intensity(j);
                        let obs_mz = pks.mz(j);
                        let obs_mz_f64 = obs_mz as f64;
                        let factor = if use_grid {
                            factor_at_cursor(mass_off, obs_mz_f64, &mut g_idx)
                        } else {
                            scalar_factor
                        };
                        let q_mz = obs_mz_f64 / factor;
                        claimants.clear();
                        {
                            let mut push = |cid: u32, frag: u16, pi: f32| {
                                if guard.claims(restrict, cid, rt, pim) {
                                    claimants.push((cid, frag, pi));
                                }
                            };
                            pr.probe(nw.as_mut(), q_mz, lo, hi, &mut push);
                        }
                        if claimants.is_empty() {
                            continue;
                        }
                        if reassign {
                            for &(cid, _, _) in &claimants {
                                *profile.entry(pack_key(cid, rt_id)).or_insert(0.0) += inten;
                            }
                        } else {
                            let him = peak_hit_im(sim, j);
                            let need_prof = !(demix_mode || shadow_mode);
                            for &(cid, frag, _) in &claimants {
                                if need_prof {
                                    *profile.entry(pack_key(cid, rt_id)).or_insert(0.0) += inten;
                                }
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
                }
                if !(demix_mode || shadow_mode) && em_iters > 0 {
                    let mut next_profile: FastMap<u64, f32> = FastMap::default();
                    for _ in 0..em_iters {
                        next_profile.clear();
                        for (i_in_ids, &si) in ids.iter().enumerate() {
                            let gim = guard.scan_im(scans.im(si));
                            let rt = scans.rt(si);
                            let rt_id = scan_rt_id[i_in_ids];
                            let pks = scans.peaks(si);
                            let mut g_idx = 0usize;
                            for j in 0..pks.len() {
                                let pim = gim.map(|v| v.get(j));
                                let inten = pks.intensity(j);
                                let obs_mz = pks.mz(j) as f64;
                                let factor = if use_grid {
                                    factor_at_cursor(mass_off, obs_mz, &mut g_idx)
                                } else {
                                    scalar_factor
                                };
                                let q_mz = obs_mz / factor;
                                claimants.clear();
                                {
                                    let mut push = |cid: u32, frag: u16, pi: f32| {
                                        if guard.claims(restrict, cid, rt, pim) {
                                            claimants.push((cid, frag, pi));
                                        }
                                    };
                                    pr.probe(nw.as_mut(), q_mz, lo, hi, &mut push);
                                }
                                if claimants.is_empty() {
                                    continue;
                                }
                                weights.clear();
                                weights.extend(claimants.iter().map(|&(cid, frag, _)| {
                                    let h =
                                        profile.get(&pack_key(cid, rt_id)).copied().unwrap_or(0.0);
                                    if h > 0.0 {
                                        h * claim_cue_multiplier(
                                            cfg, lib, cid, frag, obs_mz, rt, rt_cal, ms1_scans,
                                            ms1_rts,
                                        )
                                    } else {
                                        h
                                    }
                                }));
                                let sum_w: f32 = weights.iter().copied().sum();
                                for (i, &(cid, _, _)) in claimants.iter().enumerate() {
                                    let share = if sum_w > 0.0 {
                                        inten * (weights[i] / sum_w)
                                    } else {
                                        inten / claimants.len() as f32
                                    };
                                    *next_profile.entry(pack_key(cid, rt_id)).or_insert(0.0) +=
                                        share;
                                }
                            }
                        }
                        std::mem::swap(&mut profile, &mut next_profile);
                    }
                }
            }
            // PASS 2: arbitrate each shared peak by which claimant is most eluting.
            let mut acc2: FastMap<u32, Vec<Hit>> = FastMap::default();
            let mut contested: FastMap<u32, Contested> = FastMap::default();
            let mut demix_abund: FastMap<u32, f64> = FastMap::default();
            let mut demix_scratch = crate::solve::NnlsScratch::new();
            let mut demix_ctr = 0usize;
            let mut cand_set: FastSet<u32> = FastSet::default();
            let mut cols: Vec<u32> = Vec::new();
            let mut col_of: FastMap<u32, usize> = FastMap::default();
            let mut amat: Vec<f64> = Vec::new();
            let mut yv: Vec<f64> = Vec::new();
            let mut prow_meta: Vec<(f32, f32, u16, usize, usize)> = Vec::new();
            let mut prow_claimants: Vec<(u32, u16, f32)> = Vec::new();
            let mut uniq_buf: Vec<(u32, f64)> = Vec::new();
            let mut a_p_map: FastMap<u32, f64> = FastMap::default();
            let mut cl_contrib: Vec<f64> = Vec::new();
            for (i_in_ids, &si) in ids.iter().enumerate() {
                let sim = scans.im(si);
                let gim = guard.scan_im(sim);
                let rt = scans.rt(si);
                let rt_id = scan_rt_id[i_in_ids];
                let pks = scans.peaks(si);
                let hs = si as u32;
                let mut g_idx = 0usize;
                if demix_mode {
                    cand_set.clear();
                    prow_meta.clear();
                    prow_claimants.clear();
                    for j in 0..pks.len() {
                        let pim = gim.map(|v| v.get(j));
                        let pk_mz = pks.mz(j);
                        let pk_int = pks.intensity(j);
                        let obs_mz = pk_mz as f64;
                        let factor = if use_grid {
                            factor_at_cursor(mass_off, obs_mz, &mut g_idx)
                        } else {
                            scalar_factor
                        };
                        let q_mz = obs_mz / factor;
                        claimants.clear();
                        {
                            let mut push = |cid: u32, frag: u16, pi: f32| {
                                if guard.claims(restrict, cid, rt, pim) {
                                    claimants.push((cid, frag, pi));
                                }
                            };
                            pr.probe(nw.as_mut(), q_mz, lo, hi, &mut push);
                        }
                        if claimants.is_empty() {
                            continue;
                        }
                        let him = peak_hit_im(sim, j);
                        for &(cid, _, _) in &claimants {
                            if cand_set.len() < cfg.demix_max_candidates || cand_set.contains(&cid)
                            {
                                cand_set.insert(cid);
                            }
                        }
                        let start = prow_claimants.len();
                        prow_claimants.extend_from_slice(&claimants);
                        let end = prow_claimants.len();
                        prow_meta.push((pk_int, pk_mz, him, start, end));
                    }
                    if prow_meta.is_empty() {
                        continue;
                    }
                    let new_cand = cand_set.iter().any(|c| !demix_abund.contains_key(c));
                    if demix_abund.is_empty() || demix_ctr.is_multiple_of(demix_stride) || new_cand
                    {
                        cols.clear();
                        cols.extend(cand_set.iter().copied());
                        cols.sort_unstable();
                        let n = cols.len();
                        col_of.clear();
                        for (i, &c) in cols.iter().enumerate() {
                            col_of.insert(c, i);
                        }
                        let m = prow_meta.len();
                        amat.clear();
                        amat.resize(m * n, 0.0);
                        yv.clear();
                        yv.resize(m, 0.0);
                        for (r, &(obs, _, _, start, end)) in prow_meta.iter().enumerate() {
                            yv[r] = obs as f64;
                            let row_base = r * n;
                            for &(cid, _, pi) in &prow_claimants[start..end] {
                                let Some(&col) = col_of.get(&cid) else {
                                    continue;
                                };
                                let cell = &mut amat[row_base + col];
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
                    for &(obs, obs_mz, him, start, end) in &prow_meta {
                        let cl = &prow_claimants[start..end];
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
                                obs as f64 * (bd / denom)
                            } else {
                                obs as f64 / cl.len() as f64
                            };
                            let e = contested.entry(cid).or_default();
                            e.apportioned += share;
                            if cid == winner {
                                e.won += obs as f64;
                                e.n_won += 1;
                            } else {
                                e.lost += obs as f64;
                                e.n_lost += 1;
                            }
                            if reassign {
                                acc2.entry(cid).or_default().push(Hit {
                                    scan: hs,
                                    frag,
                                    inten: share as f32,
                                    obs_mz,
                                    im: him,
                                });
                            }
                        }
                    }
                    continue;
                }
                if shadow_mode {
                    prow_meta.clear();
                    prow_claimants.clear();
                    for j in 0..pks.len() {
                        let pim = gim.map(|v| v.get(j));
                        let pk_mz = pks.mz(j);
                        let pk_int = pks.intensity(j);
                        let obs_mz = pk_mz as f64;
                        let factor = if use_grid {
                            factor_at_cursor(mass_off, obs_mz, &mut g_idx)
                        } else {
                            scalar_factor
                        };
                        let q_mz = obs_mz / factor;
                        claimants.clear();
                        {
                            let mut push = |cid: u32, frag: u16, pi: f32| {
                                if guard.claims(restrict, cid, rt, pim) {
                                    claimants.push((cid, frag, pi));
                                }
                            };
                            pr.probe(nw.as_mut(), q_mz, lo, hi, &mut push);
                        }
                        if claimants.is_empty() {
                            continue;
                        }
                        let him = peak_hit_im(sim, j);
                        let start = prow_claimants.len();
                        prow_claimants.extend_from_slice(&claimants);
                        let end = prow_claimants.len();
                        prow_meta.push((pk_int, pk_mz, him, start, end));
                    }
                    if prow_meta.is_empty() {
                        continue;
                    }
                    uniq_buf.clear();
                    for &(obs, _, _, start, end) in &prow_meta {
                        if end - start == 1 {
                            let (cid, _, pi) = prow_claimants[start];
                            if pi > 0.0 {
                                uniq_buf.push((cid, obs as f64 / pi as f64));
                            }
                        }
                    }
                    uniq_buf.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
                    a_p_map.clear();
                    let mut s = 0usize;
                    while s < uniq_buf.len() {
                        let cid = uniq_buf[s].0;
                        let mut e = s + 1;
                        while e < uniq_buf.len() && uniq_buf[e].0 == cid {
                            e += 1;
                        }
                        a_p_map.insert(cid, uniq_buf[s + (e - s) / 2].1);
                        s = e;
                    }
                    for &(obs, obs_mz, him, start, end) in &prow_meta {
                        let cl = &prow_claimants[start..end];
                        cl_contrib.clear();
                        cl_contrib.extend(cl.iter().map(|&(pj, _, pij)| {
                            a_p_map.get(&pj).copied().unwrap_or(0.0) * pij as f64
                        }));
                        for &(cid, frag, _) in cl {
                            let mut sub = 0.0f64;
                            for (k, &(pj, _, _)) in cl.iter().enumerate() {
                                if pj != cid {
                                    sub += cl_contrib[k];
                                }
                            }
                            let cleaned = (obs as f64 - sub).max(0.0);
                            let e = contested.entry(cid).or_default();
                            e.apportioned += cleaned;
                            if cleaned >= 0.5 * obs as f64 {
                                e.won += obs as f64;
                                e.n_won += 1;
                            } else {
                                e.lost += obs as f64;
                                e.n_lost += 1;
                            }
                            if reassign {
                                acc2.entry(cid).or_default().push(Hit {
                                    scan: hs,
                                    frag,
                                    inten: cleaned as f32,
                                    obs_mz,
                                    im: him,
                                });
                            }
                        }
                    }
                    continue;
                }
                for j in 0..pks.len() {
                    let pim = gim.map(|v| v.get(j));
                    let inten = pks.intensity(j);
                    let hit_mz = pks.mz(j);
                    let obs_mz = hit_mz as f64;
                    let factor = if use_grid {
                        factor_at_cursor(mass_off, obs_mz, &mut g_idx)
                    } else {
                        scalar_factor
                    };
                    let q_mz = obs_mz / factor;
                    claimants.clear();
                    {
                        let mut push = |cid: u32, frag: u16, pi: f32| {
                            if guard.claims(restrict, cid, rt, pim) {
                                claimants.push((cid, frag, pi));
                            }
                        };
                        pr.probe(nw.as_mut(), q_mz, lo, hi, &mut push);
                    }
                    if claimants.is_empty() {
                        continue;
                    }
                    let him = peak_hit_im(sim, j);
                    weights.clear();
                    weights.extend(claimants.iter().map(|&(cid, frag, _pi)| {
                        let h = profile.get(&pack_key(cid, rt_id)).copied().unwrap_or(0.0);
                        if multicue && h > 0.0 {
                            h * claim_cue_multiplier(
                                cfg, lib, cid, frag, obs_mz, rt, rt_cal, ms1_scans, ms1_rts,
                            )
                        } else {
                            h
                        }
                    }));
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
            match acc.entry(cid) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(hits);
                }
                std::collections::hash_map::Entry::Occupied(mut o) => {
                    o.get_mut().extend(hits);
                }
            }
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

enum PreloopMs2<'a> {
    Lent(Ms2View<'a>),
    FullRun(Ms2Run),
    Catalog(Ms2Catalog),
}

/// Open/decode the spectra the caller did not lend (`SharedScans` or `SharedRuns`).
/// Empty lent buffers never suppress reading the named artifact path (preserving exact
/// warning semantics), and `runs.ms1` works independently of `runs.ms2`.
fn open_spectra<'a>(
    p: &ExtractParams<'a>,
    runs: SharedRuns<'a>,
    prefer_catalog: bool,
) -> Result<(PreloopMs2<'a>, Ms1Store<'a>)> {
    let (ms2_lent, ms2_empty_warn, ms1_lent, ms1_empty_warn): (
        Option<Ms2View<'a>>,
        bool,
        Option<Ms1Store<'a>>,
        bool,
    ) = if let Some(shared) = p.scans {
        let m2 = (!shared.ms2.is_empty()).then_some(Ms2View::Scans(shared.ms2));
        let m2_warn = shared.ms2.is_empty();
        let (m1, m1_warn) = match (p.ms1, shared.ms1) {
            (Some(_), None) => (None, false),
            (Some(_), Some([])) => (None, true),
            (_, Some(s)) => (Some(Ms1Store::Slice(s)), false),
            (None, None) => (Some(Ms1Store::Run(Ms1Run::empty())), false),
        };
        (m2, m2_warn, m1, m1_warn)
    } else {
        let (m2, m2_warn) = match runs.ms2 {
            Some(r) if !r.is_empty() => (Some(Ms2View::Run(r)), false),
            Some(_) => (None, true),
            None => (None, false),
        };
        let (m1, m1_warn) = match (p.ms1, runs.ms1) {
            (Some(_), None) => (None, false),
            (Some(_), Some(r)) if r.is_empty() => (None, true),
            (_, Some(r)) => (Some(Ms1Store::LentRun(r)), false),
            (None, None) => (Some(Ms1Store::Run(Ms1Run::empty())), false),
        };
        (m2, m2_warn, m1, m1_warn)
    };

    let both_unlent = ms2_lent.is_none() && ms1_lent.is_none();

    let load_m2 = || -> Result<PreloopMs2<'a>> {
        if let Some(v) = ms2_lent {
            return Ok(PreloopMs2::Lent(v));
        }
        if prefer_catalog {
            let cat = Ms2Catalog::open(p.ms2)?;
            if ms2_empty_warn && !cat.is_empty() {
                warn!(
                    ms2 = p.ms2,
                    scans = cat.len(),
                    "extract: the caller lent an empty MS2 buffer for a run that has \
                     scans; decoding the artifact instead of searching nothing"
                );
            }
            Ok(PreloopMs2::Catalog(cat))
        } else {
            let owned = load_ms2_run(p.ms2)?;
            if ms2_empty_warn && !owned.is_empty() {
                warn!(
                    ms2 = p.ms2,
                    scans = owned.len(),
                    "extract: the caller lent an empty MS2 buffer for a run that has \
                     scans; decoding the artifact instead of searching nothing"
                );
            }
            Ok(PreloopMs2::FullRun(owned))
        }
    };

    let load_m1 = || -> Result<Ms1Store<'a>> {
        if let Some(s) = ms1_lent {
            return Ok(s);
        }
        let path = p.ms1.expect("ms1 path present when unlent");
        let owned = load_ms1_run(path)?;
        if ms1_empty_warn && !owned.is_empty() {
            warn!(
                ms1 = path,
                scans = owned.len(),
                "extract: the caller lent an empty MS1 buffer while naming an \
                 MS1 artifact; decoding it instead of dropping every MS1 feature"
            );
        }
        Ok(Ms1Store::Run(owned))
    };

    if both_unlent {
        let (m2, m1) = rayon::join(load_m2, load_m1);
        let m2 = m2?;
        Ok((m2, m1?))
    } else {
        let m2 = load_m2()?;
        Ok((m2, load_m1()?))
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

/// Read `run_windows` and scatter it into the dense per-candidate arrays extract uses,
/// `rt_cal[c]`, `rt_lo[c]` and `rt_hi[c]`, for a library of `ncand` candidates, and on a
/// run with 1/K0 windows the same for `im_lo`, `im_hi` and `im_pred_cal` (the one reader of
/// `run_windows`; [`RtWindows`] says when the 1/K0 fields are `None`).
///
/// The decoded columns (`candidate_id`, `rt_pred_cal`, `rt_lo`, `rt_hi`: 28 bytes per
/// row) are dropped when this returns, rather than living until the end of the stage
/// beside the 24-byte-per-candidate dense copy they were scattered into. On an unbounded
/// 203M-candidate library that is 5.7 GB that used to sit through the whole extraction.
/// Single-pass streaming reader for `run_windows` (`EI-18`): populates `rt_cal`, packed
/// `WindowBounds` (`D3` = 24 B/cand total, `D4` = 40 B/cand total with NaN-sentinel `im_cal`),
/// upgrading `D3 -> D4` lazily on the first non-null `(im_lo, im_hi)` row so 3D files and
/// all-null IM columns never allocate 4D arrays.
pub(crate) fn read_run_windows(path: &str, ncand: usize) -> Result<RtWindows> {
    enum FloatCol<'a> {
        F64(&'a Float64Array),
        F32(&'a Float32Array),
    }
    impl<'a> FloatCol<'a> {
        fn new(col: &'a ArrayRef, name: &str) -> Result<Self> {
            if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
                Ok(Self::F64(a))
            } else if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
                Ok(Self::F32(a))
            } else {
                anyhow::bail!(
                    "run_windows column '{name}' is {:?}, expected f64 or f32",
                    col.data_type()
                );
            }
        }

        #[inline]
        fn get_f64_or_nan(&self, k: usize) -> f64 {
            match self {
                Self::F64(a) => {
                    if a.is_null(k) {
                        f64::NAN
                    } else {
                        a.value(k)
                    }
                }
                Self::F32(a) => {
                    if a.is_null(k) {
                        f64::NAN
                    } else {
                        f64::from(a.value(k))
                    }
                }
            }
        }

        #[inline]
        fn get_opt_f64(&self, k: usize) -> Option<f64> {
            match self {
                Self::F64(a) => (!a.is_null(k)).then(|| a.value(k)),
                Self::F32(a) => (!a.is_null(k)).then(|| f64::from(a.value(k))),
            }
        }
    }

    let rw = TableFile::open(path)?;
    let has_im_cols =
        rw.has_column("im_lo") && rw.has_column("im_hi") && rw.has_column("im_pred_cal");
    let cols: &[&str] = if has_im_cols {
        &[
            "candidate_id",
            "rt_pred_cal",
            "rt_lo",
            "rt_hi",
            "im_lo",
            "im_hi",
            "im_pred_cal",
        ]
    } else {
        &["candidate_id", "rt_pred_cal", "rt_lo", "rt_hi"]
    };
    let mut rt_cal = vec![f64::NAN; ncand];
    let mut bounds = WindowBounds::D3(vec![[f64::NEG_INFINITY, f64::INFINITY]; ncand]);
    let mut im_cal: Option<Vec<f64>> = None;
    let mut seen_im_window = false;
    let mut row_base = 0usize;
    rw.for_each_batch(Some(cols), WRITE_TABLE_CHUNK_ROWS, |batch| {
        let cid_col = batch.column_by_name("candidate_id").ok_or_else(|| {
            anyhow::anyhow!("run_windows missing column 'candidate_id' in {path}")
        })?;
        let cid_arr = cid_col
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "run_windows column 'candidate_id' is {:?}, expected u32",
                    cid_col.data_type()
                )
            })?;
        let cal_col = FloatCol::new(
            batch.column_by_name("rt_pred_cal").ok_or_else(|| {
                anyhow::anyhow!("run_windows missing column 'rt_pred_cal' in {path}")
            })?,
            "rt_pred_cal",
        )?;
        let lo_col = FloatCol::new(
            batch
                .column_by_name("rt_lo")
                .ok_or_else(|| anyhow::anyhow!("run_windows missing column 'rt_lo' in {path}"))?,
            "rt_lo",
        )?;
        let hi_col = FloatCol::new(
            batch
                .column_by_name("rt_hi")
                .ok_or_else(|| anyhow::anyhow!("run_windows missing column 'rt_hi' in {path}"))?,
            "rt_hi",
        )?;
        let im_cols = if has_im_cols {
            Some((
                FloatCol::new(
                    batch.column_by_name("im_lo").ok_or_else(|| {
                        anyhow::anyhow!("run_windows missing column 'im_lo' in {path}")
                    })?,
                    "im_lo",
                )?,
                FloatCol::new(
                    batch.column_by_name("im_hi").ok_or_else(|| {
                        anyhow::anyhow!("run_windows missing column 'im_hi' in {path}")
                    })?,
                    "im_hi",
                )?,
                FloatCol::new(
                    batch.column_by_name("im_pred_cal").ok_or_else(|| {
                        anyhow::anyhow!("run_windows missing column 'im_pred_cal' in {path}")
                    })?,
                    "im_pred_cal",
                )?,
            ))
        } else {
            None
        };
        let n_rows = batch.num_rows();
        for k in 0..n_rows {
            let i = row_base + k;
            if cid_arr.is_null(k) {
                anyhow::bail!("run_windows row {i} has a NULL candidate_id in {path}");
            }
            let c = cid_arr.value(k) as usize;
            let (im_lo_k, im_hi_k, im_pred_k) = match &im_cols {
                Some((ilo, ihi, ipred)) => {
                    (ilo.get_opt_f64(k), ihi.get_opt_f64(k), ipred.get_opt_f64(k))
                }
                None => (None, None, None),
            };
            // Check before `c >= ncand` to match prior `read_im_windows` semantics.
            if !seen_im_window && im_lo_k.is_some() && im_hi_k.is_some() {
                seen_im_window = true;
                if let WindowBounds::D3(v) =
                    std::mem::replace(&mut bounds, WindowBounds::D3(Vec::new()))
                {
                    let d4 = v
                        .into_iter()
                        .map(|[rt_lo, rt_hi]| Bounds4D {
                            rt_lo,
                            rt_hi,
                            im_lo: f32::NEG_INFINITY,
                            im_hi: f32::INFINITY,
                        })
                        .collect();
                    bounds = WindowBounds::D4(d4);
                }
            }
            if c >= ncand {
                continue;
            }
            let lo = lo_col.get_f64_or_nan(k);
            let hi = hi_col.get_f64_or_nan(k);
            if lo.is_nan() || hi.is_nan() {
                anyhow::bail!(
                    "run_windows row {i} (candidate_id {c}) has a NaN RT bound \
                     (rt_lo={lo}, rt_hi={hi}); an unbounded window must be written as \
                     -inf/+inf, because a NaN bound silently matches every scan instead \
                     of being rejected. Re-run rt-im-train to regenerate {path}"
                );
            }
            rt_cal[c] = cal_col.get_f64_or_nan(k);
            match &mut bounds {
                WindowBounds::D3(v) => v[c] = [lo, hi],
                WindowBounds::D4(v) => {
                    v[c].rt_lo = lo;
                    v[c].rt_hi = hi;
                }
            }
            if has_im_cols {
                if im_pred_k.is_some() && im_cal.is_none() {
                    im_cal = Some(vec![f64::NAN; ncand]);
                }
                if let Some(v) = im_cal.as_mut() {
                    v[c] = im_pred_k.unwrap_or(f64::NAN);
                }
                if let (Some(il), Some(ih)) = (im_lo_k, im_hi_k) {
                    if il.is_nan() || ih.is_nan() {
                        anyhow::bail!(
                            "run_windows row {i} (candidate_id {c}) has a NaN 1/K0 bound \
                             (im_lo={il}, im_hi={ih}); re-run rt-im-train to regenerate {path}"
                        );
                    }
                    if let WindowBounds::D4(v) = &mut bounds {
                        v[c].im_lo = il as f32;
                        v[c].im_hi = ih as f32;
                    }
                }
            }
        }
        row_base += n_rows;
        Ok(())
    })?;
    if !seen_im_window {
        im_cal = None;
    } else if im_cal.is_none() {
        im_cal = Some(vec![f64::NAN; ncand]);
    }
    Ok(RtWindows::from_parts(rt_cal, bounds, im_cal))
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
fn apex_im_stats<S: Ms2Source + ?Sized>(
    lib: &Library,
    scans: &S,
    rt_scan: &RtScanIndex<'_>,
    ms1_scans: &Ms1Store<'_>,
    ms1_dir: &Ms1MzDir,
    ms1_rts: &[f64],
    guard: Guard<'_>,
    mass_off: &MassOffset,
    frag_tol: f64,
    cfg: &ExtractConfig,
    cid: u32,
    apex_rt: f64,
    prec_mz: f64,
    known_ms1_j: Option<usize>,
    pts: &mut Vec<(f64, f64)>,
) -> ApexIm {
    let c = cid as usize;
    let (rlo, rhi) = guard.win.rt_bounds(c);
    let rt_ok = !(apex_rt < rlo || apex_rt > rhi);
    let (med, mad) = if rt_ok {
        demix_apex_scan(scans, rt_scan, apex_rt, prec_mz)
            .and_then(|si| {
                let im = scans.im(si)?;
                let gim = guard.scan_im(Some(im));
                let im_bounds = gim
                    .zip(guard.win.im_bounds(c))
                    .map(|(v, (ilo, ihi))| (v, ilo, ihi));
                let pks = scans.peaks(si);
                pts.clear();
                for &f in lib.cand_frag_mz(cid) {
                    let f = f as f64;
                    let target = f * mass_off.factor_at(f);
                    let j_opt = match (pks, im_bounds) {
                        (ScanPeaks::AoS(ps), Some((v, ilo, ihi))) => {
                            crate::spectra::nearest_peak_where(ps, target, frag_tol, |j| {
                                let x = v.get(j);
                                !(x < ilo || x > ihi)
                            })
                        }
                        (ScanPeaks::AoS(ps), None) => {
                            crate::spectra::nearest_peak(ps, target, frag_tol)
                        }
                        (ScanPeaks::SoA { mz, .. }, Some((v, ilo, ihi))) => {
                            crate::spectra::nearest_mz_where(mz, target, frag_tol, |j| {
                                let x = v.get(j);
                                !(x < ilo || x > ihi)
                            })
                        }
                        (ScanPeaks::SoA { mz, .. }, None) => {
                            crate::spectra::nearest_mz(mz, target, frag_tol)
                        }
                    };
                    let Some(j) = j_opt else {
                        continue;
                    };
                    pts.push((im.get(j) as f64, pks.intensity(j) as f64));
                }
                let med = crate::stats::weighted_median(pts);
                let mad = med.and_then(|m| crate::stats::weighted_mean_abs_dev(pts, m));
                Some((med, mad))
            })
            .unwrap_or((None, None))
    } else {
        (None, None)
    };
    let ms1_apex_im = if ms1_scans.is_empty() {
        None
    } else {
        let j1 = known_ms1_j.unwrap_or_else(|| nearest_index(ms1_rts, apex_rt));
        let target = prec_mz * cfg.ms1_shift();
        ms1_scans
            .peak_near_dir(ms1_dir, j1, target, prec_tol(cfg), med)
            .and_then(|k| ms1_scans.im(j1).map(|v| v.get(k) as f64))
    };
    ApexIm {
        apex_im: med,
        apex_im_mad: mad,
        ms1_apex_im,
        im_pred_cal: None,
    }
}

/// Deferred fragment-name token stored in [`ChromRow`] so worker threads do zero `String`
/// allocations (`EI-16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FragName {
    Lib(u16),
    Ms1Mono,
    Ms1Iso1,
    Ms1Iso2,
}

impl FragName {
    #[inline]
    fn as_str(self, lib: &Library) -> &str {
        match self {
            FragName::Lib(id) => lib.frag_name_str(id),
            FragName::Ms1Mono => "ms1_mono",
            FragName::Ms1Iso1 => "ms1_iso1",
            FragName::Ms1Iso2 => "ms1_iso2",
        }
    }
}

struct SparseTrace {
    own_rt: Vec<f32>,
    intensity: Vec<f32>,
    im: Vec<f32>,
    trace_offset: u32,
    trace_len: u32,
}

enum ChromTrace {
    /// Unobserved (`trace_len == 0`) or V2/V1 grid skeleton / all-`+0.0` (`uses_shared_axis = true`).
    Empty {
        uses_shared_axis: bool,
        trace_len: u32,
    },
    /// Grid-mode row sharing `CandOut::chrom_axis` (or `chrom_q1_axis`).
    Grid {
        intensity: Vec<f32>,
        im: Vec<f32>,
        trace_offset: u32,
        trace_len: u32,
    },
    /// Sparse-mode row (`emit_window_grid = false`), boxed so `ChromTrace` stays 56 B.
    Sparse(Box<SparseTrace>),
}

/// One compact chromatogram row produced by `per_candidate` (`EI-16`).
struct ChromRow {
    name: FragName,
    frag_mz: f64,
    frag_obs_mz: f64,
    predicted_intensity: f32,
    trace: ChromTrace,
}

/// Row-group cap for `psms_extracted.parquet` (`EI-17`), matching `rescore::HANDOFF_ROW_GROUP_ROWS`.
const PSM_ROW_GROUP_ROWS: usize = 131_072;

fn psm_write_options(hash_outputs: bool) -> WriteOptions {
    let opts = WriteOptions::new().row_group_rows(PSM_ROW_GROUP_ROWS);
    if hash_outputs {
        opts.content_hash()
    } else {
        opts
    }
}

/// Inline small buffer for weighted fragment observed-m/z sums (`<= 16` fragments zero heap alloc).
#[allow(clippy::large_enum_variant)]
enum FragWSum {
    Inline([(f64, f64); 16]),
    Heap(Vec<(f64, f64)>),
}

impl Default for FragWSum {
    fn default() -> Self {
        Self::Inline([(0.0, 0.0); 16])
    }
}

impl FragWSum {
    fn reset(&mut self, len: usize) {
        if len <= 16 {
            match self {
                Self::Inline(arr) => arr[..len].fill((0.0, 0.0)),
                Self::Heap(v) => {
                    v.clear();
                    v.resize(len, (0.0, 0.0));
                }
            }
        } else {
            match self {
                Self::Heap(v) => {
                    v.clear();
                    v.resize(len, (0.0, 0.0));
                }
                Self::Inline(_) => *self = Self::Heap(vec![(0.0, 0.0); len]),
            }
        }
    }

    #[inline]
    fn as_slice(&self, len: usize) -> &[(f64, f64)] {
        match self {
            Self::Inline(arr) => &arr[..len],
            Self::Heap(v) => &v[..len],
        }
    }

    #[inline]
    fn as_mut_slice(&mut self, len: usize) -> &mut [(f64, f64)] {
        match self {
            Self::Inline(arr) => &mut arr[..len],
            Self::Heap(v) => &mut v[..len],
        }
    }
}

/// One accepted candidate peak of `extract::run`: its `psms_extracted` row, its
/// chromatogram rows and its retained alternative peaks. Static library metadata
/// (`label`, `peptidoform`, `protein`, `base_peptide_id`, `precursor_mz`, `charge`,
/// `predicted_irt`) is resolved directly from `&Library` at Arrow batch construction (`EI-17`).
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
    contested: f64,
    contested_count_frac: f64,
    apportioned_frac: f64,
    ms1_m1: Option<f64>,
    ms1_mono: Option<f64>,
    ms1_i1: Option<f64>,
    ms1_i2: Option<f64>,
    ms1_mono_ppm: Option<f64>,
    /// Gate diagnostic scores, computed for EVERY accepted candidate regardless
    /// of `gate_mode` (sensitivity program).
    gate_apex: f32,
    gate_peak_spectral: f32,
    gate_coelution: f32,
    gate_spectral_entropy: f32,
    gate_window_mean: f32,
    /// Spectrum-centric demix features (D2), all 0 unless `emit_demix_features`.
    deconv_explained: f32,
    deconv_active: f32,
    deconv_share: f32,
    deconv_collin: f32,
    deconv_shadow: f32,
    /// The 1/K0 evidence (psms_extracted v4); all `None` on 3D data.
    im: ApexIm,
    /// The per-fragment Q1 decision (psms_extracted v6, `extract.q1_fragments`).
    q1f: Option<q1frag::Q1fRow>,
    /// Shared RT axis for grid-mode rows in `chrom` (empty in sparse mode or when absent).
    chrom_axis: Vec<f32>,
    /// Chromatogram rows (pre-trimmed on V2; full traces with optional shared axis on V1).
    chrom: Vec<ChromRow>,
    /// Shared RT axis for rows in `chrom_q1` (`extract.q1_traces`).
    chrom_q1_axis: Vec<f32>,
    /// Under `extract.q1_traces`: the same rows on Q1 cycles (`chromatograms_q1.parquet`).
    chrom_q1: Vec<ChromRow>,
    chrom_q1_class: Vec<f32>,
    /// Top-K retained peak groups, populated only when `retain_top_peaks > 1`.
    peaks: Vec<(u8, f64, f64, f64, f64, f64)>,
}

const _: () = assert!(crate::stages::q1score::Q1P_COLUMNS.len() == 8);

/// SoA storage for `extract.q1_fragments` / `q1_precursor` / `q1_multiscale` / `q1_dec_features`
/// columns (`EI-17`). Immediately flattens each row's 4 `Vec<f32>` fragment lists into Arrow
/// offset/value buffers on push, avoiding 65,536 × 4 live heap blocks and transpose passes.
#[derive(Default)]
struct Q1fCols {
    n_present: Vec<f64>,
    n_belong: Vec<f64>,
    n_interfered: Vec<f64>,
    belong_share: Vec<f64>,
    interfered_share: Vec<f64>,
    offset_median: Vec<f64>,
    offset_mad: Vec<f64>,
    corr2d: Vec<f64>,
    fit_resid: Vec<f64>,
    centre: Vec<f64>,
    width: Vec<f64>,
    apex_shift_cycles: Vec<f64>,
    moved_s: Vec<f64>,
    class_offs: Vec<i32>,
    class_vals: Vec<f32>,
    offset_offs: Vec<i32>,
    offset_vals: Vec<f32>,
    resid_offs: Vec<i32>,
    resid_vals: Vec<f32>,
    corr2d_offs: Vec<i32>,
    corr2d_vals: Vec<f32>,
    list_overflow: Option<&'static str>,
    q1p: [Vec<f64>; 8],
    q1m: Vec<Vec<f64>>,
    q1d: [Vec<f64>; 5],
}

fn push_list_f32_col(
    offs: &mut Vec<i32>,
    vals: &mut Vec<f32>,
    overflow: &mut Option<&'static str>,
    name: &'static str,
    row: &[f32],
) {
    if offs.is_empty() {
        offs.push(0);
    }
    vals.extend_from_slice(row);
    match i32::try_from(vals.len()) {
        Ok(end) => offs.push(end),
        Err(_) => {
            if overflow.is_none() {
                *overflow = Some(name);
            }
            offs.push(i32::MAX);
        }
    }
}

fn replace_offs(offs: &mut Vec<i32>, next_cap: usize) -> Vec<i32> {
    let mut fresh = if next_cap > 0 {
        let mut v = Vec::with_capacity(next_cap + 1);
        v.push(0);
        v
    } else {
        Vec::new()
    };
    std::mem::swap(offs, &mut fresh);
    if fresh.is_empty() {
        fresh.push(0);
    }
    fresh
}

fn check_utf8_len(col: &str, bytes: usize) -> Result<()> {
    if bytes > i32::MAX as usize {
        anyhow::bail!(
            "psms_extracted: column '{col}' holds {bytes} bytes of text in one chunk, \
             over the 2 GiB a utf8 chunk can hold"
        );
    }
    Ok(())
}

/// SoA pending rows for `psms_extracted`, materialized directly into Arrow `RecordBatch`es
/// for [`BatchWriter`] (`EI-17`). Static library columns are read from `&Library` with zero
/// per-row `String` allocations.
#[derive(Default)]
struct PsmRows {
    /// The spectra carry 1/K0: the 4 IM columns are populated (v4).
    has_im: bool,
    /// Capacity reserved lazily on the first push of a chunk (0 when unstreamed).
    next_cap: usize,
    /// Reads the library columns the library does not hold ([`Library::load_for_extract`]).
    lib_cursor: Option<WriterCursor>,
    im_apex: Vec<Option<f64>>,
    im_mad: Vec<Option<f64>>,
    im_ms1: Vec<Option<f64>>,
    im_pred_cal: Vec<Option<f64>>,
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
    contested: Vec<f64>,
    ms1_m1: Vec<Option<f64>>,
    ms1_mono: Vec<Option<f64>>,
    ms1_i1: Vec<Option<f64>>,
    ms1_i2: Vec<Option<f64>>,
    ms1_mono_ppm: Vec<Option<f64>>,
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
    q1f: Q1fCols,
}

impl PsmRows {
    fn len(&self) -> usize {
        self.cid.len()
    }

    fn reserve_first(&mut self, cfg: &ExtractConfig) {
        let cap = self.next_cap;
        if cap == 0 || !self.cid.is_empty() {
            return;
        }
        if self.has_im {
            self.im_apex.reserve(cap);
            self.im_mad.reserve(cap);
            self.im_ms1.reserve(cap);
            self.im_pred_cal.reserve(cap);
        }
        self.cid.reserve(cap);
        self.peak_rank.reserve(cap);
        self.apex_rt.reserve(cap);
        self.apex_int.reserve(cap);
        self.n_match.reserve(cap);
        self.npred.reserve(cap);
        self.corun.reserve(cap);
        self.calrt.reserve(cap);
        if cfg.emit_rt_window {
            self.win_lo.reserve(cap);
            self.win_hi.reserve(cap);
        }
        self.contested.reserve(cap);
        self.ms1_m1.reserve(cap);
        self.ms1_mono.reserve(cap);
        self.ms1_i1.reserve(cap);
        self.ms1_i2.reserve(cap);
        if cfg.emit_ms1_mass_error {
            self.ms1_mono_ppm.reserve(cap);
        }
        if cfg.emit_contested_features {
            self.contested_count.reserve(cap);
            self.apportioned.reserve(cap);
        }
        if cfg.emit_gate_diagnostics {
            self.gate_apex.reserve(cap);
            self.gate_peakspec.reserve(cap);
            self.gate_coel.reserve(cap);
            self.gate_se.reserve(cap);
            self.gate_wm.reserve(cap);
        }
        if cfg.emit_demix_features {
            self.deconv_expl.reserve(cap);
            self.deconv_act.reserve(cap);
            self.deconv_share.reserve(cap);
            self.deconv_collin.reserve(cap);
            self.deconv_shadow.reserve(cap);
        }
        if cfg.q1_fragments.on() {
            let q = &mut self.q1f;
            q.n_present.reserve(cap);
            q.n_belong.reserve(cap);
            q.n_interfered.reserve(cap);
            q.belong_share.reserve(cap);
            q.interfered_share.reserve(cap);
            q.offset_median.reserve(cap);
            q.offset_mad.reserve(cap);
            q.corr2d.reserve(cap);
            q.fit_resid.reserve(cap);
            q.centre.reserve(cap);
            q.width.reserve(cap);
            q.apex_shift_cycles.reserve(cap);
            if cfg.q1_repick {
                q.moved_s.reserve(cap);
            }
            if cfg.q1_precursor {
                for v in &mut q.q1p {
                    v.reserve(cap);
                }
            }
            if cfg.q1_dec_features {
                for v in &mut q.q1d {
                    v.reserve(cap);
                }
            }
        }
    }

    /// Append one row; its chromatogram rows are the caller's.
    fn push(&mut self, r: CandOut, cfg: &ExtractConfig) {
        if self.cid.is_empty() && self.next_cap > 0 {
            self.reserve_first(cfg);
        }
        if self.has_im {
            self.im_apex.push(r.im.apex_im);
            self.im_mad.push(r.im.apex_im_mad);
            self.im_ms1.push(r.im.ms1_apex_im);
            self.im_pred_cal.push(r.im.im_pred_cal);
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
        self.contested.push(r.contested);
        if cfg.emit_contested_features {
            self.contested_count.push(r.contested_count_frac);
            self.apportioned.push(r.apportioned_frac);
        }
        self.ms1_m1.push(r.ms1_m1);
        self.ms1_mono.push(r.ms1_mono);
        self.ms1_i1.push(r.ms1_i1);
        self.ms1_i2.push(r.ms1_i2);
        if cfg.emit_ms1_mass_error {
            self.ms1_mono_ppm.push(r.ms1_mono_ppm);
        }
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
            let row = r.q1f.unwrap_or_default();
            let q = &mut self.q1f;
            q.n_present.push(row.summary.n_present);
            q.n_belong.push(row.summary.n_belong);
            q.n_interfered.push(row.summary.n_interfered);
            q.belong_share.push(row.summary.belong_share);
            q.interfered_share.push(row.summary.interfered_share);
            q.offset_median.push(row.summary.offset_median);
            q.offset_mad.push(row.summary.offset_mad);
            q.corr2d.push(row.summary.corr2d);
            q.fit_resid.push(row.summary.fit_resid);
            q.centre.push(row.summary.centre);
            q.width.push(row.summary.width);
            q.apex_shift_cycles.push(row.apex_shift_cycles);
            if cfg.q1_repick {
                q.moved_s.push(row.moved_s);
            }
            push_list_f32_col(
                &mut q.class_offs,
                &mut q.class_vals,
                &mut q.list_overflow,
                "q1f_frag_class",
                &row.class,
            );
            push_list_f32_col(
                &mut q.offset_offs,
                &mut q.offset_vals,
                &mut q.list_overflow,
                "q1f_frag_offset",
                &row.offset,
            );
            push_list_f32_col(
                &mut q.resid_offs,
                &mut q.resid_vals,
                &mut q.list_overflow,
                "q1f_frag_resid",
                &row.resid,
            );
            push_list_f32_col(
                &mut q.corr2d_offs,
                &mut q.corr2d_vals,
                &mut q.list_overflow,
                "q1f_frag_corr2d",
                &row.corr2d,
            );
            if cfg.q1_precursor {
                for (col, v) in q.q1p.iter_mut().zip(row.q1p.iter().copied()) {
                    col.push(v);
                }
            }
            if cfg.q1_multiscale {
                let n_q1m = if cfg.q1_precursor { 12 } else { 9 };
                if q.q1m.is_empty() {
                    q.q1m = (0..n_q1m)
                        .map(|_| Vec::with_capacity(self.next_cap))
                        .collect();
                }
                for (col, v) in q.q1m.iter_mut().zip(row.q1m.iter().copied()) {
                    col.push(v);
                }
            }
            if cfg.q1_dec_features {
                for (col, v) in q.q1d.iter_mut().zip(row.q1d) {
                    col.push(v);
                }
            }
        }
    }

    /// The columns of `cid_local`'s rows that come from the library. `cursor` is this table's,
    /// carried from batch to batch: opened on the first one, and `None` while the library
    /// holds the columns.
    fn build_lib_cols(
        cid_local: &[u32],
        lib: &Library,
        cursor: &mut Option<WriterCursor>,
    ) -> Result<[ArrayRef; 7]> {
        if cursor.is_none() {
            *cursor = lib.writer_cursor()?;
        }
        let n = cid_local.len();
        let mut prec_mz = Vec::with_capacity(n);
        let mut charge = Vec::with_capacity(n);
        let mut base = Vec::with_capacity(n);
        let mut irt = Vec::with_capacity(n);
        let mut label = StringBuilder::with_capacity(n, 6 * n);
        let mut pform = StringBuilder::with_capacity(n, 0);
        let mut prot = StringBuilder::with_capacity(n, 0);
        let append = |col: &mut StringBuilder, name: &str, v: &str| -> Result<()> {
            check_utf8_len(name, col.values_slice().len() + v.len())?;
            col.append_value(v);
            Ok(())
        };
        for &c in cid_local {
            let cand = match cursor {
                Some(w) => w.cand(lib, c)?,
                None => lib.cand(c),
            };
            prec_mz.push(cand.precursor_mz);
            charge.push(cand.charge);
            base.push(cand.base_peptide_id);
            irt.push(cand.predicted_irt);
            let class = if cand.is_decoy { "decoy" } else { "target" };
            append(&mut label, "label", class)?;
            append(&mut pform, "peptidoform", cand.peptidoform)?;
            append(&mut prot, "protein", cand.protein)?;
        }
        Ok([
            Arc::new(Float64Array::from(prec_mz)),
            Arc::new(Int32Array::from(charge)),
            Arc::new(label.finish()),
            Arc::new(UInt32Array::from(base)),
            Arc::new(pform.finish()),
            Arc::new(prot.finish()),
            Arc::new(Float32Array::from(irt)),
        ])
    }

    /// Move pending rows directly into an Arrow `RecordBatch` in the exact schema order of
    /// `psms_extracted`, pre-allocating column buffers with `next_cap` (`EI-17`).
    fn take_batch(
        &mut self,
        offset: u32,
        lib: &Library,
        cfg: &ExtractConfig,
        next_cap: usize,
    ) -> Result<RecordBatch> {
        if let Some(name) = self.q1f.list_overflow {
            anyhow::bail!(
                "psms_extracted: list column '{name}' exceeded i32::MAX elements in one chunk"
            );
        }
        let n = self.len();
        let mut cid = std::mem::replace(&mut self.cid, Vec::with_capacity(next_cap));
        let [prec_mz_arr, charge_arr, label_arr, base_arr, pform_arr, prot_arr, irt_arr] =
            Self::build_lib_cols(&cid, lib, &mut self.lib_cursor)?;
        if offset != 0 {
            for c in &mut cid {
                *c += offset;
            }
        }
        let take_f64 = |v: &mut Vec<f64>| std::mem::replace(v, Vec::with_capacity(next_cap));
        let take_f32 = |v: &mut Vec<f32>| std::mem::replace(v, Vec::with_capacity(next_cap));
        let take_i32 = |v: &mut Vec<i32>| std::mem::replace(v, Vec::with_capacity(next_cap));
        let take_opt_f64 =
            |v: &mut Vec<Option<f64>>| std::mem::replace(v, Vec::with_capacity(next_cap));

        let mut fields: Vec<Field> = Vec::with_capacity(48);
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(48);
        let mut push_col = |name: &str, dt: DataType, nullable: bool, arr: ArrayRef| {
            fields.push(Field::new(name, dt, nullable));
            arrays.push(arr);
        };

        push_col(
            "candidate_id",
            DataType::UInt32,
            false,
            Arc::new(UInt32Array::from(cid)),
        );
        push_col(
            "peak_rank",
            DataType::Int32,
            false,
            Arc::new(Int32Array::from(take_i32(&mut self.peak_rank))),
        );
        push_col(
            "apex_rt",
            DataType::Float64,
            false,
            Arc::new(Float64Array::from(take_f64(&mut self.apex_rt))),
        );
        if self.has_im {
            let im_apex = take_opt_f64(&mut self.im_apex);
            debug_assert_eq!(im_apex.len(), n, "one apex_im per row on 4D data");
            push_col(
                "apex_im",
                DataType::Float64,
                true,
                Arc::new(Float64Array::from(im_apex)),
            );
            push_col(
                "apex_im_mad",
                DataType::Float64,
                true,
                Arc::new(Float64Array::from(take_opt_f64(&mut self.im_mad))),
            );
            push_col(
                "ms1_apex_im",
                DataType::Float64,
                true,
                Arc::new(Float64Array::from(take_opt_f64(&mut self.im_ms1))),
            );
            push_col(
                "im_pred_cal",
                DataType::Float64,
                true,
                Arc::new(Float64Array::from(take_opt_f64(&mut self.im_pred_cal))),
            );
        } else {
            push_col(
                "apex_im",
                DataType::Float64,
                true,
                Arc::new(Float64Array::new_null(n)),
            );
        }
        push_col(
            "apex_intensity",
            DataType::Float32,
            false,
            Arc::new(Float32Array::from(take_f32(&mut self.apex_int))),
        );
        push_col(
            "n_matched_fragments",
            DataType::Int32,
            false,
            Arc::new(Int32Array::from(take_i32(&mut self.n_match))),
        );
        push_col(
            "n_predicted_fragments",
            DataType::Int32,
            false,
            Arc::new(Int32Array::from(take_i32(&mut self.npred))),
        );
        push_col(
            "coelution_run",
            DataType::Int32,
            false,
            Arc::new(Int32Array::from(take_i32(&mut self.corun))),
        );
        push_col(
            "rt_pred_cal",
            DataType::Float64,
            false,
            Arc::new(Float64Array::from(take_f64(&mut self.calrt))),
        );
        push_col("precursor_mz", DataType::Float64, false, prec_mz_arr);
        push_col("charge", DataType::Int32, false, charge_arr);
        push_col("label", DataType::Utf8, false, label_arr);
        push_col("base_peptide_id", DataType::UInt32, false, base_arr);
        push_col("peptidoform", DataType::Utf8, false, pform_arr);
        push_col("protein", DataType::Utf8, false, prot_arr);
        push_col("predicted_irt", DataType::Float32, false, irt_arr);
        push_col(
            "contested_frac",
            DataType::Float64,
            false,
            Arc::new(Float64Array::from(take_f64(&mut self.contested))),
        );
        push_col(
            "ms1_isom1",
            DataType::Float64,
            true,
            Arc::new(Float64Array::from(take_opt_f64(&mut self.ms1_m1))),
        );
        push_col(
            "ms1_mono",
            DataType::Float64,
            true,
            Arc::new(Float64Array::from(take_opt_f64(&mut self.ms1_mono))),
        );
        push_col(
            "ms1_iso1",
            DataType::Float64,
            true,
            Arc::new(Float64Array::from(take_opt_f64(&mut self.ms1_i1))),
        );
        push_col(
            "ms1_iso2",
            DataType::Float64,
            true,
            Arc::new(Float64Array::from(take_opt_f64(&mut self.ms1_i2))),
        );
        if cfg.emit_contested_features {
            push_col(
                "contested_count_frac",
                DataType::Float64,
                false,
                Arc::new(Float64Array::from(take_f64(&mut self.contested_count))),
            );
            push_col(
                "apportioned_frac",
                DataType::Float64,
                false,
                Arc::new(Float64Array::from(take_f64(&mut self.apportioned))),
            );
        }
        if cfg.emit_gate_diagnostics {
            push_col(
                "gate_apex",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(take_f32(&mut self.gate_apex))),
            );
            push_col(
                "gate_peak_spectral",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(take_f32(&mut self.gate_peakspec))),
            );
            push_col(
                "gate_coelution",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(take_f32(&mut self.gate_coel))),
            );
            push_col(
                "gate_spectral_entropy",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(take_f32(&mut self.gate_se))),
            );
            push_col(
                "gate_window_mean",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(take_f32(&mut self.gate_wm))),
            );
        }
        if cfg.emit_rt_window {
            push_col(
                "rt_lo",
                DataType::Float64,
                false,
                Arc::new(Float64Array::from(take_f64(&mut self.win_lo))),
            );
            push_col(
                "rt_hi",
                DataType::Float64,
                false,
                Arc::new(Float64Array::from(take_f64(&mut self.win_hi))),
            );
        }
        if cfg.emit_ms1_mass_error {
            push_col(
                "ms1_mono_ppm",
                DataType::Float64,
                true,
                Arc::new(Float64Array::from(take_opt_f64(&mut self.ms1_mono_ppm))),
            );
        }
        if cfg.emit_demix_features {
            push_col(
                "deconv_explained_frac",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(take_f32(&mut self.deconv_expl))),
            );
            push_col(
                "deconv_active",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(take_f32(&mut self.deconv_act))),
            );
            push_col(
                "deconv_share",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(take_f32(&mut self.deconv_share))),
            );
            push_col(
                "deconv_max_collinearity",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(take_f32(&mut self.deconv_collin))),
            );
            push_col(
                "shadow_kept_frac",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(take_f32(&mut self.deconv_shadow))),
            );
        }
        if cfg.q1_fragments.on() {
            let q = &mut self.q1f;
            let take_qf = |v: &mut Vec<f64>| std::mem::replace(v, Vec::with_capacity(next_cap));
            for (name, v) in [
                ("q1f_n_present", &mut q.n_present),
                ("q1f_n_belong", &mut q.n_belong),
                ("q1f_n_interfered", &mut q.n_interfered),
                ("q1f_belong_share", &mut q.belong_share),
                ("q1f_interfered_share", &mut q.interfered_share),
                ("q1f_offset_median", &mut q.offset_median),
                ("q1f_offset_mad", &mut q.offset_mad),
                ("q1f_corr2d", &mut q.corr2d),
                ("q1f_fit_resid", &mut q.fit_resid),
                ("q1f_centre", &mut q.centre),
                ("q1f_width", &mut q.width),
                ("q1f_apex_shift_cycles", &mut q.apex_shift_cycles),
            ] {
                push_col(
                    name,
                    DataType::Float64,
                    false,
                    Arc::new(Float64Array::from(take_qf(v))),
                );
            }
            if cfg.q1_repick {
                push_col(
                    "q1f_apex_moved_s",
                    DataType::Float64,
                    false,
                    Arc::new(Float64Array::from(take_qf(&mut q.moved_s))),
                );
            }
            let item_field = Arc::new(Field::new("item", DataType::Float32, true));
            let list_dt = DataType::List(item_field.clone());
            for (name, offs_v, vals_v) in [
                ("q1f_frag_class", &mut q.class_offs, &mut q.class_vals),
                ("q1f_frag_offset", &mut q.offset_offs, &mut q.offset_vals),
                ("q1f_frag_resid", &mut q.resid_offs, &mut q.resid_vals),
                ("q1f_frag_corr2d", &mut q.corr2d_offs, &mut q.corr2d_vals),
            ] {
                let prev_vals = vals_v.len();
                let offs = replace_offs(offs_v, next_cap);
                let vals = std::mem::replace(
                    vals_v,
                    Vec::with_capacity(if next_cap > 0 { prev_vals } else { 0 }),
                );
                let arr = ListArray::new(
                    item_field.clone(),
                    OffsetBuffer::new(ScalarBuffer::from(offs)),
                    Arc::new(Float32Array::from(vals)),
                    None,
                );
                push_col(name, list_dt.clone(), true, Arc::new(arr));
            }
        }
        if cfg.q1_precursor && cfg.q1_fragments.on() {
            for (k, &name) in crate::stages::q1score::Q1P_COLUMNS.iter().enumerate() {
                let v = std::mem::replace(&mut self.q1f.q1p[k], Vec::with_capacity(next_cap));
                push_col(
                    name,
                    DataType::Float64,
                    false,
                    Arc::new(Float64Array::from(v)),
                );
            }
        }
        if cfg.q1_multiscale && cfg.q1_fragments.on() {
            let names = crate::stages::q1score::q1m_columns(cfg.q1_precursor);
            for (k, &name) in names.iter().enumerate() {
                let v = match self.q1f.q1m.get_mut(k) {
                    Some(slot) => std::mem::replace(slot, Vec::with_capacity(next_cap)),
                    None => Vec::new(),
                };
                push_col(
                    name,
                    DataType::Float64,
                    false,
                    Arc::new(Float64Array::from(v)),
                );
            }
        }
        if cfg.q1_dec_features && cfg.q1_fragments.on() {
            for (k, &name) in crate::stages::q1dec::Q1D_COLUMNS.iter().enumerate() {
                let v = std::mem::replace(&mut self.q1f.q1d[k], Vec::with_capacity(next_cap));
                push_col(
                    name,
                    DataType::Float64,
                    false,
                    Arc::new(Float64Array::from(v)),
                );
            }
        }
        let schema = Arc::new(Schema::new(fields));
        Ok(RecordBatch::try_new(schema, arrays)?)
    }

    /// Build an Arrow `RecordBatch` for rows `range` without consuming `self` (used by the
    /// unstreamed `emit_demix_features` finish path in `WRITE_TABLE_CHUNK_ROWS` chunks).
    fn slice_batch(
        &mut self,
        range: std::ops::Range<usize>,
        offset: u32,
        lib: &Library,
        cfg: &ExtractConfig,
    ) -> Result<RecordBatch> {
        if let Some(name) = self.q1f.list_overflow {
            anyhow::bail!(
                "psms_extracted: list column '{name}' exceeded i32::MAX elements in one chunk"
            );
        }
        let n = range.len();
        let cid_local = &self.cid[range.clone()];
        let [prec_mz_arr, charge_arr, label_arr, base_arr, pform_arr, prot_arr, irt_arr] =
            Self::build_lib_cols(cid_local, lib, &mut self.lib_cursor)?;
        let cid: Vec<u32> = cid_local.iter().map(|&c| c + offset).collect();

        let mut fields: Vec<Field> = Vec::with_capacity(48);
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(48);
        let mut push_col = |name: &str, dt: DataType, nullable: bool, arr: ArrayRef| {
            fields.push(Field::new(name, dt, nullable));
            arrays.push(arr);
        };

        push_col(
            "candidate_id",
            DataType::UInt32,
            false,
            Arc::new(UInt32Array::from(cid)),
        );
        push_col(
            "peak_rank",
            DataType::Int32,
            false,
            Arc::new(Int32Array::from(self.peak_rank[range.clone()].to_vec())),
        );
        push_col(
            "apex_rt",
            DataType::Float64,
            false,
            Arc::new(Float64Array::from(self.apex_rt[range.clone()].to_vec())),
        );
        if self.has_im {
            push_col(
                "apex_im",
                DataType::Float64,
                true,
                Arc::new(Float64Array::from(self.im_apex[range.clone()].to_vec())),
            );
            push_col(
                "apex_im_mad",
                DataType::Float64,
                true,
                Arc::new(Float64Array::from(self.im_mad[range.clone()].to_vec())),
            );
            push_col(
                "ms1_apex_im",
                DataType::Float64,
                true,
                Arc::new(Float64Array::from(self.im_ms1[range.clone()].to_vec())),
            );
            push_col(
                "im_pred_cal",
                DataType::Float64,
                true,
                Arc::new(Float64Array::from(self.im_pred_cal[range.clone()].to_vec())),
            );
        } else {
            push_col(
                "apex_im",
                DataType::Float64,
                true,
                Arc::new(Float64Array::new_null(n)),
            );
        }
        push_col(
            "apex_intensity",
            DataType::Float32,
            false,
            Arc::new(Float32Array::from(self.apex_int[range.clone()].to_vec())),
        );
        push_col(
            "n_matched_fragments",
            DataType::Int32,
            false,
            Arc::new(Int32Array::from(self.n_match[range.clone()].to_vec())),
        );
        push_col(
            "n_predicted_fragments",
            DataType::Int32,
            false,
            Arc::new(Int32Array::from(self.npred[range.clone()].to_vec())),
        );
        push_col(
            "coelution_run",
            DataType::Int32,
            false,
            Arc::new(Int32Array::from(self.corun[range.clone()].to_vec())),
        );
        push_col(
            "rt_pred_cal",
            DataType::Float64,
            false,
            Arc::new(Float64Array::from(self.calrt[range.clone()].to_vec())),
        );
        push_col("precursor_mz", DataType::Float64, false, prec_mz_arr);
        push_col("charge", DataType::Int32, false, charge_arr);
        push_col("label", DataType::Utf8, false, label_arr);
        push_col("base_peptide_id", DataType::UInt32, false, base_arr);
        push_col("peptidoform", DataType::Utf8, false, pform_arr);
        push_col("protein", DataType::Utf8, false, prot_arr);
        push_col("predicted_irt", DataType::Float32, false, irt_arr);
        push_col(
            "contested_frac",
            DataType::Float64,
            false,
            Arc::new(Float64Array::from(self.contested[range.clone()].to_vec())),
        );
        push_col(
            "ms1_isom1",
            DataType::Float64,
            true,
            Arc::new(Float64Array::from(self.ms1_m1[range.clone()].to_vec())),
        );
        push_col(
            "ms1_mono",
            DataType::Float64,
            true,
            Arc::new(Float64Array::from(self.ms1_mono[range.clone()].to_vec())),
        );
        push_col(
            "ms1_iso1",
            DataType::Float64,
            true,
            Arc::new(Float64Array::from(self.ms1_i1[range.clone()].to_vec())),
        );
        push_col(
            "ms1_iso2",
            DataType::Float64,
            true,
            Arc::new(Float64Array::from(self.ms1_i2[range.clone()].to_vec())),
        );
        if cfg.emit_contested_features {
            push_col(
                "contested_count_frac",
                DataType::Float64,
                false,
                Arc::new(Float64Array::from(
                    self.contested_count[range.clone()].to_vec(),
                )),
            );
            push_col(
                "apportioned_frac",
                DataType::Float64,
                false,
                Arc::new(Float64Array::from(self.apportioned[range.clone()].to_vec())),
            );
        }
        if cfg.emit_gate_diagnostics {
            push_col(
                "gate_apex",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(self.gate_apex[range.clone()].to_vec())),
            );
            push_col(
                "gate_peak_spectral",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(
                    self.gate_peakspec[range.clone()].to_vec(),
                )),
            );
            push_col(
                "gate_coelution",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(self.gate_coel[range.clone()].to_vec())),
            );
            push_col(
                "gate_spectral_entropy",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(self.gate_se[range.clone()].to_vec())),
            );
            push_col(
                "gate_window_mean",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(self.gate_wm[range.clone()].to_vec())),
            );
        }
        if cfg.emit_rt_window {
            push_col(
                "rt_lo",
                DataType::Float64,
                false,
                Arc::new(Float64Array::from(self.win_lo[range.clone()].to_vec())),
            );
            push_col(
                "rt_hi",
                DataType::Float64,
                false,
                Arc::new(Float64Array::from(self.win_hi[range.clone()].to_vec())),
            );
        }
        if cfg.emit_ms1_mass_error {
            push_col(
                "ms1_mono_ppm",
                DataType::Float64,
                true,
                Arc::new(Float64Array::from(
                    self.ms1_mono_ppm[range.clone()].to_vec(),
                )),
            );
        }
        if cfg.emit_demix_features {
            push_col(
                "deconv_explained_frac",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(self.deconv_expl[range.clone()].to_vec())),
            );
            push_col(
                "deconv_active",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(self.deconv_act[range.clone()].to_vec())),
            );
            push_col(
                "deconv_share",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(
                    self.deconv_share[range.clone()].to_vec(),
                )),
            );
            push_col(
                "deconv_max_collinearity",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(
                    self.deconv_collin[range.clone()].to_vec(),
                )),
            );
            push_col(
                "shadow_kept_frac",
                DataType::Float32,
                false,
                Arc::new(Float32Array::from(
                    self.deconv_shadow[range.clone()].to_vec(),
                )),
            );
        }
        if cfg.q1_fragments.on() {
            let q = &self.q1f;
            for (name, v) in [
                ("q1f_n_present", &q.n_present),
                ("q1f_n_belong", &q.n_belong),
                ("q1f_n_interfered", &q.n_interfered),
                ("q1f_belong_share", &q.belong_share),
                ("q1f_interfered_share", &q.interfered_share),
                ("q1f_offset_median", &q.offset_median),
                ("q1f_offset_mad", &q.offset_mad),
                ("q1f_corr2d", &q.corr2d),
                ("q1f_fit_resid", &q.fit_resid),
                ("q1f_centre", &q.centre),
                ("q1f_width", &q.width),
                ("q1f_apex_shift_cycles", &q.apex_shift_cycles),
            ] {
                push_col(
                    name,
                    DataType::Float64,
                    false,
                    Arc::new(Float64Array::from(v[range.clone()].to_vec())),
                );
            }
            if cfg.q1_repick {
                push_col(
                    "q1f_apex_moved_s",
                    DataType::Float64,
                    false,
                    Arc::new(Float64Array::from(q.moved_s[range.clone()].to_vec())),
                );
            }
            let item_field = Arc::new(Field::new("item", DataType::Float32, true));
            let list_dt = DataType::List(item_field.clone());
            for (name, offs_s, vals_s) in [
                ("q1f_frag_class", &q.class_offs, &q.class_vals),
                ("q1f_frag_offset", &q.offset_offs, &q.offset_vals),
                ("q1f_frag_resid", &q.resid_offs, &q.resid_vals),
                ("q1f_frag_corr2d", &q.corr2d_offs, &q.corr2d_vals),
            ] {
                let (sub_offs, sub_vals) = if n == 0 || offs_s.is_empty() {
                    (vec![0i32], Vec::new())
                } else {
                    let base = offs_s[range.start];
                    let start = base as usize;
                    let end = offs_s[range.end] as usize;
                    let mut so = Vec::with_capacity(n + 1);
                    for &o in &offs_s[range.start..=range.end] {
                        so.push(o - base);
                    }
                    (so, vals_s[start..end].to_vec())
                };
                let arr = ListArray::new(
                    item_field.clone(),
                    OffsetBuffer::new(ScalarBuffer::from(sub_offs)),
                    Arc::new(Float32Array::from(sub_vals)),
                    None,
                );
                push_col(name, list_dt.clone(), true, Arc::new(arr));
            }
        }
        if cfg.q1_precursor && cfg.q1_fragments.on() {
            for (k, &name) in crate::stages::q1score::Q1P_COLUMNS.iter().enumerate() {
                push_col(
                    name,
                    DataType::Float64,
                    false,
                    Arc::new(Float64Array::from(self.q1f.q1p[k][range.clone()].to_vec())),
                );
            }
        }
        if cfg.q1_multiscale && cfg.q1_fragments.on() {
            let names = crate::stages::q1score::q1m_columns(cfg.q1_precursor);
            for (k, &name) in names.iter().enumerate() {
                let v = match self.q1f.q1m.get(k) {
                    Some(slot) if !slot.is_empty() => slot[range.clone()].to_vec(),
                    _ => Vec::new(),
                };
                push_col(
                    name,
                    DataType::Float64,
                    false,
                    Arc::new(Float64Array::from(v)),
                );
            }
        }
        if cfg.q1_dec_features && cfg.q1_fragments.on() {
            for (k, &name) in crate::stages::q1dec::Q1D_COLUMNS.iter().enumerate() {
                push_col(
                    name,
                    DataType::Float64,
                    false,
                    Arc::new(Float64Array::from(self.q1f.q1d[k][range.clone()].to_vec())),
                );
            }
        }
        let schema = Arc::new(Schema::new(fields));
        Ok(RecordBatch::try_new(schema, arrays)?)
    }
}

fn close_table_writer(w: TableWriter, hash_outputs: bool) -> Result<Written> {
    if hash_outputs {
        w.close_hashed()
    } else {
        Ok(Written {
            rows: w.close()?,
            content_hash: String::new(),
        })
    }
}

fn close_batch_writer(w: BatchWriter, hash_outputs: bool) -> Result<Written> {
    if hash_outputs {
        w.close_hashed()
    } else {
        Ok(Written {
            rows: w.close()?,
            content_hash: String::new(),
        })
    }
}

/// `psms_extracted` writer using [`BatchWriter`] with `PSM_ROW_GROUP_ROWS = 131_072` (`EI-17`).
///
/// Opens the writer lazily on the first `write_batch` so a chunk write fails on the push that
/// filled it. Streamed and unstreamed both emit `WRITE_TABLE_CHUNK_ROWS` batches with
/// identical schemas and row-group framing.
struct PsmStream {
    rows: PsmRows,
    streamed: bool,
    hash_outputs: bool,
    writer: Option<BatchWriter>,
    rows_written: u64,
    path: String,
    offset: u32,
    busy: std::time::Duration,
}

impl PsmStream {
    fn new(path: &str, streamed: bool, offset: u32, has_im: bool, hash_outputs: bool) -> PsmStream {
        PsmStream {
            rows: PsmRows {
                has_im,
                next_cap: if streamed { WRITE_TABLE_CHUNK_ROWS } else { 0 },
                ..PsmRows::default()
            },
            streamed,
            hash_outputs,
            writer: None,
            rows_written: 0,
            path: path.to_string(),
            offset,
            busy: std::time::Duration::ZERO,
        }
    }

    fn push(&mut self, r: CandOut, lib: &Library, cfg: &ExtractConfig) -> Result<()> {
        self.rows.push(r, cfg);
        if self.streamed && self.rows.len() == WRITE_TABLE_CHUNK_ROWS {
            let t = Instant::now();
            let batch = self
                .rows
                .take_batch(self.offset, lib, cfg, WRITE_TABLE_CHUNK_ROWS)?;
            let res = (|| -> Result<()> {
                let w = match self.writer.as_mut() {
                    Some(existing) => existing,
                    None => {
                        let opened = BatchWriter::with_options(
                            &self.path,
                            batch.schema(),
                            psm_write_options(self.hash_outputs),
                        )?;
                        self.writer.insert(opened)
                    }
                };
                if batch.num_rows() > 0 {
                    w.write(&batch)?;
                    self.rows_written += batch.num_rows() as u64;
                }
                Ok(())
            })();
            self.busy += t.elapsed();
            res?;
        }
        Ok(())
    }

    fn finish(
        mut self,
        lib: &Library,
        cfg: &ExtractConfig,
    ) -> Result<(Written, std::time::Duration)> {
        let t = Instant::now();
        let n = match self.writer.take() {
            Some(mut w) => {
                if self.rows.len() > 0 || self.rows_written == 0 {
                    let batch = self.rows.take_batch(self.offset, lib, cfg, 0)?;
                    if batch.num_rows() > 0 {
                        w.write(&batch)?;
                        self.rows_written += batch.num_rows() as u64;
                    }
                }
                close_batch_writer(w, self.hash_outputs)?
            }
            None => {
                let total = self.rows.len();
                let w = if total == 0 || self.streamed {
                    let batch = self.rows.take_batch(self.offset, lib, cfg, 0)?;
                    let mut opened = BatchWriter::with_options(
                        &self.path,
                        batch.schema(),
                        psm_write_options(self.hash_outputs),
                    )?;
                    if batch.num_rows() > 0 {
                        opened.write(&batch)?;
                    }
                    opened
                } else {
                    let mut opened: Option<BatchWriter> = None;
                    let mut start = 0usize;
                    while start < total {
                        let end = (start + WRITE_TABLE_CHUNK_ROWS).min(total);
                        let batch = self.rows.slice_batch(start..end, self.offset, lib, cfg)?;
                        let w = match opened.as_mut() {
                            Some(existing) => existing,
                            None => {
                                let w0 = BatchWriter::with_options(
                                    &self.path,
                                    batch.schema(),
                                    psm_write_options(self.hash_outputs),
                                )?;
                                opened.insert(w0)
                            }
                        };
                        w.write(&batch)?;
                        start = end;
                    }
                    opened.expect("total > 0 opens writer")
                };
                close_batch_writer(w, self.hash_outputs)?
            }
        };
        self.busy += t.elapsed();
        Ok((n, self.busy))
    }
}

fn close_chromatograms_opt<T>(
    w: TableWriter,
    psms: Result<T>,
    hash_outputs: bool,
) -> Result<(T, Written)> {
    match psms {
        Ok(t) => Ok((t, close_table_writer(w, hash_outputs)?)),
        Err(e) => {
            drop(w);
            Err(e)
        }
    }
}

#[cfg(test)]
fn close_chromatograms<T>(w: TableWriter, psms: Result<T>) -> Result<(T, Written)> {
    close_chromatograms_opt(w, psms, true)
}

/// Streaming writer for `psms_extracted.parquet.peaks.parquet` (`retain_top_peaks > 1`, `EI-07`).
/// Lazily opens its uncapped `TableWriter` on first flush (preserving `.peaks.parquet` byte
/// identity and creating no file if 0 peaks are emitted), lazily pre-sizes its 7 column `Vec`s
/// with `WRITE_TABLE_CHUNK_ROWS` across flushes (`EI-26`), and removes its temp file if dropped
/// unclosed.
struct PeakStream {
    path: String,
    offset: u32,
    writer: Option<TableWriter>,
    cid: Vec<u32>,
    rank: Vec<i32>,
    apex: Vec<f64>,
    start: Vec<f64>,
    end: Vec<f64>,
    ev: Vec<f64>,
    area: Vec<f64>,
}

impl PeakStream {
    fn new(path: String, offset: u32) -> Self {
        Self {
            path,
            offset,
            writer: None,
            cid: Vec::new(),
            rank: Vec::new(),
            apex: Vec::new(),
            start: Vec::new(),
            end: Vec::new(),
            ev: Vec::new(),
            area: Vec::new(),
        }
    }

    fn push(&mut self, cid: u32, pk: &(u8, f64, f64, f64, f64, f64)) -> Result<()> {
        if self.cid.is_empty() && self.cid.capacity() == 0 {
            let cap = WRITE_TABLE_CHUNK_ROWS;
            self.cid.reserve(cap);
            self.rank.reserve(cap);
            self.apex.reserve(cap);
            self.start.reserve(cap);
            self.end.reserve(cap);
            self.ev.reserve(cap);
            self.area.reserve(cap);
        }
        self.cid.push(cid + self.offset);
        self.rank.push(pk.0 as i32);
        self.apex.push(pk.1);
        self.start.push(pk.2);
        self.end.push(pk.3);
        self.ev.push(pk.4);
        self.area.push(pk.5);
        if self.cid.len() == WRITE_TABLE_CHUNK_ROWS {
            self.flush(true)?;
        }
        Ok(())
    }

    fn flush(&mut self, reallocate: bool) -> Result<()> {
        if self.cid.is_empty() {
            return Ok(());
        }
        let cap = if reallocate {
            WRITE_TABLE_CHUNK_ROWS
        } else {
            0
        };
        let w = self
            .writer
            .get_or_insert_with(|| TableWriter::new(&self.path));
        w.write_cols(vec![
            Col::U32(
                "candidate_id".into(),
                std::mem::replace(&mut self.cid, Vec::with_capacity(cap)),
            ),
            Col::I32(
                "peak_rank".into(),
                std::mem::replace(&mut self.rank, Vec::with_capacity(cap)),
            ),
            Col::F64(
                "apex_rt".into(),
                std::mem::replace(&mut self.apex, Vec::with_capacity(cap)),
            ),
            Col::F64(
                "start_rt".into(),
                std::mem::replace(&mut self.start, Vec::with_capacity(cap)),
            ),
            Col::F64(
                "end_rt".into(),
                std::mem::replace(&mut self.end, Vec::with_capacity(cap)),
            ),
            Col::F64(
                "evidence_count".into(),
                std::mem::replace(&mut self.ev, Vec::with_capacity(cap)),
            ),
            Col::F64(
                "area".into(),
                std::mem::replace(&mut self.area, Vec::with_capacity(cap)),
            ),
        ])?;
        Ok(())
    }

    fn finish(mut self) -> Result<Option<u64>> {
        if self.writer.is_none() && self.cid.is_empty() {
            return Ok(None);
        }
        self.flush(false)?;
        match self.writer.take() {
            Some(w) => Ok(Some(w.close()?)),
            None => Ok(None),
        }
    }
}

struct ExtractEvalCtx<'a, 'q> {
    cfg: &'a ExtractConfig,
    retrace_skeleton: Option<crate::stages::retrace::Skeleton>,
    lib: &'a Library,
    win: &'a RtWindows,
    guard: Guard<'a>,
    mass_off: &'a MassOffset,
    frag_tol: f64,
    has_im: bool,
    chrom_im: bool,
    is_v2: bool,
    support_min: f64,
    trace_pad_s: f64,
    scan_window: usize,
    ms1_scans: &'a Ms1Store<'a>,
    ms1_dir: &'a Ms1MzDir,
    ms1_rts: &'a [f64],
    rt_scan: &'a RtScanIndex<'a>,
    windows: &'a [GridWindow],
    window_im: &'a [Option<(f32, f32)>],
    window_max_width: f64,
    grid_slots: GridSlots,
    grid_slots_on: bool,
    q1f_ctx: Option<&'a q1frag::DecideAt<'q>>,
    q1t: bool,
    q1t_failed: &'a std::sync::atomic::AtomicU64,
    q1_dec_ctx: Option<crate::stages::q1dec::Q1DecCtx<'q>>,
    frag_dict_charge: &'a [u8],
    frag_dict_has_over_u8: bool,
    contested: &'a HashMap<u32, Contested>,
    skeleton_rows: &'a std::sync::atomic::AtomicU64,
    support_moved: &'a std::sync::atomic::AtomicU64,
    gate_score_moved: &'a std::sync::atomic::AtomicU64,
}

impl ExtractEvalCtx<'_, '_> {
    fn grid_slot_im(&self, cid: u32) -> Option<(f32, f32)> {
        if !self.grid_slots_on {
            return None;
        }
        let c = cid as usize;
        let point = match self.grid_slots {
            GridSlots::ImPoint => self.win.im_cal(c).map(|x| (x as f32, x as f32)),
            _ => None,
        };
        point.or_else(|| {
            let (lo, hi) = self.win.im_bounds(c)?;
            (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
        })
    }
}

/// Single-pass grid/sparse grouping into reusable buffers (`EI-15`). Skips `group_im`, which
/// is built lazily in [`eval_finish_from`] only when `ctx.chrom_im` actually needs it.
#[allow(clippy::too_many_arguments)]
fn eval_scan_groups_into<S: Ms2Source + ?Sized>(
    ctx: &ExtractEvalCtx<'_, '_>,
    scans: &S,
    cid: u32,
    hits: &mut [Hit],
    lo: f64,
    hi: f64,
    out_groups: &mut ScanGroups,
    out_grid: &mut Vec<f64>,
    cover_slots: &mut Vec<usize>,
    keep_slots: &mut Vec<usize>,
) -> usize {
    if !hits
        .windows(2)
        .all(|w| hit_rt(scans, &w[0]) <= hit_rt(scans, &w[1]))
    {
        hits.sort_by(|a, b| hit_rt(scans, a).total_cmp(&hit_rt(scans, b)));
    }
    let width = hits.iter().map(|h| h.frag as usize + 1).max().unwrap_or(0);
    out_grid.clear();
    if !ctx.windows.is_empty() {
        let pm = ctx.lib.prec_mz[cid as usize];
        let s = ctx
            .windows
            .partition_point(|w| w.0 < pm - ctx.window_max_width);
        let e = ctx.windows.partition_point(|w| w.0 <= pm);
        let mut covering = 0usize;
        let use_slots = match ctx.grid_slot_im(cid) {
            Some((ilo, ihi)) => {
                cover_slots.clear();
                for (k, w) in ctx.windows[s..e].iter().enumerate() {
                    if w.0 <= pm && pm <= w.1 {
                        cover_slots.push(s + k);
                    }
                }
                im_matched_slots_into(cover_slots, ctx.window_im, ilo, ihi, keep_slots);
                true
            }
            None => false,
        };
        for (k, (wl, wu, rts)) in ctx.windows[s..e].iter().enumerate() {
            let keep = if use_slots {
                keep_slots.contains(&(s + k))
            } else {
                *wl <= pm && pm <= *wu
            };
            if keep {
                let a = rts.partition_point(|&r| r < lo);
                let b = rts.partition_point(|&r| r <= hi);
                out_grid.extend_from_slice(&rts[a..b]);
                covering += 1;
            }
        }
        if covering > 1 {
            out_grid.sort_by(|a, b| a.total_cmp(b));
        }
        out_grid.dedup_by(|a, b| a.to_bits() == b.to_bits());
    }
    if !out_grid.is_empty() {
        out_groups.reset_empty_on(out_grid, width);
        let mut cur_group_rt: Option<f64> = None;
        let mut cur_grid_idx: Option<usize> = None;
        let mut grid_j = 0usize;
        for h in hits.iter() {
            let h_rt = hit_rt(scans, h);
            match cur_group_rt {
                Some(rt) if (rt - h_rt).abs() < 1e-9 => {
                    if let Some(gj) = cur_grid_idx {
                        out_groups.merge_max(gj, h.frag, h.inten);
                    }
                }
                _ => {
                    cur_group_rt = Some(h_rt);
                    while grid_j < out_grid.len() && out_grid[grid_j].total_cmp(&h_rt).is_lt() {
                        grid_j += 1;
                    }
                    if grid_j < out_grid.len() && out_grid[grid_j].to_bits() == h_rt.to_bits() {
                        let gj = grid_j;
                        cur_grid_idx = Some(gj);
                        grid_j += 1;
                        out_groups.insert(gj, h.frag, h.inten);
                    } else {
                        cur_grid_idx = None;
                    }
                }
            }
        }
    } else {
        out_groups.reset_sparse(width);
        for h in hits.iter() {
            let h_rt = hit_rt(scans, h);
            match out_groups.rt.last() {
                Some(&rt) if (rt - h_rt).abs() < 1e-9 => {
                    let i = out_groups.len() - 1;
                    out_groups.merge_max(i, h.frag, h.inten);
                }
                _ => {
                    out_groups.push_group(h_rt);
                    let i = out_groups.len() - 1;
                    out_groups.insert(i, h.frag, h.inten);
                }
            }
        }
    }
    width
}

/// Lazy per-(group, fragment) quantized 1/K0 builder invoked at most once per accepted
/// candidate when `ctx.chrom_im` actually emits a non-skeleton fragment row (`EI-15`).
/// `hits` must already be RT-sorted (guaranteed by [`eval_scan_groups_into`]).
fn build_group_im<S: Ms2Source + ?Sized>(
    scans: &S,
    hits: &[Hit],
    grid: &[f64],
    n_groups: usize,
    width: usize,
    out_im: &mut Vec<u16>,
    cur_max: &mut Vec<f32>,
) {
    out_im.clear();
    if n_groups == 0 || width == 0 {
        return;
    }
    out_im.resize(n_groups * width, 0);
    cur_max.clear();
    cur_max.resize(width, 0.0);
    let mut cur_group_rt: Option<f64> = None;
    let mut cur_gi: Option<usize> = None;
    let mut next_sparse_gi = 0usize;
    let mut grid_j = 0usize;
    for h in hits {
        let h_rt = hit_rt(scans, h);
        match cur_group_rt {
            Some(rt) if (rt - h_rt).abs() < 1e-9 => {
                if let Some(gi) = cur_gi {
                    let fu = h.frag as usize;
                    if h.inten > cur_max[fu] {
                        cur_max[fu] = h.inten;
                        out_im[gi * width + fu] = h.im;
                    }
                }
            }
            _ => {
                cur_group_rt = Some(h_rt);
                let gi_opt = if !grid.is_empty() {
                    while grid_j < grid.len() && grid[grid_j].total_cmp(&h_rt).is_lt() {
                        grid_j += 1;
                    }
                    if grid_j < grid.len() && grid[grid_j].to_bits() == h_rt.to_bits() {
                        let g = grid_j;
                        grid_j += 1;
                        Some(g)
                    } else {
                        None
                    }
                } else {
                    let g = next_sparse_gi;
                    next_sparse_gi += 1;
                    Some(g)
                };
                cur_gi = gi_opt;
                if let Some(gi) = gi_opt {
                    cur_max.fill(0.0);
                    let fu = h.frag as usize;
                    cur_max[fu] = h.inten;
                    out_im[gi * width + fu] = h.im;
                }
            }
        }
    }
}

/// Trim `ints` (and parallel `ims`) to `chromatograms::stored_run(&ints)`, zero-copy when
/// the whole slice is kept and empty without reallocating when all values are `+0.0`.
#[inline]
fn trim_trace_v2(ints: Vec<f32>, ims: Vec<f32>, chrom_im: bool) -> (Vec<f32>, Vec<f32>, u32, u32) {
    let n = ints.len();
    let (lo, hi) = crate::chromatograms::stored_run(&ints);
    let intensity = if lo == 0 && hi == n {
        ints
    } else if lo == hi {
        Vec::new()
    } else {
        ints[lo..hi].to_vec()
    };
    let im = if !chrom_im {
        Vec::new()
    } else if lo == 0 && hi == n {
        ims
    } else if lo == hi {
        Vec::new()
    } else {
        ims[lo..hi].to_vec()
    };
    (intensity, im, lo as u32, n as u32)
}

const Q1_SCAN_BATCH: usize = 64;

#[inline]
fn ms1_at_for(ctx: &ExtractEvalCtx<'_, '_>, precursor_mz: f64, charge: i32, rt: f64) -> Ms1Apex {
    if ctx.ms1_scans.is_empty() {
        return Ms1Apex::default();
    }
    let j = nearest_index(ctx.ms1_rts, rt);
    let h = ctx.cfg.ms1_scan_halfwidth;
    let z = charge as f64;
    let sp = ISOTOPE_SPACING / z;
    let sh = ctx.cfg.ms1_shift();
    let tol = prec_tol(ctx.cfg);
    let targets = [
        (precursor_mz - sp) * sh,
        precursor_mz * sh,
        (precursor_mz + sp) * sh,
        (precursor_mz + 2.0 * sp) * sh,
    ];
    let emit_ppm = ctx.cfg.emit_ms1_mass_error;
    let mut best = [0.0f32; 4];
    let mut best_ppm: Option<f64> = None;
    for k in ms1_neighbours(j, h, ctx.ms1_scans.len()) {
        let (s, p) = sum_near_4_dir(
            ctx.ms1_dir,
            k,
            ctx.ms1_scans.mz(k),
            ctx.ms1_scans.intensity(k),
            targets,
            tol,
            emit_ppm,
        );
        best[0] = best[0].max(s[0]);
        if s[1] > best[1] {
            best[1] = s[1];
            best_ppm = p;
        }
        best[2] = best[2].max(s[2]);
        best[3] = best[3].max(s[3]);
    }
    Ms1Apex {
        m1: Some(best[0] as f64),
        mono: Some(best[1] as f64),
        i1: Some(best[2] as f64),
        i2: Some(best[3] as f64),
        mono_ppm: best_ppm,
        scan_idx: Some(j),
    }
}

#[inline]
fn im_at_for<S: Ms2Source + ?Sized>(
    ctx: &ExtractEvalCtx<'_, '_>,
    scans: &S,
    cid: u32,
    precursor_mz: f64,
    rt: f64,
    known_ms1_j: Option<usize>,
    pts: &mut Vec<(f64, f64)>,
) -> ApexIm {
    if !ctx.has_im {
        return ApexIm::default();
    }
    ApexIm {
        im_pred_cal: ctx.win.im_cal(cid as usize),
        ..apex_im_stats(
            ctx.lib,
            scans,
            ctx.rt_scan,
            ctx.ms1_scans,
            ctx.ms1_dir,
            ctx.ms1_rts,
            ctx.guard,
            ctx.mass_off,
            ctx.frag_tol,
            ctx.cfg,
            cid,
            rt,
            precursor_mz,
            known_ms1_j,
            pts,
        )
    }
}

/// Per-Rayon-worker reusable buffers for `EI-12`, `EI-15`, and `EI-16`.
#[derive(Default)]
struct CandScratch {
    // EI-15: scan grouping & MBR inner filter
    inner_hits: Vec<Hit>,
    groups: ScanGroups,
    grid: Vec<f64>,
    padded_groups: ScanGroups,
    padded_grid: Vec<f64>,
    group_im: Vec<u16>,
    im_cur_max: Vec<f32>,
    cover_slots: Vec<usize>,
    keep_slots: Vec<usize>,
    // EI-15: apex & gate scoring
    counts: Vec<usize>,
    smoothed: Vec<f64>,
    sig_ord: Vec<usize>,
    sig_buf: Vec<u16>,
    pred_f64: Vec<f64>,
    pred_sp: Vec<f64>,
    pred_lnorm: Vec<f64>,
    obs_so: Vec<f64>,
    summed: Vec<f64>,
    count_prof: Vec<f32>,
    peak_scratch: crate::peaks::PeakScratch,
    enum_peaks: crate::peaks::PeakCache,
    im_pts: Vec<(f64, f64)>,
    wsum: FragWSum,
    name_ids: Vec<u16>,
    // EI-12: MS1 XIC workspace
    ms1_js: Vec<usize>,
    ms1_xic_bufs: [Vec<f32>; 3],
    ms1_memo: Vec<Option<[f32; 3]>>,
}

/// Disjoint mutable scratch slice bundle passed into [`eval_finish_from`].
struct FinishScratch<'s> {
    padded_groups: &'s mut ScanGroups,
    padded_grid: &'s mut Vec<f64>,
    group_im: &'s mut Vec<u16>,
    im_cur_max: &'s mut Vec<f32>,
    cover_slots: &'s mut Vec<usize>,
    keep_slots: &'s mut Vec<usize>,
    count_prof: &'s mut Vec<f32>,
    peak_scratch: &'s mut crate::peaks::PeakScratch,
    im_pts: &'s mut Vec<(f64, f64)>,
    name_ids: &'s mut Vec<u16>,
    ms1_js: &'s mut Vec<usize>,
    ms1_xic_bufs: &'s mut [Vec<f32>; 3],
    ms1_memo: &'s mut Vec<Option<[f32; 3]>>,
}

/// Recycled heap buffers carried across Q1 microbatch items (`EI-15`).
#[derive(Default)]
struct PreQ1Buf {
    groups: ScanGroups,
    grid: Vec<f64>,
    counts: Vec<usize>,
    wsum: FragWSum,
    enum_peaks: crate::peaks::PeakCache,
}

fn cand_peaks_k_max(ctx: &ExtractEvalCtx<'_, '_>) -> usize {
    let cfg = ctx.cfg;
    let mut k = 0usize;
    if cfg.gate_min_score > 0.0 && cfg.gate_min_score_peaks > 1 {
        k = k.max(cfg.gate_min_score_peaks);
    }
    if ctx.support_min > 0.0 && cfg.gate_support_peaks > 1 {
        k = k.max(cfg.gate_support_peaks);
    }
    if cfg.q1_fragments.on() && cfg.q1_repick {
        k = k.max(cfg.q1_repick_peaks);
    }
    if cfg.retain_top_peaks > 1 {
        k = k.max(cfg.retain_top_peaks);
    }
    if cfg.promote_top_peaks > 1 {
        k = k.max(cfg.promote_top_peaks);
    }
    k
}

/// `Copy` scalar metadata returned by [`eval_pre_q1_into`].
#[derive(Clone, Copy)]
struct PreQ1Meta {
    cid: u32,
    lo_c: f64,
    hi_c: f64,
    n_distinct: usize,
    best_run: usize,
    fmzs0_len: usize,
    width: usize,
    apex_rt: f64,
    apex_sum: f32,
    apex_gi: Option<usize>,
    o_ms1: Ms1Apex,
    im0: ApexIm,
    gate_apex: f64,
    gate_peak_spectral: f64,
    gate_coelution: f64,
    gate_spectral_entropy: f64,
    gate_window_mean: f64,
    is_padded: bool,
    count_prof_ready: bool,
}

struct Q1WorkerScratch {
    cand: CandScratch,
    pre_pool: Vec<PreQ1Buf>,
    frag_z: Vec<u8>,
    cand_q1t: q1frag::CandQ1,
    decide_scratch: q1frag::DecideScratch,
    cand_tables: q1frag::CandTables,
    patch_cache: q1frag::PatchCache,
    own_patch: q1frag::Patch,
    own_dec: q1frag::Decision,
    best_patch: q1frag::Patch,
    best_dec: q1frag::Decision,
    tmp_patch: q1frag::Patch,
    tmp_dec: q1frag::Decision,
    prec_patch: q1frag::Patch,
    qf_buf: Vec<f64>,
    q1d_centres: Vec<f64>,
    q1d_scratch: crate::stages::q1dec::Q1DecScratch,
    cycles_buf: Vec<u32>,
}

impl Default for Q1WorkerScratch {
    fn default() -> Self {
        let mut q1d_scratch = crate::stages::q1dec::Q1DecScratch::new();
        q1d_scratch.clear_cache();
        Self {
            cand: CandScratch::default(),
            pre_pool: Vec::new(),
            frag_z: Vec::new(),
            cand_q1t: q1frag::CandQ1 {
                sp: 0.0,
                centre: 0.0,
                frags: Vec::new(),
            },
            decide_scratch: q1frag::DecideScratch::default(),
            cand_tables: q1frag::CandTables::default(),
            patch_cache: q1frag::PatchCache::default(),
            own_patch: q1frag::Patch::default(),
            own_dec: q1frag::Decision::default(),
            best_patch: q1frag::Patch::default(),
            best_dec: q1frag::Decision::default(),
            tmp_patch: q1frag::Patch::default(),
            tmp_dec: q1frag::Decision::default(),
            prec_patch: q1frag::Patch::default(),
            qf_buf: Vec::new(),
            q1d_centres: Vec::new(),
            q1d_scratch,
            cycles_buf: Vec::new(),
        }
    }
}

struct Q1BatchItem<'h> {
    meta: PreQ1Meta,
    buf: PreQ1Buf,
    orig_hits: &'h mut [Hit],
    q1f_cand: q1frag::CandQ1,
    q1p_cand: Option<q1frag::CandQ1>,
    own_si: Option<usize>,
    own_c0: Option<u32>,
    s0: u32,
    ns: usize,
    alts: Vec<(usize, u32)>,
    union_cycles: Vec<u32>,
}

fn eval_pre_q1_into<S: Ms2Source + ?Sized>(
    ctx: &ExtractEvalCtx<'_, '_>,
    scans: &S,
    cid: u32,
    hits: &mut [Hit],
    sc: &mut CandScratch,
) -> Option<PreQ1Meta> {
    let cfg = ctx.cfg;
    let lib = ctx.lib;
    sc.enum_peaks.clear();
    let rt_cal = &ctx.win.rt_cal[..];
    let (lo_c, hi_c) = ctx.win.rt_bounds(cid as usize);
    let min_matched = cfg.presence_min_matched.max(1);
    let mut distinct = FragSet::default();
    let is_padded = ctx.trace_pad_s > 0.0;
    let n_distinct = if is_padded {
        for h in hits.iter() {
            let t = hit_rt(scans, h);
            if !(t < lo_c || t > hi_c) {
                distinct.insert(h.frag);
            }
        }
        let n = distinct.len();
        if n < min_matched {
            return None;
        }
        sc.inner_hits.clear();
        sc.inner_hits.extend(
            hits.iter()
                .filter(|h| {
                    let t = hit_rt(scans, h);
                    !(t < lo_c || t > hi_c)
                })
                .copied(),
        );
        n
    } else {
        for h in hits.iter() {
            distinct.insert(h.frag);
        }
        let n = distinct.len();
        if n < min_matched {
            return None;
        }
        n
    };
    let active_hits: &mut [Hit] = if is_padded {
        &mut sc.inner_hits[..]
    } else {
        hits
    };
    let width = eval_scan_groups_into(
        ctx,
        scans,
        cid,
        active_hits,
        lo_c,
        hi_c,
        &mut sc.groups,
        &mut sc.grid,
        &mut sc.cover_slots,
        &mut sc.keep_slots,
    );
    let (fmzs0, fints0, _) = lib.cand_frags(cid);
    sc.counts.clear();
    sc.counts
        .extend((0..sc.groups.len()).map(|i| sc.groups.count(i)));
    let w = cfg.apex_count_window.max(1);
    let r = w / 2;
    let sigma = cfg.apex_gaussian_sigma_scans;
    let smoothed: Vec<f64>;
    let smoothed_slice: &[f64] = if sigma > 0.0 {
        smoothed = gaussian_smoothed(&sc.counts, sigma);
        &smoothed
    } else if w <= 1 {
        sc.smoothed.clear();
        sc.smoothed.extend(sc.counts.iter().map(|&c| c as f64));
        &sc.smoothed
    } else {
        sc.smoothed.clear();
        sc.smoothed.reserve(sc.counts.len());
        let n_c = sc.counts.len();
        for i in 0..n_c {
            let lo = i.saturating_sub(r);
            let hi = (i + r).min(n_c - 1);
            sc.smoothed
                .push(sc.counts[lo..=hi].iter().sum::<usize>() as f64);
        }
        &sc.smoothed
    };
    let maxc = smoothed_slice.iter().copied().fold(0.0f64, f64::max);
    let thresh = (maxc - cfg.apex_count_tol as f64).max(0.0);
    let rt_prior_sigma = cfg.apex_rt_prior_s;
    let rt_cal_c = rt_cal[cid as usize];
    let use_prior = rt_prior_sigma > 0.0 && rt_cal_c > 0.0;
    let k_sig = if cfg.apex_top_fragments > 0 {
        cfg.apex_top_fragments
    } else {
        3
    };
    top_k_sig(fints0, k_sig, &mut sc.sig_ord, &mut sc.sig_buf);
    let prior_at = |i: usize| -> f32 {
        if use_prior {
            (-0.5 * ((sc.groups.rt(i) - rt_cal_c) / rt_prior_sigma).powi(2)).exp() as f32
        } else {
            1.0
        }
    };
    let (apex_rt, apex_sum, apex_gi) = match pick_apex(
        &sc.counts,
        smoothed_slice,
        thresh,
        |i| sc.sig_buf.iter().map(|&o| sc.groups.or_zero(i, o)).sum(),
        prior_at,
        cfg.apex_refine_intensity.then_some(r),
    ) {
        Some(i) => {
            let rt = sc.groups.rt(i);
            let mut gi = i;
            while gi > 0 && (sc.groups.rt(gi - 1) - rt).abs() < 1e-9 {
                gi -= 1;
            }
            (rt, sc.groups.sum(i), Some(gi))
        }
        None => {
            let rt = sc.groups.rt(0);
            (rt, 0.0, ((sc.groups.rt(0) - rt).abs() < 1e-9).then_some(0))
        }
    };

    let mut best_run = 0usize;
    let mut cur = 0usize;
    let min_coel = cfg.presence_min_coelution.max(1);
    for &n_here in &sc.counts {
        if n_here >= min_coel {
            cur += 1;
            best_run = best_run.max(cur);
        } else {
            cur = 0;
        }
    }
    let matched_fraction = n_distinct as f64 / (fmzs0.len().max(1) as f64);
    if n_distinct < cfg.presence_min_fragments.max(1)
        || best_run < ctx.scan_window
        || best_run < cfg.min_coelution_run
        || matched_fraction < cfg.min_matched_fraction
    {
        return None;
    }
    let c = lib.ion(cid);
    let ms1_at = |rt: f64| ms1_at_for(ctx, c.precursor_mz, c.charge, rt);
    let need_pred_stats = (cfg.gate_min_score > 0.0
        && matches!(
            cfg.gate_mode,
            GateMode::WindowMean
                | GateMode::WindowEntropy
                | GateMode::SpectralEntropy
                | GateMode::ApexPearson
        ))
        || ctx.support_min > 0.0
        || cfg.emit_gate_diagnostics;
    let pred_stats_opt = need_pred_stats
        .then(|| PredWindowStats::from_f32(fints0, &mut sc.pred_sp, &mut sc.pred_lnorm));
    let need_summed = need_pred_stats || matches!(cfg.gate_mode, GateMode::ApexPearson);
    if need_summed {
        sc.summed.clear();
        sc.summed.resize(fints0.len(), 0.0);
    }
    let need_pred_f64 = (cfg.gate_min_score > 0.0 && cfg.gate_mode == GateMode::ApexPearson)
        || cfg.emit_gate_diagnostics;
    if need_pred_f64 {
        sc.pred_f64.clear();
        sc.pred_f64.extend(fints0.iter().map(|&x| x as f64));
    }
    let mut count_prof_ready = false;
    let below = |score: f64, min: f64| {
        !matches!(
            score.partial_cmp(&min),
            Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
        )
    };
    let mut wm_cache: Option<f64> = None;
    let compute_wm =
        |rt: f64, known_gi: Option<usize>, summed: &mut [f64], obs_so: &mut Vec<f64>| -> f64 {
            window_summed_into(&sc.groups, &sc.grid, rt, known_gi, summed);
            let ps = pred_stats_opt.as_ref().expect("pred_stats built");
            window_mean_score_fast(
                summed,
                |k| fints0[k] as f64,
                ps,
                &sc.pred_sp,
                &sc.pred_lnorm,
                obs_so,
                rt,
                rt_cal[cid as usize],
                lo_c,
                hi_c,
                cfg.gate_rt_weight,
            )
        };
    let (apex_rt, apex_sum, apex_gi, o_ms1, gate_moved_wm) = if cfg.gate_min_score > 0.0 {
        let rejected = match cfg.gate_mode {
            GateMode::ApexPearson => match apex_gi {
                Some(gi) => {
                    for (k, slot) in sc.summed.iter_mut().enumerate() {
                        *slot = sc.groups.or_zero(gi, k as u16) as f64;
                    }
                    below(
                        crate::stats::pearson(&sc.summed, &sc.pred_f64),
                        cfg.gate_min_score,
                    )
                }
                None => below(1.0, cfg.gate_min_score),
            },
            GateMode::PeakSpectral => below(
                peak_spectral_score(&sc.groups, &sc.sig_buf, fints0),
                cfg.gate_min_score,
            ),
            GateMode::SpectralEntropy => match apex_gi {
                Some(gi) => {
                    for (k, slot) in sc.summed.iter_mut().enumerate() {
                        *slot = sc.groups.or_zero(gi, k as u16) as f64;
                    }
                    let ps = pred_stats_opt.as_ref().expect("pred_stats built");
                    let e = spectral_entropy_similarity_sqrt_fast(
                        &sc.summed,
                        ps,
                        &sc.pred_lnorm,
                        &mut sc.obs_so,
                    );
                    below(e, cfg.gate_min_score)
                }
                None => below(1.0, cfg.gate_min_score),
            },
            GateMode::Coelution => {
                let dvec = distinct.to_vec();
                below(
                    coelution_gate_score(&sc.groups, &dvec, &sc.sig_buf, fints0),
                    cfg.gate_min_score,
                )
            }
            GateMode::WindowEntropy => {
                window_summed_into(&sc.groups, &sc.grid, apex_rt, apex_gi, &mut sc.summed);
                let e = if sc.summed.iter().all(|&v| v <= 0.0) {
                    0.0
                } else {
                    let ps = pred_stats_opt.as_ref().expect("pred_stats built");
                    spectral_entropy_similarity_sqrt_fast(
                        &sc.summed,
                        ps,
                        &sc.pred_lnorm,
                        &mut sc.obs_so,
                    )
                };
                below(e, cfg.gate_min_score)
            }
            GateMode::WindowMean => {
                let wm = compute_wm(apex_rt, apex_gi, &mut sc.summed, &mut sc.obs_so);
                wm_cache = Some(wm);
                below(wm, cfg.gate_min_score)
            }
            GateMode::Combined => {
                let ps_sc = peak_spectral_score(&sc.groups, &sc.sig_buf, fints0);
                if below(ps_sc, cfg.gate_min_score) {
                    true
                } else {
                    let dvec = distinct.to_vec();
                    below(
                        coelution_gate_score(&sc.groups, &dvec, &sc.sig_buf, fints0),
                        cfg.gate_coelution_min,
                    )
                }
            }
        };
        if !rejected {
            (apex_rt, apex_sum, apex_gi, ms1_at(apex_rt), None)
        } else {
            let rescued_by_ms1 = if cfg.ms1_rescue {
                let ms1 = ms1_at(apex_rt);
                if ms1_has_support(ms1.mono, ms1.i1, c.precursor_mz, c.charge) {
                    Some(ms1)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(ms1) = rescued_by_ms1 {
                (apex_rt, apex_sum, apex_gi, ms1, None)
            } else if let Some(ps) = pred_stats_opt.as_ref() {
                if cfg.gate_min_score_peaks <= 1
                    || sc.groups.is_empty()
                    || matches!(
                        cfg.gate_mode,
                        GateMode::PeakSpectral | GateMode::Coelution | GateMode::Combined
                    )
                {
                    return None;
                }
                let peaks_k_max = cand_peaks_k_max(ctx);
                let rescue_peaks = ensure_count_peaks(
                    &mut sc.enum_peaks,
                    &mut sc.peak_scratch,
                    &mut sc.count_prof,
                    &mut count_prof_ready,
                    &sc.counts,
                    cfg.gate_min_score_peaks,
                    peaks_k_max,
                );
                if let Some((best_gi, best_sc)) = rescue_gate_min_score_with_peaks(
                    &sc.groups,
                    &sc.grid,
                    fints0,
                    ps,
                    &sc.pred_sp,
                    &sc.pred_lnorm,
                    &mut sc.obs_so,
                    &mut sc.summed,
                    &mut sc.pred_f64,
                    apex_rt,
                    rt_cal[cid as usize],
                    lo_c,
                    hi_c,
                    cfg.gate_mode,
                    cfg.gate_min_score,
                    cfg.gate_rt_weight,
                    rescue_peaks,
                ) {
                    ctx.gate_score_moved
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let new_rt = sc.groups.rt(best_gi);
                    let new_ms1 = ms1_at(new_rt);
                    let wm = if cfg.gate_mode == GateMode::WindowMean {
                        best_sc
                    } else {
                        compute_wm(new_rt, Some(best_gi), &mut sc.summed, &mut sc.obs_so)
                    };
                    (
                        new_rt,
                        sc.groups.sum(best_gi),
                        Some(best_gi),
                        new_ms1,
                        Some(wm),
                    )
                } else {
                    return None;
                }
            } else {
                // `PeakSpectral`, `Coelution`, and `Combined` always return `None` from rescue.
                return None;
            }
        }
    } else {
        (apex_rt, apex_sum, apex_gi, ms1_at(apex_rt), None)
    };
    let mut im0_cached: Option<ApexIm> = None;
    let mut im0_of = |pts: &mut Vec<(f64, f64)>| -> ApexIm {
        *im0_cached.get_or_insert_with(|| {
            im_at_for(
                ctx,
                scans,
                cid,
                c.precursor_mz,
                apex_rt,
                o_ms1.scan_idx,
                pts,
            )
        })
    };
    let support_base = |wm: f64, sum: f32, mono: Option<f64>, i1: Option<f64>, i2: Option<f64>| {
        let ms1 = match (mono, i1, i2) {
            (Some(mono), Some(_), Some(_)) => (1.0 + mono.max(0.0)).ln(),
            _ => 0.0,
        };
        let ln_apex = (1.0 + (sum as f64).max(0.0)).ln();
        if ctx.has_im {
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
            - GATE_IM_MS1_ERR_WEIGHT * abs_diff(e.ms1_apex_im, e.apex_im, GATE_IM_MS1_ERR_MISSING)
    };
    type Moved = (usize, Ms1Apex, ApexIm);
    let mut moved: Option<Moved> = None;
    if ctx.support_min > 0.0 {
        let wm0 = match gate_moved_wm {
            Some(wm) => wm,
            None => match wm_cache {
                Some(wm) => wm,
                None => {
                    let wm = compute_wm(apex_rt, apex_gi, &mut sc.summed, &mut sc.obs_so);
                    wm_cache = Some(wm);
                    wm
                }
            },
        };
        let base = support_base(wm0, apex_sum, o_ms1.mono, o_ms1.i1, o_ms1.i2);
        let failed = if below(base, ctx.support_min) {
            true
        } else if ctx.has_im {
            below(support_im(base, &im0_of(&mut sc.im_pts)), ctx.support_min)
        } else {
            false
        };
        if failed {
            if cfg.gate_support_peaks <= 1 || sc.groups.is_empty() {
                return None;
            }
            let peaks_k_max = cand_peaks_k_max(ctx);
            let support_peaks = ensure_count_peaks(
                &mut sc.enum_peaks,
                &mut sc.peak_scratch,
                &mut sc.count_prof,
                &mut count_prof_ready,
                &sc.counts,
                cfg.gate_support_peaks,
                peaks_k_max,
            );
            let mut best: Option<(f64, Moved)> = None;
            for pk in support_peaks {
                let (gi, rt) = (pk.apex_idx, sc.groups.rt(pk.apex_idx));
                if rt.to_bits() == apex_rt.to_bits() {
                    continue;
                }
                let wm = compute_wm(rt, Some(gi), &mut sc.summed, &mut sc.obs_so);
                if below(wm, cfg.gate_min_score) {
                    continue;
                }
                let ms1 = ms1_at(rt);
                let base = support_base(wm, sc.groups.sum(gi), ms1.mono, ms1.i1, ms1.i2);
                if below(base, ctx.support_min) {
                    continue;
                }
                let e = im_at_for(
                    ctx,
                    scans,
                    cid,
                    c.precursor_mz,
                    rt,
                    ms1.scan_idx,
                    &mut sc.im_pts,
                );
                let score = if ctx.has_im {
                    support_im(base, &e)
                } else {
                    base
                };
                if score >= ctx.support_min && best.as_ref().is_none_or(|b| score > b.0) {
                    best = Some((score, (gi, ms1, e)));
                }
            }
            match best {
                Some((_, m)) => moved = Some(m),
                None => return None,
            }
            ctx.support_moved
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let (apex_rt, apex_sum, apex_gi, o_ms1) = match &moved {
        Some((gi, ms1, _)) => (sc.groups.rt(*gi), sc.groups.sum(*gi), Some(*gi), *ms1),
        None => (apex_rt, apex_sum, apex_gi, o_ms1),
    };
    let (gate_apex, gate_peak_spectral, gate_coelution, gate_spectral_entropy, gate_window_mean) =
        if cfg.emit_gate_diagnostics {
            let (ga, ge) = match apex_gi {
                Some(gi) => {
                    for (k, slot) in sc.summed.iter_mut().enumerate() {
                        *slot = sc.groups.or_zero(gi, k as u16) as f64;
                    }
                    let ps = pred_stats_opt.as_ref().expect("pred_stats built");
                    (
                        crate::stats::pearson(&sc.summed, &sc.pred_f64),
                        spectral_entropy_similarity_sqrt_fast(
                            &sc.summed,
                            ps,
                            &sc.pred_lnorm,
                            &mut sc.obs_so,
                        ),
                    )
                }
                None => (1.0, 1.0),
            };
            let gps = peak_spectral_score(&sc.groups, &sc.sig_buf, fints0);
            let dvec = distinct.to_vec();
            let gc = coelution_gate_score(&sc.groups, &dvec, &sc.sig_buf, fints0);
            let wm = match wm_cache {
                Some(wm) => wm,
                None => compute_wm(apex_rt, apex_gi, &mut sc.summed, &mut sc.obs_so),
            };
            (ga, gps, gc, ge, wm)
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0)
        };
    let im0 = match moved {
        Some((_, _, e)) => e,
        None => im0_of(&mut sc.im_pts),
    };
    sc.wsum.reset(fmzs0.len());
    let wslice = sc.wsum.as_mut_slice(fmzs0.len());
    for h in active_hits.iter() {
        if let Some(e) = wslice.get_mut(h.frag as usize) {
            e.0 += h.obs_mz as f64 * h.inten as f64;
            e.1 += h.inten as f64;
        }
    }
    Some(PreQ1Meta {
        cid,
        lo_c,
        hi_c,
        n_distinct,
        best_run,
        fmzs0_len: fmzs0.len(),
        width,
        apex_rt,
        apex_sum,
        apex_gi,
        o_ms1,
        im0,
        gate_apex,
        gate_peak_spectral,
        gate_coelution,
        gate_spectral_entropy,
        gate_window_mean,
        is_padded,
        count_prof_ready,
    })
}

struct Q1FinishCtx<'w, 'q> {
    x: &'w q1frag::DecideAt<'q>,
    q1f_cand: &'w q1frag::CandQ1,
    q1p_cand: Option<&'w q1frag::CandQ1>,
    frag_z: &'w mut Vec<u8>,
    cand_q1t: &'w mut q1frag::CandQ1,
    decide_scratch: &'w mut q1frag::DecideScratch,
    cand_tables: &'w mut q1frag::CandTables,
    patch_cache: &'w mut q1frag::PatchCache,
    tmp_patch: &'w mut q1frag::Patch,
    tmp_dec: &'w mut q1frag::Decision,
    prec_patch: &'w mut q1frag::Patch,
    qf_buf: &'w mut Vec<f64>,
    q1d_centres: &'w mut Vec<f64>,
    q1d_scratch: &'w mut crate::stages::q1dec::Q1DecScratch,
}

#[allow(clippy::too_many_arguments)]
fn eval_finish_from<S: Ms2Source + ?Sized>(
    ctx: &ExtractEvalCtx<'_, '_>,
    scans: &S,
    meta: PreQ1Meta,
    groups: &ScanGroups,
    grid: &[f64],
    counts: &[usize],
    wsum: &[(f64, f64)],
    orig_hits: &mut [Hit],
    row_apex_rt: f64,
    row_apex_sum: f32,
    row_ms1: Ms1Apex,
    q1f_out: Option<q1frag::Q1fRow>,
    mut q1_ctx: Option<Q1FinishCtx<'_, '_>>,
    fs: &mut FinishScratch<'_>,
    mut count_prof_ready: bool,
    enum_peaks: &mut crate::peaks::PeakCache,
    out: &mut Vec<CandOut>,
) {
    let cfg = ctx.cfg;
    let lib = ctx.lib;
    let rt_cal = &ctx.win.rt_cal[..];
    let PreQ1Meta {
        cid,
        lo_c,
        hi_c,
        n_distinct,
        best_run,
        fmzs0_len,
        width,
        apex_rt,
        apex_gi,
        im0,
        gate_apex,
        gate_peak_spectral,
        gate_coelution,
        gate_spectral_entropy,
        gate_window_mean,
        is_padded,
        ..
    } = meta;
    let c = lib.ion(cid);
    let cst = ctx.contested.get(&cid).copied().unwrap_or_default();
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
    let (fmzs, fints, name_ids) = lib.cand_frags(cid);
    name_ids.map_into(fs.name_ids, |n| n);
    let fnames = &fs.name_ids[..];
    let skel_centre = match im0.apex_im.filter(|v| v.is_finite()) {
        Some(v) => v,
        None => im0.im_pred_cal.unwrap_or(f64::NAN),
    };
    let mut skel_rows = 0u64;
    let mut chrom_rows: Vec<ChromRow> = Vec::with_capacity(
        fmzs.len()
            + if !ctx.ms1_scans.is_empty() && !grid.is_empty() {
                3
            } else {
                0
            },
    );
    let t_width = if is_padded {
        eval_scan_groups_into(
            ctx,
            scans,
            cid,
            orig_hits,
            lo_c - ctx.trace_pad_s,
            hi_c + ctx.trace_pad_s,
            fs.padded_groups,
            fs.padded_grid,
            fs.cover_slots,
            fs.keep_slots,
        )
    } else {
        width
    };
    let (t_groups, t_grid): (&ScanGroups, &[f64]) = if is_padded {
        (&*fs.padded_groups, fs.padded_grid.as_slice())
    } else {
        (groups, grid)
    };
    let mut group_im_ready = false;
    let mut observed = FragSet::default();
    for i in 0..groups.len() {
        for f in groups.frags(i) {
            observed.insert(f);
        }
    }
    let chrom_axis: Vec<f32> = t_grid
        .iter()
        .map(|&r| trace_rt(r, lo_c, hi_c, is_padded))
        .collect();
    for fi in 0..fmzs.len() {
        let frag = fi as u16;
        let (sm, sw) = wsum[fi];
        let obs_mz = if sw > 0.0 { sm / sw } else { fmzs[fi] as f64 };
        let is_obs = observed.contains(frag);
        let skeleton_grid = is_obs
            && !t_grid.is_empty()
            && ctx.retrace_skeleton.is_some_and(|k| {
                k.zeroes(
                    true,
                    c.precursor_mz,
                    skel_centre,
                    fmzs[fi] as f64,
                    lib.frag_name_str(fnames[fi]),
                    fints[fi],
                )
            });
        let trace = if !is_obs {
            ChromTrace::Empty {
                uses_shared_axis: false,
                trace_len: 0,
            }
        } else if skeleton_grid {
            skel_rows += 1;
            ChromTrace::Empty {
                uses_shared_axis: true,
                trace_len: t_groups.len() as u32,
            }
        } else if !t_grid.is_empty() {
            let n = t_groups.len();
            if ctx.is_v2 {
                let (lo, hi, ints) = t_groups.trimmed_trace(frag);
                if lo == hi {
                    ChromTrace::Empty {
                        uses_shared_axis: true,
                        trace_len: n as u32,
                    }
                } else {
                    let ims = if ctx.chrom_im {
                        if !group_im_ready {
                            build_group_im(
                                scans,
                                orig_hits,
                                t_grid,
                                n,
                                t_width,
                                fs.group_im,
                                fs.im_cur_max,
                            );
                            group_im_ready = true;
                        }
                        let mut v = Vec::with_capacity(ints.len());
                        for (k, &val) in ints.iter().enumerate() {
                            v.push(if val.to_bits() == 0 {
                                0.0
                            } else {
                                fs.group_im[(lo + k) * t_width + fi] as f32 * 1e-4
                            });
                        }
                        v
                    } else {
                        Vec::new()
                    };
                    ChromTrace::Grid {
                        intensity: ints,
                        im: ims,
                        trace_offset: lo as u32,
                        trace_len: n as u32,
                    }
                }
            } else {
                let ints: Vec<f32> = (0..n).map(|i| t_groups.or_zero(i, frag)).collect();
                let ims = if ctx.chrom_im {
                    if !group_im_ready {
                        build_group_im(
                            scans,
                            orig_hits,
                            t_grid,
                            n,
                            t_width,
                            fs.group_im,
                            fs.im_cur_max,
                        );
                        group_im_ready = true;
                    }
                    let mut v = Vec::with_capacity(n);
                    for (gi, &val) in ints.iter().enumerate() {
                        v.push(if val.to_bits() == 0 {
                            0.0
                        } else {
                            fs.group_im[gi * t_width + fi] as f32 * 1e-4
                        });
                    }
                    v
                } else {
                    Vec::new()
                };
                ChromTrace::Grid {
                    intensity: ints,
                    im: ims,
                    trace_offset: 0,
                    trace_len: n as u32,
                }
            }
        } else if let Some(k) = ctx.retrace_skeleton {
            let mut rts: Vec<f32> = Vec::new();
            for i in 0..t_groups.len() {
                if t_groups.present(i, fi) {
                    rts.push(trace_rt(t_groups.rt(i), lo_c, hi_c, is_padded));
                }
            }
            let name = lib.frag_name_str(fnames[fi]);
            if k.zeroes(
                !rts.is_empty(),
                c.precursor_mz,
                skel_centre,
                fmzs[fi] as f64,
                name,
                fints[fi],
            ) {
                skel_rows += 1;
                let n = rts.len();
                if ctx.is_v2 {
                    ChromTrace::Sparse(Box::new(SparseTrace {
                        own_rt: rts,
                        intensity: Vec::new(),
                        im: Vec::new(),
                        trace_offset: 0,
                        trace_len: n as u32,
                    }))
                } else {
                    ChromTrace::Sparse(Box::new(SparseTrace {
                        own_rt: rts,
                        intensity: vec![0.0; n],
                        im: if ctx.chrom_im {
                            vec![0.0; n]
                        } else {
                            Vec::new()
                        },
                        trace_offset: 0,
                        trace_len: n as u32,
                    }))
                }
            } else {
                let mut ints: Vec<f32> = Vec::with_capacity(rts.len());
                let mut ims: Vec<f32> = if ctx.chrom_im {
                    if !group_im_ready {
                        build_group_im(
                            scans,
                            orig_hits,
                            t_grid,
                            t_groups.len(),
                            t_width,
                            fs.group_im,
                            fs.im_cur_max,
                        );
                        group_im_ready = true;
                    }
                    Vec::with_capacity(rts.len())
                } else {
                    Vec::new()
                };
                for i in 0..t_groups.len() {
                    if let Some(v) = t_groups.get(i, frag) {
                        ints.push(v);
                        if ctx.chrom_im {
                            ims.push(if v.to_bits() == 0 {
                                0.0
                            } else {
                                fs.group_im[i * t_width + fi] as f32 * 1e-4
                            });
                        }
                    }
                }
                let (ints, ims, off, len) = if ctx.is_v2 {
                    trim_trace_v2(ints, ims, ctx.chrom_im)
                } else {
                    let n = ints.len() as u32;
                    (ints, ims, 0, n)
                };
                ChromTrace::Sparse(Box::new(SparseTrace {
                    own_rt: rts,
                    intensity: ints,
                    im: ims,
                    trace_offset: off,
                    trace_len: len,
                }))
            }
        } else {
            let mut rts: Vec<f32> = Vec::new();
            let mut ints: Vec<f32> = Vec::new();
            let mut ims: Vec<f32> = Vec::new();
            if ctx.chrom_im && !group_im_ready {
                build_group_im(
                    scans,
                    orig_hits,
                    t_grid,
                    t_groups.len(),
                    t_width,
                    fs.group_im,
                    fs.im_cur_max,
                );
                group_im_ready = true;
            }
            for i in 0..t_groups.len() {
                if let Some(v) = t_groups.get(i, frag) {
                    rts.push(trace_rt(t_groups.rt(i), lo_c, hi_c, is_padded));
                    ints.push(v);
                    if ctx.chrom_im {
                        ims.push(if v.to_bits() == 0 {
                            0.0
                        } else {
                            fs.group_im[i * t_width + fi] as f32 * 1e-4
                        });
                    }
                }
            }
            let (ints, ims, off, len) = if ctx.is_v2 {
                trim_trace_v2(ints, ims, ctx.chrom_im)
            } else {
                let n = ints.len() as u32;
                (ints, ims, 0, n)
            };
            ChromTrace::Sparse(Box::new(SparseTrace {
                own_rt: rts,
                intensity: ints,
                im: ims,
                trace_offset: off,
                trace_len: len,
            }))
        };
        chrom_rows.push(ChromRow {
            name: FragName::Lib(fnames[fi]),
            frag_mz: fmzs[fi] as f64,
            frag_obs_mz: obs_mz,
            predicted_intensity: fints[fi],
            trace,
        });
    }
    if !ctx.ms1_scans.is_empty() && !t_grid.is_empty() {
        let sp = ISOTOPE_SPACING / c.charge as f64;
        let tol = prec_tol(cfg);
        let sh = cfg.ms1_shift();
        let meta3 = [
            (FragName::Ms1Mono, "ms1_mono", c.precursor_mz * sh),
            (FragName::Ms1Iso1, "ms1_iso1", (c.precursor_mz + sp) * sh),
            (
                FragName::Ms1Iso2,
                "ms1_iso2",
                (c.precursor_mz + 2.0 * sp) * sh,
            ),
        ];
        let mut skel = [false; 3];
        let mut active_mask = 0u8;
        for (m, &(_, nm, mz)) in meta3.iter().enumerate() {
            let s = ctx
                .retrace_skeleton
                .is_some_and(|k| k.zeroes(true, c.precursor_mz, skel_centre, mz, nm, 0.0));
            skel[m] = s;
            if !s {
                active_mask |= 1 << m;
            }
        }
        if active_mask != 0 {
            nearest_indices_monotonic(ctx.ms1_rts, t_grid, fs.ms1_js);
            let targets = [meta3[0].2, meta3[1].2, meta3[2].2];
            ms1_xic_3_into(
                ctx.ms1_scans,
                ctx.ms1_dir,
                fs.ms1_js,
                cfg.ms1_scan_halfwidth,
                targets,
                tol,
                active_mask,
                fs.ms1_memo,
                fs.ms1_xic_bufs,
            );
        }
        let n = t_grid.len();
        for (m, &(fname, _, mz)) in meta3.iter().enumerate() {
            let trace = if skel[m] {
                skel_rows += 1;
                ChromTrace::Empty {
                    uses_shared_axis: true,
                    trace_len: n as u32,
                }
            } else {
                let buf = &fs.ms1_xic_bufs[m];
                if ctx.is_v2 {
                    let (lo, hi) = crate::chromatograms::stored_run(buf);
                    if lo == hi {
                        ChromTrace::Empty {
                            uses_shared_axis: true,
                            trace_len: n as u32,
                        }
                    } else {
                        ChromTrace::Grid {
                            intensity: buf[lo..hi].to_vec(),
                            im: if ctx.chrom_im {
                                vec![0.0; hi - lo]
                            } else {
                                Vec::new()
                            },
                            trace_offset: lo as u32,
                            trace_len: n as u32,
                        }
                    }
                } else {
                    ChromTrace::Grid {
                        intensity: buf.clone(),
                        im: if ctx.chrom_im {
                            vec![0.0; buf.len()]
                        } else {
                            Vec::new()
                        },
                        trace_offset: 0,
                        trace_len: buf.len() as u32,
                    }
                }
            };
            chrom_rows.push(ChromRow {
                name: fname,
                frag_mz: mz,
                frag_obs_mz: mz,
                predicted_intensity: 0.0,
                trace,
            });
        }
    }
    let (mut chrom_q1_axis, mut chrom_q1, mut chrom_q1_class): (Vec<f32>, Vec<ChromRow>, Vec<f32>) =
        (Vec::new(), Vec::new(), Vec::new());
    if ctx.q1t {
        if let Some(qc) = q1_ctx.as_mut() {
            let (fm, fi, fnm) = lib.cand_frags(cid);
            let rc = rt_cal[cid as usize];
            let rt_ref = if rc.is_finite() && rc > 0.0 {
                rc
            } else {
                0.5 * (lo_c + hi_c)
            };
            let cw_owned: q1frag::CandQ1;
            let cw: &q1frag::CandQ1 = if !ctx.frag_dict_has_over_u8 {
                fnm.map_into(qc.frag_z, |n| {
                    ctx.frag_dict_charge.get(n as usize).copied().unwrap_or(1)
                });
                qc.cand_q1t.fill_from_charges(
                    qc.x.model,
                    c.precursor_mz,
                    c.charge,
                    rt_ref,
                    fm,
                    qc.frag_z,
                    fi,
                    |mz| ctx.mass_off.factor_at(mz),
                );
                qc.cand_q1t
            } else {
                let mzs: Vec<f64> = fm.iter().map(|&v| v as f64).collect();
                let preds: Vec<f64> = fi.iter().map(|&v| v as f64).collect();
                let mut zs: Vec<i32> = Vec::new();
                fnm.map_into(&mut zs, |n| q1frag::frag_charge_of(lib.frag_name_str(n)));
                cw_owned = q1frag::CandQ1::new(
                    qc.x.model,
                    c.precursor_mz,
                    c.charge,
                    rt_ref,
                    &mzs,
                    &zs,
                    &preds,
                    &|mz| ctx.mass_off.factor_at(mz),
                );
                &cw_owned
            };
            match cycle_groups(
                t_groups,
                qc.x.scans,
                qc.x.grid,
                c.precursor_mz,
                cw,
                qc.x.model,
            ) {
                Some(cg) => {
                    chrom_q1_axis = cg
                        .rt
                        .iter()
                        .map(|&r| trace_rt(r, lo_c, hi_c, is_padded))
                        .collect();
                    let cap = fmzs.len() + if !ctx.ms1_scans.is_empty() { 3 } else { 0 };
                    chrom_q1.reserve(cap);
                    chrom_q1_class.reserve(cap);
                    let cls = q1f_out.as_ref().map(|r| &r.class);
                    let n_cg = cg.groups.len();
                    for fi in 0..fmzs.len() {
                        let frag = fi as u16;
                        let (sm, sw) = wsum[fi];
                        let obs_mz = if sw > 0.0 { sm / sw } else { fmzs[fi] as f64 };
                        let trace = if !observed.contains(frag) {
                            ChromTrace::Empty {
                                uses_shared_axis: false,
                                trace_len: 0,
                            }
                        } else if ctx.is_v2 {
                            let (lo, hi, ints) = cg.groups.trimmed_trace(frag);
                            if lo == hi {
                                ChromTrace::Empty {
                                    uses_shared_axis: true,
                                    trace_len: n_cg as u32,
                                }
                            } else {
                                ChromTrace::Grid {
                                    intensity: ints,
                                    im: Vec::new(),
                                    trace_offset: lo as u32,
                                    trace_len: n_cg as u32,
                                }
                            }
                        } else {
                            ChromTrace::Grid {
                                intensity: (0..n_cg).map(|i| cg.groups.or_zero(i, frag)).collect(),
                                im: Vec::new(),
                                trace_offset: 0,
                                trace_len: n_cg as u32,
                            }
                        };
                        chrom_q1.push(ChromRow {
                            name: FragName::Lib(fnames[fi]),
                            frag_mz: fmzs[fi] as f64,
                            frag_obs_mz: obs_mz,
                            predicted_intensity: fints[fi],
                            trace,
                        });
                        chrom_q1_class
                            .push(cls.and_then(|v| v.get(fi).copied()).unwrap_or(f32::NAN));
                    }
                    if !ctx.ms1_scans.is_empty() {
                        let sp = ISOTOPE_SPACING / c.charge as f64;
                        let tol = prec_tol(cfg);
                        let sh = cfg.ms1_shift();
                        let meta3 = [
                            (FragName::Ms1Mono, c.precursor_mz * sh),
                            (FragName::Ms1Iso1, (c.precursor_mz + sp) * sh),
                            (FragName::Ms1Iso2, (c.precursor_mz + 2.0 * sp) * sh),
                        ];
                        nearest_indices_monotonic(ctx.ms1_rts, &cg.rt, fs.ms1_js);
                        ms1_xic_3_into(
                            ctx.ms1_scans,
                            ctx.ms1_dir,
                            fs.ms1_js,
                            cfg.ms1_scan_halfwidth,
                            [meta3[0].1, meta3[1].1, meta3[2].1],
                            tol,
                            0b111,
                            fs.ms1_memo,
                            fs.ms1_xic_bufs,
                        );
                        for (m, &(fname, mz)) in meta3.iter().enumerate() {
                            let buf = &fs.ms1_xic_bufs[m];
                            let trace = if ctx.is_v2 {
                                let (lo, hi) = crate::chromatograms::stored_run(buf);
                                if lo == hi {
                                    ChromTrace::Empty {
                                        uses_shared_axis: true,
                                        trace_len: n_cg as u32,
                                    }
                                } else {
                                    ChromTrace::Grid {
                                        intensity: buf[lo..hi].to_vec(),
                                        im: Vec::new(),
                                        trace_offset: lo as u32,
                                        trace_len: n_cg as u32,
                                    }
                                }
                            } else {
                                ChromTrace::Grid {
                                    intensity: buf.clone(),
                                    im: Vec::new(),
                                    trace_offset: 0,
                                    trace_len: n_cg as u32,
                                }
                            };
                            chrom_q1.push(ChromRow {
                                name: fname,
                                frag_mz: mz,
                                frag_obs_mz: mz,
                                predicted_intensity: 0.0,
                                trace,
                            });
                            chrom_q1_class.push(f32::NAN);
                        }
                    }
                }
                None => {
                    ctx.q1t_failed
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
    }
    let peaks_k_max = cand_peaks_k_max(ctx);
    let peaks: Vec<(u8, f64, f64, f64, f64, f64)> =
        if cfg.retain_top_peaks > 1 && !groups.is_empty() {
            // Under second-pass empirical RT targeting (`cfg.empirical_rt_prior`),
            // weight the fragment-count profile by a floor-protected heavy-tailed prior so
            // the true peak near the empirical RT enters the top-K candidate list passed
            // to `retrace.repick` without eliminating distant real peaks. Leave the cached
            // unweighted `count_prof` / `enum_peaks` untouched for other peak consumers.
            let rt_prior_sigma = cfg.apex_rt_prior_s;
            let rt_cal_c = rt_cal[cid as usize];
            let use_prior = rt_prior_sigma > 0.0 && rt_cal_c > 0.0;
            if use_prior && cfg.empirical_rt_prior {
                let count_prof: Vec<f32> = counts
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| {
                        let u = (groups.rt(i) - rt_cal_c) / rt_prior_sigma;
                        let pr = (0.25 + 0.75 * (1.0 + 0.5 * u * u).powf(-1.5)) as f32;
                        c as f32 * pr
                    })
                    .collect();
                crate::peaks::enumerate_peaks(&count_prof, cfg.retain_top_peaks, 1.0 / 3.0, 0.1)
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
                let pk_slice = ensure_count_peaks(
                    enum_peaks,
                    fs.peak_scratch,
                    fs.count_prof,
                    &mut count_prof_ready,
                    counts,
                    cfg.retain_top_peaks,
                    peaks_k_max,
                );
                let mut v = Vec::with_capacity(pk_slice.len());
                for pk in pk_slice {
                    v.push((
                        pk.rank as u8,
                        groups.rt(pk.apex_idx),
                        groups.rt(pk.start_idx),
                        groups.rt(pk.end_idx),
                        counts[pk.apex_idx] as f64,
                        pk.area as f64,
                    ));
                }
                v
            }
        } else {
            Vec::new()
        };
    let rank0 = CandOut {
        cid,
        peak_rank: 0,
        apex_rt: row_apex_rt,
        apex_int: row_apex_sum,
        n_match: n_distinct as i32,
        corun: best_run as i32,
        npred: fmzs.len() as i32,
        calrt: rt_cal[cid as usize],
        win_lo: lo_c,
        win_hi: hi_c,
        contested: contested_val,
        contested_count_frac,
        apportioned_frac,
        ms1_m1: row_ms1.m1,
        ms1_mono: row_ms1.mono,
        ms1_i1: row_ms1.i1,
        ms1_i2: row_ms1.i2,
        ms1_mono_ppm: row_ms1.mono_ppm,
        gate_apex: gate_apex as f32,
        gate_peak_spectral: gate_peak_spectral as f32,
        gate_coelution: gate_coelution as f32,
        gate_spectral_entropy: gate_spectral_entropy as f32,
        gate_window_mean: gate_window_mean as f32,
        deconv_explained: 0.0,
        deconv_active: 0.0,
        deconv_share: 0.0,
        deconv_collin: 0.0,
        deconv_shadow: 0.0,
        im: im0,
        q1f: q1f_out,
        chrom_axis,
        chrom: chrom_rows,
        chrom_q1_axis,
        chrom_q1,
        chrom_q1_class,
        peaks,
    };
    ctx.skeleton_rows
        .fetch_add(skel_rows, std::sync::atomic::Ordering::Relaxed);
    out.push(rank0);
    if cfg.promote_top_peaks <= 1 || groups.is_empty() {
        return;
    }
    let alt_peaks = ensure_count_peaks(
        enum_peaks,
        fs.peak_scratch,
        fs.count_prof,
        &mut count_prof_ready,
        counts,
        cfg.promote_top_peaks,
        peaks_k_max,
    );
    let rank0_area = apex_gi
        .and_then(|gi| {
            alt_peaks
                .iter()
                .find(|pk| pk.start_idx <= gi && gi <= pk.end_idx)
        })
        .map(|pk| pk.area as f64)
        .unwrap_or(0.0);
    let mut emitted_for_cand = 1usize;
    let mut rank: u8 = 1;
    for pk in alt_peaks {
        if emitted_for_cand >= cfg.promote_top_peaks {
            break;
        }
        if let Some(gi) = apex_gi {
            if pk.start_idx <= gi && gi <= pk.end_idx {
                continue;
            }
        }
        let alt_apex_rt = groups.rt(pk.apex_idx);
        if (alt_apex_rt - apex_rt).abs() < cfg.alt_peak_min_separation_s {
            continue;
        }
        if rank0_area > 0.0 && (pk.area as f64) < cfg.alt_peak_min_area_frac * rank0_area {
            continue;
        }
        let alt_distinct = groups.count_union(pk.start_idx, pk.end_idx);
        if alt_distinct < cfg.presence_min_matched.max(1) {
            continue;
        }
        let alt_apex_int: f32 = groups.sum(pk.apex_idx);
        let a_ms1 = ms1_at_for(ctx, c.precursor_mz, c.charge, alt_apex_rt);
        let a_q1f = q1_ctx.as_mut().map(|qc| {
            let alt_sel =
                qc.x.scans
                    .scan_at_rt(alt_apex_rt, c.precursor_mz)
                    .and_then(|asi| {
                        qc.x.at_into(
                            qc.q1f_cand,
                            asi,
                            lo_c,
                            hi_c,
                            qc.decide_scratch,
                            qc.cand_tables,
                            Some(qc.patch_cache),
                            cfg.q1_dec_features,
                            qc.tmp_patch,
                            qc.tmp_dec,
                        )
                        .map(|()| (&*qc.tmp_patch, &*qc.tmp_dec, asi))
                    });
            build_q1f_row(
                ctx,
                qc.x,
                cid,
                c.precursor_mz,
                qc.q1f_cand,
                qc.q1p_cand,
                alt_sel,
                None,
                0.0,
                qc.qf_buf,
                qc.prec_patch,
                qc.q1d_centres,
                qc.q1d_scratch,
            )
        });
        out.push(CandOut {
            cid,
            peak_rank: rank,
            apex_rt: alt_apex_rt,
            apex_int: alt_apex_int,
            n_match: alt_distinct as i32,
            corun: best_run as i32,
            npred: fmzs0_len as i32,
            calrt: rt_cal[cid as usize],
            win_lo: lo_c,
            win_hi: hi_c,
            contested: contested_val,
            contested_count_frac,
            apportioned_frac,
            ms1_m1: a_ms1.m1,
            ms1_mono: a_ms1.mono,
            ms1_i1: a_ms1.i1,
            ms1_i2: a_ms1.i2,
            ms1_mono_ppm: a_ms1.mono_ppm,
            gate_apex: gate_apex as f32,
            gate_peak_spectral: gate_peak_spectral as f32,
            gate_coelution: gate_coelution as f32,
            gate_spectral_entropy: gate_spectral_entropy as f32,
            gate_window_mean: gate_window_mean as f32,
            deconv_explained: 0.0,
            deconv_active: 0.0,
            deconv_share: 0.0,
            deconv_collin: 0.0,
            deconv_shadow: 0.0,
            im: im_at_for(
                ctx,
                scans,
                cid,
                c.precursor_mz,
                alt_apex_rt,
                a_ms1.scan_idx,
                fs.im_pts,
            ),
            q1f: a_q1f,
            chrom_axis: Vec::new(),
            chrom: Vec::new(),
            chrom_q1_axis: Vec::new(),
            chrom_q1: Vec::new(),
            chrom_q1_class: Vec::new(),
            peaks: Vec::new(),
        });
        emitted_for_cand += 1;
        rank += 1;
    }
}

fn eval_candidate_into<S: Ms2Source + ?Sized>(
    ctx: &ExtractEvalCtx<'_, '_>,
    scans: &S,
    cid: u32,
    hits: &mut [Hit],
    sc: &mut CandScratch,
    out: &mut Vec<CandOut>,
) {
    let Some(meta) = eval_pre_q1_into(ctx, scans, cid, hits, sc) else {
        return;
    };
    let mut fs = FinishScratch {
        padded_groups: &mut sc.padded_groups,
        padded_grid: &mut sc.padded_grid,
        group_im: &mut sc.group_im,
        im_cur_max: &mut sc.im_cur_max,
        cover_slots: &mut sc.cover_slots,
        keep_slots: &mut sc.keep_slots,
        count_prof: &mut sc.count_prof,
        peak_scratch: &mut sc.peak_scratch,
        im_pts: &mut sc.im_pts,
        name_ids: &mut sc.name_ids,
        ms1_js: &mut sc.ms1_js,
        ms1_xic_bufs: &mut sc.ms1_xic_bufs,
        ms1_memo: &mut sc.ms1_memo,
    };
    eval_finish_from(
        ctx,
        scans,
        meta,
        &sc.groups,
        &sc.grid,
        &sc.counts,
        sc.wsum.as_slice(meta.fmzs0_len),
        hits,
        meta.apex_rt,
        meta.apex_sum,
        meta.o_ms1,
        None,
        None,
        &mut fs,
        meta.count_prof_ready,
        &mut sc.enum_peaks,
        out,
    );
}

fn prepare_q1_item<'h>(
    ctx: &ExtractEvalCtx<'_, '_>,
    x: &q1frag::DecideAt<'_>,
    ws: &mut Q1WorkerScratch,
    meta: PreQ1Meta,
    orig_hits: &'h mut [Hit],
) -> Q1BatchItem<'h> {
    let cfg = ctx.cfg;
    let lib = ctx.lib;
    let c = lib.ion(meta.cid);
    let (fm, fi, fnm) = lib.cand_frags(meta.cid);
    let q1f_cand = if !ctx.frag_dict_has_over_u8 {
        fnm.map_into(&mut ws.frag_z, |n| {
            ctx.frag_dict_charge.get(n as usize).copied().unwrap_or(1)
        });
        q1frag::CandQ1::new_from_charges(
            x.model,
            c.precursor_mz,
            c.charge,
            meta.apex_rt,
            fm,
            &ws.frag_z,
            fi,
            |mz| ctx.mass_off.factor_at(mz),
        )
    } else {
        let mzs: Vec<f64> = fm.iter().map(|&v| v as f64).collect();
        let preds: Vec<f64> = fi.iter().map(|&v| v as f64).collect();
        let mut zs: Vec<i32> = Vec::new();
        fnm.map_into(&mut zs, |n| q1frag::frag_charge_of(lib.frag_name_str(n)));
        q1frag::CandQ1::new(
            x.model,
            c.precursor_mz,
            c.charge,
            meta.apex_rt,
            &mzs,
            &zs,
            &preds,
            &|mz| ctx.mass_off.factor_at(mz),
        )
    };
    let q1p_cand = cfg.q1_precursor.then(|| {
        q1frag::CandQ1::precursor(
            x.model,
            c.precursor_mz,
            c.charge,
            meta.apex_rt,
            crate::stages::q1score::PREC_ISOTOPES,
            &|mz| ctx.mass_off.factor_at(mz),
        )
    });
    let own_si = x.scans.scan_at_rt(meta.apex_rt, c.precursor_mz);
    let own_c0 = own_si.and_then(|si| x.cycle_of_scan(si));
    let (s0, ns) = q1frag::patch_steps(x.grid, x.model, &q1f_cand);
    let mid = if ns > 0 {
        x.grid.nearest_step(q1f_cand.centre)
    } else {
        0
    };
    let mut union_cycles: Vec<u32> = Vec::new();
    let mut alts: Vec<(usize, u32)> = Vec::new();
    if let Some(c0) = own_c0 {
        if ns > 0 {
            if x.patch_cycles_into(c0, s0, ns, mid, meta.lo_c, meta.hi_c, &mut ws.cycles_buf)
                .is_some()
            {
                union_cycles.extend_from_slice(&ws.cycles_buf);
            }
            if cfg.q1_repick {
                if let Some(gi0) = meta.apex_gi {
                    let mut count_prof_ready = meta.count_prof_ready;
                    let peaks_k_max = cand_peaks_k_max(ctx);
                    let peaks = ensure_count_peaks(
                        &mut ws.cand.enum_peaks,
                        &mut ws.cand.peak_scratch,
                        &mut ws.cand.count_prof,
                        &mut count_prof_ready,
                        &ws.cand.counts,
                        cfg.q1_repick_peaks,
                        peaks_k_max,
                    );
                    let mut seen_c0: Vec<u32> = Vec::with_capacity(peaks.len() + 1);
                    seen_c0.push(c0);
                    for pk in peaks {
                        if pk.start_idx <= gi0 && gi0 <= pk.end_idx {
                            continue;
                        }
                        if let Some(alt_si) = x
                            .scans
                            .scan_at_rt(ws.cand.groups.rt(pk.apex_idx), c.precursor_mz)
                        {
                            if let Some(alt_c0) = x.cycle_of_scan(alt_si) {
                                if !seen_c0.contains(&alt_c0) {
                                    seen_c0.push(alt_c0);
                                    alts.push((alt_si, alt_c0));
                                    if x.patch_cycles_into(
                                        alt_c0,
                                        s0,
                                        ns,
                                        mid,
                                        meta.lo_c,
                                        meta.hi_c,
                                        &mut ws.cycles_buf,
                                    )
                                    .is_some()
                                    {
                                        union_cycles.extend_from_slice(&ws.cycles_buf);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            union_cycles.sort_unstable();
            union_cycles.dedup();
        }
    }
    let mut buf = ws.pre_pool.pop().unwrap_or_default();
    std::mem::swap(&mut buf.groups, &mut ws.cand.groups);
    std::mem::swap(&mut buf.grid, &mut ws.cand.grid);
    std::mem::swap(&mut buf.counts, &mut ws.cand.counts);
    std::mem::swap(&mut buf.wsum, &mut ws.cand.wsum);
    std::mem::swap(&mut buf.enum_peaks, &mut ws.cand.enum_peaks);
    Q1BatchItem {
        meta,
        buf,
        orig_hits,
        q1f_cand,
        q1p_cand,
        own_si,
        own_c0,
        s0,
        ns,
        alts,
        union_cycles,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_q1f_row(
    ctx: &ExtractEvalCtx<'_, '_>,
    x: &q1frag::DecideAt<'_>,
    cid: u32,
    pm: f64,
    cand: &q1frag::CandQ1,
    q1p_cand: Option<&q1frag::CandQ1>,
    selected: Option<(&q1frag::Patch, &q1frag::Decision, usize)>,
    precomputed_prec: Option<&q1frag::Patch>,
    moved_s: f64,
    qf_buf: &mut Vec<f64>,
    prec_patch: &mut q1frag::Patch,
    q1d_centres: &mut Vec<f64>,
    q1d_scratch: &mut crate::stages::q1dec::Q1DecScratch,
) -> q1frag::Q1fRow {
    use crate::stages::q1score;
    let cfg = ctx.cfg;
    match selected {
        Some((pt, d, final_si)) => {
            let mut row = q1frag::Q1fRow::of(d, cand, pt, x.grid.scan_cycle[final_si]);
            row.moved_s = moved_s;
            if q1p_cand.is_some() || cfg.q1_multiscale {
                q1frag::profiles_into(pt, d.apex_ci, qf_buf);
            }
            let env = q1p_cand.map(|pc| {
                let pp: &q1frag::Patch = match precomputed_prec {
                    Some(pp) => pp,
                    None => {
                        q1frag::read_patch_into(
                            x.grid,
                            x.scans,
                            pc,
                            &pt.cycles,
                            pt.s0,
                            pt.ns(),
                            x.tol_ppm,
                            false,
                            prec_patch,
                        );
                        prec_patch
                    }
                };
                let (v, env) =
                    q1score::precursor_scores_with_profiles(pt, d, pp, pc, x.model, qf_buf);
                row.q1p = v;
                env
            });
            if cfg.q1_multiscale {
                row.q1m =
                    q1score::multiscale_with_profiles(pt, cand, d, x.model, env.as_deref(), qf_buf);
            }
            if cfg.q1_dec_features {
                if let Some(dctx) = ctx.q1_dec_ctx.as_ref() {
                    let (fm, _, _) = ctx.lib.cand_frags(cid);
                    crate::stages::q1dec::candidate_fragment_centres_into(
                        x.model,
                        cand,
                        pm,
                        ctx.lib.ion(cid).charge,
                        ctx.win.rt_cal[cid as usize],
                        fm,
                        dctx.step_mz,
                        q1d_centres,
                    );
                    row.q1d = match pt.as_patch_matches() {
                        Some(pm_src) => crate::stages::q1dec::row_evidence_cand_from_patch_cached(
                            dctx,
                            &pm_src,
                            final_si,
                            pm,
                            &cand.frags,
                            q1d_centres,
                            q1d_scratch,
                        ),
                        None => {
                            let targets: Vec<f64> =
                                cand.frags.iter().map(|f| f.target_mz).collect();
                            let preds: Vec<f64> = cand.frags.iter().map(|f| f.pred).collect();
                            crate::stages::q1dec::row_evidence_on_demand(
                                dctx,
                                final_si,
                                pm,
                                crate::stages::q1dec::CandEvidence {
                                    targets: &targets,
                                    centres: q1d_centres,
                                    preds: &preds,
                                },
                                q1d_scratch,
                            )
                        }
                    };
                }
            }
            row
        }
        None => {
            let mut row = q1frag::Q1fRow::empty(cand.frags.len(), cand);
            row.moved_s = moved_s;
            if cfg.q1_precursor {
                row.q1p = q1score::empty_precursor();
            }
            if cfg.q1_multiscale {
                row.q1m = q1score::empty_multiscale(cfg.q1_precursor);
            }
            if cfg.q1_dec_features {
                row.q1d = crate::stages::q1dec::EMPTY_EVIDENCE;
            }
            row
        }
    }
}

fn flush_q1_microbatch<'h, S: Ms2Source + ?Sized>(
    ctx: &ExtractEvalCtx<'_, '_>,
    x: &q1frag::DecideAt<'_>,
    scans: &S,
    ws: &mut Q1WorkerScratch,
    batch: &mut Vec<Q1BatchItem<'h>>,
    out: &mut Vec<CandOut>,
) {
    let cfg = ctx.cfg;
    let reqs: Vec<q1frag::PatchRequest<'_>> = batch
        .iter_mut()
        .map(|it| q1frag::PatchRequest {
            cand: &it.q1f_cand,
            prec: (!cfg.q1_repick).then_some(it.q1p_cand.as_ref()).flatten(),
            cycles: std::mem::take(&mut it.union_cycles),
            s0: it.s0,
            ns: it.ns,
        })
        .collect();
    let batch_patches =
        q1frag::read_patches_scan_major(x.grid, x.scans, &reqs, x.tol_ppm, cfg.q1_dec_features);
    drop(reqs);

    for (mut it, (batch_pt, batch_prec)) in batch.drain(..).zip(batch_patches) {
        // Clear per-candidate caches unconditionally to prevent cross-candidate leakage.
        ws.cand_tables.clear();
        ws.patch_cache.clear();
        ws.patch_cache.seed_from_patch(&batch_pt);
        drop(batch_pt);

        let own_ok = match it.own_si {
            Some(si) => x
                .at_into(
                    &it.q1f_cand,
                    si,
                    it.meta.lo_c,
                    it.meta.hi_c,
                    &mut ws.decide_scratch,
                    &mut ws.cand_tables,
                    Some(&mut ws.patch_cache),
                    cfg.q1_dec_features,
                    &mut ws.own_patch,
                    &mut ws.own_dec,
                )
                .is_some(),
            None => false,
        };
        let c = ctx.lib.ion(it.meta.cid);
        let (mut row_apex_rt, mut row_apex_sum, mut row_ms1) =
            (it.meta.apex_rt, it.meta.apex_sum, it.meta.o_ms1);
        let mut moved_s = 0.0f64;
        // 1 = own, 2 = best, 3 = tmp.
        let mut final_sel: Option<(u8, usize)> = own_ok.then(|| (1u8, it.own_si.expect("own_ok")));
        if cfg.q1_repick && own_ok {
            if let (Some(own_si), Some(own_c0)) = (it.own_si, it.own_c0) {
                if it.meta.apex_gi.is_some() {
                    let mut best_score =
                        q1frag::repick_score(&ws.own_patch, &ws.own_dec, &it.q1f_cand);
                    let mut best_info: Option<(usize, u32)> = None;
                    for &(alt_si, alt_c0) in &it.alts {
                        if x.at_into(
                            &it.q1f_cand,
                            alt_si,
                            it.meta.lo_c,
                            it.meta.hi_c,
                            &mut ws.decide_scratch,
                            &mut ws.cand_tables,
                            Some(&mut ws.patch_cache),
                            cfg.q1_dec_features,
                            &mut ws.tmp_patch,
                            &mut ws.tmp_dec,
                        )
                        .is_some()
                        {
                            let sc = q1frag::repick_score(&ws.tmp_patch, &ws.tmp_dec, &it.q1f_cand);
                            if sc > best_score {
                                best_score = sc;
                                std::mem::swap(&mut ws.best_patch, &mut ws.tmp_patch);
                                std::mem::swap(&mut ws.best_dec, &mut ws.tmp_dec);
                                best_info = Some((alt_si, alt_c0));
                            }
                        }
                    }
                    let (chosen_p, chosen_d, chosen_si, chosen_c0) = match best_info {
                        Some((asi, ac0)) => (&ws.best_patch, &ws.best_dec, asi, ac0),
                        None => (&ws.own_patch, &ws.own_dec, own_si, own_c0),
                    };
                    let belong = chosen_d
                        .class
                        .iter()
                        .filter(|&&k| k == q1frag::BELONGS)
                        .count();
                    let target = (belong >= Q1_REPICK_MIN_BELONG)
                        .then(|| x.apex_scan(&it.q1f_cand, chosen_p, chosen_d, c.precursor_mz))
                        .flatten()
                        .map(|si| x.scans.rt(si))
                        .and_then(|rt| group_at(&it.buf.groups, rt).map(|gi| (rt, gi)));
                    if let Some((rt, gi)) = target {
                        if rt.to_bits() != it.meta.apex_rt.to_bits() {
                            row_apex_rt = rt;
                            row_apex_sum = it.buf.groups.sum(gi);
                            row_ms1 = ms1_at_for(ctx, c.precursor_mz, c.charge, rt);
                            moved_s = rt - it.meta.apex_rt;
                            let new_si = x.scans.scan_at_rt(rt, c.precursor_mz);
                            let new_c0 = new_si.and_then(|s| x.cycle_of_scan(s));
                            final_sel = match (new_si, new_c0) {
                                (Some(nsi), Some(nc0)) if nc0 == chosen_c0 => {
                                    let tag = if best_info.is_some() { 2u8 } else { 1u8 };
                                    Some((tag, nsi))
                                }
                                (Some(nsi), Some(nc0)) if nc0 == own_c0 => Some((1u8, nsi)),
                                (Some(nsi), Some(_))
                                    if x.at_into(
                                        &it.q1f_cand,
                                        nsi,
                                        it.meta.lo_c,
                                        it.meta.hi_c,
                                        &mut ws.decide_scratch,
                                        &mut ws.cand_tables,
                                        Some(&mut ws.patch_cache),
                                        cfg.q1_dec_features,
                                        &mut ws.tmp_patch,
                                        &mut ws.tmp_dec,
                                    )
                                    .is_some() =>
                                {
                                    Some((3u8, nsi))
                                }
                                _ => {
                                    let tag = if best_info.is_some() { 2u8 } else { 1u8 };
                                    Some((tag, chosen_si))
                                }
                            };
                        }
                    }
                }
            }
        }
        let selected: Option<(&q1frag::Patch, &q1frag::Decision, usize)> =
            final_sel.map(|(tag, si)| match tag {
                1 => (&ws.own_patch, &ws.own_dec, si),
                2 => (&ws.best_patch, &ws.best_dec, si),
                _ => (&ws.tmp_patch, &ws.tmp_dec, si),
            });
        let q1f_out = build_q1f_row(
            ctx,
            x,
            it.meta.cid,
            c.precursor_mz,
            &it.q1f_cand,
            it.q1p_cand.as_ref(),
            selected,
            if !cfg.q1_repick {
                batch_prec.as_ref()
            } else {
                None
            },
            moved_s,
            &mut ws.qf_buf,
            &mut ws.prec_patch,
            &mut ws.q1d_centres,
            &mut ws.q1d_scratch,
        );
        let mut fs = FinishScratch {
            padded_groups: &mut ws.cand.padded_groups,
            padded_grid: &mut ws.cand.padded_grid,
            group_im: &mut ws.cand.group_im,
            im_cur_max: &mut ws.cand.im_cur_max,
            cover_slots: &mut ws.cand.cover_slots,
            keep_slots: &mut ws.cand.keep_slots,
            count_prof: &mut ws.cand.count_prof,
            peak_scratch: &mut ws.cand.peak_scratch,
            im_pts: &mut ws.cand.im_pts,
            name_ids: &mut ws.cand.name_ids,
            ms1_js: &mut ws.cand.ms1_js,
            ms1_xic_bufs: &mut ws.cand.ms1_xic_bufs,
            ms1_memo: &mut ws.cand.ms1_memo,
        };
        let q1_finish = Q1FinishCtx {
            x,
            q1f_cand: &it.q1f_cand,
            q1p_cand: it.q1p_cand.as_ref(),
            frag_z: &mut ws.frag_z,
            cand_q1t: &mut ws.cand_q1t,
            decide_scratch: &mut ws.decide_scratch,
            cand_tables: &mut ws.cand_tables,
            patch_cache: &mut ws.patch_cache,
            tmp_patch: &mut ws.tmp_patch,
            tmp_dec: &mut ws.tmp_dec,
            prec_patch: &mut ws.prec_patch,
            qf_buf: &mut ws.qf_buf,
            q1d_centres: &mut ws.q1d_centres,
            q1d_scratch: &mut ws.q1d_scratch,
        };
        eval_finish_from(
            ctx,
            scans,
            it.meta,
            &it.buf.groups,
            &it.buf.grid,
            &it.buf.counts,
            it.buf.wsum.as_slice(it.meta.fmzs0_len),
            it.orig_hits,
            row_apex_rt,
            row_apex_sum,
            row_ms1,
            Some(q1f_out),
            Some(q1_finish),
            &mut fs,
            false,
            &mut it.buf.enum_peaks,
            out,
        );
        it.buf.enum_peaks.clear();
        ws.pre_pool.push(it.buf);
    }
}

fn eval_q1_subchunk<S: Ms2Source + ?Sized>(
    ctx: &ExtractEvalCtx<'_, '_>,
    x: &q1frag::DecideAt<'_>,
    scans: &S,
    ws: &mut Q1WorkerScratch,
    sub: &mut [(u32, &mut [Hit])],
) -> Vec<CandOut> {
    let mut out = Vec::new();
    let mut batch: Vec<Q1BatchItem<'_>> = Vec::with_capacity(Q1_SCAN_BATCH);
    for (cid, hits) in sub.iter_mut() {
        let Some(meta) = eval_pre_q1_into(ctx, scans, *cid, hits, &mut ws.cand) else {
            continue;
        };
        let item = prepare_q1_item(ctx, x, ws, meta, hits);
        batch.push(item);
        if batch.len() == Q1_SCAN_BATCH {
            flush_q1_microbatch(ctx, x, scans, ws, &mut batch, &mut out);
        }
    }
    if !batch.is_empty() {
        flush_q1_microbatch(ctx, x, scans, ws, &mut batch, &mut out);
    }
    out
}

struct EmitState<'a> {
    chrom_layout: crate::chromatograms::Layout,
    chrom_im: bool,
    chrom_offset: u32,
    q1t: bool,
    psms: &'a mut PsmStream,
    ptx: Option<&'a std::sync::mpsc::SyncSender<RecordBatch>>,
    psm_sent_any: bool,
    peak_stream: Option<&'a mut PeakStream>,
    chrom_encoder: &'a mut crate::chromatograms::Encoder,
    q1t_encoder: &'a mut crate::chromatograms::Encoder,
    tx: &'a std::sync::mpsc::SyncSender<Vec<Col>>,
    qtx: &'a std::sync::mpsc::SyncSender<Vec<Col>>,
    err: Option<anyhow::Error>,
    n_accepted: u64,
    q1f_classes: [u64; 3],
    q1f_moved: u64,
    chrom_bytes_total: usize,
    chrom_bytes_max_chunk: usize,
    chrom_send_blocked: std::time::Duration,
    chrom_chunks_sent: u64,
}

#[allow(clippy::too_many_arguments)]
fn push_chrom_row(
    rows: &mut crate::chromatograms::Rows,
    encoder: &mut crate::chromatograms::Encoder,
    rcid: u32,
    axis: &[f32],
    row: ChromRow,
    lib: &Library,
    is_v2: bool,
    with_im: bool,
) -> Result<()> {
    rows.cid.push(rcid);
    rows.name.push(row.name.as_str(lib).to_string());
    rows.frag_mz.push(row.frag_mz);
    rows.frag_obs_mz.push(row.frag_obs_mz);
    rows.predicted_intensity.push(row.predicted_intensity);
    if is_v2 {
        match row.trace {
            ChromTrace::Empty {
                uses_shared_axis,
                trace_len,
            } => {
                let full_rt = if uses_shared_axis { axis } else { &[] };
                let rt = encoder.encode_pretrimmed_axis(rcid, full_rt, trace_len)?;
                rows.rt.push(rt);
                rows.intensity.push(Vec::new());
                rows.trace_offset.push(0);
                rows.trace_len.push(trace_len);
                if with_im {
                    rows.im.push(Vec::new());
                }
            }
            ChromTrace::Grid {
                intensity,
                im,
                trace_offset,
                trace_len,
            } => {
                let rt = encoder.encode_pretrimmed_axis(rcid, axis, trace_len)?;
                rows.rt.push(rt);
                rows.intensity.push(intensity);
                rows.trace_offset.push(trace_offset);
                rows.trace_len.push(trace_len);
                if with_im {
                    rows.im.push(im);
                }
            }
            ChromTrace::Sparse(sp) => {
                let rt = encoder.encode_pretrimmed_axis(rcid, &sp.own_rt, sp.trace_len)?;
                rows.rt.push(rt);
                rows.intensity.push(sp.intensity);
                rows.trace_offset.push(sp.trace_offset);
                rows.trace_len.push(sp.trace_len);
                if with_im {
                    rows.im.push(sp.im);
                }
            }
        }
    } else {
        match row.trace {
            ChromTrace::Empty {
                uses_shared_axis,
                trace_len,
            } => {
                if uses_shared_axis {
                    let n = trace_len as usize;
                    rows.rt.push(axis.to_vec());
                    rows.intensity.push(vec![0.0; n]);
                    if with_im {
                        rows.im.push(vec![0.0; n]);
                    }
                } else {
                    rows.rt.push(Vec::new());
                    rows.intensity.push(Vec::new());
                    if with_im {
                        rows.im.push(Vec::new());
                    }
                }
            }
            ChromTrace::Grid { intensity, im, .. } => {
                rows.rt.push(axis.to_vec());
                rows.intensity.push(intensity);
                if with_im {
                    rows.im.push(im);
                }
            }
            ChromTrace::Sparse(sp) => {
                rows.rt.push(sp.own_rt);
                rows.intensity.push(sp.intensity);
                if with_im {
                    rows.im.push(sp.im);
                }
            }
        }
    }
    Ok(())
}

fn emit_chunk(
    state: &mut EmitState<'_>,
    lib: &Library,
    cfg: &ExtractConfig,
    is_v2: bool,
    outs: Vec<Vec<CandOut>>,
) -> bool {
    let mut n_chrom_rows = 0usize;
    let mut n_q1_rows = 0usize;
    for batch in &outs {
        for r in batch {
            n_chrom_rows += r.chrom.len();
            if state.q1t {
                n_q1_rows += r.chrom_q1.len();
            }
        }
    }
    let mut ch = ChromChunk::with_capacity(n_chrom_rows, is_v2, state.chrom_im, false);
    let mut chq = if state.q1t {
        ChromChunk::with_capacity(n_q1_rows, is_v2, false, true)
    } else {
        ChromChunk::default()
    };
    for mut r in outs.into_iter().flatten() {
        state.n_accepted += 1;
        let rcid = r.cid;
        if let Some(ps) = state.peak_stream.as_deref_mut() {
            for pk in &r.peaks {
                if let Err(e) = ps.push(rcid, pk) {
                    state.err = Some(e);
                    return false;
                }
            }
        }
        if let Some(q) = &r.q1f {
            for &c in &q.class {
                if let Some(n) = state.q1f_classes.get_mut(c as usize) {
                    *n += 1;
                }
            }
            if q.moved_s != 0.0 {
                state.q1f_moved += 1;
            }
        }
        let chrom_axis = std::mem::take(&mut r.chrom_axis);
        let chrom = std::mem::take(&mut r.chrom);
        let chrom_q1_axis = std::mem::take(&mut r.chrom_q1_axis);
        let chrom_q1 = std::mem::take(&mut r.chrom_q1);
        let chrom_q1_class = std::mem::take(&mut r.chrom_q1_class);
        if let Some(ptx) = state.ptx {
            state.psms.rows.push(r, cfg);
            if state.psms.rows.len() == WRITE_TABLE_CHUNK_ROWS {
                let batch = match state.psms.rows.take_batch(
                    state.chrom_offset,
                    lib,
                    cfg,
                    WRITE_TABLE_CHUNK_ROWS,
                ) {
                    Ok(b) => b,
                    Err(e) => {
                        state.err = Some(e);
                        return false;
                    }
                };
                state.psm_sent_any = true;
                if ptx.send(batch).is_err() {
                    return false;
                }
            }
        } else if let Err(e) = state.psms.push(r, lib, cfg) {
            state.err = Some(e);
            return false;
        }
        let qrows = &mut chq.rows;
        for (row, cl) in chrom_q1.into_iter().zip(chrom_q1_class) {
            if let Err(e) = push_chrom_row(
                qrows,
                state.q1t_encoder,
                rcid,
                &chrom_q1_axis,
                row,
                lib,
                is_v2,
                false,
            ) {
                state.err = Some(e);
                return false;
            }
            qrows.q1_class.push(cl);
        }
        let rows = &mut ch.rows;
        for row in chrom {
            if let Err(e) = push_chrom_row(
                rows,
                state.chrom_encoder,
                rcid,
                &chrom_axis,
                row,
                lib,
                is_v2,
                state.chrom_im,
            ) {
                state.err = Some(e);
                return false;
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
    state.chrom_bytes_total += chunk_bytes;
    state.chrom_bytes_max_chunk = state.chrom_bytes_max_chunk.max(chunk_bytes);
    if state.q1t {
        let qcols = chq.cols(state.chrom_offset, state.chrom_layout, false, true);
        if state.qtx.send(qcols).is_err() {
            return false;
        }
    }
    let cols = ch.cols(
        state.chrom_offset,
        state.chrom_layout,
        state.chrom_im,
        false,
    );
    let t_send = Instant::now();
    let sent = state.tx.send(cols);
    state.chrom_send_blocked += t_send.elapsed();
    state.chrom_chunks_sent += 1;
    sent.is_ok()
}

fn emit_batch_with<S: Ms2Source + ?Sized>(
    state: &mut EmitState<'_>,
    eval: &ExtractEvalCtx<'_, '_>,
    scans: &S,
    cand_hits: &mut [(u32, &mut [Hit])],
) -> bool {
    let is_v2 = state.chrom_layout == crate::chromatograms::Layout::V2;
    let n_threads = rayon::current_num_threads().max(1);
    let Some(x) = eval.q1f_ctx else {
        for chunk in cand_hits.chunks_mut(CAND_CHUNK) {
            if chunk.is_empty() {
                continue;
            }
            let sub_len = chunk.len().div_ceil(n_threads).clamp(64, 512);
            let outs: Vec<Vec<CandOut>> = chunk
                .par_chunks_mut(sub_len)
                .map_init(CandScratch::default, |sc, sub| {
                    let mut out = Vec::new();
                    for (cid, hits) in sub.iter_mut() {
                        eval_candidate_into(eval, scans, *cid, hits, sc, &mut out);
                    }
                    out
                })
                .collect();
            if !emit_chunk(state, eval.lib, eval.cfg, is_v2, outs) {
                return false;
            }
        }
        return true;
    };
    for chunk in cand_hits.chunks_mut(CAND_CHUNK) {
        if chunk.is_empty() {
            continue;
        }
        let sub_len = chunk.len().div_ceil(n_threads).clamp(64, 512);
        let outs: Vec<Vec<CandOut>> = chunk
            .par_chunks_mut(sub_len)
            .map_init(Q1WorkerScratch::default, |ws, sub| {
                eval_q1_subchunk(eval, x, scans, ws, sub)
            })
            .collect();
        if !emit_chunk(state, eval.lib, eval.cfg, is_v2, outs) {
            return false;
        }
    }
    true
}

pub fn run(p: ExtractParams) -> Result<(u64, u64)> {
    run_hashed(p).map(|(psms, chrom)| (psms.rows, chrom.rows))
}

/// [`run`], returning each output's row count and the content hash its report records
/// (`psms_extracted`, then `chromatograms`), so an orchestrator can record both artifacts
/// without reading and hashing them again.
pub fn run_hashed(p: ExtractParams) -> Result<(Written, Written)> {
    run_hashed_with_runs(p, SharedRuns::default())
}

/// [`run_hashed`] accepting flat SoA [`SharedRuns`] (`ms1` independent of `ms2`).
pub fn run_hashed_with_runs(
    p: ExtractParams<'_>,
    runs: SharedRuns<'_>,
) -> Result<(Written, Written)> {
    run_with_runs_and_hash(p, runs, true)
}

/// [`run_hashed_with_runs`] with opt-in output content hashing (`hash_outputs == false` skips
/// BLAKE3 hashing on `psms_extracted`, `chromatograms`, and `chromatograms_q1` and leaves
/// `Written::content_hash` empty).
pub fn run_with_runs_and_hash(
    p: ExtractParams<'_>,
    runs: SharedRuns<'_>,
    hash_outputs: bool,
) -> Result<(Written, Written)> {
    let t0 = Instant::now();
    // Settings left to the engine are resolved here, from the instrument `convert` recorded
    // beside the spectra, so every orchestrator and a standalone `extract` agree.
    let instrument = crate::instrument::recorded(p.ms2);
    let astral = instrument.as_ref().is_some_and(|i| i.is_astral());
    let apex_count_window = p.cfg.apex_count_window_for(astral);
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
    let handed_windows = p.rt_windows.take();
    let inputs = [
        ("--ms2", p.ms2),
        ("--lib-precursors", p.library_precursors),
        ("--lib-fragments", p.library_fragments),
    ];
    mumdia_io::refuse_output_over_input(p.out_psms, &inputs)?;
    mumdia_io::refuse_output_over_input(p.out_chrom, &inputs)?;
    if p.scans.is_some() && (runs.ms2.is_some() || runs.ms1.is_some()) {
        anyhow::bail!(
            "extract: caller passed both ExtractParams::scans and SharedRuns; pass at most one"
        );
    }
    let fragindex = matches!(p.cfg.matcher, MatcherKind::Fragindex);
    let build_bucketed = !fragindex;
    let two_pass = matches!(
        p.cfg.peak_claim,
        PeakClaim::CoelutionWinner
            | PeakClaim::CoelutionProportional
            | PeakClaim::CoelutionWinnerMargin
            | PeakClaim::CoelutionMultiCue
            | PeakClaim::CoelutionDemix
            | PeakClaim::CoelutionShadow
    ) || p.cfg.emit_contested_features;
    let global_index = fragindex && (two_pass || p.cfg.emit_demix_features);
    let q1_active = p.cfg.q1_fragments.on();
    let streamed_candidate = fragindex && !two_pass;
    let prefer_catalog = streamed_candidate && !p.cfg.emit_demix_features && !q1_active;
    let mass = crate::masscal::read_mass_cal(p.mass_cal, p.cfg.frag_tol_ppm);
    let mut used_shared_library = false;
    let shared_lib_match = p.library.and_then(|s| s.for_extract(&p, build_bucketed));
    if shared_lib_match.is_some() {
        used_shared_library = true;
    }
    let load_indexed =
        || -> Result<(std::sync::Arc<Library>, Option<FragIndex>, Option<LogBins>)> {
            let lib = match shared_lib_match {
                Some(lib) => {
                    info!("extract: searching the library the orchestrator loaded for its runs");
                    lib
                }
                None => std::sync::Arc::new(Library::load_for_extract(
                    p.library_precursors,
                    p.library_fragments,
                    p.fragment_offset,
                    p.precursor_span,
                    p.cfg.bucket_size,
                    build_bucketed,
                )?),
            };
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
    let (loaded, decoded) = if fragindex {
        let (l, d) = rayon::join(load_indexed, || open_spectra(&p, runs, prefer_catalog));
        (l, Some(d))
    } else {
        (load_indexed(), None)
    };
    let (lib, prebuilt_fidx, prebuilt_bins) = loaded?;
    // Opened before the search, so a table that is gone fails here and not at the first rows.
    let lib_cursor = lib.writer_cursor()?;

    let restrict: Option<CandMask> = match p.restrict_candidates {
        Some(path) => {
            let t = TableFile::open(path)?;
            let mut s = CandMask::new(lib.n_candidates());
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
    let (preloop_ms2, ms1_store) = match decoded {
        Some(d) => d?,
        None => open_spectra(&p, runs, prefer_catalog)?,
    };
    let ms1_rts: Cow<'_, [f64]> = ms1_store.rts();
    let ms1_dir = Ms1MzDir::build(&ms1_store);
    let ms2_scan_count = match &preloop_ms2 {
        PreloopMs2::Lent(v) => v.len(),
        PreloopMs2::FullRun(r) => r.len(),
        PreloopMs2::Catalog(c) => c.len(),
    };
    info!(
        candidates = ncand,
        scans = ms2_scan_count,
        ms1 = ms1_store.len(),
        "extract: loaded; probing peaks"
    );
    let has_im = match &preloop_ms2 {
        PreloopMs2::Lent(v) => v.has_im(),
        PreloopMs2::FullRun(r) => r.has_im(),
        PreloopMs2::Catalog(c) => c.has_im(),
    };
    let support_min = support_gate_min(p.cfg, has_im);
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
        let gated = win.count_im_gated();
        info!(gated_candidates = gated, "extract: 1/K0 gate on");
    }
    let trace_pad_s = match p.trace_pad {
        Some(_) if two_pass => {
            warn!(
                "extract: the trace pad is not applied under a two-pass co-elution peak claim; \
                 the traces cover the RT window only"
            );
            0.0
        }
        Some(tp) => {
            let cycle = match &preloop_ms2 {
                PreloopMs2::Lent(v) => cycle_time_from(v.len(), |i| v.rt(i), |i| v.window(i)),
                PreloopMs2::FullRun(r) => cycle_time_from(r.len(), |i| r.rt(i), |i| r.window(i)),
                PreloopMs2::Catalog(c) => cycle_time_from(c.len(), |i| c.rt(i), |i| c.window(i)),
            };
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
    if trace_pad_s > 0.0 && !p.cfg.emit_rt_window {
        anyhow::bail!(
            "extract: a trace pad needs extract.emit_rt_window, which tells the features stage \
             where each candidate's RT window ends"
        );
    }
    let mut q1_grid: Option<q1frag::Q1Grid> = None;
    let q1_dec_meta: Option<(f64, f64)> = if p.cfg.q1_dec_features && p.cfg.q1_fragments.on() {
        if has_im {
            anyhow::bail!(
                "extract: features.q1_deconvolved reads a scanning \
                     quadrupole's Q1 steps, and these spectra carry 1/K0 (diaPASEF); unset it"
            );
        }
        let (Some(_), Some(tol_steps)) = (p.cfg.q1_model.as_ref(), p.cfg.q1_dec_tol_steps) else {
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
        let mv: Ms2View<'_> = match &preloop_ms2 {
            PreloopMs2::Lent(v) => *v,
            PreloopMs2::FullRun(r) => Ms2View::Run(r),
            PreloopMs2::Catalog(_) => unreachable!("q1_active disables catalog pre-loop"),
        };
        let grid = q1frag::Q1Grid::build(mv, &sweep)?;
        let step_mz = crate::stages::q1dec::grid_step(&grid.target);
        let tol_mz = tol_steps * step_mz;
        q1_grid = Some(grid);
        info!(
            mode = "on_demand",
            step_mz,
            tol_steps,
            tol_mz,
            "extract: Q1-deconvolved evidence (on-demand per-peak Q1 centroids)"
        );
        Some((step_mz, tol_mz))
    } else {
        None
    };
    let guard = Guard {
        win: &win,
        im_gate,
        pad: trace_pad_s,
    };
    let chrom_im = has_im && p.chrom_im;
    let (windows, window_im): (Vec<GridWindow>, Vec<Option<(f32, f32)>>) = if p.cfg.emit_window_grid
    {
        let mut tmp: std::collections::BTreeMap<WindowKey, Vec<f64>> = Default::default();
        match &preloop_ms2 {
            PreloopMs2::Lent(v) => {
                for si in 0..v.len() {
                    tmp.entry(v.window(si).key()).or_default().push(v.rt(si));
                }
            }
            PreloopMs2::FullRun(r) => {
                for si in 0..r.len() {
                    tmp.entry(r.window(si).key()).or_default().push(r.rt(si));
                }
            }
            PreloopMs2::Catalog(c) => {
                for si in 0..c.len() {
                    tmp.entry(c.window(si).key()).or_default().push(c.rt(si));
                }
            }
        }
        tmp.into_iter()
            .map(|((lb, ub, il, iu), mut v)| {
                v.sort_by(|a, b| a.total_cmp(b));
                let im = (il != u32::MAX && iu != u32::MAX)
                    .then(|| (f32::from_bits(il), f32::from_bits(iu)));
                ((f64::from_bits(lb), f64::from_bits(ub), v), im)
            })
            .unzip()
    } else {
        (Vec::new(), Vec::new())
    };
    let slots_have_im = has_im && win.has_im() && window_im.iter().any(|w| w.is_some());
    let grid_slots = match p.cfg.grid_slots {
        GridSlots::Auto if slots_have_im && two_slot_share(&windows) >= TWO_SLOT_MIN_SHARE => {
            GridSlots::ImPoint
        }
        GridSlots::Auto => GridSlots::All,
        explicit => explicit,
    };
    let grid_slots_on = grid_slots != GridSlots::All && slots_have_im;
    if grid_slots != GridSlots::All {
        if grid_slots_on {
            info!(
                grid_slots = ?grid_slots,
                configured = ?p.cfg.grid_slots,
                two_slot_share = two_slot_share(&windows),
                "extract: window grid from the 1/K0-matched slots"
            );
        } else {
            warn!(
                grid_slots = ?grid_slots,
                "extract: extract.grid_slots has no effect here: the spectra, the isolation                  windows or run_windows carry no 1/K0, or the window grid is off"
            );
        }
    }
    let window_max_width =
        windows
            .iter()
            .map(|w| w.1 - w.0)
            .fold(0.0f64, |a, b| if b > a { b } else { a });
    let (mass_off, frag_tol) = mass?;
    let frag_offset = mass_off.scalar_ppm;
    if let Some(path) = crate::masscal::existing(p.mass_cal) {
        info!(
            frag_ppm_offset = frag_offset,
            frag_tol_ppm = frag_tol,
            mz_cal_grid = mass_off.grid_len(),
            "extract: using mass recalibration"
        );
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
    if (p.cfg.q1_precursor || p.cfg.q1_multiscale) && !p.cfg.q1_fragments.on() {
        anyhow::bail!(
            "extract: features.q1_precursor and features.q1_multiscale are read on the RT x \
             step patches of extract.q1_fragments; set it as well"
        );
    }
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
                let mv: Ms2View<'_> = match &preloop_ms2 {
                    PreloopMs2::Lent(v) => *v,
                    PreloopMs2::FullRun(r) => Ms2View::Run(r),
                    PreloopMs2::Catalog(_) => unreachable!("q1_active disables catalog pre-loop"),
                };
                q1frag::Q1Grid::build(mv, &sweep)?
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
    let q1t = p.cfg.q1_traces.on();
    if q1t && q1f_grid.is_none() {
        anyhow::bail!(
            "extract: extract.q1_traces reads the Q1 sweep through the \
             per-fragment decision's grid and calibrated model; set extract.q1_fragments as well"
        );
    }
    let q1t_path = q1_trace_path(p.out_chrom);
    if q1t {
        mumdia_io::refuse_output_over_input(&q1t_path, &inputs)?;
        info!(path = %q1t_path, "extract: traces on Q1 cycles (extract.q1_traces)");
    }
    let q1t_failed = std::sync::atomic::AtomicU64::new(0);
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
    let streamed = !two_pass && stream_bins.is_some();
    let per_peak_claim = matches!(
        p.cfg.peak_claim,
        PeakClaim::WinnerPredictedIntensity | PeakClaim::Proportional
    );
    let memory = memory_budget(p.cfg, p.sibling_bands);
    let rg_in_flight = chrom_in_flight(p.sibling_bands);
    let writer_flight_bytes = rg_in_flight
        .saturating_mul(32 << 20)
        .saturating_mul(1 + usize::from(q1t))
        .saturating_add(2 * (16 << 20));
    let grid_windows_bytes = windows.capacity() * std::mem::size_of::<GridWindow>()
        + windows
            .iter()
            .map(|w| crate::memlog::bytes_of_cap(&w.2))
            .sum::<usize>();
    let has_rt_scan = (p.cfg.emit_demix_features || has_im)
        && matches!(preloop_ms2, PreloopMs2::Lent(Ms2View::Scans(_)));
    let avg_frags_per_cand = if lib.n_candidates() > 0 {
        lib.frag_mz.len() as f64 / lib.n_candidates() as f64
    } else {
        0.0
    };
    let posting_bytes = if per_peak_claim { 14.0 } else { 10.0 };
    let local_slots_est = |loads: &[WindowLoad], w_in_flight: usize| -> usize {
        if !streamed {
            return 0;
        }
        let max_cands = loads.iter().map(|l| l.candidates).max().unwrap_or(0) as f64;
        let threads = (rayon::current_num_threads() / p.sibling_bands.max(1)).max(1);
        let conc = threads.min(w_in_flight.max(1));
        (conc as f64 * max_cands * avg_frags_per_cand * posting_bytes).round() as usize
    };
    let max_batch_scans_of = |groups: &[WinGroup], step: usize| -> usize {
        let step = step.max(1);
        let mut gi = 0usize;
        let mut best = 0usize;
        while gi < groups.len() {
            let mut upto = (gi + step).min(groups.len());
            while upto < groups.len() && groups[upto].lo_cid == groups[gi].lo_cid {
                upto += 1;
            }
            let sum: usize = groups[gi..upto].iter().map(|g| g.scans.len()).sum();
            best = best.max(sum);
            gi = upto;
        }
        best
    };

    // Build window groups + loads, coalesce consecutive identical m/z slots on the streamed
    // path (`EI-06`), decide `CatalogStream` vs `FullRun` (`EI-02`), and run footprint +
    // dynamic `windows_in_flight` step-down (`EI-05`).
    let (wgroups, raw_loads, est_full_ms2_opt) = match &preloop_ms2 {
        PreloopMs2::Lent(v) => {
            let g = window_groups(&lib, v);
            let l = window_loads(&g, v, &lib, guard, restrict.as_ref(), frag_tol);
            (g, l, None)
        }
        PreloopMs2::FullRun(r) => {
            let g = window_groups(&lib, r);
            let l = window_loads(&g, r, &lib, guard, restrict.as_ref(), frag_tol);
            (g, l, None)
        }
        PreloopMs2::Catalog(cat) => {
            let g = window_groups_catalog(&lib, cat);
            let (l, est_bytes) =
                window_loads_catalog(&g, cat, &lib, guard, restrict.as_ref(), frag_tol)?;
            (g, l, Some(est_bytes))
        }
    };
    let (wgroups, loads) = if streamed {
        let (cg, cl) = match &preloop_ms2 {
            PreloopMs2::Lent(v) => {
                coalesce_slot_groups_with_loads(wgroups, raw_loads, |i| v.rt(i), |i| v.window(i))
            }
            PreloopMs2::FullRun(r) => {
                coalesce_slot_groups_with_loads(wgroups, raw_loads, |i| r.rt(i), |i| r.window(i))
            }
            PreloopMs2::Catalog(c) => {
                coalesce_slot_groups_with_loads(wgroups, raw_loads, |i| c.rt(i), |i| c.window(i))
            }
        };
        (cg, cl)
    } else {
        (wgroups, raw_loads)
    };
    let base_in_flight = groups_in_flight(p.cfg, has_im, win.library_fallback);
    if win.library_fallback && p.cfg.windows_in_flight.is_none() {
        info!(
            windows_in_flight = base_in_flight,
            "extract: the RT windows are the library fallback of a run without anchors; \
             half the default windows in flight"
        );
    }
    let ms2_lent = matches!(preloop_ms2, PreloopMs2::Lent(_));
    let ms1_lent = ms1_store.is_lent();
    let base_ms2_cap = match &preloop_ms2 {
        PreloopMs2::Lent(v) => v.capacity_bytes(),
        PreloopMs2::FullRun(r) => r.capacity_bytes(),
        PreloopMs2::Catalog(_) => 0,
    };
    let base_ms2_extra = |w_in_flight: usize| -> usize {
        match (&preloop_ms2, est_full_ms2_opt) {
            (PreloopMs2::Catalog(cat), Some(est_full)) => {
                let max_b = max_batch_scans_of(&wgroups, w_in_flight);
                let frac = if cat.is_empty() {
                    0.0
                } else {
                    (max_b as f64 / cat.len() as f64).min(1.0)
                };
                let mult = if has_im { 2.0 } else { 1.0 };
                let active = (est_full * frac * mult).min(est_full).round() as usize;
                cat.bytes_used().saturating_add(active)
            }
            _ => 0,
        }
    };
    let loaded_init = loaded_bytes_full(LoadedBytesCtx {
        lib: &lib,
        shared_library: used_shared_library,
        ms2_capacity_bytes: base_ms2_cap,
        ms2_lent,
        ms2_extra_bytes: base_ms2_extra(base_in_flight),
        ms2_scan_count,
        ms1: &ms1_store,
        ms1_lent,
        sibling_bands: p.sibling_bands,
        win: &win,
        restrict: restrict.as_ref(),
        q1_dec: None,
        q1f_grid: q1f_grid.as_ref(),
        fidx: fidx.as_ref(),
        grid_windows_bytes,
        has_rt_scan,
        writer_flight_bytes,
        local_index_slots_bytes: local_slots_est(&loads, base_in_flight),
    });
    let in_flight = if streamed {
        effective_windows_in_flight(
            p.cfg,
            base_in_flight,
            &loads,
            loaded_init,
            memory.map(|m| m.0),
            per_peak_claim,
        )
    } else {
        base_in_flight
    };
    if in_flight < base_in_flight {
        info!(
            from = base_in_flight,
            to = in_flight,
            "extract: windows_in_flight stepped down to fit extract.memory_budget_gib"
        );
    }
    // Upgrade small/single-batch catalog pre-loop to `FullRun(load_ms2_run)` (`EI-02`).
    let mut ms2_backing: Ms2Backing<'_> = match preloop_ms2 {
        PreloopMs2::Lent(v) => Ms2Backing::Lent(v),
        PreloopMs2::FullRun(r) => Ms2Backing::FullRun(r),
        PreloopMs2::Catalog(cat) => {
            let est_full = est_full_ms2_opt.unwrap_or(0.0);
            let n_batches = count_batches(&wgroups, in_flight);
            let per_chain_budget = memory
                .map(|m| m.0)
                .or_else(|| {
                    crate::memlog::total_memory()
                        .map(|b| b as f64 / crate::sched::chains_in_flight() as f64)
                })
                .unwrap_or(f64::INFINITY);
            let use_full_run =
                n_batches <= 1 || (est_full <= 2.0 * GIB && est_full <= 0.25 * per_chain_budget);
            if use_full_run {
                info!(
                    n_batches,
                    est_ms2_gib = format!("{:.2}", est_full / GIB),
                    "extract: loading full MS2 run (below catalog-streaming threshold)"
                );
                let run = load_ms2_run(p.ms2)?;
                drop(cat);
                Ms2Backing::FullRun(run)
            } else {
                info!(
                    n_batches,
                    est_ms2_gib = format!("{:.2}", est_full / GIB),
                    "extract: streaming MS2 windows from catalog on demand"
                );
                let wid_hi_cid: Vec<u32> = cat
                    .windows()
                    .iter()
                    .map(|w| lib.candidate_range(w.lower_mz, w.upper_mz).1)
                    .collect();
                let loaded = LoadedBatch::new(cat.len(), cat.windows().len());
                Ms2Backing::Catalog(Box::new(CatalogStream {
                    catalog: cat,
                    loaded,
                    wid_hi_cid,
                    est_full_ms2_bytes: est_full,
                    max_batch_bytes: 0,
                }))
            }
        }
    };
    let (ms2_cap_final, ms2_extra_final) = match &ms2_backing {
        Ms2Backing::Lent(v) => (v.capacity_bytes(), 0),
        Ms2Backing::FullRun(r) => (r.capacity_bytes(), 0),
        Ms2Backing::Catalog(cs) => {
            let max_b = max_batch_scans_of(&wgroups, in_flight);
            let frac = if cs.catalog.is_empty() {
                0.0
            } else {
                (max_b as f64 / cs.catalog.len() as f64).min(1.0)
            };
            let mult = if has_im { 2.0 } else { 1.0 };
            let active = (cs.est_full_ms2_bytes * frac * mult)
                .min(cs.est_full_ms2_bytes)
                .round() as usize;
            (0, cs.catalog.bytes_used().saturating_add(active))
        }
    };
    let loaded = loaded_bytes_full(LoadedBytesCtx {
        lib: &lib,
        shared_library: used_shared_library,
        ms2_capacity_bytes: ms2_cap_final,
        ms2_lent,
        ms2_extra_bytes: ms2_extra_final,
        ms2_scan_count,
        ms1: &ms1_store,
        ms1_lent,
        sibling_bands: p.sibling_bands,
        win: &win,
        restrict: restrict.as_ref(),
        q1_dec: None,
        q1f_grid: q1f_grid.as_ref(),
        fidx: fidx.as_ref(),
        grid_windows_bytes,
        has_rt_scan,
        writer_flight_bytes,
        local_index_slots_bytes: local_slots_est(&loads, in_flight),
    });
    let (budget_hits, load_hits) = {
        let tail = FOOTPRINT_UNDERREAD
            * CAND_CHUNK as f64
            * max_overlapping_hits_per_cand(&loads, 1.0)
            * FOOTPRINT_HIT_BYTES;
        let carry_reserve =
            FOOTPRINT_UNDERREAD * max_carryover_hits(&loads, in_flight) * FOOTPRINT_HIT_BYTES;
        let budget_hits = streamed
            .then(|| {
                hit_budget(
                    p.cfg,
                    p.sibling_bands,
                    crate::sched::chains_in_flight(),
                    memory,
                    loaded + tail + carry_reserve,
                )
            })
            .flatten();
        let load_hits: Vec<f64> = loads.iter().map(|l| l.hits).collect();
        let fp = Footprint::of(
            loads,
            streamed,
            in_flight,
            ms2_scan_count,
            budget_hits,
            per_peak_claim,
            loaded,
            memory,
        );
        check_footprint(&fp, p.cfg, p.sibling_bands, has_im)?;
        (budget_hits, load_hits)
    };
    let mut wgroups = if !streamed && !two_pass {
        Vec::new()
    } else {
        wgroups
    };

    let mut acc: HashMap<u32, Vec<Hit>> = HashMap::new();
    let mut stream_groups: Option<Vec<WinGroup>> = None;
    let mut tw_groups_opt: Option<Vec<WinGroup>> = None;
    let mut tw_reassign = false;
    let mut contested: HashMap<u32, Contested> = HashMap::new();
    let claim_margin = p.cfg.peak_claim_margin as f32;

    if !two_pass {
        if stream_bins.is_some() {
            stream_groups = Some(std::mem::take(&mut wgroups));
        } else {
            let pr = Prober {
                fidx: fidx.as_ref(),
                lib: &lib,
                frag_tol,
            };
            let use_grid = mass_off.grid_mz.len() >= 2;
            let scalar_factor = 1.0 + mass_off.scalar_ppm * 1e-6;
            let mut claimants: Vec<(u32, u16, f32)> = Vec::new();
            let mut trace_only: Vec<(u32, u16)> = Vec::new();
            let mut bucketed_loop = |scans: &dyn Ms2Source| {
                for si in 0..scans.len() {
                    let w = scans.window(si);
                    let (lo, hi) = lib.candidate_range(w.lower_mz, w.upper_mz);
                    if hi <= lo {
                        continue;
                    }
                    let raw_im = scans.im(si);
                    let (gim, sim) = (guard.scan_im(raw_im), raw_im);
                    let rt = scans.rt(si);
                    let pks = scans.peaks(si);
                    let hs = si as u32;
                    let mut g_idx = 0usize;
                    for j in 0..pks.len() {
                        let pim = gim.map(|v| v.get(j));
                        let inten = pks.intensity(j);
                        let obs_mz = pks.mz(j);
                        let obs_mz_f64 = obs_mz as f64;
                        let factor = if use_grid {
                            factor_at_cursor(&mass_off, obs_mz_f64, &mut g_idx)
                        } else {
                            scalar_factor
                        };
                        let q_mz = obs_mz_f64 / factor;
                        claimants.clear();
                        trace_only.clear();
                        {
                            let mut push = |cid: u32, frag: u16, pi: f32| {
                                if restrict.as_ref().is_some_and(|s| !s.contains(cid)) {
                                    return;
                                }
                                match guard.classify(cid as usize, rt, pim) {
                                    WindowHit::Reject => {}
                                    WindowHit::Inside => claimants.push((cid, frag, pi)),
                                    WindowHit::Pad => trace_only.push((cid, frag)),
                                }
                            };
                            pr.probe(None, q_mz, lo, hi, &mut push);
                        }
                        if trace_only.is_empty() && claimants.is_empty() {
                            continue;
                        }
                        let him = peak_hit_im(sim, j);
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
            };
            match &ms2_backing {
                Ms2Backing::Lent(v) => bucketed_loop(v),
                Ms2Backing::FullRun(r) => bucketed_loop(r),
                Ms2Backing::Catalog(_) => unreachable!("bucketed path never uses catalog"),
            }
        }
    } else {
        tw_reassign = matches!(
            p.cfg.peak_claim,
            PeakClaim::CoelutionWinner
                | PeakClaim::CoelutionProportional
                | PeakClaim::CoelutionWinnerMargin
                | PeakClaim::CoelutionDemix
                | PeakClaim::CoelutionShadow
        ) || (matches!(p.cfg.peak_claim, PeakClaim::CoelutionMultiCue)
            && p.cfg.claim_cues.reassign);
        tw_groups_opt = Some(std::mem::take(&mut wgroups));
    }
    drop(wgroups);
    if stream_groups.is_none() && tw_groups_opt.is_none() {
        info!(
            materialized = acc.len(),
            "extract: candidates with evidence"
        );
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

    let scan_window = p.cfg.fixed_scan_window.max(1);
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
    // Bounded row-group encoding on ALL modes (`EI-07`).
    let mut chrom_writer = crate::chromatograms::writer(p.out_chrom, chrom_rg_rows, chrom_layout)
        .with_row_groups_in_flight(rg_in_flight);
    if hash_outputs {
        chrom_writer = chrom_writer.with_content_hash();
    }
    let mut chrom_encoder = crate::chromatograms::Encoder::new(chrom_rg_rows);
    let q1t_writer = q1t.then(|| {
        let w = crate::chromatograms::writer(&q1t_path, chrom_rg_rows, chrom_layout)
            .with_row_groups_in_flight(rg_in_flight);
        if hash_outputs {
            w.with_content_hash()
        } else {
            w
        }
    });
    let mut q1t_encoder = crate::chromatograms::Encoder::new(chrom_rg_rows);

    let mut cand_ids: Vec<u32> = acc.keys().cloned().collect();
    cand_ids.sort_unstable();

    // Stream `psms_extracted` asynchronously on a dedicated OS thread unless demix needs all
    // rows resident (`EI-07`). `PsmStream` itself remains synchronous for `psms_stream_tests`.
    let stream_psms = !p.cfg.emit_demix_features;
    let mut psms = PsmStream::new(p.out_psms, false, lib.global_offset, has_im, hash_outputs);
    psms.rows.lib_cursor = lib_cursor;
    let chrom_offset = lib.global_offset;
    let build_rt_scan = p.cfg.emit_demix_features || has_im;

    let skeleton_rows = std::sync::atomic::AtomicU64::new(0);
    let support_moved = std::sync::atomic::AtomicU64::new(0);
    let gate_score_moved = std::sync::atomic::AtomicU64::new(0);
    let pk_path = format!("{}.peaks.parquet", p.out_psms);
    let mut peak_stream =
        (p.cfg.retain_top_peaks > 1).then(|| PeakStream::new(pk_path.clone(), chrom_offset));
    let is_v2 = chrom_layout == crate::chromatograms::Layout::V2;
    let q1f_active = q1f_grid.is_some();
    let (frag_dict_charge, frag_dict_has_over_u8): (Vec<u8>, bool) = if q1f_active {
        let mut charges = Vec::with_capacity(lib.frag_name_dict.len());
        let mut over = false;
        for s in &lib.frag_name_dict {
            let z = q1frag::frag_charge_of(s);
            if z > u8::MAX as i32 {
                over = true;
            }
            charges.push(z.clamp(1, u8::MAX as i32) as u8);
        }
        (charges, over)
    } else {
        (Vec::new(), false)
    };
    let lib_frag_len = lib.frag_mz.len();
    let stream_groups_len = stream_groups.as_ref().map_or(0, Vec::len);
    let tw_groups_len = tw_groups_opt.as_ref().map_or(0, Vec::len);
    let stream_bins_count = stream_bins.as_ref().map_or(0, |b| b.n_bins);
    let mut n_materialized = 0u64;
    let mut hit_backlog: Option<HitBacklog> = None;
    let mut catalog_max_batch_bytes: Option<usize> = None;
    let mut open_hits_max = 0usize;
    let mut batch_hits_max = 0u64;

    struct DriveArgs<'a> {
        stream_groups: Option<&'a [WinGroup]>,
        tw_groups: Option<&'a [WinGroup]>,
        tw_reassign: bool,
        tw_fidx: Option<&'a FragIndex>,
        tw_claim_margin: f32,
        stream_bins: Option<&'a LogBins>,
        local_stats: &'a LocalIndexStats,
        sibling_bands: usize,
        in_flight: usize,
        guard: Guard<'a>,
        mass_off: &'a MassOffset,
        frag_tol: f64,
        restrict: Option<&'a CandMask>,
        budget_hits: Option<f64>,
        load_hits: &'a [f64],
        prior: f64,
        cand_ids: &'a [u32],
    }

    #[allow(clippy::too_many_arguments)]
    fn drive_resident<S: Ms2Source + ?Sized>(
        args: &DriveArgs<'_>,
        scans: &S,
        eval: &ExtractEvalCtx<'_, '_>,
        state: &mut EmitState<'_>,
        acc: &mut HashMap<u32, Vec<Hit>>,
        contested: &mut HashMap<u32, Contested>,
        acc_stream: &mut HitAcc,
        chunk: &mut HitStore,
        n_materialized: &mut u64,
        hit_backlog: &mut Option<HitBacklog>,
        open_hits_max: &mut usize,
        batch_hits_max: &mut u64,
    ) -> bool {
        let mut stopped = false;
        if let Some(groups) = args.stream_groups {
            let bins = args
                .stream_bins
                .expect("the streamed path implies the fragindex geometry");
            let mut flush = |mut c: Vec<(u32, &mut [Hit])>| -> bool {
                *n_materialized += c.len() as u64;
                emit_batch_with(state, eval, scans, &mut c)
            };
            let mut scale = ScaleTracker::new(args.prior);
            let mut gi = 0usize;
            let mut batch_no = 0usize;
            while gi < groups.len() {
                let est_scale = scale.current();
                let mut upto = (gi + args.in_flight).min(groups.len());
                while upto < groups.len() && groups[upto].lo_cid == groups[gi].lo_cid {
                    upto += 1;
                }
                let bound = groups.get(upto).map(|g| g.lo_cid).unwrap_or(u32::MAX);
                let hits_before = args
                    .local_stats
                    .hits
                    .load(std::sync::atomic::Ordering::Relaxed);
                let (mut stop, backlog) = accumulate_groups(
                    TaskProbe::Local {
                        lib: eval.lib,
                        bins,
                        tol_ppm: args.frag_tol,
                        stats: args.local_stats,
                    },
                    args.sibling_bands,
                    &groups[gi..upto],
                    scans,
                    args.guard,
                    args.mass_off,
                    eval.cfg,
                    args.restrict,
                    bound,
                    args.budget_hits.map(|hits| HitBudget {
                        loads: &args.load_hits[gi..upto],
                        hits,
                        scale: est_scale,
                    }),
                    acc_stream,
                    chunk,
                    &mut flush,
                );
                let batch_hits = args
                    .local_stats
                    .hits
                    .load(std::sync::atomic::Ordering::Relaxed)
                    - hits_before;
                let est: f64 = args.load_hits[gi..upto].iter().sum();
                scale.observe(est, batch_hits);
                batch_no += 1;
                if args.budget_hits.is_some() {
                    let mem = crate::sched::memory_reading();
                    let gib = |b: u64| format!("{:.2}", b as f64 / GIB);
                    info!(
                        batch = batch_no,
                        windows = upto - gi,
                        estimated_hits = est.round() as u64,
                        hits = batch_hits,
                        hit_budget = args
                            .budget_hits
                            .map_or(0, |h| (h / est_scale).round() as u64),
                        rss_gib = mem.map_or("-".to_string(), |m| gib(m.resident)),
                        peak_rss_gib = mem.map_or("-".to_string(), |m| gib(m.peak)),
                        "extract: batch probed"
                    );
                }
                debug!(
                    windows = %format!("{gi}..{upto}"),
                    backlog_high_water_bytes = backlog.high_water_bytes,
                    largest_store_bytes = backlog.largest_store_bytes,
                    "extract: finished hit stores waiting to be merged, this batch"
                );
                *hit_backlog = Some(hit_backlog.unwrap_or_default().max(backlog));
                gi = upto;
                *open_hits_max = (*open_hits_max).max(acc_stream.n_hits());
                *batch_hits_max = (*batch_hits_max).max(batch_hits);
                if !stop
                    && flush_below(
                        &mut acc_stream.runs,
                        bound,
                        CAND_CHUNK,
                        false,
                        true,
                        chunk,
                        &mut flush,
                    )
                {
                    stop = true;
                }
                acc_stream.compact();
                if stop {
                    stopped = true;
                    break;
                }
            }
        } else if let Some(groups) = args.tw_groups {
            // Batched two-pass windows (`EI-25`): process `in_flight` windows at a time and
            // emit/drop finalized candidates `< bound` immediately after each batch.
            let mut gi = 0usize;
            let mut ready_cids: Vec<u32> = Vec::new();
            while gi < groups.len() {
                let mut upto = (gi + args.in_flight.max(1)).min(groups.len());
                while upto < groups.len() && groups[upto].lo_cid == groups[gi].lo_cid {
                    upto += 1;
                }
                let bound = groups.get(upto).map(|g| g.lo_cid).unwrap_or(u32::MAX);
                let (a, c) = extract_twopass_windows(
                    args.tw_fidx,
                    eval.lib,
                    scans,
                    &groups[gi..upto],
                    args.guard,
                    &eval.win.rt_cal,
                    eval.ms1_scans,
                    eval.ms1_rts,
                    args.mass_off,
                    args.frag_tol,
                    eval.cfg,
                    args.restrict,
                    args.tw_reassign,
                    args.tw_claim_margin,
                );
                for (cid, hits) in a {
                    match acc.entry(cid) {
                        std::collections::hash_map::Entry::Vacant(v) => {
                            v.insert(hits);
                        }
                        std::collections::hash_map::Entry::Occupied(mut o) => {
                            o.get_mut().extend(hits);
                        }
                    }
                }
                for (cid, s) in c {
                    let e = contested.entry(cid).or_default();
                    e.won += s.won;
                    e.lost += s.lost;
                    e.n_won += s.n_won;
                    e.n_lost += s.n_lost;
                    e.apportioned += s.apportioned;
                }
                ready_cids.clear();
                ready_cids.extend(acc.keys().copied().filter(|&cid| cid < bound));
                ready_cids.sort_unstable();
                *n_materialized += ready_cids.len() as u64;
                {
                    let tp_eval = ExtractEvalCtx {
                        contested: &*contested,
                        ..*eval
                    };
                    let mut i = 0usize;
                    while i < ready_cids.len() {
                        let end = (i + CAND_CHUNK).min(ready_cids.len());
                        chunk.clear();
                        for &cid in &ready_cids[i..end] {
                            let hits = acc.remove(&cid).expect("id came from the map");
                            chunk.push_segment(cid, &hits);
                        }
                        i = end;
                        let mut slices = chunk.slices_mut();
                        if !emit_batch_with(state, &tp_eval, scans, &mut slices) {
                            stopped = true;
                            break;
                        }
                    }
                }
                contested.retain(|&cid, _| cid >= bound);
                gi = upto;
                if stopped {
                    break;
                }
            }
            if !stopped {
                acc.clear();
                acc.shrink_to_fit();
                contested.clear();
                contested.shrink_to_fit();
            }
        } else {
            let mut i = 0usize;
            while i < args.cand_ids.len() {
                let end = (i + CAND_CHUNK).min(args.cand_ids.len());
                chunk.clear();
                for &cid in &args.cand_ids[i..end] {
                    let hits = acc.remove(&cid).expect("id came from the map");
                    chunk.push_segment(cid, &hits);
                }
                i = end;
                let mut slices = chunk.slices_mut();
                if !emit_batch_with(state, eval, scans, &mut slices) {
                    stopped = true;
                    break;
                }
            }
            acc.clear();
            acc.shrink_to_fit();
        }
        stopped
    }

    let prior = if memory.is_some() {
        FOOTPRINT_UNDERREAD
    } else {
        1.0
    };
    let drive_args = DriveArgs {
        stream_groups: stream_groups.as_deref(),
        tw_groups: tw_groups_opt.as_deref(),
        tw_reassign,
        tw_fidx: fidx.as_ref(),
        tw_claim_margin: claim_margin,
        stream_bins: stream_bins.as_ref(),
        local_stats: &local_stats,
        sibling_bands: p.sibling_bands,
        in_flight,
        guard,
        mass_off: &mass_off,
        frag_tol,
        restrict: restrict.as_ref(),
        budget_hits,
        load_hits: &load_hits,
        prior,
        cand_ids: &cand_ids,
    };

    let empty_contested: HashMap<u32, Contested> = HashMap::new();
    let (chrom_w, q1t_w, psm_w, n_accepted, q1f_classes, q1f_moved) =
        std::thread::scope(|sc| -> Result<_> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<Col>>(2);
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
            let (ptx, psm_thread) = if stream_psms {
                let (ptx, prx) = std::sync::mpsc::sync_channel::<RecordBatch>(2);
                let psm_path = p.out_psms;
                let h = sc.spawn(
                    move || -> Result<(Option<BatchWriter>, std::time::Duration)> {
                        let mut w: Option<BatchWriter> = None;
                        let mut busy = std::time::Duration::ZERO;
                        for batch in prx {
                            let t = Instant::now();
                            let writer = match w.as_mut() {
                                Some(existing) => existing,
                                None => {
                                    let opened = BatchWriter::with_options(
                                        psm_path,
                                        batch.schema(),
                                        psm_write_options(hash_outputs),
                                    )?;
                                    w.insert(opened)
                                }
                            };
                            if batch.num_rows() > 0 {
                                writer.write(&batch)?;
                            }
                            busy += t.elapsed();
                        }
                        Ok((w, busy))
                    },
                );
                (Some(ptx), Some(h))
            } else {
                (None, None)
            };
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

            let mut state = EmitState {
                chrom_layout,
                chrom_im,
                chrom_offset,
                q1t,
                psms: &mut psms,
                ptx: ptx.as_ref(),
                psm_sent_any: false,
                peak_stream: peak_stream.as_mut(),
                chrom_encoder: &mut chrom_encoder,
                q1t_encoder: &mut q1t_encoder,
                tx: &tx,
                qtx: &qtx,
                err: None,
                n_accepted: 0,
                q1f_classes: [0; 3],
                q1f_moved: 0,
                chrom_bytes_total: 0,
                chrom_bytes_max_chunk: 0,
                chrom_send_blocked: std::time::Duration::ZERO,
                chrom_chunks_sent: 0,
            };

            let mut acc_stream = HitAcc::default();
            let mut chunk = HitStore::default();
            let stopped = match &mut ms2_backing {
                Ms2Backing::Catalog(cat) => {
                    let groups = drive_args
                        .stream_groups
                        .expect("catalog path is always streamed");
                    let bins = drive_args
                        .stream_bins
                        .expect("the streamed path implies the fragindex geometry");
                    let rt_scan = if build_rt_scan {
                        RtScanIndex::from_rts(Cow::Borrowed(cat.catalog.rt_seconds()))
                    } else {
                        RtScanIndex::Empty
                    };
                    let eval = ExtractEvalCtx {
                        cfg: p.cfg,
                        retrace_skeleton: p.retrace_skeleton,
                        lib: &lib,
                        win: &win,
                        guard,
                        mass_off: &mass_off,
                        frag_tol,
                        has_im,
                        chrom_im,
                        is_v2,
                        support_min,
                        trace_pad_s,
                        scan_window,
                        ms1_scans: &ms1_store,
                        ms1_dir: &ms1_dir,
                        ms1_rts: &ms1_rts,
                        rt_scan: &rt_scan,
                        windows: &windows,
                        window_im: &window_im,
                        window_max_width,
                        grid_slots,
                        grid_slots_on,
                        q1f_ctx: None,
                        q1t,
                        q1t_failed: &q1t_failed,
                        q1_dec_ctx: None,
                        frag_dict_charge: &[],
                        frag_dict_has_over_u8: false,
                        contested: &contested,
                        skeleton_rows: &skeleton_rows,
                        support_moved: &support_moved,
                        gate_score_moved: &gate_score_moved,
                    };
                    let mut scale = ScaleTracker::new(prior);
                    let mut gi = 0usize;
                    let mut prev_bound = 0u32;
                    let mut batch_no = 0usize;
                    let mut stop_all = false;
                    let mut want_wids: Vec<u32> = Vec::new();
                    while gi < groups.len() {
                        let est_scale = scale.current();
                        let mut upto = (gi + in_flight).min(groups.len());
                        while upto < groups.len() && groups[upto].lo_cid == groups[gi].lo_cid {
                            upto += 1;
                        }
                        let bound = groups.get(upto).map(|g| g.lo_cid).unwrap_or(u32::MAX);
                        want_wids.clear();
                        for g in &groups[gi..upto] {
                            for &si in &g.scans {
                                want_wids.push(cat.catalog.window_id(si));
                            }
                        }
                        want_wids.sort_unstable();
                        want_wids.dedup();
                        let evict_le_cid = if has_im { prev_bound } else { u32::MAX };
                        if let Err(e) = cat.loaded.prepare_batch(
                            &cat.catalog,
                            &want_wids,
                            &cat.wid_hi_cid,
                            evict_le_cid,
                        ) {
                            state.err = Some(e);
                            stop_all = true;
                            break;
                        }
                        cat.max_batch_bytes = cat.max_batch_bytes.max(cat.loaded.capacity_bytes());
                        let src = CatalogMs2Source {
                            catalog: &cat.catalog,
                            loaded: &cat.loaded,
                        };
                        let mut flush = |mut c: Vec<(u32, &mut [Hit])>| -> bool {
                            n_materialized += c.len() as u64;
                            emit_batch_with(&mut state, &eval, &src, &mut c)
                        };
                        let hits_before =
                            local_stats.hits.load(std::sync::atomic::Ordering::Relaxed);
                        let (mut stop, backlog) = accumulate_groups(
                            TaskProbe::Local {
                                lib: &lib,
                                bins,
                                tol_ppm: frag_tol,
                                stats: &local_stats,
                            },
                            p.sibling_bands,
                            &groups[gi..upto],
                            &src,
                            guard,
                            &mass_off,
                            p.cfg,
                            restrict.as_ref(),
                            bound,
                            budget_hits.map(|hits| HitBudget {
                                loads: &load_hits[gi..upto],
                                hits,
                                scale: est_scale,
                            }),
                            &mut acc_stream,
                            &mut chunk,
                            &mut flush,
                        );
                        let batch_hits =
                            local_stats.hits.load(std::sync::atomic::Ordering::Relaxed)
                                - hits_before;
                        let est: f64 = load_hits[gi..upto].iter().sum();
                        scale.observe(est, batch_hits);
                        batch_no += 1;
                        if budget_hits.is_some() {
                            let mem = crate::sched::memory_reading();
                            let gib = |b: u64| format!("{:.2}", b as f64 / GIB);
                            info!(
                                batch = batch_no,
                                windows = upto - gi,
                                estimated_hits = est.round() as u64,
                                hits = batch_hits,
                                hit_budget =
                                    budget_hits.map_or(0, |h| (h / est_scale).round() as u64),
                                rss_gib = mem.map_or("-".to_string(), |m| gib(m.resident)),
                                peak_rss_gib = mem.map_or("-".to_string(), |m| gib(m.peak)),
                                "extract: batch probed"
                            );
                        }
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
                        if !stop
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
                            stop = true;
                        }
                        acc_stream.compact();
                        prev_bound = bound;
                        if stop {
                            stop_all = true;
                            break;
                        }
                    }
                    catalog_max_batch_bytes = Some(cat.max_batch_bytes);
                    stop_all
                }
                Ms2Backing::Lent(v) => {
                    let mv = *v;
                    let rt_scan = if build_rt_scan {
                        RtScanIndex::from_ms2_view(mv)
                    } else {
                        RtScanIndex::Empty
                    };
                    let q1f_ctx_val = p
                        .cfg
                        .q1_model
                        .as_ref()
                        .zip(q1f_grid.as_ref())
                        .map(|(m, g)| q1frag::DecideAt::new(g, m, mv, frag_tol));
                    let q1_dec_ctx_val =
                        q1f_ctx_val
                            .as_ref()
                            .zip(q1_dec_meta)
                            .map(|(x, (step_mz, tol_mz))| {
                                crate::stages::q1dec::Q1DecCtx::with_tol_mz(
                                    x.grid, x.scans, step_mz, tol_mz, frag_tol,
                                )
                            });
                    let eval = ExtractEvalCtx {
                        cfg: p.cfg,
                        retrace_skeleton: p.retrace_skeleton,
                        lib: &lib,
                        win: &win,
                        guard,
                        mass_off: &mass_off,
                        frag_tol,
                        has_im,
                        chrom_im,
                        is_v2,
                        support_min,
                        trace_pad_s,
                        scan_window,
                        ms1_scans: &ms1_store,
                        ms1_dir: &ms1_dir,
                        ms1_rts: &ms1_rts,
                        rt_scan: &rt_scan,
                        windows: &windows,
                        window_im: &window_im,
                        window_max_width,
                        grid_slots,
                        grid_slots_on,
                        q1f_ctx: q1f_ctx_val.as_ref(),
                        q1t,
                        q1t_failed: &q1t_failed,
                        q1_dec_ctx: q1_dec_ctx_val,
                        frag_dict_charge: &frag_dict_charge,
                        frag_dict_has_over_u8,
                        contested: &empty_contested,
                        skeleton_rows: &skeleton_rows,
                        support_moved: &support_moved,
                        gate_score_moved: &gate_score_moved,
                    };
                    drive_resident(
                        &drive_args,
                        &mv,
                        &eval,
                        &mut state,
                        &mut acc,
                        &mut contested,
                        &mut acc_stream,
                        &mut chunk,
                        &mut n_materialized,
                        &mut hit_backlog,
                        &mut open_hits_max,
                        &mut batch_hits_max,
                    )
                }
                Ms2Backing::FullRun(r) => {
                    let r_ref: &crate::spectra::Ms2Run = r;
                    let rt_scan = if build_rt_scan {
                        RtScanIndex::from_rts(Cow::Borrowed(r_ref.rt_seconds()))
                    } else {
                        RtScanIndex::Empty
                    };
                    let q1f_ctx_val = p
                        .cfg
                        .q1_model
                        .as_ref()
                        .zip(q1f_grid.as_ref())
                        .map(|(m, g)| q1frag::DecideAt::new(g, m, Ms2View::Run(r_ref), frag_tol));
                    let q1_dec_ctx_val =
                        q1f_ctx_val
                            .as_ref()
                            .zip(q1_dec_meta)
                            .map(|(x, (step_mz, tol_mz))| {
                                crate::stages::q1dec::Q1DecCtx::with_tol_mz(
                                    x.grid, x.scans, step_mz, tol_mz, frag_tol,
                                )
                            });
                    let eval = ExtractEvalCtx {
                        cfg: p.cfg,
                        retrace_skeleton: p.retrace_skeleton,
                        lib: &lib,
                        win: &win,
                        guard,
                        mass_off: &mass_off,
                        frag_tol,
                        has_im,
                        chrom_im,
                        is_v2,
                        support_min,
                        trace_pad_s,
                        scan_window,
                        ms1_scans: &ms1_store,
                        ms1_dir: &ms1_dir,
                        ms1_rts: &ms1_rts,
                        rt_scan: &rt_scan,
                        windows: &windows,
                        window_im: &window_im,
                        window_max_width,
                        grid_slots,
                        grid_slots_on,
                        q1f_ctx: q1f_ctx_val.as_ref(),
                        q1t,
                        q1t_failed: &q1t_failed,
                        q1_dec_ctx: q1_dec_ctx_val,
                        frag_dict_charge: &frag_dict_charge,
                        frag_dict_has_over_u8,
                        contested: &empty_contested,
                        skeleton_rows: &skeleton_rows,
                        support_moved: &support_moved,
                        gate_score_moved: &gate_score_moved,
                    };
                    drive_resident(
                        &drive_args,
                        r_ref,
                        &eval,
                        &mut state,
                        &mut acc,
                        &mut contested,
                        &mut acc_stream,
                        &mut chunk,
                        &mut n_materialized,
                        &mut hit_backlog,
                        &mut open_hits_max,
                        &mut batch_hits_max,
                    )
                }
            };

            if tw_groups_opt.is_some() {
                info!(
                    materialized = n_materialized,
                    windows = tw_groups_len,
                    windows_in_flight = in_flight,
                    "extract: candidates with evidence"
                );
            }
            if stream_groups.is_some() {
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
                    windows = stream_groups_len,
                    windows_in_flight = in_flight,
                    "extract: candidates with evidence"
                );
                {
                    use std::sync::atomic::Ordering::Relaxed;
                    if let Some(max_b) = catalog_max_batch_bytes {
                        info!(
                            tasks = local_stats.tasks.load(Relaxed),
                            index_builds = local_stats.builds.load(Relaxed),
                            hits = local_stats.hits.load(Relaxed),
                            largest_batch_hits = batch_hits_max,
                            postings = local_stats.postings.load(Relaxed),
                            library_fragments = lib_frag_len,
                            largest_task_index_bytes = local_stats.largest_bytes.load(Relaxed),
                            bins = stream_bins_count,
                            max_catalog_batch_bytes = max_b,
                            "extract: task-local fragment indexes"
                        );
                    } else {
                        info!(
                            tasks = local_stats.tasks.load(Relaxed),
                            index_builds = local_stats.builds.load(Relaxed),
                            hits = local_stats.hits.load(Relaxed),
                            largest_batch_hits = batch_hits_max,
                            postings = local_stats.postings.load(Relaxed),
                            library_fragments = lib_frag_len,
                            largest_task_index_bytes = local_stats.largest_bytes.load(Relaxed),
                            bins = stream_bins_count,
                            "extract: task-local fragment indexes"
                        );
                    }
                }
            }

            if !stopped && state.err.is_none() {
                let _ = tx.send(ChromChunk::default().cols(0, chrom_layout, chrom_im, false));
                if q1t {
                    let _ = qtx.send(ChromChunk::default().cols(0, chrom_layout, false, true));
                }
                if let Some(ptx_ref) = ptx.as_ref() {
                    if state.psms.rows.len() > 0 || !state.psm_sent_any {
                        match state.psms.rows.take_batch(chrom_offset, &lib, p.cfg, 0) {
                            Ok(batch) => {
                                state.psm_sent_any = true;
                                let _ = ptx_ref.send(batch);
                            }
                            Err(e) => {
                                if state.err.is_none() {
                                    state.err = Some(e);
                                }
                            }
                        }
                    }
                }
            }
            let chrom_bytes_max_chunk = state.chrom_bytes_max_chunk;
            let chrom_bytes_total = state.chrom_bytes_total;
            let chrom_chunks_sent = state.chrom_chunks_sent;
            let chrom_send_blocked = state.chrom_send_blocked;
            let n_acc = state.n_accepted;
            let q1f_cls = state.q1f_classes;
            let q1f_mv = state.q1f_moved;
            let mut loop_err = state.err.take();
            drop(state);
            drop(tx);
            drop(qtx);
            drop(ptx);
            let (w, writer_busy) = writer
                .join()
                .map_err(|_| anyhow::anyhow!("chromatogram writer thread panicked"))??;
            let qw = match q1t_thread {
                Some(h) => Some(
                    h.join()
                        .map_err(|_| anyhow::anyhow!("cycle-trace writer thread panicked"))??,
                ),
                None => None,
            };
            let pw = match psm_thread {
                Some(h) => {
                    let (pw_opt, pbusy) = h
                        .join()
                        .map_err(|_| anyhow::anyhow!("psms_extracted writer thread panicked"))??;
                    if let Some(e) = loop_err.take() {
                        return Err(e);
                    }
                    let pw = pw_opt.ok_or_else(|| {
                        anyhow::anyhow!("psms_extracted writer received no batches")
                    })?;
                    Some((pw, pbusy))
                }
                None => {
                    if let Some(e) = loop_err.take() {
                        return Err(e);
                    }
                    None
                }
            };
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
            Ok((w, qw, pw, n_acc, q1f_cls, q1f_mv))
        })?;

    // Release large resident structures before the final publish/report phase (`EI-02`).
    // On `emit_demix_features`, keep `lib` alive until immediately after `psms.finish(&lib, p.cfg)`
    // because static library columns are resolved directly from `&Library` (`EI-17`).
    let ((psms_written, psms_write_busy), chrom_written) = if !p.cfg.emit_demix_features {
        drop(q1f_grid);
        drop(stream_groups);
        drop(tw_groups_opt);
        drop(fidx);
        drop(restrict);
        drop(win);
        drop(windows);
        drop(window_im);
        drop(ms1_rts);
        drop(ms1_dir);
        drop(ms1_store);
        drop(ms2_backing);
        drop(lib);
        drop(acc);
        drop(cand_ids);
        drop(contested);
        let (pw, pbusy) = psm_w.expect("streamed PSM writer");
        close_chromatograms_opt(
            chrom_w,
            close_batch_writer(pw, hash_outputs).map(|w| (w, pbusy)),
            hash_outputs,
        )?
    } else {
        drop(q1f_grid);
        drop(stream_groups);
        drop(tw_groups_opt);
        drop(restrict);
        drop(windows);
        drop(window_im);
        drop(ms1_rts);
        drop(ms1_dir);
        drop(ms1_store);
        drop(acc);
        drop(cand_ids);
        drop(contested);

        let rt_scan = match &ms2_backing {
            Ms2Backing::Lent(v) => RtScanIndex::from_ms2_view(*v),
            Ms2Backing::FullRun(r) => RtScanIndex::from_rts(Cow::Borrowed(r.rt_seconds())),
            Ms2Backing::Catalog(_) => unreachable!("emit_demix_features disables catalog"),
        };
        let run_demix = |scans: &dyn Ms2Source, psms: &mut PsmStream| {
            let mut by_scan: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
            for i in 0..psms.rows.len() {
                if psms.rows.peak_rank[i] != 0 {
                    continue;
                }
                let cid = psms.rows.cid[i];
                if let Some(si) = demix_apex_scan(
                    scans,
                    &rt_scan,
                    psms.rows.apex_rt[i],
                    lib.ion(cid).precursor_mz,
                ) {
                    by_scan.entry(si).or_default().push(cid);
                }
            }
            let n_scans = by_scan.len();
            let n_cands: usize = by_scan.values().map(|v| v.len()).sum();
            let scan_jobs: Vec<(usize, Vec<u32>)> = by_scan.into_iter().collect();
            let solved: Vec<Vec<(u32, DemixFeatures)>> = scan_jobs
                .par_iter()
                .map_init(
                    DemixScratch::default,
                    |scratch, (si, cids)| match demix_solve_scan_with(
                        fidx.as_ref(),
                        &lib,
                        scans,
                        *si,
                        &mass_off,
                        frag_tol,
                        scans.rt(*si),
                        guard,
                        p.cfg,
                        scratch,
                    ) {
                        Some(d) => cids
                            .iter()
                            .map(|&cid| {
                                (
                                    cid,
                                    demix_features_for_with(
                                        &d,
                                        cid,
                                        &mut scratch.dot_acc,
                                        &mut scratch.touched,
                                    ),
                                )
                            })
                            .collect(),
                        None => Vec::new(),
                    },
                )
                .collect();
            let feats: FastMap<u32, DemixFeatures> = solved.into_iter().flatten().collect();
            info!(
                scans_solved = n_scans,
                candidates = n_cands,
                "extract: demix features (one NNLS per apex scan)"
            );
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
        };
        match &ms2_backing {
            Ms2Backing::Lent(v) => run_demix(v, &mut psms),
            Ms2Backing::FullRun(r) => run_demix(r, &mut psms),
            Ms2Backing::Catalog(_) => unreachable!("emit_demix_features disables catalog"),
        }
        drop(fidx);
        drop(rt_scan);
        drop(ms2_backing);
        drop(win);
        let finished = psms.finish(&lib, p.cfg);
        drop(lib);
        close_chromatograms_opt(chrom_w, finished, hash_outputs)?
    };
    let q1t_written = q1t_w
        .map(|w| close_table_writer(w, hash_outputs))
        .transpose()?;
    info!(
        rows = psms_written.rows,
        streamed = stream_psms,
        writer_busy_ms = psms_write_busy.as_millis() as u64,
        "extract: psms_extracted writer"
    );

    if let Some(ps) = peak_stream {
        if let Some(n_peaks) = ps.finish()? {
            info!(peaks = n_peaks, path = %pk_path, "extract: wrote top-K peak table");
        }
    }

    let elapsed = t0.elapsed().as_millis();
    let mut stats = std::collections::BTreeMap::new();
    stats.insert("accepted".to_string(), json!(n_accepted));
    stats.insert("scan_window".to_string(), json!(scan_window));
    if grid_slots_on {
        stats.insert("grid_slots".to_string(), json!(grid_slots));
    }
    if let (Some(b), true) = (hit_backlog, has_im) {
        stats.insert(
            "hit_backlog".to_string(),
            json!({
                "high_water_bytes": b.high_water_bytes,
                "largest_store_bytes": b.largest_store_bytes,
            }),
        );
    }
    if q1f_active {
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
        if has_im {
            if let Some(obj) = params.as_object_mut() {
                obj.insert("reader".into(), json!(crate::instrument::READER_TIMSRUST));
                obj.insert("im_gate".into(), json!(im_gate));
                obj.insert("prec_tol_ppm".into(), json!(prec_tol(p.cfg)));
            }
        }
        if q1f_active {
            if let Some(model) = p.cfg.q1_model.as_ref() {
                if let Some(obj) = params.as_object_mut() {
                    obj.insert(
                        "q1_fragments".into(),
                        json!({
                            "step_mz": model.step_mz,
                            "half_width_mz": model.half_width_mz,
                            "edge_width_mz": model.edge_width_mz,
                            "reach_mz": q1frag::reach_mz(model),
                            "offset_terms": model.offset_terms,
                            "tolerances": model.tolerances,
                            "patch_cycles": 2 * q1frag::PATCH_CYCLES + 1,
                            "profile_cycles": 2 * q1frag::PROFILE_CYCLES + 1,
                            "margin_steps": q1frag::MARGIN_STEPS,
                            "q1_repick": p.cfg.q1_repick,
                            "repick_peaks": p.cfg.q1_repick_peaks,
                        }),
                    );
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
        }
        if let Some((step_mz, tol_mz)) = q1_dec_meta {
            if let Some(obj) = params.as_object_mut() {
                obj.insert(
                    "q1_deconvolved".into(),
                    json!({
                        "gate": false,
                        "features": p.cfg.q1_dec_features,
                        "tol_mz": tol_mz,
                        "step_mz": step_mz,
                        "valley": crate::stages::q1dec::VALLEY,
                        "evidence_cycles": 2 * crate::stages::q1dec::EVIDENCE_CYCLES + 1,
                    }),
                );
            }
        }
        if support_min > 0.0 {
            if let Some(obj) = params.as_object_mut() {
                obj.insert("gate_support_min".into(), json!(support_min));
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
        if p.cfg.gate_min_score > 0.0 && p.cfg.gate_min_score_peaks > 1 {
            if let Some(obj) = params.as_object_mut() {
                obj.insert(
                    "gate_min_score_peaks".into(),
                    json!({
                        "k": p.cfg.gate_min_score_peaks,
                        "moved": gate_score_moved.load(std::sync::atomic::Ordering::Relaxed),
                    }),
                );
            }
        }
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
            content_hash: file.content_hash,
            params,
            stats: stats.clone(),
            model_identity: None,
            elapsed_ms: elapsed,
        };
        report.write_for(path)?;
        written.push(report.written());
    }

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
mod grid_slot_tests;

#[cfg(test)]
mod cand_mask_tests;

#[cfg(test)]
mod frag_set_tests;

#[cfg(test)]
mod trace_rt_tests;

#[cfg(test)]
mod covering_window_tests;

#[cfg(test)]
mod mass_offset_tests;

#[cfg(test)]
mod scan_group_tests;

#[cfg(test)]
mod coelution_tests;

/// The default acceptance gate (`window_mean`) and apex rule (`apex_evidence_rank`), and the
/// opt-in `apex_refine_intensity`, as tables.
#[cfg(test)]
mod apex_gate_tests;

#[cfg(test)]
mod accumulate_tests;

#[cfg(test)]
mod psms_stream_tests;

#[cfg(test)]
mod ms1_near_tests;

#[cfg(test)]
mod run_windows_f32_tests;

#[cfg(test)]
mod q1_tests;
