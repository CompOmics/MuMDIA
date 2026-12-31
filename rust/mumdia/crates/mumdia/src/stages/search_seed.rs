//! Stage S `mumdia search-seed`: a native broad DIA-aware seed search over the
//! inverted fragment index (docs/07_search_seed.md). Its purpose is calibration,
//! not final identification. It sits behind the file contract, so a Sage adapter
//! can replace it later; MVP uses a native Sage-lite hyperscore.
//!
//! Library-level decoys are the single source of truth (no separate engine
//! decoy generation), so target-decoy counting is never mixed-method.

use std::cell::{Cell, RefCell};
use std::cmp::Ordering as CmpOrdering;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use anyhow::{Context, Result};
use mumdia_core::config::{MatcherKind, SearchSeedConfig, SeedRtPrior};
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{write_table_chunked_hashed, Col};
use serde_json::json;
use tracing::{info, warn};

use crate::calibrate::Loess;
use crate::fdr::{count_targets_at_q, target_decoy_q_by, target_decoy_q_split};
use crate::index::Library;
use crate::matchers::fragindex::{FragIndex, LocalIndex, SeedScratch, WindowNarrow};
use crate::spectra::{
    for_each_ms2_top_n_wave, load_ms2, load_ms2_run, nearest_mz, nearest_peak, Ms2Catalog, Ms2Run,
    ScanIm, TopNWaveSpan, STREAM_RAW_PEAK_BUDGET,
};
use crate::stages::quant_pattern::FastMap;
use crate::stages::seed_rescore;
use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak, WindowKey};
use rayon::prelude::*;

pub struct SearchSeedParams<'a> {
    pub ms2: &'a str,
    pub library_precursors: &'a str,
    pub library_fragments: &'a str,
    pub out: &'a str,
    pub cfg: &'a SearchSeedConfig,
    pub bucket_size: usize,
    /// The precursor table is one isolation-window group's band, written with local ids
    /// `0..n` (`groups.window_groups`), and its fragments sit in the library-wide fragment
    /// table at ids `offset..offset + n`. The seed table is then in band-local ids. `None`
    /// is the ordinary whole-library search.
    pub fragment_offset: Option<u32>,
    /// `library_precursors` is the WHOLE library and this stage searches its rows
    /// `[first, first + n)`, loaded directly by row span (`Library::load_for_stage`):
    /// local ids `0..n`, fragments at library-wide ids `first..first + n`, outputs in local
    /// ids exactly as for a band file. A grouped run loads a band this way wherever nothing
    /// rewrites the band's precursor table, instead of writing the band out first.
    /// `fragment_offset` is then `None` (or `Some(first)`). `None` is the ordinary load.
    pub precursor_span: Option<(usize, usize)>,
    /// This run's MS2 scans, already decoded. A grouped search
    /// (`groups.window_groups > 1`) decodes the run once in `run_groups` and lends the
    /// same buffer to every band, because every band re-reads the whole run and only the
    /// library differs. `None` loads them from `ms2`, which is what a standalone
    /// `mumdia search-seed` and an ungrouped `run` do.
    ///
    /// Borrowed, never owned, and the stage only reads them: it takes a shared slice that
    /// it cannot write through, `load_ms2` has already sorted by retention time so it
    /// does not re-sort, `select_peaks` returns peak INDICES rather than truncating
    /// `scan.peaks`, and the mass recalibration this stage fits is written to
    /// `<out>.masscal.json` rather than applied to the peaks. So no band can leave a
    /// trace in the scans the next band sees.
    ///
    /// `select_peaks` is the one to watch. Truncating `scan.peaks` in place is the obvious
    /// way to stop rebuilding an index vector per scan per band, and it would hand the
    /// following band -- and extract, which shares the same buffer -- capped spectra. A
    /// 300-peak cap costs 60% of the peptides on a 50-window Orbitrap DIA run
    /// (docs/04_convert.md).
    ///
    /// An EMPTY slice does not mean "this run has no MS2". It means the caller has
    /// nothing to lend, and the stage decodes `ms2` itself.
    pub ms2_scans: Option<&'a [Ms2Scan]>,
    /// Also write `<out>.masscal.parquet`: the ppm deviation of every matched fragment of
    /// every calibrant PSM, keyed by LIBRARY-WIDE candidate id (see
    /// [`crate::masscal::Calibrants`]).
    ///
    /// Only a grouped run asks for it. A band's own fit is over its own ~2,000 deviations
    /// and its own `spectrum_q`, and combining the bands' fitted scalars is a wider
    /// tolerance than the estimator applied to the union (35% wider, measured; see
    /// [`crate::masscal`]), so `seed-pool` refits over the sidecars instead. Because the
    /// pooled q is not this band's q in either direction, the sidecar carries EVERY target
    /// PSM of the band, not only the ones this band's own q accepts, and `seed-pool`
    /// decides. The band's own `masscal.json` is unaffected: it is still fitted on its
    /// confident targets alone.
    ///
    /// An ungrouped run already fits on every deviation it has, writes no sidecar, and
    /// selects exactly the rows it always did.
    pub emit_calibrants: bool,
    /// Record `observed_im` for every PSM (targets and decoys) with `spectrum_q` at most this,
    /// not only for the confident targets, on spectra with 1/K0. Set by
    /// `rt_im_train.im_window_sizing = "seed_decoy_corrected"`
    /// (`RtImTrainConfig::seed_observed_im_q`), which sizes the 1/K0 window from them. `None`
    /// keeps the seed table exactly as before.
    pub observed_im_q: Option<f64>,
    /// `rt_im_train.relax_im_mass_anchors`
    /// (`RtImTrainConfig::seed_anchor_ladder`): on spectra with 1/K0, when this seed leaves
    /// rt-im-train too few retention-time anchors at `q_train` and the anchor cut relaxes
    /// through `anchor_q_ladder` (`rt_im_train::plan_from_best_q`, the rule `plan_anchors`
    /// applies to the written table), the mass calibrants and the observed 1/K0 of the
    /// anchors take every target below that relaxed cut as well as those at `fdr_seed`.
    /// `None`, a seed that reaches the cut, a run without 1/K0 and a band that writes
    /// calibrants for `seed-pool` keep the calibrants at `fdr_seed`, byte for byte.
    pub anchor_ladder: Option<&'a mumdia_core::config::RtImTrainConfig>,
    /// The library and index, already loaded ([`SeedLibrary::load`]) by a caller that
    /// seeds several runs against the same library (`run-experiment`), instead of each
    /// seed loading them again. It must be the one these params would load: same
    /// precursor and fragment tables, fragment offset, row span, matcher and fragment tolerance;
    /// anything else is refused rather than searched. `None` loads it here.
    pub library: Option<&'a SeedLibrary>,
}

/// A seed's library and fragment index, loaded once and lent to every seed that searches
/// the same library at the same configuration.
///
/// `run-experiment` seeds every run against one base library at one tolerance, and each
/// seed used to load the library and build the index again: identical arrays, rebuilt per
/// run. The lent copy is read-only; the seed never writes through it.
pub struct SeedLibrary {
    lib: Library,
    fidx: Option<FragIndex>,
    /// What it was built from, checked against every seed it is lent to.
    key: SeedLibraryKey,
}

#[derive(Clone, Debug, PartialEq)]
struct SeedLibraryKey {
    precursors: String,
    fragments: String,
    fragment_offset: Option<u32>,
    precursor_span: Option<(usize, usize)>,
    fragindex: bool,
    /// The index carries each posting's fragment ordinal, which
    /// `search_seed.count_fragments_once` reads ([`FragIndex::build_mz_only_with_ordinals`]).
    fragment_ordinals: bool,
    tol_bits: u64,
    bucket_size: usize,
}

impl SeedLibrary {
    /// Load the library a seed with these settings searches, and its index. On the
    /// fragindex matcher this is the m/z-only library and index: the seed reads neither
    /// predicted intensities nor fragment names (the hyperscore is a match count plus
    /// observed intensity, and the mass recalibration walks `frag_mz`), so neither the
    /// library nor the index holds the two payload columns, 12 bytes per fragment at the
    /// build peak ([`Library::load_mz_only_for_stage`], [`FragIndex::build_mz_only`]). They
    /// are still decoded and checked here exactly as the full load checks them, batch by
    /// batch, and discarded, so a library extract would refuse is refused by the seed, before
    /// any DeepLC step. The bucketed matcher keeps the full load, because `page_search` serves
    /// `idx_int` out of arrays built from the intensities.
    ///
    /// Under `search_seed.count_fragments_once` the fragindex index also carries each
    /// posting's fragment ordinal ([`FragIndex::build_mz_only_with_ordinals`], 2 bytes per
    /// posting), which the count-once accumulation keys on. With the key off it is the plain
    /// m/z-only index.
    ///
    /// `fragment_offset` and `precursor_span` select the rows exactly as for
    /// [`Library::load_for_stage`]: the whole table, a band file, or a row span of the
    /// whole table.
    ///
    /// `isolation_windows` are the `isolation_windows.parquet` tables of the runs this library
    /// is for. When the typical window of every run is wide enough to be searched in candidate
    /// blocks (`probe_wide_windows`), the whole-library index is not built and every seed lent
    /// this library searches all its windows in blocks. Empty (runs unknown) builds it.
    pub fn load(
        precursors: &str,
        fragments: &str,
        fragment_offset: Option<u32>,
        precursor_span: Option<(usize, usize)>,
        cfg: &SearchSeedConfig,
        bucket_size: usize,
        isolation_windows: &[String],
    ) -> Result<SeedLibrary> {
        let fragindex = matches!(cfg.matcher, MatcherKind::Fragindex);
        let fragment_ordinals = fragindex && cfg.count_fragments_once;
        let key = SeedLibraryKey {
            precursors: precursors.to_string(),
            fragments: fragments.to_string(),
            fragment_offset,
            precursor_span,
            fragindex,
            fragment_ordinals,
            tol_bits: cfg.fragment_tol_ppm.to_bits(),
            bucket_size,
        };
        if fragindex {
            let lib = Library::load_mz_only_for_stage(
                precursors,
                fragments,
                fragment_offset,
                precursor_span,
            )?;
            let fidx = if !needs_global_index(&lib, isolation_windows, WIDE_WINDOW_CANDIDATES)? {
                info!("search-seed: wide isolation windows, no whole-library fragment index");
                None
            } else if fragment_ordinals {
                Some(FragIndex::build_mz_only_with_ordinals(
                    &lib,
                    cfg.fragment_tol_ppm,
                ))
            } else {
                Some(FragIndex::build_mz_only(&lib, cfg.fragment_tol_ppm))
            };
            return Ok(SeedLibrary { lib, fidx, key });
        }
        let lib = Library::load_for_stage(
            precursors,
            fragments,
            fragment_offset,
            precursor_span,
            bucket_size,
            true,
        )?;
        Ok(SeedLibrary {
            lib,
            fidx: None,
            key,
        })
    }

    pub fn n_candidates(&self) -> usize {
        self.lib.n_candidates()
    }

    /// Owned heap bytes (allocated capacity / payload accounting) held by this library and
    /// its optional fragment index.
    pub fn resident_bytes(&self) -> usize {
        self.lib
            .resident_bytes()
            .saturating_add(self.fidx.as_ref().map_or(0, FragIndex::resident_bytes))
    }
}

/// Whether any run (its `isolation_windows.parquet`) is searched over the whole-library
/// index: its typical window holds at most `wide_window` candidates, or its windows overlap so
/// much that blocks would index the same candidates many times ([`BLOCK_MAX_COVERAGE`]).
fn needs_global_index(
    lib: &Library,
    isolation_windows: &[String],
    wide_window: usize,
) -> Result<bool> {
    if isolation_windows.is_empty() || lib.n_candidates() <= wide_window {
        return Ok(true);
    }
    for path in isolation_windows {
        let t = mumdia_io::table::TableFile::open(path)?;
        let ranges: Vec<(u32, u32)> = t
            .f64("lower")?
            .into_iter()
            .zip(t.f64("upper")?)
            .map(|(lo, hi)| lib.candidate_range(lo, hi))
            .collect();
        let survey = window_survey(&ranges);
        if survey.widest.is_some()
            && (survey.median <= wide_window
                || overlapping(&ranges, lib.n_candidates(), BLOCK_MAX_COVERAGE))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether the distinct windows (the 1/K0 slots of one m/z range count once) cover the library
/// more than `max_coverage` times.
fn overlapping(ranges: &[(u32, u32)], n_candidates: usize, max_coverage: usize) -> bool {
    let mut distinct = ranges.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    let covered: usize = distinct
        .iter()
        .map(|r| r.1.saturating_sub(r.0) as usize)
        .sum();
    covered > max_coverage.saturating_mul(n_candidates)
}

/// Selected-peak byte budget for a streamed super-batch when a shared library is lent (`EI-09`).
const SEED_STREAM_PEAK_BUDGET_SHARED: usize = 128 * 1024 * 1024;
/// Selected-peak byte budget for a streamed super-batch on a single run (`B = 1` on Orbitrap/Astral).
const SEED_STREAM_PEAK_BUDGET_SINGLE: usize = 256 * 1024 * 1024;
/// Cap on upfront `TopNBatch` peak pre-allocation so test sentinel `usize::MAX` stays safe.
const TOP_N_PREALLOC_CAP_BYTES: usize = 512 * 1024 * 1024;
/// Maximum scans decoded at once during Pass 2 calibration (`EI-09`).
const CAL_SCAN_CHUNK: usize = 32_768;
/// Peak-byte cap per Pass 2 calibration chunk (`T1.5`).
const CAL_PEAK_BUDGET: u64 = 128 * 1024 * 1024;
/// Memory budget per `LocalIndex` wave (`EI-10`).
const LOCAL_INDEX_WAVE_BUDGET_BYTES: usize = 512 * 1024 * 1024;
/// A window with more candidates than this is searched in candidate blocks
/// ([`probe_wide_windows`]). Tryptic libraries stay below it.
const WIDE_WINDOW_CANDIDATES: usize = 1 << 19;
/// Fewest and most candidates per block: the most keeps the dense scratch at 1 MiB and the
/// block's candidate ids `u16`; the fewest keeps a block's index build cheap beside its scans.
const BLOCK_CANDIDATES: (usize, usize) = (1 << 13, 1 << 16);
/// Fewest scans of a wide window in one batch that repay indexing its blocks when a
/// whole-library index is there already.
const BLOCK_MIN_SCANS: usize = 200;
/// Windows that cover the library more often than this (a scanning quadrupole's) are searched
/// over one whole-library index: blocks would index each candidate once per window.
const BLOCK_MAX_COVERAGE: usize = 4;

type SeedTask = (usize, usize, usize);
type CalTuple = (u32, u32, f32, f32);
type ScoredCand = (u32, f64, u32);
type BestMap = FastMap<u32, Best>;
type ChunkPartial = (usize, BestMap);

#[derive(Clone, Copy, Debug)]
struct StreamTuning {
    raw_peak_budget: usize,
    peak_budget_shared: usize,
    peak_budget_single: usize,
    cal_scan_chunk: usize,
    local_wave_budget: usize,
    wide_window: usize,
    block_candidates: (usize, usize),
    block_min_scans: usize,
    block_max_coverage: usize,
    /// Every window is searched in blocks and no whole-library index is ever built: the caller
    /// lent a library it loaded without one, and its memory plan counts none.
    blocks_only: bool,
}

impl StreamTuning {
    const DEFAULT: Self = Self {
        raw_peak_budget: STREAM_RAW_PEAK_BUDGET,
        peak_budget_shared: SEED_STREAM_PEAK_BUDGET_SHARED,
        peak_budget_single: SEED_STREAM_PEAK_BUDGET_SINGLE,
        cal_scan_chunk: CAL_SCAN_CHUNK,
        local_wave_budget: LOCAL_INDEX_WAVE_BUDGET_BYTES,
        wide_window: WIDE_WINDOW_CANDIDATES,
        block_candidates: BLOCK_CANDIDATES,
        block_min_scans: BLOCK_MIN_SCANS,
        block_max_coverage: BLOCK_MAX_COVERAGE,
        blocks_only: false,
    };

    fn peak_budget(&self, has_shared_library: bool) -> usize {
        if has_shared_library {
            self.peak_budget_shared
        } else {
            self.peak_budget_single
        }
    }
}

enum Ms2Input<'a> {
    LentScans(&'a [Ms2Scan]),
    LentRun(&'a Ms2Run),
    Stream(&'a str),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReturnMs2 {
    None,
    Scans,
    Run,
}

enum DecodedMs2 {
    None,
    Scans(Vec<Ms2Scan>),
    Run(Ms2Run),
}

struct StreamSearchOpts {
    fragindex: bool,
    has_shared_library: bool,
    tuning: StreamTuning,
    emit_warnings: bool,
}

struct StreamStats {
    n_scans: usize,
    has_im: bool,
}

#[derive(Clone, Copy)]
struct ProbeOpts {
    is_multi_batch: bool,
    tuning: StreamTuning,
}

/// Flat SoA super-batch holding only the `top_n_peaks`-selected `(mz, intensity)` pairs
/// (no `im`) for streamed seed search (`EI-09`).
struct TopNBatch {
    scan_index: Vec<u32>,
    rt_seconds: Vec<f64>,
    file_row: Vec<u64>,
    window_id: Vec<u32>,
    windows: Vec<IsolationWindow>,
    window_intern: FastMap<WindowKey, u32>,
    peak_offsets: Vec<usize>,
    peak_mz: Vec<f32>,
    peak_intensity: Vec<f32>,
}

impl TopNBatch {
    fn with_peak_budget(peak_budget: usize) -> Self {
        let cap_peaks = peak_budget.min(TOP_N_PREALLOC_CAP_BYTES) / 8;
        Self {
            scan_index: Vec::new(),
            rt_seconds: Vec::new(),
            file_row: Vec::new(),
            window_id: Vec::new(),
            windows: Vec::new(),
            window_intern: FastMap::default(),
            peak_offsets: vec![0],
            peak_mz: Vec::with_capacity(cap_peaks),
            peak_intensity: Vec::with_capacity(cap_peaks),
        }
    }

    fn is_empty(&self) -> bool {
        self.scan_index.is_empty()
    }

    fn peak_bytes(&self) -> usize {
        crate::memlog::bytes_of(&self.peak_mz) + crate::memlog::bytes_of(&self.peak_intensity)
    }

    fn clear(&mut self) {
        self.scan_index.clear();
        self.rt_seconds.clear();
        self.file_row.clear();
        self.window_id.clear();
        self.windows.clear();
        self.window_intern.clear();
        self.peak_offsets.clear();
        self.peak_offsets.push(0);
        self.peak_mz.clear();
        self.peak_intensity.clear();
    }

    fn intern_window(&mut self, w: &IsolationWindow) -> u32 {
        let key = w.key();
        match self.window_intern.entry(key) {
            Entry::Occupied(o) => *o.get(),
            Entry::Vacant(v) => {
                let id = u32::try_from(self.windows.len())
                    .expect("distinct isolation windows fit in u32");
                self.windows.push(*w);
                *v.insert(id)
            }
        }
    }

    #[inline]
    fn mz(&self, si: usize) -> &[f32] {
        &self.peak_mz[self.peak_offsets[si]..self.peak_offsets[si + 1]]
    }

    #[inline]
    fn intensity(&self, si: usize) -> &[f32] {
        &self.peak_intensity[self.peak_offsets[si]..self.peak_offsets[si + 1]]
    }

    fn append_wave_span(&mut self, span: TopNWaveSpan, next_file_row: &mut u64) {
        let mut remap = vec![0u32; span.meta.windows.len()];
        for (old_id, (w, &used)) in span
            .meta
            .windows
            .iter()
            .zip(&span.meta.win_used)
            .enumerate()
        {
            if used {
                remap[old_id] = self.intern_window(w);
            }
        }
        let add_scans = span.meta.scan_index.len();
        self.scan_index.reserve(add_scans);
        self.rt_seconds.reserve(add_scans);
        self.file_row.reserve(add_scans);
        self.window_id.reserve(add_scans);
        self.peak_offsets.reserve(add_scans);
        if self.peak_mz.capacity() - self.peak_mz.len() < span.mz.len() {
            self.peak_mz.reserve(span.mz.len());
        }
        if self.peak_intensity.capacity() - self.peak_intensity.len() < span.intensity.len() {
            self.peak_intensity.reserve(span.intensity.len());
        }
        for si in 0..add_scans {
            self.scan_index.push(span.meta.scan_index[si]);
            self.rt_seconds.push(span.meta.rt_seconds[si]);
            self.file_row.push(*next_file_row);
            *next_file_row += 1;
            self.window_id.push(remap[span.meta.window_id[si] as usize]);
            let last = *self.peak_offsets.last().expect("offsets non-empty");
            self.peak_offsets.push(last + span.lens[si] as usize);
        }
        self.peak_mz.extend_from_slice(&span.mz);
        self.peak_intensity.extend_from_slice(&span.intensity);
    }
}

#[derive(Clone, Copy)]
enum Ms2Source<'a> {
    Scans(&'a [Ms2Scan]),
    Run(&'a Ms2Run),
    TopN(&'a TopNBatch),
}

impl Ms2Source<'_> {
    #[inline]
    fn len(&self) -> usize {
        match *self {
            Self::Scans(s) => s.len(),
            Self::Run(r) => r.len(),
            Self::TopN(b) => b.scan_index.len(),
        }
    }

    #[inline]
    fn scan_index(&self, si: usize) -> u32 {
        match *self {
            Self::Scans(s) => s[si].scan_index,
            Self::Run(r) => r.scan_index(si),
            Self::TopN(b) => b.scan_index[si],
        }
    }

    #[inline]
    fn rt(&self, si: usize) -> f64 {
        match *self {
            Self::Scans(s) => s[si].rt_seconds,
            Self::Run(r) => r.rt(si),
            Self::TopN(b) => b.rt_seconds[si],
        }
    }

    #[inline]
    fn window_bounds(&self, si: usize) -> (f64, f64) {
        match *self {
            Self::Scans(s) => (s[si].window.lower_mz, s[si].window.upper_mz),
            Self::Run(r) => {
                let w = r.window(si);
                (w.lower_mz, w.upper_mz)
            }
            Self::TopN(b) => {
                let w = &b.windows[b.window_id[si] as usize];
                (w.lower_mz, w.upper_mz)
            }
        }
    }

    #[inline]
    fn window_key(&self, si: usize) -> WindowKey {
        match *self {
            Self::Scans(s) => s[si].window.key(),
            Self::Run(r) => r.window(si).key(),
            Self::TopN(b) => b.windows[b.window_id[si] as usize].key(),
        }
    }

    /// Stored peaks of scan `si`, before `top_n_peaks`.
    #[inline]
    fn n_peaks(&self, si: usize) -> usize {
        match *self {
            Self::Scans(s) => s[si].peaks.len(),
            Self::Run(r) => r.mz(si).len().min(r.intensity(si).len()),
            Self::TopN(b) => b.mz(si).len(),
        }
    }

    #[inline]
    fn fill_peaks(
        &self,
        si: usize,
        top_n: usize,
        idx_buf: &mut Vec<usize>,
        peaks_buf: &mut Vec<(f64, f32)>,
    ) {
        peaks_buf.clear();
        match *self {
            Self::Scans(s) => {
                let peaks = &s[si].peaks;
                if top_n == 0 || peaks.len() <= top_n {
                    peaks_buf.extend(peaks.iter().map(|p| (p.mz as f64, p.intensity)));
                } else {
                    select_peaks_aos_into(peaks, top_n, idx_buf);
                    peaks_buf.extend(
                        idx_buf
                            .iter()
                            .map(|&pi| (peaks[pi].mz as f64, peaks[pi].intensity)),
                    );
                }
            }
            Self::Run(r) => {
                let mz = r.mz(si);
                let inten = r.intensity(si);
                let n = mz.len().min(inten.len());
                if top_n == 0 || n <= top_n {
                    peaks_buf.extend(
                        mz[..n]
                            .iter()
                            .zip(&inten[..n])
                            .map(|(&m, &it)| (m as f64, it)),
                    );
                } else {
                    select_peaks_slices_into(mz, inten, top_n, idx_buf);
                    peaks_buf.extend(idx_buf.iter().map(|&pi| (mz[pi] as f64, inten[pi])));
                }
            }
            Self::TopN(b) => {
                let mz = b.mz(si);
                let inten = b.intensity(si);
                peaks_buf.extend(mz.iter().zip(inten).map(|(&m, &it)| (m as f64, it)));
            }
        }
    }
}

#[derive(Clone, Copy)]
enum CalScan<'a> {
    Scan(&'a Ms2Scan),
    SoA {
        mz: &'a [f32],
        intensity: &'a [f32],
        im: Option<ScanIm<'a>>,
    },
}

impl<'a> CalScan<'a> {
    #[inline]
    fn nearest(&self, target: f64, tol_ppm: f64) -> Option<usize> {
        match *self {
            Self::Scan(s) => nearest_peak(&s.peaks, target, tol_ppm),
            Self::SoA { mz, .. } => nearest_mz(mz, target, tol_ppm),
        }
    }

    #[inline]
    fn mz_at(&self, j: usize) -> f32 {
        match *self {
            Self::Scan(s) => s.peaks[j].mz,
            Self::SoA { mz, .. } => mz[j],
        }
    }

    #[inline]
    fn intensity_at(&self, j: usize) -> f32 {
        match *self {
            Self::Scan(s) => s.peaks[j].intensity,
            Self::SoA { intensity, .. } => intensity[j],
        }
    }

    #[inline]
    fn im(&self) -> Option<ScanIm<'a>> {
        match *self {
            Self::Scan(s) => s.im.as_deref().map(ScanIm::F32),
            Self::SoA { im, .. } => im,
        }
    }
}

struct CalInputs<'a> {
    rows: &'a [(u32, Best)],
    is_dec: &'a [bool],
    q: &'a [f64],
    lib: &'a Library,
    cfg: &'a SearchSeedConfig,
    fdr_seed: f64,
    relaxed_cut: Option<f64>,
    emit_calibrants: bool,
    gid_base: u32,
    has_im: bool,
    observed_im_q: Option<f64>,
}

struct CalCollected {
    devs: Vec<f64>,
    dev_mz: Vec<f64>,
    calibrants: crate::masscal::Calibrants,
    obs_im_c: Vec<Option<f64>>,
}

struct RowCalData {
    devs: Vec<f64>,
    dev_mz: Vec<f64>,
    cal: Vec<CalTuple>,
}

#[derive(Clone, Copy)]
struct Best {
    score: f64,
    rt: f64,
    matched: u32,
    scan_index: u32,
}

const _: () = assert!(std::mem::size_of::<Best>() == 24);

pub fn run(p: SearchSeedParams) -> Result<u64> {
    run_hashed(p).map(|w| w.rows)
}

/// [`run`], returning the output's row count and the content hash its report records, so
/// an orchestrator can record the artifact without reading and hashing it again. Streams
/// `p.ms2` when `p.ms2_scans` is absent or empty.
pub fn run_hashed(p: SearchSeedParams) -> Result<Written> {
    let input = if let Some(s) = p.ms2_scans.filter(|s| !s.is_empty()) {
        Ms2Input::LentScans(s)
    } else {
        Ms2Input::Stream(p.ms2)
    };
    let (w, _, _) = run_impl(p, input, false, ReturnMs2::None, StreamTuning::DEFAULT)?;
    Ok(w)
}

/// [`run_hashed`], borrowing a pre-decoded flat SoA [`Ms2Run`] instead of streaming or
/// decoding `p.ms2`. Refuses if both `p.ms2_scans` and `ms2_run` are non-empty; an empty
/// lent `ms2_run` falls back to streaming `p.ms2` with a warning when `p.ms2` has scans.
pub fn run_with_ms2_run(p: SearchSeedParams, ms2_run: &Ms2Run) -> Result<Written> {
    let lent_scans = p.ms2_scans.filter(|s| !s.is_empty());
    anyhow::ensure!(
        lent_scans.is_none() || ms2_run.is_empty(),
        "search-seed: both ms2_scans and ms2_run were supplied as non-empty buffers"
    );
    let (input, empty_lent_run) = if let Some(s) = lent_scans {
        (Ms2Input::LentScans(s), false)
    } else if !ms2_run.is_empty() {
        (Ms2Input::LentRun(ms2_run), false)
    } else {
        (Ms2Input::Stream(p.ms2), true)
    };
    let (w, _, _) = run_impl(
        p,
        input,
        empty_lent_run,
        ReturnMs2::None,
        StreamTuning::DEFAULT,
    )?;
    Ok(w)
}

/// [`run_hashed`], handing back the MS2 scans when the stage decoded them itself (`None`
/// when the caller lent them). An orchestrator that runs extract on the same spectra with
/// nothing in between that needs the memory can lend them on instead of decoding the run
/// twice.
pub fn run_returning_scans(p: SearchSeedParams) -> Result<(Written, Option<Vec<Ms2Scan>>)> {
    let input = if let Some(s) = p.ms2_scans.filter(|s| !s.is_empty()) {
        Ms2Input::LentScans(s)
    } else {
        Ms2Input::Stream(p.ms2)
    };
    let (w, scans, _) = run_impl(p, input, false, ReturnMs2::Scans, StreamTuning::DEFAULT)?;
    Ok((w, scans))
}

/// [`run_hashed`], handing back a flat SoA [`Ms2Run`] when the stage decoded `p.ms2` itself
/// (`None` when the caller lent `p.ms2_scans`).
pub fn run_returning_run(p: SearchSeedParams) -> Result<(Written, Option<Ms2Run>)> {
    let input = if let Some(s) = p.ms2_scans.filter(|s| !s.is_empty()) {
        Ms2Input::LentScans(s)
    } else {
        Ms2Input::Stream(p.ms2)
    };
    let (w, _, owned_run) = run_impl(p, input, false, ReturnMs2::Run, StreamTuning::DEFAULT)?;
    Ok((w, owned_run))
}

fn run_impl(
    p: SearchSeedParams,
    input: Ms2Input<'_>,
    empty_lent_run: bool,
    return_ms2: ReturnMs2,
    tuning: StreamTuning,
) -> Result<(Written, Option<Vec<Ms2Scan>>, Option<Ms2Run>)> {
    let t0 = Instant::now();
    let tuning = StreamTuning {
        blocks_only: p.library.is_some_and(|l| l.fidx.is_none()),
        ..tuning
    };
    // `--out` must not be one of this stage's own inputs: every input is read
    // before the output is published, so writing over one replaces it and exits 0
    // (docs/31 F6). The shared guard existed and was wired into two stages.
    mumdia_io::refuse_output_over_input(
        p.out,
        &[
            ("--ms2", p.ms2),
            ("--lib-precursors", p.library_precursors),
            ("--lib-fragments", p.library_fragments),
        ],
    )?;
    let fragindex = matches!(p.cfg.matcher, MatcherKind::Fragindex);
    // Config validation refuses this; a configuration built in code is refused here too,
    // rather than silently counting every matching peak on the bucketed matcher.
    anyhow::ensure!(
        fragindex || !p.cfg.count_fragments_once,
        "search-seed: search_seed.count_fragments_once needs search_seed.matcher = fragindex"
    );
    // The calibrant ids are library-wide: local id plus where the band starts, which is the
    // fragment offset of a band file and the first row of a span.
    let gid_base = p
        .precursor_span
        .map(|(first, _)| first as u32)
        .or(p.fragment_offset)
        .unwrap_or(0);
    if let Some(shared) = p.library {
        let want = SeedLibraryKey {
            precursors: p.library_precursors.to_string(),
            fragments: p.library_fragments.to_string(),
            fragment_offset: p.fragment_offset,
            precursor_span: p.precursor_span,
            fragindex,
            fragment_ordinals: fragindex && p.cfg.count_fragments_once,
            tol_bits: p.cfg.fragment_tol_ppm.to_bits(),
            bucket_size: p.bucket_size,
        };
        if shared.key != want {
            anyhow::bail!(
                "search-seed: the lent seed library was built for {:?}, not for this seed \
                 ({want:?}); load the library for these settings instead",
                shared.key
            );
        }
    }
    let load_lib_only = || -> Result<Library> {
        if fragindex {
            // EI-10: load only the m/z-only library with no upfront global FragIndex.
            Library::load_mz_only_for_stage(
                p.library_precursors,
                p.library_fragments,
                p.fragment_offset,
                p.precursor_span,
            )
        } else {
            Library::load_for_stage(
                p.library_precursors,
                p.library_fragments,
                p.fragment_offset,
                p.precursor_span,
                p.bucket_size,
                true,
            )
        }
    };
    let empty_lent =
        matches!(input, Ms2Input::Stream(_)) && (p.ms2_scans.is_some() || empty_lent_run);
    let decode = || -> Result<DecodedMs2> {
        let Ms2Input::Stream(path) = input else {
            return Ok(DecodedMs2::None);
        };
        match return_ms2 {
            ReturnMs2::None => Ok(DecodedMs2::None),
            ReturnMs2::Scans => {
                let owned = load_ms2(path)?;
                if empty_lent && !owned.is_empty() {
                    warn!(
                        ms2 = path,
                        scans = owned.len(),
                        "search-seed: the caller lent an empty MS2 buffer for a run that has \
                         scans; decoding the artifact instead of searching nothing"
                    );
                }
                Ok(DecodedMs2::Scans(owned))
            }
            ReturnMs2::Run => {
                let owned = load_ms2_run(path)?;
                if empty_lent && !owned.is_empty() {
                    warn!(
                        ms2 = path,
                        scans = owned.len(),
                        "search-seed: the caller lent an empty MS2 buffer for a run that has \
                         scans; decoding the artifact instead of searching nothing"
                    );
                }
                Ok(DecodedMs2::Run(owned))
            }
        }
    };
    // On the fragindex path when returning decoded MS2, overlap the library-only load with
    // spectra decode. Streaming and Bucketed load the library first. The library's error,
    // if any, is still reported first.
    let need_decode = matches!(input, Ms2Input::Stream(_)) && return_ms2 != ReturnMs2::None;
    let (loaded, decoded) = if p.library.is_some() {
        (None, decode())
    } else if fragindex && need_decode {
        let (l, d) = rayon::join(load_lib_only, decode);
        (Some(l), d)
    } else {
        let loaded = load_lib_only();
        let decoded = if loaded.is_ok() {
            decode()
        } else {
            Ok(DecodedMs2::None)
        };
        (Some(loaded), decoded)
    };
    let mut owned_lib: Option<Library> = loaded.transpose()?;
    let decoded_ms2: DecodedMs2 = decoded?;
    let shared_fidx: Option<&FragIndex> = p.library.and_then(|s| s.fidx.as_ref());
    let lib: &Library = match (p.library, owned_lib.as_ref()) {
        (Some(s), _) => &s.lib,
        (None, Some(l)) => l,
        (None, None) => unreachable!("the library loaded because nothing was lent"),
    };
    let (mem_scans, mem_run, stream_path): (Option<&[Ms2Scan]>, Option<&Ms2Run>, Option<&str>) =
        match (&input, &decoded_ms2) {
            (Ms2Input::LentScans(s), _) => (Some(s), None, None),
            (Ms2Input::LentRun(r), _) => (None, Some(r), None),
            (Ms2Input::Stream(_), DecodedMs2::Scans(s)) => (Some(s.as_slice()), None, None),
            (Ms2Input::Stream(_), DecodedMs2::Run(r)) => (None, Some(r), None),
            (Ms2Input::Stream(path), DecodedMs2::None) => (None, None, Some(path)),
        };
    if let Some(s) = mem_scans {
        info!(
            candidates = lib.n_candidates(),
            scans = s.len(),
            "search-seed: loaded"
        );
    } else if let Some(r) = mem_run {
        info!(
            candidates = lib.n_candidates(),
            scans = r.len(),
            "search-seed: loaded"
        );
    } else if let Some(path) = stream_path {
        info!(
            candidates = lib.n_candidates(),
            ms2 = path,
            "search-seed: loaded library (streaming MS2)"
        );
    }

    // `search_seed.rt_prior`, when it can apply here; it then also decides the retry's count.
    let plan = rt_prior_plan(&p)?;
    let seed_irt = match &plan {
        PriorPlan::SeedRows(s) => Some(s),
        _ => None,
    };
    let prior = matches!(plan, PriorPlan::Library | PriorPlan::SeedRows(_));
    let mut prior_skip: Option<String> = match &plan {
        PriorPlan::Skip(why) => Some(why.to_string()),
        _ => None,
    };

    let (mut eval, widened_cfg, widening, has_im) = if let Some(path) = stream_path {
        let opts = StreamSearchOpts {
            fragindex,
            has_shared_library: p.library.is_some(),
            tuning,
            emit_warnings: fragindex,
        };
        let keep_owned_fidx =
            shared_fidx.is_none() && !p.emit_calibrants && p.cfg.widen_tol_below > 0 && fragindex;
        let (base_best, stats, kept_owned_fidx) =
            search_streaming_keep_fidx(lib, shared_fidx, path, p.cfg, opts, keep_owned_fidx)?;
        if empty_lent && stats.n_scans > 0 {
            warn!(
                ms2 = path,
                scans = stats.n_scans,
                "search-seed: the caller lent an empty MS2 buffer for a run that has \
                 scans; decoding the artifact instead of searching nothing"
            );
        }
        info!(
            candidates = lib.n_candidates(),
            scans = stats.n_scans,
            "search-seed: streamed MS2"
        );
        let (kept, wide_cfg, w) = finish_with_widening(
            base_best,
            lib,
            p.cfg,
            !p.emit_calibrants,
            prior,
            seed_irt,
            |wide_cfg| {
                let wide_opts = StreamSearchOpts {
                    fragindex,
                    has_shared_library: p.library.is_some(),
                    tuning,
                    emit_warnings: false,
                };
                search_streaming(
                    lib,
                    shared_fidx.or(kept_owned_fidx.as_ref()),
                    path,
                    wide_cfg,
                    wide_opts,
                )
                .map(|(b, _)| b)
            },
        )?;
        drop(kept_owned_fidx);
        (kept, wide_cfg, w, stats.has_im)
    } else {
        let source = match (mem_scans, mem_run) {
            (Some(s), _) => Ms2Source::Scans(s),
            (None, Some(r)) => Ms2Source::Run(r),
            (None, None) => unreachable!("in-memory source present when not streaming"),
        };
        let has_im = match source {
            Ms2Source::Scans(s) => s.iter().any(|x| x.im.is_some()),
            Ms2Source::Run(r) => r.has_im(),
            Ms2Source::TopN(_) => false,
        };
        let (kept, wide_cfg, w) = search_in_memory_with_widening(
            lib,
            shared_fidx,
            fragindex,
            source,
            p.cfg,
            !p.emit_calibrants,
            prior,
            seed_irt,
            tuning,
        );
        (kept, wide_cfg, w, has_im)
    };

    finalize_seed_eval(&mut eval, seed_irt, p.cfg, &mut prior_skip)?;
    // The tolerance of the search that was kept, which the mass calibration, the observed
    // 1/K0 and the report below follow.
    let cfg: &SearchSeedConfig = widened_cfg.as_ref().unwrap_or(p.cfg);

    let SeedEval {
        rows,
        is_dec,
        q: mut q_c,
        prior_score,
        mut prior_report,
        confident: mut n_at_1pct,
    } = eval;
    if let Some(why) = prior_skip {
        prior_report =
            Some(json!({ "mode": p.cfg.rt_prior, "skipped": why, "irt_source": "none" }));
    } else if let Some(r) = prior_report.as_mut() {
        r["irt_source"] = json!(if seed_irt.is_some() {
            "deeplc_seed_rows"
        } else {
            "library"
        });
        if let Some(s) = seed_irt {
            r["deeplc_peptidoforms"] = json!(s.len());
            r["deeplc_s"] = json!(s.secs.get());
        }
    }
    drop(plan);
    if let Some(r) = &prior_report {
        if let Some(why) = r.get("skipped").and_then(|v| v.as_str()) {
            warn!(
                reason = why,
                "search-seed: search_seed.rt_prior is a no-op on this run"
            );
        } else {
            info!(
                targets_before = %r["targets_before"],
                targets_after = %r["targets_after"],
                window_s = %r["w_s"],
                mode = %r["mode"],
                off_curve_targets = %r["off_curve_targets"],
                off_curve_decoys = %r["off_curve_decoys"],
                demoted_baseline_targets = %r["demoted_baseline_targets"],
                plain_t1_t2_t5 = %r["plain_t1_t2_t5"],
                fits = r["iterations"].as_array().map_or(0, |a| a.len()),
                kept_fit = %r["kept_fit"],
                "search-seed: retention-time prior (search_seed.rt_prior)"
            );
        }
    }

    // Everything below reads the seed's confidence from `q_c`; `score` stays the seed's own.
    let rescore_report = if p.cfg.rescore {
        let r = if p.emit_calibrants || p.fragment_offset.is_some() || p.precursor_span.is_some() {
            json!({ "skipped": "a band of a grouped run: seed-pool re-estimates q over the bands" })
        } else {
            let score: Vec<f64> = (0..rows.len())
                .map(|i| prior_score.as_ref().map_or(rows[i].1.score, |s| s[i]))
                .collect();
            let col = |f: fn(&Best) -> u32| rows.iter().map(|(_, b)| f(b)).collect::<Vec<u32>>();
            let cid: Vec<u32> = rows.iter().map(|&(c, _)| c).collect();
            let owned_run = mem_scans.map(Ms2Run::from_scans);
            let catalog = stream_path.map(Ms2Catalog::open).transpose()?;
            let scans = match (owned_run.as_ref().or(mem_run), &catalog) {
                (Some(r), _) => seed_rescore::Scans::Run(r),
                (None, Some(c)) => seed_rescore::Scans::Catalog(c),
                (None, None) => unreachable!("the spectra are in memory or streamed"),
            };
            let out = seed_rescore::rescore(
                p.library_precursors,
                p.library_fragments,
                scans,
                &seed_rescore::SeedRows {
                    scan_index: &col(|b| b.scan_index),
                    matched: &col(|b| b.matched),
                    charge: &cid.iter().map(|&c| lib.charge(c)).collect::<Vec<_>>(),
                    base_peptide_id: &cid
                        .iter()
                        .map(|&c| lib.base_peptide_id[c as usize])
                        .collect::<Vec<_>>(),
                    cid: &cid,
                    score: &score,
                    is_decoy: &is_dec,
                    q: &q_c,
                },
                cfg.fragment_tol_ppm,
                p.cfg.fdr_seed,
                CAL_PEAK_BUDGET / 10,
            )?;
            if let Some(q) = out.q {
                n_at_1pct = count_targets_at_q(&q, &is_dec, p.cfg.fdr_seed);
                q_c = q;
            }
            out.report
        };
        match r.get("skipped") {
            Some(why) => warn!(reason = %why, "search-seed: search_seed.rescore is a no-op"),
            None => info!(
                targets_before = %r["targets_before"],
                targets_after = %r["targets_after"],
                adopted = %r["adopted"],
                ion_mobility = %r["ion_mobility"],
                "search-seed: re-scored the seed's PSMs (search_seed.rescore)"
            ),
        }
        Some(r)
    } else {
        None
    };

    // Defer output column string materialization (`pform_c`, `prot_c`, etc.) until AFTER
    // Pass 2 completes so Pass 2's MS2 chunk decode never overlaps them in memory (`T1.5`).
    let n_rows = rows.len();

    let relaxed_cut = p
        .anchor_ladder
        .filter(|_| has_im && !p.emit_calibrants)
        .and_then(|rt| {
            let max_q = anchor_max_q(rt);
            let best_q =
                collect_filtered_best_q(&rows, &is_dec, &q_c, prior_score.as_deref(), lib, max_q);
            let plan = crate::stages::rt_im_train::plan_from_best_q(&best_q, rt);
            crate::stages::rt_im_train::relaxed_cut(rt, &plan)
        });
    if let Some(c) = relaxed_cut {
        info!(
            fdr_seed = p.cfg.fdr_seed,
            relaxed_q = c,
            "search-seed: too few retention-time anchors at q_train; the mass calibrants and the \
             anchors' observed 1/K0 follow the relaxed anchor cut \
             (rt_im_train.relax_im_mass_anchors)"
        );
    }

    // Selective Pass 2: collect only the scan indices needed for mass calibration and
    // observed 1/K0.
    let obs_im_q = p.observed_im_q.filter(|_| has_im);
    let mut wanted: Vec<u32> = Vec::new();
    for (i, &(_, b)) in rows.iter().enumerate() {
        let want_cal = !is_dec[i]
            && (q_c[i] <= p.cfg.fdr_seed
                || relaxed_cut.is_some_and(|c| q_c[i] < c)
                || p.emit_calibrants);
        let want_im = obs_im_q.is_some_and(|qm| q_c[i] <= qm);
        if want_cal || want_im {
            wanted.push(b.scan_index);
        }
    }
    wanted.sort_unstable();
    wanted.dedup();

    let cal_inputs = CalInputs {
        rows: &rows,
        is_dec: &is_dec,
        q: &q_c,
        lib,
        cfg,
        fdr_seed: p.cfg.fdr_seed,
        relaxed_cut,
        emit_calibrants: p.emit_calibrants,
        gid_base,
        has_im,
        observed_im_q: obs_im_q,
    };
    let CalCollected {
        devs,
        dev_mz,
        calibrants,
        obs_im_c,
    } = if wanted.is_empty() {
        CalCollected {
            devs: Vec::new(),
            dev_mz: Vec::new(),
            calibrants: crate::masscal::Calibrants::default(),
            obs_im_c: if has_im {
                vec![None; n_rows]
            } else {
                Vec::new()
            },
        }
    } else if let Some(path) = stream_path {
        let catalog = Ms2Catalog::open(path)?;
        let bytes_per_peak: u64 = if catalog.schema_has_im() { 10 } else { 8 };
        let mut last_si_for_scan: FastMap<u32, usize> =
            FastMap::with_capacity_and_hasher(wanted.len(), Default::default());
        for (si, &sidx) in catalog.scan_indices().iter().enumerate() {
            if wanted.binary_search(&sidx).is_ok() {
                last_si_for_scan.insert(sidx, si);
            }
        }
        let mut sis: Vec<usize> = last_si_for_scan.values().copied().collect();
        sis.sort_unstable();
        drop(last_si_for_scan);
        let total_cal_bytes: u64 = sis
            .iter()
            .map(|&si| catalog.est_scan_peaks(si).saturating_mul(bytes_per_peak))
            .sum();
        let max_chunk_scans = tuning.cal_scan_chunk.max(1);
        if total_cal_bytes <= CAL_PEAK_BUDGET && wanted.len() <= max_chunk_scans {
            drop(sis);
            let cal_run = catalog.load_by_scan_index(&wanted)?;
            drop(catalog);
            report_cal_run("seed pass2 cal run", &cal_run);
            let mut scan_by_index: FastMap<u32, usize> =
                FastMap::with_capacity_and_hasher(wanted.len(), Default::default());
            for (si, &sidx) in cal_run.scan_indices().iter().enumerate() {
                scan_by_index.insert(sidx, si);
            }
            let out = collect_calibration_direct(&cal_inputs, |sidx| {
                scan_by_index.get(&sidx).map(|&si| CalScan::SoA {
                    mz: cal_run.mz(si),
                    intensity: cal_run.intensity(si),
                    im: cal_run.im(si),
                })
            })?;
            drop(scan_by_index);
            drop(cal_run);
            out
        } else {
            let out = collect_calibration_chunked(
                &cal_inputs,
                &catalog,
                &sis,
                wanted.len(),
                max_chunk_scans,
                CAL_PEAK_BUDGET,
                bytes_per_peak,
            )?;
            drop(catalog);
            out
        }
    } else if let Some(scans) = mem_scans {
        let mut scan_by_index: FastMap<u32, usize> =
            FastMap::with_capacity_and_hasher(wanted.len(), Default::default());
        for (si, s) in scans.iter().enumerate() {
            if wanted.binary_search(&s.scan_index).is_ok() {
                scan_by_index.insert(s.scan_index, si);
            }
        }
        let out = collect_calibration_direct(&cal_inputs, |sidx| {
            scan_by_index
                .get(&sidx)
                .map(|&si| CalScan::Scan(&scans[si]))
        })?;
        drop(scan_by_index);
        out
    } else if let Some(run) = mem_run {
        let mut scan_by_index: FastMap<u32, usize> =
            FastMap::with_capacity_and_hasher(wanted.len(), Default::default());
        for (si, &sidx) in run.scan_indices().iter().enumerate() {
            if wanted.binary_search(&sidx).is_ok() {
                scan_by_index.insert(sidx, si);
            }
        }
        let out = collect_calibration_direct(&cal_inputs, |sidx| {
            scan_by_index.get(&sidx).map(|&si| CalScan::SoA {
                mz: run.mz(si),
                intensity: run.intensity(si),
                im: run.im(si),
            })
        })?;
        drop(scan_by_index);
        out
    } else {
        unreachable!("either stream_path, mem_scans, or mem_run is present");
    };
    drop(wanted);
    // Keep `widened_cfg` fields before releasing `rows` and `owned_lib`.
    let kept_tol = cfg.fragment_tol_ppm;
    let cal = crate::masscal::MassCal::fit_from(&devs, &dev_mz, cfg);
    drop(devs);
    drop(dev_mz);

    let mut cal_json = cal.to_json();
    if let Some(c) = relaxed_cut {
        cal_json["calibrant_q_relaxed"] = json!(c);
    }
    mumdia_io::json::write_json(&crate::masscal::json_path(p.out), &cal_json)?;
    let calibrant_stats = if p.emit_calibrants {
        let bytes = calibrants.bytes();
        let n_targets = is_dec.iter().filter(|d| !**d).count();
        let n_cal = crate::masscal::write_calibrants(p.out, calibrants)?;
        info!(
            calibrant_deviations = n_cal,
            calibrant_bytes = bytes,
            target_rows = n_targets,
            "search-seed: wrote the calibrant deviations for the pooled mass calibration"
        );
        Some((n_cal, bytes, n_targets))
    } else {
        drop(calibrants);
        None
    };
    info!(
        frag_ppm_offset = cal.frag_ppm_offset,
        frag_tol_learned = cal.frag_tol_ppm,
        cal_passes = cal.cal_passes,
        "search-seed: mass recalibration"
    );

    let n_obs_im = obs_im_c.iter().filter(|v| v.is_some()).count();
    let schema = artifact::seed_psms(has_im);
    let seed_written = write_seed_table_chunked(
        p.out,
        &SeedTableCols {
            rows: &rows,
            is_dec: &is_dec,
            q: &q_c,
            prior_score: prior_score.as_deref(),
            obs_im: &obs_im_c,
            has_im,
            lib,
        },
    )?;
    drop(prior_score);
    drop(q_c);
    drop(is_dec);
    drop(obs_im_c);
    drop(rows);
    // `owned_lib` is no longer borrowed once `cal_inputs` and `lib` end here.
    let _ = owned_lib.take();
    let n = seed_written.rows;

    let elapsed = t0.elapsed().as_millis();
    let mut stats = std::collections::BTreeMap::new();
    stats.insert("psms".to_string(), json!(n));
    stats.insert(format!("targets_at_q{}", p.cfg.fdr_seed), json!(n_at_1pct));
    if has_im {
        stats.insert("with_observed_im".to_string(), json!(n_obs_im));
    }
    if let Some((n_cal, bytes, n_targets)) = calibrant_stats {
        stats.insert("calibrant_deviations".to_string(), json!(n_cal));
        stats.insert("calibrant_bytes".to_string(), json!(bytes));
        stats.insert("calibrant_target_rows".to_string(), json!(n_targets));
    }
    let report = ArtifactReport {
        logical_name: schema.0.to_string(),
        schema_name: schema.0.to_string(),
        schema_version: schema.1,
        stage: "search-seed".to_string(),
        rows: n,
        content_hash: seed_written.content_hash,
        params: {
            let mut v = json!({
                "fragment_tol_ppm": kept_tol,
                "report_psms": p.cfg.report_psms,
                "min_matched_peaks": p.cfg.min_matched_peaks,
                "top_n_peaks": p.cfg.top_n_peaks,
                "fdr_seed": p.cfg.fdr_seed,
            });
            if p.cfg.count_fragments_once {
                v["count_fragments_once"] = json!(true);
            }
            if let Some(r) = &prior_report {
                v["rt_prior"] = r.clone();
            }
            if let Some(r) = &rescore_report {
                v["rescore"] = r.clone();
            }
            if let Some(w) = &widening {
                v["widen_tol"] = json!({
                    "base_fragment_tol_ppm": w.base_tol,
                    "base_confident": w.base_confident,
                    "wide_fragment_tol_ppm": w.wide_tol,
                    "wide_confident": w.wide_confident,
                    "adopted": w.adopted,
                });
            }
            v
        },
        stats,
        model_identity: Some("native-seed-hyperscore-v1".to_string()),
        elapsed_ms: elapsed,
    };
    report.write_for(p.out)?;

    info!(
        psms = n,
        confident = n_at_1pct,
        elapsed_ms = elapsed,
        "search-seed: done"
    );
    let (ret_scans, ret_run) = match decoded_ms2 {
        DecodedMs2::None => (None, None),
        DecodedMs2::Scans(s) => (Some(s), None),
        DecodedMs2::Run(r) => (None, Some(r)),
    };
    Ok((report.written(), ret_scans, ret_run))
}

fn report_cal_run(what: &str, run: &Ms2Run) {
    let mut parts = vec![
        ("peak_mz", crate::memlog::bytes_of(run.all_mz())),
        (
            "peak_intensity",
            crate::memlog::bytes_of(run.all_intensity()),
        ),
        ("peak_offsets", run.peak_offsets().bytes_used()),
    ];
    let im_bytes = run.im_bytes();
    if im_bytes > 0 {
        parts.push(("peak_im", im_bytes));
    }
    crate::memlog::report(what, &parts);
}

struct SeedTableCols<'a> {
    rows: &'a [(u32, Best)],
    is_dec: &'a [bool],
    q: &'a [f64],
    prior_score: Option<&'a [f64]>,
    obs_im: &'a [Option<f64>],
    has_im: bool,
    lib: &'a Library,
}

fn write_seed_table_chunked(path: &str, t: &SeedTableCols<'_>) -> Result<Written> {
    write_table_chunked_hashed(path, t.rows.len(), |range| {
        let k = range.len();
        let mut cid_c = Vec::with_capacity(k);
        let mut pform_c = Vec::with_capacity(k);
        let mut charge_c = Vec::with_capacity(k);
        let mut mz_c = Vec::with_capacity(k);
        let mut base_c = Vec::with_capacity(k);
        let mut prot_c = Vec::with_capacity(k);
        let mut score_c = Vec::with_capacity(k);
        let mut rt_c = Vec::with_capacity(k);
        let mut matched_c = Vec::with_capacity(k);
        let mut scan_c = Vec::with_capacity(k);
        let mut irt_c = Vec::with_capacity(k);
        for (off, &(cid, b)) in t.rows[range.clone()].iter().enumerate() {
            let i = range.start + off;
            let c = t.lib.cand(cid);
            cid_c.push(cid);
            pform_c.push(c.peptidoform.to_string());
            charge_c.push(c.charge);
            mz_c.push(c.precursor_mz);
            base_c.push(c.base_peptide_id);
            prot_c.push(c.protein.to_string());
            score_c.push(t.prior_score.map_or(b.score, |s| s[i]));
            rt_c.push(b.rt);
            matched_c.push(b.matched as i32);
            scan_c.push(b.scan_index);
            irt_c.push(c.predicted_irt);
        }
        let mut cols = vec![
            Col::U32("candidate_id".into(), cid_c),
            Col::Str("peptidoform".into(), pform_c),
            Col::I32("charge".into(), charge_c),
            Col::F64("precursor_mz".into(), mz_c),
            Col::U32("base_peptide_id".into(), base_c),
            Col::Str("protein".into(), prot_c),
            Col::Str("label".into(), label_column(&t.is_dec[range.clone()])),
            Col::F64("score".into(), score_c),
            Col::F64("spectrum_q".into(), t.q[range.clone()].to_vec()),
            Col::F64("observed_rt".into(), rt_c),
            Col::F32("predicted_irt".into(), irt_c),
            Col::I32("matched_peaks".into(), matched_c),
            Col::U32("scan_index".into(), scan_c),
        ];
        if t.has_im {
            cols.push(Col::OptF64("observed_im".into(), t.obs_im[range].to_vec()));
        }
        Ok(cols)
    })
}

fn anchor_max_q(rt: &mumdia_core::config::RtImTrainConfig) -> f64 {
    rt.anchor_q_ladder
        .iter()
        .copied()
        .filter(|q| !q.is_nan())
        .fold(
            if rt.q_train.is_nan() {
                f64::NEG_INFINITY
            } else {
                rt.q_train
            },
            f64::max,
        )
}

fn collect_filtered_best_q(
    rows: &[(u32, Best)],
    is_dec: &[bool],
    q_c: &[f64],
    prior_score: Option<&[f64]>,
    lib: &Library,
    max_q: f64,
) -> HashMap<u32, f64> {
    let eligible = |i: usize, b: Best| {
        let sc = prior_score.map_or(b.score, |s| s[i]);
        !is_dec[i] && q_c[i] < max_q && q_c[i].is_finite() && sc.is_finite() && b.rt.is_finite()
    };
    let n_elig = rows
        .iter()
        .enumerate()
        .filter(|&(i, &(_, b))| eligible(i, b))
        .count();
    let mut best_q: HashMap<u32, f64> = HashMap::with_capacity(n_elig);
    for (i, &(cid, b)) in rows.iter().enumerate() {
        if !eligible(i, b) {
            continue;
        }
        let e = best_q
            .entry(lib.base_peptide_id[cid as usize])
            .or_insert(f64::INFINITY);
        if q_c[i] < *e {
            *e = q_c[i];
        }
    }
    best_q
}

fn collect_calibration_direct<'a>(
    inp: &CalInputs<'a>,
    lookup: impl Fn(u32) -> Option<CalScan<'a>>,
) -> Result<CalCollected> {
    let n_rows = inp.rows.len();
    let mut devs: Vec<f64> = Vec::new();
    let mut dev_mz: Vec<f64> = Vec::new();
    let mut calibrants = crate::masscal::Calibrants::default();
    let mut obs_im_c: Vec<Option<f64>> = if inp.has_im {
        vec![None; n_rows]
    } else {
        Vec::new()
    };
    let mut im_pts: Vec<(f64, f64)> = Vec::new();
    let collect_ppm = 50.0_f64.max(inp.cfg.fragment_tol_ppm);
    for (i, &(cid, b)) in inp.rows.iter().enumerate() {
        if inp.is_dec[i] {
            continue;
        }
        let confident = inp.q[i] <= inp.fdr_seed || inp.relaxed_cut.is_some_and(|c| inp.q[i] < c);
        if !confident && !inp.emit_calibrants {
            continue;
        }
        if let Some(scan) = lookup(b.scan_index) {
            let gid = cid.checked_add(inp.gid_base).with_context(|| {
                format!(
                    "search-seed: candidate id {cid} overflows the band offset {}",
                    inp.gid_base
                )
            })?;
            let mzs = inp.lib.cand_frag_mz(cid);
            for &fmz in mzs {
                let fmz = fmz as f64;
                if let Some(j) = scan.nearest(fmz, collect_ppm) {
                    let pp = mumdia_core::constants::ppm_diff(scan.mz_at(j) as f64, fmz);
                    if confident {
                        devs.push(pp);
                        dev_mz.push(fmz);
                    }
                    if inp.emit_calibrants {
                        calibrants.candidate_id.push(gid);
                        calibrants.scan_index.push(b.scan_index);
                        calibrants.frag_mz.push(fmz as f32);
                        calibrants.ppm.push(pp as f32);
                    }
                }
            }
            if confident && inp.has_im {
                obs_im_c[i] = observed_im_cal(scan, mzs, inp.cfg.fragment_tol_ppm, &mut im_pts);
            }
        }
    }
    if let Some(q_max) = inp.observed_im_q.filter(|_| inp.has_im) {
        for (i, &(cid, b)) in inp.rows.iter().enumerate() {
            if obs_im_c[i].is_some() || inp.q[i].is_nan() || inp.q[i] > q_max {
                continue;
            }
            let Some(scan) = lookup(b.scan_index) else {
                continue;
            };
            obs_im_c[i] = observed_im_cal(
                scan,
                inp.lib.cand_frag_mz(cid),
                inp.cfg.fragment_tol_ppm,
                &mut im_pts,
            );
        }
    }
    Ok(CalCollected {
        devs,
        dev_mz,
        calibrants,
        obs_im_c,
    })
}

fn collect_calibration_chunked(
    inp: &CalInputs<'_>,
    catalog: &Ms2Catalog,
    sis: &[usize],
    wanted_len: usize,
    chunk_size: usize,
    peak_budget: u64,
    bytes_per_peak: u64,
) -> Result<CalCollected> {
    let n_rows = inp.rows.len();

    let mut cal_slot: Vec<usize> = vec![usize::MAX; n_rows];
    let mut cal_slots: Vec<RowCalData> = Vec::new();
    let mut rows_by_scan: FastMap<u32, Vec<usize>> =
        FastMap::with_capacity_and_hasher(wanted_len, Default::default());
    for (i, &(_, b)) in inp.rows.iter().enumerate() {
        let confident = !inp.is_dec[i]
            && (inp.q[i] <= inp.fdr_seed || inp.relaxed_cut.is_some_and(|c| inp.q[i] < c));
        let want_cal = !inp.is_dec[i] && (confident || inp.emit_calibrants);
        let want_im = inp.observed_im_q.is_some_and(|qm| inp.q[i] <= qm);
        if want_cal {
            cal_slot[i] = cal_slots.len();
            cal_slots.push(RowCalData {
                devs: Vec::new(),
                dev_mz: Vec::new(),
                cal: Vec::new(),
            });
        }
        if want_cal || want_im {
            rows_by_scan.entry(b.scan_index).or_default().push(i);
        }
    }

    let mut obs_im_c: Vec<Option<f64>> = if inp.has_im {
        vec![None; n_rows]
    } else {
        Vec::new()
    };
    let mut im_pts: Vec<(f64, f64)> = Vec::new();
    let collect_ppm = 50.0_f64.max(inp.cfg.fragment_tol_ppm);
    let max_scans = chunk_size.max(1);
    let mut c0 = 0usize;
    while c0 < sis.len() {
        let mut c1 = c0;
        let mut chunk_bytes = 0u64;
        while c1 < sis.len() && c1 - c0 < max_scans {
            let sb = catalog
                .est_scan_peaks(sis[c1])
                .saturating_mul(bytes_per_peak);
            if c1 > c0 && chunk_bytes.saturating_add(sb) > peak_budget {
                break;
            }
            chunk_bytes = chunk_bytes.saturating_add(sb);
            c1 += 1;
        }
        let chunk = &sis[c0..c1];
        c0 = c1;
        let cal_run = catalog.load_scans(chunk)?;
        report_cal_run("seed pass2 cal chunk", &cal_run);
        for (si, &sidx) in cal_run.scan_indices().iter().enumerate() {
            let Some(row_ids) = rows_by_scan.get(&sidx) else {
                continue;
            };
            let mz_slice = cal_run.mz(si);
            let inten_slice = cal_run.intensity(si);
            let im_slice = cal_run.im(si);
            for &i in row_ids {
                let (cid, b) = inp.rows[i];
                let confident = !inp.is_dec[i]
                    && (inp.q[i] <= inp.fdr_seed || inp.relaxed_cut.is_some_and(|c| inp.q[i] < c));
                let want_cal = !inp.is_dec[i] && (confident || inp.emit_calibrants);
                if want_cal {
                    let slot = &mut cal_slots[cal_slot[i]];
                    let gid = cid.checked_add(inp.gid_base).with_context(|| {
                        format!(
                            "search-seed: candidate id {cid} overflows the band offset {}",
                            inp.gid_base
                        )
                    })?;
                    let mzs = inp.lib.cand_frag_mz(cid);
                    for &fmz in mzs {
                        let fmz = fmz as f64;
                        if let Some(j) = nearest_mz(mz_slice, fmz, collect_ppm) {
                            let pp = mumdia_core::constants::ppm_diff(mz_slice[j] as f64, fmz);
                            if confident {
                                slot.devs.push(pp);
                                slot.dev_mz.push(fmz);
                            }
                            if inp.emit_calibrants {
                                slot.cal.push((gid, b.scan_index, fmz as f32, pp as f32));
                            }
                        }
                    }
                    if confident && inp.has_im {
                        obs_im_c[i] = observed_im_slices(
                            mz_slice,
                            inten_slice,
                            im_slice,
                            mzs,
                            inp.cfg.fragment_tol_ppm,
                            &mut im_pts,
                        );
                    }
                }
                if inp.has_im
                    && obs_im_c[i].is_none()
                    && !(want_cal && confident)
                    && inp.observed_im_q.is_some_and(|qm| inp.q[i] <= qm)
                {
                    obs_im_c[i] = observed_im_slices(
                        mz_slice,
                        inten_slice,
                        im_slice,
                        inp.lib.cand_frag_mz(cid),
                        inp.cfg.fragment_tol_ppm,
                        &mut im_pts,
                    );
                }
            }
        }
        drop(cal_run);
    }
    drop(rows_by_scan);

    let mut devs = Vec::new();
    let mut dev_mz = Vec::new();
    let mut calibrants = crate::masscal::Calibrants::default();
    for slot in cal_slots {
        devs.extend(slot.devs);
        dev_mz.extend(slot.dev_mz);
        if inp.emit_calibrants {
            for (gid, sidx, fmz, pp) in slot.cal {
                calibrants.candidate_id.push(gid);
                calibrants.scan_index.push(sidx);
                calibrants.frag_mz.push(fmz);
                calibrants.ppm.push(pp);
            }
        }
    }
    Ok(CalCollected {
        devs,
        dev_mz,
        calibrants,
        obs_im_c,
    })
}

/// Stream `path` into compact top-N super-batches, probing each batch with `EI-10` (waves
/// of `LocalIndex` when single-batch and eligible, else lazily built global `FragIndex`
/// dropped before returning) or the bucketed matcher.
fn search_streaming(
    lib: &Library,
    shared_fidx: Option<&FragIndex>,
    path: &str,
    cfg: &SearchSeedConfig,
    opts: StreamSearchOpts,
) -> Result<(BestMap, StreamStats)> {
    search_streaming_keep_fidx(lib, shared_fidx, path, cfg, opts, false).map(|(b, s, _)| (b, s))
}

/// [`search_streaming`], optionally returning any privately built whole-library
/// `FragIndex` so a widening retry can reuse it at `wide_tol_ppm` without rebuilding.
fn search_streaming_keep_fidx(
    lib: &Library,
    shared_fidx: Option<&FragIndex>,
    path: &str,
    cfg: &SearchSeedConfig,
    opts: StreamSearchOpts,
    keep_owned_fidx: bool,
) -> Result<(BestMap, StreamStats, Option<FragIndex>)> {
    let peak_budget = opts.tuning.peak_budget(opts.has_shared_library);
    let top_n = cfg.top_n_peaks;
    let mut top_n_batch = TopNBatch::with_peak_budget(peak_budget);
    let scratch_pool: Mutex<Vec<WorkerGlobalScratch>> = Mutex::new(Vec::new());
    let mut is_multi_batch = false;
    let mut next_file_row = 0u64;
    let mut stream_n_scans = 0usize;
    let mut stream_has_im = false;
    let mut seen_windows: BTreeMap<WindowKey, (f64, f64)> = BTreeMap::new();
    let mut owned_fidx: Option<FragIndex> = None;
    let mut best: BestMap = BestMap::default();

    let flush =
        |batch: &TopNBatch, best_acc: &mut BestMap, owned: &mut Option<FragIndex>, multi: bool| {
            if batch.is_empty() {
                return;
            }
            let batch_best = if opts.fragindex {
                let plan = build_batch_plan_top_n(
                    batch,
                    lib,
                    rayon::current_num_threads(),
                    SEED_MIN_CHUNK_SCANS,
                );
                dispatch_fragindex_probe(
                    lib,
                    shared_fidx,
                    owned,
                    plan,
                    Ms2Source::TopN(batch),
                    cfg,
                    ProbeOpts {
                        is_multi_batch: multi,
                        tuning: opts.tuning,
                    },
                    &scratch_pool,
                )
            } else {
                search_best_bucketed_batch(lib, batch, cfg)
            };
            merge_best(best_acc, batch_best);
        };

    for_each_ms2_top_n_wave(
        path,
        opts.tuning.raw_peak_budget,
        |mz, inten, idx_buf| select_peaks_slices_into(mz, inten, top_n, idx_buf),
        |has_im, span| {
            let n = span.meta.scan_index.len();
            if n == 0 {
                return Ok(());
            }
            stream_n_scans += n;
            stream_has_im |= has_im;
            for (w, &used) in span.meta.windows.iter().zip(&span.meta.win_used) {
                if used {
                    seen_windows
                        .entry(w.key())
                        .or_insert((w.lower_mz, w.upper_mz));
                }
            }
            let add_bytes =
                crate::memlog::bytes_of(&span.mz) + crate::memlog::bytes_of(&span.intensity);
            if !top_n_batch.is_empty()
                && top_n_batch.peak_bytes().saturating_add(add_bytes) > peak_budget
            {
                is_multi_batch = true;
                flush(&top_n_batch, &mut best, &mut owned_fidx, true);
                top_n_batch.clear();
            }
            top_n_batch.append_wave_span(span, &mut next_file_row);
            Ok(())
        },
    )?;

    if !top_n_batch.is_empty() {
        flush(&top_n_batch, &mut best, &mut owned_fidx, is_multi_batch);
        top_n_batch.clear();
    }
    drop(scratch_pool);
    let kept_fidx = if keep_owned_fidx { owned_fidx } else { None };

    if opts.emit_warnings && opts.fragindex {
        let group_windows: Vec<(f64, f64)> = seen_windows.values().copied().collect();
        emit_window_warnings(&group_windows, lib);
    }

    Ok((
        best,
        StreamStats {
            n_scans: stream_n_scans,
            has_im: stream_has_im,
        },
        kept_fidx,
    ))
}

/// Best-per-candidate PSM at `cfg.fragment_tol_ppm`. The fragindex path (`idx`, built at
/// that tolerance) parallelizes across isolation-window groups (each scan belongs to exactly
/// one window, so groups are independent) and is bit-identical to the serial path via a
/// deterministic per-candidate merge; the bucketed path stays serial.
#[cfg(test)]
fn search_best(
    lib: &Library,
    idx: Option<&FragIndex>,
    scans: &[Ms2Scan],
    cfg: &SearchSeedConfig,
) -> BestMap {
    if let Some(idx) = idx {
        return seed_fragindex_windows(idx, scans, cfg);
    }
    search_best_bucketed_source(lib, Ms2Source::Scans(scans), cfg)
}

fn search_best_in_memory(
    lib: &Library,
    shared_fidx: Option<&FragIndex>,
    fragindex: bool,
    source: Ms2Source<'_>,
    cfg: &SearchSeedConfig,
    tuning: StreamTuning,
) -> BestMap {
    search_best_in_memory_keep_fidx(lib, shared_fidx, fragindex, source, cfg, tuning, false).0
}

fn search_best_in_memory_keep_fidx(
    lib: &Library,
    shared_fidx: Option<&FragIndex>,
    fragindex: bool,
    source: Ms2Source<'_>,
    cfg: &SearchSeedConfig,
    tuning: StreamTuning,
    keep_owned_fidx: bool,
) -> (BestMap, Option<FragIndex>) {
    if !fragindex {
        return (search_best_bucketed_source(lib, source, cfg), None);
    }
    let plan = build_batch_plan_source(
        source,
        lib,
        rayon::current_num_threads(),
        SEED_MIN_CHUNK_SCANS,
    );
    emit_window_warnings(&plan.group_windows, lib);
    let mut owned_fidx: Option<FragIndex> = None;
    let scratch_pool: Mutex<Vec<WorkerGlobalScratch>> = Mutex::new(Vec::new());
    let best = dispatch_fragindex_probe(
        lib,
        shared_fidx,
        &mut owned_fidx,
        plan,
        source,
        cfg,
        ProbeOpts {
            is_multi_batch: false,
            tuning,
        },
        &scratch_pool,
    );
    drop(scratch_pool);
    let kept_fidx = if keep_owned_fidx { owned_fidx } else { None };
    (best, kept_fidx)
}

fn search_best_bucketed_source(
    lib: &Library,
    source: Ms2Source<'_>,
    cfg: &SearchSeedConfig,
) -> BestMap {
    let mut best: BestMap = BestMap::default();
    let mut idx_buf: Vec<usize> = Vec::new();
    let mut peaks_buf: Vec<(f64, f32)> = Vec::new();
    let mut acc: FastMap<u32, (u32, f64)> = FastMap::default();
    let mut scored: Vec<ScoredCand> = Vec::new();
    let ln_fact = ln_factorial_table();
    for si in 0..source.len() {
        let (win_lo, win_hi) = source.window_bounds(si);
        let (lo, hi) = lib.candidate_range(win_lo, win_hi);
        if hi <= lo {
            continue;
        }
        source.fill_peaks(si, cfg.top_n_peaks, &mut idx_buf, &mut peaks_buf);
        acc.clear();
        for &(obs_mz, inten) in &peaks_buf {
            let inten = inten as f64;
            lib.page_search(obs_mz, cfg.fragment_tol_ppm, lo, hi, |cid, _mz, _pi| {
                let e = acc.entry(cid).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += inten;
            });
        }
        scored.clear();
        scored.extend(
            acc.iter()
                .filter(|(_, v)| v.0 as usize >= cfg.min_matched_peaks)
                .map(|(&cid, &v)| (cid, hyperscore_with(ln_fact, v.0, v.1), v.0)),
        );
        truncate_top_scored(&mut scored, cfg.report_psms);
        update_local_best(&mut best, &scored, source.rt(si), source.scan_index(si));
    }
    best
}

fn search_best_bucketed_batch(lib: &Library, batch: &TopNBatch, cfg: &SearchSeedConfig) -> BestMap {
    let mut order: Vec<usize> = (0..batch.scan_index.len()).collect();
    let cmp = |a: usize, b: usize| {
        batch.rt_seconds[a]
            .total_cmp(&batch.rt_seconds[b])
            .then(batch.file_row[a].cmp(&batch.file_row[b]))
    };
    if !order.windows(2).all(|w| !cmp(w[0], w[1]).is_gt()) {
        order.sort_unstable_by(|&a, &b| cmp(a, b));
    }
    let mut best: BestMap = BestMap::default();
    let mut acc: FastMap<u32, (u32, f64)> = FastMap::default();
    let mut scored: Vec<ScoredCand> = Vec::new();
    let ln_fact = ln_factorial_table();
    for si in order {
        let w = &batch.windows[batch.window_id[si] as usize];
        let (lo, hi) = lib.candidate_range(w.lower_mz, w.upper_mz);
        if hi <= lo {
            continue;
        }
        acc.clear();
        for (&mz, &inten) in batch.mz(si).iter().zip(batch.intensity(si)) {
            let inten = inten as f64;
            let obs_mz = mz as f64;
            lib.page_search(obs_mz, cfg.fragment_tol_ppm, lo, hi, |cid, _mz, _pi| {
                let e = acc.entry(cid).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += inten;
            });
        }
        scored.clear();
        scored.extend(
            acc.iter()
                .filter(|(_, v)| v.0 as usize >= cfg.min_matched_peaks)
                .map(|(&cid, &v)| (cid, hyperscore_with(ln_fact, v.0, v.1), v.0)),
        );
        truncate_top_scored(&mut scored, cfg.report_psms);
        update_local_best(
            &mut best,
            &scored,
            batch.rt_seconds[si],
            batch.scan_index[si],
        );
    }
    best
}

struct SeedEval {
    rows: Vec<(u32, Best)>,
    is_dec: Vec<bool>,
    q: Vec<f64>,
    prior_score: Option<Vec<f64>>,
    prior_report: Option<serde_json::Value>,
    confident: usize,
}

/// Consume `best` into candidate-sorted rows, compute target-decoy q-values, and run the
/// retention-time prior once when enabled (`best` drops before DeepLC and `rt_prior`).
fn evaluate_seed(
    best: BestMap,
    lib: &Library,
    cfg: &SearchSeedConfig,
    prior: bool,
    seed_irt: Option<&SeedRowIrt>,
) -> SeedEval {
    let mut rows: Vec<(u32, Best)> = best.into_iter().collect();
    rows.par_sort_unstable_by_key(|(cid, _)| *cid);
    let is_dec: Vec<bool> = rows
        .iter()
        .map(|&(cid, _)| lib.is_decoy[cid as usize])
        .collect();
    let q = target_decoy_q_by(rows.len(), |i| (rows[i].1.score, is_dec[i]));
    // A failed DeepLC call leaves the plain ranking (the caller reports it).
    if !prior || seed_irt.is_some_and(|s| !s.fill_rows(&rows, lib)) {
        let confident = count_targets_at_q(&q, &is_dec, cfg.fdr_seed);
        return SeedEval {
            rows,
            is_dec,
            q,
            prior_score: None,
            prior_report: None,
            confident,
        };
    }
    let score: Vec<f64> = rows.iter().map(|&(_, b)| b.score).collect();
    let rt: Vec<f64> = rows.iter().map(|&(_, b)| b.rt).collect();
    let irt: Vec<f64> = match seed_irt {
        Some(s) => s.lookup_rows(&rows, lib),
        None => rows
            .iter()
            .map(|&(c, _)| lib.predicted_irt[c as usize] as f64)
            .collect(),
    };
    let (q, prior_score, report) = rt_prior(&score, &is_dec, &rt, &irt, q, cfg);
    drop(score);
    drop(rt);
    drop(irt);
    let confident = count_targets_at_q(&q, &is_dec, cfg.fdr_seed);
    SeedEval {
        rows,
        is_dec,
        q,
        prior_score,
        prior_report: Some(report),
        confident,
    }
}

/// Apply post-search DeepLC failure handling, recomputing plain `q` if base DeepLC succeeded
/// while a rejected wide retry failed under `rt_prior_from_default = true`.
fn finalize_seed_eval(
    eval: &mut SeedEval,
    seed_irt: Option<&SeedRowIrt>,
    cfg: &SearchSeedConfig,
    prior_skip: &mut Option<String>,
) -> Result<()> {
    if let Some(e) = seed_irt.and_then(SeedRowIrt::failure) {
        anyhow::ensure!(
            cfg.rt_prior_from_default,
            "search-seed: search_seed.rt_prior could not predict the seed rows' retention \
             times with DeepLC (the library's iRT is the native model's or a placeholder): {e}"
        );
        *prior_skip = Some(format!(
            "DeepLC could not predict the seed rows' retention times: {e}"
        ));
        if eval.prior_report.is_some() {
            eval.q = target_decoy_q_by(eval.rows.len(), |i| (eval.rows[i].1.score, eval.is_dec[i]));
            eval.prior_score = None;
            eval.prior_report = None;
            eval.confident = count_targets_at_q(&eval.q, &eval.is_dec, cfg.fdr_seed);
        }
    }
    Ok(())
}

/// What `search_seed.rt_prior` does on this seed.
enum PriorPlan<'a> {
    /// Off (or `auto` unresolved, in a standalone stage).
    Off,
    /// A no-op, for this reason.
    Skip(&'static str),
    /// The fit reads the library's iRT.
    Library,
    /// The fit reads DeepLC's iRT of the seed's rows ([`SeedRowIrt`]).
    SeedRows(SeedRowIrt<'a>),
}

/// The plan for `search_seed.rt_prior` on this seed. A library whose iRT is the native
/// model's or the placeholder of a deferred DeepLC pass (a FASTA build under
/// `predict_frag.defer_deeplc_to_multihead`) orders peptides too loosely for the prior, so
/// DeepLC predicts the seed's rows instead; without an interpreter an explicit prior is an
/// error and the diaPASEF default a no-op.
fn rt_prior_plan<'a>(p: &SearchSeedParams) -> Result<PriorPlan<'a>> {
    // `auto` reaches a standalone stage unresolved and reads as `off`.
    if p.cfg.rt_prior.is_off() {
        return Ok(PriorPlan::Off);
    }
    // Config validation refuses a grouped run; a band built in code is skipped here.
    if p.emit_calibrants {
        return Ok(PriorPlan::Skip(
            "a band of a grouped run: seed-pool re-estimates q over the bands",
        ));
    }
    if !library_irt_is_native(p.library_precursors) {
        return Ok(PriorPlan::Library);
    }
    match &p.cfg.rt_prior_deeplc {
        Some((python, script_dir)) => {
            let script = crate::sidecar::resolve_script(script_dir, "deeplc_worker.py");
            let workdir = std::path::Path::new(p.out)
                .parent()
                .map(|d| d.to_string_lossy().into_owned())
                .filter(|d| !d.is_empty())
                .unwrap_or_else(|| ".".to_string());
            Ok(PriorPlan::SeedRows(SeedRowIrt::new(Box::new(
                DeeplcSidecarPredictor {
                    python: python.clone(),
                    script,
                    workdir,
                },
            ))))
        }
        None => {
            anyhow::ensure!(
                p.cfg.rt_prior_from_default,
                "search-seed: search_seed.rt_prior = {:?} on a library whose iRT is the native \
                 model's or a deferred DeepLC placeholder needs a DeepLC interpreter \
                 (predict_frag.deeplc_python) to predict the seed rows' retention times; set \
                 one, or search_seed.rt_prior = off",
                p.cfg.rt_prior
            );
            Ok(PriorPlan::Skip(
                "the library's iRT is the native model's (or its placeholder for a deferred \
                 DeepLC prediction) and no DeepLC interpreter is configured to predict the seed \
                 rows' (predict_frag.deeplc_python)",
            ))
        }
    }
}

/// DeepLC's iRT for the seed's rows, standing in for a native or placeholder library iRT in
/// the prior's fit only: the library table and the seed table's `predicted_irt` are not
/// changed. One prediction per unique peptidoform of the rows searched, targets and decoys
/// alike, requested in sorted order and kept across the tolerance retry, which asks only for
/// the peptidoforms its wider search adds.
/// Predicts the iRT of `n` peptidoforms streamed by index via `pep_at`, returning one value
/// per input (`NaN`: none).
trait IrtPredictor {
    fn predict<'b>(&self, n: usize, pep_at: &(dyn Fn(usize) -> &'b str + 'b)) -> Result<Vec<f32>>;
}

struct DeeplcSidecarPredictor {
    python: String,
    script: String,
    workdir: String,
}

impl IrtPredictor for DeeplcSidecarPredictor {
    fn predict<'b>(&self, n: usize, pep_at: &(dyn Fn(usize) -> &'b str + 'b)) -> Result<Vec<f32>> {
        let dense = crate::sidecar::prepare_deeplc_call(
            &self.python,
            &self.script,
            &self.workdir,
            n,
            |i| pep_at(i),
        )?
        .exec()?;
        Ok((0..n as u32)
            .map(|i| dense.get(i).unwrap_or(f32::NAN))
            .collect())
    }
}

#[derive(Default)]
struct SeedIrtCache {
    /// Representative `candidate_id` per unique predicted peptidoform, strictly sorted
    /// ascending by `lib.peptidoform(cid)` (4 B/unique).
    rep_cids: Vec<u32>,
    /// Predicted iRT aligned 1-to-1 with `rep_cids` (4 B/unique).
    vals: Vec<f32>,
}

struct SeedRowIrt<'a> {
    predict: Box<dyn IrtPredictor + 'a>,
    cache: RefCell<SeedIrtCache>,
    failed: RefCell<Option<String>>,
    secs: Cell<f64>,
}

impl<'a> SeedRowIrt<'a> {
    fn new(predict: Box<dyn IrtPredictor + 'a>) -> Self {
        Self {
            predict,
            cache: RefCell::new(SeedIrtCache::default()),
            failed: RefCell::new(None),
            secs: Cell::new(0.0),
        }
    }

    /// Predict the peptidoforms of `cids` not predicted yet. False once a call failed.
    fn fill_cids(&self, cids: impl IntoIterator<Item = u32>, lib: &Library) -> bool {
        if self.failed.borrow().is_some() {
            return false;
        }
        let mut want_cids: Vec<u32> = cids.into_iter().collect();
        want_cids.par_sort_unstable_by(|&a, &b| lib.peptidoform(a).cmp(lib.peptidoform(b)));
        want_cids.dedup_by(|a, b| lib.peptidoform(*a) == lib.peptidoform(*b));

        let missing_cids: Vec<u32> = {
            let cache = self.cache.borrow();
            if cache.rep_cids.is_empty() {
                want_cids
            } else {
                let mut missing = Vec::new();
                let mut j = 0usize;
                let have = &cache.rep_cids;
                for &wc in &want_cids {
                    let wp = lib.peptidoform(wc);
                    while j < have.len() && lib.peptidoform(have[j]) < wp {
                        j += 1;
                    }
                    if j == have.len() || lib.peptidoform(have[j]) != wp {
                        missing.push(wc);
                    }
                }
                missing
            }
        };
        if missing_cids.is_empty() {
            return true;
        }
        let t = Instant::now();
        info!(
            peptidoforms = missing_cids.len(),
            "search-seed: predicting the seed rows' retention times with DeepLC for the \
             retention-time prior (the library's iRT is the native model's or a placeholder)"
        );
        let pep_at = |i: usize| lib.peptidoform(missing_cids[i]);
        match self.predict.predict(missing_cids.len(), &pep_at) {
            Ok(v) if v.len() == missing_cids.len() => {
                let mut cache = self.cache.borrow_mut();
                if cache.rep_cids.is_empty() {
                    cache.rep_cids = missing_cids;
                    cache.vals = v;
                } else {
                    let total = cache.rep_cids.len() + missing_cids.len();
                    let mut merged_cids = Vec::with_capacity(total);
                    let mut merged_vals = Vec::with_capacity(total);
                    let (mut i, mut j) = (0usize, 0usize);
                    while i < cache.rep_cids.len() && j < missing_cids.len() {
                        let hp = lib.peptidoform(cache.rep_cids[i]);
                        let mp = lib.peptidoform(missing_cids[j]);
                        match hp.cmp(mp) {
                            CmpOrdering::Less => {
                                merged_cids.push(cache.rep_cids[i]);
                                merged_vals.push(cache.vals[i]);
                                i += 1;
                            }
                            CmpOrdering::Greater => {
                                merged_cids.push(missing_cids[j]);
                                merged_vals.push(v[j]);
                                j += 1;
                            }
                            CmpOrdering::Equal => {
                                merged_cids.push(cache.rep_cids[i]);
                                merged_vals.push(cache.vals[i]);
                                i += 1;
                                j += 1;
                            }
                        }
                    }
                    merged_cids.extend_from_slice(&cache.rep_cids[i..]);
                    merged_vals.extend_from_slice(&cache.vals[i..]);
                    merged_cids.extend_from_slice(&missing_cids[j..]);
                    merged_vals.extend_from_slice(&v[j..]);
                    cache.rep_cids = merged_cids;
                    cache.vals = merged_vals;
                }
                self.secs.set(self.secs.get() + t.elapsed().as_secs_f64());
                true
            }
            Ok(v) => {
                *self.failed.borrow_mut() = Some(format!(
                    "{} predictions for {} peptidoforms",
                    v.len(),
                    missing_cids.len()
                ));
                false
            }
            Err(e) => {
                *self.failed.borrow_mut() = Some(format!("{e:#}"));
                false
            }
        }
    }

    fn fill_rows(&self, rows: &[(u32, Best)], lib: &Library) -> bool {
        self.fill_cids(rows.iter().map(|&(c, _)| c), lib)
    }

    fn lookup_rows(&self, rows: &[(u32, Best)], lib: &Library) -> Vec<f64> {
        let cache = self.cache.borrow();
        let rep_cids: &[u32] = &cache.rep_cids;
        let vals: &[f32] = &cache.vals;
        rows.par_iter()
            .map(|&(c, _)| {
                let pep = lib.peptidoform(c);
                rep_cids
                    .binary_search_by(|&rc| lib.peptidoform(rc).cmp(pep))
                    .map_or(f64::NAN, |pos| vals[pos] as f64)
            })
            .collect()
    }

    fn len(&self) -> usize {
        self.cache.borrow().rep_cids.len()
    }

    /// Predict the peptidoforms of `best`'s rows not predicted yet. False once a call failed.
    #[cfg(test)]
    fn fill(&self, best: &BestMap, lib: &Library) -> bool {
        self.fill_cids(best.keys().copied(), lib)
    }

    /// The predicted iRT of `peptidoform`; NaN, which the prior leaves alone, without one.
    #[cfg(test)]
    fn of_in(&self, peptidoform: &str, lib: &Library) -> f64 {
        let cache = self.cache.borrow();
        cache
            .rep_cids
            .binary_search_by(|&rc| lib.peptidoform(rc).cmp(peptidoform))
            .map_or(f64::NAN, |pos| cache.vals[pos] as f64)
    }

    fn failure(&self) -> Option<String> {
        self.failed.borrow().clone()
    }
}

/// The library's `<precursors>.report.json` names the native retention-time model, which is
/// also the placeholder a FASTA build writes when the multi-head calibration will re-predict
/// every row (`predict_frag.defer_deeplc_to_multihead`). A library without a readable report
/// (an imported one) is taken as usable.
fn library_irt_is_native(precursors: &str) -> bool {
    mumdia_io::json::read_json::<serde_json::Value>(&format!("{precursors}.report.json"))
        .ok()
        .and_then(|r| r["model_identity"].as_str().map(str::to_string))
        .is_some_and(|m| m.starts_with(crate::predict::NATIVE_RT))
}

/// Span of the prior's LOESS: the retention-time calibration's default.
const RT_PRIOR_SPAN: f64 = 0.3;
/// Bisquare robustness passes of the prior's LOESS: its first fit set is label-blind and
/// holds random matches.
const RT_PRIOR_ROBUST_ITERS: usize = 2;
/// Fit rows above this are subsampled by a fixed stride: the robust LOESS is quadratic in
/// its rows, and a refit on a bulk run's confident targets would otherwise dominate the seed.
const RT_PRIOR_MAX_FIT_ROWS: usize = 3000;

/// One fit of the retention-time prior and the ranking it leads to.
struct PriorFit {
    fit_rows: usize,
    /// Median absolute residual of the fit rows, seconds.
    s: f64,
    /// `filter`: the window half-width; `soft`: where the penalty starts. Seconds.
    w: f64,
    q: Vec<f64>,
    /// `soft`: the penalised score.
    score: Option<Vec<f64>>,
    /// Targets at q 1, 2 and 5% ([`RT_PRIOR_CUTS`]).
    t: [usize; 3],
    /// Rows beyond `w` (`filter`: out of the pool; `soft`: penalised).
    off_targets: usize,
    off_decoys: usize,
}

impl PriorFit {
    fn to_json(&self) -> serde_json::Value {
        json!({
            "fit_rows": self.fit_rows,
            "s_s": self.s,
            "w_s": self.w,
            "t1": self.t[0],
            "t2": self.t[1],
            "t5": self.t[2],
            "off_curve_targets": self.off_targets,
            "off_curve_decoys": self.off_decoys,
        })
    }
}

/// The seed's columns the prior reads: score, decoy flag, observed RT, predicted iRT.
type PriorCols<'a> = (&'a [f64], &'a [bool], &'a [f64], &'a [f64]);

/// Chunk size for parallel `curve.predict` evaluation inside `prior_fit`.
const PREDICT_CHUNK: usize = 16_384;

/// O(N) in-place median via `select_nth_unstable_by`, bit-identical to `stats::median`.
fn median_select(v: &mut [f64]) -> f64 {
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    let (left, &mut hi, _) = v.select_nth_unstable_by(mid, f64::total_cmp);
    if n % 2 == 1 {
        hi
    } else {
        let lo = left
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .expect("non-empty left partition for even length");
        (lo + hi) / 2.0
    }
}

#[derive(Clone, Copy)]
struct TopScoreRow {
    score: f64,
    idx: usize,
}

impl PartialEq for TopScoreRow {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == CmpOrdering::Equal
    }
}

impl Eq for TopScoreRow {}

impl Ord for TopScoreRow {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        crate::stats::cmp_desc_nan_last_f64(self.score, other.score).then(self.idx.cmp(&other.idx))
    }
}

impl PartialOrd for TopScoreRow {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

fn skip_rt_prior(
    q0: Vec<f64>,
    mut report: serde_json::Value,
    why: &str,
) -> (Vec<f64>, Option<Vec<f64>>, serde_json::Value) {
    report["skipped"] = json!(why);
    (q0, None, report)
}

/// Fit observed RT on predicted iRT over the rows `fit` and re-rank every row by its
/// residual: `soft` subtracts `lambda * decoy_sd * max(0, |res| / s - c)` from its score,
/// `filter` takes it out of the q pool (q 1) when `|res| > k * s`; q is then recomputed with
/// the seed's own kernel. A row without a finite residual (no predicted iRT) is left alone.
/// `Err` names why the fit is degenerate.
fn prior_fit(
    fit: &[usize],
    cols: PriorCols,
    decoy_sd: f64,
    cfg: &SearchSeedConfig,
) -> Result<PriorFit, &'static str> {
    let (score, is_dec, rt, irt) = cols;
    let stride = fit.len().div_ceil(RT_PRIOR_MAX_FIT_ROWS).max(1);
    let xs: Vec<f64> = fit.iter().step_by(stride).map(|&i| irt[i]).collect();
    let ys: Vec<f64> = fit.iter().step_by(stride).map(|&i| rt[i]).collect();
    let spread = |v: &[f64]| {
        v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - v.iter().copied().fold(f64::INFINITY, f64::min)
    };
    if !(spread(&xs) > 0.0 && spread(&ys) > 0.0) {
        return Err("the fit rows have no spread in predicted iRT or observed RT");
    }
    let curve = Loess::fit_robust(&xs, &ys, RT_PRIOR_SPAN, 200, RT_PRIOR_ROBUST_ITERS);
    let mut abs: Vec<f64> = xs
        .iter()
        .zip(&ys)
        .map(|(x, y)| (y - curve.predict(*x)).abs())
        .collect();
    let s = median_select(&mut abs);
    if !(s.is_finite() && s > 0.0) {
        return Err("the median absolute residual of the fit is zero");
    }
    let n = score.len();
    let soft = cfg.rt_prior == SeedRtPrior::Soft;
    let edge = if soft { cfg.rt_prior_c } else { cfg.rt_prior_k };
    // `r > edge` is false for a NaN residual, which is left alone.
    let (q, new_score, off_all, off_decoys) = if soft {
        let mut pen = vec![0.0f64; n];
        let scale = cfg.rt_prior_lambda * decoy_sd;
        let (off_all, off_decoys) = pen
            .par_chunks_mut(PREDICT_CHUNK)
            .enumerate()
            .map(|(ci, chunk)| {
                let start = ci * PREDICT_CHUNK;
                let mut oa = 0usize;
                let mut od = 0usize;
                for (off, slot) in chunk.iter_mut().enumerate() {
                    let i = start + off;
                    let r = (rt[i] - curve.predict(irt[i])).abs() / s;
                    if r > edge {
                        *slot = score[i] - scale * (r - edge);
                        oa += 1;
                        if is_dec[i] {
                            od += 1;
                        }
                    } else {
                        *slot = score[i];
                    }
                }
                (oa, od)
            })
            .reduce(|| (0, 0), |(a1, d1), (a2, d2)| (a1 + a2, d1 + d2));
        (
            target_decoy_q_split(&pen, is_dec),
            Some(pen),
            off_all,
            off_decoys,
        )
    } else {
        assert!(
            n <= u32::MAX as usize,
            "rt_prior: {n} rows exceeds the u32 kept-index buffer"
        );
        let n_chunks = n.div_ceil(PREDICT_CHUNK);
        let chunks: Vec<(Vec<u32>, usize, usize)> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let start = ci * PREDICT_CHUNK;
                let end = (start + PREDICT_CHUNK).min(n);
                let mut local_kept: Vec<u32> = Vec::new();
                let mut oa = 0usize;
                let mut od = 0usize;
                for i in start..end {
                    let r = (rt[i] - curve.predict(irt[i])).abs() / s;
                    if r > edge {
                        oa += 1;
                        if is_dec[i] {
                            od += 1;
                        }
                    } else {
                        local_kept.push(i as u32);
                    }
                }
                (local_kept, oa, od)
            })
            .collect();
        let total_kept: usize = chunks.iter().map(|(c, _, _)| c.len()).sum();
        let mut kept: Vec<u32> = Vec::with_capacity(total_kept);
        let mut off_all = 0usize;
        let mut off_decoys = 0usize;
        for (local_kept, oa, od) in chunks {
            kept.extend_from_slice(&local_kept);
            off_all += oa;
            off_decoys += od;
        }
        let qk = target_decoy_q_by(kept.len(), |j| {
            let idx = kept[j] as usize;
            (score[idx], is_dec[idx])
        });
        let mut q = vec![1.0; n];
        for (j, &i) in kept.iter().enumerate() {
            q[i as usize] = qk[j];
        }
        (q, None, off_all, off_decoys)
    };
    Ok(PriorFit {
        fit_rows: fit.len(),
        s,
        w: edge * s,
        t: cut_counts(&q, is_dec),
        off_targets: off_all - off_decoys,
        off_decoys,
        q,
        score: new_score,
    })
}

/// The q cuts the prior is judged at: targets at q 1, 2 and 5%.
const RT_PRIOR_CUTS: [f64; 3] = [0.01, 0.02, 0.05];

fn cut_counts(q: &[f64], is_dec: &[bool]) -> [usize; 3] {
    RT_PRIOR_CUTS.map(|c| count_targets_at_q(q, is_dec, c))
}

/// `search_seed.rt_prior` (docs/07_search_seed.md, "Retention-time prior"): the seed's q,
/// and under `soft` its penalised score, re-ranked by distance from a self-calibrated
/// iRT-to-RT curve, and the report block. The first fit is over the `rt_prior_n_start`
/// best-scoring rows, labels unseen (ties by row, the q kernel's order); each of up to
/// `rt_prior_max_iter` refits is over the targets at `rt_prior_q_fit` under the previous
/// fit's ranking, and the refits stop early only when that set is smaller than
/// `rt_prior_n_start` (or its fit is degenerate). The fit with the largest `T1 + T2 + T5`
/// (targets at q 1, 2 and 5%) is kept, the earliest on a tie, and written: there is no
/// fallback to the plain ranking. Fewer usable rows than `rt_prior_n_start`, no decoy spread (`soft`) or a
/// degenerate first fit return the plain ranking with a `skipped` reason.
fn rt_prior(
    score: &[f64],
    is_dec: &[bool],
    rt: &[f64],
    irt: &[f64],
    q0: Vec<f64>,
    cfg: &SearchSeedConfig,
) -> (Vec<f64>, Option<Vec<f64>>, serde_json::Value) {
    let n_start = cfg.rt_prior_n_start;
    let soft = cfg.rt_prior == SeedRtPrior::Soft;
    let plain = cut_counts(&q0, is_dec);
    let mut report = if soft {
        json!({ "mode": "soft", "lambda": cfg.rt_prior_lambda, "c": cfg.rt_prior_c })
    } else {
        json!({ "mode": "filter", "k": cfg.rt_prior_k })
    };
    report["n_start"] = json!(n_start);
    report["q_fit"] = json!(cfg.rt_prior_q_fit);
    report["max_iter"] = json!(cfg.rt_prior_max_iter);
    report["targets_before"] = json!(count_targets_at_q(&q0, is_dec, cfg.fdr_seed));
    report["plain_t1_t2_t5"] = json!(plain);
    // The penalty's unit: the robust spread of the decoys' scores, which carries across runs
    // where a fixed hyperscore unit does not.
    let decoy_sd = if soft {
        let mut decoy_scores: Vec<f64> = (0..score.len())
            .filter(|&i| is_dec[i] && score[i].is_finite())
            .map(|i| score[i])
            .collect();
        let centre = median_select(&mut decoy_scores);
        for v in &mut decoy_scores {
            *v = (*v - centre).abs();
        }
        let decoy_sd = 1.4826 * median_select(&mut decoy_scores);
        if !(decoy_sd.is_finite() && decoy_sd > 0.0) {
            return skip_rt_prior(
                q0,
                report,
                "the decoy scores have no spread to scale the penalty by",
            );
        }
        report["decoy_sd"] = json!(decoy_sd);
        decoy_sd
    } else {
        0.0
    };
    let usable = |i: usize| score[i].is_finite() && rt[i].is_finite() && irt[i].is_finite();
    let order: Vec<usize> = if n_start == 0 {
        Vec::new()
    } else {
        let mut heap: BinaryHeap<TopScoreRow> = BinaryHeap::with_capacity(n_start);
        for (i, &sc) in score.iter().enumerate() {
            if !usable(i) {
                continue;
            }
            if heap.len() < n_start {
                heap.push(TopScoreRow { score: sc, idx: i });
            } else {
                let worst = *heap.peek().expect("heap has n_start > 0 items");
                if sc < worst.score || (sc == worst.score && !worst.score.is_sign_negative()) {
                    continue;
                }
                let cand = TopScoreRow { score: sc, idx: i };
                if cand < worst {
                    *heap.peek_mut().expect("heap has n_start > 0 items") = cand;
                }
            }
        }
        if heap.len() < n_start {
            return skip_rt_prior(
                q0,
                report,
                "fewer usable seed rows than search_seed.rt_prior_n_start",
            );
        }
        let mut top = heap.into_vec();
        top.sort_unstable();
        top.into_iter().map(|r| r.idx).collect()
    };
    let fit = |rows: &[usize]| prior_fit(rows, (score, is_dec, rt, irt), decoy_sd, cfg);
    let mut best = match fit(&order) {
        Ok(f) => f,
        Err(why) => return skip_rt_prior(q0, report, why),
    };
    drop(order);
    // The largest T1 + T2 + T5, the earliest fit on a tie: one count alone sits on the cliff
    // a single decoy can move.
    let sum = |f: &PriorFit| f.t.iter().sum::<usize>();
    let mut best_sum = sum(&best);
    let mut kept = 0usize;
    let mut iterations = vec![best.to_json()];
    let mut next_rows: Vec<usize> = Vec::new();
    let collect_next_rows = |q_prev: &[f64], out: &mut Vec<usize>| {
        out.clear();
        out.extend(
            (0..score.len())
                .filter(|&i| !is_dec[i] && q_prev[i] <= cfg.rt_prior_q_fit && usable(i)),
        );
    };
    if cfg.rt_prior_max_iter > 0 {
        collect_next_rows(&best.q, &mut next_rows);
    }
    for iter in 1..=cfg.rt_prior_max_iter {
        if next_rows.len() < n_start {
            break;
        }
        let Ok(next) = fit(&next_rows) else { break };
        iterations.push(next.to_json());
        if iter < cfg.rt_prior_max_iter {
            collect_next_rows(&next.q, &mut next_rows);
        }
        let next_sum = sum(&next);
        if next_sum > best_sum {
            best = next;
            best_sum = next_sum;
            kept = iter;
        }
    }
    report["iterations"] = json!(iterations);
    report["kept_fit"] = json!(kept);
    report["targets_after"] = json!(count_targets_at_q(&best.q, is_dec, cfg.fdr_seed));
    report["w_s"] = json!(best.w);
    report["off_curve_targets"] = json!(best.off_targets);
    report["off_curve_decoys"] = json!(best.off_decoys);
    // The plain ranking's confident targets the prior demotes: where the library iRT
    // disagrees with the observed RT, which the multi-head calibration downstream corrects.
    report["demoted_baseline_targets"] = json!((0..score.len())
        .filter(|&i| !is_dec[i] && q0[i] <= cfg.fdr_seed && best.q[i] > cfg.fdr_seed)
        .count());
    // No fallback: the kept fit is written even when it has fewer targets than the plain
    // ranking, which `plain_t1_t2_t5` beside the fit's own counts makes visible.
    (best.q, best.score, report)
}

/// What the tolerance retry did (`search_seed.widen_tol_below`).
#[derive(Clone, Debug, PartialEq)]
struct Widening {
    base_tol: f64,
    base_confident: usize,
    wide_tol: f64,
    wide_confident: usize,
    adopted: bool,
}

/// Evaluate `base_best` once and, when that finds fewer than `cfg.widen_tol_below` confident
/// targets and `allow` is set, run `search_wide` once at `fragment_tol_ppm x widen_tol_factor`
/// and evaluate it once.
fn finish_with_widening(
    base_best: BestMap,
    lib: &Library,
    cfg: &SearchSeedConfig,
    allow: bool,
    prior: bool,
    seed_irt: Option<&SeedRowIrt>,
    search_wide: impl FnOnce(&SearchSeedConfig) -> Result<BestMap>,
) -> Result<(SeedEval, Option<SearchSeedConfig>, Option<Widening>)> {
    let base_eval = evaluate_seed(base_best, lib, cfg, prior, seed_irt);
    if !allow || cfg.widen_tol_below == 0 || base_eval.confident >= cfg.widen_tol_below {
        return Ok((base_eval, None, None));
    }
    let mut wide_cfg = cfg.clone();
    wide_cfg.fragment_tol_ppm = cfg.fragment_tol_ppm * cfg.widen_tol_factor;
    let wide_best = search_wide(&wide_cfg)?;
    let wide_eval = evaluate_seed(wide_best, lib, cfg, prior, seed_irt);
    let w = Widening {
        base_tol: cfg.fragment_tol_ppm,
        base_confident: base_eval.confident,
        wide_tol: wide_cfg.fragment_tol_ppm,
        wide_confident: wide_eval.confident,
        adopted: wide_eval.confident > base_eval.confident,
    };
    if w.adopted {
        warn!(
            base_fragment_tol_ppm = w.base_tol,
            base_confident = w.base_confident,
            wide_fragment_tol_ppm = w.wide_tol,
            wide_confident = w.wide_confident,
            widen_tol_below = cfg.widen_tol_below,
            "search-seed: too few confident targets at the configured fragment tolerance; \
             the search at the wider tolerance found more and is used. The fragment m/z of \
             this run are probably off by about the configured tolerance; the mass \
             calibration below measures the offset"
        );
        Ok((wide_eval, Some(wide_cfg), Some(w)))
    } else {
        info!(
            base_fragment_tol_ppm = w.base_tol,
            base_confident = w.base_confident,
            wide_fragment_tol_ppm = w.wide_tol,
            wide_confident = w.wide_confident,
            "search-seed: too few confident targets at the configured fragment tolerance, \
             and no more at the wider one; the configured search is kept"
        );
        Ok((base_eval, None, Some(w)))
    }
}

/// [`search_best`] at the configured tolerance and, when that finds fewer than
/// `cfg.widen_tol_below` confident targets and `allow` is set, once more at
/// `fragment_tol_ppm x widen_tol_factor` on the same library (the fragindex path runs
/// `EI-10` dispatch at the wider tolerance and drops any temporary index afterwards).
#[cfg(test)]
fn search_with_widening(
    lib: &Library,
    idx: Option<&FragIndex>,
    scans: &[Ms2Scan],
    cfg: &SearchSeedConfig,
    allow: bool,
    prior: bool,
    seed_irt: Option<&SeedRowIrt>,
) -> (BestMap, Option<SearchSeedConfig>, Option<Widening>) {
    let (eval, wide_cfg, w) = search_in_memory_with_widening(
        lib,
        idx,
        idx.is_some(),
        Ms2Source::Scans(scans),
        cfg,
        allow,
        prior,
        seed_irt,
        StreamTuning::DEFAULT,
    );
    (eval.rows.into_iter().collect(), wide_cfg, w)
}

#[allow(clippy::too_many_arguments)]
fn search_in_memory_with_widening(
    lib: &Library,
    shared_fidx: Option<&FragIndex>,
    fragindex: bool,
    source: Ms2Source<'_>,
    cfg: &SearchSeedConfig,
    allow: bool,
    prior: bool,
    seed_irt: Option<&SeedRowIrt>,
    tuning: StreamTuning,
) -> (SeedEval, Option<SearchSeedConfig>, Option<Widening>) {
    let keep_owned = shared_fidx.is_none() && allow && cfg.widen_tol_below > 0 && fragindex;
    let (base_best, kept_owned) = search_best_in_memory_keep_fidx(
        lib,
        shared_fidx,
        fragindex,
        source,
        cfg,
        tuning,
        keep_owned,
    );
    let res = finish_with_widening(base_best, lib, cfg, allow, prior, seed_irt, |wide_cfg| {
        Ok(search_best_in_memory(
            lib,
            shared_fidx.or(kept_owned.as_ref()),
            fragindex,
            source,
            wide_cfg,
            tuning,
        ))
    })
    .expect("in-memory seed search is infallible");
    drop(kept_owned);
    res
}

/// A seed PSM's observed 1/K0: the intensity-weighted median 1/K0 of the nearest peak to
/// each library fragment within `max(50, tol)` ppm (ties to the lower m/z,
/// `spectra::nearest_peak` / `spectra::nearest_mz`, as the mass calibration collects them),
/// kept when within the search tolerance `tol`. `None` for a scan without 1/K0 or without
/// such a peak. `pts` is scratch space.
fn observed_im_cal(
    scan: CalScan<'_>,
    frag_mz: &[f32],
    tol: f64,
    pts: &mut Vec<(f64, f64)>,
) -> Option<f64> {
    let im = scan.im()?;
    pts.clear();
    let collect_ppm = 50.0_f64.max(tol);
    for &fmz in frag_mz {
        let fmz = fmz as f64;
        if let Some(j) = scan.nearest(fmz, collect_ppm) {
            let pp = mumdia_core::constants::ppm_diff(scan.mz_at(j) as f64, fmz);
            if pp.abs() <= tol {
                pts.push((im.get(j) as f64, scan.intensity_at(j) as f64));
            }
        }
    }
    crate::stats::weighted_median(pts)
}

/// [`observed_im_cal`] over raw SoA peak slices (exact bit-identity with `observed_im`).
fn observed_im_slices(
    mz: &[f32],
    intensity: &[f32],
    im: Option<ScanIm<'_>>,
    frag_mz: &[f32],
    tol: f64,
    pts: &mut Vec<(f64, f64)>,
) -> Option<f64> {
    observed_im_cal(CalScan::SoA { mz, intensity, im }, frag_mz, tol, pts)
}

const SELECT_PEAKS_HEAP_MAX: usize = 512;

#[derive(Clone, Copy)]
struct TopPeak {
    intensity: f32,
    idx: u32,
}

#[inline]
fn peak_is_worse(a: TopPeak, b: TopPeak) -> bool {
    crate::stats::cmp_desc_nan_last_f32(a.intensity, b.intensity)
        .then(a.idx.cmp(&b.idx))
        .is_gt()
}

#[inline]
fn sift_down_worst_peak(heap: &mut [TopPeak], mut i: usize) {
    let len = heap.len();
    let item = heap[i];
    loop {
        let left = 2 * i + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let mut worst = left;
        if right < len && peak_is_worse(heap[right], heap[left]) {
            worst = right;
        }
        if !peak_is_worse(heap[worst], item) {
            break;
        }
        heap[i] = heap[worst];
        i = worst;
    }
    heap[i] = item;
}

#[inline]
fn select_peaks_by_into(
    n: usize,
    intensity_at: impl Fn(usize) -> f32,
    top_n: usize,
    out: &mut Vec<usize>,
) {
    out.clear();
    if top_n == 0 || n <= top_n {
        out.extend(0..n);
        return;
    }
    if top_n <= SELECT_PEAKS_HEAP_MAX && n <= u32::MAX as usize {
        let mut buf = [TopPeak {
            intensity: 0.0,
            idx: 0,
        }; SELECT_PEAKS_HEAP_MAX];
        let heap = &mut buf[..top_n];
        for (i, slot) in heap.iter_mut().enumerate() {
            *slot = TopPeak {
                intensity: intensity_at(i),
                idx: i as u32,
            };
        }
        for i in (0..top_n / 2).rev() {
            sift_down_worst_peak(heap, i);
        }
        for i in top_n..n {
            let inten = intensity_at(i);
            let root = heap[0];
            if inten <= root.intensity
                && (inten < root.intensity || !root.intensity.is_sign_negative())
            {
                continue;
            }
            let cand = TopPeak {
                intensity: inten,
                idx: i as u32,
            };
            if peak_is_worse(root, cand) {
                heap[0] = cand;
                sift_down_worst_peak(heap, 0);
            }
        }
        out.extend(heap.iter().map(|p| p.idx as usize));
        out.sort_unstable();
        return;
    }
    out.extend(0..n);
    // A total order over distinct indices (NaN last), so the `top_n` first of a
    // selection are the `top_n` first of the full sort this replaced.
    out.select_nth_unstable_by(top_n, |&a, &b| {
        crate::stats::cmp_desc_nan_last_f32(intensity_at(a), intensity_at(b)).then(a.cmp(&b))
    });
    out.truncate(top_n);
    out.sort_unstable();
}

#[inline]
fn select_peaks_slices_into(mz: &[f32], intensity: &[f32], top_n: usize, out: &mut Vec<usize>) {
    let n = mz.len().min(intensity.len());
    select_peaks_by_into(n, |i| intensity[i], top_n, out);
}

#[inline]
fn select_peaks_aos_into(peaks: &[Peak], top_n: usize, out: &mut Vec<usize>) {
    select_peaks_by_into(peaks.len(), |i| peaks[i].intensity, top_n, out);
}

/// Peak indices to probe for a scan: the `top_n` most intense (index-ascending
/// re-sort keeps the obs_sum accumulation order deterministic), or all peaks when
/// `top_n == 0` or the scan is small.
#[cfg(test)]
fn select_peaks(scan: &Ms2Scan, top_n: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(scan.peaks.len());
    select_peaks_aos_into(&scan.peaks, top_n, &mut out);
    out
}

/// The seed artifact's `label` column, built from the boolean the library already carries.
///
/// It used to be the other way round: the column was assembled as `Vec<String>` while the
/// rows were walked and the `is_decoy` vector was then rebuilt by comparing each of those
/// strings to `"decoy"`, which is a full extra pass over the rows to recover a bit that
/// `Candidate::is_decoy` had all along.
fn label_column(is_decoy: &[bool]) -> Vec<String> {
    is_decoy
        .iter()
        .map(|&d| if d { "decoy" } else { "target" }.to_string())
        .collect()
}

/// The schema a seed table on disk records: version 2 when it carries `observed_im`, else
/// version 1 (`artifact::seed_psms`). Read from the parquet footer, so an orchestrator
/// records the version the stage actually wrote, not a constant.
pub fn seed_schema(path: &str) -> Result<(&'static str, u32)> {
    let has_im = mumdia_io::table::column_names(path)?
        .iter()
        .any(|c| c == "observed_im");
    Ok(artifact::seed_psms(has_im))
}

/// The `(lower_mz, upper_mz)` `convert` writes for an MS2 scan whose reported isolation
/// window is zero-width or whose precursor is missing (`convert.rs`, "AIF / all-ion"). It is
/// a property of the SCAN, so it reads the same on every band of a grouped search.
const FULL_RANGE_WINDOW: (f64, f64) = (0.0, 1.0e6);

/// True when the run mixes the full-range isolation window with narrow ones, which is the
/// signature of a scan that lost its isolation window: [`FULL_RANGE_WINDOW`] is what
/// `convert` substitutes. Every window full-range is a legitimate all-ion acquisition and
/// none is an ordinary run, so only the mixture is worth a warning.
///
/// This test, unlike the candidate-width ratio below, reads the same under a grouped search.
/// A full-range window resolves to the WHOLE loaded band, and so does the band's own
/// isolation window, so on a band the two widths are equal and no ratio can separate them.
fn has_stray_full_range_window(windows: &[(f64, f64)]) -> bool {
    let n = windows.iter().filter(|&&w| w == FULL_RANGE_WINDOW).count();
    n > 0 && n < windows.len()
}

/// What the per-worker scratch sizing and the width warning read off the window groups.
struct WindowSurvey {
    /// Median candidate-window width over the SERVED groups; 1 when none is served.
    median: usize,
    /// Widest served candidate window, or `None` when no group is served.
    widest: Option<usize>,
    /// Groups this search serves, of `total`.
    served: usize,
    total: usize,
}

/// Candidate-window widths over the window groups THIS search actually serves, from each
/// group's `(lo, hi)` candidate range.
///
/// The MEDIAN is the sizing statistic, not the widest and certainly not the library. The
/// scratch is indexed window-relative and grows on demand, so an underestimate costs a
/// reallocation while an overestimate costs 16 B x width per rayon worker up front.
///
/// The max is the wrong statistic because one window can be the whole library:
/// [`FULL_RANGE_WINDOW`] resolves to every candidate. So a single malformed or all-ion scan
/// in an otherwise 50-window run sized every worker's scratch to the library -- 877 MB per
/// worker on the profiled 54.8M-candidate library, about 28 GB of commit charge on 32 cores,
/// for arrays a worker inside one narrow window never touches.
///
/// Groups that select nothing (`hi <= lo`) are EXCLUDED from the widths, which is the same
/// test the worker uses to skip a group, and counted instead: `served` against `total`.
/// Under an isolation-window-group search the library is one m/z band while the run's
/// windows are all of them, so with 63 bands 62 of every 63 groups select nothing and
/// contributed a width of 1. The median was then 1 on every band and `widest > 8 * median`
/// fired on every band, printing a warning about a zero-width or missing isolation window
/// once per band for a run that has no such scan.
///
/// `served`/`total` is what keeps the correction from becoming a memory regression: see
/// [`initial_scratch_width`].
///
/// Widths are collected in group order and then sorted, so the value is deterministic.
fn window_survey(ranges: &[(u32, u32)]) -> WindowSurvey {
    let mut widths: Vec<usize> = ranges
        .iter()
        .filter(|(lo, hi)| hi > lo)
        .map(|(lo, hi)| hi.saturating_sub(*lo) as usize + 1)
        .collect();
    widths.sort_unstable();
    let median = widths.get(widths.len() / 2).copied().unwrap_or(1).max(1);
    WindowSurvey {
        median,
        widest: widths.last().copied(),
        served: widths.len(),
        total: ranges.len(),
    }
}

/// Width each rayon leaf's [`SeedScratch`] is allocated with before it knows which groups it
/// drew.
///
/// `map_init` runs its initialiser once per LEAF, not once per thread, and it runs before
/// the leaf sees a group, so a leaf that draws only unserved groups pays the allocation and
/// then returns empty. Where every group is served -- an ungrouped search -- the eager size
/// is what the leaf's first `accumulate` would have grown it to anyway, so sizing it up
/// front costs nothing and saves the reallocation. Where most groups are NOT served it is
/// pure waste, and that is exactly the banded search this survey was corrected for: the
/// library is one m/z band while the scans are all of them, so 62 of 63 groups are unserved
/// and eager sizing would commit 16 B x band width on every leaf (about 14 MB per worker on
/// the profiled 54.8M-candidate library over 63 bands, roughly 445 MB across 32 workers)
/// for arrays nearly all of them never touch.
///
/// So: the served median when a majority of groups is served, one slot otherwise. The leaf
/// that does draw work still reaches the same size through `SeedScratch::ensure`, in one
/// amortised reallocation.
fn initial_scratch_width(survey: &WindowSurvey) -> usize {
    if survey.served * 2 > survey.total {
        survey.median
    } else {
        1
    }
}

fn emit_window_warnings(group_windows: &[(f64, f64)], lib: &Library) {
    let ranges: Vec<(u32, u32)> = group_windows
        .iter()
        .map(|&(lo, hi)| lib.candidate_range(lo, hi))
        .collect();
    let survey = window_survey(&ranges);
    if has_stray_full_range_window(group_windows) {
        warn!(
            full_range_windows = group_windows
                .iter()
                .filter(|&&w| w == FULL_RANGE_WINDOW)
                .count(),
            window_groups = group_windows.len(),
            "search-seed: some isolation windows are the full m/z range that convert \
             writes for a scan with a zero-width or missing isolation window, while others \
             are narrow. An all-ion acquisition makes EVERY window full-range; a mixture \
             means those scans lost their isolation window"
        );
    } else if let Some(widest) = survey.widest {
        if widest > 8 * survey.median {
            warn!(
                median_window_candidates = survey.median,
                widest_window_candidates = widest,
                library_candidates = lib.n_candidates(),
                "search-seed: one isolation window covers far more candidates than the \
                 median of the window groups this search serves. An all-ion acquisition \
                 does this legitimately"
            );
        }
    }
}

#[inline]
fn is_better_best(b: &Best, e: &Best) -> bool {
    b.score > e.score
        || (b.score == e.score
            && match b.rt.total_cmp(&e.rt) {
                std::cmp::Ordering::Less => true,
                std::cmp::Ordering::Equal => b.scan_index < e.scan_index,
                std::cmp::Ordering::Greater => false,
            })
}

fn merge_best(dst: &mut BestMap, src: impl IntoIterator<Item = (u32, Best)>) {
    for (cid, b) in src {
        match dst.entry(cid) {
            Entry::Vacant(v) => {
                v.insert(b);
            }
            Entry::Occupied(mut o) => {
                if is_better_best(&b, o.get()) {
                    o.insert(b);
                }
            }
        }
    }
}

fn merge_best_pair(mut left: BestMap, mut right: BestMap) -> BestMap {
    if left.is_empty() {
        return right;
    }
    if right.is_empty() {
        return left;
    }
    if left.len() >= right.len() {
        merge_best(&mut left, right);
        left
    } else {
        for (cid, lb) in left {
            match right.entry(cid) {
                Entry::Vacant(v) => {
                    v.insert(lb);
                }
                Entry::Occupied(mut o) => {
                    if !is_better_best(o.get(), &lb) {
                        o.insert(lb);
                    }
                }
            }
        }
        right
    }
}

fn merge_ordered_group_pair(mut left: BestMap, mut right: BestMap) -> BestMap {
    if left.is_empty() {
        return right;
    }
    if right.is_empty() {
        return left;
    }
    if left.len() >= right.len() {
        for (cid, rb) in right {
            match left.entry(cid) {
                Entry::Vacant(v) => {
                    v.insert(rb);
                }
                Entry::Occupied(mut o) => {
                    if rb.score > o.get().score {
                        o.insert(rb);
                    }
                }
            }
        }
        left
    } else {
        for (cid, lb) in left {
            match right.entry(cid) {
                Entry::Vacant(v) => {
                    v.insert(lb);
                }
                Entry::Occupied(mut o) => {
                    if o.get().score.partial_cmp(&lb.score) != Some(std::cmp::Ordering::Greater) {
                        o.insert(lb);
                    }
                }
            }
        }
        right
    }
}

#[inline]
fn scored_is_better(a: ScoredCand, b: ScoredCand) -> bool {
    crate::stats::cmp_desc_nan_last_f64(a.1, b.1)
        .then(a.0.cmp(&b.0))
        .is_lt()
}

#[inline]
fn truncate_top_scored(out: &mut Vec<ScoredCand>, report_psms: usize) {
    if report_psms == 0 {
        out.clear();
        return;
    }
    if out.len() > report_psms {
        out.select_nth_unstable_by(report_psms, |a, b| {
            crate::stats::cmp_desc_nan_last_f64(a.1, b.1).then(a.0.cmp(&b.0))
        });
        out.truncate(report_psms);
    }
}

#[inline]
fn score_qualified_into(
    scratch: &SeedScratch,
    lut: &[f64; LN_FACTORIAL_LUT_LEN],
    out: &mut Vec<ScoredCand>,
    report_psms: usize,
) {
    out.clear();
    if report_psms == 0 {
        return;
    }
    let qual = scratch.qualified();
    if report_psms <= 16 && qual.len() > report_psms {
        let mut worst_pos = 0usize;
        for &cid in &qual[..report_psms] {
            let cnt = scratch.count(cid);
            out.push((cid, hyperscore_with(lut, cnt, scratch.obs_sum(cid)), cnt));
        }
        for i in 1..report_psms {
            if scored_is_better(out[worst_pos], out[i]) {
                worst_pos = i;
            }
        }
        let mut worst = out[worst_pos];
        for &cid in &qual[report_psms..] {
            let cnt = scratch.count(cid);
            let sc = hyperscore_with(lut, cnt, scratch.obs_sum(cid));
            if sc < worst.1 {
                continue;
            }
            let cand = (cid, sc, cnt);
            if scored_is_better(cand, worst) {
                out[worst_pos] = cand;
                worst_pos = 0;
                for i in 1..report_psms {
                    if scored_is_better(out[worst_pos], out[i]) {
                        worst_pos = i;
                    }
                }
                worst = out[worst_pos];
            }
        }
        return;
    }
    out.extend(qual.iter().map(|&cid| {
        let cnt = scratch.count(cid);
        (cid, hyperscore_with(lut, cnt, scratch.obs_sum(cid)), cnt)
    }));
    truncate_top_scored(out, report_psms);
}

#[inline]
fn update_local_best(local: &mut BestMap, scored: &[ScoredCand], rt: f64, scan_index: u32) {
    for &(cid, score, matched) in scored {
        let e = local.entry(cid).or_insert(Best {
            score: f64::NEG_INFINITY,
            rt: 0.0,
            matched: 0,
            scan_index: 0,
        });
        if score > e.score {
            *e = Best {
                score,
                rt,
                matched,
                scan_index,
            };
        }
    }
}

fn reduce_maps_tree(
    maps: &mut [Option<BestMap>],
    combine: fn(BestMap, BestMap) -> BestMap,
) -> BestMap {
    match maps.len() {
        0 => BestMap::default(),
        1 => maps[0].take().unwrap_or_default(),
        2 => {
            let left = maps[0].take().unwrap_or_default();
            let right = maps[1].take().unwrap_or_default();
            combine(left, right)
        }
        n => {
            let (l, r) = maps.split_at_mut(n / 2);
            let (left, right) = rayon::join(
                || reduce_maps_tree(l, combine),
                || reduce_maps_tree(r, combine),
            );
            combine(left, right)
        }
    }
}

fn merge_group_partials(chunk_partials: Vec<ChunkPartial>) -> BestMap {
    if chunk_partials.is_empty() {
        return BestMap::default();
    }
    // Split sorted `chunk_partials` into contiguous same-group runs so each group's
    // chunks merge in ascending chunk order with the strictly-greater tie-break.
    let mut runs: Vec<Vec<Option<BestMap>>> = Vec::new();
    let mut cur_group: Option<usize> = None;
    for (g, part) in chunk_partials {
        if cur_group == Some(g) {
            runs.last_mut().expect("active group run").push(Some(part));
        } else {
            cur_group = Some(g);
            runs.push(vec![Some(part)]);
        }
    }
    let mut group_maps: Vec<Option<BestMap>> = runs
        .into_par_iter()
        .map(|mut run| Some(reduce_maps_tree(&mut run, merge_ordered_group_pair)))
        .collect();
    reduce_maps_tree(&mut group_maps, merge_best_pair)
}

struct BatchPlan {
    group_vec: Vec<Vec<usize>>,
    group_windows: Vec<(f64, f64)>,
    ranges: Vec<(u32, u32)>,
    survey: WindowSurvey,
    tasks: Vec<SeedTask>,
}

fn build_batch_plan_from_groups(
    group_vec: Vec<Vec<usize>>,
    group_windows: Vec<(f64, f64)>,
    ranges: Vec<(u32, u32)>,
    threads: usize,
    min_chunk: usize,
) -> BatchPlan {
    let survey = window_survey(&ranges);
    let sizes: Vec<usize> = group_vec.iter().map(|ids| ids.len()).collect();
    let served: Vec<bool> = ranges.iter().map(|(lo, hi)| hi > lo).collect();
    let tasks = seed_chunk_plan(&sizes, &served, threads, min_chunk);
    BatchPlan {
        group_vec,
        group_windows,
        ranges,
        survey,
        tasks,
    }
}

fn build_batch_plan_source(
    source: Ms2Source<'_>,
    lib: &Library,
    threads: usize,
    min_chunk: usize,
) -> BatchPlan {
    let mut groups: BTreeMap<WindowKey, Vec<usize>> = BTreeMap::new();
    for si in 0..source.len() {
        groups.entry(source.window_key(si)).or_default().push(si);
    }
    let group_vec: Vec<Vec<usize>> = groups.into_values().collect();
    let group_windows: Vec<(f64, f64)> = group_vec
        .iter()
        .filter_map(|ids| ids.first())
        .map(|&si| source.window_bounds(si))
        .collect();
    let ranges: Vec<(u32, u32)> = group_windows
        .iter()
        .map(|&(lo, hi)| lib.candidate_range(lo, hi))
        .collect();
    build_batch_plan_from_groups(group_vec, group_windows, ranges, threads, min_chunk)
}

fn build_batch_plan_top_n(
    batch: &TopNBatch,
    lib: &Library,
    threads: usize,
    min_chunk: usize,
) -> BatchPlan {
    let mut groups: BTreeMap<WindowKey, Vec<usize>> = BTreeMap::new();
    for (si, &wid) in batch.window_id.iter().enumerate() {
        groups
            .entry(batch.windows[wid as usize].key())
            .or_default()
            .push(si);
    }
    let mut group_vec: Vec<Vec<usize>> = groups.into_values().collect();
    let cmp = |a: usize, b: usize| {
        batch.rt_seconds[a]
            .total_cmp(&batch.rt_seconds[b])
            .then(batch.file_row[a].cmp(&batch.file_row[b]))
    };
    for ids in &mut group_vec {
        if !ids.windows(2).all(|w| !cmp(w[0], w[1]).is_gt()) {
            ids.sort_unstable_by(|&a, &b| cmp(a, b));
        }
    }
    let group_windows: Vec<(f64, f64)> = group_vec
        .iter()
        .filter_map(|ids| ids.first())
        .map(|&si| {
            let w = &batch.windows[batch.window_id[si] as usize];
            (w.lower_mz, w.upper_mz)
        })
        .collect();
    let ranges: Vec<(u32, u32)> = group_windows
        .iter()
        .map(|&(lo, hi)| lib.candidate_range(lo, hi))
        .collect();
    build_batch_plan_from_groups(group_vec, group_windows, ranges, threads, min_chunk)
}

struct LocalPlan {
    slot_of_group: Vec<usize>,
    unique_slots: Vec<(u32, u32)>,
    slot_postings: Vec<usize>,
    total_local_postings: u128,
    max_range_postings: usize,
}

impl LocalPlan {
    fn build(lib: &Library, ranges: &[(u32, u32)]) -> Self {
        let mut slot_map: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        let mut unique_slots: Vec<(u32, u32)> = Vec::new();
        let mut slot_postings: Vec<usize> = Vec::new();
        let mut slot_of_group: Vec<usize> = vec![usize::MAX; ranges.len()];
        let mut total_local_postings = 0u128;
        let mut max_range_postings = 0usize;
        for (g, &(lo, hi)) in ranges.iter().enumerate() {
            if hi <= lo {
                continue;
            }
            let slot = match slot_map.get(&(lo, hi)) {
                Some(&s) => s,
                None => {
                    let s = unique_slots.len();
                    slot_map.insert((lo, hi), s);
                    unique_slots.push((lo, hi));
                    let postings = lib
                        .frag_offsets
                        .get(hi as usize)
                        .saturating_sub(lib.frag_offsets.get(lo as usize));
                    slot_postings.push(postings);
                    total_local_postings += postings as u128;
                    max_range_postings = max_range_postings.max(postings);
                    s
                }
            };
            slot_of_group[g] = slot;
        }
        Self {
            slot_of_group,
            unique_slots,
            slot_postings,
            total_local_postings,
            max_range_postings,
        }
    }

    fn eligible(&self, lib: &Library) -> bool {
        self.max_range_postings <= LocalIndex::MAX_POSTINGS
            && self.total_local_postings <= 2u128 * (lib.frag_mz.len() as u128)
    }
}

struct WorkerGlobalScratch {
    scratch: SeedScratch,
    narrow: WindowNarrow,
    idx_buf: Vec<usize>,
    peaks_buf: Vec<(f64, f32)>,
    scored_buf: Vec<ScoredCand>,
    task_local: BestMap,
    folded: BestMap,
}

struct PooledScratch<'a> {
    pool: &'a Mutex<Vec<WorkerGlobalScratch>>,
    folded_out: &'a Mutex<Vec<BestMap>>,
    inner: Option<WorkerGlobalScratch>,
}

impl Drop for PooledScratch<'_> {
    fn drop(&mut self) {
        if let Some(mut ws) = self.inner.take() {
            if !ws.folded.is_empty() {
                if let Ok(mut out) = self.folded_out.lock() {
                    out.push(std::mem::take(&mut ws.folded));
                }
            }
            if let Ok(mut g) = self.pool.lock() {
                g.push(ws);
            }
        }
    }
}

struct WorkerLocalScratch {
    scratch: SeedScratch,
    idx_buf: Vec<usize>,
    peaks_buf: Vec<(f64, f32)>,
    scored_buf: Vec<ScoredCand>,
    task_local: BestMap,
    folded: BestMap,
}

impl WorkerLocalScratch {
    fn new(width: usize, min_matched_peaks: usize) -> Self {
        Self {
            scratch: SeedScratch::with_min_count(width, min_matched_peaks),
            idx_buf: Vec::new(),
            peaks_buf: Vec::new(),
            scored_buf: Vec::new(),
            task_local: BestMap::default(),
            folded: BestMap::default(),
        }
    }

    /// Score the scan in `peaks_buf` against `lidx`: its `report_psms` best in `scored_buf`.
    #[inline]
    fn score_scan(
        &mut self,
        lidx: &LocalIndex,
        bins: &crate::matchers::binning::LogBins,
        cfg: &SearchSeedConfig,
        lut: &[f64; LN_FACTORIAL_LUT_LEN],
    ) {
        if cfg.count_fragments_once {
            self.scratch
                .accumulate_count_once_local_qualified(lidx, bins, &self.peaks_buf);
        } else {
            self.scratch.accumulate_local(lidx, bins, &self.peaks_buf);
        }
        score_qualified_into(&self.scratch, lut, &mut self.scored_buf, cfg.report_psms);
    }
}

struct LocalFoldGuard<'a> {
    folded_out: &'a Mutex<Vec<BestMap>>,
    inner: WorkerLocalScratch,
}

impl Drop for LocalFoldGuard<'_> {
    fn drop(&mut self) {
        if !self.inner.folded.is_empty() {
            if let Ok(mut out) = self.folded_out.lock() {
                out.push(std::mem::take(&mut self.inner.folded));
            }
        }
    }
}

struct WaveTask {
    slot_pos: usize,
    group: usize,
    start: usize,
    end: usize,
}

struct SharedLocalSlot {
    remaining: AtomicUsize,
    cell: Mutex<Option<Arc<LocalIndex>>>,
}

enum WaveSlot {
    Direct,
    Shared(SharedLocalSlot),
}

#[allow(clippy::too_many_arguments)]
fn probe_local_ids_into(
    lidx: &LocalIndex,
    bins: &crate::matchers::binning::LogBins,
    source: Ms2Source<'_>,
    ids: &[usize],
    cfg: &SearchSeedConfig,
    lut: &[f64; LN_FACTORIAL_LUT_LEN],
    ws: &mut WorkerLocalScratch,
    out: &mut BestMap,
) {
    for &si in ids {
        source.fill_peaks(si, cfg.top_n_peaks, &mut ws.idx_buf, &mut ws.peaks_buf);
        ws.score_scan(lidx, bins, cfg, lut);
        update_local_best(out, &ws.scored_buf, source.rt(si), source.scan_index(si));
    }
}

fn probe_with_global_fragindex_pooled(
    idx: &FragIndex,
    plan: &BatchPlan,
    source: Ms2Source<'_>,
    cfg: &SearchSeedConfig,
    scratch_pool: &Mutex<Vec<WorkerGlobalScratch>>,
) -> BestMap {
    if plan.tasks.is_empty() {
        return BestMap::default();
    }
    let mut tasks_in_group = vec![0usize; plan.group_vec.len()];
    for &(g, _, _) in &plan.tasks {
        tasks_in_group[g] += 1;
    }
    let scratch_width = initial_scratch_width(&plan.survey);
    let folded_out: Mutex<Vec<BestMap>> = Mutex::new(Vec::new());
    let ln_fact = ln_factorial_table();
    let use_explicit_tol = cfg.fragment_tol_ppm.to_bits() != idx.tol_ppm().to_bits();
    let accumulate_scan = |ws: &mut WorkerGlobalScratch| {
        if cfg.count_fragments_once {
            if use_explicit_tol {
                ws.scratch.accumulate_count_once_win_qualified_tol(
                    idx,
                    &mut ws.narrow,
                    &ws.peaks_buf,
                    cfg.fragment_tol_ppm,
                );
            } else {
                ws.scratch
                    .accumulate_count_once_win_qualified(idx, &mut ws.narrow, &ws.peaks_buf);
            }
        } else if use_explicit_tol {
            ws.scratch
                .accumulate_win_tol(idx, &mut ws.narrow, &ws.peaks_buf, cfg.fragment_tol_ppm);
        } else {
            ws.scratch
                .accumulate_win(idx, &mut ws.narrow, &ws.peaks_buf);
        }
    };
    let split_partials: Vec<ChunkPartial> = plan
        .tasks
        .par_iter()
        .map_init(
            || {
                let ws = scratch_pool
                    .lock()
                    .ok()
                    .and_then(|mut g| g.pop())
                    .map(|mut ws| {
                        ws.task_local.clear();
                        ws.folded.clear();
                        ws
                    })
                    .unwrap_or_else(|| WorkerGlobalScratch {
                        scratch: SeedScratch::with_min_count(scratch_width, cfg.min_matched_peaks),
                        narrow: idx.window_narrow_any(0, 0),
                        idx_buf: Vec::new(),
                        peaks_buf: Vec::new(),
                        scored_buf: Vec::new(),
                        task_local: BestMap::default(),
                        folded: BestMap::default(),
                    });
                PooledScratch {
                    pool: scratch_pool,
                    folded_out: &folded_out,
                    inner: Some(ws),
                }
            },
            |guard, &(g, a, b)| {
                let ws = guard.inner.as_mut().expect("pooled scratch active");
                let ids = &plan.group_vec[g][a..b];
                let (lo, hi) = plan.ranges[g];
                ws.narrow.set_window(lo, hi);
                if tasks_in_group[g] == 1 {
                    ws.task_local.clear();
                    for &si in ids {
                        source.fill_peaks(si, cfg.top_n_peaks, &mut ws.idx_buf, &mut ws.peaks_buf);
                        accumulate_scan(ws);
                        score_qualified_into(
                            &ws.scratch,
                            ln_fact,
                            &mut ws.scored_buf,
                            cfg.report_psms,
                        );
                        update_local_best(
                            &mut ws.task_local,
                            &ws.scored_buf,
                            source.rt(si),
                            source.scan_index(si),
                        );
                    }
                    merge_best(&mut ws.folded, ws.task_local.drain());
                    None
                } else {
                    let mut local: BestMap = BestMap::default();
                    for &si in ids {
                        source.fill_peaks(si, cfg.top_n_peaks, &mut ws.idx_buf, &mut ws.peaks_buf);
                        accumulate_scan(ws);
                        score_qualified_into(
                            &ws.scratch,
                            ln_fact,
                            &mut ws.scored_buf,
                            cfg.report_psms,
                        );
                        update_local_best(
                            &mut local,
                            &ws.scored_buf,
                            source.rt(si),
                            source.scan_index(si),
                        );
                    }
                    Some((g, local))
                }
            },
        )
        .flatten()
        .collect();
    let mut maps: Vec<Option<BestMap>> = folded_out
        .into_inner()
        .expect("folded unsplit group mutex poisoned")
        .into_iter()
        .map(Some)
        .collect();
    if !split_partials.is_empty() {
        maps.push(Some(merge_group_partials(split_partials)));
    }
    reduce_maps_tree(&mut maps, merge_best_pair)
}

#[cfg(test)]
fn probe_with_global_fragindex(
    idx: &FragIndex,
    plan: &BatchPlan,
    source: Ms2Source<'_>,
    cfg: &SearchSeedConfig,
) -> BestMap {
    let scratch_pool: Mutex<Vec<WorkerGlobalScratch>> = Mutex::new(Vec::new());
    probe_with_global_fragindex_pooled(idx, plan, source, cfg, &scratch_pool)
}

fn probe_with_local_waves(
    lib: &Library,
    plan: &BatchPlan,
    local_plan: &LocalPlan,
    source: Ms2Source<'_>,
    cfg: &SearchSeedConfig,
    wave_budget: usize,
) -> BestMap {
    if plan.tasks.is_empty() || local_plan.max_range_postings == 0 {
        return BestMap::default();
    }
    let mut tasks_in_group = vec![0usize; plan.group_vec.len()];
    for &(g, _, _) in &plan.tasks {
        tasks_in_group[g] += 1;
    }
    let mut slot_tasks: Vec<Vec<SeedTask>> = vec![Vec::new(); local_plan.unique_slots.len()];
    for &task in &plan.tasks {
        let s = local_plan.slot_of_group[task.0];
        if local_plan.slot_postings[s] > 0 {
            slot_tasks[s].push(task);
        }
    }
    let bins = FragIndex::geometry(lib, cfg.fragment_tol_ppm);
    let bpp = if cfg.count_fragments_once {
        10usize
    } else {
        8usize
    };
    let scratch_width = initial_scratch_width(&plan.survey);
    let ln_fact = ln_factorial_table();
    let mut best: BestMap = BestMap::default();
    let mut s = 0usize;
    while s < local_plan.unique_slots.len() {
        let mut wave_slots: Vec<usize> = Vec::new();
        let mut wave_bytes = 0usize;
        while s < local_plan.unique_slots.len() {
            if slot_tasks[s].is_empty() {
                s += 1;
                continue;
            }
            let est = local_plan.slot_postings[s].saturating_mul(bpp);
            if !wave_slots.is_empty() && wave_bytes.saturating_add(est) > wave_budget {
                break;
            }
            wave_slots.push(s);
            wave_bytes = wave_bytes.saturating_add(est);
            s += 1;
        }
        if wave_slots.is_empty() {
            break;
        }
        let mut wave_slot_defs: Vec<WaveSlot> = Vec::with_capacity(wave_slots.len());
        let mut wave_tasks: Vec<WaveTask> = Vec::new();
        for (slot_pos, &slot_id) in wave_slots.iter().enumerate() {
            let tasks_for_s = &slot_tasks[slot_id];
            if tasks_for_s.len() > 1 {
                wave_slot_defs.push(WaveSlot::Shared(SharedLocalSlot {
                    remaining: AtomicUsize::new(tasks_for_s.len()),
                    cell: Mutex::new(None),
                }));
            } else {
                wave_slot_defs.push(WaveSlot::Direct);
            }
            for &(g, a, b) in tasks_for_s {
                wave_tasks.push(WaveTask {
                    slot_pos,
                    group: g,
                    start: a,
                    end: b,
                });
            }
        }
        wave_tasks.sort_unstable_by_key(|t| (t.group, t.start));
        let folded_out: Mutex<Vec<BestMap>> = Mutex::new(Vec::new());
        let split_partials: Vec<ChunkPartial> = wave_tasks
            .par_iter()
            .map_init(
                || LocalFoldGuard {
                    folded_out: &folded_out,
                    inner: WorkerLocalScratch::new(scratch_width, cfg.min_matched_peaks),
                },
                |guard, task| {
                    let ws = &mut guard.inner;
                    let ids = &plan.group_vec[task.group][task.start..task.end];
                    let (lo, hi) = plan.ranges[task.group];
                    let unsplit = tasks_in_group[task.group] == 1;
                    let mut run_probe = |lidx: &LocalIndex| -> Option<ChunkPartial> {
                        if unsplit {
                            ws.task_local.clear();
                            let mut task_local = std::mem::take(&mut ws.task_local);
                            probe_local_ids_into(
                                lidx,
                                &bins,
                                source,
                                ids,
                                cfg,
                                ln_fact,
                                ws,
                                &mut task_local,
                            );
                            merge_best(&mut ws.folded, task_local.drain());
                            ws.task_local = task_local;
                            None
                        } else {
                            let mut local = BestMap::default();
                            probe_local_ids_into(
                                lidx, &bins, source, ids, cfg, ln_fact, ws, &mut local,
                            );
                            Some((task.group, local))
                        }
                    };
                    match &wave_slot_defs[task.slot_pos] {
                        WaveSlot::Direct => {
                            let lidx = LocalIndex::build_seed(
                                lib,
                                &bins,
                                cfg.fragment_tol_ppm,
                                lo,
                                hi,
                                cfg.count_fragments_once,
                            );
                            let out = run_probe(&lidx);
                            drop(lidx);
                            out
                        }
                        WaveSlot::Shared(shared) => {
                            let lidx = {
                                let mut guard =
                                    shared.cell.lock().expect("local index slot mutex poisoned");
                                if let Some(arc) = guard.as_ref() {
                                    Arc::clone(arc)
                                } else {
                                    let built = Arc::new(LocalIndex::build_seed(
                                        lib,
                                        &bins,
                                        cfg.fragment_tol_ppm,
                                        lo,
                                        hi,
                                        cfg.count_fragments_once,
                                    ));
                                    *guard = Some(Arc::clone(&built));
                                    built
                                }
                            };
                            let out = run_probe(&lidx);
                            if shared.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                                let mut guard =
                                    shared.cell.lock().expect("local index slot mutex poisoned");
                                *guard = None;
                            }
                            drop(lidx);
                            out
                        }
                    }
                },
            )
            .flatten()
            .collect();
        drop(wave_slot_defs);
        let mut wave_maps: Vec<Option<BestMap>> = folded_out
            .into_inner()
            .expect("folded local unsplit group mutex poisoned")
            .into_iter()
            .map(Some)
            .collect();
        if !split_partials.is_empty() {
            wave_maps.push(Some(merge_group_partials(split_partials)));
        }
        let wave_best = reduce_maps_tree(&mut wave_maps, merge_best_pair);
        best = merge_best_pair(best, wave_best);
    }
    best
}

/// One wide isolation-window group: its candidate range and its scans in RT order.
struct WideGroup<'a> {
    range: (u32, u32),
    ids: &'a [usize],
}

/// `(group, start, end)`: scans `ids[start..end]` of a [`WideGroup`].
type WidePiece = (usize, usize, usize);
/// The selected `(m/z, intensity)` peaks of one scan.
type ScanPeaks = Box<[(f32, f32)]>;

/// Search windows that hold many candidates in blocks of candidates.
///
/// Over a whole wide window every posting hit lands in a random slot of a dense scratch as wide
/// as the window, and the window's scans wait for one serial index build. Here a task is one
/// block of one window: it builds the block's own small index, probes every scan of the
/// window with a scratch of at most 1 MiB, and keeps each scan's `report_psms` best.
///
/// Exact, not approximate: a candidate's match count, observed sum and qualification read only
/// its own fragments, so they do not depend on the block; and the scan's best `report_psms`
/// under a total order (score, then candidate id) are the best of the blocks' bests, in any
/// merge order. The scans are then folded in RT order as on the other paths.
///
/// Memory: one block index and scratch per thread, plus the selected peaks of the scans in
/// flight, which are bounded by the dense scratches a whole-window search would hold.
fn probe_wide_windows(
    lib: &Library,
    groups: &[WideGroup<'_>],
    source: Ms2Source<'_>,
    cfg: &SearchSeedConfig,
    tuning: StreamTuning,
) -> BestMap {
    let threads = rayon::current_num_threads();
    let widths = || groups.iter().map(|g| (g.range.1 - g.range.0) as usize);
    let (min_block, max_block) = tuning.block_candidates;
    let block = widths()
        .sum::<usize>()
        .div_ceil(4 * threads)
        .clamp(min_block, max_block);
    let budget = tuning
        .peak_budget_shared
        .min(16 * threads * widths().max().unwrap_or(0));
    info!(
        windows = groups.len(),
        candidates = widths().sum::<usize>(),
        block_candidates = block,
        "search-seed: searching wide isolation windows in candidate blocks"
    );
    let bins = FragIndex::geometry(lib, cfg.fragment_tol_ppm);
    let mut partials: Vec<ChunkPartial> = Vec::new();
    let mut flush = |pieces: &mut Vec<WidePiece>| {
        partials.extend(probe_wide_pieces(
            lib, &bins, groups, pieces, source, cfg, block,
        ));
        pieces.clear();
    };
    let mut pieces: Vec<WidePiece> = Vec::new();
    let mut held = 0usize;
    for (g, group) in groups.iter().enumerate() {
        let mut a = 0usize;
        for (k, &si) in group.ids.iter().enumerate() {
            let n = source.n_peaks(si);
            let n = if cfg.top_n_peaks == 0 {
                n
            } else {
                n.min(cfg.top_n_peaks)
            };
            let bytes = n * std::mem::size_of::<(f32, f32)>();
            if held > 0 && held + bytes > budget {
                if k > a {
                    pieces.push((g, a, k));
                }
                flush(&mut pieces);
                a = k;
                held = 0;
            }
            held += bytes;
        }
        if group.ids.len() > a {
            pieces.push((g, a, group.ids.len()));
        }
    }
    flush(&mut pieces);
    merge_group_partials(partials)
}

/// [`probe_wide_windows`] over scans whose selected peaks are held at once.
fn probe_wide_pieces(
    lib: &Library,
    bins: &crate::matchers::binning::LogBins,
    groups: &[WideGroup<'_>],
    pieces: &[WidePiece],
    source: Ms2Source<'_>,
    cfg: &SearchSeedConfig,
    block: usize,
) -> Vec<ChunkPartial> {
    // Selected once per scan, not once per block.
    let peaks: Vec<Vec<ScanPeaks>> = pieces
        .iter()
        .map(|&(g, a, b)| {
            groups[g].ids[a..b]
                .par_iter()
                .map_init(
                    || (Vec::new(), Vec::new()),
                    |(idx_buf, peaks_buf), &si| {
                        source.fill_peaks(si, cfg.top_n_peaks, idx_buf, peaks_buf);
                        peaks_buf.iter().map(|&(mz, it)| (mz as f32, it)).collect()
                    },
                )
                .collect()
        })
        .collect();
    let tops: Vec<Mutex<Vec<Vec<ScoredCand>>>> = peaks
        .iter()
        .map(|scans| Mutex::new(vec![Vec::new(); scans.len()]))
        .collect();
    let tasks: Vec<(usize, u32, u32)> = pieces
        .iter()
        .enumerate()
        .flat_map(|(p, &(g, _, _))| {
            let (lo, hi) = groups[g].range;
            (lo..hi)
                .step_by(block)
                .map(move |a| (p, a, a.saturating_add(block as u32).min(hi)))
        })
        .collect();
    let ln_fact = ln_factorial_table();
    tasks.par_iter().for_each_init(
        || {
            (
                WorkerLocalScratch::new(block + 1, cfg.min_matched_peaks),
                Vec::<ScoredCand>::new(),
                Vec::<usize>::new(),
            )
        },
        |(ws, found, ends), &(p, lo, hi)| {
            let lidx = LocalIndex::build_seed(
                lib,
                bins,
                cfg.fragment_tol_ppm,
                lo,
                hi,
                cfg.count_fragments_once,
            );
            if lidx.is_empty() {
                return;
            }
            found.clear();
            ends.clear();
            for scan in &peaks[p] {
                ws.peaks_buf.clear();
                ws.peaks_buf
                    .extend(scan.iter().map(|&(mz, it)| (mz as f64, it)));
                ws.score_scan(&lidx, bins, cfg, ln_fact);
                found.extend_from_slice(&ws.scored_buf);
                ends.push(found.len());
            }
            drop(lidx);
            let mut tops = tops[p].lock().expect("wide window top lists poisoned");
            let mut a = 0usize;
            for (top, &b) in tops.iter_mut().zip(ends.iter()) {
                top.extend_from_slice(&found[a..b]);
                truncate_top_scored(top, cfg.report_psms);
                a = b;
            }
        },
    );
    drop(peaks);
    pieces
        .par_iter()
        .zip(tops)
        .map(|(&(g, a, b), tops)| {
            let tops = tops.into_inner().expect("wide window top lists poisoned");
            let mut best = BestMap::default();
            for (&si, top) in groups[g].ids[a..b].iter().zip(&tops) {
                update_local_best(&mut best, top, source.rt(si), source.scan_index(si));
            }
            (g, best)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn dispatch_fragindex_probe(
    lib: &Library,
    shared_fidx: Option<&FragIndex>,
    owned_fidx: &mut Option<FragIndex>,
    mut plan: BatchPlan,
    source: Ms2Source<'_>,
    cfg: &SearchSeedConfig,
    opts: ProbeOpts,
    scratch_pool: &Mutex<Vec<WorkerGlobalScratch>>,
) -> BestMap {
    let StreamTuning {
        wide_window,
        block_min_scans,
        block_max_coverage,
        blocks_only,
        ..
    } = opts.tuning;
    let has_index = shared_fidx.is_some() || owned_fidx.is_some();
    let overlapping = overlapping(&plan.ranges, lib.n_candidates(), block_max_coverage);
    let in_blocks: Vec<bool> = plan
        .ranges
        .iter()
        .zip(&plan.group_vec)
        .map(|(&(lo, hi), ids)| {
            let width = hi.saturating_sub(lo) as usize;
            let pays = !overlapping && (!has_index || ids.len() >= block_min_scans);
            width > 0 && (blocks_only || (width > wide_window && pays))
        })
        .collect();
    // A few narrow windows beside wide ones do not justify a whole-library index.
    let mostly_wide = plan.survey.median > wide_window;
    if in_blocks.contains(&true) {
        let groups: Vec<WideGroup> = plan
            .ranges
            .iter()
            .zip(&plan.group_vec)
            .zip(&in_blocks)
            .filter(|(_, &b)| b)
            .map(|((&range, ids), _)| WideGroup { range, ids })
            .collect();
        let wide_best = probe_wide_windows(lib, &groups, source, cfg, opts.tuning);
        drop(groups);
        for (range, _) in plan.ranges.iter_mut().zip(&in_blocks).filter(|(_, &b)| b) {
            *range = (0, 0);
        }
        let narrow = build_batch_plan_from_groups(
            plan.group_vec,
            plan.group_windows,
            plan.ranges,
            rayon::current_num_threads(),
            SEED_MIN_CHUNK_SCANS,
        );
        let narrow_best = probe_narrow_windows(
            lib,
            shared_fidx,
            owned_fidx,
            &narrow,
            source,
            cfg,
            opts,
            mostly_wide,
            scratch_pool,
        );
        return merge_best_pair(wide_best, narrow_best);
    }
    probe_narrow_windows(
        lib,
        shared_fidx,
        owned_fidx,
        &plan,
        source,
        cfg,
        opts,
        false,
        scratch_pool,
    )
}

/// The windows of `plan` over the shared or a private whole-library index, or over one
/// index per window (a single batch, or `prefer_local`).
#[allow(clippy::too_many_arguments)]
fn probe_narrow_windows(
    lib: &Library,
    shared_fidx: Option<&FragIndex>,
    owned_fidx: &mut Option<FragIndex>,
    plan: &BatchPlan,
    source: Ms2Source<'_>,
    cfg: &SearchSeedConfig,
    opts: ProbeOpts,
    prefer_local: bool,
    scratch_pool: &Mutex<Vec<WorkerGlobalScratch>>,
) -> BestMap {
    if plan.tasks.is_empty() {
        return BestMap::default();
    }
    if let Some(idx) = shared_fidx {
        return probe_with_global_fragindex_pooled(idx, plan, source, cfg, scratch_pool);
    }
    if owned_fidx.is_none() && (!opts.is_multi_batch || prefer_local) {
        let local_plan = LocalPlan::build(lib, &plan.ranges);
        if local_plan.eligible(lib) {
            let budget = opts.tuning.local_wave_budget;
            return probe_with_local_waves(lib, plan, &local_plan, source, cfg, budget);
        }
    }
    let idx = owned_fidx.get_or_insert_with(|| {
        if cfg.count_fragments_once {
            FragIndex::build_mz_only_with_ordinals(lib, cfg.fragment_tol_ppm)
        } else {
            FragIndex::build_mz_only(lib, cfg.fragment_tol_ppm)
        }
    });
    probe_with_global_fragindex_pooled(idx, plan, source, cfg, scratch_pool)
}

/// fragindex seed over isolation-window groups, in parallel.
#[cfg(test)]
fn seed_fragindex_windows(idx: &FragIndex, scans: &[Ms2Scan], cfg: &SearchSeedConfig) -> BestMap {
    seed_fragindex_windows_chunked(
        idx,
        scans,
        cfg,
        rayon::current_num_threads(),
        SEED_MIN_CHUNK_SCANS,
    )
}

/// Fewest scans a seed task holds when a window group is split (see [`seed_chunk_plan`]).
const SEED_MIN_CHUNK_SCANS: usize = 32;

/// The seed's parallel tasks: `(group, start, end)` over `group_vec[group][start..end]`, for
/// the SERVED groups only, in group order and, within a group, in RT order.
///
/// The unit used to be one isolation-window group, which is one task per window. A banded
/// search (`groups.window_groups`) loads one m/z band and so serves only the one to three
/// windows over it: its whole probe phase ran on that many threads, whatever `--threads`
/// was (the 63-band immunopeptidomics plan covers 114 windows; the 100-band HYE plan has
/// three per band). Groups are therefore split into contiguous scan chunks when the served
/// scans would give fewer than about four tasks per thread, never below `min_chunk` scans.
/// An ungrouped run serves every window and usually has enough groups already, so its
/// groups mostly stay whole.
fn seed_chunk_plan(
    sizes: &[usize],
    served: &[bool],
    threads: usize,
    min_chunk: usize,
) -> Vec<SeedTask> {
    let total: usize = sizes
        .iter()
        .zip(served)
        .filter(|(_, s)| **s)
        .map(|(n, _)| *n)
        .sum();
    let target = (4 * threads.max(1)).max(1);
    let chunk = total.div_ceil(target).max(min_chunk).max(1);
    let mut tasks = Vec::new();
    for (g, (&n, &s)) in sizes.iter().zip(served).enumerate() {
        if !s || n == 0 {
            continue;
        }
        let pieces = n.div_ceil(chunk);
        for k in 0..pieces {
            // Near-equal pieces: the first `n % pieces` get one scan more.
            let a = k * n / pieces;
            let b = (k + 1) * n / pieces;
            if b > a {
                tasks.push((g, a, b));
            }
        }
    }
    tasks
}

/// [`seed_fragindex_windows`] with the task plan's inputs explicit, so a test can force
/// every group into many chunks and compare against one task per group.
#[cfg(test)]
fn seed_fragindex_windows_chunked(
    idx: &FragIndex,
    scans: &[Ms2Scan],
    cfg: &SearchSeedConfig,
    threads: usize,
    min_chunk: usize,
) -> BestMap {
    let mut groups: BTreeMap<WindowKey, Vec<usize>> = BTreeMap::new();
    for (si, scan) in scans.iter().enumerate() {
        groups.entry(scan.window.key()).or_default().push(si);
    }
    let group_vec: Vec<Vec<usize>> = groups.into_values().collect();
    let group_windows: Vec<(f64, f64)> = group_vec
        .iter()
        .filter_map(|ids| ids.first())
        .map(|&si| {
            let w = &scans[si].window;
            (w.lower_mz, w.upper_mz)
        })
        .collect();
    let ranges: Vec<(u32, u32)> = group_windows
        .iter()
        .map(|&(lo, hi)| idx.candidate_range(lo, hi))
        .collect();
    let plan = build_batch_plan_from_groups(group_vec, group_windows, ranges, threads, min_chunk);
    probe_with_global_fragindex(idx, &plan, Ms2Source::Scans(scans), cfg)
}

const LN_FACTORIAL_LUT_LEN: usize = 64;
static LN_FACTORIAL_LUT: OnceLock<[f64; LN_FACTORIAL_LUT_LEN]> = OnceLock::new();

#[inline]
fn ln_factorial_table() -> &'static [f64; LN_FACTORIAL_LUT_LEN] {
    LN_FACTORIAL_LUT.get_or_init(|| {
        let mut table = [0.0f64; LN_FACTORIAL_LUT_LEN];
        let mut s = 0.0f64;
        for (k, slot) in table.iter_mut().enumerate().skip(2) {
            s += (k as f64).ln();
            *slot = s;
        }
        table
    })
}

#[inline]
fn ln_factorial_with(lut: &[f64; LN_FACTORIAL_LUT_LEN], n: u32) -> f64 {
    if (n as usize) < LN_FACTORIAL_LUT_LEN {
        return lut[n as usize];
    }
    let mut s = lut[LN_FACTORIAL_LUT_LEN - 1];
    for k in (LN_FACTORIAL_LUT_LEN as u32)..=n {
        s += (k as f64).ln();
    }
    s
}

#[inline]
fn hyperscore_with(lut: &[f64; LN_FACTORIAL_LUT_LEN], matched: u32, sum_obs: f64) -> f64 {
    ln_factorial_with(lut, matched) + (1.0 + sum_obs).ln()
}

/// Sage-style hyperscore: ln(matched!) + ln(1 + summed matched intensity).
#[cfg(test)]
fn hyperscore(matched: u32, sum_obs: f64) -> f64 {
    hyperscore_with(ln_factorial_table(), matched, sum_obs)
}

#[cfg(test)]
mod survey_tests {
    use super::{
        has_stray_full_range_window, initial_scratch_width, label_column, window_survey,
        FULL_RANGE_WINDOW,
    };

    fn window_width_stats(ranges: &[(u32, u32)]) -> (usize, Option<usize>) {
        let s = window_survey(ranges);
        (s.median, s.widest)
    }

    #[test]
    fn window_width_stats_ignores_the_groups_this_band_does_not_serve() {
        // A grouped search loads ONE m/z band of the library and sees the run's whole
        // window list, so every group outside the band resolves to an empty candidate
        // range. With 63 bands that is 62 empty groups against one real one; counting the
        // empty groups as width 1 put the median at 1 (scratch sized to a single slot,
        // resized on first use) and made `widest > 8 * median` true on every band, so the
        // zero-width-isolation-window warning fired 63 times per run for a run with no such
        // scan.
        let mut ranges = vec![(0u32, 0u32); 62];
        ranges.push((1000, 6000));
        let (median, widest) = window_width_stats(&ranges);
        assert_eq!((median, widest), (5001, Some(5001)));
        // ... which is what the guard needs in order not to fire.
        assert!(widest.unwrap() <= 8 * median);
    }

    #[test]
    fn window_width_stats_is_the_median_of_the_served_groups_and_still_flags_an_outlier() {
        // Widths 11, 11, 11, and one group covering the library: the median is still 11 and
        // the outlier is still reported. Order-independent, and the empty groups mixed in
        // change neither answer.
        let ranges = [(0, 10), (100, 110), (0, 0), (50, 60), (0, 5_000_000)];
        let (median, widest) = window_width_stats(&ranges);
        assert_eq!((median, widest), (11, Some(5_000_001)));
        assert!(widest.unwrap() > 8 * median);
        // No group selects anything: nothing to size from, nothing to warn about.
        assert_eq!(window_width_stats(&[(7, 7), (0, 0)]), (1, None));
        assert_eq!(window_width_stats(&[]), (1, None));
    }

    #[test]
    fn a_band_that_serves_one_group_of_many_is_not_sized_from_the_band_width() {
        // `map_init` runs its initialiser once per rayon LEAF and before the leaf knows
        // which groups it drew, so sizing the scratch from the served median would commit
        // 16 B x band width on every leaf while only the leaf holding the one in-band group
        // ever touches it. The correction to the median must not turn into that.
        let mut banded = vec![(0u32, 0u32); 62];
        banded.push((1000, 871_000));
        let survey = window_survey(&banded);
        assert_eq!((survey.served, survey.total), (1, 63));
        assert_eq!(
            survey.median, 870_001,
            "the warning still reads the band width"
        );
        assert_eq!(
            initial_scratch_width(&survey),
            1,
            "62 of 63 leaves would allocate a band they never probe"
        );

        // An ungrouped search serves every group, and there the eager size is what the
        // leaf's first `accumulate` would have grown it to anyway.
        let plain = window_survey(&[(0, 10), (100, 110), (50, 60)]);
        assert_eq!((plain.served, plain.total), (3, 3));
        assert_eq!(initial_scratch_width(&plain), 11);
        // One dead window among live ones does not tip the majority.
        let mostly = window_survey(&[(0, 10), (100, 110), (7, 7), (50, 60)]);
        assert_eq!(initial_scratch_width(&mostly), 11);
        // Nothing served at all: one slot, and `SeedScratch::ensure` never runs.
        assert_eq!(initial_scratch_width(&window_survey(&[])), 1);
    }

    #[test]
    fn a_stray_full_range_window_is_flagged_from_the_window_and_not_from_the_width() {
        // convert maps a zero-width or missing isolation window to the full m/z range, so
        // the malformed scan is visible in the window itself. The candidate-width ratio
        // that used to carry this warning cannot see it under a grouped search: the
        // full-range window resolves to the WHOLE loaded band, and so does the band's own
        // isolation window, so the two served widths are equal and `widest > 8 * median`
        // is false. The band below is 5,001 candidates wide and serves exactly those two
        // groups.
        let banded_ranges = [(1000u32, 6000u32), (1000, 6000)];
        let banded = window_survey(&banded_ranges);
        assert_eq!(banded.widest, Some(5001));
        assert!(
            banded.widest.unwrap() <= 8 * banded.median,
            "the width ratio is silent on a band, which is the false negative"
        );
        // The window test is not, and it does not consult the library at all.
        let mut banded_windows = vec![(500.0f64, 510.0f64); 62];
        banded_windows.push(FULL_RANGE_WINDOW);
        assert!(has_stray_full_range_window(&banded_windows));

        // A genuine all-ion acquisition is every window full-range: legitimate, silent.
        assert!(!has_stray_full_range_window(&[
            FULL_RANGE_WINDOW,
            FULL_RANGE_WINDOW
        ]));
        // An ordinary run has none.
        assert!(!has_stray_full_range_window(&[
            (500.0, 510.0),
            (510.0, 520.0)
        ]));
        assert!(!has_stray_full_range_window(&[]));
        // A wide-but-not-full window is not this warning's business; the width ratio keeps
        // it.
        assert!(!has_stray_full_range_window(&[
            (500.0, 510.0),
            (0.0, 2000.0)
        ]));
    }

    #[test]
    fn label_column_is_the_boolean_the_old_code_parsed_back_out_of_it() {
        // The artifact text is unchanged, and the boolean the stage uses is now its source
        // rather than its product: `is_decoy` -> column -> `l == "decoy"` is the identity.
        let is_dec = [false, true, true, false];
        let col = label_column(&is_dec);
        assert_eq!(col, vec!["target", "decoy", "decoy", "target"]);
        let round_trip: Vec<bool> = col.iter().map(|l| l == "decoy").collect();
        assert_eq!(round_trip, is_dec);
        assert!(label_column(&[]).is_empty());
    }
}

#[cfg(test)]
mod peak_selection_tests {
    use super::select_peaks;
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};

    fn scan(n: usize) -> Ms2Scan {
        Ms2Scan {
            scan_index: 0,
            rt_seconds: 0.0,
            window: IsolationWindow {
                target_mz: 0.0,
                lower_mz: 0.0,
                upper_mz: 2_000.0,
                im_lower: None,
                im_upper: None,
            },
            peaks: (0..n)
                .map(|i| Peak {
                    mz: 100.0 + i as f32,
                    intensity: i as f32,
                })
                .collect(),
            im: None,
        }
    }

    #[test]
    fn zero_selects_all_and_seed_cap_keeps_only_top_intensity_peaks() {
        let s = scan(305);
        assert_eq!(select_peaks(&s, 0), (0..305).collect::<Vec<_>>());
        assert_eq!(select_peaks(&s, 300), (5..305).collect::<Vec<_>>());
    }

    /// The selection is the full sort's (intensity descending, index ascending on a tie),
    /// truncated: checked on intensities with many ties across the cut.
    #[test]
    fn the_selection_is_the_full_sorts_on_tied_intensities() {
        let mut s = scan(400);
        for (i, p) in s.peaks.iter_mut().enumerate() {
            p.intensity = ((i * 37) % 11) as f32;
        }
        for top_n in [1, 7, 150, 399] {
            let mut want: Vec<usize> = (0..400).collect();
            want.sort_by(|&a, &b| {
                s.peaks[b]
                    .intensity
                    .total_cmp(&s.peaks[a].intensity)
                    .then(a.cmp(&b))
            });
            want.truncate(top_n);
            want.sort_unstable();
            assert_eq!(select_peaks(&s, top_n), want, "top_n {top_n}");
        }
    }

    #[test]
    fn select_peaks_heap_matches_full_sort_edge_cases() {
        use super::{select_peaks_aos_into, select_peaks_slices_into, Ms2Source};

        let ref_select = |intens: &[f32], top_n: usize| -> Vec<usize> {
            let mut want: Vec<usize> = (0..intens.len()).collect();
            if top_n > 0 && intens.len() > top_n {
                want.sort_by(|&a, &b| {
                    crate::stats::cmp_desc_nan_last_f32(intens[a], intens[b]).then(a.cmp(&b))
                });
                want.truncate(top_n);
                want.sort_unstable();
            }
            want
        };

        let cases: Vec<Vec<f32>> = vec![
            vec![],
            vec![0.0, -0.0, f32::NAN, f32::NEG_INFINITY, f32::INFINITY],
            (0..600).map(|i| i as f32).collect(),
            (0..600).map(|i| (600 - i) as f32).collect(),
            (0..1000)
                .map(|i| match i % 19 {
                    0 => f32::NAN,
                    1 => -0.0_f32,
                    2 => 0.0_f32,
                    3 => f32::NEG_INFINITY,
                    4 => f32::INFINITY,
                    5 => -1.5_f32,
                    _ => ((i * 37) % 13) as f32,
                })
                .collect(),
            (0..514)
                .map(|i| if i == 513 { 0.0 } else { -0.0 })
                .collect(),
            (0..514)
                .map(|i| if i < 257 { f32::NAN } else { (i % 7) as f32 })
                .collect(),
        ];
        let mut idx_buf = Vec::new();
        for (ci, intens) in cases.iter().enumerate() {
            let mz: Vec<f32> = (0..intens.len()).map(|i| 100.0 + i as f32 * 0.1).collect();
            let peaks: Vec<Peak> = mz
                .iter()
                .zip(intens)
                .map(|(&m, &it)| Peak {
                    mz: m,
                    intensity: it,
                })
                .collect();
            let scans = [Ms2Scan {
                scan_index: 0,
                rt_seconds: 0.0,
                window: IsolationWindow {
                    target_mz: 500.0,
                    lower_mz: 400.0,
                    upper_mz: 600.0,
                    im_lower: None,
                    im_upper: None,
                },
                peaks: peaks.clone(),
                im: None,
            }];
            let mut peaks_buf = Vec::new();
            for top_n in [0, 1, 2, 7, 150, 300, 512, 513] {
                let want = ref_select(intens, top_n);
                select_peaks_slices_into(&mz, intens, top_n, &mut idx_buf);
                assert_eq!(idx_buf, want, "slices case={ci} top_n={top_n}");
                select_peaks_aos_into(&peaks, top_n, &mut idx_buf);
                assert_eq!(idx_buf, want, "aos case={ci} top_n={top_n}");
                // Verify Ms2Source::fill_peaks bypass path matches exactly.
                Ms2Source::Scans(&scans).fill_peaks(0, top_n, &mut idx_buf, &mut peaks_buf);
                let want_peaks: Vec<(f64, u32)> = want
                    .iter()
                    .map(|&pi| (mz[pi] as f64, intens[pi].to_bits()))
                    .collect();
                let got_peaks: Vec<(f64, u32)> =
                    peaks_buf.iter().map(|&(m, it)| (m, it.to_bits())).collect();
                assert_eq!(got_peaks, want_peaks, "fill_peaks case={ci} top_n={top_n}");
            }
        }
    }
}

#[cfg(test)]
mod chunk_tests {
    use super::{seed_chunk_plan, seed_fragindex_windows_chunked, BestMap};
    use crate::index::{Candidate, Library};
    use crate::matchers::fragindex::FragIndex;
    use mumdia_core::config::SearchSeedConfig;
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};

    #[test]
    fn the_chunk_plan_covers_every_served_scan_once_and_skips_the_rest() {
        let sizes = [100usize, 0, 7, 1_000, 3];
        let served = [true, true, false, true, true];
        for (threads, min) in [(1usize, 32usize), (8, 32), (64, 1), (1, usize::MAX)] {
            let tasks = seed_chunk_plan(&sizes, &served, threads, min);
            for (g, &n) in sizes.iter().enumerate() {
                let mine: Vec<&(usize, usize, usize)> = tasks.iter().filter(|t| t.0 == g).collect();
                if !served[g] || n == 0 {
                    assert!(mine.is_empty(), "group {g} has no task");
                    continue;
                }
                // Contiguous, in order, covering 0..n exactly once.
                assert_eq!(mine[0].1, 0);
                assert_eq!(mine.last().unwrap().2, n);
                assert!(mine.windows(2).all(|w| w[0].2 == w[1].1));
                if min != usize::MAX {
                    assert!(mine.iter().all(|t| t.2 - t.1 >= min.min(n)));
                }
            }
            // Groups appear in order, which the in-group merge relies on.
            assert!(tasks.windows(2).all(|w| w[0].0 <= w[1].0));
        }
        // Enough tasks on one served group to occupy the threads.
        let one = seed_chunk_plan(&[4_000], &[true], 32, 32);
        assert_eq!(one.len(), 125);
        // Many groups already: one task each.
        let many = seed_chunk_plan(&[50; 400], &[true; 400], 32, 32);
        assert_eq!(many.len(), 400);
    }

    fn lib_from(cands: &[(Vec<f64>, f64)]) -> Library {
        let mut frag_mz = Vec::new();
        let mut frag_int = Vec::new();
        let mut frag_name_id: Vec<u16> = Vec::new();
        let mut cs = Vec::new();
        for (i, (frags, pmz)) in cands.iter().enumerate() {
            let start = frag_mz.len();
            for &mz in frags {
                frag_mz.push(mz as f32);
                frag_int.push(1.0);
                frag_name_id.push(0);
            }
            cs.push(Candidate {
                candidate_id: i as u32,
                base_peptide_id: i as u32,
                peptidoform: String::new(),
                charge: 2,
                precursor_mz: *pmz,
                predicted_irt: 0.0,
                is_decoy: i % 3 == 0,
                protein: String::new(),
                frag_start: start,
                n_frag: frags.len(),
            });
        }
        Library::from_candidates(cs, frag_mz, frag_int, frag_name_id, vec!["f".to_string()])
    }

    fn bits(m: &BestMap) -> Vec<(u32, u64, u64, u32, u32)> {
        let mut v: Vec<_> = m
            .iter()
            .map(|(c, b)| {
                (
                    *c,
                    b.score.to_bits(),
                    b.rt.to_bits(),
                    b.matched,
                    b.scan_index,
                )
            })
            .collect();
        v.sort_unstable();
        v
    }

    #[test]
    fn a_chunked_seed_is_the_one_task_per_window_seed_exactly() {
        // Two windows of 60 candidates each, 600 scans. Every scan carries fragments of a
        // few candidates of its window; scans repeat with the same peaks at a later RT and
        // at the SAME RT, so the chunk merge meets exact score ties and has to keep the
        // earlier scan, as the scan-by-scan walk does.
        let mut cands = Vec::new();
        for i in 0..120usize {
            let pmz = if i < 60 {
                410.0 + i as f64
            } else {
                520.0 + (i - 60) as f64
            };
            let frags: Vec<f64> = (0..6).map(|k| 200.0 + (i * 6 + k) as f64 * 1.37).collect();
            cands.push((frags, pmz));
        }
        let lib = lib_from(&cands);
        let idx = FragIndex::build(&lib, 20.0);
        let window = |a: bool| IsolationWindow {
            target_mz: if a { 450.0 } else { 550.0 },
            lower_mz: if a { 400.0 } else { 500.0 },
            upper_mz: if a { 500.0 } else { 600.0 },
            im_lower: None,
            im_upper: None,
        };
        let mut scans = Vec::new();
        for s in 0..600usize {
            // Scans 4k and 4k+1 are window A, 4k+2 and 4k+3 window B, and the two scans of
            // a pair carry the same peaks: exact score ties inside one window.
            let key = s / 4;
            let in_a = (s / 2) % 2 == 0;
            let base = if in_a { 0 } else { 60 };
            let mut peaks: Vec<Peak> = Vec::new();
            for j in 0..4usize {
                let c = base + (key * 7 + j * 11) % 60;
                for k in 0..(4 + j % 3) {
                    peaks.push(Peak {
                        mz: cands[c].0[k] as f32,
                        intensity: (100 + key % 17 * 10 + j) as f32,
                    });
                }
            }
            peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
            scans.push(Ms2Scan {
                scan_index: s as u32,
                // Some tied pairs share one RT, the rest are a scan apart.
                rt_seconds: (s / 3) as f64 * 2.0,
                window: window(in_a),
                peaks,
                im: None,
            });
        }
        let cfg = SearchSeedConfig {
            min_matched_peaks: 3,
            ..Default::default()
        };
        let whole = seed_fragindex_windows_chunked(&idx, &scans, &cfg, 1, usize::MAX);
        assert!(!whole.is_empty(), "the fixture must produce seed PSMs");
        for (threads, min) in [(64usize, 1usize), (8, 5), (3, 32)] {
            let chunked = seed_fragindex_windows_chunked(&idx, &scans, &cfg, threads, min);
            assert_eq!(
                bits(&chunked),
                bits(&whole),
                "threads {threads}, chunk floor {min}"
            );
        }
        // A library holding only window B's candidates: window A is unserved and gets no
        // task, and the result is the B half of the whole-library one.
        let lib_b = lib_from(&cands[60..]);
        let idx_b = FragIndex::build(&lib_b, 20.0);
        let a = seed_fragindex_windows_chunked(&idx_b, &scans, &cfg, 1, usize::MAX);
        let b = seed_fragindex_windows_chunked(&idx_b, &scans, &cfg, 64, 1);
        assert_eq!(bits(&a), bits(&b));
    }
}

#[cfg(test)]
mod widen_tests {
    use super::{search_best, search_with_widening, Best, BestMap, Widening};
    use crate::index::{Candidate, Library};
    use crate::matchers::fragindex::FragIndex;
    use mumdia_core::config::SearchSeedConfig;
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};

    /// 300 candidates (every third a decoy) with six fragments each, and one scan per target
    /// holding its fragments with every m/z off by `offset_ppm`.
    fn fixture(offset_ppm: f64) -> (Library, Vec<Ms2Scan>) {
        let (mut frag_mz, mut frag_int, mut frag_name_id, mut cs) =
            (vec![], vec![], vec![], vec![]);
        let frags =
            |i: usize| -> Vec<f64> { (0..6).map(|k| 200.0 + (i * 6 + k) as f64 * 1.37).collect() };
        for i in 0..300usize {
            let start = frag_mz.len();
            for mz in frags(i) {
                frag_mz.push(mz as f32);
                frag_int.push(1.0);
                frag_name_id.push(0u16);
            }
            cs.push(Candidate {
                candidate_id: i as u32,
                base_peptide_id: i as u32,
                peptidoform: String::new(),
                charge: 2,
                precursor_mz: 400.0 + i as f64 * 0.5,
                predicted_irt: 0.0,
                is_decoy: i % 3 == 0,
                protein: String::new(),
                frag_start: start,
                n_frag: 6,
            });
        }
        let lib =
            Library::from_candidates(cs, frag_mz, frag_int, frag_name_id, vec!["f".to_string()]);
        let window = IsolationWindow {
            target_mz: 475.0,
            lower_mz: 390.0,
            upper_mz: 560.0,
            im_lower: None,
            im_upper: None,
        };
        let scans = (0..300usize)
            .filter(|i| i % 3 != 0)
            .enumerate()
            .map(|(s, i)| {
                let mut peaks: Vec<Peak> = frags(i)
                    .into_iter()
                    .map(|mz| Peak {
                        mz: (mz * (1.0 + offset_ppm * 1e-6)) as f32,
                        intensity: 1000.0,
                    })
                    .collect();
                peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
                Ms2Scan {
                    scan_index: s as u32,
                    rt_seconds: s as f64,
                    window,
                    peaks,
                    im: None,
                }
            })
            .collect();
        (lib, scans)
    }

    fn bits(m: &BestMap) -> Vec<(u32, u64, u32)> {
        let mut v: Vec<_> = m
            .iter()
            .map(|(c, b)| (*c, b.score.to_bits(), b.scan_index))
            .collect();
        v.sort_unstable();
        v
    }

    /// Fragments 30 ppm off match nothing at 20 ppm; the retry at 40 ppm finds every target
    /// and is the search that is kept, with its tolerance.
    #[test]
    fn an_offset_beyond_the_tolerance_is_found_by_the_wider_retry() {
        let (lib, scans) = fixture(30.0);
        let cfg = SearchSeedConfig::default();
        assert_eq!((cfg.widen_tol_below, cfg.widen_tol_factor), (50, 2.0));
        let idx = FragIndex::build_mz_only(&lib, cfg.fragment_tol_ppm);
        assert!(search_best(&lib, Some(&idx), &scans, &cfg).is_empty());
        let (best, wide, w) =
            search_with_widening(&lib, Some(&idx), &scans, &cfg, true, false, None);
        assert_eq!(
            w,
            Some(Widening {
                base_tol: 20.0,
                base_confident: 0,
                wide_tol: 40.0,
                wide_confident: 200,
                adopted: true,
            })
        );
        assert_eq!(wide.map(|c| c.fragment_tol_ppm), Some(40.0));
        assert_eq!(best.len(), 200);
    }

    /// A run that reaches `widen_tol_below` at the configured tolerance searches once, with
    /// exactly the result of the plain search.
    #[test]
    fn a_run_with_enough_confident_targets_searches_once() {
        let (lib, scans) = fixture(2.0);
        let cfg = SearchSeedConfig::default();
        let idx = FragIndex::build_mz_only(&lib, cfg.fragment_tol_ppm);
        let plain = search_best(&lib, Some(&idx), &scans, &cfg);
        let (best, wide, w) =
            search_with_widening(&lib, Some(&idx), &scans, &cfg, true, false, None);
        assert_eq!((wide.is_none(), w), (true, None));
        assert_eq!(bits(&best), bits(&plain));
    }

    /// The retry is not taken when it is turned off or not allowed (the bands of a grouped
    /// run), and a retry that finds no more confident targets keeps the configured search.
    #[test]
    fn the_retry_is_off_not_allowed_or_not_kept_when_it_finds_no_more() {
        let (lib, scans) = fixture(30.0);
        let off = SearchSeedConfig {
            widen_tol_below: 0,
            ..Default::default()
        };
        let idx = FragIndex::build_mz_only(&lib, off.fragment_tol_ppm);
        let (b, wide, w) = search_with_widening(&lib, Some(&idx), &scans, &off, true, false, None);
        assert!(b.is_empty() && wide.is_none() && w.is_none());
        let cfg = SearchSeedConfig::default();
        let (b, wide, w) = search_with_widening(&lib, Some(&idx), &scans, &cfg, false, false, None);
        assert!(b.is_empty() && wide.is_none() && w.is_none());
        // 100 ppm off: neither 20 nor 40 ppm matches, so the configured search stands.
        let (lib, scans) = fixture(100.0);
        let (b, wide, w) = search_with_widening(
            &lib,
            Some(&idx_for(&lib, &cfg)),
            &scans,
            &cfg,
            true,
            false,
            None,
        );
        assert!(b.is_empty() && wide.is_none());
        assert_eq!(w.map(|w| (w.wide_confident, w.adopted)), Some((0, false)));
    }

    fn idx_for(lib: &Library, cfg: &SearchSeedConfig) -> FragIndex {
        FragIndex::build_mz_only(lib, cfg.fragment_tol_ppm)
    }

    #[test]
    fn widening_evaluates_seed_once_without_retry_and_handles_wide_deeplc_failure() {
        use super::{
            finalize_seed_eval, finish_with_widening, write_seed_table_chunked, IrtPredictor,
            SeedRowIrt, SeedTableCols,
        };
        use crate::fdr::{count_targets_at_q, target_decoy_q_by};
        use mumdia_core::config::SeedRtPrior;
        use std::cell::Cell;

        struct CountingPred<'a> {
            calls: &'a Cell<usize>,
            fail_on: Option<usize>,
        }
        impl IrtPredictor for CountingPred<'_> {
            fn predict<'b>(
                &self,
                n: usize,
                pep_at: &(dyn Fn(usize) -> &'b str + 'b),
            ) -> anyhow::Result<Vec<f32>> {
                let c = self.calls.get() + 1;
                self.calls.set(c);
                if self.fail_on == Some(c) {
                    anyhow::bail!("simulated wide DeepLC failure");
                }
                Ok((0..n)
                    .map(|i| pep_at(i)[1..].parse::<f32>().unwrap_or(0.0))
                    .collect())
            }
        }

        let make_lib = |n: usize| -> Library {
            let cs: Vec<Candidate> = (0..n)
                .map(|i| Candidate {
                    candidate_id: i as u32,
                    base_peptide_id: i as u32,
                    peptidoform: format!("P{i:03}"),
                    charge: 2,
                    precursor_mz: 400.0 + i as f64 * 0.5,
                    predicted_irt: i as f32,
                    is_decoy: (40..=50).contains(&i),
                    protein: "P".into(),
                    frag_start: 0,
                    n_frag: 0,
                })
                .collect();
            Library::from_candidates(cs, vec![], vec![], vec![], vec!["f".into()])
        };
        let make_best = |n: usize, decoy_boost: f64| -> BestMap {
            (0..n)
                .map(|i| {
                    let is_dec = (40..51).contains(&i);
                    let score = if is_dec {
                        decoy_boost + (i - 40) as f64 * 0.25
                    } else {
                        20.0 + (i % 17) as f64 * 0.3
                    };
                    let rt = if is_dec {
                        3000.0 - (i - 40) as f64 * 70.0
                    } else {
                        60.0 + 30.0 * i as f64 + (i % 3) as f64
                    };
                    (
                        i as u32,
                        Best {
                            score,
                            rt,
                            matched: 5,
                            scan_index: i as u32,
                        },
                    )
                })
                .collect()
        };

        // (a) No widening: predictor called exactly once, identical hash to widen_tol_below = 0.
        let lib_a = make_lib(50);
        let cfg_on = SearchSeedConfig {
            rt_prior: SeedRtPrior::Soft,
            rt_prior_n_start: 10,
            widen_tol_below: 1,
            fdr_seed: 0.05,
            ..Default::default()
        };
        let cfg_off = SearchSeedConfig {
            widen_tol_below: 0,
            ..cfg_on.clone()
        };
        let calls_on = Cell::new(0);
        let irt_on = SeedRowIrt::new(Box::new(CountingPred {
            calls: &calls_on,
            fail_on: None,
        }));
        let (eval_on, wide_on, w_on) = finish_with_widening(
            make_best(50, 8.0),
            &lib_a,
            &cfg_on,
            true,
            true,
            Some(&irt_on),
            |_| panic!("wide search must not run"),
        )
        .unwrap();
        assert_eq!(calls_on.get(), 1);
        assert!(wide_on.is_none() && w_on.is_none());
        assert!(eval_on.prior_report.is_some());

        let calls_off = Cell::new(0);
        let irt_off = SeedRowIrt::new(Box::new(CountingPred {
            calls: &calls_off,
            fail_on: None,
        }));
        let (eval_off, _, _) = finish_with_widening(
            make_best(50, 8.0),
            &lib_a,
            &cfg_off,
            true,
            true,
            Some(&irt_off),
            |_| panic!("wide search must not run"),
        )
        .unwrap();
        assert_eq!(calls_off.get(), 1);
        let dir = std::env::temp_dir().join(format!("mumdia_t3b5_widen_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p_on = dir.join("on.parquet").to_string_lossy().to_string();
        let p_off = dir.join("off.parquet").to_string_lossy().to_string();
        let w1 = write_seed_table_chunked(
            &p_on,
            &SeedTableCols {
                rows: &eval_on.rows,
                is_dec: &eval_on.is_dec,
                q: &eval_on.q,
                prior_score: eval_on.prior_score.as_deref(),
                obs_im: &[],
                has_im: false,
                lib: &lib_a,
            },
        )
        .unwrap();
        let w2 = write_seed_table_chunked(
            &p_off,
            &SeedTableCols {
                rows: &eval_off.rows,
                is_dec: &eval_off.is_dec,
                q: &eval_off.q,
                prior_score: eval_off.prior_score.as_deref(),
                obs_im: &[],
                has_im: false,
                lib: &lib_a,
            },
        )
        .unwrap();
        assert_eq!(w1.content_hash, w2.content_hash);
        let _ = std::fs::remove_dir_all(&dir);

        // (b) Widening adopted vs rejected matches reference counts.
        let (fx_lib, fx_scans) = fixture(30.0);
        let fx_cfg = SearchSeedConfig::default();
        let fx_idx = idx_for(&fx_lib, &fx_cfg);
        let (_, wide_b, w_b) = search_with_widening(
            &fx_lib,
            Some(&fx_idx),
            &fx_scans,
            &fx_cfg,
            true,
            false,
            None,
        );
        assert!(wide_b.is_some() && w_b.as_ref().is_some_and(|w| w.adopted));
        let (fx_lib_r, fx_scans_r) = fixture(100.0);
        let fx_idx_r = idx_for(&fx_lib_r, &fx_cfg);
        let (_, wide_r, w_r) = search_with_widening(
            &fx_lib_r,
            Some(&fx_idx_r),
            &fx_scans_r,
            &fx_cfg,
            true,
            false,
            None,
        );
        assert!(wide_r.is_none() && w_r.as_ref().is_some_and(|w| !w.adopted));

        // (c) Base DeepLC succeeds, wide DeepLC fails on newly added peptidoform, base is kept.
        let lib_c = make_lib(51);
        let cfg_c = SearchSeedConfig {
            rt_prior: SeedRtPrior::Soft,
            rt_prior_from_default: true,
            rt_prior_n_start: 10,
            widen_tol_below: 50,
            fdr_seed: 0.05,
            ..Default::default()
        };
        let calls_c = Cell::new(0);
        let irt_c = SeedRowIrt::new(Box::new(CountingPred {
            calls: &calls_c,
            fail_on: Some(2),
        }));
        let (mut eval_c, wide_c, w_c) = finish_with_widening(
            make_best(50, 8.0),
            &lib_c,
            &cfg_c,
            true,
            true,
            Some(&irt_c),
            |_| Ok(make_best(51, 8.0)),
        )
        .unwrap();
        assert_eq!(calls_c.get(), 2);
        assert!(wide_c.is_none() && w_c.is_some_and(|w| !w.adopted));
        assert!(eval_c.prior_report.is_some());
        assert!(irt_c.failure().is_some());

        // Explicit prior refuses the failure.
        let cfg_explicit = SearchSeedConfig {
            rt_prior_from_default: false,
            ..cfg_c.clone()
        };
        let mut skip_exp = None;
        let err = finalize_seed_eval(&mut eval_c, Some(&irt_c), &cfg_explicit, &mut skip_exp)
            .unwrap_err();
        assert!(format!("{err:#}").contains("DeepLC"), "{err:#}");

        // Default prior falls back cleanly to plain q and clears prior_score / prior_report.
        let mut skip_def = None;
        finalize_seed_eval(&mut eval_c, Some(&irt_c), &cfg_c, &mut skip_def).unwrap();
        assert!(skip_def
            .as_deref()
            .is_some_and(|s| s.contains("simulated wide DeepLC failure")));
        assert!(eval_c.prior_score.is_none() && eval_c.prior_report.is_none());
        let plain_q = target_decoy_q_by(eval_c.rows.len(), |i| {
            (eval_c.rows[i].1.score, eval_c.is_dec[i])
        });
        assert_eq!(
            eval_c.q.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            plain_q.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            eval_c.confident,
            count_targets_at_q(&plain_q, &eval_c.is_dec, cfg_c.fdr_seed)
        );
    }
}

#[cfg(test)]
mod rt_prior_tests {
    use super::{rt_prior, run_hashed, SearchSeedParams, SeedLibrary, SeedLibraryKey};
    use crate::fdr::{count_targets_at_q, target_decoy_q_split};
    use crate::index::{Candidate, Library};
    use crate::matchers::fragindex::FragIndex;
    use mumdia_core::config::{SearchSeedConfig, SeedRtPrior};
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};
    use mumdia_io::table::TableFile;

    /// A deterministic uniform in [0, 1).
    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    /// 400 real targets on `rt = 60 + 30 iRT` (noise +-10 s) scoring 11-17, and 400 decoys
    /// plus 400 false targets at random retention times scoring 8-15.5: the plain q crosses
    /// 1% where the random matches begin, near a score of 15.5.
    fn table() -> (Vec<f64>, Vec<bool>, Vec<f64>, Vec<f64>) {
        let mut st = 7u64;
        let (mut score, mut dec, mut rt, mut irt) = (vec![], vec![], vec![], vec![]);
        for i in 0..1200 {
            let x = 100.0 * lcg(&mut st);
            irt.push(x);
            if i < 400 {
                rt.push(60.0 + 30.0 * x + 20.0 * (lcg(&mut st) - 0.5));
                score.push(11.0 + 6.0 * lcg(&mut st));
            } else {
                rt.push(3060.0 * lcg(&mut st));
                score.push(8.0 + 7.5 * lcg(&mut st));
            }
            dec.push(i >= 800);
        }
        (score, dec, rt, irt)
    }

    fn cfg(mode: SeedRtPrior) -> SearchSeedConfig {
        SearchSeedConfig {
            rt_prior: mode,
            ..Default::default()
        }
    }

    #[test]
    fn decoys_at_random_retention_times_lose_rank_and_q_recovers() {
        let (score, dec, rt, irt) = table();
        let q0 = target_decoy_q_split(&score, &dec);
        let before = count_targets_at_q(&q0, &dec, 0.01);
        assert!(
            before < 200,
            "the fixture must start on the cliff ({before})"
        );
        for mode in [SeedRtPrior::Filter, SeedRtPrior::Soft] {
            let (q, s, r) = rt_prior(&score, &dec, &rt, &irt, q0.clone(), &cfg(mode));
            let after = count_targets_at_q(&q, &dec, 0.01);
            assert!(r.get("skipped").is_none(), "{mode:?}: {r}");
            assert_eq!(r["targets_after"], after);
            assert!(r.get("reverted").is_none());
            assert!(
                after >= 350 && after > 2 * before,
                "{mode:?}: {before} -> {after}"
            );
            // What passes is the real targets, not the random ones.
            let real = (0..400).filter(|&i| q[i] <= 0.01).count();
            assert!(
                real as f64 >= 0.97 * after as f64,
                "{mode:?}: {real} of {after}"
            );
            assert!(
                r["off_curve_decoys"].as_u64().unwrap() > 350,
                "{mode:?}: {r}"
            );
            // Every refit runs while the fit set holds n_start targets, whether or not it
            // raises a count, and the kept fit is the earliest with the largest T1 + T2 + T5.
            let fits = r["iterations"].as_array().unwrap();
            assert_eq!(fits.len(), 4, "{mode:?}: {r}");
            let sum = |f: &serde_json::Value| {
                ["t1", "t2", "t5"]
                    .iter()
                    .map(|k| f[k].as_u64().unwrap())
                    .sum::<u64>()
            };
            let top = fits.iter().map(sum).max().unwrap();
            let kept = fits.iter().position(|f| sum(f) == top).unwrap();
            assert_eq!(r["kept_fit"], kept, "{mode:?}: {r}");
            assert_eq!(fits[kept]["t1"], after, "{mode:?}: {r}");
            match mode {
                // Only `soft` rewrites the score, only downward, and q follows it.
                SeedRtPrior::Soft => {
                    let s = s.unwrap();
                    assert!(s.iter().zip(&score).all(|(a, b)| a <= b));
                    assert_eq!(q, target_decoy_q_split(&s, &dec));
                }
                _ => {
                    assert!(s.is_none());
                    assert!(q.iter().filter(|v| **v == 1.0).count() > 700);
                }
            }
        }
    }

    #[test]
    fn a_degenerate_fit_is_a_no_op_with_a_reason() {
        let (score, dec, rt, irt) = table();
        let q0 = target_decoy_q_split(&score, &dec);
        for mode in [SeedRtPrior::Filter, SeedRtPrior::Soft] {
            let c = cfg(mode);
            // No spread in iRT (every row the same prediction).
            let flat = vec![3.0; irt.len()];
            let (q, s, r) = rt_prior(&score, &dec, &rt, &flat, q0.clone(), &c);
            assert_eq!((q, s.is_none()), (q0.clone(), true));
            assert!(r["skipped"].as_str().unwrap().contains("no spread"), "{r}");
            // Fewer usable rows than n_start (iRT missing almost everywhere).
            let sparse: Vec<f64> = (0..irt.len())
                .map(|i| if i < 10 { irt[i] } else { f64::NAN })
                .collect();
            let (q, s, r) = rt_prior(&score, &dec, &rt, &sparse, q0.clone(), &c);
            assert_eq!((q, s.is_none()), (q0.clone(), true));
            assert!(r["skipped"].as_str().unwrap().contains("rt_prior_n_start"));
        }
        // `soft` without any spread in the decoy scores has no unit for its penalty.
        let tied: Vec<f64> = (0..score.len())
            .map(|i| if dec[i] { 9.0 } else { score[i] })
            .collect();
        let qt = target_decoy_q_split(&tied, &dec);
        let (q, s, r) = rt_prior(&tied, &dec, &rt, &irt, qt.clone(), &cfg(SeedRtPrior::Soft));
        assert_eq!((q, s.is_none()), (qt, true));
        assert!(r["skipped"].as_str().unwrap().contains("decoy scores"));
    }

    /// The best-scoring targets elute off the curve the first fit learns, so the prior can
    /// only lose here. There is no fallback: the losing ranking is written, and the report
    /// shows the plain ranking's counts beside it.
    #[test]
    fn a_prior_that_ends_below_the_plain_ranking_is_still_written() {
        let mut st = 11u64;
        let (mut score, mut dec, mut rt, mut irt) = (vec![], vec![], vec![], vec![]);
        for i in 0..600 {
            let x = 100.0 * lcg(&mut st);
            irt.push(x);
            let d = i >= 40 && i % 20 == 0;
            dec.push(d);
            if i < 40 {
                // The top 40: targets on a clean curve.
                rt.push(30.0 * x + lcg(&mut st));
                score.push(20.0 + lcg(&mut st));
            } else if d {
                rt.push(30.0 * x + lcg(&mut st));
                score.push(5.0 + lcg(&mut st));
            } else {
                rt.push(3000.0 * lcg(&mut st));
                score.push(10.0 + lcg(&mut st));
            }
        }
        let q0 = target_decoy_q_split(&score, &dec);
        let before = count_targets_at_q(&q0, &dec, 0.01);
        assert!(before > 100, "{before}");
        let mut c = cfg(SeedRtPrior::Filter);
        c.rt_prior_max_iter = 0;
        let (q, s, r) = rt_prior(&score, &dec, &rt, &irt, q0.clone(), &c);
        let after = count_targets_at_q(&q, &dec, 0.01);
        assert!(after < before, "{r}");
        assert_eq!(r["targets_after"], after);
        assert!(r["demoted_baseline_targets"].as_u64().unwrap() > 0, "{r}");
        assert_eq!(r["plain_t1_t2_t5"][0], before, "{r}");
        assert!(s.is_none() && q != q0);
        assert!(r.get("reverted").is_none());
    }

    /// 60 candidates (every third a decoy) with six fragments, one scan each, all at iRT 0.
    fn stage_fixture() -> (Library, Vec<Ms2Scan>) {
        let (mut frag_mz, mut frag_int, mut frag_name_id, mut cs) =
            (vec![], vec![], vec![], vec![]);
        let frags =
            |i: usize| -> Vec<f64> { (0..6).map(|k| 200.0 + (i * 6 + k) as f64 * 1.37).collect() };
        for i in 0..60usize {
            let start = frag_mz.len();
            for mz in frags(i) {
                frag_mz.push(mz as f32);
                frag_int.push(1.0);
                frag_name_id.push(0u16);
            }
            cs.push(Candidate {
                candidate_id: i as u32,
                base_peptide_id: i as u32,
                peptidoform: format!("PEP{i}"),
                charge: 2,
                precursor_mz: 400.0 + i as f64 * 0.5,
                predicted_irt: 0.0,
                is_decoy: i % 3 == 0,
                protein: "P".into(),
                frag_start: start,
                n_frag: 6,
            });
        }
        let lib =
            Library::from_candidates(cs, frag_mz, frag_int, frag_name_id, vec!["f".to_string()]);
        let window = IsolationWindow {
            target_mz: 415.0,
            lower_mz: 390.0,
            upper_mz: 440.0,
            im_lower: None,
            im_upper: None,
        };
        let scans = (0..60usize)
            .map(|i| Ms2Scan {
                scan_index: i as u32,
                rt_seconds: 10.0 * i as f64,
                window,
                peaks: frags(i)
                    .into_iter()
                    .enumerate()
                    .map(|(k, mz)| Peak {
                        mz: mz as f32,
                        intensity: (100 + 37 * i + k) as f32,
                    })
                    .collect(),
                im: None,
            })
            .collect();
        (lib, scans)
    }

    /// The table path and report the stage writes for `cfg`, without the tolerance retry
    /// (the fixture has fewer than 50 targets).
    fn stage(cfg: &SearchSeedConfig, tag: &str) -> (String, serde_json::Value) {
        stage_on(cfg, tag, false).unwrap()
    }

    /// [`stage`], on a library whose report names the native model's iRT when `native`.
    fn stage_on(
        cfg: &SearchSeedConfig,
        tag: &str,
        native: bool,
    ) -> anyhow::Result<(String, serde_json::Value)> {
        let cfg = &SearchSeedConfig {
            widen_tol_below: 0,
            ..cfg.clone()
        };
        let (lib, scans) = stage_fixture();
        let fidx = FragIndex::build_mz_only(&lib, cfg.fragment_tol_ppm);
        let dir =
            std::env::temp_dir().join(format!("mumdia_seed_rt_prior_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let lib_p = if native {
            let lib_p = dir.join("lib_p.parquet").to_string_lossy().to_string();
            let identity = format!("{} (placeholder)", crate::predict::NATIVE_RT);
            mumdia_io::json::write_json(
                &format!("{lib_p}.report.json"),
                &serde_json::json!({ "model_identity": identity }),
            )
            .unwrap();
            lib_p
        } else {
            "lib_p.parquet".to_string()
        };
        let shared = SeedLibrary {
            lib,
            fidx: Some(fidx),
            key: SeedLibraryKey {
                precursors: lib_p.clone(),
                fragments: "lib_f.parquet".into(),
                fragment_offset: None,
                precursor_span: None,
                fragindex: true,
                fragment_ordinals: false,
                tol_bits: cfg.fragment_tol_ppm.to_bits(),
                bucket_size: 64,
            },
        };
        let out = dir.join("seed.parquet").to_string_lossy().to_string();
        let w = run_hashed(SearchSeedParams {
            ms2: "unused_ms2.parquet",
            library_precursors: &lib_p,
            library_fragments: "lib_f.parquet",
            out: &out,
            cfg,
            bucket_size: 64,
            fragment_offset: None,
            precursor_span: None,
            ms2_scans: Some(&scans),
            emit_calibrants: false,
            observed_im_q: None,
            anchor_ladder: None,
            library: Some(&shared),
        })?;
        let report: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out}.report.json")).unwrap();
        assert_eq!(report["content_hash"], w.content_hash);
        Ok((out, report))
    }

    /// On a library with a native or placeholder iRT the prior needs DeepLC for the seed's
    /// rows. Without an interpreter, or when the worker fails, an explicit prior is an error
    /// and the diaPASEF default a no-op that writes the plain table and says why.
    #[test]
    fn a_placeholder_irt_without_deeplc_fails_an_explicit_prior_and_skips_the_default() {
        let (_, off) = stage_on(&SearchSeedConfig::default(), "native_off", true).unwrap();
        assert!(off["params"].get("rt_prior").is_none());
        let explicit = cfg(SeedRtPrior::Soft);
        let e = stage_on(&explicit, "native_explicit", true).unwrap_err();
        assert!(
            format!("{e:#}").contains("predict_frag.deeplc_python"),
            "{e:#}"
        );
        let default = SearchSeedConfig {
            rt_prior_from_default: true,
            ..explicit.clone()
        };
        let (_, r) = stage_on(&default, "native_default", true).unwrap();
        assert_eq!(r["content_hash"], off["content_hash"]);
        assert_eq!(r["params"]["rt_prior"]["irt_source"], "none", "{r}");
        // An interpreter that cannot run: the worker call fails.
        let broken = |from_default| SearchSeedConfig {
            rt_prior_from_default: from_default,
            rt_prior_deeplc: Some((
                "/definitely/not/a/python".to_string(),
                "scripts".to_string(),
            )),
            ..explicit.clone()
        };
        let e = stage_on(&broken(false), "native_broken_explicit", true).unwrap_err();
        assert!(format!("{e:#}").contains("DeepLC"), "{e:#}");
        let (_, r) = stage_on(&broken(true), "native_broken_default", true).unwrap();
        assert_eq!(r["content_hash"], off["content_hash"]);
        let block = &r["params"]["rt_prior"];
        assert!(block["skipped"].as_str().unwrap().contains("DeepLC"), "{r}");
        assert_eq!(block["irt_source"], "none");
    }

    /// The seed rows' peptidoforms go to DeepLC once each, sorted, targets and decoys alike;
    /// a second set (the tolerance retry) asks only for the new ones; each row reads its
    /// peptidoform's value; a failed call is kept and stops further calls.
    #[test]
    fn seed_row_irt_predicts_each_peptidoform_once_in_sorted_order() {
        use super::{Best, BestMap, IrtPredictor, SeedRowIrt};
        use std::cell::RefCell;

        struct RecordingPred<'a> {
            calls: &'a RefCell<Vec<Vec<String>>>,
        }
        impl IrtPredictor for RecordingPred<'_> {
            fn predict<'b>(
                &self,
                n: usize,
                pep_at: &(dyn Fn(usize) -> &'b str + 'b),
            ) -> anyhow::Result<Vec<f32>> {
                let batch: Vec<String> = (0..n).map(|i| pep_at(i).to_string()).collect();
                let out = batch
                    .iter()
                    .map(|s| s.len() as f32 + s.as_bytes()[3] as f32)
                    .collect();
                self.calls.borrow_mut().push(batch);
                Ok(out)
            }
        }
        struct FailingPred;
        impl IrtPredictor for FailingPred {
            fn predict<'b>(
                &self,
                _n: usize,
                _pep_at: &(dyn Fn(usize) -> &'b str + 'b),
            ) -> anyhow::Result<Vec<f32>> {
                anyhow::bail!("no worker")
            }
        }

        let peps = ["PEPB", "PEPA", "PEPB", "PEPC", "PEPA"];
        let cs: Vec<Candidate> = peps
            .iter()
            .enumerate()
            .map(|(i, p)| Candidate {
                candidate_id: i as u32,
                base_peptide_id: i as u32,
                peptidoform: p.to_string(),
                charge: 2 + (i % 2) as i32,
                precursor_mz: 400.0 + i as f64,
                predicted_irt: 0.0,
                is_decoy: i == 1,
                protein: "P".into(),
                frag_start: 0,
                n_frag: 0,
            })
            .collect();
        let lib = Library::from_candidates(cs, vec![], vec![], vec![], vec!["f".to_string()]);
        let best = |ids: &[u32]| -> BestMap {
            ids.iter()
                .map(|&c| {
                    let b = Best {
                        score: 1.0,
                        rt: 0.0,
                        matched: 4,
                        scan_index: 0,
                    };
                    (c, b)
                })
                .collect()
        };
        let calls: RefCell<Vec<Vec<String>>> = RefCell::new(vec![]);
        let irt = SeedRowIrt::new(Box::new(RecordingPred { calls: &calls }));
        assert!(irt.fill(&best(&[0, 1, 2, 4]), &lib));
        assert!(irt.fill(&best(&[0, 1, 2, 3, 4]), &lib));
        assert_eq!(
            *calls.borrow(),
            [vec!["PEPA".to_string(), "PEPB".into()], vec!["PEPC".into()]]
        );
        assert_eq!(irt.len(), 3);
        assert_eq!(irt.of_in("PEPA", &lib), 4.0 + b'A' as f64);
        assert_eq!(irt.of_in("PEPC", &lib), 4.0 + b'C' as f64);
        assert!(irt.of_in("PEPZ", &lib).is_nan());
        assert!(irt.failure().is_none());
        let failing = SeedRowIrt::new(Box::new(FailingPred));
        assert!(!failing.fill(&best(&[0]), &lib));
        assert!(!failing.fill(&best(&[0]), &lib));
        assert_eq!(failing.failure().as_deref(), Some("no worker"));
    }

    #[test]
    fn seed_row_irt_incremental_merge_and_parallel_lookup() {
        use super::{Best, IrtPredictor, SeedRowIrt};
        use std::cell::RefCell;

        struct RecordingPred<'a> {
            calls: &'a RefCell<Vec<Vec<String>>>,
        }
        impl IrtPredictor for RecordingPred<'_> {
            fn predict<'b>(
                &self,
                n: usize,
                pep_at: &(dyn Fn(usize) -> &'b str + 'b),
            ) -> anyhow::Result<Vec<f32>> {
                let batch: Vec<String> = (0..n).map(|i| pep_at(i).to_string()).collect();
                let out = batch.iter().map(|s| s.as_bytes()[3] as f32).collect();
                self.calls.borrow_mut().push(batch);
                Ok(out)
            }
        }

        let peps = [
            "PEPM", "PEPF", "PEPM", "PEPA", "PEPI", "PEPT", "PEPB", "PEPG", "PEPQ", "PEPZ", "PEPF",
            "PEPX",
        ];
        let cs: Vec<Candidate> = peps
            .iter()
            .enumerate()
            .map(|(i, p)| Candidate {
                candidate_id: i as u32,
                base_peptide_id: i as u32,
                peptidoform: p.to_string(),
                charge: 2 + (i % 3) as i32,
                precursor_mz: 400.0 + i as f64,
                predicted_irt: 0.0,
                is_decoy: false,
                protein: "P".into(),
                frag_start: 0,
                n_frag: 0,
            })
            .collect();
        let lib = Library::from_candidates(cs, vec![], vec![], vec![], vec!["f".into()]);
        let calls: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
        let irt = SeedRowIrt::new(Box::new(RecordingPred { calls: &calls }));

        assert!(irt.fill_cids([0, 1, 2, 10], &lib));
        assert!(irt.fill_cids([3, 4, 0, 5, 2], &lib));
        assert!(irt.fill_cids([6, 7, 8, 9, 1, 3, 5], &lib));
        assert_eq!(
            *calls.borrow(),
            vec![
                vec!["PEPF".to_string(), "PEPM".into()],
                vec!["PEPA".to_string(), "PEPI".into(), "PEPT".into()],
                vec![
                    "PEPB".to_string(),
                    "PEPG".into(),
                    "PEPQ".into(),
                    "PEPZ".into()
                ],
            ]
        );
        assert_eq!(irt.len(), 9);

        let dummy = Best {
            score: 1.0,
            rt: 0.0,
            matched: 3,
            scan_index: 0,
        };
        let rows: Vec<(u32, Best)> = (0..peps.len() as u32).map(|c| (c, dummy)).collect();
        let looked = irt.lookup_rows(&rows, &lib);
        for (i, &val) in looked.iter().enumerate() {
            if i == 11 {
                assert!(val.is_nan(), "unpredicted PEPX must map to NaN");
            } else {
                let want = peps[i].as_bytes()[3] as f64;
                assert_eq!(val.to_bits(), want.to_bits(), "row {i} ({})", peps[i]);
            }
        }
    }

    #[test]
    fn median_select_matches_stats_median_bit_for_bit() {
        use super::median_select;

        for len in 0..=65usize {
            let mut st = 12345u64 ^ len as u64;
            let base: Vec<f64> = (0..len)
                .map(|i| match i % 11 {
                    0 if len > 3 => -0.0,
                    1 if len > 3 => 0.0,
                    2 if len > 5 => f64::NAN,
                    3 if len > 7 => f64::INFINITY,
                    4 if len > 7 => f64::NEG_INFINITY,
                    5 => 42.0,
                    _ => lcg(&mut st) * 100.0 - 50.0,
                })
                .collect();
            let mut a = base.clone();
            let mut b = base;
            assert_eq!(
                median_select(&mut a).to_bits(),
                crate::stats::median(&mut b).to_bits(),
                "len {len}"
            );
        }
        // Signed-zero and NaN-payload edge cases.
        for vals in [
            vec![],
            vec![-0.0],
            vec![0.0],
            vec![-0.0, 0.0],
            vec![0.0, -0.0],
            vec![-0.0, -0.0, 0.0, 0.0],
            vec![f64::NEG_INFINITY, f64::INFINITY],
            vec![f64::NAN, 1.0, 2.0],
            vec![f64::from_bits(0x7ff8_0000_0000_0001), -f64::NAN, 0.0],
        ] {
            let mut a = vals.clone();
            let mut b = vals;
            assert_eq!(
                median_select(&mut a).to_bits(),
                crate::stats::median(&mut b).to_bits()
            );
        }
    }

    #[test]
    fn rt_prior_optimized_matches_serial_reference_bit_for_bit() {
        use super::{
            cut_counts, PriorCols, PriorFit, RT_PRIOR_MAX_FIT_ROWS, RT_PRIOR_ROBUST_ITERS,
            RT_PRIOR_SPAN,
        };
        use crate::calibrate::Loess;
        use crate::fdr::target_decoy_q_by;
        use serde_json::json;

        fn prior_fit_ref(
            fit: &[usize],
            cols: PriorCols,
            decoy_sd: f64,
            cfg: &SearchSeedConfig,
        ) -> Result<PriorFit, &'static str> {
            let (score, is_dec, rt, irt) = cols;
            let stride = fit.len().div_ceil(RT_PRIOR_MAX_FIT_ROWS).max(1);
            let xs: Vec<f64> = fit.iter().step_by(stride).map(|&i| irt[i]).collect();
            let ys: Vec<f64> = fit.iter().step_by(stride).map(|&i| rt[i]).collect();
            let spread = |v: &[f64]| {
                v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                    - v.iter().copied().fold(f64::INFINITY, f64::min)
            };
            if !(spread(&xs) > 0.0 && spread(&ys) > 0.0) {
                return Err("the fit rows have no spread in predicted iRT or observed RT");
            }
            let curve = Loess::fit_robust(&xs, &ys, RT_PRIOR_SPAN, 200, RT_PRIOR_ROBUST_ITERS);
            let mut abs: Vec<f64> = xs
                .iter()
                .zip(&ys)
                .map(|(x, y)| (y - curve.predict(*x)).abs())
                .collect();
            let s = crate::stats::median(&mut abs);
            if !(s.is_finite() && s > 0.0) {
                return Err("the median absolute residual of the fit is zero");
            }
            let n = score.len();
            let res: Vec<f64> = (0..n)
                .map(|i| (rt[i] - curve.predict(irt[i])).abs() / s)
                .collect();
            let soft = cfg.rt_prior == SeedRtPrior::Soft;
            let edge = if soft { cfg.rt_prior_c } else { cfg.rt_prior_k };
            let off = |i: usize| res[i] > edge;
            let (q, new_score) = if soft {
                let pen: Vec<f64> = (0..n)
                    .map(|i| {
                        if off(i) {
                            score[i] - cfg.rt_prior_lambda * decoy_sd * (res[i] - edge)
                        } else {
                            score[i]
                        }
                    })
                    .collect();
                (target_decoy_q_split(&pen, is_dec), Some(pen))
            } else {
                let kept: Vec<usize> = (0..n).filter(|&i| !off(i)).collect();
                let qk = target_decoy_q_by(kept.len(), |j| (score[kept[j]], is_dec[kept[j]]));
                let mut q = vec![1.0; n];
                for (j, &i) in kept.iter().enumerate() {
                    q[i] = qk[j];
                }
                (q, None)
            };
            let off_decoys = (0..n).filter(|&i| off(i) && is_dec[i]).count();
            let off_all = (0..n).filter(|&i| off(i)).count();
            Ok(PriorFit {
                fit_rows: fit.len(),
                s,
                w: edge * s,
                t: cut_counts(&q, is_dec),
                off_targets: off_all - off_decoys,
                off_decoys,
                q,
                score: new_score,
            })
        }

        fn rt_prior_ref(
            score: &[f64],
            is_dec: &[bool],
            rt: &[f64],
            irt: &[f64],
            q0: Vec<f64>,
            cfg: &SearchSeedConfig,
        ) -> (Vec<f64>, Option<Vec<f64>>, serde_json::Value) {
            let n_start = cfg.rt_prior_n_start;
            let soft = cfg.rt_prior == SeedRtPrior::Soft;
            let plain = cut_counts(&q0, is_dec);
            let mut report = if soft {
                json!({ "mode": "soft", "lambda": cfg.rt_prior_lambda, "c": cfg.rt_prior_c })
            } else {
                json!({ "mode": "filter", "k": cfg.rt_prior_k })
            };
            report["n_start"] = json!(n_start);
            report["q_fit"] = json!(cfg.rt_prior_q_fit);
            report["max_iter"] = json!(cfg.rt_prior_max_iter);
            report["targets_before"] = json!(count_targets_at_q(&q0, is_dec, cfg.fdr_seed));
            report["plain_t1_t2_t5"] = json!(plain);
            let skip = |mut report: serde_json::Value, why: &str| {
                report["skipped"] = json!(why);
                (q0.clone(), None, report)
            };
            let mut decoy_scores: Vec<f64> = (0..score.len())
                .filter(|&i| is_dec[i] && score[i].is_finite())
                .map(|i| score[i])
                .collect();
            let centre = crate::stats::median(&mut decoy_scores);
            let mut dev: Vec<f64> = decoy_scores.iter().map(|v| (v - centre).abs()).collect();
            let decoy_sd = 1.4826 * crate::stats::median(&mut dev);
            if soft {
                if !(decoy_sd.is_finite() && decoy_sd > 0.0) {
                    return skip(
                        report,
                        "the decoy scores have no spread to scale the penalty by",
                    );
                }
                report["decoy_sd"] = json!(decoy_sd);
            }
            let usable = |i: usize| score[i].is_finite() && rt[i].is_finite() && irt[i].is_finite();
            let mut order: Vec<usize> = (0..score.len()).filter(|&i| usable(i)).collect();
            if order.len() < n_start {
                return skip(
                    report,
                    "fewer usable seed rows than search_seed.rt_prior_n_start",
                );
            }
            order.sort_by(|&a, &b| {
                crate::stats::cmp_desc_nan_last_f64(score[a], score[b]).then(a.cmp(&b))
            });
            order.truncate(n_start);
            let fit = |rows: &[usize]| prior_fit_ref(rows, (score, is_dec, rt, irt), decoy_sd, cfg);
            let mut fits = match fit(&order) {
                Ok(f) => vec![f],
                Err(why) => return skip(report, why),
            };
            while fits.len() <= cfg.rt_prior_max_iter {
                let last = &fits[fits.len() - 1];
                let rows: Vec<usize> = (0..score.len())
                    .filter(|&i| !is_dec[i] && last.q[i] <= cfg.rt_prior_q_fit && usable(i))
                    .collect();
                if rows.len() < n_start {
                    break;
                }
                let Ok(next) = fit(&rows) else { break };
                fits.push(next);
            }
            let sum = |f: &PriorFit| f.t.iter().sum::<usize>();
            let kept =
                (0..fits.len()).fold(0, |k, i| if sum(&fits[i]) > sum(&fits[k]) { i } else { k });
            report["iterations"] = json!(fits.iter().map(PriorFit::to_json).collect::<Vec<_>>());
            report["kept_fit"] = json!(kept);
            let best = fits.swap_remove(kept);
            report["targets_after"] = json!(count_targets_at_q(&best.q, is_dec, cfg.fdr_seed));
            report["w_s"] = json!(best.w);
            report["off_curve_targets"] = json!(best.off_targets);
            report["off_curve_decoys"] = json!(best.off_decoys);
            report["demoted_baseline_targets"] = json!((0..score.len())
                .filter(|&i| !is_dec[i] && q0[i] <= cfg.fdr_seed && best.q[i] > cfg.fdr_seed)
                .count());
            (best.q, best.score, report)
        }

        let assert_same = |label: &str,
                           score: &[f64],
                           dec: &[bool],
                           rt: &[f64],
                           irt: &[f64],
                           c: &SearchSeedConfig| {
            let q0 = target_decoy_q_split(score, dec);
            let (gq, gs, gr) = rt_prior(score, dec, rt, irt, q0.clone(), c);
            let (wq, ws, wr) = rt_prior_ref(score, dec, rt, irt, q0, c);
            assert_eq!(
                gq.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                wq.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: q mismatch"
            );
            assert_eq!(
                gs.map(|v| v.into_iter().map(f64::to_bits).collect::<Vec<_>>()),
                ws.map(|v| v.into_iter().map(f64::to_bits).collect::<Vec<_>>()),
                "{label}: score mismatch"
            );
            assert_eq!(gr, wr, "{label}: report mismatch");
        };

        // Case 1: standard fixture with max_iter in [0, 3] and n_start = 0.
        let (score, dec, rt, irt) = table();
        for mode in [SeedRtPrior::Filter, SeedRtPrior::Soft] {
            for max_iter in [0, 3] {
                let c = SearchSeedConfig {
                    rt_prior: mode,
                    rt_prior_max_iter: max_iter,
                    ..Default::default()
                };
                assert_same(
                    &format!("base_{mode:?}_it{max_iter}"),
                    &score,
                    &dec,
                    &rt,
                    &irt,
                    &c,
                );
            }
            let c0 = SearchSeedConfig {
                rt_prior: mode,
                rt_prior_n_start: 0,
                ..Default::default()
            };
            assert_same(&format!("nstart0_{mode:?}"), &score, &dec, &rt, &irt, &c0);
        }

        // Case 2: heavy ties, -0.0 / +0.0, NaN, and ±inf values.
        let mut st = 99u64;
        let (mut ts, mut td, mut tr, mut ti) = (vec![], vec![], vec![], vec![]);
        for i in 0..800usize {
            let s = match i % 23 {
                0 => -0.0,
                1 => 0.0,
                2 => f64::NAN,
                3 => f64::INFINITY,
                4 => f64::NEG_INFINITY,
                5..=8 => 12.0,
                _ => ((i * 13) % 7) as f64 - 3.0,
            };
            let x = if i % 29 == 0 {
                f64::NAN
            } else if i % 31 == 0 {
                f64::INFINITY
            } else {
                100.0 * lcg(&mut st)
            };
            let r = if i % 37 == 0 {
                f64::NAN
            } else {
                60.0 + 30.0 * x + 15.0 * (lcg(&mut st) - 0.5)
            };
            ts.push(s);
            td.push(i % 4 == 0);
            tr.push(r);
            ti.push(x);
        }
        for mode in [SeedRtPrior::Filter, SeedRtPrior::Soft] {
            let c = SearchSeedConfig {
                rt_prior: mode,
                rt_prior_n_start: 25,
                rt_prior_max_iter: 3,
                ..Default::default()
            };
            assert_same(&format!("edges_{mode:?}"), &ts, &td, &tr, &ti, &c);
        }

        // Case 3: > PREDICT_CHUNK (16_384) rows to exercise multi-chunk parallel prior_fit.
        let mut st = 2025u64;
        let n_big = 17_000usize;
        let mut bs = Vec::with_capacity(n_big);
        let mut bd = Vec::with_capacity(n_big);
        let mut br = Vec::with_capacity(n_big);
        let mut bi = Vec::with_capacity(n_big);
        for i in 0..n_big {
            let x = 100.0 * lcg(&mut st);
            bi.push(x);
            if i < 4000 {
                br.push(60.0 + 30.0 * x + 18.0 * (lcg(&mut st) - 0.5));
                bs.push(11.0 + 6.0 * lcg(&mut st));
                bd.push(false);
            } else {
                br.push(3060.0 * lcg(&mut st));
                bs.push(8.0 + 7.5 * lcg(&mut st));
                bd.push(i % 2 == 0);
            }
        }
        for mode in [SeedRtPrior::Filter, SeedRtPrior::Soft] {
            let c = SearchSeedConfig {
                rt_prior: mode,
                rt_prior_max_iter: 1,
                ..Default::default()
            };
            assert_same(&format!("big_{mode:?}"), &bs, &bd, &br, &bi, &c);
        }
    }

    /// Off, the stage writes what it wrote before the key existed: no report block, and the
    /// q of the plain kernel. A prior that cannot fit (every iRT 0) is a no-op: the same
    /// table bytes, and only the report block naming why.
    #[test]
    fn off_and_a_no_op_prior_write_the_plain_seed_table() {
        let (off_path, off) = stage(&SearchSeedConfig::default(), "off");
        let t = TableFile::open(&off_path).unwrap();
        let score = t.f64("score").unwrap();
        let dec: Vec<bool> = t
            .str("label")
            .unwrap()
            .iter()
            .map(|l| l == "decoy")
            .collect();
        assert!(score.len() >= 30, "the fixture must reach n_start");
        assert_eq!(
            t.f64("spectrum_q").unwrap(),
            target_decoy_q_split(&score, &dec)
        );
        let mut keys: Vec<String> = off["params"].as_object().unwrap().keys().cloned().collect();
        keys.sort();
        assert_eq!(
            keys,
            [
                "fdr_seed",
                "fragment_tol_ppm",
                "min_matched_peaks",
                "report_psms",
                "top_n_peaks"
            ]
        );
        for mode in [SeedRtPrior::Filter, SeedRtPrior::Soft] {
            let (_, on) = stage(&cfg(mode), &format!("{mode:?}"));
            assert_eq!(on["content_hash"], off["content_hash"], "{mode:?}");
            assert!(
                on["params"]["rt_prior"]["skipped"]
                    .as_str()
                    .unwrap()
                    .contains("no spread"),
                "{on}"
            );
        }
    }
}

#[cfg(test)]
mod streaming_and_local_tests {
    use super::{
        build_batch_plan_from_groups, build_batch_plan_source, merge_group_partials,
        probe_with_global_fragindex, probe_with_global_fragindex_pooled, probe_with_local_waves,
        run_hashed, run_impl, run_returning_run, run_returning_scans, run_with_ms2_run,
        search_best_in_memory, search_in_memory_with_widening, search_streaming,
        search_streaming_keep_fidx, select_peaks, Best, BestMap, LocalPlan, Ms2Input, Ms2Source,
        ReturnMs2, SearchSeedParams, SeedLibrary, StreamSearchOpts, StreamTuning, Widening,
        WorkerGlobalScratch,
    };
    use crate::index::{Candidate, Library};
    use crate::matchers::fragindex::{FragIndex, SeedScratch};
    use crate::spectra::{Ms2Catalog, Ms2Run};
    use mumdia_core::config::{MatcherKind, SearchSeedConfig};
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak, WindowKey};
    use mumdia_io::table::{write_table_hashed, Col};
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};

    type BestBits = Vec<(u32, u64, u64, u32, u32)>;

    fn best_bits(m: &BestMap) -> BestBits {
        let mut v: BestBits = m
            .iter()
            .map(|(&c, b)| {
                (
                    c,
                    b.score.to_bits(),
                    b.rt.to_bits(),
                    b.matched,
                    b.scan_index,
                )
            })
            .collect();
        v.sort_unstable();
        v
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("mumdia_seed_ei09_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn frag_mzs(cid: usize) -> Vec<f64> {
        (0..6)
            .map(|k| 200.0 + (cid * 6 + k) as f64 * 1.37)
            .collect()
    }

    fn build_mem_library(n_cand: usize, window_span: impl Fn(usize) -> f64) -> Library {
        let mut frag_mz = Vec::new();
        let mut frag_int = Vec::new();
        let mut frag_name_id: Vec<u16> = Vec::new();
        let mut cs = Vec::new();
        for i in 0..n_cand {
            let start = frag_mz.len();
            let frags = frag_mzs(i);
            for mz in &frags {
                frag_mz.push(*mz as f32);
                frag_int.push(1.0);
                frag_name_id.push(0);
            }
            cs.push(Candidate {
                candidate_id: i as u32,
                base_peptide_id: i as u32,
                peptidoform: format!("PEPTIDE{i}"),
                charge: 2,
                precursor_mz: window_span(i),
                predicted_irt: (i % 50) as f32,
                is_decoy: i % 3 == 0,
                protein: format!("P{}", i % 7),
                frag_start: start,
                n_frag: frags.len(),
            });
        }
        Library::from_candidates(cs, frag_mz, frag_int, frag_name_id, vec!["y1".to_string()])
    }

    fn write_library_parquet(dir: &Path, lib: &Library) -> (String, String) {
        let prec_path = dir
            .join("lib_precursors.parquet")
            .to_string_lossy()
            .to_string();
        let frag_path = dir
            .join("lib_fragments.parquet")
            .to_string_lossy()
            .to_string();
        let n = lib.n_candidates();
        let prec_cols = vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::U32("peptidoform_id".into(), (0..n as u32).collect()),
            Col::U32(
                "base_peptide_id".into(),
                (0..n).map(|i| lib.base_peptide_id[i]).collect(),
            ),
            Col::Str(
                "peptidoform".into(),
                (0..n)
                    .map(|i| lib.peptidoform(i as u32).to_string())
                    .collect(),
            ),
            Col::I32("charge".into(), (0..n).map(|i| lib.charge[i]).collect()),
            Col::F64(
                "precursor_mz".into(),
                (0..n).map(|i| lib.prec_mz[i]).collect(),
            ),
            Col::F32(
                "predicted_irt".into(),
                (0..n).map(|i| lib.predicted_irt[i]).collect(),
            ),
            Col::Str(
                "protein".into(),
                (0..n).map(|i| lib.protein(i as u32).to_string()).collect(),
            ),
            Col::Str(
                "label".into(),
                (0..n)
                    .map(|i| if lib.is_decoy[i] { "decoy" } else { "target" }.to_string())
                    .collect(),
            ),
        ];
        write_table_hashed(&prec_path, prec_cols).unwrap();

        let mut f_cid = Vec::new();
        let mut f_mz = Vec::new();
        let mut f_int = Vec::new();
        let mut f_name = Vec::new();
        for c in 0..n as u32 {
            for (k, &mz) in lib.cand_frag_mz(c).iter().enumerate() {
                f_cid.push(c);
                f_mz.push(mz as f64);
                f_int.push(1.0_f32 + k as f32 * 0.1);
                f_name.push(format!("y{}", k + 1));
            }
        }
        let frag_cols = vec![
            Col::U32("candidate_id".into(), f_cid),
            Col::F64("mz".into(), f_mz),
            Col::F32("predicted_intensity".into(), f_int),
            Col::Str("name".into(), f_name),
        ];
        write_table_hashed(&frag_path, frag_cols).unwrap();
        (prec_path, frag_path)
    }

    struct RawScanSpec {
        scan_index: u32,
        rt_seconds: f64,
        window: IsolationWindow,
        mz: Option<Vec<f32>>,
        intensity: Option<Vec<f32>>,
        im: Option<Vec<f32>>,
    }

    fn write_ms2_parquet(path: &str, specs: &[RawScanSpec], with_im: bool, row_group: usize) {
        use arrow::array::{
            Float32Array, Float32Builder, Float64Array, LargeListBuilder, UInt32Array,
        };
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;
        use parquet::arrow::ArrowWriter;
        use parquet::file::properties::WriterProperties;

        let list_field = Arc::new(Field::new_list_field(DataType::Float32, true));
        let lt = DataType::LargeList(list_field);
        let mut fields = vec![
            Field::new("scan_index", DataType::UInt32, false),
            Field::new("rt_seconds", DataType::Float64, false),
            Field::new("window_lower", DataType::Float64, false),
            Field::new("window_upper", DataType::Float64, false),
            Field::new("window_target", DataType::Float64, false),
            Field::new("mz", lt.clone(), true),
            Field::new("intensity", lt.clone(), true),
        ];
        if with_im {
            fields.push(Field::new("window_im_lower", DataType::Float32, true));
            fields.push(Field::new("window_im_upper", DataType::Float32, true));
            fields.push(Field::new("im", lt, true));
        }
        let schema = Arc::new(Schema::new(fields));
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(row_group.max(1)))
            .set_data_page_row_count_limit(16)
            .set_write_batch_size(16)
            .build();
        let mut writer = ArrowWriter::try_new(
            std::fs::File::create(path).unwrap(),
            schema.clone(),
            Some(props),
        )
        .unwrap();

        if specs.is_empty() {
            writer.write(&RecordBatch::new_empty(schema)).unwrap();
            writer.close().unwrap();
            return;
        }

        for chunk in specs.chunks(row_group.max(1)) {
            let mut mz_b = LargeListBuilder::new(Float32Builder::new());
            let mut int_b = LargeListBuilder::new(Float32Builder::new());
            let mut im_b = LargeListBuilder::new(Float32Builder::new());
            for s in chunk {
                match &s.mz {
                    Some(v) => {
                        mz_b.values().append_slice(v);
                        mz_b.append(true);
                    }
                    None => mz_b.append(false),
                }
                match &s.intensity {
                    Some(v) => {
                        int_b.values().append_slice(v);
                        int_b.append(true);
                    }
                    None => int_b.append(false),
                }
                if with_im {
                    match &s.im {
                        Some(v) => {
                            im_b.values().append_slice(v);
                            im_b.append(true);
                        }
                        None => im_b.append(false),
                    }
                }
            }
            let mut cols: Vec<arrow::array::ArrayRef> = vec![
                Arc::new(UInt32Array::from(
                    chunk.iter().map(|s| s.scan_index).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    chunk.iter().map(|s| s.rt_seconds).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    chunk.iter().map(|s| s.window.lower_mz).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    chunk.iter().map(|s| s.window.upper_mz).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    chunk.iter().map(|s| s.window.target_mz).collect::<Vec<_>>(),
                )),
                Arc::new(mz_b.finish()),
                Arc::new(int_b.finish()),
            ];
            if with_im {
                cols.push(Arc::new(Float32Array::from(
                    chunk.iter().map(|s| s.window.im_lower).collect::<Vec<_>>(),
                )));
                cols.push(Arc::new(Float32Array::from(
                    chunk.iter().map(|s| s.window.im_upper).collect::<Vec<_>>(),
                )));
                cols.push(Arc::new(im_b.finish()));
            }
            writer
                .write(&RecordBatch::try_new(schema.clone(), cols).unwrap())
                .unwrap();
        }
        writer.close().unwrap();
    }

    fn make_specs(
        n_cand: usize,
        n_scans: usize,
        with_im: bool,
        ppm_shift: f64,
    ) -> Vec<RawScanSpec> {
        let mut specs = Vec::with_capacity(n_scans);
        for s in 0..n_scans {
            let win_group = s % 3;
            let (lo, hi, target) = match win_group {
                0 => (390.0, 445.0, 417.5),
                1 => (440.0, 495.0, 467.5),
                _ => (490.0, 560.0, 525.0),
            };
            let (im_lo, im_hi) = if with_im {
                let slot = (s / 3) % 2;
                if slot == 0 {
                    (Some(0.75_f32), Some(0.95_f32))
                } else {
                    (Some(0.90_f32), Some(1.15_f32))
                }
            } else {
                (None, None)
            };
            let window = IsolationWindow {
                target_mz: target,
                lower_mz: lo,
                upper_mz: hi,
                im_lower: im_lo,
                im_upper: im_hi,
            };
            // Deliberately out-of-order RTs with ties; scan_index stays ascending with file row.
            let rt_seconds = ((s * 37) % 19) as f64 * 1.5;
            if s % 29 == 4 {
                specs.push(RawScanSpec {
                    scan_index: s as u32,
                    rt_seconds,
                    window,
                    mz: None,
                    intensity: None,
                    im: with_im.then(Vec::new),
                });
                continue;
            }
            let c0 = (s * 7) % n_cand;
            let c1 = (c0 + 3) % n_cand;
            let mut peaks: Vec<(f32, f32, f32)> = Vec::new();
            for (rank, c) in [c0, c1].into_iter().enumerate() {
                for (k, mz) in frag_mzs(c).into_iter().enumerate() {
                    let shifted = (mz * (1.0 + ppm_shift * 1e-6)) as f32;
                    let inten = (200 + (s % 13) * 15 + rank * 11 + k * 7) as f32;
                    let imv = if im_lo.is_some_and(|v| v < 0.85) {
                        0.84_f32 + k as f32 * 0.01
                    } else {
                        1.02_f32 + k as f32 * 0.01
                    };
                    peaks.push((shifted, inten, imv));
                    // Duplicate m/z on one fragment so count_fragments_once diverges from plain.
                    if k == 1 && s % 2 == 0 {
                        peaks.push((shifted, inten * 0.5, imv + 0.02));
                    }
                }
            }
            peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mz = peaks.iter().map(|p| p.0).collect();
            let intensity = peaks.iter().map(|p| p.1).collect();
            let im = with_im.then(|| peaks.iter().map(|p| p.2).collect());
            specs.push(RawScanSpec {
                scan_index: s as u32,
                rt_seconds,
                window,
                mz: Some(mz),
                intensity: Some(intensity),
                im,
            });
        }
        specs
    }

    /// Every candidate matches all its fragments at the same summed intensity, so the
    /// hyperscore cannot tell targets from decoys; only the targets' intensities follow the
    /// prediction. `search_seed.rescore` finds them, streamed and in memory alike, leaves
    /// `score` unchanged, and is absent from the report when off.
    #[test]
    fn rescoring_the_seed_separates_what_the_hyperscore_ties() {
        let dir = temp_dir("rescore");
        let lib = build_mem_library(600, |i| 500.0 + i as f64 * 0.01);
        let (prec, frag) = write_library_parquet(&dir, &lib);
        let window = IsolationWindow {
            lower_mz: 495.0,
            upper_mz: 510.0,
            target_mz: 502.5,
            im_lower: None,
            im_upper: None,
        };
        let specs: Vec<RawScanSpec> = (0..600)
            .map(|c| {
                let shape: Vec<f32> = (0..6)
                    .map(|k| match lib.is_decoy[c] {
                        false => 1.0 + k as f32 * 0.1,
                        true if k == c % 6 => 5.0,
                        true => 0.5,
                    })
                    .collect();
                let total: f32 = shape.iter().sum();
                RawScanSpec {
                    scan_index: c as u32,
                    rt_seconds: c as f64,
                    window,
                    mz: Some(frag_mzs(c).iter().map(|&m| m as f32).collect()),
                    intensity: Some(shape.iter().map(|v| v / total * 1000.0).collect()),
                    im: None,
                }
            })
            .collect();
        let ms2 = dir.join("ms2.parquet").to_string_lossy().to_string();
        write_ms2_parquet(&ms2, &specs, false, 64);
        let scans = crate::spectra::load_ms2(&ms2).unwrap();
        let off = SearchSeedConfig {
            widen_tol_below: 0,
            ..Default::default()
        };
        let on = SearchSeedConfig {
            rescore: true,
            ..off.clone()
        };
        let go = |tag: &str, cfg: &SearchSeedConfig, lent: Option<&[Ms2Scan]>| {
            let out = dir
                .join(format!("{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            super::run(params(
                &ms2, &prec, &frag, &out, cfg, lent, false, None, None,
            ))
            .unwrap();
            out
        };
        let (plain, streamed, lent) = (
            go("off", &off, None),
            go("stream", &on, None),
            go("lent", &on, Some(&scans)),
        );
        assert_artifacts_identical(&streamed, &lent, false);
        assert!(read_report_without_elapsed(&plain)["params"]
            .get("rescore")
            .is_none());
        let r = &read_report_without_elapsed(&streamed)["params"]["rescore"];
        assert_eq!(r["adopted"], true, "{r}");
        assert_eq!(r["ion_mobility"], false, "{r}");
        assert!(r["targets_before"].as_u64().unwrap() < 50, "{r}");
        assert!(r["targets_after"].as_u64().unwrap() > 350, "{r}");
        let score = |p: &str| {
            let t = mumdia_io::table::TableFile::open(p).unwrap();
            t.f64("score").unwrap()
        };
        assert_eq!(score(&plain), score(&streamed));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn read_report_without_elapsed(out: &str) -> serde_json::Value {
        let mut v: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out}.report.json")).unwrap();
        if let Some(obj) = v.as_object_mut() {
            obj.remove("elapsed_ms");
        }
        v
    }

    fn assert_artifacts_identical(a: &str, b: &str, check_calibrants: bool) {
        assert_eq!(
            std::fs::read(a).unwrap(),
            std::fs::read(b).unwrap(),
            "seed.parquet bytes differ: {a} vs {b}"
        );
        assert_eq!(
            std::fs::read(format!("{a}.masscal.json")).unwrap(),
            std::fs::read(format!("{b}.masscal.json")).unwrap(),
            "masscal.json bytes differ: {a} vs {b}"
        );
        if check_calibrants {
            assert_eq!(
                std::fs::read(crate::masscal::calibrants_path(a)).unwrap(),
                std::fs::read(crate::masscal::calibrants_path(b)).unwrap(),
                "masscal.parquet bytes differ: {a} vs {b}"
            );
        }
        assert_eq!(
            read_report_without_elapsed(a),
            read_report_without_elapsed(b),
            "report.json (excluding elapsed_ms) differs: {a} vs {b}"
        );
    }

    fn assert_seed_4d_matches_f32_ref(
        a_f32: &str,
        b_q16: &str,
        ms2_path: &str,
        check_calibrants: bool,
    ) {
        use mumdia_io::table::TableFile;
        assert_eq!(
            std::fs::read(format!("{a_f32}.masscal.json")).unwrap(),
            std::fs::read(format!("{b_q16}.masscal.json")).unwrap(),
            "masscal.json bytes differ: {a_f32} vs {b_q16}"
        );
        if check_calibrants {
            assert_eq!(
                std::fs::read(crate::masscal::calibrants_path(a_f32)).unwrap(),
                std::fs::read(crate::masscal::calibrants_path(b_q16)).unwrap(),
                "masscal.parquet bytes differ: {a_f32} vs {b_q16}"
            );
        }
        let mut ra = read_report_without_elapsed(a_f32);
        let mut rb = read_report_without_elapsed(b_q16);
        if let Some(o) = ra.as_object_mut() {
            o.remove("content_hash");
        }
        if let Some(o) = rb.as_object_mut() {
            o.remove("content_hash");
        }
        assert_eq!(
            ra, rb,
            "report.json (excl elapsed_ms, content_hash) differs"
        );

        let cat = Ms2Catalog::open(ms2_path).unwrap();
        let tol = cat.im_codec().step() as f64 * 0.5 + 1e-6;
        let ta = TableFile::open(a_f32).unwrap();
        let tb = TableFile::open(b_q16).unwrap();
        assert_eq!(ta.schema.fields(), tb.schema.fields());
        assert_eq!(ta.nrows, tb.nrows);
        assert_eq!(
            ta.u32("candidate_id").unwrap(),
            tb.u32("candidate_id").unwrap()
        );
        assert_eq!(
            ta.str("peptidoform").unwrap(),
            tb.str("peptidoform").unwrap()
        );
        assert_eq!(ta.i32("charge").unwrap(), tb.i32("charge").unwrap());
        assert_eq!(
            ta.f64("precursor_mz")
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>(),
            tb.f64("precursor_mz")
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            ta.u32("base_peptide_id").unwrap(),
            tb.u32("base_peptide_id").unwrap()
        );
        assert_eq!(ta.str("protein").unwrap(), tb.str("protein").unwrap());
        assert_eq!(ta.str("label").unwrap(), tb.str("label").unwrap());
        assert_eq!(
            ta.f64("score")
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>(),
            tb.f64("score")
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            ta.f64("spectrum_q")
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>(),
            tb.f64("spectrum_q")
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            ta.f64("observed_rt")
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>(),
            tb.f64("observed_rt")
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            ta.f32("predicted_irt")
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            tb.f32("predicted_irt")
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            ta.i32("matched_peaks").unwrap(),
            tb.i32("matched_peaks").unwrap()
        );
        assert_eq!(ta.u32("scan_index").unwrap(), tb.u32("scan_index").unwrap());
        let ima = ta.opt_f64("observed_im").unwrap();
        let imb = tb.opt_f64("observed_im").unwrap();
        for (i, (x, y)) in ima.into_iter().zip(imb).enumerate() {
            match (x, y) {
                (None, None) => {}
                (Some(xv), Some(yv)) if xv.is_nan() && yv.is_nan() => {}
                (Some(xv), Some(yv)) => {
                    assert!(
                        (xv - yv).abs() <= tol,
                        "row {i} observed_im: {xv} vs {yv} (tol {tol})"
                    );
                }
                (x, y) => panic!("row {i} observed_im presence mismatch: {x:?} vs {y:?}"),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn params<'a>(
        ms2: &'a str,
        prec: &'a str,
        frag: &'a str,
        out: &'a str,
        cfg: &'a SearchSeedConfig,
        ms2_scans: Option<&'a [Ms2Scan]>,
        emit_calibrants: bool,
        observed_im_q: Option<f64>,
        library: Option<&'a SeedLibrary>,
    ) -> SearchSeedParams<'a> {
        SearchSeedParams {
            ms2,
            library_precursors: prec,
            library_fragments: frag,
            out,
            cfg,
            bucket_size: 16,
            fragment_offset: None,
            precursor_span: None,
            ms2_scans,
            emit_calibrants,
            observed_im_q,
            anchor_ladder: None,
            library,
        }
    }

    fn legacy_seed_global(idx: &FragIndex, scans: &[Ms2Scan], cfg: &SearchSeedConfig) -> BestMap {
        let mut groups: BTreeMap<WindowKey, Vec<usize>> = BTreeMap::new();
        for (si, scan) in scans.iter().enumerate() {
            groups.entry(scan.window.key()).or_default().push(si);
        }
        let group_vec: Vec<Vec<usize>> = groups.into_values().collect();
        let group_windows: Vec<(f64, f64)> = group_vec
            .iter()
            .filter_map(|ids| ids.first())
            .map(|&si| (scans[si].window.lower_mz, scans[si].window.upper_mz))
            .collect();
        let ranges: Vec<(u32, u32)> = group_windows
            .iter()
            .map(|&(lo, hi)| idx.candidate_range(lo, hi))
            .collect();
        let plan = build_batch_plan_from_groups(group_vec, group_windows, ranges, 64, 2);
        let mut partials = Vec::new();
        for &(g, a, b) in &plan.tasks {
            let (lo, hi) = plan.ranges[g];
            let mut scratch = SeedScratch::with_min_count(1, cfg.min_matched_peaks);
            let mut local: BestMap = BestMap::default();
            for &si in &plan.group_vec[g][a..b] {
                let scan = &scans[si];
                let peak_idx = select_peaks(scan, cfg.top_n_peaks);
                let peaks: Vec<(f64, f32)> = peak_idx
                    .iter()
                    .map(|&pi| (scan.peaks[pi].mz as f64, scan.peaks[pi].intensity))
                    .collect();
                if cfg.count_fragments_once {
                    scratch.accumulate_count_once(idx, &peaks, lo, hi);
                } else {
                    scratch.accumulate(idx, &peaks, lo, hi);
                }
                let mut scored: Vec<(u32, f64, u32)> = scratch
                    .qualified()
                    .iter()
                    .map(|&cid| {
                        (
                            cid,
                            super::hyperscore(scratch.count(cid), scratch.obs_sum(cid)),
                            scratch.count(cid),
                        )
                    })
                    .collect();
                scored.sort_by(|x, y| {
                    crate::stats::cmp_desc_nan_last_f64(x.1, y.1).then(x.0.cmp(&y.0))
                });
                scored.truncate(cfg.report_psms);
                for (cid, score, matched) in scored {
                    let e = local.entry(cid).or_insert(Best {
                        score: f64::NEG_INFINITY,
                        rt: 0.0,
                        matched: 0,
                        scan_index: 0,
                    });
                    if score > e.score {
                        *e = Best {
                            score,
                            rt: scan.rt_seconds,
                            matched,
                            scan_index: scan.scan_index,
                        };
                    }
                }
            }
            partials.push((g, local));
        }
        merge_group_partials(partials)
    }

    #[test]
    fn local_index_and_window_narrow_match_legacy_global_seed_bit_for_bit() {
        let lib = build_mem_library(120, |i| 400.0 + i as f64 * 1.25);
        // Two overlapping m/z windows split across two IM slots each (deduplicated to 2
        // shared LocalIndex slots) plus one tiny window (Direct slot with 1 task).
        let specs = [
            (400.0, 460.0, Some(0.75_f32), Some(0.95_f32), 60usize),
            (400.0, 460.0, Some(0.90_f32), Some(1.15_f32), 60usize),
            (450.0, 520.0, Some(0.75_f32), Some(0.95_f32), 60usize),
            (450.0, 520.0, Some(0.90_f32), Some(1.15_f32), 60usize),
            (520.0, 560.0, None, None, 2usize),
        ];
        let mut scans = Vec::new();
        let mut next_si = 0u32;
        for (gi, &(lo, hi, im_lo, im_hi, count)) in specs.iter().enumerate() {
            let window = IsolationWindow {
                target_mz: (lo + hi) * 0.5,
                lower_mz: lo,
                upper_mz: hi,
                im_lower: im_lo,
                im_upper: im_hi,
            };
            for k in 0..count {
                let c0 = (k * 5 + gi) % 120;
                let mut peaks: Vec<Peak> = frag_mzs(c0)
                    .into_iter()
                    .enumerate()
                    .map(|(j, mz)| Peak {
                        mz: mz as f32,
                        intensity: (100 + (k % 7) * 10 + j) as f32,
                    })
                    .collect();
                // Duplicate peak at one fragment m/z so count_fragments_once is exercised.
                peaks.push(Peak {
                    mz: peaks[0].mz,
                    intensity: peaks[0].intensity * 0.75,
                });
                if k == 0 && gi == 0 {
                    peaks.push(Peak {
                        mz: f32::NAN,
                        intensity: 50.0,
                    });
                    peaks.push(Peak {
                        mz: 420.0,
                        intensity: f32::NAN,
                    });
                }
                scans.push(Ms2Scan {
                    scan_index: next_si,
                    rt_seconds: (k / 2) as f64 * 2.0,
                    window,
                    peaks,
                    im: None,
                });
                next_si += 1;
            }
        }
        scans.sort_by(|a, b| a.rt_seconds.total_cmp(&b.rt_seconds));

        for count_once in [false, true] {
            let cfg = SearchSeedConfig {
                min_matched_peaks: 3,
                count_fragments_once: count_once,
                ..Default::default()
            };
            let idx = if count_once {
                FragIndex::build_mz_only_with_ordinals(&lib, cfg.fragment_tol_ppm)
            } else {
                FragIndex::build_mz_only(&lib, cfg.fragment_tol_ppm)
            };
            let want = best_bits(&legacy_seed_global(&idx, &scans, &cfg));
            assert!(
                !want.is_empty(),
                "fixture must emit PSMs (count_once={count_once})"
            );
            let plan = build_batch_plan_source(Ms2Source::Scans(&scans), &lib, 64, 2);
            let local_plan = LocalPlan::build(&lib, &plan.ranges);
            assert!(local_plan.unique_slots.len() < plan.ranges.len());
            assert!(local_plan.eligible(&lib));

            let got_win = best_bits(&probe_with_global_fragindex(
                &idx,
                &plan,
                Ms2Source::Scans(&scans),
                &cfg,
            ));
            let got_local_all = best_bits(&probe_with_local_waves(
                &lib,
                &plan,
                &local_plan,
                Ms2Source::Scans(&scans),
                &cfg,
                usize::MAX,
            ));
            let got_local_waves = best_bits(&probe_with_local_waves(
                &lib,
                &plan,
                &local_plan,
                Ms2Source::Scans(&scans),
                &cfg,
                1,
            ));
            assert_eq!(
                got_win, want,
                "WindowNarrow diverged (count_once={count_once})"
            );
            assert_eq!(
                got_local_all, want,
                "LocalIndex single-wave diverged (count_once={count_once})"
            );
            assert_eq!(
                got_local_waves, want,
                "LocalIndex multi-wave diverged (count_once={count_once})"
            );
        }
    }

    #[test]
    fn streaming_ms2_run_and_lent_scans_produce_byte_identical_artifacts_3d_and_4d() {
        let dir = temp_dir("byte_id");
        let lib = build_mem_library(120, |i| 395.0 + i as f64 * 1.3);
        let (prec, frag) = write_library_parquet(&dir, &lib);

        for with_im in [false, true] {
            let tag = if with_im { "4d" } else { "3d" };
            let ms2 = dir
                .join(format!("ms2_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            let specs = make_specs(120, 160, with_im, 2.0);
            write_ms2_parquet(&ms2, &specs, with_im, 24);
            let cfg = SearchSeedConfig {
                min_matched_peaks: 3,
                widen_tol_below: 0,
                ..Default::default()
            };
            let obs_q = with_im.then_some(0.5);

            let out_ret_scans = dir
                .join(format!("ret_scans_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            let (_, scans) = run_returning_scans(params(
                &ms2,
                &prec,
                &frag,
                &out_ret_scans,
                &cfg,
                None,
                true,
                obs_q,
                None,
            ))
            .unwrap();
            let scans = scans.expect("returning_scans returns decoded Vec<Ms2Scan>");

            let out_lent_scans = dir
                .join(format!("lent_scans_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_hashed(params(
                &ms2,
                &prec,
                &frag,
                &out_lent_scans,
                &cfg,
                Some(&scans),
                true,
                obs_q,
                None,
            ))
            .unwrap();

            let out_ret_run = dir
                .join(format!("ret_run_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            let (_, owned_run) = run_returning_run(params(
                &ms2,
                &prec,
                &frag,
                &out_ret_run,
                &cfg,
                None,
                true,
                obs_q,
                None,
            ))
            .unwrap();
            let owned_run = owned_run.expect("returning_run returns decoded Ms2Run");

            let out_lent_run = dir
                .join(format!("lent_run_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_with_ms2_run(
                params(
                    &ms2,
                    &prec,
                    &frag,
                    &out_lent_run,
                    &cfg,
                    None,
                    true,
                    obs_q,
                    None,
                ),
                &owned_run,
            )
            .unwrap();

            let out_stream = dir
                .join(format!("stream_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_hashed(params(
                &ms2,
                &prec,
                &frag,
                &out_stream,
                &cfg,
                None,
                true,
                obs_q,
                None,
            ))
            .unwrap();

            let shared = SeedLibrary::load(&prec, &frag, None, None, &cfg, 16, &[]).unwrap();
            assert!(shared.resident_bytes() > 0);
            let out_shared = dir
                .join(format!("shared_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_hashed(params(
                &ms2,
                &prec,
                &frag,
                &out_shared,
                &cfg,
                None,
                true,
                obs_q,
                Some(&shared),
            ))
            .unwrap();

            assert_artifacts_identical(&out_ret_scans, &out_lent_scans, true);
            for other in [&out_lent_run, &out_stream, &out_shared] {
                assert_artifacts_identical(&out_ret_run, other, true);
            }
            if with_im {
                assert_seed_4d_matches_f32_ref(&out_ret_scans, &out_ret_run, &ms2, true);
            } else {
                assert_artifacts_identical(&out_ret_scans, &out_ret_run, true);
            }

            // Refuse when both ms2_scans and ms2_run are non-empty.
            let out_bad = dir
                .join(format!("bad_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            let err = run_with_ms2_run(
                params(
                    &ms2,
                    &prec,
                    &frag,
                    &out_bad,
                    &cfg,
                    Some(&scans),
                    false,
                    None,
                    None,
                ),
                &owned_run,
            )
            .unwrap_err();
            assert!(format!("{err:#}").contains("both ms2_scans and ms2_run"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_super_batch_and_pass2_chunk_boundaries_are_bit_invariant() {
        let dir = temp_dir("boundaries");
        let lib = build_mem_library(120, |i| 395.0 + i as f64 * 1.3);
        let (prec, frag) = write_library_parquet(&dir, &lib);

        for (with_im, count_once) in [(false, false), (true, false), (true, true)] {
            let tag = format!("{}_{}", if with_im { "4d" } else { "3d" }, count_once);
            let ms2 = dir
                .join(format!("ms2_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            let specs = make_specs(120, 140, with_im, 1.5);
            write_ms2_parquet(&ms2, &specs, with_im, 19);
            let cfg = SearchSeedConfig {
                min_matched_peaks: 3,
                count_fragments_once: count_once,
                widen_tol_below: 0,
                ..Default::default()
            };
            let obs_q = with_im.then_some(1.0);

            let out_default = dir
                .join(format!("default_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_impl(
                params(
                    &ms2,
                    &prec,
                    &frag,
                    &out_default,
                    &cfg,
                    None,
                    true,
                    obs_q,
                    None,
                ),
                Ms2Input::Stream(&ms2),
                false,
                ReturnMs2::None,
                StreamTuning::DEFAULT,
            )
            .unwrap();

            // Force multi-batch streaming (global FragIndex fallback) + chunked Pass 2.
            let out_multi = dir
                .join(format!("multi_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_impl(
                params(
                    &ms2, &prec, &frag, &out_multi, &cfg, None, true, obs_q, None,
                ),
                Ms2Input::Stream(&ms2),
                false,
                ReturnMs2::None,
                StreamTuning {
                    raw_peak_budget: 128,
                    peak_budget_shared: 128,
                    peak_budget_single: 128,
                    cal_scan_chunk: 5,
                    local_wave_budget: 64,
                    ..StreamTuning::DEFAULT
                },
            )
            .unwrap();

            // Force single super-batch + multi-wave LocalIndex + chunked Pass 2.
            let out_waves = dir
                .join(format!("waves_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_impl(
                params(
                    &ms2, &prec, &frag, &out_waves, &cfg, None, true, obs_q, None,
                ),
                Ms2Input::Stream(&ms2),
                false,
                ReturnMs2::None,
                StreamTuning {
                    raw_peak_budget: 256,
                    peak_budget_shared: usize::MAX,
                    peak_budget_single: usize::MAX,
                    cal_scan_chunk: 3,
                    local_wave_budget: 1,
                    ..StreamTuning::DEFAULT
                },
            )
            .unwrap();

            assert_artifacts_identical(&out_default, &out_multi, true);
            assert_artifacts_identical(&out_default, &out_waves, true);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_widen_tol_below_and_empty_inputs_match_in_memory() {
        let dir = temp_dir("widen_empty");
        let lib = build_mem_library(300, |i| 400.0 + i as f64 * 0.5);
        let (prec, frag) = write_library_parquet(&dir, &lib);

        // 1. widen_tol_below retry (+30 ppm shift -> misses at 20 ppm, hits at 40 ppm).
        let ms2_widen = dir.join("widen.parquet").to_string_lossy().to_string();
        let w_win = IsolationWindow {
            target_mz: 475.0,
            lower_mz: 390.0,
            upper_mz: 560.0,
            im_lower: None,
            im_upper: None,
        };
        let widen_specs: Vec<RawScanSpec> = (0..300usize)
            .filter(|i| i % 3 != 0)
            .enumerate()
            .map(|(s, i)| {
                let mut pairs: Vec<(f32, f32)> = frag_mzs(i)
                    .into_iter()
                    .map(|mz| ((mz * (1.0 + 30.0e-6)) as f32, 1000.0))
                    .collect();
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                RawScanSpec {
                    scan_index: s as u32,
                    rt_seconds: s as f64,
                    window: w_win,
                    mz: Some(pairs.iter().map(|p| p.0).collect()),
                    intensity: Some(pairs.iter().map(|p| p.1).collect()),
                    im: None,
                }
            })
            .collect();
        write_ms2_parquet(&ms2_widen, &widen_specs, false, 32);
        let widen_cfg = SearchSeedConfig::default();

        let out_w_mem = dir.join("w_mem.parquet").to_string_lossy().to_string();
        let (_, w_scans) = run_returning_scans(params(
            &ms2_widen, &prec, &frag, &out_w_mem, &widen_cfg, None, false, None, None,
        ))
        .unwrap();
        let w_scans = w_scans.unwrap();
        let out_w_run = dir.join("w_run.parquet").to_string_lossy().to_string();
        let (_, w_run) = run_returning_run(params(
            &ms2_widen, &prec, &frag, &out_w_run, &widen_cfg, None, false, None, None,
        ))
        .unwrap();
        let w_run = w_run.unwrap();
        let out_w_lent_run = dir.join("w_lent_run.parquet").to_string_lossy().to_string();
        run_with_ms2_run(
            params(
                &ms2_widen,
                &prec,
                &frag,
                &out_w_lent_run,
                &widen_cfg,
                None,
                false,
                None,
                None,
            ),
            &w_run,
        )
        .unwrap();
        let out_w_stream = dir.join("w_stream.parquet").to_string_lossy().to_string();
        run_hashed(params(
            &ms2_widen,
            &prec,
            &frag,
            &out_w_stream,
            &widen_cfg,
            None,
            false,
            None,
            None,
        ))
        .unwrap();
        let out_w_multi = dir.join("w_multi.parquet").to_string_lossy().to_string();
        run_impl(
            params(
                &ms2_widen,
                &prec,
                &frag,
                &out_w_multi,
                &widen_cfg,
                None,
                false,
                None,
                None,
            ),
            Ms2Input::Stream(&ms2_widen),
            false,
            ReturnMs2::None,
            StreamTuning {
                raw_peak_budget: 512,
                peak_budget_shared: 128,
                peak_budget_single: 128,
                cal_scan_chunk: 7,
                local_wave_budget: 64,
                ..StreamTuning::DEFAULT
            },
        )
        .unwrap();
        // Empty lent slices / empty Ms2Run fall back to p.ms2 cleanly.
        let out_w_empty_lent_s = dir.join("w_empty_ls.parquet").to_string_lossy().to_string();
        run_hashed(params(
            &ms2_widen,
            &prec,
            &frag,
            &out_w_empty_lent_s,
            &widen_cfg,
            Some(&[]),
            false,
            None,
            None,
        ))
        .unwrap();
        let out_w_empty_lent_r = dir.join("w_empty_lr.parquet").to_string_lossy().to_string();
        run_with_ms2_run(
            params(
                &ms2_widen,
                &prec,
                &frag,
                &out_w_empty_lent_r,
                &widen_cfg,
                None,
                false,
                None,
                None,
            ),
            &Ms2Run::empty(),
        )
        .unwrap();
        let r_w = read_report_without_elapsed(&out_w_stream);
        assert_eq!(r_w["params"]["widen_tol"]["adopted"], true);
        assert!(!w_scans.is_empty());
        for other in [
            &out_w_run,
            &out_w_lent_run,
            &out_w_stream,
            &out_w_multi,
            &out_w_empty_lent_s,
            &out_w_empty_lent_r,
        ] {
            assert_artifacts_identical(&out_w_mem, other, false);
        }

        // 2. 0-scan files (3D and 4D schema) + all-empty-peak files (3D and 4D schema).
        let cfg = SearchSeedConfig {
            widen_tol_below: 0,
            ..Default::default()
        };
        for with_im in [false, true] {
            let tag = if with_im { "4d" } else { "3d" };
            let empty_ms2 = dir
                .join(format!("empty_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            write_ms2_parquet(&empty_ms2, &[], with_im, 8);
            let e_mem = dir
                .join(format!("e_mem_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            let (w_mem, _) = run_returning_scans(params(
                &empty_ms2, &prec, &frag, &e_mem, &cfg, None, false, None, None,
            ))
            .unwrap();
            assert_eq!(w_mem.rows, 0);
            let e_run = dir
                .join(format!("e_run_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_returning_run(params(
                &empty_ms2, &prec, &frag, &e_run, &cfg, None, false, None, None,
            ))
            .unwrap();
            let e_str = dir
                .join(format!("e_str_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_hashed(params(
                &empty_ms2, &prec, &frag, &e_str, &cfg, None, false, None, None,
            ))
            .unwrap();
            assert_artifacts_identical(&e_mem, &e_run, false);
            assert_artifacts_identical(&e_mem, &e_str, false);

            let zero_pk_specs: Vec<RawScanSpec> = (0..10usize)
                .map(|s| RawScanSpec {
                    scan_index: s as u32,
                    rt_seconds: s as f64,
                    window: IsolationWindow {
                        target_mz: 475.0,
                        lower_mz: 390.0,
                        upper_mz: 560.0,
                        im_lower: with_im.then_some(0.8_f32),
                        im_upper: with_im.then_some(1.1_f32),
                    },
                    mz: Some(Vec::new()),
                    intensity: Some(Vec::new()),
                    im: with_im.then(Vec::new),
                })
                .collect();
            let zp_ms2 = dir
                .join(format!("zp_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            write_ms2_parquet(&zp_ms2, &zero_pk_specs, with_im, 4);
            let z_mem = dir
                .join(format!("z_mem_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_returning_scans(params(
                &zp_ms2, &prec, &frag, &z_mem, &cfg, None, false, None, None,
            ))
            .unwrap();
            let z_run = dir
                .join(format!("z_run_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_returning_run(params(
                &zp_ms2, &prec, &frag, &z_run, &cfg, None, false, None, None,
            ))
            .unwrap();
            let z_str = dir
                .join(format!("z_str_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_hashed(params(
                &zp_ms2, &prec, &frag, &z_str, &cfg, None, false, None, None,
            ))
            .unwrap();
            assert_artifacts_identical(&z_mem, &z_run, false);
            assert_artifacts_identical(&z_mem, &z_str, false);
        }

        // 3. NaN m/z and NaN intensity peaks inside a scan match across streaming and lent paths.
        let mut nan_specs = make_specs(300, 12, false, 0.0);
        let s0 = &mut nan_specs[0];
        if let (Some(mz), Some(inten)) = (s0.mz.as_mut(), s0.intensity.as_mut()) {
            mz.push(999.0);
            inten.push(f32::NAN);
            mz.push(f32::NAN);
            inten.push(50.0);
        }
        let nan_ms2 = dir.join("nan.parquet").to_string_lossy().to_string();
        write_ms2_parquet(&nan_ms2, &nan_specs, false, 6);
        let n_mem = dir.join("n_mem.parquet").to_string_lossy().to_string();
        let (_, n_scans) = run_returning_scans(params(
            &nan_ms2, &prec, &frag, &n_mem, &cfg, None, false, None, None,
        ))
        .unwrap();
        let n_scans = n_scans.unwrap();
        let n_run_out = dir.join("n_run.parquet").to_string_lossy().to_string();
        let (_, n_run) = run_returning_run(params(
            &nan_ms2, &prec, &frag, &n_run_out, &cfg, None, false, None, None,
        ))
        .unwrap();
        let n_run = n_run.unwrap();
        let n_lent_s = dir.join("n_ls.parquet").to_string_lossy().to_string();
        run_hashed(params(
            &nan_ms2,
            &prec,
            &frag,
            &n_lent_s,
            &cfg,
            Some(&n_scans),
            false,
            None,
            None,
        ))
        .unwrap();
        let n_lent_r = dir.join("n_lr.parquet").to_string_lossy().to_string();
        run_with_ms2_run(
            params(
                &nan_ms2, &prec, &frag, &n_lent_r, &cfg, None, false, None, None,
            ),
            &n_run,
        )
        .unwrap();
        let n_str = dir.join("n_str.parquet").to_string_lossy().to_string();
        run_hashed(params(
            &nan_ms2, &prec, &frag, &n_str, &cfg, None, false, None, None,
        ))
        .unwrap();
        for other in [&n_run_out, &n_lent_s, &n_lent_r, &n_str] {
            assert_artifacts_identical(&n_mem, other, false);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bucketed_matcher_streaming_and_ms2_run_match_lent_scans() {
        let dir = temp_dir("bucketed");
        let lib = build_mem_library(120, |i| 395.0 + i as f64 * 1.3);
        let (prec, frag) = write_library_parquet(&dir, &lib);

        for with_im in [false, true] {
            let tag = if with_im { "4d" } else { "3d" };
            let ms2 = dir
                .join(format!("ms2_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            let specs = make_specs(120, 120, with_im, 1.0);
            write_ms2_parquet(&ms2, &specs, with_im, 17);
            let cfg = SearchSeedConfig {
                matcher: MatcherKind::Bucketed,
                min_matched_peaks: 3,
                widen_tol_below: 0,
                ..Default::default()
            };
            let obs_q = with_im.then_some(0.5);

            let out_mem = dir
                .join(format!("mem_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            let (_, scans) = run_returning_scans(params(
                &ms2, &prec, &frag, &out_mem, &cfg, None, true, obs_q, None,
            ))
            .unwrap();
            let scans = scans.unwrap();

            let out_lent_s = dir
                .join(format!("lent_s_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_hashed(params(
                &ms2,
                &prec,
                &frag,
                &out_lent_s,
                &cfg,
                Some(&scans),
                true,
                obs_q,
                None,
            ))
            .unwrap();

            let out_ret_r = dir
                .join(format!("ret_r_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            let (_, owned_run) = run_returning_run(params(
                &ms2, &prec, &frag, &out_ret_r, &cfg, None, true, obs_q, None,
            ))
            .unwrap();
            let owned_run = owned_run.unwrap();

            let out_lent_r = dir
                .join(format!("lent_r_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_with_ms2_run(
                params(
                    &ms2,
                    &prec,
                    &frag,
                    &out_lent_r,
                    &cfg,
                    None,
                    true,
                    obs_q,
                    None,
                ),
                &owned_run,
            )
            .unwrap();

            let out_stream = dir
                .join(format!("stream_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_hashed(params(
                &ms2,
                &prec,
                &frag,
                &out_stream,
                &cfg,
                None,
                true,
                obs_q,
                None,
            ))
            .unwrap();

            let out_multi = dir
                .join(format!("multi_{tag}.parquet"))
                .to_string_lossy()
                .to_string();
            run_impl(
                params(
                    &ms2, &prec, &frag, &out_multi, &cfg, None, true, obs_q, None,
                ),
                Ms2Input::Stream(&ms2),
                false,
                ReturnMs2::None,
                StreamTuning {
                    raw_peak_budget: 128,
                    peak_budget_shared: 128,
                    peak_budget_single: 128,
                    cal_scan_chunk: 5,
                    local_wave_budget: 64,
                    ..StreamTuning::DEFAULT
                },
            )
            .unwrap();

            assert_artifacts_identical(&out_mem, &out_lent_s, true);
            for other in [&out_lent_r, &out_stream, &out_multi] {
                assert_artifacts_identical(&out_ret_r, other, true);
            }
            if with_im {
                assert_seed_4d_matches_f32_ref(&out_mem, &out_ret_r, &ms2, true);
            } else {
                assert_artifacts_identical(&out_mem, &out_ret_r, true);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_fused_top_n_and_folded_probe_bit_identical_to_in_memory() {
        let dir = temp_dir("fused_folded");
        let lib = build_mem_library(120, |i| 395.0 + i as f64 * 1.4);
        let (prec, frag) = write_library_parquet(&dir, &lib);

        // Build overlapping ZT Scan-like windows where some groups are split (many scans)
        // and others are unsplit (1-2 scans), with identical-RT ties and duplicate m/z peaks.
        let mut specs = Vec::new();
        let mut next_si = 0u32;
        let defs = [
            (395.0, 445.0, Some(0.75_f32), Some(0.95_f32), 70usize),
            (415.0, 465.0, Some(0.85_f32), Some(1.05_f32), 70usize),
            (435.0, 485.0, Some(0.95_f32), Some(1.15_f32), 2usize),
            (455.0, 505.0, Some(0.75_f32), Some(0.95_f32), 1usize),
            (475.0, 525.0, Some(0.90_f32), Some(1.20_f32), 70usize),
            (495.0, 555.0, Some(0.80_f32), Some(1.10_f32), 2usize),
        ];
        for (gi, &(lo, hi, im_lo, im_hi, count)) in defs.iter().enumerate() {
            let window = IsolationWindow {
                target_mz: (lo + hi) * 0.5,
                lower_mz: lo,
                upper_mz: hi,
                im_lower: im_lo,
                im_upper: im_hi,
            };
            for k in 0..count {
                let c0 = (gi * 13 + k * 3) % 120;
                let mut peaks: Vec<(f32, f32, f32)> = frag_mzs(c0)
                    .into_iter()
                    .enumerate()
                    .map(|(j, mz)| {
                        (
                            mz as f32,
                            (180 + (k % 9) * 17 + j * 3) as f32,
                            im_lo.unwrap_or(0.9) + j as f32 * 0.015,
                        )
                    })
                    .collect();
                peaks.push((peaks[0].0, peaks[0].1 * 0.6, peaks[0].2 + 0.02));
                peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
                // Force identical-RT ties across scans (and reversed scan_index inside ties).
                let rt_seconds = ((k / 3) * 5 % 11) as f64 * 1.25;
                specs.push(RawScanSpec {
                    scan_index: next_si,
                    rt_seconds,
                    window,
                    mz: Some(peaks.iter().map(|p| p.0).collect()),
                    intensity: Some(peaks.iter().map(|p| p.1).collect()),
                    im: Some(peaks.iter().map(|p| p.2).collect()),
                });
                next_si += 1;
            }
        }
        let ms2 = dir.join("zt_like.parquet").to_string_lossy().to_string();
        write_ms2_parquet(&ms2, &specs, true, 23);

        for count_once in [false, true] {
            let cfg = SearchSeedConfig {
                min_matched_peaks: 3,
                count_fragments_once: count_once,
                widen_tol_below: 0,
                ..Default::default()
            };
            let idx = if count_once {
                FragIndex::build_mz_only_with_ordinals(&lib, cfg.fragment_tol_ppm)
            } else {
                FragIndex::build_mz_only(&lib, cfg.fragment_tol_ppm)
            };
            let shared = SeedLibrary::load(&prec, &frag, None, None, &cfg, 16, &[]).unwrap();

            // Direct in-memory reference (Ms2Run with exact same footer Q16 codec).
            let out_run = dir
                .join(format!("run_{count_once}.parquet"))
                .to_string_lossy()
                .to_string();
            let (_, owned_run) = run_returning_run(params(
                &ms2,
                &prec,
                &frag,
                &out_run,
                &cfg,
                None,
                true,
                Some(1.0),
                Some(&shared),
            ))
            .unwrap();
            let owned_run = owned_run.unwrap();

            // Verify folded probe (mix of split + unsplit groups) equals legacy global seed.
            let plan = build_batch_plan_source(Ms2Source::Run(&owned_run), &lib, 16, 4);
            let mut tasks_per_group = vec![0usize; plan.group_vec.len()];
            for &(g, _, _) in &plan.tasks {
                tasks_per_group[g] += 1;
            }
            assert!(
                tasks_per_group.contains(&1) && tasks_per_group.iter().any(|&c| c > 1),
                "plan must exercise both unsplit and split groups: {tasks_per_group:?}"
            );
            let pool: Mutex<Vec<WorkerGlobalScratch>> = Mutex::new(Vec::new());
            let got_folded = best_bits(&probe_with_global_fragindex_pooled(
                &idx,
                &plan,
                Ms2Source::Run(&owned_run),
                &cfg,
                &pool,
            ));
            let legacy_scans = owned_run.to_scans();
            let want_legacy = best_bits(&legacy_seed_global(&idx, &legacy_scans, &cfg));
            assert_eq!(
                got_folded, want_legacy,
                "folded probe mismatch count_once={count_once}"
            );

            // Verify fused multi-batch streaming (reusing scratch pool) is byte-identical.
            let out_stream = dir
                .join(format!("stream_{count_once}.parquet"))
                .to_string_lossy()
                .to_string();
            run_impl(
                params(
                    &ms2,
                    &prec,
                    &frag,
                    &out_stream,
                    &cfg,
                    None,
                    true,
                    Some(1.0),
                    Some(&shared),
                ),
                Ms2Input::Stream(&ms2),
                false,
                ReturnMs2::None,
                StreamTuning {
                    raw_peak_budget: 256,
                    peak_budget_shared: 128,
                    peak_budget_single: 128,
                    cal_scan_chunk: 5,
                    local_wave_budget: 64,
                    ..StreamTuning::DEFAULT
                },
            )
            .unwrap();
            assert_artifacts_identical(&out_run, &out_stream, true);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chunked_seed_write_matches_single_table_write_bytes_and_hash() {
        use super::{label_column, write_seed_table_chunked, SeedTableCols};

        let dir = temp_dir("chunked_write");
        let lib = build_mem_library(16, |i| 400.0 + i as f64 * 2.0);

        for n_rows in [0usize, 137, 65_536 + 137] {
            let rows: Vec<(u32, Best)> = (0..n_rows)
                .map(|i| {
                    let cid = (i % 16) as u32;
                    let b = Best {
                        score: 10.0 + (i % 29) as f64 * 0.5,
                        rt: 60.0 + (i % 101) as f64 * 1.25,
                        matched: 3 + (i % 4) as u32,
                        scan_index: i as u32,
                    };
                    (cid, b)
                })
                .collect();
            let is_dec: Vec<bool> = rows
                .iter()
                .map(|&(cid, _)| lib.is_decoy[cid as usize])
                .collect();
            let q: Vec<f64> = (0..n_rows).map(|i| (i % 100) as f64 / 100.0).collect();
            let prior_score: Vec<f64> = rows
                .iter()
                .enumerate()
                .map(|(i, &(_, b))| b.score - (i % 5) as f64 * 0.1)
                .collect();

            for (tag, has_im, all_null) in [
                ("no_im", false, false),
                ("im_mixed", true, false),
                ("im_null", true, true),
            ] {
                let obs_im: Vec<Option<f64>> = if !has_im {
                    Vec::new()
                } else if all_null {
                    vec![None; n_rows]
                } else {
                    (0..n_rows)
                        .map(|i| (i % 3 == 0).then_some(0.8 + (i % 17) as f64 * 0.01))
                        .collect()
                };
                let use_prior = (n_rows % 2 == 1).then_some(prior_score.as_slice());

                let p_chunked = dir
                    .join(format!("chunked_{n_rows}_{tag}.parquet"))
                    .to_string_lossy()
                    .to_string();
                let w_chunked = write_seed_table_chunked(
                    &p_chunked,
                    &SeedTableCols {
                        rows: &rows,
                        is_dec: &is_dec,
                        q: &q,
                        prior_score: use_prior,
                        obs_im: &obs_im,
                        has_im,
                        lib: &lib,
                    },
                )
                .unwrap();

                let mut cols = vec![
                    Col::U32(
                        "candidate_id".into(),
                        rows.iter().map(|&(c, _)| c).collect(),
                    ),
                    Col::Str(
                        "peptidoform".into(),
                        rows.iter()
                            .map(|&(c, _)| lib.cand(c).peptidoform.to_string())
                            .collect(),
                    ),
                    Col::I32(
                        "charge".into(),
                        rows.iter().map(|&(c, _)| lib.cand(c).charge).collect(),
                    ),
                    Col::F64(
                        "precursor_mz".into(),
                        rows.iter()
                            .map(|&(c, _)| lib.cand(c).precursor_mz)
                            .collect(),
                    ),
                    Col::U32(
                        "base_peptide_id".into(),
                        rows.iter()
                            .map(|&(c, _)| lib.cand(c).base_peptide_id)
                            .collect(),
                    ),
                    Col::Str(
                        "protein".into(),
                        rows.iter()
                            .map(|&(c, _)| lib.cand(c).protein.to_string())
                            .collect(),
                    ),
                    Col::Str("label".into(), label_column(&is_dec)),
                    Col::F64(
                        "score".into(),
                        rows.iter()
                            .enumerate()
                            .map(|(i, &(_, b))| use_prior.map_or(b.score, |s| s[i]))
                            .collect(),
                    ),
                    Col::F64("spectrum_q".into(), q.clone()),
                    Col::F64(
                        "observed_rt".into(),
                        rows.iter().map(|&(_, b)| b.rt).collect(),
                    ),
                    Col::F32(
                        "predicted_irt".into(),
                        rows.iter()
                            .map(|&(c, _)| lib.cand(c).predicted_irt)
                            .collect(),
                    ),
                    Col::I32(
                        "matched_peaks".into(),
                        rows.iter().map(|&(_, b)| b.matched as i32).collect(),
                    ),
                    Col::U32(
                        "scan_index".into(),
                        rows.iter().map(|&(_, b)| b.scan_index).collect(),
                    ),
                ];
                if has_im {
                    cols.push(Col::OptF64("observed_im".into(), obs_im));
                }
                let p_single = dir
                    .join(format!("single_{n_rows}_{tag}.parquet"))
                    .to_string_lossy()
                    .to_string();
                let w_single = write_table_hashed(&p_single, cols).unwrap();

                assert_eq!(w_chunked.rows, w_single.rows, "{n_rows}/{tag}");
                assert_eq!(
                    w_chunked.content_hash, w_single.content_hash,
                    "{n_rows}/{tag}"
                );
                assert_eq!(
                    std::fs::read(&p_chunked).unwrap(),
                    std::fs::read(&p_single).unwrap(),
                    "bytes differ for {n_rows}/{tag}"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ln_factorial_lut_matches_fdr_bit_for_bit() {
        use super::{ln_factorial_table, ln_factorial_with};

        let lut = ln_factorial_table();
        for n in 0..=128u32 {
            assert_eq!(
                ln_factorial_with(lut, n).to_bits(),
                crate::fdr::ln_factorial(n).to_bits(),
                "n={n}"
            );
        }
    }

    #[test]
    fn score_qualified_top_k_matches_full_sort_with_ties() {
        use super::{ln_factorial_table, score_qualified_into, truncate_top_scored, ScoredCand};

        let mut frag_mz = Vec::new();
        let mut frag_int = Vec::new();
        let mut frag_name_id = Vec::new();
        let mut cs = Vec::new();
        for i in 0..60usize {
            let start = frag_mz.len();
            let base = if i < 20 {
                200.0
            } else if i < 40 {
                300.0
            } else {
                400.0 + (i - 40) as f64 * 10.0
            };
            for k in 0..3 {
                frag_mz.push((base + k as f64) as f32);
                frag_int.push(1.0);
                frag_name_id.push(0);
            }
            cs.push(Candidate {
                candidate_id: i as u32,
                base_peptide_id: i as u32,
                peptidoform: format!("P{i}"),
                charge: 2,
                precursor_mz: 400.0 + i as f64,
                predicted_irt: 0.0,
                is_decoy: false,
                protein: "P".into(),
                frag_start: start,
                n_frag: 3,
            });
        }
        let lib = Library::from_candidates(cs, frag_mz, frag_int, frag_name_id, vec!["y1".into()]);
        let idx = FragIndex::build_mz_only(&lib, 20.0);
        let mut peaks: Vec<(f64, f32)> = Vec::new();
        for k in 0..3 {
            // NaN hyperscore group: ln(1 + (-15)) = NaN.
            peaks.push((200.0 + k as f64, -5.0));
            // Tied finite hyperscore group.
            peaks.push((300.0 + k as f64, 100.0));
        }
        for i in 0..20usize {
            let inten = if i < 10 {
                250.0 + i as f32
            } else {
                50.0 + i as f32
            };
            for k in 0..3 {
                peaks.push((400.0 + i as f64 * 10.0 + k as f64, inten));
            }
        }
        let mut scratch = SeedScratch::with_min_count(60, 3);
        scratch.accumulate(&idx, &peaks, 0, 60);
        let lut = ln_factorial_table();
        let norm = |mut v: Vec<ScoredCand>| -> Vec<(u32, u64, u32)> {
            v.sort_unstable_by_key(|x| x.0);
            v.into_iter().map(|(c, s, m)| (c, s.to_bits(), m)).collect()
        };
        let mut got = Vec::new();
        for report_psms in [0usize, 1, 5, 16, 17, 50] {
            score_qualified_into(&scratch, lut, &mut got, report_psms);
            let mut want: Vec<ScoredCand> = scratch
                .qualified()
                .iter()
                .map(|&cid| {
                    (
                        cid,
                        super::hyperscore(scratch.count(cid), scratch.obs_sum(cid)),
                        scratch.count(cid),
                    )
                })
                .collect();
            want.sort_by(|a, b| crate::stats::cmp_desc_nan_last_f64(a.1, b.1).then(a.0.cmp(&b.0)));
            want.truncate(report_psms);
            assert_eq!(norm(got.clone()), norm(want), "report_psms={report_psms}");
        }

        // Direct truncate_top_scored edge check with NaN, -0.0, +0.0, ±inf, and ties.
        let raw: Vec<ScoredCand> = (0..40u32)
            .map(|c| {
                let s = match c % 8 {
                    0 => f64::NAN,
                    1 => -0.0,
                    2 => 0.0,
                    3 => f64::INFINITY,
                    4 => f64::NEG_INFINITY,
                    _ => 5.0,
                };
                (c, s, 3)
            })
            .collect();
        for report_psms in [0usize, 1, 5, 16, 17, 50] {
            let mut g = raw.clone();
            truncate_top_scored(&mut g, report_psms);
            let mut w = raw.clone();
            w.sort_by(|a, b| crate::stats::cmp_desc_nan_last_f64(a.1, b.1).then(a.0.cmp(&b.0)));
            w.truncate(report_psms);
            assert_eq!(norm(g), norm(w), "truncate report_psms={report_psms}");
        }
    }

    #[test]
    fn parallel_tree_merge_matches_serial_merge_bit_for_bit() {
        use super::{merge_best, ChunkPartial};

        let serial_merge = |partials: Vec<ChunkPartial>| -> BestMap {
            let mut best = BestMap::default();
            let mut current: Option<ChunkPartial> = None;
            for (g, part) in partials {
                match &mut current {
                    Some((cg, acc)) if *cg == g => {
                        for (cid, b) in part {
                            match acc.get_mut(&cid) {
                                Some(e) if b.score > e.score => *e = b,
                                Some(_) => {}
                                None => {
                                    acc.insert(cid, b);
                                }
                            }
                        }
                    }
                    _ => {
                        if let Some((_, acc)) = current.take() {
                            merge_best(&mut best, acc);
                        }
                        current = Some((g, part));
                    }
                }
            }
            if let Some((_, acc)) = current {
                merge_best(&mut best, acc);
            }
            best
        };

        assert!(merge_group_partials(Vec::new()).is_empty());

        for chunks_per_group in [1usize, 2, 3, 7, 33] {
            let mut partials: Vec<ChunkPartial> = Vec::new();
            for g in 0..5usize {
                for ch in 0..chunks_per_group {
                    let mut m = BestMap::default();
                    if ch % 5 == 4 {
                        // Include empty maps to hit empty short-circuits.
                        partials.push((g, m));
                        continue;
                    }
                    // Skewed sizes so both left.len() >= right.len() and right.len() > left.len() run.
                    let n_entries = match ch % 4 {
                        0 => 1,
                        1 => 80,
                        2 => 2,
                        _ => 150,
                    };
                    for k in 0..n_entries {
                        let cid = ((k * 7 + ch * 3 + g * 11) % 160) as u32;
                        let score = ((k + g + ch) % 5) as f64;
                        let rt = if cid.is_multiple_of(3) {
                            10.0
                        } else {
                            ((g * 3 + ch + k) % 4) as f64
                        };
                        let scan_index = if cid.is_multiple_of(6) {
                            7
                        } else {
                            (g * 1000 + ch * 10 + k) as u32
                        };
                        m.insert(
                            cid,
                            Best {
                                score,
                                rt,
                                matched: 3 + (k % 3) as u32,
                                scan_index,
                            },
                        );
                    }
                    partials.push((g, m));
                }
            }
            let got = merge_group_partials(partials.clone());
            let want = serial_merge(partials);
            assert_eq!(
                best_bits(&got),
                best_bits(&want),
                "chunks_per_group={chunks_per_group}"
            );
        }
    }

    #[test]
    fn filtered_best_q_matches_unfiltered_anchor_plan() {
        use super::{anchor_max_q, collect_filtered_best_q};
        use crate::stages::rt_im_train::{plan_from_best_q, relaxed_cut};
        use mumdia_core::config::RtImTrainConfig;
        use std::collections::HashMap;

        // Build library with multi-charge duplicate pairs sharing one base_peptide_id.
        let cs: Vec<Candidate> = (0..30usize)
            .map(|i| Candidate {
                candidate_id: i as u32,
                base_peptide_id: (i / 2) as u32,
                peptidoform: format!("P{i}"),
                charge: 2 + (i % 2) as i32,
                precursor_mz: 400.0 + i as f64,
                predicted_irt: 0.0,
                is_decoy: i % 5 == 0,
                protein: "P".into(),
                frag_start: 0,
                n_frag: 0,
            })
            .collect();
        let lib = Library::from_candidates(cs, vec![], vec![], vec![], vec!["y1".into()]);
        let unfiltered = |rows: &[(u32, Best)],
                          is_dec: &[bool],
                          q_c: &[f64],
                          prior_score: Option<&[f64]>|
         -> HashMap<u32, f64> {
            let mut best_q: HashMap<u32, f64> = HashMap::new();
            for (i, &(cid, b)) in rows.iter().enumerate() {
                let sc = prior_score.map_or(b.score, |s| s[i]);
                if is_dec[i] || !q_c[i].is_finite() || !sc.is_finite() || !b.rt.is_finite() {
                    continue;
                }
                let e = best_q
                    .entry(lib.cand(cid).base_peptide_id)
                    .or_insert(f64::INFINITY);
                if q_c[i] < *e {
                    *e = q_c[i];
                }
            }
            best_q
        };

        let configs = [
            RtImTrainConfig {
                q_train: 0.01,
                anchor_q_ladder: vec![0.02, 0.05],
                min_seed_for_calibration: 4,
                relax_im_mass_anchors: true,
                ..Default::default()
            },
            RtImTrainConfig {
                q_train: f64::NAN,
                anchor_q_ladder: vec![f64::NAN, 0.03],
                min_seed_for_calibration: 3,
                relax_im_mass_anchors: true,
                ..Default::default()
            },
            RtImTrainConfig {
                q_train: f64::NAN,
                anchor_q_ladder: vec![],
                min_seed_for_calibration: 2,
                relax_im_mass_anchors: true,
                ..Default::default()
            },
            RtImTrainConfig {
                q_train: 0.01,
                anchor_q_ladder: vec![0.02, f64::INFINITY],
                min_seed_for_calibration: 10,
                relax_im_mass_anchors: true,
                ..Default::default()
            },
        ];

        // Empty inputs.
        for rt_cfg in &configs {
            let max_q = anchor_max_q(rt_cfg);
            let got = collect_filtered_best_q(&[], &[], &[], None, &lib, max_q);
            let want = unfiltered(&[], &[], &[], None);
            let pg = plan_from_best_q(&got, rt_cfg);
            let pw = plan_from_best_q(&want, rt_cfg);
            assert_eq!(
                (
                    pg.q_train.to_bits(),
                    pg.n_anchors,
                    pg.sufficient,
                    relaxed_cut(rt_cfg, &pg)
                ),
                (
                    pw.q_train.to_bits(),
                    pw.n_anchors,
                    pw.sufficient,
                    relaxed_cut(rt_cfg, &pw)
                )
            );
        }

        // Mixed boundary, NaN/inf, decoy, and multi-row duplicate cases.
        let rows: Vec<(u32, Best)> = (0..30u32)
            .map(|c| {
                (
                    c,
                    Best {
                        score: if c == 2 { f64::NAN } else { 15.0 },
                        rt: if c == 3 { f64::INFINITY } else { 100.0 },
                        matched: 4,
                        scan_index: c,
                    },
                )
            })
            .collect();
        let is_dec: Vec<bool> = (0..30).map(|i| i % 5 == 0).collect();
        let q_c = [
            0.001,
            0.005,
            0.004,
            0.004,
            0.009,
            0.01,
            0.015,
            0.02,
            0.025,
            0.03,
            0.05 - 1e-15,
            0.05,
            0.05 + 1e-15,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.019,
            0.021,
            0.049,
            0.051,
            0.002,
            0.003,
            0.011,
            0.029,
            0.031,
            0.04,
            0.1,
            0.2,
            0.008,
            0.018,
        ];
        let prior_sc: Vec<f64> = (0..30)
            .map(|i| if i == 6 { f64::NAN } else { 12.0 })
            .collect();
        for rt_cfg in &configs {
            let max_q = anchor_max_q(rt_cfg);
            for ps in [None, Some(prior_sc.as_slice())] {
                let got = collect_filtered_best_q(&rows, &is_dec, &q_c, ps, &lib, max_q);
                let want = unfiltered(&rows, &is_dec, &q_c, ps);
                let pg = plan_from_best_q(&got, rt_cfg);
                let pw = plan_from_best_q(&want, rt_cfg);
                assert_eq!(
                    (
                        pg.q_train.to_bits(),
                        pg.n_anchors,
                        pg.sufficient,
                        relaxed_cut(rt_cfg, &pg)
                    ),
                    (
                        pw.q_train.to_bits(),
                        pw.n_anchors,
                        pw.sufficient,
                        relaxed_cut(rt_cfg, &pw)
                    )
                );
            }
        }
    }

    #[test]
    fn widening_reusing_base_fragindex_is_bit_identical_to_fresh_wide_index() {
        let dir = temp_dir("widen_reuse_fidx");
        let lib = build_mem_library(300, |i| 400.0 + i as f64 * 0.5);
        let w_win = IsolationWindow {
            target_mz: 475.0,
            lower_mz: 390.0,
            upper_mz: 560.0,
            im_lower: None,
            im_upper: None,
        };
        let specs: Vec<RawScanSpec> = (0..300usize)
            .filter(|i| i % 3 != 0)
            .enumerate()
            .map(|(s, i)| {
                let mut pairs: Vec<(f32, f32)> = Vec::new();
                for mz in frag_mzs(i) {
                    pairs.push(((mz * (1.0 + 30.0e-6)) as f32, 1000.0));
                    pairs.push(((mz * (1.0 + 28.0e-6)) as f32, 500.0));
                }
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                RawScanSpec {
                    scan_index: s as u32,
                    rt_seconds: s as f64,
                    window: w_win,
                    mz: Some(pairs.iter().map(|p| p.0).collect()),
                    intensity: Some(pairs.iter().map(|p| p.1).collect()),
                    im: None,
                }
            })
            .collect();
        let scans: Vec<Ms2Scan> = specs
            .iter()
            .map(|sp| Ms2Scan {
                scan_index: sp.scan_index,
                rt_seconds: sp.rt_seconds,
                window: sp.window,
                peaks: sp
                    .mz
                    .as_ref()
                    .unwrap()
                    .iter()
                    .zip(sp.intensity.as_ref().unwrap())
                    .map(|(&mz, &intensity)| Peak { mz, intensity })
                    .collect(),
                im: None,
            })
            .collect();
        let ms2_path = dir
            .join("widen_reuse.parquet")
            .to_string_lossy()
            .to_string();
        write_ms2_parquet(&ms2_path, &specs, false, 32);

        let full_bits = |m: &BestMap| -> Vec<(u32, u64, u64, u32, u32)> {
            let mut v: Vec<_> = m
                .iter()
                .map(|(&c, b)| {
                    (
                        c,
                        b.score.to_bits(),
                        b.rt.to_bits(),
                        b.matched,
                        b.scan_index,
                    )
                })
                .collect();
            v.sort_unstable();
            v
        };
        let make_opts = |has_shared_library: bool| StreamSearchOpts {
            fragindex: true,
            has_shared_library,
            tuning: StreamTuning {
                raw_peak_budget: 512,
                peak_budget_shared: 128,
                peak_budget_single: 128,
                cal_scan_chunk: 7,
                local_wave_budget: 64,
                ..StreamTuning::DEFAULT
            },
            emit_warnings: false,
        };

        for count_fragments_once in [false, true] {
            let cfg = SearchSeedConfig {
                count_fragments_once,
                ..Default::default()
            };
            let mut wide_cfg = cfg.clone();
            wide_cfg.fragment_tol_ppm = cfg.fragment_tol_ppm * cfg.widen_tol_factor;
            let base_idx = if count_fragments_once {
                FragIndex::build_mz_only_with_ordinals(&lib, cfg.fragment_tol_ppm)
            } else {
                FragIndex::build_mz_only(&lib, cfg.fragment_tol_ppm)
            };
            let wide_idx = if count_fragments_once {
                FragIndex::build_mz_only_with_ordinals(&lib, wide_cfg.fragment_tol_ppm)
            } else {
                FragIndex::build_mz_only(&lib, wide_cfg.fragment_tol_ppm)
            };

            let (eval_reuse, got_wide_cfg, got_w) = search_in_memory_with_widening(
                &lib,
                Some(&base_idx),
                true,
                Ms2Source::Scans(&scans),
                &cfg,
                true,
                false,
                None,
                StreamTuning::DEFAULT,
            );
            let want_mem = search_best_in_memory(
                &lib,
                Some(&wide_idx),
                true,
                Ms2Source::Scans(&scans),
                &wide_cfg,
                StreamTuning::DEFAULT,
            );
            let reuse_map: BestMap = eval_reuse.rows.into_iter().collect();
            assert!(!want_mem.is_empty());
            assert_eq!(
                got_wide_cfg.as_ref().map(|c| c.fragment_tol_ppm),
                Some(40.0)
            );
            assert_eq!(
                got_w,
                Some(Widening {
                    base_tol: 20.0,
                    base_confident: 0,
                    wide_tol: 40.0,
                    wide_confident: want_mem.len(),
                    adopted: true,
                })
            );
            assert_eq!(full_bits(&reuse_map), full_bits(&want_mem));

            // Multi-batch streaming: shared base index reused at wide_tol vs fresh wide_idx.
            let (stream_reuse, _) =
                search_streaming(&lib, Some(&base_idx), &ms2_path, &wide_cfg, make_opts(true))
                    .unwrap();
            let (stream_want, _) =
                search_streaming(&lib, Some(&wide_idx), &ms2_path, &wide_cfg, make_opts(true))
                    .unwrap();
            assert_eq!(full_bits(&stream_reuse), full_bits(&stream_want));

            // Multi-batch streaming without shared index retains owned_fidx and reuses it.
            let (base_owned, _, kept_owned) =
                search_streaming_keep_fidx(&lib, None, &ms2_path, &cfg, make_opts(false), true)
                    .unwrap();
            assert!(base_owned.is_empty());
            let kept = kept_owned.expect("multi-batch streaming must retain owned_fidx");
            assert_eq!(kept.tol_ppm().to_bits(), cfg.fragment_tol_ppm.to_bits());
            let (owned_wide_reuse, _) =
                search_streaming(&lib, Some(&kept), &ms2_path, &wide_cfg, make_opts(false))
                    .unwrap();
            assert_eq!(full_bits(&owned_wide_reuse), full_bits(&stream_want));

            // A library lent without an index: narrow windows in many batches build none either.
            let mut opts = make_opts(true);
            opts.tuning.blocks_only = true;
            let (blocks, _, kept) =
                search_streaming_keep_fidx(&lib, None, &ms2_path, &wide_cfg, opts, true).unwrap();
            assert!(kept.is_none());
            assert_eq!(full_bits(&blocks), full_bits(&stream_want));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Block tunings against [`StreamTuning::DEFAULT`], which searches every fixture window
    /// whole: block sizes 1, 7 and the default, all windows or only the widest in blocks, and
    /// the selected peaks held one scan at a time or all at once.
    fn block_tunings(widest_only: usize) -> Vec<StreamTuning> {
        let mut v = Vec::new();
        // 12 scans a window: with an index, some batches go to blocks and some to the index.
        for (block_candidates, block_min_scans) in
            [((1, 1), 0), ((7, 7), 12), (super::BLOCK_CANDIDATES, 0)]
        {
            for wide_window in [0, widest_only] {
                for peak_budget_shared in [1, usize::MAX] {
                    v.push(StreamTuning {
                        wide_window,
                        block_candidates,
                        peak_budget_shared,
                        block_min_scans,
                        block_max_coverage: usize::MAX,
                        ..StreamTuning::DEFAULT
                    });
                }
            }
        }
        v
    }

    #[test]
    fn candidate_blocks_match_the_whole_window_seed_with_ties_and_overlapping_windows() {
        let mut lib = build_mem_library(120, |i| 400.0 + i as f64);
        // Every eighth candidate has the same fragments, so 5 to 15 candidates of a window tie
        // on score and the last kept rank is decided by candidate id across block edges.
        for cid in 0..120usize {
            for (k, mz) in frag_mzs(cid % 8).into_iter().enumerate() {
                lib.frag_mz[cid * 6 + k] = mz as f32;
            }
        }
        let mut scans = Vec::new();
        for s in 0..240usize {
            let (lo, hi, im) = [
                (400.0, 519.0, None),
                (400.0, 460.0, Some((0.75_f32, 0.95_f32))),
                (400.0, 460.0, Some((0.90_f32, 1.15_f32))),
                (440.0, 519.0, None),
                (500.0, 504.0, None),
                (900.0, 950.0, None),
            ][s % 6];
            let mut peaks: Vec<Peak> = Vec::new();
            for t in [s % 8, (s / 6) % 8] {
                for (j, mz) in frag_mzs(t).into_iter().enumerate() {
                    let intensity = (100 + (s % 5) * 10 + j) as f32;
                    peaks.push(Peak {
                        mz: mz as f32,
                        intensity,
                    });
                    if j < 2 {
                        // A second peak on one fragment, for count_fragments_once.
                        peaks.push(Peak {
                            mz: (mz * (1.0 + 3e-6)) as f32,
                            intensity: intensity * 0.7,
                        });
                    }
                }
            }
            scans.push(Ms2Scan {
                scan_index: s as u32,
                rt_seconds: (s / 12) as f64,
                window: IsolationWindow {
                    target_mz: (lo + hi) * 0.5,
                    lower_mz: lo,
                    upper_mz: hi,
                    im_lower: im.map(|w| w.0),
                    im_upper: im.map(|w| w.1),
                },
                peaks,
                im: None,
            });
        }
        let source = Ms2Source::Scans(&scans);
        let pools = [1usize, 8].map(|n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
        });
        for count_fragments_once in [false, true] {
            for (report_psms, min_matched_peaks) in [(5, 3), (1, 1), (20, 3), (0, 3)] {
                let cfg = SearchSeedConfig {
                    count_fragments_once,
                    report_psms,
                    min_matched_peaks,
                    ..Default::default()
                };
                let idx = if count_fragments_once {
                    FragIndex::build_mz_only_with_ordinals(&lib, cfg.fragment_tol_ppm)
                } else {
                    FragIndex::build_mz_only(&lib, cfg.fragment_tol_ppm)
                };
                let want = best_bits(&legacy_seed_global(&idx, &scans, &cfg));
                assert_eq!(want.is_empty(), report_psms == 0);
                let today =
                    search_best_in_memory(&lib, None, true, source, &cfg, StreamTuning::DEFAULT);
                assert_eq!(best_bits(&today), want);
                for tuning in block_tunings(70) {
                    for pool in &pools {
                        for shared in [None, Some(&idx)] {
                            let got = pool.install(|| {
                                search_best_in_memory(&lib, shared, true, source, &cfg, tuning)
                            });
                            assert_eq!(
                                best_bits(&got),
                                want,
                                "count_once={count_fragments_once} report_psms={report_psms} \
                                 shared={} threads={} {tuning:?}",
                                shared.is_some(),
                                pool.current_num_threads()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn candidate_blocks_write_byte_identical_artifacts_on_every_input_path_and_the_wide_retry() {
        let dir = temp_dir("blocks");
        let path = |name: String| dir.join(name).to_string_lossy().to_string();
        let lib = build_mem_library(300, |i| 395.0 + i as f64 * 0.5);
        let (prec, frag) = write_library_parquet(&dir, &lib);
        // Targets only, 30 ppm off: the 20 ppm search finds nothing and the retry is kept.
        let mut off = make_specs(300, 400, false, 30.0);
        off.retain(|s| {
            let c0 = (s.scan_index as usize * 7) % 300;
            !c0.is_multiple_of(3) && s.mz.is_some()
        });
        for s in &mut off {
            s.window.lower_mz = 390.0;
            s.window.upper_mz = 560.0;
        }
        for (tag, with_im, specs, widen) in [
            ("3d", false, make_specs(300, 160, false, 1.5), false),
            ("4d", true, make_specs(300, 160, true, 1.5), false),
            ("widen", false, off, true),
        ] {
            let ms2 = path(format!("ms2_{tag}.parquet"));
            write_ms2_parquet(&ms2, &specs, with_im, 24);
            for count_fragments_once in [false, true] {
                let cfg = SearchSeedConfig {
                    count_fragments_once,
                    widen_tol_below: if widen { 50 } else { 0 },
                    ..Default::default()
                };
                let run = |out: &str, input, ret, library, tuning| {
                    run_impl(
                        params(&ms2, &prec, &frag, out, &cfg, None, !widen, None, library),
                        input,
                        false,
                        ret,
                        tuning,
                    )
                    .unwrap()
                    .2
                };
                let want = path(format!("want_{tag}_{count_fragments_once}.parquet"));
                let ms2_run = run(
                    &want,
                    Ms2Input::Stream(&ms2),
                    ReturnMs2::Run,
                    None,
                    StreamTuning::DEFAULT,
                )
                .unwrap();
                let report = read_report_without_elapsed(&want);
                assert!(report["rows"].as_u64().unwrap() > 0, "{report}");
                assert_eq!(report["params"]["widen_tol"]["adopted"] == true, widen);
                // What `SeedLibrary::load` returns for runs of wide windows: no index.
                let mut shared =
                    SeedLibrary::load(&prec, &frag, None, None, &cfg, 16, &[]).unwrap();
                shared.fidx = None;
                let out = path(format!("got_{tag}_{count_fragments_once}.parquet"));
                for mut tuning in block_tunings(100) {
                    run(
                        &out,
                        Ms2Input::LentRun(&ms2_run),
                        ReturnMs2::None,
                        None,
                        tuning,
                    );
                    assert_artifacts_identical(&want, &out, !widen);
                    run(&out, Ms2Input::Stream(&ms2), ReturnMs2::None, None, tuning);
                    assert_artifacts_identical(&want, &out, !widen);
                    // Many small super-batches.
                    tuning.raw_peak_budget = 512;
                    tuning.peak_budget_shared = tuning.peak_budget_shared.min(2048);
                    run(
                        &out,
                        Ms2Input::Stream(&ms2),
                        ReturnMs2::None,
                        Some(&shared),
                        tuning,
                    );
                    assert_artifacts_identical(&want, &out, !widen);
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_global_index_is_built_only_for_a_run_of_narrow_windows() {
        let dir = temp_dir("needs_index");
        let lib = build_mem_library(100, |i| 400.0 + i as f64);
        let table = |name: &str, windows: &[(f64, f64)]| {
            let path = dir.join(name).to_string_lossy().to_string();
            write_table_hashed(
                &path,
                vec![
                    Col::F64("lower".into(), windows.iter().map(|w| w.0).collect()),
                    Col::F64("upper".into(), windows.iter().map(|w| w.1).collect()),
                ],
            )
            .unwrap();
            path
        };
        // One narrow window among wide ones, and one stray full-range window among narrow ones.
        let wide = table(
            "w.parquet",
            &[(400.0, 450.0), (450.0, 499.0), (499.0, 520.0)],
        );
        let narrow = table("n.parquet", &[(400.0, 405.0), (405.0, 410.0), (0.0, 1e6)]);
        let outside = table("o.parquet", &[(900.0, 950.0)]);
        let needs = |runs: &[&String], wide_window| {
            let runs: Vec<String> = runs.iter().map(|r| r.to_string()).collect();
            super::needs_global_index(&lib, &runs, wide_window).unwrap()
        };
        assert!(needs(&[], 20), "unknown runs");
        assert!(!needs(&[&wide, &outside], 20));
        assert!(needs(&[&wide, &narrow], 20));
        assert!(needs(&[&wide], 60));
        assert!(needs(&[&wide], 100), "library below the threshold");
        let scans: Vec<(f64, f64)> = (0..6)
            .map(|i| (400.0 + i as f64, 490.0 + i as f64))
            .collect();
        let scanning = table("s.parquet", &scans);
        assert!(needs(&[&scanning], 20), "heavily overlapping windows");
        let slots = table("i.parquet", &[(400.0, 480.0); 6]);
        assert!(!needs(&[&slots], 20), "one window in six 1/K0 slots");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
