//! Stage F `mumdia rescore` (docs/11_compete_rescore_fdr.md): rescore competed
//! PSMs across the experiment and compute native target-decoy q-values at PSM and
//! peptide level. MVP default is the native semi-supervised rescorer; Mokapot /
//! percolator.exe are optional strategies over the same PIN/feature contract.

use std::time::Instant;

use anyhow::{anyhow, Context as _, Result};
use arrow::array::{Array, Float32Array, Float64Array};
use mumdia_core::config::{FeaturePreset, MemoryBudget, RescoreConfig, RescorerKind};
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::TableFile;
#[cfg(test)]
use mumdia_io::table::{write_table, Col};
use rayon::prelude::*;
use serde_json::json;
use tracing::{info, warn};

use crate::fdr::{entrapment_q, entrapment_q_by, target_decoy_q_by, target_decoy_q_split};
use crate::rescoring::{
    percolator_lite, prefilter_decoy_cut_mask, prefilter_decoys_kept, prefilter_scores,
    FeatureMatrix, PrefilterInput, RescoreInput,
};
use crate::stages::features::FeatureSchema;
use crate::stages::quant_pattern::{FastMap, FastSet};

mod meta;
mod prefilter;

use meta::{
    active_rg_spans, classify_entrapment_interned, compact_by_u32, compact_in_place,
    decode_label_batch, every_candidate_is_unique_runs, load_interned_protein_open,
    load_kept_cid_open, load_kept_prelim_open, load_pin_handoff_meta_open, load_post_meta_open,
    per_source_q_runs, push_f64_allow_null, ChargeCol, ElutionReader, ElutionSource, InternedStr,
    KeepMask, MaskRef, PeakRankCol, PinHandoffMeta, PostMetaNeed, SourceRuns, StrCol,
};

/// Rows per decoded batch while streaming the ~390 feature columns of a competed
/// table (~16k rows x 387 f64 is about 50 MB per batch).
const FEATURE_BATCH_ROWS: usize = 1 << 14;

/// Payload bytes of an optional per-PSM `Vec`.
fn opt_bytes<T>(slot: &Option<Vec<T>>) -> usize {
    slot.as_ref()
        .map_or(0, |v| std::mem::size_of_val(v.as_slice()))
}

/// A string column held as one text buffer plus one byte offset per row, rather than one
/// `String` per row.
///
/// [`TableFile::str`] is `out.push(a.value(k).to_string())`: a 24-byte spine AND its own
/// heap block for every row, for the whole stage, including the 16-22 minutes the sidecar
/// spends training. Measured on `out_hye/psms_competed.parquet` (879,027 rows), mean byte
/// lengths are 21.66 for `peptidoform` and 13.84 for `protein`, which under mimalloc's
/// 8-byte-granular bins is 48 and 40 bytes resident per row. Flat is 8 bytes of offset
/// plus the text itself -- 29.7 and 21.8 bytes per row here -- in two allocations for the
/// whole column instead of one per row.
///
/// The allocation COUNT is the other half: the three string columns through `str` are
/// three live heap BLOCKS per PSM, 2.6 million at the measured single run and 9.4 million
/// at the six-run Astral pool, against five for the whole stage here. Blocks, not kernel
/// mappings -- mimalloc serves 32-48 byte blocks out of its segment pages, and the
/// per-process mapping limit this repository has actually measured a death on
/// (`stages/extract.rs`, 129,393 mappings at 180 GB) was 240 KB-2.4 MB blocks, which
/// mimalloc does map individually. Nothing here establishes that a 40-byte `String` block
/// consumes a mapping, so this is an allocator-pressure argument, not a `vm.max_map_count`
/// one.
///
/// `bytes()` reports capacity rather than length on purpose. `TableFile::str_flat` builds
/// `data` from `String::new()` and appends one row at a time, so it ends at a capacity in
/// `[len, 2 x len)` -- measured 1.19x on 879,027 rows of 21-byte values and 1.34x on
/// 3,133,636 -- and that slack is resident for the whole stage. `shrink` gives it back
/// once the concatenation is complete, which is what makes the per-row figure above a
/// resident figure rather than a lower bound.
#[derive(Default)]
struct FlatStr {
    /// `rows + 1` byte offsets into `data`; row `r` is `data[offsets[r]..offsets[r + 1]]`.
    /// Always a char boundary, because whole values are concatenated. Empty only before
    /// the first input has been merged in.
    offsets: Vec<usize>,
    data: String,
}

impl FlatStr {
    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn get(&self, i: usize) -> &str {
        &self.data[self.offsets[i]..self.offsets[i + 1]]
    }

    /// Rows in order. `ExactSizeIterator` is load-bearing, not decoration:
    /// `StringArray::from_iter_values` is `data_len.expect("Iterator must be sized")` on
    /// the iterator's upper size bound, so it PANICS on an unbounded one. Anything that
    /// wraps this in a `filter` before handing it to arrow turns a write into an abort;
    /// materialise the selection (see `gather`) instead.
    #[cfg(test)]
    fn iter(&self) -> impl ExactSizeIterator<Item = &str> {
        (0..self.len()).map(|i| self.get(i))
    }

    fn reserve_rows(&mut self, rows: usize) {
        if self.offsets.is_empty() {
            self.offsets.reserve(rows + 1);
            self.offsets.push(0);
        } else {
            self.offsets.reserve(rows);
        }
    }

    fn reserve_data(&mut self, bytes: usize) {
        self.data.reserve(bytes);
    }

    fn push(&mut self, s: &str) {
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
        self.data.push_str(s);
        self.offsets.push(self.data.len());
    }

    fn finish_init(&mut self) {
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
    }

    /// Resident bytes: the offsets and the text buffer as ALLOCATED, not as filled. The
    /// text arrives from `str_flat`'s amortised doubling with up to 2x slack in it, and a
    /// figure that ignored that would under-report exactly the thing `memlog` is for.
    fn bytes(&self) -> usize {
        self.offsets.capacity() * std::mem::size_of::<usize>() + self.data.capacity()
    }

    /// Return the growth slack once the whole column is in, so the resident cost for the
    /// rest of the stage is the text and nothing else. One realloc-copy of the text buffer
    /// (~68 MB at the Astral pool) at a point where the metadata columns are all that is
    /// live, against 1.19-1.34x of that text held for the 16-22 minutes the sidecar trains.
    fn shrink(&mut self) {
        self.offsets.shrink_to_fit();
        self.data.shrink_to_fit();
    }

    /// Append one competed input's column, the flat counterpart of [`merge_col`].
    ///
    /// The first input is MOVED in and the offsets are then reserved to the total row
    /// count from the parquet footers; every later input has its offsets rebased onto the
    /// end of this buffer and its text appended. This is the part of the flat layout that
    /// is easiest to get subtly wrong, so `flat_columns_concatenate_like_merge_col` pins
    /// it against `merge_col` over the same inputs.
    #[cfg(test)]
    fn merge(&mut self, (offsets, data): (Vec<usize>, String), total_rows: usize) {
        if self.offsets.is_empty() {
            self.offsets = offsets;
            self.data = data;
            if self.offsets.len() < total_rows + 1 {
                self.offsets.reserve(total_rows + 1 - self.offsets.len());
            }
            return;
        }
        let base = self.data.len();
        self.data.push_str(&data);
        // `offsets[0]` is this input's leading 0 and is already covered by the previous
        // input's last offset.
        self.offsets.extend(offsets[1..].iter().map(|o| base + o));
    }

    /// Compact a flat string column in place over strictly ascending `keep` row indices.
    fn compact_in_place(&mut self, keep: &[u32]) {
        if keep.is_empty() {
            self.offsets.clear();
            self.offsets.push(0);
            self.offsets.shrink_to_fit();
            self.data.clear();
            self.data.shrink_to_fit();
            return;
        }
        let mut bytes = std::mem::take(&mut self.data).into_bytes();
        let mut dst = 0usize;
        for (w, &r) in keep.iter().enumerate() {
            let r = r as usize;
            let src_lo = self.offsets[r];
            let src_hi = self.offsets[r + 1];
            debug_assert!(src_lo >= dst);
            if src_lo != dst {
                bytes.copy_within(src_lo..src_hi, dst);
            }
            dst += src_hi - src_lo;
            self.offsets[w + 1] = dst;
        }
        self.offsets[0] = 0;
        self.offsets.truncate(keep.len() + 1);
        self.offsets.shrink_to_fit();
        bytes.truncate(dst);
        bytes.shrink_to_fit();
        self.data = String::from_utf8(bytes).expect("valid utf8 slices");
    }

    /// The named rows, in the given order: the flat counterpart of the `keep_rows!`
    /// gather in the top-K collapse.
    ///
    /// The text buffer is sized from the kept rows' own lengths rather than grown by
    /// doubling, so the gathered column does not carry the same slack the read does while
    /// it coexists with the source it was gathered from.
    #[cfg(test)]
    fn gather(&self, keep: &[usize]) -> FlatStr {
        let need: usize = keep
            .iter()
            .map(|&i| self.offsets[i + 1] - self.offsets[i])
            .sum();
        let mut out = FlatStr {
            offsets: Vec::with_capacity(keep.len() + 1),
            data: String::with_capacity(need),
        };
        out.offsets.push(0);
        for &i in keep {
            out.data.push_str(self.get(i));
            out.offsets.push(out.data.len());
        }
        out
    }
}

/// Which empirical null the q-values are computed against.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum QMode {
    /// Target-decoy competition (native / mokapot / percolator paths).
    Decoy,
    /// Spike-in entrapment population (the `Entrapment` classifier).
    Entrapment,
}

pub struct RescoreParams<'a> {
    /// One or more competed feature tables (experiment-wide concat).
    pub competed: &'a [String],
    /// The `source` of each competed table's rows, one entry per table, non-decreasing;
    /// `None` is the table's own index. A grouped run whose pooled competed table was not
    /// written (`groups.pool_competed = false`) hands its bands' tables here in band order,
    /// every one with that run's source, so the rows arrive exactly as the pooled table
    /// would have held them.
    pub sources: Option<&'a [u32]>,
    pub out: &'a str,
    /// Working directory for the sidecar files (the feature handoff, the fold keys, the
    /// worker's output and its memmap), and the script dir for the sidecar (when
    /// selected). Callers take it from [`sidecar_work_dir`], so `MUMDIA_SIDECAR_DIR`
    /// moves it. The files are removed once the scores are aligned
    /// (`MUMDIA_KEEP_HANDOFF=1` keeps them).
    pub work_dir: &'a str,
    pub script_dir: &'a str,
    pub cfg: &'a RescoreConfig,
    pub config_hash: &'a str,
    /// The library fragments and the runs' isolation windows for shadow demotion
    /// (`rescore.shadow_min_shared`); `None` when the caller has none.
    pub shadow: Option<super::shadow::ShadowInputs<'a>>,
}

/// Wall time of each phase of [`run`], logged once at the end as `rescore: phase timings`
/// (docs/11 "rescore: cost"). Log only: nothing reads them back, and the scored table and
/// its report do not depend on them.
///
/// - `pass1_ms`: the metadata columns of every input, the label scan and the scalar check;
/// - `features_ms`: the feature columns, streamed into the sidecar handoff under
///   `rescore.strict` with a sidecar classifier, or into the engine's matrix otherwise;
///   `handoff_encode_ms` is the part of a streamed pass spent transposing and encoding the
///   handoff, so `features_ms - handoff_encode_ms` is the read, decode and narrowing;
/// - `classifier_ms`: the classifier, including a sidecar's handoff write when the matrix
///   was built first, the worker itself, and reading its scores back;
/// - `collapse_ms`, `q_ms`, `write_ms`: the post-classifier tail, i.e. the top-K collapse,
///   every q column and the counts at 1%, and the scored table.
#[derive(Default)]
struct PhaseTimings {
    pass1_ms: u128,
    features_ms: u128,
    handoff_encode_ms: u128,
    classifier_ms: u128,
    collapse_ms: u128,
    q_ms: u128,
    write_ms: u128,
}

impl PhaseTimings {
    fn log(&self, elapsed_ms: u128, classifier: &str) {
        info!(
            pass1_ms = self.pass1_ms as u64,
            features_ms = self.features_ms as u64,
            handoff_encode_ms = self.handoff_encode_ms as u64,
            classifier_ms = self.classifier_ms as u64,
            collapse_ms = self.collapse_ms as u64,
            q_ms = self.q_ms as u64,
            write_ms = self.write_ms as u64,
            elapsed_ms = elapsed_ms as u64,
            classifier,
            "rescore: phase timings"
        );
    }
}

/// Bytes of the flat f32 feature matrix for `rows` PSMs and `features` columns, or
/// `None` when the product overflows.
fn feature_matrix_bytes(rows: usize, features: usize) -> Option<u64> {
    (rows as u64)
        .checked_mul(features as u64)?
        .checked_mul(std::mem::size_of::<f32>() as u64)
}

/// Peak engine-side feature-matrix RAM of `percolator_lite` (`native_tda`) as a multiple
/// of `matrix_bytes` (`rows * n_features * 4`): `1.0x`, because `percolator_lite` operates
/// in place with zero standardised `xtr` copy.
fn native_tda_peak_multiplier(_folds: usize) -> f64 {
    1.0
}

/// Peak engine-side feature-matrix RAM as a multiple of `matrix_bytes` when an in-memory
/// `FeatureMatrix` is actually allocated (never called for `stream_to_handoff`, `few_decoys`,
/// or empty pools).
///
/// - `NativeTda`: `1.0x` (`percolator_lite` operates in place with zero `xtr` copy).
/// - `Entrapment` with Python and matched entrapment PSMs (`run_entrapment_gbm`): `1.0x`
///   (`strict=true` streams directly into `EntrapmentHandoffWriter` with no `FeatureMatrix`;
///   `strict=false` writes 65k-row chunks via `BatchWriter` + parallel tiled `transpose_block`
///   and drops `FeatureMatrix` before spawning Python).
/// - `Entrapment` running native (`python.is_none()`, or `!strict` fallback with no matched
///   entrapment rows): `native_tda_peak_multiplier(cfg.folds)` (`1.0x`). Under `strict` with no
///   entrapment rows, `run_hashed` bails before training (`1.0x`).
/// - `Mokapot` / `NnTorch` without `python` under `!strict`: guaranteed fallback to
///   `native_scores`, so `native_tda_peak_multiplier(cfg.folds)` (`1.0x`).
/// - `Mokapot` / `NnTorch` otherwise (`!strict` with `python`, or `strict` without `python`):
///   `1.0x` while writing the handoff; `run_pin_sidecar` drops the matrix before spawning the
///   worker, and any `!strict` fallback to `native_tda` re-checks the ceiling with
///   `native_tda_peak_multiplier` before reloading.
fn matrix_peak_multiplier(cfg: &RescoreConfig, _has_entrapment: bool) -> f64 {
    let native = native_tda_peak_multiplier(cfg.folds);
    match cfg.classifier {
        RescorerKind::NativeTda => native,
        RescorerKind::Entrapment => {
            if cfg.strict && cfg.python.is_none() {
                1.0
            } else {
                native
            }
        }
        RescorerKind::Mokapot | RescorerKind::NnTorch => {
            if cfg.python.is_none() && !cfg.strict {
                native
            } else {
                1.0
            }
        }
    }
}

/// Additional bytes available for a new `FeatureMatrix` allocation on top of what this
/// process already holds resident.
///
/// When a live [`crate::sched::MemoryReading`] exists (Linux), `m.available` is ALREADY the
/// remaining headroom (system `MemAvailable` capped by cgroup `limit - working_set`), so it
/// excludes `m.resident`: adding `m.resident` back double-counts memory already occupied by
/// Pass 1's metadata columns, which stay resident for the whole stage. When no live reading
/// exists (Windows / macOS), fall back to physical `total_memory` minus Pass 1's metadata.
fn available_matrix_headroom(
    reading: Option<crate::sched::MemoryReading>,
    total_memory: impl FnOnce() -> Option<u64>,
    resident_meta_bytes: u64,
) -> Option<u64> {
    match reading {
        Some(m) => Some(m.available),
        None => total_memory().map(|t| t.saturating_sub(resident_meta_bytes)),
    }
}

/// `Some((ceiling in GiB, whether it is "auto"))` when `rescore.max_feature_matrix_gib` is
/// exceeded.
///
/// - `MemoryBudget::Off` or `MemoryBudget::Gib(v)` with `v <= 0.0`: ceiling disabled.
/// - `MemoryBudget::Gib(v)` (`v > 0.0`): explicit cap on the `FeatureMatrix` itself
///   (`matrix_bytes / GiB > v`).
/// - `MemoryBudget::Auto`: compares the classifier's engine-side peak
///   (`matrix_bytes * peak_multiplier.max(1.0)`) against the additional headroom available
///   to this process (`countable`, bytes). Refuses `matrix_bytes > 0` even when `countable()`
///   is `Some(0)` (exhausted cgroup); never refuses when `countable()` is `None`.
fn matrix_ceiling_exceeded(
    matrix_bytes: u64,
    peak_multiplier: f64,
    setting: MemoryBudget,
    countable: impl FnOnce() -> Option<u64>,
) -> Option<(f64, bool)> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let (needed_gib, max_gib, auto) = match setting {
        MemoryBudget::Off => return None,
        MemoryBudget::Gib(v) if !v.is_finite() || v <= 0.0 => return None,
        MemoryBudget::Gib(v) => (matrix_bytes as f64 / GIB, v, false),
        MemoryBudget::Auto => {
            let mult = if peak_multiplier.is_finite() {
                peak_multiplier.max(1.0)
            } else {
                1.0
            };
            (
                (matrix_bytes as f64 * mult) / GIB,
                countable()? as f64 / GIB,
                true,
            )
        }
    };
    (needed_gib > max_gib).then_some((max_gib, auto))
}

/// Check overflow, log pre-allocation matrix size, and enforce `rescore.max_feature_matrix_gib`.
/// Called only when an in-memory `FeatureMatrix` is actually about to be allocated.
fn check_feature_matrix_ceiling(
    rows: usize,
    n_features: usize,
    cfg: &RescoreConfig,
    peak_multiplier: f64,
    classifier: RescorerKind,
    resident_meta_bytes: u64,
) -> Result<()> {
    let matrix_bytes = feature_matrix_bytes(rows, n_features).ok_or_else(|| {
        anyhow::anyhow!(
            "rescore feature matrix size overflows: {rows} PSMs x {n_features} features"
        )
    })?;
    info!(
        psms = rows,
        features = n_features,
        feature_matrix = %human_bytes(matrix_bytes as f64),
        peak_multiplier,
        folds = cfg.folds,
        "rescore: feature matrix size before allocation"
    );
    let countable = || {
        available_matrix_headroom(
            crate::sched::memory_reading(),
            crate::memlog::total_memory,
            resident_meta_bytes,
        )
    };
    if let Some((ceiling, auto)) = matrix_ceiling_exceeded(
        matrix_bytes,
        peak_multiplier,
        cfg.max_feature_matrix_gib,
        countable,
    ) {
        let which = if auto {
            "the available memory for this process (rescore.max_feature_matrix_gib = \"auto\"; \
             0 removes the ceiling)"
        } else {
            "the configured rescore.max_feature_matrix_gib"
        };
        let peak_clause = if auto && peak_multiplier > 1.0 {
            format!(
                ", peaking at ~{} ({peak_multiplier:.2}x for {classifier:?})",
                human_bytes(matrix_bytes as f64 * peak_multiplier)
            )
        } else {
            String::new()
        };
        anyhow::bail!(
            "rescore feature matrix would be {} ({rows} PSMs x {n_features} features x 4 bytes, \
             f32){peak_clause}, over {which} of {ceiling:.2} GiB. This \
             is the matrix alone: per-PSM metadata and the Python worker's own copy come on top \
             (`native_tda` operates in place with zero standardised training copy, 1.00x; \
             `entrapment` streams 65k-row chunks and drops the matrix before spawning, 1.00x). \
             Either raise the ceiling, or rescore fewer runs \
             per invocation -- `run_psm_q` is computed per source, so sub-batching costs no \
             per-run FDR, though it does change which PSMs share the pooled q_value.",
            human_bytes(matrix_bytes as f64),
        );
    }
    Ok(())
}

/// A byte count in the largest unit that keeps it readable.
///
/// The matrix spans six orders of magnitude between the smoke fixture and a 40-run
/// experiment, so a fixed unit is unhelpful at one end or the other: `0.00 GiB` says
/// nothing, and `270336.0 MiB` says it badly.
fn human_bytes(bytes: f64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    if bytes >= GIB {
        format!("{:.2} GiB", bytes / GIB)
    } else if bytes >= MIB {
        format!("{:.1} MiB", bytes / MIB)
    } else {
        format!("{:.0} KiB", bytes / KIB)
    }
}

/// Append one competed input's column to the concatenated column.
///
/// The first input is MOVED in, not copied, and the destination is then reserved to the
/// total row count known from the parquet footers, so a multi-input concatenation
/// reallocates once and every later input appends into spare capacity. For the common
/// single-input rescore nothing is copied at all.
#[cfg(test)]
fn merge_col<T>(dst: &mut Vec<T>, mut src: Vec<T>, total_rows: usize) {
    if dst.is_empty() {
        *dst = src;
        if dst.len() < total_rows {
            dst.reserve_exact(total_rows - dst.len());
        }
        return;
    }
    dst.append(&mut src);
}

/// Refuse a read of the competed inputs whose row count disagrees with the row count every
/// other read of them produced.
///
/// The metadata columns, the streamed handoff and the feature matrix are now three separate
/// passes over the same files, where they used to be one loop that could not disagree with
/// itself. Any disagreement row-misaligns the features against `label`, `source` and every
/// other metadata column, and nothing downstream can detect that, so every pass is measured
/// against the row count the parquet footers declared.
fn refuse_row_disagreement(what: &str, got: usize, expected: usize) -> Result<()> {
    if got != expected {
        anyhow::bail!(
            "rescore: {what} has {got} rows where {expected} were expected; the reads of the \
             competed inputs disagree about the input, and a disagreement row-misaligns the \
             feature rows against every metadata column"
        );
    }
    Ok(())
}

/// A classifier that cannot run: under `rescore.strict` an error, otherwise a warning, after
/// which the caller falls back to native scoring.
fn strict_or_warn(strict: bool, failure: &str, fallback: &str) -> Result<()> {
    if strict {
        anyhow::bail!("rescore: {failure} and rescore.strict=true");
    }
    warn!("rescore: {failure}; {fallback}");
    Ok(())
}

/// Refuse a rescore whose population cannot support target-decoy FDR.
///
/// A one-sided population is not a hard rescore failure in any technical sense:
/// the classifier would train and q-values would come out. They would simply be
/// meaningless, because the estimator counts one class against the other. Failing
/// here is the difference between an error and a plausible-looking result that
/// nothing downstream can detect. The message names both counts, since which side
/// is missing points at a different cause: no decoys usually means the library
/// lost its decoy half, no targets means the labels are inverted.
fn require_both_labels(n_targets: usize, n_decoys: usize) -> Result<()> {
    if n_targets == 0 || n_decoys == 0 {
        anyhow::bail!(
            "rescore requires both target and decoy PSMs for valid FDR \
             (targets={n_targets}, decoys={n_decoys})"
        );
    }
    Ok(())
}

pub fn run(p: RescoreParams) -> Result<u64> {
    run_hashed(p).map(|w| w.rows)
}

/// [`run`], returning the output's row count and the content hash its report records, so
/// an orchestrator can record the artifact without reading and hashing it again.
pub fn run_hashed(p: RescoreParams) -> Result<Written> {
    run_hashed_with_drops(p, None)
}

/// [`run_hashed`], dropping per-table overlap-loser `candidate_id` sets while streaming
/// (`LPL-27`), so overlapping band competed tables match pooled `psms_competed.parquet`.
pub fn run_hashed_with_drops(
    p: RescoreParams<'_>,
    competed_drops: Option<&[Vec<u32>]>,
) -> Result<Written> {
    run_with_hash_and_drops(p, true, competed_drops)
}

pub(crate) fn run_with_hash(p: RescoreParams, hash_outputs: bool) -> Result<Written> {
    run_with_hash_and_drops(p, hash_outputs, None)
}

/// Build a bit-packed [`KeepMask`] over `uncut_rows` marking every row NOT dropped by its
/// table's overlap-loser list (`LPL-27`). Reads `candidate_id` only from row groups whose
/// min/max statistics meet the table's sorted drop list. Returns `Ok(None)` when all drop
/// lists are empty.
fn build_overlap_keep_mask(
    tables: &[TableFile],
    drops: &[Vec<u32>],
    uncut_rows: usize,
) -> Result<Option<KeepMask>> {
    if drops.iter().all(Vec::is_empty) {
        return Ok(None);
    }
    let mut bits = vec![!0u64; uncut_rows.div_ceil(64)];
    // Clear trailing padding bits in the final word so `kept` matches exactly.
    let rem = uncut_rows % 64;
    if rem != 0 {
        if let Some(last) = bits.last_mut() {
            *last = (1u64 << rem) - 1;
        }
    }
    let mut kept = uncut_rows;
    let mut file_base = 0usize;
    for (t, drop_ids) in tables.iter().zip(drops.iter()) {
        if !drop_ids.is_empty() {
            let stats = t.row_group_stats("candidate_id")?;
            let sorted = if drop_ids.windows(2).any(|w| w[0] > w[1]) {
                let mut v = drop_ids.clone();
                v.sort_unstable();
                v.dedup();
                std::borrow::Cow::Owned(v)
            } else {
                std::borrow::Cow::Borrowed(drop_ids.as_slice())
            };
            let mut rg_start = 0usize;
            for s in &stats {
                let start = rg_start;
                rg_start += s.rows;
                if s.rows == 0 {
                    continue;
                }
                let dirty = match (s.min, s.max) {
                    (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite() && lo <= hi => {
                        let at = sorted.partition_point(|&d| f64::from(d) < lo);
                        at < sorted.len() && f64::from(sorted[at]) <= hi
                    }
                    _ => true,
                };
                if !dirty {
                    continue;
                }
                let span = t.span(start, s.rows)?;
                let reader = span.batches(Some(&["candidate_id"]), 1 << 16)?;
                let cid_ix = reader.schema().index_of("candidate_id")?;
                let mut row = file_base + start;
                for b in reader {
                    let b = b?;
                    let col = b.column(cid_ix);
                    mumdia_io::table::require_no_nulls(
                        col.as_ref(),
                        "candidate_id",
                        t.path(),
                        row - file_base,
                    )?;
                    let cids = col
                        .as_any()
                        .downcast_ref::<arrow::array::UInt32Array>()
                        .ok_or_else(|| {
                            anyhow!("column 'candidate_id' is not u32 in {}", t.path())
                        })?;
                    for &c in cids.values() {
                        if sorted.binary_search(&c).is_ok() {
                            let word = row / 64;
                            let bit = 1u64 << (row % 64);
                            if (bits[word] & bit) != 0 {
                                bits[word] &= !bit;
                                kept -= 1;
                            }
                        }
                        row += 1;
                    }
                }
            }
        }
        file_base += t.nrows;
    }
    Ok(Some(KeepMask::from_raw_bits(bits, uncut_rows, kept)))
}

pub(crate) fn run_with_hash_and_drops(
    p: RescoreParams<'_>,
    hash_outputs: bool,
    competed_drops: Option<&[Vec<u32>]>,
) -> Result<Written> {
    let t0 = Instant::now();
    if p.competed.is_empty() {
        anyhow::bail!("rescore requires at least one competed input");
    }
    // `--out` must not be one of the competed tables: they are read before the scored
    // table is published, so writing over one replaces it and exits 0 (docs/31 F6).
    let competed_inputs: Vec<(&str, &str)> = p
        .competed
        .iter()
        .map(|c| ("--competed", c.as_str()))
        .collect();
    mumdia_io::refuse_output_over_input(p.out, &competed_inputs)?;
    if p.cfg.folds < 2 {
        anyhow::bail!("rescore.folds must be >= 2 for out-of-fold scoring");
    }
    if let Some(s) = p.sources {
        if s.len() != p.competed.len() {
            anyhow::bail!(
                "rescore: {} sources for {} competed tables",
                s.len(),
                p.competed.len()
            );
        }
        // Non-decreasing, so each source's rows stay contiguous, which the per-source q and
        // the by-source split both rely on.
        if s.windows(2).any(|w| w[0] > w[1]) {
            anyhow::bail!("rescore: the competed tables' sources must be non-decreasing");
        }
    }
    if let Some(drops) = competed_drops {
        if drops.len() != p.competed.len() {
            anyhow::bail!(
                "rescore: {} competed_drops sets for {} competed tables",
                drops.len(),
                p.competed.len()
            );
        }
    }
    let source_of = |k: usize| p.sources.map_or(k as u32, |s| s[k]);

    // Pass 1a (pre-prefilter): ONLY `label` (1 B/row), `base_peptide_id` (4 B/row), and
    // `prelim_score` (8 B/row) = 13 B/uncut row. All other metadata columns are deferred
    // until after the prefilter (or after the sidecar worker exits).
    let expected_schema = FeatureSchema::read(&p.competed[0])?;
    // The classifier's input columns. Without `rescore.features`/`features_file` this is
    // every feature the competed table carries; with them it is a projection of that list,
    // in schema order, and the matrix, the sidecar handoff and the training all shrink
    // with it. The list actually used is recorded in the artifact report below, which is
    // the source of truth for what the classifier saw.
    let disk_feat_names = resolve_feature_subset(p.cfg, &expected_schema.feature_columns)?;
    // An empty feature set is refused HERE rather than carried into the passes below.
    //
    // `resolve_feature_subset` already refuses an explicitly empty selection, and
    // `FeatureSchema::read` already refuses to reconstruct an empty list from the parquet,
    // so the one way left in is a `.schema.json` companion whose `feature_columns` is `[]`.
    // What that used to do was an accident of the validation loop's shape, not a decision:
    // it ran `for (row, values) in feats.iter_rows().enumerate()`, `iter_rows` is
    // `chunks_exact(n_features.max(1))`, and with no feature columns the matrix buffer is
    // empty, so the loop never ran a single iteration -- which silently skipped the
    // prelim_score/precursor_mz finiteness check for EVERY row as well, and then trained a
    // classifier on zero inputs. Neither is worth preserving; say so instead.
    if disk_feat_names.is_empty() {
        anyhow::bail!(
            "rescore: the feature schema of {} declares no feature columns, so the \
             classifier would have no input. Check the `.schema.json` companion next to \
             the competed table.",
            p.competed[0]
        );
    }
    if disk_feat_names.len() != expected_schema.feature_columns.len() {
        info!(
            selected = disk_feat_names.len(),
            available = expected_schema.feature_columns.len(),
            "rescore: feature subset active"
        );
    }
    let t_pass1 = Instant::now();
    let mut file_rows: Vec<usize> = Vec::with_capacity(p.competed.len());
    let mut tables: Vec<TableFile> = Vec::with_capacity(p.competed.len());
    let mut uncut_rows = 0usize;
    let mut bad_label: Option<String> = None;
    let mut dec_memo: Vec<u8> = Vec::new();
    // First validate schemas, cache footers, and sum row counts so Pass 1a reserves once.
    for path in p.competed.iter() {
        let actual_schema = FeatureSchema::read(path)?;
        validate_feature_schema(&expected_schema, &actual_schema, path)?;
        let t = TableFile::open(path)?;
        file_rows.push(t.nrows);
        uncut_rows += t.nrows;
        tables.push(t);
    }
    let overlap_mask: Option<KeepMask> = match competed_drops {
        Some(drops) => build_overlap_keep_mask(&tables, drops, uncut_rows)?,
        None => None,
    };
    let overlap_kept = overlap_mask.as_ref().map_or(uncut_rows, KeepMask::kept);
    let dropped_total = uncut_rows - overlap_kept;
    let mut is_decoy: Vec<bool> = Vec::with_capacity(overlap_kept);
    let mut base: Vec<u32> = Vec::with_capacity(overlap_kept);
    let mut prelim: Vec<f64> = Vec::with_capacity(overlap_kept);
    let mut bad_mz_uncut: Option<usize> = None;
    let mut mz_uncut_read = 0usize;
    // Single projected scan per file for `label`, `base_peptide_id`, `prelim_score`, and
    // streaming finiteness check of `precursor_mz` (0 B retained for `precursor_mz`).
    let mut file_base = 0usize;
    for t in &tables {
        let path = t.path();
        let mut file_read = 0usize;
        let reader = t.batches_dict(
            Some(&["label", "base_peptide_id", "prelim_score", "precursor_mz"]),
            SCORED_CHUNK_ROWS,
            &["label"],
        )?;
        let sch = reader.schema();
        let lab_i = sch.index_of("label")?;
        let base_i = sch.index_of("base_peptide_id")?;
        let pl_i = sch.index_of("prelim_score")?;
        let mz_i = sch.index_of("precursor_mz")?;
        for b in reader {
            let b = b?;
            let n_read = b.num_rows();
            let flat_raw = file_base + file_read;
            let row_mask = overlap_mask.as_ref().map(|om| (om, flat_raw));
            decode_label_batch(
                b.column(lab_i),
                path,
                file_read,
                row_mask,
                &mut dec_memo,
                &mut is_decoy,
                &mut bad_label,
            )?;
            let base_col = b.column(base_i);
            mumdia_io::table::require_no_nulls(
                base_col.as_ref(),
                "base_peptide_id",
                path,
                file_read,
            )?;
            let base_arr = base_col
                .as_any()
                .downcast_ref::<arrow::array::UInt32Array>()
                .ok_or_else(|| anyhow!("column 'base_peptide_id' is not u32"))?;
            let pl_arr = b
                .column(pl_i)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("column 'prelim_score' is not f64"))?;
            let mz_arr = b
                .column(mz_i)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("column 'precursor_mz' is not f64"))?;
            match overlap_mask.as_ref() {
                Some(om) if !om.all_true_in(flat_raw, flat_raw + n_read) => {
                    for k in 0..n_read {
                        if om.get(flat_raw + k) {
                            base.push(base_arr.value(k));
                            prelim.push(if pl_arr.is_null(k) {
                                f64::NAN
                            } else {
                                pl_arr.value(k)
                            });
                            if bad_mz_uncut.is_none()
                                && (mz_arr.is_null(k) || !mz_arr.value(k).is_finite())
                            {
                                bad_mz_uncut = Some(mz_uncut_read);
                            }
                            mz_uncut_read += 1;
                        }
                    }
                }
                _ => {
                    base.extend_from_slice(base_arr.values());
                    push_f64_allow_null(&mut prelim, pl_arr);
                    if bad_mz_uncut.is_none() {
                        if mz_arr.null_count() == 0 {
                            if let Some(k) = mz_arr.values().iter().position(|v| !v.is_finite()) {
                                bad_mz_uncut = Some(mz_uncut_read + k);
                            }
                        } else if let Some(k) = (0..n_read)
                            .position(|k| mz_arr.is_null(k) || !mz_arr.value(k).is_finite())
                        {
                            bad_mz_uncut = Some(mz_uncut_read + k);
                        }
                    }
                    mz_uncut_read += n_read;
                }
            }
            file_read += n_read;
        }
        file_base += t.nrows;
    }
    drop(dec_memo);
    for (name, len) in [
        ("label", is_decoy.len()),
        ("base_peptide_id", base.len()),
        ("prelim_score", prelim.len()),
        ("precursor_mz", mz_uncut_read),
    ] {
        refuse_row_disagreement(&format!("the competed column '{name}'"), len, overlap_kept)?;
    }
    if let Some(l) = bad_label {
        anyhow::bail!("unknown PSM label {l:?}; expected \"target\" or \"decoy\"");
    }
    // Phase 5 contextual features (F1 cross-charge, F2 cross-mod, F3 local MS2 crowding,
    // F4 cross-run consistency), computed on the FULL UNFILTERED overlap-surviving competed
    // pool before the linear prefilter so target and decoy distributions stay strictly
    // symmetric. Their metadata columns are loaded lazily only when a context family is on.
    let mut ctx_feats = if p.cfg.any_context_features() && overlap_kept > 0 {
        let (ctx_pform, ctx_charge, ctx_mz, ctx_apex_rt, ctx_source) = load_context_meta_open(
            &tables,
            source_of,
            uncut_rows,
            overlap_kept,
            overlap_mask.as_ref(),
        )?;
        context_features::compute(
            &p,
            &tables,
            overlap_mask.as_ref(),
            &expected_schema.feature_columns,
            &is_decoy,
            &base,
            &ctx_pform,
            &ctx_charge,
            &prelim,
            &ctx_mz,
            &ctx_apex_rt,
            &ctx_source,
            overlap_kept,
        )?
    } else {
        None
    };
    // `rescore.prefilter_keep_decoys`: 2-pass streaming prefilter (`RS-01`), returning a
    // bit-packed `KeepMask` (0.125 B/row) over the overlap-surviving rows without allocating
    // an unfiltered matrix. When contextual features are enabled, run the context-aware
    // prefilter so bounded contextual columns participate identically.
    let prefilter_on = p.cfg.prefilter_keep_decoys > 0.0;
    let pf_mask: Option<KeepMask> = if prefilter_on && overlap_kept > 0 {
        match ctx_feats.as_ref() {
            None => prefilter::prefilter_mask_open(
                &tables,
                &p,
                &expected_schema.feature_columns,
                &is_decoy,
                &base,
                &prelim,
                overlap_kept,
                overlap_mask.as_ref().map(MaskRef::Bits),
            )?,
            Some(cf) => prefilter_mask_with_ctx(
                &tables,
                &p,
                &expected_schema.feature_columns,
                &is_decoy,
                &base,
                &prelim,
                overlap_kept,
                overlap_mask.as_ref().map(MaskRef::Bits),
                cf,
            )?,
        }
    } else {
        None
    };
    let mut total_rows = overlap_kept;
    let mut prefilter_report: Option<serde_json::Value> = None;
    if let Some(ref pf_km) = pf_mask {
        let n_dec_all = is_decoy.iter().filter(|&&d| d).count();
        if let Some(cf) = &mut ctx_feats {
            let keep: Vec<usize> = (0..overlap_kept).filter(|&i| pf_km.get(i)).collect();
            *cf = cf.gather(&keep);
        }
        compact_in_place(&mut is_decoy, pf_km);
        compact_in_place(&mut base, pf_km);
        compact_in_place(&mut prelim, pf_km);
        let n_dec_kept = is_decoy.iter().filter(|&&d| d).count();
        let kept = pf_km.kept();
        info!(
            psms = overlap_kept,
            kept,
            decoys = n_dec_all,
            decoys_kept = n_dec_kept,
            targets_kept = kept - n_dec_kept,
            "rescore: prefilter kept {:.1}% of the PSMs by an out-of-fold linear score",
            100.0 * kept as f64 / overlap_kept.max(1) as f64
        );
        prefilter_report = Some(serde_json::json!({
            "keep_decoys": p.cfg.prefilter_keep_decoys,
            "psms": overlap_kept,
            "kept": kept,
            "decoys": n_dec_all,
            "decoys_kept": n_dec_kept,
        }));
        total_rows = kept;
    }
    let mut feat_names = disk_feat_names.clone();
    if let Some(cf) = &ctx_feats {
        feat_names.extend(cf.names.iter().cloned());
    }
    let pf_ran = pf_mask.is_some();
    let keep_mask: Option<KeepMask> = match (overlap_mask, pf_mask) {
        (Some(om), Some(pf)) => Some(om.compose_kept_mask(&pf)),
        (Some(om), None) => Some(om),
        (None, pf) => pf,
    };
    let mut n = is_decoy.len();
    let n_train_decoys = is_decoy.iter().filter(|&&d| d).count();
    let mut bad_scalar: Option<usize> = None;
    if n > 0 {
        let n_targets = n - n_train_decoys;
        require_both_labels(n_targets, n_train_decoys)?;
        let bad_prelim = (0..n)
            .into_par_iter()
            .find_first(|&row| !prelim[row].is_finite());
        // Rescan `precursor_mz` only when prefilter dropped rows AND Pass 1a saw a non-finite
        // value, to recover the exact first kept row index.
        let bad_mz = if !pf_ran {
            bad_mz_uncut
        } else if bad_mz_uncut.is_none() {
            None
        } else {
            let mut mz_read = 0usize;
            let mut mz_kept = 0usize;
            let mut first_bad: Option<usize> = None;
            for t in &tables {
                t.visit_f64("precursor_mz", |_, vals| {
                    for &v in vals {
                        if keep_mask.as_ref().is_none_or(|m| m.get(mz_read)) {
                            if first_bad.is_none() && !v.is_finite() {
                                first_bad = Some(mz_kept);
                            }
                            mz_kept += 1;
                        }
                        mz_read += 1;
                    }
                    Ok(())
                })?;
            }
            refuse_row_disagreement("the competed column 'precursor_mz'", mz_read, uncut_rows)?;
            refuse_row_disagreement("the kept 'precursor_mz' rows", mz_kept, n)?;
            first_bad
        };
        bad_scalar = match (bad_prelim, bad_mz) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
    }

    // Pass 1b: load strictly the pre-classifier columns needed for this classifier/handoff,
    // kept rows only. `NnTorch` + `Raw` v2, `NativeTda`, and `few_decoys` load ZERO extras.
    let sidecar_script = match p.cfg.classifier {
        RescorerKind::Mokapot => Some("mokapot_worker.py"),
        RescorerKind::NnTorch => Some("nn_rescore_worker.py"),
        _ => None,
    };
    let few_decoys = n_train_decoys < p.cfg.min_train_decoys;
    let stream_to_handoff =
        n > 0 && !few_decoys && p.cfg.strict && p.cfg.python.is_some() && sidecar_script.is_some();
    let handoff_kind = sidecar_script.map(|s| resolve_handoff_kind(p.cfg, s));
    let mut pin_meta_slot: Option<PinHandoffMeta> = None;
    let mut entrapment_protein: Option<InternedStr> = None;
    let mut entrapment_cid: Option<Vec<u32>> = None;
    let mut entrapment_flags: Option<(Vec<bool>, Vec<bool>)> = None;
    if n > 0 && !few_decoys {
        if handoff_kind.is_some_and(|k| k != HandoffKind::Raw)
            && (stream_to_handoff || p.cfg.python.is_some())
        {
            pin_meta_slot = Some(load_pin_handoff_meta_open(
                &tables,
                uncut_rows,
                n,
                keep_mask.as_ref(),
            )?);
        }
        if p.cfg.classifier == RescorerKind::Entrapment {
            let prot = load_interned_protein_open(&tables, uncut_rows, n, keep_mask.as_ref())?;
            entrapment_flags = Some(classify_entrapment_interned(p.cfg, &prot, &is_decoy));
            entrapment_protein = Some(prot);
            if p.cfg.python.is_some() {
                entrapment_cid = Some(load_kept_cid_open(
                    &tables,
                    uncut_rows,
                    n,
                    keep_mask.as_ref(),
                )?);
            }
        }
    }
    let has_entrapment = entrapment_flags
        .as_ref()
        .is_some_and(|(ent, _)| ent.iter().any(|&b| b));
    let stream_entrapment = n > 0
        && !few_decoys
        && p.cfg.classifier == RescorerKind::Entrapment
        && p.cfg.strict
        && p.cfg.python.is_some()
        && p.cfg.entrapment_marker.is_some()
        && has_entrapment;
    let mut is_decoy_slot: Option<Vec<bool>> = Some(is_decoy);
    let mut base_slot: Option<Vec<u32>> = Some(base);
    let mut prelim_slot: Option<Vec<f64>> = Some(prelim);
    let live_meta_bytes = |d: &Option<Vec<bool>>,
                           b: &Option<Vec<u32>>,
                           pl: &Option<Vec<f64>>,
                           pm: &Option<PinHandoffMeta>,
                           ep: &Option<InternedStr>,
                           ec: &Option<Vec<u32>>,
                           ef: &Option<(Vec<bool>, Vec<bool>)>,
                           km: &Option<KeepMask>|
     -> u64 {
        (opt_bytes(d)
            + opt_bytes(b)
            + opt_bytes(pl)
            + pm.as_ref().map_or(0, PinHandoffMeta::bytes)
            + ep.as_ref().map_or(0, InternedStr::bytes)
            + opt_bytes(ec)
            + ef.as_ref().map_or(0, |(a, c)| {
                std::mem::size_of_val(a.as_slice()) + std::mem::size_of_val(c.as_slice())
            })
            + km.as_ref().map_or(0, KeepMask::bytes)) as u64
    };
    let pass1_meta_bytes = live_meta_bytes(
        &is_decoy_slot,
        &base_slot,
        &prelim_slot,
        &pin_meta_slot,
        &entrapment_protein,
        &entrapment_cid,
        &entrapment_flags,
        &keep_mask,
    );

    if n > 0 && !stream_to_handoff && !stream_entrapment && !few_decoys {
        let peak_multiplier = matrix_peak_multiplier(p.cfg, has_entrapment);
        check_feature_matrix_ceiling(
            total_rows,
            feat_names.len(),
            p.cfg,
            peak_multiplier,
            p.cfg.classifier,
            pass1_meta_bytes,
        )?;
    }

    let mut timings = PhaseTimings {
        pass1_ms: t_pass1.elapsed().as_millis(),
        ..PhaseTimings::default()
    };
    let t_features = Instant::now();

    // Pass 2: stream into sidecar handoff (`stream_to_handoff` / `stream_entrapment`),
    // validate with zero matrix allocation (`few_decoys || n == 0`), or load `FeatureMatrix`.
    let mut feats_slot: Option<FeatureMatrix> = None;
    let mut prewritten: Option<SidecarPaths> = None;
    let mut prewritten_entrapment: Option<EntrapmentPaths> = None;
    let extra_slices: Option<Vec<&[f32]>> = ctx_feats.as_ref().map(|cf| cf.all_slices());
    if stream_to_handoff {
        let script = sidecar_script.expect("checked in the condition");
        let paths = sidecar_paths(&p, script);
        let (disk_stream_feat_names, dropped_const) = if paths.kind == HandoffKind::Raw {
            raw_handoff_features(p.competed, &disk_feat_names)?
        } else {
            (disk_feat_names.clone(), Vec::new())
        };
        let mut stream_feat_names = disk_stream_feat_names.clone();
        if let Some(cf) = &ctx_feats {
            stream_feat_names.extend(cf.names.iter().cloned());
        }
        check_sidecar_space(
            &paths.dir(),
            n,
            stream_feat_names.len(),
            paths.format(),
            script == "nn_rescore_worker.py",
        )?;
        let streamed = {
            let is_decoy_ref = is_decoy_slot.as_deref().expect("present before spawn");
            let base_ref = base_slot.as_deref().expect("present before spawn");
            let meta = if paths.kind == HandoffKind::Raw {
                HandoffMeta::Raw {
                    is_decoy: is_decoy_ref,
                    fold_key: base_ref,
                    dropped_constant_cols: &dropped_const,
                }
            } else {
                let pm = pin_meta_slot
                    .as_ref()
                    .expect("loaded for non-raw sidecar handoff");
                HandoffMeta::Pin {
                    is_decoy: is_decoy_ref,
                    pform: &pm.pform,
                    protein: &pm.protein,
                    mz: &pm.mz,
                }
            };
            let mut w = HandoffWriter::new(&paths, &stream_feat_names, meta)?;
            let scan = for_each_feature_batch_open_with_extra(
                &tables,
                &disk_stream_feat_names,
                keep_mask.as_ref().map(MaskRef::Bits),
                extra_slices.as_deref(),
                |b| w.push_batch_validated(b, bad_scalar, &stream_feat_names),
            );
            scan.and_then(|()| w.finish_timed())
        };
        pin_meta_slot = None;
        let rows = match streamed {
            Ok((rows, encode)) => {
                timings.handoff_encode_ms = encode.as_millis();
                rows
            }
            Err(e) => {
                paths.discard();
                return Err(e);
            }
        };
        if let Err(e) = refuse_row_disagreement("the streamed handoff", rows as usize, n) {
            paths.discard();
            return Err(e);
        }
        info!(
            path = %paths.handoff,
            rows,
            features = stream_feat_names.len(),
            dropped_constant = dropped_const.len(),
            elapsed_ms = t_features.elapsed().as_millis() as u64,
            encode_ms = timings.handoff_encode_ms as u64,
            "rescore: streamed the competed features into the sidecar handoff \
             (no engine-side feature matrix)"
        );
        prewritten = Some(paths);
    } else if stream_entrapment {
        let paths = EntrapmentPaths::new(&p);
        check_sidecar_space(
            p.work_dir,
            n,
            feat_names.len(),
            HandoffFormat::Parquet,
            false,
        )?;
        let streamed = {
            let cid_ref = entrapment_cid
                .as_deref()
                .expect("cid loaded for entrapment");
            let base_ref = base_slot.as_deref().expect("base live");
            let is_decoy_ref = is_decoy_slot.as_deref().expect("is_decoy live");
            let (ent_ref, _) = entrapment_flags
                .as_ref()
                .expect("entrapment flags computed in Pass 1b");
            let mut w = EntrapmentHandoffWriter::new(
                &paths,
                &feat_names,
                cid_ref,
                base_ref,
                ent_ref,
                is_decoy_ref,
            )?;
            let scan = for_each_feature_batch_open_with_extra(
                &tables,
                &disk_feat_names,
                keep_mask.as_ref().map(MaskRef::Bits),
                extra_slices.as_deref(),
                |b| {
                    let bad_feature = b.first_non_finite();
                    if bad_feature.is_some()
                        || bad_scalar.is_some_and(|scalar_row| scalar_row < b.first_row + b.rows)
                    {
                        bail_non_finite(bad_feature, bad_scalar, &feat_names)?;
                    }
                    w.push_batch(b)
                },
            );
            scan.and_then(|()| w.finish())
        };
        let rows = match streamed {
            Ok(rows) => rows,
            Err(e) => {
                paths.discard();
                return Err(e);
            }
        };
        if let Err(e) = refuse_row_disagreement("the entrapment handoff", rows as usize, n) {
            paths.discard();
            return Err(e);
        }
        info!(
            path = %paths.inp,
            rows,
            features = feat_names.len(),
            elapsed_ms = t_features.elapsed().as_millis() as u64,
            "rescore: streamed the competed features into the entrapment handoff \
             (no engine-side feature matrix)"
        );
        prewritten_entrapment = Some(paths);
    } else if few_decoys || n == 0 {
        let mut rows_seen = 0usize;
        for_each_feature_batch_open_with_extra(
            &tables,
            &disk_feat_names,
            keep_mask.as_ref().map(MaskRef::Bits),
            extra_slices.as_deref(),
            |b| {
                let bad_feature = b.first_non_finite();
                if bad_feature.is_some()
                    || bad_scalar.is_some_and(|scalar_row| scalar_row < b.first_row + b.rows)
                {
                    bail_non_finite(bad_feature, bad_scalar, &feat_names)?;
                }
                rows_seen += b.rows;
                Ok(())
            },
        )?;
        refuse_row_disagreement("the feature stream", rows_seen, n)?;
        bail_non_finite(None, bad_scalar, &feat_names)?;
    } else {
        let feats = load_feature_matrix_validated_open_extra(
            &tables,
            &disk_feat_names,
            &feat_names,
            total_rows,
            keep_mask.as_ref().map(MaskRef::Bits),
            extra_slices.as_deref(),
            bad_scalar,
        )?;
        refuse_row_disagreement("the feature matrix", feats.rows(), n)?;
        bail_non_finite(None, bad_scalar, &feat_names)?;
        feats_slot = Some(feats);
    }
    timings.features_ms = t_features.elapsed().as_millis();
    let t_classifier = Instant::now();
    crate::memlog::report(
        "rescore feature matrix",
        &[
            ("feats", feats_slot.as_ref().map_or(0, |f| f.bytes())),
            (
                "metadata_columns",
                live_meta_bytes(
                    &is_decoy_slot,
                    &base_slot,
                    &prelim_slot,
                    &pin_meta_slot,
                    &entrapment_protein,
                    &entrapment_cid,
                    &entrapment_flags,
                    &keep_mask,
                ) as usize,
            ),
        ],
    );
    info!(
        psms = n,
        features = feat_names.len(),
        folds = p.cfg.folds,
        "rescore: loaded competed PSMs"
    );

    let mut classifier_used = "native_tda";
    let mut model_identity = "native-percolator-lite-v1".to_string();
    let mut qmode = QMode::Decoy;
    let mut nn_env: Option<std::collections::BTreeMap<String, String>> = None;

    let mut scores = if n == 0 {
        classifier_used = "not_run_empty";
        model_identity = "none-empty-input".to_string();
        Vec::new()
    } else if few_decoys {
        tracing::warn!(
            decoys = n_train_decoys,
            min_train_decoys = p.cfg.min_train_decoys,
            "rescore: too few decoys to train a classifier; ranking by the untrained \
             prelim_score with plain target-decoy competition"
        );
        classifier_used = "prelim_score_few_decoys";
        model_identity = "prelim-score".to_string();
        prelim_slot
            .as_ref()
            .expect("prelim kept for few_decoys")
            .clone()
    } else {
        let fallback_native = |feats_slot: &mut Option<FeatureMatrix>,
                               is_decoy_slot: &Option<Vec<bool>>,
                               base_slot: &Option<Vec<u32>>,
                               prelim_slot: &Option<Vec<f64>>,
                               pin_meta_slot: &Option<PinHandoffMeta>,
                               entrapment_protein: &Option<InternedStr>,
                               entrapment_cid: &Option<Vec<u32>>,
                               entrapment_flags: &Option<(Vec<bool>, Vec<bool>)>|
         -> Result<Vec<f64>> {
            if feats_slot.is_none() {
                let meta_now = live_meta_bytes(
                    is_decoy_slot,
                    base_slot,
                    prelim_slot,
                    pin_meta_slot,
                    entrapment_protein,
                    entrapment_cid,
                    entrapment_flags,
                    &keep_mask,
                );
                check_feature_matrix_ceiling(
                    total_rows,
                    feat_names.len(),
                    p.cfg,
                    native_tda_peak_multiplier(p.cfg.folds),
                    RescorerKind::NativeTda,
                    meta_now,
                )?;
                let feats = load_feature_matrix_validated_open_extra(
                    &tables,
                    &disk_feat_names,
                    &feat_names,
                    total_rows,
                    keep_mask.as_ref().map(MaskRef::Bits),
                    extra_slices.as_deref(),
                    bad_scalar,
                )?;
                refuse_row_disagreement("the feature matrix", feats.rows(), n)?;
                bail_non_finite(None, bad_scalar, &feat_names)?;
                *feats_slot = Some(feats);
            }
            Ok(native_scores(
                &p,
                kept_matrix(feats_slot),
                is_decoy_slot
                    .as_deref()
                    .expect("is_decoy retained on !strict"),
                base_slot.as_deref().expect("base retained on !strict"),
                prelim_slot.as_deref().expect("prelim retained on !strict"),
            ))
        };
        match p.cfg.classifier {
            RescorerKind::Mokapot => match run_pin_sidecar(
                &p,
                "mokapot_worker.py",
                &feat_names,
                n,
                &mut is_decoy_slot,
                &mut base_slot,
                &mut prelim_slot,
                &mut pin_meta_slot,
                &mut feats_slot,
                stream_to_handoff,
                prewritten.take(),
            ) {
                Ok(s) => {
                    info!("rescore: using Mokapot scores");
                    classifier_used = "mokapot";
                    let estimator = std::env::var("MUMDIA_RESCORE_MODEL")
                        .unwrap_or_else(|_| "logreg".to_string());
                    model_identity = format!("mokapot-{estimator}");
                    s
                }
                Err(e) => {
                    strict_or_warn(
                        p.cfg.strict,
                        &format!("Mokapot sidecar failed ({e})"),
                        "falling back to native_tda",
                    )?;
                    fallback_native(
                        &mut feats_slot,
                        &is_decoy_slot,
                        &base_slot,
                        &prelim_slot,
                        &pin_meta_slot,
                        &entrapment_protein,
                        &entrapment_cid,
                        &entrapment_flags,
                    )?
                }
            },
            RescorerKind::NnTorch => match run_pin_sidecar(
                &p,
                "nn_rescore_worker.py",
                &feat_names,
                n,
                &mut is_decoy_slot,
                &mut base_slot,
                &mut prelim_slot,
                &mut pin_meta_slot,
                &mut feats_slot,
                stream_to_handoff,
                prewritten.take(),
            ) {
                Ok(s) => {
                    info!("rescore: using PyTorch NN sidecar scores");
                    classifier_used = "nn_torch";
                    model_identity = "nn-torch-semisup-sidecar-v1".to_string();
                    let env = inherited_nn_env(std::env::vars_os());
                    if !env.is_empty() {
                        info!(
                            ?env,
                            "rescore: the NN worker inherited these MUMDIA_NN_* variables"
                        );
                    }
                    nn_env = Some(env);
                    s
                }
                Err(e) if e.downcast_ref::<NoTrainingSignal>().is_some() => {
                    warn!(
                        "rescore: {e}. Ranking by the untrained prelim_score with plain \
                         target-decoy competition instead; expect few identifications. This \
                         usually means very low input or search settings far from the \
                         acquisition (the seed search's confident targets are a quick check)."
                    );
                    classifier_used = "prelim_score_no_training_signal";
                    model_identity = "prelim-score".to_string();
                    match prelim_slot.as_ref() {
                        Some(pl) => pl.clone(),
                        None => load_kept_prelim_open(&tables, uncut_rows, n, keep_mask.as_ref())?,
                    }
                }
                Err(e) => {
                    strict_or_warn(
                        p.cfg.strict,
                        &format!("NnTorch sidecar failed ({e})"),
                        "falling back to native_tda",
                    )?;
                    fallback_native(
                        &mut feats_slot,
                        &is_decoy_slot,
                        &base_slot,
                        &prelim_slot,
                        &pin_meta_slot,
                        &entrapment_protein,
                        &entrapment_cid,
                        &entrapment_flags,
                    )?
                }
            },
            RescorerKind::NativeTda => native_scores(
                &p,
                kept_matrix(&feats_slot),
                is_decoy_slot.as_deref().expect("is_decoy live"),
                base_slot.as_deref().expect("base live"),
                prelim_slot.as_deref().expect("prelim live"),
            ),
            RescorerKind::Entrapment => {
                let n_ent = entrapment_flags
                    .as_ref()
                    .expect("entrapment flags computed in Pass 1b")
                    .0
                    .iter()
                    .filter(|&&b| b)
                    .count();
                if p.cfg.entrapment_marker.is_none() || n_ent == 0 {
                    strict_or_warn(
                        p.cfg.strict,
                        &format!(
                            "classifier=entrapment but no entrapment PSMs matched \
                             (marker={:?}, n_ent={n_ent}; set rescore.entrapment_marker to \
                             the spike-in accession substring)",
                            p.cfg.entrapment_marker
                        ),
                        "falling back to native_tda",
                    )?;
                    native_scores(
                        &p,
                        kept_matrix(&feats_slot),
                        is_decoy_slot.as_deref().expect("is_decoy live"),
                        base_slot.as_deref().expect("base live"),
                        prelim_slot.as_deref().expect("prelim live"),
                    )
                } else if p.cfg.python.is_some() {
                    match run_entrapment_gbm(
                        &p,
                        &feat_names,
                        n,
                        &mut entrapment_cid,
                        &mut base_slot,
                        &mut is_decoy_slot,
                        &mut prelim_slot,
                        &mut entrapment_protein,
                        &mut entrapment_flags,
                        &mut feats_slot,
                        stream_entrapment,
                        prewritten_entrapment.take(),
                    ) {
                        Ok(s) => {
                            info!(
                                entrapment_psms = n_ent,
                                "rescore: using entrapment GBM sidecar scores"
                            );
                            classifier_used = "entrapment_gbm";
                            model_identity =
                                format!("entrapment-{}-sidecar-v1", entrapment_model());
                            qmode = QMode::Entrapment;
                            s
                        }
                        Err(e) => {
                            strict_or_warn(
                                p.cfg.strict,
                                &format!("entrapment GBM sidecar failed ({e})"),
                                "using native linear entrapment fallback",
                            )?;
                            classifier_used = "entrapment_native";
                            model_identity = "native-percolator-lite-entrapment-v1".to_string();
                            qmode = QMode::Entrapment;
                            fallback_native(
                                &mut feats_slot,
                                &is_decoy_slot,
                                &base_slot,
                                &prelim_slot,
                                &pin_meta_slot,
                                &entrapment_protein,
                                &entrapment_cid,
                                &entrapment_flags,
                            )?
                        }
                    }
                } else {
                    info!(
                        entrapment_psms = n_ent,
                        "rescore: classifier=entrapment, no rescore.python; using native linear entrapment rescorer"
                    );
                    classifier_used = "entrapment_native";
                    model_identity = "native-percolator-lite-entrapment-v1".to_string();
                    qmode = QMode::Entrapment;
                    native_scores(
                        &p,
                        kept_matrix(&feats_slot),
                        is_decoy_slot.as_deref().expect("is_decoy live"),
                        base_slot.as_deref().expect("base live"),
                        prelim_slot.as_deref().expect("prelim live"),
                    )
                }
            }
        }
    };
    drop(feats_slot);
    drop(pin_meta_slot);
    if let Some((row, score)) = scores
        .iter()
        .enumerate()
        .find(|(_, score)| !score.is_finite())
    {
        anyhow::bail!("rescore produced non-finite score at flat row {row}: {score}");
    }
    timings.classifier_ms = t_classifier.elapsed().as_millis();

    // Phase 3: load deferred post-classifier metadata for kept rows only (Python and the
    // feature matrix are both gone). `precursor_mz` is loaded only when shadow demotion runs.
    let need_mz = p.cfg.shadow_min_shared > 0 && p.shadow.is_some();
    let need_label_base_prelim =
        is_decoy_slot.is_none() || base_slot.is_none() || prelim_slot.is_none();
    let t_post_meta = Instant::now();
    let post = load_post_meta_open(
        &tables,
        uncut_rows,
        n,
        keep_mask.as_ref(),
        PostMetaNeed {
            cid: entrapment_cid.is_none(),
            protein: entrapment_protein.is_none(),
            label_base_prelim: need_label_base_prelim,
            mz: need_mz,
        },
    )?;
    if let Some(l) = post.bad_label {
        anyhow::bail!("unknown PSM label {l:?}; expected \"target\" or \"decoy\"");
    }
    info!(
        post_meta_ms = t_post_meta.elapsed().as_millis() as u64,
        kept = n,
        "rescore: loaded post-classifier metadata"
    );
    let mut cid = entrapment_cid.unwrap_or_else(|| post.cid.expect("requested cid"));
    let mut charge = post.charge;
    let mut peak_rank = post.peak_rank;
    let mut apex_rt = post.apex_rt;
    let mut pform = post.pform;
    let mut protein =
        entrapment_protein.unwrap_or_else(|| post.protein.expect("requested protein"));
    let mut is_decoy = is_decoy_slot.unwrap_or_else(|| post.is_decoy.expect("requested is_decoy"));
    let mut base = base_slot.unwrap_or_else(|| post.base.expect("requested base"));
    let mut prelim = prelim_slot.unwrap_or_else(|| post.prelim.expect("requested prelim"));
    let mut mz = post.mz;
    let mut source = SourceRuns::from_files(&file_rows, source_of, keep_mask.as_ref());

    let t_collapse = Instant::now();
    let mut final_mask: Option<KeepMask> = keep_mask;
    if n > 0 && !every_candidate_is_unique_runs(&source, &cid) {
        if let Some(keep) = collapse_best_peaks(&source, &cid, &scores, &peak_rank) {
            pform.compact_in_place(&keep);
            protein.compact_in_place(&keep);
            charge.compact_in_place(&keep);
            peak_rank.compact_in_place(&keep);
            source = source.gather_u32(&keep);
            compact_by_u32(&mut cid, &keep);
            compact_by_u32(&mut base, &keep);
            compact_by_u32(&mut prelim, &keep);
            compact_by_u32(&mut apex_rt, &keep);
            compact_by_u32(&mut scores, &keep);
            compact_by_u32(&mut is_decoy, &keep);
            if let Some((ref mut ent, ref mut real)) = entrapment_flags {
                compact_by_u32(ent, &keep);
                compact_by_u32(real, &keep);
            }
            if let Some(ref mut mzv) = mz {
                compact_by_u32(mzv, &keep);
            }
            final_mask = Some(match &final_mask {
                Some(prev) => prev.compose_kept_u32(&keep),
                None => KeepMask::from_kept_u32(uncut_rows, &keep),
            });
            n = keep.len();
            info!(kept = n, "rescore: top-K per-candidate best-peak collapse");
        }
    }
    timings.collapse_ms = t_collapse.elapsed().as_millis();

    let (is_entrapment, is_real_target) = if qmode == QMode::Entrapment {
        match entrapment_flags {
            Some(flags) => flags,
            None => classify_entrapment_interned(p.cfg, &protein, &is_decoy),
        }
    } else {
        drop(entrapment_flags);
        (Vec::new(), Vec::new())
    };

    let mut precursor_id: Option<Vec<u32>> = None;
    if p.cfg.shadow_min_shared > 0 && p.shadow.is_none() {
        tracing::warn!(
            "rescore: shadow demotion skipped: this rescore has no library fragments or \
             isolation windows (pass --lib-fragments and --isolation-windows, or set \
             rescore.shadow_min_shared = 0)"
        );
    }
    if let (true, Some(inputs)) = (p.cfg.shadow_min_shared > 0, p.shadow.as_ref()) {
        let prec = build_precursor_id(&pform, &charge);
        let source_vec = source.to_vec();
        let peak_rank_vec = peak_rank.to_i32_vec();
        shadow_demote(
            &mut scores,
            &source_vec,
            &prec,
            &cid,
            &base,
            &apex_rt,
            mz.as_deref().expect("mz loaded when shadow active"),
            &peak_rank_vec,
            &is_decoy,
            &is_entrapment,
            &is_real_target,
            qmode,
            p.cfg,
            inputs,
        )?;
        drop(source_vec);
        drop(peak_rank_vec);
        precursor_id = Some(prec);
    }
    drop(mz);
    let t_q = Instant::now();

    let psm_q = match qmode {
        QMode::Decoy => target_decoy_q_split(&scores, &is_decoy),
        QMode::Entrapment => entrapment_q(
            &scores,
            &is_entrapment,
            &is_real_target,
            p.cfg.entrapment_ratio,
        ),
    };
    let peptide_q = grouped_q(
        &base,
        &scores,
        &is_decoy,
        &is_entrapment,
        &is_real_target,
        qmode,
        p.cfg.entrapment_ratio,
    );
    // `protein` is already dictionary-interned with dense first-appearance `u32` ids.
    let pg_q = grouped_q(
        protein.ids(),
        &scores,
        &is_decoy,
        &is_entrapment,
        &is_real_target,
        qmode,
        p.cfg.entrapment_ratio,
    );
    let run_psm_q = per_source_q_runs(
        &source,
        &scores,
        &is_decoy,
        &is_entrapment,
        &is_real_target,
        qmode,
        p.cfg.entrapment_ratio,
        &psm_q,
    );
    let precursor_id = precursor_id.unwrap_or_else(|| build_precursor_id(&pform, &charge));
    let precursor_q = grouped_q(
        &precursor_id,
        &scores,
        &is_decoy,
        &is_entrapment,
        &is_real_target,
        qmode,
        p.cfg.entrapment_ratio,
    );
    drop(precursor_id);

    let (n_psm_1, n_pep_1, n_pg_1, n_prec_1, n_entrap_1) = fused_1pct_counts(
        qmode,
        &is_decoy,
        &is_entrapment,
        &is_real_target,
        &psm_q,
        &peptide_q,
        &pg_q,
        &precursor_q,
    );
    drop(is_entrapment);
    drop(is_real_target);
    timings.q_ms = t_q.elapsed().as_millis();
    let t_write = Instant::now();

    let (rows, scored_hash) = write_scored(
        p.out,
        hash_outputs,
        ScoredColumns {
            cid,
            pform,
            charge,
            is_decoy,
            protein,
            base,
            apex_rt,
            elution: ElutionSource::StreamedOpen {
                tables: &tables,
                uncut_rows,
                mask: final_mask.as_ref(),
            },
            scores,
            psm_q,
            peptide_q,
            pg_q,
            prelim,
            source,
            run_psm_q,
            precursor_q,
            peak_rank,
        },
    )?;
    timings.write_ms = t_write.elapsed().as_millis();

    let elapsed = t0.elapsed().as_millis();
    let mut stats = std::collections::BTreeMap::new();
    stats.insert("psms".to_string(), json!(n));
    stats.insert("classifier".to_string(), json!(classifier_used));
    stats.insert("target_psms_at_1pct".to_string(), json!(n_psm_1));
    stats.insert("target_peptides_at_1pct".to_string(), json!(n_pep_1));
    stats.insert("target_protein_groups_at_1pct".to_string(), json!(n_pg_1));
    stats.insert("target_precursors_at_1pct".to_string(), json!(n_prec_1));
    if qmode == QMode::Entrapment {
        stats.insert(
            "entrapment_ratio".to_string(),
            json!(p.cfg.entrapment_ratio),
        );
        stats.insert("entrapment_peptides_at_1pct".to_string(), json!(n_entrap_1));
    }
    let mut params = json!({
        "classifier": classifier_used,
        "classifier_requested": format!("{:?}", p.cfg.classifier),
        "strict": p.cfg.strict,
        "folds": p.cfg.folds,
        "num_iter": if classifier_used == "mokapot" {
            mokapot_brew_iters()
        } else {
            p.cfg.num_iter
        },
        "train_fdr": p.cfg.train_fdr,
        "feature_schema_id": expected_schema.schema_id,
        "train_neg_ratio": p.cfg.train_neg_ratio,
        "train_neg_select": format!("{:?}", p.cfg.train_neg_select).to_lowercase(),
        "train_subsample": p.cfg.train_subsample,
        "train_warm_epochs": p.cfg.train_warm_epochs,
        "train_margin_frac": p.cfg.train_margin_frac,
        "seeds": p.cfg.seeds.max(1),
        "n_features_used": feat_names.len(),
        "n_features_available": expected_schema.feature_columns.len(),
        "feature_preset": if p.cfg.features.is_some() || p.cfg.features_file.is_some() {
            "explicit".to_string()
        } else {
            format!("{:?}", p.cfg.feature_preset).to_lowercase()
        },
        "feature_selection_id": crate::stages::features::feature_schema_id(&feat_names),
        "features_used": if feat_names.len() == expected_schema.feature_columns.len() {
            serde_json::Value::Null
        } else {
            json!(feat_names)
        },
        "competed_inputs": p.competed,
        "config_hash": p.config_hash,
    });
    // Only when given, so a report of the usual one-table-per-source call is unchanged.
    if let Some(sources) = p.sources {
        params["competed_sources"] = json!(sources);
    }
    if dropped_total > 0 {
        params["competed_dropped_candidates"] = json!(dropped_total);
    }
    if let Some(env) = &nn_env {
        params["nn_env"] = json!(env);
    }
    // Only under `rescore.prefilter_keep_decoys`, so a report without it is unchanged.
    if let Some(pre) = prefilter_report {
        params["prefilter"] = pre;
    }
    let report = ArtifactReport {
        logical_name: artifact::PSMS_SCORED.0.to_string(),
        schema_name: artifact::PSMS_SCORED.0.to_string(),
        schema_version: artifact::PSMS_SCORED.1,
        stage: "rescore".to_string(),
        rows,
        // Computed while the table was written (empty when unhashed bootstrap scratch).
        content_hash: if hash_outputs {
            scored_hash.expect("write_scored hashes when asked")
        } else {
            String::new()
        },
        params,
        stats,
        model_identity: Some(model_identity),
        elapsed_ms: elapsed,
    };
    report.write_for(p.out)?;

    timings.log(elapsed, classifier_used);
    info!(
        psms = n,
        target_psms_at_1pct = n_psm_1,
        target_peptides_at_1pct = n_pep_1,
        elapsed_ms = elapsed,
        "rescore: done"
    );
    Ok(report.written())
}

/// Per-run top-K best-peak collapse over contiguous non-decreasing `source` runs.
/// Returns `Some(keep)` (strictly ascending `u32` row indices) only when at least one row drops.
fn collapse_best_peaks(
    source: &SourceRuns,
    cid: &[u32],
    scores: &[f64],
    peak_rank: &PeakRankCol,
) -> Option<Vec<u32>> {
    use std::collections::hash_map::Entry;
    let n = scores.len();
    assert!(
        n < u32::MAX as usize,
        "collapse_best_peaks: {n} rows exceeds the u32 row index"
    );
    assert!(
        source.runs_are_non_decreasing(),
        "collapse_best_peaks: source runs must be non-decreasing"
    );
    let mut keep: Vec<u32> = Vec::new();
    let mut direct: Vec<u32> = Vec::new();
    let mut touched: Vec<u32> = Vec::new();
    let mut map: FastMap<u32, u32> = FastMap::default();
    let is_better = |i: usize, j: usize| -> bool {
        scores[i] > scores[j]
            || (scores[i] == scores[j] && (peak_rank.get(i), i) < (peak_rank.get(j), j))
    };
    for (_s, lo, hi) in source.iter_runs() {
        let run_len = hi - lo;
        if run_len == 0 {
            continue;
        }
        let run_start_in_keep = keep.len();
        let max_cid = cid[lo..hi].iter().copied().max().unwrap_or(0) as usize;
        if max_cid < run_len.saturating_mul(4).max(1024) && max_cid < (1 << 28) {
            if direct.len() <= max_cid {
                direct.resize(max_cid + 1, u32::MAX);
            }
            for (i, &c_val) in cid.iter().enumerate().take(hi).skip(lo) {
                let c = c_val as usize;
                let slot = &mut direct[c];
                if *slot == u32::MAX {
                    *slot = i as u32;
                    touched.push(c_val);
                } else if is_better(i, *slot as usize) {
                    *slot = i as u32;
                }
            }
            keep.reserve(touched.len());
            for c in touched.drain(..) {
                let idx = c as usize;
                keep.push(direct[idx]);
                direct[idx] = u32::MAX;
            }
        } else {
            map.clear();
            let want = (run_len / 2).max(16);
            if map.capacity() < want {
                map.reserve(want - map.capacity());
            }
            for (i, &c_val) in cid.iter().enumerate().take(hi).skip(lo) {
                match map.entry(c_val) {
                    Entry::Vacant(v) => {
                        v.insert(i as u32);
                    }
                    Entry::Occupied(mut o) => {
                        if is_better(i, *o.get() as usize) {
                            o.insert(i as u32);
                        }
                    }
                }
            }
            keep.extend(map.drain().map(|(_, row)| row));
        }
        keep[run_start_in_keep..].sort_unstable();
    }
    (keep.len() < n).then_some(keep)
}

/// Intern `(peptidoform, charge)` pairs into dense `u32` precursor ids using [`FastMap`].
fn build_precursor_id(pform: &StrCol, charge: &ChargeCol) -> Vec<u32> {
    match pform {
        StrCol::Interned(ip) => {
            let mut interner: FastMap<u64, u32> =
                FastMap::with_capacity_and_hasher(ip.values().len(), Default::default());
            let mut ids = Vec::with_capacity(ip.len());
            for (i, &pid) in ip.ids().iter().enumerate() {
                let key = (u64::from(pid) << 32) | u64::from(charge.get(i) as u32);
                let next = interner.len() as u32;
                ids.push(*interner.entry(key).or_insert(next));
            }
            ids
        }
        StrCol::Flat(fp) => {
            let mut interner: FastMap<(&str, i32), u32> =
                FastMap::with_capacity_and_hasher(fp.len(), Default::default());
            let mut ids = Vec::with_capacity(fp.len());
            for i in 0..fp.len() {
                let next = interner.len() as u32;
                ids.push(*interner.entry((fp.get(i), charge.get(i))).or_insert(next));
            }
            ids
        }
    }
}

/// Single fused parallel pass counting 1% identifications; `grouped_q` assigns `q <= 0.01` to
/// at most one winning row per distinct key, so no deduplication sets are needed.
#[allow(clippy::too_many_arguments)]
fn fused_1pct_counts(
    qmode: QMode,
    is_decoy: &[bool],
    is_entrapment: &[bool],
    is_real_target: &[bool],
    psm_q: &[f64],
    peptide_q: &[f64],
    pg_q: &[f64],
    precursor_q: &[f64],
) -> (usize, usize, usize, usize, usize) {
    (0..psm_q.len())
        .into_par_iter()
        .fold(
            || (0usize, 0usize, 0usize, 0usize, 0usize),
            |mut acc, i| {
                let rep = match qmode {
                    QMode::Decoy => !is_decoy[i],
                    QMode::Entrapment => is_real_target[i],
                };
                if rep {
                    acc.0 += usize::from(psm_q[i] <= 0.01);
                    acc.1 += usize::from(peptide_q[i] <= 0.01);
                    acc.2 += usize::from(pg_q[i] <= 0.01);
                    acc.3 += usize::from(precursor_q[i] <= 0.01);
                }
                if qmode == QMode::Entrapment && is_entrapment[i] && peptide_q[i] <= 0.01 {
                    acc.4 += 1;
                }
                acc
            },
        )
        .reduce(
            || (0, 0, 0, 0, 0),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3, a.4 + b.4),
        )
}

/// First-pass per-run precursor q-values for [`shadow_demote`].
/// Uses a direct `target_decoy_q_split` / `entrapment_q` fast path when every
/// `(source, precursor_id)` pair is unique, and per-run integer numbering or [`FastMap`]
/// when duplicates exist.
#[allow(clippy::too_many_arguments)]
fn shadow_first_pass_q(
    source: &[u32],
    precursor_id: &[u32],
    scores: &[f64],
    is_decoy: &[bool],
    is_entrapment: &[bool],
    is_real_target: &[bool],
    qmode: QMode,
    ratio: f64,
) -> Vec<f64> {
    let n = scores.len();
    if n == 0 {
        return Vec::new();
    }
    let max_prec = precursor_id.iter().copied().max().unwrap_or(0) as usize;
    let non_decreasing = source.windows(2).all(|w| w[0] <= w[1]);
    let bounded =
        non_decreasing && max_prec < n.saturating_mul(2).max(1024) && max_prec < (1 << 28);
    let mut has_dups = false;
    let mut run_precursor: Option<Vec<u32>> = None;
    if bounded {
        let mut seen_epoch = vec![0u32; max_prec + 1];
        let mut lo = 0usize;
        let mut epoch = 0u32;
        while lo < n {
            let s = source[lo];
            let mut hi = lo + 1;
            while hi < n && source[hi] == s {
                hi += 1;
            }
            epoch += 1;
            for &pid in &precursor_id[lo..hi] {
                let slot = &mut seen_epoch[pid as usize];
                if *slot == epoch {
                    has_dups = true;
                    break;
                }
                *slot = epoch;
            }
            if has_dups {
                break;
            }
            lo = hi;
        }
        if has_dups {
            seen_epoch.fill(0);
            let mut seen_id = vec![0u32; max_prec + 1];
            let mut out = Vec::with_capacity(n);
            let mut next_id = 0u32;
            let mut lo = 0usize;
            let mut epoch = 0u32;
            while lo < n {
                let s = source[lo];
                let mut hi = lo + 1;
                while hi < n && source[hi] == s {
                    hi += 1;
                }
                epoch += 1;
                for &pid in &precursor_id[lo..hi] {
                    let idx = pid as usize;
                    if seen_epoch[idx] != epoch {
                        seen_epoch[idx] = epoch;
                        seen_id[idx] = next_id;
                        next_id += 1;
                    }
                    out.push(seen_id[idx]);
                }
                lo = hi;
            }
            drop(seen_id);
            run_precursor = Some(out);
        }
        drop(seen_epoch);
    } else if non_decreasing {
        let mut seen: FastSet<u32> = FastSet::default();
        let mut lo = 0usize;
        while lo < n {
            let s = source[lo];
            let mut hi = lo + 1;
            while hi < n && source[hi] == s {
                hi += 1;
            }
            seen.clear();
            for &pid in &precursor_id[lo..hi] {
                if !seen.insert(pid) {
                    has_dups = true;
                    break;
                }
            }
            if has_dups {
                break;
            }
            lo = hi;
        }
        drop(seen);
        if has_dups {
            let mut map: FastMap<u32, u32> = FastMap::default();
            let mut out = Vec::with_capacity(n);
            let mut next_id = 0u32;
            let mut lo = 0usize;
            while lo < n {
                let s = source[lo];
                let mut hi = lo + 1;
                while hi < n && source[hi] == s {
                    hi += 1;
                }
                map.clear();
                for &pid in &precursor_id[lo..hi] {
                    let id = *map.entry(pid).or_insert_with(|| {
                        let assigned = next_id;
                        next_id += 1;
                        assigned
                    });
                    out.push(id);
                }
                lo = hi;
            }
            run_precursor = Some(out);
        }
    } else {
        let mut seen: FastSet<(u32, u32)> =
            FastSet::with_capacity_and_hasher(n, Default::default());
        for (&s, &pid) in source.iter().zip(precursor_id) {
            if !seen.insert((s, pid)) {
                has_dups = true;
                break;
            }
        }
        drop(seen);
        if has_dups {
            let mut map: FastMap<(u32, u32), u32> =
                FastMap::with_capacity_and_hasher(n, Default::default());
            let out: Vec<u32> = source
                .iter()
                .zip(precursor_id)
                .map(|(&s, &pid)| {
                    let next = map.len() as u32;
                    *map.entry((s, pid)).or_insert(next)
                })
                .collect();
            run_precursor = Some(out);
        }
    }
    if let Some(rp) = run_precursor {
        let pq1 = grouped_q(
            &rp,
            scores,
            is_decoy,
            is_entrapment,
            is_real_target,
            qmode,
            ratio,
        );
        drop(rp);
        pq1
    } else {
        match qmode {
            QMode::Decoy => target_decoy_q_split(scores, is_decoy),
            QMode::Entrapment => entrapment_q(scores, is_entrapment, is_real_target, ratio),
        }
    }
}

/// Shadow demotion (`rescore.shadow_min_shared`, `stages::shadow`): a first-pass precursor q
/// selects each run's accepted targets (the possible lenders), then every shadow of either
/// label drops below all other scores.
///
/// The first pass groups on `(source, precursor_id)` because the demotion is per run: a
/// precursor accepted in several runs lends, and sizes the examined region, in each of
/// them. Grouped on the precursor alone, `grouped_q` gives the q to the precursor's best
/// row only, so a pooled rescore accepted it in one run. One run keeps the same groups.
#[allow(clippy::too_many_arguments)]
fn shadow_demote(
    scores: &mut [f64],
    source: &[u32],
    precursor_id: &[u32],
    cid: &[u32],
    base: &[u32],
    apex_rt: &[f64],
    mz: &[f64],
    peak_rank: &[i32],
    is_decoy: &[bool],
    is_entrapment: &[bool],
    is_real_target: &[bool],
    qmode: QMode,
    cfg: &RescoreConfig,
    inputs: &super::shadow::ShadowInputs,
) -> Result<()> {
    let t_sh = Instant::now();
    let n = scores.len();
    let pq1 = shadow_first_pass_q(
        source,
        precursor_id,
        scores,
        is_decoy,
        is_entrapment,
        is_real_target,
        qmode,
        cfg.entrapment_ratio,
    );
    let accepted: Vec<bool> = (0..n).map(|i| !is_decoy[i] && pq1[i] <= 0.01).collect();
    drop(pq1);
    let demote = super::shadow::flag(
        &super::shadow::ShadowRows {
            source,
            cid,
            base,
            apex_rt,
            precursor_mz: mz,
            score: scores,
            accepted: &accepted,
            peak_rank,
        },
        inputs,
        super::shadow::ShadowParams {
            min_shared: cfg.shadow_min_shared,
            ppm: cfg.shadow_ppm,
            rt_s: cfg.shadow_rt_s,
            region: cfg.shadow_region,
            im_tol: cfg.shadow_im_tolerance,
            q1: cfg.shadow_q1.on(),
        },
    )?;
    let floor = scores
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .fold(f64::INFINITY, f64::min)
        - 1.0;
    let (mut dt, mut dd) = (0usize, 0usize);
    for i in 0..n {
        if demote[i] {
            scores[i] = floor;
            if is_decoy[i] {
                dd += 1;
            } else {
                dt += 1;
            }
        }
    }
    info!(
        demoted_targets = dt,
        demoted_decoys = dd,
        first_pass_accepted = accepted.iter().filter(|&&a| a).count(),
        ms = t_sh.elapsed().as_millis() as u64,
        "rescore: shadow demotion"
    );
    Ok(())
}

/// The `psms_scored` columns, in schema order.
struct ScoredColumns<'a> {
    cid: Vec<u32>,
    pform: StrCol,
    charge: ChargeCol,
    /// `label`, as the bit every read of it in this stage takes. `validate_labels` (the
    /// check reproduced in `run`) guarantees the column is exactly {"target", "decoy"},
    /// so writing `if decoy {"decoy"} else {"target"}` reproduces the input bytes.
    is_decoy: Vec<bool>,
    protein: InternedStr,
    base: Vec<u32>,
    apex_rt: Vec<f64>,
    elution: ElutionSource<'a>,
    scores: Vec<f64>,
    psm_q: Vec<f64>,
    peptide_q: Vec<f64>,
    pg_q: Vec<f64>,
    prelim: Vec<f64>,
    source: SourceRuns,
    run_psm_q: Vec<f64>,
    precursor_q: Vec<f64>,
    peak_rank: PeakRankCol,
}

/// Write `psms_scored`, sharing the Arrow array behind every column that repeats.
///
/// Three of the 21 columns are duplicates by construction: `protein_group` is `protein`,
/// and `global_q_value` and `experiment_psm_q` are both the pooled `q_value` (the comments
/// at their definitions say so). Through `write_table` each duplicate had to arrive as its
/// own `Vec` -- `protein.clone()` and two `psm_q.clone()`s at the call site -- so the stage
/// carried a second full copy of the protein strings, one heap block per PSM, and two more
/// copies of the pooled q column, all three alive at the same moment as the originals. An
/// `ArrayRef` is refcounted, so passing the same array in several slots of the batch writes
/// the same bytes from one buffer.
///
/// What this does NOT claim is a strict reduction in peak: `write_table` encodes in
/// `WRITE_TABLE_CHUNK_ROWS` chunks and moves each chunk's rows out of the source vectors,
/// so its own Arrow copy is one chunk wide, while one batch means the `StringArray`
/// conversion re-packs each of `peptidoform`, `label` and `protein` into one contiguous
/// offsets+values buffer at once. The three clones go away; a full-width Arrow copy of each
/// string column arrives. Which side is larger depends on the string widths of the run, so
/// the honest claim is the one the test below pins: the file is identical.
///
/// The parquet is byte-identical to the previous `write_table` call: the same schema
/// (names, types, all non-nullable, same order), one record batch, and `BatchWriter` opens
/// the identical SNAPPY writer on the identical `AtomicPath` temp-then-rename. The
/// duplicate columns are encoded independently, exactly as they were when they were
/// separate vectors.
fn scored_schema() -> std::sync::Arc<arrow::datatypes::Schema> {
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;

    let f = |name: &str, t: DataType| Field::new(name, t, false);
    Arc::new(Schema::new(vec![
        f("candidate_id", DataType::UInt32),
        f("peptidoform", DataType::Utf8),
        f("charge", DataType::Int32),
        f("label", DataType::Utf8),
        f("protein", DataType::Utf8),
        f("base_peptide_id", DataType::UInt32),
        f("apex_rt", DataType::Float64),
        f("elution_lo", DataType::Float64),
        f("elution_hi", DataType::Float64),
        f("score", DataType::Float64),
        f("q_value", DataType::Float64),
        f("peptide_q_value", DataType::Float64),
        f("protein_group", DataType::Utf8),
        f("pg_q_value", DataType::Float64),
        f("global_q_value", DataType::Float64),
        f("prelim_score", DataType::Float64),
        // Run identity for experiment-wide rescore (index into --competed); all-zero for
        // a single-run rescore. Lets quant map scores per file.
        f("source", DataType::UInt32),
        // Multi-context q columns (docs/11_compete_rescore_fdr.md). run_psm_q = per-run
        // PSM FDR; experiment_psm_q = pooled PSM FDR (== q_value/global_q_value);
        // precursor_q = per (peptidoform+charge) FDR.
        f("run_psm_q", DataType::Float64),
        f("experiment_psm_q", DataType::Float64),
        f("precursor_q", DataType::Float64),
        // Which chromatographic peak the rescorer selected for this candidate (#7).
        // 0 = the up-front apex; > 0 = a promoted alternate peak won.
        f("selected_peak_rank", DataType::Int32),
    ]))
}

/// Rows per record batch in [`write_scored`].
///
/// The same 65,536 that `mumdia_io::table::write_table` feeds its writer, so the parquet
/// is unchanged; what the chunk bounds is the width of one arrow `StringArray`.
const SCORED_CHUNK_ROWS: usize = 1 << 16;

/// [`write_scored`] without the digest; the tests compare its bytes across constructions.
#[cfg(test)]
fn write_scored_table(path: &str, c: ScoredColumns<'_>) -> Result<u64> {
    Ok(write_scored(path, false, c)?.0)
}

/// [`write_scored_table`], hashing the table while it is written when `hash` is set; the
/// bytes are the same either way.
fn write_scored(path: &str, hash: bool, c: ScoredColumns<'_>) -> Result<(u64, Option<String>)> {
    use arrow::array::{ArrayRef, Int32Array, StringArray, UInt32Array};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;

    let schema = scored_schema();
    let nrows = c.cid.len();
    for (name, len) in [
        ("peptidoform", c.pform.len()),
        ("charge", c.charge.len()),
        ("label", c.is_decoy.len()),
        ("protein", c.protein.len()),
        ("base_peptide_id", c.base.len()),
        ("apex_rt", c.apex_rt.len()),
        ("score", c.scores.len()),
        ("q_value", c.psm_q.len()),
        ("peptide_q_value", c.peptide_q.len()),
        ("pg_q_value", c.pg_q.len()),
        ("prelim_score", c.prelim.len()),
        ("source", c.source.len()),
        ("run_psm_q", c.run_psm_q.len()),
        ("precursor_q", c.precursor_q.len()),
        ("selected_peak_rank", c.peak_rank.len()),
    ] {
        anyhow::ensure!(
            len == nrows,
            "rescore: the scored column '{name}' has {len} rows, not {nrows}"
        );
    }
    let mut elution = ElutionReader::open(c.elution);
    let mut opts = mumdia_io::table::WriteOptions::new();
    if hash {
        opts = opts.content_hash();
    }
    let mut w = mumdia_io::table::BatchWriter::with_options(path, schema.clone(), opts)?;
    // At least one batch, so a scored table with no rows still writes its schema.
    let mut lo = 0usize;
    loop {
        let hi = (lo + SCORED_CHUNK_ROWS).min(nrows);
        let (elo_chunk, ehi_chunk) = elution.next_chunk(hi - lo)?;
        let src_chunk = c.source.fill_range(lo, hi);
        let protein: ArrayRef = Arc::new(StringArray::from_iter_values(c.protein.range(lo, hi)));
        let f = |v: &[f64]| -> ArrayRef {
            Arc::new(Float64Array::from_iter_values(v[lo..hi].iter().copied()))
        };
        let q: ArrayRef = f(&c.psm_q);
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(UInt32Array::from_iter_values(c.cid[lo..hi].iter().copied())),
            Arc::new(StringArray::from_iter_values(c.pform.range(lo, hi))),
            Arc::new(Int32Array::from_iter_values(
                (lo..hi).map(|i| c.charge.get(i)),
            )),
            Arc::new(StringArray::from_iter_values(
                c.is_decoy[lo..hi]
                    .iter()
                    .map(|&d| if d { "decoy" } else { "target" }),
            )),
            protein.clone(),
            Arc::new(UInt32Array::from_iter_values(
                c.base[lo..hi].iter().copied(),
            )),
            f(&c.apex_rt),
            Arc::new(Float64Array::from(elo_chunk)),
            Arc::new(Float64Array::from(ehi_chunk)),
            f(&c.scores),
            q.clone(),
            f(&c.peptide_q),
            protein,
            f(&c.pg_q),
            q.clone(),
            f(&c.prelim),
            Arc::new(UInt32Array::from(src_chunk)),
            f(&c.run_psm_q),
            q,
            f(&c.precursor_q),
            Arc::new(Int32Array::from_iter_values(
                (lo..hi).map(|i| c.peak_rank.get(i)),
            )),
        ];
        let batch = RecordBatch::try_new(schema.clone(), arrays)
            .with_context(|| format!("building the scored record batch for {path}"))?;
        w.write(&batch)?;
        lo = hi;
        if lo >= nrows {
            break;
        }
    }
    elution.finish()?;
    w.close_with_digest()
}

/// The `compact` preset, one name per line; see `FeaturePreset::Compact`.
const COMPACT_FEATURES: &str = include_str!("feature_presets/compact.txt");

/// One feature name per line, blank lines and `#` comments ignored.
fn parse_feature_list(text: &str) -> Vec<String> {
    text.lines()
        .map(|l| l.split('#').next().unwrap_or("").trim().to_string())
        .filter(|l| !l.is_empty())
        .collect()
}

fn preset_names(preset: FeaturePreset) -> Option<Vec<String>> {
    match preset {
        FeaturePreset::All => None,
        FeaturePreset::Compact => Some(parse_feature_list(COMPACT_FEATURES)),
    }
}

/// Feature columns for the lightweight `rt_bootstrap` `nn_torch` pass: the 114-column
/// compact set plus ion-mobility, Q1 families, and the two dominant init-scan columns
/// (`seed_identified`, `frag_ref_corr_mean_full`), intersected with `available` in schema
/// order. Returns `None` when the schema is already at or below this subset.
pub(crate) fn bootstrap_compact_features(available: &[String]) -> Option<Vec<String>> {
    let mut keep: std::collections::HashSet<String> =
        parse_feature_list(COMPACT_FEATURES).into_iter().collect();
    keep.insert("seed_identified".to_string());
    keep.insert("frag_ref_corr_mean_full".to_string());
    for &n in super::features::im::NAMES
        .iter()
        .chain(super::features::Q1F_FEATURES)
        .chain(super::features::Q1P_FEATURES)
        .chain(super::features::Q1D_FEATURES)
        .chain(super::features::Q1C_FEATURES)
    {
        keep.insert(n.to_string());
    }
    for n in super::features::q1m_features(true) {
        keep.insert(n.to_string());
    }
    let cols: Vec<String> = available
        .iter()
        .filter(|a| keep.contains(a.as_str()))
        .cloned()
        .collect();
    if cols.is_empty() || cols.len() >= available.len() {
        None
    } else {
        Some(cols)
    }
}

/// The classifier's feature columns: every column of the schema, or the projection named
/// by `rescore.features` / `rescore.features_file`.
///
/// The result keeps SCHEMA order, not the order the caller listed, so a selection can
/// never silently reorder the matrix (the sidecar contract is positional). A name that is
/// not in the schema is an error rather than a silent drop: a typo in a 100-name list
/// would otherwise train a different model than the one asked for.
fn resolve_feature_subset(cfg: &RescoreConfig, available: &[String]) -> Result<Vec<String>> {
    let wanted: Vec<String> = match (&cfg.features, &cfg.features_file) {
        (Some(_), Some(_)) => anyhow::bail!(
            "rescore.features and rescore.features_file are mutually exclusive; set one"
        ),
        (None, None) => {
            let Some(names) = preset_names(cfg.feature_preset) else {
                return Ok(available.to_vec());
            };
            // A preset is a default, not a contract with one feature set: names the
            // table lacks (a smaller `features.set`) are skipped, visibly.
            let have: std::collections::HashSet<&str> =
                available.iter().map(String::as_str).collect();
            let keep: std::collections::HashSet<&str> = names
                .iter()
                .map(String::as_str)
                .filter(|n| have.contains(n))
                .collect();
            if keep.is_empty() {
                anyhow::bail!(
                    "rescore.feature_preset {:?} shares no column with the competed table's \
                     feature schema",
                    cfg.feature_preset
                );
            }
            if keep.len() < names.len() {
                info!(
                    preset = ?cfg.feature_preset,
                    skipped = names.len() - keep.len(),
                    kept = keep.len(),
                    "rescore: preset names absent from this feature set are skipped"
                );
            }
            return Ok(available
                .iter()
                .filter(|a| keep.contains(a.as_str()))
                .cloned()
                .collect());
        }
        (Some(list), None) => list.clone(),
        (None, Some(path)) => parse_feature_list(
            &std::fs::read_to_string(path)
                .with_context(|| format!("reading rescore.features_file {path}"))?,
        ),
    };
    if wanted.is_empty() {
        anyhow::bail!("rescore feature selection resolved to an empty list");
    }
    let have: std::collections::HashSet<&str> = available.iter().map(String::as_str).collect();
    let missing: Vec<&String> = wanted
        .iter()
        .filter(|w| !have.contains(w.as_str()))
        .collect();
    if !missing.is_empty() {
        anyhow::bail!(
            "rescore feature selection names {} column(s) absent from the competed table's \
             feature schema, first few: {:?}",
            missing.len(),
            missing.iter().take(5).collect::<Vec<_>>()
        );
    }
    let keep: std::collections::HashSet<&str> = wanted.iter().map(String::as_str).collect();
    Ok(available
        .iter()
        .filter(|a| keep.contains(a.as_str()))
        .cloned()
        .collect())
}

/// Reject a concatenation whose feature companions differ in either identity or
/// ordered feature columns. Both checks are intentional: the ID catches a
/// declared contract mismatch, while the explicit column comparison protects
/// against a malformed or manually edited companion.
fn validate_feature_schema(
    expected: &FeatureSchema,
    actual: &FeatureSchema,
    path: &str,
) -> Result<()> {
    if expected.schema_id != actual.schema_id || expected.feature_columns != actual.feature_columns
    {
        // A pool that mixes runs scored with and without the ion-mobility family (a 3D and
        // a diaPASEF run under `features.im_features = auto`, resolved per run by
        // standalone stages) is the one mismatch a configuration can make on its own; say
        // so before the column lists.
        let has_im = |s: &FeatureSchema| {
            s.feature_columns
                .iter()
                .any(|c| crate::stages::features::im::NAMES.contains(&c.as_str()))
        };
        if has_im(expected) != has_im(actual) {
            let (with, without) = if has_im(expected) {
                ("the first input".to_string(), format!("'{path}'"))
            } else {
                (format!("'{path}'"), "the first input".to_string())
            };
            anyhow::bail!(
                "rescore feature schema mismatch for '{path}': {with} carries the ion-mobility \
                 feature family (features.im_features) and {without} does not. Runs pooled \
                 into one rescore must share one feature schema: score every run with the \
                 family on or every run with it off (run-experiment resolves \
                 features.im_features once for the whole experiment)"
            );
        }
        anyhow::bail!(
            "rescore feature schema mismatch for '{path}': expected id '{}' columns {:?}, \
             found id '{}' columns {:?}",
            expected.schema_id,
            expected.feature_columns,
            actual.schema_id,
            actual.feature_columns
        );
    }
    Ok(())
}

/// Native semi-supervised rescorer scores.
fn native_scores(
    p: &RescoreParams,
    feats: &FeatureMatrix,
    is_decoy: &[bool],
    fold_key: &[u32],
    prelim: &[f64],
) -> Vec<f64> {
    percolator_lite(RescoreInput {
        features: feats,
        is_decoy,
        fold_key,
        init_score: prelim,
        folds: p.cfg.folds,
        num_iter: p.cfg.num_iter,
        train_fdr: p.cfg.train_fdr,
    })
}

/// The per-source PSM q column: the pooled kernel (`qmode`) re-run within each source,
/// scattered back to the rows.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn per_source_q(
    source: &[u32],
    scores: &[f64],
    is_decoy: &[bool],
    is_entrapment: &[bool],
    is_real: &[bool],
    qmode: QMode,
    ratio: f64,
    pooled: &[f64],
) -> Vec<f64> {
    let n = scores.len();
    let kernel = |lo: usize, hi: usize| match qmode {
        QMode::Decoy => target_decoy_q_split(&scores[lo..hi], &is_decoy[lo..hi]),
        QMode::Entrapment => entrapment_q(
            &scores[lo..hi],
            &is_entrapment[lo..hi],
            &is_real[lo..hi],
            ratio,
        ),
    };
    if source.windows(2).all(|w| w[0] == w[1]) {
        return pooled.to_vec();
    }
    assert!(
        source.windows(2).all(|w| w[0] <= w[1]),
        "per_source_q: the source column decreases"
    );
    let mut rq = vec![1.0f64; n];
    let mut lo = 0usize;
    while lo < n {
        let s = source[lo];
        let hi = lo + source[lo..].iter().take_while(|&&x| x == s).count();
        rq[lo..hi].copy_from_slice(&kernel(lo, hi));
        lo = hi;
    }
    rq
}

/// Whether every `(source, candidate_id)` pair occurs once, which is when the top-K
/// collapse keeps every row and can be skipped.
///
/// The rows of one competed input are contiguous and `source` is the input's index, so
/// `source` does not decrease along the rows. Each source's candidate ids are then checked
/// against one bitset over `0..=max(candidate_id)`, cleared between sources: an eighth of
/// a byte per library candidate (25 MB at a 203M-precursor library) and one pass, where
/// the map the collapse builds takes ~35 bytes per row. `false` whenever that cannot
/// decide: a source that decreases, or a repeated pair, sends the caller to the map, which
/// is exact in every case.
#[cfg(test)]
fn every_candidate_is_unique(source: &[u32], cid: &[u32]) -> bool {
    every_candidate_is_unique_runs(&SourceRuns::from_slice(source), cid)
}

/// Largest candidate id [`every_candidate_is_unique_runs`] spends a bit on: 2^28 ids are 32 MiB,
/// above the largest library searched (203M precursors).
const UNIQUE_BITSET_MAX_ID: u32 = (1 << 28) - 1;

/// Group ids as a dense `0..span` range, so the reduction below can index an array
/// instead of hashing.
///
/// With 4-byte `u32` slots in [`grouped_q`], direct indexing costs `4 * span` bytes while the
/// sparse [`FastMap`] interning arm costs `4n` plus the map itself (~`22n`). The `span <= 4n`
/// gate keeps the direct array below the interning cost (and `.max(1024)` avoids hashing
/// tiny key spaces).
fn dense_group_ids(keys: &[u32]) -> (std::borrow::Cow<'_, [u32]>, usize) {
    let Some(&max) = keys.iter().max() else {
        return (std::borrow::Cow::Borrowed(keys), 0);
    };
    let span = max as usize + 1;
    if span <= keys.len().saturating_mul(4).max(1024) {
        return (std::borrow::Cow::Borrowed(keys), span);
    }
    let mut interner: FastMap<u32, u32> =
        FastMap::with_capacity_and_hasher(keys.len().min(span), Default::default());
    let ids: Vec<u32> = keys
        .iter()
        .map(|&k| {
            let next = interner.len() as u32;
            *interner.entry(k).or_insert(next)
        })
        .collect();
    let span = interner.len();
    (std::borrow::Cow::Owned(ids), span)
}

/// Reduce PSMs to the best score per group key, compute group q-values against
/// the selected null, and map back to a per-PSM vector. Mirrors the PSM-level
/// logic for peptide- and protein-group-level q.
///
/// Stores a compact 4-byte winning row index (`u32::MAX` sentinel) per dense group slot,
/// drops `ids` before compacting `best_row` in place, and never indexes `is_entrapment` or
/// `is_real` under [`QMode::Decoy`].
pub(crate) fn grouped_q(
    keys: &[u32],
    scores: &[f64],
    is_decoy: &[bool],
    is_entrapment: &[bool],
    is_real: &[bool],
    qmode: QMode,
    ratio: f64,
) -> Vec<f64> {
    let n = scores.len();
    assert!(
        n < u32::MAX as usize,
        "grouped_q: {n} rows exceeds the u32 row index"
    );
    let (ids, span) = dense_group_ids(keys);
    let mut best_row: Vec<u32> = vec![u32::MAX; span];
    for i in 0..n {
        if matches!(qmode, QMode::Entrapment) && is_decoy[i] {
            continue;
        }
        let slot = &mut best_row[ids[i] as usize];
        if *slot == u32::MAX {
            *slot = i as u32;
        } else {
            let prev = *slot as usize;
            // Exact bit-for-bit match to the old `(NEG_INFINITY, ...)` placeholder:
            // when the first row had NaN, `e.0` remained `NEG_INFINITY`.
            let prev_s = if scores[prev].is_nan() {
                f64::NEG_INFINITY
            } else {
                scores[prev]
            };
            let s = scores[i];
            let incoming_null = match qmode {
                QMode::Decoy => is_decoy[i],
                QMode::Entrapment => is_entrapment[i],
            };
            let current_null = match qmode {
                QMode::Decoy => is_decoy[prev],
                QMode::Entrapment => is_entrapment[prev],
            };
            if s > prev_s || (s == prev_s && incoming_null && !current_null) {
                *slot = i as u32;
            }
        }
    }
    drop(ids);
    best_row.retain(|&r| r != u32::MAX);
    best_row.shrink_to_fit();
    let qv = match qmode {
        QMode::Decoy => target_decoy_q_by(best_row.len(), |k| {
            let r = best_row[k] as usize;
            (scores[r], is_decoy[r])
        }),
        QMode::Entrapment => entrapment_q_by(best_row.len(), ratio, |k| {
            let r = best_row[k] as usize;
            (scores[r], is_entrapment[r], is_real[r])
        }),
    };
    let mut out = vec![1.0f64; n];
    for (&r, q) in best_row.iter().zip(qv) {
        out[r as usize] = q;
    }
    out
}

/// Chunk size for streaming or chunked entrapment Parquet handoff batches (`65_536` rows).
const ENTRAPMENT_BATCH_ROWS: usize = SCORED_CHUNK_ROWS;

struct EntrapmentPaths {
    inp: String,
    outp: String,
}

impl EntrapmentPaths {
    fn new(p: &RescoreParams) -> EntrapmentPaths {
        std::fs::create_dir_all(p.work_dir).ok();
        let named = |tag: &str| EntrapmentPaths {
            inp: format!("{}/entrapment_in_{tag}.parquet", p.work_dir),
            outp: format!("{}/entrapment_out_{tag}.parquet", p.work_dir),
        };
        let taken = |paths: &EntrapmentPaths| {
            std::path::Path::new(&paths.inp).exists() || std::path::Path::new(&paths.outp).exists()
        };
        let mut paths = named(&invocation_tag(p.out));
        for _ in 0..8 {
            if !taken(&paths) {
                break;
            }
            paths = named(&invocation_tag(p.out));
        }
        paths
    }

    fn discard(&self) {
        for f in [&self.inp, &self.outp] {
            let _ = std::fs::remove_file(f);
        }
    }
}

/// Removes entrapment handoff files on drop until [`EntrapmentGuard::keep`] (after spawn).
struct EntrapmentGuard<'a> {
    paths: &'a EntrapmentPaths,
    armed: bool,
}

impl<'a> EntrapmentGuard<'a> {
    fn new(paths: &'a EntrapmentPaths) -> EntrapmentGuard<'a> {
        EntrapmentGuard { paths, armed: true }
    }

    fn keep(&mut self) {
        self.armed = false;
    }
}

impl Drop for EntrapmentGuard<'_> {
    fn drop(&mut self) {
        if self.armed && !keep_handoff() {
            self.paths.discard();
        }
    }
}

fn entrapment_schema(feat_names: &[String]) -> std::sync::Arc<arrow::datatypes::Schema> {
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;
    let mut fields = Vec::with_capacity(5 + feat_names.len());
    fields.push(Field::new("row_id", DataType::UInt32, false));
    fields.push(Field::new("candidate_id", DataType::UInt32, false));
    fields.push(Field::new("base_peptide_id", DataType::UInt32, false));
    fields.push(Field::new("is_entrapment", DataType::Int32, false));
    fields.push(Field::new("is_decoy", DataType::Int32, false));
    for name in feat_names {
        fields.push(Field::new(name, DataType::Float32, false));
    }
    Arc::new(Schema::new(fields))
}

fn entrapment_meta_arrays(
    start: usize,
    end: usize,
    cid: &[u32],
    base: &[u32],
    is_entrapment: &[bool],
    is_decoy: &[bool],
) -> [arrow::array::ArrayRef; 5] {
    use arrow::array::{ArrayRef, Int32Array, UInt32Array};
    use std::sync::Arc;
    let row_id: ArrayRef = Arc::new(UInt32Array::from_iter_values(
        (start..end).map(|i| i as u32),
    ));
    let cid_arr: ArrayRef = Arc::new(UInt32Array::from_iter_values(
        cid[start..end].iter().copied(),
    ));
    let base_arr: ArrayRef = Arc::new(UInt32Array::from_iter_values(
        base[start..end].iter().copied(),
    ));
    let ent_arr: ArrayRef = Arc::new(Int32Array::from_iter_values(
        is_entrapment[start..end].iter().map(|&b| i32::from(b)),
    ));
    let dec_arr: ArrayRef = Arc::new(Int32Array::from_iter_values(
        is_decoy[start..end].iter().map(|&b| i32::from(b)),
    ));
    [row_id, cid_arr, base_arr, ent_arr, dec_arr]
}

/// Streaming Parquet writer for `entrapment_worker.py` (`RS-05`).
/// Exact wire schema: `row_id`, `candidate_id`, `base_peptide_id`, `is_entrapment`, `is_decoy`,
/// then `feat_names[0..nf]` as `Float32`, with `HANDOFF_ROW_GROUP_ROWS` row groups.
struct EntrapmentHandoffWriter<'a> {
    schema: std::sync::Arc<arrow::datatypes::Schema>,
    writer: mumdia_io::table::BatchWriter,
    cols: Vec<Vec<f32>>,
    col_rows: usize,
    block_start: usize,
    rows: u64,
    wrote_any: bool,
    cid: &'a [u32],
    base: &'a [u32],
    is_entrapment: &'a [bool],
    is_decoy: &'a [bool],
}

impl<'a> EntrapmentHandoffWriter<'a> {
    fn new(
        paths: &EntrapmentPaths,
        feat_names: &[String],
        cid: &'a [u32],
        base: &'a [u32],
        is_entrapment: &'a [bool],
        is_decoy: &'a [bool],
    ) -> Result<EntrapmentHandoffWriter<'a>> {
        let schema = entrapment_schema(feat_names);
        let writer = mumdia_io::table::BatchWriter::with_row_group_rows(
            &paths.inp,
            schema.clone(),
            HANDOFF_ROW_GROUP_ROWS,
        )?;
        Ok(EntrapmentHandoffWriter {
            schema,
            writer,
            cols: vec![Vec::new(); feat_names.len()],
            col_rows: 0,
            block_start: 0,
            rows: 0,
            wrote_any: false,
            cid,
            base,
            is_entrapment,
            is_decoy,
        })
    }

    fn push_batch(&mut self, b: &FeatureBatch<'_>) -> Result<()> {
        let mut lo = 0usize;
        while lo < b.rows {
            let take = (ENTRAPMENT_BATCH_ROWS - self.col_rows).min(b.rows - lo);
            let hi = lo + take;
            self.cols.par_iter_mut().enumerate().for_each(|(j, col)| {
                if col.capacity() == 0 {
                    col.reserve_exact(ENTRAPMENT_BATCH_ROWS);
                }
                b.extend_column(j, lo, hi, col);
            });
            self.col_rows += take;
            self.rows += take as u64;
            lo = hi;
            if self.col_rows >= ENTRAPMENT_BATCH_ROWS {
                self.flush_block()?;
            }
        }
        Ok(())
    }

    fn flush_block(&mut self) -> Result<()> {
        use arrow::array::ArrayRef;
        use arrow::record_batch::RecordBatch;
        use std::sync::Arc;
        if self.col_rows == 0 && self.wrote_any {
            return Ok(());
        }
        let start = self.block_start;
        let end = start + self.col_rows;
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(5 + self.cols.len());
        arrays.extend(entrapment_meta_arrays(
            start,
            end,
            self.cid,
            self.base,
            self.is_entrapment,
            self.is_decoy,
        ));
        for col in self.cols.iter_mut().map(std::mem::take) {
            arrays.push(Arc::new(Float32Array::from(col)));
        }
        self.writer
            .write(&RecordBatch::try_new(self.schema.clone(), arrays)?)?;
        self.col_rows = 0;
        self.block_start = end;
        self.wrote_any = true;
        Ok(())
    }

    fn finish(mut self) -> Result<u64> {
        self.flush_block()?;
        self.writer.close()
    }

    fn write_from_matrix(
        paths: &EntrapmentPaths,
        feat_names: &[String],
        cid: &[u32],
        base: &[u32],
        is_entrapment: &[bool],
        is_decoy: &[bool],
        matrix: &FeatureMatrix,
    ) -> Result<u64> {
        use arrow::array::ArrayRef;
        use arrow::record_batch::RecordBatch;
        use std::sync::Arc;
        let schema = entrapment_schema(feat_names);
        let mut writer = mumdia_io::table::BatchWriter::with_row_group_rows(
            &paths.inp,
            schema.clone(),
            HANDOFF_ROW_GROUP_ROWS,
        )?;
        let n = cid.len();
        let nf = feat_names.len();
        let mut start = 0usize;
        loop {
            let end = (start + ENTRAPMENT_BATCH_ROWS).min(n);
            let k = end - start;
            let cols = transpose_block(matrix.row_slice(start, end), nf, k);
            let mut arrays: Vec<ArrayRef> = Vec::with_capacity(5 + nf);
            arrays.extend(entrapment_meta_arrays(
                start,
                end,
                cid,
                base,
                is_entrapment,
                is_decoy,
            ));
            for col in cols {
                arrays.push(Arc::new(Float32Array::from(col)));
            }
            writer.write(&RecordBatch::try_new(schema.clone(), arrays)?)?;
            start = end;
            if start >= n {
                break;
            }
        }
        writer.close()
    }
}

/// Run the entrapment GBM sidecar: stream or chunk-write a Parquet of meta + `Float32`
/// features, release `feats` (and Pass 1 metadata when `release_meta_before_spawn`) before
/// spawning `entrapment_worker.py`, and read back aligned `score`s.
#[allow(clippy::too_many_arguments)]
fn run_entrapment_gbm(
    p: &RescoreParams,
    feat_names: &[String],
    n_rows: usize,
    cid_slot: &mut Option<Vec<u32>>,
    base_slot: &mut Option<Vec<u32>>,
    is_decoy_slot: &mut Option<Vec<bool>>,
    prelim_slot: &mut Option<Vec<f64>>,
    protein_slot: &mut Option<InternedStr>,
    flags_slot: &mut Option<(Vec<bool>, Vec<bool>)>,
    feats: &mut Option<FeatureMatrix>,
    release_meta_before_spawn: bool,
    prewritten: Option<EntrapmentPaths>,
) -> Result<Vec<f64>> {
    let python = p
        .cfg
        .python
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("classifier=entrapment GBM requires rescore.python"))?;
    let paths = match prewritten {
        Some(paths) => paths,
        None => {
            let paths = EntrapmentPaths::new(p);
            check_sidecar_space(
                p.work_dir,
                n_rows,
                feat_names.len(),
                HandoffFormat::Parquet,
                false,
            )?;
            let written = (|| {
                let cid = cid_slot.as_deref().ok_or_else(|| {
                    anyhow!("rescore: candidate_id released before entrapment handoff")
                })?;
                let base = base_slot.as_deref().ok_or_else(|| {
                    anyhow!("rescore: base_peptide_id released before entrapment handoff")
                })?;
                let is_decoy = is_decoy_slot
                    .as_deref()
                    .ok_or_else(|| anyhow!("rescore: labels released before entrapment handoff"))?;
                let (is_entrapment, _) = flags_slot.as_ref().ok_or_else(|| {
                    anyhow!("rescore: entrapment flags released before entrapment handoff")
                })?;
                let matrix = feats.as_ref().ok_or_else(|| {
                    anyhow!("rescore: feature matrix released before entrapment handoff")
                })?;
                EntrapmentHandoffWriter::write_from_matrix(
                    &paths,
                    feat_names,
                    cid,
                    base,
                    is_entrapment,
                    is_decoy,
                    matrix,
                )
            })();
            if let Err(e) = written {
                paths.discard();
                return Err(e);
            }
            paths
        }
    };
    let mut unread = EntrapmentGuard::new(&paths);

    // Release the feature matrix (and under `strict=true`, Pass 1 metadata reloaded in
    // Phase 3) before spawning Python so live Rust heap stays minimal across training.
    if let Some(bytes) = feats.as_ref().map(|m| m.bytes()) {
        *feats = None;
        tracing::info!(
            released = %human_bytes(bytes as f64),
            "rescore: released the engine's feature matrix for the entrapment sidecar run"
        );
    }
    if release_meta_before_spawn {
        *is_decoy_slot = None;
        *base_slot = None;
        *prelim_slot = None;
        *cid_slot = None;
        *protein_slot = None;
        *flags_slot = None;
    }

    let script = crate::sidecar::resolve_script(p.script_dir, "entrapment_worker.py");
    let status = std::process::Command::new(python)
        .arg(&script)
        .arg(&paths.inp)
        .arg(&paths.outp)
        .arg(p.cfg.folds.to_string())
        .env("PYTHONUTF8", "1")
        .status()?;
    unread.keep();
    if !status.success() {
        anyhow::bail!("entrapment worker exited with {status}");
    }

    let t = TableFile::open(&paths.outp)?;
    let orid = t.u32("row_id")?;
    let osc = t.f64("score")?;
    let aligned = align_sidecar_scores(&orid, &osc, n_rows, "entrapment_worker")?;
    drop(t);
    remove_sidecar_files(&[&paths.inp, &paths.outp], keep_handoff());
    Ok(aligned)
}

/// The feature matrix, for the paths that read it.
///
/// It is absent when features were streamed directly into a sidecar handoff (`strict` with
/// a PIN sidecar), on empty or `few_decoys` pools (validated in a zero-alloc stream), or
/// after `run_pin_sidecar` released it prior to spawning the worker. Every caller here is
/// on a native/entrapment path or a `!strict` fallback that reloads on demand first.
fn kept_matrix(slot: &Option<FeatureMatrix>) -> &FeatureMatrix {
    slot.as_ref().expect(
        "the feature matrix must be loaded (or reloaded on non-strict fallback) before calling \
         kept_matrix",
    )
}

/// ~250k rows x 387 f32 is about 390 MB per batch, which keeps the encoder's working set
/// modest.
///
/// The staging layout says a smaller block should be faster and the end-to-end measurement
/// says nothing at all, so the constant stays where it is for want of a reason to move it.
///
/// `flush_block` stages rows row-major and then gathers 387 columns back out at a
/// 1,548-byte stride, so every element read costs a 64-byte line, and making the block
/// L2-resident really does make THAT loop cheaper. `handoff_block_size_end_to_end`
/// (262,144 rows x 387 f32, release, s/Mrow, MINIMUM over three repetitions in each of
/// three whole runs, on a machine that was carrying other work):
///
/// ```text
///   block     end to end   transpose only
///   250,000        5.99         2.32
///   131,072        6.03         1.51
///    65,536        5.06          -
///    16,384        5.03         1.32
///     4,096        5.51         0.35
///     1,024        6.50         0.18
/// ```
///
/// The transpose in isolation is strongly block-dependent, reproduces in every run, and is
/// 13x cheaper at 1,024 than at 250,000. End to end it does not survive: the six arms span
/// 5.03-6.50 with no monotone trend, and the spread of one arm across whole runs (up to
/// 1.45x; 131,072 measured 6.03, 7.33 and 8.72) is larger than the spread between arms
/// (1.29x). The transpose is real and it is not the binding cost; the parquet encoder is.
///
/// This does NOT reproduce an earlier reading of the same benchmark that had 250,000 at
/// 5.3 s/Mrow and 4,096 at 9.2, i.e. 1.7x slower, and the difference is not the benchmark's
/// arm bias: the pre-fix benchmark (every arm paying a 250,000-row staging reservation
/// before `with_block_rows` replaced it) run on this machine in the same session gives
/// 250,000 at 7.06 and 4,096 at 7.05. Treat the block size as unmeasured rather than
/// settled, and do not quote a ratio from one run of this benchmark.
///
/// The memory is 387 MB of staged f32 PLUS the columnar copy `flush_block` gathers out of
/// it -- all 387 `Vec<f32>` are live until `RecordBatch::try_new` -- so the transient is
/// ~774 MB, not 387, against ~12.7 MB at 4,096. That is a real difference and the reason
/// to revisit this; it is not at the measured peak, which is why nobody has. Under
/// `rescore.strict` with `nn_torch` there is no feature matrix at handoff time and the
/// engine sits near 1.4 GB, while the 9.3 GB process-tree peak happens later, inside the
/// worker. Moving the constant also has to answer an output question this note cannot:
/// the batch size is not the row-group size, but nothing here pins that the handoff's
/// BYTES are independent of how rows are fed to the arrow writer.
const HANDOFF_BATCH_ROWS: usize = 250_000;
/// Row groups are capped well below the batch: the worker reads this file back with
/// `ParquetFile.iter_batches`, which decodes a whole row group before it slices batches out
/// of it, so at parquet's default 1,048,576-row groups the load transient was 1.6 GB of
/// Arrow buffers per group on top of the matrix. 131,072 rows x 387 f32 is 200 MB.
const HANDOFF_ROW_GROUP_ROWS: usize = 131_072;

/// The parquet encoding's state. Boxed in `HandoffSink` because the arrow writer it owns
/// dwarfs a `BufWriter`.
struct ParquetHandoff {
    schema: std::sync::Arc<arrow::datatypes::Schema>,
    writer: mumdia_io::table::BatchWriter,
    /// Row-major staging buffer for the current block, transposed to columns on flush
    /// ([`HandoffWriter::push_row`], the matrix path).
    stage: Vec<f32>,
    /// Column-major staging for the current block, one vector per feature, moved into the
    /// batch on flush without a transpose ([`HandoffWriter::push_batch`], the stream).
    /// A block is staged one way or the other, never both.
    cols: Vec<Vec<f32>>,
    /// Rows staged in `cols`.
    col_rows: usize,
    block_start: usize,
}

enum HandoffSink {
    Parquet(Box<ParquetHandoff>),
    Pin(std::io::BufWriter<std::fs::File>),
    Raw(Box<RawHandoff>),
}

/// Rows buffered by [`RawHandoff::push_row`] before submitting a batch to the writer thread.
const RAW_PUSH_ROW_BATCH: usize = 4096;

/// The raw handoff's state (`rescore.handoff = raw`): double-buffered `.npy` writer thread
/// plus per-feature range tracking for the worker's constant-column drop.
/// `Drop` closes `tx_work` and joins the writer thread so the OS file handle is closed before
/// any caller calls `remove_file` (required on Windows to avoid sharing violations).
struct RawHandoff {
    tx_work: Option<std::sync::mpsc::SyncSender<(Vec<f32>, usize)>>,
    rx_free: std::sync::mpsc::Receiver<Vec<f32>>,
    writer: Option<std::thread::JoinHandle<Result<std::io::BufWriter<std::fs::File>>>>,
    matrix_path: String,
    meta_path: String,
    desc_path: String,
    /// Rows the `.npy` header declares: the metadata columns' length.
    rows_expected: usize,
    nf: usize,
    /// Per-feature minimum and maximum under `f32::total_cmp`, so the result does not
    /// depend on the order the values are seen in, a signed zero included. A NaN is left
    /// out, as a parquet footer's statistics leave it out; the stage refuses non-finite
    /// features before any reaches a handoff, so none should arrive.
    min: Vec<f32>,
    max: Vec<f32>,
    /// Active row-major staging buffer (buffer A); recycled with buffer B via channels.
    block: Vec<f32>,
    /// Rows currently appended into `block` by `push_row`.
    row_buf_len: usize,
}

impl Drop for RawHandoff {
    fn drop(&mut self) {
        drop(self.tx_work.take());
        if let Some(h) = self.writer.take() {
            let _ = h.join();
        }
    }
}

fn write_f32_le(
    matrix: &mut std::io::BufWriter<std::fs::File>,
    vals: &[f32],
    be_scratch: &mut Vec<u8>,
) -> Result<()> {
    use std::io::Write as _;
    if vals.is_empty() {
        return Ok(());
    }
    if cfg!(target_endian = "little") {
        use arrow::datatypes::ToByteSlice as _;
        matrix.write_all(vals.to_byte_slice())?;
        return Ok(());
    }
    const VALUES: usize = 1 << 14;
    be_scratch.clear();
    be_scratch.resize(vals.len() * 4, 0);
    be_scratch
        .par_chunks_mut(VALUES * 4)
        .zip(vals.par_chunks(VALUES))
        .for_each(|(out, chunk)| {
            for (o, v) in out.chunks_exact_mut(4).zip(chunk) {
                o.copy_from_slice(&v.to_le_bytes());
            }
        });
    matrix.write_all(be_scratch)?;
    Ok(())
}

/// The format tag and version of a raw handoff's description; the worker refuses any
/// other.
const RAW_HANDOFF_FORMAT: &str = "mumdia-raw-f32";
const RAW_HANDOFF_VERSION: u32 = 2;

/// The `.npy` version 1.0 header of a C-order little-endian f32 matrix, padded with spaces
/// to a multiple of 64 bytes as numpy writes it.
fn npy_header(rows: usize, cols: usize) -> Vec<u8> {
    let dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
    let unpadded = 10 + dict.len() + 1;
    let pad = (64 - unpadded % 64) % 64;
    let header_len = u16::try_from(dict.len() + pad + 1).expect("an npy header of a 2-d shape");
    let mut h = Vec::with_capacity(unpadded + pad);
    h.extend_from_slice(b"\x93NUMPY");
    h.extend_from_slice(&[1, 0]);
    h.extend_from_slice(&header_len.to_le_bytes());
    h.extend_from_slice(dict.as_bytes());
    h.resize(h.len() + pad, b' ');
    h.push(b'\n');
    h
}

/// `a` or `b`, whichever `f32::total_cmp` orders first (last for `total_max`); a NaN `b`
/// leaves `a`.
fn total_min(a: f32, b: f32) -> f32 {
    if !b.is_nan() && b.total_cmp(&a).is_lt() {
        b
    } else {
        a
    }
}

fn total_max(a: f32, b: f32) -> f32 {
    if !b.is_nan() && b.total_cmp(&a).is_gt() {
        b
    } else {
        a
    }
}

impl RawHandoff {
    fn create(paths: &SidecarPaths, nf: usize, rows: usize) -> Result<RawHandoff> {
        use std::io::Write as _;
        let (matrix_path, meta_path) = paths
            .raw_files()
            .ok_or_else(|| anyhow!("{} is not a raw handoff description", paths.handoff))?;
        let mut matrix = std::io::BufWriter::with_capacity(
            1 << 22,
            std::fs::File::create(&matrix_path)
                .with_context(|| format!("creating the raw handoff matrix {matrix_path}"))?,
        );
        matrix.write_all(&npy_header(rows, nf))?;
        let (tx_work, rx_work) = std::sync::mpsc::sync_channel::<(Vec<f32>, usize)>(1);
        let (tx_free, rx_free) = std::sync::mpsc::sync_channel::<Vec<f32>>(1);
        let _ = tx_free.send(Vec::new());
        let writer = std::thread::Builder::new()
            .name("mumdia-raw-handoff".to_string())
            .spawn(move || -> Result<std::io::BufWriter<std::fs::File>> {
                let mut be_scratch = Vec::new();
                while let Ok((buf, need)) = rx_work.recv() {
                    write_f32_le(&mut matrix, &buf[..need], &mut be_scratch)?;
                    if tx_free.send(buf).is_err() {
                        break;
                    }
                }
                Ok(matrix)
            })
            .context("spawning raw handoff writer thread")?;
        Ok(RawHandoff {
            tx_work: Some(tx_work),
            rx_free,
            writer: Some(writer),
            matrix_path,
            meta_path,
            desc_path: paths.handoff.clone(),
            rows_expected: rows,
            nf,
            min: vec![f32::INFINITY; nf],
            max: vec![f32::NEG_INFINITY; nf],
            block: Vec::new(),
            row_buf_len: 0,
        })
    }

    fn join_writer_err(&mut self) -> anyhow::Error {
        drop(self.tx_work.take());
        match self.writer.take() {
            Some(h) => match h.join() {
                Ok(Err(e)) => e,
                Ok(Ok(_)) => anyhow!("raw handoff writer thread closed unexpectedly"),
                Err(_) => anyhow!("raw handoff writer thread panicked"),
            },
            None => anyhow!("raw handoff writer thread already stopped"),
        }
    }

    fn submit_block(&mut self, need: usize) -> Result<()> {
        if need == 0 {
            return Ok(());
        }
        let next_buf = match self.rx_free.recv() {
            Ok(buf) => buf,
            Err(_) => return Err(self.join_writer_err()),
        };
        let full = std::mem::replace(&mut self.block, next_buf);
        if self
            .tx_work
            .as_ref()
            .expect("writer channel active")
            .send((full, need))
            .is_err()
        {
            return Err(self.join_writer_err());
        }
        Ok(())
    }

    fn push_row(&mut self, values: &[f32]) -> Result<()> {
        if self.nf == 0 {
            return Ok(());
        }
        if self.row_buf_len == 0 {
            self.block.clear();
        }
        let row = &values[..self.nf];
        for (j, &v) in row.iter().enumerate() {
            self.min[j] = total_min(self.min[j], v);
            self.max[j] = total_max(self.max[j], v);
        }
        self.block.extend_from_slice(row);
        self.row_buf_len += 1;
        if self.row_buf_len >= RAW_PUSH_ROW_BATCH {
            let need = self.row_buf_len * self.nf;
            self.row_buf_len = 0;
            self.submit_block(need)?;
        }
        Ok(())
    }

    /// Single fused parallel pass over a decoded batch: 64x16 cache-tiled transpose,
    /// `total_min`/`total_max`, and optional early `first_non_finite` validation before
    /// updating ranges or handing the buffer to the background writer thread.
    fn push_batch_inner(
        &mut self,
        b: &FeatureBatch<'_>,
        validate: Option<(Option<usize>, &[String])>,
    ) -> Result<()> {
        debug_assert_eq!(self.row_buf_len, 0, "do not mix push_row and push_batch");
        let (nf, k) = (self.nf, b.rows);
        if k == 0 || nf == 0 {
            if let Some((bad_scalar, feat_names)) = validate {
                if bad_scalar.is_some_and(|sr| sr < b.first_row + b.rows) {
                    bail_non_finite(None, bad_scalar, feat_names)?;
                }
            }
            return Ok(());
        }
        let need = k * nf;
        if self.block.len() < need {
            self.block.resize(need, 0.0);
        }
        let (bad_feature, ranges) =
            b.transpose_tiled_into(&mut self.block[..need], true, validate.is_some());
        if let Some((bad_scalar, feat_names)) = validate {
            if bad_feature.is_some()
                || bad_scalar.is_some_and(|scalar_row| scalar_row < b.first_row + b.rows)
            {
                bail_non_finite(bad_feature, bad_scalar, feat_names)?;
            }
        }
        for (j, (lo, hi)) in ranges.into_iter().enumerate() {
            self.min[j] = total_min(self.min[j], lo);
            self.max[j] = total_max(self.max[j], hi);
        }
        self.submit_block(need)
    }

    /// Close the matrix, write the minimal 2-column v2 metadata parquet (`Label: Int8`,
    /// `fold_key: UInt32`), then the description: the file the worker is given is the last
    /// one written, so its presence says the others are whole.
    fn finish(
        mut self,
        rows: u64,
        feat_names: &[String],
        is_decoy: &[bool],
        fold_key: &[u32],
        dropped_constant_cols: &[String],
    ) -> Result<u64> {
        use arrow::array::{ArrayRef, Int8Array, UInt32Array};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;
        use std::io::Write as _;
        use std::sync::Arc;
        if self.row_buf_len > 0 {
            let need = self.row_buf_len * self.nf;
            self.row_buf_len = 0;
            self.submit_block(need)?;
        }
        drop(self.tx_work.take());
        let mut matrix = match self.writer.take() {
            Some(h) => h
                .join()
                .map_err(|_| anyhow!("raw handoff writer thread panicked"))??,
            None => anyhow::bail!("raw handoff writer thread already closed"),
        };
        matrix.flush()?;
        drop(matrix);
        let matrix_path = &self.matrix_path;
        let meta_path = &self.meta_path;
        let desc_path = &self.desc_path;
        let rows_expected = self.rows_expected;
        let min = &self.min;
        let max = &self.max;
        if rows as usize != rows_expected {
            anyhow::bail!(
                "the raw handoff {matrix_path} declares {rows_expected} rows and {rows} were \
                 written"
            );
        }
        anyhow::ensure!(
            fold_key.len() == rows_expected,
            "the raw handoff {matrix_path} has {} fold keys for {rows_expected} rows",
            fold_key.len()
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("Label", DataType::Int8, false),
            Field::new("fold_key", DataType::UInt32, false),
        ]));
        let mut w = mumdia_io::table::BatchWriter::with_row_group_rows(
            meta_path,
            schema.clone(),
            HANDOFF_ROW_GROUP_ROWS,
        )?;
        let n = rows_expected;
        let mut start = 0usize;
        while start < n {
            let end = (start + HANDOFF_BATCH_ROWS).min(n);
            let label: ArrayRef = Arc::new(Int8Array::from_iter_values(
                is_decoy[start..end]
                    .iter()
                    .map(|&d| if d { -1i8 } else { 1i8 }),
            ));
            let fk: ArrayRef = Arc::new(UInt32Array::from_iter_values(
                fold_key[start..end].iter().copied(),
            ));
            w.write(&RecordBatch::try_new(schema.clone(), vec![label, fk])?)?;
            start = end;
        }
        w.close()?;
        let file_name = |p: &str| {
            std::path::Path::new(p)
                .file_name()
                .map(|f| f.to_string_lossy().into_owned())
                .unwrap_or_else(|| p.to_string())
        };
        let bounds = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| f64::from(x)).collect() };
        mumdia_io::json::write_json(
            desc_path,
            &json!({
                "format": RAW_HANDOFF_FORMAT,
                "version": RAW_HANDOFF_VERSION,
                "rows": n,
                "features": feat_names,
                "dropped_constant_cols": dropped_constant_cols,
                "features_file": file_name(matrix_path),
                "metadata_file": file_name(meta_path),
                "row_group_rows": HANDOFF_ROW_GROUP_ROWS,
                // Nothing reads the matrix after the worker unless the files are kept, so
                // the worker may standardise it where it lies instead of copying it.
                "in_place": !keep_handoff(),
                "min": bounds(min),
                "max": bounds(max),
            }),
        )?;
        Ok(rows)
    }
}

/// The handoff's metadata fields: the five before the features and the two after.
fn handoff_meta_fields() -> (Vec<arrow::datatypes::Field>, Vec<arrow::datatypes::Field>) {
    use arrow::datatypes::{DataType, Field};
    (
        vec![
            Field::new("SpecId", DataType::Utf8, false),
            Field::new("Label", DataType::Int32, false),
            Field::new("ScanNr", DataType::Int32, false),
            Field::new("ExpMass", DataType::Float64, false),
            Field::new("CalcMass", DataType::Float64, false),
        ],
        vec![
            Field::new("Peptide", DataType::Utf8, false),
            Field::new("Proteins", DataType::Utf8, false),
        ],
    )
}

/// `SpecId`, `Label`, `ScanNr`, `ExpMass`, `CalcMass` of flat rows `start..end`.
///
/// SpecId / ScanNr key on the row index, NOT candidate_id: candidate_id is the library
/// index and repeats across runs, so an experiment-wide table would collide.
fn handoff_meta_head(
    start: usize,
    end: usize,
    is_decoy: &[bool],
    mz: &[f64],
) -> Result<Vec<arrow::array::ArrayRef>> {
    use arrow::array::{ArrayRef, Int32Array};
    use std::sync::Arc;
    let k = end - start;
    // One text buffer per block rather than one `String` per row. The values are the
    // same, so the array and the file are too.
    let spec: ArrayRef = Arc::new(string_column(k, 12, |r, s| {
        use std::fmt::Write as _;
        let _ = write!(s, "psm_{}", start + r);
    })?);
    let label: ArrayRef = Arc::new(Int32Array::from(
        (start..end)
            .map(|i| if is_decoy[i] { -1 } else { 1 })
            .collect::<Vec<_>>(),
    ));
    let scan: ArrayRef = Arc::new(Int32Array::from(
        (start..end).map(|i| i as i32).collect::<Vec<_>>(),
    ));
    // `ExpMass` and `CalcMass` are the same values: one array in both slots, which writes
    // the same bytes as two copies (`a_shared_column_array_writes_the_same_parquet_as_two_
    // copies`).
    let mzv: ArrayRef = Arc::new(Float64Array::from(mz[start..end].to_vec()));
    Ok(vec![spec, label, scan, mzv.clone(), mzv])
}

/// `Peptide` and `Proteins` of flat rows `start..end`.
fn handoff_meta_tail(
    start: usize,
    end: usize,
    pform: &StrCol,
    protein: &StrCol,
) -> Result<Vec<arrow::array::ArrayRef>> {
    use arrow::array::ArrayRef;
    use std::sync::Arc;
    let k = end - start;
    let peptide: ArrayRef = Arc::new(string_column(k, 28, |r, s| {
        s.push_str("-.");
        s.push_str(pform.get(start + r));
        s.push_str(".-");
    })?);
    let proteins: ArrayRef = Arc::new(string_column(k, 24, |r, s| {
        s.push_str(protein.get(start + r));
    })?);
    Ok(vec![peptide, proteins])
}

/// Metadata supplied to [`HandoffWriter`]: PIN/Parquet carry full PIN columns, while Raw
/// v2 carries only `Label` (`is_decoy`), `fold_key`, and pre-pruned constant column names.
enum HandoffMeta<'a> {
    Pin {
        is_decoy: &'a [bool],
        pform: &'a StrCol,
        protein: &'a StrCol,
        mz: &'a [f64],
    },
    Raw {
        is_decoy: &'a [bool],
        fold_key: &'a [u32],
        dropped_constant_cols: &'a [String],
    },
}

/// The sidecar handoff file, written one row or batch at a time.
struct HandoffWriter<'a> {
    sink: HandoffSink,
    /// Rows per parquet batch. `HANDOFF_BATCH_ROWS` outside tests.
    block_rows: usize,
    /// Rows accepted so far, so `finish` reports what was written rather than what the
    /// caller's metadata columns happen to be long.
    rows: u64,
    /// Time spent in `flush_block` (transpose, batch build, encode), for the phase log.
    encode: std::time::Duration,
    feat_names: &'a [String],
    meta: HandoffMeta<'a>,
}

impl<'a> HandoffWriter<'a> {
    fn new(
        paths: &SidecarPaths,
        feat_names: &'a [String],
        meta: HandoffMeta<'a>,
    ) -> Result<HandoffWriter<'a>> {
        use arrow::datatypes::{DataType, Field, Schema};
        use std::io::Write as _;
        use std::sync::Arc;

        let sink = if paths.kind == HandoffKind::Raw {
            let HandoffMeta::Raw { is_decoy, .. } = meta else {
                anyhow::bail!("rescore: raw handoff requires HandoffMeta::Raw");
            };
            HandoffSink::Raw(Box::new(RawHandoff::create(
                paths,
                feat_names.len(),
                is_decoy.len(),
            )?))
        } else if paths.kind == HandoffKind::Parquet {
            anyhow::ensure!(
                matches!(meta, HandoffMeta::Pin { .. }),
                "rescore: parquet handoff requires HandoffMeta::Pin"
            );
            let (head, tail) = handoff_meta_fields();
            let mut fields: Vec<Field> = head;
            for n in feat_names {
                fields.push(Field::new(n, DataType::Float32, false));
            }
            fields.extend(tail);
            let schema = Arc::new(Schema::new(fields));
            let writer = mumdia_io::table::BatchWriter::with_row_group_rows(
                &paths.handoff,
                schema.clone(),
                HANDOFF_ROW_GROUP_ROWS,
            )?;
            HandoffSink::Parquet(Box::new(ParquetHandoff {
                schema,
                writer,
                stage: Vec::new(),
                cols: vec![Vec::new(); feat_names.len()],
                col_rows: 0,
                block_start: 0,
            }))
        } else {
            anyhow::ensure!(
                matches!(meta, HandoffMeta::Pin { .. }),
                "rescore: PIN handoff requires HandoffMeta::Pin"
            );
            let mut w =
                std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&paths.handoff)?);
            w.write_all(b"SpecId\tLabel\tScanNr\tExpMass\tCalcMass\t")?;
            w.write_all(feat_names.join("\t").as_bytes())?;
            w.write_all(b"\tPeptide\tProteins\n")?;
            HandoffSink::Pin(w)
        };
        Ok(HandoffWriter {
            sink,
            block_rows: HANDOFF_BATCH_ROWS,
            rows: 0,
            encode: std::time::Duration::ZERO,
            feat_names,
            meta,
        })
    }

    #[cfg(test)]
    fn with_block_rows(mut self, rows: usize) -> Self {
        self.block_rows = rows.max(1);
        self
    }

    fn push_row(&mut self, i: usize, values: &[f32]) -> Result<()> {
        use std::io::Write as _;
        let nf = self.feat_names.len();
        self.rows += 1;
        match &mut self.sink {
            HandoffSink::Parquet(pq) => {
                debug_assert_eq!(pq.col_rows, 0, "a block is staged by rows or by columns");
                if pq.stage.capacity() == 0 {
                    pq.stage
                        .reserve_exact(self.block_rows.saturating_mul(nf.max(1)));
                }
                pq.stage.extend_from_slice(&values[..nf]);
                if pq.stage.len() >= self.block_rows.saturating_mul(nf.max(1)) {
                    self.flush_block()?;
                }
                Ok(())
            }
            HandoffSink::Raw(raw) => {
                let t = std::time::Instant::now();
                raw.push_row(values)?;
                self.encode += t.elapsed();
                Ok(())
            }
            HandoffSink::Pin(w) => {
                let HandoffMeta::Pin {
                    is_decoy,
                    pform,
                    protein,
                    mz,
                } = self.meta
                else {
                    unreachable!("checked in HandoffWriter::new");
                };
                let lab = if is_decoy[i] { -1 } else { 1 };
                write!(w, "psm_{}\t{}\t{}\t{:.5}\t{:.5}\t", i, lab, i, mz[i], mz[i])?;
                for v in values.iter().take(nf) {
                    write!(w, "{:.6}\t", v)?;
                }
                writeln!(
                    w,
                    "-.{}.-\t{}",
                    crate::protein_annotations::tsv_safe(pform.get(i)),
                    crate::protein_annotations::tsv_safe(protein.get(i))
                )?;
                Ok(())
            }
        }
    }

    fn push_batch_validated(
        &mut self,
        b: &FeatureBatch<'_>,
        bad_scalar: Option<usize>,
        feat_names: &[String],
    ) -> Result<()> {
        if let HandoffSink::Raw(raw) = &mut self.sink {
            let t = std::time::Instant::now();
            raw.push_batch_inner(b, Some((bad_scalar, feat_names)))?;
            self.rows += b.rows as u64;
            self.encode += t.elapsed();
            return Ok(());
        }
        let bad_feature = b.first_non_finite();
        if bad_feature.is_some()
            || bad_scalar.is_some_and(|scalar_row| scalar_row < b.first_row + b.rows)
        {
            bail_non_finite(bad_feature, bad_scalar, feat_names)?;
        }
        self.push_batch(b)
    }

    fn push_batch(&mut self, b: &FeatureBatch<'_>) -> Result<()> {
        if let HandoffSink::Raw(raw) = &mut self.sink {
            let t = std::time::Instant::now();
            raw.push_batch_inner(b, None)?;
            self.rows += b.rows as u64;
            self.encode += t.elapsed();
            return Ok(());
        }
        if !matches!(self.sink, HandoffSink::Parquet(_)) {
            let mut row = vec![0.0f32; self.feat_names.len()];
            for k in 0..b.rows {
                b.row_into(k, &mut row);
                self.push_row(b.first_row + k, &row)?;
            }
            return Ok(());
        }
        let block_rows = self.block_rows;
        let mut lo = 0usize;
        while lo < b.rows {
            let HandoffSink::Parquet(pq) = &mut self.sink else {
                unreachable!("checked above");
            };
            debug_assert!(
                pq.stage.is_empty(),
                "a block is staged by rows or by columns"
            );
            let take = (block_rows - pq.col_rows).min(b.rows - lo);
            let hi = lo + take;
            pq.cols.par_iter_mut().enumerate().for_each(|(j, col)| {
                if col.capacity() == 0 {
                    col.reserve_exact(block_rows);
                }
                b.extend_column(j, lo, hi, col);
            });
            pq.col_rows += take;
            self.rows += take as u64;
            lo = hi;
            if pq.col_rows >= block_rows {
                self.flush_block()?;
            }
        }
        Ok(())
    }

    fn flush_block(&mut self) -> Result<()> {
        use arrow::array::{ArrayRef, Float32Array};
        use arrow::record_batch::RecordBatch;
        use std::sync::Arc;

        let nf = self.feat_names.len();
        let HandoffSink::Parquet(pq) = &mut self.sink else {
            return Ok(());
        };
        if pq.stage.is_empty() && pq.col_rows == 0 {
            return Ok(());
        }
        let HandoffMeta::Pin {
            is_decoy,
            pform,
            protein,
            mz,
        } = self.meta
        else {
            unreachable!("checked in HandoffWriter::new");
        };
        let t = std::time::Instant::now();
        let start = pq.block_start;
        let k = if pq.col_rows > 0 {
            pq.col_rows
        } else {
            pq.stage.len() / nf.max(1)
        };
        let end = start + k;
        let features: Vec<Vec<f32>> = if pq.col_rows > 0 {
            pq.cols.iter_mut().map(std::mem::take).collect()
        } else {
            transpose_block(&pq.stage, nf, k)
        };
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(nf + 7);
        arrays.extend(handoff_meta_head(start, end, is_decoy, mz)?);
        for col in features {
            arrays.push(Arc::new(Float32Array::from(col)));
        }
        arrays.extend(handoff_meta_tail(start, end, pform, protein)?);
        pq.writer
            .write(&RecordBatch::try_new(pq.schema.clone(), arrays)?)?;
        pq.stage.clear();
        pq.col_rows = 0;
        pq.block_start = end;
        self.encode += t.elapsed();
        Ok(())
    }

    #[cfg(test)]
    fn finish(self) -> Result<u64> {
        Ok(self.finish_timed()?.0)
    }

    fn finish_timed(mut self) -> Result<(u64, std::time::Duration)> {
        use std::io::Write as _;
        self.flush_block()?;
        let t = std::time::Instant::now();
        let rows = match self.sink {
            HandoffSink::Parquet(pq) => pq.writer.close()?,
            HandoffSink::Pin(mut w) => {
                w.flush()?;
                self.rows
            }
            HandoffSink::Raw(raw) => {
                let HandoffMeta::Raw {
                    is_decoy,
                    fold_key,
                    dropped_constant_cols,
                } = self.meta
                else {
                    unreachable!("checked in HandoffWriter::new");
                };
                raw.finish(
                    self.rows,
                    self.feat_names,
                    is_decoy,
                    fold_key,
                    dropped_constant_cols,
                )?
            }
        };
        Ok((rows, self.encode + t.elapsed()))
    }
}

/// Write `fold_key` in `HANDOFF_BATCH_ROWS` chunks without cloning the whole `base` slice.
fn write_foldkeys_chunked(path: &str, base: &[u32]) -> Result<u64> {
    use arrow::array::{ArrayRef, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;

    let schema = Arc::new(Schema::new(vec![Field::new(
        "fold_key",
        DataType::UInt32,
        false,
    )]));
    let mut w = mumdia_io::table::BatchWriter::new(path, schema.clone())?;
    let mut start = 0usize;
    loop {
        let end = (start + HANDOFF_BATCH_ROWS).min(base.len());
        let arr: ArrayRef = Arc::new(UInt32Array::from_iter_values(
            base[start..end].iter().copied(),
        ));
        w.write(&RecordBatch::try_new(schema.clone(), vec![arr])?)?;
        start = end;
        if start >= base.len() {
            break;
        }
    }
    w.close()
}

/// Whether `RS-09` footer constant-column pre-pruning is active for raw handoffs.
/// Kept outside `run_pin_sidecar` so the engine env-list test remains exact.
fn raw_drop_constant_enabled(var: impl Fn(&str) -> Option<String>) -> bool {
    if var("MUMDIA_NN_FEATURES").is_some_and(|v| !v.trim().is_empty()) {
        return false;
    }
    match var("MUMDIA_NN_DROP_CONSTANT") {
        None => true,
        Some(v) if v.trim().is_empty() => true,
        Some(v) => v.trim().parse::<i64>().is_ok_and(|x| x != 0),
    }
}

/// Return `(kept_in_schema_order, dropped_in_schema_order)` after NaN-safe, null-safe
/// Parquet footer constant-column pruning (`RS-09`), decoding zero data pages.
fn footer_constant_columns(
    competed: &[String],
    feat_names: &[String],
) -> Result<(Vec<String>, Vec<String>)> {
    use parquet::file::reader::{FileReader, SerializedFileReader};
    use parquet::file::statistics::Statistics;

    #[derive(Clone, Copy)]
    enum ConstState {
        Unseen,
        Const(f32),
        NotConst,
    }

    if feat_names.is_empty() || competed.is_empty() {
        return Ok((feat_names.to_vec(), Vec::new()));
    }
    let mut states = vec![ConstState::Unseen; feat_names.len()];
    for path in competed {
        let file = std::fs::File::open(path).with_context(|| format!("opening {path}"))?;
        let reader = SerializedFileReader::new(file)
            .with_context(|| format!("reading parquet footer {path}"))?;
        let md = reader.metadata();
        let descr = md.file_metadata().schema_descr();
        let mut col_idx = vec![None; feat_names.len()];
        for (fi, name) in feat_names.iter().enumerate() {
            if matches!(states[fi], ConstState::NotConst) {
                continue;
            }
            col_idx[fi] = (0..descr.num_columns()).find(|&j| descr.column(j).name() == name);
            if col_idx[fi].is_none() {
                states[fi] = ConstState::NotConst;
            }
        }
        for g in 0..md.num_row_groups() {
            let rg = md.row_group(g);
            if rg.num_rows() <= 0 {
                continue;
            }
            for (fi, state) in states.iter_mut().enumerate() {
                if matches!(state, ConstState::NotConst) {
                    continue;
                }
                let Some(ci) = col_idx[fi] else {
                    *state = ConstState::NotConst;
                    continue;
                };
                let col = rg.column(ci);
                let Some(st) = col.statistics() else {
                    *state = ConstState::NotConst;
                    continue;
                };
                if st.null_count_opt() != Some(0) || st.nan_count_opt() != Some(0) {
                    *state = ConstState::NotConst;
                    continue;
                }
                let range = match st {
                    Statistics::Float(s) => s.min_opt().zip(s.max_opt()).map(|(&a, &b)| (a, b)),
                    Statistics::Double(s) => s
                        .min_opt()
                        .zip(s.max_opt())
                        .map(|(&a, &b)| (a as f32, b as f32)),
                    _ => None,
                };
                let Some((a, b)) = range else {
                    *state = ConstState::NotConst;
                    continue;
                };
                if !a.is_finite() || !b.is_finite() || a != b {
                    *state = ConstState::NotConst;
                    continue;
                }
                *state = match *state {
                    ConstState::Unseen => ConstState::Const(a),
                    ConstState::Const(prev) if prev == a => ConstState::Const(prev),
                    _ => ConstState::NotConst,
                };
            }
        }
    }
    let mut kept = Vec::with_capacity(feat_names.len());
    let mut dropped = Vec::new();
    for (name, st) in feat_names.iter().zip(states) {
        if matches!(st, ConstState::Const(_)) {
            dropped.push(name.clone());
        } else {
            kept.push(name.clone());
        }
    }
    if dropped.len() == feat_names.len() {
        return Ok((feat_names.to_vec(), Vec::new()));
    }
    Ok((kept, dropped))
}

fn raw_handoff_features(
    competed: &[String],
    feat_names: &[String],
) -> Result<(Vec<String>, Vec<String>)> {
    if !raw_drop_constant_enabled(|k| std::env::var(k).ok()) {
        return Ok((feat_names.to_vec(), Vec::new()));
    }
    let (kept, dropped) = footer_constant_columns(competed, feat_names)?;
    if !dropped.is_empty() {
        info!(
            dropped = dropped.len(),
            kept = kept.len(),
            first = ?dropped.iter().take(6).collect::<Vec<_>>(),
            "rescore: pre-pruned constant feature column(s) from parquet footers before \
             writing raw handoff"
        );
    }
    Ok((kept, dropped))
}

/// The `k` rows of a row-major block of `nf` features as one vector per feature.
///
/// In parallel over tiles of 16 features: a tile's task reads each staged row once, as 64
/// contiguous bytes, and appends one value to each of its 16 columns, where one task per
/// feature re-read every row's cache line for every feature. Each value is copied to its
/// own column in row order, so the columns are the serial loop's exactly.
fn transpose_block(stage: &[f32], nf: usize, k: usize) -> Vec<Vec<f32>> {
    const TILE: usize = 16;
    let tiles: Vec<Vec<Vec<f32>>> = (0..nf.div_ceil(TILE))
        .into_par_iter()
        .map(|t| {
            let c0 = t * TILE;
            let w = TILE.min(nf - c0);
            let mut out: Vec<Vec<f32>> = (0..w).map(|_| Vec::with_capacity(k)).collect();
            for r in 0..k {
                let row = &stage[r * nf + c0..r * nf + c0 + w];
                for (col, &v) in out.iter_mut().zip(row) {
                    col.push(v);
                }
            }
            out
        })
        .collect();
    tiles.into_iter().flatten().collect()
}

/// A `k`-row string column whose row `r` is what `write(r, buf)` appends, built in one
/// text buffer (about `bytes_per_row` bytes a row reserved up front) and one offsets
/// vector, rather than one `String` per row.
fn string_column(
    k: usize,
    bytes_per_row: usize,
    mut write: impl FnMut(usize, &mut String),
) -> Result<arrow::array::StringArray> {
    use arrow::buffer::{Buffer, OffsetBuffer, ScalarBuffer};
    let mut values = String::with_capacity(k.saturating_mul(bytes_per_row));
    let mut offsets: Vec<i32> = Vec::with_capacity(k + 1);
    offsets.push(0);
    for r in 0..k {
        write(r, &mut values);
        offsets.push(
            i32::try_from(values.len())
                .map_err(|_| anyhow!("a handoff string column passed 2 GiB in one block"))?,
        );
    }
    Ok(arrow::array::StringArray::try_new(
        OffsetBuffer::new(ScalarBuffer::from(offsets)),
        Buffer::from(values.into_bytes()),
        None,
    )?)
}

/// Stream the selected feature columns of every competed input, one row at a time, in flat
/// row order, narrowed to f32 exactly as `FeatureMatrix::push` narrows them.
///
/// One pass over just the feature columns. The null policy is unchanged: a null f64 reads
/// as NaN, which the validation then rejects.
///
/// The stage itself reads through [`for_each_feature_batch`], which hands whole decoded
/// batches to the handoff and the matrix; this row form is what the tests and the
/// benchmark compare every consumer against.
#[cfg(test)]
fn for_each_feature_row(
    competed: &[String],
    feat_names: &[String],
    f: impl FnMut(usize, &[f32]) -> Result<()>,
) -> Result<()> {
    // Every feature column of every row: the widest read of the stage.
    for_each_feature_row_with(
        competed,
        feat_names,
        &mumdia_io::table::ScanOptions::default(),
        |_| FEATURE_BATCH_ROWS,
        f,
    )
}

/// [`for_each_feature_row`] under explicit read options and batch sizing, for the
/// benchmark that compares them.
#[cfg(test)]
fn for_each_feature_row_with(
    competed: &[String],
    feat_names: &[String],
    scan: &mumdia_io::table::ScanOptions,
    batch_rows: impl Fn(&TableFile) -> usize,
    mut f: impl FnMut(usize, &[f32]) -> Result<()>,
) -> Result<()> {
    let mut row: Vec<f32> = vec![0.0; feat_names.len()];
    for_each_feature_batch_with(competed, feat_names, scan, batch_rows, None, |b| {
        for k in 0..b.rows {
            b.row_into(k, &mut row);
            f(b.first_row + k, &row)?;
        }
        Ok(())
    })
}

/// One selected feature column of a decoded batch, in its stored width.
///
/// `features` v2 and `psms_competed` v4 store most features as Float32, already narrowed
/// by `v as f32` when they were written; v1 and v3 stored every feature as Float64, and a
/// few columns (`F64_FEATURE_COLUMNS`) are still Float64. Both are read here, so a table of
/// either version gives the classifier the same f32 values.
#[derive(Clone, Copy)]
enum FeatureCol<'a> {
    F64(&'a Float64Array),
    F32(&'a Float32Array),
    Slice(&'a [f32]),
}

impl FeatureCol<'_> {
    /// Value `k`, narrowed: an f64 by `v as f32` and a null as `f64::NAN as f32`, the
    /// expressions the matrix path narrowed through, and an f32 as stored (a null as
    /// `f32::NAN`, the same bits).
    #[inline]
    fn value(self, k: usize) -> f32 {
        match self {
            FeatureCol::F64(c) => {
                if c.is_null(k) {
                    f64::NAN as f32
                } else {
                    c.value(k) as f32
                }
            }
            FeatureCol::F32(c) => {
                if c.is_null(k) {
                    f32::NAN
                } else {
                    c.value(k)
                }
            }
            FeatureCol::Slice(s) => s[k],
        }
    }
}

/// One decoded batch of the feature stream: the selected feature columns, in selection
/// order, for the flat rows `first_row..first_row + rows`.
///
/// Every value leaves it narrowed exactly as `FeatureMatrix::push` narrows it, `v as f32`,
/// with a null read as `f64::NAN as f32` (the same expression the matrix path narrowed
/// through, so a null cell keeps its bits). A Float32 column was narrowed that way when it
/// was written and is used as stored. The validation then rejects a non-finite value.
struct FeatureBatch<'a> {
    first_row: usize,
    rows: usize,
    cols: Vec<FeatureCol<'a>>,
    /// When `Some`, batch-local row `k` reads physical Arrow index `keep_idx[k] as usize`.
    /// Contextual `FeatureCol::Slice` columns are already compacted and always index by `k`.
    keep_idx: Option<&'a [u32]>,
}

impl FeatureBatch<'_> {
    /// Value `k` (batch-local row) of selected column `j`, narrowed.
    #[inline]
    fn value(&self, j: usize, k: usize) -> f32 {
        match self.cols[j] {
            FeatureCol::Slice(s) => s[k],
            col => {
                let phys = match self.keep_idx {
                    Some(idx) => idx[k] as usize,
                    None => k,
                };
                col.value(phys)
            }
        }
    }

    /// Batch-local row `k` into `row` (one value per selected column).
    fn row_into(&self, k: usize, row: &mut [f32]) {
        let phys = match self.keep_idx {
            Some(idx) => idx[k] as usize,
            None => k,
        };
        for (j, slot) in row.iter_mut().enumerate() {
            *slot = match self.cols[j] {
                FeatureCol::Slice(s) => s[k],
                col => col.value(phys),
            };
        }
    }

    /// Batch-local rows `lo..hi` of column `j`, narrowed, appended to `out`.
    /// Hoists dtype, null-count, and mask indirection outside the inner loop.
    fn extend_column(&self, j: usize, lo: usize, hi: usize, out: &mut Vec<f32>) {
        let c = self.cols[j];
        out.reserve(hi - lo);
        match (c, self.keep_idx) {
            (FeatureCol::Slice(s), _) => {
                out.extend_from_slice(&s[lo..hi]);
            }
            (FeatureCol::F32(a), None) if a.null_count() == 0 => {
                out.extend_from_slice(&a.values()[lo..hi]);
            }
            (FeatureCol::F64(a), None) if a.null_count() == 0 => {
                out.extend(a.values()[lo..hi].iter().map(|&v| v as f32));
            }
            (FeatureCol::F32(a), Some(idx)) if a.null_count() == 0 => {
                let vals = a.values();
                out.extend(idx[lo..hi].iter().map(|&r| vals[r as usize]));
            }
            (FeatureCol::F64(a), Some(idx)) if a.null_count() == 0 => {
                let vals = a.values();
                out.extend(idx[lo..hi].iter().map(|&r| vals[r as usize] as f32));
            }
            (_, None) => {
                out.extend((lo..hi).map(|k| c.value(k)));
            }
            (_, Some(idx)) => {
                out.extend(idx[lo..hi].iter().map(|&r| c.value(r as usize)));
            }
        }
    }

    /// `(flat row, column, value)` of the first non-finite narrowed value in row-major order:
    /// the lowest row, and in it the lowest column. Hoists dtype, null-count, and mask
    /// indirection outside the inner loop.
    fn first_non_finite(&self) -> Option<(usize, usize, f32)> {
        (0..self.cols.len())
            .into_par_iter()
            .filter_map(|j| {
                let c = self.cols[j];
                let found = match (c, self.keep_idx) {
                    (FeatureCol::Slice(s), _) => {
                        let vals = &s[..self.rows];
                        vals.iter()
                            .position(|v| !v.is_finite())
                            .map(|k| (k, vals[k]))
                    }
                    (FeatureCol::F32(a), None) if a.null_count() == 0 => {
                        let vals = &a.values()[..self.rows];
                        vals.iter()
                            .position(|v| !v.is_finite())
                            .map(|k| (k, vals[k]))
                    }
                    (FeatureCol::F64(a), None) if a.null_count() == 0 => {
                        let vals = &a.values()[..self.rows];
                        vals.iter()
                            .position(|&v| !(v as f32).is_finite())
                            .map(|k| (k, vals[k] as f32))
                    }
                    (FeatureCol::F32(a), Some(idx)) if a.null_count() == 0 => {
                        let vals = a.values();
                        idx.iter()
                            .position(|&r| !vals[r as usize].is_finite())
                            .map(|k| (k, vals[idx[k] as usize]))
                    }
                    (FeatureCol::F64(a), Some(idx)) if a.null_count() == 0 => {
                        let vals = a.values();
                        idx.iter()
                            .position(|&r| !(vals[r as usize] as f32).is_finite())
                            .map(|k| (k, vals[idx[k] as usize] as f32))
                    }
                    (_, None) => (0..self.rows).find_map(|k| {
                        let v = c.value(k);
                        (!v.is_finite()).then_some((k, v))
                    }),
                    (_, Some(idx)) => idx.iter().enumerate().find_map(|(k, &r)| {
                        let v = c.value(r as usize);
                        (!v.is_finite()).then_some((k, v))
                    }),
                };
                found.map(|(k, v)| (k, j, v))
            })
            .min_by_key(|&(k, j, _)| (k, j))
            .map(|(k, j, v)| (self.first_row + k, j, v))
    }

    /// 64x16 L1d-resident cache-tiled parallel transpose into row-major `dst`, fused with
    /// optional `total_min`/`total_max` range tracking and earliest `(flat_row, col, value)`
    /// non-finite detection. Deterministic across 1/2/4/8 threads.
    #[allow(clippy::type_complexity)]
    fn transpose_tiled_into(
        &self,
        dst: &mut [f32],
        track_minmax: bool,
        track_non_finite: bool,
    ) -> (Option<(usize, usize, f32)>, Vec<(f32, f32)>) {
        let nf = self.cols.len();
        if self.rows == 0 || nf == 0 {
            let ranges = if track_minmax {
                vec![(f32::INFINITY, f32::NEG_INFINITY); nf]
            } else {
                Vec::new()
            };
            return (None, ranges);
        }
        debug_assert_eq!(dst.len(), self.rows * nf);
        const ROW_CHUNK: usize = 512;
        const ROW_TILE: usize = 64;
        const COL_TILE: usize = 16;

        #[allow(clippy::type_complexity)]
        let chunk_results: Vec<(Option<(usize, usize, f32)>, Vec<(f32, f32)>)> = dst
            .par_chunks_mut(ROW_CHUNK * nf)
            .enumerate()
            .map(|(ci, out_chunk)| {
                let r_lo = ci * ROW_CHUNK;
                let r_hi = r_lo + out_chunk.len() / nf;
                let mut chunk_bad: Option<(usize, usize, f32)> = None;
                let mut chunk_ranges = if track_minmax {
                    vec![(f32::INFINITY, f32::NEG_INFINITY); nf]
                } else {
                    Vec::new()
                };
                let mut tile = [[0.0f32; COL_TILE]; ROW_TILE];
                for c0 in (0..nf).step_by(COL_TILE) {
                    let w = COL_TILE.min(nf - c0);
                    for rt0 in (r_lo..r_hi).step_by(ROW_TILE) {
                        let h = ROW_TILE.min(r_hi - rt0);
                        for dc in 0..w {
                            let j = c0 + dc;
                            let c = self.cols[j];
                            let (mut lo, mut hi) = if track_minmax {
                                chunk_ranges[j]
                            } else {
                                (f32::INFINITY, f32::NEG_INFINITY)
                            };
                            let mut col_bad: Option<(usize, f32)> = None;
                            let update = |dr: usize,
                                          v: f32,
                                          lo: &mut f32,
                                          hi: &mut f32,
                                          col_bad: &mut Option<(usize, f32)>| {
                                if track_minmax {
                                    *lo = total_min(*lo, v);
                                    *hi = total_max(*hi, v);
                                }
                                if track_non_finite && col_bad.is_none() && !v.is_finite() {
                                    *col_bad = Some((rt0 + dr, v));
                                }
                            };
                            match (c, self.keep_idx) {
                                (FeatureCol::Slice(s), _) => {
                                    let src = &s[rt0..rt0 + h];
                                    for (dr, &v) in src.iter().enumerate() {
                                        tile[dr][dc] = v;
                                        update(dr, v, &mut lo, &mut hi, &mut col_bad);
                                    }
                                }
                                (FeatureCol::F32(a), None) if a.null_count() == 0 => {
                                    let src = &a.values()[rt0..rt0 + h];
                                    for (dr, &v) in src.iter().enumerate() {
                                        tile[dr][dc] = v;
                                        update(dr, v, &mut lo, &mut hi, &mut col_bad);
                                    }
                                }
                                (FeatureCol::F64(a), None) if a.null_count() == 0 => {
                                    let src = &a.values()[rt0..rt0 + h];
                                    for (dr, &raw) in src.iter().enumerate() {
                                        let v = raw as f32;
                                        tile[dr][dc] = v;
                                        update(dr, v, &mut lo, &mut hi, &mut col_bad);
                                    }
                                }
                                (FeatureCol::F32(a), Some(idx)) if a.null_count() == 0 => {
                                    let vals = a.values();
                                    for (dr, &phys) in idx[rt0..rt0 + h].iter().enumerate() {
                                        let v = vals[phys as usize];
                                        tile[dr][dc] = v;
                                        update(dr, v, &mut lo, &mut hi, &mut col_bad);
                                    }
                                }
                                (FeatureCol::F64(a), Some(idx)) if a.null_count() == 0 => {
                                    let vals = a.values();
                                    for (dr, &phys) in idx[rt0..rt0 + h].iter().enumerate() {
                                        let v = vals[phys as usize] as f32;
                                        tile[dr][dc] = v;
                                        update(dr, v, &mut lo, &mut hi, &mut col_bad);
                                    }
                                }
                                (_, None) => {
                                    for (dr, t_row) in tile.iter_mut().enumerate().take(h) {
                                        let v = c.value(rt0 + dr);
                                        t_row[dc] = v;
                                        update(dr, v, &mut lo, &mut hi, &mut col_bad);
                                    }
                                }
                                (_, Some(idx)) => {
                                    for (dr, &phys) in idx[rt0..rt0 + h].iter().enumerate() {
                                        let v = c.value(phys as usize);
                                        tile[dr][dc] = v;
                                        update(dr, v, &mut lo, &mut hi, &mut col_bad);
                                    }
                                }
                            }
                            if track_minmax {
                                chunk_ranges[j] = (lo, hi);
                            }
                            if let Some((r, v)) = col_bad {
                                let cand = (r, j, v);
                                if chunk_bad.is_none_or(|prev| (cand.0, cand.1) < (prev.0, prev.1))
                                {
                                    chunk_bad = Some(cand);
                                }
                            }
                        }
                        for (dr, t_row) in tile.iter().enumerate().take(h) {
                            let off = (rt0 - r_lo + dr) * nf + c0;
                            out_chunk[off..off + w].copy_from_slice(&t_row[..w]);
                        }
                    }
                }
                (chunk_bad, chunk_ranges)
            })
            .collect();

        let mut first_bad: Option<(usize, usize, f32)> = None;
        let mut ranges = if track_minmax {
            vec![(f32::INFINITY, f32::NEG_INFINITY); nf]
        } else {
            Vec::new()
        };
        for (cb, cr) in chunk_results {
            if let Some(cand) = cb {
                if first_bad.is_none_or(|prev| (cand.0, cand.1) < (prev.0, prev.1)) {
                    first_bad = Some(cand);
                }
            }
            if track_minmax {
                for (dst_r, (lo, hi)) in ranges.iter_mut().zip(cr) {
                    dst_r.0 = total_min(dst_r.0, lo);
                    dst_r.1 = total_max(dst_r.1, hi);
                }
            }
        }
        (
            first_bad.map(|(r, j, v)| (self.first_row + r, j, v)),
            ranges,
        )
    }
}

/// Stream the selected feature columns of every competed input one decoded batch at a
/// time, in flat row order: the column form of [`for_each_feature_row`], for consumers
/// that can take a batch whole (the parquet handoff stages it column by column, the matrix
/// fills it row-major in parallel).
#[cfg(test)]
fn for_each_feature_batch(
    competed: &[String],
    feat_names: &[String],
    keep: Option<&[bool]>,
    f: impl FnMut(&FeatureBatch<'_>) -> Result<()>,
) -> Result<()> {
    let tables: Vec<TableFile> = competed
        .iter()
        .map(|path| TableFile::open(path))
        .collect::<Result<_>>()?;
    for_each_feature_batch_open_with_impl(
        &tables,
        feat_names,
        &mumdia_io::table::ScanOptions::default(),
        |_| FEATURE_BATCH_ROWS,
        keep.map(MaskRef::Bools),
        None,
        f,
    )
}

fn for_each_feature_batch_open(
    tables: &[TableFile],
    feat_names: &[String],
    keep: Option<MaskRef<'_>>,
    f: impl FnMut(&FeatureBatch<'_>) -> Result<()>,
) -> Result<()> {
    for_each_feature_batch_open_with_impl(
        tables,
        feat_names,
        &mumdia_io::table::ScanOptions::default(),
        |_| FEATURE_BATCH_ROWS,
        keep,
        None,
        f,
    )
}

fn for_each_feature_batch_open_with_extra(
    tables: &[TableFile],
    feat_names: &[String],
    keep: Option<MaskRef<'_>>,
    extra_cols: Option<&[&[f32]]>,
    f: impl FnMut(&FeatureBatch<'_>) -> Result<()>,
) -> Result<()> {
    for_each_feature_batch_open_with_impl(
        tables,
        feat_names,
        &mumdia_io::table::ScanOptions::default(),
        |_| FEATURE_BATCH_ROWS,
        keep,
        extra_cols,
        f,
    )
}

#[cfg(test)]
fn for_each_feature_batch_with(
    competed: &[String],
    feat_names: &[String],
    scan: &mumdia_io::table::ScanOptions,
    batch_rows: impl Fn(&TableFile) -> usize,
    keep: Option<&[bool]>,
    f: impl FnMut(&FeatureBatch<'_>) -> Result<()>,
) -> Result<()> {
    let tables: Vec<TableFile> = competed
        .iter()
        .map(|path| TableFile::open(path))
        .collect::<Result<_>>()?;
    for_each_feature_batch_open_with_impl(
        &tables,
        feat_names,
        scan,
        batch_rows,
        keep.map(MaskRef::Bools),
        None,
        f,
    )
}

#[cfg(test)]
fn for_each_feature_batch_open_with(
    tables: &[TableFile],
    feat_names: &[String],
    scan: &mumdia_io::table::ScanOptions,
    batch_rows: impl Fn(&TableFile) -> usize,
    keep: Option<MaskRef<'_>>,
    f: impl FnMut(&FeatureBatch<'_>) -> Result<()>,
) -> Result<()> {
    for_each_feature_batch_open_with_impl(tables, feat_names, scan, batch_rows, keep, None, f)
}

fn for_each_feature_batch_open_with_impl(
    tables: &[TableFile],
    feat_names: &[String],
    scan: &mumdia_io::table::ScanOptions,
    batch_rows: impl Fn(&TableFile) -> usize,
    keep: Option<MaskRef<'_>>,
    extra_cols: Option<&[&[f32]]>,
    mut f: impl FnMut(&FeatureBatch<'_>) -> Result<()>,
) -> Result<()> {
    let names: Vec<&str> = feat_names.iter().map(String::as_str).collect();
    let mut flat = 0usize;
    let mut read = 0usize;
    let mut keep_idx: Vec<u32> = Vec::new();
    for t in tables {
        let path = t.path();
        let file_start = read;
        let file_end = file_start + t.nrows;
        let spans: Vec<(usize, usize)> = if let Some(mask) = keep {
            if file_end > mask.len() {
                return Err(anyhow!(
                    "rescore: the prefilter mask is shorter than the competed rows"
                ));
            }
            if t.nrows == 0 || mask.all_false_in(file_start, file_end) {
                read = file_end;
                continue;
            }
            let sp = active_rg_spans(t, file_start, mask);
            if sp.is_empty() {
                read = file_end;
                continue;
            }
            sp
        } else {
            vec![(0, t.nrows)]
        };
        let whole_file = spans.len() == 1 && spans[0] == (0, t.nrows);
        for (sp_off, sp_len) in spans {
            let span_handle = if whole_file {
                None
            } else {
                Some(t.span(sp_off, sp_len)?)
            };
            let handle = span_handle.as_ref().unwrap_or(t);
            let reader = handle.scan(Some(&names), batch_rows(t), scan)?;
            let sch = reader.schema();
            let order: Vec<usize> = feat_names
                .iter()
                .map(|n| {
                    sch.index_of(n)
                        .map_err(|_| anyhow!("competed table {path} has no feature column '{n}'"))
                })
                .collect::<Result<_>>()?;
            let mut cur = file_start + sp_off;
            for b in reader {
                let b = b?;
                let n_read = b.num_rows();
                let (batch_keep, logical_rows) = match keep {
                    Some(mask) => {
                        let end = cur + n_read;
                        if end > mask.len() {
                            return Err(anyhow!(
                                "rescore: the prefilter mask is shorter than the competed rows"
                            ));
                        }
                        if mask.all_false_in(cur, end) {
                            cur = end;
                            continue;
                        }
                        if mask.all_true_in(cur, end) {
                            cur = end;
                            (None, n_read)
                        } else {
                            mask.push_kept_indices(cur, end, &mut keep_idx);
                            cur = end;
                            if keep_idx.is_empty() {
                                continue;
                            }
                            (Some(keep_idx.as_slice()), keep_idx.len())
                        }
                    }
                    None => {
                        cur += n_read;
                        (None, n_read)
                    }
                };
                let mut cols: Vec<FeatureCol<'_>> = order
                    .iter()
                    .map(|&i| {
                        let a = b.column(i).as_any();
                        if let Some(c) = a.downcast_ref::<Float32Array>() {
                            Ok(FeatureCol::F32(c))
                        } else if let Some(c) = a.downcast_ref::<Float64Array>() {
                            Ok(FeatureCol::F64(c))
                        } else {
                            Err(anyhow!(
                                "feature column '{}' is not f32 or f64",
                                sch.field(i).name()
                            ))
                        }
                    })
                    .collect::<Result<_>>()?;
                if let Some(extra) = extra_cols {
                    for &ec in extra {
                        let slice = ec.get(flat..flat + logical_rows).ok_or_else(|| {
                            anyhow!(
                                "rescore: contextual feature column shorter than batch ({} < {})",
                                ec.len(),
                                flat + logical_rows
                            )
                        })?;
                        cols.push(FeatureCol::Slice(slice));
                    }
                }
                let batch = FeatureBatch {
                    first_row: flat,
                    rows: logical_rows,
                    cols,
                    keep_idx: batch_keep,
                };
                f(&batch)?;
                flat += batch.rows;
            }
            if keep.is_none() {
                read = cur;
            }
        }
        if keep.is_some() {
            read = file_end;
        }
    }
    Ok(())
}

/// Fewest decoys a pool needs before `rescore.prefilter_keep_decoys` cuts it.
const PREFILTER_MIN_DECOYS: usize = 100;

/// The prefilter's second starting score (`PrefilterInput::fallback_init`).
const PREFILTER_SEED_COLUMN: &str = "log_seed_hyperscore";

/// The prefilter's default columns (`rescore.prefilter_features`): the agreement and
/// co-elution scores that best separated targets from decoys on a HYE diaPASEF run, and one
/// or two of each other family, so the per-experiment fit has varied evidence to weigh.
const DEFAULT_PREFILTER_FEATURES: &[&str] = &[
    "pairwise_coelution_weighted",
    "wf1_cos_sqrt",
    "spectral_entropy_similarity",
    "harmonic_mean_sim",
    "manhattan_sim",
    "library_norm_manhattan",
    "wf2_cos_sqrt",
    "spectrum_cosine_sqrt",
    "spectral_entropy_similarity_topk",
    "pairwise_coelution_hi",
    "profile_cos",
    "library_rmsd",
    "scribe_score",
    "frag_ref_corr_topk_weighted",
    "frag_loo_ref_corr_mean",
    "frag_cosine",
    "coelution_mean",
    "evidence",
    "ref_corr",
    "frac_frags_apex_aligned",
    "log_apex_intensity",
    "log_total_matched_intensity",
    "n_matched_fragments",
    "matched_fraction",
    "rt_error_abs",
    "rt_error_over_peak_width",
    "log_mono_ms1",
    "ms1_isotope_cosine_apex",
    "gaussian_fit_r2",
    "apex_prominence",
    "median_abs_frag_ppm",
    "n_peak_scans",
];

/// The prefilter's columns: `rescore.prefilter_features`, or unset the default list, followed by
/// the Q1-consistency columns of `q1consist::PREFILTER` (`features.q1_consistency` on) and the
/// ion-mobility columns of `features::im::PREFILTER` (`features.im_features` on) that the
/// competed table carries. Without them the prefilter drops candidates without seeing Q1 or 1/K0
/// consistency: on ZT Scan REP01, four NN seeds, adding `q1consist::PREFILTER` gave +0.7 points of
/// human precursors at a matched entrapment FDP on top of the family (docs/37_ztscan.md,
/// section 5). A table without those families has none of them, so its list is the default.
fn prefilter_columns(cfg: &RescoreConfig, available: &[String]) -> Vec<String> {
    match &cfg.prefilter_features {
        Some(v) => v.clone(),
        None => DEFAULT_PREFILTER_FEATURES
            .iter()
            .copied()
            .chain(
                super::q1consist::PREFILTER
                    .iter()
                    .copied()
                    .chain(super::features::im::PREFILTER.iter().copied())
                    .filter(|c| available.iter().any(|a| a == c)),
            )
            .map(|s| s.to_string())
            .collect(),
    }
}

/// Lazy loader for the metadata columns needed only when Phase 5 contextual features are on.
/// Skips rows dropped by `mask` (overlap deduplication) before returning.
#[allow(clippy::type_complexity)]
fn load_context_meta_open(
    tables: &[TableFile],
    source_of: impl Fn(usize) -> u32,
    uncut_rows: usize,
    kept_rows: usize,
    mask: Option<&KeepMask>,
) -> Result<(FlatStr, Vec<i32>, Vec<f64>, Vec<f64>, Vec<u32>)> {
    use mumdia_io::table::{require_no_nulls, StrBatch};
    let mut pform = FlatStr::default();
    pform.reserve_rows(kept_rows);
    let mut charge = Vec::with_capacity(kept_rows);
    let mut mz = Vec::with_capacity(kept_rows);
    let mut apex_rt = Vec::with_capacity(kept_rows);
    let mut source = Vec::with_capacity(kept_rows);
    let mut read_rows = 0usize;
    let mut kept_seen = 0usize;
    for (file_idx, t) in tables.iter().enumerate() {
        let src = source_of(file_idx);
        let path = t.path();
        let reader = t.batches_dict(
            Some(&["peptidoform", "charge", "precursor_mz", "apex_rt"]),
            SCORED_CHUNK_ROWS,
            &["peptidoform"],
        )?;
        let sch = reader.schema();
        let pf_i = sch.index_of("peptidoform")?;
        let ch_i = sch.index_of("charge")?;
        let mz_i = sch.index_of("precursor_mz")?;
        let rt_i = sch.index_of("apex_rt")?;
        for b in reader {
            let b = b?;
            let n_read = b.num_rows();
            let start = read_rows;
            let end = start + n_read;
            let pf_col = b.column(pf_i);
            require_no_nulls(pf_col.as_ref(), "peptidoform", path, start)?;
            if mask.is_some_and(|m| end > m.len()) {
                return Err(anyhow!(
                    "rescore: the overlap mask is shorter than the competed rows"
                ));
            }
            read_rows = end;
            if mask.is_some_and(|m| m.all_false_in(start, end)) {
                continue;
            }
            let pf_view =
                StrBatch::of(pf_col).ok_or_else(|| anyhow!("column 'peptidoform' is not utf8"))?;
            let ch_col = b.column(ch_i);
            let ch_any = ch_col.as_any();
            let ch_i32 = ch_any.downcast_ref::<arrow::array::Int32Array>();
            let ch_i64 = ch_any.downcast_ref::<arrow::array::Int64Array>();
            let ch_u32 = ch_any.downcast_ref::<arrow::array::UInt32Array>();
            let ch_f64 = ch_any.downcast_ref::<Float64Array>();
            let ch_f32 = ch_any.downcast_ref::<Float32Array>();
            if ch_i32.is_none()
                && ch_i64.is_none()
                && ch_u32.is_none()
                && ch_f64.is_none()
                && ch_f32.is_none()
            {
                return Err(anyhow!(
                    "column 'charge' has unsupported integer/float type"
                ));
            }
            let mz_arr = b
                .column(mz_i)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("column 'precursor_mz' is not f64"))?;
            let rt_arr = b
                .column(rt_i)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("column 'apex_rt' is not f64"))?;
            for k in 0..n_read {
                if mask.is_some_and(|m| !m.get(start + k)) {
                    continue;
                }
                let s = match &pf_view {
                    StrBatch::Plain(a) => {
                        if a.is_null(k) {
                            return Err(anyhow!(
                                "column 'peptidoform' has a NULL at row {}",
                                start + k
                            ));
                        }
                        a.value(k)
                    }
                    StrBatch::Dict {
                        keys,
                        key_nulls,
                        values,
                    } => {
                        if key_nulls.is_some_and(|n| n.is_null(k)) {
                            return Err(anyhow!(
                                "column 'peptidoform' has a NULL at row {}",
                                start + k
                            ));
                        }
                        let key = usize::try_from(keys[k])
                            .ok()
                            .filter(|&i| i < values.len())
                            .ok_or_else(|| {
                                anyhow!(
                                    "column 'peptidoform' has an invalid dictionary key at row {}",
                                    start + k
                                )
                            })?;
                        if values.is_null(key) {
                            return Err(anyhow!(
                                "column 'peptidoform' has a NULL at row {}",
                                start + k
                            ));
                        }
                        values.value(key)
                    }
                };
                pform.push(s);
                let z = if let Some(a) = ch_i32 {
                    a.value(k)
                } else if let Some(a) = ch_i64 {
                    a.value(k) as i32
                } else if let Some(a) = ch_u32 {
                    a.value(k) as i32
                } else if let Some(a) = ch_f64 {
                    a.value(k) as i32
                } else {
                    ch_f32.expect("checked above").value(k) as i32
                };
                charge.push(z);
                mz.push(if mz_arr.is_null(k) {
                    f64::NAN
                } else {
                    mz_arr.value(k)
                });
                apex_rt.push(if rt_arr.is_null(k) {
                    f64::NAN
                } else {
                    rt_arr.value(k)
                });
                source.push(src);
                kept_seen += 1;
            }
        }
    }
    refuse_row_disagreement("the contextual metadata", read_rows, uncut_rows)?;
    refuse_row_disagreement("the kept contextual metadata", kept_seen, kept_rows)?;
    Ok((pform, charge, mz, apex_rt, source))
}

/// Context-aware prefilter fallback used only when Phase 5 contextual features are enabled,
/// keeping `rescore/prefilter.rs`'s 2-pass streaming path unchanged for the default case.
#[allow(clippy::too_many_arguments)]
fn prefilter_mask_with_ctx(
    tables: &[TableFile],
    p: &RescoreParams,
    available: &[String],
    is_decoy: &[bool],
    base: &[u32],
    prelim: &[f64],
    total_rows: usize,
    base_keep: Option<MaskRef<'_>>,
    ctx_feats: &context_features::ContextFeatures,
) -> Result<Option<KeepMask>> {
    if total_rows < p.cfg.prefilter_min_psms {
        info!(
            psms = total_rows,
            prefilter_min_psms = p.cfg.prefilter_min_psms,
            "rescore: prefilter not applied to a pool below rescore.prefilter_min_psms"
        );
        return Ok(None);
    }
    let wanted = prefilter_columns(p.cfg, available);
    let cols: Vec<String> = wanted
        .iter()
        .filter(|n| available.contains(n))
        .cloned()
        .collect();
    if cols.len() < wanted.len() {
        warn!(
            missing = wanted.len() - cols.len(),
            used = cols.len(),
            "rescore: prefilter columns the competed table does not carry are skipped"
        );
    }
    let skip = |why: &str| {
        warn!("rescore: prefilter not applied ({why}); every PSM goes to the classifier");
        Ok(None)
    };
    let n_dec = is_decoy.iter().filter(|&&d| d).count();
    if prefilter_decoys_kept(n_dec, p.cfg.prefilter_keep_decoys)
        < p.cfg.min_train_decoys.max(PREFILTER_MIN_DECOYS)
    {
        return skip(
            "the cut would keep fewer decoys than rescore.min_train_decoys, and 100 at least",
        );
    }
    if cols.is_empty() {
        return skip("none of its feature columns is in the competed table");
    }
    if prelim.iter().any(|v| !v.is_finite()) {
        return skip("a non-finite prelim_score");
    }
    let t = Instant::now();
    let pf_extra: Vec<&[f32]> = ctx_feats.prefilter_slices();
    let pf_extra_opt = (!pf_extra.is_empty()).then_some(pf_extra.as_slice());
    let (m, bad_m) = load_feature_matrix_with_open_extra(
        tables,
        &cols,
        total_rows,
        base_keep,
        pf_extra_opt,
        LoadNonFinite::Record,
    )?;
    refuse_row_disagreement("the prefilter matrix", m.rows(), is_decoy.len())?;
    if bad_m.is_some() || m.find_non_finite().is_some() {
        return skip("a non-finite value in its feature columns");
    }
    let seed_col = [PREFILTER_SEED_COLUMN.to_string()];
    let seed: Option<Vec<f64>> = if available.contains(&seed_col[0]) {
        let (s, bad_s) = load_feature_matrix_with_open_extra(
            tables,
            &seed_col,
            total_rows,
            base_keep,
            None,
            LoadNonFinite::Record,
        )?;
        (s.rows() == m.rows() && bad_s.is_none() && s.find_non_finite().is_none())
            .then(|| (0..s.rows()).map(|i| s.row(i)[0] as f64).collect())
    } else {
        None
    };
    let Some(scores) = prefilter_scores(PrefilterInput {
        features: &m,
        is_decoy,
        fold_key: base,
        init_score: prelim,
        fallback_init: seed.as_deref(),
        folds: p.cfg.folds,
        max_train_rows: 400_000,
        num_iter: 3,
        train_fdr: p.cfg.train_fdr,
    }) else {
        return skip("too few confident targets in a fold to fit on");
    };
    if scores.len() != is_decoy.len() || scores.iter().any(|s| !s.is_finite()) {
        return skip("the prefilter model gave a score that is not a finite number");
    }
    let mask = prefilter_decoy_cut_mask(&scores, is_decoy, p.cfg.prefilter_keep_decoys);
    let km = KeepMask::from_predicate_par(mask.len(), |i| mask[i]);
    info!(
        features = cols.len(),
        elapsed_ms = t.elapsed().as_millis() as u64,
        "rescore: prefilter model fitted out of fold"
    );
    Ok(Some(km))
}

/// How [`load_feature_matrix_with_open_extra`] reacts to a non-finite feature (or reaching a
/// known non-finite scalar row) while streaming decoded batches into the matrix.
#[derive(Clone, Copy)]
enum LoadNonFinite<'a> {
    /// Record the row-major-first `(flat_row, col, value)` while each batch is in cache
    /// and keep loading every row.
    Record,
    /// Abort immediately on the first offending batch via [`bail_non_finite`] before
    /// copying that batch into the matrix or reading any further batches.
    Bail {
        bad_scalar: Option<usize>,
        /// Full feature-name list including any appended contextual slices.
        report_names: &'a [String],
    },
}

type LoadedFeatureMatrix = (FeatureMatrix, Option<(usize, usize, f32)>);

#[cfg(test)]
fn load_feature_matrix_with_open(
    tables: &[TableFile],
    feat_names: &[String],
    total_rows: usize,
    keep: Option<MaskRef<'_>>,
    policy: LoadNonFinite<'_>,
) -> Result<LoadedFeatureMatrix> {
    load_feature_matrix_with_open_extra(tables, feat_names, total_rows, keep, None, policy)
}

fn load_feature_matrix_with_open_extra(
    tables: &[TableFile],
    feat_names: &[String],
    total_rows: usize,
    keep: Option<MaskRef<'_>>,
    extra_cols: Option<&[&[f32]]>,
    policy: LoadNonFinite<'_>,
) -> Result<LoadedFeatureMatrix> {
    let nf = feat_names.len() + extra_cols.map_or(0, |e| e.len());
    let mut m = FeatureMatrix::with_capacity(total_rows, nf);
    let mut block: Vec<f32> = Vec::new();
    let mut first_bad: Option<(usize, usize, f32)> = None;
    for_each_feature_batch_open_with_extra(tables, feat_names, keep, extra_cols, |b| {
        if b.rows > 0 && nf > 0 {
            let need = b.rows * nf;
            if block.len() < need {
                block.resize(need, 0.0);
            }
            let track_nf = matches!(policy, LoadNonFinite::Bail { .. }) || first_bad.is_none();
            let (bad_feature, _) = b.transpose_tiled_into(&mut block[..need], false, track_nf);
            match policy {
                LoadNonFinite::Bail {
                    bad_scalar,
                    report_names,
                } => {
                    if bad_feature.is_some()
                        || bad_scalar.is_some_and(|scalar_row| scalar_row < b.first_row + b.rows)
                    {
                        bail_non_finite(bad_feature, bad_scalar, report_names)?;
                    }
                }
                LoadNonFinite::Record => {
                    if first_bad.is_none() {
                        first_bad = bad_feature;
                    }
                }
            }
            m.push_row(&block[..need]);
        } else {
            match policy {
                LoadNonFinite::Bail {
                    bad_scalar,
                    report_names,
                } => {
                    if bad_scalar.is_some_and(|scalar_row| scalar_row < b.first_row + b.rows) {
                        bail_non_finite(None, bad_scalar, report_names)?;
                    }
                }
                LoadNonFinite::Record => {}
            }
        }
        Ok(())
    })?;
    Ok((m.finish()?, first_bad))
}

/// The engine's own copy of the feature values: one contiguous f32 buffer, along with the
/// row-major-first non-finite `(flat_row, col, value)` spotted inline while each decoded
/// batch was still in cache.
#[cfg(test)]
fn load_feature_matrix(
    competed: &[String],
    feat_names: &[String],
    total_rows: usize,
    keep: Option<&[bool]>,
) -> Result<LoadedFeatureMatrix> {
    let tables: Vec<TableFile> = competed
        .iter()
        .map(|path| TableFile::open(path))
        .collect::<Result<_>>()?;
    load_feature_matrix_with_open_extra(
        &tables,
        feat_names,
        total_rows,
        keep.map(MaskRef::Bools),
        None,
        LoadNonFinite::Record,
    )
}

/// [`load_feature_matrix_with_open`] with immediate early abort via [`bail_non_finite`] on
/// the first offending batch (feature or scalar), matching the streamed handoff's validation.
#[cfg(test)]
fn load_feature_matrix_validated_open(
    tables: &[TableFile],
    feat_names: &[String],
    total_rows: usize,
    keep: Option<MaskRef<'_>>,
    bad_scalar: Option<usize>,
) -> Result<FeatureMatrix> {
    load_feature_matrix_validated_open_extra(
        tables, feat_names, feat_names, total_rows, keep, None, bad_scalar,
    )
}

fn load_feature_matrix_validated_open_extra(
    tables: &[TableFile],
    feat_names: &[String],
    report_names: &[String],
    total_rows: usize,
    keep: Option<MaskRef<'_>>,
    extra_cols: Option<&[&[f32]]>,
    bad_scalar: Option<usize>,
) -> Result<FeatureMatrix> {
    let (m, _) = load_feature_matrix_with_open_extra(
        tables,
        feat_names,
        total_rows,
        keep,
        extra_cols,
        LoadNonFinite::Bail {
            bad_scalar,
            report_names,
        },
    )?;
    Ok(m)
}

/// Report the first non-finite input value, whichever kind of column it is in.
///
/// The validation these two answers come from used to be one serial row loop that checked a
/// row's features before its scalars and stopped at the first offending ROW. Both scans run
/// separately now (one of them inside the handoff stream), so the choice between them is
/// made here, on the row index, to keep the message identical.
fn bail_non_finite(
    bad_feature: Option<(usize, usize, f32)>,
    bad_scalar: Option<usize>,
    feat_names: &[String],
) -> Result<()> {
    if let Some((row, feature, value)) = bad_feature {
        if bad_scalar.is_none_or(|scalar_row| row <= scalar_row) {
            anyhow::bail!(
                "rescore input contains non-finite feature '{}' at flat row {row}: {value}",
                feat_names[feature]
            );
        }
    }
    if let Some(row) = bad_scalar {
        anyhow::bail!(
            "rescore input contains non-finite prelim_score/precursor_mz at flat row {row}"
        );
    }
    Ok(())
}

/// The directory the rescore sidecar files go to: `MUMDIA_SIDECAR_DIR` when it is set and
/// not empty, else `default` (the orchestrators pass `<out-dir>/sidecar_work`, the
/// standalone `mumdia rescore` passes `sidecar_work` unless `--work-dir` names one).
///
/// An environment variable rather than a configuration field, so moving the files, for
/// instance onto a RAM-backed directory or a disk with room, does not change the
/// configuration hash every artifact records. The NN worker puts its streaming memmap next
/// to its output file, so the memmap moves too.
pub fn sidecar_work_dir(default: &str) -> String {
    match std::env::var("MUMDIA_SIDECAR_DIR") {
        Ok(d) if !d.trim().is_empty() => d,
        _ => default.to_string(),
    }
}

/// Whether `MUMDIA_KEEP_HANDOFF` asks to keep the sidecar files once the scores are read
/// back (`1`, `true`, `yes` or `on`).
pub(crate) fn keep_handoff() -> bool {
    env_flag(std::env::var("MUMDIA_KEEP_HANDOFF").ok().as_deref())
}

/// `1`, `true`, `yes` or `on`, in any case, is set; anything else, or unset, is not.
fn env_flag(v: Option<&str>) -> bool {
    matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// Remove the files of one sidecar invocation once its scores are aligned, unless
/// `keep` is set. Returns the bytes removed.
///
/// Every invocation names its files after its output and its PID (`sidecar_paths`), so
/// nothing ever reused or removed them: they piled up in the work directory, 7.7 GB per
/// HYE rescore and 359 GB per immunopeptidomics pool for the handoff alone. They are
/// removed only after `align_sidecar_scores` has accepted the worker's output, so a failed
/// worker still leaves its input behind for a rerun or a look at it; `MUMDIA_KEEP_HANDOFF=1`
/// keeps them on success too. A file that cannot be removed is reported and does not fail
/// the stage, which has its scores. The predictor workers' request and output tables
/// (`sidecar.rs`) go the same way once read back.
pub(crate) fn remove_sidecar_files(files: &[&str], keep: bool) -> u64 {
    if keep {
        info!(
            files = ?files,
            "sidecar: kept the worker files (MUMDIA_KEEP_HANDOFF)"
        );
        return 0;
    }
    let mut freed = 0u64;
    for f in files {
        let bytes = std::fs::metadata(f).map(|m| m.len()).unwrap_or(0);
        match std::fs::remove_file(f) {
            Ok(()) => freed += bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => warn!(file = %f, error = %e, "sidecar: could not remove a worker file"),
        }
    }
    info!(
        freed = %human_bytes(freed as f64),
        files = files.len(),
        "sidecar: removed the worker files (set MUMDIA_KEEP_HANDOFF=1 to keep them)"
    );
    freed
}

/// How the feature handoff is encoded, for the space estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
enum HandoffFormat {
    Pin,
    Parquet,
    /// The raw handoff: exactly 4 bytes a value, plus the metadata parquet.
    Raw,
}

/// What a sidecar invocation's files need in its work directory, in bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct SpaceNeed {
    /// What the files cannot be smaller than: less free space than this is certain to
    /// fail, so the check refuses below it. Only uncompressed bytes count.
    floor: u64,
    /// Their usual size, the NN worker's memmap included when it may write one: the check
    /// warns below it.
    estimate: u64,
    /// The part of `estimate` that is the NN worker's float32 memmap (0 when none).
    memmap: u64,
}

/// [`SpaceNeed`] of a sidecar invocation's files for `rows` PSMs and `nf` features: the
/// handoff, the fold keys (4 bytes a row) and the worker's output (~20), plus `memmap`,
/// the NN worker's memmap from [`nn_memmap_bytes`].
///
/// The floor counts only bytes no encoding can remove. The PIN is text: every value is
/// `{:.6}` plus a tab, never fewer than 9 bytes, and a row's other columns are never fewer
/// than 32 (`psm_0`, the label, the scan number, two `{:.5}` masses, the flanked peptide,
/// the tabs and the newline). The raw handoff's matrix is exactly 4 bytes a value. A
/// parquet file has no such bound: snappy and dictionary encoding shrink a constant or
/// low-cardinality column to almost nothing, and 43 of the 387 Extended features are
/// constant or duplicated by construction. So the parquet handoffs, the metadata parquet
/// of the raw handoff, the fold keys and the output add nothing to the floor, and a
/// parquet handoff is only ever warned about. The memmap does not count towards the floor
/// either: its width is the features the worker keeps after its constant-column drop
/// (`MUMDIA_NN_DROP_CONSTANT`) and any `MUMDIA_NN_FEATURES` subset, which the engine does
/// not know, so `rows x nf x 4` is its upper bound.
///
/// The estimate is the usual size. The f32 parquet handoff measured 0.72 of the raw f32
/// size on HYE (1.01 GB for 879,018 x 387) and 0.87 on the immunopeptidomics pool (359 GB
/// for 258.75M rows), so the raw size is its estimate.
fn handoff_space(rows: u64, nf: u64, format: HandoffFormat, memmap: u64) -> SpaceNeed {
    let cells = rows.saturating_mul(nf);
    let (floor, estimate) = match format {
        HandoffFormat::Pin => (
            cells
                .saturating_mul(9)
                .saturating_add(rows.saturating_mul(32)),
            cells.saturating_mul(11),
        ),
        HandoffFormat::Parquet => (0, cells.saturating_mul(4)),
        // The `.npy` header is at least 64 bytes.
        HandoffFormat::Raw => (
            cells.saturating_mul(4).saturating_add(64),
            cells.saturating_mul(4),
        ),
    };
    let per_row = match format {
        // Raw handoff v2: 1 B Label (Int8) + 4 B fold_key (UInt32) + ~20 B output.
        HandoffFormat::Raw => rows.saturating_mul(1 + 4 + 20),
        // SpecId, Label, ScanNr, ExpMass, CalcMass, Peptide, Proteins; then keys and output.
        HandoffFormat::Pin | HandoffFormat::Parquet => rows.saturating_mul(48 + 4 + 20),
    };
    SpaceNeed {
        floor,
        estimate: estimate.saturating_add(per_row).saturating_add(memmap),
        memmap,
    }
}

/// The bytes the NN worker (`nn_rescore_worker.py`) may add to the work directory beside
/// the handoff: its float32 memmap `<out>.feat.mm` of up to `rows x nf x 4` bytes, written
/// next to its output, and under `MUMDIA_NN_PARALLEL` the per-row label and fold arrays
/// beside it. 0 for any other worker, or when the worker holds its matrix in memory.
///
/// The backend choice is the worker's, and this follows it: `MUMDIA_NN_STREAM` `1` / `on`
/// / `true` streams; `auto` (the default) streams above `MUMDIA_NN_STREAM_GB` when that is
/// set, and otherwise above a threshold sized from free memory that is never below 4 GiB,
/// which is taken here as the size above which it may stream; any other value never
/// streams. It compares the decoded matrix for parquet and raw and the file size for a PIN,
/// which is `handoff_bytes` here. Keyed parallel training maps the matrix from a memmap on
/// either backend: `MUMDIA_NN_PARALLEL` unset or `auto` (the worker's default since
/// 2026-09-27) or a count above 0; only `0`, the serial loop, holds it in memory. `var`
/// reads the environment the worker inherits (a parameter for the tests).
fn nn_memmap_bytes(
    nn: bool,
    rows: u64,
    nf: u64,
    format: HandoffFormat,
    handoff_bytes: u64,
    var: impl Fn(&str) -> Option<String>,
) -> u64 {
    if !nn {
        return 0;
    }
    let matrix = rows.saturating_mul(nf).saturating_mul(4);
    // As the worker parses it: unset, empty or `auto` is the keyed default; a number is a
    // process count, `0` the serial loop. A value the worker refuses fails it before any
    // memmap, so it needs no space here.
    let parallel = match var("MUMDIA_NN_PARALLEL").map(|v| v.trim().to_ascii_lowercase()) {
        None => true,
        Some(v) if v.is_empty() || v == "auto" => true,
        Some(v) => v.parse::<f64>().is_ok_and(|k| k >= 1.0),
    };
    let stream_env = var("MUMDIA_NN_STREAM")
        .unwrap_or_else(|| "auto".to_string())
        .to_lowercase();
    let compared = if format == HandoffFormat::Pin {
        handoff_bytes
    } else {
        matrix
    };
    let threshold_gib = var("MUMDIA_NN_STREAM_GB")
        .filter(|v| !v.trim().is_empty())
        .map_or(4.0, |v| v.trim().parse::<f64>().unwrap_or(4.0));
    let threshold = (threshold_gib.max(0.0) * (1u64 << 30) as f64) as u64;
    let may_stream = matches!(stream_env.as_str(), "1" | "on" | "true")
        || (stream_env == "auto" && compared > threshold);
    if !(may_stream || parallel) {
        return 0;
    }
    // Under MUMDIA_NN_PARALLEL, `y` (float32) and `fold` are saved beside the memmap.
    let side = if parallel { rows.saturating_mul(12) } else { 0 };
    matrix.saturating_add(side)
}

/// Refuse a sidecar run whose work directory cannot hold its files, before a byte of them
/// is written, and warn when it may not (`MUMDIA_SIDECAR_SPACE_CHECK=0` skips the check).
/// `nn` says the worker is `nn_rescore_worker.py`, whose memmap the estimate then counts.
///
/// Without it a pooled rescore wrote the handoff until the disk filled, hundreds of GB and
/// hours into the stage, and failed there with a bare `No space left on device`. It refuses
/// only below the floor of [`handoff_space`], which a parquet handoff does not have, so for
/// the default handoff it warns and goes on.
fn check_sidecar_space(
    dir: &str,
    rows: usize,
    nf: usize,
    format: HandoffFormat,
    nn: bool,
) -> Result<()> {
    if std::env::var("MUMDIA_SIDECAR_SPACE_CHECK")
        .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"))
    {
        return Ok(());
    }
    let (rows_u, nf_u) = (rows as u64, nf as u64);
    let handoff = handoff_space(rows_u, nf_u, format, 0).estimate;
    let memmap = nn_memmap_bytes(nn, rows_u, nf_u, format, handoff, |k| std::env::var(k).ok());
    let need = handoff_space(rows_u, nf_u, format, memmap);
    // The engine's one free-space function (`storage::free_space`), which also answers for a
    // network-share work directory. Unknown free space skips the check rather than
    // failing a run the sidecar would then fail anyway, with its own clearer error.
    let Some(free) = crate::storage::free_space(std::path::Path::new(dir)) else {
        tracing::debug!(
            dir,
            "rescore: free space unknown; skipping the sidecar space check"
        );
        return Ok(());
    };
    space_verdict(free, need, dir, rows, nf, format)
}

/// The decision of [`check_sidecar_space`] once the free space is known.
fn space_verdict(
    free: u64,
    need: SpaceNeed,
    dir: &str,
    rows: usize,
    nf: usize,
    format: HandoffFormat,
) -> Result<()> {
    if free < need.floor {
        anyhow::bail!(
            "rescore: the sidecar work directory {dir} has {} free, and the {format:?} \
             handoff of {rows} PSMs x {nf} features cannot be smaller than {} ({} expected \
             with the fold keys and the worker's output). Point MUMDIA_SIDECAR_DIR (or \
             `mumdia rescore --work-dir`) at a directory with room, rescore fewer runs per \
             invocation, or set MUMDIA_SIDECAR_SPACE_CHECK=0 to skip this check.",
            human_bytes(free as f64),
            human_bytes(need.floor as f64),
            human_bytes(need.estimate as f64)
        );
    }
    if free < need.estimate {
        warn!(
            dir,
            free = %human_bytes(free as f64),
            expected = %human_bytes(need.estimate as f64),
            nn_memmap = %human_bytes(need.memmap as f64),
            "rescore: the sidecar work directory may be too small for the handoff, the fold \
             keys, the worker's output and the NN worker's memmap if it writes one \
             (MUMDIA_SIDECAR_DIR moves them)"
        );
    }
    Ok(())
}

/// Which handoff encoding a sidecar receives (`rescore.handoff`, resolved per sidecar).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HandoffKind {
    /// The tab-separated PIN.
    Pin,
    /// The f32 parquet feature table.
    Parquet,
    /// The row-major f32 `.npy` matrix, the metadata parquet and the description.
    Raw,
}

impl HandoffKind {
    #[cfg(test)]
    fn parquet_if(parquet: bool) -> HandoffKind {
        if parquet {
            HandoffKind::Parquet
        } else {
            HandoffKind::Pin
        }
    }
}

/// The per-invocation sidecar file paths, and which handoff encoding they name.
struct SidecarPaths {
    /// The feature handoff: a parquet for `nn_torch`, the tab-separated PIN otherwise, or
    /// the raw handoff's `.raw.json` description, which names its two other files.
    handoff: String,
    out: String,
    foldkeys: String,
    kind: HandoffKind,
}

impl SidecarPaths {
    /// The directory the files are in.
    fn dir(&self) -> String {
        std::path::Path::new(&self.handoff)
            .parent()
            .map(|d| d.to_string_lossy().into_owned())
            .filter(|d| !d.is_empty())
            .unwrap_or_else(|| ".".to_string())
    }

    fn format(&self) -> HandoffFormat {
        match self.kind {
            HandoffKind::Pin => HandoffFormat::Pin,
            HandoffKind::Parquet => HandoffFormat::Parquet,
            HandoffKind::Raw => HandoffFormat::Raw,
        }
    }

    /// The raw handoff's matrix and metadata files, named after its description
    /// (`<stem>.features.raw.json` -> `<stem>.features.f32.npy`, `<stem>.features.meta.
    /// parquet`); `None` for another encoding.
    fn raw_files(&self) -> Option<(String, String)> {
        if self.kind != HandoffKind::Raw {
            return None;
        }
        let stem = self
            .handoff
            .strip_suffix(".raw.json")
            .unwrap_or(&self.handoff);
        Some((format!("{stem}.f32.npy"), format!("{stem}.meta.parquet")))
    }

    /// Every file of the invocation, for the cleanup.
    fn files(&self) -> Vec<String> {
        let mut v = vec![
            self.handoff.clone(),
            self.foldkeys.clone(),
            self.out.clone(),
        ];
        if let Some((matrix, meta)) = self.raw_files() {
            v.push(matrix);
            v.push(meta);
        }
        v
    }

    /// Remove every file of the invocation, after a failed write. The PIN and the raw
    /// matrix are written to their final paths directly, so a write that failed part way,
    /// a full disk above all, would otherwise leave a truncated multi-GB file behind, for
    /// nothing: the names are this invocation's own and nothing reads them again.
    fn discard(&self) {
        for f in self.files() {
            let _ = std::fs::remove_file(f);
        }
    }
}

/// A name part no other sidecar invocation shares: the PID and a 48-bit nonce.
///
/// The PID alone was enough while every run had its own `<out-dir>/sidecar_work`. With
/// `MUMDIA_SIDECAR_DIR` several runs can share one directory, and two containers that mount
/// the same scratch directory often run the engine under the same small PID (two hosts on a
/// shared filesystem can too), with the same output stem (`psms_scored`). Two such runs
/// would then write, read and remove each other's files, and a worker could score the other
/// arm's handoff of the same row count, which `align_sidecar_scores` cannot tell apart. The
/// nonce hashes the absolute output path, the clock, the PID and a per-process counter
/// under the standard library's randomly keyed hasher, whose keys come from the operating
/// system's random source, so it differs between processes even when all the rest agree.
fn invocation_tag(out: &str) -> String {
    use std::hash::{BuildHasher, Hash, Hasher};
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    std::path::absolute(out)
        .unwrap_or_else(|_| std::path::PathBuf::from(out))
        .hash(&mut h);
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos())
        .hash(&mut h);
    std::process::id().hash(&mut h);
    COUNTER
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        .hash(&mut h);
    format!(
        "{}_{:012x}",
        std::process::id(),
        h.finish() & 0xffff_ffff_ffff
    )
}

/// Per-invocation sidecar filenames. Fixed names (`rescore.pin`,
/// `rescore_sidecar_out.parquet`) made two concurrent rescores clobber each other and let a
/// killed run's orphaned Python worker hold `*.feat.mm` open forever, so every later
/// rescore failed with `OSError: [Errno 22]` on a path it did not own. The names are
/// `rescore_<output stem>_<PID>_<nonce>` ([`invocation_tag`]), and a tag whose files, or
/// the NN worker's memmap beside its output, already exist is drawn again.
fn resolve_handoff_kind(cfg: &RescoreConfig, script_name: &str) -> HandoffKind {
    use mumdia_core::config::Handoff;
    let nn = script_name.contains("nn_rescore");
    match (cfg.handoff, nn) {
        (Handoff::Parquet, true) => HandoffKind::Parquet,
        (Handoff::Raw, true) => HandoffKind::Raw,
        (Handoff::Tsv, _) | (_, false) => HandoffKind::Pin,
    }
}

fn sidecar_paths(p: &RescoreParams, script_name: &str) -> SidecarPaths {
    std::fs::create_dir_all(p.work_dir).ok();
    let stem = std::path::Path::new(p.out)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("rescore");
    // Parquet and raw apply to nn_torch only: mokapot_worker.py goes through
    // `mokapot.read_pin()`, which requires the tab-separated form. Falling back with a
    // warning beats failing a configured run.
    use mumdia_core::config::Handoff;
    let nn = script_name.contains("nn_rescore");
    if !nn && p.cfg.handoff != Handoff::Tsv {
        tracing::warn!(
            script = script_name,
            handoff = ?p.cfg.handoff,
            "rescore.handoff={} is supported only by the nn_torch sidecar (mokapot reads \
             a PIN through mokapot.read_pin); writing the tab-separated PIN instead",
            if p.cfg.handoff == Handoff::Raw { "raw" } else { "parquet" }
        );
    }
    let kind = resolve_handoff_kind(p.cfg, script_name);
    let named = |tag: &str| {
        let handoff = match kind {
            HandoffKind::Parquet => format!("{}/rescore_{tag}.features.parquet", p.work_dir),
            HandoffKind::Raw => format!("{}/rescore_{tag}.features.raw.json", p.work_dir),
            HandoffKind::Pin => format!("{}/rescore_{tag}.pin", p.work_dir),
        };
        SidecarPaths {
            handoff,
            out: format!("{}/rescore_{tag}_out.parquet", p.work_dir),
            foldkeys: format!("{}/rescore_{tag}.foldkeys.parquet", p.work_dir),
            kind,
        }
    };
    let taken = |paths: &SidecarPaths| {
        paths
            .files()
            .into_iter()
            .chain([format!("{}.feat.mm", paths.out)])
            .any(|f| std::path::Path::new(&f).exists())
    };
    let mut paths = named(&format!("{stem}_{}", invocation_tag(p.out)));
    for _ in 0..8 {
        if !taken(&paths) {
            break;
        }
        paths = named(&format!("{stem}_{}", invocation_tag(p.out)));
    }
    paths
}

/// The exit code `nn_rescore_worker.py` uses when it cannot select a single training
/// positive: no feature separates targets from decoys at the training FDR. It means that
/// for that worker only; from `mokapot_worker.py` a 3 is a failure like any other.
const NO_TRAINING_SIGNAL_EXIT: i32 = 3;

/// Removes the files of a sidecar invocation when dropped, until [`HandoffGuard::keep`].
///
/// Held from the moment the handoff is on disk until the worker has run. Before that an
/// early return (the fold keys could not be written, the worker could not be started or
/// waited for) leaves files no process will read: several GB, and hundreds on an
/// experiment-wide pool, that nothing removed. Once the worker has run, the files are
/// kept on a failure for a look at them and removed on success, as they always were.
/// `MUMDIA_KEEP_HANDOFF` keeps them here as well.
struct HandoffGuard<'a> {
    paths: &'a SidecarPaths,
    armed: bool,
}

impl<'a> HandoffGuard<'a> {
    fn new(paths: &'a SidecarPaths) -> HandoffGuard<'a> {
        HandoffGuard { paths, armed: true }
    }

    /// The worker has run: what happens to the files is decided by its result.
    fn keep(&mut self) {
        self.armed = false;
    }
}

impl Drop for HandoffGuard<'_> {
    fn drop(&mut self) {
        if self.armed && !keep_handoff() {
            self.paths.discard();
        }
    }
}

/// A rescoring sidecar found nothing to train on (exit code 3 of the worker, `NO_TRAINING_SIGNAL_EXIT`).
///
/// Not a malfunction of the classifier but a property of the data: very low input (a
/// single cell, a short gradient) or a search configured far from the acquisition. The
/// run is not failed for it, even under `rescore.strict`; it is ranked by `prelim_score`
/// and the report says so, as with too few decoys. `strict` exists so that a requested
/// classifier is never silently replaced by another learned model; this is neither silent
/// nor another model.
#[derive(Debug)]
pub struct NoTrainingSignal {
    script: String,
}

impl std::fmt::Display for NoTrainingSignal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} found no training signal: no feature separates targets from decoys at the \
             training FDR",
            self.script
        )
    }
}

impl std::error::Error for NoTrainingSignal {}

/// Run a PIN-contract Python rescorer sidecar (`mokapot_worker.py` or
/// `nn_rescore_worker.py`) over a PIN written from the competed set; return scores
/// aligned to the input candidate order (the file contract in
/// docs/13_sidecars.md). Both sidecars share this exact contract: PIN in,
/// `candidate_id`+`score` parquet out.
///
/// `prewritten` is `Some` when the handoff was already streamed straight from the competed
/// parquet, which is what happens under `rescore.strict` (see `run`); then there is no
/// engine-side matrix and `feats` is `None`. Otherwise the handoff is written here, from
/// the matrix, and released before spawning the worker.
#[allow(clippy::too_many_arguments)]
fn run_pin_sidecar(
    p: &RescoreParams,
    script_name: &str,
    feat_names: &[String],
    n_rows: usize,
    is_decoy_slot: &mut Option<Vec<bool>>,
    base_slot: &mut Option<Vec<u32>>,
    prelim_slot: &mut Option<Vec<f64>>,
    pin_meta_slot: &mut Option<PinHandoffMeta>,
    feats: &mut Option<FeatureMatrix>,
    release_meta_before_spawn: bool,
    prewritten: Option<SidecarPaths>,
) -> Result<Vec<f64>> {
    let python = p.cfg.python.as_deref().ok_or_else(|| {
        anyhow::anyhow!("classifier sidecar {script_name} requires rescore.python")
    })?;
    let t_handoff = Instant::now();
    let paths = match prewritten {
        Some(paths) => paths,
        None => {
            let paths = sidecar_paths(p, script_name);
            let is_decoy = is_decoy_slot.as_deref().ok_or_else(|| {
                anyhow::anyhow!("rescore: labels were released before the {script_name} handoff")
            })?;
            let base = base_slot.as_deref().ok_or_else(|| {
                anyhow::anyhow!("rescore: fold keys were released before the {script_name} handoff")
            })?;
            let (write_feat_names, dropped_const) = if paths.kind == HandoffKind::Raw {
                raw_handoff_features(p.competed, feat_names)?
            } else {
                (feat_names.to_vec(), Vec::new())
            };
            check_sidecar_space(
                &paths.dir(),
                n_rows,
                write_feat_names.len(),
                paths.format(),
                script_name.contains("nn_rescore"),
            )?;
            let matrix = feats.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "rescore: the feature matrix was released before the {script_name} handoff"
                )
            })?;
            let keep_idx: Option<Vec<usize>> = if dropped_const.is_empty() {
                None
            } else {
                let kept_set: std::collections::HashSet<&str> =
                    write_feat_names.iter().map(String::as_str).collect();
                Some(
                    feat_names
                        .iter()
                        .enumerate()
                        .filter_map(|(j, name)| kept_set.contains(name.as_str()).then_some(j))
                        .collect(),
                )
            };
            let written = (|| {
                let meta = if paths.kind == HandoffKind::Raw {
                    HandoffMeta::Raw {
                        is_decoy,
                        fold_key: base,
                        dropped_constant_cols: &dropped_const,
                    }
                } else {
                    let pm = pin_meta_slot.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("rescore: missing PIN handoff metadata for {script_name}")
                    })?;
                    HandoffMeta::Pin {
                        is_decoy,
                        pform: &pm.pform,
                        protein: &pm.protein,
                        mz: &pm.mz,
                    }
                };
                let mut w = HandoffWriter::new(&paths, &write_feat_names, meta)?;
                if let Some(ref cols) = keep_idx {
                    let mut proj = vec![0.0f32; cols.len()];
                    for i in 0..n_rows {
                        let row = matrix.row(i);
                        for (dst, &src) in proj.iter_mut().zip(cols.iter()) {
                            *dst = row[src];
                        }
                        w.push_row(i, &proj)?;
                    }
                } else {
                    for i in 0..n_rows {
                        w.push_row(i, matrix.row(i))?;
                    }
                }
                w.finish_timed().map(|(rows, _)| rows)
            })();
            let rows = match written {
                Ok(rows) => rows,
                Err(e) => {
                    paths.discard();
                    return Err(e);
                }
            };
            tracing::info!(
                path = %paths.handoff,
                rows,
                features = write_feat_names.len(),
                dropped_constant = dropped_const.len(),
                handoff = ?paths.kind,
                "rescore: wrote the sidecar feature table"
            );
            paths
        }
    };
    let (pin, outp) = (&paths.handoff, &paths.out);
    let mut unread = HandoffGuard::new(&paths);

    // Raw handoff v2 embeds `fold_key` inside `meta.parquet`, so skip the separate
    // `.foldkeys.parquet` file there; Parquet/PIN keep chunked `foldkeys.parquet`.
    let foldkeys_env = if paths.kind == HandoffKind::Raw {
        ""
    } else {
        let base = base_slot.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "rescore: fold keys were released before writing {script_name} fold keys"
            )
        })?;
        if let Err(e) = write_foldkeys_chunked(&paths.foldkeys, base) {
            paths.discard();
            return Err(e);
        }
        paths.foldkeys.as_str()
    };
    let handoff_ms = t_handoff.elapsed().as_millis();

    // Release the feature matrix, temporary PIN metadata, and (under `stream_to_handoff`)
    // Pass 1a vectors before spawning Python so live Rust heap stays minimal across training.
    if let Some(bytes) = feats.as_ref().map(|m| m.bytes()) {
        *feats = None;
        tracing::info!(
            released = %human_bytes(bytes as f64),
            "rescore: released the engine's feature matrix for the sidecar run"
        );
    }
    *pin_meta_slot = None;
    if release_meta_before_spawn {
        *is_decoy_slot = None;
        *base_slot = None;
        *prelim_slot = None;
    }

    let script = crate::sidecar::resolve_script(p.script_dir, script_name);
    let mut child = std::process::Command::new(python)
        .arg(&script)
        .arg(pin)
        .arg(outp)
        .env("PYTHONUTF8", "1")
        .env("MUMDIA_NN_FOLDS", p.cfg.folds.to_string())
        .env("MUMDIA_NN_ITERS", p.cfg.num_iter.to_string())
        .env("MUMDIA_NN_TRAIN_FDR", p.cfg.train_fdr.to_string())
        .env("MUMDIA_NN_NEG_RATIO", p.cfg.train_neg_ratio.to_string())
        .env(
            "MUMDIA_NN_NEG_SELECT",
            match p.cfg.train_neg_select {
                mumdia_core::config::NegSelect::Random => "random",
                mumdia_core::config::NegSelect::Margin => "margin",
                mumdia_core::config::NegSelect::Hybrid => "hybrid",
            },
        )
        .env("MUMDIA_NN_TRAIN_SUB", p.cfg.train_subsample.to_string())
        .env(
            "MUMDIA_NN_WARM_START",
            if p.cfg.train_warm_epochs > 0 {
                "1"
            } else {
                "0"
            },
        )
        .env("MUMDIA_NN_WARM_EPOCHS", p.cfg.train_warm_epochs.to_string())
        .env("MUMDIA_NN_MARGIN_FRAC", p.cfg.train_margin_frac.to_string())
        .env("MUMDIA_NN_SEEDS", p.cfg.seeds.max(1).to_string())
        .env("MUMDIA_NN_FOLD_KEYS", foldkeys_env)
        .spawn()
        .map_err(|e| anyhow::anyhow!("spawning sidecar failed: {python} {script}: {e}"))?;
    let t_worker = Instant::now();
    let status = child.wait()?;
    unread.keep();
    let remove_files = || {
        let files = paths.files();
        remove_sidecar_files(
            &files.iter().map(String::as_str).collect::<Vec<_>>(),
            keep_handoff(),
        )
    };
    if script_name.contains("nn_rescore") && status.code() == Some(NO_TRAINING_SIGNAL_EXIT) {
        remove_files();
        return Err(anyhow::Error::new(NoTrainingSignal {
            script: script_name.to_string(),
        }));
    }
    if !status.success() {
        anyhow::bail!(
            "{script_name} exited with {status}{}",
            crate::sidecar::failure_diagnosis(python, &script)
        );
    }
    let worker_ms = t_worker.elapsed().as_millis();
    let t_read = Instant::now();

    let t = TableFile::open(outp)?;
    let orow = t.u32("candidate_id")?;
    let osc = t.f64("score")?;
    let aligned = align_sidecar_scores(&orow, &osc, n_rows, script_name)?;
    drop(t);
    info!(
        script = script_name,
        handoff_and_fold_keys_ms = handoff_ms as u64,
        worker_ms = worker_ms as u64,
        read_scores_ms = t_read.elapsed().as_millis() as u64,
        "rescore: sidecar timings"
    );
    remove_files();
    Ok(aligned)
}

/// The `MUMDIA_NN_*` variables `run_pin_sidecar` sets on the worker itself. Their values
/// are the configured ones, which the report's `params` already records. Keep this list in
/// step with the `.env(...)` calls there.
const NN_ENV_SET_BY_ENGINE: [&str; 11] = [
    "MUMDIA_NN_FOLDS",
    "MUMDIA_NN_ITERS",
    "MUMDIA_NN_TRAIN_FDR",
    "MUMDIA_NN_NEG_RATIO",
    "MUMDIA_NN_NEG_SELECT",
    "MUMDIA_NN_TRAIN_SUB",
    "MUMDIA_NN_WARM_START",
    "MUMDIA_NN_WARM_EPOCHS",
    "MUMDIA_NN_MARGIN_FRAC",
    "MUMDIA_NN_SEEDS",
    "MUMDIA_NN_FOLD_KEYS",
];

/// The semi-supervised iterations `mokapot_worker.py` runs: `MUMDIA_BREW_ITERS`, default 20,
/// as the worker reads it. It does not read `rescore.num_iter`, so the report records this.
fn mokapot_brew_iters() -> usize {
    std::env::var("MUMDIA_BREW_ITERS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(20)
}

/// The model `entrapment_worker.py` trains, as it reads `MUMDIA_ENTRAPMENT_MODEL`: `nn` (the
/// MLP pipeline) or, for any other value or none, `gbm`.
fn entrapment_model() -> &'static str {
    match std::env::var("MUMDIA_ENTRAPMENT_MODEL") {
        Ok(v) if v.to_lowercase() == "nn" => "nn",
        _ => "gbm",
    }
}

/// The `MUMDIA_NN_*` variables in `vars` that the NN worker inherits from this process on
/// top of the ones `run_pin_sidecar` sets, sorted by name.
///
/// Several of them change the scores: `MUMDIA_NN_SEED`, `MUMDIA_NN_THREADS` (which
/// `--threads` sets), `MUMDIA_NN_PARALLEL` (the keyed epoch shuffle). They reach the
/// worker only through the environment, so without this record two runs of one config
/// could report different identifications with nothing in `psms_scored.parquet.report.json`
/// to say why. A name or value that is not valid Unicode is kept lossily; the worker
/// could not read such a value as a number either.
fn inherited_nn_env<I>(vars: I) -> std::collections::BTreeMap<String, String>
where
    I: IntoIterator<Item = (std::ffi::OsString, std::ffi::OsString)>,
{
    vars.into_iter()
        .map(|(k, v)| {
            // Windows names are case-insensitive, and Python's `os.environ` upper-cases
            // them, so the worker reads `mumdia_nn_seed` as `MUMDIA_NN_SEED`.
            let k = k.to_string_lossy();
            let k = if cfg!(windows) {
                k.to_ascii_uppercase()
            } else {
                k.into_owned()
            };
            (k, v.to_string_lossy().into_owned())
        })
        .filter(|(k, _)| k.starts_with("MUMDIA_NN_") && !NN_ENV_SET_BY_ENGINE.contains(&k.as_str()))
        .collect()
}

/// Validate and align a sidecar's `(flat_row_id, score)` response. Every input
/// row must occur exactly once, there may be no extras, and all scores must be
/// finite. This is shared by PIN and entrapment sidecars.
fn align_sidecar_scores(
    row_ids: &[u32],
    scores: &[f64],
    expected_rows: usize,
    sidecar: &str,
) -> Result<Vec<f64>> {
    if row_ids.len() != scores.len() || row_ids.len() != expected_rows {
        anyhow::bail!(
            "{sidecar} output coverage mismatch: expected {expected_rows} rows, \
             got {} ids and {} scores",
            row_ids.len(),
            scores.len()
        );
    }
    let mut aligned = vec![0.0f64; expected_rows];
    let mut seen = vec![false; expected_rows];
    for (&row_id, &score) in row_ids.iter().zip(scores) {
        let row = row_id as usize;
        if row >= expected_rows {
            anyhow::bail!(
                "{sidecar} returned out-of-range row id {row_id}; expected 0..{expected_rows}"
            );
        }
        if seen[row] {
            anyhow::bail!("{sidecar} returned duplicate row id {row_id}");
        }
        if !score.is_finite() {
            anyhow::bail!("{sidecar} returned non-finite score for row id {row_id}: {score}");
        }
        seen[row] = true;
        aligned[row] = score;
    }
    if let Some(missing) = seen.iter().position(|present| !present) {
        anyhow::bail!("{sidecar} did not return a score for row id {missing}");
    }
    Ok(aligned)
}

mod context_features;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod matrix_ceiling_tests;

#[cfg(test)]
mod no_training_signal_tests;
