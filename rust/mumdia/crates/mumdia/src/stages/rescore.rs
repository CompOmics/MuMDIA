//! Stage F `mumdia rescore` (docs/11_compete_rescore_fdr.md): rescore competed
//! PSMs across the experiment and compute native target-decoy q-values at PSM and
//! peptide level. MVP default is the native semi-supervised rescorer; Mokapot /
//! percolator.exe are optional strategies over the same PIN/feature contract.

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{anyhow, Context as _, Result};
use arrow::array::{Array, Float32Array, Float64Array};
use mumdia_core::config::{FeaturePreset, MemoryBudget, RescoreConfig, RescorerKind};
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{write_table, Col, TableFile};
use rayon::prelude::*;
use serde_json::json;
use tracing::{info, warn};

use crate::fdr::{entrapment_q, target_decoy_q_by, target_decoy_q_split};
use crate::rescoring::{
    percolator_lite, prefilter_decoy_cut_mask, prefilter_decoys_kept, prefilter_scores,
    FeatureMatrix, PrefilterInput, RescoreInput,
};
use crate::stages::features::FeatureSchema;

/// Rows per decoded batch while streaming the ~390 feature columns of a competed
/// table (~16k rows x 387 f64 is about 50 MB per batch).
const FEATURE_BATCH_ROWS: usize = 1 << 14;

/// Payload bytes of the per-PSM metadata columns that stay resident beside the feature
/// matrix for the whole stage.
fn meta_bytes(cid: &[u32], is_decoy: &[bool], pform: &FlatStr, protein: &FlatStr) -> usize {
    std::mem::size_of_val(cid) + std::mem::size_of_val(is_decoy) + pform.bytes() + protein.bytes()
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
    fn iter(&self) -> impl ExactSizeIterator<Item = &str> {
        (0..self.len()).map(|i| self.get(i))
    }

    /// Rows `lo..hi`, with the same `ExactSizeIterator` contract as [`FlatStr::iter`].
    ///
    /// The writer needs this because an arrow `StringArray` addresses its values buffer
    /// with i32 offsets: a column built from every row at once panics with `offset
    /// overflow` once the concatenated text passes 2 GiB, which a pooled scored table
    /// reaches at a few hundred million PSMs.
    fn range(&self, lo: usize, hi: usize) -> impl ExactSizeIterator<Item = &str> {
        (lo..hi).map(|i| self.get(i))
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

    /// The named rows, in the given order: the flat counterpart of the `keep_rows!`
    /// gather in the top-K collapse.
    ///
    /// The text buffer is sized from the kept rows' own lengths rather than grown by
    /// doubling, so the gathered column does not carry the same slack the read does while
    /// it coexists with the source it was gathered from.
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
#[derive(Clone, Copy, PartialEq)]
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

/// `Some((ceiling in GiB, whether it is "auto"))` when `rescore.max_feature_matrix_gib` is
/// exceeded by `matrix_bytes`. `"auto"` is the memory the process can count on
/// (`countable`, bytes), so it refuses only a matrix that cannot fit by itself, and nothing
/// without a reading.
fn matrix_ceiling_exceeded(
    matrix_bytes: u64,
    setting: MemoryBudget,
    countable: impl FnOnce() -> Option<u64>,
) -> Option<(f64, bool)> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let (max_gib, auto) = match setting {
        MemoryBudget::Off => return None,
        MemoryBudget::Gib(v) => (v, false),
        MemoryBudget::Auto => (countable()? as f64 / GIB, true),
    };
    (max_gib > 0.0 && matrix_bytes as f64 / GIB > max_gib).then_some((max_gib, auto))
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
fn merge_col<T>(dst: &mut Vec<T>, mut src: Vec<T>, total_rows: usize) {
    if dst.is_empty() {
        *dst = src;
        if dst.len() < total_rows {
            dst.reserve(total_rows - dst.len());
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

/// How many distinct `keys` the rows that `pass` accepts hold.
fn count_distinct(keys: &[u32], pass: impl Fn(usize) -> bool) -> usize {
    (0..keys.len())
        .filter(|&i| pass(i))
        .map(|i| keys[i])
        .collect::<std::collections::HashSet<u32>>()
        .len()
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
    let source_of = |k: usize| p.sources.map_or(k as u32, |s| s[k]);

    // Concatenate competed inputs.
    //
    // The three string columns are NOT `Vec<String>`. `label` is two-valued and every read
    // of it in this stage is `== "decoy"`, so it is reduced to one bit per row as it is
    // read; `peptidoform` and `protein` are flat (see `FlatStr`). Measured on the competed
    // table this takes the resident metadata from 120 bytes and 3 live heap blocks per PSM
    // to 1 + 29.7 + 21.8 = 52.5 bytes per row and 5 blocks for the whole stage (the bits,
    // and offsets + text for each of the two flat columns), once `shrink` below has taken
    // the read's growth slack back off the text buffers.
    let (mut cid, mut is_decoy, mut base, mut charge, mut prelim) = (
        Vec::new(),
        Vec::<bool>::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let mut pform = FlatStr::default();
    let mut protein = FlatStr::default();
    // The first label that is neither "target" nor "decoy", with its VALUE, so the message
    // `fdr::validate_labels` produced can be reproduced verbatim at the point it was
    // produced (below) rather than replaced by a bool that cannot name what it saw.
    let mut bad_label: Option<String> = None;
    let mut mz: Vec<f64> = Vec::new();
    let mut apex_rt: Vec<f64> = Vec::new();
    let mut elution_lo: Vec<f64> = Vec::new();
    let mut elution_hi: Vec<f64> = Vec::new();
    // `source` = index of the competed input each PSM came from (0..N). For a
    // single-run rescore this is all-zero; for an experiment-wide rescore over
    // several files it lets quant map each scored PSM back to its run, and it is
    // why the Mokapot PIN below keys on a unique row index rather than
    // candidate_id (which is the library index and repeats across runs).
    let mut source: Vec<u32> = Vec::new();
    // Top-K peak rank per row (#7), for the per-candidate best-peak collapse below.
    let mut peak_rank: Vec<i32> = Vec::new();
    // Feature list is taken from the schema companion of the first input. Every
    // subsequent companion must match exactly: silently concatenating differing
    // feature order/sets would train and score on semantically misaligned columns.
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
    // Total rows across the inputs, from the parquet footers, so the flat matrix is
    // allocated once at its final size.
    let mut total_rows = 0usize;
    for path in p.competed.iter() {
        total_rows += TableFile::open(path)?.nrows;
    }
    // Pass 1: the per-PSM metadata columns of every input. Reading them in their own pass,
    // separately from the ~390 feature columns, is what lets the feature pass below be
    // skipped entirely, and it preserves the order of the checks: the labels and the
    // target/decoy population are validated before anything reads a feature value, as they
    // were when both were read together. The cost is one extra parquet footer read per
    // input.
    let t_pass1 = Instant::now();
    for (src, path) in p.competed.iter().enumerate() {
        let actual_schema = FeatureSchema::read(path)?;
        validate_feature_schema(&expected_schema, &actual_schema, path)?;
        let t = TableFile::open(path)?;
        let c = t.u32("candidate_id")?;
        // Read flat and reduced to one bit here. The full label text of an input is alive
        // only for the length of this reduction (5.55 bytes per row, measured), and the
        // scan is in flat row order across inputs, so `bad_label` holds the same first
        // offending value the serial `validate_labels` below would have found.
        let l = {
            let (off, data) = t.str_flat("label")?;
            let mut d = Vec::with_capacity(t.nrows);
            for r in 0..off.len().saturating_sub(1) {
                match &data[off[r]..off[r + 1]] {
                    "decoy" => d.push(true),
                    "target" => d.push(false),
                    other => {
                        d.push(false);
                        if bad_label.is_none() {
                            bad_label = Some(other.to_string());
                        }
                    }
                }
            }
            d
        };
        let b = t.u32("base_peptide_id")?;
        let pf = t.str_flat("peptidoform")?;
        let pr = t.str_flat("protein")?;
        // Carried as an f64 feature (`F64_FEATURE_COLUMNS`), read widening so an f32
        // column would serve too.
        let z = t.f64_widening("charge")?;
        let pl = t.f64("prelim_score")?;
        let pm = t.f64("precursor_mz")?;
        let ar = t.f64("apex_rt")?;
        let elo = t.f64("elution_lo")?;
        let ehi = t.f64("elution_hi")?;
        let pkr = t.i32("peak_rank").unwrap_or_else(|_| vec![0; t.nrows]);
        // Take the reader's columns rather than copying them row by row into a second set.
        // The row loop this replaces cloned every metadata STRING -- label, peptidoform,
        // protein -- into a fresh allocation while the source vector stayed alive until the
        // end of the iteration, so at peak both copies existed: twice the string bytes and,
        // more importantly, twice the live allocation count, three per PSM. `merge_col`
        // moves the whole vector for the first (usually only) input and appends the rest,
        // which copies `String` headers but never the heap blocks they own.
        merge_col(&mut cid, c, total_rows);
        merge_col(&mut peak_rank, pkr, total_rows);
        merge_col(&mut is_decoy, l, total_rows);
        merge_col(&mut base, b, total_rows);
        pform.merge(pf, total_rows);
        protein.merge(pr, total_rows);
        merge_col(
            &mut charge,
            z.into_iter().map(|v| v as i32).collect(),
            total_rows,
        );
        merge_col(&mut prelim, pl, total_rows);
        merge_col(&mut mz, pm, total_rows);
        merge_col(&mut apex_rt, ar, total_rows);
        merge_col(&mut elution_lo, elo, total_rows);
        merge_col(&mut elution_hi, ehi, total_rows);
        merge_col(&mut source, vec![source_of(src); t.nrows], total_rows);
    }
    // Both text buffers were grown by `String::push_str` one value at a time, inside
    // `str_flat` and again in `merge`, so each ends with up to 2x its own length in unused
    // capacity (measured 1.19x at 879,027 rows, 1.34x at 3.1M). Nothing appends to them
    // after this point and they are resident until the stage ends, so give it back.
    pform.shrink();
    protein.shrink();
    // The row loop this pass replaces was `for i in 0..t.nrows { cid.push(c[i]); ... }`,
    // which could not produce columns of different lengths: it indexed every column at the
    // footer's row count and panicked if one was short. `merge_col` appends whatever the
    // reader returned, and `source` is still built from `t.nrows`, so a reader column that
    // disagreed with the footer would row-misalign `source` -- the column quant splits the
    // scored table on -- against `cid`, `label` and the feature rows, with nothing
    // downstream able to detect it (`n` is taken as `cid.len()` below). `TableFile`
    // concatenates all batches and so returns exactly `nrows` today; this keeps the
    // invariant checked at the point that relies on it rather than assumed.
    for (name, len) in [
        ("candidate_id", cid.len()),
        ("peak_rank", peak_rank.len()),
        ("label", is_decoy.len()),
        ("base_peptide_id", base.len()),
        ("peptidoform", pform.len()),
        ("protein", protein.len()),
        ("charge", charge.len()),
        ("prelim_score", prelim.len()),
        ("precursor_mz", mz.len()),
        ("apex_rt", apex_rt.len()),
        ("elution_lo", elution_lo.len()),
        ("elution_hi", elution_hi.len()),
        ("source", source.len()),
    ] {
        refuse_row_disagreement(&format!("the competed column '{name}'"), len, total_rows)?;
    }
    // What `fdr::validate_labels(&label)` reported, from the scan that ran during the read
    // above. Same rule, same message, same position in the sequence of checks: an unknown
    // or malformed label must not silently count as a target, because the target-decoy
    // null depends on exact labelling (docs/18_findings_and_decisions.md).
    if let Some(l) = bad_label {
        anyhow::bail!("unknown PSM label {l:?}; expected \"target\" or \"decoy\"");
    }
    // Phase 5 contextual features (F1 cross-charge, F2 cross-mod, F3 local MS2 crowding,
    // F4 cross-run consistency), computed on the FULL UNFILTERED competed pool before the
    // linear prefilter so target and decoy distributions stay strictly symmetric.
    let mut ctx_feats = context_features::compute(
        &p,
        &expected_schema.feature_columns,
        &is_decoy,
        &base,
        &pform,
        &charge,
        &prelim,
        &mz,
        &apex_rt,
        &source,
        total_rows,
    )?;
    // `rescore.prefilter_keep_decoys`: drop the PSMs a quick out-of-fold linear model scores
    // lowest, before anything reads the full feature set. Every per-row column is cut to the
    // kept rows here, and the feature pass below skips the dropped ones, so the classifier,
    // the q values and the scored table see the kept rows only.
    let prefilter_on = p.cfg.prefilter_keep_decoys > 0.0;
    let keep_mask: Option<Vec<bool>> = if prefilter_on && total_rows > 0 {
        prefilter_mask(
            &p,
            &expected_schema.feature_columns,
            &is_decoy,
            &base,
            &prelim,
            total_rows,
            ctx_feats.as_ref(),
        )?
    } else {
        None
    };
    let mut prefilter_report: Option<serde_json::Value> = None;
    if let Some(mask) = &keep_mask {
        let keep: Vec<usize> = (0..total_rows).filter(|&i| mask[i]).collect();
        let (n_dec_all, n_dec_kept) = (
            is_decoy.iter().filter(|&&d| d).count(),
            keep.iter().filter(|&&i| is_decoy[i]).count(),
        );
        macro_rules! keep_rows {
            ($($v:ident),+ $(,)?) => {$(
                { let tmp: Vec<_> = keep.iter().map(|&i| $v[i].clone()).collect(); $v = tmp; }
            )+};
        }
        pform = pform.gather(&keep);
        protein = protein.gather(&keep);
        if let Some(cf) = &mut ctx_feats {
            *cf = cf.gather(&keep);
        }
        keep_rows!(
            cid, peak_rank, is_decoy, base, charge, prelim, mz, apex_rt, elution_lo, elution_hi,
            source
        );
        info!(
            psms = total_rows,
            kept = keep.len(),
            decoys = n_dec_all,
            decoys_kept = n_dec_kept,
            targets_kept = keep.len() - n_dec_kept,
            "rescore: prefilter kept {:.1}% of the PSMs by an out-of-fold linear score",
            100.0 * keep.len() as f64 / total_rows.max(1) as f64
        );
        prefilter_report = Some(serde_json::json!({
            "keep_decoys": p.cfg.prefilter_keep_decoys,
            "psms": total_rows,
            "kept": keep.len(),
            "decoys": n_dec_all,
            "decoys_kept": n_dec_kept,
        }));
        total_rows = keep.len();
    }
    let mut feat_names = disk_feat_names.clone();
    if let Some(cf) = &ctx_feats {
        feat_names.extend(cf.names.iter().cloned());
    }
    // The matrix is one contiguous f32 buffer (`rescoring::FeatureMatrix`), so its size
    // follows from the rows the prefilter kept and the selected feature count before a
    // byte is allocated; the uncut pool would refuse a matrix that is never built. The ceiling used to be applied after the matrix had been filled, against
    // an estimate of the old `Vec<Vec<f64>>` layout (8 bytes per value plus a 24-byte
    // spine per PSM), so it could neither prevent the allocation it described nor
    // describe the one that happened (docs/29 #11). It is a limit on the matrix alone.
    let matrix_bytes = feature_matrix_bytes(total_rows, feat_names.len()).ok_or_else(|| {
        anyhow::anyhow!(
            "rescore feature matrix size overflows: {total_rows} PSMs x {} features",
            feat_names.len()
        )
    })?;
    info!(
        psms = total_rows,
        features = feat_names.len(),
        feature_matrix = %human_bytes(matrix_bytes as f64),
        folds = p.cfg.folds,
        "rescore: feature matrix size before allocation"
    );
    // What `extract.memory_budget_gib = "auto"` counts on (`extract::memory_budget`).
    let countable = || match crate::sched::memory_reading() {
        Some(m) => Some(m.resident.saturating_add(m.available)),
        None => crate::memlog::total_memory(),
    };
    if let Some((ceiling, auto)) =
        matrix_ceiling_exceeded(matrix_bytes, p.cfg.max_feature_matrix_gib, countable)
    {
        let which = if auto {
            "the memory this process can count on (rescore.max_feature_matrix_gib = \"auto\"; \
             0 removes the ceiling)"
        } else {
            "the configured rescore.max_feature_matrix_gib"
        };
        anyhow::bail!(
            "rescore feature matrix would be {} ({total_rows} PSMs x {} features x 4 bytes, \
             f32), over {which} of {ceiling:.2} GiB. This \
             is the matrix alone: per-PSM metadata, the one standardised training copy \
             native_tda holds (its peak is 1 + (folds - 1) / folds times this, 1.67x at \
             the default 3 folds and never above 2x) and the Python worker's own copy come on top. \
             Either raise the ceiling, or rescore fewer runs \
             per invocation -- `run_psm_q` is computed per source, so sub-batching costs no \
             per-run FDR, though it does change which PSMs share the pooled q_value.",
            human_bytes(matrix_bytes as f64),
            feat_names.len(),
        );
    }
    let (mut is_entrapment, mut is_real_target) = classify_entrapment(p.cfg, &protein, &is_decoy);
    let mut n = cid.len();
    // First row with a non-finite prelim_score/precursor_mz, if any. Found here but NOT
    // reported here: the serial validation this replaces checked a row's features before
    // its scalars and stopped at the first offending ROW, so the two answers are combined
    // once the feature scan has run (`bail_non_finite`).
    let mut bad_scalar = None;
    if n > 0 {
        let n_decoys = is_decoy.iter().filter(|&&v| v).count();
        let n_targets = n - n_decoys;
        require_both_labels(n_targets, n_decoys)?;
        bad_scalar = (0..n)
            .into_par_iter()
            .find_first(|&row| !prelim[row].is_finite() || !mz[row].is_finite());
    }
    let mut timings = PhaseTimings {
        pass1_ms: t_pass1.elapsed().as_millis(),
        ..PhaseTimings::default()
    };
    let t_features = Instant::now();

    // Pass 2: the feature values, either into the engine's own matrix or straight through
    // to the sidecar's handoff file.
    //
    // Under `rescore.strict` with a PIN sidecar, nothing in this process ever reads that
    // matrix. The handoff file is written FROM it and it is released immediately after
    // (that release is itself measured: docs/28), and strict turns a sidecar failure into
    // an error rather than a fall back to `native_tda`, so the native path that would read
    // it is unreachable. It was still materialised in full first -- one allocation of
    // `rows x features x 4` bytes, ~250 GB at experiment scale -- purely so that it could
    // be copied to disk. Streaming the competed feature columns straight into the handoff
    // removes it: what stays resident is one staging block of `HANDOFF_BATCH_ROWS` rows
    // (387 MB of staged f32 at 387 features, plus what `flush_block` transposes out of it
    // while a block is encoded, so call the transient roughly twice that), and the
    // non-finite validation moves into the same pass, inline with the narrowing, while the
    // row is still in cache.
    let sidecar_script = match p.cfg.classifier {
        RescorerKind::Mokapot => Some("mokapot_worker.py"),
        RescorerKind::NnTorch => Some("nn_rescore_worker.py"),
        _ => None,
    };
    // A pool with fewer decoys than `min_train_decoys` is ranked by prelim_score below.
    let n_train_decoys = is_decoy.iter().filter(|&&d| d).count();
    let few_decoys = n_train_decoys < p.cfg.min_train_decoys;
    // `python.is_some()` and `few_decoys` belong in this condition: without an interpreter
    // the sidecar fails before it reads anything, a few-decoy pool never starts it, and a
    // streamed handoff would be work thrown away (and left in the work directory).
    let stream_to_handoff =
        n > 0 && !few_decoys && p.cfg.strict && p.cfg.python.is_some() && sidecar_script.is_some();
    let mut feats_slot: Option<FeatureMatrix> = None;
    let mut prewritten: Option<SidecarPaths> = None;
    if stream_to_handoff {
        let paths = sidecar_paths(&p, sidecar_script.expect("checked in the condition"));
        check_sidecar_space(
            &paths.dir(),
            n,
            feat_names.len(),
            paths.format(),
            sidecar_script == Some("nn_rescore_worker.py"),
        )?;
        // The validation aborts the stream on the first offending row rather than after the
        // file is complete. A malformed competed table used to cost nothing: the serial
        // scan ran before `run_pin_sidecar` was ever entered and nothing had been written.
        // Deferring it until after `finish()` made the same failure cost a full handoff
        // write, which at experiment scale is hundreds of GB of IO for a run that was
        // always going to abort. The message is unchanged, because `bad_scalar` is already
        // known here and `bail_non_finite` still makes the same choice between the two on
        // the row index.
        let extra_slices: Option<Vec<&[f32]>> = ctx_feats.as_ref().map(|cf| cf.all_slices());
        let streamed = {
            let mut w = HandoffWriter::new(&paths, &feat_names, &is_decoy, &pform, &protein, &mz)?;
            let scan = for_each_feature_batch_with_extra(
                p.competed,
                &disk_feat_names,
                keep_mask.as_deref(),
                extra_slices.as_deref(),
                |b| {
                    // The row-at-a-time scan stopped at the first row that either held a
                    // non-finite feature or was the offending scalar row, and
                    // `bail_non_finite` chose between the two on the row index. A batch that
                    // holds the first bad feature, or reaches the scalar row, is where that
                    // row lies; the same call makes the same choice with the same message.
                    let bad_feature = b.first_non_finite();
                    if bad_feature.is_some()
                        || bad_scalar.is_some_and(|scalar_row| scalar_row < b.first_row + b.rows)
                    {
                        bail_non_finite(bad_feature, bad_scalar, &feat_names)?;
                    }
                    w.push_batch(b)
                },
            );
            // `finish` consumes the writer, and the `Err` arm drops it, so the file is
            // closed either way before the cleanup below.
            scan.and_then(|()| w.finish_timed())
        };
        let rows = match streamed {
            Ok((rows, encode)) => {
                timings.handoff_encode_ms = encode.as_millis();
                rows
            }
            Err(e) => {
                // A parquet handoff is written through `AtomicPath` and never appears at
                // its final name, but the PIN and the raw matrix are written to their final
                // paths directly, so an aborted stream would leave a truncated file for the
                // next reader to find. Take the rubble with us.
                paths.discard();
                return Err(e);
            }
        };
        // The metadata and the feature values come from two separate passes over the same
        // files. Nothing should be able to make them disagree, and if anything does, the
        // handoff is row-misaligned with every metadata column: refuse rather than train
        // on it.
        if let Err(e) = refuse_row_disagreement("the streamed handoff", rows as usize, n) {
            // Complete, but never handed to a worker: it would stay in the work directory.
            paths.discard();
            return Err(e);
        }
        info!(
            path = %paths.handoff,
            rows,
            features = feat_names.len(),
            elapsed_ms = t_features.elapsed().as_millis() as u64,
            encode_ms = timings.handoff_encode_ms as u64,
            "rescore: streamed the competed features into the sidecar handoff \
             (no engine-side feature matrix)"
        );
        prewritten = Some(paths);
    } else {
        let extra_slices: Option<Vec<&[f32]>> = ctx_feats.as_ref().map(|cf| cf.all_slices());
        let feats = load_feature_matrix_with_extra(
            p.competed,
            &disk_feat_names,
            total_rows,
            keep_mask.as_deref(),
            extra_slices.as_deref(),
        )?;
        // Same guard as the streamed path's: the feature pass and the metadata pass are
        // separate reads of the same files and only this comparison ties them together.
        refuse_row_disagreement("the feature matrix", feats.rows(), n)?;
        let bad_feature = feats
            .find_non_finite()
            .map(|(row, col)| (row, col, feats.row(row)[col]));
        bail_non_finite(bad_feature, bad_scalar, &feat_names)?;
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
                meta_bytes(&cid, &is_decoy, &pform, &protein),
            ),
        ],
    );
    info!(
        psms = n,
        features = feat_names.len(),
        folds = p.cfg.folds,
        "rescore: loaded competed PSMs"
    );

    // Track the path actually taken so the report reflects reality rather than a
    // hardcoded label, and pick the null the q-values are computed against.
    let mut classifier_used = "native_tda";
    let mut model_identity = "native-percolator-lite-v1".to_string();
    let mut qmode = QMode::Decoy;
    // The `MUMDIA_NN_*` knobs the NN worker inherited, when it ran (see `inherited_nn_env`).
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
        prelim.clone()
    } else {
        match p.cfg.classifier {
            RescorerKind::Mokapot => match run_pin_sidecar(
                &p,
                "mokapot_worker.py",
                &feat_names,
                &cid,
                &is_decoy,
                &pform,
                &protein,
                &mz,
                &mut feats_slot,
                &base,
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
                    native_scores(&p, kept_matrix(&feats_slot), &is_decoy, &base, &prelim)
                }
            },
            RescorerKind::NnTorch => match run_pin_sidecar(
                &p,
                "nn_rescore_worker.py",
                &feat_names,
                &cid,
                &is_decoy,
                &pform,
                &protein,
                &mz,
                &mut feats_slot,
                &base,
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
                    prelim.clone()
                }
                Err(e) => {
                    strict_or_warn(
                        p.cfg.strict,
                        &format!("NnTorch sidecar failed ({e})"),
                        "falling back to native_tda",
                    )?;
                    native_scores(&p, kept_matrix(&feats_slot), &is_decoy, &base, &prelim)
                }
            },
            RescorerKind::NativeTda => {
                native_scores(&p, kept_matrix(&feats_slot), &is_decoy, &base, &prelim)
            }
            RescorerKind::Entrapment => {
                let n_ent = is_entrapment.iter().filter(|&&b| b).count();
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
                    native_scores(&p, kept_matrix(&feats_slot), &is_decoy, &base, &prelim)
                } else if p.cfg.python.is_some() {
                    match run_entrapment_gbm(
                        &p,
                        &feat_names,
                        &cid,
                        &base,
                        &is_entrapment,
                        &is_decoy,
                        kept_matrix(&feats_slot),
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
                            // `is_decoy`, not `is_entrapment`: the negative class for
                            // TRAINING is the in-silico decoy population, exactly as on
                            // every other classifier path. Entrapment is the evaluation
                            // null and must stay held out -- training on it makes the
                            // leak estimate a measure of the fit rather than of the FDR.
                            // Passing `is_entrapment` here also inverted the semantics of
                            // `percolator_lite`'s positive set, which selects on
                            // `is_decoy == false`: every entrapment row with a low
                            // internal q was recruited as a POSITIVE training example and
                            // counted as a target inside the loop's own q estimate.
                            model_identity = "native-percolator-lite-entrapment-v1".to_string();
                            qmode = QMode::Entrapment;
                            native_scores(&p, kept_matrix(&feats_slot), &is_decoy, &base, &prelim)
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
                    native_scores(&p, kept_matrix(&feats_slot), &is_decoy, &base, &prelim)
                }
            }
        }
    };
    if let Some((row, score)) = scores
        .iter()
        .enumerate()
        .find(|(_, score)| !score.is_finite())
    {
        anyhow::bail!("rescore produced non-finite score at flat row {row}: {score}");
    }
    timings.classifier_ms = t_classifier.elapsed().as_millis();
    let t_collapse = Instant::now();

    // Top-K per-candidate collapse (#7): keep only the best-scoring peak per
    // (source, candidate_id), so the rescorer (not the up-front apex pick) selects
    // the peak and the terminal q-null is exactly one row per candidate. Promoting K
    // peaks therefore does not K-inflate the decoy null. Guarded: at
    // promote_top_peaks = 1 every candidate has a single peak, `best.len() == n`, and
    // the whole block is a no-op (byte-identical). Decoys collapse by the identical
    // rule, so target/decoy exchangeability is preserved. Tie-break: lower peak_rank
    // then lower row index (deterministic).
    //
    // The no-op is now detected before the map is built (`every_candidate_is_unique`):
    // the map was `with_capacity(n)` over every row, ~9 GB transient at the 258.75M-row
    // immunopeptidomics pool, to find that no key repeats.
    if n > 0 && !every_candidate_is_unique(&source, &cid) {
        let mut best: HashMap<(u32, u32), usize> = HashMap::with_capacity(n);
        for i in 0..n {
            let key = (source[i], cid[i]);
            match best.get(&key) {
                Some(&j) => {
                    let better = scores[i] > scores[j]
                        || (scores[i] == scores[j] && (peak_rank[i], i) < (peak_rank[j], j));
                    if better {
                        best.insert(key, i);
                    }
                }
                None => {
                    best.insert(key, i);
                }
            }
        }
        if best.len() < n {
            let mut keep: Vec<usize> = best.into_values().collect();
            keep.sort_unstable();
            macro_rules! keep_rows {
                ($($v:ident),+ $(,)?) => {$(
                    { let tmp: Vec<_> = keep.iter().map(|&i| $v[i].clone()).collect(); $v = tmp; }
                )+};
            }
            // The flat string columns gather their own text rather than cloning one
            // `String` per kept row.
            pform = pform.gather(&keep);
            protein = protein.gather(&keep);
            keep_rows!(
                cid,
                base,
                charge,
                prelim,
                apex_rt,
                elution_lo,
                elution_hi,
                mz,
                source,
                scores,
                peak_rank,
                is_decoy,
                is_entrapment,
                is_real_target
            );
            n = keep.len();
            info!(kept = n, "rescore: top-K per-candidate best-peak collapse");
        }
    }
    timings.collapse_ms = t_collapse.elapsed().as_millis();

    // Precursor ids: peptidoform + charge interned to dense u32 in first-seen order, like
    // the protein path. The shadow demotion's first pass and `precursor_q` both group on
    // them, and nothing but the scores changes in between.
    let precursor_id: Vec<u32> = {
        let mut interner: HashMap<(&str, i32), u32> = HashMap::new();
        let mut ids = Vec::with_capacity(pform.len());
        for (pf, &z) in pform.iter().zip(charge.iter()) {
            let next = interner.len() as u32;
            ids.push(*interner.entry((pf, z)).or_insert(next));
        }
        ids
    };

    // Shadow demotion (`rescore.shadow_min_shared`, `shadow_demote`), before the q-values
    // below are computed. Default-on since 2026-10-08, so a standalone rescore without the
    // library fragments skips it with a warning rather than failing.
    if p.cfg.shadow_min_shared > 0 && p.shadow.is_none() {
        tracing::warn!(
            "rescore: shadow demotion skipped: this rescore has no library fragments or \
             isolation windows (pass --lib-fragments and --isolation-windows, or set \
             rescore.shadow_min_shared = 0)"
        );
    }
    if let (true, Some(inputs)) = (p.cfg.shadow_min_shared > 0, p.shadow.as_ref()) {
        shadow_demote(
            &mut scores,
            &source,
            &precursor_id,
            &cid,
            &base,
            &apex_rt,
            &mz,
            &peak_rank,
            &is_decoy,
            &is_entrapment,
            &is_real_target,
            qmode,
            p.cfg,
            inputs,
        )?;
    }
    let t_q = Instant::now();

    // PSM-level q-values against the selected null. The split form reads the two columns
    // in place: the pair form made the stage copy them into an `n * 16` byte buffer first,
    // 4.1 GB at the 258.75M-row immunopeptidomics pool, for one walk into the kernel.
    let psm_q = match qmode {
        QMode::Decoy => target_decoy_q_split(&scores, &is_decoy),
        QMode::Entrapment => entrapment_q(
            &scores,
            &is_entrapment,
            &is_real_target,
            p.cfg.entrapment_ratio,
        ),
    };

    // Peptide-level q: reduce to best PSM per base peptide, q on that set, map
    // back. Protein-group q: same over the protein-accession-set string (the MVP
    // grouping; decoys carry a DECOY_ prefix). Full parsimony/razor is a later
    // option (docs/12_quant_lfq_align_mbr_report_audit.md). Group score = best
    // member PSM score.
    let peptide_q = grouped_q(
        &base,
        &scores,
        &is_decoy,
        &is_entrapment,
        &is_real_target,
        qmode,
        p.cfg.entrapment_ratio,
    );
    // Intern the protein-accession-set strings to dense u32 ids once (first-seen
    // order) so protein-group grouping runs over integers exactly like the peptide
    // path, avoiding hashing/cloning ~574k strings per grouped_q lookup. The map is
    // bijective, so grouping and the resulting per-PSM q-values are unchanged.
    //
    // The interner grows with the DISTINCT keys and is not presized: `with_capacity(n)`
    // would size it by rows, 17.7 GB at the immunopeptidomics pool, for a key set that
    // is a small fraction of them (69,958 proteins over 879,027 rows on HYE).
    let protein_id: Vec<u32> = {
        let mut interner: HashMap<&str, u32> = HashMap::new();
        let mut ids = Vec::with_capacity(protein.len());
        for s in protein.iter() {
            let next = interner.len() as u32;
            ids.push(*interner.entry(s).or_insert(next));
        }
        ids
    };
    let pg_q = grouped_q(
        &protein_id,
        &scores,
        &is_decoy,
        &is_entrapment,
        &is_real_target,
        qmode,
        p.cfg.entrapment_ratio,
    );
    // Multi-context q-values (docs/11_compete_rescore_fdr.md). The pooled per-PSM q
    // is `experiment_psm_q`; `run_psm_q` re-runs TDA within each source (run) so a
    // per-run quant/report gets a real per-run FDR rather than the pooled value;
    // `precursor_q` groups on peptidoform+charge. `global_q_value` and
    // `experiment_psm_q` are kept as byte-identical aliases of the pooled q for
    // backward-compat, and are written from the SAME Arrow array below rather than from
    // two more copies of the column (see `write_scored_table`).
    // Per-run PSM q: TDA within each source separately (`per_source_q`). Single-run
    // (source all-zero) => equals `q_value`. No floats are summed.
    let run_psm_q = per_source_q(
        &source,
        &scores,
        &is_decoy,
        &is_entrapment,
        &is_real_target,
        qmode,
        p.cfg.entrapment_ratio,
        &psm_q,
    );
    // Precursor-level q: group on peptidoform+charge (`precursor_id`) and run TDA over the
    // best PSM per precursor.
    let precursor_q = grouped_q(
        &precursor_id,
        &scores,
        &is_decoy,
        &is_entrapment,
        &is_real_target,
        qmode,
        p.cfg.entrapment_ratio,
    );

    // Reported IDs: real targets in entrapment mode (spike-in excluded), else all
    // non-decoy targets.
    let is_reported: Vec<bool> = match qmode {
        QMode::Decoy => is_decoy.iter().map(|d| !d).collect(),
        QMode::Entrapment => is_real_target.clone(),
    };

    let n_psm_1 = (0..n)
        .filter(|&i| is_reported[i] && psm_q[i] <= 0.01)
        .count();
    let n_pep_1 = count_distinct(&base, |i| is_reported[i] && peptide_q[i] <= 0.01);
    let n_pg_1 = count_distinct(&protein_id, |i| is_reported[i] && pg_q[i] <= 0.01);
    let n_prec_1 = count_distinct(&precursor_id, |i| is_reported[i] && precursor_q[i] <= 0.01);
    // Entrapment leak: spike-in peptides passing the 1% gate. A running check on
    // FDR validity (should track the reported q if the null is well-modelled).
    let n_entrap_1 = count_distinct(&base, |i| is_entrapment[i] && peptide_q[i] <= 0.01);
    timings.q_ms = t_q.elapsed().as_millis();
    let t_write = Instant::now();

    let (rows, scored_hash) = write_scored(
        p.out,
        true,
        ScoredColumns {
            cid,
            pform,
            charge,
            is_decoy,
            protein,
            base,
            apex_rt,
            elution_lo,
            elution_hi,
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
        // Computed while the table was written.
        content_hash: scored_hash.expect("write_scored hashes when asked"),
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
    let run_precursor: Vec<u32> = {
        let mut interner: HashMap<(u32, u32), u32> = HashMap::new();
        source
            .iter()
            .zip(precursor_id)
            .map(|(&s, &k)| {
                let next = interner.len() as u32;
                *interner.entry((s, k)).or_insert(next)
            })
            .collect()
    };
    let pq1 = grouped_q(
        &run_precursor,
        scores,
        is_decoy,
        is_entrapment,
        is_real_target,
        qmode,
        cfg.entrapment_ratio,
    );
    let accepted: Vec<bool> = (0..n).map(|i| !is_decoy[i] && pq1[i] <= 0.01).collect();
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
struct ScoredColumns {
    cid: Vec<u32>,
    pform: FlatStr,
    charge: Vec<i32>,
    /// `label`, as the bit every read of it in this stage takes. `validate_labels` (the
    /// check reproduced in `run`) guarantees the column is exactly {"target", "decoy"},
    /// so writing `if decoy {"decoy"} else {"target"}` reproduces the input bytes.
    is_decoy: Vec<bool>,
    protein: FlatStr,
    base: Vec<u32>,
    apex_rt: Vec<f64>,
    elution_lo: Vec<f64>,
    elution_hi: Vec<f64>,
    scores: Vec<f64>,
    psm_q: Vec<f64>,
    peptide_q: Vec<f64>,
    pg_q: Vec<f64>,
    prelim: Vec<f64>,
    source: Vec<u32>,
    run_psm_q: Vec<f64>,
    precursor_q: Vec<f64>,
    peak_rank: Vec<i32>,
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
fn write_scored_table(path: &str, c: ScoredColumns) -> Result<u64> {
    Ok(write_scored(path, false, c)?.0)
}

/// [`write_scored_table`], hashing the table while it is written when `hash` is set; the
/// bytes are the same either way.
fn write_scored(path: &str, hash: bool, c: ScoredColumns) -> Result<(u64, Option<String>)> {
    use arrow::array::{ArrayRef, Int32Array, StringArray, UInt32Array};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;

    let schema = scored_schema();
    let nrows = c.cid.len();
    // Every column is sliced at the same `lo..hi` below, so a column that a row gather of
    // `run` left behind would be written misaligned rather than fail.
    for (name, len) in [
        ("peptidoform", c.pform.len()),
        ("charge", c.charge.len()),
        ("label", c.is_decoy.len()),
        ("protein", c.protein.len()),
        ("base_peptide_id", c.base.len()),
        ("apex_rt", c.apex_rt.len()),
        ("elution_lo", c.elution_lo.len()),
        ("elution_hi", c.elution_hi.len()),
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
    let mut opts = mumdia_io::table::WriteOptions::new();
    if hash {
        opts = opts.content_hash();
    }
    let mut w = mumdia_io::table::BatchWriter::with_options(path, schema.clone(), opts)?;
    // At least one batch, so a scored table with no rows still writes its schema.
    let mut lo = 0usize;
    loop {
        let hi = (lo + SCORED_CHUNK_ROWS).min(nrows);
        // `StringArray::from(Vec<String>)` IS `StringArray::from_iter_values` in arrow 59
        // (`string_array.rs`), so building the same values from the flat columns and from
        // the label bits produces the identical offsets+values buffers, and therefore the
        // identical parquet. `the_flat_metadata_columns_write_the_same_scored_parquet`
        // pins that against the previous `Vec<String>` construction.
        let protein: ArrayRef = Arc::new(StringArray::from_iter_values(c.protein.range(lo, hi)));
        let f = |v: &[f64]| -> ArrayRef {
            Arc::new(Float64Array::from_iter_values(v[lo..hi].iter().copied()))
        };
        let q: ArrayRef = f(&c.psm_q);
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(UInt32Array::from_iter_values(c.cid[lo..hi].iter().copied())),
            Arc::new(StringArray::from_iter_values(c.pform.range(lo, hi))),
            Arc::new(Int32Array::from_iter_values(
                c.charge[lo..hi].iter().copied(),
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
            f(&c.elution_lo),
            f(&c.elution_hi),
            f(&c.scores),
            q.clone(),
            f(&c.peptide_q),
            protein,
            f(&c.pg_q),
            q.clone(),
            f(&c.prelim),
            Arc::new(UInt32Array::from_iter_values(
                c.source[lo..hi].iter().copied(),
            )),
            f(&c.run_psm_q),
            q,
            f(&c.precursor_q),
            Arc::new(Int32Array::from_iter_values(
                c.peak_rank[lo..hi].iter().copied(),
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

/// Per-PSM entrapment classification from the protein-accession string. A target
/// is entrapment when its protein contains `entrapment_marker`, does not contain
/// `entrapment_exclude` (if set), and does not match any
/// `entrapment_contaminant_markers` (genuine contaminants inside the spike-in
/// proteome, e.g. keratins, which are real and so must not be used as negatives).
/// Everything else non-decoy is a real target. Decoys are neither. Returns
/// `(is_entrapment, is_real_target)`.
fn classify_entrapment(
    cfg: &RescoreConfig,
    protein: &FlatStr,
    is_decoy: &[bool],
) -> (Vec<bool>, Vec<bool>) {
    let marker = cfg.entrapment_marker.as_deref();
    let exclude = cfg.entrapment_exclude.as_deref();
    let contaminants = &cfg.entrapment_contaminant_markers;
    let n = protein.len();
    let mut ent = vec![false; n];
    let mut real = vec![false; n];
    for i in 0..n {
        if is_decoy[i] {
            continue;
        }
        let acc = protein.get(i);
        let is_ent = match marker {
            Some(m) => {
                acc.contains(m)
                    && exclude.is_none_or(|e| !acc.contains(e))
                    && !contaminants.iter().any(|c| acc.contains(c.as_str()))
            }
            None => false,
        };
        ent[i] = is_ent;
        real[i] = !is_ent;
    }
    (ent, real)
}

/// The per-source PSM q column: the pooled kernel (`qmode`) re-run within each source,
/// scattered back to the rows.
///
/// The rows of one source are one contiguous run whenever `source` does not decrease,
/// which is how the stage concatenates its inputs, so each source's rows are a slice and
/// the kernel reads them in place. The previous form collected one row-index vector per
/// source (8 bytes per row, all alive at once) and copied the scores and labels out
/// through them; the slice holds the same rows in the same order, so the kernel sees the
/// same input and returns the same q. With a single source the input IS the pooled one,
/// and `pooled` (the kernel's output on it) is returned as is. `run` refuses input sources
/// that decrease and both of its row gathers keep the row order, so a `source` that
/// decreases here is a bug, and it panics rather than return a wrong per-run q.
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
fn every_candidate_is_unique(source: &[u32], cid: &[u32]) -> bool {
    if source.windows(2).any(|w| w[1] < w[0]) {
        return false;
    }
    let Some(&max) = cid.iter().max() else {
        return true;
    };
    let mut current = source.first().copied();
    if max > UNIQUE_BITSET_MAX_ID {
        // Ids far above any library (one row with id `u32::MAX` asked for 512 MiB of
        // bitset): a set of the ids seen, which is bounded by the rows instead.
        let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for (&s, &c) in source.iter().zip(cid) {
            if Some(s) != current {
                seen.clear();
                current = Some(s);
            }
            if !seen.insert(c) {
                return false;
            }
        }
        return true;
    }
    let mut seen = vec![0u64; max as usize / 64 + 1];
    for (&s, &c) in source.iter().zip(cid) {
        if Some(s) != current {
            seen.fill(0);
            current = Some(s);
        }
        let (word, bit) = (c as usize / 64, 1u64 << (c % 64));
        if seen[word] & bit != 0 {
            return false;
        }
        seen[word] |= bit;
    }
    true
}

/// Largest candidate id [`every_candidate_is_unique`] spends a bit on: 2^28 ids are 32 MiB,
/// above the largest library searched (203M precursors).
const UNIQUE_BITSET_MAX_ID: u32 = (1 << 28) - 1;

/// A group's winning row: its score, the three label bits it carries into the q kernel,
/// and the flat row index the q is written back to.
type GroupBest = (f64, bool, bool, bool, usize);

/// Group ids as a dense `0..span` range, so the reduction below can index an array
/// instead of hashing.
///
/// `protein_id` and `precursor_id` arrive dense already (both were interned in `run`
/// immediately before the call), so their span IS their group count and they always take
/// the direct arm. `base_peptide_id` is dense over the LIBRARY, not over the competed
/// rows: at 203M precursors an array indexed by it would be gigabytes for a few million
/// rows. So index directly while the span is no larger than the row count, and otherwise
/// intern, which costs one hash per row but bounds the array by the number of groups. The
/// interning is a permutation of the group labels, and the reduction's result does not
/// depend on which integer names a group, so the two arms agree row for row
/// (`grouped_q_is_the_same_on_a_dense_and_a_sparse_key_space`).
///
/// The gate is `span <= n`, not a multiple of it, because the array is 24 bytes per SLOT
/// and the alternative is not free but is bounded by the ROW count. At n rows the direct
/// arm costs `24 * span`; the interning arm costs `4n` for the ids plus `24k` for the k
/// distinct groups (k <= n), with its own `HashMap<u32, u32>` (9 bytes per bucket over
/// next_pow2(8n/7) buckets, about 18n) live only while it runs -- so at most about 28n
/// bytes, and at the six-run Astral pool (n = 3,133,636) 76 MB against the direct arm's
/// 24 * span. The two cross at span ~ 1.2n. An earlier `4n` gate admitted span up to
/// 12.5M there, i.e. 301 MB, which is worse than both the interning arm AND the
/// `HashMap<u32, GroupBest>` this rewrite replaced (4,194,304 buckets x 33 bytes = 138 MB)
/// -- and `base_peptide_id` against a 6-12M base-peptide library lands precisely in that
/// band. Under `span <= n` the direct arm is at most 24n, which is inside the interning
/// arm's own bound and saves it one hash per row.
fn dense_group_ids(keys: &[u32]) -> (std::borrow::Cow<'_, [u32]>, usize) {
    let Some(&max) = keys.iter().max() else {
        return (std::borrow::Cow::Borrowed(keys), 0);
    };
    let span = max as usize + 1;
    // `.max(1024)` so a handful of rows with a scattered key space does not build a hash
    // table to save 24 KB.
    if span <= keys.len().max(1024) {
        return (std::borrow::Cow::Borrowed(keys), span);
    }
    let mut interner: HashMap<u32, u32> = HashMap::with_capacity(keys.len().min(span));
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
/// The reduction indexes a `Vec<Option<GroupBest>>` rather than hashing, because two of
/// the three calls have a group count close to the row count and were building the
/// largest hash table in the stage to reproduce their own input: measured on
/// out_hye/psms_competed.parquet, 746,772 distinct `base_peptide_id` and 879,018 distinct
/// (peptidoform, charge) over 879,027 rows, against 69,958 distinct proteins.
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
    let (ids, span) = dense_group_ids(keys);
    // Keep the winning row index with each picked group. Exact target/null score
    // ties go to the active null (decoy or entrapment) so input row order cannot
    // make the accepted set anti-conservative.
    let mut best: Vec<Option<GroupBest>> = vec![None; span];
    // Counted here rather than recovered from the collect below, so `picked` can be sized
    // exactly: see the comment on its allocation.
    let mut n_groups = 0usize;
    for i in 0..n {
        // In entrapment mode the in-silico decoys are not the null, so they must not
        // compete for the group. A target and its paired decoy SHARE `base_peptide_id`
        // by construction (`make_reverse_decoys.py` and the native `peptidoforms.rs`
        // both copy it), so a decoy that outscored its target
        // won the group -- and its tuple is `is_entrapment = false, is_real = false`, so
        // it counted toward neither the entrapment nor the real population and the group
        // vanished from the analysis entirely, while the real target was assigned 1.0.
        // Both `target_peptides_at_1pct` and the entrapment leak metric are computed
        // from this q, so the FDR-validity instrument was measured on a population that
        // decoys had partially deleted, and the leak count was under-reported.
        // Skipped rows keep the default 1.0 below, which is right: a decoy has no
        // meaningful entrapment-calibrated group q.
        if matches!(qmode, QMode::Entrapment) && is_decoy[i] {
            continue;
        }
        // `get_or_insert` is `HashMap::entry(..).or_insert(..)`: the placeholder score is
        // NEG_INFINITY, so the comparison below promotes the first row of a group unless
        // its own score is NEG_INFINITY or NaN, in which case the tuple already holds
        // that row's flags and index and is left alone. Same arithmetic, same outcome.
        let slot = &mut best[ids[i] as usize];
        n_groups += usize::from(slot.is_none());
        let e = slot.get_or_insert((
            f64::NEG_INFINITY,
            is_decoy[i],
            is_entrapment[i],
            is_real[i],
            i,
        ));
        let incoming_null = match qmode {
            QMode::Decoy => is_decoy[i],
            QMode::Entrapment => is_entrapment[i],
        };
        let current_null = match qmode {
            QMode::Decoy => e.1,
            QMode::Entrapment => e.2,
        };
        if scores[i] > e.0 || (scores[i] == e.0 && incoming_null && !current_null) {
            *e = (scores[i], is_decoy[i], is_entrapment[i], is_real[i], i);
        }
    }
    // The picked groups, in ascending key order. The hash version read them out of
    // `HashMap::keys()` and then probed the map four more times per group; this walk is
    // one pass, and it also removes a dependency on `HashMap` iteration order, which the
    // project bans even where it is harmless (it was harmless: a group's q depends only
    // on the multiset of (score, is_null), because every member of a tied block is
    // assigned the same qmin and the totals are order-free).
    //
    // `with_capacity(n_groups)` + `extend`, NOT `collect`. `Flatten`'s `size_hint` lower
    // bound is 0 -- `Option<T>` is not a `ConstSizeIntoIterator`, only arrays are -- so
    // `collect` grows from nothing by doubling and lands on next_pow2(n_groups) slots:
    // verified with rustc -O, `len = 3,133,636` gave `capacity = 4,194,304`, 100.7 MB of
    // allocation for 75.2 MB of groups, and the final doubling holds the 50.3 MB
    // predecessor as well while `best` is still owned by the `IntoIter`. That made the
    // COLLECT the peak of this function (226 MB at the Astral pool, 882 MB at 11.6M rows)
    // rather than the kernel call below. Sized exactly it is 75.2 + 75.2 = 150 MB there,
    // and the peak moves back to the kernel.
    let mut picked: Vec<GroupBest> = Vec::with_capacity(n_groups);
    picked.extend(best.into_iter().flatten());
    debug_assert_eq!(picked.len(), n_groups);
    let qv = match qmode {
        // Read in place, not through an `n_groups * 16` byte pair buffer.
        QMode::Decoy => target_decoy_q_by(picked.len(), |k| (picked[k].0, picked[k].1)),
        QMode::Entrapment => {
            let sc: Vec<f64> = picked.iter().map(|g| g.0).collect();
            let e: Vec<bool> = picked.iter().map(|g| g.2).collect();
            let r: Vec<bool> = picked.iter().map(|g| g.3).collect();
            entrapment_q(&sc, &e, &r, ratio)
        }
    };
    // Assign the group q ONLY to the picked winning row of each group. A
    // losing sibling (a lower-scoring charge/mod variant, which may itself be a
    // false target) must not inherit the winner's low q; it gets 1.0. The
    // report/counts dedup by key on the winner, so peptide/PG counts are
    // unchanged, but per-PSM peptide_q/pg_q no longer propagate to losers.
    let mut out = vec![1.0f64; n];
    for (g, q) in picked.iter().zip(qv) {
        out[g.4] = q;
    }
    out
}

/// Run the entrapment GBM sidecar: write a Parquet of features + meta columns,
/// invoke `entrapment_worker.py`, read back candidate_id + score. Positives are
/// real targets, negatives are spike-in (entrapment) targets; the worker fits a
/// gradient-boosted classifier out-of-fold by base peptide (the positional-CLI
/// file contract in docs/13_sidecars.md, as for the MS2PIP/DeepLC/Mokapot
/// sidecars).
#[allow(clippy::too_many_arguments)]
fn run_entrapment_gbm(
    p: &RescoreParams,
    feat_names: &[String],
    cid: &[u32],
    base: &[u32],
    is_entrapment: &[bool],
    is_decoy: &[bool],
    feats: &FeatureMatrix,
) -> Result<Vec<f64>> {
    let python = p
        .cfg
        .python
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("classifier=entrapment GBM requires rescore.python"))?;
    std::fs::create_dir_all(p.work_dir).ok();
    // Per-invocation names (`invocation_tag`, which a shared MUMDIA_SIDECAR_DIR needs);
    // see also the note in `sidecar::run_ms2pip`.
    let tag = invocation_tag(p.out);
    let inp = format!("{}/entrapment_in_{tag}.parquet", p.work_dir);
    let outp = format!("{}/entrapment_out_{tag}.parquet", p.work_dir);

    let mut cols = vec![
        // Unique per-row id for score readback: candidate_id repeats across
        // competed runs, so mapping scores back by candidate_id collides (later
        // runs overwrite earlier). Map by this flat row index instead.
        Col::U32("row_id".into(), (0..cid.len()).map(|i| i as u32).collect()),
        Col::U32("candidate_id".into(), cid.to_vec()),
        Col::U32("base_peptide_id".into(), base.to_vec()),
        Col::I32(
            "is_entrapment".into(),
            is_entrapment.iter().map(|&b| b as i32).collect(),
        ),
        Col::I32(
            "is_decoy".into(),
            is_decoy.iter().map(|&b| b as i32).collect(),
        ),
    ];
    // f32, as the matrix holds them: the worker widens every column to f64 on read, so its
    // input is the same either way, and the f64 table was twice the size.
    for (fi, name) in feat_names.iter().enumerate() {
        cols.push(Col::F32(
            name.clone(),
            (0..cid.len()).map(|i| feats.row(i)[fi]).collect(),
        ));
    }
    check_sidecar_space(
        p.work_dir,
        cid.len(),
        feat_names.len(),
        HandoffFormat::Parquet,
        false,
    )?;
    write_table(&inp, cols)?;

    let script = crate::sidecar::resolve_script(p.script_dir, "entrapment_worker.py");
    let status = std::process::Command::new(python)
        .arg(&script)
        .arg(&inp)
        .arg(&outp)
        .arg(p.cfg.folds.to_string())
        .env("PYTHONUTF8", "1")
        .status()?;
    if !status.success() {
        anyhow::bail!("entrapment worker exited with {status}");
    }

    let t = TableFile::open(&outp)?;
    let orid = t.u32("row_id")?;
    let osc = t.f64("score")?;
    let aligned = align_sidecar_scores(&orid, &osc, cid.len(), "entrapment_worker")?;
    drop(t);
    remove_sidecar_files(&[&inp, &outp], keep_handoff());
    Ok(aligned)
}

/// The feature matrix, for the paths that read it.
///
/// It is absent in exactly two situations, both of them `rescore.strict` with a PIN
/// sidecar: it was streamed past (never built) or released once the worker had its own copy
/// on disk. Strict has no native fallback, so neither situation leaves a reader; every
/// caller of this function is on a non-strict or native path, where the matrix was built.
fn kept_matrix(slot: &Option<FeatureMatrix>) -> &FeatureMatrix {
    slot.as_ref().expect(
        "the feature matrix is absent only under rescore.strict with a sidecar classifier, \
         which has no native fallback",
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

/// The raw handoff's state (`rescore.handoff = raw`): the `.npy` matrix being written, and
/// the per-feature range the worker's constant-column drop reads instead of a parquet
/// footer. The metadata parquet and the description are written by `finish`.
struct RawHandoff {
    matrix: std::io::BufWriter<std::fs::File>,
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
    /// A decoded batch, row-major, and its little-endian bytes; reused.
    block: Vec<f32>,
    bytes: Vec<u8>,
}

/// The format tag and version of a raw handoff's description; the worker refuses any
/// other.
const RAW_HANDOFF_FORMAT: &str = "mumdia-raw-f32";
const RAW_HANDOFF_VERSION: u32 = 1;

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
        Ok(RawHandoff {
            matrix,
            matrix_path,
            meta_path,
            desc_path: paths.handoff.clone(),
            rows_expected: rows,
            nf,
            min: vec![f32::INFINITY; nf],
            max: vec![f32::NEG_INFINITY; nf],
            block: Vec::new(),
            bytes: Vec::new(),
        })
    }

    fn push_row(&mut self, values: &[f32]) -> Result<()> {
        use std::io::Write as _;
        for (j, &v) in values[..self.nf].iter().enumerate() {
            self.min[j] = total_min(self.min[j], v);
            self.max[j] = total_max(self.max[j], v);
            self.matrix.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    /// A decoded batch: its rows row-major into the reused block (in parallel over row
    /// chunks), each feature's range from its own column (in parallel over features),
    /// and the block's little-endian bytes into the file: the block itself on a
    /// little-endian target, a converted copy (in parallel) on any other.
    fn push_batch(&mut self, b: &FeatureBatch<'_>) -> Result<()> {
        use std::io::Write as _;
        let (nf, k) = (self.nf, b.rows);
        if k == 0 || nf == 0 {
            return Ok(());
        }
        self.block.clear();
        self.block.resize(k * nf, 0.0);
        b.rows_into(0, &mut self.block);
        let ranges: Vec<(f32, f32)> = (0..nf)
            .into_par_iter()
            .map(|j| {
                (0..k).fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), r| {
                    let v = b.value(j, r);
                    (total_min(lo, v), total_max(hi, v))
                })
            })
            .collect();
        for (j, (lo, hi)) in ranges.into_iter().enumerate() {
            self.min[j] = total_min(self.min[j], lo);
            self.max[j] = total_max(self.max[j], hi);
        }
        if cfg!(target_endian = "little") {
            // The block's memory is the file's bytes already.
            use arrow::datatypes::ToByteSlice as _;
            self.matrix
                .write_all(self.block.as_slice().to_byte_slice())?;
            return Ok(());
        }
        const VALUES: usize = 1 << 14;
        self.bytes.clear();
        self.bytes.resize(k * nf * 4, 0);
        self.bytes
            .par_chunks_mut(VALUES * 4)
            .zip(self.block.par_chunks(VALUES))
            .for_each(|(out, vals)| {
                for (o, v) in out.chunks_exact_mut(4).zip(vals) {
                    o.copy_from_slice(&v.to_le_bytes());
                }
            });
        self.matrix.write_all(&self.bytes)?;
        Ok(())
    }

    /// Close the matrix, write the metadata parquet, then the description: the file the
    /// worker is given is the last one written, so its presence says the others are whole.
    #[allow(clippy::too_many_arguments)]
    fn finish(
        self,
        rows: u64,
        feat_names: &[String],
        is_decoy: &[bool],
        pform: &FlatStr,
        protein: &FlatStr,
        mz: &[f64],
    ) -> Result<u64> {
        use arrow::record_batch::RecordBatch;
        use std::io::Write as _;
        let RawHandoff {
            mut matrix,
            matrix_path,
            meta_path,
            desc_path,
            rows_expected,
            min,
            max,
            ..
        } = self;
        matrix.flush()?;
        drop(matrix);
        if rows as usize != rows_expected {
            anyhow::bail!(
                "the raw handoff {matrix_path} declares {rows_expected} rows and {rows} were \
                 written"
            );
        }
        let (head, tail) = handoff_meta_fields();
        let schema = std::sync::Arc::new(arrow::datatypes::Schema::new(
            head.into_iter().chain(tail).collect::<Vec<_>>(),
        ));
        let mut w = mumdia_io::table::BatchWriter::with_row_group_rows(
            &meta_path,
            schema.clone(),
            HANDOFF_ROW_GROUP_ROWS,
        )?;
        let n = rows_expected;
        let mut start = 0usize;
        while start < n {
            let end = (start + HANDOFF_BATCH_ROWS).min(n);
            let mut arrays = handoff_meta_head(start, end, is_decoy, mz)?;
            arrays.extend(handoff_meta_tail(start, end, pform, protein)?);
            w.write(&RecordBatch::try_new(schema.clone(), arrays)?)?;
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
            &desc_path,
            &json!({
                "format": RAW_HANDOFF_FORMAT,
                "version": RAW_HANDOFF_VERSION,
                "rows": n,
                "features": feat_names,
                "features_file": file_name(&matrix_path),
                "metadata_file": file_name(&meta_path),
                "row_group_rows": HANDOFF_ROW_GROUP_ROWS,
                // Nothing reads the matrix after the worker unless the files are kept, so
                // the worker may standardise it where it lies instead of copying it.
                "in_place": !keep_handoff(),
                "min": bounds(&min),
                "max": bounds(&max),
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
    pform: &FlatStr,
    protein: &FlatStr,
) -> Result<Vec<arrow::array::ArrayRef>> {
    use arrow::array::ArrayRef;
    use std::sync::Arc;
    let k = end - start;
    let peptide: ArrayRef = Arc::new(string_column(k, 28, |r, s| {
        s.push_str("-.");
        s.push_str(pform.get(start + r));
        s.push_str(".-");
    })?);
    // `StringArray::from(Vec<String>)` is `from_iter_values`, so the same bytes.
    let proteins: ArrayRef = Arc::new(arrow::array::StringArray::from_iter_values(
        (start..end).map(|i| protein.get(i)),
    ));
    Ok(vec![peptide, proteins])
}

/// The sidecar handoff file, written one row at a time.
///
/// Same logical contract in both encodings - `SpecId`, `Label`, `ScanNr`, `ExpMass`,
/// `CalcMass`, the feature columns, `Peptide`, `Proteins` - so the worker reads either
/// format from the same column names. Parquet applies to `nn_torch` only; `mokapot_worker`
/// goes through `mokapot.read_pin()`, which requires the tab-separated form.
///
/// Features are `f32` in the parquet: the TSV writes `{:.6}` and the worker casts to
/// float32 anyway, so f32 matches what is actually used, halves the file, and does not
/// silently increase precision relative to the validated TSV reference.
///
/// Row-at-a-time, rather than a function over a resident matrix, because the source is
/// either that matrix or the competed parquet itself (`for_each_feature_row`) and neither
/// caller should hold a second copy. The parquet blocks are the same
/// `HANDOFF_BATCH_ROWS`-row blocks written before, with the same values in the same order,
/// so the file is unchanged.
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
    /// `label`, reduced to the bit the PIN's `Label` column and the parquet's need.
    is_decoy: &'a [bool],
    pform: &'a FlatStr,
    protein: &'a FlatStr,
    mz: &'a [f64],
}

impl<'a> HandoffWriter<'a> {
    fn new(
        paths: &SidecarPaths,
        feat_names: &'a [String],
        is_decoy: &'a [bool],
        pform: &'a FlatStr,
        protein: &'a FlatStr,
        mz: &'a [f64],
    ) -> Result<HandoffWriter<'a>> {
        use arrow::datatypes::{DataType, Field, Schema};
        use std::io::Write as _;
        use std::sync::Arc;

        let sink = if paths.kind == HandoffKind::Raw {
            HandoffSink::Raw(Box::new(RawHandoff::create(
                paths,
                feat_names.len(),
                is_decoy.len(),
            )?))
        } else if paths.kind == HandoffKind::Parquet {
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
                // Reserved lazily, by whichever of `push_row` and `push_batch` stages the
                // first block, so the path that is not used allocates nothing.
                stage: Vec::new(),
                cols: vec![Vec::new(); feat_names.len()],
                col_rows: 0,
                block_start: 0,
            }))
        } else {
            // Streamed through a BufWriter. It was previously accumulated in ONE
            // un-reserved String: at ~1M rows x 387 features that is a >5 GB allocation
            // (plus realloc churn) held entirely in RAM before the first byte reaches disk.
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
            is_decoy,
            pform,
            protein,
            mz,
        })
    }

    /// Shrink the parquet batch so a test can exercise several blocks. Production always
    /// uses `HANDOFF_BATCH_ROWS`.
    ///
    /// Call it before the first row: the staging buffers are reserved at the block size in
    /// force when the first block is staged, so a writer at N allocates what a build with
    /// `HANDOFF_BATCH_ROWS = N` would, which is what the benchmark arms need.
    #[cfg(test)]
    fn with_block_rows(mut self, rows: usize) -> Self {
        self.block_rows = rows.max(1);
        self
    }

    /// Append flat row `i`. Callers push rows in ascending order from 0.
    ///
    /// SpecId / ScanNr key on the row index, NOT candidate_id: candidate_id is the library
    /// index and repeats across runs, so an experiment-wide table would collide.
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
                let lab = if self.is_decoy[i] { -1 } else { 1 };
                write!(
                    w,
                    "psm_{}\t{}\t{}\t{:.5}\t{:.5}\t",
                    i, lab, i, self.mz[i], self.mz[i]
                )?;
                for v in values.iter().take(nf) {
                    write!(w, "{:.6}\t", v)?;
                }
                // A tab or a line break in either (a FASTA header can carry them into the
                // protein) would shift every later column of the row.
                writeln!(
                    w,
                    "-.{}.-\t{}",
                    crate::protein_annotations::tsv_safe(self.pform.get(i)),
                    crate::protein_annotations::tsv_safe(self.protein.get(i))
                )?;
                Ok(())
            }
        }
    }

    /// Append a decoded batch of the feature stream, whose first row is the next flat row.
    ///
    /// The parquet encoding stages it column by column: each feature's values are narrowed
    /// straight out of the decoded Arrow column into that feature's block vector, in
    /// parallel over features, and the block is handed to the writer without the row-major
    /// round trip `push_row` makes (decoded columns to rows, rows back to columns on
    /// flush). Blocks still hold `block_rows` rows and are flushed at the same rows, so the
    /// writer receives the same record batches and the file is byte-identical
    /// (`the_streamed_handoff_is_byte_identical_to_the_handoff_from_the_matrix`). The PIN is
    /// written a row at a time, as before.
    fn push_batch(&mut self, b: &FeatureBatch<'_>) -> Result<()> {
        if let HandoffSink::Raw(raw) = &mut self.sink {
            let t = std::time::Instant::now();
            raw.push_batch(b)?;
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

    /// Write the staged block as one record batch: the columns staged by `push_batch` are
    /// moved in as they are, rows staged by `push_row` are transposed first.
    fn flush_block(&mut self) -> Result<()> {
        use arrow::array::{ArrayRef, Float32Array};
        use arrow::record_batch::RecordBatch;
        use std::sync::Arc;

        let nf = self.feat_names.len();
        let (is_decoy, pform, protein, mz) = (self.is_decoy, self.pform, self.protein, self.mz);
        let HandoffSink::Parquet(pq) = &mut self.sink else {
            return Ok(());
        };
        if pq.stage.is_empty() && pq.col_rows == 0 {
            return Ok(());
        }
        let t = std::time::Instant::now();
        let start = pq.block_start;
        let k = if pq.col_rows > 0 {
            pq.col_rows
        } else {
            pq.stage.len() / nf.max(1)
        };
        let end = start + k;
        let features: Vec<Vec<f32>> = if pq.col_rows > 0 {
            // Moved out, and re-reserved lazily by the next block.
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

    /// Finish the file and return the rows written.
    fn finish(self) -> Result<u64> {
        Ok(self.finish_timed()?.0)
    }

    /// [`HandoffWriter::finish`], also returning the time spent transposing and encoding
    /// the parquet blocks, footer included.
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
            HandoffSink::Raw(raw) => raw.finish(
                self.rows,
                self.feat_names,
                self.is_decoy,
                self.pform,
                self.protein,
                self.mz,
            )?,
        };
        Ok((rows, self.encode + t.elapsed()))
    }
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

    fn null_count(self) -> usize {
        match self {
            FeatureCol::F64(c) => c.null_count(),
            FeatureCol::F32(c) => c.null_count(),
            FeatureCol::Slice(_) => 0,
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
}

impl FeatureBatch<'_> {
    /// Value `k` (batch-local row) of selected column `j`, narrowed.
    #[inline]
    fn value(&self, j: usize, k: usize) -> f32 {
        self.cols[j].value(k)
    }

    /// Batch-local row `k` into `row` (one value per selected column).
    fn row_into(&self, k: usize, row: &mut [f32]) {
        for (j, slot) in row.iter_mut().enumerate() {
            *slot = self.value(j, k);
        }
    }

    /// Batch-local rows `lo..lo + dst.len() / nf` into `dst`, row-major, in parallel over
    /// row chunks. The values are the ones `row_into` produces; only the order in which
    /// they are written differs, and each lands in its own slot.
    fn rows_into(&self, lo: usize, dst: &mut [f32]) {
        let nf = self.cols.len();
        if nf == 0 {
            return;
        }
        const CHUNK_ROWS: usize = 1024;
        dst.par_chunks_mut(CHUNK_ROWS * nf)
            .enumerate()
            .for_each(|(c, chunk)| {
                let r0 = lo + c * CHUNK_ROWS;
                for (r, row) in chunk.chunks_exact_mut(nf).enumerate() {
                    self.row_into(r0 + r, row);
                }
            });
    }

    /// Batch-local rows `lo..hi` of column `j`, narrowed, appended to `out`.
    fn extend_column(&self, j: usize, lo: usize, hi: usize, out: &mut Vec<f32>) {
        let c = self.cols[j];
        if c.null_count() > 0 {
            out.extend((lo..hi).map(|k| c.value(k)));
            return;
        }
        match c {
            FeatureCol::F64(a) => out.extend(a.values()[lo..hi].iter().map(|&v| v as f32)),
            FeatureCol::F32(a) => out.extend_from_slice(&a.values()[lo..hi]),
            FeatureCol::Slice(s) => out.extend_from_slice(&s[lo..hi]),
        }
    }

    /// `(flat row, column, value)` of the first non-finite narrowed value in row-major order:
    /// the lowest row, and in it the lowest column, which is what the row-at-a-time scan
    /// found with `values.iter().position(..)` on the first offending row. Columns are
    /// searched in parallel; the minimum over `(row, column)` does not depend on which
    /// worker finds what.
    fn first_non_finite(&self) -> Option<(usize, usize, f32)> {
        (0..self.cols.len())
            .into_par_iter()
            .filter_map(|j| {
                (0..self.rows)
                    .find(|&k| !self.value(j, k).is_finite())
                    .map(|k| (k, j))
            })
            .min()
            .map(|(k, j)| (self.first_row + k, j, self.value(j, k)))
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
    for_each_feature_batch_with_extra(competed, feat_names, keep, None, f)
}

fn for_each_feature_batch_with_extra(
    competed: &[String],
    feat_names: &[String],
    keep: Option<&[bool]>,
    extra_cols: Option<&[&[f32]]>,
    f: impl FnMut(&FeatureBatch<'_>) -> Result<()>,
) -> Result<()> {
    for_each_feature_batch_with_impl(
        competed,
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
    for_each_feature_batch_with_impl(competed, feat_names, scan, batch_rows, keep, None, f)
}

fn for_each_feature_batch_with_impl(
    competed: &[String],
    feat_names: &[String],
    scan: &mumdia_io::table::ScanOptions,
    batch_rows: impl Fn(&TableFile) -> usize,
    keep: Option<&[bool]>,
    extra_cols: Option<&[&[f32]]>,
    mut f: impl FnMut(&FeatureBatch<'_>) -> Result<()>,
) -> Result<()> {
    let names: Vec<&str> = feat_names.iter().map(String::as_str).collect();
    // `flat` numbers the rows handed out (the kept ones under a `keep` mask, every one
    // without); `read` numbers the rows read, which the mask is indexed by.
    let mut flat = 0usize;
    let mut read = 0usize;
    for path in competed {
        let t = TableFile::open(path)?;
        let reader = t.scan(Some(&names), batch_rows(&t), scan)?;
        let sch = reader.schema();
        let order: Vec<usize> = feat_names
            .iter()
            .map(|n| {
                sch.index_of(n)
                    .map_err(|_| anyhow!("competed table {path} has no feature column '{n}'"))
            })
            .collect::<Result<_>>()?;
        for b in reader {
            let b = b?;
            let n_read = b.num_rows();
            let b = match keep {
                Some(mask) => {
                    let m = mask.get(read..read + n_read).ok_or_else(|| {
                        anyhow!("rescore: the prefilter mask is shorter than the competed rows")
                    })?;
                    read += n_read;
                    if m.iter().all(|&k| k) {
                        b
                    } else {
                        arrow::compute::filter_record_batch(
                            &b,
                            &arrow::array::BooleanArray::from(m.to_vec()),
                        )?
                    }
                }
                None => b,
            };
            let n_out = b.num_rows();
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
                    let slice = ec.get(flat..flat + n_out).ok_or_else(|| {
                        anyhow!(
                            "rescore: contextual feature column shorter than batch ({} < {})",
                            ec.len(),
                            flat + n_out
                        )
                    })?;
                    cols.push(FeatureCol::Slice(slice));
                }
            }
            let batch = FeatureBatch {
                first_row: flat,
                rows: n_out,
                cols,
            };
            f(&batch)?;
            flat += batch.rows;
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

/// The rows `rescore.prefilter_keep_decoys` keeps, or `None` when the prefilter cannot run (no
/// prefilter column in the table, a non-finite value, which the full validation reports, or
/// too few confident targets to fit on); the rescore then keeps every PSM and says why.
fn prefilter_mask(
    p: &RescoreParams,
    available: &[String],
    is_decoy: &[bool],
    base: &[u32],
    prelim: &[f64],
    total_rows: usize,
    ctx_feats: Option<&context_features::ContextFeatures>,
) -> Result<Option<Vec<bool>>> {
    // A speed and memory lever for large pools: on a small one it saves seconds and can cost
    // identifications (the 27,376-PSM AIF entrapment run lost 1.3% of its real precursors for 2 s
    // of a 10 s rescore), so a pool below `rescore.prefilter_min_psms` goes through whole.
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
    // A cut by decoy share on a pool with few decoys removes targets the q values need: one
    // decoy in 316 PSMs put the cut at that decoy, kept 96 targets and raised the q floor
    // 1/T above 1%, so nothing passed. The classifier's own minimum applies to the decoys
    // the cut keeps, and 100 at least: fewer would rank the pool by prelim_score.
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
    let pf_extra: Vec<&[f32]> = ctx_feats
        .map(|cf| cf.prefilter_slices())
        .unwrap_or_default();
    let pf_extra_opt = (!pf_extra.is_empty()).then_some(pf_extra.as_slice());
    let m = load_feature_matrix_with_extra(p.competed, &cols, total_rows, None, pf_extra_opt)?;
    // The model indexes the labels, the fold keys and the scores by the matrix's rows.
    refuse_row_disagreement("the prefilter matrix", m.rows(), is_decoy.len())?;
    if m.find_non_finite().is_some() {
        return skip("a non-finite value in its feature columns");
    }
    // The second start of a fold whose stride sample cannot be fitted: on a single-cell plate
    // the seed score is the one column with confident targets (234 at q 0.01 on eight cells,
    // where `prelim_score` and every prefilter column had none). Read whether used or not.
    let seed_col = [PREFILTER_SEED_COLUMN.to_string()];
    let seed: Option<Vec<f64>> = if available.contains(&seed_col[0]) {
        let s = load_feature_matrix(p.competed, &seed_col, total_rows, None)?;
        (s.rows() == m.rows() && s.find_non_finite().is_none())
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
    // One finite score per PSM, or no cut: a score that is not a number has no place in
    // the ranking the cut is made on.
    if scores.len() != is_decoy.len() || scores.iter().any(|s| !s.is_finite()) {
        return skip("the prefilter model gave a score that is not a finite number");
    }
    let mask = prefilter_decoy_cut_mask(&scores, is_decoy, p.cfg.prefilter_keep_decoys);
    info!(
        features = cols.len(),
        elapsed_ms = t.elapsed().as_millis() as u64,
        "rescore: prefilter model fitted out of fold"
    );
    Ok(Some(mask))
}

/// The engine's own copy of the feature values: one contiguous f32 buffer.
fn load_feature_matrix(
    competed: &[String],
    feat_names: &[String],
    total_rows: usize,
    keep: Option<&[bool]>,
) -> Result<FeatureMatrix> {
    load_feature_matrix_with_extra(competed, feat_names, total_rows, keep, None)
}

fn load_feature_matrix_with_extra(
    competed: &[String],
    feat_names: &[String],
    total_rows: usize,
    keep: Option<&[bool]>,
    extra_cols: Option<&[&[f32]]>,
) -> Result<FeatureMatrix> {
    let nf = feat_names.len() + extra_cols.map_or(0, |e| e.len());
    let mut m = FeatureMatrix::with_capacity(total_rows, nf);
    // One row-major block per batch, filled in parallel and appended. The block is reused,
    // so after the first batch it costs no allocation; the values are the ones
    // `for_each_feature_row` hands out, in the same rows.
    let mut block: Vec<f32> = Vec::new();
    for_each_feature_batch_with_extra(competed, feat_names, keep, extra_cols, |b| {
        block.clear();
        block.resize(b.rows * nf, 0.0);
        b.rows_into(0, &mut block);
        m.push_row(&block);
        Ok(())
    })?;
    m.finish()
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
    // SpecId, Label, ScanNr, ExpMass, CalcMass, Peptide, Proteins; then keys and output.
    let per_row = rows.saturating_mul(48 + 4 + 20);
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
    let kind = match (p.cfg.handoff, nn) {
        (Handoff::Parquet, true) => HandoffKind::Parquet,
        (Handoff::Raw, true) => HandoffKind::Raw,
        (Handoff::Tsv, _) => HandoffKind::Pin,
        (other, false) => {
            tracing::warn!(
                script = script_name,
                handoff = ?other,
                "rescore.handoff={} is supported only by the nn_torch sidecar (mokapot reads \
                 a PIN through mokapot.read_pin); writing the tab-separated PIN instead",
                if other == Handoff::Raw { "raw" } else { "parquet" }
            );
            HandoffKind::Pin
        }
    };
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
/// the matrix, and released afterwards if strict allows it.
#[allow(clippy::too_many_arguments)]
fn run_pin_sidecar(
    p: &RescoreParams,
    script_name: &str,
    feat_names: &[String],
    cid: &[u32],
    is_decoy: &[bool],
    pform: &FlatStr,
    protein: &FlatStr,
    mz: &[f64],
    feats: &mut Option<FeatureMatrix>,
    base: &[u32],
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
            check_sidecar_space(
                &paths.dir(),
                cid.len(),
                feat_names.len(),
                paths.format(),
                script_name.contains("nn_rescore"),
            )?;
            let matrix = feats.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "rescore: the feature matrix was released before the {script_name} handoff"
                )
            })?;
            // Key the handoff on the unique row index i (SpecId=psm_i, ScanNr=i), NOT
            // candidate_id: candidate_id is the library index and repeats across runs, so
            // an experiment-wide (multi-file) PIN would collide on ScanNr and mokapot's
            // per-spectrum competition would collapse the runs. The row index is unique
            // across the whole concatenation. Single-run behaviour is unchanged (the
            // mapping is bijective and mokapot does not use SpecId/ScanNr as features).
            let written = (|| {
                let mut w = HandoffWriter::new(&paths, feat_names, is_decoy, pform, protein, mz)?;
                for i in 0..cid.len() {
                    w.push_row(i, matrix.row(i))?;
                }
                w.finish()
            })();
            // As on the streamed path: a failed write leaves no truncated file behind.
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
                features = feat_names.len(),
                handoff = ?paths.kind,
                "rescore: wrote the sidecar feature table"
            );
            paths
        }
    };
    let (pin, outp) = (&paths.handoff, &paths.out);
    let mut unread = HandoffGuard::new(&paths);

    // Cross-validation fold keys, row-aligned to the PIN.
    //
    // The NN worker derived its fold from `md5(strip_pep(Peptide))`, and `strip_pep`
    // removes bracketed mods and flanking residues but not the `DECOY_` marker, so a
    // target and its paired decoy landed in DIFFERENT folds -- while `percolator_lite`
    // keys on `base_peptide_id` and pairs them, and docs/11 claimed the two used "the
    // same CV-fold scheme". Stripping the prefix would only fix the shift-decoy library:
    // a reverse decoy's peptidoform is the reversed sequence, so no string derived from
    // it can reach its target. `base_peptide_id` is the pairing both builders preserve
    // (`dprec = tprec.copy()`), so pass it explicitly.
    //
    // By environment variable rather than argv: the sidecar contract is positional and
    // shared with `mokapot_worker.py`, and the NN hyperparameters already travel this way.
    // A worker that does not read it simply keeps its previous behaviour.
    let foldkeys = &paths.foldkeys;
    if let Err(e) = write_table(foldkeys, vec![Col::U32("fold_key".into(), base.to_vec())]) {
        // The handoff is complete, but no worker is started without its fold keys, so it
        // would only hold the space that the failed write most likely ran out of.
        paths.discard();
        return Err(e);
    }
    let handoff_ms = t_handoff.elapsed().as_millis();

    // Everything the worker reads is on disk now. Under `strict` a sidecar failure is an
    // error rather than a fall back to native_tda, so nothing downstream reads the engine's
    // copy of the matrix again: release it before the child starts instead of holding it
    // idle beside the worker's own for the whole training run. Measured on the six-run
    // Astral pool (3.13M x 387): the engine sat at 5.3 GB of a 17.9 GB process-tree peak.
    // Under strict the matrix is usually never built at all (the handoff was streamed),
    // and then there is nothing to release.
    if p.cfg.strict {
        if let Some(bytes) = feats.as_ref().map(|m| m.bytes()) {
            *feats = None;
            tracing::info!(
                released = %human_bytes(bytes as f64),
                "rescore: released the engine's feature matrix for the sidecar run"
            );
        }
    }

    let script = crate::sidecar::resolve_script(p.script_dir, script_name);
    // A killed `mumdia` runs no destructor, so nothing here can stop this worker: Ctrl-C
    // reaches it through the terminal's process group, and the desktop stops a run's whole
    // process tree. An orphan cannot break a later rescore, whose files are named apart
    // (`sidecar_paths`).
    let mut child = std::process::Command::new(python)
        .arg(&script)
        .arg(pin)
        .arg(outp)
        .env("PYTHONUTF8", "1")
        // Pass the configured NN hyperparameters so the worker uses them instead
        // of its own defaults, and so the folds/num_iter/train_fdr recorded in the
        // report reflect the values actually used
        // (docs/18_findings_and_decisions.md). mokapot_worker.py, which shares this PIN
        // contract, reads the folds and the training FDR; its iterations are
        // MUMDIA_BREW_ITERS (`mokapot_brew_iters`). `NN_ENV_SET_BY_ENGINE` lists these names.
        .env("MUMDIA_NN_FOLDS", p.cfg.folds.to_string())
        .env("MUMDIA_NN_ITERS", p.cfg.num_iter.to_string())
        .env("MUMDIA_NN_TRAIN_FDR", p.cfg.train_fdr.to_string())
        // Training-set reduction. Passed unconditionally so the report and the worker
        // agree on what ran; the defaults (0 / random) are the worker's own, so an
        // unconfigured run behaves exactly as before.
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
        .env("MUMDIA_NN_FOLD_KEYS", foldkeys)
        .spawn()
        .map_err(|e| {
            // A bare `.spawn()?` reported only "No such file or directory (os error 2)" with
            // no indication of WHICH path was missing - the usual failure when a config moves
            // between machines.
            anyhow::anyhow!("spawning sidecar failed: {python} {script}: {e}")
        })?;
    let t_worker = Instant::now();
    let status = child.wait()?;
    // The worker has run and exited: from here its result decides what happens to the files.
    unread.keep();
    let remove_files = || {
        let files = paths.files();
        remove_sidecar_files(
            &files.iter().map(String::as_str).collect::<Vec<_>>(),
            keep_handoff(),
        )
    };
    if script_name.contains("nn_rescore") && status.code() == Some(NO_TRAINING_SIGNAL_EXIT) {
        // The stage succeeds on prelim_score, so nothing reads these files again.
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

    // The worker echoes the PIN's SpecId tail as `candidate_id`, which here is the
    // flat row index. Exact, unique, finite coverage is part of the classifier
    // contract: silently assigning a worst score to missing rows changes the
    // trained population and can invalidate sensitivity/FDR comparisons.
    let t = TableFile::open(outp)?;
    let orow = t.u32("candidate_id")?;
    let osc = t.f64("score")?;
    let aligned = align_sidecar_scores(&orow, &osc, cid.len(), script_name)?;
    drop(t);
    info!(
        script = script_name,
        handoff_and_fold_keys_ms = handoff_ms as u64,
        worker_ms = worker_ms as u64,
        read_scores_ms = t_read.elapsed().as_millis() as u64,
        "rescore: sidecar timings"
    );
    // The scores are in memory and validated; the files are not read again.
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
