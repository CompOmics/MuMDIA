//! Candidate audit `mumdia audit` (sensitivity program,
//! docs/20_sensitivity_and_quantification_playbook.md, backlog P0.3 / P0.4).
//!
//! Non-destructive, post-hoc observability: reconstruct, for every candidate in
//! the search space (the library precursors), the pipeline stage flags and the
//! EARLIEST rejection reason, by tracking which `candidate_id`s survive across the
//! artifact chain library -> psms(extract) -> competed(compete) -> scored(rescore).
//! Writes `candidate_audit.parquet` and prints the identification-loss waterfall.
//!
//! This stage never re-runs compute and never changes any pipeline output, so it
//! is safe to run after any search. It answers "where was each candidate first
//! lost?" at the resolution the artifacts allow. Extract writes no per-candidate
//! table, so "no fragment traces", "traces but no accepted peak" and every gate
//! rejection are one observable event (a candidate is in `psms` or it is not),
//! labelled `DID_NOT_SURVIVE_EXTRACTION`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use arrow::array::{
    Array, ArrayRef, BooleanArray, BooleanBuilder, Float64Array, Int32Array, Int32Builder,
    StringArray, StringBuilder, UInt32Array, UInt32Builder,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use mumdia_core::rejection::RejectionReason;
use mumdia_io::table::{
    require_no_nulls, BatchWriter, StrBatch, TableFile, WRITE_TABLE_CHUNK_ROWS,
};
use serde_json::json;
use tracing::info;

const BIT_EXTRACTED: u8 = 0x1;
const BIT_COMPETED: u8 = 0x2;
const SCORED_MASK: u8 = 0xC;
const SCORED_FAILED_PREC: u8 = 0x4;
const SCORED_FAILED_PEP: u8 = 0x8;
const SCORED_PASSED_ALL: u8 = 0xC;

const DENSE_FLAG_MIN_RANGE: u64 = 65_536;
const PENDING_TARGET_CAP: usize = 1_000_000;
const BASE_SET_PROMOTE_LEN: usize = 1_000_000;
const BASE_SET_MAX_DENSE_ID: u64 = 400_000_000;

const WATERFALL_REASONS: [RejectionReason; 8] = [
    RejectionReason::DidNotSurviveExtraction,
    RejectionReason::OutcompetedByDecoy,
    RejectionReason::OutcompetedByTarget,
    RejectionReason::PrefilteredBeforeRescore,
    RejectionReason::FailedPrecursorFdr,
    RejectionReason::FailedPeptideFdr,
    RejectionReason::RemovedDuringReporting,
    RejectionReason::Reported,
];
const REPORTED_IDX: usize = 7;

#[inline]
fn waterfall_index(reason: RejectionReason) -> usize {
    match reason {
        RejectionReason::DidNotSurviveExtraction => 0,
        RejectionReason::OutcompetedByDecoy => 1,
        RejectionReason::OutcompetedByTarget => 2,
        RejectionReason::PrefilteredBeforeRescore => 3,
        RejectionReason::FailedPrecursorFdr => 4,
        RejectionReason::FailedPeptideFdr => 5,
        RejectionReason::RemovedDuringReporting => 6,
        RejectionReason::Reported => REPORTED_IDX,
        _ => unreachable!("audit emits only the eight waterfall rejection reasons"),
    }
}

/// Compact 4-bit-per-candidate downstream status flags (2 candidates per byte).
///
/// `passed_pep` is never observed when `!passed_prec`, so the five downstream
/// booleans collapse losslessly into `BIT_EXTRACTED`, `BIT_COMPETED`, and a
/// 2-bit scored state (`0x0`, `SCORED_FAILED_PREC`, `SCORED_FAILED_PEP`,
/// `SCORED_PASSED_ALL`).
enum CandidateFlags {
    /// 4 bits/candidate covering `0..dense_len` (`dense_len == max_lib_cid + 1`),
    /// stored in `packed` of length `dense_len.div_ceil(2)`.
    /// Always bounds-check `cid as usize < dense_len` (not `packed.len() * 2`) so an odd
    /// `dense_len` never aliases the unused high nibble of the final byte.
    Dense { packed: Vec<u8>, dense_len: usize },
    /// Sparse fallback when library IDs are non-dense (`max_lib_cid > max(2 * n_lib, 65_536)`
    /// or `max_lib_cid == u32::MAX`).
    Sparse(HashMap<u32, u8>),
}

impl CandidateFlags {
    fn new_dense(dense_len: usize) -> Self {
        CandidateFlags::Dense {
            packed: vec![0u8; dense_len.div_ceil(2)],
            dense_len,
        }
    }

    fn new_for_library(lib: &TableFile) -> Result<Self> {
        if lib.nrows == 0 {
            return Ok(Self::new_dense(0));
        }
        let Some(max_cid) = max_u32_column(lib, "candidate_id")? else {
            return Ok(Self::new_dense(0));
        };
        let dense_limit = (lib.nrows as u64)
            .saturating_mul(2)
            .max(DENSE_FLAG_MIN_RANGE);
        if max_cid <= dense_limit && max_cid < u64::from(u32::MAX) {
            if let Ok(dense_len) = usize::try_from(max_cid + 1) {
                return Ok(Self::new_dense(dense_len));
            }
        }
        Ok(CandidateFlags::Sparse(HashMap::new()))
    }

    #[inline]
    fn tracks(&self, cid: u32) -> bool {
        match self {
            CandidateFlags::Dense { dense_len, .. } => (cid as usize) < *dense_len,
            CandidateFlags::Sparse(_) => true,
        }
    }

    #[inline]
    fn mark_flag(&mut self, cid: u32, bit: u8) -> bool {
        match self {
            CandidateFlags::Dense { packed, dense_len } => {
                let idx = cid as usize;
                if idx >= *dense_len {
                    return false;
                }
                let mask = bit << ((idx & 1) << 2);
                let slot = &mut packed[idx >> 1];
                let was_set = (*slot & mask) != 0;
                *slot |= mask;
                !was_set
            }
            CandidateFlags::Sparse(map) => {
                let slot = map.entry(cid).or_insert(0);
                let was_set = (*slot & bit) != 0;
                *slot |= bit;
                !was_set
            }
        }
    }

    #[inline]
    fn update_scored(&mut self, cid: u32, state: u8) {
        match self {
            CandidateFlags::Dense { packed, dense_len } => {
                let idx = cid as usize;
                if idx >= *dense_len {
                    return;
                }
                let shift = (idx & 1) << 2;
                let slot = &mut packed[idx >> 1];
                *slot = (*slot & !(SCORED_MASK << shift)) | (state << shift);
            }
            CandidateFlags::Sparse(map) => {
                let slot = map.entry(cid).or_insert(0);
                *slot = (*slot & !SCORED_MASK) | state;
            }
        }
    }

    #[inline]
    fn set_passed_pep(&mut self, cid: u32) {
        match self {
            CandidateFlags::Dense { packed, dense_len } => {
                let idx = cid as usize;
                if idx >= *dense_len {
                    return;
                }
                let shift = (idx & 1) << 2;
                let slot = &mut packed[idx >> 1];
                if ((*slot >> shift) & SCORED_MASK) == SCORED_FAILED_PEP {
                    *slot = (*slot & !(SCORED_MASK << shift)) | (SCORED_PASSED_ALL << shift);
                }
            }
            CandidateFlags::Sparse(map) => {
                if let Some(slot) = map.get_mut(&cid) {
                    if (*slot & SCORED_MASK) == SCORED_FAILED_PEP {
                        *slot = (*slot & !SCORED_MASK) | SCORED_PASSED_ALL;
                    }
                }
            }
        }
    }

    #[inline]
    fn get(&self, cid: u32) -> u8 {
        match self {
            CandidateFlags::Dense { packed, dense_len } => {
                let idx = cid as usize;
                if idx >= *dense_len {
                    return 0;
                }
                (packed[idx >> 1] >> ((idx & 1) << 2)) & 0xF
            }
            CandidateFlags::Sparse(map) => map.get(&cid).copied().unwrap_or(0),
        }
    }
}

#[inline]
fn scored_state(passed_prec: bool, passed_pep_if_prec: bool) -> u8 {
    if !passed_prec {
        SCORED_FAILED_PREC
    } else if passed_pep_if_prec {
        SCORED_PASSED_ALL
    } else {
        SCORED_FAILED_PEP
    }
}

enum BaseIdSet {
    Sparse(HashSet<u32>),
    Dense {
        bits: Vec<u64>,
        overflow: HashSet<u32>,
    },
}

impl BaseIdSet {
    fn new() -> Self {
        BaseIdSet::Sparse(HashSet::new())
    }

    #[inline]
    fn contains(&self, id: u32) -> bool {
        match self {
            BaseIdSet::Sparse(set) => set.contains(&id),
            BaseIdSet::Dense { bits, overflow } => {
                let idx = id as usize;
                let word = idx >> 6;
                if word < bits.len() {
                    (bits[word] & (1u64 << (idx & 63))) != 0
                } else {
                    overflow.contains(&id)
                }
            }
        }
    }

    #[inline]
    fn insert(
        &mut self,
        id: u32,
        dense_cap: &mut Option<Option<u64>>,
        load_max: impl FnOnce() -> Option<u64>,
    ) {
        match self {
            BaseIdSet::Sparse(set) => {
                set.insert(id);
                if set.len() >= BASE_SET_PROMOTE_LEN {
                    let max_id = *dense_cap
                        .get_or_insert_with(|| load_max().filter(|&m| m <= BASE_SET_MAX_DENSE_ID));
                    if let Some(m) = max_id {
                        self.promote_to_dense(m);
                    }
                }
            }
            BaseIdSet::Dense { bits, overflow } => {
                let idx = id as usize;
                let word = idx >> 6;
                if word < bits.len() {
                    bits[word] |= 1u64 << (idx & 63);
                } else {
                    overflow.insert(id);
                }
            }
        }
    }

    fn promote_to_dense(&mut self, max_base_id: u64) -> bool {
        if max_base_id > BASE_SET_MAX_DENSE_ID {
            return false;
        }
        let len = (max_base_id as usize).saturating_add(1);
        let n_words = len.div_ceil(64);
        let mut bits = vec![0u64; n_words];
        let mut overflow = HashSet::new();
        if let BaseIdSet::Sparse(set) = self {
            for id in set.drain() {
                let idx = id as usize;
                let word = idx >> 6;
                if word < bits.len() {
                    bits[word] |= 1u64 << (idx & 63);
                } else {
                    overflow.insert(id);
                }
            }
            *self = BaseIdSet::Dense { bits, overflow };
            true
        } else {
            false
        }
    }
}

pub struct AuditParams<'a> {
    /// Library precursors parquet: the full candidate search space.
    pub library_precursors: &'a str,
    /// psms parquet written by `extract` (candidates that produced an accepted peak).
    pub psms: &'a str,
    /// competed parquet written by `compete` (survivors of within-group competition).
    pub competed: &'a str,
    /// scored parquet written by `rescore` (candidate_id + q_value).
    pub scored: &'a str,
    /// Output `candidate_audit.parquet`.
    pub out: &'a str,
    /// Precursor q-value threshold for `passed_precursor_fdr` / `reported`, applied to
    /// the scored table's `precursor_q` (the PSM `q_value` only on an older table
    /// without that column; `<out>.metrics.json` records which, as `q_unit`).
    pub q_threshold: f64,
    /// Run identifier stamped on every row.
    pub run_id: &'a str,
    /// Optional protein-substring marking entrapment candidates (e.g. `_HUMAN` for
    /// an E. coli sample vs an HYE library). Empty = no entrapment labelling.
    pub entrapment_substr: &'a str,
}

pub struct AuditMultiParams<'a> {
    /// Library precursors parquet: the full candidate search space.
    pub library_precursors: &'a str,
    /// Per-band or pooled extracted PSM tables (candidates that produced an accepted peak).
    pub psms: &'a [&'a str],
    /// Per-band or pooled competed tables (survivors of within-group competition).
    pub competed: &'a [&'a str],
    /// Scored parquet written by `rescore` (candidate_id + q_value).
    pub scored: &'a str,
    /// Output `candidate_audit.parquet`.
    pub out: &'a str,
    /// Precursor q-value threshold for `passed_precursor_fdr` / `reported`.
    pub q_threshold: f64,
    /// Run identifier stamped on every row.
    pub run_id: &'a str,
    /// Optional protein-substring marking entrapment candidates.
    pub entrapment_substr: &'a str,
}

fn reject_null_row(name: &str, path: &str, row: usize) -> anyhow::Error {
    anyhow!(
        "column '{name}' has a NULL at row {row}, but it is a required column. Nullable \
         columns are written through the Opt* variants and read through the opt_* \
         accessors; a NULL here would otherwise be substituted with 0 or an empty string. \
         Fix or drop the row"
    )
    .context(format!("in {path}"))
}

fn require_col_type(table: &TableFile, name: &str, expected: DataType, what: &str) -> Result<()> {
    let idx = table.schema.index_of(name).map_err(|_| {
        let have: Vec<String> = table
            .schema
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        let shown = if have.len() > 24 {
            format!("{:?} ... and {} more", &have[..24], have.len() - 24)
        } else {
            format!("{have:?}")
        };
        anyhow!(
            "column '{name}' not found in {} ({} columns: {shown})",
            table.path(),
            have.len()
        )
    })?;
    let dt = table.schema.field(idx).data_type();
    if dt != &expected {
        anyhow::bail!("column '{name}' is not {what}");
    }
    Ok(())
}

fn downcast_u32<'a>(arr: &'a dyn Array, name: &str, path: &str) -> Result<&'a UInt32Array> {
    arr.as_any()
        .downcast_ref::<UInt32Array>()
        .ok_or_else(|| anyhow!("column '{name}' is not u32 in {path}"))
}

fn downcast_i32<'a>(arr: &'a dyn Array, name: &str, path: &str) -> Result<&'a Int32Array> {
    arr.as_any()
        .downcast_ref::<Int32Array>()
        .ok_or_else(|| anyhow!("column '{name}' is not i32 in {path}"))
}

fn downcast_f64<'a>(arr: &'a dyn Array, name: &str, path: &str) -> Result<&'a Float64Array> {
    arr.as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| anyhow!("column '{name}' is not f64 in {path}"))
}

fn downcast_utf8<'a>(arr: &'a dyn Array, name: &str, path: &str) -> Result<&'a StringArray> {
    arr.as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| anyhow!("column '{name}' is not utf8 in {path}"))
}

fn footer_max_u32(table: &TableFile, col: &str) -> Option<u64> {
    let stats = table.row_group_stats(col).ok()?;
    let mut max_val: Option<u64> = None;
    for s in stats {
        if s.rows == 0 {
            continue;
        }
        match s.max {
            Some(m) if m.is_finite() && m >= 0.0 && m <= f64::from(u32::MAX) => {
                let v = m as u64;
                max_val = Some(max_val.map_or(v, |cur| cur.max(v)));
            }
            _ => return None,
        }
    }
    max_val
}

fn max_u32_column(table: &TableFile, col: &str) -> Result<Option<u64>> {
    if table.nrows == 0 {
        return Ok(None);
    }
    if let Some(max_val) = footer_max_u32(table, col) {
        return Ok(Some(max_val));
    }
    let reader = table.batches(Some(&[col]), WRITE_TABLE_CHUNK_ROWS)?;
    let col_idx = reader.schema().index_of(col)?;
    let mut max_val: Option<u64> = None;
    let mut row_offset = 0usize;
    for batch in reader {
        let batch = batch?;
        let arr = batch.column(col_idx);
        require_no_nulls(arr.as_ref(), col, table.path(), row_offset)?;
        let vals = downcast_u32(arr.as_ref(), col, table.path())?;
        for &v in vals.values() {
            let v64 = u64::from(v);
            max_val = Some(max_val.map_or(v64, |cur| cur.max(v64)));
        }
        row_offset += batch.num_rows();
    }
    Ok(max_val)
}

fn validate_lib_schema(lib: &TableFile, need_protein: bool) -> Result<()> {
    require_col_type(lib, "candidate_id", DataType::UInt32, "u32")?;
    require_col_type(lib, "peptidoform", DataType::Utf8, "utf8")?;
    require_col_type(lib, "charge", DataType::Int32, "i32")?;
    require_col_type(lib, "label", DataType::Utf8, "utf8")?;
    if need_protein {
        require_col_type(lib, "protein", DataType::Utf8, "utf8")?;
    }
    Ok(())
}

fn validate_cid_schema(table: &TableFile) -> Result<()> {
    require_col_type(table, "candidate_id", DataType::UInt32, "u32")
}

struct ScoredPlan {
    q_col: &'static str,
    has_pep_q: bool,
}

fn validate_scored_schema(scored_t: &TableFile, path: &str) -> Result<ScoredPlan> {
    // One run only. Every survivor set and q lookup here is keyed by candidate_id, so a
    // pooled table (several `source` values) would overwrite one run's q with another's
    // and attribute the last run's fate to every run (docs/29 #16). The split tables of
    // `run-experiment` are no way round it: they keep the experiment-wide grouped q, which
    // sits on one winning row across all runs, so a precursor accepted in every run would
    // fail the gates in every run but its winner's.
    if let Some(n_sources) = crate::stages::quant::pooled_source_count(scored_t, path)? {
        if n_sources > 1 {
            anyhow::bail!(
                "audit: {path} is a pooled scored table with {n_sources} sources; the audit is \
                 per run and keys on candidate_id, so it needs the scored table of a \
                 single-file `mumdia run`. A run-experiment split table \
                 (<experiment>/<run>/scored.parquet) is no substitute: its precursor and \
                 peptide q are experiment-wide, on one winning row across all runs (the \
                 per-run unit there is run_psm_q)"
            );
        }
    }
    require_col_type(scored_t, "candidate_id", DataType::UInt32, "u32")?;
    // The gate is named `passed_precursor_fdr`, so it reads the precursor q. It read
    // the PSM `q_value` (docs/29 #16), a different unit: a PSM can pass at 1% while
    // its precursor group does not, and the other way round. Older scored tables have
    // no `precursor_q`; there the PSM q is used and the metrics say so.
    let q_col = if scored_t.has_column("precursor_q") {
        // Present means present: a column of the wrong type is an error, not a reason to
        // read another unit in its place (docs/30 R7, the absent-versus-malformed rule
        // quant applies to `source`).
        require_col_type(scored_t, "precursor_q", DataType::Float64, "f64")
            .with_context(|| format!("audit: reading precursor_q from {path}"))?;
        "precursor_q"
    } else {
        tracing::warn!(
            scored = path,
            "audit: no `precursor_q` column; the precursor gate falls back to the PSM \
             q_value, which is not the same unit"
        );
        require_col_type(scored_t, "q_value", DataType::Float64, "f64")?;
        "q_value"
    };
    // The peptide gate, when the table has a peptide q (present means present, as for
    // `precursor_q`). Validate `peptide_q_value` before `label`/`base_peptide_id` so a
    // malformed peptide q column reports itself even if sibling columns are absent.
    let has_pep_q = scored_t.has_column("peptide_q_value");
    if has_pep_q {
        require_col_type(scored_t, "peptide_q_value", DataType::Float64, "f64")
            .with_context(|| format!("audit: reading peptide_q_value from {path}"))?;
        require_col_type(scored_t, "label", DataType::Utf8, "utf8")?;
        require_col_type(scored_t, "base_peptide_id", DataType::UInt32, "u32")?;
    }
    Ok(ScoredPlan { q_col, has_pep_q })
}

fn fill_str_eq_memo(col: &StrBatch<'_>, target_val: &str, memo: &mut Vec<u8>) {
    if let StrBatch::Dict { values, .. } = col {
        memo.clear();
        memo.reserve(values.len());
        for i in 0..values.len() {
            let state = if values.is_null(i) {
                0
            } else if values.value(i) == target_val {
                2
            } else {
                1
            };
            memo.push(state);
        }
    }
}

#[inline]
fn scored_label_is_target(
    col: &StrBatch<'_>,
    k: usize,
    memo: &[u8],
    path: &str,
    row_offset: usize,
) -> Result<bool> {
    match col {
        StrBatch::Plain(a) => {
            if a.is_null(k) {
                return Err(reject_null_row("label", path, row_offset + k));
            }
            Ok(a.value(k) == "target")
        }
        StrBatch::Dict {
            keys, key_nulls, ..
        } => {
            if key_nulls.is_some_and(|n| n.is_null(k)) {
                return Err(reject_null_row("label", path, row_offset + k));
            }
            let state = usize::try_from(keys[k])
                .ok()
                .and_then(|idx| memo.get(idx).copied())
                .unwrap_or(0);
            if state == 0 {
                return Err(reject_null_row("label", path, row_offset + k));
            }
            Ok(state == 2)
        }
    }
}

#[inline]
fn lib_label_row<'a>(
    col: &StrBatch<'a>,
    k: usize,
    memo: &[u8],
    path: &str,
    row_offset: usize,
) -> Result<(&'a str, bool)> {
    match col {
        StrBatch::Plain(a) => {
            if a.is_null(k) {
                return Err(reject_null_row("label", path, row_offset + k));
            }
            let s = a.value(k);
            Ok((s, s == "decoy"))
        }
        StrBatch::Dict {
            keys,
            key_nulls,
            values,
        } => {
            if key_nulls.is_some_and(|n| n.is_null(k)) {
                return Err(reject_null_row("label", path, row_offset + k));
            }
            let idx = usize::try_from(keys[k])
                .map_err(|_| reject_null_row("label", path, row_offset + k))?;
            let state = memo.get(idx).copied().unwrap_or(0);
            if state == 0 {
                return Err(reject_null_row("label", path, row_offset + k));
            }
            Ok((values.value(idx), state == 2))
        }
    }
}

fn reset_prot_memo(col: &StrBatch<'_>, memo: &mut Vec<u8>) {
    if let StrBatch::Dict { values, .. } = col {
        memo.clear();
        memo.resize(values.len(), 0);
    }
}

#[inline]
fn prot_contains_row(
    col: &StrBatch<'_>,
    k: usize,
    memo: &mut [u8],
    needle: &str,
    path: &str,
    row_offset: usize,
) -> Result<bool> {
    match col {
        StrBatch::Plain(a) => {
            if a.is_null(k) {
                return Err(reject_null_row("protein", path, row_offset + k));
            }
            Ok(a.value(k).contains(needle))
        }
        StrBatch::Dict {
            keys,
            key_nulls,
            values,
        } => {
            if key_nulls.is_some_and(|n| n.is_null(k)) {
                return Err(reject_null_row("protein", path, row_offset + k));
            }
            let idx = usize::try_from(keys[k])
                .map_err(|_| reject_null_row("protein", path, row_offset + k))?;
            let slot = memo
                .get_mut(idx)
                .ok_or_else(|| reject_null_row("protein", path, row_offset + k))?;
            if *slot == 0 {
                *slot = if values.is_null(idx) {
                    3
                } else if values.value(idx).contains(needle) {
                    2
                } else {
                    1
                };
            }
            match *slot {
                2 => Ok(true),
                1 => Ok(false),
                _ => Err(reject_null_row("protein", path, row_offset + k)),
            }
        }
    }
}

#[cfg(test)]
fn scan_cid_flag(table: &TableFile, bit: u8, flags: &mut CandidateFlags) -> Result<u64> {
    scan_cids_flag(std::slice::from_ref(table), bit, flags)
}

fn scan_cids_flag(tables: &[TableFile], bit: u8, flags: &mut CandidateFlags) -> Result<u64> {
    let mut foreign: HashSet<u32> = HashSet::new();
    let mut count = 0u64;
    for table in tables {
        let reader = table.batches(Some(&["candidate_id"]), WRITE_TABLE_CHUNK_ROWS)?;
        let cid_idx = reader.schema().index_of("candidate_id")?;
        let mut row_offset = 0usize;
        for batch in reader {
            let batch = batch?;
            let arr = batch.column(cid_idx);
            require_no_nulls(arr.as_ref(), "candidate_id", table.path(), row_offset)?;
            let cids = downcast_u32(arr.as_ref(), "candidate_id", table.path())?;
            for &c in cids.values() {
                if flags.tracks(c) {
                    if flags.mark_flag(c, bit) {
                        count += 1;
                    }
                } else if foreign.insert(c) {
                    count += 1;
                }
            }
            row_offset += batch.num_rows();
        }
    }
    Ok(count)
}

fn scan_scored_with_pending_cap(
    scored_t: &TableFile,
    q_col: &str,
    has_pep_q: bool,
    q_threshold: f64,
    flags: &mut CandidateFlags,
    pending_cap: usize,
) -> Result<()> {
    let path = scored_t.path();
    if !has_pep_q {
        let reader = scored_t.batches(Some(&["candidate_id", q_col]), WRITE_TABLE_CHUNK_ROWS)?;
        let schema = reader.schema();
        let cid_idx = schema.index_of("candidate_id")?;
        let q_idx = schema.index_of(q_col)?;
        let mut row_offset = 0usize;
        for batch in reader {
            let batch = batch?;
            let cid_arr = batch.column(cid_idx);
            require_no_nulls(cid_arr.as_ref(), "candidate_id", path, row_offset)?;
            let cids = downcast_u32(cid_arr.as_ref(), "candidate_id", path)?;
            let qs = downcast_f64(batch.column(q_idx).as_ref(), q_col, path)?;
            if qs.null_count() == 0 {
                for (&c, &q) in cids.values().iter().zip(qs.values().iter()) {
                    let passed_prec = q <= q_threshold;
                    flags.update_scored(c, scored_state(passed_prec, passed_prec));
                }
            } else {
                for k in 0..batch.num_rows() {
                    let q = if qs.is_null(k) { f64::NAN } else { qs.value(k) };
                    let passed_prec = q <= q_threshold;
                    flags.update_scored(cids.value(k), scored_state(passed_prec, passed_prec));
                }
            }
            row_offset += batch.num_rows();
        }
        return Ok(());
    }

    // `rescore` writes `peptide_q_value` to each base peptide's winning row only and 1.0
    // to its other precursors, so a target reads its base peptide's winner q, as
    // `precursors.tsv` does; a decoy keeps its own cell. Checking
    // `(1.0 <= T) || (!T.is_nan() && passing_bases.contains(base))` matches
    // `winner.get(&base).copied().unwrap_or(1.0) <= T` for every f64 `T` and `pep_q`.
    let t_ge_one = 1.0 <= q_threshold;
    let t_is_nan = q_threshold.is_nan();
    let needs_pending = !t_ge_one && !t_is_nan;
    let mut passing_bases = BaseIdSet::new();
    let mut base_max_id: Option<Option<u64>> = None;
    let mut pending_targets: Option<HashMap<u32, u32>> = if needs_pending && pending_cap > 0 {
        Some(HashMap::new())
    } else {
        None
    };
    let mut spilled = false;
    let mut label_memo: Vec<u8> = Vec::new();
    let proj = [
        "candidate_id",
        q_col,
        "peptide_q_value",
        "label",
        "base_peptide_id",
    ];

    let reader = scored_t.batches_dict(Some(&proj), WRITE_TABLE_CHUNK_ROWS, &["label"])?;
    let schema = reader.schema();
    let cid_idx = schema.index_of("candidate_id")?;
    let q_idx = schema.index_of(q_col)?;
    let pep_idx = schema.index_of("peptide_q_value")?;
    let label_idx = schema.index_of("label")?;
    let base_idx = schema.index_of("base_peptide_id")?;
    let mut row_offset = 0usize;

    for batch in reader {
        let batch = batch?;
        let cid_arr = batch.column(cid_idx);
        let base_arr = batch.column(base_idx);
        require_no_nulls(cid_arr.as_ref(), "candidate_id", path, row_offset)?;
        require_no_nulls(base_arr.as_ref(), "base_peptide_id", path, row_offset)?;
        let cids = downcast_u32(cid_arr.as_ref(), "candidate_id", path)?;
        let qs = downcast_f64(batch.column(q_idx).as_ref(), q_col, path)?;
        let pep_qs = downcast_f64(batch.column(pep_idx).as_ref(), "peptide_q_value", path)?;
        let bases = downcast_u32(base_arr.as_ref(), "base_peptide_id", path)?;
        let label_col = StrBatch::of(batch.column(label_idx))
            .ok_or_else(|| anyhow!("column 'label' is not utf8 in {path}"))?;
        fill_str_eq_memo(&label_col, "target", &mut label_memo);
        let q_has_nulls = qs.null_count() != 0;
        let pep_has_nulls = pep_qs.null_count() != 0;

        for k in 0..batch.num_rows() {
            let c = cids.value(k);
            let q = if q_has_nulls && qs.is_null(k) {
                f64::NAN
            } else {
                qs.value(k)
            };
            let pep_q = if pep_has_nulls && pep_qs.is_null(k) {
                f64::NAN
            } else {
                pep_qs.value(k)
            };
            let is_target = scored_label_is_target(&label_col, k, &label_memo, path, row_offset)?;
            let b = bases.value(k);
            if needs_pending && is_target && pep_q < 1.0 && pep_q <= q_threshold {
                passing_bases.insert(b, &mut base_max_id, || {
                    footer_max_u32(scored_t, "base_peptide_id")
                });
            }
            if spilled {
                continue;
            }
            let passed_prec = q <= q_threshold;
            if !passed_prec {
                if let Some(pending) = pending_targets.as_mut() {
                    pending.remove(&c);
                }
                flags.update_scored(c, SCORED_FAILED_PREC);
            } else if !is_target {
                if let Some(pending) = pending_targets.as_mut() {
                    pending.remove(&c);
                }
                flags.update_scored(c, scored_state(true, pep_q <= q_threshold));
            } else if t_ge_one {
                flags.update_scored(c, SCORED_PASSED_ALL);
            } else if passing_bases.contains(b) {
                if let Some(pending) = pending_targets.as_mut() {
                    pending.remove(&c);
                }
                flags.update_scored(c, SCORED_PASSED_ALL);
            } else if flags.tracks(c) {
                let stored = match pending_targets.as_mut() {
                    Some(pending) if pending.contains_key(&c) || pending.len() < pending_cap => {
                        pending.insert(c, b);
                        true
                    }
                    _ => false,
                };
                if stored {
                    flags.update_scored(c, SCORED_FAILED_PEP);
                } else {
                    pending_targets = None;
                    spilled = true;
                }
            }
        }
        row_offset += batch.num_rows();
    }

    if !spilled {
        if let Some(pending) = pending_targets.take() {
            for (c, b) in pending {
                if passing_bases.contains(b) {
                    flags.set_passed_pep(c);
                }
            }
        }
        return Ok(());
    }

    // Pathological spill fallback (e.g. very loose q_threshold on tens of millions of rows):
    // re-stream scored in file order using the finalized `passing_bases` set.
    let reader = scored_t.batches_dict(Some(&proj), WRITE_TABLE_CHUNK_ROWS, &["label"])?;
    let mut row_offset = 0usize;
    for batch in reader {
        let batch = batch?;
        let cids = downcast_u32(batch.column(cid_idx).as_ref(), "candidate_id", path)?;
        let qs = downcast_f64(batch.column(q_idx).as_ref(), q_col, path)?;
        let pep_qs = downcast_f64(batch.column(pep_idx).as_ref(), "peptide_q_value", path)?;
        let bases = downcast_u32(batch.column(base_idx).as_ref(), "base_peptide_id", path)?;
        let label_col = StrBatch::of(batch.column(label_idx))
            .ok_or_else(|| anyhow!("column 'label' is not utf8 in {path}"))?;
        fill_str_eq_memo(&label_col, "target", &mut label_memo);
        let q_has_nulls = qs.null_count() != 0;
        let pep_has_nulls = pep_qs.null_count() != 0;

        for k in 0..batch.num_rows() {
            let c = cids.value(k);
            let q = if q_has_nulls && qs.is_null(k) {
                f64::NAN
            } else {
                qs.value(k)
            };
            let pep_q = if pep_has_nulls && pep_qs.is_null(k) {
                f64::NAN
            } else {
                pep_qs.value(k)
            };
            let is_target = scored_label_is_target(&label_col, k, &label_memo, path, row_offset)?;
            let passed_prec = q <= q_threshold;
            let passed_pep = if is_target {
                t_ge_one || (!t_is_nan && passing_bases.contains(bases.value(k)))
            } else {
                pep_q <= q_threshold
            };
            flags.update_scored(c, scored_state(passed_prec, passed_pep));
        }
        row_offset += batch.num_rows();
    }
    Ok(())
}

fn audit_arrow_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("precursor_id", DataType::UInt32, false),
        Field::new("modified_sequence", DataType::Utf8, false),
        Field::new("charge", DataType::Int32, false),
        Field::new("target_decoy_label", DataType::Utf8, false),
        Field::new("entrapment_label", DataType::Boolean, false),
        Field::new("candidate_generated", DataType::Boolean, false),
        Field::new("traces_extracted", DataType::Boolean, false),
        Field::new("peak_generated", DataType::Boolean, false),
        Field::new("peak_selected", DataType::Boolean, false),
        Field::new("variant_selected", DataType::Boolean, false),
        Field::new("target_decoy_winner", DataType::Boolean, false),
        Field::new("passed_precursor_fdr", DataType::Boolean, false),
        Field::new("passed_peptide_fdr", DataType::Boolean, false),
        Field::new("reported", DataType::Boolean, false),
        Field::new("rejection_reason", DataType::Utf8, false),
    ]))
}

#[inline]
fn const_slice(full: &ArrayRef, k: usize) -> ArrayRef {
    if k == full.len() {
        Arc::clone(full)
    } else {
        full.slice(0, k)
    }
}

struct RowOutcome {
    traces: bool,
    variant: bool,
    in_scored: bool,
    passed_prec: bool,
    passed_pep_and_prec: bool,
    reported: bool,
    reason: RejectionReason,
}

#[inline]
fn classify_candidate(nibble: u8, is_decoy: bool) -> RowOutcome {
    let traces = (nibble & BIT_EXTRACTED) != 0;
    let variant = (nibble & BIT_COMPETED) != 0;
    let scored = nibble & SCORED_MASK;
    let in_scored = scored != 0;
    let passed_prec = scored == SCORED_FAILED_PEP || scored == SCORED_PASSED_ALL;
    let passed_pep_and_prec = scored == SCORED_PASSED_ALL;

    // Earliest rejection reason along the ladder.
    let reason: RejectionReason = if !traces {
        // Extraction produced no accepted row for this candidate; it records no reason.
        RejectionReason::DidNotSurviveExtraction
    } else if !variant {
        if is_decoy {
            RejectionReason::OutcompetedByDecoy
        } else {
            RejectionReason::OutcompetedByTarget
        }
    } else if !in_scored {
        // Competed, and no row of the scored table: the rescore prefilter
        // (`rescore.prefilter_keep_decoys`) removed it before the classifier, so it
        // has no q to fail. It used to read as a failed precursor FDR.
        RejectionReason::PrefilteredBeforeRescore
    } else if !passed_prec {
        RejectionReason::FailedPrecursorFdr
    } else if !passed_pep_and_prec {
        RejectionReason::FailedPeptideFdr
    } else if is_decoy {
        // Passed every gate, and the report never writes a decoy (docs/30 R7).
        RejectionReason::RemovedDuringReporting
    } else {
        RejectionReason::Reported
    };

    RowOutcome {
        traces,
        variant,
        in_scored,
        passed_prec,
        passed_pep_and_prec,
        // One definition of "reported": the rejection reason (docs/30 R7).
        reported: reason == RejectionReason::Reported,
        reason,
    }
}

struct AuditBatchBuilders {
    len: usize,
    cid: UInt32Builder,
    pform: StringBuilder,
    charge: Int32Builder,
    label: StringBuilder,
    entrap: BooleanBuilder,
    traces: BooleanBuilder,
    variant: BooleanBuilder,
    td_winner: BooleanBuilder,
    prec_fdr: BooleanBuilder,
    pep_fdr: BooleanBuilder,
    reported: BooleanBuilder,
    reason: StringBuilder,
}

impl AuditBatchBuilders {
    fn with_capacity(cap: usize) -> Self {
        Self {
            len: 0,
            cid: UInt32Builder::with_capacity(cap),
            pform: StringBuilder::with_capacity(cap, cap.saturating_mul(16)),
            charge: Int32Builder::with_capacity(cap),
            label: StringBuilder::with_capacity(cap, cap.saturating_mul(6)),
            entrap: BooleanBuilder::with_capacity(cap),
            traces: BooleanBuilder::with_capacity(cap),
            variant: BooleanBuilder::with_capacity(cap),
            td_winner: BooleanBuilder::with_capacity(cap),
            prec_fdr: BooleanBuilder::with_capacity(cap),
            pep_fdr: BooleanBuilder::with_capacity(cap),
            reported: BooleanBuilder::with_capacity(cap),
            reason: StringBuilder::with_capacity(cap, cap.saturating_mul(24)),
        }
    }

    fn finish_batch(
        &mut self,
        schema: &Arc<Schema>,
        run_id_full: &ArrayRef,
        all_true_full: &ArrayRef,
    ) -> Result<RecordBatch> {
        let len = self.len;
        self.len = 0;
        let traces_arr: ArrayRef = Arc::new(self.traces.finish());
        let cols: Vec<ArrayRef> = vec![
            const_slice(run_id_full, len),
            Arc::new(self.cid.finish()),
            Arc::new(self.pform.finish()),
            Arc::new(self.charge.finish()),
            Arc::new(self.label.finish()),
            Arc::new(self.entrap.finish()),
            const_slice(all_true_full, len),
            Arc::clone(&traces_arr),
            Arc::clone(&traces_arr),
            traces_arr,
            Arc::new(self.variant.finish()),
            Arc::new(self.td_winner.finish()),
            Arc::new(self.prec_fdr.finish()),
            Arc::new(self.pep_fdr.finish()),
            Arc::new(self.reported.finish()),
            Arc::new(self.reason.finish()),
        ];
        RecordBatch::try_new(Arc::clone(schema), cols).context("building audit record batch")
    }
}

struct AuditWriteSummary {
    rows: u64,
    n_traced: u64,
    waterfall: [u64; 8],
}

fn stream_and_write_audit(
    p: &AuditMultiParams,
    lib: &TableFile,
    flags: &CandidateFlags,
) -> Result<AuditWriteSummary> {
    let n = lib.nrows;
    let const_len = n.min(WRITE_TABLE_CHUNK_ROWS);
    let run_id_bytes = p.run_id.len().saturating_mul(const_len);
    if run_id_bytes > i32::MAX as usize {
        anyhow::bail!(
            "write_table: column 'run_id' holds {run_id_bytes} bytes of text in one chunk of {}, \
             over the 2 GiB a utf8 chunk can hold; write it in smaller chunks",
            p.out
        );
    }
    let out_schema = audit_arrow_schema();
    let mut writer = BatchWriter::new(p.out, Arc::clone(&out_schema))?;
    let run_id_full: ArrayRef = if const_len == 0 {
        Arc::new(StringArray::from(Vec::<&str>::new()))
    } else {
        Arc::new(StringArray::from(vec![p.run_id; const_len]))
    };
    let all_true_full: ArrayRef = Arc::new(BooleanArray::from(vec![true; const_len]));

    let (proj_cols, dict_cols): (&[&str], &[&str]) = if p.entrapment_substr.is_empty() {
        (
            &["candidate_id", "peptidoform", "charge", "label"],
            &["label"],
        )
    } else {
        (
            &["candidate_id", "peptidoform", "charge", "label", "protein"],
            &["label", "protein"],
        )
    };
    let reader = lib.batches_dict(Some(proj_cols), WRITE_TABLE_CHUNK_ROWS, dict_cols)?;
    let in_schema = reader.schema();
    let cid_idx = in_schema.index_of("candidate_id")?;
    let pf_idx = in_schema.index_of("peptidoform")?;
    let charge_idx = in_schema.index_of("charge")?;
    let label_idx = in_schema.index_of("label")?;
    let prot_idx = if p.entrapment_substr.is_empty() {
        None
    } else {
        Some(in_schema.index_of("protein")?)
    };

    let mut label_dict_state: Vec<u8> = Vec::new();
    let mut prot_dict_state: Vec<u8> = Vec::new();
    let mut rechunker: Option<AuditBatchBuilders> = None;
    let mut rows_emitted = 0usize;
    let mut row_offset = 0usize;
    let mut n_traced = 0u64;
    let mut waterfall = [0u64; 8];

    for batch in reader {
        let batch = batch?;
        let batch_len = batch.num_rows();
        if batch_len == 0 {
            continue;
        }
        let cid_col = batch.column(cid_idx);
        let pf_col = batch.column(pf_idx);
        let charge_col = batch.column(charge_idx);
        require_no_nulls(cid_col.as_ref(), "candidate_id", lib.path(), row_offset)?;
        require_no_nulls(pf_col.as_ref(), "peptidoform", lib.path(), row_offset)?;
        require_no_nulls(charge_col.as_ref(), "charge", lib.path(), row_offset)?;

        let cids = downcast_u32(cid_col.as_ref(), "candidate_id", lib.path())?;
        let label_col = StrBatch::of(batch.column(label_idx))
            .ok_or_else(|| anyhow!("column 'label' is not utf8 in {}", lib.path()))?;
        fill_str_eq_memo(&label_col, "decoy", &mut label_dict_state);
        let prot_col = match prot_idx {
            Some(idx) => {
                let col = StrBatch::of(batch.column(idx))
                    .ok_or_else(|| anyhow!("column 'protein' is not utf8 in {}", lib.path()))?;
                reset_prot_memo(&col, &mut prot_dict_state);
                Some(col)
            }
            None => None,
        };

        let fast_aligned = rechunker.is_none()
            && (batch_len == WRITE_TABLE_CHUNK_ROWS
                || (batch_len < WRITE_TABLE_CHUNK_ROWS && rows_emitted + batch_len == n))
            && cid_col.nulls().is_none()
            && pf_col.nulls().is_none()
            && charge_col.nulls().is_none();

        if fast_aligned {
            let mut label_b = StringBuilder::with_capacity(batch_len, batch_len.saturating_mul(6));
            let mut entrap_b = BooleanBuilder::with_capacity(batch_len);
            let mut traces_b = BooleanBuilder::with_capacity(batch_len);
            let mut variant_b = BooleanBuilder::with_capacity(batch_len);
            let mut td_winner_b = BooleanBuilder::with_capacity(batch_len);
            let mut prec_fdr_b = BooleanBuilder::with_capacity(batch_len);
            let mut pep_fdr_b = BooleanBuilder::with_capacity(batch_len);
            let mut reported_b = BooleanBuilder::with_capacity(batch_len);
            let mut reason_b =
                StringBuilder::with_capacity(batch_len, batch_len.saturating_mul(24));

            for k in 0..batch_len {
                let c = cids.value(k);
                let (label_s, is_decoy) =
                    lib_label_row(&label_col, k, &label_dict_state, lib.path(), row_offset)?;
                let entrap = match &prot_col {
                    Some(col) => prot_contains_row(
                        col,
                        k,
                        &mut prot_dict_state,
                        p.entrapment_substr,
                        lib.path(),
                        row_offset,
                    )?,
                    None => false,
                };
                let out = classify_candidate(flags.get(c), is_decoy);
                waterfall[waterfall_index(out.reason)] += 1;
                n_traced += u64::from(out.traces);

                label_b.append_value(label_s);
                entrap_b.append_value(entrap);
                traces_b.append_value(out.traces);
                variant_b.append_value(out.variant);
                td_winner_b.append_value(out.in_scored);
                prec_fdr_b.append_value(out.passed_prec);
                pep_fdr_b.append_value(out.passed_pep_and_prec);
                reported_b.append_value(out.reported);
                reason_b.append_value(out.reason.code());
            }

            let traces_arr: ArrayRef = Arc::new(traces_b.finish());
            let cols: Vec<ArrayRef> = vec![
                const_slice(&run_id_full, batch_len),
                Arc::clone(cid_col),
                Arc::clone(pf_col),
                Arc::clone(charge_col),
                Arc::new(label_b.finish()),
                Arc::new(entrap_b.finish()),
                const_slice(&all_true_full, batch_len),
                Arc::clone(&traces_arr),
                Arc::clone(&traces_arr),
                traces_arr,
                Arc::new(variant_b.finish()),
                Arc::new(td_winner_b.finish()),
                Arc::new(prec_fdr_b.finish()),
                Arc::new(pep_fdr_b.finish()),
                Arc::new(reported_b.finish()),
                Arc::new(reason_b.finish()),
            ];
            let out_batch = RecordBatch::try_new(Arc::clone(&out_schema), cols)
                .context("building audit record batch")?;
            writer.write(&out_batch)?;
            rows_emitted += batch_len;
        } else {
            let pforms = downcast_utf8(pf_col.as_ref(), "peptidoform", lib.path())?;
            let charges = downcast_i32(charge_col.as_ref(), "charge", lib.path())?;
            let b = rechunker.get_or_insert_with(|| {
                let cap = n.saturating_sub(rows_emitted).min(WRITE_TABLE_CHUNK_ROWS);
                AuditBatchBuilders::with_capacity(cap.max(batch_len.min(WRITE_TABLE_CHUNK_ROWS)))
            });
            for k in 0..batch_len {
                let c = cids.value(k);
                let (label_s, is_decoy) =
                    lib_label_row(&label_col, k, &label_dict_state, lib.path(), row_offset)?;
                let entrap = match &prot_col {
                    Some(col) => prot_contains_row(
                        col,
                        k,
                        &mut prot_dict_state,
                        p.entrapment_substr,
                        lib.path(),
                        row_offset,
                    )?,
                    None => false,
                };
                let out = classify_candidate(flags.get(c), is_decoy);
                waterfall[waterfall_index(out.reason)] += 1;
                n_traced += u64::from(out.traces);

                b.cid.append_value(c);
                b.pform.append_value(pforms.value(k));
                b.charge.append_value(charges.value(k));
                b.label.append_value(label_s);
                b.entrap.append_value(entrap);
                b.traces.append_value(out.traces);
                b.variant.append_value(out.variant);
                b.td_winner.append_value(out.in_scored);
                b.prec_fdr.append_value(out.passed_prec);
                b.pep_fdr.append_value(out.passed_pep_and_prec);
                b.reported.append_value(out.reported);
                b.reason.append_value(out.reason.code());
                b.len += 1;

                if b.len == WRITE_TABLE_CHUNK_ROWS {
                    let out_batch = b.finish_batch(&out_schema, &run_id_full, &all_true_full)?;
                    let flushed = out_batch.num_rows();
                    writer.write(&out_batch)?;
                    rows_emitted += flushed;
                    let next_cap = n.saturating_sub(rows_emitted).min(WRITE_TABLE_CHUNK_ROWS);
                    if next_cap > 0 {
                        *b = AuditBatchBuilders::with_capacity(next_cap);
                    }
                }
            }
        }
        row_offset += batch_len;
    }

    if let Some(mut b) = rechunker.take() {
        if b.len > 0 {
            let out_batch = b.finish_batch(&out_schema, &run_id_full, &all_true_full)?;
            writer.write(&out_batch)?;
        }
    }

    let rows = writer.close()?;
    Ok(AuditWriteSummary {
        rows,
        n_traced,
        waterfall,
    })
}

pub fn run(p: AuditParams) -> Result<u64> {
    run_with_pending_cap(p, PENDING_TARGET_CAP)
}

/// [`run`] over one or more extracted/competed band tables (`LPL-27`), avoiding pooling
/// `psms_extracted.parquet` or `psms_competed.parquet` solely for the candidate audit.
pub fn run_multi(p: AuditMultiParams) -> Result<u64> {
    run_multi_with_pending_cap(p, PENDING_TARGET_CAP)
}

fn run_with_pending_cap(p: AuditParams, pending_cap: usize) -> Result<u64> {
    let psms = [p.psms];
    let competed = [p.competed];
    run_multi_with_pending_cap(
        AuditMultiParams {
            library_precursors: p.library_precursors,
            psms: &psms,
            competed: &competed,
            scored: p.scored,
            out: p.out,
            q_threshold: p.q_threshold,
            run_id: p.run_id,
            entrapment_substr: p.entrapment_substr,
        },
        pending_cap,
    )
}

fn run_multi_with_pending_cap(p: AuditMultiParams, pending_cap: usize) -> Result<u64> {
    let t0 = Instant::now();
    if p.psms.is_empty() {
        anyhow::bail!("audit: requires at least one psms input");
    }
    if p.competed.is_empty() {
        anyhow::bail!("audit: requires at least one competed input");
    }
    // `--out` must not be one of this stage's own inputs: every input is read
    // before the output is published, so writing over one replaces it and exits 0
    // (docs/31 F6). The shared guard existed and was wired into two stages.
    let mut inputs: Vec<(&str, &str)> = Vec::with_capacity(2 + p.psms.len() + p.competed.len());
    inputs.push(("--lib-precursors", p.library_precursors));
    for &path in p.psms {
        inputs.push(("--psms", path));
    }
    for &path in p.competed {
        inputs.push(("--competed", path));
    }
    inputs.push(("--psms-scored", p.scored));
    mumdia_io::refuse_output_over_input(p.out, &inputs)?;

    // Open and validate lib + scored up front before allocating `CandidateFlags`.
    let lib = TableFile::open(p.library_precursors)
        .with_context(|| format!("audit: reading library precursors {}", p.library_precursors))?;
    validate_lib_schema(&lib, !p.entrapment_substr.is_empty())?;
    let scored_t = TableFile::open(p.scored)?;
    let scored_plan = validate_scored_schema(&scored_t, p.scored)?;
    let n = lib.nrows;

    // Compact 4-bit-per-candidate status table across library -> psms -> competed -> scored.
    // Drop `psms_tables` before opening `competed_tables` to bound live handles to B instead of 2*B.
    let psms_tables: Vec<TableFile> = p
        .psms
        .iter()
        .map(|&path| {
            let t = TableFile::open(path)?;
            validate_cid_schema(&t)?;
            Ok(t)
        })
        .collect::<Result<_>>()?;
    let mut flags = CandidateFlags::new_for_library(&lib)?;
    let n_extracted = scan_cids_flag(&psms_tables, BIT_EXTRACTED, &mut flags)?;
    drop(psms_tables);
    let competed_tables: Vec<TableFile> = p
        .competed
        .iter()
        .map(|&path| {
            let t = TableFile::open(path)?;
            validate_cid_schema(&t)?;
            Ok(t)
        })
        .collect::<Result<_>>()?;
    let n_competed = scan_cids_flag(&competed_tables, BIT_COMPETED, &mut flags)?;
    drop(competed_tables);
    scan_scored_with_pending_cap(
        &scored_t,
        scored_plan.q_col,
        scored_plan.has_pep_q,
        p.q_threshold,
        &mut flags,
        pending_cap,
    )?;
    drop(scored_t);

    // Stream the library straight into `BatchWriter` in exact `WRITE_TABLE_CHUNK_ROWS` chunks.
    let summary = stream_and_write_audit(&p, &lib, &flags)?;
    drop(flags);

    // Stage-level metrics + waterfall (P0.4), written next to the audit table.
    // The recall counts the library's candidates that were extracted. `extracted` counts
    // every id of the psms table, and against another library than the one it was extracted
    // from that is more ids than the library has: a recall above 1.
    if n_extracted > summary.n_traced {
        let psms_label = if p.psms.len() == 1 {
            p.psms[0].to_string()
        } else {
            format!("{} ({} tables)", p.psms[0], p.psms.len())
        };
        tracing::warn!(
            psms = %psms_label,
            extracted = n_extracted,
            in_library = summary.n_traced,
            "audit: the psms table holds candidates the library does not; is it this \
             library's extraction?"
        );
    }
    let n_reported = summary.waterfall[REPORTED_IDX];
    let mut wf_map: BTreeMap<String, u64> = BTreeMap::new();
    let mut wf_pairs: Vec<(&'static str, u64)> = Vec::new();
    for (idx, &count) in summary.waterfall.iter().enumerate() {
        if count > 0 {
            let code = WATERFALL_REASONS[idx].code();
            wf_map.insert(code.to_string(), count);
            wf_pairs.push((code, count));
        }
    }
    let metrics = json!({
        "run_id": p.run_id,
        "q_threshold": p.q_threshold,
        "q_unit": scored_plan.q_col,
        "search_space": n,
        "extracted": n_extracted,
        "competed": n_competed,
        "reported": n_reported,
        "trace_recall": summary.n_traced as f64 / (n.max(1) as f64),
        "waterfall": wf_map,
    });
    mumdia_io::json::write_json(&format!("{}.metrics.json", p.out), &metrics)?;

    let elapsed = t0.elapsed().as_millis();
    wf_pairs.sort_by_key(|&(_, v)| std::cmp::Reverse(v));
    let wf_str: String = wf_pairs
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(" ");
    info!(
        search_space = n,
        extracted = n_extracted,
        competed = n_competed,
        reported = n_reported,
        elapsed_ms = elapsed,
        "audit: done"
    );
    info!("audit waterfall: {wf_str}");
    Ok(summary.rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_io::table::{write_table, Col, TableWriter};

    /// A candidate that competed and is no row of the scored table was removed by the
    /// rescore prefilter: it has no q to fail, and says so. Over more rows than one chunk,
    /// so the chunked writer's seams are read back too; and candidates of the psms table
    /// that the library does not hold do not lift the recall above 1.
    #[test]
    fn a_prefiltered_candidate_is_not_a_failed_precursor_fdr() {
        let n = WRITE_TABLE_CHUNK_ROWS as u32 + 5_000;
        let lib = tmp("lib_pre.parquet");
        let psms = tmp("psms_pre.parquet");
        let comp = tmp("comp_pre.parquet");
        let scored = tmp("scored_pre.parquet");
        let out = tmp("audit_pre.parquet");
        let cids: Vec<u32> = (0..n).collect();
        let labels: Vec<&str> = cids
            .iter()
            .map(|c| if c % 5 == 4 { "decoy" } else { "target" })
            .collect();
        write_lib(&lib, &cids, &labels);
        // Every candidate extracted and competed, with ten ids of another library; the
        // prefilter kept every third, of which every second fails the precursor q.
        let mut extracted = cids.clone();
        extracted.extend(n + 100..n + 110);
        write_cid_only(&psms, &extracted);
        write_cid_only(&comp, &cids);
        let kept: Vec<u32> = cids.iter().copied().filter(|c| c % 3 == 0).collect();
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), kept.clone()),
                Col::F64(
                    "precursor_q".into(),
                    kept.iter()
                        .map(|c| if c % 2 == 0 { 0.001 } else { 0.5 })
                        .collect(),
                ),
            ],
        )
        .unwrap();
        let rows = run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap();
        assert_eq!(rows, n as u64);
        let a = TableFile::open(&out).unwrap();
        assert_eq!(a.u32("precursor_id").unwrap(), cids);
        assert_eq!(a.str("target_decoy_label").unwrap(), labels);
        assert!(a.str("run_id").unwrap().iter().all(|r| r == "t"));
        let reason = a.str("rejection_reason").unwrap();
        let winner = a.bool("target_decoy_winner").unwrap();
        let passed = a.bool("passed_precursor_fdr").unwrap();
        for &c in &[0u32, 1, 2, 3, 4, 9, 65_535, 65_536, 65_537, 65_538, n - 1] {
            let i = c as usize;
            let want = if c % 3 != 0 {
                "PREFILTERED_BEFORE_RESCORE"
            } else if c % 2 != 0 {
                "FAILED_PRECURSOR_FDR"
            } else if labels[i] == "decoy" {
                "REMOVED_DURING_REPORTING"
            } else {
                "REPORTED"
            };
            assert_eq!(reason[i], want, "candidate {c}");
            assert_eq!(winner[i], c % 3 == 0, "candidate {c}");
            assert_eq!(passed[i], c % 6 == 0, "candidate {c}");
        }
        assert_eq!(
            a.str("modified_sequence").unwrap()[65_537],
            "PEP65537",
            "the library's own strings survive the chunk seam"
        );
        let m: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out}.metrics.json")).unwrap();
        let prefiltered = cids.iter().filter(|c| *c % 3 != 0).count();
        assert_eq!(m["waterfall"]["PREFILTERED_BEFORE_RESCORE"], prefiltered);
        assert_eq!(m["extracted"], n as u64 + 10);
        assert_eq!(m["trace_recall"], 1.0);
    }

    fn tmp(name: &str) -> String {
        // Unique per process: a fixed name races when two `cargo test` runs share a
        // machine, which is the convention docs/14 states and four other test modules
        // already follow.
        let dir = std::env::temp_dir().join(format!("mumdia_audit_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name).to_str().unwrap().to_string()
    }

    fn write_lib(path: &str, cids: &[u32], labels: &[&str]) {
        write_table(
            path,
            vec![
                Col::U32("candidate_id".into(), cids.to_vec()),
                Col::Str(
                    "peptidoform".into(),
                    cids.iter().map(|c| format!("PEP{c}")).collect(),
                ),
                Col::I32("charge".into(), cids.iter().map(|_| 2i32).collect()),
                Col::Str(
                    "label".into(),
                    labels.iter().map(|s| s.to_string()).collect(),
                ),
                Col::Str(
                    "protein".into(),
                    cids.iter().map(|_| "sp|X|ECOLI".to_string()).collect(),
                ),
            ],
        )
        .unwrap();
    }
    fn write_cid_only(path: &str, cids: &[u32]) {
        write_table(path, vec![Col::U32("candidate_id".into(), cids.to_vec())]).unwrap();
    }

    #[test]
    fn waterfall_assigns_earliest_loss_per_candidate() {
        // 6 candidates in the library. Fates:
        //  1 target  -> reported          (extract+compete+scored q<=0.01)
        //  2 target  -> failed precursor  (scored q=0.5)
        //  3 target  -> outcompeted       (extract yes, compete no)
        //  4 target  -> did not survive extraction (not extracted)
        //  5 decoy   -> outcompeted decoy (extract yes, compete no)
        //  6 decoy   -> did not survive extraction (not extracted)
        let lib = tmp("lib.parquet");
        let psms = tmp("psms.parquet");
        let comp = tmp("comp.parquet");
        let scored = tmp("scored.parquet");
        let out = tmp("candidate_audit.parquet");
        write_lib(
            &lib,
            &[1, 2, 3, 4, 5, 6],
            &["target", "target", "target", "target", "decoy", "decoy"],
        );
        write_cid_only(&psms, &[1, 2, 3, 5]); // 4,6 never extracted
        write_cid_only(&comp, &[1, 2]); // 3,5 outcompeted
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::F64("q_value".into(), vec![0.001, 0.5]),
            ],
        )
        .unwrap();

        let rows = run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap();
        assert_eq!(rows, 6);

        let a = TableFile::open(&out).unwrap();
        let cid = a.u32("precursor_id").unwrap();
        let reason = a.str("rejection_reason").unwrap();
        let reported = a.bool("reported").unwrap();
        let by: std::collections::HashMap<u32, (String, bool)> = cid
            .iter()
            .cloned()
            .zip(reason.into_iter().zip(reported))
            .collect();
        assert_eq!(by[&1].0, "REPORTED");
        assert!(by[&1].1);
        assert_eq!(by[&2].0, "FAILED_PRECURSOR_FDR");
        assert!(!by[&2].1);
        assert_eq!(by[&3].0, "OUTCOMPETED_BY_TARGET");
        assert_eq!(by[&4].0, "DID_NOT_SURVIVE_EXTRACTION");
        assert_eq!(by[&5].0, "OUTCOMPETED_BY_DECOY");
        assert_eq!(by[&6].0, "DID_NOT_SURVIVE_EXTRACTION");
    }

    #[test]
    fn the_precursor_gate_reads_precursor_q_not_psm_q() {
        // Two candidates whose PSM and precursor q lie on opposite sides of 1%. The
        // label `passed_precursor_fdr` has to follow `precursor_q` (docs/29 #16).
        let lib = tmp("lib_q.parquet");
        let psms = tmp("psms_q.parquet");
        let comp = tmp("comp_q.parquet");
        let scored = tmp("scored_q.parquet");
        let out = tmp("audit_q.parquet");
        write_lib(&lib, &[1, 2], &["target", "target"]);
        write_cid_only(&psms, &[1, 2]);
        write_cid_only(&comp, &[1, 2]);
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::F64("q_value".into(), vec![0.001, 0.5]),
                Col::F64("precursor_q".into(), vec![0.5, 0.001]),
            ],
        )
        .unwrap();
        run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap();
        let a = TableFile::open(&out).unwrap();
        let cid = a.u32("precursor_id").unwrap();
        let reason = a.str("rejection_reason").unwrap();
        let passed = a.bool("passed_precursor_fdr").unwrap();
        let by: std::collections::HashMap<u32, (String, bool)> = cid
            .iter()
            .cloned()
            .zip(reason.into_iter().zip(passed))
            .collect();
        // PSM q 0.001 but precursor q 0.5: fails the precursor gate.
        assert_eq!(by[&1], ("FAILED_PRECURSOR_FDR".to_string(), false));
        // PSM q 0.5 but precursor q 0.001: passes it.
        assert_eq!(by[&2], ("REPORTED".to_string(), true));
        let m: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out}.metrics.json")).unwrap();
        assert_eq!(m["q_unit"], "precursor_q");
    }

    #[test]
    fn the_reported_flag_follows_the_reason_and_the_report_rules() {
        // docs/30 R7: a target passing the precursor gate but not the peptide gate, a
        // target passing both, and a decoy passing both. Only the second is reported,
        // the flag says so, and the metrics count the same row.
        let lib = tmp("lib_rep.parquet");
        let psms = tmp("psms_rep.parquet");
        let comp = tmp("comp_rep.parquet");
        let scored = tmp("scored_rep.parquet");
        let out = tmp("audit_rep.parquet");
        write_lib(&lib, &[1, 2, 3], &["target", "target", "decoy"]);
        write_cid_only(&psms, &[1, 2, 3]);
        write_cid_only(&comp, &[1, 2, 3]);
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2, 3]),
                Col::Str(
                    "label".into(),
                    vec!["target".into(), "target".into(), "decoy".into()],
                ),
                Col::U32("base_peptide_id".into(), vec![10, 20, 30]),
                Col::F64("q_value".into(), vec![0.001, 0.001, 0.001]),
                Col::F64("precursor_q".into(), vec![0.001, 0.001, 0.001]),
                Col::F64("peptide_q_value".into(), vec![0.5, 0.001, 0.001]),
            ],
        )
        .unwrap();
        run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap();
        let a = TableFile::open(&out).unwrap();
        let cid = a.u32("precursor_id").unwrap();
        let reason = a.str("rejection_reason").unwrap();
        let reported = a.bool("reported").unwrap();
        let by: std::collections::HashMap<u32, (String, bool)> = cid
            .iter()
            .cloned()
            .zip(reason.into_iter().zip(reported))
            .collect();
        assert_eq!(by[&1], ("FAILED_PEPTIDE_FDR".to_string(), false));
        assert_eq!(by[&2], ("REPORTED".to_string(), true));
        assert_eq!(by[&3], ("REMOVED_DURING_REPORTING".to_string(), false));
        let m: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out}.metrics.json")).unwrap();
        assert_eq!(m["reported"], 1);
    }

    #[test]
    fn a_target_reads_its_base_peptides_winner_q_and_a_decoy_its_own() {
        // rescore writes peptide_q_value to each base peptide's winning row and 1.0 to the
        // rest. 1 and 2 are two charges of one accepted peptide (base 7, winner 1), 3 is
        // their decoy; 4 is a target whose base peptide (9) its decoy 5 won.
        let lib = tmp("lib_sib.parquet");
        let psms = tmp("psms_sib.parquet");
        let comp = tmp("comp_sib.parquet");
        let scored = tmp("scored_sib.parquet");
        let out = tmp("audit_sib.parquet");
        let cids = [1, 2, 3, 4, 5];
        let labels = ["target", "target", "decoy", "target", "decoy"];
        write_lib(&lib, &cids, &labels);
        write_cid_only(&psms, &cids);
        write_cid_only(&comp, &cids);
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), cids.to_vec()),
                Col::Str(
                    "label".into(),
                    labels.iter().map(|s| s.to_string()).collect(),
                ),
                Col::U32("base_peptide_id".into(), vec![7, 7, 7, 9, 9]),
                Col::F64("q_value".into(), vec![0.001; 5]),
                Col::F64(
                    "precursor_q".into(),
                    vec![0.001, 0.004, 0.001, 0.001, 0.001],
                ),
                Col::F64("peptide_q_value".into(), vec![0.001, 1.0, 1.0, 1.0, 0.001]),
            ],
        )
        .unwrap();
        run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap();
        let a = TableFile::open(&out).unwrap();
        let reason = a.str("rejection_reason").unwrap();
        let passed = a.bool("passed_peptide_fdr").unwrap();
        assert_eq!(
            reason,
            [
                "REPORTED",
                "REPORTED",
                "FAILED_PEPTIDE_FDR",
                "FAILED_PEPTIDE_FDR",
                "REMOVED_DURING_REPORTING"
            ]
        );
        assert_eq!(passed, [true, true, false, false, true]);
    }

    #[test]
    fn a_present_but_malformed_peptide_q_column_is_an_error() {
        let lib = tmp("lib_badpep.parquet");
        let psms = tmp("psms_badpep.parquet");
        let comp = tmp("comp_badpep.parquet");
        let scored = tmp("scored_badpep.parquet");
        let out = tmp("audit_badpep.parquet");
        write_lib(&lib, &[1], &["target"]);
        write_cid_only(&psms, &[1]);
        write_cid_only(&comp, &[1]);
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![1]),
                Col::F64("precursor_q".into(), vec![0.001]),
                Col::I32("peptide_q_value".into(), vec![0]),
            ],
        )
        .unwrap();
        let e = run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("peptide_q_value"), "{e}");
    }

    #[test]
    fn a_present_but_malformed_precursor_q_column_is_an_error_not_a_fallback() {
        let lib = tmp("lib_bad.parquet");
        let psms = tmp("psms_bad.parquet");
        let comp = tmp("comp_bad.parquet");
        let scored = tmp("scored_bad.parquet");
        let out = tmp("audit_bad.parquet");
        write_lib(&lib, &[1], &["target"]);
        write_cid_only(&psms, &[1]);
        write_cid_only(&comp, &[1]);
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![1]),
                Col::F64("q_value".into(), vec![0.001]),
                Col::I32("precursor_q".into(), vec![0]),
            ],
        )
        .unwrap();
        let e = run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("precursor_q"), "{e}");
    }

    #[test]
    fn a_pooled_scored_table_is_refused() {
        // Keyed by candidate_id alone, a two-source table would let the second run's q
        // overwrite the first's. The audit reads a single-file `run`'s table.
        let lib = tmp("lib_pool.parquet");
        let psms = tmp("psms_pool.parquet");
        let comp = tmp("comp_pool.parquet");
        let scored = tmp("scored_pool.parquet");
        let out = tmp("audit_pool.parquet");
        write_lib(&lib, &[1], &["target"]);
        write_cid_only(&psms, &[1]);
        write_cid_only(&comp, &[1]);
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![1, 1]),
                Col::U32("source".into(), vec![0, 1]),
                Col::F64("q_value".into(), vec![0.001, 0.5]),
                Col::F64("precursor_q".into(), vec![0.001, 0.5]),
            ],
        )
        .unwrap();
        let e = run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("pooled") && e.contains("2 sources"), "{e}");
    }

    #[test]
    fn entrapment_label_from_protein_substring() {
        let lib = tmp("lib2.parquet");
        // one ECOLI, one HUMAN protein
        write_table(
            &lib,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::Str("peptidoform".into(), vec!["A".into(), "B".into()]),
                Col::I32("charge".into(), vec![2, 3]),
                Col::Str("label".into(), vec!["target".into(), "target".into()]),
                Col::Str(
                    "protein".into(),
                    vec!["sp|X|EFTU_ECOLI".into(), "sp|Y|ALBU_HUMAN".into()],
                ),
            ],
        )
        .unwrap();
        let psms = tmp("psms2.parquet");
        let comp = tmp("comp2.parquet");
        let scored = tmp("scored2.parquet");
        let out = tmp("audit2.parquet");
        write_cid_only(&psms, &[1, 2]);
        write_cid_only(&comp, &[1, 2]);
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::F64("q_value".into(), vec![0.001, 0.001]),
            ],
        )
        .unwrap();
        run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "_HUMAN",
        })
        .unwrap();
        let a = TableFile::open(&out).unwrap();
        let entrap = a.bool("entrapment_label").unwrap();
        assert_eq!(entrap, vec![false, true]);
    }

    /// Minimal reference copy of the pre-streaming `TableWriter`-based audit for byte-identity
    /// checks in unit tests.
    fn legacy_audit_reference(p: AuditParams) -> Result<u64> {
        let lib = TableFile::open(p.library_precursors)?;
        let cid = lib.u32("candidate_id")?;
        let mut pform = lib.str("peptidoform")?;
        let charge = lib.i32("charge")?;
        let mut label = lib.str("label")?;
        let protein = if p.entrapment_substr.is_empty() {
            None
        } else {
            Some(lib.str("protein")?)
        };
        let n = cid.len();
        let extracted: HashSet<u32> = TableFile::open(p.psms)?
            .u32("candidate_id")?
            .into_iter()
            .collect();
        let competed: HashSet<u32> = TableFile::open(p.competed)?
            .u32("candidate_id")?
            .into_iter()
            .collect();
        let scored_t = TableFile::open(p.scored)?;
        let scored_cid = scored_t.u32("candidate_id")?;
        let (scored_q, q_unit) = if scored_t.has_column("precursor_q") {
            (scored_t.f64("precursor_q")?, "precursor_q")
        } else {
            (scored_t.f64("q_value")?, "q_value")
        };
        let q_by_cid: HashMap<u32, f64> = scored_cid.iter().copied().zip(scored_q).collect();
        let mut pepq_by_cid: HashMap<u32, f64> = HashMap::new();
        if scored_t.has_column("peptide_q_value") {
            let stored = scored_t.f64("peptide_q_value")?;
            let target = scored_t.str_eq("label", "target")?;
            let base = scored_t.u32("base_peptide_id")?;
            let winner = crate::stages::report::peptide_winner_q(&scored_t, &target)?;
            for (i, c) in scored_cid.iter().enumerate() {
                let q = if target[i] {
                    winner.get(&base[i]).copied().unwrap_or(1.0)
                } else {
                    stored[i]
                };
                pepq_by_cid.insert(*c, q);
            }
        }
        let mut writer = TableWriter::new(p.out);
        let mut n_traced = 0u64;
        let mut waterfall: HashMap<&'static str, u64> = HashMap::new();
        let mut start = 0usize;
        loop {
            let end = (start + WRITE_TABLE_CHUNK_ROWS).min(n);
            let k = end - start;
            let mut entrap_c = Vec::with_capacity(k);
            let mut f_traces = Vec::with_capacity(k);
            let mut f_variant = Vec::with_capacity(k);
            let mut f_td_winner = Vec::with_capacity(k);
            let mut f_prec_fdr = Vec::with_capacity(k);
            let mut f_pep_fdr = Vec::with_capacity(k);
            let mut f_reported = Vec::with_capacity(k);
            let mut reason_c = Vec::with_capacity(k);
            for i in start..end {
                let c = cid[i];
                let is_decoy = label[i] == "decoy";
                let traces = extracted.contains(&c);
                let variant = competed.contains(&c);
                let q = q_by_cid.get(&c).copied();
                let in_scored = q.is_some();
                let passed_prec = q.map(|v| v <= p.q_threshold).unwrap_or(false);
                let passed_pep = pepq_by_cid
                    .get(&c)
                    .map(|v| *v <= p.q_threshold)
                    .unwrap_or(passed_prec);
                let reason = if !traces {
                    RejectionReason::DidNotSurviveExtraction
                } else if !variant {
                    if is_decoy {
                        RejectionReason::OutcompetedByDecoy
                    } else {
                        RejectionReason::OutcompetedByTarget
                    }
                } else if !in_scored {
                    RejectionReason::PrefilteredBeforeRescore
                } else if !passed_prec {
                    RejectionReason::FailedPrecursorFdr
                } else if !passed_pep {
                    RejectionReason::FailedPeptideFdr
                } else if is_decoy {
                    RejectionReason::RemovedDuringReporting
                } else {
                    RejectionReason::Reported
                };
                *waterfall.entry(reason.code()).or_insert(0) += 1;
                n_traced += traces as u64;
                entrap_c.push(
                    protein
                        .as_ref()
                        .is_some_and(|pr| pr[i].contains(p.entrapment_substr)),
                );
                f_traces.push(traces);
                f_variant.push(variant);
                f_td_winner.push(in_scored);
                f_prec_fdr.push(passed_prec);
                f_pep_fdr.push(passed_pep && passed_prec);
                f_reported.push(reason == RejectionReason::Reported);
                reason_c.push(reason.code().to_string());
            }
            writer.write_cols(vec![
                Col::Str("run_id".into(), vec![p.run_id.to_string(); k]),
                Col::U32("precursor_id".into(), cid[start..end].to_vec()),
                Col::Str(
                    "modified_sequence".into(),
                    pform[start..end].iter_mut().map(std::mem::take).collect(),
                ),
                Col::I32("charge".into(), charge[start..end].to_vec()),
                Col::Str(
                    "target_decoy_label".into(),
                    label[start..end].iter_mut().map(std::mem::take).collect(),
                ),
                Col::Bool("entrapment_label".into(), entrap_c),
                Col::Bool("candidate_generated".into(), vec![true; k]),
                Col::Bool("traces_extracted".into(), f_traces.clone()),
                Col::Bool("peak_generated".into(), f_traces.clone()),
                Col::Bool("peak_selected".into(), f_traces),
                Col::Bool("variant_selected".into(), f_variant),
                Col::Bool("target_decoy_winner".into(), f_td_winner),
                Col::Bool("passed_precursor_fdr".into(), f_prec_fdr),
                Col::Bool("passed_peptide_fdr".into(), f_pep_fdr),
                Col::Bool("reported".into(), f_reported),
                Col::Str("rejection_reason".into(), reason_c),
            ])?;
            start = end;
            if start >= n {
                break;
            }
        }
        let rows = writer.close()?;
        let n_extracted = extracted.len() as u64;
        let n_competed = competed.len() as u64;
        let n_reported = *waterfall.get("REPORTED").unwrap_or(&0);
        let wf_map: BTreeMap<String, u64> =
            waterfall.iter().map(|(k, v)| (k.to_string(), *v)).collect();
        let metrics = json!({
            "run_id": p.run_id,
            "q_threshold": p.q_threshold,
            "q_unit": q_unit,
            "search_space": n,
            "extracted": n_extracted,
            "competed": n_competed,
            "reported": n_reported,
            "trace_recall": n_traced as f64 / (n.max(1) as f64),
            "waterfall": wf_map,
        });
        mumdia_io::json::write_json(&format!("{}.metrics.json", p.out), &metrics)?;
        Ok(rows)
    }

    fn assert_audit_matches_legacy(
        inputs: (&str, &str, &str, &str),
        tag: &str,
        q_threshold: f64,
        entrapment_substr: &str,
        pending_cap: usize,
    ) {
        let (lib, psms, comp, scored) = inputs;
        let out_new = tmp(&format!("{tag}_new.parquet"));
        let out_ref = tmp(&format!("{tag}_ref.parquet"));
        let rows_new = run_with_pending_cap(
            AuditParams {
                library_precursors: lib,
                psms,
                competed: comp,
                scored,
                out: &out_new,
                q_threshold,
                run_id: "byte_id_run",
                entrapment_substr,
            },
            pending_cap,
        )
        .unwrap();
        let rows_ref = legacy_audit_reference(AuditParams {
            library_precursors: lib,
            psms,
            competed: comp,
            scored,
            out: &out_ref,
            q_threshold,
            run_id: "byte_id_run",
            entrapment_substr,
        })
        .unwrap();
        assert_eq!(rows_new, rows_ref, "{tag}: row count");
        assert_eq!(
            std::fs::read(&out_new).unwrap(),
            std::fs::read(&out_ref).unwrap(),
            "{tag}: parquet bytes"
        );
        assert_eq!(
            std::fs::read(format!("{out_new}.metrics.json")).unwrap(),
            std::fs::read(format!("{out_ref}.metrics.json")).unwrap(),
            "{tag}: metrics json bytes"
        );
        let _ = std::fs::remove_file(&out_new);
        let _ = std::fs::remove_file(format!("{out_new}.metrics.json"));
        let _ = std::fs::remove_file(&out_ref);
        let _ = std::fs::remove_file(format!("{out_ref}.metrics.json"));
    }

    fn write_rich_lib(path: &str, n: usize, row_group_rows: Option<usize>) {
        let cids: Vec<u32> = (0..n as u32).collect();
        let pforms: Vec<String> = (0..n).map(|i| format!("SEQ{i}")).collect();
        let charges: Vec<i32> = (0..n).map(|i| 2 + (i % 3) as i32).collect();
        let labels: Vec<String> = (0..n)
            .map(|i| {
                if i % 5 == 4 {
                    "decoy".to_string()
                } else {
                    "target".to_string()
                }
            })
            .collect();
        let proteins: Vec<String> = (0..n)
            .map(|i| {
                if i % 7 == 0 {
                    "sp|Y|ALBU_HUMAN".to_string()
                } else {
                    "sp|X|EFTU_ECOLI".to_string()
                }
            })
            .collect();
        if let Some(rg) = row_group_rows {
            let mut w = TableWriter::new(path).with_row_group_rows(rg);
            let mut start = 0usize;
            while start < n {
                let end = (start + rg).min(n);
                w.write_cols(vec![
                    Col::U32("candidate_id".into(), cids[start..end].to_vec()),
                    Col::Str("peptidoform".into(), pforms[start..end].to_vec()),
                    Col::I32("charge".into(), charges[start..end].to_vec()),
                    Col::Str("label".into(), labels[start..end].to_vec()),
                    Col::Str("protein".into(), proteins[start..end].to_vec()),
                ])
                .unwrap();
                start = end;
            }
            w.close().unwrap();
        } else {
            write_table(
                path,
                vec![
                    Col::U32("candidate_id".into(), cids),
                    Col::Str("peptidoform".into(), pforms),
                    Col::I32("charge".into(), charges),
                    Col::Str("label".into(), labels),
                    Col::Str("protein".into(), proteins),
                ],
            )
            .unwrap();
        }
    }

    #[test]
    fn streaming_audit_is_byte_identical_to_legacy_table_writer() {
        let cases: [(usize, Option<usize>, &str); 6] = [
            (0, None, "bi_0"),
            (1, None, "bi_1"),
            (65_535, None, "bi_65535"),
            (65_536, None, "bi_65536"),
            (65_537, None, "bi_65537"),
            (80_000, Some(40_000), "bi_80000_rg40k"),
        ];
        for (n, rg, tag) in cases {
            let lib = tmp(&format!("{tag}_lib.parquet"));
            let psms = tmp(&format!("{tag}_psms.parquet"));
            let comp = tmp(&format!("{tag}_comp.parquet"));
            let scored_modern = tmp(&format!("{tag}_scored_mod.parquet"));
            let scored_legacy = tmp(&format!("{tag}_scored_leg.parquet"));
            write_rich_lib(&lib, n, rg);
            if rg == Some(40_000) {
                assert_eq!(
                    TableFile::open(&lib).unwrap().row_group_rows(),
                    vec![40_000, 40_000]
                );
            }
            let mut ext: Vec<u32> = (0..n as u32).filter(|c| c % 2 == 0).collect();
            // Include foreign IDs (exercises empty-library foreign handling too).
            ext.push(n as u32 + 10);
            ext.push(n as u32 + 11);
            write_cid_only(&psms, &ext);
            let cmp_ids: Vec<u32> = (0..n as u32).filter(|c| c % 4 == 0).collect();
            write_cid_only(&comp, &cmp_ids);

            let scored_ids: Vec<u32> = (0..n as u32).filter(|c| c % 8 == 0).collect();
            let s_labels: Vec<String> = scored_ids
                .iter()
                .map(|c| {
                    if c % 5 == 4 {
                        "decoy".to_string()
                    } else {
                        "target".to_string()
                    }
                })
                .collect();
            let s_base: Vec<u32> = scored_ids.iter().map(|c| c / 16).collect();
            let s_prec_q: Vec<Option<f64>> = scored_ids
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    if i % 11 == 0 {
                        None
                    } else if c % 3 == 0 {
                        Some(0.001)
                    } else {
                        Some(0.5)
                    }
                })
                .collect();
            let s_pep_q: Vec<Option<f64>> = scored_ids
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    if i % 13 == 0 {
                        None
                    } else if c % 16 == 0 {
                        Some(0.001)
                    } else {
                        Some(1.0)
                    }
                })
                .collect();
            write_table(
                &scored_modern,
                vec![
                    Col::U32("candidate_id".into(), scored_ids.clone()),
                    Col::Str("label".into(), s_labels),
                    Col::U32("base_peptide_id".into(), s_base),
                    Col::OptF64("precursor_q".into(), s_prec_q.clone()),
                    Col::OptF64("peptide_q_value".into(), s_pep_q),
                ],
            )
            .unwrap();
            write_table(
                &scored_legacy,
                vec![
                    Col::U32("candidate_id".into(), scored_ids),
                    Col::OptF64("q_value".into(), s_prec_q),
                ],
            )
            .unwrap();

            assert_audit_matches_legacy(
                (&lib, &psms, &comp, &scored_modern),
                &format!("{tag}_mod_ent"),
                0.01,
                "_HUMAN",
                PENDING_TARGET_CAP,
            );
            assert_audit_matches_legacy(
                (&lib, &psms, &comp, &scored_modern),
                &format!("{tag}_mod_noent"),
                0.01,
                "",
                PENDING_TARGET_CAP,
            );
            assert_audit_matches_legacy(
                (&lib, &psms, &comp, &scored_legacy),
                &format!("{tag}_leg_ent"),
                0.01,
                "_HUMAN",
                PENDING_TARGET_CAP,
            );
            assert_audit_matches_legacy(
                (&lib, &psms, &comp, &scored_legacy),
                &format!("{tag}_leg_noent"),
                0.01,
                "",
                PENDING_TARGET_CAP,
            );
            for f in [&lib, &psms, &comp, &scored_modern, &scored_legacy] {
                let _ = std::fs::remove_file(f);
            }
        }
    }

    #[test]
    fn duplicate_scored_cids_and_pending_spill_match_last_row_wins() {
        let lib = tmp("dup_lib.parquet");
        let psms = tmp("dup_psms.parquet");
        let comp = tmp("dup_comp.parquet");
        let scored = tmp("dup_scored.parquet");
        let lib_cids = [1u32, 2, 3, 4, 5, 6, 7];
        let lib_labels = [
            "target", "target", "target", "decoy", "target", "target", "target",
        ];
        write_lib(&lib, &lib_cids, &lib_labels);
        write_cid_only(&psms, &[1, 1, 2, 3, 4, 5, 6, 7, 99, 99]);
        write_cid_only(&comp, &[1, 2, 2, 3, 4, 5, 6, 7, 99]);
        write_table(
            &scored,
            vec![
                Col::U32(
                    "candidate_id".into(),
                    vec![1, 1, 2, 2, 3, 3, 5, 6, 99, 4, 7],
                ),
                Col::Str(
                    "label".into(),
                    vec![
                        "target", "target", "target", "decoy", "decoy", "target", "target",
                        "target", "target", "decoy", "target",
                    ]
                    .into_iter()
                    .map(String::from)
                    .collect(),
                ),
                Col::U32(
                    "base_peptide_id".into(),
                    vec![10, 10, 20, 20, 30, 30, 30, 40, 40, 50, 60],
                ),
                Col::OptF64(
                    "precursor_q".into(),
                    vec![
                        Some(0.001),
                        Some(0.5),
                        Some(0.001),
                        Some(0.001),
                        Some(0.001),
                        Some(0.001),
                        Some(0.001),
                        Some(0.001),
                        Some(0.5),
                        Some(0.001),
                        None,
                    ],
                ),
                Col::OptF64(
                    "peptide_q_value".into(),
                    vec![
                        Some(0.001),
                        Some(1.0),
                        Some(0.001),
                        Some(0.5),
                        Some(0.5),
                        Some(1.0),
                        Some(0.001),
                        Some(1.0),
                        Some(0.001),
                        None,
                        Some(0.001),
                    ],
                ),
            ],
        )
        .unwrap();

        for (ti, &thresh) in [0.01f64, 1.0, 1.5, f64::NAN, f64::INFINITY]
            .iter()
            .enumerate()
        {
            for cap in [usize::MAX, 1, 0] {
                assert_audit_matches_legacy(
                    (&lib, &psms, &comp, &scored),
                    &format!("dup_t{ti}_c{cap}"),
                    thresh,
                    "",
                    cap,
                );
            }
        }
        for f in [&lib, &psms, &comp, &scored] {
            let _ = std::fs::remove_file(f);
        }
    }

    #[test]
    fn sparse_candidate_ids_and_odd_dense_boundary_do_not_overallocate_or_alias() {
        let sp_lib = tmp("sp_lib.parquet");
        let sp_psms = tmp("sp_psms.parquet");
        let sp_comp = tmp("sp_comp.parquet");
        let sp_scored = tmp("sp_scored.parquet");
        let sp_cids = [0u32, 10_000_000, u32::MAX];
        write_lib(&sp_lib, &sp_cids, &["target", "decoy", "target"]);
        let sp_lib_t = TableFile::open(&sp_lib).unwrap();
        let sp_flags = CandidateFlags::new_for_library(&sp_lib_t).unwrap();
        match &sp_flags {
            CandidateFlags::Sparse(map) => assert_eq!(map.capacity(), 0),
            CandidateFlags::Dense { .. } => panic!("expected Sparse flags for sparse IDs"),
        }
        assert!(std::mem::size_of_val(&sp_flags) < 1024);
        write_cid_only(&sp_psms, &[0, 10_000_000, u32::MAX, 42]);
        write_cid_only(&sp_comp, &[0, u32::MAX]);
        write_table(
            &sp_scored,
            vec![
                Col::U32("candidate_id".into(), vec![0, u32::MAX]),
                Col::Str("label".into(), vec!["target".into(), "target".into()]),
                Col::U32("base_peptide_id".into(), vec![1, 2]),
                Col::F64("precursor_q".into(), vec![0.001, 0.5]),
                Col::F64("peptide_q_value".into(), vec![0.001, 0.001]),
            ],
        )
        .unwrap();
        assert_audit_matches_legacy(
            (&sp_lib, &sp_psms, &sp_comp, &sp_scored),
            "sparse_bi",
            0.01,
            "",
            PENDING_TARGET_CAP,
        );

        let odd_lib = tmp("odd_lib.parquet");
        let odd_psms = tmp("odd_psms.parquet");
        let odd_comp = tmp("odd_comp.parquet");
        let odd_scored = tmp("odd_scored.parquet");
        write_lib(&odd_lib, &[0, 2, 4, 6], &["target"; 4]);
        write_cid_only(&odd_psms, &[0, 2, 4, 6, 7]);
        write_cid_only(&odd_comp, &[0, 6]);
        write_table(
            &odd_scored,
            vec![
                Col::U32("candidate_id".into(), vec![0, 6]),
                Col::F64("precursor_q".into(), vec![0.001, 0.001]),
            ],
        )
        .unwrap();
        let odd_lib_t = TableFile::open(&odd_lib).unwrap();
        let mut odd_flags = CandidateFlags::new_for_library(&odd_lib_t).unwrap();
        match &odd_flags {
            CandidateFlags::Dense { packed, dense_len } => {
                assert_eq!(*dense_len, 7);
                assert_eq!(packed.len(), 4);
                assert_eq!(packed.capacity(), 4);
            }
            CandidateFlags::Sparse(_) => panic!("expected Dense flags for odd dense range"),
        }
        let odd_psms_t = TableFile::open(&odd_psms).unwrap();
        let n_ext = scan_cid_flag(&odd_psms_t, BIT_EXTRACTED, &mut odd_flags).unwrap();
        assert_eq!(n_ext, 5);
        assert!(!odd_flags.tracks(7));
        assert_eq!(odd_flags.get(7), 0);
        assert_eq!(odd_flags.get(6), BIT_EXTRACTED);
        assert_audit_matches_legacy(
            (&odd_lib, &odd_psms, &odd_comp, &odd_scored),
            "odd_bi",
            0.01,
            "",
            PENDING_TARGET_CAP,
        );

        for f in [
            &sp_lib,
            &sp_psms,
            &sp_comp,
            &sp_scored,
            &odd_lib,
            &odd_psms,
            &odd_comp,
            &odd_scored,
        ] {
            let _ = std::fs::remove_file(f);
        }
    }

    #[test]
    fn candidate_flags_memory_bound_for_large_dense_range() {
        let f_even = CandidateFlags::new_dense(1_000_000);
        match f_even {
            CandidateFlags::Dense { packed, dense_len } => {
                assert_eq!(dense_len, 1_000_000);
                assert_eq!(packed.len(), 500_000);
                assert_eq!(packed.capacity(), 500_000);
            }
            CandidateFlags::Sparse(_) => panic!("expected Dense flags"),
        }
        let f_odd = CandidateFlags::new_dense(1_000_001);
        match f_odd {
            CandidateFlags::Dense { packed, dense_len } => {
                assert_eq!(dense_len, 1_000_001);
                assert_eq!(packed.len(), 500_001);
                assert_eq!(packed.capacity(), 500_001);
            }
            CandidateFlags::Sparse(_) => panic!("expected Dense flags"),
        }

        let mut set = BaseIdSet::new();
        let mut dense_cap = None;
        let inserted = [0u32, 1, 63, 64, 127, 1_024];
        for id in inserted {
            set.insert(id, &mut dense_cap, || Some(1_024));
        }
        assert!(set.promote_to_dense(1_024));
        match &set {
            BaseIdSet::Dense { bits, overflow } => {
                assert_eq!(bits.len(), 17);
                assert!(overflow.is_empty());
            }
            BaseIdSet::Sparse(_) => panic!("expected Dense BaseIdSet after promotion"),
        }
        for id in inserted {
            assert!(set.contains(id), "missing promoted id {id}");
        }
        for absent in [2u32, 62, 65, 126, 128, 1_023, 1_025, u32::MAX] {
            assert!(!set.contains(absent), "unexpected id {absent}");
        }
        set.insert(1_023, &mut dense_cap, || Some(1_024));
        set.insert(2_000, &mut dense_cap, || Some(1_024));
        assert!(set.contains(1_023));
        assert!(set.contains(2_000));
        assert!(!set.contains(1_022));
        assert!(!set.contains(2_001));

        let mut too_wide = BaseIdSet::new();
        assert!(!too_wide.promote_to_dense(BASE_SET_MAX_DENSE_ID + 1));
        assert!(matches!(too_wide, BaseIdSet::Sparse(_)));
    }

    #[test]
    fn null_in_required_columns_is_refused_streaming() {
        let base_lib = tmp("null_base_lib.parquet");
        let base_psms = tmp("null_base_psms.parquet");
        let base_comp = tmp("null_base_comp.parquet");
        let base_scored = tmp("null_base_scored.parquet");
        let out = tmp("null_out.parquet");
        write_lib(&base_lib, &[1, 2], &["target", "decoy"]);
        write_cid_only(&base_psms, &[1, 2]);
        write_cid_only(&base_comp, &[1, 2]);
        write_table(
            &base_scored,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::Str("label".into(), vec!["target".into(), "decoy".into()]),
                Col::U32("base_peptide_id".into(), vec![10, 20]),
                Col::F64("precursor_q".into(), vec![0.001, 0.001]),
                Col::F64("peptide_q_value".into(), vec![0.001, 0.001]),
            ],
        )
        .unwrap();

        let call = |lib: &str, psms: &str, comp: &str, scored: &str, entrap: &str| {
            run(AuditParams {
                library_precursors: lib,
                psms,
                competed: comp,
                scored,
                out: &out,
                q_threshold: 0.01,
                run_id: "t",
                entrapment_substr: entrap,
            })
        };

        // 1. lib.peptidoform NULL
        let lib_pf = tmp("null_lib_pf.parquet");
        write_table(
            &lib_pf,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::OptStr("peptidoform".into(), vec![Some("A".into()), None]),
                Col::I32("charge".into(), vec![2, 2]),
                Col::Str("label".into(), vec!["target".into(), "target".into()]),
            ],
        )
        .unwrap();
        assert!(call(&lib_pf, &base_psms, &base_comp, &base_scored, "").is_err());

        // 2. lib.label NULL (repeated values trigger Parquet dictionary encoding)
        let lib_lbl = tmp("null_lib_lbl.parquet");
        let mut lbl_vals: Vec<Option<String>> = vec![Some("target".into()); 64];
        lbl_vals.push(None);
        let n_lbl = lbl_vals.len();
        write_table(
            &lib_lbl,
            vec![
                Col::U32("candidate_id".into(), (0..n_lbl as u32).collect()),
                Col::Str("peptidoform".into(), vec!["A".into(); n_lbl]),
                Col::I32("charge".into(), vec![2; n_lbl]),
                Col::OptStr("label".into(), lbl_vals),
            ],
        )
        .unwrap();
        assert!(call(&lib_lbl, &base_psms, &base_comp, &base_scored, "").is_err());

        // 3. lib.protein NULL: refused when entrapment_substr is non-empty, allowed when empty
        let lib_prot = tmp("null_lib_prot.parquet");
        write_table(
            &lib_prot,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::Str("peptidoform".into(), vec!["A".into(), "B".into()]),
                Col::I32("charge".into(), vec![2, 2]),
                Col::Str("label".into(), vec!["target".into(), "decoy".into()]),
                Col::OptStr("protein".into(), vec![Some("sp|X|ECOLI".into()), None]),
            ],
        )
        .unwrap();
        assert!(call(&lib_prot, &base_psms, &base_comp, &base_scored, "_HUMAN").is_err());
        assert!(call(&lib_prot, &base_psms, &base_comp, &base_scored, "").is_ok());

        // 4. psms.candidate_id NULL
        let psms_null = tmp("null_psms_cid.parquet");
        let cid_schema = Arc::new(Schema::new(vec![Field::new(
            "candidate_id",
            DataType::UInt32,
            true,
        )]));
        let cid_batch = RecordBatch::try_new(
            Arc::clone(&cid_schema),
            vec![Arc::new(UInt32Array::from(vec![Some(1), None])) as ArrayRef],
        )
        .unwrap();
        let mut w = BatchWriter::new(&psms_null, cid_schema).unwrap();
        w.write(&cid_batch).unwrap();
        w.close().unwrap();
        assert!(call(&base_lib, &psms_null, &base_comp, &base_scored, "").is_err());

        // 5. scored.label NULL
        let scored_lbl = tmp("null_scored_lbl.parquet");
        write_table(
            &scored_lbl,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::OptStr("label".into(), vec![Some("target".into()), None]),
                Col::U32("base_peptide_id".into(), vec![10, 20]),
                Col::F64("precursor_q".into(), vec![0.001, 0.001]),
                Col::F64("peptide_q_value".into(), vec![0.001, 0.001]),
            ],
        )
        .unwrap();
        assert!(call(&base_lib, &base_psms, &base_comp, &scored_lbl, "").is_err());

        // 6. scored.base_peptide_id NULL
        let scored_base = tmp("null_scored_base.parquet");
        let sb_schema = Arc::new(Schema::new(vec![
            Field::new("candidate_id", DataType::UInt32, false),
            Field::new("label", DataType::Utf8, false),
            Field::new("base_peptide_id", DataType::UInt32, true),
            Field::new("precursor_q", DataType::Float64, false),
            Field::new("peptide_q_value", DataType::Float64, false),
        ]));
        let sb_batch = RecordBatch::try_new(
            Arc::clone(&sb_schema),
            vec![
                Arc::new(UInt32Array::from(vec![1u32, 2])) as ArrayRef,
                Arc::new(StringArray::from(vec!["target", "decoy"])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![Some(10u32), None])) as ArrayRef,
                Arc::new(Float64Array::from(vec![0.001, 0.001])) as ArrayRef,
                Arc::new(Float64Array::from(vec![0.001, 0.001])) as ArrayRef,
            ],
        )
        .unwrap();
        let mut w = BatchWriter::new(&scored_base, sb_schema).unwrap();
        w.write(&sb_batch).unwrap();
        w.close().unwrap();
        assert!(call(&base_lib, &base_psms, &base_comp, &scored_base, "").is_err());

        // 7. scored.source NULL
        let scored_src = tmp("null_scored_src.parquet");
        let ss_schema = Arc::new(Schema::new(vec![
            Field::new("candidate_id", DataType::UInt32, false),
            Field::new("source", DataType::UInt32, true),
            Field::new("precursor_q", DataType::Float64, false),
        ]));
        let ss_batch = RecordBatch::try_new(
            Arc::clone(&ss_schema),
            vec![
                Arc::new(UInt32Array::from(vec![1u32, 2])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![Some(0u32), None])) as ArrayRef,
                Arc::new(Float64Array::from(vec![0.001, 0.001])) as ArrayRef,
            ],
        )
        .unwrap();
        let mut w = BatchWriter::new(&scored_src, ss_schema).unwrap();
        w.write(&ss_batch).unwrap();
        w.close().unwrap();
        assert!(call(&base_lib, &base_psms, &base_comp, &scored_src, "").is_err());

        for f in [
            &base_lib,
            &base_psms,
            &base_comp,
            &base_scored,
            &lib_pf,
            &lib_lbl,
            &lib_prot,
            &psms_null,
            &scored_lbl,
            &scored_base,
            &scored_src,
            &out,
        ] {
            let _ = std::fs::remove_file(f);
        }
        let _ = std::fs::remove_file(format!("{out}.metrics.json"));
    }

    #[test]
    fn multi_band_overlapping_audit_matches_pooled_bytes_and_dedups_foreign() {
        let n = 200u32;
        let lib = tmp("mb_lib.parquet");
        let p0 = tmp("mb_psms0.parquet");
        let p1 = tmp("mb_psms1.parquet");
        let pp = tmp("mb_psms_pool.parquet");
        let c0 = tmp("mb_comp0.parquet");
        let c1 = tmp("mb_comp1.parquet");
        let cp = tmp("mb_comp_pool.parquet");
        let scored = tmp("mb_scored.parquet");
        let out_pool = tmp("mb_audit_pool.parquet");
        let out_multi = tmp("mb_audit_multi.parquet");

        let cids: Vec<u32> = (0..n).collect();
        let labels: Vec<&str> = cids
            .iter()
            .map(|c| if c % 2 == 1 { "decoy" } else { "target" })
            .collect();
        write_lib(&lib, &cids, &labels);

        let mut ext0: Vec<u32> = (0..120).collect();
        ext0.extend([999, 1000]);
        let mut ext1: Vec<u32> = (80..200).collect();
        ext1.extend([999, 1001]);
        let mut ext_pool: Vec<u32> = (0..200).collect();
        ext_pool.extend([999, 1000, 1001]);
        write_cid_only(&p0, &ext0);
        write_cid_only(&p1, &ext1);
        write_cid_only(&pp, &ext_pool);

        let mut comp0: Vec<u32> = (0..100).filter(|c| c % 2 == 0).collect();
        comp0.push(999);
        let mut comp1: Vec<u32> = (80..180).filter(|c| c % 2 == 0).collect();
        comp1.extend([999, 1002]);
        let mut comp_pool: Vec<u32> = (0..180).filter(|c| c % 2 == 0).collect();
        comp_pool.extend([999, 1002]);
        write_cid_only(&c0, &comp0);
        write_cid_only(&c1, &comp1);
        write_cid_only(&cp, &comp_pool);

        let sc_ids: Vec<u32> = (0..180).filter(|c| c % 4 == 0).collect();
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), sc_ids.clone()),
                Col::F64(
                    "precursor_q".into(),
                    sc_ids
                        .iter()
                        .map(|c| if c % 8 == 0 { 0.001 } else { 0.5 })
                        .collect(),
                ),
            ],
        )
        .unwrap();

        let r_pool = run(AuditParams {
            library_precursors: &lib,
            psms: &pp,
            competed: &cp,
            scored: &scored,
            out: &out_pool,
            q_threshold: 0.01,
            run_id: "mb",
            entrapment_substr: "",
        })
        .unwrap();
        let r_multi = run_multi(AuditMultiParams {
            library_precursors: &lib,
            psms: &[p0.as_str(), p1.as_str()],
            competed: &[c0.as_str(), c1.as_str()],
            scored: &scored,
            out: &out_multi,
            q_threshold: 0.01,
            run_id: "mb",
            entrapment_substr: "",
        })
        .unwrap();
        assert_eq!(r_multi, r_pool);
        assert_eq!(
            std::fs::read(&out_multi).unwrap(),
            std::fs::read(&out_pool).unwrap()
        );
        let mp = std::fs::read(format!("{out_pool}.metrics.json")).unwrap();
        let mm = std::fs::read(format!("{out_multi}.metrics.json")).unwrap();
        assert_eq!(mm, mp);
        let metrics: serde_json::Value = serde_json::from_slice(&mm).unwrap();
        assert_eq!(metrics["extracted"], json!(203));
        assert_eq!(metrics["competed"], json!(92));

        for f in [
            &lib, &p0, &p1, &pp, &c0, &c1, &cp, &scored, &out_pool, &out_multi,
        ] {
            let _ = std::fs::remove_file(f);
        }
        let _ = std::fs::remove_file(format!("{out_pool}.metrics.json"));
        let _ = std::fs::remove_file(format!("{out_multi}.metrics.json"));
    }
}
