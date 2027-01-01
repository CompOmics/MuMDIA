//! Compete step `mumdia compete` (docs/11_compete_rescore_fdr.md): within each
//! competition group keep only the best-scoring candidate before target-decoy
//! counting, so multiple plausible candidates for one elution peak cannot inflate
//! discoveries. The default groups by peptidoform, charge, label and peak rank, so a
//! precursor competes only against its own alternative peaks and a target never against
//! its decoy; the grouping is configurable (`compete.group_by`).

#[cfg(test)]
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, Result};
use arrow::array::{
    Array, ArrayRef, Float32Array, Float64Array, Int32Array, StringArray, UInt32Array,
};
use arrow::compute::take;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use mumdia_core::config::{CompeteConfig, CompeteGroupBy, CompetitionMode};
use mumdia_core::rejection::RejectionReason;
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{
    publish_copy_of, require_no_nulls, write_table, BatchWriter, Col, FileCopy, TableFile,
    WriteOptions,
};
use serde_json::json;
use tracing::{info, warn};

use crate::stages::features::{feature_storage_type, FeatureSchema};

/// Competition group key: `(base-or-peptidoform id, label code, bucket, peak rank)`.
/// Kept for test reference comparisons against the compact/wide entry buffers.
#[cfg(test)]
type GroupKey = (u32, u8, i64, i32);

/// Rows per streamed batch of a single key column.
const KEY_BATCH_ROWS: usize = 1 << 16;

const SLOT_EMPTY: u32 = u32::MAX;

enum ArenaOffs {
    U32(Vec<u32>),
    U64(Vec<u64>),
}

impl ArenaOffs {
    fn with_capacity(cap: usize) -> Self {
        let mut v = Vec::with_capacity(cap.saturating_add(1));
        v.push(0);
        Self::U32(v)
    }

    #[inline]
    fn range(&self, id: u32) -> std::ops::Range<usize> {
        let i = id as usize;
        match self {
            Self::U32(v) => v[i] as usize..v[i + 1] as usize,
            Self::U64(v) => v[i] as usize..v[i + 1] as usize,
        }
    }

    #[inline]
    fn push_end(&mut self, new_len: usize) {
        match self {
            Self::U32(v) => {
                if let Ok(end) = u32::try_from(new_len) {
                    v.push(end);
                } else {
                    let mut wide: Vec<u64> = v.iter().map(|&x| u64::from(x)).collect();
                    wide.push(new_len as u64);
                    *self = Self::U64(wide);
                }
            }
            Self::U64(v) => v.push(new_len as u64),
        }
    }
}

/// Non-cryptographic SplitMix64-finalized byte hash (identical mixing to `FastIntHasher`).
#[inline]
fn hash_bytes_32(s: &[u8]) -> u32 {
    use std::hash::Hasher;
    let mut h = crate::stages::quant_pattern::FastIntHasher::default();
    h.write(s);
    let x = h.finish();
    (x ^ (x >> 32)) as u32
}

struct PformInterner {
    bytes: Vec<u8>,
    offs: ArenaOffs,
    hashes: Vec<u32>,
    /// Power-of-two open-addressed table storing `id` or `SLOT_EMPTY`.
    slots: Vec<u32>,
    count: u32,
}

impl PformInterner {
    fn for_rows(nrows: usize) -> Self {
        let slot_cap = ((nrows as u64).saturating_mul(10) / 7)
            .clamp(16, 1 << 25)
            .next_power_of_two() as usize;
        let est_distinct = nrows.min(1 << 22);
        Self {
            bytes: Vec::with_capacity(nrows.saturating_mul(16).min(64 * 1024 * 1024)),
            offs: ArenaOffs::with_capacity(est_distinct),
            hashes: Vec::with_capacity(est_distinct),
            slots: vec![SLOT_EMPTY; slot_cap],
            count: 0,
        }
    }

    fn grow_slots(&mut self) {
        let new_cap = self
            .slots
            .len()
            .checked_mul(2)
            .expect("interner slot table overflow");
        let mut new_slots = vec![SLOT_EMPTY; new_cap];
        let mask = new_cap - 1;
        for (id, &h) in self.hashes.iter().enumerate() {
            let mut idx = (h as usize) & mask;
            while new_slots[idx] != SLOT_EMPTY {
                idx = (idx + 1) & mask;
            }
            new_slots[idx] = id as u32;
        }
        self.slots = new_slots;
    }

    fn intern(&mut self, s: &[u8]) -> Result<u32> {
        if (self.count as usize).saturating_mul(10) >= self.slots.len().saturating_mul(7) {
            self.grow_slots();
        }
        let h = hash_bytes_32(s);
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let cur = self.slots[idx];
            if cur == SLOT_EMPTY {
                if self.count == SLOT_EMPTY {
                    anyhow::bail!("compete: distinct peptidoform count exceeds u32::MAX - 1");
                }
                let id = self.count;
                self.bytes.extend_from_slice(s);
                self.offs.push_end(self.bytes.len());
                self.hashes.push(h);
                self.slots[idx] = id;
                self.count += 1;
                return Ok(id);
            }
            if self.hashes[cur as usize] == h && &self.bytes[self.offs.range(cur)] == s {
                return Ok(cur);
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// 16 B exact (align 4): 4 + 1 + (1 pad) + 2 + 4 + 4 = 16 B.
/// `Ord` field order `(id, label, charge, peak_rank, row)` matches `(GroupKey, row)`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CompactEntry {
    id: u32,
    label: u8,
    charge: i16,
    peak_rank: i32,
    row: u32,
}

/// 24 B exact (repr(Rust) packs `i64` first, zero wasted trailing padding beyond 3 B).
/// `Ord` compares in declaration order `(id, label, bucket, peak_rank, row)`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct WideEntry {
    id: u32,
    label: u8,
    bucket: i64,
    peak_rank: i32,
    row: u32,
}

enum EntryBuf {
    Compact(Vec<CompactEntry>),
    Wide(Vec<WideEntry>),
}

impl EntryBuf {
    fn push_pform_charge(&mut self, id: u32, label: u8, c64: i64, peak_rank: i32, row: u32) {
        let promote = match self {
            EntryBuf::Compact(v) => match i16::try_from(c64) {
                Ok(c16) => {
                    v.push(CompactEntry {
                        id,
                        label,
                        charge: c16,
                        peak_rank,
                        row,
                    });
                    return;
                }
                Err(_) => true,
            },
            EntryBuf::Wide(v) => {
                v.push(WideEntry {
                    id,
                    label,
                    bucket: c64,
                    peak_rank,
                    row,
                });
                return;
            }
        };
        if promote {
            let old = std::mem::replace(self, EntryBuf::Wide(Vec::new()));
            if let EntryBuf::Compact(v) = old {
                let mut wide = Vec::with_capacity(v.len().saturating_add(1));
                wide.extend(v.into_iter().map(|e| WideEntry {
                    id: e.id,
                    label: e.label,
                    bucket: i64::from(e.charge),
                    peak_rank: e.peak_rank,
                    row: e.row,
                }));
                wide.push(WideEntry {
                    id,
                    label,
                    bucket: c64,
                    peak_rank,
                    row,
                });
                *self = EntryBuf::Wide(wide);
            }
        }
    }

    fn sort_parallel(&mut self) {
        match self {
            EntryBuf::Compact(v) => rayon::slice::ParallelSliceMut::par_sort_unstable(&mut v[..]),
            EntryBuf::Wide(v) => rayon::slice::ParallelSliceMut::par_sort_unstable(&mut v[..]),
        }
    }

    fn all_keys_distinct(&self) -> bool {
        match self {
            EntryBuf::Compact(v) => v.windows(2).all(|w| {
                (w[0].id, w[0].label, w[0].charge, w[0].peak_rank)
                    != (w[1].id, w[1].label, w[1].charge, w[1].peak_rank)
            }),
            EntryBuf::Wide(v) => v.windows(2).all(|w| {
                (w[0].id, w[0].label, w[0].bucket, w[0].peak_rank)
                    != (w[1].id, w[1].label, w[1].bucket, w[1].peak_rank)
            }),
        }
    }
}

enum KeptRows {
    All(usize),
    Bits {
        n: usize,
        words: Vec<u64>,
        kept_count: usize,
    },
}

impl KeptRows {
    fn new_empty(n: usize) -> Self {
        Self::Bits {
            n,
            words: vec![0u64; n.div_ceil(64)],
            kept_count: 0,
        }
    }

    #[inline]
    fn mark_keep(&mut self, r: usize) {
        if let Self::Bits {
            n,
            words,
            kept_count,
        } = self
        {
            debug_assert!(r < *n);
            let wi = r >> 6;
            let bit = 1u64 << (r & 63);
            if (words[wi] & bit) == 0 {
                words[wi] |= bit;
                *kept_count += 1;
            }
        }
    }

    /// These rows less the first member of every pair in `losers`.
    fn without(self, losers: &[(usize, usize)]) -> Self {
        if losers.is_empty() {
            return self;
        }
        let n = match &self {
            Self::All(n) | Self::Bits { n, .. } => *n,
        };
        let mut lost = Self::new_empty(n);
        for &(r, _) in losers {
            lost.mark_keep(r);
        }
        let mut out = Self::new_empty(n);
        for r in (0..n).filter(|&r| self.is_kept(r) && !lost.is_kept(r)) {
            out.mark_keep(r);
        }
        out
    }

    #[inline]
    fn is_kept(&self, r: usize) -> bool {
        match self {
            Self::All(n) => r < *n,
            Self::Bits { n, words, .. } => r < *n && ((words[r >> 6] >> (r & 63)) & 1) == 1,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::All(n) => *n,
            Self::Bits { kept_count, .. } => *kept_count,
        }
    }

    fn count_range(&self, start: usize, end: usize) -> usize {
        match self {
            Self::All(n) => end.min(*n).saturating_sub(start),
            Self::Bits { n, words, .. } => {
                let hi = end.min(*n);
                if start >= hi {
                    return 0;
                }
                let w0 = start >> 6;
                let w1 = (hi - 1) >> 6;
                let lo_mask = !0u64 << (start & 63);
                let hi_rem = hi & 63;
                let hi_mask = if hi_rem == 0 {
                    !0u64
                } else {
                    (1u64 << hi_rem) - 1
                };
                if w0 == w1 {
                    (words[w0] & lo_mask & hi_mask).count_ones() as usize
                } else {
                    let mut c = (words[w0] & lo_mask).count_ones() as usize;
                    for &w in &words[(w0 + 1)..w1] {
                        c += w.count_ones() as usize;
                    }
                    c + (words[w1] & hi_mask).count_ones() as usize
                }
            }
        }
    }

    #[cfg(test)]
    fn to_vec(&self) -> Vec<usize> {
        match self {
            Self::All(n) => (0..*n).collect(),
            Self::Bits {
                n,
                words,
                kept_count,
            } => {
                let mut out = Vec::with_capacity(*kept_count);
                for (wi, &word) in words.iter().enumerate() {
                    let mut w = word;
                    while w != 0 {
                        let tz = w.trailing_zeros() as usize;
                        let r = (wi << 6) + tz;
                        if r < *n {
                            out.push(r);
                        }
                        w &= w - 1;
                    }
                }
                out
            }
        }
    }

    #[cfg(test)]
    fn from_sorted(n: usize, keep: &[usize]) -> Self {
        let mut kr = Self::new_empty(n);
        for &r in keep {
            kr.mark_keep(r);
        }
        kr
    }
}

pub struct CompeteParams<'a> {
    pub features: &'a str,
    pub out: &'a str,
    pub cfg: &'a CompeteConfig,
    /// The features table's content hash, when the caller already has it (the features
    /// stage's own report hash, from `features::run_hashed`). It is used only when the
    /// competed table is published as the features file's own bytes, which then have
    /// exactly that hash; otherwise, or when `None`, the output is hashed.
    pub features_hash: Option<&'a str>,
}

pub fn run(p: CompeteParams) -> Result<u64> {
    run_hashed(p).map(|w| w.rows)
}

/// [`run`], returning the output's row count and the content hash its report records, so
/// an orchestrator can record the artifact without reading and hashing it again.
pub fn run_hashed(p: CompeteParams) -> Result<Written> {
    run_with_hash(p, true)
}

pub(crate) fn run_with_hash(p: CompeteParams, hash_outputs: bool) -> Result<Written> {
    let t0 = Instant::now();
    // `--out` must not be one of this stage's own inputs: every input is read
    // before the output is published, so writing over one replaces it and exits 0
    // (docs/31 F6). The shared guard existed and was wired into two stages.
    mumdia_io::refuse_output_over_input(p.out, &[("--features", p.features)])?;
    let t = TableFile::open(p.features)?;
    let n = t.nrows;
    if n > u32::MAX as usize {
        anyhow::bail!("compete: {n} rows exceeds u32 row index");
    }
    let audit = p.cfg.emit_competition_audit;
    let schema = FeatureSchema::read(p.features)?;
    let feat_names = &schema.feature_columns;
    let synth_peak_rank = !t.has_column("peak_rank");
    let by_pform_charge = matches!(p.cfg.group_by, CompeteGroupBy::PeptidoformCharge);
    if by_pform_charge {
        let charge_ok = t.schema.index_of("charge").ok().is_some_and(|i| {
            matches!(
                t.schema.field(i).data_type(),
                DataType::Float32 | DataType::Float64
            )
        });
        if !charge_ok {
            return Err(anyhow!(
                "compete group_by=peptidoform_charge requires a 'charge' feature column"
            ));
        }
    }

    let (keys_ms, resolve_ms, keep, removed, removed_count, prelim) = if matches!(
        p.cfg.mode,
        CompetitionMode::None
    ) {
        competed_schema(&t, feat_names, synth_peak_rank)?;
        (
            t0.elapsed().as_millis(),
            0u128,
            KeptRows::All(n),
            Vec::new(),
            0usize,
            None,
        )
    } else {
        let mut proj: Vec<&str> = match p.cfg.group_by {
            CompeteGroupBy::BasePeptide => vec!["label", "base_peptide_id"],
            CompeteGroupBy::Apex => vec!["label", "base_peptide_id", "apex_rt"],
            CompeteGroupBy::PeptidoformCharge => vec!["label", "peptidoform", "charge"],
        };
        if !synth_peak_rank {
            proj.push("peak_rank");
        }
        let mut interner = if by_pform_charge {
            Some(PformInterner::for_rows(n))
        } else {
            None
        };
        let mut entries = match p.cfg.group_by {
            CompeteGroupBy::Apex => EntryBuf::Wide(Vec::with_capacity(n)),
            CompeteGroupBy::BasePeptide | CompeteGroupBy::PeptidoformCharge => {
                EntryBuf::Compact(Vec::with_capacity(n))
            }
        };
        let mut row_offset = 0usize;
        t.for_each_batch(Some(&proj), KEY_BATCH_ROWS, |b| {
                let b_schema = b.schema();
                let lbl_arr = b
                    .column(b_schema.index_of("label")?)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| anyhow!("compete: column 'label' is not utf8"))?;
                require_no_nulls(lbl_arr, "label", t.path(), row_offset)?;
                let pk_arr = if synth_peak_rank {
                    None
                } else {
                    let a = b
                        .column(b_schema.index_of("peak_rank")?)
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .ok_or_else(|| anyhow!("compete: column 'peak_rank' is not i32"))?;
                    require_no_nulls(a, "peak_rank", t.path(), row_offset)?;
                    Some(a)
                };
                match p.cfg.group_by {
                    CompeteGroupBy::BasePeptide => {
                        let base_arr = b
                            .column(b_schema.index_of("base_peptide_id")?)
                            .as_any()
                            .downcast_ref::<UInt32Array>()
                            .ok_or_else(|| {
                                anyhow!("compete: column 'base_peptide_id' is not u32")
                            })?;
                        require_no_nulls(base_arr, "base_peptide_id", t.path(), row_offset)?;
                        let dst = match &mut entries {
                            EntryBuf::Compact(v) => v,
                            EntryBuf::Wide(_) => unreachable!("BasePeptide stays compact"),
                        };
                        for k in 0..b.num_rows() {
                            let lbl = match lbl_arr.value(k) {
                                "target" => 0u8,
                                "decoy" => 1u8,
                                _ => 2u8,
                            };
                            let pk = pk_arr.map_or(0i32, |a| a.value(k));
                            dst.push(CompactEntry {
                                id: base_arr.value(k),
                                label: lbl,
                                charge: 0,
                                peak_rank: pk,
                                row: (row_offset + k) as u32,
                            });
                        }
                    }
                    CompeteGroupBy::Apex => {
                        let base_arr = b
                            .column(b_schema.index_of("base_peptide_id")?)
                            .as_any()
                            .downcast_ref::<UInt32Array>()
                            .ok_or_else(|| {
                                anyhow!("compete: column 'base_peptide_id' is not u32")
                            })?;
                        require_no_nulls(base_arr, "base_peptide_id", t.path(), row_offset)?;
                        let apex_arr = b
                            .column(b_schema.index_of("apex_rt")?)
                            .as_any()
                            .downcast_ref::<Float64Array>()
                            .ok_or_else(|| anyhow!("compete: column 'apex_rt' is not f64"))?;
                        require_no_nulls(apex_arr, "apex_rt", t.path(), row_offset)?;
                        let dst = match &mut entries {
                            EntryBuf::Wide(v) => v,
                            EntryBuf::Compact(_) => unreachable!("Apex uses wide entries"),
                        };
                        let tol = p.cfg.apex_rt_tolerance_s;
                        for k in 0..b.num_rows() {
                            let lbl = match lbl_arr.value(k) {
                                "target" => 0u8,
                                "decoy" => 1u8,
                                _ => 2u8,
                            };
                            let pk = pk_arr.map_or(0i32, |a| a.value(k));
                            let bucket = (apex_arr.value(k) / tol).round() as i64;
                            dst.push(WideEntry {
                                id: base_arr.value(k),
                                label: lbl,
                                bucket,
                                peak_rank: pk,
                                row: (row_offset + k) as u32,
                            });
                        }
                    }
                    CompeteGroupBy::PeptidoformCharge => {
                        let pf_arr = b
                            .column(b_schema.index_of("peptidoform")?)
                            .as_any()
                            .downcast_ref::<StringArray>()
                            .ok_or_else(|| anyhow!("compete: column 'peptidoform' is not utf8"))?;
                        require_no_nulls(pf_arr, "peptidoform", t.path(), row_offset)?;
                        let charge_col = b.column(b_schema.index_of("charge")?);
                        let intern = interner
                            .as_mut()
                            .expect("interner allocated for PeptidoformCharge");
                        if let Some(a) = charge_col.as_any().downcast_ref::<Float64Array>() {
                            let has_nulls = a.null_count() > 0;
                            for k in 0..b.num_rows() {
                                let lbl = match lbl_arr.value(k) {
                                    "target" => 0u8,
                                    "decoy" => 1u8,
                                    _ => 2u8,
                                };
                                let pk = pk_arr.map_or(0i32, |a| a.value(k));
                                let id = intern.intern(pf_arr.value(k).as_bytes())?;
                                let c_val = if has_nulls && a.is_null(k) {
                                    f64::NAN
                                } else {
                                    a.value(k)
                                };
                                entries.push_pform_charge(
                                    id,
                                    lbl,
                                    c_val.round() as i64,
                                    pk,
                                    (row_offset + k) as u32,
                                );
                            }
                        } else if let Some(a) = charge_col.as_any().downcast_ref::<Float32Array>() {
                            let has_nulls = a.null_count() > 0;
                            for k in 0..b.num_rows() {
                                let lbl = match lbl_arr.value(k) {
                                    "target" => 0u8,
                                    "decoy" => 1u8,
                                    _ => 2u8,
                                };
                                let pk = pk_arr.map_or(0i32, |a| a.value(k));
                                let id = intern.intern(pf_arr.value(k).as_bytes())?;
                                let c_val = if has_nulls && a.is_null(k) {
                                    f64::NAN
                                } else {
                                    f64::from(a.value(k))
                                };
                                entries.push_pform_charge(
                                    id,
                                    lbl,
                                    c_val.round() as i64,
                                    pk,
                                    (row_offset + k) as u32,
                                );
                            }
                        } else {
                            return Err(anyhow!(
                                "compete group_by=peptidoform_charge requires a 'charge' feature column"
                            ));
                        }
                    }
                }
                row_offset += b.num_rows();
                Ok(())
            })?;
        // Free byte-arena interner immediately before sorting.
        drop(interner);
        // Every entry is distinct (the row index is part of it), so the parallel unstable
        // sort has exactly one result, the serial one's.
        entries.sort_parallel();
        let keys_ms = t0.elapsed().as_millis();
        let t_resolve = Instant::now();

        let all_singletons = entries.all_keys_distinct();

        // Per-candidate unique-fragment evidence for `unique_evidence` mode. Run even on
        // all-singleton inputs so the exact `below == 0` / missing-column warnings stay
        // identical.
        let unique_ev: Option<Vec<f64>> = if matches!(p.cfg.mode, CompetitionMode::UniqueEvidence) {
            let unique_ev_src = unique_evidence_with_source(&t);
            if let Some((ev, src)) = unique_ev_src.as_ref() {
                let thr = p.cfg.unique_evidence_min_fragments as f64;
                let below = ev.iter().filter(|v| **v < thr).count();
                if below == 0 {
                    warn!(
                                source = src,
                                threshold = thr,
                                candidates = ev.len(),
                                "compete mode=unique_evidence: no candidate's unique evidence falls below \
                                 compete.unique_evidence_min_fragments, so NOTHING will be removed and this \
                                 run is equivalent to mode=none. Enable the contested/competition features \
                                 so the evidence is actually discounted, or raise the threshold."
                            );
                }
            }
            if unique_ev_src.is_none() {
                warn!(
                    "compete mode=unique_evidence: no n_matched_fragments column; \
                             falling back to winner-take-all"
                );
            }
            unique_ev_src.map(|(v, _)| v)
        } else {
            None
        };

        let (keep, removed, removed_count, prelim) = if all_singletons {
            drop(entries);
            drop(unique_ev);
            (KeptRows::All(n), Vec::new(), 0usize, None)
        } else {
            let p_vec = t.f64("prelim_score")?;
            let (keep, removed, removed_count) = resolve_competition_bits(
                &entries,
                n,
                &p_vec,
                p.cfg.mode,
                p.cfg.margin,
                p.cfg.unique_evidence_min_fragments,
                unique_ev.as_deref(),
                audit,
            );
            drop(entries);
            drop(unique_ev);
            let p_opt = if audit && removed_count > 0 {
                Some(p_vec)
            } else {
                drop(p_vec);
                None
            };
            (keep, removed, removed_count, p_opt)
        };
        (
            keys_ms,
            t_resolve.elapsed().as_millis(),
            keep,
            removed,
            removed_count,
            prelim,
        )
    };
    let (keep, removed, removed_count, prelim, site_removed) = if p.cfg.single_site_per_peak {
        let (keep, mut removed) = (keep, removed);
        let losers = placement_losers(&t, &keep)?;
        let site_removed = losers.len();
        let keep = keep.without(&losers);
        if audit {
            removed.extend(losers);
        }
        let prelim = match prelim {
            None if audit && site_removed > 0 => Some(t.f64("prelim_score")?),
            loaded => loaded,
        };
        (
            keep,
            removed,
            removed_count + site_removed,
            prelim,
            site_removed,
        )
    } else {
        (keep, removed, removed_count, prelim, 0)
    };
    let t_write = Instant::now();

    let (rows, published, streamed_hash) = publish_competed(
        &t,
        p.features,
        p.out,
        feat_names,
        synth_peak_rank,
        audit,
        &keep,
        hash_outputs,
    )?;
    // Feature schema companion: unchanged feature list, so rescore validates the same schema.
    mumdia_io::json::write_json(&format!("{}.schema.json", p.out), &schema)?;
    let write_ms = t_write.elapsed().as_millis();
    let t_audit = Instant::now();

    // Competition audit sidecar (opt-in): one row per removed PSM with its winner.
    if audit {
        let audit_path = format!("{}.compete_audit.parquet", p.out);
        if removed_count == 0 {
            write_table(
                &audit_path,
                vec![
                    Col::U32("candidate_id".into(), Vec::new()),
                    Col::Str("label".into(), Vec::new()),
                    Col::Str("peptidoform".into(), Vec::new()),
                    Col::U32("winner_candidate_id".into(), Vec::new()),
                    Col::F64("loser_prelim".into(), Vec::new()),
                    Col::F64("winner_prelim".into(), Vec::new()),
                    Col::Str("rejection_reason".into(), Vec::new()),
                ],
            )?;
        } else {
            let prelim = prelim
                .as_deref()
                .expect("prelim loaded when removed_count > 0");
            let cid = t.u32("candidate_id")?;
            let label = t.str("label")?;
            let pform = t.str("peptidoform")?;
            let reason_of = |i: usize| {
                if label[i] == "decoy" {
                    RejectionReason::OutcompetedByDecoy
                } else {
                    RejectionReason::OutcompetedByTarget
                }
            };
            write_table(
                &audit_path,
                vec![
                    Col::U32(
                        "candidate_id".into(),
                        removed.iter().map(|&(m, _)| cid[m]).collect(),
                    ),
                    Col::Str(
                        "label".into(),
                        removed.iter().map(|&(m, _)| label[m].clone()).collect(),
                    ),
                    Col::Str(
                        "peptidoform".into(),
                        removed.iter().map(|&(m, _)| pform[m].clone()).collect(),
                    ),
                    Col::U32(
                        "winner_candidate_id".into(),
                        removed.iter().map(|&(_, w)| cid[w]).collect(),
                    ),
                    Col::F64(
                        "loser_prelim".into(),
                        removed.iter().map(|&(m, _)| prelim[m]).collect(),
                    ),
                    Col::F64(
                        "winner_prelim".into(),
                        removed.iter().map(|&(_, w)| prelim[w]).collect(),
                    ),
                    Col::Str(
                        "rejection_reason".into(),
                        removed
                            .iter()
                            .map(|&(m, _)| reason_of(m).code().to_string())
                            .collect(),
                    ),
                ],
            )?;
        }
    }
    let audit_ms = t_audit.elapsed().as_millis();
    let t_hash = Instant::now();
    let content_hash = if !hash_outputs {
        String::new()
    } else {
        match (published, p.features_hash, streamed_hash) {
            (Published::FeaturesFile(_), Some(h), _) => h.to_string(),
            (_, _, Some(h)) => h,
            _ => mumdia_io::hash::blake3_file(p.out)?,
        }
    };
    let hash_ms = t_hash.elapsed().as_millis();

    let elapsed = t0.elapsed().as_millis();
    let mut stats = std::collections::BTreeMap::new();
    stats.insert("input_rows".to_string(), json!(n));
    stats.insert("kept".to_string(), json!(rows));
    stats.insert("removed".to_string(), json!(removed_count));
    stats.insert("publish".to_string(), json!(published.as_str()));
    if p.cfg.single_site_per_peak {
        stats.insert("removed_same_peak_sites".to_string(), json!(site_removed));
    }
    let report = ArtifactReport {
        logical_name: artifact::PSMS_COMPETED.0.to_string(),
        schema_name: artifact::PSMS_COMPETED.0.to_string(),
        schema_version: artifact::PSMS_COMPETED.1,
        stage: "compete".to_string(),
        rows,
        content_hash,
        params: json!({
            "group_by": format!("{:?}", p.cfg.group_by),
            "mode": format!("{:?}", p.cfg.mode),
        }),
        stats,
        model_identity: None,
        elapsed_ms: elapsed,
    };
    report.write_for(p.out)?;

    info!(
        keys_ms,
        resolve_ms,
        write_ms,
        audit_ms,
        hash_ms,
        elapsed_ms = elapsed,
        publish = published.as_str(),
        "compete: phase timings"
    );
    info!(
        input = n,
        kept = rows,
        removed = removed_count,
        mode = ?p.cfg.mode,
        "compete: done"
    );
    Ok(report.written())
}

/// Fill `key` with what the placements of one peptide's modifications share: the residues,
/// then the sorted modification names, terminal ones included. False, and nothing to compare,
/// for a peptidoform without a modification.
fn placement_key(pform: &str, key: &mut String) -> bool {
    key.clear();
    let mut mods: Vec<&str> = Vec::new();
    for part in mumdia_core::constants::strip_decoy_prefix(pform).split('[') {
        let residues = match part.split_once(']') {
            Some((name, rest)) => {
                mods.push(name);
                rest
            }
            None => part,
        };
        key.extend(residues.chars().filter(|c| *c != '-'));
    }
    mods.sort_unstable();
    for m in &mods {
        key.push('|');
        key.push_str(m);
    }
    !mods.is_empty()
}

/// One kept row with a modification, for [`placement_losers`].
struct Placement {
    key: u32,
    label: u8,
    charge: i64,
    pform: u32,
    prelim: f64,
    apex: f64,
    lo: f64,
    hi: f64,
    row: u32,
}

impl Placement {
    /// Whether the apex of either row lies inside the other's elution bounds.
    fn shares_peak(&self, o: &Placement) -> bool {
        (o.lo <= self.apex && self.apex <= o.hi) || (self.lo <= o.apex && o.apex <= self.hi)
    }
}

/// `compete.single_site_per_peak`: the `(loser, winner)` rows of `keep` that place the same
/// modifications on other residues of the same peptide, charge and label as a row with a
/// higher `prelim_score` on the same peak. Ties go to the earlier row. The peaks of one
/// peptidoform never remove each other.
fn placement_losers(t: &TableFile, keep: &KeptRows) -> Result<Vec<(usize, usize)>> {
    const F64S: [&str; 5] = [
        "charge",
        "prelim_score",
        "apex_rt",
        "elution_lo",
        "elution_hi",
    ];
    let mut keys = PformInterner::for_rows(0);
    let mut pforms = PformInterner::for_rows(0);
    let mut rows: Vec<Placement> = Vec::new();
    let mut key = String::new();
    let mut offset = 0usize;
    let proj: Vec<&str> = ["label", "peptidoform"].into_iter().chain(F64S).collect();
    t.for_each_batch(Some(&proj), KEY_BATCH_ROWS, |b| {
        let schema = b.schema();
        let text = |name: &str| -> Result<&StringArray> {
            let a = b
                .column(schema.index_of(name)?)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| anyhow!("compete: column '{name}' is not utf8"))?;
            require_no_nulls(a, name, t.path(), offset)?;
            Ok(a)
        };
        let (label, pform) = (text("label")?, text("peptidoform")?);
        let mut nums: Vec<Float64Array> = Vec::with_capacity(F64S.len());
        for name in F64S {
            let a = arrow::compute::cast(b.column(schema.index_of(name)?), &DataType::Float64)?;
            nums.push(arrow::array::AsArray::as_primitive(&a).clone());
        }
        let num = |c: usize, k: usize| {
            if nums[c].is_null(k) {
                f64::NAN
            } else {
                nums[c].value(k)
            }
        };
        for k in (0..b.num_rows()).filter(|&k| keep.is_kept(offset + k)) {
            if !placement_key(pform.value(k), &mut key) {
                continue;
            }
            let prelim = num(1, k);
            rows.push(Placement {
                key: keys.intern(key.as_bytes())?,
                label: match label.value(k) {
                    "target" => 0,
                    "decoy" => 1,
                    _ => 2,
                },
                charge: num(0, k).round() as i64,
                pform: pforms.intern(pform.value(k).as_bytes())?,
                prelim: if prelim.is_nan() {
                    f64::NEG_INFINITY
                } else {
                    prelim
                },
                apex: num(2, k),
                lo: num(3, k),
                hi: num(4, k),
                row: (offset + k) as u32,
            });
        }
        offset += b.num_rows();
        Ok(())
    })?;
    rayon::slice::ParallelSliceMut::par_sort_unstable_by(&mut rows[..], |a, b| {
        (a.key, a.label, a.charge)
            .cmp(&(b.key, b.label, b.charge))
            .then(b.prelim.total_cmp(&a.prelim))
            .then(a.row.cmp(&b.row))
    });
    let mut losers = Vec::new();
    for group in rows.chunk_by(|a, b| (a.key, a.label, a.charge) == (b.key, b.label, b.charge)) {
        let mut winners: Vec<&Placement> = Vec::new();
        for r in group {
            match winners
                .iter()
                .find(|w| w.pform != r.pform && w.shares_peak(r))
            {
                Some(w) => losers.push((r.row as usize, w.row as usize)),
                None => winners.push(r),
            }
        }
    }
    Ok(losers)
}

/// The label column as one code per row: `target` -> 0, `decoy` -> 1, anything else -> 2,
/// which is exactly the resolution the competition key applies. Streamed, so the peak is
/// one byte per row plus one decoded batch. Nulls are refused, as `TableFile::str` refuses
/// them for a required column.
#[cfg(test)]
fn label_codes(t: &TableFile) -> Result<Vec<u8>> {
    let mut out: Vec<u8> = Vec::with_capacity(t.nrows);
    t.for_each_batch(Some(&["label"]), KEY_BATCH_ROWS, |b| {
        let a = b
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| anyhow!("compete: column 'label' is not utf8"))?;
        require_no_nulls(a, "label", t.path(), out.len())?;
        for k in 0..a.len() {
            out.push(match a.value(k) {
                "target" => 0u8,
                "decoy" => 1u8,
                _ => 2u8,
            });
        }
        Ok(())
    })?;
    Ok(out)
}

/// Dense peptidoform ids by first appearance, streamed through [`PformInterner`].
#[cfg(test)]
fn dense_peptidoform_ids(t: &TableFile) -> Result<Vec<u32>> {
    let mut ids: Vec<u32> = Vec::with_capacity(t.nrows);
    let mut interner = PformInterner::for_rows(t.nrows);
    t.for_each_batch(Some(&["peptidoform"]), KEY_BATCH_ROWS, |b| {
        let a = b
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| anyhow!("compete: column 'peptidoform' is not utf8"))?;
        require_no_nulls(a, "peptidoform", t.path(), ids.len())?;
        for k in 0..a.len() {
            ids.push(interner.intern(a.value(k).as_bytes())?);
        }
        Ok(())
    })?;
    Ok(ids)
}

/// The bookkeeping columns every competed table starts with, in order, with the types the
/// features stage writes them in. One place, so the pass-through below cannot drift from
/// the typed schema this stage used to re-declare column by column.
const META_COLUMNS: [(&str, DataType); 11] = [
    ("candidate_id", DataType::UInt32),
    ("peak_rank", DataType::Int32),
    ("label", DataType::Utf8),
    ("base_peptide_id", DataType::UInt32),
    ("peptidoform", DataType::Utf8),
    ("protein", DataType::Utf8),
    ("apex_rt", DataType::Float64),
    ("elution_lo", DataType::Float64),
    ("elution_hi", DataType::Float64),
    ("precursor_mz", DataType::Float64),
    ("prelim_score", DataType::Float64),
];

/// Input rows per streamed batch of the pass-through copy (~50 MB at ~400 f64 columns,
/// about half that since the feature columns are f32).
const COPY_BATCH_ROWS: usize = 1 << 14;

/// Row-group cap of the competed table, the same cap the rescore handoff writes with.
///
/// Rescore reads this file back batch by batch, and a parquet reader decodes a WHOLE row
/// group before it slices batches out of it, so on a wide table the row-group size is the
/// reader's working set; it is also what the writer buffers before each flush. At parquet's
/// default 1,048,576 rows and ~387 f64 feature columns that was ~3.2 GB decoded per group,
/// and 131,072 rows ~400 MB; with the feature columns stored as f32 (schema v4) both are
/// about half. Row-group boundaries are the only thing this moves; values and
/// row order are unchanged.
const COMPETED_ROW_GROUP_ROWS: usize = 131_072;

/// How the competed table reached disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Published {
    /// Every row survived and the features file already is the competed table, so its bytes
    /// were published unchanged: a hard link, or a byte copy where the link failed.
    FeaturesFile(FileCopy),
    /// Decoded and re-encoded batch by batch ([`copy_kept_rows_with`]).
    Rewritten,
}

impl Published {
    fn as_str(self) -> &'static str {
        match self {
            Published::FeaturesFile(how) => how.as_str(),
            Published::Rewritten => "rewritten",
        }
    }
}

/// Whether the features file's own bytes can stand in for the competed table.
enum Reuse {
    /// They can, row group for row group.
    Yes,
    /// They cannot, for this reason.
    No(&'static str),
}

/// Whether the features file, as written, is already byte for byte what [`copy_kept_rows_with`]
/// would write for the rows it holds.
///
/// Four conditions, each necessary:
///
/// - the Arrow schema is EXACTLY the competed schema: the same fields in the same order,
///   with the same types, nullability and metadata, nothing extra and nothing missing,
///   and no schema metadata of its own. The copy writes that column set only. A v1
///   features table, whose feature columns are all Float64, fails here and is rewritten
///   into the v4 layout;
/// - every parquet leaf is REQUIRED, so no value can be null. The copy turns a null into
///   NaN, "" or the buffer value (`densify`) or refuses it, and a file with none has
///   nothing for it to change;
/// - every row group holds at most [`COMPETED_ROW_GROUP_ROWS`] rows, so a reader of the
///   competed table decodes no more per group than it would from the copy. `features`
///   writes 65,536-row groups;
/// - the table has its own `peak_rank` column (the copy synthesises one for a pre-v2
///   table) and the audit is off. The audit does not interact with the table; it is kept
///   on the path it was validated on.
///
/// A column that is missing or has the wrong type is the error the copy would raise.
fn features_bytes_reusable(
    t: &TableFile,
    feat_names: &[String],
    synth_peak_rank: bool,
    audit: bool,
) -> Result<Reuse> {
    if synth_peak_rank {
        return Ok(Reuse::No("the features table has no peak_rank column"));
    }
    if audit {
        return Ok(Reuse::No("compete.emit_competition_audit is on"));
    }
    let (out_schema, _) = competed_schema(t, feat_names, synth_peak_rank)?;
    if t.schema.fields() != out_schema.fields() || t.schema.metadata() != out_schema.metadata() {
        return Ok(Reuse::No(
            "the features table's columns are not exactly the competed columns",
        ));
    }
    if !t.all_leaves_required() {
        return Ok(Reuse::No("a features column is stored as nullable"));
    }
    if t.row_group_rows()
        .iter()
        .any(|&r| r > COMPETED_ROW_GROUP_ROWS)
    {
        return Ok(Reuse::No(
            "a features row group is larger than the competed row-group cap",
        ));
    }
    Ok(Reuse::Yes)
}

/// Write the competed table (the rows `keep` of the features table) to `out`.
///
/// Under the shipped grouping every row survives (`peptidoform_charge` groups are
/// singletons, and `removed` is 0), and then the competed table is the features table:
/// the same columns, the same rows in the same order, the same values. When the features
/// file's bytes are exactly what the copy would write ([`features_bytes_reusable`]) they
/// are published as the competed table with a hard link, or a byte copy where linking
/// fails, instead of being decoded and re-encoded column by column. Otherwise, and if the
/// link and the copy both fail, the rows are rewritten by [`copy_kept_rows_with`].
///
/// The competed file then has the features file's row groups (65,536 rows) and bytes, and
/// so the features file's content hash. Every reader decodes the same values in the same
/// order, which is what the downstream stages see. A table that lost rows is rewritten.
#[allow(clippy::too_many_arguments)]
fn publish_competed(
    t: &TableFile,
    features: &str,
    out: &str,
    feat_names: &[String],
    synth_peak_rank: bool,
    audit: bool,
    keep: &KeptRows,
    hash_outputs: bool,
) -> Result<(u64, Published, Option<String>)> {
    let n = t.nrows;
    match features_bytes_reusable(t, feat_names, synth_peak_rank, audit)? {
        // `keep` represents unique indices within 0..n, so `len() == n` means every row.
        Reuse::Yes if keep.len() == n => match link_or_copy(features, out) {
            Ok(how) => return Ok((n as u64, Published::FeaturesFile(how), None)),
            Err(e) => warn!(
                error = %format!("{e:#}"),
                "compete: every row survived, but the features table could not be linked or \
                 copied as the competed table; rewriting it"
            ),
        },
        Reuse::Yes => {}
        Reuse::No(reason) => info!(
            reason,
            "compete: the features table's bytes cannot be reused; rewriting the rows"
        ),
    }
    let mut opts = WriteOptions::new().row_group_rows(COMPETED_ROW_GROUP_ROWS);
    if hash_outputs {
        opts = opts.content_hash();
    }
    let (rows, hash) = copy_kept_rows_with(t, out, feat_names, synth_peak_rank, keep, opts)?;
    Ok((rows, Published::Rewritten, hash))
}

/// [`publish_copy_of`], with the test build's fault injection in front of it.
fn link_or_copy(features: &str, out: &str) -> Result<FileCopy> {
    #[cfg(test)]
    inject(Fault::Publish)?;
    publish_copy_of(features, out)
}

/// Test-only faults in the fast publication path, so the fallback to the rewrite is
/// exercised without a filesystem that refuses a link. Per thread, because the
/// test harness runs tests concurrently and each stage call publishes on its own thread.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    /// [`link_or_copy`] fails before touching the destination.
    Publish,
}

#[cfg(test)]
thread_local! {
    static FAULT: std::cell::Cell<Option<Fault>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn inject(at: Fault) -> Result<()> {
    if FAULT.with(|f| f.get()) == Some(at) {
        anyhow::bail!("compete: injected {at:?} failure");
    }
    Ok(())
}

/// The competed table's schema, in exactly the column set and order the previous typed
/// rewrite produced: the 11 bookkeeping columns, then the schema's feature columns, all
/// non-nullable. Also the source column of each output field (`None` = synthesised zeros),
/// and every source column is checked to exist with an accepted type.
///
/// A feature column is declared with its storage type ([`feature_storage_type`]: Float32,
/// or Float64 for the few that stay wide), which is what `features` v2 writes, and its
/// source may be Float32 or Float64: a v1 features table stores every feature as Float64,
/// and [`conform`] narrows it into the v4 layout with the `as f32` rescore applied to it
/// on read. A bookkeeping column must have exactly its declared type.
fn competed_schema(
    t: &TableFile,
    feat_names: &[String],
    synth_peak_rank: bool,
) -> Result<(Arc<Schema>, Vec<Option<String>>)> {
    let mut fields: Vec<Field> = Vec::with_capacity(META_COLUMNS.len() + feat_names.len());
    // Source column per output field; None = synthesised zeros (a pre-v2 features table
    // without `peak_rank`, which the typed path also emitted as zeros).
    let mut source: Vec<Option<String>> = Vec::with_capacity(fields.capacity());
    for (name, dt) in META_COLUMNS.iter() {
        fields.push(Field::new(*name, dt.clone(), false));
        source.push(if *name == "peak_rank" && synth_peak_rank {
            None
        } else {
            Some(name.to_string())
        });
    }
    for name in feat_names {
        fields.push(Field::new(name, feature_storage_type(name), false));
        source.push(Some(name.clone()));
    }
    for (k, (f, src)) in fields.iter().zip(&source).enumerate() {
        if let Some(s) = src {
            let i = t
                .schema
                .index_of(s)
                .map_err(|_| anyhow!("compete: features table has no column '{s}'"))?;
            let dt = t.schema.field(i).data_type();
            let is_feature = k >= META_COLUMNS.len();
            let accepted = if is_feature {
                matches!(dt, DataType::Float32 | DataType::Float64)
            } else {
                dt == f.data_type()
            };
            if !accepted {
                let expected = if is_feature {
                    "Float32 or Float64".to_string()
                } else {
                    format!("{:?}", f.data_type())
                };
                anyhow::bail!(
                    "compete: column '{s}' is {dt:?} in the features table, expected {expected}"
                );
            }
        }
    }
    Ok((Arc::new(Schema::new(fields)), source))
}

/// Copy the surviving rows (`keep`, sorted ascending) of the features table into `out`,
/// one input batch at a time, in the column set of [`competed_schema`], under the writer
/// options `opts`; returns the rows and, when `opts` asks for it, the content hash of `out`.
/// The kept rows of a batch are one contiguous slice of `keep`, and `take` preserves their
/// order, so the output row order is unchanged.
fn copy_kept_rows_with(
    t: &TableFile,
    out: &str,
    feat_names: &[String],
    synth_peak_rank: bool,
    keep: &KeptRows,
    opts: WriteOptions,
) -> Result<(u64, Option<String>)> {
    let (out_schema, source) = competed_schema(t, feat_names, synth_peak_rank)?;
    let proj: Vec<&str> = source.iter().flatten().map(String::as_str).collect();
    // A full scan of every column of the widest artifact, with the plain reader.
    let reader = t.scan(
        Some(&proj),
        COPY_BATCH_ROWS,
        &mumdia_io::table::ScanOptions::default(),
    )?;
    let in_schema = reader.schema();
    let src_idx: Vec<Option<usize>> = source
        .iter()
        .map(|s| {
            s.as_ref()
                .map(|s| in_schema.index_of(s).expect("validated above"))
        })
        .collect();
    let mut w = BatchWriter::with_options(out, out_schema.clone(), opts)?;
    let mut row0 = 0usize;
    for b in reader {
        let b = b?;
        let row1 = row0 + b.num_rows();
        let n_kept = keep.count_range(row0, row1);
        if n_kept > 0 {
            let idx = if n_kept == b.num_rows() {
                None
            } else {
                Some(UInt32Array::from(
                    (0..b.num_rows())
                        .filter(|&k| keep.is_kept(row0 + k))
                        .map(|k| k as u32)
                        .collect::<Vec<u32>>(),
                ))
            };
            let mut arrays: Vec<ArrayRef> = Vec::with_capacity(src_idx.len());
            for (si, f) in src_idx.iter().zip(out_schema.fields()) {
                // A column the schema declares non-nullable must not carry nulls. The
                // typed getters (`TableFile::u32`) refuse them, and reading fewer columns
                // means fewer of them pass through a getter: `candidate_id` is now read
                // only for the audit and `base_peptide_id` only for the groupings that key
                // on it, so without this the pass-through would copy a null into the
                // competed table and the failure would surface somewhere downstream, or
                // not at all. `null_count` is a counter on the array, not a scan.
                if let Some(i) = si {
                    let col = b.column(*i);
                    if !f.is_nullable() && col.null_count() > 0 {
                        return Err(anyhow!(
                            "column '{}' has {} null values in rows {row0}..{row1} of the \
                             features table, and the competed schema declares it \
                             non-nullable",
                            f.name(),
                            col.null_count()
                        ));
                    }
                }
                arrays.push(match (si, &idx) {
                    (Some(i), None) => conform(b.column(*i).clone(), f)?,
                    (Some(i), Some(ix)) => conform(take(b.column(*i).as_ref(), ix, None)?, f)?,
                    (None, _) => Arc::new(Int32Array::from(vec![0i32; n_kept])),
                });
            }
            w.write(&RecordBatch::try_new(out_schema.clone(), arrays)?)?;
        }
        row0 = row1;
    }
    w.close_with_digest()
}

/// Bring a source column to the type of its output field, then [`densify`] it.
///
/// Only a feature column can differ in type (`competed_schema` refuses anything else): a
/// v1 features table stores every feature as Float64, and the v4 competed table stores
/// most of them as Float32. The value is narrowed with `as f32`, the conversion rescore
/// applied to that Float64 value when it read it, and a null becomes `f64::NAN as f32`,
/// what rescore read a null as. A Float32 source under a Float64 field is widened exactly.
/// A column that already has its field's type passes through untouched.
fn conform(a: ArrayRef, f: &Field) -> Result<ArrayRef> {
    if a.data_type() == f.data_type() {
        return densify(a, f);
    }
    let n = a.len();
    Ok(match (a.data_type(), f.data_type()) {
        (DataType::Float64, DataType::Float32) => {
            let x = a
                .as_any()
                .downcast_ref::<Float64Array>()
                .expect("type checked");
            Arc::new(Float32Array::from_iter_values((0..n).map(|k| {
                if x.is_null(k) {
                    f64::NAN as f32
                } else {
                    x.value(k) as f32
                }
            })))
        }
        (DataType::Float32, DataType::Float64) => {
            let x = a
                .as_any()
                .downcast_ref::<Float32Array>()
                .expect("type checked");
            Arc::new(Float64Array::from_iter_values((0..n).map(|k| {
                if x.is_null(k) {
                    f64::NAN
                } else {
                    f64::from(x.value(k))
                }
            })))
        }
        (from, to) => anyhow::bail!("compete: cannot convert a {from:?} column to {to:?}"),
    })
}

/// Apply the typed getters' null policy to a taken column so the output stays non-nullable,
/// exactly as the old typed rewrite made it: f64 and f32 null -> NaN, utf8 null -> "",
/// integer null -> the buffer value. Columns without nulls (the normal case) pass through
/// untouched.
fn densify(a: ArrayRef, f: &Field) -> Result<ArrayRef> {
    if a.null_count() == 0 {
        return Ok(a);
    }
    let n = a.len();
    Ok(match f.data_type() {
        DataType::Float64 => {
            let x = a
                .as_any()
                .downcast_ref::<Float64Array>()
                .expect("type validated");
            Arc::new(Float64Array::from_iter_values((0..n).map(|k| {
                if x.is_null(k) {
                    f64::NAN
                } else {
                    x.value(k)
                }
            })))
        }
        DataType::Float32 => {
            let x = a
                .as_any()
                .downcast_ref::<Float32Array>()
                .expect("type validated");
            Arc::new(Float32Array::from_iter_values((0..n).map(|k| {
                if x.is_null(k) {
                    f32::NAN
                } else {
                    x.value(k)
                }
            })))
        }
        DataType::Utf8 => {
            let x = a
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("type validated");
            Arc::new(StringArray::from_iter_values((0..n).map(|k| {
                if x.is_null(k) {
                    ""
                } else {
                    x.value(k)
                }
            })))
        }
        DataType::Int32 => {
            let x = a
                .as_any()
                .downcast_ref::<Int32Array>()
                .expect("type validated");
            Arc::new(Int32Array::from_iter_values((0..n).map(|k| x.value(k))))
        }
        DataType::UInt32 => {
            let x = a
                .as_any()
                .downcast_ref::<UInt32Array>()
                .expect("type validated");
            Arc::new(UInt32Array::from_iter_values((0..n).map(|k| x.value(k))))
        }
        other => anyhow::bail!("compete: unsupported column type {other:?}"),
    })
}

/// Per-candidate unique-evidence estimate plus the name of the column it came from. The
/// Extended set carries the contested fraction as `peak_contested_frac`, older artifacts
/// as `contested_frac`. Discounts `n_matched_fragments` in place (`24n -> 8n`).
fn unique_evidence_with_source(t: &TableFile) -> Option<(Vec<f64>, &'static str)> {
    let mut nm = col_f64(t, "n_matched_fragments")?;
    for cf_name in ["peak_contested_frac", "contested_frac"] {
        let Ok(idx) = t.schema.index_of(cf_name) else {
            continue;
        };
        match t.schema.field(idx).data_type() {
            DataType::Float64 | DataType::Float32 => {
                let mut row = 0usize;
                let res = t.for_each_batch(Some(&[cf_name]), KEY_BATCH_ROWS, |b| {
                    let col = b.column(0);
                    if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
                        if a.null_count() == 0 {
                            let vals = a.values();
                            for (k, &c) in vals.iter().enumerate() {
                                nm[row + k] *= (1.0 - c).clamp(0.0, 1.0);
                            }
                        } else {
                            for k in 0..a.len() {
                                let c = if a.is_null(k) { f64::NAN } else { a.value(k) };
                                nm[row + k] *= (1.0 - c).clamp(0.0, 1.0);
                            }
                        }
                    } else if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
                        if a.null_count() == 0 {
                            let vals = a.values();
                            for (k, &c) in vals.iter().enumerate() {
                                nm[row + k] *= (1.0 - f64::from(c)).clamp(0.0, 1.0);
                            }
                        } else {
                            for k in 0..a.len() {
                                let c = if a.is_null(k) {
                                    f64::NAN
                                } else {
                                    f64::from(a.value(k))
                                };
                                nm[row + k] *= (1.0 - c).clamp(0.0, 1.0);
                            }
                        }
                    } else {
                        anyhow::bail!("compete: column '{cf_name}' is neither f64 nor f32");
                    }
                    row += b.num_rows();
                    Ok(())
                });
                if res.is_ok() {
                    return Some((nm, "contested-discounted n_matched_fragments"));
                }
                return Some((nm, "n_matched_fragments"));
            }
            DataType::Int32 => {
                // `t.i32` rejects nulls before any mutation of `nm`, falling through cleanly.
                if let Ok(cf) = t.i32(cf_name) {
                    for (v, c) in nm.iter_mut().zip(cf) {
                        *v *= (1.0 - c as f64).clamp(0.0, 1.0);
                    }
                    return Some((nm, "contested-discounted n_matched_fragments"));
                }
            }
            _ => {}
        }
    }
    Some((nm, "n_matched_fragments"))
}

/// Read a column as f64, accepting an f32 or an i32 column (widened) as well. The columns
/// read here are kept as f64 by the features writer (`F64_FEATURE_COLUMNS`), so the widening
/// arms serve only a table some other writer produced.
fn col_f64(t: &TableFile, name: &str) -> Option<Vec<f64>> {
    t.f64_widening(name).ok().or_else(|| {
        t.i32(name)
            .ok()
            .map(|v| v.into_iter().map(|x| x as f64).collect())
    })
}

#[allow(clippy::too_many_arguments)]
fn resolve_slice<T, K: Eq>(
    entries: &[T],
    n: usize,
    key_of: impl Fn(&T) -> K,
    row_of: impl Fn(&T) -> usize,
    prelim: &[f64],
    mode: CompetitionMode,
    margin: f64,
    unique_min: usize,
    unique_ev: Option<&[f64]>,
    audit: bool,
) -> (KeptRows, Vec<(usize, usize)>, usize) {
    if matches!(mode, CompetitionMode::None) {
        return (KeptRows::All(n), Vec::new(), 0);
    }
    let mut keep = KeptRows::new_empty(n);
    let mut removed: Vec<(usize, usize)> = Vec::new();
    let mut removed_count = 0usize;
    let mut g = 0usize;
    while g < entries.len() {
        let k0 = key_of(&entries[g]);
        let mut h = g + 1;
        while h < entries.len() && key_of(&entries[h]) == k0 {
            h += 1;
        }
        let members = &entries[g..h];
        g = h;
        if members.len() == 1 {
            keep.mark_keep(row_of(&members[0]));
            continue;
        }
        let win = members
            .iter()
            .map(&row_of)
            .min_by(|&a, &b| {
                crate::stats::cmp_desc_nan_last_f64(prelim[a], prelim[b]).then(a.cmp(&b))
            })
            .expect("a run of equal keys is never empty");
        keep.mark_keep(win);
        match mode {
            CompetitionMode::None => unreachable!("handled above"),
            CompetitionMode::WinnerTakeAll => {
                for mem in members {
                    let m = row_of(mem);
                    if m != win {
                        if audit {
                            removed.push((m, win));
                        }
                        removed_count += 1;
                    }
                }
            }
            CompetitionMode::UniqueEvidence => {
                let thr = unique_min as f64;
                for mem in members {
                    let m = row_of(mem);
                    if m == win {
                        continue;
                    }
                    if unique_ev.map(|u| u[m] >= thr).unwrap_or(false) {
                        keep.mark_keep(m);
                    } else {
                        if audit {
                            removed.push((m, win));
                        }
                        removed_count += 1;
                    }
                }
            }
            CompetitionMode::MarginGated => {
                for mem in members {
                    let m = row_of(mem);
                    if m == win {
                        continue;
                    }
                    if prelim[win] - prelim[m] >= margin {
                        if audit {
                            removed.push((m, win));
                        }
                        removed_count += 1;
                    } else {
                        keep.mark_keep(m);
                    }
                }
            }
        }
    }
    (keep, removed, removed_count)
}

#[allow(clippy::too_many_arguments)]
fn resolve_competition_bits(
    entries: &EntryBuf,
    n: usize,
    prelim: &[f64],
    mode: CompetitionMode,
    margin: f64,
    unique_min: usize,
    unique_ev: Option<&[f64]>,
    audit: bool,
) -> (KeptRows, Vec<(usize, usize)>, usize) {
    match entries {
        EntryBuf::Compact(v) => resolve_slice(
            v,
            n,
            |e| (e.id, e.label, e.charge, e.peak_rank),
            |e| e.row as usize,
            prelim,
            mode,
            margin,
            unique_min,
            unique_ev,
            audit,
        ),
        EntryBuf::Wide(v) => resolve_slice(
            v,
            n,
            |e| (e.id, e.label, e.bucket, e.peak_rank),
            |e| e.row as usize,
            prelim,
            mode,
            margin,
            unique_min,
            unique_ev,
            audit,
        ),
    }
}

/// Test wrapper preserving the sorted-`Vec<usize>` contract over [`resolve_competition_bits`].
#[cfg(test)]
fn resolve_competition(
    entries: &[(GroupKey, usize)],
    prelim: &[f64],
    mode: CompetitionMode,
    margin: f64,
    unique_min: usize,
    unique_ev: Option<&[f64]>,
) -> (Vec<usize>, Vec<(usize, usize)>) {
    let n = entries.iter().map(|&(_, r)| r + 1).max().unwrap_or(0);
    let buf = EntryBuf::Wide(
        entries
            .iter()
            .map(|&((id, label, bucket, peak_rank), row)| WideEntry {
                id,
                label,
                bucket,
                peak_rank,
                row: row as u32,
            })
            .collect(),
    );
    let (keep, removed, removed_count) =
        resolve_competition_bits(&buf, n, prelim, mode, margin, unique_min, unique_ev, true);
    assert_eq!(removed.len(), removed_count);
    (keep.to_vec(), removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_io::table::Col as IoCol;

    #[test]
    fn writing_the_output_over_the_input_is_refused() {
        // docs/31 F6: the features table is opened footer-only and streamed, so the read
        // completes before `AtomicPath::publish` renames over it. Nothing errored: the
        // widest artifact of the run, hundreds of columns and gigabytes on a real library,
        // was replaced by the competed subset at exit 0, recoverable only by re-running
        // extract and features.
        let dir = std::env::temp_dir().join(format!("mumdia_compete_guard_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let features = dir.join("features.parquet");
        mumdia_io::table::write_table(
            features.to_str().unwrap(),
            vec![mumdia_io::table::Col::U32(
                "candidate_id".into(),
                vec![1, 2],
            )],
        )
        .unwrap();
        let cfg = mumdia_core::config::CompeteConfig::default();
        let e = run(CompeteParams {
            features: features.to_str().unwrap(),
            out: features.to_str().unwrap(),
            cfg: &cfg,
            features_hash: None,
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("its own input"), "{e}");
        assert!(
            mumdia_io::table::TableFile::open(features.to_str().unwrap())
                .unwrap()
                .nrows
                == 2,
            "the input must still be there"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// One group of `members`, as the sorted `(key, row)` array the resolver takes.
    fn one_group(members: Vec<usize>) -> Vec<(GroupKey, usize)> {
        let mut e: Vec<(GroupKey, usize)> = members
            .into_iter()
            .map(|i| ((0u32, 0u8, 0i64, 0i32), i))
            .collect();
        e.sort_unstable();
        e
    }

    #[test]
    fn winner_take_all_keeps_only_winner() {
        let g = one_group(vec![0, 1, 2]);
        let prelim = [0.1, 0.9, 0.5];
        let (keep, removed) =
            resolve_competition(&g, &prelim, CompetitionMode::WinnerTakeAll, 0.0, 2, None);
        assert_eq!(keep, vec![1]);
        assert_eq!(removed.len(), 2);
    }

    #[test]
    fn none_keeps_all_and_reads_the_retired_features_only() {
        let g = one_group(vec![0, 1, 2]);
        let prelim = [0.1, 0.9, 0.5];
        let (keep, removed) = resolve_competition(&g, &prelim, CompetitionMode::None, 0.0, 2, None);
        assert_eq!(keep, vec![0, 1, 2]);
        assert!(removed.is_empty());
        let mode: CompetitionMode = serde_json::from_str(r#""features_only""#).unwrap();
        assert_eq!(mode, CompetitionMode::None);
    }

    #[test]
    fn margin_gated_keeps_close_losers_removes_distant() {
        // winner idx1 (0.9); idx2 (0.85) within margin 0.1 -> kept; idx0 removed
        let g = one_group(vec![0, 1, 2]);
        let prelim = [0.1, 0.9, 0.85];
        let (keep, removed) =
            resolve_competition(&g, &prelim, CompetitionMode::MarginGated, 0.1, 2, None);
        assert_eq!(keep, vec![1, 2]);
        assert_eq!(removed, vec![(0, 1)]);
    }

    #[test]
    fn unique_evidence_keeps_losers_with_enough_evidence() {
        // winner idx1; idx0 unique 3 (>=2) kept; idx2 unique 1 removed
        let g = one_group(vec![0, 1, 2]);
        let prelim = [0.1, 0.9, 0.5];
        let ev = [3.0, 5.0, 1.0];
        let (keep, removed) = resolve_competition(
            &g,
            &prelim,
            CompetitionMode::UniqueEvidence,
            0.0,
            2,
            Some(&ev),
        );
        assert_eq!(keep, vec![0, 1]);
        assert_eq!(removed, vec![(2, 1)]);
    }

    #[test]
    fn unique_evidence_without_data_falls_back_to_winner_take_all() {
        let g = one_group(vec![0, 1, 2]);
        let prelim = [0.1, 0.9, 0.5];
        let (keep, _) =
            resolve_competition(&g, &prelim, CompetitionMode::UniqueEvidence, 0.0, 2, None);
        assert_eq!(keep, vec![1]);
    }

    #[test]
    fn unique_evidence_prefers_extended_peak_contested_fraction() {
        let dir = tmp_dir("contested");
        let table = |name: &str, contested: &[(&str, f64)]| {
            let p = dir.join(name).display().to_string();
            let mut cols = vec![IoCol::F64("n_matched_fragments".into(), vec![4.0])];
            for &(c, v) in contested {
                cols.push(IoCol::F64(c.into(), vec![v]));
            }
            mumdia_io::table::write_table(&p, cols).unwrap();
            TableFile::open(&p).unwrap()
        };
        let evidence = |t: &TableFile| unique_evidence_with_source(t).unwrap().0;
        let both = table(
            "both.parquet",
            &[("peak_contested_frac", 0.25), ("contested_frac", 0.75)],
        );
        assert_eq!(evidence(&both), vec![3.0]);
        let legacy = table("legacy.parquet", &[("contested_frac", 0.75)]);
        assert_eq!(evidence(&legacy), vec![1.0]);
        assert_eq!(evidence(&table("plain.parquet", &[])), vec![4.0]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn winner_take_all_is_deterministic_across_groups() {
        let mut g: Vec<(GroupKey, usize)> = vec![
            ((0u32, 0u8, 0i64, 0i32), 0),
            ((0u32, 0u8, 0i64, 0i32), 1),
            ((1u32, 1u8, 0i64, 0i32), 2),
            ((1u32, 1u8, 0i64, 0i32), 3),
        ];
        g.sort_unstable();
        let prelim = [0.2, 0.8, 0.9, 0.3];
        let (keep, _) =
            resolve_competition(&g, &prelim, CompetitionMode::WinnerTakeAll, 0.0, 2, None);
        assert_eq!(keep, vec![1, 2]); // winners of each group, sorted
    }

    #[test]
    fn winner_tie_breaks_to_smallest_index() {
        let g = one_group(vec![0, 1, 2]);
        let prelim = [0.9, 0.9, 0.1]; // tie between idx0 and idx1
        let (keep, _) =
            resolve_competition(&g, &prelim, CompetitionMode::WinnerTakeAll, 0.0, 2, None);
        assert_eq!(keep, vec![0]);
    }

    /// The grouping this stage used until 2026-09-22: one `Vec` per key in a `HashMap`,
    /// keys visited in sorted order, members in ascending row order. Kept here as the
    /// reference the sorted-run resolver has to reproduce exactly.
    fn resolve_via_hashmap(
        entries: &[(GroupKey, usize)],
        prelim: &[f64],
        mode: CompetitionMode,
        margin: f64,
        unique_min: usize,
        unique_ev: Option<&[f64]>,
    ) -> (Vec<usize>, Vec<(usize, usize)>) {
        let mut by_row: Vec<(GroupKey, usize)> = entries.to_vec();
        by_row.sort_unstable_by_key(|&(_, i)| i);
        let mut groups: HashMap<GroupKey, Vec<usize>> = HashMap::new();
        for (k, i) in by_row {
            groups.entry(k).or_default().push(i);
        }
        let mut group_keys: Vec<&GroupKey> = groups.keys().collect();
        group_keys.sort_unstable();
        let mut keep: Vec<usize> = Vec::new();
        let mut removed: Vec<(usize, usize)> = Vec::new();
        for gk in group_keys {
            let members = &groups[gk];
            let win = *members
                .iter()
                .min_by(|&&a, &&b| {
                    crate::stats::cmp_desc_nan_last_f64(prelim[a], prelim[b]).then(a.cmp(&b))
                })
                .unwrap();
            match mode {
                CompetitionMode::None => {
                    keep.extend(members.iter().copied());
                }
                CompetitionMode::WinnerTakeAll => {
                    keep.push(win);
                    removed.extend(
                        members
                            .iter()
                            .copied()
                            .filter(|&m| m != win)
                            .map(|m| (m, win)),
                    );
                }
                CompetitionMode::UniqueEvidence => {
                    keep.push(win);
                    let thr = unique_min as f64;
                    for &m in members {
                        if m == win {
                            continue;
                        }
                        if unique_ev.map(|u| u[m] >= thr).unwrap_or(false) {
                            keep.push(m);
                        } else {
                            removed.push((m, win));
                        }
                    }
                }
                CompetitionMode::MarginGated => {
                    keep.push(win);
                    for &m in members {
                        if m == win {
                            continue;
                        }
                        if prelim[win] - prelim[m] >= margin {
                            removed.push((m, win));
                        } else {
                            keep.push(m);
                        }
                    }
                }
            }
        }
        keep.sort_unstable();
        keep.dedup();
        (keep, removed)
    }

    #[test]
    fn sorted_run_grouping_reproduces_the_hashmap_grouping() {
        // A deterministic population with singletons, multi-member groups, ties, a NaN
        // prelim and a signed-zero pair, over all five modes.
        let n = 600usize;
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut entries: Vec<(GroupKey, usize)> = Vec::with_capacity(n);
        let mut prelim: Vec<f64> = Vec::with_capacity(n);
        let mut ev: Vec<f64> = Vec::with_capacity(n);
        for i in 0..n {
            let r = next();
            let key = (
                (r % 97) as u32,
                ((r >> 8) % 3) as u8,
                ((r >> 16) % 5) as i64,
                ((r >> 24) % 3) as i32,
            );
            entries.push((key, i));
            // Coarse quantisation so ties are common.
            prelim.push(match i {
                7 => f64::NAN,
                11 => -0.0,
                12 => 0.0,
                _ => ((r >> 32) % 11) as f64 / 10.0,
            });
            ev.push(((r >> 40) % 5) as f64);
        }
        let reference = entries.clone();
        entries.sort_unstable();
        for mode in [
            CompetitionMode::None,
            CompetitionMode::WinnerTakeAll,
            CompetitionMode::MarginGated,
            CompetitionMode::UniqueEvidence,
        ] {
            let got = resolve_competition(&entries, &prelim, mode, 0.2, 2, Some(&ev));
            let want = resolve_via_hashmap(&reference, &prelim, mode, 0.2, 2, Some(&ev));
            assert_eq!(got.0, want.0, "kept rows differ for {mode:?}");
            assert_eq!(got.1, want.1, "removal pairs differ for {mode:?}");
        }
    }

    /// A minimal features table: the 11 bookkeeping columns plus two feature columns.
    fn write_features(path: &str, n: usize) {
        let f = |g: fn(usize) -> f64| (0..n).map(g).collect::<Vec<f64>>();
        mumdia_io::table::write_table(
            path,
            vec![
                IoCol::U32("candidate_id".into(), (0..n as u32).collect()),
                IoCol::I32("peak_rank".into(), vec![0; n]),
                IoCol::Str(
                    "label".into(),
                    (0..n)
                        .map(|i| if i % 3 == 0 { "decoy" } else { "target" }.to_string())
                        .collect(),
                ),
                IoCol::U32(
                    "base_peptide_id".into(),
                    (0..n as u32).map(|i| i / 2).collect(),
                ),
                IoCol::Str(
                    "peptidoform".into(),
                    (0..n).map(|i| format!("PEP{}", i / 2)).collect(),
                ),
                IoCol::Str("protein".into(), (0..n).map(|i| format!("P{i}")).collect()),
                IoCol::F64("apex_rt".into(), f(|i| i as f64)),
                IoCol::F64("elution_lo".into(), f(|i| i as f64 - 1.0)),
                IoCol::F64("elution_hi".into(), f(|i| i as f64 + 1.0)),
                IoCol::F64("precursor_mz".into(), f(|i| 400.0 + i as f64)),
                IoCol::F64("prelim_score".into(), f(|i| (i % 7) as f64 / 7.0)),
                IoCol::F64("charge".into(), f(|i| 2.0 + (i % 2) as f64)),
                IoCol::F64("n_matched_fragments".into(), f(|i| (i % 5) as f64)),
            ],
        )
        .unwrap();
    }

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "mumdia_compete_{tag}_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn placement_key_ignores_where_a_modification_sits() {
        let key = |p: &str| {
            let mut k = String::new();
            placement_key(p, &mut k).then_some(k)
        };
        let k = key("AS[Phospho]TM[Oxidation]K").unwrap();
        assert_eq!(key("AST[Phospho]M[Oxidation]K").unwrap(), k);
        assert_eq!(key("DECOY_AST[Phospho]M[Oxidation]K").unwrap(), k);
        assert_ne!(key("AS[Phospho]T[Phospho]MK").unwrap(), k);
        assert_ne!(key("SAT[Phospho]M[Oxidation]K").unwrap(), k);
        assert_eq!(key("[Acetyl]-PEPK"), key("PEPK[Acetyl]"));
        assert_eq!(key("PEPK"), None);
    }

    #[test]
    fn single_site_per_peak_keeps_the_best_placement_of_each_peak() {
        let dir = tmp_dir("single_site");
        let (features, out) = (dir.join("f.parquet"), dir.join("c.parquet"));
        let (features, out) = (features.to_str().unwrap(), out.to_str().unwrap());
        // (peptidoform, label, charge, apex, prelim); every row elutes over apex +- 2 s.
        let rows = [
            ("AS[Phospho]TK", "target", 2.0, 100.0, 0.5), // loses to row 1
            ("AST[Phospho]K", "target", 2.0, 101.0, 0.9),
            ("AS[Phospho]TK", "decoy", 2.0, 100.0, 0.4), // other label
            ("AS[Phospho]TK", "target", 3.0, 100.0, 0.4), // other charge
            ("AS[Phospho]T[Phospho]K", "target", 2.0, 100.0, 0.4), // other composition
            ("ASTK", "target", 2.0, 100.0, 0.1),         // unmodified
            ("GS[Phospho]TK", "target", 2.0, 100.0, 0.7), // tie: the earlier row wins
            ("GST[Phospho]K", "target", 2.0, 100.0, 0.7), // loses to row 6
            ("CS[Phospho]TK", "target", 2.0, 100.0, 0.7), // elutes apart from row 9
            ("CST[Phospho]K", "target", 2.0, 110.0, 0.8),
        ];
        let n = rows.len();
        let f = |g: &dyn Fn(usize) -> f64| (0..n).map(g).collect::<Vec<f64>>();
        mumdia_io::table::write_table(
            features,
            vec![
                IoCol::U32("candidate_id".into(), (0..n as u32).collect()),
                IoCol::I32("peak_rank".into(), vec![0; n]),
                IoCol::Str("label".into(), rows.iter().map(|r| r.1.into()).collect()),
                IoCol::U32("base_peptide_id".into(), vec![0; n]),
                IoCol::Str(
                    "peptidoform".into(),
                    rows.iter().map(|r| r.0.into()).collect(),
                ),
                IoCol::Str("protein".into(), vec!["P".into(); n]),
                IoCol::F64("apex_rt".into(), f(&|i| rows[i].3)),
                IoCol::F64("elution_lo".into(), f(&|i| rows[i].3 - 2.0)),
                IoCol::F64("elution_hi".into(), f(&|i| rows[i].3 + 2.0)),
                IoCol::F64("precursor_mz".into(), vec![400.0; n]),
                IoCol::F64("prelim_score".into(), f(&|i| rows[i].4)),
                IoCol::F64("charge".into(), f(&|i| rows[i].2)),
            ],
        )
        .unwrap();
        mumdia_io::json::write_json(
            &format!("{features}.schema.json"),
            &FeatureSchema {
                feature_columns: vec!["charge".to_string()],
                schema_id: "test".to_string(),
            },
        )
        .unwrap();
        let kept = |single_site_per_peak: bool| {
            let cfg = CompeteConfig {
                single_site_per_peak,
                emit_competition_audit: true,
                ..Default::default()
            };
            let (_, rep) = compete_with(features, out, &cfg, None);
            let t = TableFile::open(out).unwrap();
            (t.u32("candidate_id").unwrap(), rep)
        };
        let (all, rep) = kept(false);
        assert_eq!(all.len(), n);
        assert!(!rep.stats.contains_key("removed_same_peak_sites"));
        let (one, rep) = kept(true);
        assert_eq!(one, vec![1, 2, 3, 4, 5, 6, 8, 9]);
        assert_eq!(rep.stats["removed_same_peak_sites"], json!(2));
        assert_eq!(rep.stats["removed"], json!(2));
        let audit = TableFile::open(&format!("{out}.compete_audit.parquet")).unwrap();
        let mut pairs: Vec<(u32, u32)> = audit
            .u32("candidate_id")
            .unwrap()
            .into_iter()
            .zip(audit.u32("winner_candidate_id").unwrap())
            .collect();
        pairs.sort_unstable();
        assert_eq!(pairs, vec![(0, 1), (7, 6)]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn passing_a_whole_batch_through_equals_taking_every_row_of_it() {
        // The pass-through branch must be indistinguishable from the `take` it replaces.
        // Row 9 is dropped in the second copy, so that batch goes through `take`; the rows
        // both copies share have to agree column for column.
        let dir = tmp_dir("passthrough");
        let src_path = dir.join("features.parquet");
        let src = src_path.to_str().unwrap();
        write_features(src, 10);
        let t = TableFile::open(src).unwrap();
        let feats = vec!["charge".to_string(), "n_matched_fragments".to_string()];

        let all_path = dir.join("all.parquet");
        let all = all_path.to_str().unwrap();
        let keep_all: Vec<usize> = (0..10).collect();
        assert_eq!(
            copy_kept_rows(&t, all, &feats, false, &keep_all, 1 << 20).unwrap(),
            10
        );

        let sub_path = dir.join("sub.parquet");
        let sub = sub_path.to_str().unwrap();
        let keep_sub: Vec<usize> = (0..9).collect();
        assert_eq!(
            copy_kept_rows(&t, sub, &feats, false, &keep_sub, 1 << 20).unwrap(),
            9
        );

        let a = TableFile::open(all).unwrap();
        let b = TableFile::open(sub).unwrap();
        assert_eq!(a.column_names(), b.column_names());
        for name in ["candidate_id", "base_peptide_id"] {
            assert_eq!(a.u32(name).unwrap()[..9], b.u32(name).unwrap()[..]);
        }
        assert_eq!(
            a.i32("peak_rank").unwrap()[..9],
            b.i32("peak_rank").unwrap()[..]
        );
        for name in ["label", "peptidoform", "protein"] {
            assert_eq!(a.str(name).unwrap()[..9], b.str(name).unwrap()[..]);
        }
        for name in [
            "apex_rt",
            "elution_lo",
            "elution_hi",
            "precursor_mz",
            "prelim_score",
            "charge",
            "n_matched_fragments",
        ] {
            assert_eq!(a.f64(name).unwrap()[..9], b.f64(name).unwrap()[..]);
        }
        // And the pass-through copy really is the input, values and order.
        assert_eq!(
            a.u32("candidate_id").unwrap(),
            (0..10u32).collect::<Vec<_>>()
        );
        assert_eq!(
            a.f64("precursor_mz").unwrap(),
            t.f64("precursor_mz").unwrap()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_competed_table_is_written_in_capped_row_groups() {
        // Rescore reads this file back a row group at a time, so the cap is its working
        // set. It is the cap the rescore handoff writes with.
        assert_eq!(COMPETED_ROW_GROUP_ROWS, 131_072);
        let dir = tmp_dir("rowgroups");
        let src_path = dir.join("features.parquet");
        let src = src_path.to_str().unwrap();
        write_features(src, 10);
        let t = TableFile::open(src).unwrap();
        let out_path = dir.join("competed.parquet");
        let out = out_path.to_str().unwrap();
        let keep: Vec<usize> = (0..10).collect();
        copy_kept_rows(&t, out, &["charge".to_string()], false, &keep, 4).unwrap();
        let file = std::fs::File::open(out).unwrap();
        let builder =
            parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
        let meta = builder.metadata();
        let sizes: Vec<i64> = (0..meta.num_row_groups())
            .map(|i| meta.row_group(i).num_rows())
            .collect();
        assert_eq!(sizes, vec![4, 4, 2]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn label_codes_match_the_string_column() {
        let dir = tmp_dir("labels");
        let p_path = dir.join("t.parquet");
        let p = p_path.to_str().unwrap();
        mumdia_io::table::write_table(
            p,
            vec![IoCol::Str(
                "label".into(),
                vec![
                    "target".to_string(),
                    "decoy".to_string(),
                    "target".to_string(),
                    "entrapment".to_string(),
                ],
            )],
        )
        .unwrap();
        let t = TableFile::open(p).unwrap();
        // The pre-2026-09-22 coding, from the materialised column.
        let want: Vec<u8> = t
            .str("label")
            .unwrap()
            .iter()
            .map(|s| match s.as_str() {
                "target" => 0u8,
                "decoy" => 1u8,
                _ => 2u8,
            })
            .collect();
        assert_eq!(label_codes(&t).unwrap(), want);
        assert_eq!(want, vec![0, 1, 0, 2]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streamed_peptidoform_ids_match_first_appearance_numbering() {
        let dir = tmp_dir("pformids");
        let p_path = dir.join("t.parquet");
        let p = p_path.to_str().unwrap();
        let pforms: Vec<String> = ["B", "A", "B", "C", "A", "C", "D"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        mumdia_io::table::write_table(p, vec![IoCol::Str("peptidoform".into(), pforms.clone())])
            .unwrap();
        let t = TableFile::open(p).unwrap();
        // The pre-2026-09-22 numbering, from the materialised column.
        let mut seen: HashMap<&str, u32> = HashMap::new();
        let want: Vec<u32> = pforms
            .iter()
            .map(|s| {
                let next = seen.len() as u32;
                *seen.entry(s.as_str()).or_insert(next)
            })
            .collect();
        assert_eq!(dense_peptidoform_ids(&t).unwrap(), want);
        assert_eq!(want, vec![0, 1, 0, 2, 1, 2, 3]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A features table as the features stage writes it: `TableWriter` row groups of
    /// `rg_rows`, the 11 bookkeeping columns plus `charge` and `n_matched_fragments` (f64,
    /// as the v2 layout keeps them) and `frag_corr` (f32, as it stores every other feature),
    /// and the schema companion naming those three as the feature columns. Rows `dups` take the
    /// peptidoform of the row two before them, which under the default
    /// `peptidoform_charge` grouping makes each a second member of that row's group (same
    /// charge parity; the callers pick rows whose label matches too). `extra` adds a column
    /// the competed schema does not have; `peak_rank = false` leaves out `peak_rank`;
    /// `nullable` stores `n_matched_fragments` as a nullable column (every value present).
    fn write_features_table(
        path: &str,
        n: usize,
        rg_rows: usize,
        dups: &[usize],
        extra: bool,
        peak_rank: bool,
        nullable: bool,
    ) {
        let f = |g: &dyn Fn(usize) -> f64| (0..n).map(g).collect::<Vec<f64>>();
        let pform = |i: usize| {
            let src = if dups.contains(&i) { i - 2 } else { i };
            format!("PEP{}", src / 2)
        };
        let mut cols = vec![IoCol::U32("candidate_id".into(), (0..n as u32).collect())];
        if peak_rank {
            cols.push(IoCol::I32("peak_rank".into(), vec![0; n]));
        }
        cols.extend([
            IoCol::Str(
                "label".into(),
                (0..n)
                    .map(|i| if i % 3 == 0 { "decoy" } else { "target" }.to_string())
                    .collect(),
            ),
            IoCol::U32(
                "base_peptide_id".into(),
                (0..n as u32).map(|i| i / 2).collect(),
            ),
            IoCol::Str("peptidoform".into(), (0..n).map(pform).collect()),
            IoCol::Str("protein".into(), (0..n).map(|i| format!("P{i}")).collect()),
            IoCol::F64("apex_rt".into(), f(&|i| i as f64)),
            IoCol::F64("elution_lo".into(), f(&|i| i as f64 - 1.0)),
            IoCol::F64("elution_hi".into(), f(&|i| i as f64 + 1.0)),
            IoCol::F64("precursor_mz".into(), f(&|i| 400.0 + i as f64)),
            IoCol::F64("prelim_score".into(), f(&|i| (i % 7) as f64 / 7.0)),
            IoCol::F64("charge".into(), f(&|i| 2.0 + (i % 2) as f64)),
        ]);
        cols.push(if nullable {
            IoCol::OptF64(
                "n_matched_fragments".into(),
                (0..n).map(|i| Some((i % 5) as f64)).collect(),
            )
        } else {
            IoCol::F64("n_matched_fragments".into(), f(&|i| (i % 5) as f64))
        });
        cols.push(IoCol::F32(
            "frag_corr".into(),
            (0..n).map(|i| (i % 11) as f32 * 0.1).collect(),
        ));
        if extra {
            cols.push(IoCol::F64("not_a_feature".into(), f(&|i| i as f64)));
        }
        let mut w = mumdia_io::table::TableWriter::new(path).with_row_group_rows(rg_rows);
        w.write_cols(cols).unwrap();
        w.close().unwrap();
        mumdia_io::json::write_json(
            &format!("{path}.schema.json"),
            &FeatureSchema {
                feature_columns: TABLE_FEATURES.iter().map(|s| s.to_string()).collect(),
                schema_id: "test".to_string(),
            },
        )
        .unwrap();
    }

    /// The feature columns of [`write_features_table`].
    const TABLE_FEATURES: [&str; 3] = ["charge", "n_matched_fragments", "frag_corr"];

    /// Every row of a parquet file as one batch, for a value-for-value comparison.
    /// [`copy_kept_rows_with`] into row groups of `row_group_rows`, without the hash.
    fn copy_kept_rows(
        t: &TableFile,
        out: &str,
        feat_names: &[String],
        synth_peak_rank: bool,
        keep: &[usize],
        row_group_rows: usize,
    ) -> Result<u64> {
        let opts = WriteOptions::new().row_group_rows(row_group_rows);
        let kept = KeptRows::from_sorted(t.nrows, keep);
        Ok(copy_kept_rows_with(t, out, feat_names, synth_peak_rank, &kept, opts)?.0)
    }

    fn whole_table(path: &str) -> RecordBatch {
        let t = mumdia_io::table::Table::read(path).unwrap();
        arrow::compute::concat_batches(&t.schema, &t.batches).unwrap()
    }

    fn compete_with(
        features: &str,
        out: &str,
        cfg: &CompeteConfig,
        features_hash: Option<&str>,
    ) -> (Written, ArtifactReport) {
        let w = run_hashed(CompeteParams {
            features,
            out,
            cfg,
            features_hash,
        })
        .unwrap();
        let rep: ArtifactReport =
            mumdia_io::json::read_json(&format!("{out}.report.json")).unwrap();
        (w, rep)
    }

    /// What the rewrite path writes for `keep`, for comparison with the fast paths.
    fn rewritten_reference(features: &str, out: &str, keep: &[usize]) {
        let t = TableFile::open(features).unwrap();
        let schema = FeatureSchema::read(features).unwrap();
        copy_kept_rows(
            &t,
            out,
            &schema.feature_columns,
            false,
            keep,
            COMPETED_ROW_GROUP_ROWS,
        )
        .unwrap();
    }

    #[test]
    fn a_table_that_keeps_every_row_is_published_as_the_features_file() {
        let dir = tmp_dir("identity");
        let feats = dir.join("features.parquet");
        let feats = feats.to_str().unwrap();
        write_features_table(feats, 21, 4, &[], false, true, false);
        let out = dir.join("competed.parquet");
        let out = out.to_str().unwrap();
        let cfg = CompeteConfig::default();
        let (w, rep) = compete_with(feats, out, &cfg, None);
        assert_eq!(rep.stats["removed"], json!(0));
        let publish = rep.stats["publish"].as_str().unwrap().to_string();
        assert!(
            publish == "hard_link" || publish == "byte_copy",
            "the identity fast path did not apply: {publish}"
        );
        // The competed file IS the features file, byte for byte, and its hash is the
        // features hash, both in the report and in what the stage returns.
        assert_eq!(std::fs::read(out).unwrap(), std::fs::read(feats).unwrap());
        let feats_hash = mumdia_io::hash::blake3_file(feats).unwrap();
        assert_eq!(rep.content_hash, feats_hash);
        assert_eq!(w.content_hash, feats_hash);
        assert_eq!(w.rows, 21);
        // And it holds exactly the values the rewrite would have written.
        let reference = dir.join("reference.parquet");
        let reference = reference.to_str().unwrap();
        rewritten_reference(feats, reference, &(0..21).collect::<Vec<_>>());
        assert_eq!(whole_table(out), whole_table(reference));
        // The schema companion is written as before.
        assert_eq!(
            FeatureSchema::read(out).unwrap().feature_columns,
            TABLE_FEATURES.to_vec()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_features_hash_a_caller_supplies_is_the_one_recorded() {
        // Published as the features bytes, the output is not hashed again: the value the
        // caller already holds (the features stage's report hash) is recorded.
        let dir = tmp_dir("given_hash");
        let feats = dir.join("features.parquet");
        let feats = feats.to_str().unwrap();
        write_features_table(feats, 9, 4, &[], false, true, false);
        let out = dir.join("competed.parquet");
        let out = out.to_str().unwrap();
        let cfg = CompeteConfig::default();
        let given = "f".repeat(64);
        let (w, rep) = compete_with(feats, out, &cfg, Some(&given));
        assert_eq!(rep.content_hash, given);
        assert_eq!(w.content_hash, given);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn competing_again_over_a_linked_output_leaves_no_temporary_file() {
        let dir = tmp_dir("rerun");
        let feats = dir.join("features.parquet");
        let feats = feats.to_str().unwrap();
        write_features_table(feats, 9, 4, &[], false, true, false);
        let out = dir.join("competed.parquet");
        let out = out.to_str().unwrap();
        let cfg = CompeteConfig::default();
        compete_with(feats, out, &cfg, None);
        compete_with(feats, out, &cfg, None);
        assert_eq!(std::fs::read(out).unwrap(), std::fs::read(feats).unwrap());
        let names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            names.iter().all(|n| !n.contains(".tmp-")),
            "a temporary file survived: {names:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn row_group_sizes(path: &str) -> Vec<usize> {
        TableFile::open(path).unwrap().row_group_rows()
    }

    #[test]
    fn a_table_that_loses_rows_is_rewritten() {
        // Rows 4 and 7 duplicate rows 2 and 5, so rows 2 and 7 are removed, one from each
        // of the two 4-row groups, and the table is rewritten.
        let dir = tmp_dir("rewrite_removed");
        let feats = dir.join("features.parquet");
        let feats = feats.to_str().unwrap();
        write_features_table(feats, 8, 4, &[4, 7], false, true, false);
        let out = dir.join("competed.parquet");
        let out = out.to_str().unwrap();
        let cfg = CompeteConfig::default();
        let (w, rep) = compete_with(feats, out, &cfg, None);
        assert_eq!(rep.stats["removed"], json!(2));
        assert_eq!(rep.stats["publish"], json!("rewritten"));
        assert_eq!(w.rows, 6);
        let keep: Vec<usize> = vec![0, 1, 3, 4, 5, 6];
        let reference = dir.join("reference.parquet");
        let reference = reference.to_str().unwrap();
        rewritten_reference(feats, reference, &keep);
        // The rewrite path is the reference path, so here even the bytes agree.
        assert_eq!(
            std::fs::read(out).unwrap(),
            std::fs::read(reference).unwrap()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_table_the_competed_schema_does_not_describe_exactly_is_rewritten() {
        // Three ways the features bytes differ from what the copy writes: a column the
        // competed table does not carry, a pre-v2 table without `peak_rank` (the copy
        // synthesises zeros), and the audit on (kept on the validated path). Each is
        // rewritten, and the rewrite is what it always was.
        let cfg = CompeteConfig::default();
        let audit = CompeteConfig {
            emit_competition_audit: true,
            ..CompeteConfig::default()
        };
        for (tag, extra, peak_rank, cfg) in [
            ("extra", true, true, &cfg),
            ("no_peak_rank", false, false, &cfg),
            ("audit", false, true, &audit),
        ] {
            let dir = tmp_dir(&format!("fallback_{tag}"));
            let feats = dir.join("features.parquet");
            let feats = feats.to_str().unwrap();
            write_features_table(feats, 9, 4, &[], extra, peak_rank, false);
            let out = dir.join("competed.parquet");
            let out = out.to_str().unwrap();
            let (w, rep) = compete_with(feats, out, cfg, None);
            assert_eq!(rep.stats["publish"], json!("rewritten"), "{tag}");
            assert_eq!(w.rows, 9, "{tag}");
            assert_eq!(rep.content_hash, mumdia_io::hash::blake3_file(out).unwrap());
            let t = TableFile::open(out).unwrap();
            assert!(!t.has_column("not_a_feature"), "{tag}");
            assert_eq!(t.i32("peak_rank").unwrap(), vec![0; 9], "{tag}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Arms one [`Fault`] on the current thread and disarms it when dropped, so a failed
    /// assertion cannot leave it armed for a later test on the same thread.
    struct Armed;

    impl Armed {
        fn new(f: Fault) -> Armed {
            FAULT.with(|c| c.set(Some(f)));
            Armed
        }
    }

    impl Drop for Armed {
        fn drop(&mut self) {
            FAULT.with(|c| c.set(None));
        }
    }

    /// Temporary files left in `dir`.
    fn leftovers(dir: &std::path::Path) -> Vec<String> {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp-"))
            .collect()
    }

    #[test]
    fn a_nullable_features_column_is_rewritten() {
        // A nullable leaf may hold a null that the rewrite turns into NaN, so the file is
        // not reused as the competed table even when, as here, it holds none. The Arrow
        // field is nullable as well, so the schema comparison already refuses it; the
        // leaf check stands behind it.
        let dir = tmp_dir("fallback_nullable");
        let feats = dir.join("features.parquet");
        let feats = feats.to_str().unwrap();
        write_features_table(feats, 9, 4, &[], false, true, true);
        let t = TableFile::open(feats).unwrap();
        assert!(!t.all_leaves_required());
        let names = FeatureSchema::read(feats).unwrap().feature_columns;
        assert!(matches!(
            features_bytes_reusable(&t, &names, false, false).unwrap(),
            Reuse::No(_)
        ));
        let out = dir.join("competed.parquet");
        let out = out.to_str().unwrap();
        let cfg = CompeteConfig::default();
        let (w, rep) = compete_with(feats, out, &cfg, Some(&"f".repeat(64)));
        assert_eq!(rep.stats["publish"], json!("rewritten"));
        assert_eq!(w.rows, 9);
        assert_eq!(rep.content_hash, mumdia_io::hash::blake3_file(out).unwrap());
        // The rewrite stores the column non-nullable, as it always did, with its values.
        let t = TableFile::open(out).unwrap();
        assert!(t.all_leaves_required());
        assert_eq!(
            t.f64("n_matched_fragments").unwrap(),
            (0..9).map(|i| (i % 5) as f64).collect::<Vec<f64>>()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_row_group_above_the_competed_cap_is_rewritten() {
        // One row group one row over the cap: reused as is, a reader of the competed table
        // would decode more per group than the cap allows, so the table is rewritten into
        // capped groups although every row is kept.
        let dir = tmp_dir("fallback_big_group");
        let feats = dir.join("features.parquet");
        let feats = feats.to_str().unwrap();
        let n = COMPETED_ROW_GROUP_ROWS + 1;
        write_features_table(feats, n, n, &[], false, true, false);
        assert_eq!(row_group_sizes(feats), vec![n]);
        let out = dir.join("competed.parquet");
        let out = out.to_str().unwrap();
        let cfg = CompeteConfig::default();
        let (w, rep) = compete_with(feats, out, &cfg, Some(&"f".repeat(64)));
        assert_eq!(rep.stats["removed"], json!(0));
        assert_eq!(rep.stats["publish"], json!("rewritten"));
        assert_eq!(w.rows, n as u64);
        assert_eq!(rep.content_hash, mumdia_io::hash::blake3_file(out).unwrap());
        assert_eq!(row_group_sizes(out), vec![COMPETED_ROW_GROUP_ROWS, 1]);
        assert_eq!(whole_table(out), whole_table(feats));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_failed_link_and_copy_falls_back_to_the_rewrite() {
        let dir = tmp_dir("fallback_publish");
        let feats = dir.join("features.parquet");
        let feats = feats.to_str().unwrap();
        write_features_table(feats, 21, 4, &[], false, true, false);
        let out = dir.join("competed.parquet");
        let out = out.to_str().unwrap();
        let cfg = CompeteConfig::default();
        let (w, rep) = {
            let _armed = Armed::new(Fault::Publish);
            compete_with(feats, out, &cfg, Some(&"f".repeat(64)))
        };
        assert_eq!(rep.stats["removed"], json!(0));
        assert_eq!(rep.stats["publish"], json!("rewritten"));
        assert_eq!(w.rows, 21);
        // Rewritten, so hashed: the caller's features hash does not describe this file.
        assert_eq!(rep.content_hash, mumdia_io::hash::blake3_file(out).unwrap());
        assert_eq!(w.content_hash, rep.content_hash);
        let reference = dir.join("reference.parquet");
        let reference = reference.to_str().unwrap();
        rewritten_reference(feats, reference, &(0..21).collect::<Vec<_>>());
        assert_eq!(
            std::fs::read(out).unwrap(),
            std::fs::read(reference).unwrap()
        );
        assert!(leftovers(&dir).is_empty(), "{:?}", leftovers(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A v1 features table: the bookkeeping columns, and every feature Float64, among them
    /// `frag_corr` with values f32 cannot represent.
    fn write_v1_features_table(path: &str, n: usize) -> Vec<f64> {
        let f = |g: &dyn Fn(usize) -> f64| (0..n).map(g).collect::<Vec<f64>>();
        let corr = f(&|i| (i % 11) as f64 * 0.1 + 1e-9);
        let cols = vec![
            IoCol::U32("candidate_id".into(), (0..n as u32).collect()),
            IoCol::I32("peak_rank".into(), vec![0; n]),
            IoCol::Str(
                "label".into(),
                (0..n)
                    .map(|i| if i % 3 == 0 { "decoy" } else { "target" }.to_string())
                    .collect(),
            ),
            IoCol::U32(
                "base_peptide_id".into(),
                (0..n as u32).map(|i| i / 2).collect(),
            ),
            IoCol::Str(
                "peptidoform".into(),
                (0..n).map(|i| format!("PEP{i}")).collect(),
            ),
            IoCol::Str("protein".into(), (0..n).map(|i| format!("P{i}")).collect()),
            IoCol::F64("apex_rt".into(), f(&|i| i as f64 * 0.3)),
            IoCol::F64("elution_lo".into(), f(&|i| i as f64 - 1.0)),
            IoCol::F64("elution_hi".into(), f(&|i| i as f64 + 1.0)),
            IoCol::F64("precursor_mz".into(), f(&|i| 400.1 + i as f64)),
            IoCol::F64("prelim_score".into(), f(&|i| (i % 7) as f64 / 7.0)),
            IoCol::F64("charge".into(), f(&|i| 2.0 + (i % 2) as f64)),
            IoCol::F64("n_matched_fragments".into(), f(&|i| (i % 5) as f64)),
            IoCol::F64("frag_corr".into(), corr.clone()),
        ];
        let mut w = mumdia_io::table::TableWriter::new(path).with_row_group_rows(1 << 16);
        w.write_cols(cols).unwrap();
        w.close().unwrap();
        mumdia_io::json::write_json(
            &format!("{path}.schema.json"),
            &FeatureSchema {
                feature_columns: TABLE_FEATURES.iter().map(|s| s.to_string()).collect(),
                schema_id: "test".to_string(),
            },
        )
        .unwrap();
        corr
    }

    #[test]
    fn a_v1_features_table_is_narrowed_into_the_v4_layout() {
        // A v1 features table stores every feature as Float64. Compete cannot publish its
        // bytes (its schema is not the v4 competed schema), so it rewrites the rows, and
        // the rewrite narrows each Float32 feature with `as f32`, the conversion rescore
        // applied to that value when it read the v3 table. The f64 columns are untouched.
        let dir = tmp_dir("v1_input");
        let feats = dir.join("features.parquet");
        let feats = feats.to_str().unwrap();
        let out = dir.join("competed.parquet");
        let out = out.to_str().unwrap();
        let corr = write_v1_features_table(feats, 50);
        let (_, rep) = compete_with(feats, out, &CompeteConfig::default(), None);
        assert_eq!(rep.stats["publish"], "rewritten");
        assert_eq!(rep.schema_version, artifact::PSMS_COMPETED.1);
        let src = TableFile::open(feats).unwrap();
        let t = TableFile::open(out).unwrap();
        assert_eq!(t.nrows, 50);
        for (name, dt) in [
            ("charge", DataType::Float64),
            ("n_matched_fragments", DataType::Float64),
            ("frag_corr", DataType::Float32),
            ("prelim_score", DataType::Float64),
        ] {
            let i = t.schema.index_of(name).unwrap();
            assert_eq!(t.schema.field(i).data_type(), &dt, "{name}");
        }
        let bits32 = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let narrowed: Vec<f32> = corr.iter().map(|&v| v as f32).collect();
        assert_eq!(bits32(&t.f32("frag_corr").unwrap()), bits32(&narrowed));
        for name in ["charge", "n_matched_fragments", "precursor_mz", "apex_rt"] {
            assert_eq!(src.f64(name).unwrap(), t.f64(name).unwrap(), "{name}");
        }
        // The widening getter reads the narrowed column as its f32 values, exactly.
        let widened: Vec<f64> = narrowed.iter().map(|&v| f64::from(v)).collect();
        assert_eq!(t.f64_widening("frag_corr").unwrap(), widened);
        // Competing the v4 table again reuses its bytes.
        let again = dir.join("again.parquet");
        let (_, rep) = compete_with(
            out,
            again.to_str().unwrap(),
            &CompeteConfig::default(),
            None,
        );
        assert_ne!(rep.stats["publish"], "rewritten");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn conform_narrows_widens_and_refuses_other_conversions() {
        let f32_field = Field::new("x", DataType::Float32, false);
        let f64_field = Field::new("x", DataType::Float64, false);
        let src64: ArrayRef = Arc::new(Float64Array::from(vec![Some(0.1), None, Some(3.5)]));
        let a = conform(src64, &f32_field).unwrap();
        let a = a.as_any().downcast_ref::<Float32Array>().unwrap();
        assert_eq!(a.null_count(), 0);
        assert_eq!(a.value(0).to_bits(), (0.1f64 as f32).to_bits());
        assert_eq!(a.value(1).to_bits(), (f64::NAN as f32).to_bits());
        assert_eq!(a.value(2), 3.5);
        let src32: ArrayRef = Arc::new(Float32Array::from(vec![Some(0.1f32), None]));
        let b = conform(src32.clone(), &f64_field).unwrap();
        let b = b.as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(b.value(0), f64::from(0.1f32));
        assert!(b.value(1).is_nan() && b.null_count() == 0);
        // Same type: the null policy of `densify`, now with an f32 arm.
        let c = conform(src32, &f32_field).unwrap();
        let c = c.as_any().downcast_ref::<Float32Array>().unwrap();
        assert_eq!(c.null_count(), 0);
        assert_eq!(c.value(0), 0.1f32);
        assert!(c.value(1).is_nan());
        let ints: ArrayRef = Arc::new(Int32Array::from(vec![1, 2]));
        assert!(conform(ints, &f32_field).is_err());
    }

    #[test]
    fn a_feature_column_that_is_not_a_float_is_refused() {
        let dir = tmp_dir("int_feature");
        let feats = dir.join("features.parquet");
        let feats = feats.to_str().unwrap();
        write_features_table(feats, 8, 1 << 16, &[], false, true, false);
        // Rewrite `frag_corr` as an i32 column under the same name.
        let t = mumdia_io::table::Table::read(feats).unwrap();
        let mut cols: Vec<ArrayRef> = Vec::new();
        let mut fields: Vec<Field> = Vec::new();
        for (i, f) in t.schema.fields().iter().enumerate() {
            let col = arrow::compute::concat(
                &t.batches
                    .iter()
                    .map(|b| b.column(i).as_ref())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            if f.name() == "frag_corr" {
                fields.push(Field::new("frag_corr", DataType::Int32, false));
                cols.push(Arc::new(Int32Array::from(vec![1; 8])));
            } else {
                fields.push(f.as_ref().clone());
                cols.push(col);
            }
        }
        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(schema, cols).unwrap();
        let bad = dir.join("bad.parquet");
        let bad = bad.to_str().unwrap();
        mumdia_io::table::write_batches(bad, batch.schema(), &[batch]).unwrap();
        std::fs::copy(format!("{feats}.schema.json"), format!("{bad}.schema.json")).unwrap();
        let e = run(CompeteParams {
            features: bad,
            out: dir.join("out.parquet").to_str().unwrap(),
            cfg: &CompeteConfig::default(),
            features_hash: None,
        })
        .unwrap_err();
        let msg = format!("{e:#}");
        assert!(
            msg.contains("'frag_corr' is Int32") && msg.contains("Float32 or Float64"),
            "{msg}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pform_interner_handles_growth_rehash_and_matches_hashmap() {
        let mut interner = PformInterner::for_rows(8); // tiny initial slot table -> multiple rehashes
        let mut ref_map: HashMap<String, u32> = HashMap::new();
        let mut inputs: Vec<String> = vec![
            "".to_string(),
            "PEPTIDE".to_string(),
            "M[+15.9949]ÄÖÜβ".to_string(),
            "".to_string(),
            "M[+15.9949]ÄÖÜβ".to_string(),
        ];
        for i in 0..12_000usize {
            inputs.push(format!("PF{}_{}", i % 4_500, "K".repeat(i % 7)));
        }
        // Replay a subset in reverse to verify lookup after multiple rehashes.
        for i in (0..4_500usize).step_by(3) {
            inputs.push(format!("PF{}_{}", i, "K".repeat(i % 7)));
        }
        for s in &inputs {
            let got = interner.intern(s.as_bytes()).unwrap();
            let next_id = ref_map.len() as u32;
            let want = *ref_map.entry(s.clone()).or_insert(next_id);
            assert_eq!(got, want, "mismatch for {s:?}");
        }
        assert_eq!(interner.count as usize, ref_map.len());
        assert!(interner.slots.len() > 16);
    }

    #[test]
    fn compact_entry_promotes_to_wide_on_charge_overflow() {
        let mut buf = EntryBuf::Compact(Vec::new());
        let charges = [
            2.0f64,
            40_000.0,
            -40_000.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for (i, &c) in charges.iter().enumerate() {
            buf.push_pform_charge(0, 0, c.round() as i64, 0, i as u32);
        }
        assert!(matches!(buf, EntryBuf::Wide(_)));
        buf.sort_parallel();
        let ordered_rows: Vec<usize> = match &buf {
            EntryBuf::Wide(v) => v.iter().map(|e| e.row as usize).collect(),
            EntryBuf::Compact(_) => panic!("expected Wide after overflow"),
        };
        let mut ref_entries: Vec<(GroupKey, usize)> = charges
            .iter()
            .enumerate()
            .map(|(i, &c)| ((0u32, 0u8, c.round() as i64, 0i32), i))
            .collect();
        ref_entries.sort_unstable();
        let ref_rows: Vec<usize> = ref_entries.iter().map(|&(_, r)| r).collect();
        assert_eq!(ordered_rows, ref_rows);

        // End-to-end `run_hashed` check with duplicate extreme charges.
        let dir = tmp_dir("charge_overflow");
        let feats = dir.join("features.parquet");
        let feats_s = feats.to_str().unwrap();
        let n = 6usize;
        let cols = vec![
            IoCol::U32("candidate_id".into(), (0..n as u32).collect()),
            IoCol::I32("peak_rank".into(), vec![0; n]),
            IoCol::Str("label".into(), vec!["target".to_string(); n]),
            IoCol::U32("base_peptide_id".into(), (0..n as u32).collect()),
            IoCol::Str(
                "peptidoform".into(),
                vec!["A", "A", "B", "C", "D", "E"]
                    .into_iter()
                    .map(String::from)
                    .collect(),
            ),
            IoCol::Str("protein".into(), vec!["P".to_string(); n]),
            IoCol::F64("apex_rt".into(), (0..n).map(|i| i as f64).collect()),
            IoCol::F64(
                "elution_lo".into(),
                (0..n).map(|i| i as f64 - 1.0).collect(),
            ),
            IoCol::F64(
                "elution_hi".into(),
                (0..n).map(|i| i as f64 + 1.0).collect(),
            ),
            IoCol::F64("precursor_mz".into(), vec![500.0; n]),
            IoCol::F64("prelim_score".into(), vec![0.1, 0.9, 0.5, 0.5, 0.5, 0.5]),
            IoCol::F64(
                "charge".into(),
                vec![
                    40_000.0,
                    40_000.0,
                    -40_000.0,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NAN,
                ],
            ),
            IoCol::F64("n_matched_fragments".into(), vec![4.0; n]),
            IoCol::F32("frag_corr".into(), vec![0.5; n]),
        ];
        let mut w = mumdia_io::table::TableWriter::new(feats_s).with_row_group_rows(16);
        w.write_cols(cols).unwrap();
        w.close().unwrap();
        mumdia_io::json::write_json(
            &format!("{feats_s}.schema.json"),
            &FeatureSchema {
                feature_columns: TABLE_FEATURES.iter().map(|s| s.to_string()).collect(),
                schema_id: "test".to_string(),
            },
        )
        .unwrap();
        let out = dir.join("out.parquet");
        let cfg = CompeteConfig {
            mode: CompetitionMode::WinnerTakeAll,
            group_by: CompeteGroupBy::PeptidoformCharge,
            ..CompeteConfig::default()
        };
        let (written, rep) = compete_with(feats_s, out.to_str().unwrap(), &cfg, None);
        assert_eq!(written.rows, 5);
        assert_eq!(rep.stats["removed"], json!(1));
        assert_eq!(
            TableFile::open(out.to_str().unwrap())
                .unwrap()
                .u32("candidate_id")
                .unwrap(),
            vec![1, 2, 3, 4, 5]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mode_none_and_all_singleton_fast_paths_preserve_output_and_warnings() {
        let dir = tmp_dir("fast_paths");
        let feats = dir.join("features.parquet");
        let feats_s = feats.to_str().unwrap();
        write_features_table(feats_s, 10, 4, &[4, 7], false, true, false);

        // Mode::None keeps all rows (even duplicates) and publishes features bytes directly.
        let out_none = dir.join("none.parquet");
        let cfg_none = CompeteConfig {
            mode: CompetitionMode::None,
            ..CompeteConfig::default()
        };
        let (w_none, rep_none) = compete_with(feats_s, out_none.to_str().unwrap(), &cfg_none, None);
        assert_eq!(w_none.rows, 10);
        assert_eq!(rep_none.stats["removed"], json!(0));
        let publish = rep_none.stats["publish"].as_str().unwrap();
        assert!(
            publish == "hard_link" || publish == "byte_copy",
            "{publish}"
        );
        assert_eq!(
            whole_table(out_none.to_str().unwrap()),
            whole_table(feats_s)
        );

        // Mode::None with audit emits a 0-row audit sidecar.
        let out_none_audit = dir.join("none_audit.parquet");
        let cfg_none_audit = CompeteConfig {
            mode: CompetitionMode::None,
            emit_competition_audit: true,
            ..CompeteConfig::default()
        };
        compete_with(
            feats_s,
            out_none_audit.to_str().unwrap(),
            &cfg_none_audit,
            None,
        );
        let audit_t = TableFile::open(&format!(
            "{}.compete_audit.parquet",
            out_none_audit.display()
        ))
        .unwrap();
        assert_eq!(audit_t.nrows, 0);

        // Mode::None still rejects missing/mistyped schema columns (here missing `charge`).
        let no_charge = dir.join("no_charge.parquet");
        let no_charge_s = no_charge.to_str().unwrap();
        mumdia_io::table::write_table(
            no_charge_s,
            vec![
                IoCol::U32("candidate_id".into(), vec![0]),
                IoCol::I32("peak_rank".into(), vec![0]),
                IoCol::Str("label".into(), vec!["target".into()]),
                IoCol::U32("base_peptide_id".into(), vec![0]),
                IoCol::Str("peptidoform".into(), vec!["A".into()]),
                IoCol::Str("protein".into(), vec!["P".into()]),
                IoCol::F64("apex_rt".into(), vec![1.0]),
                IoCol::F64("elution_lo".into(), vec![0.0]),
                IoCol::F64("elution_hi".into(), vec![2.0]),
                IoCol::F64("precursor_mz".into(), vec![500.0]),
                IoCol::F64("prelim_score".into(), vec![1.0]),
            ],
        )
        .unwrap();
        mumdia_io::json::write_json(
            &format!("{no_charge_s}.schema.json"),
            &FeatureSchema {
                feature_columns: Vec::new(),
                schema_id: "test".into(),
            },
        )
        .unwrap();
        assert!(run(CompeteParams {
            features: no_charge_s,
            out: dir.join("bad_out.parquet").to_str().unwrap(),
            cfg: &cfg_none,
            features_hash: None,
        })
        .is_err());

        // All-singleton UniqueEvidence keeps every row (skipping prelim_score read) and succeeds.
        let single = dir.join("single.parquet");
        let single_s = single.to_str().unwrap();
        write_features_table(single_s, 10, 4, &[], false, true, false);
        let cfg_ue = CompeteConfig {
            mode: CompetitionMode::UniqueEvidence,
            unique_evidence_min_fragments: 0,
            ..CompeteConfig::default()
        };
        let out_ue = dir.join("ue.parquet");
        let (w_ue, rep_ue) = compete_with(single_s, out_ue.to_str().unwrap(), &cfg_ue, None);
        assert_eq!(w_ue.rows, 10);
        assert_eq!(rep_ue.stats["removed"], json!(0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unique_evidence_in_place_matches_three_vec_formula_and_handles_invalid_preferred_col() {
        let dir = tmp_dir("ue_inplace");
        let ref_ev = |nm: &[f64], cf: &[f64]| -> Vec<f64> {
            nm.iter()
                .zip(cf)
                .map(|(n, c)| n * (1.0 - c).clamp(0.0, 1.0))
                .collect()
        };
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let nm = vec![4.0, 5.0, 2.0, 0.0, f64::NAN];

        // Float64 with null.
        let p64 = dir.join("f64.parquet").display().to_string();
        let cf64 = vec![Some(0.25), None, Some(1.5), Some(-0.2), Some(0.5)];
        mumdia_io::table::write_table(
            &p64,
            vec![
                IoCol::F64("n_matched_fragments".into(), nm.clone()),
                IoCol::OptF64("peak_contested_frac".into(), cf64.clone()),
            ],
        )
        .unwrap();
        let want64 = ref_ev(&nm, &[0.25, f64::NAN, 1.5, -0.2, 0.5]);
        assert_eq!(
            bits(
                &unique_evidence_with_source(&TableFile::open(&p64).unwrap())
                    .unwrap()
                    .0
            ),
            bits(&want64)
        );

        // Float32 with null.
        let p32 = dir.join("f32.parquet").display().to_string();
        let cf32 = vec![Some(0.25f32), None, Some(0.75), Some(0.0), Some(0.5)];
        mumdia_io::table::write_table(
            &p32,
            vec![
                IoCol::F64("n_matched_fragments".into(), nm.clone()),
                IoCol::OptF32("peak_contested_frac".into(), cf32),
            ],
        )
        .unwrap();
        let want32 = ref_ev(&nm, &[0.25, f64::NAN, 0.75, 0.0, 0.5]);
        assert_eq!(
            bits(
                &unique_evidence_with_source(&TableFile::open(&p32).unwrap())
                    .unwrap()
                    .0
            ),
            bits(&want32)
        );

        // Int32.
        let pi32 = dir.join("i32.parquet").display().to_string();
        mumdia_io::table::write_table(
            &pi32,
            vec![
                IoCol::F64("n_matched_fragments".into(), vec![4.0, 5.0, 2.0]),
                IoCol::I32("peak_contested_frac".into(), vec![0, 1, -1]),
            ],
        )
        .unwrap();
        assert_eq!(
            bits(
                &unique_evidence_with_source(&TableFile::open(&pi32).unwrap())
                    .unwrap()
                    .0
            ),
            bits(&ref_ev(&[4.0, 5.0, 2.0], &[0.0, 1.0, -1.0]))
        );

        // Invalid preferred `peak_contested_frac` (Utf8) and null-bearing OptI32 fall back cleanly
        // to uncorrupted `contested_frac`.
        let p_utf8 = dir.join("bad_pref_utf8.parquet").display().to_string();
        mumdia_io::table::write_table(
            &p_utf8,
            vec![
                IoCol::F64("n_matched_fragments".into(), vec![4.0, 6.0]),
                IoCol::Str("peak_contested_frac".into(), vec!["x".into(), "y".into()]),
                IoCol::F64("contested_frac".into(), vec![0.5, 0.25]),
            ],
        )
        .unwrap();
        assert_eq!(
            unique_evidence_with_source(&TableFile::open(&p_utf8).unwrap())
                .unwrap()
                .0,
            vec![2.0, 4.5]
        );

        let p_null_i32 = dir.join("bad_pref_null_i32.parquet").display().to_string();
        mumdia_io::table::write_table(
            &p_null_i32,
            vec![
                IoCol::F64("n_matched_fragments".into(), vec![4.0, 6.0]),
                IoCol::OptI32("peak_contested_frac".into(), vec![Some(1), None]),
                IoCol::F64("contested_frac".into(), vec![0.25, 0.5]),
            ],
        )
        .unwrap();
        assert_eq!(
            unique_evidence_with_source(&TableFile::open(&p_null_i32).unwrap())
                .unwrap()
                .0,
            vec![3.0, 3.0]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kept_rows_bitset_matches_sorted_vec_across_batch_boundaries() {
        let n = COPY_BATCH_ROWS + 137; // spans multiple 64-bit words + partial last word
        let keep_vec: Vec<usize> = (0..n)
            .filter(|&r| r % 3 == 0 || r == 63 || r == 64 || r == COPY_BATCH_ROWS - 1 || r == n - 1)
            .collect();
        let kept = KeptRows::from_sorted(n, &keep_vec);
        assert_eq!(kept.len(), keep_vec.len());
        assert_eq!(kept.to_vec(), keep_vec);
        // Check `count_range` across word and batch boundaries against linear filter.
        for &(s, e) in &[
            (0usize, 0usize),
            (0, 64),
            (63, 65),
            (0, 128),
            (63, 195),
            (COPY_BATCH_ROWS - 5, n),
            (0, n),
        ] {
            let want = keep_vec.iter().filter(|&&r| r >= s && r < e).count();
            assert_eq!(kept.count_range(s, e), want, "range {s}..{e}");
        }
        // Check `KeptRows::All` agrees with full bitset in `copy_kept_rows_with`.
        let dir = tmp_dir("kept_bits");
        let feats = dir.join("features.parquet").display().to_string();
        write_features(feats.as_str(), 135);
        let t = TableFile::open(&feats).unwrap();
        let sub_keep: Vec<usize> = (0..135).filter(|&r| r % 2 == 1 || r == 64).collect();
        let out_bits = dir.join("bits.parquet").display().to_string();
        let out_all = dir.join("all.parquet").display().to_string();
        let feat_names = vec!["charge".to_string(), "n_matched_fragments".to_string()];
        let kb = KeptRows::from_sorted(135, &sub_keep);
        assert_eq!(
            copy_kept_rows_with(
                &t,
                &out_bits,
                &feat_names,
                false,
                &kb,
                WriteOptions::new().row_group_rows(32),
            )
            .unwrap()
            .0 as usize,
            sub_keep.len()
        );
        assert_eq!(
            TableFile::open(&out_bits)
                .unwrap()
                .u32("candidate_id")
                .unwrap(),
            sub_keep.iter().map(|&r| r as u32).collect::<Vec<_>>()
        );
        assert_eq!(
            copy_kept_rows_with(
                &t,
                &out_all,
                &feat_names,
                false,
                &KeptRows::All(135),
                WriteOptions::new().row_group_rows(64),
            )
            .unwrap()
            .0,
            135
        );
        assert_eq!(
            TableFile::open(&out_all)
                .unwrap()
                .u32("candidate_id")
                .unwrap(),
            (0..135u32).collect::<Vec<_>>()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
