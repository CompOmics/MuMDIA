//! Stage C `mumdia predict-frag`: spectral library generation
//! (docs/06_predict_frag_index_matchers.md). Experiment-wide and run-independent.
//! Computes precursor and b/y fragment m/z from the UniMod-backed mass model,
//! predicted fragment intensities and iRT (native or MS2PIP/DeepLC sidecars over
//! the file contract), keeps top-N fragments, and assigns `candidate_id` as the
//! precursor-m/z sort key so the extractor's index build is a contiguous range
//! (docs/09_extract.md).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use arrow::array::{
    Float32Array, Float64Array, Int32Array, StringArray, StringBuilder, UInt32Array,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use mumdia_core::config::{FragPredictorKind, ImPredictorKind, PredictFragConfig, RtPredictorKind};
use mumdia_core::mass::{parse_peptidoform_into, Fragment, IonType, ParsedPeptidoform};
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{
    require_no_nulls, write_table_chunked_hashed, BatchWriter, Col, StrBatch, StrInterner,
    TableFile, WriteOptions, WRITE_TABLE_CHUNK_ROWS,
};
use rayon::prelude::*;
use serde_json::json;
use tracing::info;

use crate::predict::{native_irt, NATIVE_FRAG, NATIVE_RT};
use crate::sidecar::{self, FragPred, PackedFragKey};

pub struct PredictFragParams<'a> {
    pub peptidoforms: &'a str,
    pub out_precursors: &'a str,
    pub out_fragments: &'a str,
    pub cfg: &'a PredictFragConfig,
    pub work_dir: &'a str,
    /// Write the native retention-time model's iRT in place of DeepLC's, because the caller
    /// will re-predict every row with the multi-head calibration before anything reads it
    /// (`predict_frag.defer_deeplc_to_multihead`). Only an orchestrator that runs that
    /// calibration, and checks afterwards that it re-predicted every row, may set it; the
    /// library's model identity then says the iRT is a placeholder.
    pub rt_placeholder: bool,
    /// The run this library is built for reads spectra with per-peak 1/K0
    /// (`instrument::input_has_im`), which is what `predict_frag.im_predictor = auto`
    /// resolves on ([`PredictFragConfig::im_predictor_for`]). False for a build with no run,
    /// such as a standalone `predict-frag`.
    pub run_has_im: bool,
}

/// One kept library fragment in 16 bytes (replaces 24 B `Fragment` + 8 B dup `f_mz` +
/// 4 B `f_cid` + 4 B `f_int` + 4 B `f_card` = 44 B/frag).
#[derive(Clone, Copy, Debug)]
struct KeptFrag {
    mz: f64,
    intensity: f32,
    /// Bit 31: ion_type (0 = B, 1 = Y).
    /// Bits 15..31: ordinal (u16, 0..=65535).
    /// Bits 0..15: charge (0..=32767).
    meta: u32,
}

const _: () = assert!(std::mem::size_of::<KeptFrag>() == 16);

impl KeptFrag {
    #[inline]
    fn new(f: &Fragment, intensity: f32) -> Self {
        let ion_bit: u32 = match f.ion_type {
            IonType::B => 0,
            IonType::Y => 1,
        };
        let ord = u16::try_from(f.ordinal).expect("fragment ordinal fits in u16") as u32;
        let chg = u16::try_from(f.charge)
            .ok()
            .filter(|&c| c <= 0x7FFF)
            .expect("fragment charge fits in 15-bit unsigned") as u32;
        Self {
            mz: f.mz,
            intensity,
            meta: (ion_bit << 31) | (ord << 15) | chg,
        }
    }

    #[inline]
    fn ion_type(self) -> IonType {
        if (self.meta >> 31) != 0 {
            IonType::Y
        } else {
            IonType::B
        }
    }

    #[inline]
    fn ordinal(self) -> u32 {
        (self.meta >> 15) & 0xFFFF
    }

    #[inline]
    fn charge(self) -> i16 {
        (self.meta & 0x7FFF) as i16
    }
}

/// Paged flat fragment store: 64 MiB slabs (4,194,304 `KeptFrag`s each), zero per-candidate
/// heap allocations and zero multi-GB Vec-doubling spikes.
/// Span `u64`: bits 40..64 = slab_idx (24 bits), bits 16..40 = offset (24 bits), bits 0..16 = len (16 bits).
const FRAG_SLAB_CAP: usize = 1 << 22;

struct SlabFragStore {
    slabs: Vec<Vec<KeptFrag>>,
}

impl SlabFragStore {
    fn new() -> Self {
        Self { slabs: Vec::new() }
    }

    fn push_slice(&mut self, frags: &[KeptFrag]) -> u64 {
        let len = frags.len();
        if len == 0 {
            return 0;
        }
        assert!(
            len <= u16::MAX as usize,
            "candidate kept-fragment count exceeds u16::MAX"
        );
        let need_new = self
            .slabs
            .last()
            .is_none_or(|s| s.len() + len > FRAG_SLAB_CAP);
        if need_new {
            let cap = if self.slabs.is_empty() {
                len.clamp(4096, FRAG_SLAB_CAP)
            } else {
                FRAG_SLAB_CAP.max(len)
            };
            self.slabs.push(Vec::with_capacity(cap));
        }
        let slab_idx = self.slabs.len() - 1;
        assert!(slab_idx < (1 << 24), "SlabFragStore slab index overflow");
        let slab = &mut self.slabs[slab_idx];
        let off = slab.len();
        assert!(off < (1 << 24), "SlabFragStore offset overflow");
        slab.extend_from_slice(frags);
        ((slab_idx as u64) << 40) | ((off as u64) << 16) | (len as u64)
    }

    #[inline]
    fn get(&self, span: u64) -> &[KeptFrag] {
        let len = (span & 0xFFFF) as usize;
        if len == 0 {
            return &[];
        }
        let slab = (span >> 40) as usize;
        let off = ((span >> 16) & 0xFF_FFFF) as usize;
        &self.slabs[slab][off..off + len]
    }
}

#[inline]
fn frag_span_len(span: u64) -> usize {
    (span & 0xFFFF) as usize
}

/// Paged flat UTF-8 store for peptidoforms: 64 MiB slabs, 8 B/row `u64` span
/// (bits 44..64 = slab 20 bits, bits 18..44 = offset 26 bits, bits 0..18 = len 18 bits <= 262,143 B).
const STR_SLAB_CAP: usize = 1 << 26;

struct SlabStringStore {
    slabs: Vec<String>,
    spans: Vec<u64>,
}

impl SlabStringStore {
    fn with_capacity(nrows: usize) -> Self {
        Self {
            slabs: Vec::new(),
            spans: Vec::with_capacity(nrows),
        }
    }

    fn push(&mut self, s: &str) -> Result<()> {
        if s.len() >= (1 << 18) {
            bail!(
                "predict-frag: peptidoform length {} bytes exceeds SlabStringStore limit ({})",
                s.len(),
                (1 << 18) - 1
            );
        }
        if s.is_empty() {
            self.spans.push(0);
            return Ok(());
        }
        let need_new = self
            .slabs
            .last()
            .is_none_or(|slab| slab.len() + s.len() > STR_SLAB_CAP);
        if need_new {
            let cap = if self.slabs.is_empty() {
                s.len().clamp(4096, STR_SLAB_CAP)
            } else {
                STR_SLAB_CAP
            };
            self.slabs.push(String::with_capacity(cap));
        }
        let slab_idx = self.slabs.len() - 1;
        if slab_idx >= (1 << 20) {
            bail!("predict-frag: SlabStringStore slab index overflow");
        }
        let slab = &mut self.slabs[slab_idx];
        let off = slab.len();
        debug_assert!(off < (1 << 26));
        slab.push_str(s);
        self.spans
            .push(((slab_idx as u64) << 44) | ((off as u64) << 18) | (s.len() as u64));
        Ok(())
    }

    #[inline]
    fn get(&self, i: usize) -> &str {
        let span = self.spans[i];
        let len = (span & 0x3_FFFF) as usize;
        if len == 0 {
            return "";
        }
        let slab = (span >> 44) as usize;
        let off = ((span >> 18) & 0x3FF_FFFF) as usize;
        &self.slabs[slab][off..off + len]
    }
}

enum InternedIds {
    U8(Vec<u8>),
    U32(Vec<u32>),
}

impl InternedIds {
    fn with_capacity(cap: usize) -> Self {
        Self::U8(Vec::with_capacity(cap))
    }

    fn push(&mut self, id: u32) {
        match self {
            Self::U8(v) => {
                if let Ok(b) = u8::try_from(id) {
                    v.push(b);
                } else {
                    let mut wide = Vec::with_capacity(v.len().saturating_add(1));
                    wide.extend(v.iter().map(|&x| u32::from(x)));
                    wide.push(id);
                    *self = Self::U32(wide);
                }
            }
            Self::U32(v) => v.push(id),
        }
    }

    #[inline]
    fn get(&self, i: usize) -> usize {
        match self {
            Self::U8(v) => usize::from(v[i]),
            Self::U32(v) => v[i] as usize,
        }
    }
}

struct BitSet(Vec<u64>);

impl BitSet {
    fn new(bits: usize) -> Self {
        Self(vec![0u64; bits.div_ceil(64)])
    }

    fn new_ones(bits: usize) -> Self {
        let mut words = vec![!0u64; bits.div_ceil(64)];
        let rem = bits & 63;
        if rem != 0 {
            if let Some(last) = words.last_mut() {
                *last = (1u64 << rem) - 1;
            }
        }
        Self(words)
    }

    #[inline]
    fn get(&self, i: usize) -> bool {
        (self.0[i >> 6] & (1u64 << (i & 63))) != 0
    }

    #[inline]
    fn set(&mut self, i: usize) {
        self.0[i >> 6] |= 1u64 << (i & 63);
    }

    #[inline]
    fn clear(&mut self, i: usize) {
        self.0[i >> 6] &= !(1u64 << (i & 63));
    }
}

#[inline]
fn is_alive(alive: &Option<BitSet>, i: usize) -> bool {
    alive.as_ref().is_none_or(|m| m.get(i))
}

/// Compact SoA candidate table (~52 B/row while sidecars run, vs ~520-670 B/row for `Vec<Raw>`).
struct Candidates {
    pf_id: Vec<u32>,
    base_id: Vec<u32>,
    charge: Vec<i32>,
    precursor_mz: Vec<f64>,
    pforms: SlabStringStore,
    label_id: InternedIds,
    label_vals: Vec<String>,
    prot_id: Vec<u32>,
    prot_vals: Vec<String>,
    irt: Vec<f32>,
    im: Vec<Option<f64>>,
}

impl Candidates {
    fn with_capacity(nrows: usize) -> Self {
        Self {
            pf_id: Vec::with_capacity(nrows),
            base_id: Vec::with_capacity(nrows),
            charge: Vec::with_capacity(nrows),
            precursor_mz: Vec::with_capacity(nrows),
            pforms: SlabStringStore::with_capacity(nrows),
            label_id: InternedIds::with_capacity(nrows),
            label_vals: Vec::new(),
            prot_id: Vec::with_capacity(nrows),
            prot_vals: Vec::new(),
            irt: Vec::with_capacity(nrows),
            im: Vec::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.pf_id.len()
    }

    #[inline]
    fn pform(&self, i: usize) -> &str {
        self.pforms.get(i)
    }
}

pub fn run(p: PredictFragParams) -> Result<(u64, u64)> {
    run_hashed(p).map(|(prec, frag)| (prec.rows, frag.rows))
}

/// The schema a precursor-library table on disk records: version 2 when it carries
/// `predicted_im`, else version 1 (`artifact::fragment_library_precursors`). Read from the
/// parquet footer, so every site that records a library, whether predict-frag, an importer,
/// a DeepLC rewrite or a sub-library wrote it, records the version that was written.
pub fn precursors_schema(path: &str) -> Result<(&'static str, u32)> {
    let has_im = mumdia_io::table::column_names(path)?
        .iter()
        .any(|c| c == "predicted_im");
    Ok(artifact::fragment_library_precursors(has_im))
}

/// [`run`], returning each output's row count and the content hash its report records
/// (precursors, then fragments), so an orchestrator can record both artifacts without
/// reading and hashing them again.
pub fn run_hashed(p: PredictFragParams) -> Result<(Written, Written)> {
    let t0 = Instant::now();
    let t = TableFile::open(p.peptidoforms)?;
    // `candidate_id` is the row index in a u32 column.
    super::digest::ensure_ids_fit("predict-frag", "candidates", t.nrows, u32::MAX as usize)?;

    let compute_native_rt_now = matches!(p.cfg.rt_predictor, RtPredictorKind::Native)
        || (matches!(p.cfg.rt_predictor, RtPredictorKind::Deeplc) && p.rt_placeholder);
    let mut cands = Candidates::with_capacity(t.nrows);
    let mut label_interner = StrInterner::new();
    let mut prot_interner = StrInterner::new();
    let mut n_parse_err = 0u64;

    // Phase A: stream 65,536-row batches directly into SoA `Candidates` using thread-local
    // reusable `ParsedPeptidoform` buffers (zero retained parsed structs, zero per-row Strings).
    enum RowEval {
        Keep { mz: f64, irt: f32 },
        ParseErr,
        Empty,
    }
    let cols = [
        "id",
        "base_peptide_id",
        "peptidoform",
        "charge",
        "label",
        "protein",
    ];
    let reader = t.batches_dict(Some(&cols), WRITE_TABLE_CHUNK_ROWS, &["label", "protein"])?;
    let mut row_offset = 0usize;
    for batch in reader {
        let batch = batch?;
        let schema = batch.schema();
        let i_pf = schema
            .index_of("id")
            .with_context(|| format!("missing column 'id' in {}", p.peptidoforms))?;
        let i_base = schema
            .index_of("base_peptide_id")
            .with_context(|| format!("missing column 'base_peptide_id' in {}", p.peptidoforms))?;
        let i_pform = schema
            .index_of("peptidoform")
            .with_context(|| format!("missing column 'peptidoform' in {}", p.peptidoforms))?;
        let i_chg = schema
            .index_of("charge")
            .with_context(|| format!("missing column 'charge' in {}", p.peptidoforms))?;
        let i_label = schema
            .index_of("label")
            .with_context(|| format!("missing column 'label' in {}", p.peptidoforms))?;
        let i_prot = schema
            .index_of("protein")
            .with_context(|| format!("missing column 'protein' in {}", p.peptidoforms))?;

        let c_pf = batch
            .column(i_pf)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'id' in {} is not u32", p.peptidoforms))?;
        let c_base = batch
            .column(i_base)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| {
                anyhow::anyhow!("column 'base_peptide_id' in {} is not u32", p.peptidoforms)
            })?;
        let c_pform = batch
            .column(i_pform)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| {
                anyhow::anyhow!("column 'peptidoform' in {} is not utf8", p.peptidoforms)
            })?;
        let c_chg = batch
            .column(i_chg)
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'charge' in {} is not i32", p.peptidoforms))?;
        let c_label = StrBatch::of(batch.column(i_label))
            .ok_or_else(|| anyhow::anyhow!("column 'label' in {} is not utf8", p.peptidoforms))?;
        let c_prot = StrBatch::of(batch.column(i_prot))
            .ok_or_else(|| anyhow::anyhow!("column 'protein' in {} is not utf8", p.peptidoforms))?;

        require_no_nulls(c_pf, "id", p.peptidoforms, row_offset)?;
        require_no_nulls(c_base, "base_peptide_id", p.peptidoforms, row_offset)?;
        require_no_nulls(c_pform, "peptidoform", p.peptidoforms, row_offset)?;
        require_no_nulls(c_chg, "charge", p.peptidoforms, row_offset)?;

        let pf_vals = c_pf.values();
        let base_vals = c_base.values();
        let chg_vals = c_chg.values();
        let n_batch = batch.num_rows();

        let evals: Vec<RowEval> = (0..n_batch)
            .into_par_iter()
            .map_init(ParsedPeptidoform::default, |parsed, k| {
                if parse_peptidoform_into(c_pform.value(k), parsed).is_err() {
                    return RowEval::ParseErr;
                }
                if !parsed.has_fragments() {
                    return RowEval::Empty;
                }
                let mz = parsed.precursor_mz(chg_vals[k]);
                let irt = if compute_native_rt_now {
                    native_irt(parsed)
                } else {
                    0.0
                };
                RowEval::Keep { mz, irt }
            })
            .collect();

        label_interner.begin(&c_label);
        prot_interner.begin(&c_prot);
        for (k, ev) in evals.into_iter().enumerate() {
            let lid = label_interner.row(&c_label, k).ok_or_else(|| {
                anyhow::anyhow!(
                    "column 'label' has a NULL at row {} in {}",
                    row_offset + k,
                    p.peptidoforms
                )
            })?;
            let pid = prot_interner.row(&c_prot, k).ok_or_else(|| {
                anyhow::anyhow!(
                    "column 'protein' has a NULL at row {} in {}",
                    row_offset + k,
                    p.peptidoforms
                )
            })?;
            match ev {
                RowEval::Keep { mz, irt } => {
                    cands.pf_id.push(pf_vals[k]);
                    cands.base_id.push(base_vals[k]);
                    cands.charge.push(chg_vals[k]);
                    cands.precursor_mz.push(mz);
                    cands.pforms.push(c_pform.value(k))?;
                    cands.label_id.push(lid);
                    cands.prot_id.push(pid);
                    cands.irt.push(irt);
                }
                RowEval::ParseErr => n_parse_err += 1,
                RowEval::Empty => {}
            }
        }
        row_offset += n_batch;
    }
    drop(t);
    cands.label_vals = label_interner.into_values();
    cands.prot_vals = prot_interner.into_values();
    info!(
        candidates = cands.len(),
        parse_errors = n_parse_err,
        "predict-frag: parsed"
    );

    let frag_range = fragment_mz_range(p.cfg);
    let Predictions {
        rt_id: rt_model_id,
        rt_missing,
        frag_id: frag_model_id,
        frag_missing,
        im,
        frag_store,
        frag_spans,
        nonfinite_int,
        out_of_range,
    } = assign_predictions(&p, &mut cands, frag_range)?;

    let has_im = im.is_some();
    let (im_model_id, im_missing) = im.unwrap_or_default();
    let model_identity = if has_im {
        format!("{rt_model_id}; {frag_model_id}; {im_model_id}")
    } else {
        format!("{rt_model_id}; {frag_model_id}")
    };

    // Coverage. A candidate a predictor returned nothing for is dropped, together with
    // every candidate sharing its pair key (base peptide, charge, modification set), so
    // a target and its paired decoy leave the library together and the exchangeability
    // the FDR rests on is kept (docs/29 #17).
    let n_total = cands.len();
    let n_before_drop = n_total as u64;
    let mut alive: Option<BitSet> = None;
    let missing = [
        rt_missing.as_slice(),
        frag_missing.as_slice(),
        im_missing.as_slice(),
    ];
    let (n_dropped_rows, n_dropped_pairs, n_direct) =
        drop_unpredicted_mask(&cands, &mut alive, &missing);
    let mut n_alive = n_before_drop.saturating_sub(n_dropped_rows);
    let n_collateral = n_dropped_rows.saturating_sub(n_direct);
    if n_dropped_rows > 0 {
        tracing::warn!(
            candidates_dropped = n_dropped_rows,
            unpredicted = n_direct,
            dropped_with_their_pair = n_collateral,
            pairs_dropped = n_dropped_pairs,
            without_irt = rt_missing.len(),
            without_intensities = frag_missing.len(),
            without_im = im_missing.len(),
            "predict-frag: candidates without a prediction were dropped with their pairs \
             instead of receiving a substitute value; the counts are in the library report"
        );
    }
    if let Some(frac) = dropped_fraction_exceeded(n_dropped_rows, n_before_drop) {
        bail!(
            "predict-frag: {n_dropped_rows} of {n_before_drop} candidates ({:.2}%) have no \
             prediction ({n_direct} the predictor missed, {n_collateral} dropped with their \
             pair) and would silently leave the library. That is a failing sidecar rather \
             than a few unsupported peptidoforms; the ceiling is {:.0}%. Check the worker's \
             output above, then rerun.",
            frac * 100.0,
            MAX_DROPPED_FRACTION * 100.0
        );
    }
    if n_alive == 0 && (n_dropped_rows > 0 || n_parse_err > 0) {
        bail!(
            "predict-frag: no candidate received a prediction ({n_dropped_rows} dropped for \
             missing predictions); the predictor sidecar produced nothing usable"
        );
    }

    // Finite guard at the prediction sidecar boundary.
    for i in 0..n_total {
        if !is_alive(&alive, i) {
            continue;
        }
        if !cands.irt[i].is_finite() {
            bail!(
                "predict-frag: non-finite predicted iRT for '{}'",
                cands.pform(i)
            );
        }
        if nonfinite_int.get(i) {
            bail!(
                "predict-frag: non-finite predicted fragment intensity for '{}'",
                cands.pform(i)
            );
        }
    }

    let n_fragments_out_of_range: u64 = if frag_range.is_some() {
        (0..n_total)
            .filter(|&i| is_alive(&alive, i))
            .map(|i| u64::from(out_of_range[i]))
            .sum()
    } else {
        0
    };
    let (n_frag_empty_rows, n_frag_empty_pairs) = if frag_range.is_some() {
        let empty: Vec<usize> = (0..n_total)
            .filter(|&i| is_alive(&alive, i) && frag_span_len(frag_spans[i]) == 0)
            .collect();
        let dropped = drop_unpredicted_mask(&cands, &mut alive, &[empty.as_slice()]);
        n_alive = n_alive.saturating_sub(dropped.0);
        info!(
            fragments_out_of_range = n_fragments_out_of_range,
            candidates_dropped = dropped.0,
            pairs_dropped = dropped.1,
            fragment_mz_min = ?p.cfg.fragment_mz_min,
            fragment_mz_max = ?p.cfg.fragment_mz_max,
            "predict-frag: fragments outside the fragment m/z range removed; candidates \
             left without a fragment were dropped with their pairs"
        );
        if n_alive == 0 {
            bail!(
                "predict-frag: the fragment m/z range [{}, {}] leaves no candidate with a \
                 fragment; widen predict_frag.fragment_mz_min / fragment_mz_max",
                p.cfg.fragment_mz_min.unwrap_or(f64::NEG_INFINITY),
                p.cfg.fragment_mz_max.unwrap_or(f64::INFINITY)
            );
        }
        (dropped.0, dropped.1)
    } else {
        for (i, &span) in frag_spans.iter().enumerate().take(n_total) {
            if is_alive(&alive, i) && frag_span_len(span) == 0 {
                alive
                    .get_or_insert_with(|| BitSet::new_ones(n_total))
                    .clear(i);
            }
        }
        (0, 0)
    };
    drop(out_of_range);
    drop(nonfinite_int);

    // candidate_id = precursor-m/z sort key (docs/09_extract.md).
    // Unstable sort on unique ascending input indices `u32`: strictly identical permutation
    // to the previous stable sort with a 58x smaller auxiliary buffer.
    let mut order: Vec<u32> = match &alive {
        None => (0..n_total as u32).collect(),
        Some(mask) => (0..n_total as u32)
            .filter(|&i| mask.get(i as usize))
            .collect(),
    };
    drop(alive);
    let n = order.len();
    super::digest::ensure_ids_fit("predict-frag", "candidates", n, u32::MAX as usize)?;
    let prec_mz = &cands.precursor_mz;
    order.par_sort_unstable_by(|&a, &b| {
        prec_mz[a as usize]
            .total_cmp(&prec_mz[b as usize])
            .then_with(|| a.cmp(&b))
    });

    // Stream precursors in WRITE_TABLE_CHUNK_ROWS chunks (byte-identical to `write_table_hashed`).
    let prec_written = write_table_chunked_hashed(p.out_precursors, n, |rows| {
        let k = rows.len();
        let (mut cid, mut pfid, mut baseid) = (
            Vec::with_capacity(k),
            Vec::with_capacity(k),
            Vec::with_capacity(k),
        );
        let (mut pform_c, mut z_c, mut mz_c, mut irt_c) = (
            Vec::with_capacity(k),
            Vec::with_capacity(k),
            Vec::with_capacity(k),
            Vec::with_capacity(k),
        );
        let (mut label_c, mut prot_c, mut nfrag_c) = (
            Vec::with_capacity(k),
            Vec::with_capacity(k),
            Vec::with_capacity(k),
        );
        let mut im_c: Vec<Option<f64>> = Vec::with_capacity(if has_im { k } else { 0 });
        for (new_cid, &orig_u32) in (rows.start..rows.end).zip(&order[rows.clone()]) {
            let orig = orig_u32 as usize;
            cid.push(new_cid as u32);
            pfid.push(cands.pf_id[orig]);
            baseid.push(cands.base_id[orig]);
            pform_c.push(cands.pform(orig).to_string());
            z_c.push(cands.charge[orig]);
            mz_c.push(cands.precursor_mz[orig]);
            irt_c.push(cands.irt[orig]);
            label_c.push(cands.label_vals[cands.label_id.get(orig)].clone());
            prot_c.push(cands.prot_vals[cands.prot_id[orig] as usize].clone());
            nfrag_c.push(frag_span_len(frag_spans[orig]) as i32);
            if has_im {
                im_c.push(cands.im[orig]);
            }
        }
        let mut prec_cols = vec![
            Col::U32("candidate_id".into(), cid),
            Col::U32("peptidoform_id".into(), pfid),
            Col::U32("base_peptide_id".into(), baseid),
            Col::Str("peptidoform".into(), pform_c),
            Col::I32("charge".into(), z_c),
            Col::F64("precursor_mz".into(), mz_c),
            Col::F32("predicted_irt".into(), irt_c),
            Col::Str("label".into(), label_c),
            Col::Str("protein".into(), prot_c),
            Col::I32("n_fragments".into(), nfrag_c),
        ];
        if has_im {
            prec_cols.push(Col::OptF64("predicted_im".into(), im_c));
        }
        Ok(prec_cols)
    })?;
    drop(cands);

    // Parallel candidate-aligned cardinality lookup (no materialized `f_card: Vec<i32>`).
    let (cardinality, total_frags) = CardinalityLookup::build(&order, &frag_spans, &frag_store);
    let frag_written = write_fragments_batch_hashed(
        p.out_fragments,
        &order,
        &frag_spans,
        &frag_store,
        &cardinality,
        total_frags,
    )?;

    let (n_prec, n_frag) = (prec_written.rows, frag_written.rows);
    let elapsed = t0.elapsed().as_millis();
    let mut stats = std::collections::BTreeMap::new();
    stats.insert("candidates".to_string(), json!(n_prec));
    stats.insert("fragments".to_string(), json!(n_frag));
    stats.insert("parse_errors".to_string(), json!(n_parse_err));
    stats.insert(
        "candidates_dropped_with_their_pair".to_string(),
        json!(n_collateral),
    );
    stats.insert(
        "candidates_dropped_unpredicted".to_string(),
        json!(n_dropped_rows),
    );
    stats.insert(
        "pairs_dropped_unpredicted".to_string(),
        json!(n_dropped_pairs),
    );
    let mut params = json!({"top_n": p.cfg.top_n_fragments, "ms2pip_model": p.cfg.ms2pip_model,
                            "rt_predictor": format!("{:?}", p.cfg.rt_predictor),
                            "fragment_predictor": format!("{:?}", p.cfg.predictor)});
    if frag_range.is_some() {
        stats.insert(
            "fragments_out_of_mz_range".to_string(),
            json!(n_fragments_out_of_range),
        );
        stats.insert(
            "candidates_dropped_without_fragments_in_range".to_string(),
            json!(n_frag_empty_rows),
        );
        stats.insert(
            "pairs_dropped_without_fragments_in_range".to_string(),
            json!(n_frag_empty_pairs),
        );
        params["fragment_mz_min"] = json!(p.cfg.fragment_mz_min);
        params["fragment_mz_max"] = json!(p.cfg.fragment_mz_max);
    }
    if has_im {
        stats.insert("without_im".to_string(), json!(im_missing.len() as u64));
        params["im_predictor"] = json!(format!("{:?}", ImPredictorKind::Im2deep));
    }
    let mut written: Vec<Written> = Vec::with_capacity(2);
    for (path, schema, file) in [
        (
            p.out_precursors,
            artifact::fragment_library_precursors(has_im),
            prec_written,
        ),
        (
            p.out_fragments,
            artifact::FRAGMENT_LIBRARY_FRAGMENTS,
            frag_written,
        ),
    ] {
        let report = ArtifactReport {
            logical_name: schema.0.to_string(),
            schema_name: schema.0.to_string(),
            schema_version: schema.1,
            stage: "predict-frag".to_string(),
            rows: file.rows,
            content_hash: file.content_hash,
            params: params.clone(),
            stats: stats.clone(),
            model_identity: Some(model_identity.clone()),
            elapsed_ms: elapsed,
        };
        report.write_for(path)?;
        written.push(report.written());
    }

    info!(
        candidates = n_prec,
        fragments = n_frag,
        elapsed_ms = elapsed,
        "predict-frag: done"
    );
    let frag = written.pop().expect("two reports written");
    let prec = written.pop().expect("two reports written");
    Ok((prec, frag))
}

/// Stream fragment library rows via `BatchWriter` + `StringBuilder` using `frag_name_cow`
/// and `IonType::as_str` (zero per-row `String` allocations; byte-identical to
/// `write_table_chunked_hashed` on schema, chunk boundaries, empty file, and content hash).
fn write_fragments_batch_hashed(
    path: &str,
    order: &[u32],
    frag_spans: &[u64],
    frag_store: &SlabFragStore,
    cardinality: &CardinalityLookup,
    total_frags: usize,
) -> Result<Written> {
    let frag_schema = Arc::new(Schema::new(vec![
        Field::new("candidate_id", DataType::UInt32, false),
        Field::new("mz", DataType::Float64, false),
        Field::new("predicted_intensity", DataType::Float32, false),
        Field::new("name", DataType::Utf8, false),
        Field::new("ion_type", DataType::Utf8, false),
        Field::new("ordinal", DataType::Int32, false),
        Field::new("frag_charge", DataType::Int32, false),
        Field::new("cardinality", DataType::Int32, false),
    ]));
    let mut frag_writer = BatchWriter::with_options(
        path,
        frag_schema.clone(),
        WriteOptions::new().content_hash(),
    )?;
    let mut cur_cid = 0usize;
    let mut cur_frag = 0usize;
    let mut written_frags = 0usize;
    while written_frags < total_frags {
        let k = (total_frags - written_frags).min(WRITE_TABLE_CHUNK_ROWS);
        let mut f_cid: Vec<u32> = Vec::with_capacity(k);
        let mut f_mz: Vec<f64> = Vec::with_capacity(k);
        let mut f_int: Vec<f32> = Vec::with_capacity(k);
        let mut f_name = StringBuilder::with_capacity(k, k * 6);
        let mut f_ion = StringBuilder::with_capacity(k, k);
        let mut f_ord: Vec<i32> = Vec::with_capacity(k);
        let mut f_chg: Vec<i32> = Vec::with_capacity(k);
        let mut f_card: Vec<i32> = Vec::with_capacity(k);
        let mut remaining = k;
        while remaining > 0 {
            let orig = order[cur_cid] as usize;
            let slice = frag_store.get(frag_spans[orig]);
            let avail = slice.len() - cur_frag;
            if avail == 0 {
                cur_cid += 1;
                cur_frag = 0;
                continue;
            }
            let take = avail.min(remaining);
            let cid_u32 = cur_cid as u32;
            for &kf in &slice[cur_frag..cur_frag + take] {
                let ion = kf.ion_type();
                let ord = kf.ordinal();
                let chg = kf.charge();
                f_cid.push(cid_u32);
                f_mz.push(kf.mz);
                f_int.push(kf.intensity);
                f_name.append_value(mumdia_core::mass::frag_name_cow(ion, ord, chg).as_ref());
                f_ion.append_value(ion.as_str());
                f_ord.push(ord as i32);
                f_chg.push(i32::from(chg));
                f_card.push(cardinality.get(kf.mz));
            }
            cur_frag += take;
            remaining -= take;
            if cur_frag == slice.len() {
                cur_cid += 1;
                cur_frag = 0;
            }
        }
        let batch = RecordBatch::try_new(
            frag_schema.clone(),
            vec![
                Arc::new(UInt32Array::from(f_cid)),
                Arc::new(Float64Array::from(f_mz)),
                Arc::new(Float32Array::from(f_int)),
                Arc::new(f_name.finish()),
                Arc::new(f_ion.finish()),
                Arc::new(Int32Array::from(f_ord)),
                Arc::new(Int32Array::from(f_chg)),
                Arc::new(Int32Array::from(f_card)),
            ],
        )?;
        frag_writer.write(&batch)?;
        written_frags += k;
    }
    frag_writer.close_hashed()
}

/// What the predictors returned: each model's identity, the candidate indices it returned
/// nothing for, and the compact kept-fragment slab store.
struct Predictions {
    rt_id: String,
    rt_missing: Vec<usize>,
    frag_id: String,
    frag_missing: Vec<usize>,
    im: Option<(String, Vec<usize>)>,
    frag_store: SlabFragStore,
    frag_spans: Vec<u64>,
    nonfinite_int: BitSet,
    out_of_range: Vec<u32>,
}

struct FragBundle {
    frag_id: String,
    frag_missing: Vec<usize>,
    frag_store: SlabFragStore,
    frag_spans: Vec<u64>,
    nonfinite_int: BitSet,
    out_of_range: Vec<u32>,
}

#[derive(Default)]
struct FragScratch {
    parsed: ParsedPeptidoform,
    frags: Vec<Fragment>,
    vals: Vec<f32>,
    native: Vec<f32>,
    order: Vec<usize>,
}

struct FragItem {
    id: u32,
    kept_off: usize,
    kept_len: u32,
    out_of_range: u32,
    nonfinite: bool,
    heuristic: bool,
}

#[derive(Default)]
struct FragWorkerBuf {
    scratch: FragScratch,
    kept: Vec<KeptFrag>,
    items: Vec<FragItem>,
}

fn assign_predictions(
    p: &PredictFragParams,
    cands: &mut Candidates,
    frag_range: Option<(f64, f64)>,
) -> Result<Predictions> {
    let concurrent = std::env::var("MUMDIA_PREDICT_FRAG_CONCURRENT")
        .is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0");
    if !concurrent {
        return assign_predictions_in_turn(p, cands, frag_range);
    }
    let has_im = ImRequest::check_enabled(p)?;
    let mut rt_req = RtRequest::new(p, cands)?;
    let rt_call = match &mut rt_req {
        RtRequest::Deeplc(rt) => Some(rt.prepare(p, cands)?),
        _ => None,
    };
    let frag_req = FragRequest::new(p)?;
    let frag_call = frag_req
        .as_ref()
        .map(|fr| fr.prepare(p, cands))
        .transpose()?;
    let mut im_req = if has_im {
        ImRequest::new(p, cands)?
    } else {
        None
    };
    let im_call = im_req.as_mut().map(|ir| ir.prepare(p, cands)).transpose()?;
    let n_workers = [rt_call.is_some(), frag_call.is_some(), im_call.is_some()]
        .iter()
        .filter(|&&w| w)
        .count();
    let (rt_out, frag_out, im_out) = if n_workers >= 2 {
        if im_call.is_none() {
            info!(
                "predict-frag: running the DeepLC and the fragment-intensity workers at the \
                 same time (MUMDIA_PREDICT_FRAG_CONCURRENT)"
            );
        } else {
            info!(
                workers = n_workers,
                "predict-frag: running the prediction workers at the same time \
                 (MUMDIA_PREDICT_FRAG_CONCURRENT)"
            );
        }
        fn joined<T>(h: std::thread::ScopedJoinHandle<'_, Result<T>>, who: &str) -> Result<T> {
            h.join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("the {who} worker thread panicked")))
        }
        let (rt, frag, im) = std::thread::scope(|scope| {
            let rt = rt_call.map(|c| scope.spawn(|| c.exec()));
            let im = im_call.map(|c| scope.spawn(|| c.exec()));
            let frag = frag_call.map(|c| c.exec());
            if let Some(Err(e)) = &frag {
                tracing::error!(
                    error = %format!("{e:#}"),
                    "predict-frag: the fragment-intensity worker failed; waiting for the \
                     other workers to exit before the stage fails"
                );
            }
            let rt = rt.map(|h| joined(h, "DeepLC"));
            let im = im.map(|h| joined(h, "IM2Deep"));
            (rt, frag, im)
        });
        (rt.transpose()?, frag.transpose()?, im.transpose()?)
    } else {
        let rt = rt_call.map(|c| c.exec()).transpose()?;
        let frag = frag_call.map(|c| c.exec()).transpose()?;
        let im = im_call.map(|c| c.exec()).transpose()?;
        (rt, frag, im)
    };
    let (rt_id, rt_missing) = rt_req.apply(cands, rt_out)?;
    let fb = match (frag_req, frag_out) {
        (Some(fr), Some(out)) => fr.apply(p, cands, frag_range, out)?,
        _ => native_fragments(p, cands, frag_range),
    };
    let im = match (im_req, im_out) {
        (Some(req), Some(out)) => Some(req.apply(cands, out)),
        _ => None,
    };
    Ok(Predictions {
        rt_id,
        rt_missing,
        frag_id: fb.frag_id,
        frag_missing: fb.frag_missing,
        im,
        frag_store: fb.frag_store,
        frag_spans: fb.frag_spans,
        nonfinite_int: fb.nonfinite_int,
        out_of_range: fb.out_of_range,
    })
}

fn native_fragments(
    p: &PredictFragParams,
    cands: &Candidates,
    frag_range: Option<(f64, f64)>,
) -> FragBundle {
    let n = cands.len();
    let mut frag_store = SlabFragStore::new();
    let mut frag_spans = vec![0u64; n];
    let mut nonfinite_int = BitSet::new(n);
    let mut out_of_range = if frag_range.is_some() {
        vec![0u32; n]
    } else {
        Vec::new()
    };
    let mut start = 0usize;
    while start < n {
        let end = (start + WRITE_TABLE_CHUNK_ROWS).min(n);
        let n_sub = (end - start).div_ceil(256);
        let batches: Vec<FragWorkerBuf> = (0..n_sub)
            .into_par_iter()
            .fold(FragWorkerBuf::default, |mut acc, s| {
                let lo = start + s * 256;
                let hi = (lo + 256).min(end);
                for idx in lo..hi {
                    let kept_off = acc.kept.len();
                    let (kept_len, oor, nonfinite, heuristic) = keep_fragments_into(
                        cands.pform(idx),
                        cands.charge[idx],
                        p.cfg,
                        frag_range,
                        None,
                        &mut acc.scratch,
                        &mut acc.kept,
                    );
                    acc.items.push(FragItem {
                        id: idx as u32,
                        kept_off,
                        kept_len,
                        out_of_range: oor,
                        nonfinite,
                        heuristic,
                    });
                }
                acc
            })
            .collect();
        for buf in batches {
            for item in buf.items {
                let idx = item.id as usize;
                let end_k = item.kept_off + item.kept_len as usize;
                frag_spans[idx] = frag_store.push_slice(&buf.kept[item.kept_off..end_k]);
                if item.nonfinite {
                    nonfinite_int.set(idx);
                }
                if frag_range.is_some() {
                    out_of_range[idx] = item.out_of_range;
                }
            }
        }
        start = end;
    }
    FragBundle {
        frag_id: NATIVE_FRAG.to_string(),
        frag_missing: Vec::new(),
        frag_store,
        frag_spans,
        nonfinite_int,
        out_of_range,
    }
}

fn assign_predictions_in_turn(
    p: &PredictFragParams,
    cands: &mut Candidates,
    frag_range: Option<(f64, f64)>,
) -> Result<Predictions> {
    let frag_req = FragRequest::new(p)?;
    let has_im = ImRequest::check_enabled(p)?;

    let mut rt_req = RtRequest::new(p, cands)?;
    let rt_out = match &mut rt_req {
        RtRequest::Deeplc(rt) => Some(rt.prepare(p, cands)?.exec()?),
        _ => None,
    };
    let (rt_id, rt_missing) = rt_req.apply(cands, rt_out)?;

    let fb = match frag_req {
        Some(fr) => {
            let out = fr.prepare(p, cands)?.exec()?;
            fr.apply(p, cands, frag_range, out)?
        }
        None => native_fragments(p, cands, frag_range),
    };

    let im = if has_im {
        match ImRequest::new(p, cands)? {
            Some(mut req) => {
                let out = req.prepare(p, cands)?.exec()?;
                Some(req.apply(cands, out))
            }
            None => None,
        }
    } else {
        None
    };

    Ok(Predictions {
        rt_id,
        rt_missing,
        frag_id: fb.frag_id,
        frag_missing: fb.frag_missing,
        im,
        frag_store: fb.frag_store,
        frag_spans: fb.frag_spans,
        nonfinite_int: fb.nonfinite_int,
        out_of_range: fb.out_of_range,
    })
}

enum RowIds {
    /// Every row `0..len` mapped to itself (`unique_rows.len() == nrows`).
    Identity(usize),
    Mapped(Vec<u32>),
}

impl RowIds {
    #[inline]
    fn get(&self, i: usize) -> u32 {
        match self {
            Self::Identity(_) => i as u32,
            Self::Mapped(v) => v[i],
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Identity(n) => *n,
            Self::Mapped(v) => v.len(),
        }
    }
}

/// The IM2Deep request: one prediction per unique `(peptidoform, charge)`.
struct ImRequest {
    python: String,
    script: String,
    unique_rows: Vec<u32>,
    row_ids: RowIds,
}

/// The unique (peptidoform, charge) pairs of the candidates, in first-seen row order, and
/// each row's index into them. The request id of a pair is its index, so the request does
/// not depend on hashing.
#[cfg(test)]
#[derive(Debug, Default, PartialEq)]
struct ImKeys {
    peps: Vec<String>,
    charges: Vec<i32>,
    mzs: Vec<f64>,
    row_ids: Vec<u32>,
}

/// The first-seen payload of every distinct key of `rows`, in first-seen order, and each
/// row's index into them. A request names a key by that index, so it does not depend on
/// hashing.
#[cfg(test)]
fn first_seen<K: std::hash::Hash + Eq, T>(
    rows: impl IntoIterator<Item = (K, T)>,
) -> (Vec<T>, Vec<u32>) {
    let mut ids: HashMap<K, u32> = HashMap::new();
    let (mut firsts, mut row_ids) = (Vec::new(), Vec::new());
    for (key, payload) in rows {
        let next = firsts.len() as u32;
        row_ids.push(*ids.entry(key).or_insert_with(|| {
            firsts.push(payload);
            next
        }));
    }
    (firsts, row_ids)
}

fn first_seen_rows<K: std::hash::Hash + Eq>(
    nrows: usize,
    cap_hint: usize,
    mut key_at: impl FnMut(usize) -> K,
) -> (Vec<u32>, RowIds) {
    let mut ids: HashMap<K, u32> = HashMap::with_capacity(cap_hint);
    let mut unique_rows = Vec::with_capacity(cap_hint);
    let mut row_ids: Option<Vec<u32>> = None;
    for i in 0..nrows {
        let next = unique_rows.len() as u32;
        let id = *ids.entry(key_at(i)).or_insert_with(|| {
            unique_rows.push(i as u32);
            next
        });
        match &mut row_ids {
            Some(v) => v.push(id),
            None if id != i as u32 => {
                let mut v = Vec::with_capacity(nrows);
                v.extend(0..i as u32);
                v.push(id);
                row_ids = Some(v);
            }
            None => {}
        }
    }
    let mapped = match row_ids {
        Some(v) => RowIds::Mapped(v),
        None => RowIds::Identity(nrows),
    };
    (unique_rows, mapped)
}

#[cfg(test)]
impl ImKeys {
    fn of<'a>(rows: impl IntoIterator<Item = (&'a str, i32, f64)>) -> Self {
        let (firsts, row_ids) = first_seen(rows.into_iter().map(|r| ((r.0, r.1), r)));
        Self {
            peps: firsts.iter().map(|r| r.0.to_string()).collect(),
            charges: firsts.iter().map(|r| r.1).collect(),
            mzs: firsts.iter().map(|r| r.2).collect(),
            row_ids,
        }
    }

    fn ids(&self) -> Vec<u32> {
        (0..self.peps.len() as u32).collect()
    }
}

impl ImRequest {
    fn check_enabled(p: &PredictFragParams) -> Result<bool> {
        match p.cfg.im_predictor_for(p.run_has_im) {
            ImPredictorKind::None => {
                if p.cfg.im_predictor == ImPredictorKind::Auto && !p.run_has_im {
                    info!(
                        "predict-frag: predict_frag.im_predictor = auto and the run's spectra \
                         carry no 1/K0, so the library carries no predicted 1/K0"
                    );
                } else if p.cfg.im_predictor == ImPredictorKind::Auto {
                    info!(
                        "predict-frag: predict_frag.im_predictor = auto and no IM2Deep \
                         interpreter resolved, so the library carries no predicted 1/K0 (set \
                         predict_frag.im2deep_python or MUMDIA_PYTHON_IM2DEEP)"
                    );
                }
                Ok(false)
            }
            ImPredictorKind::Im2deep | ImPredictorKind::Auto => {
                let _ = p.cfg.im2deep_python.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("im_predictor=im2deep requires predict_frag.im2deep_python")
                })?;
                Ok(true)
            }
        }
    }

    fn new(p: &PredictFragParams, cands: &Candidates) -> Result<Option<Self>> {
        if !Self::check_enabled(p)? {
            return Ok(None);
        }
        let python = p.cfg.im2deep_python.as_deref().expect("checked above");
        let (unique_rows, row_ids) = first_seen_rows(cands.len(), cands.len(), |i| {
            (cands.pform(i), cands.charge[i])
        });
        Ok(Some(Self {
            python: python.to_string(),
            script: crate::sidecar::resolve_script(&p.cfg.sidecar_script_dir, "im2deep_worker.py"),
            unique_rows,
            row_ids,
        }))
    }

    fn prepare(
        &mut self,
        p: &PredictFragParams,
        cands: &Candidates,
    ) -> Result<sidecar::PreparedIm2deepCall> {
        let unique = std::mem::take(&mut self.unique_rows);
        sidecar::prepare_im2deep_call(
            &self.python,
            &self.script,
            p.work_dir,
            unique.len(),
            |i| cands.pform(unique[i] as usize),
            |i| cands.charge[unique[i] as usize],
            |i| cands.precursor_mz[unique[i] as usize],
        )
    }

    fn apply(
        self,
        cands: &mut Candidates,
        out: sidecar::DenseScalars<f64>,
    ) -> (String, Vec<usize>) {
        cands.im = vec![None; cands.len()];
        debug_assert_eq!(self.row_ids.len(), cands.len());
        let mut missing = Vec::new();
        for (i, slot) in cands.im.iter_mut().enumerate() {
            match out.get(self.row_ids.get(i)) {
                Some(v) => *slot = Some(v),
                None => missing.push(i),
            }
        }
        let id = sidecar::model_identity(Some(&self.python), "im2deep", "uni");
        (id, missing)
    }
}

/// Write each row's 1/K0 from the worker's `id -> value` map into `slots` (one per row, in
/// the order the keys were built from). Returns the rows without a value.
#[cfg(test)]
fn assign_im<'a>(
    slots: impl Iterator<Item = &'a mut Option<f64>>,
    keys: &ImKeys,
    out: &HashMap<u32, f64>,
) -> Vec<usize> {
    let mut missing = Vec::new();
    for (i, (slot, id)) in slots.zip(&keys.row_ids).enumerate() {
        match out.get(id) {
            Some(&v) => *slot = Some(v),
            None => missing.push(i),
        }
    }
    missing
}

/// How every candidate gets its iRT.
enum RtRequest {
    Native,
    Placeholder,
    Deeplc(DeeplcRequest),
}

struct DeeplcRequest {
    python: String,
    script: String,
    unique_rows: Vec<u32>,
    row_ids: RowIds,
}

impl RtRequest {
    fn new(p: &PredictFragParams, cands: &Candidates) -> Result<Self> {
        match p.cfg.rt_predictor {
            RtPredictorKind::Native => Ok(Self::Native),
            RtPredictorKind::Deeplc if p.rt_placeholder => {
                info!(
                    "predict-frag: skipping the DeepLC pass: the multi-head calibration \
                     re-predicts every row of this library before anything reads its iRT \
                     (predict_frag.defer_deeplc_to_multihead). The library carries the native \
                     model's iRT as a placeholder until then, and the run fails if the \
                     calibration leaves any row un-predicted"
                );
                Ok(Self::Placeholder)
            }
            RtPredictorKind::Deeplc => {
                let python = p.cfg.deeplc_python.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("rt_predictor=deeplc requires predict_frag.deeplc_python")
                })?;
                let script =
                    crate::sidecar::resolve_script(&p.cfg.sidecar_script_dir, "deeplc_worker.py");
                let (unique_rows, row_ids) =
                    first_seen_rows(cands.len(), cands.len() / 2, |i| cands.pform(i));
                Ok(Self::Deeplc(DeeplcRequest {
                    python: python.to_string(),
                    script,
                    unique_rows,
                    row_ids,
                }))
            }
        }
    }

    fn apply(
        self,
        cands: &mut Candidates,
        out: Option<sidecar::DenseScalars<f32>>,
    ) -> Result<(String, Vec<usize>)> {
        match self {
            Self::Native => Ok((NATIVE_RT.to_string(), Vec::new())),
            Self::Placeholder => Ok((
                format!("{NATIVE_RT} (placeholder: DeepLC deferred to the multi-head calibration)"),
                Vec::new(),
            )),
            Self::Deeplc(req) => {
                let out = out.expect("a DeepLC request is called before it is applied");
                debug_assert_eq!(req.row_ids.len(), cands.len());
                let mut missing = Vec::new();
                for (i, slot) in cands.irt.iter_mut().enumerate() {
                    match out.get(req.row_ids.get(i)) {
                        Some(v) => *slot = v,
                        None => missing.push(i),
                    }
                }
                let version = sidecar::require_deeplc_version(&req.python)?;
                Ok((format!("deeplc-{version}-base"), missing))
            }
        }
    }
}

impl DeeplcRequest {
    fn prepare(
        &mut self,
        p: &PredictFragParams,
        cands: &Candidates,
    ) -> Result<sidecar::PreparedDeeplcCall> {
        let unique = std::mem::take(&mut self.unique_rows);
        sidecar::prepare_deeplc_call(&self.python, &self.script, p.work_dir, unique.len(), |i| {
            cands.pform(unique[i] as usize)
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FragModel {
    Ms2pip,
    Peptdeep,
}

struct FragRequest {
    model: FragModel,
    python: String,
    script: String,
}

impl FragRequest {
    fn new(p: &PredictFragParams) -> Result<Option<Self>> {
        let (model, python, worker) = match p.cfg.predictor {
            FragPredictorKind::Native => return Ok(None),
            FragPredictorKind::Ms2pip => (
                FragModel::Ms2pip,
                p.cfg.ms2pip_python.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("predictor=ms2pip requires predict_frag.ms2pip_python")
                })?,
                "ms2pip_worker.py",
            ),
            FragPredictorKind::Peptdeep => (
                FragModel::Peptdeep,
                p.cfg.peptdeep_python.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("predictor=peptdeep requires predict_frag.peptdeep_python")
                })?,
                "peptdeep_worker.py",
            ),
        };
        Ok(Some(Self {
            model,
            python: python.to_string(),
            script: crate::sidecar::resolve_script(&p.cfg.sidecar_script_dir, worker),
        }))
    }

    fn prepare(
        &self,
        p: &PredictFragParams,
        cands: &Candidates,
    ) -> Result<sidecar::PreparedFragCall> {
        match self.model {
            FragModel::Ms2pip => sidecar::prepare_ms2pip_call(
                &self.python,
                &self.script,
                p.work_dir,
                cands.len(),
                |i| cands.pform(i),
                |i| cands.charge[i],
                &p.cfg.ms2pip_model,
            ),
            FragModel::Peptdeep => sidecar::prepare_peptdeep_call(
                &self.python,
                &self.script,
                p.work_dir,
                cands.len(),
                |i| cands.pform(i),
                |i| cands.charge[i],
                &p.cfg.peptdeep_model,
                p.cfg.peptdeep_nce,
                &p.cfg.peptdeep_instrument,
            ),
        }
    }

    fn apply(
        self,
        p: &PredictFragParams,
        cands: &Candidates,
        frag_range: Option<(f64, f64)>,
        frag_out: sidecar::FragmentWorkerOutput,
    ) -> Result<FragBundle> {
        let n = cands.len();
        let mut frag_store = SlabFragStore::new();
        let mut frag_spans = vec![0u64; n];
        let mut covered = BitSet::new(n);
        let mut nonfinite_int = BitSet::new(n);
        let mut out_of_range = if frag_range.is_some() {
            vec![0u32; n]
        } else {
            Vec::new()
        };
        let mut n_covered = 0usize;
        let mut n_heuristic = 0usize;

        frag_out.stream_intensities(|groups, preds| {
            let batches: Vec<FragWorkerBuf> = groups
                .par_chunks(256)
                .fold(FragWorkerBuf::default, |mut acc, grp_chunk| {
                    for &(id, ref range) in grp_chunk {
                        let per_slice = &preds[range.clone()];
                        if per_slice.is_empty() {
                            continue;
                        }
                        let idx = id as usize;
                        let kept_off = acc.kept.len();
                        let (kept_len, oor, nonfinite, heuristic) = keep_fragments_into(
                            cands.pform(idx),
                            cands.charge[idx],
                            p.cfg,
                            frag_range,
                            Some(per_slice),
                            &mut acc.scratch,
                            &mut acc.kept,
                        );
                        acc.items.push(FragItem {
                            id,
                            kept_off,
                            kept_len,
                            out_of_range: oor,
                            nonfinite,
                            heuristic,
                        });
                    }
                    acc
                })
                .collect();
            for buf in batches {
                for item in buf.items {
                    let idx = item.id as usize;
                    let end_k = item.kept_off + item.kept_len as usize;
                    frag_spans[idx] = frag_store.push_slice(&buf.kept[item.kept_off..end_k]);
                    covered.set(idx);
                    n_covered += 1;
                    if item.nonfinite {
                        nonfinite_int.set(idx);
                    }
                    if frag_range.is_some() {
                        out_of_range[idx] = item.out_of_range;
                    }
                    n_heuristic += usize::from(item.heuristic);
                }
            }
            Ok(())
        })?;
        frag_out.cleanup();

        if n_covered == 0 {
            match self.model {
                FragModel::Ms2pip => bail!("MS2PIP returned no predictions"),
                FragModel::Peptdeep => bail!("AlphaPeptDeep returned no predictions"),
            }
        }
        let frag_missing: Vec<usize> = (0..n).filter(|&i| !covered.get(i)).collect();
        if n_heuristic > 0 {
            let model = match self.model {
                FragModel::Ms2pip => &p.cfg.ms2pip_model,
                FragModel::Peptdeep => &p.cfg.peptdeep_model,
            };
            tracing::warn!(
                candidates = n_heuristic,
                model = %model,
                "predict-frag: the fragment model predicts no charge-2 series, so the charge-2 \
                 fragments of these candidates take the native heuristic, each charge group \
                 normalised to its own peak. On a whole-proteome FASTA library with 6 fragments \
                 and charge-2 fragments from precursor charge 2 that regime left the seed with \
                 no confident PSM (docs/06). Use a model with a charge-2 series (HCDch2, \
                 CIDch2), or set predict_frag.charge2_from_precursor_charge = 99 to build no \
                 charge-2 fragment"
            );
        }
        let id = match self.model {
            FragModel::Ms2pip => {
                let version = sidecar::module_version(&self.python, "ms2pip")
                    .unwrap_or_else(|| "unknown".into());
                format!("ms2pip-{version}-{}", p.cfg.ms2pip_model)
            }
            FragModel::Peptdeep => {
                let version = sidecar::module_version(&self.python, "peptdeep")
                    .unwrap_or_else(|| "unknown".into());
                format!(
                    "peptdeep-{version}-{}-nce{}-{}",
                    p.cfg.peptdeep_model, p.cfg.peptdeep_nce, p.cfg.peptdeep_instrument
                )
            }
        };
        Ok(FragBundle {
            frag_id: id,
            frag_missing,
            frag_store,
            frag_spans,
            nonfinite_int,
            out_of_range,
        })
    }
}

#[derive(Clone, Copy)]
enum ModTag {
    None,
    NTerm,
    CTerm,
}

impl ModTag {
    #[inline]
    const fn prefix(self) -> &'static str {
        match self {
            Self::None => "",
            Self::NTerm => "n-term:",
            Self::CTerm => "c-term:",
        }
    }
}

fn mod_signature_into<'a>(
    peptidoform: &'a str,
    tokens: &mut Vec<(ModTag, &'a str)>,
    out: &mut String,
) {
    let s = mumdia_core::constants::strip_decoy_prefix(peptidoform);
    tokens.clear();
    let mut rest = s;
    while let Some(open) = rest.find('[') {
        match rest[open..].find(']') {
            Some(close) => {
                let name = &rest[open + 1..open + close];
                let after = &rest[open + close + 1..];
                let tag = if open == 0 && after.starts_with('-') && rest.len() == s.len() {
                    ModTag::NTerm
                } else if open > 0 && rest[..open].ends_with('-') && after.is_empty() {
                    ModTag::CTerm
                } else {
                    ModTag::None
                };
                tokens.push((tag, name));
                rest = after;
            }
            None => break,
        }
    }
    // Exact UTF-8 byte ordering matching `format!("{prefix}{name}")` (NOT `(tag, name)`
    // tuple order, because ASCII `'A'(0x41) < 'O'(0x4F) < 'c'(0x63) < 'n'(0x6E)`!).
    tokens.sort_unstable_by(|&(ta, na), &(tb, nb)| {
        ta.prefix()
            .bytes()
            .chain(na.bytes())
            .cmp(tb.prefix().bytes().chain(nb.bytes()))
    });
    out.clear();
    for (idx, &(tag, name)) in tokens.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(tag.prefix());
        out.push_str(name);
    }
}

/// The modification content of a ProForma peptidoform, order-free: every bracketed
/// token, sorted and joined.
#[cfg(test)]
fn mod_signature(peptidoform: &str) -> String {
    let mut tokens = Vec::new();
    let mut out = String::new();
    mod_signature_into(peptidoform, &mut tokens, &mut out);
    out
}

/// The fragment m/z limits as an inclusive (low, high) range, an unset end unbounded, or
/// `None` when neither is set.
fn fragment_mz_range(cfg: &PredictFragConfig) -> Option<(f64, f64)> {
    if cfg.fragment_mz_min.is_none() && cfg.fragment_mz_max.is_none() {
        return None;
    }
    Some((
        cfg.fragment_mz_min.unwrap_or(f64::NEG_INFINITY),
        cfg.fragment_mz_max.unwrap_or(f64::INFINITY),
    ))
}

fn fragments_of_into(
    parsed: &ParsedPeptidoform,
    z: i32,
    cfg: &PredictFragConfig,
    out: &mut Vec<Fragment>,
) {
    if cfg.charge_by_basic_residues {
        parsed.fragments_by_basic_sites_into(z, out);
    } else {
        let charges: &[i32] = if z >= cfg.charge2_from_precursor_charge {
            &[1, 2]
        } else {
            &[1]
        };
        parsed.fragments_into(charges, out);
    }
}

#[cfg(test)]
fn fragments_of(parsed: &ParsedPeptidoform, z: i32, cfg: &PredictFragConfig) -> Vec<Fragment> {
    let mut out = Vec::new();
    fragments_of_into(parsed, z, cfg, &mut out);
    out
}

fn native_intensities_into(pep: &ParsedPeptidoform, frags: &[Fragment], out: &mut Vec<f32>) {
    out.clear();
    out.reserve(frags.len());
    let l = pep.residues.len().max(1) as f64;
    let half = l / 2.0;
    let half_denom = half.max(1.0);
    let mut max = 0.0f32;
    for f in frags {
        let ion = match f.ion_type {
            IonType::Y => 1.0,
            IonType::B => 0.75,
        };
        let d = ((f.ordinal as f64) - half).abs() / half_denom;
        let pos = 1.0 - 0.5 * d;
        let chg = if f.charge >= 2 { 0.5 } else { 1.0 };
        let v = (ion * pos * chg) as f32;
        max = max.max(v);
        out.push(v);
    }
    if max > 0.0 {
        for v in out.iter_mut() {
            *v /= max;
        }
    }
}

#[inline]
fn frag_packed_key(f: &Fragment) -> PackedFragKey {
    let ion_byte = if f.ion_type == IonType::Y { b'y' } else { b'b' };
    let ord = u16::try_from(f.ordinal).expect("fragment ordinal fits in u16");
    let chg = f.charge.clamp(1, 255) as u8;
    PackedFragKey::new(ion_byte, ord, chg)
}

/// Populate `vals` from key-sorted `per` (guaranteed by `sidecar.rs`).
/// Returns whether any charge >= 2 fragment fell back to the native heuristic.
fn ms2pip_values_into(
    frags: &[Fragment],
    per: &[FragPred],
    parsed: &ParsedPeptidoform,
    vals: &mut Vec<f32>,
    native_buf: &mut Vec<f32>,
) -> bool {
    debug_assert!(per.windows(2).all(|w| w[0].key < w[1].key));
    debug_assert!(frags
        .windows(2)
        .all(|w| frag_packed_key(&w[0]) <= frag_packed_key(&w[1])));
    let model_has_charge2 = per.iter().any(|p| p.key.charge() >= 2);
    let heuristic = !model_has_charge2 && frags.iter().any(|f| f.charge >= 2);
    if heuristic {
        // Must keep native's own whole-spectrum normalization before the charge-group
        // normalization below so IEEE-754 rounding stays bit-identical (no 1-ULP shift).
        native_intensities_into(parsed, frags, native_buf);
    }
    vals.clear();
    vals.reserve(frags.len());
    let mut j = 0usize;
    for (k, fr) in frags.iter().enumerate() {
        if fr.charge < 2 || model_has_charge2 {
            let key = frag_packed_key(fr);
            while j < per.len() && per[j].key < key {
                j += 1;
            }
            let v = if j < per.len() && per[j].key == key {
                per[j].intensity
            } else {
                0.0
            };
            vals.push(v);
        } else {
            vals.push(native_buf[k]);
        }
    }
    if model_has_charge2 {
        let m = vals.iter().copied().fold(0.0f32, f32::max);
        if m > 0.0 {
            for v in vals.iter_mut() {
                *v /= m;
            }
        }
    } else {
        let (mut m1, mut m2) = (0.0f32, 0.0f32);
        for (fr, &v) in frags.iter().zip(vals.iter()) {
            if fr.charge >= 2 {
                m2 = m2.max(v);
            } else {
                m1 = m1.max(v);
            }
        }
        for (fr, v) in frags.iter().zip(vals.iter_mut()) {
            let m = if fr.charge >= 2 { m2 } else { m1 };
            if m > 0.0 {
                *v /= m;
            }
        }
    }
    heuristic
}

#[inline]
fn select_top_n_indices(vals: &[f32], top_n: usize, order: &mut Vec<usize>) {
    debug_assert!(top_n < vals.len());
    order.clear();
    order.extend(0..vals.len());
    order.select_nth_unstable_by(top_n, |&a, &b| {
        crate::stats::cmp_desc_nan_last_f32(vals[a], vals[b]).then_with(|| a.cmp(&b))
    });
    order.truncate(top_n);
    order.sort_unstable();
}

fn keep_fragments_into(
    peptidoform: &str,
    charge: i32,
    cfg: &PredictFragConfig,
    frag_range: Option<(f64, f64)>,
    per: Option<&[FragPred]>,
    scratch: &mut FragScratch,
    out_kept: &mut Vec<KeptFrag>,
) -> (u32, u32, bool, bool) {
    parse_peptidoform_into(peptidoform, &mut scratch.parsed).expect("validated in phase A");
    fragments_of_into(&scratch.parsed, charge, cfg, &mut scratch.frags);
    let heuristic = match per {
        None => {
            native_intensities_into(&scratch.parsed, &scratch.frags, &mut scratch.vals);
            false
        }
        Some(per_slice) => ms2pip_values_into(
            &scratch.frags,
            per_slice,
            &scratch.parsed,
            &mut scratch.vals,
            &mut scratch.native,
        ),
    };
    let nonfinite = scratch.vals.iter().any(|v| !v.is_finite());
    let mut out_of_range = 0u32;
    if let Some((lo, hi)) = frag_range {
        let before = scratch.frags.len();
        let mut dst = 0usize;
        for src in 0..before {
            let fr = scratch.frags[src];
            if fr.mz >= lo && fr.mz <= hi {
                scratch.frags[dst] = fr;
                scratch.vals[dst] = scratch.vals[src];
                dst += 1;
            }
        }
        scratch.frags.truncate(dst);
        scratch.vals.truncate(dst);
        out_of_range = (before - dst) as u32;
    }
    let m = scratch.frags.len();
    let top_n = cfg.top_n_fragments;
    let before_out = out_kept.len();
    if top_n == 0 || m == 0 {
        return (0, out_of_range, nonfinite, heuristic);
    }
    if top_n >= m {
        out_kept.reserve(m);
        for (fr, &val) in scratch.frags.iter().zip(&scratch.vals) {
            out_kept.push(KeptFrag::new(fr, val));
        }
    } else {
        select_top_n_indices(&scratch.vals, top_n, &mut scratch.order);
        out_kept.reserve(top_n);
        for &src in &scratch.order {
            out_kept.push(KeptFrag::new(&scratch.frags[src], scratch.vals[src]));
        }
    }
    (
        (out_kept.len() - before_out) as u32,
        out_of_range,
        nonfinite,
        heuristic,
    )
}

/// The key under which a target and its paired decoy are one precursor.
#[cfg(test)]
fn pair_key(base_peptide_id: u32, charge: i32, peptidoform: &str) -> (u32, i32, String) {
    (base_peptide_id, charge, mod_signature(peptidoform))
}

const MAX_DROPPED_FRACTION: f64 = 0.02;

fn dropped_fraction_exceeded(dropped: u64, total: u64) -> Option<f64> {
    if total == 0 || dropped == 0 {
        return None;
    }
    let frac = dropped as f64 / total as f64;
    (frac > MAX_DROPPED_FRACTION).then_some(frac)
}

#[cfg(test)]
fn rows_to_drop(keys: &[(u32, i32, String)], missing: &[usize]) -> Vec<bool> {
    let doomed: HashSet<&(u32, i32, String)> = missing.iter().map(|&i| &keys[i]).collect();
    keys.iter().map(|k| doomed.contains(k)).collect()
}

fn unpredicted_rows(missing: &[&[usize]]) -> Vec<usize> {
    let mut rows: Vec<usize> = missing.iter().flat_map(|m| m.iter().copied()).collect();
    rows.sort_unstable();
    rows.dedup();
    rows
}

enum ModSigSet {
    One(String),
    Many(HashSet<String>),
}

impl ModSigSet {
    fn insert(&mut self, sig: &str) -> bool {
        match self {
            Self::One(existing) => {
                if existing == sig {
                    false
                } else {
                    let prev = std::mem::take(existing);
                    let mut set = HashSet::with_capacity(2);
                    set.insert(prev);
                    set.insert(sig.to_owned());
                    *self = Self::Many(set);
                    true
                }
            }
            Self::Many(set) => {
                if set.contains(sig) {
                    false
                } else {
                    set.insert(sig.to_owned())
                }
            }
        }
    }

    #[inline]
    fn contains(&self, sig: &str) -> bool {
        match self {
            Self::One(existing) => existing == sig,
            Self::Many(set) => set.contains(sig),
        }
    }
}

/// O(|missing|) pair-aware drop over SoA `Candidates` using a lazy `alive` bitset.
/// Returns `(dropped_rows, dropped_pairs, direct_unpredicted_rows)`.
fn drop_unpredicted_mask(
    cands: &Candidates,
    alive: &mut Option<BitSet>,
    missing: &[&[usize]],
) -> (u64, u64, u64) {
    if missing.iter().all(|m| m.is_empty()) {
        return (0, 0, 0);
    }
    let n = cands.len();
    let unpred = unpredicted_rows(missing);
    let n_direct = unpred.len() as u64;
    let mut doomed: HashMap<(u32, i32), ModSigSet> = HashMap::with_capacity(unpred.len());
    let mut tokens: Vec<(ModTag, &str)> = Vec::new();
    let mut sig_buf = String::new();
    let mut n_pairs = 0u64;
    for &i in &unpred {
        let base = cands.base_id[i];
        let z = cands.charge[i];
        mod_signature_into(cands.pform(i), &mut tokens, &mut sig_buf);
        match doomed.get_mut(&(base, z)) {
            Some(sigs) => {
                if sigs.insert(&sig_buf) {
                    n_pairs += 1;
                }
            }
            None => {
                doomed.insert((base, z), ModSigSet::One(sig_buf.clone()));
                n_pairs += 1;
            }
        }
    }
    let mask = alive.get_or_insert_with(|| BitSet::new_ones(n));
    let mut dropped = 0u64;
    for i in 0..n {
        if !mask.get(i) {
            continue;
        }
        let base = cands.base_id[i];
        let z = cands.charge[i];
        if let Some(sigs) = doomed.get(&(base, z)) {
            mod_signature_into(cands.pform(i), &mut tokens, &mut sig_buf);
            if sigs.contains(&sig_buf) {
                mask.clear(i);
                dropped += 1;
            }
        }
    }
    (dropped, n_pairs, n_direct)
}

/// One candidate's fragment intensities from its sorted CSR MS2PIP/AlphaPeptDeep predictions,
/// and whether any of them took the native heuristic.
#[cfg(test)]
fn ms2pip_values(
    keys: &[PackedFragKey],
    per: &[FragPred],
    native: impl FnOnce() -> Vec<f32>,
) -> (Vec<f32>, bool) {
    let model_has_charge2 = per.iter().any(|p| p.key.charge() >= 2);
    let heuristic = !model_has_charge2 && keys.iter().any(|k| k.charge() >= 2);
    let native = if heuristic { native() } else { Vec::new() };
    let mut vals: Vec<f32> = keys
        .iter()
        .enumerate()
        .map(|(k, key)| {
            if key.charge() == 1 || model_has_charge2 {
                per.binary_search_by_key(key, |p| p.key)
                    .map_or(0.0, |idx| per[idx].intensity)
            } else {
                native[k]
            }
        })
        .collect();
    if model_has_charge2 {
        let m = vals.iter().copied().fold(0.0f32, f32::max);
        if m > 0.0 {
            for v in &mut vals {
                *v /= m;
            }
        }
    } else {
        let gmax = |want2: bool| {
            keys.iter()
                .zip(&vals)
                .filter(|(key, _)| (key.charge() >= 2) == want2)
                .map(|(_, v)| *v)
                .fold(0.0f32, f32::max)
        };
        let (m1, m2) = (gmax(false), gmax(true));
        for (k, key) in keys.iter().enumerate() {
            let m = if key.charge() >= 2 { m2 } else { m1 };
            if m > 0.0 {
                vals[k] /= m;
            }
        }
    }
    (vals, heuristic)
}

enum CardinalityLookup {
    Empty,
    Dense { lo: i64, counts: Vec<i32> },
    Sparse(Vec<(i64, i32)>),
}

impl CardinalityLookup {
    fn build(order: &[u32], frag_spans: &[u64], frag_store: &SlabFragStore) -> (Self, usize) {
        let (total_frags, lo, hi) = order
            .par_iter()
            .fold(
                || (0usize, i64::MAX, i64::MIN),
                |(mut tot, mut lo, mut hi), &orig| {
                    let frags = frag_store.get(frag_spans[orig as usize]);
                    tot += frags.len();
                    for kf in frags {
                        let b = cardinality_bin(kf.mz);
                        if b < lo {
                            lo = b;
                        }
                        if b > hi {
                            hi = b;
                        }
                    }
                    (tot, lo, hi)
                },
            )
            .reduce(
                || (0usize, i64::MAX, i64::MIN),
                |(t1, l1, h1), (t2, l2, h2)| (t1 + t2, l1.min(l2), h1.max(h2)),
            );
        if total_frags == 0 {
            return (Self::Empty, 0);
        }
        let lookup = if hi
            .checked_sub(lo)
            .is_some_and(|span| span < CARDINALITY_DENSE_BINS)
        {
            let n_bins = (hi - lo) as usize + 1;
            if n_bins <= 1_000_000 {
                let parts = rayon::current_num_threads()
                    .clamp(1, 16)
                    .min(order.len().max(1));
                let chunk_len = order.len().div_ceil(parts).max(1);
                let counts = order
                    .par_chunks(chunk_len)
                    .map(|chunk| {
                        let mut local = vec![0i32; n_bins];
                        let mut seen = Vec::new();
                        for &orig in chunk {
                            let frags = frag_store.get(frag_spans[orig as usize]);
                            seen.clear();
                            for kf in frags {
                                seen.push(cardinality_bin(kf.mz));
                            }
                            seen.sort_unstable();
                            seen.dedup();
                            for &b in &seen {
                                local[(b - lo) as usize] += 1;
                            }
                        }
                        local
                    })
                    .reduce(
                        || vec![0i32; n_bins],
                        |mut a, b| {
                            for (dst, src) in a.iter_mut().zip(b) {
                                *dst += src;
                            }
                            a
                        },
                    );
                Self::Dense { lo, counts }
            } else {
                let counts: Vec<AtomicI32> = (0..n_bins).map(|_| AtomicI32::new(0)).collect();
                let chunk_len = order
                    .len()
                    .div_ceil(rayon::current_num_threads().max(1))
                    .max(1);
                order.par_chunks(chunk_len).for_each(|chunk| {
                    let mut seen = Vec::new();
                    for &orig in chunk {
                        let frags = frag_store.get(frag_spans[orig as usize]);
                        seen.clear();
                        for kf in frags {
                            seen.push(cardinality_bin(kf.mz));
                        }
                        seen.sort_unstable();
                        seen.dedup();
                        for &b in &seen {
                            counts[(b - lo) as usize].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
                Self::Dense {
                    lo,
                    counts: counts.into_iter().map(AtomicI32::into_inner).collect(),
                }
            }
        } else {
            Self::build_sparse(order, frag_spans, frag_store, total_frags)
        };
        (lookup, total_frags)
    }

    fn build_sparse(
        order: &[u32],
        frag_spans: &[u64],
        frag_store: &SlabFragStore,
        total_frags: usize,
    ) -> Self {
        let mut pairs: Vec<(i64, u32)> = Vec::with_capacity(total_frags);
        for (cid, &orig) in order.iter().enumerate() {
            let cid = cid as u32;
            for kf in frag_store.get(frag_spans[orig as usize]) {
                pairs.push((cardinality_bin(kf.mz), cid));
            }
        }
        pairs.par_sort_unstable();
        let mut counts: Vec<(i64, i32)> = Vec::new();
        let mut i = 0usize;
        while i < pairs.len() {
            let b = pairs[i].0;
            let mut j = i;
            let mut distinct = 0i32;
            let mut last: Option<u32> = None;
            while j < pairs.len() && pairs[j].0 == b {
                if last != Some(pairs[j].1) {
                    distinct += 1;
                    last = Some(pairs[j].1);
                }
                j += 1;
            }
            counts.push((b, distinct));
            i = j;
        }
        Self::Sparse(counts)
    }

    #[inline]
    fn get(&self, mz: f64) -> i32 {
        match self {
            Self::Empty => 0,
            Self::Dense { lo, counts } => counts[(cardinality_bin(mz) - *lo) as usize],
            Self::Sparse(counts) => {
                let b = cardinality_bin(mz);
                let k = counts.partition_point(|&(bb, _)| bb < b);
                counts[k].1
            }
        }
    }
}

/// Count distinct precursors (candidate_ids) whose fragments fall in each 0.01 Da
/// m/z bin, and return that count per fragment row aligned to `mz`.
#[cfg(test)]
fn fragment_cardinality(cid: &[u32], mz: &[f64]) -> Vec<i32> {
    if mz.is_empty() {
        return Vec::new();
    }
    let (lo, hi) = mz
        .par_iter()
        .fold(
            || (i64::MAX, i64::MIN),
            |(lo, hi), &m| {
                let b = cardinality_bin(m);
                (lo.min(b), hi.max(b))
            },
        )
        .reduce(
            || (i64::MAX, i64::MIN),
            |(l1, h1), (l2, h2)| (l1.min(l2), h1.max(h2)),
        );
    let dense = hi
        .checked_sub(lo)
        .is_some_and(|span| span < CARDINALITY_DENSE_BINS)
        && cid.windows(2).all(|w| w[0] <= w[1])
        && cid.last().is_some_and(|&c| c < u32::MAX);
    if !dense {
        return fragment_cardinality_sorted(cid, mz);
    }
    let n_bins = (hi - lo) as usize + 1;
    let mut last = vec![0u32; n_bins];
    let mut counts = vec![0i32; n_bins];
    for (&c, &m) in cid.iter().zip(mz) {
        let b = (cardinality_bin(m) - lo) as usize;
        let stamp = c + 1;
        if last[b] != stamp {
            last[b] = stamp;
            counts[b] += 1;
        }
    }
    mz.par_iter()
        .map(|&m| counts[(cardinality_bin(m) - lo) as usize])
        .collect()
}

/// The 0.01 Da bin of a fragment m/z.
#[inline]
fn cardinality_bin(m: f64) -> i64 {
    (m * 100.0).round() as i64
}

/// Bins the dense count will hold: 167,772 Da of fragment m/z (<= 64 MB atomic counters).
const CARDINALITY_DENSE_BINS: i64 = 1 << 24;

/// [`fragment_cardinality`] for rows in any order and bins of any spread.
#[cfg(test)]
fn fragment_cardinality_sorted(cid: &[u32], mz: &[f64]) -> Vec<i32> {
    let bin = cardinality_bin;
    let n = mz.len();
    let mut pairs: Vec<(i64, u32)> = (0..n).map(|i| (bin(mz[i]), cid[i])).collect();
    pairs.par_sort_unstable();
    let mut counts: Vec<(i64, i32)> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let b = pairs[i].0;
        let mut j = i;
        let mut distinct = 0i32;
        let mut last: Option<u32> = None;
        while j < n && pairs[j].0 == b {
            if last != Some(pairs[j].1) {
                distinct += 1;
                last = Some(pairs[j].1);
            }
            j += 1;
        }
        counts.push((b, distinct));
        i = j;
    }
    mz.par_iter()
        .map(|m| {
            let b = bin(*m);
            let k = counts.partition_point(|&(bb, _)| bb < b);
            counts[k].1
        })
        .collect()
}

#[cfg(test)]
mod cardinality_tests {
    use super::{
        drop_unpredicted_mask, dropped_fraction_exceeded, frag_packed_key, fragment_cardinality,
        fragment_cardinality_sorted, fragments_of, keep_fragments_into, mod_signature,
        mod_signature_into, ms2pip_values, ms2pip_values_into, pair_key, rows_to_drop,
        select_top_n_indices, write_fragments_batch_hashed, BitSet, Candidates, CardinalityLookup,
        FragPred, FragScratch, KeptFrag, ModTag, PackedFragKey, SlabFragStore, FRAG_SLAB_CAP,
        MAX_DROPPED_FRACTION,
    };
    use mumdia_core::config::PredictFragConfig;
    use mumdia_core::mass::{parse_peptidoform, Fragment, IonType};

    #[test]
    fn unpredicted_candidates_are_dropped_with_their_pairs() {
        assert_eq!(mod_signature("PEPTM[Oxidation]IDEK"), "Oxidation");
        assert_eq!(
            mod_signature("C[Carbamidomethyl]M[Oxidation]C[Carbamidomethyl]K"),
            "Carbamidomethyl,Carbamidomethyl,Oxidation"
        );
        assert_eq!(mod_signature("[Acetyl]-PEPTIDEK"), "n-term:Acetyl");
        assert_eq!(mod_signature("PEPTIDEK[Acetyl]"), "Acetyl");
        assert_eq!(
            mod_signature("[Acetyl]-S[Phospho]EPTIDEK"),
            "Phospho,n-term:Acetyl"
        );
        assert_eq!(
            mod_signature("DECOY_[Acetyl]-KEDITPES"),
            mod_signature("[Acetyl]-SEPTIDEK")
        );
        assert_eq!(mod_signature("PEPTIDEK-[Amidated]"), "c-term:Amidated");
        assert_ne!(
            pair_key(7, 2, "[Acetyl]-PEPTIDEK"),
            pair_key(7, 2, "PEPTIDEK[Acetyl]")
        );
        assert_eq!(
            pair_key(7, 2, "[Acetyl]-PEPTIDEK"),
            pair_key(7, 2, "[Acetyl]-KEDITPEP")
        );
        assert_eq!(mod_signature("PEPTIDEK"), "");
        let keys = vec![
            pair_key(7, 2, "PEPTIDEK"),
            pair_key(7, 2, "KEDITPEP"),
            pair_key(7, 2, "PEPTM[Oxidation]IDEK"),
            pair_key(7, 3, "PEPTIDEK"),
            pair_key(8, 2, "SAMPLER"),
        ];
        assert_eq!(
            rows_to_drop(&keys, &[0]),
            vec![true, true, false, false, false]
        );
        assert_eq!(rows_to_drop(&keys, &[]), vec![false; 5]);
    }

    #[test]
    fn ms2pip_values_keep_the_two_group_regime_for_single_charge_models() {
        let keys = [
            PackedFragKey::new(b'b', 2, 1),
            PackedFragKey::new(b'y', 3, 1),
            PackedFragKey::new(b'y', 3, 2),
            PackedFragKey::new(b'y', 4, 2),
        ];
        let per = [
            FragPred {
                key: PackedFragKey::new(b'b', 2, 1),
                intensity: 0.05,
            },
            FragPred {
                key: PackedFragKey::new(b'y', 3, 1),
                intensity: 0.20,
            },
        ];
        let native = [0.9f32, 0.9, 0.5, 0.25];
        let v = ms2pip_values(&keys, &per, || native.to_vec());
        assert_eq!(v, (vec![0.25, 1.0, 1.0, 0.5], true));
        let keys2 = [
            PackedFragKey::new(b'b', 2, 1),
            PackedFragKey::new(b'b', 5, 1),
        ];
        let v2 = ms2pip_values(&keys2, &per, || unreachable!());
        assert_eq!(v2, (vec![1.0, 0.0], false));
    }

    #[test]
    fn a_large_unpredicted_fraction_is_a_failure_not_a_warning() {
        assert_eq!(dropped_fraction_exceeded(0, 1000), None);
        assert_eq!(dropped_fraction_exceeded(0, 0), None);
        assert_eq!(
            dropped_fraction_exceeded(5, 1000),
            None,
            "a few misses are fine"
        );
        let frac = dropped_fraction_exceeded(500_000, 9_800_000).expect("5% must be refused");
        assert!(frac > MAX_DROPPED_FRACTION);
        assert_eq!(dropped_fraction_exceeded(20, 1000), None);
        assert!(dropped_fraction_exceeded(21, 1000).is_some());
    }

    #[test]
    fn a_positional_isomer_still_shares_its_pair_key_by_design() {
        let a = pair_key(7, 2, "M[Oxidation]PEPTIDEMK");
        let b = pair_key(7, 2, "MPEPTIDEM[Oxidation]K");
        assert_eq!(a, b);
        let keys = vec![a.clone(), b, pair_key(7, 3, "M[Oxidation]PEPTIDEMK")];
        let drop = rows_to_drop(&keys, &[0]);
        assert_eq!(
            drop,
            vec![true, true, false],
            "the other charge is a different precursor"
        );
    }

    #[test]
    fn ms2pip_values_use_one_scale_when_the_model_emitted_charge_2() {
        let keys = [
            PackedFragKey::new(b'b', 2, 1),
            PackedFragKey::new(b'y', 3, 1),
            PackedFragKey::new(b'y', 3, 2),
            PackedFragKey::new(b'y', 4, 2),
        ];
        let per = [
            FragPred {
                key: PackedFragKey::new(b'b', 2, 1),
                intensity: 0.05,
            },
            FragPred {
                key: PackedFragKey::new(b'y', 3, 1),
                intensity: 0.20,
            },
            FragPred {
                key: PackedFragKey::new(b'y', 3, 2),
                intensity: 0.10,
            },
        ];
        let v = ms2pip_values(&keys, &per, || unreachable!());
        assert_eq!(v, (vec![0.25, 1.0, 0.5, 0.0], false));
    }

    #[test]
    fn counts_distinct_precursors_per_mz_bin() {
        let cid = vec![0u32, 1, 2, 0];
        let mz = vec![100.000, 100.004, 200.000, 100.001];
        assert_eq!(fragment_cardinality(&cid, &mz), vec![2, 2, 1, 2]);
        assert_eq!(fragment_cardinality_sorted(&cid, &mz), vec![2, 2, 1, 2]);
    }

    #[test]
    fn dense_cardinality_matches_the_sorted_count() {
        let mut state = 7u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let (mut cid, mut mz) = (Vec::new(), Vec::new());
        for c in 0..500u32 {
            for _ in 0..12 {
                cid.push(c);
                mz.push(100.0 + f64::from(next() % 300) * 0.01 + 0.001);
            }
        }
        let want = fragment_cardinality_sorted(&cid, &mz);
        assert_eq!(fragment_cardinality(&cid, &mz), want);
        assert!(want.iter().any(|&c| c > 1));
        cid.reverse();
        cid.swap(0, 3000);
        assert_eq!(
            fragment_cardinality(&cid, &mz),
            fragment_cardinality_sorted(&cid, &mz)
        );
        assert!(fragment_cardinality(&[], &[]).is_empty());
    }

    #[test]
    fn empty_fragments_predicate_matches_fragments_of() {
        let peps = ["A", "AK", "AKR", "AKRG", "PEPTK", "PEPTID", "PEPTIDE"];
        for pep in peps {
            let parsed = parse_peptidoform(pep).unwrap();
            for z in 1..=4 {
                for basic in [false, true] {
                    let cfg = PredictFragConfig {
                        charge_by_basic_residues: basic,
                        ..PredictFragConfig::default()
                    };
                    assert_eq!(
                        parsed.residues.len() < 3,
                        fragments_of(&parsed, z, &cfg).is_empty(),
                        "pep={pep} z={z} basic={basic}"
                    );
                }
            }
        }
    }

    #[test]
    fn kept_frag_and_slab_store_roundtrip_across_slab_boundaries() {
        let samples = [
            (IonType::B, 1u32, 1i16, 100.5, 0.25f32),
            (IonType::Y, 2, 2, 250.75, f32::NAN),
            (IonType::B, 65_535, 32_767, 999.125, 1.0),
            (IonType::Y, 65_535, 1, 1500.5, 0.0),
        ];
        let packed: Vec<KeptFrag> = samples
            .iter()
            .map(|&(ion, ord, chg, mz, int)| {
                KeptFrag::new(
                    &Fragment {
                        mz,
                        ordinal: ord,
                        charge: chg,
                        ion_type: ion,
                    },
                    int,
                )
            })
            .collect();
        for (kf, &(ion, ord, chg, mz, int)) in packed.iter().zip(&samples) {
            assert_eq!(kf.ion_type(), ion);
            assert_eq!(kf.ordinal(), ord);
            assert_eq!(kf.charge(), chg);
            assert_eq!(kf.mz.to_bits(), mz.to_bits());
            assert_eq!(kf.intensity.to_bits(), int.to_bits());
        }

        // Cross FRAG_SLAB_CAP to exercise multi-slab span encoding.
        let mut store = SlabFragStore::new();
        let span0 = store.push_slice(&packed);
        assert_eq!(span0 >> 40, 0);
        let fill = vec![packed[0]; 65_000];
        let mut last_span = span0;
        let n_pushes = (FRAG_SLAB_CAP / fill.len()) + 1;
        for _ in 0..n_pushes {
            last_span = store.push_slice(&fill);
        }
        assert!(store.slabs.len() >= 2);
        assert_eq!(last_span >> 40, 1);
        let tail_span = store.push_slice(&packed);
        assert_eq!(tail_span >> 40, 1);
        assert_eq!(store.get(0).len(), 0);
        for got in [store.get(span0), store.get(tail_span)] {
            assert_eq!(got.len(), packed.len());
            for (a, b) in got.iter().zip(&packed) {
                assert_eq!(a.mz.to_bits(), b.mz.to_bits());
                assert_eq!(a.intensity.to_bits(), b.intensity.to_bits());
                assert_eq!(a.meta, b.meta);
            }
        }
    }

    #[test]
    fn soa_drop_unpredicted_matches_rows_to_drop_with_isomers_and_empty() {
        let rows = [
            (7u32, 2i32, "M[Oxidation]PEPTIDEMK"),
            (7, 2, "MPEPTIDEM[Oxidation]K"),
            (7, 2, "DECOY_KM[Oxidation]EDITPEPM"),
            (7, 3, "M[Oxidation]PEPTIDEMK"),
            (8, 2, "SAMPLER"),
        ];
        let mut cands = Candidates::with_capacity(rows.len());
        for (i, &(base, z, pep)) in rows.iter().enumerate() {
            cands.pf_id.push(i as u32);
            cands.base_id.push(base);
            cands.charge.push(z);
            cands.precursor_mz.push(400.0 + i as f64);
            cands.pforms.push(pep).unwrap();
            cands.label_id.push(0);
            cands.prot_id.push(0);
            cands.irt.push(1.0);
        }
        let keys: Vec<_> = rows.iter().map(|&(b, z, p)| pair_key(b, z, p)).collect();

        let mut alive_empty: Option<BitSet> = None;
        assert_eq!(
            drop_unpredicted_mask(&cands, &mut alive_empty, &[&[]]),
            (0, 0, 0)
        );
        assert!(alive_empty.is_none());

        let mut alive: Option<BitSet> = None;
        let (dropped, pairs, n_direct) = drop_unpredicted_mask(&cands, &mut alive, &[&[0]]);
        assert_eq!((dropped, pairs, n_direct), (3, 1, 1));
        let want = rows_to_drop(&keys, &[0]);
        let got: Vec<bool> = (0..rows.len())
            .map(|i| !alive.as_ref().unwrap().get(i))
            .collect();
        assert_eq!(got, want);
    }

    #[test]
    fn parallel_cardinality_lookup_matches_reference_dense_and_sparse() {
        let check = |groups: &[Vec<f64>]| {
            let mut store = SlabFragStore::new();
            let mut spans = Vec::with_capacity(groups.len());
            let mut cid = Vec::new();
            let mut mz = Vec::new();
            let mut buf = Vec::new();
            for (c, g) in groups.iter().enumerate() {
                buf.clear();
                for &m in g {
                    buf.push(KeptFrag::new(
                        &Fragment {
                            mz: m,
                            ordinal: 2,
                            charge: 1,
                            ion_type: IonType::B,
                        },
                        1.0,
                    ));
                    cid.push(c as u32);
                    mz.push(m);
                }
                spans.push(store.push_slice(&buf));
            }
            let order: Vec<u32> = (0..groups.len() as u32).collect();
            let (lookup, total) = CardinalityLookup::build(&order, &spans, &store);
            assert_eq!(total, mz.len());
            let want = fragment_cardinality_sorted(&cid, &mz);
            let mut got = Vec::with_capacity(mz.len());
            for &orig in &order {
                for kf in store.get(spans[orig as usize]) {
                    got.push(lookup.get(kf.mz));
                }
            }
            assert_eq!(got, want);
        };

        // Empty
        check(&[]);
        // Small dense (shared bins + repeat within candidate)
        check(&[
            vec![100.000, 100.001, 200.0],
            vec![100.004, 300.0],
            vec![200.0, 200.002],
        ]);
        // Atomic dense (> 1_000_000 and < CARDINALITY_DENSE_BINS)
        check(&[
            vec![100.0, 11_000.0],
            vec![100.002, 11_000.001],
            vec![500.0],
        ]);
        // Sparse (>= CARDINALITY_DENSE_BINS)
        check(&[
            vec![100.0, 200_000.0],
            vec![100.002, 200_000.001],
            vec![500.0],
        ]);
    }

    #[test]
    fn select_top_n_matches_stable_sort_with_ties_nan_and_signed_zeros() {
        let ref_top_n = |vals: &[f32], top_n: usize| -> Vec<usize> {
            let mut order: Vec<usize> = (0..vals.len()).collect();
            order.sort_by(|&a, &b| crate::stats::cmp_desc_nan_last_f32(vals[a], vals[b]));
            order.truncate(top_n);
            order.sort_unstable();
            order
        };
        let vals = [
            0.0f32,
            -0.0f32,
            f32::NAN,
            -f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            0.5,
            0.5,
            1.0,
            0.25,
            0.5,
        ];
        let mut order = Vec::new();
        for top_n in [1, 3, vals.len() - 1] {
            select_top_n_indices(&vals, top_n, &mut order);
            assert_eq!(order, ref_top_n(&vals, top_n), "top_n={top_n}");
        }

        // End-to-end through `keep_fragments_into` with ties, zeros, and NaNs across all top_n bounds.
        let pep = "PEPTIDEK";
        let parsed = parse_peptidoform(pep).unwrap();
        let cfg_all = PredictFragConfig {
            top_n_fragments: 1000,
            charge2_from_precursor_charge: 2,
            ..PredictFragConfig::default()
        };
        let frags = fragments_of(&parsed, 2, &cfg_all);
        let m = frags.len();
        assert!(m >= 6);
        let mut per: Vec<FragPred> = frags
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let intensity = match i {
                    0 => 0.5,
                    1 => 0.5,
                    2 => 0.0,
                    3 => -0.0,
                    4 => f32::NAN,
                    5 => -f32::NAN,
                    _ => 1.0,
                };
                FragPred {
                    key: frag_packed_key(f),
                    intensity,
                }
            })
            .collect();
        per.sort_by_key(|p| p.key);

        let mut scratch = FragScratch::default();
        let mut got = Vec::new();
        let mut ref_vals = Vec::new();
        let mut ref_native = Vec::new();
        let _ = ms2pip_values_into(&frags, &per, &parsed, &mut ref_vals, &mut ref_native);
        for top_n in [0, 1, 3, m - 1, m, m + 5] {
            let cfg = PredictFragConfig {
                top_n_fragments: top_n,
                charge2_from_precursor_charge: 2,
                ..PredictFragConfig::default()
            };
            got.clear();
            let (kept_len, oor, nonfinite, heuristic) =
                keep_fragments_into(pep, 2, &cfg, None, Some(&per), &mut scratch, &mut got);
            assert_eq!(oor, 0);
            assert!(nonfinite);
            assert!(!heuristic);
            let want_idx = ref_top_n(&ref_vals, top_n);
            assert_eq!(kept_len as usize, want_idx.len(), "top_n={top_n}");
            assert_eq!(got.len(), want_idx.len(), "top_n={top_n}");
            for (kf, &idx) in got.iter().zip(&want_idx) {
                let want = KeptFrag::new(&frags[idx], ref_vals[idx]);
                assert_eq!(kf.mz.to_bits(), want.mz.to_bits(), "top_n={top_n}");
                assert_eq!(
                    kf.intensity.to_bits(),
                    want.intensity.to_bits(),
                    "top_n={top_n}"
                );
                assert_eq!(kf.meta, want.meta, "top_n={top_n}");
            }
        }
    }

    #[test]
    fn ms2pip_values_into_matches_binary_search_reference_single_and_ch2() {
        let parsed = parse_peptidoform("PEPTIDEK").unwrap();
        let cfg = PredictFragConfig {
            charge2_from_precursor_charge: 2,
            ..PredictFragConfig::default()
        };
        let frags = fragments_of(&parsed, 2, &cfg);
        let keys: Vec<PackedFragKey> = frags.iter().map(frag_packed_key).collect();

        // (a) Charge-1-only model with charge-2 theoretical fragments (no 1-ULP shift).
        let mut per_ch1: Vec<FragPred> = frags
            .iter()
            .enumerate()
            .filter(|(i, f)| f.charge == 1 && i % 2 == 0)
            .map(|(i, f)| FragPred {
                key: frag_packed_key(f),
                intensity: 0.13 * (i as f32 + 1.0),
            })
            .collect();
        per_ch1.sort_by_key(|p| p.key);

        // (b) Charge-2 model with sparse missing ions and a NaN prediction.
        let mut per_ch2: Vec<FragPred> = frags
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 3 == 0)
            .map(|(i, f)| FragPred {
                key: frag_packed_key(f),
                intensity: if i == 3 {
                    f32::NAN
                } else {
                    0.07 * (i as f32 + 1.0)
                },
            })
            .collect();
        per_ch2.sort_by_key(|p| p.key);
        assert!(per_ch2.iter().any(|p| p.key.charge() >= 2));

        // (c) Empty `per` slice.
        let per_empty: Vec<FragPred> = Vec::new();

        let mut vals = Vec::new();
        let mut native_buf = Vec::new();
        for (label, per) in [
            ("ch1", per_ch1.as_slice()),
            ("ch2", per_ch2.as_slice()),
            ("empty", per_empty.as_slice()),
        ] {
            let (want_vals, want_heur) = ms2pip_values(&keys, per, || {
                crate::predict::native_intensities(&parsed, &frags)
            });
            let got_heur = ms2pip_values_into(&frags, per, &parsed, &mut vals, &mut native_buf);
            assert_eq!(got_heur, want_heur, "{label}");
            assert_eq!(vals.len(), want_vals.len(), "{label}");
            for (a, b) in vals.iter().zip(&want_vals) {
                assert_eq!(a.to_bits(), b.to_bits(), "{label}");
            }
        }

        // (d) Clamped charge > 255 collision edge case (256 and 257 both clamp to 255).
        let clamped_frags = [
            Fragment {
                mz: 100.0,
                ordinal: 2,
                charge: 256,
                ion_type: IonType::B,
            },
            Fragment {
                mz: 100.0,
                ordinal: 2,
                charge: 257,
                ion_type: IonType::B,
            },
        ];
        let clamped_keys: Vec<PackedFragKey> = clamped_frags.iter().map(frag_packed_key).collect();
        let clamped_per = [FragPred {
            key: PackedFragKey::new(b'b', 2, 255),
            intensity: 0.42,
        }];
        let (want_vals, want_heur) = ms2pip_values(&clamped_keys, &clamped_per, || unreachable!());
        let got_heur = ms2pip_values_into(
            &clamped_frags,
            &clamped_per,
            &parsed,
            &mut vals,
            &mut native_buf,
        );
        assert_eq!(got_heur, want_heur);
        assert_eq!(vals.len(), want_vals.len());
        for (a, b) in vals.iter().zip(&want_vals) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn keep_fragments_into_checks_nonfinite_before_mz_range_filter() {
        let pep = "PEPTIDEK";
        let cfg = PredictFragConfig {
            charge2_from_precursor_charge: 2,
            ..PredictFragConfig::default()
        };
        let parsed = parse_peptidoform(pep).unwrap();
        let frags = fragments_of(&parsed, 2, &cfg);
        let first = frags[0];
        let mut per: Vec<FragPred> = frags
            .iter()
            .enumerate()
            .map(|(i, f)| FragPred {
                key: frag_packed_key(f),
                intensity: if i == 0 { f32::NAN } else { 1.0 },
            })
            .collect();
        per.sort_by_key(|p| p.key);
        let range = (first.mz + 1.0, f64::INFINITY);
        let expected_oor = frags
            .iter()
            .filter(|f| !(f.mz >= range.0 && f.mz <= range.1))
            .count() as u32;
        assert!(expected_oor >= 1);

        let mut scratch = FragScratch::default();
        let mut out_kept = Vec::new();
        let (_, oor, nonfinite, _) = keep_fragments_into(
            pep,
            2,
            &cfg,
            Some(range),
            Some(&per),
            &mut scratch,
            &mut out_kept,
        );
        assert!(nonfinite, "NaN outside fragment m/z range must be flagged");
        assert_eq!(oor, expected_oor);
    }

    #[test]
    fn mod_signature_into_and_mod_sig_set_match_reference_with_ascii_case_order() {
        let p = "[Acetyl]-K[Acetyl]S[Phospho]K[zmod]M[Oxidation]C[Carbamidomethyl]E-[Amidated]";
        let want = "Acetyl,Carbamidomethyl,Oxidation,Phospho,c-term:Amidated,n-term:Acetyl,zmod";
        let mut tokens: Vec<(ModTag, &str)> = Vec::new();
        let mut buf = String::new();
        mod_signature_into(p, &mut tokens, &mut buf);
        assert_eq!(buf, want);
        assert_eq!(mod_signature(p), want);
        let decoy = format!("DECOY_{p}");
        mod_signature_into(&decoy, &mut tokens, &mut buf);
        assert_eq!(buf, want);
        assert_eq!(mod_signature(&decoy), want);

        // Exercise single->many ModSigSet promotion, repeat inserts/lookups, and duplicate misses.
        let rows = [
            (7u32, 2i32, "PEPTM[Oxidation]IDEK"),
            (7, 2, "DECOY_KEDIM[Oxidation]TPEP"),
            (7, 2, "PEPTM[Oxidation]C[Carbamidomethyl]IDEK"),
            (7, 2, "PEPTC[Carbamidomethyl]M[Oxidation]IDEK"),
            (7, 2, "[Acetyl]-PEPTIDEK"),
            (7, 2, "PEPTIDEK[Acetyl]"), // same (base, z), distinct signature: stays alive
            (7, 3, "PEPTM[Oxidation]IDEK"), // different z: stays alive
            (8, 2, "SAMPLER"),
        ];
        let mut cands = Candidates::with_capacity(rows.len());
        for (i, &(base, z, pep)) in rows.iter().enumerate() {
            cands.pf_id.push(i as u32);
            cands.base_id.push(base);
            cands.charge.push(z);
            cands.precursor_mz.push(400.0 + i as f64);
            cands.pforms.push(pep).unwrap();
            cands.label_id.push(0);
            cands.prot_id.push(0);
            cands.irt.push(1.0);
        }
        let keys: Vec<_> = rows.iter().map(|&(b, z, p)| pair_key(b, z, p)).collect();
        // Misses: rows 0, 1 (same pair), 2 (2nd sig on (7,2) -> One->Many), 4 (3rd sig on (7,2) -> Many),
        // with duplicates across missing slices.
        let missing: [&[usize]; 3] = [&[0, 2], &[1, 2], &[4, 0]];
        let mut alive: Option<BitSet> = None;
        let (dropped, pairs, n_direct) = drop_unpredicted_mask(&cands, &mut alive, &missing);
        assert_eq!((dropped, pairs, n_direct), (5, 3, 4));
        let want_drop = rows_to_drop(&keys, &[0, 1, 2, 4]);
        let got_drop: Vec<bool> = (0..rows.len())
            .map(|i| !alive.as_ref().unwrap().get(i))
            .collect();
        assert_eq!(got_drop, want_drop);
    }

    #[test]
    fn fragment_batch_writer_matches_write_table_chunked_hashed_byte_for_byte() {
        let dir = std::env::temp_dir().join(format!("mumdia_pf_batch_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = |n: &str| dir.join(n).to_string_lossy().into_owned();

        let ref_write = |out: &str,
                         order: &[u32],
                         frag_spans: &[u64],
                         frag_store: &SlabFragStore,
                         cardinality: &CardinalityLookup,
                         total_frags: usize| {
            let mut cur_cid = 0usize;
            let mut cur_frag = 0usize;
            mumdia_io::table::write_table_chunked_hashed(out, total_frags, |rows| {
                let k = rows.len();
                let (mut f_cid, mut f_mz, mut f_int) = (
                    Vec::with_capacity(k),
                    Vec::with_capacity(k),
                    Vec::with_capacity(k),
                );
                let (mut f_name, mut f_ion, mut f_ord, mut f_chg, mut f_card) = (
                    Vec::with_capacity(k),
                    Vec::with_capacity(k),
                    Vec::with_capacity(k),
                    Vec::with_capacity(k),
                    Vec::with_capacity(k),
                );
                let mut remaining = k;
                while remaining > 0 {
                    let orig = order[cur_cid] as usize;
                    let slice = frag_store.get(frag_spans[orig]);
                    let avail = slice.len() - cur_frag;
                    if avail == 0 {
                        cur_cid += 1;
                        cur_frag = 0;
                        continue;
                    }
                    let take = avail.min(remaining);
                    let cid_u32 = cur_cid as u32;
                    for &kf in &slice[cur_frag..cur_frag + take] {
                        let ion = kf.ion_type();
                        let ord = kf.ordinal();
                        let chg = kf.charge();
                        f_cid.push(cid_u32);
                        f_mz.push(kf.mz);
                        f_int.push(kf.intensity);
                        f_name.push(mumdia_core::mass::frag_name(ion, ord, chg));
                        f_ion.push(ion.symbol().to_string());
                        f_ord.push(ord as i32);
                        f_chg.push(i32::from(chg));
                        f_card.push(cardinality.get(kf.mz));
                    }
                    cur_frag += take;
                    remaining -= take;
                    if cur_frag == slice.len() {
                        cur_cid += 1;
                        cur_frag = 0;
                    }
                }
                Ok(vec![
                    mumdia_io::table::Col::U32("candidate_id".into(), f_cid),
                    mumdia_io::table::Col::F64("mz".into(), f_mz),
                    mumdia_io::table::Col::F32("predicted_intensity".into(), f_int),
                    mumdia_io::table::Col::Str("name".into(), f_name),
                    mumdia_io::table::Col::Str("ion_type".into(), f_ion),
                    mumdia_io::table::Col::I32("ordinal".into(), f_ord),
                    mumdia_io::table::Col::I32("frag_charge".into(), f_chg),
                    mumdia_io::table::Col::I32("cardinality".into(), f_card),
                ])
            })
            .unwrap()
        };

        let check = |tag: &str, store: &SlabFragStore, spans: &[u64]| {
            let order: Vec<u32> = (0..spans.len() as u32).collect();
            let (card, total) = CardinalityLookup::build(&order, spans, store);
            let p_new = path(&format!("{tag}_new.parquet"));
            let p_old = path(&format!("{tag}_old.parquet"));
            let w_new =
                write_fragments_batch_hashed(&p_new, &order, spans, store, &card, total).unwrap();
            let w_old = ref_write(&p_old, &order, spans, store, &card, total);
            assert_eq!(w_new.rows, w_old.rows, "{tag}");
            assert_eq!(w_new.content_hash, w_old.content_hash, "{tag}");
            assert_eq!(
                std::fs::read(&p_new).unwrap(),
                std::fs::read(&p_old).unwrap(),
                "{tag} byte mismatch"
            );
        };

        // (a) Empty table (total_frags == 0).
        check("empty", &SlabFragStore::new(), &[]);

        // (b) Small single-chunk library including out-of-LUT ordinal and charge.
        let mut store_small = SlabFragStore::new();
        let small_frags = [
            KeptFrag::new(
                &Fragment {
                    mz: 227.1,
                    ordinal: 2,
                    charge: 1,
                    ion_type: IonType::B,
                },
                1.0,
            ),
            KeptFrag::new(
                &Fragment {
                    mz: 352.2,
                    ordinal: 128,
                    charge: 9,
                    ion_type: IonType::Y,
                },
                0.5,
            ),
        ];
        let s_spans = [store_small.push_slice(&small_frags)];
        check("small", &store_small, &s_spans);

        // (c) Multi-chunk library (> 65,536 fragments) mixing cached and fallback names.
        let mut store_multi = SlabFragStore::new();
        let mut m_spans = Vec::with_capacity(6_600);
        let mut buf = Vec::with_capacity(10);
        for c in 0..6_600usize {
            buf.clear();
            for j in 0..10u32 {
                let ord = if (c + j as usize).is_multiple_of(17) {
                    128
                } else {
                    2 + (j % 12)
                };
                let chg = if (c + j as usize).is_multiple_of(23) {
                    9
                } else {
                    1 + (j % 2) as i16
                };
                let ion = if j % 2 == 0 { IonType::B } else { IonType::Y };
                buf.push(KeptFrag::new(
                    &Fragment {
                        mz: 200.0 + ((c % 500) as f64) * 0.5 + f64::from(j),
                        ordinal: ord,
                        charge: chg,
                        ion_type: ion,
                    },
                    (j as f32 + 1.0) / 10.0,
                ));
            }
            m_spans.push(store_multi.push_slice(&buf));
        }
        check("multi", &store_multi, &m_spans);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod im_tests {
    use super::*;
    use mumdia_core::mass::parse_peptidoform;

    #[test]
    fn im_requests_are_deduplicated_by_peptidoform_and_charge_in_first_seen_order() {
        let rows = [
            ("SAMPLER", 2, 401.2),
            ("PEPTIDEK", 2, 465.7),
            ("SAMPLER", 2, 401.2),
            ("SAMPLER", 3, 267.8),
            ("DECOY_KEDITPEP", 2, 465.7),
            ("PEPTIDEK", 2, 465.7),
        ];
        let keys = ImKeys::of(rows.iter().map(|&(p, z, mz)| (p, z, mz)));
        assert_eq!(
            keys.peps,
            ["SAMPLER", "PEPTIDEK", "SAMPLER", "DECOY_KEDITPEP"],
            "one request per (peptidoform, charge), the charge-3 form its own"
        );
        assert_eq!(keys.charges, [2, 2, 3, 2]);
        assert_eq!(keys.mzs, [401.2, 465.7, 267.8, 465.7]);
        assert_eq!(keys.row_ids, [0, 1, 0, 2, 3, 1]);
        assert_eq!(keys.ids(), [0, 1, 2, 3]);
        // The same rows give the same request, whatever the hasher.
        assert_eq!(ImKeys::of(rows.iter().map(|&(p, z, mz)| (p, z, mz))), keys);
    }

    #[test]
    fn im_values_follow_their_key_and_misses_are_reported_per_row() {
        let rows = [("A", 2, 1.0), ("B", 2, 2.0), ("A", 2, 1.0), ("A", 3, 0.7)];
        let keys = ImKeys::of(rows.iter().copied());
        // The worker returned nothing for ("A", 3).
        let out: HashMap<u32, f64> = [(0, 0.81), (1, 0.93)].into_iter().collect();
        let mut slots = vec![None; rows.len()];
        let missing = assign_im(slots.iter_mut(), &keys, &out);
        assert_eq!(slots, [Some(0.81), Some(0.93), Some(0.81), None]);
        assert_eq!(missing, [3]);
    }

    #[test]
    fn an_im_miss_is_dropped_with_its_pair_like_any_other() {
        // Rows 0 and 1 are a target and its decoy; row 2 another precursor. IM2Deep missed
        // the decoy only, and both members of the pair leave the library.
        let keys = vec![
            pair_key(7, 2, "PEPTIDEK"),
            pair_key(7, 2, "KEDITPEP"),
            pair_key(8, 2, "SAMPLER"),
        ];
        let im_missing = [1usize];
        let missing = unpredicted_rows(&[&[], &[], &im_missing]);
        assert_eq!(missing, [1]);
        assert_eq!(rows_to_drop(&keys, &missing), [true, true, false]);
        // One row missed by two predictors counts once.
        assert_eq!(unpredicted_rows(&[&[2, 0], &[2], &[1]]), [0, 1, 2]);
    }

    #[test]
    fn a_library_without_an_im_predictor_is_the_version_1_table() {
        let dir = std::env::temp_dir().join(format!("mumdia_pf_v1_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = |n: &str| dir.join(n).to_string_lossy().into_owned();
        mumdia_io::table::write_table(
            &path("peptidoforms.parquet"),
            vec![
                Col::U32("id".into(), vec![0, 1]),
                Col::U32("base_peptide_id".into(), vec![0, 0]),
                Col::Str(
                    "peptidoform".into(),
                    vec!["PEPTIDEK".into(), "KEDITPEP".into()],
                ),
                Col::I32("charge".into(), vec![2, 2]),
                Col::Str("label".into(), vec!["target".into(), "decoy".into()]),
                Col::Str("protein".into(), vec!["P1".into(), "DECOY_P1".into()]),
            ],
        )
        .unwrap();
        let cfg = PredictFragConfig::default();
        let (prec, out_f) = (path("prec.parquet"), path("frag.parquet"));
        run(PredictFragParams {
            peptidoforms: &path("peptidoforms.parquet"),
            out_precursors: &prec,
            out_fragments: &out_f,
            cfg: &cfg,
            work_dir: &path("work"),
            rt_placeholder: false,
            run_has_im: false,
        })
        .unwrap();
        assert_eq!(
            mumdia_io::table::column_names(&prec).unwrap(),
            [
                "candidate_id",
                "peptidoform_id",
                "base_peptide_id",
                "peptidoform",
                "charge",
                "precursor_mz",
                "predicted_irt",
                "label",
                "protein",
                "n_fragments"
            ]
        );
        let report: serde_json::Value =
            mumdia_io::json::read_json(&format!("{prec}.report.json")).unwrap();
        assert_eq!(report["schema_version"], 1);
        assert!(report["params"].get("im_predictor").is_none());
        assert!(report["stats"].get("without_im").is_none());
        assert!(!report["model_identity"]
            .as_str()
            .unwrap()
            .contains("im2deep"));
        assert_eq!(
            artifact::fragment_library_precursors(false),
            artifact::FRAGMENT_LIBRARY_PRECURSORS
        );
        assert_eq!(artifact::fragment_library_precursors(true).1, 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Write a peptidoforms table of (base peptide, peptidoform, label) rows at charge 2
    /// and run predict-frag on the native models with `cfg`; returns the precursor and
    /// fragment tables' paths and the directory.
    fn predict(
        tag: &str,
        rows: &[(u32, &str, &str)],
        cfg: &PredictFragConfig,
    ) -> (Result<(u64, u64)>, String, String, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("mumdia_pf_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = |n: &str| dir.join(n).to_string_lossy().into_owned();
        let n = rows.len() as u32;
        mumdia_io::table::write_table(
            &path("peptidoforms.parquet"),
            vec![
                Col::U32("id".into(), (0..n).collect()),
                Col::U32("base_peptide_id".into(), rows.iter().map(|r| r.0).collect()),
                Col::Str(
                    "peptidoform".into(),
                    rows.iter().map(|r| r.1.to_string()).collect(),
                ),
                Col::I32("charge".into(), vec![2; rows.len()]),
                Col::Str(
                    "label".into(),
                    rows.iter().map(|r| r.2.to_string()).collect(),
                ),
                Col::Str("protein".into(), vec!["P1".to_string(); rows.len()]),
            ],
        )
        .unwrap();
        let (prec, frag) = (path("prec.parquet"), path("frag.parquet"));
        let result = run(PredictFragParams {
            peptidoforms: &path("peptidoforms.parquet"),
            out_precursors: &prec,
            out_fragments: &frag,
            cfg,
            work_dir: &path("work"),
            rt_placeholder: false,
            run_has_im: false,
        });
        (result, prec, frag, dir)
    }

    /// The fragment m/z limits remove every fragment outside them before the top-N
    /// selection, and a candidate left without a fragment leaves with its pair: here the
    /// target PEPTIDEK has no fragment in a narrow window around one of its decoy's, so
    /// both go, while the second pair, which has that fragment on both sides, stays.
    #[test]
    fn fragment_mz_limits_filter_fragments_and_drop_emptied_candidates_with_their_pair() {
        let frags_of = |s: &str| -> Vec<f64> {
            parse_peptidoform(s)
                .unwrap()
                .fragments(&[1, 2])
                .iter()
                .map(|f| f.mz)
                .collect()
        };
        let (target, decoy) = ("PEPTIDEK", "EDITPEPK");
        let tf = frags_of(target);
        let f = frags_of(decoy)
            .into_iter()
            .find(|m| tf.iter().all(|t| (t - m).abs() > 0.5))
            .expect("a decoy fragment the target does not share");
        let rows = [
            (0, target, "target"),
            (0, decoy, "decoy"),
            (1, decoy, "target"),
            (1, decoy, "decoy"),
        ];
        let cfg = PredictFragConfig {
            fragment_mz_min: Some(f - 0.1),
            fragment_mz_max: Some(f + 0.1),
            ..PredictFragConfig::default()
        };
        let (result, prec, frag, dir) = predict("fragmz", &rows, &cfg);
        let (n_prec, n_frag) = result.unwrap();
        assert_eq!(n_prec, 2);
        let t = TableFile::open(&prec).unwrap();
        assert_eq!(t.u32("base_peptide_id").unwrap(), [1, 1]);
        let ft = TableFile::open(&frag).unwrap();
        let mz = ft.f64("mz").unwrap();
        assert_eq!(mz.len() as u64, n_frag);
        assert!(mz.iter().all(|m| (m - f).abs() <= 0.1), "{mz:?}");
        let report: serde_json::Value =
            mumdia_io::json::read_json(&format!("{prec}.report.json")).unwrap();
        assert_eq!(
            report["stats"]["candidates_dropped_without_fragments_in_range"],
            2
        );
        assert_eq!(
            report["stats"]["pairs_dropped_without_fragments_in_range"],
            1
        );
        assert!(report["params"]["fragment_mz_min"].is_number());
        let _ = std::fs::remove_dir_all(&dir);

        // Without the limits the report carries none of the new entries.
        let (result, prec, _, dir) = predict("fragmz_off", &rows, &PredictFragConfig::default());
        assert_eq!(result.unwrap().0, 4);
        let report: serde_json::Value =
            mumdia_io::json::read_json(&format!("{prec}.report.json")).unwrap();
        assert!(report["stats"].get("fragments_out_of_mz_range").is_none());
        assert!(report["params"].get("fragment_mz_min").is_none());
        let _ = std::fs::remove_dir_all(&dir);

        // A range no fragment falls in is an error, not an empty library.
        let none = PredictFragConfig {
            fragment_mz_min: Some(90_000.0),
            ..PredictFragConfig::default()
        };
        let (result, _, _, dir) = predict("fragmz_none", &rows, &none);
        let err = result.unwrap_err().to_string();
        assert!(err.contains("leaves no candidate"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn end_to_end_native_and_mock_sidecar_byte_identity_and_order() {
        let dir = std::env::temp_dir().join(format!("mumdia_pf_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = |n: &str| dir.join(n).to_string_lossy().into_owned();

        // 1. Ties in precursor_mz (PEPTIDEK / KEDITPEP), a parse error, and a short 2-mer.
        let inp1 = path("in1.parquet");
        mumdia_io::table::write_table(
            &inp1,
            vec![
                Col::U32("id".into(), vec![10, 20, 30, 40]),
                Col::U32("base_peptide_id".into(), vec![1, 2, 1, 3]),
                Col::Str(
                    "peptidoform".into(),
                    vec![
                        "PEPTIDEK".into(),
                        "PEPBIDE".into(),
                        "KEDITPEP".into(),
                        "AK".into(),
                    ],
                ),
                Col::I32("charge".into(), vec![2, 2, 2, 2]),
                Col::Str(
                    "label".into(),
                    vec![
                        "target".into(),
                        "target".into(),
                        "decoy".into(),
                        "target".into(),
                    ],
                ),
                Col::Str("protein".into(), vec!["P1".into(); 4]),
            ],
        )
        .unwrap();
        let cfg = PredictFragConfig::default();
        let (prec1, frag1) = (path("prec1.parquet"), path("frag1.parquet"));
        let (pw1, fw1) = run_hashed(PredictFragParams {
            peptidoforms: &inp1,
            out_precursors: &prec1,
            out_fragments: &frag1,
            cfg: &cfg,
            work_dir: &path("work1"),
            rt_placeholder: false,
            run_has_im: false,
        })
        .unwrap();
        assert_eq!(pw1.rows, 2);
        assert_eq!(
            pw1.content_hash,
            mumdia_io::hash::blake3_file(&prec1).unwrap()
        );
        assert_eq!(
            fw1.content_hash,
            mumdia_io::hash::blake3_file(&frag1).unwrap()
        );
        let pt1 = TableFile::open(&prec1).unwrap();
        assert_eq!(pt1.u32("candidate_id").unwrap(), [0, 1]);
        assert_eq!(pt1.u32("peptidoform_id").unwrap(), [10, 30]);
        let r1: serde_json::Value =
            mumdia_io::json::read_json(&format!("{prec1}.report.json")).unwrap();
        assert_eq!(r1["stats"]["parse_errors"], 1);
        assert_eq!(r1["content_hash"], pw1.content_hash);

        // 2. Multi-chunk fragment output (> WRITE_TABLE_CHUNK_ROWS = 65_536 fragments).
        // 6,000 candidates of length 8+ with top_n=12 produce 72,000 fragments across 2 chunks.
        let n_cands = 6_000usize;
        let motifs = ["PEPTIDEK", "KEDITPEP", "SAMPLERK", "VAAALEEK"];
        let inp2 = path("in2.parquet");
        mumdia_io::table::write_table(
            &inp2,
            vec![
                Col::U32("id".into(), (0..n_cands as u32).collect()),
                Col::U32(
                    "base_peptide_id".into(),
                    (0..n_cands).map(|i| (i / 2) as u32).collect(),
                ),
                Col::Str(
                    "peptidoform".into(),
                    (0..n_cands)
                        .map(|i| motifs[i % motifs.len()].to_string())
                        .collect(),
                ),
                Col::I32("charge".into(), vec![2; n_cands]),
                Col::Str(
                    "label".into(),
                    (0..n_cands)
                        .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
                        .collect(),
                ),
                Col::Str(
                    "protein".into(),
                    (0..n_cands).map(|i| format!("P{}", i % 10)).collect(),
                ),
            ],
        )
        .unwrap();
        let cfg_multi = PredictFragConfig {
            top_n_fragments: 12,
            charge2_from_precursor_charge: 2,
            ..PredictFragConfig::default()
        };
        let (prec2, frag2) = (path("prec2.parquet"), path("frag2.parquet"));
        let (pw2, fw2) = run_hashed(PredictFragParams {
            peptidoforms: &inp2,
            out_precursors: &prec2,
            out_fragments: &frag2,
            cfg: &cfg_multi,
            work_dir: &path("work2"),
            rt_placeholder: false,
            run_has_im: false,
        })
        .unwrap();
        assert_eq!(pw2.rows, n_cands as u64);
        assert!(fw2.rows > WRITE_TABLE_CHUNK_ROWS as u64);
        assert_eq!(
            pw2.content_hash,
            mumdia_io::hash::blake3_file(&prec2).unwrap()
        );
        assert_eq!(
            fw2.content_hash,
            mumdia_io::hash::blake3_file(&frag2).unwrap()
        );
        let pt2 = TableFile::open(&prec2).unwrap();
        let mzs = pt2.f64("precursor_mz").unwrap();
        let pfids = pt2.u32("peptidoform_id").unwrap();
        assert!(mzs.windows(2).all(|w| w[0].total_cmp(&w[1]).is_le()));
        // Ties in precursor_mz keep ascending input peptidoform_id order.
        for w in mzs.windows(2).zip(pfids.windows(2)) {
            if w.0[0].to_bits() == w.0[1].to_bits() {
                assert!(w.1[0] < w.1[1]);
            }
        }
        let ft2 = TableFile::open(&frag2).unwrap();
        assert_eq!(
            mumdia_io::table::column_names(&frag2).unwrap(),
            [
                "candidate_id",
                "mz",
                "predicted_intensity",
                "name",
                "ion_type",
                "ordinal",
                "frag_charge",
                "cardinality",
            ]
        );
        let f_cid = ft2.u32("candidate_id").unwrap();
        let f_mz = ft2.f64("mz").unwrap();
        let f_card = ft2.i32("cardinality").unwrap();
        assert_eq!(f_card, fragment_cardinality_sorted(&f_cid, &f_mz));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn first_seen_rows_identity_and_mapped_match_first_seen_reference() {
        // Empty input.
        let (u, r) = first_seen_rows(0, 0, |i| i);
        assert!(u.is_empty());
        assert!(matches!(r, RowIds::Identity(0)));
        assert_eq!(r.len(), 0);

        // All-unique rows take the `Identity` path with no mapping Vec.
        let uniq = [("A", 2), ("B", 2), ("A", 3), ("C", 2)];
        let (u, r) = first_seen_rows(uniq.len(), uniq.len(), |i| uniq[i]);
        assert_eq!(u, [0, 1, 2, 3]);
        assert!(matches!(r, RowIds::Identity(4)));
        assert_eq!(r.len(), 4);
        assert_eq!((0..4).map(|i| r.get(i)).collect::<Vec<_>>(), [0, 1, 2, 3]);

        // Duplicate-heavy rows match `first_seen`.
        let dup = [("A", 2), ("B", 2), ("A", 2), ("A", 3), ("B", 2), ("C", 2)];
        let (ref_u, ref_r) =
            first_seen(dup.iter().copied().enumerate().map(|(i, k)| (k, i as u32)));
        let (u, r) = first_seen_rows(dup.len(), dup.len(), |i| dup[i]);
        assert_eq!(u, ref_u);
        assert!(matches!(r, RowIds::Mapped(_)));
        assert_eq!(r.len(), dup.len());
        assert_eq!((0..dup.len()).map(|i| r.get(i)).collect::<Vec<_>>(), ref_r);

        // Duplicate appearing only at the very last row still materializes exact prefix `0..i`.
        let last_dup = [("A", 2), ("B", 2), ("C", 2), ("D", 2), ("B", 2)];
        let (ref_u, ref_r) = first_seen(
            last_dup
                .iter()
                .copied()
                .enumerate()
                .map(|(i, k)| (k, i as u32)),
        );
        let (u, r) = first_seen_rows(last_dup.len(), last_dup.len(), |i| last_dup[i]);
        assert_eq!(u, ref_u);
        assert!(matches!(r, RowIds::Mapped(_)));
        assert_eq!(r.len(), last_dup.len());
        assert_eq!(
            (0..last_dup.len()).map(|i| r.get(i)).collect::<Vec<_>>(),
            ref_r
        );
    }
}
