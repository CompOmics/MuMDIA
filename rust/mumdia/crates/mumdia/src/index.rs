//! The inverted fragment index (docs/06_predict_frag_index_matchers.md), shared
//! by search-seed and extract.
//!
//! Structure-of-Arrays, flat and contiguous: three parallel arrays
//! (`idx_mz`, `idx_cid`, `idx_int`) globally sorted by fragment m/z, then
//! chunked into fixed buckets; within a bucket the order is precursor m/z
//! (== `candidate_id`, since candidates are ordered by precursor m/z at library
//! build). One binary search over `bucket_min` selects buckets overlapping a
//! query, a second over `candidate_id` narrows to the isolation-window slice,
//! and a linear tail applies the exact ppm bound (mirrors Sage `page_search`).
//!
//! MVP stores the index m/z as f32 and does all ppm math in f64
//! (docs/06_predict_frag_index_matchers.md). RT is applied as a per-candidate
//! window post-filter at probe time rather than a pre-partition (the documented
//! fallback, docs/09_extract.md), which keeps the index run-independent.

use anyhow::{Context, Result};
use arrow::array::{
    Array, ArrayRef, Float32Array, Float64Array, Int32Array, StringArray, UInt32Array,
};
use mumdia_core::constants::ppm_bounds;
use mumdia_io::table::{
    require_no_nulls, BatchReader, ScanOptions, StrBatch, StrInterner, TableFile,
};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

/// Fragment rows per decoded batch while streaming the fragment table (a few MB).
const FRAG_BATCH_ROWS: usize = 1 << 16;

/// Most parts a fragment table is decoded in at once. A part decoder holds its own page
/// buffers and batches (about 4-5 MB each on the AIF library in 1M-row groups: 16 parts
/// put 70 MB on the seed peak), so the count is bounded rather than left to the thread
/// count of a large host.
const LOAD_PARTS_MAX: usize = 16;

/// Precursor rows per decoded batch for the two columns that are validated in a streaming
/// pass and never kept (`label`, `candidate_id`).
const PREC_BATCH_ROWS: usize = 1 << 16;

/// Most precursors for which extract's library holds the columns only its accepted rows are
/// written from (peptidoform, protein, `base_peptide_id`, `predicted_irt`: 12 bytes a
/// precursor plus the text). Past it they are dropped once validated and read again, for the
/// accepted rows, as the rows are written ([`WriterCursor`]). The second read decodes the four
/// columns once more per extract, on the thread that hands the rows to the writer, so a
/// library whose text is a few GB at most is spared it.
const WRITER_COLS_RESIDENT_MAX: usize = 50_000_000;

/// Group an empty protein is read as.
const UNASSIGNED: &str = "UNASSIGNED";

/// Maximum rows peeked from part 0's `name` column to seed per-part fragment interners.
const DICT_SEED_ROWS: usize = 16_384;

const U8_TO_I32: [i32; 256] = {
    let mut a = [0i32; 256];
    let mut i = 0;
    while i < 256 {
        a[i] = i as i32;
        i += 1;
    }
    a
};

/// Compact per-candidate precursor charge column: 1 B/cand (`U8`) when every charge is
/// in `0..=255`, promoting to `I32` otherwise.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChargeCol {
    U8(Vec<u8>),
    I32(Vec<i32>),
}

impl ChargeCol {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            ChargeCol::U8(v) => v.len(),
            ChargeCol::I32(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(&self, i: usize) -> i32 {
        match self {
            ChargeCol::U8(v) => v[i] as i32,
            ChargeCol::I32(v) => v[i],
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            ChargeCol::U8(v) => crate::memlog::bytes_of(v),
            ChargeCol::I32(v) => crate::memlog::bytes_of(v),
        }
    }
}

impl std::ops::Index<usize> for ChargeCol {
    type Output = i32;

    #[inline]
    fn index(&self, i: usize) -> &i32 {
        match self {
            ChargeCol::U8(v) => &U8_TO_I32[v[i] as usize],
            ChargeCol::I32(v) => &v[i],
        }
    }
}

impl PartialEq<Vec<i32>> for ChargeCol {
    fn eq(&self, other: &Vec<i32>) -> bool {
        self.len() == other.len() && other.iter().enumerate().all(|(i, &x)| self.get(i) == x)
    }
}

/// Compact per-candidate decoy bitset (0.125 B/cand). Invariant: padding bits above `len`
/// in the last word are always 0, so `count_ones` is a single POPCNT sweep.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoyBits {
    words: Vec<u64>,
    len: usize,
}

impl DecoyBits {
    pub fn with_capacity(n: usize) -> DecoyBits {
        DecoyBits {
            words: Vec::with_capacity(n.div_ceil(64)),
            len: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, v: bool) {
        let bit = self.len & 63;
        if bit == 0 {
            self.words.push(u64::from(v));
        } else if v {
            let last = self.words.len() - 1;
            self.words[last] |= 1u64 << bit;
        }
        self.len += 1;
    }

    /// Append the lowest `bits` (`1..=64`) bits of `word` at a word-aligned offset
    /// (`self.len % 64 == 0`). Upper bits above `bits` are masked to zero.
    #[inline]
    pub fn push_word(&mut self, word: u64, bits: usize) {
        debug_assert_eq!(self.len & 63, 0);
        debug_assert!((1..=64).contains(&bits));
        let masked = if bits == 64 {
            word
        } else {
            word & ((1u64 << bits) - 1)
        };
        self.words.push(masked);
        self.len += bits;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn get(&self, i: usize) -> bool {
        assert!(
            i < self.len,
            "index out of bounds: the len is {} but the index is {i}",
            self.len
        );
        (self.words[i >> 6] >> (i & 63)) & 1 != 0
    }

    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn bytes(&self) -> usize {
        crate::memlog::bytes_of(&self.words)
    }
}

impl std::ops::Index<usize> for DecoyBits {
    type Output = bool;

    #[inline]
    fn index(&self, i: usize) -> &bool {
        if self.get(i) {
            &true
        } else {
            &false
        }
    }
}

impl PartialEq<Vec<bool>> for DecoyBits {
    fn eq(&self, other: &Vec<bool>) -> bool {
        self.len == other.len() && other.iter().enumerate().all(|(i, &b)| self.get(i) == b)
    }
}

/// Interned fragment-name ids, one byte per fragment while the library has at most 256 names
/// (`hi` is then empty) and two beyond.
///
/// Two byte planes rather than a `u8` and a `u16` array: the loader knows the dictionary's
/// size only when the pass ends, and a zeroed `hi` that no id reached is never touched, so it
/// costs address space and no memory, and is dropped. Widening therefore neither copies the
/// ids nor decodes the table again, and the load peak never exceeds two bytes per fragment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NameIds {
    lo: Vec<u8>,
    hi: Vec<u8>,
}

/// Names whose ids fit the low byte plane of [`NameIds`].
const BYTE_NAMES: usize = 256;

impl NameIds {
    /// `n` zero ids, both planes allocated.
    fn zeroed(n: usize) -> NameIds {
        NameIds {
            lo: vec![0; n],
            hi: vec![0; n],
        }
    }

    /// Drop the high plane when `n_names` ids do not need it.
    fn trimmed(mut self, n_names: usize) -> NameIds {
        if n_names <= BYTE_NAMES {
            self.hi = Vec::new();
        }
        self
    }

    fn as_mut(&mut self) -> NameIdsMut<'_> {
        NameIdsMut {
            lo: &mut self.lo,
            hi: &mut self.hi,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.lo.is_empty()
    }

    fn slice(&self, r: std::ops::Range<usize>) -> NameIdSlice<'_> {
        NameIdSlice {
            lo: &self.lo[r.clone()],
            hi: if self.hi.is_empty() { &[] } else { &self.hi[r] },
        }
    }

    fn bytes(&self) -> usize {
        crate::memlog::bytes_of(&self.lo) + crate::memlog::bytes_of(&self.hi)
    }
}

impl From<Vec<u16>> for NameIds {
    fn from(ids: Vec<u16>) -> NameIds {
        let n_names = ids.iter().max().map_or(0, |&m| m as usize + 1);
        NameIds {
            lo: ids.iter().map(|&id| id as u8).collect(),
            hi: ids.iter().map(|&id| (id >> 8) as u8).collect(),
        }
        .trimmed(n_names)
    }
}

/// One candidate's name ids ([`Library::cand_frags`]).
#[derive(Clone, Copy, Debug)]
pub struct NameIdSlice<'a> {
    lo: &'a [u8],
    hi: &'a [u8],
}

impl NameIdSlice<'_> {
    /// Replace `out` with `f` of every id; the id width is matched once, not per fragment.
    pub fn map_into<T>(self, out: &mut Vec<T>, f: impl Fn(u16) -> T) {
        out.clear();
        if self.hi.is_empty() {
            out.extend(self.lo.iter().map(|&l| f(l as u16)));
        } else {
            let ids = self.lo.iter().zip(self.hi);
            out.extend(ids.map(|(&l, &h)| f(u16::from_le_bytes([l, h]))));
        }
    }
}

/// The loader's view of (a part of) a [`NameIds`] with both planes allocated.
struct NameIdsMut<'a> {
    lo: &'a mut [u8],
    hi: &'a mut [u8],
}

impl NameIdsMut<'_> {
    #[inline]
    fn set(&mut self, j: usize, id: u16) {
        put_name_id(&mut self.lo[j], &mut self.hi[j], id);
    }
}

/// Write an id into zeroed planes. The high byte is left alone when it is 0: writing it would
/// make the pages of a plane that is about to be dropped resident.
#[inline]
fn put_name_id(lo: &mut u8, hi: &mut u8, id: u16) {
    *lo = id as u8;
    if id as usize >= BYTE_NAMES {
        *hi = (id >> 8) as u8;
    }
}

/// One candidate as an owned record: the input of [`Library::from_candidates`], which is how
/// tests and benchmarks build a library in memory. A loaded library does not hold these; it
/// holds the same fields as columns (see [`Library`]), and [`Library::cand`] reads one back
/// as a borrowed [`CandInfo`].
#[derive(Clone, Debug)]
pub struct Candidate {
    pub candidate_id: u32,
    pub base_peptide_id: u32,
    pub peptidoform: String,
    pub charge: i32,
    pub precursor_mz: f64,
    pub predicted_irt: f32,
    pub is_decoy: bool,
    pub protein: String,
    pub frag_start: usize,
    pub n_frag: usize,
}

/// The precursor fields a library holds whatever its size ([`Library::ion`]).
#[derive(Clone, Copy, Debug)]
pub struct IonInfo {
    pub charge: i32,
    pub precursor_mz: f64,
}

/// One candidate's precursor fields, borrowed from the library's columns.
#[derive(Clone, Copy, Debug)]
pub struct CandInfo<'a> {
    pub base_peptide_id: u32,
    pub peptidoform: &'a str,
    pub charge: i32,
    pub precursor_mz: f64,
    pub predicted_irt: f32,
    pub is_decoy: bool,
    pub protein: &'a str,
}

/// A spectral library in memory, structure-of-arrays, indexed by LOCAL candidate id
/// (`0..n_candidates()`, the row of the precursor table this library was loaded from).
///
/// Per candidate it is plain columns rather than one struct per candidate. The struct it
/// replaced carried two owned `String`s (a heap block each), a copy of `precursor_mz` next
/// to `prec_mz`, its own position as `candidate_id`, and two `usize` fragment bounds: about
/// 96 bytes of struct plus two allocations per precursor, ~180 bytes in all, against about
/// 60 here. `peptidoform` is one arena ([`Library::peptidoform`]), `protein` is interned
/// ([`Library::protein`]; a library has far fewer protein groups than precursors), the
/// fragment bounds are one CSR array (`u32` per entry whatever the row count;
/// [`Library::frag_offsets`]), and `prec_mz` is
/// shared with the fragment index instead of copied into it.
///
/// Extract's load of a very large library ([`Library::load_for_extract`]) leaves
/// `base_peptide_id`, `predicted_irt`, the peptidoforms and the proteins empty;
/// [`Library::cand`], [`Library::peptidoform`] and [`Library::protein`] then panic, and a
/// [`WriterCursor`] reads them from the file.
pub struct Library {
    pub base_peptide_id: Vec<u32>,
    pub charge: ChargeCol,
    pub predicted_irt: Vec<f32>,
    pub is_decoy: DecoyBits,
    /// Peptidoform text, concatenated: candidate `c` is
    /// `pform_data[pform_offsets[c]..pform_offsets[c + 1]]`.
    pform_offsets: crate::offsets::Offsets,
    pform_data: String,
    /// Protein (group) per candidate, as an id into `protein_dict`.
    protein_id: Vec<u32>,
    protein_dict: Vec<String>,
    /// CSR fragment offsets, `n_candidates() + 1` entries: candidate `c`'s fragments are
    /// `frag_offsets[c]..frag_offsets[c + 1]` of the fragment arrays below.
    pub frag_offsets: crate::offsets::Offsets,
    /// Per-candidate fragment arrays, contiguous, grouped by candidate.
    /// Fragment m/z, f32. Both matchers already quantise to f32 before use (the
    /// fragindex bins and stores `mz as f32`, the naive matcher compares
    /// `mz as f32 as f64`), so storing f32 is exact for matching and saves 4 B of the
    /// 26 B per fragment row. f32 resolves 0.06 ppm at m/z 1000, two orders below the
    /// 5-20 ppm matching tolerances.
    pub frag_mz: Vec<f32>,
    pub frag_int: Vec<f32>,
    /// Fragment names, INTERNED: one dictionary index per fragment rather than one
    /// `String` per fragment. Library fragment names are drawn from a tiny vocabulary
    /// (`b1`, `y7`, `y12^2`, ...) that repeats across every candidate, while a
    /// `Vec<String>` costs ~24 bytes of `String` struct per fragment before any text --
    /// about 16 GB per copy at 657M fragments. Resolve with [`Library::frag_name_str`].
    pub frag_name_id: NameIds,
    /// Distinct fragment names, indexed by [`Library::frag_name_id`].
    pub frag_name_dict: Vec<String>,
    /// Flat inverted index sorted by fragment m/z, bucketed.
    pub idx_mz: Vec<f32>,
    pub idx_cid: Vec<u32>,
    pub idx_int: Vec<f32>,
    pub bucket_min: Vec<f32>,
    pub bucket_size: usize,
    /// precursor m/z indexed by candidate_id (ascending). Shared, not copied, with every
    /// [`crate::matchers::fragindex::FragIndex`] built from this library.
    pub prec_mz: Arc<[f64]>,
    /// Row of the precursor table that local `candidate_id` 0 corresponds to: 0 for a full
    /// load, the first row of a band or row span ([`Library::load_for_stage`]). Every id the
    /// library hands out and every artifact a stage writes from it is local; a pooling step
    /// that combines groups adds this back to obtain the library-wide id.
    pub global_offset: u32,
    /// The precursor rows this library was loaded from, when the columns a [`WriterCursor`]
    /// reads are not resident.
    writer_rows: Option<TableFile>,
}

/// Reads the columns a library loaded with [`Library::load_for_extract`] did not keep, one
/// ascending pass over the precursor table with one decoded batch resident.
pub struct WriterCursor {
    batches: BatchReader,
    batch: Option<WriterBatch>,
    /// Local candidate id of the batch's first row.
    first: usize,
    path: String,
}

struct WriterBatch {
    base_peptide_id: UInt32Array,
    peptidoform: StringArray,
    protein: ArrayRef,
    predicted_irt: Float32Array,
}

impl WriterCursor {
    fn open(rows: &TableFile) -> Result<WriterCursor> {
        let cols = ["base_peptide_id", "peptidoform", "protein", "predicted_irt"];
        Ok(WriterCursor {
            batches: rows.batches_dict(Some(&cols), PREC_BATCH_ROWS, &["protein"])?,
            batch: None,
            first: 0,
            path: rows.path().to_string(),
        })
    }

    /// Candidate `cid`'s fields. `cid` may repeat the last one asked for, not precede it.
    pub fn cand(&mut self, lib: &Library, cid: u32) -> Result<CandInfo<'_>> {
        let row = cid as usize;
        if row < self.first {
            anyhow::bail!(
                "candidate {cid} was asked of {} after a batch starting at candidate {}; \
                 extract writes its rows in ascending candidate order",
                self.path,
                self.first
            );
        }
        loop {
            let held = self.batch.as_ref().map_or(0, |b| b.base_peptide_id.len());
            if row < self.first + held {
                break;
            }
            self.first += held;
            self.batch = Some(self.next_batch()?);
        }
        let b = self.batch.as_ref().expect("the loop stops on a batch");
        let k = row - self.first;
        let protein = match StrBatch::of(&b.protein) {
            Some(StrBatch::Plain(a)) => a.value(k),
            Some(StrBatch::Dict { keys, values, .. }) => values.value(keys[k] as usize),
            None => return Err(self.changed()),
        };
        let ion = lib.ion(cid);
        Ok(CandInfo {
            base_peptide_id: b.base_peptide_id.value(k),
            peptidoform: b.peptidoform.value(k),
            charge: ion.charge,
            precursor_mz: ion.precursor_mz,
            predicted_irt: b.predicted_irt.value(k),
            is_decoy: lib.is_decoy(cid),
            protein: if protein.trim().is_empty() {
                UNASSIGNED
            } else {
                protein
            },
        })
    }

    fn next_batch(&mut self) -> Result<WriterBatch> {
        fn typed<T: Array + Clone + 'static>(
            b: &arrow::record_batch::RecordBatch,
            name: &str,
        ) -> Option<T> {
            b.column_by_name(name)?
                .as_any()
                .downcast_ref::<T>()
                .cloned()
        }
        let b = self
            .batches
            .next()
            .ok_or_else(|| self.changed())?
            .with_context(|| self.changed())?;
        (|| {
            Some(WriterBatch {
                base_peptide_id: typed(&b, "base_peptide_id")?,
                peptidoform: typed(&b, "peptidoform")?,
                protein: b.column_by_name("protein")?.clone(),
                predicted_irt: typed(&b, "predicted_irt")?,
            })
        })()
        .ok_or_else(|| self.changed())
    }

    fn changed(&self) -> anyhow::Error {
        anyhow::anyhow!(
            "precursor table {} could not be read a second time, or changed after it was loaded",
            self.path
        )
    }
}

/// What [`Library::load_impl`] keeps resident of the columns it validates.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Keep {
    All,
    /// No fragment intensities or names ([`Library::load_mz_only_for_stage`]).
    NoPayload,
    /// Not the columns a [`WriterCursor`] reads, past this many precursors.
    WriterColsUpTo(usize),
}

/// An interned fragment-name id as the `u16` the library stores. The first name past
/// `u16::MAX` distinct ones is refused, as the per-row map refused it.
fn frag_name_id_u16(id: u32) -> Result<u16> {
    u16::try_from(id).map_err(|_| {
        anyhow::anyhow!(
            "library has more than {} distinct fragment names; the interned name id is a u16",
            u16::MAX
        )
    })
}

/// Read the `label` column as a packed [`DecoyBits`] bitset, streaming through its
/// dictionary without materialising a `String` per row. Unused dictionary entries are
/// never validated.
fn read_is_decoy(pt: &TableFile, path: &str) -> Result<DecoyBits> {
    let mut out = DecoyBits::with_capacity(pt.nrows);
    let mut cur_word = 0u64;
    let mut cur_bits = 0usize;
    let mut row_base = 0usize;
    let mut dict_cls: Vec<Option<bool>> = Vec::new();
    for b in pt.batches_dict(Some(&["label"]), PREC_BATCH_ROWS, &["label"])? {
        let b = b?;
        let col = b.column(0);
        let view =
            StrBatch::of(col).ok_or_else(|| anyhow::anyhow!("column 'label' is not utf8"))?;
        // `value()` ignores the validity bitmap, so a NULL would read as "" and become a
        // target. Same contract as the fragment columns below.
        require_no_nulls(col.as_ref(), "label", path, row_base)?;
        if let Some(k) = first_null_dict_value(col.as_ref(), &view) {
            anyhow::bail!(
                "column 'label' has a NULL dictionary value at row {} in {path}",
                row_base + k
            );
        }
        match view {
            StrBatch::Dict { keys, values, .. } => {
                dict_cls.clear();
                dict_cls.reserve(values.len());
                for i in 0..values.len() {
                    let cls = if values.is_null(i) {
                        None
                    } else {
                        match values.value(i) {
                            "decoy" => Some(true),
                            "target" => Some(false),
                            _ => None,
                        }
                    };
                    dict_cls.push(cls);
                }
                for (k, &raw_key) in keys.iter().enumerate() {
                    if raw_key < 0 || (raw_key as usize) >= dict_cls.len() {
                        anyhow::bail!(
                            "column 'label' has an invalid dictionary key {raw_key} at row {} in {path}",
                            row_base + k
                        );
                    }
                    let key = raw_key as usize;
                    let d = match dict_cls[key] {
                        Some(d) => d,
                        None => {
                            let other = values.value(key);
                            crate::fdr::validate_labels(&[other.to_string()])?;
                            anyhow::bail!(
                                "library precursor row {} of {path} has label '{other}', which is \
                                 neither 'target' nor 'decoy'",
                                row_base + k
                            );
                        }
                    };
                    if d {
                        cur_word |= 1u64 << cur_bits;
                    }
                    cur_bits += 1;
                    if cur_bits == 64 {
                        out.push_word(cur_word, 64);
                        cur_word = 0;
                        cur_bits = 0;
                    }
                }
                row_base += keys.len();
            }
            StrBatch::Plain(a) => {
                for k in 0..a.len() {
                    let d = match a.value(k) {
                        "decoy" => true,
                        "target" => false,
                        other => {
                            crate::fdr::validate_labels(&[other.to_string()])?;
                            anyhow::bail!(
                                "library precursor row {} of {path} has label '{other}', which is \
                                 neither 'target' nor 'decoy'",
                                row_base + k
                            );
                        }
                    };
                    if d {
                        cur_word |= 1u64 << cur_bits;
                    }
                    cur_bits += 1;
                    if cur_bits == 64 {
                        out.push_word(cur_word, 64);
                        cur_word = 0;
                        cur_bits = 0;
                    }
                }
                row_base += a.len();
            }
        }
    }
    if cur_bits > 0 {
        out.push_word(cur_word, cur_bits);
    }
    Ok(out)
}

/// Stream `peptidoform` directly into CSR offsets with a footer-informed initial capacity
/// and inline empty-string detection.
fn read_peptidoforms(
    pt: &TableFile,
    path: &str,
) -> Result<(crate::offsets::Offsets, String, Option<usize>)> {
    let hint = pt.utf8_uncompressed_bytes_hint("peptidoform").unwrap_or(0);
    let mut data = String::with_capacity(hint);
    let mut offsets = crate::offsets::Builder::with_capacity(pt.nrows + 1);
    offsets.push(0);
    let mut row_base = 0usize;
    let mut first_empty: Option<usize> = None;
    for b in pt.batches(Some(&["peptidoform"]), PREC_BATCH_ROWS)? {
        let b = b?;
        let a = b
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| anyhow::anyhow!("column 'peptidoform' is not utf8"))?;
        require_no_nulls(a, "peptidoform", path, row_base)?;
        for k in 0..a.len() {
            let s = a.value(k);
            if first_empty.is_none() && s.trim().is_empty() {
                first_empty = Some(row_base + k);
            }
            data.push_str(s);
            offsets.push(data.len() as u64);
        }
        row_base += a.len();
    }
    Ok((offsets.finish(), data, first_empty))
}

/// Stream `charge` into compact [`ChargeCol`] (`U8` while values lie in `0..=255`,
/// promoting to `I32` otherwise), recording the first non-positive value inline.
fn read_charge(pt: &TableFile, path: &str) -> Result<(ChargeCol, Option<(usize, i32)>)> {
    let mut u8_buf: Vec<u8> = Vec::with_capacity(pt.nrows);
    let mut i32_buf: Vec<i32> = Vec::new();
    let mut wide = false;
    let mut row_base = 0usize;
    let mut first_nonpos: Option<(usize, i32)> = None;
    for b in pt.batches(Some(&["charge"]), PREC_BATCH_ROWS)? {
        let b = b?;
        let a = b
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'charge' is not i32"))?;
        require_no_nulls(a, "charge", path, row_base)?;
        for (k, &z) in a.values().iter().enumerate() {
            if first_nonpos.is_none() && z <= 0 {
                first_nonpos = Some((row_base + k, z));
            }
            if !wide {
                if (0..=255).contains(&z) {
                    u8_buf.push(z as u8);
                } else {
                    i32_buf = Vec::with_capacity(pt.nrows);
                    i32_buf.extend(u8_buf.iter().map(|&v| v as i32));
                    u8_buf = Vec::new();
                    i32_buf.push(z);
                    wide = true;
                }
            } else {
                i32_buf.push(z);
            }
        }
        row_base += a.len();
    }
    let col = if wide {
        ChargeCol::I32(i32_buf)
    } else {
        ChargeCol::U8(u8_buf)
    };
    Ok((col, first_nonpos))
}

/// Stream `precursor_mz` (treating NULL as `NaN`, matching `TableFile::f64`), recording
/// the first non-finite row and first unsorted row inline.
fn read_precursor_mz(pt: &TableFile) -> Result<(Vec<f64>, Option<usize>, Option<usize>)> {
    let mut out = Vec::with_capacity(pt.nrows);
    let mut first_nonfinite: Option<usize> = None;
    let mut first_unsorted: Option<usize> = None;
    let mut prev: Option<f64> = None;
    for b in pt.batches(Some(&["precursor_mz"]), PREC_BATCH_ROWS)? {
        let b = b?;
        let a = b
            .column(0)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'precursor_mz' is not f64"))?;
        if a.null_count() == 0 {
            for &x in a.values() {
                let r = out.len();
                if first_nonfinite.is_none() && !x.is_finite() {
                    first_nonfinite = Some(r);
                }
                if first_unsorted.is_none() && prev.is_some_and(|p| x < p || x.is_nan()) {
                    first_unsorted = Some(r);
                }
                prev = Some(x);
                out.push(x);
            }
        } else {
            for k in 0..a.len() {
                let x = if a.is_null(k) { f64::NAN } else { a.value(k) };
                let r = out.len();
                if first_nonfinite.is_none() && !x.is_finite() {
                    first_nonfinite = Some(r);
                }
                if first_unsorted.is_none() && prev.is_some_and(|p| x < p || x.is_nan()) {
                    first_unsorted = Some(r);
                }
                prev = Some(x);
                out.push(x);
            }
        }
    }
    Ok((out, first_nonfinite, first_unsorted))
}

/// Stream `predicted_irt` (treating NULL as `NaN`, matching `TableFile::f32`), recording
/// the first non-finite row inline.
fn read_predicted_irt(pt: &TableFile) -> Result<(Vec<f32>, Option<usize>)> {
    let mut out = Vec::with_capacity(pt.nrows);
    let mut first_nonfinite: Option<usize> = None;
    for b in pt.batches(Some(&["predicted_irt"]), PREC_BATCH_ROWS)? {
        let b = b?;
        let a = b
            .column(0)
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'predicted_irt' is not f32"))?;
        if a.null_count() == 0 {
            for &x in a.values() {
                if first_nonfinite.is_none() && !x.is_finite() {
                    first_nonfinite = Some(out.len());
                }
                out.push(x);
            }
        } else {
            for k in 0..a.len() {
                let x = if a.is_null(k) { f32::NAN } else { a.value(k) };
                if first_nonfinite.is_none() && !x.is_finite() {
                    first_nonfinite = Some(out.len());
                }
                out.push(x);
            }
        }
    }
    Ok((out, first_nonfinite))
}

/// Check, streaming, that `candidate_id` is the contiguous row-aligned range
/// `offset..offset + ncand`.
///
/// The ids are a precondition, never data: `index.rs` uses the row position everywhere and
/// the column exists only to be verified. Holding it cost 4 bytes per precursor (812 MB on
/// the full library) for the whole of the fragment load and index build.
fn check_candidate_ids(pt: &TableFile, path: &str, offset: usize, ncand: usize) -> Result<()> {
    let mut row = 0usize;
    for b in pt.batches(Some(&["candidate_id"]), PREC_BATCH_ROWS)? {
        let b = b?;
        let a = b
            .column(0)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'candidate_id' is not u32"))?;
        require_no_nulls(a, "candidate_id", path, row)?;
        for &candidate_id in a.values().iter().take(ncand.saturating_sub(row)) {
            if candidate_id as usize != row + offset {
                anyhow::bail!(
                    "library precursor row {} has candidate_id {} but candidate_id must \
                     be the contiguous range 0..n in row order; reindex the library \
                     (e.g. via the decoy-builder scripts)",
                    row + offset,
                    candidate_id
                );
            }
            row += 1;
        }
    }
    Ok(())
}

/// Check that `name` is a u32 column without a NULL. Skips decoding when the schema type
/// is `UInt32` and the file proves the column non-null (`all_leaves_required` or
/// `column_proven_non_null`).
fn check_u32_column(pt: &TableFile, name: &str, path: &str) -> Result<()> {
    if let Ok(i) = pt.schema.index_of(name) {
        if pt.schema.field(i).data_type() == &arrow::datatypes::DataType::UInt32
            && (pt.all_leaves_required() || pt.column_proven_non_null(name)?)
        {
            return Ok(());
        }
    }
    let mut row = 0usize;
    for b in pt.batches(Some(&[name]), PREC_BATCH_ROWS)? {
        let b = b?;
        let a = b
            .column(0)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("column '{name}' is not u32"))?;
        require_no_nulls(a, name, path, row)?;
        row += a.len();
    }
    Ok(())
}

/// The per-candidate columns of a precursor table, validated, and its handle.
struct PrecursorColumns {
    rows: TableFile,
    base_peptide_id: Vec<u32>,
    charge: ChargeCol,
    precursor_mz: Vec<f64>,
    predicted_irt: Vec<f32>,
    is_decoy: DecoyBits,
    pform_offsets: crate::offsets::Offsets,
    pform_data: String,
    protein_id: Vec<u32>,
    protein_dict: Vec<String>,
    pmz_first_unsorted: Option<usize>,
}

/// Read and validate the precursor table's columns: the whole file, or the row span of a
/// range load, whose ids are checked against the FILE row (`offset`).
///
/// The eight column reads and the `candidate_id` check are independent, so they run
/// concurrently (`rayon::scope`, one task per column, each with its own reader); a
/// one-thread pool runs them in turn. Their results are then taken in the order the
/// serial load read them, and every check runs in its old order, so a table with more than
/// one problem is refused with the same message as before.
fn load_precursors(
    precursors: &str,
    span: Option<(usize, usize)>,
    offset: usize,
) -> Result<PrecursorColumns> {
    let pt = match span {
        None => TableFile::open(precursors)?,
        Some((first, n)) => TableFile::open_rows(precursors, first, n)?,
    };
    let ncand = pt.nrows;
    let (mut r_pfid, mut r_base, mut r_pform, mut r_charge) = (None, None, None, None);
    let (mut r_pmz, mut r_irt, mut r_prot, mut r_dec, mut r_ids) = (None, None, None, None, None);
    {
        let pt = &pt;
        rayon::scope(|s| {
            // Required and checked, but no stage reads it from the library (sub_library and
            // second_pass read the column from the file), so it is not kept.
            s.spawn(|_| r_pfid = Some(check_u32_column(pt, "peptidoform_id", precursors)));
            s.spawn(|_| r_base = Some(pt.u32("base_peptide_id")));
            // One arena for the peptidoform text instead of one `String` per precursor.
            s.spawn(|_| r_pform = Some(read_peptidoforms(pt, precursors)));
            s.spawn(|_| r_charge = Some(read_charge(pt, precursors)));
            s.spawn(|_| r_pmz = Some(read_precursor_mz(pt)));
            s.spawn(|_| r_irt = Some(read_predicted_irt(pt)));
            // Interned: a library has far fewer protein groups than precursors.
            s.spawn(|_| r_prot = Some(pt.str_interned("protein")));
            // `label` is validated and reduced to a packed bitset in one streaming pass.
            s.spawn(|_| r_dec = Some(read_is_decoy(pt, precursors)));
            // Precondition: candidate_id is the contiguous, row-aligned range 0..ncand
            // (the library + decoy builders guarantee this). An external library that
            // violates it would misgroup fragments or panic on the index below, so it is
            // checked explicitly -- its verdict is reported after the column checks, where
            // the serial load reported it. For a range load the same invariant holds
            // against the file row: local id c is file row c + offset.
            s.spawn(|_| r_ids = Some(check_candidate_ids(pt, precursors, offset, ncand)));
        });
    }
    let taken = "the scope ran every read";
    r_pfid.expect(taken)?;
    let base_peptide_id = r_base.expect(taken)?;
    let (pform_offsets, mut pform_data, pform_first_empty) = r_pform.expect(taken)?;
    let (charge, charge_first_nonpos) = r_charge.expect(taken)?;
    let (precursor_mz, pmz_first_nonfinite, pmz_first_unsorted) = r_pmz.expect(taken)?;
    let (predicted_irt, irt_first_nonfinite) = r_irt.expect(taken)?;
    let (protein_id, mut protein_dict) = r_prot.expect(taken)?;
    let is_decoy = r_dec.expect(taken)?;
    // Skip `shrink_to_fit()` when footer-hinted pre-allocation is already tight (avoids
    // a transient duplicate buffer of up to several GB).
    if pform_data.capacity() > pform_data.len() + (pform_data.len() / 16).max(4096) {
        pform_data.shrink_to_fit();
    }
    let pform = |i: usize| &pform_data[pform_offsets.range(i)];
    if let Some(row) = pmz_first_nonfinite {
        anyhow::bail!(
            "library column 'precursor_mz' has a non-finite value ({}) at row {row} in {precursors}; \
             a Parquet NULL decodes to NaN, and a NaN here silently means \"unbounded\" or \
             \"matches everything\" downstream rather than an error. Fix or drop the row",
            precursor_mz[row]
        );
    }
    if let Some(row) = irt_first_nonfinite {
        anyhow::bail!(
            "library column 'predicted_irt' has a non-finite value ({}) at row {row} in {precursors}; \
             a Parquet NULL decodes to NaN, and a NaN here silently means \"unbounded\" or \
             \"matches everything\" downstream rather than an error. Fix or drop the row",
            predicted_irt[row]
        );
    }
    if let Some((row, val)) = charge_first_nonpos {
        anyhow::bail!(
            "library column 'charge' is {val} at row {row} in {precursors}, but charge \
             must be >= 1: extract divides the isotope spacing by it, so a 0 collapses \
             every isotope channel onto one m/z and a negative value mirrors the \
             envelope"
        );
    }
    if let Some(row) = pform_first_empty {
        anyhow::bail!(
            "library column 'peptidoform' is empty at row {row} in {precursors}; it is \
             required, and an empty value cannot be parsed into residues"
        );
    }
    let blank: Vec<bool> = protein_dict.iter().map(|v| v.trim().is_empty()).collect();
    if blank.iter().any(|&b| b) {
        let mut unassigned_rows = 0usize;
        let mut example_rows = [0usize; 3];
        let mut n_examples = 0usize;
        for (i, &p) in protein_id.iter().enumerate() {
            if blank[p as usize] {
                if n_examples < 3 {
                    example_rows[n_examples] = i;
                    n_examples += 1;
                }
                unassigned_rows += 1;
            }
        }
        let mut examples = [""; 3];
        for (slot, &row_idx) in examples.iter_mut().zip(&example_rows[..n_examples]) {
            *slot = pform(row_idx);
        }
        let examples = &examples[..n_examples];
        tracing::warn!(
            rows = unassigned_rows,
            examples = ?examples,
            library = precursors,
            "library: rows with an empty protein are grouped as UNASSIGNED (typically \
             the iRT-kit standards); re-import with scripts/import_diann_lib.py to \
             make the group explicit in the file"
        );
        for (v, &b) in protein_dict.iter_mut().zip(&blank) {
            if b {
                *v = UNASSIGNED.to_string();
            }
        }
    }
    r_ids.expect(taken)?;
    Ok(PrecursorColumns {
        rows: pt,
        base_peptide_id,
        charge,
        precursor_mz,
        predicted_irt,
        is_decoy,
        pform_offsets,
        pform_data,
        protein_id,
        protein_dict,
        pmz_first_unsorted,
    })
}

/// The fragment columns of a library, grouped by candidate.
#[derive(Debug)]
struct FragmentColumns {
    frag_offsets: crate::offsets::Offsets,
    frag_mz: Vec<f32>,
    frag_int: Vec<f32>,
    frag_name_id: NameIds,
    frag_name_dict: Vec<String>,
}

/// Read the fragment rows of the candidates `[frag_offset, frag_offset + ncand)` and group
/// them by candidate.
///
/// Two streaming passes over the four columns the library needs (the artifact also carries
/// `ion_type`, `ordinal`, `frag_charge` and `cardinality`, which are never fetched). Pass 1
/// decodes only `candidate_id` and counts fragments per candidate; pass 2 decodes the four
/// columns batch by batch and places each row in its final grouped slot, interning the
/// fragment name on the way.
///
/// This is a counting sort -- rows placed in ascending file order keep each candidate's
/// fragments in stored order -- with the file as the source instead of owned copies: no
/// whole-table Arrow batches (23 GB at 657M rows), no owned copy of the four columns, no
/// permutation and no `Vec<String>` with one heap allocation per fragment. The resident
/// peak is the final arrays plus the batches in flight, which is what lets a
/// modification-expanded library load on a 32 GB machine. A partial load (a range of one
/// file, or a band file against the shared fragment table) sees fragments of other
/// candidates and skips them.
///
/// Parallel, in two ways, with the arrays bit-identical to the serial pass:
///
/// - The table is cut into row-contiguous parts ([`TableFile::row_parts`]: row groups,
///   and page-aligned ranges inside a group that has an offset index). Pass 1 counts the
///   parts concurrently into shared atomic counters (integer sums, so the order does not
///   matter) and records whether each part's in-range ids are ascending.
/// - When they are ascending across the whole table -- the layout every library writer
///   produces, and what `scripts/sort_fragments.py` restores -- the counting sort is the
///   identity: a kept row's slot is its rank among the kept rows. Each part then owns one
///   contiguous slice of the output (`split_at_mut`, no shared writes), fills it, and
///   interns names locally; the local dictionaries are merged in part order, which is
///   first appearance in file order, and the ids remapped. Otherwise (an unsorted table,
///   or one part) pass 2 is the serial scatter.
///
/// Within a part, and on the serial path, the columns are decoded with one reader each,
/// in parallel and one batch ahead of the placement ([`crate::colread::for_each_zipped`]).
/// That is the only parallelism a one-row-group table without an offset index has, which
/// is what pyarrow writes by default.
///
/// Errors do not depend on the part layout. Pass 1 refuses `candidate_id` defects (NULL,
/// out of range on a full load), pass 2 the others (NULLs, non-finite m/z or intensity).
/// Within a pass the table is refused on its FIRST defective row in file order, whatever
/// the kind of defect: every batch reports its first bad row across all its checks, and
/// the parts' results are taken in part order. The name limit (more distinct names than
/// the u16 id holds) is the one check that belongs to no row. The serial pass meets it at
/// the row that introduces the 65,536th name, the parted pass at the merge of the parts'
/// dictionaries, so in a table that also has a row defect, which of the two is reported
/// can depend on the layout. Both are refused either way.
fn load_fragments(
    fragments: &str,
    frag_offset: usize,
    ncand: usize,
    partial: bool,
    max_parts: usize,
    payload: bool,
) -> Result<FragmentColumns> {
    let ft = if partial {
        Library::open_fragments_for(fragments, frag_offset, ncand)?
    } else {
        TableFile::open(fragments)?
    };
    let range = FragRange {
        fragments,
        frag_offset,
        ncand,
        partial,
    };
    let parts = ft.row_parts(max_parts)?;
    let part_row0: Vec<usize> = parts
        .iter()
        .scan(0usize, |acc, p| {
            let r = *acc;
            *acc += p.nrows;
            Some(r)
        })
        .collect();
    let use_serial = parts.len() > 1;

    if !partial {
        return load_fragments_full(&ft, &parts, &part_row0, &range, use_serial, payload);
    }

    // Partial load: retain 2-pass flow (`count_part` -> `place_sorted_parts` / `scatter_serial`).
    let (counts, infos) = if parts.len() > 1 {
        let counts: Vec<AtomicU32> = (0..=ncand).map(|_| AtomicU32::new(0)).collect();
        let infos = crate::colread::first_err(
            parts
                .par_iter()
                .zip(part_row0.par_iter())
                .map(|(part, &row0)| {
                    count_part(part, row0, &range, use_serial, |c, n| {
                        counts[c + 1].fetch_add(n, Ordering::Relaxed);
                    })
                })
                .collect(),
        )?;
        let counts: Vec<u32> = counts.into_iter().map(AtomicU32::into_inner).collect();
        (counts, infos)
    } else {
        let mut counts: Vec<u32> = vec![0; ncand + 1];
        let info = count_part(&ft, 0, &range, false, |c, n| counts[c + 1] += n)?;
        (counts, vec![info])
    };
    let frag_offsets = crate::offsets::Offsets::from_counts(counts);
    let n_frag_rows = frag_offsets.get(ncand);

    let mut frag_mz: Vec<f32> = vec![0.0; n_frag_rows];
    let mut frag_int: Vec<f32> = if payload {
        vec![0.0; n_frag_rows]
    } else {
        Vec::new()
    };
    let mut frag_name_id = NameIds::zeroed(if payload { n_frag_rows } else { 0 });
    let out = FragOut {
        mz: &mut frag_mz,
        int: payload.then_some(&mut frag_int[..]),
        name_id: payload.then(|| frag_name_id.as_mut()),
    };
    let frag_name_dict = if parts.len() > 1 && ascending_across(&infos) {
        place_sorted_parts(&parts, &part_row0, &infos, &range, use_serial, out)?
    } else {
        scatter_serial(&ft, &range, &frag_offsets, out)?
    };
    Ok(FragmentColumns {
        frag_offsets,
        frag_mz,
        frag_int,
        frag_name_id: frag_name_id.trimmed(frag_name_dict.len()),
        frag_name_dict,
    })
}

/// Fused single-pass full (`!partial`) fragment load: every row is kept, so each part's
/// output slice is known from the Parquet footer before decoding begins.
fn load_fragments_full(
    ft: &TableFile,
    parts: &[TableFile],
    part_row0: &[usize],
    range: &FragRange,
    use_serial: bool,
    payload: bool,
) -> Result<FragmentColumns> {
    let ncand = range.ncand;
    let n_frag_rows = ft.nrows;
    let mut frag_mz: Vec<f32> = vec![0.0; n_frag_rows];
    let mut frag_int: Vec<f32> = if payload {
        vec![0.0; n_frag_rows]
    } else {
        Vec::new()
    };
    let mut frag_name_id = NameIds::zeroed(if payload { n_frag_rows } else { 0 });
    let seed_dict = if payload && parts.len() > 1 && ft.nrows >= FRAG_BATCH_ROWS {
        peek_seed_dict(&parts[0], DICT_SEED_ROWS)
    } else {
        Vec::new()
    };
    let lens: Vec<usize> = parts.iter().map(|p| p.nrows).collect();
    let ctx = FullPartCtx {
        fragments: range.fragments,
        ncand,
        use_serial,
        seed_dict: &seed_dict,
    };

    let (counts, infos, placed_opt) = if parts.len() > 1 {
        let counts: Vec<AtomicU32> = (0..=ncand).map(|_| AtomicU32::new(0)).collect();
        let mz_slices = split_lens(&mut frag_mz, &lens);
        let int_slices = split_opt(payload.then_some(&mut frag_int[..]), &lens);
        let id_slices = split_ids(payload.then(|| frag_name_id.as_mut()), &lens);
        let jobs: Vec<_> = parts
            .iter()
            .zip(part_row0)
            .zip(mz_slices)
            .zip(int_slices)
            .zip(id_slices)
            .map(|((((part, &row0), mz), int), name_id)| (part, row0, FragOut { mz, int, name_id }))
            .collect();
        let results = crate::colread::first_err(
            jobs.into_par_iter()
                .map(|(part, row0, out)| {
                    place_part_full(part, row0, &ctx, out, |c, n| {
                        counts[c + 1].fetch_add(n, Ordering::Relaxed);
                    })
                })
                .collect(),
        )?;
        let counts: Vec<u32> = counts.into_iter().map(AtomicU32::into_inner).collect();
        let mut infos = Vec::with_capacity(results.len());
        let mut placed = Vec::with_capacity(results.len());
        for (info, dict, ids) in results {
            infos.push(info);
            placed.push((dict, ids));
        }
        (counts, infos, Some(placed))
    } else if parts.is_empty() {
        (vec![0u32; ncand + 1], Vec::new(), Some(Vec::new()))
    } else {
        let mut counts: Vec<u32> = vec![0; ncand + 1];
        let out = FragOut {
            mz: &mut frag_mz,
            int: payload.then_some(&mut frag_int[..]),
            name_id: payload.then(|| frag_name_id.as_mut()),
        };
        let (info, dict, ids) = place_part_full(&parts[0], 0, &ctx, out, |c, n| {
            counts[c + 1] += n;
        })?;
        (counts, vec![info], Some(vec![(dict, ids)]))
    };

    let frag_offsets = crate::offsets::Offsets::from_counts(counts);
    let frag_name_dict = if ascending_across(&infos) {
        merge_local_dicts(placed_opt.unwrap_or_default(), payload)?
    } else {
        // The parts' local ids are overwritten row by row, but `put_name_id` leaves a high
        // byte alone when the new one is 0.
        let wide = placed_opt
            .iter()
            .flatten()
            .any(|(dict, _)| dict.len() > BYTE_NAMES);
        drop(placed_opt);
        if wide {
            frag_name_id.hi.fill(0);
        }
        let out = FragOut {
            mz: &mut frag_mz,
            int: payload.then_some(&mut frag_int[..]),
            name_id: payload.then(|| frag_name_id.as_mut()),
        };
        scatter_serial(ft, range, &frag_offsets, out)?
    };
    Ok(FragmentColumns {
        frag_offsets,
        frag_mz,
        frag_int,
        frag_name_id: frag_name_id.trimmed(frag_name_dict.len()),
        frag_name_dict,
    })
}

struct FullPartCtx<'a> {
    fragments: &'a str,
    ncand: usize,
    use_serial: bool,
    seed_dict: &'a [String],
}

fn for_each_part<F>(
    part: &TableFile,
    cols: &[&str],
    dict: &[&str],
    use_serial: bool,
    f: F,
) -> Result<()>
where
    F: FnMut(usize, &[ArrayRef]) -> Result<()> + Send,
{
    if use_serial {
        crate::colread::for_each_serial(part, cols, dict, FRAG_BATCH_ROWS, f)
    } else {
        crate::colread::for_each_zipped(part, cols, dict, FRAG_BATCH_ROWS, f)
    }
}

/// Peek up to `max_rows` of `name` from part 0 to seed per-part interners in exact
/// first-appearance order. Silently returns an empty seed on any error, null, or
/// dictionary overflow so the real pass reports the canonical error.
fn peek_seed_dict(part0: &TableFile, max_rows: usize) -> Vec<String> {
    let opts = ScanOptions::default().with_decode_threads(1);
    let mut reader = match part0.scan_dict(Some(&["name"]), max_rows, &["name"], &opts) {
        Ok(r) => r,
        Err(_) => return Vec::new(),
    };
    let batch = match reader.next() {
        Some(Ok(b)) => b,
        _ => return Vec::new(),
    };
    let col = batch.column(0);
    let view = match StrBatch::of(col) {
        Some(v) => v,
        None => return Vec::new(),
    };
    if first_null(col.as_ref()).is_some()
        || first_null_dict_value(col.as_ref(), &view).is_some()
        || first_invalid_dict_key(col.as_ref(), &view).is_some()
    {
        return Vec::new();
    }
    let mut names = StrInterner::new();
    let take = batch.num_rows().min(max_rows);
    match view {
        StrBatch::Dict { keys, values, .. } => {
            let mut memo = vec![u32::MAX; values.len()];
            for &raw_key in &keys[..take] {
                let key = raw_key as usize;
                if memo[key] == u32::MAX {
                    if intern_cold(&mut names, values.value(key)).is_err() {
                        return Vec::new();
                    }
                    memo[key] = 1;
                }
            }
        }
        StrBatch::Plain(a) => {
            for k in 0..take {
                if intern_cold(&mut names, a.value(k)).is_err() {
                    return Vec::new();
                }
            }
        }
    }
    names.into_values()
}

#[cold]
#[inline(never)]
fn intern_cold(names: &mut StrInterner, s: &str) -> Result<u32> {
    let id = names.intern(s);
    frag_name_id_u16(id)?;
    Ok(id)
}

/// Merge per-part local dictionaries in part order (first appearance in file order),
/// skipping the remap pass for parts whose local mapping is already the identity.
fn merge_local_dicts(
    placed: Vec<(Vec<String>, Option<NameIdsMut<'_>>)>,
    payload: bool,
) -> Result<Vec<String>> {
    let mut names = StrInterner::new();
    let mut remap: Vec<(Vec<u16>, NameIdsMut<'_>)> = Vec::with_capacity(placed.len());
    for (local, ids) in placed {
        let map = local
            .iter()
            .map(|v| frag_name_id_u16(names.intern(v)))
            .collect::<Result<Vec<u16>>>()?;
        if let Some(ids) = ids {
            let is_identity = map.iter().enumerate().all(|(i, &m)| m as usize == i);
            if !is_identity {
                remap.push((map, ids));
            }
        }
    }
    if !payload {
        return Ok(Vec::new());
    }
    // Every local dictionary is a subset of the merged one, so a merged one that fits a byte
    // means no part wrote a high byte either.
    let bytes = names.len() <= BYTE_NAMES;
    remap.into_par_iter().for_each(|(map, ids)| {
        if bytes {
            for l in ids.lo.iter_mut() {
                *l = map[*l as usize] as u8;
            }
        } else {
            for (l, h) in ids.lo.iter_mut().zip(ids.hi.iter_mut()) {
                [*l, *h] = map[u16::from_le_bytes([*l, *h]) as usize].to_le_bytes();
            }
        }
    });
    Ok(names.into_values())
}

type FullPartPlaced<'a> = (PartInfo, Vec<String>, Option<NameIdsMut<'a>>);

/// Single fused pass over one part of a full (`!partial`) fragment table.
fn place_part_full<'a>(
    part: &TableFile,
    row0: usize,
    ctx: &FullPartCtx<'_>,
    mut out: FragOut<'a>,
    mut bump: impl FnMut(usize, u32) + Send,
) -> Result<FullPartPlaced<'a>> {
    let mut names = StrInterner::new();
    for s in ctx.seed_dict {
        names.intern(s);
    }
    let mut memo: Vec<u32> = Vec::new();
    let mut info = PartInfo {
        kept: 0,
        first: None,
        last: None,
        ascending: true,
    };
    let mut j = 0usize;
    let changed = || anyhow::anyhow!("fragment table {} changed during load", ctx.fragments);
    for_each_part(
        part,
        PASS2_COLUMNS,
        &["name"],
        ctx.use_serial,
        |base, cols| {
            let batch = FragBatch::of_full(cols, ctx.ncand, ctx.fragments, row0 + base)?;
            let n = batch.len();
            if n == 0 {
                return Ok(());
            }
            if j + n > out.mz.len() {
                return Err(changed());
            }
            // (a) Run-length count candidates and record ordering.
            let cids = batch.cid.values();
            let mut run_c = cids[0] as usize;
            let mut run_n = 1u32;
            for &cid in &cids[1..] {
                let c = cid as usize;
                if c == run_c {
                    run_n += 1;
                } else {
                    bump(run_c, run_n);
                    let rc = run_c as u32;
                    if info.last.is_some_and(|l| rc < l) {
                        info.ascending = false;
                    }
                    info.first.get_or_insert(rc);
                    info.last = Some(rc);
                    run_c = c;
                    run_n = 1;
                }
            }
            bump(run_c, run_n);
            let rc = run_c as u32;
            if info.last.is_some_and(|l| rc < l) {
                info.ascending = false;
            }
            info.first.get_or_insert(rc);
            info.last = Some(rc);
            info.kept += n;

            // (b) Auto-vectorized f64 -> f32 m/z copy.
            for (dst, &src) in out.mz[j..j + n].iter_mut().zip(batch.mz.values()) {
                *dst = src as f32;
            }
            // (c) Direct intensity memcpy on payload loads.
            if let Some(int_out) = out.int.as_deref_mut() {
                int_out[j..j + n].copy_from_slice(batch.int.values());
            }
            // (d) Batch-hoisted dictionary interning (or key-only validation when `!payload`).
            match batch.name {
                StrBatch::Dict { keys, values, .. } => {
                    memo.clear();
                    memo.resize(values.len(), u32::MAX);
                    if let Some(ids) = out.name_id.as_mut() {
                        let (lo, hi) = (&mut ids.lo[j..j + n], &mut ids.hi[j..j + n]);
                        for ((l, h), &raw_key) in lo.iter_mut().zip(hi).zip(keys.iter()) {
                            let key = raw_key as usize;
                            let mut id = memo[key];
                            if id == u32::MAX {
                                id = intern_cold(&mut names, values.value(key))?;
                                memo[key] = id;
                            }
                            put_name_id(l, h, id as u16);
                        }
                    } else {
                        for &raw_key in keys {
                            let key = raw_key as usize;
                            if memo[key] == u32::MAX {
                                let id = intern_cold(&mut names, values.value(key))?;
                                memo[key] = id;
                            }
                        }
                    }
                }
                StrBatch::Plain(a) => {
                    if let Some(ids) = out.name_id.as_mut() {
                        for k in 0..n {
                            let id = names.intern(a.value(k));
                            ids.set(j + k, frag_name_id_u16(id)?);
                        }
                    } else {
                        for k in 0..n {
                            let id = names.intern(a.value(k));
                            frag_name_id_u16(id)?;
                        }
                    }
                }
            }
            j += n;
            Ok(())
        },
    )?;
    if j != out.mz.len() {
        return Err(changed());
    }
    Ok((info, names.into_values(), out.name_id))
}

/// The columns pass 2 reads, on every load: the m/z-only load reads the payload too, to
/// check it, and does not store it.
const PASS2_COLUMNS: &[&str] = &["candidate_id", "mz", "predicted_intensity", "name"];

/// Pass 2's output arrays; the payload ones are `None` on an m/z-only load.
struct FragOut<'a> {
    mz: &'a mut [f32],
    int: Option<&'a mut [f32]>,
    name_id: Option<NameIdsMut<'a>>,
}

/// Which candidates a fragment load keeps, and how it names its input.
struct FragRange<'a> {
    fragments: &'a str,
    frag_offset: usize,
    ncand: usize,
    partial: bool,
}

impl FragRange<'_> {
    /// Local candidate of a fragment row's id, `None` for a row a partial load skips, and
    /// the error a full load raises for an id past the end (`row` is the handle row).
    #[inline]
    fn local(&self, c: usize, row: usize) -> Result<Option<usize>> {
        if c < self.frag_offset || c >= self.frag_offset + self.ncand {
            if self.partial {
                return Ok(None);
            }
            anyhow::bail!(
                "fragment row {row} references candidate_id {c} >= precursor count {}",
                self.ncand
            );
        }
        Ok(Some(c - self.frag_offset))
    }
}

/// What pass 1 learned about one part of the fragment table.
#[derive(Clone, Copy, Debug)]
struct PartInfo {
    /// Rows of the part the load keeps.
    kept: usize,
    /// Local candidate of the first and last kept row.
    first: Option<u32>,
    last: Option<u32>,
    /// Whether the kept rows' candidates never decrease within the part.
    ascending: bool,
}

/// Pass 1 over one part: count each kept row's candidate through `bump`.
fn count_part(
    part: &TableFile,
    row0: usize,
    range: &FragRange,
    use_serial: bool,
    mut bump: impl FnMut(usize, u32) + Send,
) -> Result<PartInfo> {
    let mut info = PartInfo {
        kept: 0,
        first: None,
        last: None,
        ascending: true,
    };
    for_each_part(part, &["candidate_id"], &[], use_serial, |base, cols| {
        let a = cols[0]
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("fragment column 'candidate_id' is not u32"))?;
        let clean = first_null(a).unwrap_or(a.len());
        let mut run: Option<(usize, u32)> = None;
        for (k, &candidate_id) in a.values()[..clean].iter().enumerate() {
            let Some(c) = range.local(candidate_id as usize, row0 + base + k)? else {
                continue;
            };
            match &mut run {
                Some((rc, n)) if *rc == c => *n += 1,
                _ => {
                    if let Some((rc, n)) = run.replace((c, 1)) {
                        bump(rc, n);
                    }
                }
            }
            let c = c as u32;
            if info.last.is_some_and(|l| c < l) {
                info.ascending = false;
            }
            info.first.get_or_insert(c);
            info.last = Some(c);
            info.kept += 1;
        }
        if let Some((rc, n)) = run {
            bump(rc, n);
        }
        require_no_nulls(a, "candidate_id", range.fragments, row0 + base)
    })?;
    Ok(info)
}

/// First NULL row of an array (its validity bitmap), `None` when it has none.
fn first_null(a: &dyn Array) -> Option<usize> {
    if a.null_count() == 0 {
        return None;
    }
    (0..a.len()).find(|&i| a.is_null(i))
}

/// First row of a string batch whose dictionary VALUE is NULL behind a valid key.
fn first_null_dict_value(col: &dyn Array, name: &StrBatch) -> Option<usize> {
    match name {
        StrBatch::Plain(_) => None,
        StrBatch::Dict { keys, values, .. } => {
            if values.null_count() == 0 {
                return None;
            }
            let vlen = values.len().min(0x8000_0000usize) as u32;
            (0..keys.len()).find(|&k| {
                !col.is_null(k) && (keys[k] as u32) < vlen && values.is_null(keys[k] as usize)
            })
        }
    }
}

/// First row of a dictionary string batch whose non-null key is negative or out of bounds.
fn first_invalid_dict_key(col: &dyn Array, name: &StrBatch) -> Option<usize> {
    match name {
        StrBatch::Plain(_) => None,
        StrBatch::Dict {
            keys,
            key_nulls,
            values,
        } => {
            let vlen = values.len().min(0x8000_0000usize) as u32;
            if key_nulls.is_none() {
                keys.iter().position(|&k| (k as u32) >= vlen)
            } else {
                (0..keys.len()).find(|&k| !col.is_null(k) && (keys[k] as u32) >= vlen)
            }
        }
    }
}

/// Whether the kept rows' candidates never decrease over the whole table, parts in order.
fn ascending_across(infos: &[PartInfo]) -> bool {
    let mut prev: Option<u32> = None;
    for i in infos {
        if !i.ascending {
            return false;
        }
        if let (Some(p), Some(f)) = (prev, i.first) {
            if f < p {
                return false;
            }
        }
        if i.last.is_some() {
            prev = i.last;
        }
    }
    true
}

/// `v` cut into consecutive slices of the given lengths (which must sum to `v.len()`).
fn split_lens<'a, T>(mut v: &'a mut [T], lens: &[usize]) -> Vec<&'a mut [T]> {
    let mut out = Vec::with_capacity(lens.len());
    for &n in lens {
        let (head, tail) = std::mem::take(&mut v).split_at_mut(n);
        out.push(head);
        v = tail;
    }
    out
}

/// `split_lens` of an optional array: one `None` per part when it is absent.
fn split_opt<'a, T>(v: Option<&'a mut [T]>, lens: &[usize]) -> Vec<Option<&'a mut [T]>> {
    match v {
        Some(v) => split_lens(v, lens).into_iter().map(Some).collect(),
        None => lens.iter().map(|_| None).collect(),
    }
}

/// `split_opt` of the name ids: both planes cut at the same rows.
fn split_ids<'a>(v: Option<NameIdsMut<'a>>, lens: &[usize]) -> Vec<Option<NameIdsMut<'a>>> {
    let (lo, hi) = v.map(|v| (v.lo, v.hi)).unzip();
    split_opt(lo, lens)
        .into_iter()
        .zip(split_opt(hi, lens))
        .map(|(lo, hi)| Some(NameIdsMut { lo: lo?, hi: hi? }))
        .collect()
}

/// Pass 2 on an ascending table: every part fills its own slice, in parallel.
fn place_sorted_parts(
    parts: &[TableFile],
    part_row0: &[usize],
    infos: &[PartInfo],
    range: &FragRange,
    use_serial: bool,
    out: FragOut,
) -> Result<Vec<String>> {
    let lens: Vec<usize> = infos.iter().map(|i| i.kept).collect();
    let payload = out.int.is_some();
    let FragOut { mz, int, name_id } = out;
    let jobs: Vec<_> = parts
        .iter()
        .zip(part_row0)
        .zip(split_lens(mz, &lens))
        .zip(split_opt(int, &lens))
        .zip(split_ids(name_id, &lens))
        .map(|((((part, &row0), mz), int), name_id)| (part, row0, FragOut { mz, int, name_id }))
        .collect();
    let placed: Vec<(Vec<String>, Option<NameIdsMut<'_>>)> = crate::colread::first_err(
        jobs.into_par_iter()
            .map(|(part, row0, out)| place_part(part, row0, range, use_serial, out))
            .collect(),
    )?;
    merge_local_dicts(placed, payload)
}

/// One part of an ascending table, into its own output slices; returns its local name
/// dictionary (the slice holds local ids) and hands the id slice back for the remap.
fn place_part<'a>(
    part: &TableFile,
    row0: usize,
    range: &FragRange,
    use_serial: bool,
    mut out: FragOut<'a>,
) -> Result<(Vec<String>, Option<NameIdsMut<'a>>)> {
    let mut names = StrInterner::new();
    let mut memo: Vec<u32> = Vec::new();
    let mut j = 0usize;
    let changed = || anyhow::anyhow!("fragment table {} changed between passes", range.fragments);
    for_each_part(part, PASS2_COLUMNS, &["name"], use_serial, |base, cols| {
        let batch = FragBatch::of(cols, range.fragments, row0 + base)?;
        if let StrBatch::Dict { values, .. } = &batch.name {
            memo.clear();
            memo.resize(values.len(), u32::MAX);
        }
        for k in 0..batch.len() {
            if range
                .local(batch.cid.value(k) as usize, row0 + base + k)
                .map_err(|_| changed())?
                .is_none()
            {
                continue;
            }
            if j >= out.mz.len() {
                return Err(changed());
            }
            out.mz[j] = batch.mz.value(k) as f32;
            if let Some(int_out) = out.int.as_deref_mut() {
                int_out[j] = batch.int.value(k);
            }
            let id = intern_row_memo(&batch.name, k, &mut memo, &mut names)?;
            if let Some(ids) = out.name_id.as_mut() {
                ids.set(j, id);
            }
            j += 1;
        }
        Ok(())
    })?;
    if j != out.mz.len() {
        return Err(changed());
    }
    Ok((names.into_values(), out.name_id))
}

#[inline]
fn intern_row_memo(
    name: &StrBatch,
    k: usize,
    memo: &mut [u32],
    names: &mut StrInterner,
) -> Result<u16> {
    match name {
        StrBatch::Dict { keys, values, .. } => {
            let key = keys[k] as usize;
            let mut id = memo[key];
            if id == u32::MAX {
                id = intern_cold(names, values.value(key))?;
                memo[key] = id;
            }
            Ok(id as u16)
        }
        StrBatch::Plain(a) => {
            let id = names.intern(a.value(k));
            frag_name_id_u16(id)
        }
    }
}

/// Pass 2 by scatter: each kept row to the next free slot of its candidate.
fn scatter_serial(
    ft: &TableFile,
    range: &FragRange,
    frag_offsets: &crate::offsets::Offsets,
    out: FragOut,
) -> Result<Vec<String>> {
    let FragOut {
        mz: frag_mz,
        mut int,
        mut name_id,
    } = out;
    let payload = int.is_some();
    let mut names = StrInterner::new();
    let mut memo: Vec<u32> = Vec::new();
    let mut cursor = frag_offsets.cursors();
    crate::colread::for_each_zipped(
        ft,
        PASS2_COLUMNS,
        &["name"],
        FRAG_BATCH_ROWS,
        |base, cols| {
            let batch = FragBatch::of(cols, range.fragments, base)?;
            if let StrBatch::Dict { values, .. } = &batch.name {
                memo.clear();
                memo.resize(values.len(), u32::MAX);
            }
            for k in 0..batch.len() {
                let c = batch.cid.value(k) as usize;
                let Some(c) = range.local(c, base + k).map_err(|_| {
                    anyhow::anyhow!(
                        "fragment table changed between passes: candidate_id {c} >= {}",
                        range.ncand
                    )
                })?
                else {
                    continue;
                };
                let pos = cursor.next(c);
                frag_mz[pos] = batch.mz.value(k) as f32;
                if let Some(frag_int) = int.as_deref_mut() {
                    frag_int[pos] = batch.int.value(k);
                }
                let id = intern_row_memo(&batch.name, k, &mut memo, &mut names)?;
                if let Some(ids) = name_id.as_mut() {
                    ids.set(pos, id);
                }
            }
            Ok(())
        },
    )?;
    Ok(if payload {
        names.into_values()
    } else {
        Vec::new()
    })
}

/// One decoded batch of the four fragment columns, type-checked, NULL-checked and
/// finiteness-checked. Every load reads and checks all four; an m/z-only load then stores
/// only the m/z. Note: `predicted_intensity` finiteness is ALWAYS decoded and checked
/// because Parquet `Statistics::Float` min/max omit NaN values (PARQUET-1222).
struct FragBatch<'a> {
    cid: &'a UInt32Array,
    mz: &'a Float64Array,
    int: &'a Float32Array,
    name: StrBatch<'a>,
}

impl<'a> FragBatch<'a> {
    /// `cols` is `[candidate_id, mz, predicted_intensity, name]` ([`PASS2_COLUMNS`]);
    /// `row_base` is the handle row of the batch's first row, for the messages.
    fn of(cols: &'a [ArrayRef], fragments: &str, row_base: usize) -> Result<FragBatch<'a>> {
        let a_cid = cols[0]
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("fragment column 'candidate_id' is not u32"))?;
        let a_mz = cols[1]
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow::anyhow!("fragment column 'mz' is not f64"))?;
        let a_int = cols[2]
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| anyhow::anyhow!("fragment column 'predicted_intensity' is not f32"))?;
        let name = StrBatch::of(&cols[3])
            .ok_or_else(|| anyhow::anyhow!("fragment column 'name' is not utf8"))?;
        let first = [
            first_null(a_cid),
            first_null(a_mz),
            first_null(a_int),
            first_null(cols[3].as_ref()),
            first_null_dict_value(cols[3].as_ref(), &name),
            first_invalid_dict_key(cols[3].as_ref(), &name),
            a_mz.values().iter().position(|x| !x.is_finite()),
            a_int.values().iter().position(|x| !x.is_finite()),
        ]
        .into_iter()
        .enumerate()
        .filter_map(|(check, row)| row.map(|row| (row, check)))
        .min();
        if let Some((k, check)) = first {
            match check {
                0 => require_no_nulls(a_cid, "candidate_id", fragments, row_base)?,
                1 => require_no_nulls(a_mz, "mz", fragments, row_base)?,
                2 => require_no_nulls(a_int, "predicted_intensity", fragments, row_base)?,
                3 => require_no_nulls(cols[3].as_ref(), "name", fragments, row_base)?,
                4 | 5 => anyhow::bail!(
                    "fragment column 'name' has a NULL dictionary value at row {} in {fragments}",
                    row_base + k
                ),
                6 => anyhow::bail!(
                    "library column 'mz' has a non-finite value ({}) for candidate_id {} in \
                     {fragments}; a Parquet NULL decodes to NaN, and a NaN here silently \
                     means \"matches everything\" downstream rather than an error. Fix or \
                     drop the row",
                    a_mz.value(k),
                    a_cid.value(k)
                ),
                _ => anyhow::bail!(
                    "library column 'predicted_intensity' has a non-finite value ({}) for \
                     candidate_id {} in {fragments}; a Parquet NULL decodes to NaN, and a \
                     NaN here sorts ahead of every real intensity. Fix or drop the row",
                    a_int.value(k),
                    a_cid.value(k)
                ),
            }
        }
        Ok(FragBatch {
            cid: a_cid,
            mz: a_mz,
            int: a_int,
            name,
        })
    }

    /// Unified single-pass validator for full (`!partial`) loads: checks out-of-range
    /// `candidate_id` together with NULL/dict/finiteness defects, returning the earliest
    /// bad row in file order.
    fn of_full(
        cols: &'a [ArrayRef],
        ncand: usize,
        fragments: &str,
        row_base: usize,
    ) -> Result<FragBatch<'a>> {
        let a_cid = cols[0]
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("fragment column 'candidate_id' is not u32"))?;
        let a_mz = cols[1]
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow::anyhow!("fragment column 'mz' is not f64"))?;
        let a_int = cols[2]
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| anyhow::anyhow!("fragment column 'predicted_intensity' is not f32"))?;
        let name = StrBatch::of(&cols[3])
            .ok_or_else(|| anyhow::anyhow!("fragment column 'name' is not utf8"))?;
        let null_cid = first_null(a_cid);
        let clean_cid = null_cid.unwrap_or(a_cid.len());
        let oor_cid = a_cid.values()[..clean_cid]
            .iter()
            .position(|&c| (c as usize) >= ncand);
        let first = [
            null_cid,
            oor_cid,
            first_null(a_mz),
            first_null(a_int),
            first_null(cols[3].as_ref()),
            first_null_dict_value(cols[3].as_ref(), &name),
            first_invalid_dict_key(cols[3].as_ref(), &name),
            a_mz.values().iter().position(|x| !x.is_finite()),
            a_int.values().iter().position(|x| !x.is_finite()),
        ]
        .into_iter()
        .enumerate()
        .filter_map(|(check, row)| row.map(|row| (row, check)))
        .min();
        if let Some((k, check)) = first {
            match check {
                0 => require_no_nulls(a_cid, "candidate_id", fragments, row_base)?,
                1 => anyhow::bail!(
                    "fragment row {} references candidate_id {} >= precursor count {ncand}",
                    row_base + k,
                    a_cid.value(k)
                ),
                2 => require_no_nulls(a_mz, "mz", fragments, row_base)?,
                3 => require_no_nulls(a_int, "predicted_intensity", fragments, row_base)?,
                4 => require_no_nulls(cols[3].as_ref(), "name", fragments, row_base)?,
                5 | 6 => anyhow::bail!(
                    "fragment column 'name' has a NULL dictionary value at row {} in {fragments}",
                    row_base + k
                ),
                7 => anyhow::bail!(
                    "library column 'mz' has a non-finite value ({}) for candidate_id {} in \
                     {fragments}; a Parquet NULL decodes to NaN, and a NaN here silently \
                     means \"matches everything\" downstream rather than an error. Fix or \
                     drop the row",
                    a_mz.value(k),
                    a_cid.value(k)
                ),
                _ => anyhow::bail!(
                    "library column 'predicted_intensity' has a non-finite value ({}) for \
                     candidate_id {} in {fragments}; a Parquet NULL decodes to NaN, and a \
                     NaN here sorts ahead of every real intensity. Fix or drop the row",
                    a_int.value(k),
                    a_cid.value(k)
                ),
            }
        }
        Ok(FragBatch {
            cid: a_cid,
            mz: a_mz,
            int: a_int,
            name,
        })
    }

    fn len(&self) -> usize {
        self.cid.len()
    }
}

fn writer_cols_resident_max() -> usize {
    #[cfg(test)]
    if DROP_WRITER_COLS.with(|f| f.get()) {
        return 0;
    }
    WRITER_COLS_RESIDENT_MAX
}

#[cfg(test)]
thread_local! {
    static DROP_WRITER_COLS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with every [`Library::load_for_extract`] on this thread treated as past
/// [`WRITER_COLS_RESIDENT_MAX`].
#[cfg(test)]
pub fn drop_writer_cols<T>(f: impl FnOnce() -> T) -> T {
    DROP_WRITER_COLS.with(|w| w.set(true));
    let out = f();
    DROP_WRITER_COLS.with(|w| w.set(false));
    out
}

/// `(span, frag_offset)` as [`Library::load_impl`] takes them.
type StageRows = (Option<(usize, usize)>, Option<usize>);

impl Library {
    /// The load a stage asks for: the whole table, a band file (`fragment_offset`), or a
    /// row span of the whole table (`precursor_span`, with `fragment_offset` either absent
    /// or equal to the span's first row).
    ///
    /// A band file is a precursor table of its own (local ids `0..n`, see
    /// `groups::write_band_slice`), whose fragments are the rows of the library-wide
    /// fragment table with ids `fragment_offset..fragment_offset + n`. A row span
    /// `(first_row, n_rows)` is the same library, value for value, without the file: a
    /// grouped run loads a band this way wherever nothing rewrites the band's precursor
    /// table. Either way the library has local ids `0..n` and [`Library::global_offset`] at
    /// its first library row, and the fragment table is read by id range: selectively when
    /// it is sorted by `candidate_id` at row-group granularity (what the library writers
    /// produce), else through a filtered scan, with a warning naming the cost.
    pub fn load_for_stage(
        precursors: &str,
        fragments: &str,
        fragment_offset: Option<u32>,
        precursor_span: Option<(usize, usize)>,
        bucket_size: usize,
        build_bucketed: bool,
    ) -> Result<Library> {
        let (span, frag_offset) = Self::stage_rows(precursors, fragment_offset, precursor_span)?;
        Self::load_impl(
            precursors,
            fragments,
            bucket_size,
            build_bucketed,
            span,
            frag_offset,
            Keep::All,
        )
    }

    /// [`Library::load_for_stage`] for extract, which reads the peptidoform, protein,
    /// `base_peptide_id` and `predicted_irt` of its accepted rows only: past
    /// 50 million precursors they are validated as in every load, then
    /// dropped before the fragments are read. Read them through
    /// [`Library::writer_cursor`], or [`Library::cand`] when that is `None`.
    pub fn load_for_extract(
        precursors: &str,
        fragments: &str,
        fragment_offset: Option<u32>,
        precursor_span: Option<(usize, usize)>,
        bucket_size: usize,
        build_bucketed: bool,
    ) -> Result<Library> {
        let (span, frag_offset) = Self::stage_rows(precursors, fragment_offset, precursor_span)?;
        Self::load_impl(
            precursors,
            fragments,
            bucket_size,
            build_bucketed,
            span,
            frag_offset,
            Keep::WriterColsUpTo(writer_cols_resident_max()),
        )
    }

    /// A reader of the columns [`Library::load_for_extract`] dropped, `None` when they are
    /// resident.
    pub fn writer_cursor(&self) -> Result<Option<WriterCursor>> {
        self.writer_rows
            .as_ref()
            .map(WriterCursor::open)
            .transpose()
    }

    /// The seed's library, for any load [`Library::load_for_stage`] accepts: the precursor
    /// columns and the fragment m/z, with NO fragment payload (`frag_int`, `frag_name_id`,
    /// `frag_name_dict` stay empty, so [`Library::fragment_payload_released`] is true and
    /// [`Library::cand_frags`] refuses to hand out intensities).
    ///
    /// The seed never reads a predicted intensity or a fragment name: its hyperscore is a
    /// match count plus observed intensity, and its mass recalibration walks `frag_mz`. So
    /// holding the two columns until the index was built -- where the fragindex path then
    /// released them -- cost 6 bytes per fragment at the seed's build peak, plus 6 more in
    /// the index ([`FragIndex::build_mz_only`]).
    ///
    /// Validation is the full load's, by construction: the two payload columns are still
    /// decoded batch by batch through the same pass and checked with the same checks
    /// (presence and type, NULLs, non-finite intensities, the u16 name limit), and each
    /// batch is then discarded instead of stored. A library that extract's full load would
    /// refuse is refused here, with the same message, before any DeepLC step runs on the
    /// seed's output.
    ///
    /// [`FragIndex::build_mz_only`]: crate::matchers::fragindex::FragIndex::build_mz_only
    pub fn load_mz_only_for_stage(
        precursors: &str,
        fragments: &str,
        fragment_offset: Option<u32>,
        precursor_span: Option<(usize, usize)>,
    ) -> Result<Library> {
        let (span, frag_offset) = Self::stage_rows(precursors, fragment_offset, precursor_span)?;
        Self::load_impl(
            precursors,
            fragments,
            1,
            false,
            span,
            frag_offset,
            Keep::NoPayload,
        )
    }

    /// The `(span, frag_offset)` of [`Library::load_impl`] for a stage's load: the whole
    /// table, a band file, or a row span of the whole table, whose first row is also its
    /// fragment offset.
    fn stage_rows(
        precursors: &str,
        fragment_offset: Option<u32>,
        precursor_span: Option<(usize, usize)>,
    ) -> Result<StageRows> {
        match (precursor_span, fragment_offset) {
            (None, off) => Ok((None, off.map(|o| o as usize))),
            (Some((first, n)), off) => {
                if off.is_some_and(|o| o as usize != first) {
                    anyhow::bail!(
                        "a row span starting at {first} was asked for with fragment offset \
                         {off:?}; the span's first row is the offset"
                    );
                }
                if n == 0 {
                    anyhow::bail!("an empty row span of {precursors} is not a library");
                }
                Ok((Some((first, n)), Some(first)))
            }
        }
    }

    /// The row span `[first_row, first_row + n)` of the m/z-sorted precursor table whose
    /// `precursor_mz` lies in `[mz_lo, mz_hi]`. Row groups that cannot contain the range are
    /// skipped from their statistics; the ones that can are decoded (one column) and the
    /// exact bounds found by partition point. Without statistics the whole column is decoded,
    /// which is 8 bytes per precursor and still no library.
    pub fn precursor_row_span(precursors: &str, mz_lo: f64, mz_hi: f64) -> Result<(usize, usize)> {
        let pt = TableFile::open(precursors)?;
        let stats = pt.row_group_stats("precursor_mz")?;
        Self::precursor_row_span_fallback(&pt, &stats, mz_lo, mz_hi)
    }

    fn precursor_row_span_fallback(
        pt: &TableFile,
        stats: &[mumdia_io::table::RowGroupStats],
        mz_lo: f64,
        mz_hi: f64,
    ) -> Result<(usize, usize)> {
        // Candidate row groups: those whose [min, max] overlaps the range. With statistics
        // this is a contiguous run for a sorted table; without, every group.
        let mut start = 0usize;
        let mut span_start = None;
        let mut span_end = 0usize;
        for s in stats {
            let overlaps = match (s.min, s.max) {
                (Some(min), Some(max)) => max >= mz_lo && min <= mz_hi,
                _ => true,
            };
            if overlaps {
                if span_start.is_none() {
                    span_start = Some(start);
                }
                span_end = start + s.rows;
            }
            start += s.rows;
        }
        let Some(span_start) = span_start else {
            return Ok((0, 0));
        };
        let scan = pt.span(span_start, span_end - span_start)?;
        let mz = scan.f64("precursor_mz")?;
        if mz.windows(2).any(|w| w[1] < w[0]) {
            anyhow::bail!(
                "library precursors in {} are not ascending by precursor_mz; a \
                 range load needs the sorted order the decoy builders produce",
                pt.path()
            );
        }
        let lo = mz.partition_point(|&v| v < mz_lo);
        let hi = mz.partition_point(|&v| v <= mz_hi);
        let n = hi.saturating_sub(lo);
        Ok((if n == 0 { 0 } else { span_start + lo }, n))
    }

    /// Compute `(first_row, n)` for every `(mz_lo, mz_hi)` band in one pass over an
    /// already-open precursor handle and its cached `precursor_mz` row-group stats.
    /// When `stats` is row-group sorted with finite bounds, decodes `precursor_mz` ONLY
    /// on the distinct boundary row groups (`<= 2 * ranges.len()`) instead of all interior
    /// row groups. Falls back to whole-span scan when stats are missing, non-finite, or unsorted.
    pub fn precursor_row_spans_from(
        pt: &TableFile,
        stats: &[mumdia_io::table::RowGroupStats],
        ranges: &[(f64, f64)],
    ) -> Result<Vec<(usize, usize)>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let mut rg_starts = Vec::with_capacity(stats.len());
        let mut off = 0usize;
        for s in stats {
            rg_starts.push(off);
            off += s.rows;
        }
        let nonempty: Vec<usize> = stats
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (s.rows > 0).then_some(i))
            .collect();
        if nonempty.is_empty() {
            return Ok(vec![(0, 0); ranges.len()]);
        }
        let rg_sorted = mumdia_io::table::RowGroupStats::sorted_by_column(stats)
            && stats.iter().all(|s| {
                s.rows == 0
                    || (s.min.is_some_and(f64::is_finite) && s.max.is_some_and(f64::is_finite))
            });
        if !rg_sorted {
            return ranges
                .iter()
                .map(|&(mz_lo, mz_hi)| Self::precursor_row_span_fallback(pt, stats, mz_lo, mz_hi))
                .collect();
        }
        enum BandRgs {
            Boundary(usize, usize),
            Empty,
            Fallback(usize, usize),
        }
        let mut band_rgs = Vec::with_capacity(ranges.len());
        let mut needed: Vec<usize> = Vec::new();
        for &(mz_lo, mz_hi) in ranges {
            if !mz_lo.is_finite() || !mz_hi.is_finite() || mz_lo > mz_hi {
                let (lo, n) = Self::precursor_row_span_fallback(pt, stats, mz_lo, mz_hi)?;
                band_rgs.push(BandRgs::Fallback(lo, n));
                continue;
            }
            let p_lo = nonempty.partition_point(|&rg| stats[rg].max.unwrap() < mz_lo);
            let p_hi = nonempty
                .partition_point(|&rg| stats[rg].min.unwrap() <= mz_hi)
                .checked_sub(1);
            match p_hi {
                Some(hi_pos) if p_lo <= hi_pos => {
                    let g_lo = nonempty[p_lo];
                    let g_hi = nonempty[hi_pos];
                    needed.push(g_lo);
                    needed.push(g_hi);
                    band_rgs.push(BandRgs::Boundary(g_lo, g_hi));
                }
                _ => band_rgs.push(BandRgs::Empty),
            }
        }
        needed.sort_unstable();
        needed.dedup();
        let mut cache: std::collections::BTreeMap<usize, Vec<f64>> =
            std::collections::BTreeMap::new();
        for rg in needed {
            let mz = pt
                .span(rg_starts[rg], stats[rg].rows)?
                .f64("precursor_mz")?;
            if mz.windows(2).any(|w| w[1] < w[0]) {
                anyhow::bail!(
                    "library precursors in {} are not ascending by precursor_mz; a \
                     range load needs the sorted order the decoy builders produce",
                    pt.path()
                );
            }
            cache.insert(rg, mz);
        }
        let mut out = Vec::with_capacity(ranges.len());
        for (&(mz_lo, mz_hi), rgs) in ranges.iter().zip(band_rgs) {
            match rgs {
                BandRgs::Boundary(g_lo, g_hi) => {
                    let lo = rg_starts[g_lo] + cache[&g_lo].partition_point(|&v| v < mz_lo);
                    let hi = rg_starts[g_hi] + cache[&g_hi].partition_point(|&v| v <= mz_hi);
                    out.push((lo, hi.saturating_sub(lo)));
                }
                BandRgs::Empty => out.push((0, 0)),
                BandRgs::Fallback(lo, n) => out.push((lo, n)),
            }
        }
        Ok(out)
    }

    /// Open the fragment table for the local candidates `[offset, offset + ncand)` of the
    /// precursor table. Sorted by `candidate_id` at row-group granularity, only the groups
    /// that can hold those ids are decoded; otherwise the whole table is, filtered by id.
    fn open_fragments_for(fragments: &str, offset: usize, ncand: usize) -> Result<TableFile> {
        let ft = TableFile::open(fragments)?;
        let stats = ft.row_group_stats("candidate_id")?;
        if !mumdia_io::table::RowGroupStats::sorted_by_column(&stats) {
            tracing::warn!(
                fragments,
                "library: the fragment table is not sorted by candidate_id at row-group \
                 granularity, so a range load scans it whole and keeps the rows in range; \
                 rewrite it with scripts/sort_fragments.py to make group loads selective"
            );
            return Ok(ft);
        }
        let (lo, hi) = (offset as f64, (offset + ncand) as f64 - 1.0);
        let mut start = 0usize;
        let mut span_start = None;
        let mut span_end = 0usize;
        for s in &stats {
            let (Some(min), Some(max)) = (s.min, s.max) else {
                unreachable!("sorted_by_column requires statistics")
            };
            if max >= lo && min <= hi {
                if span_start.is_none() {
                    span_start = Some(start);
                }
                span_end = start + s.rows;
            }
            start += s.rows;
        }
        match span_start {
            Some(s) => TableFile::open_rows(fragments, s, span_end - s),
            None => TableFile::open_rows(fragments, 0, 0),
        }
    }

    /// `span`: the precursor rows to read (`None` = the whole file) and, with it, the file
    /// row of local id 0 that the ids in the file are checked against. `frag_offset`: the
    /// library-wide id of local candidate 0 in the fragment table, `None` when the precursor
    /// table is the whole library. They coincide for a range load of one library file; a band
    /// written to its own file has ids `0..n` (span `None`) while its fragments still carry
    /// library-wide ids. `Some(0)` is a band that happens to start at library row 0 and is
    /// still a band: the fragment table then holds other candidates' rows to skip, which is
    /// exactly what a plain `0` could not express.
    fn load_impl(
        precursors: &str,
        fragments: &str,
        bucket_size: usize,
        build_bucketed: bool,
        span: Option<(usize, usize)>,
        frag_offset: Option<usize>,
        keep: Keep,
    ) -> Result<Library> {
        let payload = keep != Keep::NoPayload;
        // The bucketed index is built from the predicted intensities.
        assert!(
            payload || !build_bucketed,
            "the bucketed page_search index needs the fragment payload"
        );
        // Phase timers for the load-path work (`library: loaded` below). The stage logs
        // bracket the library load together with the spectra decode and the index build, so
        // before these lines no log could say which of the three a seed or extract spent its
        // load phase on.
        let t_load = std::time::Instant::now();
        let partial = span.is_some() || frag_offset.is_some();
        let frag_offset = frag_offset.unwrap_or(0);
        let offset = span.map(|(first, _)| first).unwrap_or(0);
        let mut pc = load_precursors(precursors, span, offset)?;
        let ncand = pc.charge.len();
        let drop_writer_cols = matches!(keep, Keep::WriterColsUpTo(max) if ncand > max);
        if drop_writer_cols {
            pc.base_peptide_id = Vec::new();
            pc.predicted_irt = Vec::new();
            pc.pform_offsets = Default::default();
            pc.pform_data = String::new();
            pc.protein_id = Vec::new();
            pc.protein_dict = Vec::new();
        }
        let precursor_ms = t_load.elapsed().as_millis() as u64;

        let fc = load_fragments(
            fragments,
            frag_offset,
            ncand,
            partial,
            rayon::current_num_threads().min(LOAD_PARTS_MAX),
            payload,
        )?;
        let fragment_ms = t_load.elapsed().as_millis() as u64 - precursor_ms;
        let n_frag_rows = fc.frag_mz.len();

        // `prec_mz` IS the decoded `precursor_mz` column: row c is candidate c, in the same
        // order. It is shared with the fragment index through the `Arc` rather than copied
        // into it.
        let prec_mz: Arc<[f64]> = Arc::from(pc.precursor_mz);

        // Precondition for `candidate_range`: precursors ascending by m/z. The
        // fragment-index `partition_point` search over `prec_mz` assumes this;
        // an unsorted import (e.g. `import_diann_lib.py` output fed directly,
        // skipping the sorting decoy builder) would silently return wrong
        // candidate windows. Check explicitly and fail loudly.
        // The `is_nan()` arm is not redundant with the finiteness pass at the top of this
        // function: a bare `<` is false for NaN, so without it a NaN would pass the very
        // check whose purpose is to stop `partition_point` running on a slice that is not
        // partitioned by its predicate. Keeping both means neither guard is load-bearing
        // alone.
        if let Some(c) = pc.pmz_first_unsorted {
            anyhow::bail!(
                "library precursors must be ascending by precursor_mz (row {c} m/z \
                 {} < row {} m/z {}); sort/reindex the library (the decoy-builder \
                 scripts do this)",
                prec_mz[c],
                c - 1,
                prec_mz[c - 1]
            );
        }
        // A missing class makes downstream target-decoy q-values meaningless.
        // Fail at library load rather than completing a long search with a
        // plausible-looking but invalid FDR estimate.
        let n_decoy = pc.is_decoy.count_ones();
        let n_target = ncand - n_decoy;
        if n_target == 0 || n_decoy == 0 {
            anyhow::bail!(
                "library must contain both target and decoy candidates for valid FDR \
                 (targets={n_target}, decoys={n_decoy}); add paired decoys before search \
                 (e.g. via make_reverse_decoys.py)"
            );
        }

        // Build the bucketed inverted index, unless the caller only uses the fragindex
        // backend. This is a full copy of every library fragment as a (f32, u32, f32)
        // triple plus a global sort plus three more full arrays -- at 657M fragments that
        // is tens of GB and a large fraction of library-load time, all of it dead when
        // `page_search` is never called. `page_search` early-returns on an empty index.
        let bs = bucket_size.max(1);
        let (mut idx_mz, mut idx_cid, mut idx_int, mut bucket_min) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        if build_bucketed {
            let mut entries: Vec<(f32, u32, f32)> = Vec::with_capacity(n_frag_rows);
            for c in 0..ncand {
                for gi in fc.frag_offsets.range(c) {
                    entries.push((fc.frag_mz[gi], c as u32, fc.frag_int[gi]));
                }
            }
            // Global sort by fragment m/z. Parallel stable sort: identical result to
            // the serial stable `sort_by` (same comparator, ties keep input order).
            entries.par_sort_by(|a, b| a.0.total_cmp(&b.0));

            // Chunk into buckets; within a bucket sort by candidate_id.
            for chunk_start in (0..entries.len()).step_by(bs) {
                let end = (chunk_start + bs).min(entries.len());
                bucket_min.push(entries[chunk_start].0);
                entries[chunk_start..end].sort_by_key(|e| e.1);
            }

            idx_mz.reserve(entries.len());
            idx_cid.reserve(entries.len());
            idx_int.reserve(entries.len());
            for (m, c, i) in entries {
                idx_mz.push(m);
                idx_cid.push(c);
                idx_int.push(i);
            }
        }

        let lib = Library {
            base_peptide_id: pc.base_peptide_id,
            charge: pc.charge,
            predicted_irt: pc.predicted_irt,
            is_decoy: pc.is_decoy,
            pform_offsets: pc.pform_offsets,
            pform_data: pc.pform_data,
            protein_id: pc.protein_id,
            protein_dict: pc.protein_dict,
            frag_offsets: fc.frag_offsets,
            frag_mz: fc.frag_mz,
            frag_int: fc.frag_int,
            frag_name_id: fc.frag_name_id,
            frag_name_dict: fc.frag_name_dict,
            idx_mz,
            idx_cid,
            idx_int,
            bucket_min,
            bucket_size: bs,
            prec_mz,
            // Where local id 0 sits in the library: the precursor span's first row, or the
            // fragment offset of a band file (its precursor rows are already local).
            global_offset: u32::try_from(if span.is_some() { offset } else { frag_offset })
                .map_err(|_| anyhow::anyhow!("candidate offset does not fit u32"))?,
            writer_rows: drop_writer_cols.then_some(pc.rows),
        };
        crate::memlog::report("library steady state", &lib.resident_parts());
        tracing::info!(
            library = precursors,
            candidates = ncand,
            fragments = n_frag_rows,
            writer_columns_resident = lib.writer_rows.is_none(),
            precursor_ms,
            fragment_ms,
            elapsed_ms = t_load.elapsed().as_millis() as u64,
            "library: loaded"
        );
        Ok(lib)
    }

    /// Build a library in memory from owned candidate records and their fragment arrays,
    /// which is how tests and benchmarks make one. `cands[c].candidate_id` must be `c` and
    /// the fragment ranges must tile `frag_mz` in candidate order; both are asserted, since
    /// a loaded library has them by construction and the matchers rely on it.
    pub fn from_candidates(
        cands: Vec<Candidate>,
        frag_mz: Vec<f32>,
        frag_int: Vec<f32>,
        frag_name_id: Vec<u16>,
        frag_name_dict: Vec<String>,
    ) -> Library {
        let n = cands.len();
        let mut pform_offsets: Vec<u64> = Vec::with_capacity(n + 1);
        pform_offsets.push(0);
        let mut pform_data = String::new();
        let mut proteins = StrInterner::new();
        let mut protein_id = Vec::with_capacity(n);
        let mut frag_offsets: Vec<u64> = Vec::with_capacity(n + 1);
        frag_offsets.push(0);
        let mut prec_mz = Vec::with_capacity(n);
        let mut base = Vec::with_capacity(n);
        let mut charge_u8: Vec<u8> = Vec::with_capacity(n);
        let mut charge_i32: Vec<i32> = Vec::new();
        let mut charge_wide = false;
        let mut irt = Vec::with_capacity(n);
        let mut dec = DecoyBits::with_capacity(n);
        for (c, cd) in cands.into_iter().enumerate() {
            assert_eq!(
                cd.candidate_id as usize, c,
                "from_candidates: candidate_id must be the position (id {} at {c})",
                cd.candidate_id
            );
            assert_eq!(
                cd.frag_start,
                *frag_offsets.last().unwrap() as usize,
                "from_candidates: fragments must tile the arrays in candidate order"
            );
            base.push(cd.base_peptide_id);
            if !charge_wide {
                if (0..=255).contains(&cd.charge) {
                    charge_u8.push(cd.charge as u8);
                } else {
                    charge_i32 = Vec::with_capacity(n);
                    charge_i32.extend(charge_u8.iter().map(|&v| v as i32));
                    charge_u8 = Vec::new();
                    charge_i32.push(cd.charge);
                    charge_wide = true;
                }
            } else {
                charge_i32.push(cd.charge);
            }
            irt.push(cd.predicted_irt);
            dec.push(cd.is_decoy);
            prec_mz.push(cd.precursor_mz);
            pform_data.push_str(&cd.peptidoform);
            pform_offsets.push(pform_data.len() as u64);
            protein_id.push(proteins.intern(&cd.protein));
            frag_offsets.push((cd.frag_start + cd.n_frag) as u64);
        }
        assert_eq!(
            *frag_offsets.last().unwrap() as usize,
            frag_mz.len(),
            "from_candidates: fragments must tile the arrays in candidate order"
        );
        let charge = if charge_wide {
            ChargeCol::I32(charge_i32)
        } else {
            ChargeCol::U8(charge_u8)
        };
        Library {
            base_peptide_id: base,
            charge,
            predicted_irt: irt,
            is_decoy: dec,
            pform_offsets: crate::offsets::Offsets::from_values(pform_offsets),
            pform_data,
            protein_id,
            protein_dict: proteins.into_values(),
            frag_offsets: crate::offsets::Offsets::from_values(frag_offsets),
            frag_mz,
            frag_int,
            frag_name_id: frag_name_id.into(),
            frag_name_dict,
            idx_mz: Vec::new(),
            idx_cid: Vec::new(),
            idx_int: Vec::new(),
            bucket_min: Vec::new(),
            bucket_size: 1,
            prec_mz: Arc::from(prec_mz),
            global_offset: 0,
            writer_rows: None,
        }
    }

    pub fn n_candidates(&self) -> usize {
        self.prec_mz.len()
    }

    #[inline]
    pub fn charge(&self, cid: u32) -> i32 {
        self.charge.get(cid as usize)
    }

    #[inline]
    pub fn is_decoy(&self, cid: u32) -> bool {
        self.is_decoy.get(cid as usize)
    }

    /// Candidate `cid`'s peptidoform, as the precursor table spells it.
    #[inline]
    pub fn peptidoform(&self, cid: u32) -> &str {
        &self.pform_data[self.pform_offsets.range(cid as usize)]
    }

    /// Candidate `cid`'s protein (group); an empty value in the file reads as `UNASSIGNED`.
    #[inline]
    pub fn protein(&self, cid: u32) -> &str {
        &self.protein_dict[self.protein_id[cid as usize] as usize]
    }

    /// Candidate `cid`'s fragment rows, as a range of the fragment arrays.
    #[inline]
    pub fn frag_range(&self, cid: u32) -> std::ops::Range<usize> {
        let c = cid as usize;
        self.frag_offsets.range(c)
    }

    /// Candidate `cid`'s charge and m/z.
    #[inline]
    pub fn ion(&self, cid: u32) -> IonInfo {
        IonInfo {
            charge: self.charge(cid),
            precursor_mz: self.prec_mz[cid as usize],
        }
    }

    /// Candidate `cid`'s precursor fields, borrowed.
    #[inline]
    pub fn cand(&self, cid: u32) -> CandInfo<'_> {
        let c = cid as usize;
        CandInfo {
            base_peptide_id: self.base_peptide_id[c],
            peptidoform: self.peptidoform(cid),
            charge: self.charge.get(c),
            precursor_mz: self.prec_mz[c],
            predicted_irt: self.predicted_irt[c],
            is_decoy: self.is_decoy.get(c),
            protein: self.protein(cid),
        }
    }

    /// The library's buffers and their payload bytes (the `library steady state` memory log).
    fn resident_parts(&self) -> [(&'static str, usize); 8] {
        [
            ("frag_mz", crate::memlog::bytes_of(&self.frag_mz)),
            ("frag_int", crate::memlog::bytes_of(&self.frag_int)),
            ("frag_name_id", self.frag_name_id.bytes()),
            ("idx_mz", crate::memlog::bytes_of(&self.idx_mz)),
            ("idx_cid", crate::memlog::bytes_of(&self.idx_cid)),
            ("idx_int", crate::memlog::bytes_of(&self.idx_int)),
            ("precursor_columns", self.precursor_bytes()),
            ("frag_offsets", self.frag_offsets.bytes()),
        ]
    }

    /// The payload bytes the library holds (the total of the `library steady state` log).
    pub(crate) fn resident_bytes(&self) -> usize {
        self.resident_parts().iter().map(|(_, b)| b).sum()
    }

    /// Bytes held by the per-candidate columns (for the memory log).
    fn precursor_bytes(&self) -> usize {
        crate::memlog::bytes_of(&self.base_peptide_id)
            + self.charge.bytes()
            + crate::memlog::bytes_of(&self.predicted_irt)
            + self.is_decoy.bytes()
            + self.pform_offsets.bytes()
            + self.pform_data.capacity()
            + crate::memlog::bytes_of(&self.protein_id)
            + self
                .protein_dict
                .iter()
                .map(|s| s.capacity() + 24)
                .sum::<usize>()
            + std::mem::size_of_val(&*self.prec_mz)
    }

    /// Fragments of a candidate as (m/z, predicted intensity, name) slices.
    /// Resolve an interned fragment-name id from [`Library::cand_frags`].
    pub fn frag_name_str(&self, id: u16) -> &str {
        self.frag_name_dict
            .get(id as usize)
            .map(|s| s.as_str())
            .unwrap_or("")
    }

    /// Per-candidate fragment m/z, predicted intensity, and INTERNED name ids (resolve
    /// with [`Library::frag_name_str`]).
    pub fn cand_frags(&self, cid: u32) -> (&[f32], &[f32], NameIdSlice<'_>) {
        assert!(
            !self.fragment_payload_released(),
            "the library was loaded without its fragment payload \
             (Library::load_mz_only_for_stage); only cand_frag_mz is available"
        );
        let r = self.frag_range(cid);
        (
            &self.frag_mz[r.clone()],
            &self.frag_int[r.clone()],
            self.frag_name_id.slice(r),
        )
    }

    /// Per-candidate fragment m/z alone: the only fragment column of a library loaded
    /// without its payload ([`Library::load_mz_only_for_stage`]).
    pub fn cand_frag_mz(&self, cid: u32) -> &[f32] {
        &self.frag_mz[self.frag_range(cid)]
    }

    /// Whether the library was loaded without its fragment payload
    /// ([`Library::load_mz_only_for_stage`]). Derived rather than stored: the three fragment
    /// arrays are parallel, so a `frag_int` shorter than `frag_mz` can only mean the payload
    /// was not kept.
    pub fn fragment_payload_released(&self) -> bool {
        self.frag_int.len() != self.frag_mz.len()
    }

    /// Local fragment index (0..n_frag) of the candidate whose stored m/z is
    /// closest to `frag_mz_f32` (returned by `page_search`).
    pub fn local_frag_index(&self, cid: u32, frag_mz_f32: f32) -> usize {
        let (mzs, _, _) = self.cand_frags(cid);
        let mut best = 0usize;
        let mut bestd = f32::MAX;
        for (i, &m) in mzs.iter().enumerate() {
            let d = (m - frag_mz_f32).abs();
            if d < bestd {
                bestd = d;
                best = i;
            }
        }
        best
    }

    /// Candidate-id half-open range [lo, hi) whose precursor m/z falls in the
    /// isolation window [win_lo, win_hi].
    pub fn candidate_range(&self, win_lo: f64, win_hi: f64) -> (u32, u32) {
        let lo = self.prec_mz.partition_point(|&m| m < win_lo) as u32;
        let hi = self.prec_mz.partition_point(|&m| m <= win_hi) as u32;
        (lo, hi)
    }

    /// Probe the index for observed neutral m/z `q` within `tol_ppm`, restricted
    /// to candidate ids in [cand_lo, cand_hi). Calls `f(candidate_id, frag_mz,
    /// predicted_intensity)` for each match (docs/06_predict_frag_index_matchers.md).
    pub fn page_search<F: FnMut(u32, f32, f32)>(
        &self,
        q: f64,
        tol_ppm: f64,
        cand_lo: u32,
        cand_hi: u32,
        mut f: F,
    ) {
        if cand_hi <= cand_lo || self.idx_mz.is_empty() {
            return;
        }
        let (lo, hi) = ppm_bounds(q, tol_ppm);
        let (lo32, hi32) = (lo as f32, hi as f32);
        let nb = self.bucket_min.len();
        // First bucket that could hold an entry >= lo: the bucket before the first min
        // >= lo. A run of equal m/z can end one bucket and start the next, so a bucket
        // whose min equals lo can be preceded by buckets holding lo too.
        let first = self
            .bucket_min
            .partition_point(|&m| m < lo32)
            .saturating_sub(1);
        // Last bucket whose min <= hi.
        let last = self.bucket_min.partition_point(|&m| m <= hi32);
        let bs = self.bucket_size;
        for b in first..last.min(nb) {
            let start = b * bs;
            let end = (start + bs).min(self.idx_cid.len());
            let cids = &self.idx_cid[start..end];
            // candidate_id sub-slice via binary search (sorted ascending).
            let s = cids.partition_point(|&c| c < cand_lo);
            let e = cids.partition_point(|&c| c < cand_hi);
            for k in s..e {
                let gi = start + k;
                let m = self.idx_mz[gi];
                if m >= lo32 && m <= hi32 {
                    f(self.idx_cid[gi], m, self.idx_int[gi]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod null_fixture_tests;
