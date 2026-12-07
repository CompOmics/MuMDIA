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

use anyhow::Result;
use arrow::array::{
    Array, ArrayRef, Float32Array, Float64Array, Int32Array, StringArray, UInt32Array,
};
use mumdia_core::constants::ppm_bounds;
use mumdia_io::table::{require_no_nulls, TableFile};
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
/// fragment bounds are one CSR array (`u32`, `u64` only past 2^32 - 1 rows;
/// [`Library::frag_offsets`]), and `prec_mz` is
/// shared with the fragment index instead of copied into it.
pub struct Library {
    pub base_peptide_id: Vec<u32>,
    pub charge: Vec<i32>,
    pub predicted_irt: Vec<f32>,
    pub is_decoy: Vec<bool>,
    /// Peptidoform text, concatenated: candidate `c` is
    /// `pform_data[pform_offsets[c]..pform_offsets[c + 1]]`.
    pform_offsets: Vec<usize>,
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
    pub frag_name_id: Vec<u16>,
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
}

/// Reject a non-finite value in a numeric library column, naming the row, the column
/// and the file so the user can find the cell.
///
/// The engine validates finiteness at every internal and sidecar boundary
/// (`predict_frag.rs` on sidecar output, `rescore.rs` on the feature matrix and on
/// returned scores) and, before this, at neither external-input boundary. A NULL in a
/// user-supplied Parquet becomes NaN, and NaN is *accepted* by the comparison-based
/// guards downstream rather than rejected by them, so the failure is silent and
/// directional. These two helpers are the missing half of that contract.
fn require_finite_f64(v: &[f64], column: &str, path: &str) -> Result<()> {
    if let Some(row) = v.iter().position(|x| !x.is_finite()) {
        anyhow::bail!(
            "library column '{column}' has a non-finite value ({}) at row {row} in {path}; \
             a Parquet NULL decodes to NaN, and a NaN here silently means \"unbounded\" or \
             \"matches everything\" downstream rather than an error. Fix or drop the row",
            v[row]
        );
    }
    Ok(())
}

fn require_finite_f32(v: &[f32], column: &str, path: &str) -> Result<()> {
    if let Some(row) = v.iter().position(|x| !x.is_finite()) {
        anyhow::bail!(
            "library column '{column}' has a non-finite value ({}) at row {row} in {path}; \
             a Parquet NULL decodes to NaN, and a NaN here silently means \"unbounded\" or \
             \"matches everything\" downstream rather than an error. Fix or drop the row",
            v[row]
        );
    }
    Ok(())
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

/// Read the `label` column as one boolean per row, streaming, without materialising a
/// `String` per row.
///
/// The column is two-valued and its only consumer is [`Candidate::is_decoy`], so reading it
/// as a `Vec<String>` cost one heap block per precursor -- 203M blocks and about 6.5 GB on
/// the full library -- to produce one bit each. The validity rule is unchanged and stays in
/// one place: an unexpected value is handed to [`crate::fdr::validate_labels`], which is
/// also the only value ever turned into a `String`.
fn read_is_decoy(pt: &TableFile, path: &str) -> Result<Vec<bool>> {
    let mut out: Vec<bool> = Vec::with_capacity(pt.nrows);
    for b in pt.batches(Some(&["label"]), PREC_BATCH_ROWS)? {
        let b = b?;
        let a = b
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| anyhow::anyhow!("column 'label' is not utf8"))?;
        // `value()` ignores the validity bitmap, so a NULL would read as "" and become a
        // target. Same contract as the fragment columns below.
        require_no_nulls(a, "label", path, out.len())?;
        for k in 0..a.len() {
            match a.value(k) {
                "decoy" => out.push(true),
                "target" => out.push(false),
                other => {
                    // `validate_labels` refuses anything but target/decoy, so this arm
                    // returns. Written as an explicit error rather than a fall-through:
                    // if that rule ever widens, not pushing here would leave the column
                    // shorter than the table and every later row would read its
                    // neighbour's label.
                    crate::fdr::validate_labels(&[other.to_string()])?;
                    anyhow::bail!(
                        "library precursor row {} of {path} has label '{other}', which is \
                         neither 'target' nor 'decoy'",
                        out.len()
                    );
                }
            }
        }
    }
    Ok(out)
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

/// Check, streaming, that `name` is a u32 column without a NULL, as reading it would, without
/// holding it.
fn check_u32_column(pt: &TableFile, name: &str, path: &str) -> Result<()> {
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

/// The per-candidate columns of a precursor table, validated.
struct PrecursorColumns {
    base_peptide_id: Vec<u32>,
    charge: Vec<i32>,
    precursor_mz: Vec<f64>,
    predicted_irt: Vec<f32>,
    is_decoy: Vec<bool>,
    pform_offsets: Vec<usize>,
    pform_data: String,
    protein_id: Vec<u32>,
    protein_dict: Vec<String>,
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
            s.spawn(|_| r_pform = Some(pt.str_flat("peptidoform")));
            s.spawn(|_| r_charge = Some(pt.i32("charge")));
            s.spawn(|_| r_pmz = Some(pt.f64("precursor_mz")));
            s.spawn(|_| r_irt = Some(pt.f32("predicted_irt")));
            // Interned: a library has far fewer protein groups than precursors.
            s.spawn(|_| r_prot = Some(pt.str_interned("protein")));
            // `label` is validated and reduced to a bit in one streaming pass rather than
            // being held as a `Vec<String>`.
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
    let (pform_offsets, mut pform_data) = r_pform.expect(taken)?;
    let charge = r_charge.expect(taken)?;
    let precursor_mz = r_pmz.expect(taken)?;
    let predicted_irt = r_irt.expect(taken)?;
    let (protein_id, mut protein_dict) = r_prot.expect(taken)?;
    let is_decoy = r_dec.expect(taken)?;
    // `str_flat` grows its buffer by doubling; the arena lives for the whole search.
    pform_data.shrink_to_fit();
    let pform = |i: usize| &pform_data[pform_offsets[i]..pform_offsets[i + 1]];
    // A Parquet NULL decodes to NaN (mumdia-io `Table::f64`/`f32`), and NaN is
    // accepted rather than rejected by every downstream guard that should catch it:
    // the ascending-m/z check is `<`, the extract RT-window guards are
    // `rt < lo || rt > hi`, and `within_ppm` compares against `min`/`max`, all of
    // which are false for NaN. So a single empty cell in a converted third-party
    // library does not produce a NaN result, it produces a candidate that is absent
    // from its own isolation window or one that matches every peak. Reject at load,
    // where the offending row can still be named.
    require_finite_f64(&precursor_mz, "precursor_mz", precursors)?;
    require_finite_f32(&predicted_irt, "predicted_irt", precursors)?;
    // Charge must be positive. `ISOTOPE_SPACING / z` divides by it in three places in
    // extract, so a 0 gives an infinite spacing and every MS1 isotope channel lands
    // at the same m/z; a negative charge mirrors the envelope. Since a NULL in an
    // integer column used to decode as the raw buffer value -- in practice 0 -- an
    // imported library with a missing charge produced exactly that, silently. The
    // NULL is rejected by the accessor now, but an explicit 0 or -1 in the file still
    // has to be caught here.
    if let Some(row) = charge.iter().position(|&z| z <= 0) {
        anyhow::bail!(
            "library column 'charge' is {} at row {row} in {precursors}, but charge \
             must be >= 1: extract divides the isotope spacing by it, so a 0 collapses \
             every isotope channel onto one m/z and a negative value mirrors the \
             envelope",
            charge[row]
        );
    }
    // Required strings must carry something. The accessor rejects a NULL, but an
    // explicitly empty string is a different thing and still reaches here: an empty
    // `peptidoform` cannot be parsed into residues, and an empty `protein` silently
    // joins every such candidate into one protein group.
    if let Some(row) = (0..ncand).position(|i| pform(i).trim().is_empty()) {
        anyhow::bail!(
            "library column 'peptidoform' is empty at row {row} in {precursors}; it is \
             required, and an empty value cannot be parsed into residues"
        );
    }
    // An empty protein is a fact about the library, not a reason to refuse it: DIA-NN
    // leaves the protein empty for peptides it did not map to the FASTA, the iRT-kit
    // standards above all, and every DIA-NN library with the standards in it carries a
    // few dozen. Left empty, those peptides would silently share one anonymous protein
    // group; refused, no such library loads. So they are named: the same UNASSIGNED
    // group scripts/import_diann_lib.py writes at import, said out loud with a count
    // and examples, so the group is visible in proteins.tsv and in this log.
    //
    // The protein column is interned, so the rename happens on the dictionary: every
    // blank VALUE becomes `UNASSIGNED`, and every row holding one reads it.
    let blank: Vec<bool> = protein_dict.iter().map(|v| v.trim().is_empty()).collect();
    if blank.iter().any(|&b| b) {
        let unassigned: Vec<usize> = protein_id
            .iter()
            .enumerate()
            .filter(|(_, &p)| blank[p as usize])
            .map(|(i, _)| i)
            .collect();
        let examples: Vec<&str> = unassigned.iter().take(3).map(|&i| pform(i)).collect();
        tracing::warn!(
            rows = unassigned.len(),
            examples = ?examples,
            library = precursors,
            "library: rows with an empty protein are grouped as UNASSIGNED (typically \
             the iRT-kit standards); re-import with scripts/import_diann_lib.py to \
             make the group explicit in the file"
        );
        for (v, &b) in protein_dict.iter_mut().zip(&blank) {
            if b {
                *v = "UNASSIGNED".to_string();
            }
        }
    }
    r_ids.expect(taken)?;
    Ok(PrecursorColumns {
        base_peptide_id,
        charge,
        precursor_mz,
        predicted_irt,
        is_decoy,
        pform_offsets,
        pform_data,
        protein_id,
        protein_dict,
    })
}

/// The fragment columns of a library, grouped by candidate.
#[derive(Debug)]
struct FragmentColumns {
    frag_offsets: crate::offsets::Offsets,
    frag_mz: Vec<f32>,
    frag_int: Vec<f32>,
    frag_name_id: Vec<u16>,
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
    // No limit on the row count: the offsets are 64-bit beyond u32
    // (`crate::offsets::Offsets`). What stays bounded is the candidate id (u32), checked
    // per row by `FragRange::local`.
    let range = FragRange {
        fragments,
        frag_offset,
        ncand,
        partial,
    };
    let parts = ft.row_parts(max_parts)?;
    // First handle row of each part, for the error messages.
    let part_row0: Vec<usize> = parts
        .iter()
        .scan(0usize, |acc, p| {
            let r = *acc;
            *acc += p.nrows;
            Some(r)
        })
        .collect();

    // Pass 1.
    let (counts, infos) = if parts.len() > 1 {
        let counts: Vec<AtomicU32> = (0..=ncand).map(|_| AtomicU32::new(0)).collect();
        let infos = crate::colread::first_err(
            parts
                .par_iter()
                .zip(part_row0.par_iter())
                .map(|(part, &row0)| {
                    count_part(part, row0, &range, |c, n| {
                        counts[c + 1].fetch_add(n, Ordering::Relaxed);
                    })
                })
                .collect(),
        )?;
        // In place: `AtomicU32` and `u32` share size and alignment.
        let counts: Vec<u32> = counts.into_iter().map(AtomicU32::into_inner).collect();
        (counts, infos)
    } else {
        let mut counts: Vec<u32> = vec![0; ncand + 1];
        let info = count_part(&ft, 0, &range, |c, n| counts[c + 1] += n)?;
        (counts, vec![info])
    };
    // Prefix sums in place while the rows fit u32, as u64 when they do not.
    let frag_offsets = crate::offsets::Offsets::from_counts(counts);
    // Rows in range, which for a range load is fewer than the rows decoded.
    let n_frag_rows = frag_offsets.get(ncand);

    // The m/z-only load still DECODES and CHECKS all four columns, through the same pass
    // and the same checks as the full load, and then discards the two payload columns
    // instead of storing them. What it saves is the 6 bytes per fragment those two arrays
    // would hold for the life of the seed (and 6 more in the index), not their decode: a
    // library whose intensities or names are NULL or non-finite, or that has more distinct
    // fragment names than the u16 id holds, is refused at the seed in seconds with the full
    // load's message, rather than by extract after the DeepLC calibration or fine-tune
    // that runs between the two.
    let mut frag_mz: Vec<f32> = vec![0.0; n_frag_rows];
    let mut frag_int: Vec<f32> = if payload {
        vec![0.0; n_frag_rows]
    } else {
        Vec::new()
    };
    // Fragment names are INTERNED (see the struct field docs): a u16 dictionary id per
    // fragment, assigned by first appearance in file order.
    let mut frag_name_id: Vec<u16> = if payload {
        vec![0; n_frag_rows]
    } else {
        Vec::new()
    };
    let out = FragOut {
        mz: &mut frag_mz,
        int: payload.then_some(&mut frag_int[..]),
        name_id: payload.then_some(&mut frag_name_id[..]),
    };
    let has_name = ft.has_column("name");
    let frag_name_dict = if parts.len() > 1 && ascending_across(&infos) {
        place_sorted_parts(&parts, &part_row0, &infos, &range, has_name, out)?
    } else {
        scatter_serial(&ft, &range, &frag_offsets, has_name, out)?
    };
    Ok(FragmentColumns {
        frag_offsets,
        frag_mz,
        frag_int,
        frag_name_id,
        frag_name_dict,
    })
}

/// The columns pass 2 reads for a v1 fragment table (which stores `name` directly).
/// Every load reads the payload too, to check it, even when an m/z-only load drops it.
const PASS2_COLUMNS_V1: &[&str] = &["candidate_id", "mz", "predicted_intensity", "name"];
const PASS2_DICT_V1: &[&str] = &["name"];

/// The columns pass 2 reads for a v2 fragment table (which omits `name` and synthesises
/// it on load from `ion_type`, `ordinal` and `frag_charge`).
const PASS2_COLUMNS_V2: &[&str] = &[
    "candidate_id",
    "mz",
    "predicted_intensity",
    "ion_type",
    "ordinal",
    "frag_charge",
];
const PASS2_DICT_V2: &[&str] = &["ion_type"];

/// Pass 2's output arrays; the payload ones are `None` on an m/z-only load.
struct FragOut<'a> {
    mz: &'a mut [f32],
    int: Option<&'a mut [f32]>,
    name_id: Option<&'a mut [u16]>,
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
    mut bump: impl FnMut(usize, u32) + Send,
) -> Result<PartInfo> {
    let mut info = PartInfo {
        kept: 0,
        first: None,
        last: None,
        ascending: true,
    };
    crate::colread::for_each_zipped(
        part,
        &["candidate_id"],
        &[],
        FRAG_BATCH_ROWS,
        |base, cols| {
            let a = cols[0]
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow::anyhow!("fragment column 'candidate_id' is not u32"))?;
            // `values()` is the physical buffer and ignores the validity bitmap: a NULL
            // candidate_id would read as 0 and attach the fragment to candidate 0
            // (docs/29 #2). So only the rows before the first NULL are read, and the batch
            // is refused on whichever defect comes first in the file: an id out of range
            // in those rows, or the NULL. Checking every NULL of the batch first would name
            // a later row whenever a batch holds both, and which one would depend on where
            // the batch boundaries fall, which differs between the serial and the parted
            // pass.
            let clean = first_null(a).unwrap_or(a.len());
            // Fragments are grouped by candidate, so `bump` is called once per run of equal
            // ids (one atomic add per candidate instead of one per fragment row).
            let mut run: Option<(usize, u32)> = None;
            for (k, &candidate_id) in a.values()[..clean].iter().enumerate() {
                // A range load sees the fragments of neighbouring candidates in the
                // boundary row groups (or the whole table when it is unsorted); they
                // belong to precursors this library does not hold and are skipped. A
                // full load has no such rows, so an id past the end is a broken file.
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
            // The NULL at `clean`, if there is one.
            require_no_nulls(a, "candidate_id", range.fragments, row0 + base)
        },
    )?;
    Ok(info)
}

/// First NULL row of an array (its validity bitmap), `None` when it has none.
fn first_null(a: &dyn Array) -> Option<usize> {
    if a.null_count() == 0 {
        return None;
    }
    (0..a.len()).find(|&i| a.is_null(i))
}

/// First row of a string batch whose dictionary VALUE is NULL behind a valid key: the one
/// NULL a validity check on the column cannot see. A parquet reader never produces one (a
/// parquet dictionary holds no NULLs; a missing value is a NULL key), but an Arrow producer
/// can, and the row would otherwise read as whatever the value buffer holds.
fn first_null_dict_value(col: &dyn Array, name: &mumdia_io::table::StrBatch) -> Option<usize> {
    match name {
        mumdia_io::table::StrBatch::Plain(_) => None,
        mumdia_io::table::StrBatch::Dict { keys, values, .. } => {
            if values.null_count() == 0 {
                return None;
            }
            (0..keys.len()).find(|&k| !col.is_null(k) && values.is_null(keys[k] as usize))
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

/// Pass 2 on an ascending table: every part fills its own slice, in parallel.
fn place_sorted_parts(
    parts: &[TableFile],
    part_row0: &[usize],
    infos: &[PartInfo],
    range: &FragRange,
    has_name: bool,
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
        .zip(split_opt(name_id, &lens))
        .map(|((((part, &row0), mz), int), ids)| (part, row0, mz, int, ids))
        .collect();
    let placed: Vec<(Vec<String>, Option<&mut [u16]>)> = crate::colread::first_err(
        jobs.into_par_iter()
            .map(|(part, row0, mz, int, ids)| place_part(part, row0, range, has_name, mz, int, ids))
            .collect(),
    )?;
    // Merge the parts' dictionaries in part order: that is first appearance over the kept
    // rows in file order, exactly the order the serial pass assigns. An m/z-only load
    // merges too, because the merge is where the table-wide name limit is checked, and
    // then drops the result.
    let mut names = mumdia_io::table::StrInterner::new();
    let mut remap: Vec<(Vec<u16>, &mut [u16])> = Vec::with_capacity(placed.len());
    for (local, ids) in placed {
        let map = local
            .iter()
            .map(|v| frag_name_id_u16(names.intern(v)))
            .collect::<Result<Vec<u16>>>()?;
        if let Some(ids) = ids {
            remap.push((map, ids));
        }
    }
    if !payload {
        return Ok(Vec::new());
    }
    remap.into_par_iter().for_each(|(map, ids)| {
        for id in ids.iter_mut() {
            *id = map[*id as usize];
        }
    });
    Ok(names.into_values())
}

/// One part of an ascending table, into its own output slices; returns its local name
/// dictionary (the slice holds local ids) and hands the id slice back for the remap.
fn place_part<'a>(
    part: &TableFile,
    row0: usize,
    range: &FragRange,
    has_name: bool,
    mz_out: &mut [f32],
    mut int_out: Option<&mut [f32]>,
    mut id_out: Option<&'a mut [u16]>,
) -> Result<(Vec<String>, Option<&'a mut [u16]>)> {
    let mut names = FragNameInterner::default();
    let mut j = 0usize;
    let changed = || anyhow::anyhow!("fragment table {} changed between passes", range.fragments);
    let (columns, dict_cols) = if has_name {
        (PASS2_COLUMNS_V1, PASS2_DICT_V1)
    } else {
        (PASS2_COLUMNS_V2, PASS2_DICT_V2)
    };
    crate::colread::for_each_zipped(part, columns, dict_cols, FRAG_BATCH_ROWS, |base, cols| {
        let batch = FragBatch::of(cols, has_name, range.fragments, row0 + base)?;
        names.begin(&batch.name);
        for k in 0..batch.len() {
            // Pass 1 already refused an out-of-range id on a full load, so one here
            // means the file changed under the load.
            if range
                .local(batch.cid.value(k) as usize, row0 + base + k)
                .map_err(|_| changed())?
                .is_none()
            {
                continue;
            }
            if j >= mz_out.len() {
                return Err(changed());
            }
            // NULLs were rejected above, so the physical values are the values.
            mz_out[j] = batch.mz.value(k);
            if let Some(int_out) = int_out.as_deref_mut() {
                int_out[j] = batch.int.value(k);
            }
            // Interned on every load, stored on a payload load: the name limit is a
            // property of the table, not of what this load keeps.
            let id = names.row(&batch.name, k, range.fragments, row0 + base)?;
            let id = frag_name_id_u16(id)?;
            if let Some(id_out) = id_out.as_deref_mut() {
                id_out[j] = id;
            }
            j += 1;
        }
        Ok(())
    })?;
    if j != mz_out.len() {
        return Err(changed());
    }
    Ok((names.into_values(), id_out))
}

/// Pass 2 by scatter: each kept row to the next free slot of its candidate.
fn scatter_serial(
    ft: &TableFile,
    range: &FragRange,
    frag_offsets: &crate::offsets::Offsets,
    has_name: bool,
    out: FragOut,
) -> Result<Vec<String>> {
    let FragOut {
        mz: frag_mz,
        mut int,
        mut name_id,
    } = out;
    let payload = int.is_some();
    // Interned through the column's dictionary (`batches_dict`): on v1 the `name` column
    // is a few hundred distinct values, and on v2 `(ion_type, ordinal, frag_charge)` is
    // memoised through a small tuple map after resolving the dictionary-encoded `ion_type`.
    // In both cases ids are assigned in first-appearance order over the KEPT rows.
    let mut names = FragNameInterner::default();
    let mut cursor = frag_offsets.cursors();
    let (columns, dict_cols) = if has_name {
        (PASS2_COLUMNS_V1, PASS2_DICT_V1)
    } else {
        (PASS2_COLUMNS_V2, PASS2_DICT_V2)
    };
    crate::colread::for_each_zipped(ft, columns, dict_cols, FRAG_BATCH_ROWS, |base, cols| {
        let batch = FragBatch::of(cols, has_name, range.fragments, base)?;
        names.begin(&batch.name);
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
            // NULLs were rejected above, so the physical values are the values.
            frag_mz[pos] = batch.mz.value(k);
            if let Some(frag_int) = int.as_deref_mut() {
                frag_int[pos] = batch.int.value(k);
            }
            // Interned on every load, stored on a payload load (see `place_part`).
            let id = names.row(&batch.name, k, range.fragments, base)?;
            let id = frag_name_id_u16(id)?;
            if let Some(frag_name_id) = name_id.as_deref_mut() {
                frag_name_id[pos] = id;
            }
        }
        Ok(())
    })?;
    Ok(if payload {
        names.into_values()
    } else {
        Vec::new()
    })
}

/// Zero-allocation view over either a v2 `Float32` or a legacy v1 `Float64` fragment `mz`
/// column.
enum MzCol<'a> {
    F32(&'a Float32Array),
    F64(&'a Float64Array),
}

impl<'a> MzCol<'a> {
    fn of(col: &'a ArrayRef) -> Option<MzCol<'a>> {
        if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
            return Some(MzCol::F32(a));
        }
        col.as_any().downcast_ref::<Float64Array>().map(MzCol::F64)
    }

    fn as_array(&self) -> &'a dyn Array {
        match self {
            MzCol::F32(a) => *a,
            MzCol::F64(a) => *a,
        }
    }

    #[inline]
    fn value(&self, k: usize) -> f32 {
        match self {
            MzCol::F32(a) => a.value(k),
            MzCol::F64(a) => a.value(k) as f32,
        }
    }

    fn display_value(&self, k: usize) -> f64 {
        match self {
            MzCol::F32(a) => f64::from(a.value(k)),
            MzCol::F64(a) => a.value(k),
        }
    }

    fn first_non_finite(&self) -> Option<usize> {
        match self {
            MzCol::F32(a) => a.values().iter().position(|x| !x.is_finite()),
            MzCol::F64(a) => a.values().iter().position(|x| !x.is_finite()),
        }
    }
}

/// Source of fragment ion names in a decoded batch: legacy v1 `name` text or v2
/// `(ion_type, ordinal, frag_charge)` triples synthesised on load (`b3`, `y5^2`).
enum FragNameCol<'a> {
    Direct(mumdia_io::table::StrBatch<'a>),
    Parts {
        ion: mumdia_io::table::StrBatch<'a>,
        ordinal: &'a Int32Array,
        charge: &'a Int32Array,
    },
}

/// First-appearance fragment name interner supporting both v1 `name` columns and v2
/// `(ion_type, ordinal, frag_charge)` synthesis without allocating per row.
#[derive(Default)]
struct FragNameInterner {
    names: mumdia_io::table::StrInterner,
    ions: mumdia_io::table::StrInterner,
    synth: std::collections::HashMap<(u32, i32, i32), u32>,
}

impl FragNameInterner {
    fn begin(&mut self, col: &FragNameCol<'_>) {
        match col {
            FragNameCol::Direct(s) => self.names.begin(s),
            FragNameCol::Parts { ion, .. } => self.ions.begin(ion),
        }
    }

    #[inline]
    fn row(
        &mut self,
        col: &FragNameCol<'_>,
        k: usize,
        fragments: &str,
        row_base: usize,
    ) -> Result<u32> {
        match col {
            FragNameCol::Direct(s) => self.names.row(s, k).ok_or_else(|| {
                anyhow::anyhow!(
                    "fragment column 'name' has a NULL dictionary value at row {} in {fragments}",
                    row_base + k
                )
            }),
            FragNameCol::Parts {
                ion,
                ordinal,
                charge,
            } => {
                let ion_id = self.ions.row(ion, k).ok_or_else(|| {
                    anyhow::anyhow!(
                        "fragment column 'ion_type' has a NULL dictionary value at row {} in \
                         {fragments}",
                        row_base + k
                    )
                })?;
                let ord = ordinal.value(k);
                let ch = charge.value(k);
                if let Some(&id) = self.synth.get(&(ion_id, ord, ch)) {
                    return Ok(id);
                }
                let sym = self.ions.value(ion_id);
                let text = if ch > 1 {
                    format!("{sym}{ord}^{ch}")
                } else {
                    format!("{sym}{ord}")
                };
                let id = self.names.intern(&text);
                self.synth.insert((ion_id, ord, ch), id);
                Ok(id)
            }
        }
    }

    fn into_values(self) -> Vec<String> {
        self.names.into_values()
    }
}

/// One decoded batch of the fragment columns, type-checked, NULL-checked and
/// finiteness-checked. Every load reads and checks all columns; an m/z-only load then
/// stores only the m/z.
struct FragBatch<'a> {
    cid: &'a UInt32Array,
    mz: MzCol<'a>,
    int: &'a Float32Array,
    name: FragNameCol<'a>,
}

impl<'a> FragBatch<'a> {
    /// `cols` matches [`PASS2_COLUMNS_V1`] when `has_name` is true, or [`PASS2_COLUMNS_V2`]
    /// otherwise; `row_base` is the handle row of the batch's first row, for the messages.
    fn of(
        cols: &'a [ArrayRef],
        has_name: bool,
        fragments: &str,
        row_base: usize,
    ) -> Result<FragBatch<'a>> {
        let a_cid = cols[0]
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("fragment column 'candidate_id' is not u32"))?;
        let a_mz = MzCol::of(&cols[1])
            .ok_or_else(|| anyhow::anyhow!("fragment column 'mz' is not f32 or f64"))?;
        let a_int = cols[2]
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| anyhow::anyhow!("fragment column 'predicted_intensity' is not f32"))?;
        // NULLs in every required column: the finiteness checks below run on physical
        // buffers, where a NULL is a perfectly finite 0.0, and the fill used to turn NULLs
        // into NaN and "" instead of refusing them (docs/29 #2).
        //
        // Finiteness is the same contract as the precursor columns, applied batch by
        // batch. A non-finite fragment m/z is worse than a wrong value: `FragIndex::build`
        // collapses its whole m/z range when the observed min or max is not finite, which
        // clamps every real fragment into one bin and turns the probe into a linear scan
        // of the entire posting list. A non-finite predicted_intensity sorts ahead of every
        // real value under `total_cmp`, so it is preferentially selected for
        // quantification.
        //
        // Every check finds the first row it fails on, and the batch is refused on the
        // SMALLEST of those rows, a tie going to the check listed first (a NULL before a
        // non-finite value at the same row, whose physical value means nothing). Refusing
        // check by check instead -- every NULL of the batch before any non-finite value --
        // names a later row whenever a batch holds two kinds of defect, and which row it
        // names depends on where the batch boundaries fall, which differs between the
        // serial pass and the parted one. This way both report the first defective row of
        // the file.
        let name = if has_name {
            let name = mumdia_io::table::StrBatch::of(&cols[3])
                .ok_or_else(|| anyhow::anyhow!("fragment column 'name' is not utf8"))?;
            let first = [
                first_null(a_cid),
                first_null(a_mz.as_array()),
                first_null(a_int),
                first_null(cols[3].as_ref()),
                first_null_dict_value(cols[3].as_ref(), &name),
                a_mz.first_non_finite(),
                a_int.values().iter().position(|x| !x.is_finite()),
            ]
            .into_iter()
            .enumerate()
            .filter_map(|(check, row)| row.map(|row| (row, check)))
            .min();
            if let Some((k, check)) = first {
                match check {
                    0 => require_no_nulls(a_cid, "candidate_id", fragments, row_base)?,
                    1 => require_no_nulls(a_mz.as_array(), "mz", fragments, row_base)?,
                    2 => require_no_nulls(a_int, "predicted_intensity", fragments, row_base)?,
                    3 => require_no_nulls(cols[3].as_ref(), "name", fragments, row_base)?,
                    4 => anyhow::bail!(
                        "fragment column 'name' has a NULL dictionary value at row {} in \
                         {fragments}",
                        row_base + k
                    ),
                    5 => anyhow::bail!(
                        "library column 'mz' has a non-finite value ({}) for candidate_id {} in \
                         {fragments}; a Parquet NULL decodes to NaN, and a NaN here silently \
                         means \"matches everything\" downstream rather than an error. Fix or \
                         drop the row",
                        a_mz.display_value(k),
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
            FragNameCol::Direct(name)
        } else {
            let ion = mumdia_io::table::StrBatch::of(&cols[3])
                .ok_or_else(|| anyhow::anyhow!("fragment column 'ion_type' is not utf8"))?;
            let a_ord = cols[4]
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| anyhow::anyhow!("fragment column 'ordinal' is not i32"))?;
            let a_chg = cols[5]
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| anyhow::anyhow!("fragment column 'frag_charge' is not i32"))?;
            let first = [
                first_null(a_cid),
                first_null(a_mz.as_array()),
                first_null(a_int),
                first_null(cols[3].as_ref()),
                first_null_dict_value(cols[3].as_ref(), &ion),
                first_null(a_ord),
                first_null(a_chg),
                a_mz.first_non_finite(),
                a_int.values().iter().position(|x| !x.is_finite()),
            ]
            .into_iter()
            .enumerate()
            .filter_map(|(check, row)| row.map(|row| (row, check)))
            .min();
            if let Some((k, check)) = first {
                match check {
                    0 => require_no_nulls(a_cid, "candidate_id", fragments, row_base)?,
                    1 => require_no_nulls(a_mz.as_array(), "mz", fragments, row_base)?,
                    2 => require_no_nulls(a_int, "predicted_intensity", fragments, row_base)?,
                    3 => require_no_nulls(cols[3].as_ref(), "ion_type", fragments, row_base)?,
                    4 => anyhow::bail!(
                        "fragment column 'ion_type' has a NULL dictionary value at row {} in \
                         {fragments}",
                        row_base + k
                    ),
                    5 => require_no_nulls(a_ord, "ordinal", fragments, row_base)?,
                    6 => require_no_nulls(a_chg, "frag_charge", fragments, row_base)?,
                    7 => anyhow::bail!(
                        "library column 'mz' has a non-finite value ({}) for candidate_id {} in \
                         {fragments}; a Parquet NULL decodes to NaN, and a NaN here silently \
                         means \"matches everything\" downstream rather than an error. Fix or \
                         drop the row",
                        a_mz.display_value(k),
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
            FragNameCol::Parts {
                ion,
                ordinal: a_ord,
                charge: a_chg,
            }
        };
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
            true,
        )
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
        Self::load_impl(precursors, fragments, 1, false, span, frag_offset, false)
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
        // Candidate row groups: those whose [min, max] overlaps the range. With statistics
        // this is a contiguous run for a sorted table; without, every group.
        let mut start = 0usize;
        let mut span_start = None;
        let mut span_end = 0usize;
        for s in &stats {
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
        let scan = TableFile::open_rows(precursors, span_start, span_end - span_start)?;
        let mz = scan.f64("precursor_mz")?;
        if mz.windows(2).any(|w| w[1] < w[0]) {
            anyhow::bail!(
                "library precursors in {precursors} are not ascending by precursor_mz; a \
                 range load needs the sorted order the decoy builders produce"
            );
        }
        let lo = mz.partition_point(|&v| v < mz_lo);
        let hi = mz.partition_point(|&v| v <= mz_hi);
        Ok((span_start + lo, hi.saturating_sub(lo)))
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
        payload: bool,
    ) -> Result<Library> {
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
        let pc = load_precursors(precursors, span, offset)?;
        let ncand = pc.charge.len();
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
        for c in 1..ncand {
            if prec_mz[c] < prec_mz[c - 1] || prec_mz[c].is_nan() {
                anyhow::bail!(
                    "library precursors must be ascending by precursor_mz (row {c} m/z \
                     {} < row {} m/z {}); sort/reindex the library (the decoy-builder \
                     scripts do this)",
                    prec_mz[c],
                    c - 1,
                    prec_mz[c - 1]
                );
            }
        }
        // A missing class makes downstream target-decoy q-values meaningless.
        // Fail at library load rather than completing a long search with a
        // plausible-looking but invalid FDR estimate.
        let n_decoy = pc.is_decoy.iter().filter(|&&d| d).count();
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
        };
        crate::memlog::report("library steady state", &lib.resident_parts());
        tracing::info!(
            library = precursors,
            candidates = ncand,
            fragments = n_frag_rows,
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
        let mut pform_offsets = Vec::with_capacity(n + 1);
        pform_offsets.push(0usize);
        let mut pform_data = String::new();
        let mut proteins = mumdia_io::table::StrInterner::new();
        let mut protein_id = Vec::with_capacity(n);
        let mut frag_offsets: Vec<u64> = Vec::with_capacity(n + 1);
        frag_offsets.push(0);
        let mut prec_mz = Vec::with_capacity(n);
        let (mut base, mut charge, mut irt, mut dec) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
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
            charge.push(cd.charge);
            irt.push(cd.predicted_irt);
            dec.push(cd.is_decoy);
            prec_mz.push(cd.precursor_mz);
            pform_data.push_str(&cd.peptidoform);
            pform_offsets.push(pform_data.len());
            protein_id.push(proteins.intern(&cd.protein));
            frag_offsets.push((cd.frag_start + cd.n_frag) as u64);
        }
        assert_eq!(
            *frag_offsets.last().unwrap() as usize,
            frag_mz.len(),
            "from_candidates: fragments must tile the arrays in candidate order"
        );
        Library {
            base_peptide_id: base,
            charge,
            predicted_irt: irt,
            is_decoy: dec,
            pform_offsets,
            pform_data,
            protein_id,
            protein_dict: proteins.into_values(),
            frag_offsets: crate::offsets::Offsets::from_values(frag_offsets),
            frag_mz,
            frag_int,
            frag_name_id,
            frag_name_dict,
            idx_mz: Vec::new(),
            idx_cid: Vec::new(),
            idx_int: Vec::new(),
            bucket_min: Vec::new(),
            bucket_size: 1,
            prec_mz: Arc::from(prec_mz),
            global_offset: 0,
        }
    }

    pub fn n_candidates(&self) -> usize {
        self.prec_mz.len()
    }

    /// Candidate `cid`'s peptidoform, as the precursor table spells it.
    #[inline]
    pub fn peptidoform(&self, cid: u32) -> &str {
        let c = cid as usize;
        &self.pform_data[self.pform_offsets[c]..self.pform_offsets[c + 1]]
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

    /// Candidate `cid`'s precursor fields, borrowed.
    #[inline]
    pub fn cand(&self, cid: u32) -> CandInfo<'_> {
        let c = cid as usize;
        CandInfo {
            base_peptide_id: self.base_peptide_id[c],
            peptidoform: self.peptidoform(cid),
            charge: self.charge[c],
            precursor_mz: self.prec_mz[c],
            predicted_irt: self.predicted_irt[c],
            is_decoy: self.is_decoy[c],
            protein: self.protein(cid),
        }
    }

    /// The library's buffers and their payload bytes (the `library steady state` memory log).
    fn resident_parts(&self) -> [(&'static str, usize); 8] {
        [
            ("frag_mz", crate::memlog::bytes_of(&self.frag_mz)),
            ("frag_int", crate::memlog::bytes_of(&self.frag_int)),
            ("frag_name_id", crate::memlog::bytes_of(&self.frag_name_id)),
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
            + crate::memlog::bytes_of(&self.charge)
            + crate::memlog::bytes_of(&self.predicted_irt)
            + crate::memlog::bytes_of(&self.is_decoy)
            + crate::memlog::bytes_of(&self.pform_offsets)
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
    pub fn cand_frags(&self, cid: u32) -> (&[f32], &[f32], &[u16]) {
        assert!(
            !self.fragment_payload_released(),
            "the library was loaded without its fragment payload \
             (Library::load_mz_only_for_stage); only cand_frag_mz is available"
        );
        let r = self.frag_range(cid);
        (
            &self.frag_mz[r.clone()],
            &self.frag_int[r.clone()],
            &self.frag_name_id[r],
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
