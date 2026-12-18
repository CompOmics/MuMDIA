//! Build a sub-library from a set of candidates: the precursors a screen kept, renumbered
//! to the contiguous `0..n` range the fragment index requires, with their fragment rows
//! remapped to match (`mumdia sub-library`).
//!
//! This is what a second pass searches: the survivors of a first pass, or of `prescan`, as
//! a library of their own. A contiguous m/z *band* of a library needs none of this, because
//! a band is a row range and the engine reads one directly
//! (`groups::write_band_slice` plus `Library::load_for_stage`); this stage is for
//! an arbitrary set of ids scattered through the library.
//!
//! Pair-linked by default: in an imported library a target and its decoy share
//! `peptidoform_id` (the decoy builders copy the target row), so the decision is taken once
//! per pair and no member of a pair can be kept while the other is dropped. Target/decoy
//! exchangeability downstream is then exactly what it was in the full library.
//! `base_peptide_id` would additionally union the charge states, which on a 9-mer
//! immunopeptidomics library turned 23% survivors into 60% kept, so it is not the key. A
//! FASTA-built library gives every decoy its own `peptidoform_id`, so the union would keep the
//! listed rows alone; pair-linking refuses a library with both labels in which no id repeats.
//! `run-experiment`'s second pass pairs such a library itself (`second_pass::plan_rows`).
//!
//! Streaming: both tables are read one batch at a time and written the same way. What is
//! resident is one batch of each, two `u32` per library precursor (the pair key and the
//! old-to-new map), one `bool` per precursor, and under `--pair-link` one more `bool` per
//! peptidoform id up to the largest one the library carries. That is why a 203M-precursor
//! library subsets in about 1.6 GB: the fixed cost is the three per-precursor vectors, not
//! the tables.

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use arrow::array::{
    Array, ArrayRef, BooleanArray, Float32Array, Float64Array, StringArray, UInt32Array,
};
use arrow::compute::filter_record_batch;
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use mumdia_io::table::{BatchWriter, TableFile};
use std::sync::Arc;
use tracing::{info, warn};

const BATCH_ROWS: usize = 1 << 16;
const ROW_GROUP_ROWS: usize = 1 << 17;
/// Marks a library precursor that the sub-library does not keep.
const DROPPED: u32 = u32::MAX;

pub struct SubLibraryParams<'a> {
    pub precursors: &'a str,
    pub fragments: &'a str,
    /// Parquet with a `candidate_id` column: the candidates a screen kept. Order and
    /// duplicates do not matter.
    pub survivors: &'a str,
    pub out_precursors: &'a str,
    pub out_fragments: &'a str,
    /// Union the decision over `peptidoform_id`, so a target and its decoy travel together.
    /// Off keeps exactly the listed candidates, which breaks pairing; only for a list that
    /// is already pair-complete.
    pub pair_linked: bool,
    /// New library values by ORIGINAL `candidate_id`, for the kept rows that have one; the
    /// others keep the library's. The second pass of match-between-runs writes its
    /// cross-run consensus retention time and, on a run with ion mobility, its consensus
    /// 1/K0 this way (`second_pass`).
    pub overrides: Option<&'a HashMap<u32, LibOverride>>,
    /// Per-candidate replacement `predicted_intensity` values by ORIGINAL `candidate_id`,
    /// indexed in each candidate's `lib_fragments` row order. When `None`, `predicted_intensity`
    /// is copied unchanged.
    pub frag_intensity_overrides: Option<&'a HashMap<u32, Vec<f32>>>,
    /// A second fragments table: the rows of `out_fragments`, in its order, with the
    /// library's `predicted_intensity` (no `frag_intensity_overrides`). `quant.pattern_source`
    /// reads it.
    pub out_fragments_predicted: Option<&'a str>,
}

/// One kept row's new values ([`SubLibraryParams::overrides`]): its `predicted_irt`, and its
/// `predicted_im` when `im` is `Some` and the library has that column. `im = None` keeps the
/// library's 1/K0, which is what every 3D entry carries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LibOverride {
    pub irt: f32,
    pub im: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SubLibraryStats {
    pub library_precursors: u64,
    pub survivors: u64,
    pub precursors: u64,
    pub fragments: u64,
    pub targets: u64,
    pub decoys: u64,
}

/// The `candidate_id` column of a batch, checked.
fn ids_of(batch: &RecordBatch, ix: usize, path: &str) -> Result<UInt32Array> {
    let a = batch
        .column(ix)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .ok_or_else(|| anyhow!("{path}: candidate_id is not u32"))?;
    if a.null_count() > 0 {
        bail!("{path}: candidate_id has nulls");
    }
    Ok(a.clone())
}

fn column_index(schema: &arrow::datatypes::Schema, name: &str, path: &str) -> Result<usize> {
    schema
        .index_of(name)
        .map_err(|_| anyhow!("{path} has no {name} column"))
}

pub fn run(p: SubLibraryParams) -> Result<SubLibraryStats> {
    let t0 = Instant::now();
    let pt = TableFile::open(p.precursors)?;
    let n = pt.nrows;
    if n == 0 {
        bail!("{}: empty library", p.precursors);
    }

    // Pass 1: the pair key per row, and the row-aligned id invariant the fragment index
    // depends on (`index.rs`). Under pair-linking also which labels the library holds.
    // Without pair-linking nothing reads the pair key, so neither the column nor its
    // per-precursor vector (812 MB on a 203M-precursor library) is taken.
    let mut pair: Vec<u32> = Vec::with_capacity(if p.pair_linked { n } else { 0 });
    let (mut has_target, mut has_decoy) = (false, false);
    // The rows of each input batch: pass 2 writes one batch per input batch.
    let mut batch_rows: Vec<usize> = Vec::with_capacity(n / BATCH_ROWS + 1);
    {
        let cols: &[&str] = if p.pair_linked {
            &["candidate_id", "peptidoform_id", "label"]
        } else {
            &["candidate_id"]
        };
        let reader = pt.batches(Some(cols), BATCH_ROWS)?;
        let schema = reader.schema();
        let cid_ix = column_index(&schema, "candidate_id", p.precursors)?;
        let (pf_ix, label_ix) = if p.pair_linked {
            (
                Some(column_index(&schema, "peptidoform_id", p.precursors)?),
                Some(column_index(&schema, "label", p.precursors)?),
            )
        } else {
            (None, None)
        };
        let mut row = 0usize;
        for b in reader {
            let b = b?;
            batch_rows.push(b.num_rows());
            let cid = ids_of(&b, cid_ix, p.precursors)?;
            if let Some(ix) = label_ix {
                let label = b
                    .column(ix)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| anyhow!("{}: label is not utf8", p.precursors))?;
                for i in 0..label.len() {
                    match label.value(i) {
                        "decoy" => has_decoy = true,
                        _ => has_target = true,
                    }
                }
            }
            for i in 0..b.num_rows() {
                if cid.value(i) as usize != row + i {
                    bail!(
                        "{}: candidate_id must be the row index 0..n-1; row {} carries {}",
                        p.precursors,
                        row + i,
                        cid.value(i)
                    );
                }
            }
            row += b.num_rows();
            if let Some(ix) = pf_ix {
                pair.extend_from_slice(ids_of(&b, ix, p.precursors)?.values());
            }
        }
    }

    // The survivors, and the keep decision unioned over the pair key.
    let surv = TableFile::open(p.survivors)?.u32("candidate_id")?;
    let n_surv = surv.len() as u64;
    let mut keep: Vec<bool> = vec![false; n];
    if p.pair_linked {
        let max_pair = pair.iter().copied().max().unwrap_or(0) as usize;
        let mut group_kept = vec![false; max_pair + 1];
        // A native-digest library gives each decoy its own `peptidoform_id`, so no id repeats
        // and the union would keep the listed rows alone: an unpaired population.
        let repeats = pair
            .iter()
            .any(|&g| std::mem::replace(&mut group_kept[g as usize], true));
        if has_target && has_decoy && !repeats {
            bail!(
                "{}: no peptidoform_id is shared by two precursors, so a target and its decoy \
                 cannot be kept together by it (a FASTA-built library gives each decoy its own \
                 id). Pass --no-pair-link with a survivor list that already holds both members \
                 of every pair, or let run-experiment's second pass build the sub-library, \
                 which pairs on the base peptide and charge",
                p.precursors
            );
        }
        group_kept.fill(false);
        for &c in &surv {
            let c = c as usize;
            if c >= n {
                bail!(
                    "{}: candidate_id {c} is outside the library's 0..{n}",
                    p.survivors
                );
            }
            group_kept[pair[c] as usize] = true;
        }
        for (i, k) in keep.iter_mut().enumerate() {
            *k = group_kept[pair[i] as usize];
        }
    } else {
        for &c in &surv {
            let c = c as usize;
            if c >= n {
                bail!(
                    "{}: candidate_id {c} is outside the library's 0..{n}",
                    p.survivors
                );
            }
            keep[c] = true;
        }
    }
    drop(pair);

    // Old id -> new id, ascending, so the output keeps the library's m/z order.
    let mut new_id: Vec<u32> = vec![DROPPED; n];
    let mut n_keep: u32 = 0;
    for (i, &k) in keep.iter().enumerate() {
        if k {
            new_id[i] = n_keep;
            n_keep += 1;
        }
    }
    if n_keep == 0 {
        bail!("sub-library: the survivor set keeps no precursor");
    }

    // Pass 2: the kept precursor rows, renumbered. Selective under the rule of pass 3 below:
    // when few rows are kept and they fall into few runs, only their pages are decoded.
    let runs = if (n_keep as usize).saturating_mul(4) <= n {
        kept_runs(&keep).filter(|r| r.len() <= (n / 64).max(64))
    } else {
        None
    };
    let (rows_out, targets, decoys) =
        write_precursors(&pt, &p, &keep, &new_id, &batch_rows, runs.as_deref())?;
    drop(keep);

    // Pass 3: the fragment rows of those candidates, ids remapped. Row order is preserved,
    // so a table sorted by `candidate_id` stays sorted.
    //
    // Selective when few rows are kept, which is the case this stage exists for (a second
    // pass keeps 42,684 of 203.5M precursors on the immunopeptidomics library): the
    // `candidate_id` column is read first, and every other column is decoded only for the
    // kept rows, through a row selection with the offset index, so the pages that hold no
    // kept row are skipped rather than decompressed, decoded and filtered away. The kept
    // rows are then written in exactly the batches the full pass wrote -- one per input
    // batch of `BATCH_ROWS` rows that kept anything, of the same length -- so the output
    // file is the same bytes. A table that keeps many rows, or whose kept rows are
    // scattered into too many runs (an unsorted table), takes the full pass.
    let ft = TableFile::open(p.fragments)?;
    let selective_plan = if (n_keep as usize).saturating_mul(4) <= n {
        plan_kept_rows(&ft, p.fragments, &new_id, n)?
    } else {
        None
    };
    let write = |out: &str, ov: Option<&HashMap<u32, Vec<f32>>>| match &selective_plan {
        Some(plan) => write_selected_fragments(&ft, p.fragments, out, &new_id, plan, ov),
        None => write_all_fragments(&ft, p.fragments, out, &new_id, n, ov),
    };
    let frag_rows = write(p.out_fragments, p.frag_intensity_overrides)?;
    if let Some(out) = p.out_fragments_predicted {
        write(out, None)?;
    }
    if frag_rows == 0 {
        warn!(
            fragments = %p.fragments,
            "sub-library: no fragment row belongs to a kept candidate; the search will find nothing"
        );
    }

    let stats = SubLibraryStats {
        library_precursors: n as u64,
        survivors: n_surv,
        precursors: rows_out,
        fragments: frag_rows,
        targets,
        decoys,
    };
    info!(
        library_precursors = stats.library_precursors,
        survivors = stats.survivors,
        precursors = stats.precursors,
        fragments = stats.fragments,
        targets = stats.targets,
        decoys = stats.decoys,
        pair_linked = p.pair_linked,
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "sub-library: done"
    );
    Ok(stats)
}

/// `keep` as `(rows, keep)` runs, or `None` when every row is kept.
fn kept_runs(keep: &[bool]) -> Option<Vec<(usize, bool)>> {
    let mut runs: Vec<(usize, bool)> = Vec::new();
    for &k in keep {
        match runs.last_mut() {
            Some(last) if last.1 == k => last.0 += 1,
            _ => runs.push((1, k)),
        }
    }
    (!runs.iter().all(|r| r.1)).then_some(runs)
}

/// Pass 2: the kept precursor rows of `pt`, renumbered and with the overrides applied, one
/// output batch per input batch (`batch_rows`, as pass 1 read them) that keeps a row.
/// Returns the rows, targets and decoys written.
///
/// With `runs` (the keep decision as a row selection) only the kept rows are decoded, and
/// re-cut into the batches the full pass writes, so the file is the same bytes; without,
/// every batch is decoded whole and filtered.
fn write_precursors(
    pt: &TableFile,
    p: &SubLibraryParams,
    keep: &[bool],
    new_id: &[u32],
    batch_rows: &[usize],
    runs: Option<&[(usize, bool)]>,
) -> Result<(u64, u64, u64)> {
    let (mut targets, mut decoys) = (0u64, 0u64);
    let mut rows_out = 0u64;
    let reader = match runs {
        Some(runs) => pt.batches_selected(None, BATCH_ROWS, runs)?,
        None => pt.batches(None, BATCH_ROWS)?,
    };
    let schema = reader.schema();
    let cid_ix = column_index(&schema, "candidate_id", p.precursors)?;
    let label_ix = column_index(&schema, "label", p.precursors)?;
    let irt_ix = match p.overrides {
        Some(_) => Some(column_index(&schema, "predicted_irt", p.precursors)?),
        None => None,
    };
    // `predicted_im` is rewritten only when an override carries a 1/K0. A library
    // without the column keeps its schema: the 1/K0 is then dropped, with a warning,
    // because adding the column would turn on a 1/K0 window the first pass never had.
    let wants_im = p
        .overrides
        .is_some_and(|m| m.values().any(|o| o.im.is_some()));
    let im_ix = if wants_im {
        let ix = schema.index_of("predicted_im").ok();
        if ix.is_none() {
            warn!(
                precursors = p.precursors,
                "sub-library: the overrides carry a 1/K0 but the library has no \
                 predicted_im column; the 1/K0 is not written"
            );
        }
        ix
    } else {
        None
    };
    let mut w = BatchWriter::with_row_group_rows(p.out_precursors, schema.clone(), ROW_GROUP_ROWS)?;
    let mut chunks = KeptChunks::new(reader, p.precursors);
    let mut first_row = 0usize;
    for &rows in batch_rows {
        let span = first_row..first_row + rows;
        first_row += rows;
        // The original ids of the kept rows, in order: the row index is the id.
        let kept_old: Vec<u32> = span.filter(|&i| keep[i]).map(|i| i as u32).collect();
        let kept = if runs.is_some() {
            if kept_old.is_empty() {
                continue;
            }
            chunks.next_chunk(kept_old.len())?
        } else {
            let b = chunks.next_batch()?;
            if kept_old.is_empty() {
                continue;
            }
            let lo = first_row - rows;
            filter_record_batch(&b, &BooleanArray::from(keep[lo..first_row].to_vec()))?
        };
        let mapped: Vec<u32> = kept_old.iter().map(|&c| new_id[c as usize]).collect();
        let label = kept
            .column(label_ix)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| anyhow!("{}: label is not utf8", p.precursors))?;
        for i in 0..kept.num_rows() {
            if label.value(i) == "decoy" {
                decoys += 1;
            } else {
                targets += 1;
            }
        }
        let mut cols = kept.columns().to_vec();
        cols[cid_ix] = Arc::new(UInt32Array::from(mapped));
        if let (Some(map), Some(ix)) = (p.overrides, irt_ix) {
            let value = |i: usize| map.get(&kept_old[i]).map(|o| f64::from(o.irt));
            cols[ix] = override_float(&cols[ix], value, "predicted_irt", p.precursors)?;
        }
        if let (Some(map), Some(ix)) = (p.overrides, im_ix) {
            let value = |i: usize| map.get(&kept_old[i]).and_then(|o| o.im);
            cols[ix] = override_float(&cols[ix], value, "predicted_im", p.precursors)?;
        }
        let out = RecordBatch::try_new(schema.clone(), cols)
            .with_context(|| format!("rebuilding a batch of {}", p.precursors))?;
        rows_out += out.num_rows() as u64;
        w.write(&out)?;
    }
    chunks.finish()?;
    w.close()?;
    Ok((rows_out, targets, decoys))
}

/// The rows of a reader handed out in chunks of the caller's sizes, across decoded batches
/// where a chunk straddles one: how a selected read is re-cut into the full pass's batches.
struct KeptChunks<'a> {
    reader: mumdia_io::table::BatchReader,
    schema: Arc<arrow::datatypes::Schema>,
    cur: Option<RecordBatch>,
    off: usize,
    path: &'a str,
}

impl<'a> KeptChunks<'a> {
    fn new(reader: mumdia_io::table::BatchReader, path: &'a str) -> KeptChunks<'a> {
        KeptChunks {
            schema: reader.schema(),
            reader,
            cur: None,
            off: 0,
            path,
        }
    }

    fn changed(&self) -> anyhow::Error {
        anyhow!("{} changed while it was being read", self.path)
    }

    /// The next decoded batch, whole (a reader that is not re-cut).
    fn next_batch(&mut self) -> Result<RecordBatch> {
        match self.reader.next() {
            Some(b) => b,
            None => Err(self.changed()),
        }
    }

    /// The next `k` rows.
    fn next_chunk(&mut self, k: usize) -> Result<RecordBatch> {
        let mut parts: Vec<RecordBatch> = Vec::new();
        let mut need = k;
        while need > 0 {
            let avail = self.cur.as_ref().map_or(0, |b| b.num_rows() - self.off);
            if avail == 0 {
                self.cur = Some(self.next_batch()?);
                self.off = 0;
                continue;
            }
            let take = need.min(avail);
            let cur = self.cur.as_ref().expect("a batch is current");
            parts.push(cur.slice(self.off, take));
            self.off += take;
            need -= take;
        }
        Ok(if parts.len() == 1 {
            parts.pop().expect("one part")
        } else {
            arrow::compute::concat_batches(&self.schema, &parts)?
        })
    }

    /// Every row was handed out.
    fn finish(mut self) -> Result<()> {
        let leftover = self.cur.as_ref().map_or(0, |b| b.num_rows() - self.off);
        if leftover > 0 || self.reader.next().is_some() {
            return Err(self.changed());
        }
        Ok(())
    }
}

/// `col` (one float column of the kept rows, f32 or f64, named `name`) with `value(i)` for
/// every row i that has one; the others keep their value or null. An f32 column takes the
/// value narrowed to f32, which is exact for an iRT that was an f32 to begin with.
fn override_float(
    col: &ArrayRef,
    value: impl Fn(usize) -> Option<f64>,
    name: &str,
    path: &str,
) -> Result<ArrayRef> {
    Ok(match col.data_type() {
        DataType::Float32 => {
            let a = col.as_any().downcast_ref::<Float32Array>().expect("f32");
            Arc::new(Float32Array::from_iter((0..a.len()).map(|i| {
                value(i)
                    .map(|v| v as f32)
                    .or_else(|| a.is_valid(i).then(|| a.value(i)))
            })))
        }
        DataType::Float64 => {
            let a = col.as_any().downcast_ref::<Float64Array>().expect("f64");
            Arc::new(Float64Array::from_iter(
                (0..a.len()).map(|i| value(i).or_else(|| a.is_valid(i).then(|| a.value(i)))),
            ))
        }
        other => bail!("{path}: {name} is {other:?}, not a float column"),
    })
}

/// Which fragment rows pass 3 keeps, planned from `candidate_id` alone: `(rows, keep)` runs
/// over the whole table, and the kept-row count of every `BATCH_ROWS`-row input batch,
/// which is the length of each batch the full pass writes.
struct KeptRows {
    runs: Vec<(usize, bool)>,
    per_batch: Vec<usize>,
}

/// Plan the selective pass 3 from the `candidate_id` column, with the full pass's checks
/// and messages in its order. `None` when the kept rows fall into so many runs that the
/// selection would cost more than it saves (more than one run per 64 rows), which is an
/// unsorted table; the caller then takes the full pass, which repeats the checks.
fn plan_kept_rows(
    ft: &TableFile,
    fragments: &str,
    new_id: &[u32],
    n: usize,
) -> Result<Option<KeptRows>> {
    let limit = (ft.nrows / 64).max(64);
    let mut runs: Vec<(usize, bool)> = Vec::new();
    // The reader fills its batches across row groups, so input batch `i` is rows
    // `i * BATCH_ROWS..`, whichever row group they sit in.
    let mut per_batch: Vec<usize> = vec![0; ft.nrows.div_ceil(BATCH_ROWS)];
    // Row groups whose `candidate_id` statistics hold no kept id (and no id outside the
    // library, which the scan refuses) are one dropped run, from the footer alone; the
    // stretches between them are scanned. Statistics describe the non-null ids, so a null
    // in a skipped group is not refused here: its row is dropped either way.
    let stats = ft.row_group_stats("candidate_id").unwrap_or_default();
    let usable = stats.len() > 1 && stats.iter().map(|s| s.rows).sum::<usize>() == ft.nrows;
    // (first row, rows, scanned) stretches covering the table.
    let mut stretches: Vec<(usize, usize, bool)> = Vec::new();
    if usable {
        let kept_ids: Vec<u32> = (0..n as u32)
            .filter(|&c| new_id[c as usize] != DROPPED)
            .collect();
        let holds_kept = |lo: f64, hi: f64| {
            let i = kept_ids.partition_point(|&c| f64::from(c) < lo);
            kept_ids.get(i).is_some_and(|&c| f64::from(c) <= hi)
        };
        let mut first = 0usize;
        for s in &stats {
            let skip = matches!((s.min, s.max), (Some(lo), Some(hi))
                if lo >= 0.0 && hi < n as f64 && !holds_kept(lo, hi));
            match stretches.last_mut() {
                Some(last) if last.2 != skip => last.1 += s.rows,
                _ => stretches.push((first, s.rows, !skip)),
            }
            first += s.rows;
        }
    } else {
        stretches.push((0, ft.nrows, true));
    }
    let mut row = 0usize;
    let push = |runs: &mut Vec<(usize, bool)>, rows: usize, keep: bool| match runs.last_mut() {
        Some(last) if last.1 == keep => last.0 += rows,
        _ => runs.push((rows, keep)),
    };
    for (first, rows, scanned) in stretches {
        if !scanned {
            push(&mut runs, rows, false);
            row += rows;
            continue;
        }
        let span;
        let tf = if rows == ft.nrows {
            ft
        } else {
            span = ft.span(first, rows)?;
            &span
        };
        let reader = tf.batches(Some(&["candidate_id"]), BATCH_ROWS)?;
        let cid_ix = column_index(&reader.schema(), "candidate_id", fragments)?;
        for b in reader {
            let b = b?;
            let cid = ids_of(&b, cid_ix, fragments)?;
            for &c in cid.values().iter() {
                let c = c as usize;
                if c >= n {
                    bail!(
                        "{fragments}: fragment row references candidate_id {c}, outside the library's 0..{n}"
                    );
                }
                let keep = new_id[c] != DROPPED;
                per_batch[row / BATCH_ROWS] += usize::from(keep);
                push(&mut runs, 1, keep);
                row += 1;
            }
            if runs.len() > limit {
                return Ok(None);
            }
        }
    }
    Ok(Some(KeptRows { runs, per_batch }))
}

/// Apply per-candidate `predicted_intensity` overrides indexed in original candidate row order.
fn apply_frag_intensity_overrides(
    orig_cids: &[u32],
    col: &ArrayRef,
    path: &str,
    overrides: &HashMap<u32, Vec<f32>>,
    frag_pos: &mut HashMap<u32, usize>,
) -> Result<ArrayRef> {
    let mut vals: Vec<Option<f64>> = Vec::with_capacity(orig_cids.len());
    for &orig in orig_cids {
        if let Some(v) = overrides.get(&orig) {
            let pos_slot = frag_pos.entry(orig).or_insert(0);
            let pos = *pos_slot;
            *pos_slot += 1;
            if pos >= v.len() {
                bail!(
                    "{path}: candidate_id {orig} has fragment index {pos} >= override length {}",
                    v.len()
                );
            }
            vals.push(Some(f64::from(v[pos])));
        } else {
            vals.push(None);
        }
    }
    override_float(col, |i| vals[i], "predicted_intensity", path)
}

/// Pass 3 over the kept rows only ([`plan_kept_rows`]); returns the fragment rows written.
fn write_selected_fragments(
    ft: &TableFile,
    fragments: &str,
    out: &str,
    new_id: &[u32],
    plan: &KeptRows,
    frag_overrides: Option<&HashMap<u32, Vec<f32>>>,
) -> Result<u64> {
    let reader = ft.batches_selected(None, BATCH_ROWS, &plan.runs)?;
    let schema = reader.schema();
    let cid_ix = column_index(&schema, "candidate_id", fragments)?;
    let int_ix = frag_overrides
        .map(|_| column_index(&schema, "predicted_intensity", fragments))
        .transpose()?;
    let mut frag_pos: HashMap<u32, usize> = HashMap::new();
    let mut w = BatchWriter::with_row_group_rows(out, schema.clone(), ROW_GROUP_ROWS)?;
    let mut frag_rows = 0u64;
    let mut chunks = KeptChunks::new(reader, fragments);
    for &k in &plan.per_batch {
        if k == 0 {
            continue;
        }
        // The next `k` kept rows, across decoded batches if they straddle one.
        let chunk = chunks.next_chunk(k)?;
        let cid = ids_of(&chunk, cid_ix, fragments)?;
        let orig_cids: Vec<u32> = if frag_overrides.is_some() {
            (0..chunk.num_rows()).map(|i| cid.value(i)).collect()
        } else {
            Vec::new()
        };
        let mapped: Vec<u32> = (0..chunk.num_rows())
            .map(|i| new_id[cid.value(i) as usize])
            .collect();
        if mapped.contains(&DROPPED) {
            return Err(chunks.changed());
        }
        let mut cols = chunk.columns().to_vec();
        cols[cid_ix] = Arc::new(UInt32Array::from(mapped));
        if let (Some(ov), Some(ix)) = (frag_overrides, int_ix) {
            cols[ix] = apply_frag_intensity_overrides(
                &orig_cids,
                &cols[ix],
                fragments,
                ov,
                &mut frag_pos,
            )?;
        }
        let batch = RecordBatch::try_new(schema.clone(), cols)
            .with_context(|| format!("rebuilding a batch of {fragments}"))?;
        frag_rows += batch.num_rows() as u64;
        w.write(&batch)?;
    }
    chunks.finish()?;
    w.close()?;
    Ok(frag_rows)
}

/// Pass 3 over every row: each input batch decoded whole and filtered to its kept rows;
/// returns the fragment rows written.
fn write_all_fragments(
    ft: &TableFile,
    fragments: &str,
    out: &str,
    new_id: &[u32],
    n: usize,
    frag_overrides: Option<&HashMap<u32, Vec<f32>>>,
) -> Result<u64> {
    let mut frag_rows = 0u64;
    let reader = ft.batches(None, BATCH_ROWS)?;
    let schema = reader.schema();
    let cid_ix = column_index(&schema, "candidate_id", fragments)?;
    let int_ix = frag_overrides
        .map(|_| column_index(&schema, "predicted_intensity", fragments))
        .transpose()?;
    let mut frag_pos: HashMap<u32, usize> = HashMap::new();
    let mut w = BatchWriter::with_row_group_rows(out, schema.clone(), ROW_GROUP_ROWS)?;
    for b in reader {
        let b = b?;
        let cid = ids_of(&b, cid_ix, fragments)?;
        let mut mask = Vec::with_capacity(b.num_rows());
        let mut mapped = Vec::with_capacity(b.num_rows());
        let mut orig_cids = Vec::with_capacity(if frag_overrides.is_some() {
            b.num_rows()
        } else {
            0
        });
        for i in 0..b.num_rows() {
            let c = cid.value(i) as usize;
            if c >= n {
                bail!(
                    "{fragments}: fragment row references candidate_id {c}, outside the library's 0..{n}"
                );
            }
            let m = new_id[c];
            mask.push(m != DROPPED);
            if m != DROPPED {
                mapped.push(m);
                if frag_overrides.is_some() {
                    orig_cids.push(c as u32);
                }
            }
        }
        if mapped.is_empty() {
            continue;
        }
        let kept = filter_record_batch(&b, &BooleanArray::from(mask))?;
        let mut cols = kept.columns().to_vec();
        cols[cid_ix] = Arc::new(UInt32Array::from(mapped));
        if let (Some(ov), Some(ix)) = (frag_overrides, int_ix) {
            cols[ix] = apply_frag_intensity_overrides(
                &orig_cids,
                &cols[ix],
                fragments,
                ov,
                &mut frag_pos,
            )?;
        }
        let batch = RecordBatch::try_new(schema.clone(), cols)
            .with_context(|| format!("rebuilding a batch of {fragments}"))?;
        frag_rows += batch.num_rows() as u64;
        w.write(&batch)?;
    }
    w.close()?;
    Ok(frag_rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_io::table::{write_table, Col};

    /// Six precursors: three peptidoforms, each a target and its decoy sharing
    /// `peptidoform_id`, with two fragments each.
    fn lib(dir: &std::path::Path) -> (String, String) {
        lib_with(dir, vec![0, 0, 1, 1, 2, 2])
    }

    /// [`lib`] with these `peptidoform_id`s.
    fn lib_with(dir: &std::path::Path, peptidoform_ids: Vec<u32>) -> (String, String) {
        let p = dir.join("prec.parquet").to_str().unwrap().to_string();
        let f = dir.join("frag.parquet").to_str().unwrap().to_string();
        write_table(
            &p,
            vec![
                Col::U32("candidate_id".into(), (0..6).collect()),
                Col::U32("peptidoform_id".into(), peptidoform_ids),
                Col::U32("base_peptide_id".into(), vec![0, 0, 1, 1, 2, 2]),
                Col::Str(
                    "peptidoform".into(),
                    ["A", "A", "B", "B", "C", "C"]
                        .iter()
                        .map(|s| s.to_string())
                        .collect(),
                ),
                Col::I32("charge".into(), vec![2; 6]),
                Col::F64(
                    "precursor_mz".into(),
                    vec![400.0, 400.0, 500.0, 500.0, 600.0, 600.0],
                ),
                Col::F32("predicted_irt".into(), vec![1.0; 6]),
                Col::Str(
                    "label".into(),
                    ["target", "decoy", "target", "decoy", "target", "decoy"]
                        .iter()
                        .map(|s| s.to_string())
                        .collect(),
                ),
                Col::Str("protein".into(), vec!["P".to_string(); 6]),
            ],
        )
        .unwrap();
        write_table(
            &f,
            vec![
                Col::U32(
                    "candidate_id".into(),
                    vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
                ),
                Col::F32(
                    "frag_mz".into(),
                    (0..12).map(|i| 100.0 + i as f32).collect(),
                ),
                Col::F32("predicted_intensity".into(), vec![0.5; 12]),
                Col::Str("frag_name".into(), vec!["y1".to_string(); 12]),
            ],
        )
        .unwrap();
        (p, f)
    }

    #[test]
    fn predicted_irt_is_overridden_by_original_id_for_the_kept_rows_that_have_a_value() {
        let dir = std::env::temp_dir().join(format!("mumdia_sublib_irt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (p, f) = lib(&dir);
        let s = dir.join("surv.parquet").to_str().unwrap().to_string();
        write_table(&s, vec![Col::U32("candidate_id".into(), vec![2, 3, 4, 5])]).unwrap();
        let op = dir.join("out_prec.parquet").to_str().unwrap().to_string();
        let of = dir.join("out_frag.parquet").to_str().unwrap().to_string();
        // Original ids 2 and 3 get a new value, 4 and 5 keep the library's 1.0; id 0 is not
        // kept, so its entry is ignored.
        let irt: HashMap<u32, LibOverride> = [(2, 250.0), (3, 250.0), (0, 9.0)]
            .into_iter()
            .map(|(c, irt)| (c, LibOverride { irt, im: None }))
            .collect();
        run(SubLibraryParams {
            precursors: &p,
            fragments: &f,
            survivors: &s,
            out_precursors: &op,
            out_fragments: &of,
            pair_linked: false,
            overrides: Some(&irt),
            frag_intensity_overrides: None,
            out_fragments_predicted: None,
        })
        .unwrap();
        let out = TableFile::open(&op).unwrap();
        assert_eq!(out.u32("candidate_id").unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(
            out.f32("predicted_irt").unwrap(),
            vec![250.0, 250.0, 1.0, 1.0]
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A 1/K0 override on a library without `predicted_im` writes no such column: the table
    /// keeps its schema and its retention-time overrides.
    #[test]
    fn an_im_override_without_the_column_keeps_the_schema() {
        let dir = std::env::temp_dir().join(format!("mumdia_sublib_im_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (p, f) = lib(&dir);
        let s = dir.join("surv.parquet").to_str().unwrap().to_string();
        write_table(&s, vec![Col::U32("candidate_id".into(), vec![2, 3])]).unwrap();
        let op = dir.join("out_prec.parquet").to_str().unwrap().to_string();
        let of = dir.join("out_frag.parquet").to_str().unwrap().to_string();
        let o = LibOverride {
            irt: 250.0,
            im: Some(0.9),
        };
        let map: HashMap<u32, LibOverride> = [(2, o), (3, o)].into_iter().collect();
        run(SubLibraryParams {
            precursors: &p,
            fragments: &f,
            survivors: &s,
            out_precursors: &op,
            out_fragments: &of,
            pair_linked: false,
            overrides: Some(&map),
            frag_intensity_overrides: None,
            out_fragments_predicted: None,
        })
        .unwrap();
        let out = TableFile::open(&op).unwrap();
        assert!(!out.has_column("predicted_im"));
        assert_eq!(
            mumdia_io::table::column_names(&op).unwrap(),
            mumdia_io::table::column_names(&p).unwrap()
        );
        assert_eq!(out.f32("predicted_irt").unwrap(), vec![250.0, 250.0]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_sub_library_is_renumbered_pair_linked_and_its_fragments_follow() {
        let dir = std::env::temp_dir().join(format!("mumdia_sublib_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (p, f) = lib(&dir);
        // One survivor from pair 0 (the target) and one from pair 2 (the decoy): both whole
        // pairs must come through, pair 1 must not.
        let s = dir.join("surv.parquet").to_str().unwrap().to_string();
        write_table(&s, vec![Col::U32("candidate_id".into(), vec![0, 5])]).unwrap();
        let op = dir.join("out_prec.parquet").to_str().unwrap().to_string();
        let of = dir.join("out_frag.parquet").to_str().unwrap().to_string();
        let st = run(SubLibraryParams {
            precursors: &p,
            fragments: &f,
            survivors: &s,
            out_precursors: &op,
            out_fragments: &of,
            pair_linked: true,
            overrides: None,
            frag_intensity_overrides: None,
            out_fragments_predicted: None,
        })
        .unwrap();
        assert_eq!(st.precursors, 4, "both members of pairs 0 and 2");
        assert_eq!((st.targets, st.decoys), (2, 2), "pairing intact");
        assert_eq!(st.fragments, 8);
        let out = TableFile::open(&op).unwrap();
        assert_eq!(out.u32("candidate_id").unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(
            out.f64("precursor_mz").unwrap(),
            vec![400.0, 400.0, 600.0, 600.0],
            "library m/z order preserved"
        );
        let fo = TableFile::open(&of).unwrap();
        assert_eq!(
            fo.u32("candidate_id").unwrap(),
            vec![0, 0, 1, 1, 2, 2, 3, 3],
            "fragments remapped onto the new ids, order preserved"
        );
        assert_eq!(
            fo.f32("frag_mz").unwrap(),
            vec![100.0, 101.0, 102.0, 103.0, 108.0, 109.0, 110.0, 111.0],
            "pair 1's fragments dropped, the others' kept verbatim"
        );

        // Without pair linking the listed candidates are kept as given.
        let op2 = dir.join("out_prec2.parquet").to_str().unwrap().to_string();
        let of2 = dir.join("out_frag2.parquet").to_str().unwrap().to_string();
        let st2 = run(SubLibraryParams {
            precursors: &p,
            fragments: &f,
            survivors: &s,
            out_precursors: &op2,
            out_fragments: &of2,
            pair_linked: false,
            overrides: None,
            frag_intensity_overrides: None,
            out_fragments_predicted: None,
        })
        .unwrap();
        assert_eq!(st2.precursors, 2);
        assert_eq!((st2.targets, st2.decoys), (1, 1));
        assert_eq!(
            TableFile::open(&of2).unwrap().u32("candidate_id").unwrap(),
            vec![0, 0, 1, 1]
        );
    }

    /// A FASTA-built library gives each decoy its own `peptidoform_id`, so pair-linking on it
    /// would keep the listed rows alone; it is refused, and `--no-pair-link` still runs.
    #[test]
    fn pair_linking_refuses_a_library_whose_decoys_have_their_own_ids() {
        let dir =
            std::env::temp_dir().join(format!("mumdia_sublib_unpaired_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (p, f) = lib_with(&dir, (0..6).collect());
        let s = dir.join("surv.parquet").to_str().unwrap().to_string();
        write_table(&s, vec![Col::U32("candidate_id".into(), vec![0, 2])]).unwrap();
        let op = dir.join("out_prec.parquet").to_str().unwrap().to_string();
        let of = dir.join("out_frag.parquet").to_str().unwrap().to_string();
        let params = |pair_linked| SubLibraryParams {
            precursors: &p,
            fragments: &f,
            survivors: &s,
            out_precursors: &op,
            out_fragments: &of,
            pair_linked,
            overrides: None,
            frag_intensity_overrides: None,
            out_fragments_predicted: None,
        };
        let err = run(params(true)).unwrap_err().to_string();
        assert!(err.contains("no peptidoform_id is shared"), "{err}");
        assert!(!std::path::Path::new(&op).exists(), "nothing written");
        let st = run(params(false)).unwrap();
        assert_eq!((st.targets, st.decoys), (2, 0));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A fragment table of `n_rows` rows over `n_cand` candidates (ascending, or shuffled
    /// in blocks), written in `row_group`-row groups that do not line up with the pass's
    /// `BATCH_ROWS` batches, with a string column so the rebuilt batches carry offsets.
    fn big_fragments(path: &str, n_cand: u32, n_rows: usize, row_group: usize, shuffled: bool) {
        let mut cid: Vec<u32> = (0..n_rows)
            .map(|i| (i as u64 * n_cand as u64 / n_rows as u64) as u32)
            .collect();
        if shuffled {
            let mut state = 0x2545_f491_u64;
            for i in (1..cid.len()).rev() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                cid.swap(i, (state >> 33) as usize % (i + 1));
            }
        }
        let mut w = mumdia_io::table::TableWriter::new(path).with_row_group_rows(row_group);
        w.write_cols(vec![
            Col::U32("candidate_id".into(), cid),
            Col::F32(
                "frag_mz".into(),
                (0..n_rows)
                    .map(|i| 100.0 + (i % 997) as f32 * 0.5)
                    .collect(),
            ),
            Col::F32(
                "predicted_intensity".into(),
                (0..n_rows).map(|i| (i % 13) as f32).collect(),
            ),
            Col::Str(
                "frag_name".into(),
                (0..n_rows).map(|i| format!("y{}", i % 17)).collect(),
            ),
        ])
        .unwrap();
        w.close().unwrap();
    }

    /// The selective pass 3 (read `candidate_id`, decode the rest only where a row is kept,
    /// rewrite in the full pass's batches) writes the full pass's file, byte for byte, on a
    /// multi-row-group table whose groups straddle the input batches; an unsorted table
    /// falls back; a broken id is refused with the full pass's message.
    #[test]
    fn the_selective_fragment_pass_writes_the_full_pass_bytes() {
        let dir = std::env::temp_dir().join(format!("mumdia_sublib_sel_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = |t: &str| dir.join(t).to_str().unwrap().to_string();
        let n = 40_000usize;
        let f = path("frag_big.parquet");
        big_fragments(&f, n as u32, 300_000, 50_000, false);
        // Keep a scattered 3% of the candidates, in runs of one and of several.
        let mut new_id = vec![DROPPED; n];
        let mut next = 0u32;
        for (c, id) in new_id.iter_mut().enumerate() {
            if c % 37 == 0 || (c % 1_000) < 3 {
                *id = next;
                next += 1;
            }
        }
        let ft = TableFile::open(&f).unwrap();
        let plan = plan_kept_rows(&ft, &f, &new_id, n)
            .unwrap()
            .expect("a sorted table plans");
        assert!(
            plan.per_batch.len() > 3,
            "the fixture must span several input batches"
        );
        let (a, b) = (path("sel.parquet"), path("all.parquet"));
        let ra = write_selected_fragments(&ft, &f, &a, &new_id, &plan, None).unwrap();
        let rb = write_all_fragments(&ft, &f, &b, &new_id, n, None).unwrap();
        assert_eq!(ra, rb);
        assert!(ra > 0);
        assert_eq!(
            std::fs::read(&a).unwrap(),
            std::fs::read(&b).unwrap(),
            "the selective pass wrote other bytes than the full pass"
        );

        // A few clustered survivors: most row groups hold none and are planned from the
        // footer alone, and the file is still the full pass's.
        let mut few = vec![DROPPED; n];
        for (i, c) in [100usize, 101, 102, 30_000, 30_001].into_iter().enumerate() {
            few[c] = i as u32;
        }
        let plan = plan_kept_rows(&ft, &f, &few, n)
            .unwrap()
            .expect("a sorted table plans");
        assert_eq!(plan.runs.iter().map(|r| r.0).sum::<usize>(), ft.nrows);
        assert_eq!(
            plan.runs.len(),
            5,
            "two kept runs between three dropped ones"
        );
        let (a, b) = (path("sel_few.parquet"), path("all_few.parquet"));
        let ra = write_selected_fragments(&ft, &f, &a, &few, &plan, None).unwrap();
        assert_eq!(ra, write_all_fragments(&ft, &f, &b, &few, n, None).unwrap());
        assert!(ra > 0);
        assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());

        // An unsorted table's kept rows are scattered into too many runs: no plan.
        let g = path("frag_shuffled.parquet");
        big_fragments(&g, n as u32, 300_000, 50_000, true);
        let gt = TableFile::open(&g).unwrap();
        assert!(plan_kept_rows(&gt, &g, &new_id, n).unwrap().is_none());

        // A broken id: the plan refuses it with the full pass's message.
        let e = path("frag_bad.parquet");
        write_table(
            &e,
            vec![
                Col::U32("candidate_id".into(), vec![0, 1, 99]),
                Col::F32("frag_mz".into(), vec![1.0, 2.0, 3.0]),
            ],
        )
        .unwrap();
        let et = TableFile::open(&e).unwrap();
        let small = vec![0u32, DROPPED];
        let e1 = plan_kept_rows(&et, &e, &small, 2)
            .err()
            .unwrap()
            .to_string();
        let e2 = write_all_fragments(&et, &e, &path("bad_out.parquet"), &small, 2, None)
            .err()
            .unwrap()
            .to_string();
        assert_eq!(e1, e2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The selective pass 2 writes the full pass's precursor table, byte for byte, overrides
    /// included, on a table whose row groups straddle the input batches; and `run` without
    /// pair-linking needs no `peptidoform_id`.
    #[test]
    fn the_selective_precursor_pass_writes_the_full_pass_bytes() {
        let dir = std::env::temp_dir().join(format!("mumdia_sublib_psel_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = |t: &str| dir.join(t).to_str().unwrap().to_string();
        let n = 150_000usize;
        let p = path("prec_big.parquet");
        let mut w = mumdia_io::table::TableWriter::new(&p).with_row_group_rows(50_000);
        w.write_cols(vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::Str(
                "peptidoform".into(),
                (0..n).map(|i| format!("PEP{}", i % 4_001)).collect(),
            ),
            Col::F32(
                "predicted_irt".into(),
                (0..n).map(|i| (i % 911) as f32).collect(),
            ),
            Col::Str(
                "label".into(),
                (0..n)
                    .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
                    .collect(),
            ),
        ])
        .unwrap();
        w.close().unwrap();
        let f = path("frag.parquet");
        write_table(
            &f,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::F32("frag_mz".into(), vec![100.0; n]),
            ],
        )
        .unwrap();
        let surv: Vec<u32> = (0..n as u32)
            .filter(|c| c % 197 == 0 || (c % 10_000) < 4)
            .collect();
        let s = path("surv.parquet");
        write_table(&s, vec![Col::U32("candidate_id".into(), surv.clone())]).unwrap();
        let irt: HashMap<u32, LibOverride> = surv
            .iter()
            .step_by(3)
            .map(|&c| (c, LibOverride { irt: 7.5, im: None }))
            .collect();
        let mut keep = vec![false; n];
        let mut new_id = vec![DROPPED; n];
        for (i, &c) in surv.iter().enumerate() {
            keep[c as usize] = true;
            new_id[c as usize] = i as u32;
        }
        let pt = TableFile::open(&p).unwrap();
        let batch_rows: Vec<usize> = pt
            .batches(Some(&["candidate_id"]), BATCH_ROWS)
            .unwrap()
            .map(|b| b.unwrap().num_rows())
            .collect();
        assert!(batch_rows.len() > 2);
        let (a, b, c) = (
            path("sel.parquet"),
            path("all.parquet"),
            path("run.parquet"),
        );
        let of = path("run_frag.parquet");
        let params = |out| SubLibraryParams {
            precursors: &p,
            fragments: &f,
            survivors: &s,
            out_precursors: out,
            out_fragments: &of,
            pair_linked: false,
            overrides: Some(&irt),
            frag_intensity_overrides: None,
            out_fragments_predicted: None,
        };
        let runs = kept_runs(&keep).unwrap();
        assert!(
            runs.len() <= n / 64,
            "the stage must take the selective pass"
        );
        let ra = write_precursors(&pt, &params(&a), &keep, &new_id, &batch_rows, Some(&runs));
        let rb = write_precursors(&pt, &params(&b), &keep, &new_id, &batch_rows, None);
        assert_eq!(ra.unwrap(), rb.unwrap());
        assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
        // The whole stage, which takes the selective pass here, writes the same table.
        let st = run(params(&c)).unwrap();
        assert_eq!(st.precursors, surv.len() as u64);
        assert_eq!(std::fs::read(&c).unwrap(), std::fs::read(&b).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_library_whose_ids_are_not_row_aligned_is_refused() {
        let dir = std::env::temp_dir().join(format!("mumdia_sublib_bad_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (p, f) = lib(&dir);
        let bad = dir.join("bad_prec.parquet").to_str().unwrap().to_string();
        let t = TableFile::open(&p).unwrap();
        write_table(
            &bad,
            vec![
                Col::U32("candidate_id".into(), vec![0, 1, 2, 3, 4, 9]),
                Col::U32("peptidoform_id".into(), t.u32("peptidoform_id").unwrap()),
                Col::Str("label".into(), t.str("label").unwrap()),
            ],
        )
        .unwrap();
        let s = dir.join("surv2.parquet").to_str().unwrap().to_string();
        write_table(&s, vec![Col::U32("candidate_id".into(), vec![0])]).unwrap();
        let err = run(SubLibraryParams {
            precursors: &bad,
            fragments: &f,
            survivors: &s,
            out_precursors: dir.join("o.parquet").to_str().unwrap(),
            out_fragments: dir.join("of.parquet").to_str().unwrap(),
            pair_linked: true,
            overrides: None,
            frag_intensity_overrides: None,
            out_fragments_predicted: None,
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("row index"), "{err}");
    }

    #[test]
    fn frag_intensity_overrides_update_selected_and_all_fragment_paths() {
        let dir =
            std::env::temp_dir().join(format!("mumdia_sublib_frag_ov_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = |t: &str| dir.join(t).to_str().unwrap().to_string();

        // 1. All-rows path: 6 candidates (2 fragments each), keep 4 so (4 * 4 > 6) takes write_all_fragments.
        let (p_small, f_small) = lib(&dir);
        let surv_all = path("surv_all.parquet");
        write_table(
            &surv_all,
            vec![Col::U32("candidate_id".into(), vec![0, 2, 4, 5])],
        )
        .unwrap();
        let ov: HashMap<u32, Vec<f32>> = [(2, vec![0.125, 0.875]), (5, vec![0.9, 0.1])]
            .into_iter()
            .collect();
        let op_all = path("op_all.parquet");
        let of_all = path("of_all.parquet");
        let of_pred = path("of_pred.parquet");
        run(SubLibraryParams {
            precursors: &p_small,
            fragments: &f_small,
            survivors: &surv_all,
            out_precursors: &op_all,
            out_fragments: &of_all,
            pair_linked: false,
            overrides: None,
            frag_intensity_overrides: Some(&ov),
            out_fragments_predicted: Some(&of_pred),
        })
        .unwrap();
        let out_all = TableFile::open(&of_all).unwrap();
        assert_eq!(
            out_all.f32("predicted_intensity").unwrap(),
            vec![0.5, 0.5, 0.125, 0.875, 0.5, 0.5, 0.9, 0.1]
        );
        // The predicted copy: the same rows in the same order, the library's intensities.
        let out_pred = TableFile::open(&of_pred).unwrap();
        assert_eq!(out_pred.f32("predicted_intensity").unwrap(), vec![0.5; 8]);
        assert_eq!(
            out_pred.u32("candidate_id").unwrap(),
            out_all.u32("candidate_id").unwrap()
        );

        // 2. Selective path: 512 sorted candidates (8 fragments each = 4096 rows, 512-row groups),
        // keeping only 8 candidates so selective_plan triggers write_selected_fragments.
        let n = 512usize;
        let p_big = path("prec_big_ov.parquet");
        let f_big = path("frag_big_ov.parquet");
        write_table(
            &p_big,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::U32(
                    "peptidoform_id".into(),
                    (0..n as u32).map(|i| i / 2).collect(),
                ),
                Col::F32("predicted_irt".into(), vec![10.0; n]),
                Col::F64("precursor_mz".into(), vec![500.0; n]),
                Col::I32("charge".into(), vec![2; n]),
                Col::Str(
                    "label".into(),
                    (0..n)
                        .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
                        .collect(),
                ),
            ],
        )
        .unwrap();
        let mut fc = Vec::with_capacity(n * 8);
        let mut fm = Vec::with_capacity(n * 8);
        let mut fi = Vec::with_capacity(n * 8);
        let mut fnm = Vec::with_capacity(n * 8);
        for c in 0..n as u32 {
            for k in 0..8usize {
                fc.push(c);
                fm.push(200.0 + k as f32 * 50.0);
                fi.push(0.25);
                fnm.push(format!("y{}", k + 1));
            }
        }
        let mut w = mumdia_io::table::TableWriter::new(&f_big).with_row_group_rows(512);
        w.write_cols(vec![
            Col::U32("candidate_id".into(), fc),
            Col::F32("frag_mz".into(), fm),
            Col::F32("predicted_intensity".into(), fi),
            Col::Str("name".into(), fnm),
        ])
        .unwrap();
        w.close().unwrap();

        let surv_sel = path("surv_sel.parquet");
        write_table(
            &surv_sel,
            vec![Col::U32("candidate_id".into(), vec![10, 11, 200, 201])],
        )
        .unwrap();
        let new_10: Vec<f32> = (0..8).map(|k| (k + 1) as f32 * 0.1).collect();
        let new_201: Vec<f32> = (0..8).map(|k| (8 - k) as f32 * 0.05).collect();
        let ov_sel: HashMap<u32, Vec<f32>> = [(10, new_10.clone()), (201, new_201.clone())]
            .into_iter()
            .collect();
        let op_sel = path("op_sel.parquet");
        let of_sel = path("of_sel.parquet");
        let ft = TableFile::open(&f_big).unwrap();
        let mut new_id = vec![DROPPED; n];
        for (new_c, &old_c) in [10usize, 11, 200, 201].iter().enumerate() {
            new_id[old_c] = new_c as u32;
        }
        assert!(
            plan_kept_rows(&ft, &f_big, &new_id, n).unwrap().is_some(),
            "test fixture must exercise selective write_selected_fragments"
        );
        run(SubLibraryParams {
            precursors: &p_big,
            fragments: &f_big,
            survivors: &surv_sel,
            out_precursors: &op_sel,
            out_fragments: &of_sel,
            pair_linked: false,
            overrides: None,
            frag_intensity_overrides: Some(&ov_sel),
            out_fragments_predicted: None,
        })
        .unwrap();
        let out_sel = TableFile::open(&of_sel).unwrap();
        let mut expected = Vec::new();
        expected.extend_from_slice(&new_10);
        expected.extend_from_slice(&[0.25; 8]);
        expected.extend_from_slice(&[0.25; 8]);
        expected.extend_from_slice(&new_201);
        assert_eq!(out_sel.f32("predicted_intensity").unwrap(), expected);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
