//! Pool the per-group artifacts of a grouped run into the single-run artifacts the pooled
//! stages read (`groups.window_groups`).
//!
//! Every group's extract, features and compete wrote band-local `candidate_id`s. Here each
//! table is rewritten with library-wide ids (local id plus the band's first library row)
//! and appended, batch by batch, into one `psms_extracted.parquet`, `chromatograms.parquet`,
//! `features.parquet` and `psms_competed.parquet`, so rescore, quant and report run exactly
//! as on an ungrouped run: one table, one `source`, ids that mean the same thing in every
//! artifact. Where two bands overlap (a window overlap across a cut) a candidate was searched
//! twice; the competed row with the higher `prelim_score` wins, and the loser's rows are
//! dropped from all four tables, so the pooled tables hold each candidate once. The
//! extracted and chromatogram tables hold every candidate extract accepted, not only the
//! ones compete kept, so their losers are found in those tables themselves
//! (`table_losers`): a candidate compete deleted in one of two overlapping bands is a
//! duplicate there although it is in one competed table only.
//!
//! Streaming: one batch is resident at a time per table, and the writer's row groups are
//! capped, so the pooling costs one read and one write of the group artifacts and no more
//! memory than any single stage.
//!
//! `psms_extracted` is pooled only when something reads it (the candidate audit). The
//! extracted rows are already on disk per band; copying them into a run-level table that no
//! stage opens was a full read and a full write of the run's widest non-chromatogram
//! artifact.
//!
//! `chromatograms` is pooled unless the run leaves it per band (`groups.pool_chromatograms =
//! false`): quant then reads the bands' tables in band order and drops the overlap losers
//! itself, from the loser sets this stage writes to `overlap_losers.parquet`.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use arrow::array::{Array, BooleanArray, Float64Array, UInt32Array};
use arrow::compute::filter_record_batch;
use mumdia_io::table::{BatchWriter, Col, SpliceWriter, TableFile, TableWriter, Written};
use serde::{Deserialize, Serialize};
use tracing::info;

const BATCH_ROWS: usize = 1 << 16;
const ROW_GROUP_ROWS: usize = 1 << 17;

/// One group's artifacts. The ids inside are already library-wide.
#[derive(Clone, Debug)]
pub struct BandArtifacts {
    pub psms: String,
    pub chromatograms: String,
    pub competed: String,
}

pub struct PoolParams<'a> {
    pub bands: &'a [BandArtifacts],
    /// Where to pool the extracted rows, or `None` to leave them per band. Nothing in the
    /// pipeline reads this table -- features ran per band, and rescore reads the competed
    /// one -- so the caller passes `None` unless the candidate audit is on, which is the
    /// one consumer. The per-band tables are written either way.
    pub out_psms: Option<&'a str>,
    /// Where to pool the chromatograms, or `None` when quant reads the bands' tables
    /// directly (`groups.pool_chromatograms = false`), which `out_losers` then makes
    /// possible where the bands overlap.
    pub out_chromatograms: Option<&'a str>,
    /// Where to write the overlap losers, one row per `(band, candidate_id)` the pooled
    /// chromatograms do not take from that band ([`write_losers`], `table_losers`), or
    /// `None`. They are a function of the competed and chromatogram tables, so a later
    /// reader of the band chromatogram tables can drop exactly the rows the pooled table
    /// does not hold without pooling anything.
    pub out_losers: Option<&'a str>,
    /// Where to pool the competed rows, or `None` when rescore reads the bands' competed
    /// tables directly (`groups.pool_competed = false`). When bands overlap, the caller
    /// applies [`PoolStats::competed_losers`] (or the sidecar written by
    /// [`run_with_competed_losers`]) while streaming the band tables.
    pub out_competed: Option<&'a str>,
    /// The bands' library row spans do not overlap, so no candidate was searched in two
    /// bands and there is no overlap duplicate to find. The caller knows it from the plan's
    /// row spans (`run_groups`); `false` makes the pool look, as the standalone `mumdia pool`
    /// does. Set wrongly, a candidate searched twice would be pooled twice.
    pub bands_disjoint: bool,
}

/// Row counts of the pooled tables and how many overlap duplicates were removed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PoolStats {
    pub psms: u64,
    /// 0 when the chromatograms were not pooled.
    pub chromatograms: u64,
    pub competed: u64,
    /// Content hashes of the pooled tables, computed while they were spliced, in the order
    /// psms (when pooled), chromatograms, competed.
    pub psms_hash: Option<String>,
    /// `None` when the chromatograms were not pooled.
    pub chromatograms_hash: Option<String>,
    /// `None` when the competed rows were not pooled.
    pub competed_hash: Option<String>,
    /// Candidates that appeared in two bands' competed tables and were kept from one.
    pub duplicates: u64,
    /// How many `(band, candidate)` drops the chromatogram tables add to the competed
    /// dedup's losers: overlap candidates compete deleted in all but one band, which hold
    /// rows in two bands' chromatogram tables and one competed table (`table_losers`), or in
    /// none (then kept from the first band that holds them). 0 under the default
    /// `compete.group_by = peptidoform_charge`, which gives each candidate a group of its
    /// own and deletes none.
    pub chromatogram_only_duplicates: u64,
    /// Per band, ascending, the candidates the pooled chromatograms do not take from that
    /// band's chromatogram table, because another band won them (`table_losers_pruned`).
    /// Empty sets for disjoint bands.
    pub losers: Vec<Vec<u32>>,
    /// `overlap_losers.parquet` as written, when `out_losers` asked for it.
    pub losers_written: Option<Written>,
    /// Per band, ascending, the candidates a streamed rescore must drop from that band's
    /// competed table because another band's row won the candidate (`overlap_losers_pruned`).
    /// Empty sets for disjoint bands.
    pub competed_losers: Vec<Vec<u32>>,
    /// `overlap_losers_competed.parquet` as written, when `run_with_competed_losers` asked
    /// for it.
    pub competed_losers_written: Option<Written>,
}

/// The footer key under which [`write_losers`] records the band chromatogram tables its
/// `band` column indexes, as a JSON list of [`BandTableId`].
pub const LOSERS_BAND_TABLES_KEY: &str = "mumdia.overlap_losers.band_tables";

/// One band chromatogram table as the loser file names it, so that a reader can tell the
/// tables it was given are the ones the losers were found for, in the same order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BandTableId {
    /// The table's directory and file name: `gNN/chromatograms.parquet` for a grouped run.
    pub name: String,
    /// Its row count, from its footer.
    pub rows: u64,
    /// The content hash its report (`<table>.report.json`) records, when it has one.
    pub content_hash: Option<String>,
}

impl BandTableId {
    /// The name, row count and recorded content hash of the table at `path`, from its
    /// footer and its report; no data page is read.
    pub fn of(path: &str) -> Result<BandTableId> {
        let p = std::path::Path::new(path);
        let file = p
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_default();
        let name = match p.parent().and_then(|d| d.file_name()) {
            Some(dir) => format!("{}/{file}", dir.to_string_lossy()),
            None => file,
        };
        let rows = TableFile::open(path)?.nrows as u64;
        let report = format!("{path}.report.json");
        // A report that is missing or unreadable records no hash, and the check then rests
        // on the name and the row count; neither is a reason to fail the pool.
        let content_hash = mumdia_io::json::read_json::<serde_json::Value>(&report)
            .ok()
            .and_then(|v| v.get("content_hash")?.as_str().map(str::to_string));
        Ok(BandTableId {
            name,
            rows,
            content_hash,
        })
    }

    fn describe(&self) -> String {
        match &self.content_hash {
            Some(h) => format!("{} ({} rows, content hash {h})", self.name, self.rows),
            None => format!("{} ({} rows)", self.name, self.rows),
        }
    }
}

/// Write the overlap losers as `band` (the band's position in pool order) and
/// `candidate_id`, one row per dropped candidate, ascending by band then candidate, with
/// `tables` (one per band, in pool order, bands without a loser included) in the footer
/// under [`LOSERS_BAND_TABLES_KEY`]. A run whose bands are disjoint writes the table with
/// no rows, which says as much.
pub fn write_losers(path: &str, losers: &[Vec<u32>], tables: &[BandTableId]) -> Result<Written> {
    if losers.len() != tables.len() {
        bail!(
            "pool: {} loser sets for {} band tables",
            losers.len(),
            tables.len()
        );
    }
    let mut band: Vec<u32> = Vec::new();
    let mut cid: Vec<u32> = Vec::new();
    for (b, set) in losers.iter().enumerate() {
        for &c in set {
            band.push(b as u32);
            cid.push(c);
        }
    }
    let mut w = TableWriter::new(path)
        .with_content_hash()
        .with_metadata(LOSERS_BAND_TABLES_KEY, &serde_json::to_string(tables)?);
    w.write_cols(vec![
        Col::U32("band".into(), band),
        Col::U32("candidate_id".into(), cid),
    ])?;
    w.close_hashed()
}

/// Read [`write_losers`]'s table back as one ascending, distinct set per table of
/// `tables`, the band chromatogram tables the caller will read. They must be the tables
/// the file names, in its order: the same count, and in every position the same directory
/// and file name, the same row count and, where both the file and the table's report
/// record one, the same content hash. Anything else (a table left out, two swapped, a
/// band directory of an earlier plan, another run's loser file) would apply a band's
/// loser set to the wrong table, so it is refused, naming the expected order.
pub fn read_losers(path: &str, tables: &[String]) -> Result<Vec<Vec<u32>>> {
    let t = TableFile::open(path)?;
    let Some(recorded) = t.metadata_value(LOSERS_BAND_TABLES_KEY) else {
        bail!(
            "{path} does not name the band chromatogram tables its losers belong to (no \
             {LOSERS_BAND_TABLES_KEY} footer entry). Re-run the grouped run, or quantify the \
             pooled chromatograms.parquet that `mumdia pool --groups-dir` rebuilds."
        );
    };
    let recorded: Vec<BandTableId> = serde_json::from_str(&recorded)
        .with_context(|| format!("{path}: parsing the {LOSERS_BAND_TABLES_KEY} footer entry"))?;
    let order = || {
        recorded
            .iter()
            .map(|r| r.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    if recorded.len() != tables.len() {
        bail!(
            "{path} holds the overlap losers of {} band chromatogram table(s), but {} were \
             given; give every band's table, in this order: {}",
            recorded.len(),
            tables.len(),
            order()
        );
    }
    for (b, (rec, given)) in recorded.iter().zip(tables).enumerate() {
        let id = BandTableId::of(given)?;
        let hash_differs = matches!(
            (&rec.content_hash, &id.content_hash),
            (Some(a), Some(g)) if a != g
        );
        if id.name != rec.name || id.rows != rec.rows || hash_differs {
            bail!(
                "{path}: band {b} is {}, but the table given in that position, {given}, is \
                 {}; give the band tables in this order: {}",
                rec.describe(),
                id.describe(),
                order()
            );
        }
    }
    let band = t.u32("band")?;
    let cid = t.u32("candidate_id")?;
    let mut out: Vec<Vec<u32>> = vec![Vec::new(); tables.len()];
    for (&b, &c) in band.iter().zip(&cid) {
        let Some(set) = out.get_mut(b as usize) else {
            bail!(
                "{path} drops candidate {c} from band {b}, but it names {} band table(s)",
                tables.len()
            );
        };
        set.push(c);
    }
    for set in &mut out {
        set.sort_unstable();
        set.dedup();
    }
    Ok(out)
}

/// One distinct `(candidate_id, band)` summary inside the overlap windows.
/// Exact layout: 4 + 4 + 8 = 16 B (zero padding), vs 25 B/bucket for
/// `HashMap<u32, (u32, f64)>` (which still pads after `u32` key and inside tuple).
#[derive(Clone, Copy, Debug)]
struct CompetedEntry {
    cid: u32,
    band: u32,
    score: f64,
}

/// Safe conversion of Parquet row-group numeric statistics to an inclusive `u32` range.
/// Falls back to `(0, u32::MAX)` whenever stats are absent, non-finite, or inverted.
fn rg_u32_range(s: &mumdia_io::table::RowGroupStats) -> (u32, u32) {
    match (s.min, s.max) {
        (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite() && lo <= hi => {
            let lo_u = if lo <= 0.0 {
                0
            } else if lo >= f64::from(u32::MAX) {
                u32::MAX
            } else {
                lo.floor() as u32
            };
            let hi_u = if hi <= 0.0 {
                0
            } else if hi >= f64::from(u32::MAX) {
                u32::MAX
            } else {
                hi.ceil() as u32
            };
            (lo_u, hi_u)
        }
        _ => (0, u32::MAX),
    }
}

/// Merge overlapping or adjacent inclusive `(lo, hi)` intervals into minimal sorted disjoint windows.
fn merge_windows(mut raw: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    if raw.is_empty() {
        return raw;
    }
    raw.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(raw.len());
    let (mut cur_lo, mut cur_hi) = raw[0];
    for (lo, hi) in raw.into_iter().skip(1) {
        // Merge overlapping or directly adjacent (saturating_add handles cur_hi == u32::MAX).
        if lo <= cur_hi.saturating_add(1) {
            cur_hi = cur_hi.max(hi);
        } else {
            out.push((cur_lo, cur_hi));
            cur_lo = lo;
            cur_hi = hi;
        }
    }
    out.push((cur_lo, cur_hi));
    out
}

#[inline]
fn in_windows(c: u32, windows: &[(u32, u32)]) -> bool {
    let idx = windows.partition_point(|&(_, hi)| hi < c);
    idx < windows.len() && windows[idx].0 <= c
}

/// Coalesce dirty row groups into maximal contiguous `(first_row, n_rows)` spans so each
/// band opens only 1-2 `TableFile::span` readers (front/back edges) instead of 1 per RG.
fn dirty_rg_runs(
    stats: &[mumdia_io::table::RowGroupStats],
    windows: &[(u32, u32)],
) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut first = 0usize;
    let mut cur: Option<(usize, usize)> = None;
    for s in stats {
        let start = first;
        first += s.rows;
        if s.rows == 0 {
            continue;
        }
        let meets = match (s.min, s.max) {
            (Some(gmin), Some(gmax)) if gmin.is_finite() && gmax.is_finite() && gmin <= gmax => {
                let (lo, hi) = rg_u32_range(s);
                let idx = windows.partition_point(|&(_, w_hi)| w_hi < lo);
                idx < windows.len() && windows[idx].0 <= hi
            }
            _ => true,
        };
        if meets {
            cur = match cur {
                Some((r_start, r_len)) => Some((r_start, r_len + s.rows)),
                None => Some((start, s.rows)),
            };
        } else if let Some(run) = cur.take() {
            runs.push(run);
        }
    }
    if let Some(run) = cur {
        runs.push(run);
    }
    runs
}

/// Merge two strictly ascending, deduplicated `u32` slices into one strictly ascending slice.
fn merge_sorted_dedup(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// Cached footer + `candidate_id` row-group stats for one band's tables.
struct BandFooter {
    competed: TableFile,
    competed_stats: Vec<mumdia_io::table::RowGroupStats>,
    chrom: TableFile,
    chrom_stats: Vec<mumdia_io::table::RowGroupStats>,
    psms: Option<(TableFile, Vec<mumdia_io::table::RowGroupStats>)>,
}

fn extend_envelope(env: &mut Option<(u32, u32)>, stats: &[mumdia_io::table::RowGroupStats]) {
    for s in stats.iter().filter(|s| s.rows > 0) {
        let (lo, hi) = rg_u32_range(s);
        *env = Some(match *env {
            None => (lo, hi),
            Some((a, z)) => (a.min(lo), z.max(hi)),
        });
    }
}

/// The pruned competed dedup (`LPL-26`): reads only row groups meeting each band's overlap
/// windows, reduces `retain_top_peaks > 1` duplicates per band, sorts compact 16-byte
/// [`CompetedEntry`] rows, and emits strictly ascending per-band loser lists plus sorted
/// unique `(candidate_id, winning_band)` pairs (8 B/entry).
type OverlapLosers = (Vec<Vec<u32>>, Vec<(u32, u32)>, u64);

fn overlap_losers_pruned(
    footers: &[BandFooter],
    windows: &[Vec<(u32, u32)>],
) -> Result<OverlapLosers> {
    let n_bands = footers.len();
    let mut entries: Vec<CompetedEntry> = Vec::new();
    for (b, f) in footers.iter().enumerate() {
        if windows[b].is_empty() {
            continue;
        }
        let runs = dirty_rg_runs(&f.competed_stats, &windows[b]);
        if runs.is_empty() {
            continue;
        }
        // One entry per candidate per band (compete may keep several peak ranks).
        let mut per_band: HashMap<u32, f64> = HashMap::new();
        for (run_start, run_len) in runs {
            let span = f.competed.span(run_start, run_len)?;
            let reader = span.batches(Some(&["candidate_id", "prelim_score"]), BATCH_ROWS)?;
            let sch = reader.schema();
            let cid_ix = sch.index_of("candidate_id")?;
            let score_ix = sch.index_of("prelim_score")?;
            let mut row_off = run_start;
            for batch in reader {
                let batch = batch?;
                let cid_col = batch.column(cid_ix);
                mumdia_io::table::require_no_nulls(
                    cid_col.as_ref(),
                    "candidate_id",
                    f.competed.path(),
                    row_off,
                )?;
                let cid = cid_col
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .ok_or_else(|| anyhow!("{}: candidate_id is not u32", f.competed.path()))?;
                let score = batch
                    .column(score_ix)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| anyhow!("{}: prelim_score is not f64", f.competed.path()))?;
                if score.null_count() == 0 {
                    for (&c, &s) in cid.values().iter().zip(score.values().iter()) {
                        if in_windows(c, &windows[b]) {
                            let e = per_band.entry(c).or_insert(f64::NEG_INFINITY);
                            if s > *e {
                                *e = s;
                            }
                        }
                    }
                } else {
                    for k in 0..batch.num_rows() {
                        let c = cid.value(k);
                        if in_windows(c, &windows[b]) {
                            let s = if score.is_null(k) {
                                f64::NAN
                            } else {
                                score.value(k)
                            };
                            let e = per_band.entry(c).or_insert(f64::NEG_INFINITY);
                            if s > *e {
                                *e = s;
                            }
                        }
                    }
                }
                row_off += batch.num_rows();
            }
        }
        entries.reserve(per_band.len());
        let band_u32 = b as u32;
        for (cid, score) in per_band {
            entries.push(CompetedEntry {
                cid,
                band: band_u32,
                score,
            });
        }
    }
    entries.sort_unstable_by_key(|e| (e.cid, e.band));
    let mut losers: Vec<Vec<u32>> = vec![Vec::new(); n_bands];
    let mut winners: Vec<(u32, u32)> = Vec::new();
    let mut duplicates = 0u64;
    let mut i = 0usize;
    while i < entries.len() {
        let cid = entries[i].cid;
        let mut keep_band = entries[i].band;
        let mut best_s = entries[i].score;
        let mut j = i + 1;
        while j < entries.len() && entries[j].cid == cid {
            duplicates += 1;
            let e = entries[j];
            if e.score > best_s {
                losers[keep_band as usize].push(cid);
                keep_band = e.band;
                best_s = e.score;
            } else {
                losers[e.band as usize].push(cid);
            }
            j += 1;
        }
        winners.push((cid, keep_band));
        i = j;
    }
    drop(entries);
    winners.shrink_to_fit();
    Ok((losers, winners, duplicates))
}

/// Per band, the ascending, distinct ids the pooled copy of one kind of band table must not
/// take from that band: `competed_losers`, merged with every candidate two or more bands'
/// tables hold from every band but the winning band (`winners`, sorted ascending by `cid`),
/// or the first band holding it when no competed row kept it.
///
/// Streams only coalesced dirty row groups meeting each band's overlap windows and applies
/// run-length deduplication across contiguous chromatogram rows (`LPL-26`).
fn table_losers_pruned(
    tables: &[(&TableFile, &[mumdia_io::table::RowGroupStats])],
    windows: &[Vec<(u32, u32)>],
    winners: &[(u32, u32)],
    competed_losers: &[Vec<u32>],
) -> Result<Vec<Vec<u32>>> {
    let n_bands = tables.len();
    let mut held: Vec<(u32, u32)> = Vec::new();
    for (b, &(table, stats)) in tables.iter().enumerate() {
        if windows[b].is_empty() {
            continue;
        }
        let mut prev: Option<u32> = None;
        for (run_start, run_len) in dirty_rg_runs(stats, &windows[b]) {
            let span = table.span(run_start, run_len)?;
            let reader = span.batches(Some(&["candidate_id"]), BATCH_ROWS)?;
            let cid_ix = reader.schema().index_of("candidate_id")?;
            let mut row_off = run_start;
            for batch in reader {
                let batch = batch?;
                let cid_col = batch.column(cid_ix);
                mumdia_io::table::require_no_nulls(
                    cid_col.as_ref(),
                    "candidate_id",
                    table.path(),
                    row_off,
                )?;
                let cid = cid_col
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .ok_or_else(|| anyhow!("{}: candidate_id is not u32", table.path()))?;
                for &c in cid.values() {
                    if prev != Some(c) {
                        prev = Some(c);
                        if in_windows(c, &windows[b]) {
                            held.push((c, b as u32));
                        }
                    }
                }
                row_off += batch.num_rows();
            }
        }
    }
    held.sort_unstable();
    held.dedup();
    let mut extra: Vec<Vec<u32>> = vec![Vec::new(); n_bands];
    let mut wi = 0usize;
    let mut i = 0usize;
    while i < held.len() {
        let c = held[i].0;
        let mut j = i + 1;
        while j < held.len() && held[j].0 == c {
            j += 1;
        }
        if j - i > 1 {
            while wi < winners.len() && winners[wi].0 < c {
                wi += 1;
            }
            let keep = if wi < winners.len() && winners[wi].0 == c {
                winners[wi].1
            } else {
                held[i].1
            };
            for &(_, h) in &held[i..j] {
                if h != keep {
                    extra[h as usize].push(c);
                }
            }
        }
        i = j;
    }
    Ok(competed_losers
        .iter()
        .zip(&extra)
        .map(|(a, b)| merge_sorted_dedup(a, b))
        .collect())
}

/// Append every band's table into `out`, losers dropped. Returns the row count and the
/// content hash of `out`, computed while it was written (the per-row-group rewrite temp
/// files are not hashed).
///
/// The bands already wrote library-wide ids (`Library::global_offset` is added on the way
/// out of extract), so pooling is a concatenation and almost every row group can be spliced
/// into the output as bytes, without being decoded. That matters at scale: decoding and
/// re-encoding one run's 68 GB of chromatograms ran at 3.5 MB/s on one core, five hours,
/// against a disk that does 221 MB/s. Only the row groups that actually hold a dropped
/// candidate are decoded, filtered and re-encoded, and window overlap puts those at the two
/// ends of a band.
fn pool_table(paths: &[(&str, &[u32])], out: &str) -> Result<Written> {
    let Some(&(template, _)) = paths.first() else {
        bail!("pool: no group tables to pool into {out}");
    };
    let mut w = SpliceWriter::create_hashed(out, template)?;
    let mut rows = 0u64;
    for &(path, drop) in paths {
        if drop.is_empty() {
            rows += w.append_row_groups(path, |_| true)?;
            continue;
        }
        debug_assert!(drop.windows(2).all(|w| w[0] < w[1]));
        // Which row groups can hold a dropped id, from the statistics on candidate_id.
        let t = TableFile::open(path)?;
        let stats = t.row_group_stats("candidate_id")?;
        let spans = SpliceWriter::row_group_spans(path)?;
        if stats.len() != spans.len() {
            bail!(
                "{path}: {} row groups but {} statistics",
                spans.len(),
                stats.len()
            );
        }
        let dirty: Vec<bool> = stats
            .iter()
            .map(|s| match (s.min, s.max) {
                (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite() && lo <= hi => {
                    let at = drop.partition_point(|&d| f64::from(d) < lo);
                    at < drop.len() && f64::from(drop[at]) <= hi
                }
                // No statistics (or non-finite/inverted): assume it holds one and take the slow path.
                _ => true,
            })
            .collect();
        // File order is the pooled row order, so clean runs and dirty groups are appended as
        // they come, not clean ones first.
        let mut i = 0usize;
        while i < spans.len() {
            if dirty[i] {
                rows += rewrite_row_group(&mut w, path, spans[i], drop, out)?;
                i += 1;
                continue;
            }
            let start = i;
            while i < spans.len() && !dirty[i] {
                i += 1;
            }
            rows += w.append_row_groups(path, |k| k >= start && k < i)?;
        }
    }
    let spliced = w.close_hashed()?;
    if spliced.rows != rows {
        bail!(
            "pool: counted {rows} rows into {out} but the file holds {}",
            spliced.rows
        );
    }
    Ok(spliced)
}

/// A temporary file that is removed when dropped, whichever way its scope is left.
struct TempFile(String);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Decode one row group, drop the losers, and splice the result back in. Used only for the
/// row groups whose candidate range holds a dropped id.
///
/// The rewritten group goes through a temporary file beside `out`, named for this process
/// and this call. It used to be written beside the INPUT, which a band table in a read-only
/// folder does not allow and where two pools of one band met on one name, and an error
/// between its creation and its removal left it there.
fn rewrite_row_group(
    w: &mut SpliceWriter,
    path: &str,
    span: (usize, usize),
    drop: &[u32],
    out: &str,
) -> Result<u64> {
    let (first_row, n_rows) = span;
    let t = TableFile::open_rows(path, first_row, n_rows)?;
    // A chromatogram v2 group must stay ONE group: its rows may take their axis from an
    // earlier row of their candidate in the group, and the rule restarts at each group
    // (`crate::chromatograms`), so a split would leave the rows after it without one. The
    // filter drops whole candidates, which keeps every surviving candidate's axis row. Other
    // tables keep the cap they always had, so their pooled bytes do not move.
    let rg_rows = if crate::chromatograms::Layout::of(&t)? == crate::chromatograms::Layout::V2 {
        ROW_GROUP_ROWS.max(n_rows)
    } else {
        ROW_GROUP_ROWS
    };
    let reader = t.batches(None, BATCH_ROWS)?;
    let schema = reader.schema();
    let cid_ix = schema
        .index_of("candidate_id")
        .map_err(|_| anyhow!("{path} has no candidate_id column"))?;
    let drop_set: Option<HashSet<u32>> = (drop.len() > 256).then(|| drop.iter().copied().collect());
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tmp = TempFile(format!(
        "{out}.pool-rg-{}-{}.parquet",
        std::process::id(),
        COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let tmp_path = tmp.0.as_str();
    let mut bw = BatchWriter::with_row_group_rows(tmp_path, schema.clone(), rg_rows)?;
    let mut kept = 0u64;
    for b in reader {
        let b = b?;
        let cid = b
            .column(cid_ix)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow!("{path}: candidate_id is not u32"))?;
        if cid.null_count() > 0 {
            bail!("{path}: candidate_id has nulls");
        }
        let keep: Vec<bool> = match &drop_set {
            Some(set) => cid.values().iter().map(|c| !set.contains(c)).collect(),
            None => cid
                .values()
                .iter()
                .map(|c| drop.binary_search(c).is_err())
                .collect(),
        };
        let batch = filter_record_batch(&b, &BooleanArray::from(keep))?;
        if batch.num_rows() > 0 {
            bw.write(&batch)?;
            kept += batch.num_rows() as u64;
        }
    }
    bw.close()?;
    let spliced = w.append_row_groups(tmp_path, |_| true)?;
    if spliced != kept {
        bail!("{path}: rewrote {kept} rows but spliced {spliced}");
    }
    Ok(kept)
}

pub fn run(p: PoolParams) -> Result<PoolStats> {
    run_with_competed_losers(p, None)
}

/// [`run`], optionally writing the competed overlap-loser sets to `out_competed_losers`
/// (`LPL-27`), keeping [`PoolParams`] unchanged for callers that do not emit that sidecar.
pub fn run_with_competed_losers(
    p: PoolParams,
    out_competed_losers: Option<&str>,
) -> Result<PoolStats> {
    let t0 = Instant::now();
    if p.bands.is_empty() {
        bail!("pool: no groups");
    }
    u32::try_from(p.bands.len())
        .map_err(|_| anyhow!("pool: {} groups exceeds u32::MAX", p.bands.len()))?;
    // A pooled table is spliced from the band tables while it is written: an output that
    // is one of them (`--out-dir` pointing into a band directory) would be read and
    // replaced at once.
    let inputs: Vec<(&str, &str)> = p
        .bands
        .iter()
        .flat_map(|b| {
            [
                ("a band's psms_extracted table", b.psms.as_str()),
                ("a band's chromatogram table", b.chromatograms.as_str()),
                ("a band's competed table", b.competed.as_str()),
            ]
        })
        .collect();
    for out in [
        p.out_psms,
        p.out_chromatograms,
        p.out_losers,
        p.out_competed,
        out_competed_losers,
    ]
    .into_iter()
    .flatten()
    {
        mumdia_io::refuse_output_over_input(out, &inputs)?;
    }
    // Band spans that do not overlap cannot share a candidate: the ids are library rows
    // (band-local id plus the band's first row). The dedup then has nothing to find, and
    // it decoded `candidate_id` and `prelim_score` of every band's competed table and built
    // a map over every candidate of the run to find it.
    let none = || vec![Vec::new(); p.bands.len()];
    let (losers, chrom_losers, psms_losers, duplicates) = if p.bands_disjoint {
        info!(
            groups = p.bands.len(),
            "pool: the bands' library row spans are disjoint; no overlap duplicate to find"
        );
        (none(), none(), none(), 0)
    } else {
        let mut footers: Vec<BandFooter> = Vec::with_capacity(p.bands.len());
        let mut ranges: Vec<Option<(u32, u32)>> = Vec::with_capacity(p.bands.len());
        for band in p.bands {
            let competed = TableFile::open(&band.competed)?;
            if !competed.has_column("prelim_score") {
                bail!(
                    "{} has no prelim_score column; the pooled dedup keys on it",
                    band.competed
                );
            }
            let competed_stats = competed.row_group_stats("candidate_id")?;
            let chrom = TableFile::open(&band.chromatograms)?;
            let chrom_stats = chrom.row_group_stats("candidate_id")?;
            let psms = if p.out_psms.is_some() {
                let t = TableFile::open(&band.psms)?;
                let st = t.row_group_stats("candidate_id")?;
                Some((t, st))
            } else {
                None
            };
            let mut env: Option<(u32, u32)> = None;
            extend_envelope(&mut env, &competed_stats);
            extend_envelope(&mut env, &chrom_stats);
            if let Some((_, ref st)) = psms {
                extend_envelope(&mut env, st);
            }
            ranges.push(env);
            footers.push(BandFooter {
                competed,
                competed_stats,
                chrom,
                chrom_stats,
                psms,
            });
        }
        let windows: Vec<Vec<(u32, u32)>> = ranges
            .iter()
            .enumerate()
            .map(|(b, r)| {
                let Some((lo, hi)) = *r else {
                    return Vec::new();
                };
                let raw: Vec<(u32, u32)> = ranges
                    .iter()
                    .enumerate()
                    .filter(|&(o, _)| o != b)
                    .filter_map(|(_, other)| {
                        let (a, z) = (*other)?;
                        let (s, e) = (a.max(lo), z.min(hi));
                        (s <= e).then_some((s, e))
                    })
                    .collect();
                merge_windows(raw)
            })
            .collect();
        if windows.iter().all(Vec::is_empty) {
            drop(footers);
            (none(), none(), none(), 0)
        } else {
            let (losers, winners, duplicates) = overlap_losers_pruned(&footers, &windows)?;
            let chrom_tables: Vec<(&TableFile, &[mumdia_io::table::RowGroupStats])> = footers
                .iter()
                .map(|f| (&f.chrom, f.chrom_stats.as_slice()))
                .collect();
            let chrom_losers = table_losers_pruned(&chrom_tables, &windows, &winners, &losers)?;
            let psms_losers = if p.out_psms.is_some() {
                let psms_tables: Vec<(&TableFile, &[mumdia_io::table::RowGroupStats])> = footers
                    .iter()
                    .map(|f| {
                        let (t, s) = f.psms.as_ref().expect("opened when out_psms is Some");
                        (t, s.as_slice())
                    })
                    .collect();
                table_losers_pruned(&psms_tables, &windows, &winners, &losers)?
            } else {
                none()
            };
            drop(winners);
            drop(footers);
            (losers, chrom_losers, psms_losers, duplicates)
        }
    };
    let count = |sets: &[Vec<u32>]| sets.iter().map(|s| s.len() as u64).sum::<u64>();
    let chromatogram_only_duplicates = count(&chrom_losers) - count(&losers);
    if chromatogram_only_duplicates > 0 {
        info!(
            chromatogram_only_duplicates,
            "pool: overlap candidates that compete deleted in all but one band are kept from \
             one band's chromatograms"
        );
    }
    fn pair_with<'a>(
        bands: &'a [BandArtifacts],
        sets: &'a [Vec<u32>],
        pick: fn(&BandArtifacts) -> &String,
    ) -> Vec<(&'a str, &'a [u32])> {
        bands
            .iter()
            .zip(sets.iter())
            .map(|(b, l)| (pick(b).as_str(), l.as_slice()))
            .collect()
    }
    let psms = match p.out_psms {
        Some(out) => Some(pool_table(
            &pair_with(p.bands, &psms_losers, |b| &b.psms),
            out,
        )?),
        None => None,
    };
    let chromatograms = match p.out_chromatograms {
        Some(out) => Some(pool_table(
            &pair_with(p.bands, &chrom_losers, |b| &b.chromatograms),
            out,
        )?),
        None => None,
    };
    let losers_written = match p.out_losers {
        Some(out) => {
            let tables = p
                .bands
                .iter()
                .map(|b| BandTableId::of(&b.chromatograms))
                .collect::<Result<Vec<_>>>()?;
            Some(write_losers(out, &chrom_losers, &tables)?)
        }
        None => None,
    };
    let competed_losers_written = match out_competed_losers {
        Some(out) => {
            let tables = p
                .bands
                .iter()
                .map(|b| BandTableId::of(&b.competed))
                .collect::<Result<Vec<_>>>()?;
            Some(write_losers(out, &losers, &tables)?)
        }
        None => None,
    };
    let competed = match p.out_competed {
        Some(out) => Some(pool_table(
            &pair_with(p.bands, &losers, |b| &b.competed),
            out,
        )?),
        None => None,
    };
    let stats = PoolStats {
        psms: psms.as_ref().map_or(0, |w| w.rows),
        chromatograms: chromatograms.as_ref().map_or(0, |w| w.rows),
        competed: competed.as_ref().map_or(0, |w| w.rows),
        psms_hash: psms.map(|w| w.content_hash),
        chromatograms_hash: chromatograms.map(|w| w.content_hash),
        competed_hash: competed.map(|w| w.content_hash),
        duplicates,
        chromatogram_only_duplicates,
        losers: chrom_losers,
        losers_written,
        competed_losers: losers,
        competed_losers_written,
    };
    info!(
        groups = p.bands.len(),
        psms = stats.psms,
        psms_pooled = p.out_psms.is_some(),
        chromatograms_pooled = p.out_chromatograms.is_some(),
        competed_pooled = p.out_competed.is_some(),
        chromatograms = stats.chromatograms,
        competed = stats.competed,
        duplicates,
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "pool: done"
    );
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_io::table::{write_table, Col};

    fn band(
        dir: &std::path::Path,
        tag: &str,
        marker: f64,
        cids: &[u32],
        scores: &[f64],
    ) -> BandArtifacts {
        let mk = |name: &str, extra: bool| -> String {
            let p = dir
                .join(format!("{tag}_{name}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            let mut cols = vec![
                Col::U32("candidate_id".into(), cids.to_vec()),
                Col::F64(
                    "x".into(),
                    cids.iter().map(|c| *c as f64 + marker).collect(),
                ),
                // A LargeList column, as the chromatogram table has: the distinction from
                // `List` lives only in the file's Arrow metadata, which a spliced output has
                // to carry over from the tables it was spliced from.
                Col::LargeListF32(
                    "trace".into(),
                    cids.iter()
                        .map(|c| vec![*c as f32, *c as f32 + 0.5])
                        .collect(),
                ),
            ];
            if extra {
                cols.push(Col::F64("prelim_score".into(), scores.to_vec()));
            }
            write_table(&p, cols).unwrap();
            p
        };
        BandArtifacts {
            psms: mk("psms", false),
            chromatograms: mk("chrom", false),
            competed: mk("comp", true),
        }
    }

    /// A band whose extracted and chromatogram tables hold candidates its competed table
    /// does not: compete deleted them there.
    fn band_with_deleted(
        dir: &std::path::Path,
        tag: &str,
        marker: f64,
        extracted: &[u32],
        competed: &[(u32, f64)],
    ) -> BandArtifacts {
        let mk = |name: &str, cids: &[u32], scores: Option<Vec<f64>>| -> String {
            let p = dir
                .join(format!("{tag}_{name}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            let mut cols = vec![
                Col::U32("candidate_id".into(), cids.to_vec()),
                Col::F64(
                    "x".into(),
                    cids.iter().map(|c| *c as f64 + marker).collect(),
                ),
            ];
            if let Some(s) = scores {
                cols.push(Col::F64("prelim_score".into(), s));
            }
            write_table(&p, cols).unwrap();
            p
        };
        let comp_ids: Vec<u32> = competed.iter().map(|c| c.0).collect();
        BandArtifacts {
            psms: mk("psms", extracted, None),
            chromatograms: mk("chrom", extracted, None),
            competed: mk(
                "comp",
                &comp_ids,
                Some(competed.iter().map(|c| c.1).collect()),
            ),
        }
    }

    /// Two overlapping bands whose competed tables disagree with their chromatogram tables:
    /// 3 was kept in both bands (band 0 wins it), 4 was deleted by compete in band 0 and
    /// kept in band 1, and 5 was deleted in both. The competed dedup sees only 3; the
    /// extracted and chromatogram tables must still hold each of 3, 4 and 5 once: 4 from
    /// band 1, whose competed row won it, and 5 from band 0, the first band that holds it.
    #[test]
    fn a_candidate_compete_deleted_in_one_band_is_pooled_from_one_band() {
        let dir = std::env::temp_dir().join(format!("mumdia_pool_deleted_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let b0 = band_with_deleted(
            &dir,
            "e0",
            0.0,
            &[0, 1, 2, 3, 4, 5],
            &[(0, 9.0), (1, 9.0), (2, 9.0), (3, 7.0)],
        );
        let b1 = band_with_deleted(
            &dir,
            "e1",
            0.003,
            &[3, 4, 5, 6],
            &[(3, 5.0), (4, 6.0), (6, 9.0)],
        );
        let out = |n: &str| {
            dir.join(format!("deleted_{n}.parquet"))
                .to_str()
                .unwrap()
                .to_string()
        };
        let (op, oc, ol, ok) = (out("psms"), out("chrom"), out("losers"), out("comp"));
        let bands = [b0, b1];
        let stats = run(PoolParams {
            bands: &bands,
            out_psms: Some(op.as_str()),
            out_chromatograms: Some(&oc),
            out_losers: Some(&ol),
            out_competed: Some(ok.as_str()),
            bands_disjoint: false,
        })
        .unwrap();
        assert_eq!(stats.duplicates, 1);
        assert_eq!(stats.chromatogram_only_duplicates, 2);
        assert_eq!(stats.losers, vec![vec![4], vec![3, 5]]);
        let paths: Vec<String> = bands.iter().map(|b| b.chromatograms.clone()).collect();
        assert_eq!(read_losers(&ol, &paths).unwrap(), stats.losers);
        for path in [&op, &oc] {
            let t = TableFile::open(path).unwrap();
            assert_eq!(
                t.u32("candidate_id").unwrap(),
                vec![0, 1, 2, 3, 5, 4, 6],
                "{path}"
            );
            let x = t.f64("x").unwrap();
            // 3 and 5 from band 0 (x = 3.000, 5.000), 4 from band 1 (x = 4.003).
            assert!(
                (x[3] - 3.0).abs() < 1e-9
                    && (x[4] - 5.0).abs() < 1e-9
                    && (x[5] - 4.003).abs() < 1e-9,
                "{path}: {x:?}"
            );
        }
        let t = TableFile::open(&ok).unwrap();
        assert_eq!(t.u32("candidate_id").unwrap(), vec![0, 1, 2, 3, 4, 6]);
    }

    #[test]
    fn pooled_tables_carry_global_ids_and_one_row_per_overlap_candidate() {
        let dir = std::env::temp_dir().join(format!("mumdia_pool_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // The bands already carry library-wide ids: band 0 holds 0..4, band 1 holds 3..6,
        // so 3 and 4 are in both. Band 0 wins 3 (higher score), band 1 wins 4. The `x`
        // marker says which band a row came from.
        let b0 = band(
            &dir,
            "b0",
            0.0,
            &[0, 1, 2, 3, 4],
            &[9.0, 9.0, 9.0, 7.0, 2.0],
        );
        let b1 = band(&dir, "b1", 0.003, &[3, 4, 5, 6], &[5.0, 6.0, 9.0, 9.0]);
        let out = |n: &str| {
            dir.join(format!("out_{n}.parquet"))
                .to_str()
                .unwrap()
                .to_string()
        };
        let (op, oc, ok) = (out("psms"), out("chrom"), out("comp"));
        let stats = run(PoolParams {
            bands: &[b0, b1],
            out_psms: Some(op.as_str()),
            out_chromatograms: Some(&oc),
            out_losers: None,
            out_competed: Some(ok.as_str()),
            bands_disjoint: false,
        })
        .unwrap();
        assert_eq!(stats.duplicates, 2);
        assert_eq!(stats.competed, 7);
        for path in [&op, &oc, &ok] {
            let t = TableFile::open(path).unwrap();
            let cid = t.u32("candidate_id").unwrap();
            assert_eq!(cid, vec![0, 1, 2, 3, 4, 5, 6], "{path}");
            assert!(
                matches!(
                    t.schema.field_with_name("trace").unwrap().data_type(),
                    arrow::datatypes::DataType::LargeList(_)
                ),
                "{path}: the spliced table lost the LargeList type"
            );
            let x = t.f64("x").unwrap();
            // Id 3 came from band 0 (x = 3.000), id 4 from band 1 (x = 4.003).
            assert!(
                (x[3] - 3.0).abs() < 1e-9 && (x[4] - 4.003).abs() < 1e-9,
                "{path}: {x:?}"
            );
        }
    }

    /// A band whose losers sit in one row group: the groups around it are spliced as bytes
    /// and that one is decoded, filtered and re-encoded. The pooled table must still be the
    /// bands' rows, in band order, in row order, with the losers gone -- the splice must not
    /// reorder anything, and the mixed path must not drop or duplicate a group.
    #[test]
    fn a_band_of_many_row_groups_keeps_its_order_when_only_one_holds_a_loser() {
        use mumdia_io::table::BatchWriter;
        let dir = std::env::temp_dir().join(format!("mumdia_pool_rg_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // 500 rows in row groups of 50, so 10 groups; the losers are ids 220..230, which is
        // group 4 alone.
        let mk = |tag: &str, ids: std::ops::Range<u32>, score: f64| -> String {
            let p = dir
                .join(format!("{tag}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            let cids: Vec<u32> = ids.collect();
            let n = cids.len();
            let schema = std::sync::Arc::new(arrow::datatypes::Schema::new(vec![
                arrow::datatypes::Field::new(
                    "candidate_id",
                    arrow::datatypes::DataType::UInt32,
                    false,
                ),
                arrow::datatypes::Field::new(
                    "prelim_score",
                    arrow::datatypes::DataType::Float64,
                    false,
                ),
            ]));
            let mut w = BatchWriter::with_row_group_rows(&p, schema.clone(), 50).unwrap();
            for chunk in cids.chunks(25) {
                let batch = arrow::record_batch::RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        std::sync::Arc::new(UInt32Array::from(chunk.to_vec())),
                        std::sync::Arc::new(arrow::array::Float64Array::from(vec![
                            score;
                            chunk.len()
                        ])),
                    ],
                )
                .unwrap();
                w.write(&batch).unwrap();
            }
            w.close().unwrap();
            assert_eq!(TableFile::open(&p).unwrap().nrows, n);
            p
        };
        // Band 0 holds 0..500 and band 1 holds 220..230 with a higher score, so band 0
        // loses exactly those ten, which live in one of its ten row groups.
        let b0 = BandArtifacts {
            psms: mk("rg_b0_psms", 0..500, 1.0),
            chromatograms: mk("rg_b0_chrom", 0..500, 1.0),
            competed: mk("rg_b0_comp", 0..500, 1.0),
        };
        let b1 = BandArtifacts {
            psms: mk("rg_b1_psms", 220..230, 9.0),
            chromatograms: mk("rg_b1_chrom", 220..230, 9.0),
            competed: mk("rg_b1_comp", 220..230, 9.0),
        };
        let out = |n: &str| {
            dir.join(format!("rg_out_{n}.parquet"))
                .to_str()
                .unwrap()
                .to_string()
        };
        let (op, oc, ok) = (out("psms"), out("chrom"), out("comp"));
        let bands = [b0, b1];
        let stats = run(PoolParams {
            bands: &bands,
            out_psms: Some(op.as_str()),
            out_chromatograms: Some(&oc),
            out_losers: None,
            out_competed: Some(ok.as_str()),
            bands_disjoint: false,
        })
        .unwrap();
        assert_eq!(stats.duplicates, 10);
        assert_eq!(stats.competed, 500);
        let mut expect: Vec<u32> = (0..500).filter(|c| !(220..230).contains(c)).collect();
        expect.extend(220..230);
        for path in [&op, &oc, &ok] {
            let t = TableFile::open(path).unwrap();
            assert_eq!(t.u32("candidate_id").unwrap(), expect, "{path}");
        }
        // The rewritten row group went through a temporary file, and none is left: not
        // beside the band tables, where it used to be written, and not beside the output.
        let names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            names.iter().all(|n| !n.contains(".pool-rg")),
            "a rewrite temp file survived: {names:?}"
        );
        // An output that is one of the band tables is refused before anything is written.
        let before = std::fs::read(&bands[0].competed).unwrap();
        let e = run(PoolParams {
            bands: &bands,
            out_psms: None,
            out_chromatograms: Some(&oc),
            out_losers: None,
            out_competed: Some(bands[0].competed.as_str()),
            bands_disjoint: false,
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("over its own input"), "{e}");
        assert_eq!(std::fs::read(&bands[0].competed).unwrap(), before);
    }

    #[test]
    fn without_a_psms_path_the_other_tables_are_pooled_unchanged() {
        let dir = std::env::temp_dir().join(format!("mumdia_pool_nopsms_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let b0 = band(
            &dir,
            "n0",
            0.0,
            &[0, 1, 2, 3, 4],
            &[9.0, 9.0, 9.0, 7.0, 2.0],
        );
        let b1 = band(&dir, "n1", 0.003, &[3, 4, 5, 6], &[5.0, 6.0, 9.0, 9.0]);
        let out = |n: &str| {
            dir.join(format!("nopsms_{n}.parquet"))
                .to_str()
                .unwrap()
                .to_string()
        };
        let (op, oc, ok) = (out("psms"), out("chrom"), out("comp"));
        let stats = run(PoolParams {
            bands: &[b0, b1],
            out_psms: None,
            out_chromatograms: Some(&oc),
            out_losers: None,
            out_competed: Some(ok.as_str()),
            bands_disjoint: false,
        })
        .unwrap();
        // The skipped table is not written, and the pooled tables that are read downstream
        // are exactly what they are when it is.
        assert_eq!(stats.psms, 0);
        assert!(!std::path::Path::new(&op).exists());
        assert_eq!(stats.competed, 7);
        assert_eq!(stats.duplicates, 2);
        for path in [&oc, &ok] {
            let t = TableFile::open(path).unwrap();
            assert_eq!(t.u32("candidate_id").unwrap(), vec![0, 1, 2, 3, 4, 5, 6]);
        }
    }

    /// Disjoint bands: the dedup is skipped and the pooled tables are the ones it would
    /// have written, byte for byte; and the competed rows can be left per band.
    #[test]
    fn disjoint_bands_skip_the_dedup_and_pool_the_same_bytes() {
        let dir = std::env::temp_dir().join(format!("mumdia_pool_disjoint_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let b0 = band(&dir, "d0", 0.0, &[0, 1, 2, 3], &[9.0, 1.0, 9.0, 7.0]);
        let b1 = band(&dir, "d1", 0.003, &[4, 5, 6], &[5.0, 6.0, 9.0]);
        let out = |n: &str| {
            dir.join(format!("disjoint_{n}.parquet"))
                .to_str()
                .unwrap()
                .to_string()
        };
        let bands = [b0, b1];
        let pool_as = |tag: &str, disjoint: bool| {
            let (oc, ok) = (out(&format!("{tag}_chrom")), out(&format!("{tag}_comp")));
            let stats = run(PoolParams {
                bands: &bands,
                out_psms: None,
                out_chromatograms: Some(&oc),
                out_losers: None,
                out_competed: Some(ok.as_str()),
                bands_disjoint: disjoint,
            })
            .unwrap();
            (
                stats,
                std::fs::read(&oc).unwrap(),
                std::fs::read(&ok).unwrap(),
            )
        };
        let (looked, lc, lk) = pool_as("looked", false);
        let (skipped, sc, sk) = pool_as("skipped", true);
        assert_eq!(looked.duplicates, 0);
        assert_eq!(looked, skipped);
        assert!(
            lc == sc && lk == sk,
            "the skip must not change a pooled byte"
        );
        // Left per band: no competed table, no hash, the chromatograms unchanged.
        let oc = out("perband_chrom");
        let stats = run(PoolParams {
            bands: &bands,
            out_psms: None,
            out_chromatograms: Some(&oc),
            out_losers: None,
            out_competed: None,
            bands_disjoint: true,
        })
        .unwrap();
        assert_eq!((stats.competed, stats.competed_hash), (0, None));
        assert!(std::fs::read(&oc).unwrap() == lc);
        // Leaving competed rows per band is also permitted when `bands_disjoint` is false:
        // callers apply `stats.competed_losers` (or the sidecar written by
        // `run_with_competed_losers`) while streaming the band tables (`LPL-27`).
        let comp_losers_path = out("comp_losers");
        let stats_ov = run_with_competed_losers(
            PoolParams {
                bands: &bands,
                out_psms: None,
                out_chromatograms: Some(&out("perband_non_disjoint_chrom")),
                out_losers: None,
                out_competed: None,
                bands_disjoint: false,
            },
            Some(&comp_losers_path),
        )
        .unwrap();
        assert_eq!((stats_ov.competed, stats_ov.competed_hash), (0, None));
        assert_eq!(stats_ov.competed_losers, stats_ov.losers);
        let comp_paths: Vec<String> = bands.iter().map(|b| b.competed.clone()).collect();
        assert_eq!(
            read_losers(&comp_losers_path, &comp_paths).unwrap(),
            stats_ov.competed_losers
        );
    }

    #[test]
    fn competed_entry_and_winner_sizes() {
        assert_eq!(std::mem::size_of::<CompetedEntry>(), 16);
        assert_eq!(std::mem::size_of::<(u32, u32)>(), 8);
    }

    #[test]
    fn dirty_rg_runs_coalesces_adjacent_and_splits_gaps() {
        use mumdia_io::table::RowGroupStats;
        let stats = vec![
            RowGroupStats {
                rows: 10,
                min: Some(0.0),
                max: Some(9.0),
            },
            RowGroupStats {
                rows: 10,
                min: Some(10.0),
                max: Some(19.0),
            },
            RowGroupStats {
                rows: 10,
                min: Some(20.0),
                max: Some(29.0),
            },
            RowGroupStats {
                rows: 10,
                min: Some(30.0),
                max: Some(39.0),
            },
            RowGroupStats {
                rows: 10,
                min: Some(40.0),
                max: Some(49.0),
            },
        ];
        // Front and back edges produce two spans.
        assert_eq!(
            dirty_rg_runs(&stats, &[(5, 8), (42, 48)]),
            vec![(0, 10), (40, 10)]
        );
        // Adjacent dirty RGs coalesce into one span.
        assert_eq!(dirty_rg_runs(&stats, &[(8, 12)]), vec![(0, 20)]);
        // Empty RG inside a dirty pair does not split.
        let mut with_empty = stats.clone();
        with_empty.insert(
            1,
            RowGroupStats {
                rows: 0,
                min: None,
                max: None,
            },
        );
        assert_eq!(dirty_rg_runs(&with_empty, &[(8, 12)]), vec![(0, 20)]);
        // `u32::MAX` boundary does not overflow `merge_windows`.
        assert_eq!(
            merge_windows(vec![
                (u32::MAX - 2, u32::MAX),
                (u32::MAX, u32::MAX),
                (0, 3),
                (4, 6)
            ]),
            vec![(0, 6), (u32::MAX - 2, u32::MAX)]
        );
    }

    #[test]
    fn pruned_pool_matches_unpruned_on_overlapping_multi_rg_and_peak_ranks() {
        let dir =
            std::env::temp_dir().join(format!("mumdia_pool_pruned_ref_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let write_rg = |name: &str, cids: &[u32], marker: f64, scores: Option<&[f64]>| -> String {
            let p = dir.join(name).to_str().unwrap().to_string();
            let mut fields = vec![
                arrow::datatypes::Field::new(
                    "candidate_id",
                    arrow::datatypes::DataType::UInt32,
                    false,
                ),
                arrow::datatypes::Field::new("x", arrow::datatypes::DataType::Float64, false),
            ];
            let mut cols: Vec<arrow::array::ArrayRef> = vec![
                std::sync::Arc::new(UInt32Array::from(cids.to_vec())),
                std::sync::Arc::new(Float64Array::from(
                    cids.iter().map(|&c| c as f64 + marker).collect::<Vec<_>>(),
                )),
            ];
            if let Some(sc) = scores {
                fields.push(arrow::datatypes::Field::new(
                    "prelim_score",
                    arrow::datatypes::DataType::Float64,
                    false,
                ));
                cols.push(std::sync::Arc::new(Float64Array::from(sc.to_vec())));
            }
            let schema = std::sync::Arc::new(arrow::datatypes::Schema::new(fields));
            let batch = arrow::record_batch::RecordBatch::try_new(schema.clone(), cols).unwrap();
            let mut bw = BatchWriter::with_row_group_rows(&p, schema, 4).unwrap();
            bw.write(&batch).unwrap();
            bw.close().unwrap();
            p
        };

        // Band 0: 10 & 11 & 20 deleted by compete; 7 has 3 peak ranks (max 8.0); 6 has -0.0; 8 has NaN.
        let b0_ext = [1, 2, 3, 4, 5, 6, 7, 7, 7, 8, 9, 10, 11, 20];
        let b0_cid = [1, 2, 5, 6, 7, 7, 7, 8, 9];
        let b0_sc = [9.0, 9.0, 5.0, -0.0, 1.0, 8.0, 3.0, f64::NAN, 4.0];
        // Band 1: 5 ties band 0; 6 has +0.0 (loses to band 0); 7 ties band 0 (loses);
        // 8 beats NaN with 2.0; 9 NaN loses to 4.0; 10 kept here; 11 deleted in both; 20 deleted here.
        let b1_ext = [5, 6, 7, 8, 9, 10, 11, 12, 13, 20, 21];
        let b1_cid = [5, 6, 7, 8, 9, 10, 12, 13];
        let b1_sc = [5.0, 0.0, 8.0, 2.0, f64::NAN, 6.0, 9.0, 9.0];
        // Band 2: candidate 20 appears in `competed` ONLY while in bands 0 and 1's `chrom`.
        let b2_ext = [21, 22, 23];
        let b2_cid = [20, 21, 22, 23];
        let b2_sc = [7.0, 9.0, 9.0, 9.0];

        let bands = [
            BandArtifacts {
                psms: write_rg("p_b0_psms.parquet", &b0_ext, 0.0, None),
                chromatograms: write_rg("p_b0_chrom.parquet", &b0_ext, 0.0, None),
                competed: write_rg("p_b0_comp.parquet", &b0_cid, 0.0, Some(&b0_sc)),
            },
            BandArtifacts {
                psms: write_rg("p_b1_psms.parquet", &b1_ext, 0.1, None),
                chromatograms: write_rg("p_b1_chrom.parquet", &b1_ext, 0.1, None),
                competed: write_rg("p_b1_comp.parquet", &b1_cid, 0.1, Some(&b1_sc)),
            },
            BandArtifacts {
                psms: write_rg("p_b2_psms.parquet", &b2_ext, 0.2, None),
                chromatograms: write_rg("p_b2_chrom.parquet", &b2_ext, 0.2, None),
                competed: write_rg("p_b2_comp.parquet", &b2_cid, 0.2, Some(&b2_sc)),
            },
        ];

        // Naive unpruned reference mirroring the pre-LPL-26 algorithm.
        let mut best: HashMap<u32, (usize, f64)> = HashMap::new();
        let mut ref_comp: Vec<HashSet<u32>> = vec![HashSet::new(); bands.len()];
        let mut ref_dups = 0u64;
        for (b, band) in bands.iter().enumerate() {
            let t = TableFile::open(&band.competed).unwrap();
            let cid = t.u32("candidate_id").unwrap();
            let sc = t.f64("prelim_score").unwrap();
            let mut per_band: HashMap<u32, f64> = HashMap::new();
            for (c, s) in cid.iter().zip(&sc) {
                let e = per_band.entry(*c).or_insert(f64::NEG_INFINITY);
                if *s > *e {
                    *e = *s;
                }
            }
            for (g, s) in per_band {
                match best.get(&g) {
                    None => {
                        best.insert(g, (b, s));
                    }
                    Some(&(pb, ps)) => {
                        ref_dups += 1;
                        if s > ps {
                            ref_comp[pb].insert(g);
                            best.insert(g, (b, s));
                        } else {
                            ref_comp[b].insert(g);
                        }
                    }
                }
            }
        }
        let ref_tbl = |pick: fn(&BandArtifacts) -> &String| -> Vec<Vec<u32>> {
            let mut held: Vec<(u32, usize)> = Vec::new();
            for (b, band) in bands.iter().enumerate() {
                for c in TableFile::open(pick(band))
                    .unwrap()
                    .u32("candidate_id")
                    .unwrap()
                {
                    held.push((c, b));
                }
            }
            held.sort_unstable();
            held.dedup();
            let mut out = ref_comp.clone();
            let mut i = 0;
            while i < held.len() {
                let c = held[i].0;
                let mut j = i + 1;
                while j < held.len() && held[j].0 == c {
                    j += 1;
                }
                if j - i > 1 {
                    let keep = best.get(&c).map_or(held[i].1, |&(w, _)| w);
                    for &(_, h) in &held[i..j] {
                        if h != keep {
                            out[h].insert(c);
                        }
                    }
                }
                i = j;
            }
            out.into_iter()
                .map(|s| {
                    let mut v: Vec<u32> = s.into_iter().collect();
                    v.sort_unstable();
                    v
                })
                .collect()
        };
        let to_sorted = |sets: &[HashSet<u32>]| -> Vec<Vec<u32>> {
            sets.iter()
                .map(|s| {
                    let mut v: Vec<u32> = s.iter().copied().collect();
                    v.sort_unstable();
                    v
                })
                .collect()
        };
        let ref_comp_sorted = to_sorted(&ref_comp);
        let ref_chrom_sorted = ref_tbl(|b| &b.chromatograms);
        let ref_psms_sorted = ref_tbl(|b| &b.psms);
        let ref_chrom_only = ref_chrom_sorted.iter().map(|v| v.len() as u64).sum::<u64>()
            - ref_comp_sorted.iter().map(|v| v.len() as u64).sum::<u64>();

        let out = |n: &str| dir.join(n).to_str().unwrap().to_string();
        let (op, oc, ol, ok, ocl) = (
            out("pruned_psms.parquet"),
            out("pruned_chrom.parquet"),
            out("pruned_losers.parquet"),
            out("pruned_comp.parquet"),
            out("pruned_comp_losers.parquet"),
        );
        let stats = run_with_competed_losers(
            PoolParams {
                bands: &bands,
                out_psms: Some(&op),
                out_chromatograms: Some(&oc),
                out_losers: Some(&ol),
                out_competed: Some(&ok),
                bands_disjoint: false,
            },
            Some(&ocl),
        )
        .unwrap();
        assert_eq!(stats.duplicates, ref_dups);
        assert_eq!(stats.chromatogram_only_duplicates, ref_chrom_only);
        assert_eq!(stats.competed_losers, ref_comp_sorted);
        assert_eq!(stats.losers, ref_chrom_sorted);
        let chrom_paths: Vec<String> = bands.iter().map(|b| b.chromatograms.clone()).collect();
        let comp_paths: Vec<String> = bands.iter().map(|b| b.competed.clone()).collect();
        assert_eq!(read_losers(&ol, &chrom_paths).unwrap(), ref_chrom_sorted);
        assert_eq!(read_losers(&ocl, &comp_paths).unwrap(), ref_comp_sorted);

        fn pair_ref<'a>(
            bands: &'a [BandArtifacts],
            sets: &'a [Vec<u32>],
            pick: fn(&BandArtifacts) -> &String,
        ) -> Vec<(&'a str, &'a [u32])> {
            bands
                .iter()
                .zip(sets.iter())
                .map(|(b, l)| (pick(b).as_str(), l.as_slice()))
                .collect()
        }
        let (rp, rc, rk) = (
            out("ref_psms.parquet"),
            out("ref_chrom.parquet"),
            out("ref_comp.parquet"),
        );
        pool_table(&pair_ref(&bands, &ref_psms_sorted, |b| &b.psms), &rp).unwrap();
        pool_table(
            &pair_ref(&bands, &ref_chrom_sorted, |b| &b.chromatograms),
            &rc,
        )
        .unwrap();
        pool_table(&pair_ref(&bands, &ref_comp_sorted, |b| &b.competed), &rk).unwrap();
        assert_eq!(std::fs::read(&op).unwrap(), std::fs::read(&rp).unwrap());
        assert_eq!(std::fs::read(&oc).unwrap(), std::fs::read(&rc).unwrap());
        assert_eq!(std::fs::read(&ok).unwrap(), std::fs::read(&rk).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_rg_stats_and_non_finite_stats_fallback() {
        use mumdia_io::table::RowGroupStats;
        for bad in [
            RowGroupStats {
                rows: 5,
                min: None,
                max: None,
            },
            RowGroupStats {
                rows: 5,
                min: Some(f64::NAN),
                max: Some(10.0),
            },
            RowGroupStats {
                rows: 5,
                min: Some(10.0),
                max: Some(5.0),
            },
        ] {
            assert_eq!(rg_u32_range(&bad), (0, u32::MAX));
            assert_eq!(dirty_rg_runs(&[bad], &[(1, 2)]), vec![(0, 5)]);
        }

        // Disjoint bands still bail when `prelim_score` is missing.
        let dir = std::env::temp_dir().join(format!("mumdia_pool_miss_sc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mk_no_sc = |name: &str, cids: Vec<u32>| -> String {
            let p = dir.join(name).to_str().unwrap().to_string();
            write_table(&p, vec![Col::U32("candidate_id".into(), cids)]).unwrap();
            p
        };
        let bands = [
            BandArtifacts {
                psms: mk_no_sc("a_p.parquet", vec![0, 1]),
                chromatograms: mk_no_sc("a_c.parquet", vec![0, 1]),
                competed: mk_no_sc("a_k.parquet", vec![0, 1]),
            },
            BandArtifacts {
                psms: mk_no_sc("b_p.parquet", vec![10, 11]),
                chromatograms: mk_no_sc("b_c.parquet", vec![10, 11]),
                competed: mk_no_sc("b_k.parquet", vec![10, 11]),
            },
        ];
        let err = run(PoolParams {
            bands: &bands,
            out_psms: None,
            out_chromatograms: None,
            out_losers: None,
            out_competed: None,
            bands_disjoint: false,
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("prelim_score"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn table_losers_run_length_dedup_handles_multi_row_candidates() {
        let dir = std::env::temp_dir().join(format!("mumdia_pool_rldedup_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mk_multi = |name: &str, cids: &[u32], scores: Option<&[f64]>| -> String {
            let p = dir.join(name).to_str().unwrap().to_string();
            let mut fields = vec![arrow::datatypes::Field::new(
                "candidate_id",
                arrow::datatypes::DataType::UInt32,
                false,
            )];
            let mut cols: Vec<arrow::array::ArrayRef> =
                vec![std::sync::Arc::new(UInt32Array::from(cids.to_vec()))];
            if let Some(sc) = scores {
                fields.push(arrow::datatypes::Field::new(
                    "prelim_score",
                    arrow::datatypes::DataType::Float64,
                    false,
                ));
                cols.push(std::sync::Arc::new(Float64Array::from(sc.to_vec())));
            }
            let schema = std::sync::Arc::new(arrow::datatypes::Schema::new(fields));
            let batch = arrow::record_batch::RecordBatch::try_new(schema.clone(), cols).unwrap();
            let mut bw = BatchWriter::with_row_group_rows(&p, schema, 5).unwrap();
            bw.write(&batch).unwrap();
            bw.close().unwrap();
            p
        };
        // 12 contiguous rows per candidate crossing multiple 5-row RGs.
        let mut b0_chrom = vec![0u32; 12];
        b0_chrom.extend(vec![5u32; 12]);
        let mut b1_chrom = vec![5u32; 12];
        b1_chrom.extend(vec![9u32; 12]);
        let bands = [
            BandArtifacts {
                psms: mk_multi("rl_0p.parquet", &b0_chrom, None),
                chromatograms: mk_multi("rl_0c.parquet", &b0_chrom, None),
                competed: mk_multi("rl_0k.parquet", &[0, 5], Some(&[1.0, 2.0])),
            },
            BandArtifacts {
                psms: mk_multi("rl_1p.parquet", &b1_chrom, None),
                chromatograms: mk_multi("rl_1c.parquet", &b1_chrom, None),
                competed: mk_multi("rl_1k.parquet", &[5, 9], Some(&[8.0, 1.0])),
            },
        ];
        let oc = dir.join("rl_out.parquet").to_str().unwrap().to_string();
        let stats = run(PoolParams {
            bands: &bands,
            out_psms: None,
            out_chromatograms: Some(&oc),
            out_losers: None,
            out_competed: None,
            bands_disjoint: false,
        })
        .unwrap();
        assert_eq!(stats.duplicates, 1);
        assert_eq!(stats.losers, vec![vec![5], vec![]]);
        assert_eq!(stats.competed_losers, vec![vec![5], vec![]]);
        let kept = TableFile::open(&oc).unwrap().u32("candidate_id").unwrap();
        assert_eq!(kept.len(), 36);
        assert_eq!(kept.iter().filter(|&&c| c == 5).count(), 12);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
