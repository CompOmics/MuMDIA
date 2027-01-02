//! Human-readable results report: `peptides.tsv` + `proteins.tsv` from the
//! scored PSMs, for users who expect a `report.tsv` analog rather than Parquet.
//!
//! peptides.tsv: one row per confident (target, peptide q <= threshold)
//! peptidoform+charge, best q kept, joined to its quantity. proteins.tsv: one
//! row per confident protein group (pg q <= threshold), joined to its quantity.
//! `run_experiment` is the pooled-rescore counterpart: the same two files for a whole
//! `run-experiment`, selected on the experiment-wide q columns, with one quantity
//! column per run.
//!
//! precursors.tsv: one row per confident (target, `precursor_q` <= threshold)
//! peptidoform+charge, the precursor-level counterpart of peptides.tsv. peptides.tsv is
//! selected on the base-peptide `peptide_q_value`, which is written to each base peptide's
//! single winning row, so it holds about one precursor per peptide; precursors.tsv holds
//! every accepted precursor, with the peptide and protein-group q of the groups it belongs
//! to read from their winning rows.
use std::collections::{HashMap, HashSet};
use std::io::Write;

use anyhow::{anyhow, Context, Result};
use arrow::array::{Array, BooleanArray, Float64Array, Int32Array, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Schema};
use arrow::record_batch::RecordBatch;
use mumdia_io::table::{require_no_nulls, StrBatch, StrInterner, TableFile};

use crate::protein_annotations::{tsv_safe, AnnotationCache, ProteinAnnotations};
use crate::quant_lfq::base_sequence;
use crate::stages::localise::hypotheses;

mod isobars;
mod precursor_long;
pub use isobars::add_isobar_columns;
pub use precursor_long::{write_long_precursors, LongRunInputs};

pub struct ReportParams<'a> {
    pub scored: &'a str,
    pub peptide_quant: Option<&'a str>,
    pub protein_quant: Option<&'a str>,
    pub out_peptides: &'a str,
    pub out_proteins: &'a str,
    /// Where `precursors.tsv` goes; `None` writes only the two files above.
    pub out_precursors: Option<&'a str>,
    pub q_threshold: f64,
    /// The protein annotations (`protein_annotations`: a side table, or a library precursor
    /// table that carries the annotation columns), which fill `protein_ids`, `protein_names`
    /// and `genes`, the last three columns of every row of the three files. `None` leaves
    /// those cells empty; the columns are there either way.
    pub protein_annotations: Option<&'a str>,
}

/// What a report wrote: the rows of `peptides.tsv` and `proteins.tsv`, and of
/// `precursors.tsv` when it was written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReportCounts {
    /// Rows of `peptides.tsv`: precursor-shaped rows selected on `peptide_q_value`.
    pub peptide_rows: u64,
    pub protein_groups: u64,
    /// Rows of `precursors.tsv` (selected on `precursor_q`), `None` when it was not
    /// written (not requested, or a scored table without a `precursor_q` column).
    pub precursor_rows: Option<u64>,
}

/// The `precursors.tsv` header cells every mode starts with.
const PRECURSOR_HEADER_HEAD: &str = "precursor\tstripped_sequence\tcharge\tprecursor_mz\tprotein\t\
     protein_group\tq_value\tpeptide_q_value\tprotein_group_q_value\tscore";

/// The theoretical monoisotopic precursor m/z of `pf` at `charge`, from the shared mass
/// model, or an empty cell when the peptidoform does not parse (a modification the
/// catalogue does not name).
fn precursor_mz_cell(pf: &str, charge: i32) -> String {
    if charge <= 0 {
        return String::new();
    }
    mumdia_core::mass::parse_peptidoform(pf)
        .map(|p| format!("{:.5}", p.precursor_mz(charge)))
        .unwrap_or_default()
}

/// The grouped q every target group carries on its winning row, by group key.
///
/// `rescore` writes a grouped q (`peptide_q_value`, `pg_q_value`) to the single winning
/// row of each group and 1.0 to every other row, so copying the stored cell would give
/// 1.0 to every precursor of an accepted peptide that is not the peptide's winner. This
/// reads the rows whose stored value is below 1.0 (the winners) once, keyed by the
/// group, and keeps the smallest; a group with no such row has q 1.0. Only targets are
/// read: a target and its paired decoy share `base_peptide_id`, and a group a decoy won
/// leaves its targets at 1.0, which is what they are reported at.
struct GroupQ {
    peptide: HashMap<u32, f64>,
    protein_group: HashMap<String, f64>,
}

/// The target rows whose `col` is below 1.0 (the winners of their groups), with that q.
#[cfg(test)]
fn winner_rows(t: &TableFile, target: &[bool], col: &str) -> Result<(Vec<usize>, Vec<f64>)> {
    let (mut rows, mut qs) = (Vec::new(), Vec::new());
    t.visit_f64(col, |first, v| {
        for (k, &q) in v.iter().enumerate() {
            let i = first + k;
            if q < 1.0 && target.get(i).copied().unwrap_or(false) {
                rows.push(i);
                qs.push(q);
            }
        }
        Ok(())
    })?;
    Ok((rows, qs))
}

/// The peptide half of `GroupQ`: each base peptide's `peptide_q_value`, read from its
/// winning target row; a base peptide that is not in the map has q 1.0. The candidate
/// audit gates on it too.
#[cfg(test)]
pub(crate) fn peptide_winner_q(t: &TableFile, target: &[bool]) -> Result<HashMap<u32, f64>> {
    let (rows, qs) = winner_rows(t, target, "peptide_q_value")?;
    let base = t.u32_rows("base_peptide_id", &rows)?;
    let mut peptide: HashMap<u32, f64> = HashMap::new();
    for (b, q) in base.into_iter().zip(qs) {
        let e = peptide.entry(b).or_insert(q);
        *e = e.min(q);
    }
    Ok(peptide)
}

impl GroupQ {
    fn peptide(&self, base: u32) -> f64 {
        self.peptide.get(&base).copied().unwrap_or(1.0)
    }

    fn protein_group(&self, pg: &str) -> f64 {
        self.protein_group.get(pg).copied().unwrap_or(1.0)
    }
}

/// Output of Pass 1 over a scored table: strictly ascending printable row indices, their
/// `is_transferred` flags, and (only for single-run `run()` with `precursors.tsv`) the
/// strictly ascending target rows whose grouped q is below `1.0`.
struct Pass1 {
    rows: Vec<usize>,
    is_transferred: Vec<bool>,
    pep_win_rows: Vec<usize>,
    pg_win_rows: Vec<usize>,
}

/// Columns materialized by Pass 2 for the printable rows only.
struct PrintableRows {
    rows: Vec<usize>,
    is_transferred: Vec<bool>,
    pform: Vec<String>,
    charge: Vec<i32>,
    protein: Vec<String>,
    pep_q: Vec<f64>,
    pg: Vec<String>,
    pg_q: Vec<f64>,
    score: Vec<f64>,
    source: Vec<u32>,
    transfer_q: Vec<f64>,
    prec_q: Vec<f64>,
    base: Vec<u32>,
    apex_rt: Vec<f64>,
}

/// Whether a report asked for `precursors.tsv` can write it from `t`: a scored table
/// from before `precursor_q` existed cannot, and is reported without it, loudly.
fn precursors_writable(t: &TableFile, out: Option<&str>, scored: &str) -> bool {
    match out {
        None => false,
        Some(_) if t.has_column("precursor_q") => true,
        Some(path) => {
            tracing::warn!(
                scored,
                skipped = path,
                "report: the scored table has no `precursor_q` column (written before it \
                 existed); precursors.tsv is not written"
            );
            false
        }
    }
}

/// The rows of `precursors.tsv`, in print order: accepted on `precursor_q` (or
/// transferred, the rule of both other files), best `precursor_q` first (stable, so ties
/// keep file order), unique by (peptidoform, charge).
fn precursor_order(
    pform: &[String],
    charge: &[i32],
    prec_q: &[f64],
    is_transferred: &[bool],
    q_threshold: f64,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..prec_q.len())
        .filter(|&j| is_transferred[j] || prec_q[j] <= q_threshold)
        .collect();
    order.sort_by(|&a, &b| prec_q[a].total_cmp(&prec_q[b]));
    let mut seen: HashSet<(&str, i32)> = HashSet::new();
    order.retain(|&j| seen.insert((pform[j].as_str(), charge[j])));
    order
}

/// The ten cells every `precursors.tsv` row starts with (see [`PRECURSOR_HEADER_HEAD`]).
#[allow(clippy::too_many_arguments)]
fn precursor_head_cells(
    w: &mut impl Write,
    pf: &str,
    charge: i32,
    protein: &str,
    pg: &str,
    prec_q: f64,
    pep_q: f64,
    pg_q: f64,
    score: f64,
) -> Result<()> {
    write!(
        w,
        "{}\t{}\t{charge}\t{}\t{}\t{}\t{prec_q:.6}\t{pep_q:.6}\t{pg_q:.6}\t{score:.4}",
        tsv_safe(pf),
        tsv_safe(&base_sequence(pf)),
        precursor_mz_cell(pf, charge),
        tsv_safe(protein),
        tsv_safe(pg),
    )?;
    Ok(())
}

/// The protein annotations of a report, when it has some.
fn load_annotations(path: Option<&str>) -> Result<Option<ProteinAnnotations>> {
    path.map(ProteinAnnotations::load).transpose()
}

/// The annotation columns' header cells, after every other column. Written with or without
/// annotations, so the three files have one layout whatever the library (#299).
fn annotation_header(w: &mut impl Write) -> Result<()> {
    write!(w, "{}", crate::protein_annotations::TSV_HEADER)?;
    Ok(())
}

/// The annotation cells of a row's `protein` (or `protein_group`) key, empty without
/// annotations.
fn annotation_cells(
    w: &mut impl Write,
    ann: &mut Option<AnnotationCache<'_>>,
    protein: &str,
) -> Result<()> {
    match ann {
        Some(c) => c.write_cells(w, protein)?,
        None => w.write_all(b"\t\t\t")?,
    }
    Ok(())
}

#[cfg(test)]
fn qcell(q: f64) -> String {
    if q.is_nan() {
        String::new()
    } else {
        format!("{q:.1}")
    }
}

fn conf_cell(c: Option<f64>) -> String {
    match c.filter(|v| v.is_finite()) {
        Some(v) => format!("{v:.4}"),
        None => String::new(),
    }
}

#[inline]
fn write_qcell(w: &mut impl Write, q: f64) -> std::io::Result<()> {
    if q.is_nan() {
        Ok(())
    } else {
        write!(w, "{q:.1}")
    }
}

#[inline]
fn write_opt_f64(w: &mut impl Write, v: Option<f64>) -> std::io::Result<()> {
    match v {
        Some(x) => write!(w, "{x:.4}"),
        None => Ok(()),
    }
}
/// One quantity per key of a quant table's rows: a key on one row keeps the value as read,
/// and of several rows of one key the largest positive finite quantity is kept (the last
/// row's value when none has one). Collected into a map directly, the last row won: a
/// trailing row without a quantity replaced a quantity by NaN, where the cross-run
/// normalisation and `quant-lfq` keep the largest of the same rows.
fn largest_quantities<K: std::hash::Hash + Eq>(
    rows: impl Iterator<Item = (K, f64)>,
) -> HashMap<K, f64> {
    let valid = |q: f64| q.is_finite() && q > 0.0;
    let mut out: HashMap<K, f64> = HashMap::new();
    for (k, q) in rows {
        match out.entry(k) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(q);
            }
            std::collections::hash_map::Entry::Occupied(mut e) => {
                let old = *e.get();
                if (valid(q) && (!valid(old) || q > old)) || (!valid(q) && !valid(old)) {
                    e.insert(q);
                }
            }
        }
    }
    out
}

/// Same winning-row selection as [`largest_quantities`], carrying each winning row's
/// `quant_confidence` alongside its quantity so repeated candidates never mix values from
/// different rows.
fn largest_quantities_with_conf<K: std::hash::Hash + Eq>(
    rows: impl Iterator<Item = (K, f64, Option<f64>)>,
) -> HashMap<K, (f64, Option<f64>)> {
    let valid = |q: f64| q.is_finite() && q > 0.0;
    let mut out: HashMap<K, (f64, Option<f64>)> = HashMap::new();
    for (k, q, c) in rows {
        match out.entry(k) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert((q, c));
            }
            std::collections::hash_map::Entry::Occupied(mut e) => {
                let old = e.get().0;
                if (valid(q) && (!valid(old) || q > old)) || (!valid(q) && !valid(old)) {
                    e.insert((q, c));
                }
            }
        }
    }
    out
}

/// Update one cell (initialised to `f64::NAN`) with the exact tie-breaking rule of
/// [`largest_quantities`]: keep the largest positive finite value; if no positive finite value
/// has been seen yet, keep the latest value (including `0.0`, negative, `NaN`, or `Inf`).
/// Because initial `f64::NAN` has `!valid(old)`, a missing key stays `f64::NAN` and any single
/// row overwrites it verbatim — 100% identical to `largest_quantities` + `.unwrap_or(f64::NAN)`.
/// Returns `true` when the cell was updated so paired metadata (e.g. `quant_confidence`) can
/// follow the same winning row.
#[inline]
fn update_largest_quantity(slot: &mut f64, q: f64) -> bool {
    let valid = |v: f64| v.is_finite() && v > 0.0;
    let old = *slot;
    if (valid(q) && (!valid(old) || q > old)) || (!valid(q) && !valid(old)) {
        *slot = q;
        true
    } else {
        false
    }
}

#[inline]
fn is_utf8_or_dict(ty: &DataType) -> bool {
    ty == &DataType::Utf8
        || matches!(
            ty,
            DataType::Dictionary(k, v) if k.as_ref() == &DataType::Int32 && v.as_ref() == &DataType::Utf8
        )
}

fn check_col_type(
    schema: &Schema,
    path: &str,
    name: &str,
    ok: impl Fn(&DataType) -> bool,
    expected: &str,
) -> Result<()> {
    let field = schema
        .field_with_name(name)
        .with_context(|| format!("{path}: missing column '{name}'"))?;
    if !ok(field.data_type()) {
        anyhow::bail!(
            "{path}: column '{name}' is {:?}, expected {expected}",
            field.data_type()
        );
    }
    Ok(())
}

/// The match-between-runs flag of every row, or `None` when the table has never been
/// through `mumdia mbr`.
///
/// Absent means absent; present means readable. A present column of the wrong type used
/// to be swallowed by an `Err(_) => vec![false; n]` arm, so a boolean written as a
/// nullable dtype or as int8 (which `mbr_worker.py` writes through pandas) silently
/// removed EVERY transfer from both TSVs at exit 0, indistinguishable from an MBR run
/// that transferred nothing while the parquet still showed them (docs/31 F2). This is the
/// absent-versus-malformed rule `quant` and `audit` already follow.
fn transfer_flag(t: &TableFile) -> Result<Option<Vec<bool>>> {
    if !t.has_column("is_transferred") {
        return Ok(None);
    }
    let flag = t.bool("is_transferred").with_context(|| {
        "report: `is_transferred` is present but not a boolean column; it is written by \
         `mumdia mbr` and decides which rows are reported"
    })?;
    if flag.len() != t.nrows {
        anyhow::bail!(
            "report: the transfer flag has {} rows against {} scored rows",
            flag.len(),
            t.nrows
        );
    }
    Ok(Some(flag))
}

/// The q each of `rows` was transferred at, or NaN for every row when the table has no
/// `transfer_q` column. A present column must be a float column (see [`transfer_flag`]).
fn transfer_q_rows(t: &TableFile, rows: &[usize]) -> Result<Vec<f64>> {
    if !t.has_column("transfer_q") {
        return Ok(vec![f64::NAN; rows.len()]);
    }
    t.f64_rows("transfer_q", rows)
        .with_context(|| "report: `transfer_q` is present but not a float column")
}

/// Whether `is_transferred` is present; rejects malformed non-boolean columns up front
/// even on 0-row tables (docs/31 F2).
fn check_is_transferred_type(t: &TableFile) -> Result<bool> {
    if !t.has_column("is_transferred") {
        return Ok(false);
    }
    let ty = t.schema.field_with_name("is_transferred")?.data_type();
    if ty != &DataType::Boolean {
        anyhow::bail!(
            "report: `is_transferred` is present but not a boolean column; it is written by \
             `mumdia mbr` and decides which rows are reported"
        );
    }
    Ok(true)
}

/// Whether `transfer_q` is present; rejects malformed non-float columns up front even on
/// 0-row tables or when no rows are printable.
fn check_transfer_q_type(t: &TableFile) -> Result<bool> {
    if !t.has_column("transfer_q") {
        return Ok(false);
    }
    let ty = t.schema.field_with_name("transfer_q")?.data_type();
    if ty != &DataType::Float64 {
        anyhow::bail!("report: `transfer_q` is present but not a float column");
    }
    Ok(true)
}

#[inline]
fn f64_or_nan(arr: &Float64Array, has_nulls: bool, vals: &[f64], k: usize) -> f64 {
    if has_nulls && arr.is_null(k) {
        f64::NAN
    } else {
        vals[k]
    }
}

/// Compare a required `Utf8` or `Dictionary(Int32, Utf8)` column against `needle`, checking
/// every row (including dictionary `key_nulls`, out-of-range keys, and referenced null
/// dictionary values) so null rejection matches `TableFile::str_eq` verbatim.
fn resolve_str_eq_batch(
    col: &arrow::array::ArrayRef,
    needle: &str,
    name: &str,
    path: &str,
    row_offset: usize,
    out: &mut Vec<bool>,
    memo: &mut Vec<u8>,
) -> Result<()> {
    let n = col.len();
    out.clear();
    out.reserve(n);
    match StrBatch::of(col).ok_or_else(|| anyhow!("column '{name}' is not utf8"))? {
        StrBatch::Plain(a) => {
            require_no_nulls(a, name, path, row_offset)?;
            for k in 0..n {
                out.push(a.value(k) == needle);
            }
        }
        StrBatch::Dict {
            keys,
            key_nulls,
            values,
        } => {
            memo.clear();
            memo.resize(values.len(), 0);
            for (k, &raw_key) in keys.iter().enumerate() {
                if key_nulls.is_some_and(|nb| nb.is_null(k)) {
                    anyhow::bail!(
                        "column '{name}' has a NULL at row {}, but it is a required column in \
                         {path}",
                        row_offset + k
                    );
                }
                let idx = usize::try_from(raw_key)
                    .ok()
                    .filter(|&i| i < values.len())
                    .ok_or_else(|| {
                        anyhow!(
                            "column '{name}' has a NULL at row {}, but it is a required column \
                             in {path}",
                            row_offset + k
                        )
                    })?;
                let mut flag = memo[idx];
                if flag == 0 {
                    if values.is_null(idx) {
                        anyhow::bail!(
                            "column '{name}' has a NULL at row {}, but it is a required column \
                             in {path}",
                            row_offset + k
                        );
                    }
                    flag = if values.value(idx) == needle { 2 } else { 1 };
                    memo[idx] = flag;
                }
                out.push(flag == 2);
            }
        }
    }
    Ok(())
}

/// Convert strictly ascending row indices into contiguous `(len, keep)` runs covering
/// `0..total` exactly.
fn rows_to_runs(rows: &[usize], total: usize) -> Vec<(usize, bool)> {
    let mut runs = Vec::new();
    let mut cursor = 0usize;
    let mut i = 0usize;
    while i < rows.len() {
        let start = rows[i];
        debug_assert!(start >= cursor && start < total);
        if start > cursor {
            runs.push((start - cursor, false));
        }
        let mut end = start + 1;
        i += 1;
        while i < rows.len() && rows[i] == end {
            end += 1;
            i += 1;
        }
        runs.push((end - start, true));
        cursor = end;
    }
    if cursor < total {
        runs.push((total - cursor, false));
    }
    runs
}

/// Pass 1 of a report: single multi-column streaming scan (dictionary-decoded `label`)
/// returning strictly ascending printable rows and their transfer flags without allocating
/// any `Vec<bool>` of length `N`. When `collect_winners` is true (single-run `run()` with
/// `precursors.tsv`), also records ascending target winner rows (`q < 1.0`).
fn pass1_scan(
    t: &TableFile,
    q_threshold: f64,
    with_precursors: bool,
    collect_winners: bool,
) -> Result<Pass1> {
    let has_transfer = check_is_transferred_type(t)?;
    check_col_type(&t.schema, t.path(), "label", is_utf8_or_dict, "utf8")?;
    check_col_type(
        &t.schema,
        t.path(),
        "peptide_q_value",
        |ty| ty == &DataType::Float64,
        "f64",
    )?;
    check_col_type(
        &t.schema,
        t.path(),
        "pg_q_value",
        |ty| ty == &DataType::Float64,
        "f64",
    )?;
    if with_precursors {
        check_col_type(
            &t.schema,
            t.path(),
            "precursor_q",
            |ty| ty == &DataType::Float64,
            "f64",
        )?;
    }

    let mut cols = vec!["label", "peptide_q_value", "pg_q_value"];
    if with_precursors {
        cols.push("precursor_q");
    }
    if has_transfer {
        cols.push("is_transferred");
    }
    let reader = t.batches_dict(Some(&cols), REPORT_BATCH_ROWS, &["label"])?;
    let mut rows = Vec::new();
    let mut is_transferred = Vec::new();
    let mut pep_win_rows = Vec::new();
    let mut pg_win_rows = Vec::new();
    let mut is_target = Vec::new();
    let mut label_memo = Vec::new();
    let mut row_offset = 0usize;

    for b in reader {
        let b = b?;
        let label_idx = b.schema().index_of("label")?;
        resolve_str_eq_batch(
            b.column(label_idx),
            "target",
            "label",
            t.path(),
            row_offset,
            &mut is_target,
            &mut label_memo,
        )?;
        let pep_q = col_f64(&b, "peptide_q_value")?;
        let pg_q = col_f64(&b, "pg_q_value")?;
        let prec_q = if with_precursors {
            let a = col_f64(&b, "precursor_q")?;
            Some((a, a.null_count() > 0, a.values()))
        } else {
            None
        };
        let tr = if has_transfer {
            Some(col_bool(&b, "is_transferred", t.path(), row_offset)?)
        } else {
            None
        };
        let pep_hn = pep_q.null_count() > 0;
        let pep_vals = pep_q.values();
        let pg_hn = pg_q.null_count() > 0;
        let pg_vals = pg_q.values();

        for (k, &tgt) in is_target.iter().enumerate() {
            if !tgt {
                continue;
            }
            let pq = f64_or_nan(pep_q, pep_hn, pep_vals, k);
            let pgq = f64_or_nan(pg_q, pg_hn, pg_vals, k);
            let prq = prec_q.map_or(f64::NAN, |(a, hn, vs)| f64_or_nan(a, hn, vs, k));
            let transferred = tr.is_some_and(|a| a.value(k));
            let row_idx = row_offset + k;
            if transferred
                || pq <= q_threshold
                || pgq <= q_threshold
                || (with_precursors && prq <= q_threshold)
            {
                rows.push(row_idx);
                is_transferred.push(transferred);
            }
            if collect_winners {
                if pq < 1.0 {
                    pep_win_rows.push(row_idx);
                }
                if pgq < 1.0 {
                    pg_win_rows.push(row_idx);
                }
            }
        }
        row_offset += b.num_rows();
    }

    Ok(Pass1 {
        rows,
        is_transferred,
        pep_win_rows,
        pg_win_rows,
    })
}

/// Test-compatibility wrapper over [`pass1_scan`].
#[cfg(test)]
fn printable_rows(
    t: &TableFile,
    q_cols: &[&str],
    q_threshold: f64,
) -> Result<(Vec<usize>, Vec<bool>)> {
    let with_prec = q_cols.contains(&"precursor_q");
    let p1 = pass1_scan(t, q_threshold, with_prec, false)?;
    Ok((p1.rows, p1.is_transferred))
}

/// Pass 2 of a report: materialize all printed columns for `p1.rows` in a single multi-column
/// streaming pass, using offset-index page skipping (`batches_selected`) whenever all required
/// non-float columns are proven non-null and the selection is sparse (`rows.len() * 4 <= nrows`).
fn read_printable_rows(
    t: &TableFile,
    p1: Pass1,
    with_source: bool,
    with_precursors: bool,
    want_apex_rt: bool,
) -> Result<PrintableRows> {
    let has_transfer_q = check_transfer_q_type(t)?;
    let has_apex_rt = want_apex_rt && t.has_column("apex_rt");
    check_col_type(
        &t.schema,
        t.path(),
        "peptidoform",
        |ty| ty == &DataType::Utf8,
        "utf8",
    )?;
    check_col_type(
        &t.schema,
        t.path(),
        "charge",
        |ty| ty == &DataType::Int32,
        "i32",
    )?;
    check_col_type(
        &t.schema,
        t.path(),
        "protein",
        |ty| ty == &DataType::Utf8,
        "utf8",
    )?;
    check_col_type(
        &t.schema,
        t.path(),
        "protein_group",
        |ty| ty == &DataType::Utf8,
        "utf8",
    )?;
    check_col_type(
        &t.schema,
        t.path(),
        "peptide_q_value",
        |ty| ty == &DataType::Float64,
        "f64",
    )?;
    check_col_type(
        &t.schema,
        t.path(),
        "pg_q_value",
        |ty| ty == &DataType::Float64,
        "f64",
    )?;
    check_col_type(
        &t.schema,
        t.path(),
        "score",
        |ty| ty == &DataType::Float64,
        "f64",
    )?;
    if with_source {
        check_col_type(
            &t.schema,
            t.path(),
            "source",
            |ty| ty == &DataType::UInt32,
            "u32",
        )?;
    }
    if with_precursors {
        check_col_type(
            &t.schema,
            t.path(),
            "precursor_q",
            |ty| ty == &DataType::Float64,
            "f64",
        )?;
        check_col_type(
            &t.schema,
            t.path(),
            "base_peptide_id",
            |ty| ty == &DataType::UInt32,
            "u32",
        )?;
    }
    if has_apex_rt {
        check_col_type(
            &t.schema,
            t.path(),
            "apex_rt",
            |ty| ty == &DataType::Float64,
            "f64",
        )?;
    }

    let mut req_non_f64 = vec!["peptidoform", "charge", "protein", "protein_group"];
    if with_source {
        req_non_f64.push("source");
    }
    if with_precursors {
        req_non_f64.push("base_peptide_id");
    }
    let mut non_null_ok = t.all_leaves_required();
    if !non_null_ok {
        non_null_ok = true;
        for &c in &req_non_f64 {
            if !t.column_proven_non_null(c)? {
                non_null_ok = false;
                break;
            }
        }
    }

    let m = p1.rows.len();
    let mut out = PrintableRows {
        rows: p1.rows,
        is_transferred: p1.is_transferred,
        pform: Vec::with_capacity(m),
        charge: Vec::with_capacity(m),
        protein: Vec::with_capacity(m),
        pep_q: Vec::with_capacity(m),
        pg: Vec::with_capacity(m),
        pg_q: Vec::with_capacity(m),
        score: Vec::with_capacity(m),
        source: Vec::with_capacity(if with_source { m } else { 0 }),
        transfer_q: if has_transfer_q {
            Vec::with_capacity(m)
        } else {
            vec![f64::NAN; m]
        },
        prec_q: Vec::with_capacity(if with_precursors { m } else { 0 }),
        base: Vec::with_capacity(if with_precursors { m } else { 0 }),
        apex_rt: if want_apex_rt && !has_apex_rt {
            vec![f64::NAN; m]
        } else {
            Vec::with_capacity(if has_apex_rt { m } else { 0 })
        },
    };
    if m == 0 && non_null_ok {
        return Ok(out);
    }

    let mut cols = vec![
        "peptidoform",
        "charge",
        "protein",
        "peptide_q_value",
        "protein_group",
        "pg_q_value",
        "score",
    ];
    if with_source {
        cols.push("source");
    }
    if has_transfer_q {
        cols.push("transfer_q");
    }
    if with_precursors {
        cols.push("precursor_q");
        cols.push("base_peptide_id");
    }
    if has_apex_rt {
        cols.push("apex_rt");
    }

    let path = t.path();
    let push_batch = |b: &RecordBatch,
                      row_offset: usize,
                      all_rows: bool,
                      sel_rows: &[usize],
                      next_keep: &mut usize,
                      out: &mut PrintableRows|
     -> Result<()> {
        let pf = col_str(b, "peptidoform", path, row_offset)?;
        let ch = col_i32(b, "charge", path, row_offset)?;
        let prot = col_str(b, "protein", path, row_offset)?;
        let pq = col_f64(b, "peptide_q_value")?;
        let pg = col_str(b, "protein_group", path, row_offset)?;
        let pgq = col_f64(b, "pg_q_value")?;
        let sc = col_f64(b, "score")?;
        let src = if with_source {
            Some(col_u32(b, "source", path, row_offset)?)
        } else {
            None
        };
        let tq = if has_transfer_q {
            Some(col_f64(b, "transfer_q")?)
        } else {
            None
        };
        let prq = if with_precursors {
            Some(col_f64(b, "precursor_q")?)
        } else {
            None
        };
        let base = if with_precursors {
            Some(col_u32(b, "base_peptide_id", path, row_offset)?)
        } else {
            None
        };
        let rt = if has_apex_rt {
            Some(col_f64(b, "apex_rt")?)
        } else {
            None
        };

        let ch_v = ch.values();
        let pq_hn = pq.null_count() > 0;
        let pq_v = pq.values();
        let pgq_hn = pgq.null_count() > 0;
        let pgq_v = pgq.values();
        let sc_hn = sc.null_count() > 0;
        let sc_v = sc.values();
        let src_v = src.map(|a| a.values());
        let tq_m = tq.map(|a| (a, a.null_count() > 0, a.values()));
        let prq_m = prq.map(|a| (a, a.null_count() > 0, a.values()));
        let base_v = base.map(|a| a.values());
        let rt_m = rt.map(|a| (a, a.null_count() > 0, a.values()));

        let mut push_one = |k: usize| {
            out.pform.push(pf.value(k).to_string());
            out.charge.push(ch_v[k]);
            out.protein.push(prot.value(k).to_string());
            out.pep_q.push(f64_or_nan(pq, pq_hn, pq_v, k));
            out.pg.push(pg.value(k).to_string());
            out.pg_q.push(f64_or_nan(pgq, pgq_hn, pgq_v, k));
            out.score.push(f64_or_nan(sc, sc_hn, sc_v, k));
            if let Some(sv) = src_v {
                out.source.push(sv[k]);
            }
            if let Some((a, hn, vs)) = tq_m {
                out.transfer_q.push(f64_or_nan(a, hn, vs, k));
            }
            if let Some((a, hn, vs)) = prq_m {
                out.prec_q.push(f64_or_nan(a, hn, vs, k));
            }
            if let Some(bv) = base_v {
                out.base.push(bv[k]);
            }
            if let Some((a, hn, vs)) = rt_m {
                out.apex_rt.push(f64_or_nan(a, hn, vs, k));
            }
        };

        if all_rows {
            for k in 0..b.num_rows() {
                push_one(k);
            }
        } else {
            let end = row_offset + b.num_rows();
            while *next_keep < sel_rows.len() && sel_rows[*next_keep] < end {
                push_one(sel_rows[*next_keep] - row_offset);
                *next_keep += 1;
            }
        }
        Ok(())
    };

    let use_selected = non_null_ok && m > 0 && m.saturating_mul(4) <= t.nrows;
    if use_selected {
        let indexed = t.with_offset_index()?;
        let runs = rows_to_runs(&out.rows, t.nrows);
        let reader = indexed.batches_selected(Some(&cols), REPORT_BATCH_ROWS, &runs)?;
        let mut dummy = 0usize;
        for b in reader {
            let b = b?;
            push_batch(&b, 0, true, &[], &mut dummy, &mut out)?;
        }
    } else {
        let sel = std::mem::take(&mut out.rows);
        let mut next_keep = 0usize;
        let mut row_offset = 0usize;
        t.for_each_batch(Some(&cols), REPORT_BATCH_ROWS, |b| {
            push_batch(b, row_offset, false, &sel, &mut next_keep, &mut out)?;
            row_offset += b.num_rows();
            Ok(())
        })?;
        out.rows = sel;
    }

    Ok(out)
}

/// Single-run Pass 2B: read bounded `GroupQ` for `wanted_base` / `wanted_pg` from the sorted
/// union of target winner rows (`q < 1.0`) gathered during Pass 1.
fn read_group_q_single(
    t: &TableFile,
    pep_win_rows: &[usize],
    pg_win_rows: &[usize],
    wanted_base: &HashSet<u32>,
    wanted_pg: &HashSet<&str>,
) -> Result<GroupQ> {
    check_col_type(
        &t.schema,
        t.path(),
        "base_peptide_id",
        |ty| ty == &DataType::UInt32,
        "u32",
    )?;
    check_col_type(
        &t.schema,
        t.path(),
        "protein_group",
        |ty| ty == &DataType::Utf8,
        "utf8",
    )?;
    check_col_type(
        &t.schema,
        t.path(),
        "peptide_q_value",
        |ty| ty == &DataType::Float64,
        "f64",
    )?;
    check_col_type(
        &t.schema,
        t.path(),
        "pg_q_value",
        |ty| ty == &DataType::Float64,
        "f64",
    )?;
    let non_null_ok = t.all_leaves_required()
        || (t.column_proven_non_null("base_peptide_id")?
            && t.column_proven_non_null("protein_group")?);
    let mut peptide: HashMap<u32, f64> = HashMap::new();
    let mut protein_group: HashMap<String, f64> = HashMap::new();
    if non_null_ok && wanted_base.is_empty() && wanted_pg.is_empty() {
        return Ok(GroupQ {
            peptide,
            protein_group,
        });
    }

    // Two-pointer merge of strictly ascending winner rows with 2-bit membership flags.
    let mut win_rows = Vec::with_capacity(pep_win_rows.len().max(pg_win_rows.len()));
    let mut win_flags = Vec::with_capacity(pep_win_rows.len().max(pg_win_rows.len()));
    let (mut i, mut j) = (0usize, 0usize);
    while i < pep_win_rows.len() && j < pg_win_rows.len() {
        match pep_win_rows[i].cmp(&pg_win_rows[j]) {
            std::cmp::Ordering::Less => {
                win_rows.push(pep_win_rows[i]);
                win_flags.push(1u8);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                win_rows.push(pg_win_rows[j]);
                win_flags.push(2u8);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                win_rows.push(pep_win_rows[i]);
                win_flags.push(3u8);
                i += 1;
                j += 1;
            }
        }
    }
    while i < pep_win_rows.len() {
        win_rows.push(pep_win_rows[i]);
        win_flags.push(1u8);
        i += 1;
    }
    while j < pg_win_rows.len() {
        win_rows.push(pg_win_rows[j]);
        win_flags.push(2u8);
        j += 1;
    }
    if non_null_ok && win_rows.is_empty() {
        return Ok(GroupQ {
            peptide,
            protein_group,
        });
    }

    let cols = [
        "base_peptide_id",
        "protein_group",
        "peptide_q_value",
        "pg_q_value",
    ];
    let path = t.path();
    let update_row = |flag: u8,
                      k: usize,
                      base_v: &[u32],
                      pg: &StringArray,
                      pq: &Float64Array,
                      pq_hn: bool,
                      pq_v: &[f64],
                      pgq: &Float64Array,
                      pgq_hn: bool,
                      pgq_v: &[f64],
                      peptide: &mut HashMap<u32, f64>,
                      protein_group: &mut HashMap<String, f64>| {
        if flag & 1 != 0 {
            let b_id = base_v[k];
            if wanted_base.contains(&b_id) {
                let q = f64_or_nan(pq, pq_hn, pq_v, k);
                if q < 1.0 {
                    let e = peptide.entry(b_id).or_insert(q);
                    *e = e.min(q);
                }
            }
        }
        if flag & 2 != 0 {
            let g = pg.value(k);
            if wanted_pg.contains(g) {
                let q = f64_or_nan(pgq, pgq_hn, pgq_v, k);
                if q < 1.0 {
                    if let Some(e) = protein_group.get_mut(g) {
                        *e = e.min(q);
                    } else {
                        protein_group.insert(g.to_string(), q);
                    }
                }
            }
        }
    };

    let mut pos = 0usize;
    if non_null_ok && win_rows.len().saturating_mul(4) <= t.nrows {
        let indexed = t.with_offset_index()?;
        let runs = rows_to_runs(&win_rows, t.nrows);
        let reader = indexed.batches_selected(Some(&cols), REPORT_BATCH_ROWS, &runs)?;
        for b in reader {
            let b = b?;
            let base = col_u32(&b, "base_peptide_id", path, 0)?;
            let pg = col_str(&b, "protein_group", path, 0)?;
            let pq = col_f64(&b, "peptide_q_value")?;
            let pgq = col_f64(&b, "pg_q_value")?;
            let base_v = base.values();
            let pq_hn = pq.null_count() > 0;
            let pq_v = pq.values();
            let pgq_hn = pgq.null_count() > 0;
            let pgq_v = pgq.values();
            for k in 0..b.num_rows() {
                update_row(
                    win_flags[pos],
                    k,
                    base_v,
                    pg,
                    pq,
                    pq_hn,
                    pq_v,
                    pgq,
                    pgq_hn,
                    pgq_v,
                    &mut peptide,
                    &mut protein_group,
                );
                pos += 1;
            }
        }
    } else {
        let mut row_offset = 0usize;
        t.for_each_batch(Some(&cols), REPORT_BATCH_ROWS, |b| {
            let base = col_u32(b, "base_peptide_id", path, row_offset)?;
            let pg = col_str(b, "protein_group", path, row_offset)?;
            let pq = col_f64(b, "peptide_q_value")?;
            let pgq = col_f64(b, "pg_q_value")?;
            let base_v = base.values();
            let pq_hn = pq.null_count() > 0;
            let pq_v = pq.values();
            let pgq_hn = pgq.null_count() > 0;
            let pgq_v = pgq.values();
            let end = row_offset + b.num_rows();
            while pos < win_rows.len() && win_rows[pos] < end {
                let k = win_rows[pos] - row_offset;
                update_row(
                    win_flags[pos],
                    k,
                    base_v,
                    pg,
                    pq,
                    pq_hn,
                    pq_v,
                    pgq,
                    pgq_hn,
                    pgq_v,
                    &mut peptide,
                    &mut protein_group,
                );
                pos += 1;
            }
            row_offset = end;
            Ok(())
        })?;
    }

    Ok(GroupQ {
        peptide,
        protein_group,
    })
}

/// Write the `is_transferred` and `transfer_q` cells of printable row `j` directly to `w`.
#[inline]
fn write_transfer_cells(
    w: &mut impl Write,
    is_transferred: &[bool],
    transfer_q: &[f64],
    j: usize,
) -> std::io::Result<()> {
    if is_transferred[j] {
        if transfer_q[j].is_nan() {
            w.write_all(b"\ttrue\t")
        } else {
            write!(w, "\ttrue\t{:.6}", transfer_q[j])
        }
    } else {
        w.write_all(b"\tfalse\t")
    }
}

/// Write the TSV at `path` through a temporary file published once `body` has written it,
/// like every parquet and json artifact. A truncated parquet fails to open because its footer
/// is missing; a short TSV parses perfectly and simply has fewer rows, a plausible wrong
/// answer, so an interruption must never leave one under the final name.
fn write_tsv(
    path: &str,
    body: impl FnOnce(&mut std::io::BufWriter<std::fs::File>) -> Result<()>,
) -> Result<()> {
    let target = mumdia_io::table::AtomicPath::new(path)?;
    let mut w = std::io::BufWriter::new(std::fs::File::create(target.tmp())?);
    body(&mut w)?;
    w.flush()?;
    drop(w);
    target.publish()
}

/// Rows per batch when streaming scored, LFQ, or localisation tables.
const REPORT_BATCH_ROWS: usize = 1 << 16;

fn col_str<'a>(
    b: &'a RecordBatch,
    name: &str,
    path: &str,
    row_offset: usize,
) -> Result<&'a StringArray> {
    let idx = b.schema().index_of(name)?;
    let a = b
        .column(idx)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| anyhow!("column '{name}' is not utf8"))?;
    require_no_nulls(a, name, path, row_offset)?;
    Ok(a)
}

fn col_opt_str<'a>(b: &'a RecordBatch, name: &str) -> Result<&'a StringArray> {
    let idx = b.schema().index_of(name)?;
    b.column(idx)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| anyhow!("column '{name}' is not utf8"))
}

fn col_i32<'a>(
    b: &'a RecordBatch,
    name: &str,
    path: &str,
    row_offset: usize,
) -> Result<&'a Int32Array> {
    let idx = b.schema().index_of(name)?;
    let a = b
        .column(idx)
        .as_any()
        .downcast_ref::<Int32Array>()
        .ok_or_else(|| anyhow!("column '{name}' is not i32"))?;
    require_no_nulls(a, name, path, row_offset)?;
    Ok(a)
}

fn col_opt_i32<'a>(b: &'a RecordBatch, name: &str) -> Result<&'a Int32Array> {
    let idx = b.schema().index_of(name)?;
    b.column(idx)
        .as_any()
        .downcast_ref::<Int32Array>()
        .ok_or_else(|| anyhow!("column '{name}' is not i32"))
}

fn col_u32<'a>(
    b: &'a RecordBatch,
    name: &str,
    path: &str,
    row_offset: usize,
) -> Result<&'a UInt32Array> {
    let idx = b.schema().index_of(name)?;
    let a = b
        .column(idx)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .ok_or_else(|| anyhow!("column '{name}' is not u32"))?;
    require_no_nulls(a, name, path, row_offset)?;
    Ok(a)
}

fn col_bool<'a>(
    b: &'a RecordBatch,
    name: &str,
    path: &str,
    row_offset: usize,
) -> Result<&'a BooleanArray> {
    let idx = b.schema().index_of(name)?;
    let a = b
        .column(idx)
        .as_any()
        .downcast_ref::<BooleanArray>()
        .ok_or_else(|| anyhow!("column '{name}' is not bool"))?;
    require_no_nulls(a, name, path, row_offset)?;
    Ok(a)
}

fn col_f64<'a>(b: &'a RecordBatch, name: &str) -> Result<&'a Float64Array> {
    let idx = b.schema().index_of(name)?;
    b.column(idx)
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| anyhow!("column '{name}' is not f64"))
}

/// Dense key id per charge state of one peptidoform. Most peptidoforms occur at one charge,
/// so `One` avoids an inner allocation; additional charges promote to `Many`.
enum ChargeSlots {
    One(i32, usize),
    Many(Vec<(i32, usize)>),
}

impl ChargeSlots {
    #[inline]
    fn get(&self, charge: i32) -> Option<usize> {
        match self {
            ChargeSlots::One(z, id) => (*z == charge).then_some(*id),
            ChargeSlots::Many(v) => v.iter().find(|&&(z, _)| z == charge).map(|&(_, id)| id),
        }
    }

    fn get_or_insert(&mut self, charge: i32, next_id: &mut usize) -> usize {
        match self {
            ChargeSlots::One(z, id) => {
                if *z == charge {
                    return *id;
                }
                let first = (*z, *id);
                let new_id = *next_id;
                *next_id += 1;
                *self = ChargeSlots::Many(vec![first, (charge, new_id)]);
                new_id
            }
            ChargeSlots::Many(v) => {
                if let Some(&(_, id)) = v.iter().find(|&&(z, _)| z == charge) {
                    return id;
                }
                let new_id = *next_id;
                *next_id += 1;
                v.push((charge, new_id));
                new_id
            }
        }
    }
}

/// Compact per-key run membership bitset: `words = n_runs.div_ceil(64)` `u64` words per key
/// packed into one flat `Vec<u64>` (1 bit per run, single allocation, arbitrary `n_runs`).
struct RunBitsets {
    words: usize,
    bits: Vec<u64>,
}

impl RunBitsets {
    fn new(n_keys: usize, n_runs: usize) -> Self {
        let words = n_runs.div_ceil(64);
        Self {
            words,
            bits: vec![0u64; n_keys.saturating_mul(words)],
        }
    }

    #[inline]
    fn set(&mut self, key_id: usize, run: usize) {
        if self.words == 0 {
            return;
        }
        self.bits[key_id * self.words + (run / 64)] |= 1u64 << (run % 64);
    }

    #[inline]
    fn count(&self, key_id: usize) -> usize {
        if self.words == 0 {
            return 0;
        }
        let base = key_id * self.words;
        self.bits[base..base + self.words]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum()
    }
}

/// 2-bit packed per-`(key_id, run)` presence/flag grid (4 runs per byte):
/// - `0b00`: `None` (absent -> `"\t"`)
/// - `0b01`: `Some(false)` (present, all `false` -> `"\tfalse"`)
/// - `0b11`: `Some(true)` (present, any `true` -> `"\ttrue"`)
struct FirstPassGrid {
    bytes_per_row: usize,
    data: Vec<u8>,
}

impl FirstPassGrid {
    fn new(n_keys: usize, n_runs: usize) -> Self {
        let bytes_per_row = n_runs.div_ceil(4);
        Self {
            bytes_per_row,
            data: vec![0u8; n_keys.saturating_mul(bytes_per_row)],
        }
    }

    #[inline]
    fn record(&mut self, key_id: usize, run: usize, flag: bool) {
        if self.bytes_per_row == 0 {
            return;
        }
        let bits: u8 = if flag { 0b11 } else { 0b01 };
        let byte_idx = key_id * self.bytes_per_row + (run / 4);
        let shift = (run % 4) * 2;
        self.data[byte_idx] |= bits << shift;
    }

    #[inline]
    fn get(&self, key_id: usize, run: usize) -> Option<bool> {
        if self.bytes_per_row == 0 {
            return None;
        }
        let byte_idx = key_id * self.bytes_per_row + (run / 4);
        let shift = (run % 4) * 2;
        match (self.data[byte_idx] >> shift) & 0b11 {
            0b11 => Some(true),
            0b01 => Some(false),
            _ => None,
        }
    }
}

struct PepRuns<'a> {
    idx: HashMap<&'a str, ChargeSlots>,
    bits: RunBitsets,
}

impl PepRuns<'_> {
    #[inline]
    fn id(&self, pf: &str, charge: i32) -> Option<usize> {
        self.idx.get(pf).and_then(|s| s.get(charge))
    }
}

/// Merged Pass 3 over the pooled scored table: counts in how many runs each printable
/// precursor (`pep_idx`) and printable protein group (`pg_idx`) had a target row accepted on
/// `run_psm_q` (or `is_transferred`), and simultaneously fills bounded [`GroupQ`] when
/// `group_q_want` is `Some((wanted_base, wanted_pg))`. Validates `source < n_runs` on every
/// accepted target row in file order, matching the one-pass report's exact error and row index.
fn count_runs_and_group_q(
    t: &TableFile,
    n_runs: usize,
    q_threshold: f64,
    pep_idx: &HashMap<&str, ChargeSlots>,
    n_pep_keys: usize,
    pg_idx: &HashMap<&str, usize>,
    group_q_want: Option<(&HashSet<u32>, &HashSet<&str>)>,
) -> Result<(RunBitsets, RunBitsets, Option<GroupQ>)> {
    let has_transfer = check_is_transferred_type(t)?;
    let with_group_q = group_q_want.is_some();
    check_col_type(&t.schema, t.path(), "label", is_utf8_or_dict, "utf8")?;
    check_col_type(
        &t.schema,
        t.path(),
        "run_psm_q",
        |ty| ty == &DataType::Float64,
        "f64",
    )?;
    check_col_type(
        &t.schema,
        t.path(),
        "source",
        |ty| ty == &DataType::UInt32,
        "u32",
    )?;
    check_col_type(
        &t.schema,
        t.path(),
        "peptidoform",
        |ty| ty == &DataType::Utf8,
        "utf8",
    )?;
    check_col_type(
        &t.schema,
        t.path(),
        "charge",
        |ty| ty == &DataType::Int32,
        "i32",
    )?;
    check_col_type(
        &t.schema,
        t.path(),
        "protein_group",
        |ty| ty == &DataType::Utf8,
        "utf8",
    )?;
    if with_group_q {
        check_col_type(
            &t.schema,
            t.path(),
            "peptide_q_value",
            |ty| ty == &DataType::Float64,
            "f64",
        )?;
        check_col_type(
            &t.schema,
            t.path(),
            "pg_q_value",
            |ty| ty == &DataType::Float64,
            "f64",
        )?;
        check_col_type(
            &t.schema,
            t.path(),
            "base_peptide_id",
            |ty| ty == &DataType::UInt32,
            "u32",
        )?;
    }
    let mut cols = vec![
        "label",
        "run_psm_q",
        "source",
        "peptidoform",
        "charge",
        "protein_group",
    ];
    if has_transfer {
        cols.push("is_transferred");
    }
    if with_group_q {
        cols.push("peptide_q_value");
        cols.push("pg_q_value");
        cols.push("base_peptide_id");
    }
    let mut pep_bits = RunBitsets::new(n_pep_keys, n_runs);
    let mut pg_bits = RunBitsets::new(pg_idx.len(), n_runs);
    let mut group_pep: HashMap<u32, f64> = HashMap::new();
    let mut group_pg: HashMap<String, f64> = HashMap::new();
    let mut is_target = Vec::new();
    let mut label_memo = Vec::new();
    let mut row_offset = 0usize;
    let reader = t.batches_dict(Some(&cols), REPORT_BATCH_ROWS, &["label"])?;
    for b in reader {
        let b = b?;
        let label_idx = b.schema().index_of("label")?;
        resolve_str_eq_batch(
            b.column(label_idx),
            "target",
            "label",
            t.path(),
            row_offset,
            &mut is_target,
            &mut label_memo,
        )?;
        let run_q = col_f64(&b, "run_psm_q")?;
        let src = col_u32(&b, "source", t.path(), row_offset)?;
        let pf = col_str(&b, "peptidoform", t.path(), row_offset)?;
        let ch = col_i32(&b, "charge", t.path(), row_offset)?;
        let pg = col_str(&b, "protein_group", t.path(), row_offset)?;
        let tr = if has_transfer {
            Some(col_bool(&b, "is_transferred", t.path(), row_offset)?)
        } else {
            None
        };
        let gq_cols = if with_group_q {
            let pq = col_f64(&b, "peptide_q_value")?;
            let pgq = col_f64(&b, "pg_q_value")?;
            let base = col_u32(&b, "base_peptide_id", t.path(), row_offset)?;
            Some((
                pq,
                pq.null_count() > 0,
                pq.values(),
                pgq,
                pgq.null_count() > 0,
                pgq.values(),
                base.values(),
            ))
        } else {
            None
        };
        let run_q_has_nulls = run_q.null_count() > 0;
        let run_q_vals = run_q.values();
        let src_vals = src.values();
        let ch_vals = ch.values();
        for (k, &tgt) in is_target.iter().enumerate() {
            if !tgt {
                continue;
            }
            if let (
                Some((wanted_base, wanted_pg)),
                Some((pq, pq_hn, pq_v, pgq, pgq_hn, pgq_v, base_v)),
            ) = (group_q_want, gq_cols)
            {
                let p_val = f64_or_nan(pq, pq_hn, pq_v, k);
                if p_val < 1.0 {
                    let b_id = base_v[k];
                    if wanted_base.contains(&b_id) {
                        let e = group_pep.entry(b_id).or_insert(p_val);
                        *e = e.min(p_val);
                    }
                }
                let g_val = f64_or_nan(pgq, pgq_hn, pgq_v, k);
                if g_val < 1.0 {
                    let pg_str = pg.value(k);
                    if wanted_pg.contains(pg_str) {
                        if let Some(e) = group_pg.get_mut(pg_str) {
                            *e = e.min(g_val);
                        } else {
                            group_pg.insert(pg_str.to_string(), g_val);
                        }
                    }
                }
            }
            let transferred = tr.is_some_and(|a| a.value(k));
            let q_ok = (!run_q_has_nulls || !run_q.is_null(k)) && run_q_vals[k] <= q_threshold;
            if !(transferred || q_ok) {
                continue;
            }
            let s = src_vals[k] as usize;
            if s >= n_runs {
                anyhow::bail!(
                    "experiment report: row {} of {} has source {s} but only {n_runs} run names \
                     were given",
                    row_offset + k,
                    t.path()
                );
            }
            if let Some(id) = pep_idx
                .get(pf.value(k))
                .and_then(|slots| slots.get(ch_vals[k]))
            {
                pep_bits.set(id, s);
            }
            let pg_val = pg.value(k);
            if !pg_val.is_empty() {
                if let Some(&id) = pg_idx.get(pg_val) {
                    pg_bits.set(id, s);
                }
            }
        }
        row_offset += b.num_rows();
    }
    let groups = with_group_q.then_some(GroupQ {
        peptide: group_pep,
        protein_group: group_pg,
    });
    Ok((pep_bits, pg_bits, groups))
}

/// Stream cross-run protein MaxLFQ matrix (`protein_group`, `run`, `quantity`) into a flat
/// `pg_idx.len() * n_runs` table (`f64::NAN` for missing), retaining only printable protein
/// groups. Uses a zero-allocation contiguous-key cache inside each batch.
fn load_prot_lfq(path: &str, pg_idx: &HashMap<&str, usize>, n_runs: usize) -> Result<Vec<f64>> {
    let l = TableFile::open(path)?;
    let mut vals = vec![f64::NAN; pg_idx.len().saturating_mul(n_runs)];
    let mut row_offset = 0usize;
    l.for_each_batch(
        Some(&["protein_group", "run", "quantity"]),
        REPORT_BATCH_ROWS,
        |b| {
            let lg = col_str(b, "protein_group", l.path(), row_offset)?;
            let lr = col_i32(b, "run", l.path(), row_offset)?;
            let lq = col_f64(b, "quantity")?;
            let lr_vals = lr.values();
            let lq_vals = lq.values();
            let lq_has_nulls = lq.null_count() > 0;
            let mut prev_pg: Option<(&str, Option<usize>)> = None;
            for k in 0..b.num_rows() {
                let r = lr_vals[k];
                if r < 0 || r as usize >= n_runs {
                    continue;
                }
                let key = lg.value(k);
                let id = match prev_pg {
                    Some((pk, pid)) if pk == key => pid,
                    _ => {
                        let pid = pg_idx.get(key).copied();
                        prev_pg = Some((key, pid));
                        pid
                    }
                };
                if let Some(id) = id {
                    let q = if lq_has_nulls && lq.is_null(k) {
                        f64::NAN
                    } else {
                        lq_vals[k]
                    };
                    vals[id * n_runs + r as usize] = q;
                }
            }
            row_offset += b.num_rows();
            Ok(())
        },
    )?;
    Ok(vals)
}

/// Stream cross-run precursor LFQ matrix (`group`, `charge`, `run`, `quantity`) into a flat
/// `n_precs * n_runs` table (`f64::NAN` for missing), retaining only printed precursors.
/// Uses a zero-allocation contiguous-key cache inside each batch.
fn load_prec_lfq(
    path: &str,
    prec_idx: &HashMap<&str, ChargeSlots>,
    n_precs: usize,
    n_runs: usize,
) -> Result<Vec<f64>> {
    let l = TableFile::open(path)?;
    let mut vals = vec![f64::NAN; n_precs.saturating_mul(n_runs)];
    let mut row_offset = 0usize;
    l.for_each_batch(
        Some(&["group", "charge", "run", "quantity"]),
        REPORT_BATCH_ROWS,
        |b| {
            let lg = col_str(b, "group", l.path(), row_offset)?;
            let lz = col_i32(b, "charge", l.path(), row_offset)?;
            let lr = col_i32(b, "run", l.path(), row_offset)?;
            let lq = col_f64(b, "quantity")?;
            let lz_vals = lz.values();
            let lr_vals = lr.values();
            let lq_vals = lq.values();
            let lq_has_nulls = lq.null_count() > 0;
            let mut prev_key: Option<(&str, i32, Option<usize>)> = None;
            for k in 0..b.num_rows() {
                let r = lr_vals[k];
                if r < 0 || r as usize >= n_runs {
                    continue;
                }
                let key = lg.value(k);
                let z = lz_vals[k];
                let pos = match prev_key {
                    Some((pk, pz, ppos)) if pk == key && pz == z => ppos,
                    _ => {
                        let ppos = prec_idx.get(key).and_then(|slots| slots.get(z));
                        prev_key = Some((key, z, ppos));
                        ppos
                    }
                };
                if let Some(pos) = pos {
                    let q = if lq_has_nulls && lq.is_null(k) {
                        f64::NAN
                    } else {
                        lq_vals[k]
                    };
                    vals[pos * n_runs + r as usize] = q;
                }
            }
            row_offset += b.num_rows();
            Ok(())
        },
    )?;
    Ok(vals)
}

type PepQuantCols = (Option<Vec<f64>>, Option<FirstPassGrid>, Option<Vec<f64>>);

/// Stream per-run `peptide_quant.parquet` tables once into a flat `n_keys * n_runs` quantity
/// matrix (initialised to `f64::NAN`), an optional 2-bit packed [`FirstPassGrid`] when every
/// table carries `first_pass_id`, and an optional flat `n_keys * n_runs` `quant_confidence`
/// matrix (`f64::NAN` for missing/null) when every table carries `quant_confidence`, probing
/// `pep_idx` with zero `String` allocations.
///
/// Opens every file once so `all_flagged` and `all_conf` are known before scanning, and
/// validates column types and non-nullability on every batch even when `n_keys == 0`. Returns
/// `(Some(..), .., ..)` whenever `paths` is non-empty so headers are still emitted on empty
/// reports.
fn load_pep_quant_and_first(
    paths: &[String],
    pep_idx: &HashMap<&str, ChargeSlots>,
    n_keys: usize,
) -> Result<PepQuantCols> {
    if paths.is_empty() {
        return Ok((None, None, None));
    }
    let n_runs = paths.len();
    let files: Vec<TableFile> = paths
        .iter()
        .map(|p| TableFile::open(p))
        .collect::<Result<_>>()?;
    let first_pass_col = crate::stages::quant::FIRST_PASS_ID;
    let conf_col = crate::stages::quant::QUANT_CONFIDENCE;
    let all_flagged = files.iter().all(|q| q.has_column(first_pass_col));
    let all_conf = files.iter().all(|q| q.has_column(conf_col));
    if all_conf {
        for q in &files {
            let ty = q.schema.field_with_name(conf_col)?.data_type();
            if ty != &DataType::Float64 {
                anyhow::bail!(
                    "experiment report: `{conf_col}` of {} is present but not a float column",
                    q.path()
                );
            }
        }
    }
    let mut quant = vec![f64::NAN; n_keys.saturating_mul(n_runs)];
    let mut first = all_flagged.then(|| FirstPassGrid::new(n_keys, n_runs));
    let mut conf = all_conf.then(|| vec![f64::NAN; n_keys.saturating_mul(n_runs)]);
    let mut cols = vec!["peptidoform", "charge", "quantity"];
    if all_flagged {
        cols.push(first_pass_col);
    }
    if all_conf {
        cols.push(conf_col);
    }
    for (r, q) in files.into_iter().enumerate() {
        let mut row_offset = 0usize;
        q.for_each_batch(Some(&cols), REPORT_BATCH_ROWS, |b| {
            let pf = col_str(b, "peptidoform", q.path(), row_offset)?;
            let ch = col_i32(b, "charge", q.path(), row_offset)?;
            let qq = col_f64(b, "quantity")?;
            let qf = if all_flagged {
                Some(
                    col_bool(b, first_pass_col, q.path(), row_offset).with_context(|| {
                        format!(
                            "experiment report: `{first_pass_col}` of {} is present but not a \
                             boolean column",
                            q.path()
                        )
                    })?,
                )
            } else {
                None
            };
            let qconf = if all_conf {
                Some(col_f64(b, conf_col).with_context(|| {
                    format!(
                        "experiment report: `{conf_col}` of {} is present but not a float column",
                        q.path()
                    )
                })?)
            } else {
                None
            };
            if n_keys > 0 {
                let ch_vals = ch.values();
                let qq_vals = qq.values();
                let qq_has_nulls = qq.null_count() > 0;
                for k in 0..b.num_rows() {
                    if let Some(id) = pep_idx.get(pf.value(k)).and_then(|s| s.get(ch_vals[k])) {
                        let v = if qq_has_nulls && qq.is_null(k) {
                            f64::NAN
                        } else {
                            qq_vals[k]
                        };
                        let slot = id * n_runs + r;
                        if update_largest_quantity(&mut quant[slot], v) {
                            if let Some(ref mut cvals) = conf {
                                let qc_arr = qconf.expect("qconf present when all_conf");
                                cvals[slot] = if qc_arr.null_count() > 0 && qc_arr.is_null(k) {
                                    f64::NAN
                                } else {
                                    qc_arr.value(k)
                                };
                            }
                        }
                        if let Some(ref mut grid) = first {
                            grid.record(id, r, qf.expect("qf present when all_flagged").value(k));
                        }
                    }
                }
            }
            row_offset += b.num_rows();
            Ok(())
        })?;
    }
    Ok((Some(quant), first, conf))
}

/// Stream one float column `col_name` across `paths` into a flat `n_keys * paths.len()` matrix
/// (initialised to `f64::NAN`), keeping only keys in `key_idx` using [`update_largest_quantity`].
/// Shared by `precursors.tsv` (`quantity_normalised`) and `sites.tsv` (`quantity`).
fn load_quant_column(
    paths: &[String],
    col_name: &str,
    key_idx: &HashMap<&str, ChargeSlots>,
    n_keys: usize,
) -> Result<Vec<f64>> {
    let n_runs = paths.len();
    let mut vals = vec![f64::NAN; n_keys.saturating_mul(n_runs)];
    for (r, path) in paths.iter().enumerate() {
        let q = TableFile::open(path)?;
        let mut row_offset = 0usize;
        q.for_each_batch(
            Some(&["peptidoform", "charge", col_name]),
            REPORT_BATCH_ROWS,
            |b| {
                let pf = col_str(b, "peptidoform", q.path(), row_offset)?;
                let ch = col_i32(b, "charge", q.path(), row_offset)?;
                let qq = col_f64(b, col_name)?;
                if n_keys > 0 {
                    let ch_vals = ch.values();
                    let qq_vals = qq.values();
                    let qq_has_nulls = qq.null_count() > 0;
                    for k in 0..b.num_rows() {
                        if let Some(id) = key_idx.get(pf.value(k)).and_then(|s| s.get(ch_vals[k])) {
                            let v = if qq_has_nulls && qq.is_null(k) {
                                f64::NAN
                            } else {
                                qq_vals[k]
                            };
                            update_largest_quantity(&mut vals[id * n_runs + r], v);
                        }
                    }
                }
                row_offset += b.num_rows();
                Ok(())
            },
        )?;
    }
    Ok(vals)
}

/// Printable `(source_or_0, peptidoform, charge)` keys retained by `Localisation::lookup`.
/// Keyed by `&str` peptidoform so probing during batch reads allocates nothing.
struct SiteFilter<'a> {
    by_pf: HashMap<&'a str, Vec<(u32, i32)>>,
}

impl<'a> SiteFilter<'a> {
    fn new() -> Self {
        Self {
            by_pf: HashMap::new(),
        }
    }

    fn insert(&mut self, source: u32, pf: &'a str, charge: i32) {
        let v = self.by_pf.entry(pf).or_default();
        if !v.contains(&(source, charge)) {
            v.push((source, charge));
        }
    }

    #[inline]
    fn contains(&self, source: u32, pf: &str, charge: i32) -> bool {
        self.by_pf
            .get(pf)
            .is_some_and(|v| v.contains(&(source, charge)))
    }
}

/// Write peptides.tsv + proteins.tsv from a scored PSM table. Returns the row counts at
/// the FDR threshold.
///
/// Two passes (`printable_rows`): the rows that can be printed first, then their printed
/// columns only. The loops below run over those rows in file order, and `sort_by` is
/// stable, so sorting them by q gives exactly their order in the stable sort of all rows
/// that the one-pass report did; the rows it skipped were never written, so both TSVs
/// are byte-identical to its output.
///
/// `loc`, the `localise` stage's tables, adds three `peptides.tsv` columns
/// (`site_probability`, `localised`, `best_site_peptidoform`) and `sites.tsv`; `None`
/// writes neither.
///
/// With `out_precursors`, also `precursors.tsv`. Its rows are added to the printable set
/// of pass 1 (`precursor_q` joins the q columns), which leaves both other files
/// byte-identical: every loop below filters on its own q before it prints or dedups, and
/// the stable sorts keep the relative order of the rows each one prints.
pub fn run(p: ReportParams, loc: Option<&Localisation>) -> Result<ReportCounts> {
    let t = TableFile::open(p.scored)?;
    let ann = load_annotations(p.protein_annotations)?;
    let mut ann_cache = ann.as_ref().map(AnnotationCache::new);
    let with_precursors = precursors_writable(&t, p.out_precursors, p.scored);
    // Match-between-runs acceptance, when this table has been through `mumdia mbr`.
    // MBR lowers the three PSM-level q columns and neither of the two grouped columns
    // this stage filters on, so without this a `mumdia mbr` followed by `mumdia report`
    // showed no transfers at all. Same contract as `quant`: a transfer has already
    // passed `mbr.q_transfer`, and a decoy is still never reported.
    let mut p1 = pass1_scan(&t, p.q_threshold, with_precursors, with_precursors)?;
    let pep_win_rows = std::mem::take(&mut p1.pep_win_rows);
    let pg_win_rows = std::mem::take(&mut p1.pg_win_rows);
    let PrintableRows {
        rows,
        is_transferred,
        pform,
        charge,
        protein,
        pep_q,
        pg,
        pg_q,
        score,
        transfer_q,
        prec_q,
        base,
        apex_rt,
        ..
    } = read_printable_rows(&t, p1, false, with_precursors, with_precursors)?;
    let m = rows.len();
    // Every printable row is a target (pass 1), so this is the one-pass rule
    // `label == "target" && (is_transferred || q <= threshold)` on them.
    let accepted = |j: usize, q: &[f64]| is_transferred[j] || q[j] <= p.q_threshold;
    let prec_order_and_groups = if with_precursors {
        let ord = precursor_order(&pform, &charge, &prec_q, &is_transferred, p.q_threshold);
        let wanted_base: HashSet<u32> = ord.iter().map(|&j| base[j]).collect();
        let wanted_pg: HashSet<&str> = ord.iter().map(|&j| pg[j].as_str()).collect();
        let groups =
            read_group_q_single(&t, &pep_win_rows, &pg_win_rows, &wanted_base, &wanted_pg)?;
        drop(wanted_base);
        drop(wanted_pg);
        Some((ord, groups))
    } else {
        None
    };
    drop(pep_win_rows);
    drop(pg_win_rows);

    let conf_col = crate::stages::quant::QUANT_CONFIDENCE;
    let (pep_quant, pep_conf) = match p.peptide_quant {
        Some(path) => {
            let q = TableFile::open(path)?;
            let qp = q.str("peptidoform")?;
            let qc = q.i32("charge")?;
            let qq = q.f64("quantity")?;
            if q.has_column(conf_col) {
                let qconf = q.opt_f64(conf_col).with_context(|| {
                    format!("report: `{conf_col}` of {path} is present but not a float column")
                })?;
                let both = largest_quantities_with_conf(
                    (0..q.nrows).map(|i| ((qp[i].clone(), qc[i]), qq[i], qconf[i])),
                );
                let mut mq = HashMap::with_capacity(both.len());
                let mut mc = HashMap::with_capacity(both.len());
                for (k, (qv, cv)) in both {
                    mq.insert(k.clone(), qv);
                    mc.insert(k, cv);
                }
                (mq, Some(mc))
            } else {
                (
                    largest_quantities((0..q.nrows).map(|i| ((qp[i].clone(), qc[i]), qq[i]))),
                    None,
                )
            }
        }
        None => (HashMap::new(), None),
    };
    let prot_quant: HashMap<String, f64> = match p.protein_quant {
        Some(path) => {
            let q = TableFile::open(path)?;
            let qg = q.str("protein_group")?;
            let qq = q.f64("quantity")?;
            largest_quantities((0..q.nrows).map(|i| (qg[i].clone(), qq[i])))
        }
        None => HashMap::new(),
    };

    // Pre-filter localisation lookup to the printable precursors of peptides.tsv / precursors.tsv.
    let site_cells = match loc {
        Some(l) => {
            let mut wanted = SiteFilter::new();
            for j in 0..m {
                if accepted(j, &pep_q) || (with_precursors && accepted(j, &prec_q)) {
                    wanted.insert(0, &pform[j], charge[j]);
                }
            }
            Some(l.lookup(false, Some(&wanted))?)
        }
        None => None,
    };

    // Peptides, best q first, unique by (peptidoform, charge); filter before sorting.
    let mut order: Vec<usize> = (0..m).filter(|&j| accepted(j, &pep_q)).collect();
    order.sort_by(|&a, &b| pep_q[a].total_cmp(&pep_q[b]));
    let mut seen: HashSet<(&str, i32)> = HashSet::new();
    let mut seen_strip: HashSet<String> = HashSet::new();
    let mut npep = 0u64;
    write_tsv(p.out_peptides, |w| {
        // The row unit here is the precursor (peptidoform + charge), NOT the stripped
        // sequence; the header and the returned count reflect that.
        write!(
            w,
            "precursor\tstripped_sequence\tcharge\tprotein\tq_value\tscore\tquantity\t\
             is_transferred\ttransfer_q"
        )?;
        if let Some(c) = &site_cells {
            write!(w, "{}", c.header())?;
        }
        annotation_header(w)?;
        writeln!(w)?;
        for &j in &order {
            if !seen.insert((pform[j].as_str(), charge[j])) {
                continue;
            }
            let stripped = base_sequence(&pform[j]);
            seen_strip.insert(stripped.clone());
            let key = (pform[j].clone(), charge[j]);
            let qv = pep_quant.get(&key).copied().unwrap_or(f64::NAN);
            write!(
                w,
                "{}\t{}\t{}\t{}\t{:.6}\t{:.4}\t",
                tsv_safe(&pform[j]),
                tsv_safe(&stripped),
                charge[j],
                tsv_safe(&protein[j]),
                pep_q[j],
                score[j],
            )?;
            write_qcell(w, qv)?;
            write_transfer_cells(w, &is_transferred, &transfer_q, j)?;
            if let Some(cells) = &site_cells {
                write!(w, "{}", cells.cells(0, &pform[j], charge[j]))?;
            }
            annotation_cells(w, &mut ann_cache, &protein[j])?;
            writeln!(w)?;
            npep += 1;
        }
        Ok(())
    })?;
    let n_stripped = seen_strip.len() as u64;
    drop(order);
    drop(seen);
    drop(seen_strip);
    drop(pep_q);

    // Protein groups, best q first, unique; filter before sorting.
    let mut porder: Vec<usize> = (0..m)
        .filter(|&j| accepted(j, &pg_q) && !pg[j].is_empty())
        .collect();
    porder.sort_by(|&a, &b| pg_q[a].total_cmp(&pg_q[b]));
    let mut pseen: HashSet<&str> = HashSet::new();
    let mut nprot = 0u64;
    write_tsv(p.out_proteins, |w2| {
        write!(
            w2,
            "protein_group\tq_value\tquantity\tis_transferred\ttransfer_q"
        )?;
        annotation_header(w2)?;
        writeln!(w2)?;
        for &j in &porder {
            if !pseen.insert(pg[j].as_str()) {
                continue;
            }
            let qv = prot_quant.get(&pg[j]).copied().unwrap_or(f64::NAN);
            write!(w2, "{}\t{:.6}\t", tsv_safe(&pg[j]), pg_q[j])?;
            write_qcell(w2, qv)?;
            write_transfer_cells(w2, &is_transferred, &transfer_q, j)?;
            annotation_cells(w2, &mut ann_cache, &pg[j])?;
            writeln!(w2)?;
            nprot += 1;
        }
        Ok(())
    })?;
    drop(porder);
    drop(pseen);
    drop(pg_q);
    drop(prot_quant);

    // Precursors: every accepted (peptidoform, charge) on `precursor_q`, with the q of
    // its base peptide and protein group read from their winning rows.
    let mut nprec: Option<u64> = None;
    if let (Some(out), Some((order, groups))) = (p.out_precursors, &prec_order_and_groups) {
        write_tsv(out, |w3| {
            write!(w3, "{PRECURSOR_HEADER_HEAD}\tapex_rt\tquantity")?;
            if pep_conf.is_some() {
                write!(w3, "\tquant_confidence")?;
            }
            write!(w3, "\tis_transferred\ttransfer_q")?;
            if let Some(c) = &site_cells {
                write!(w3, "{}", c.header())?;
            }
            annotation_header(w3)?;
            writeln!(w3)?;
            for &j in order {
                precursor_head_cells(
                    w3,
                    &pform[j],
                    charge[j],
                    &protein[j],
                    &pg[j],
                    prec_q[j],
                    groups.peptide(base[j]),
                    groups.protein_group(&pg[j]),
                    score[j],
                )?;
                if apex_rt[j].is_finite() {
                    write!(w3, "\t{:.2}\t", apex_rt[j])?;
                } else {
                    w3.write_all(b"\t\t")?;
                }
                let key = (pform[j].clone(), charge[j]);
                let qv = pep_quant.get(&key).copied().unwrap_or(f64::NAN);
                write_qcell(w3, qv)?;
                if let Some(cm) = &pep_conf {
                    write!(w3, "\t{}", conf_cell(cm.get(&key).copied().flatten()))?;
                }
                write_transfer_cells(w3, &is_transferred, &transfer_q, j)?;
                if let Some(cells) = &site_cells {
                    write!(w3, "{}", cells.cells(0, &pform[j], charge[j]))?;
                }
                annotation_cells(w3, &mut ann_cache, &protein[j])?;
                writeln!(w3)?;
            }
            Ok(())
        })?;
        nprec = Some(order.len() as u64);
    }

    drop(site_cells);
    drop(prec_order_and_groups);
    drop(prec_q);
    drop(base);
    drop(apex_rt);
    drop(pform);
    drop(charge);
    drop(protein);
    drop(pg);
    drop(score);
    drop(transfer_q);
    drop(is_transferred);
    drop(rows);
    drop(ann_cache);
    drop(ann);

    if let Some(l) = loc {
        // the one run's quantities, when the report has them
        let quant: Vec<SiteQuant> = p
            .peptide_quant
            .map(|_| ("quantity".to_string(), &pep_quant))
            .into_iter()
            .collect();
        l.write_sites(&quant)?;
    }
    tracing::info!(
        precursors = npep,
        stripped_sequences = n_stripped,
        protein_groups = nprot,
        printable_rows = m,
        scored_rows = t.nrows,
        "report: done (peptides.tsv rows are precursors, not stripped sequences)"
    );
    if let Some(n) = nprec {
        tracing::info!(
            precursors_at_precursor_q = n,
            "report: precursors.tsv (rows selected on precursor_q)"
        );
    }
    Ok(ReportCounts {
        peptide_rows: npep,
        protein_groups: nprot,
        precursor_rows: nprec,
    })
}

/// Inputs for the experiment-wide report `run-experiment` writes at its root.
pub struct ExperimentReportParams<'a> {
    /// The pooled scored table: every run's PSMs with `source` = run index and the
    /// grouped q columns assigned experiment-wide (the MBR-rescued table when MBR ran).
    pub scored: &'a str,
    /// Run names in `source` order; they name the per-run quantity columns.
    pub run_names: &'a [String],
    /// Per-run `peptide_quant.parquet`, in `source` order: the same per-run precursor
    /// quantities the single-run report shows. Empty writes no quantity columns.
    pub peptide_quants: &'a [String],
    /// The cross-run protein matrix (`lfq_maxlfq.parquet`: protein_group, run, quantity),
    /// whose normalised MaxLFQ quantities fill the per-run protein columns.
    pub protein_lfq: Option<&'a str>,
    /// The cross-run precursor matrix (`lfq_maxlfq.parquet.precursor.parquet`: group,
    /// charge, run, quantity), whose normalised quantities fill the `normalised_<run>`
    /// columns of `precursors.tsv`. `None` writes no such columns.
    pub precursor_lfq: Option<&'a str>,
    /// Per-run `peptide_quant_normalised.parquet` of the cross-run normalisation
    /// (`quant.normalisation`), in `source` order: their `quantity_normalised`, the value of
    /// the default quantification recipe, fills the `recipe_<run>` columns of
    /// `precursors.tsv`. Empty writes no such columns.
    pub peptide_quants_normalised: &'a [String],
    pub out_peptides: &'a str,
    pub out_proteins: &'a str,
    /// Where `precursors.tsv` goes; `None` writes only the two files above.
    pub out_precursors: Option<&'a str>,
    pub q_threshold: f64,
    /// As [`ReportParams::protein_annotations`].
    pub protein_annotations: Option<&'a str>,
}

/// The experiment-wide report for a pooled rescore: one `peptides.tsv` and one
/// `proteins.tsv` for the whole experiment.
///
/// Rows are selected on the experiment-wide grouped q columns, the one unit that is
/// valid across a pooled rescore: `rescore` writes `peptide_q_value` and `pg_q_value`
/// to each group's single experiment-wide winner and 1.0 to the rest, so a per-run
/// reading of those columns is diluted by about 1/n_runs and a per-run report is not
/// the right shape (the per-run unit is `run_psm_q`). Each row carries `n_runs`, the
/// number of runs in which the precursor (protein group) has an accepted target PSM
/// on its own `run_psm_q`, and one quantity column per run: `quantity_<run>` for
/// precursors (each run's own quant), `lfq_<run>` for protein groups (the cross-run
/// MaxLFQ matrix). Returns the row counts at the threshold.
///
/// Read in two passes, as [`run`] is, with byte-identical output.
///
/// `loc`, each run's `localise` table: the three localisation columns of `peptides.tsv`
/// come from the run of the row the precursor is reported on (its experiment-wide winner),
/// and `sites.tsv` pools the runs; `None` writes neither.
///
/// With `out_precursors`, also the experiment-wide `precursors.tsv`: rows selected on the
/// experiment-wide `precursor_q`, which `rescore` writes to the single winning row of each
/// precursor across all runs, so the table has one row per precursor. Both other files
/// keep their bytes (see [`run`]).
pub fn run_experiment(
    p: ExperimentReportParams,
    loc: Option<&Localisation>,
) -> Result<ReportCounts> {
    let n_runs = p.run_names.len();
    // The names head columns: a tab or a line break in one would split the header.
    let run_names: Vec<String> = p
        .run_names
        .iter()
        .map(|n| tsv_safe(n).into_owned())
        .collect();
    if !p.peptide_quants.is_empty() && p.peptide_quants.len() != n_runs {
        anyhow::bail!(
            "experiment report: {n_runs} run names but {} per-run quant tables",
            p.peptide_quants.len()
        );
    }
    let t = TableFile::open(p.scored)?;
    let ann = load_annotations(p.protein_annotations)?;
    let mut ann_cache = ann.as_ref().map(AnnotationCache::new);
    let with_precursors = precursors_writable(&t, p.out_precursors, p.scored);
    // Three parallel multi-column streaming passes: Pass 1 selects printable rows; Pass 2
    // materializes only printed columns for those rows; Pass 3 merges `n_runs` bitsets and
    // bounded `GroupQ` in one scan over the pooled table.
    let p1 = pass1_scan(&t, p.q_threshold, with_precursors, false)?;
    let PrintableRows {
        rows,
        is_transferred,
        pform,
        charge,
        protein,
        pep_q,
        pg,
        pg_q,
        score,
        source,
        transfer_q,
        prec_q,
        base,
        ..
    } = read_printable_rows(&t, p1, loc.is_some(), with_precursors, false)?;
    let m = rows.len();
    // Every printable row is a target, so this is the one-pass rule on them.
    let accepted = |j: usize, q: &[f64]| is_transferred[j] || q[j] <= p.q_threshold;

    // Index only the printable precursor and protein-group keys, then stream `run_psm_q`
    // (and bounded `GroupQ` when writing `precursors.tsv`) once into compact bitsets.
    let mut pep_idx: HashMap<&str, ChargeSlots> = HashMap::new();
    let mut n_pep_keys = 0usize;
    let mut pg_idx: HashMap<&str, usize> = HashMap::new();
    for j in 0..m {
        if accepted(j, &pep_q) || (with_precursors && accepted(j, &prec_q)) {
            match pep_idx.entry(pform[j].as_str()) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(ChargeSlots::One(charge[j], n_pep_keys));
                    n_pep_keys += 1;
                }
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    e.get_mut().get_or_insert(charge[j], &mut n_pep_keys);
                }
            }
        }
        if accepted(j, &pg_q) && !pg[j].is_empty() {
            let next = pg_idx.len();
            pg_idx.entry(pg[j].as_str()).or_insert(next);
        }
    }
    let prec_order = with_precursors
        .then(|| precursor_order(&pform, &charge, &prec_q, &is_transferred, p.q_threshold));
    let (pep_bits, pg_bits, group_q) = if let Some(ref ord) = prec_order {
        let wanted_base: HashSet<u32> = ord.iter().map(|&j| base[j]).collect();
        let wanted_pg: HashSet<&str> = ord.iter().map(|&j| pg[j].as_str()).collect();
        count_runs_and_group_q(
            &t,
            n_runs,
            p.q_threshold,
            &pep_idx,
            n_pep_keys,
            &pg_idx,
            Some((&wanted_base, &wanted_pg)),
        )?
    } else {
        count_runs_and_group_q(
            &t,
            n_runs,
            p.q_threshold,
            &pep_idx,
            n_pep_keys,
            &pg_idx,
            None,
        )?
    };
    let mut pep_runs = Some(PepRuns {
        idx: pep_idx,
        bits: pep_bits,
    });

    // Per-run precursor quantities, optional 2-bit packed first-pass flags (`peptide_quant`
    // v3, `mbr.first_pass_flag`), and optional `quant_confidence` (`peptide_quant` v5,
    // `quant.quant_confidence`), streamed once into flat matrices indexed by `pep_idx`.
    let (pep_quant, mut pep_first, mut pep_conf) = load_pep_quant_and_first(
        p.peptide_quants,
        &pep_runs.as_ref().expect("pep_runs alive").idx,
        n_pep_keys,
    )?;

    let site_cells = match loc {
        Some(l) => {
            let mut wanted = SiteFilter::new();
            for j in 0..m {
                if accepted(j, &pep_q) || (with_precursors && accepted(j, &prec_q)) {
                    wanted.insert(source[j], &pform[j], charge[j]);
                }
            }
            Some(l.lookup(true, Some(&wanted))?)
        }
        None => None,
    };

    // Precursors: best experiment-wide q first, unique by (peptidoform, charge); filter
    // before sorting.
    let mut order: Vec<usize> = (0..m).filter(|&j| accepted(j, &pep_q)).collect();
    order.sort_by(|&a, &b| pep_q[a].total_cmp(&pep_q[b]));
    let mut seen: HashSet<(&str, i32)> = HashSet::new();
    let mut seen_strip: HashSet<String> = HashSet::new();
    let mut npep = 0u64;
    write_tsv(p.out_peptides, |w| {
        write!(
            w,
            "precursor\tstripped_sequence\tcharge\tprotein\tq_value\tscore\tn_runs"
        )?;
        if pep_quant.is_some() {
            for name in &run_names {
                write!(w, "\tquantity_{name}")?;
            }
        }
        if pep_first.is_some() {
            for name in &run_names {
                write!(w, "\tfirst_pass_{name}")?;
            }
        }
        write!(w, "\tis_transferred\ttransfer_q")?;
        if let Some(c) = &site_cells {
            write!(w, "{}", c.header())?;
        }
        annotation_header(w)?;
        writeln!(w)?;
        let pep_runs_ref = pep_runs.as_ref().expect("pep_runs alive for peptides.tsv");
        for &j in &order {
            if !seen.insert((pform[j].as_str(), charge[j])) {
                continue;
            }
            let stripped = base_sequence(&pform[j]);
            seen_strip.insert(stripped.clone());
            let pep_id = pep_runs_ref
                .id(&pform[j], charge[j])
                .expect("printable precursor indexed");
            write!(
                w,
                "{}\t{}\t{}\t{}\t{:.6}\t{:.4}\t{}",
                tsv_safe(&pform[j]),
                tsv_safe(&stripped),
                charge[j],
                tsv_safe(&protein[j]),
                pep_q[j],
                score[j],
                pep_runs_ref.bits.count(pep_id)
            )?;
            if let Some(ref qvals) = pep_quant {
                for &x in &qvals[pep_id * n_runs..(pep_id + 1) * n_runs] {
                    w.write_all(b"\t")?;
                    write_qcell(w, x)?;
                }
            }
            // Empty where the run has no quant row for the precursor, as its quantity cell is.
            if let Some(ref grid) = pep_first {
                for r in 0..n_runs {
                    match grid.get(pep_id, r) {
                        Some(true) => w.write_all(b"\ttrue")?,
                        Some(false) => w.write_all(b"\tfalse")?,
                        None => w.write_all(b"\t")?,
                    }
                }
            }
            write_transfer_cells(w, &is_transferred, &transfer_q, j)?;
            if let Some(cells) = &site_cells {
                write!(w, "{}", cells.cells(source[j], &pform[j], charge[j]))?;
            }
            annotation_cells(w, &mut ann_cache, &protein[j])?;
            writeln!(w)?;
            npep += 1;
        }
        Ok(())
    })?;
    let n_stripped = seen_strip.len() as u64;
    drop(order);
    drop(seen);
    drop(seen_strip);
    drop(pep_q);
    if !with_precursors {
        pep_runs = None;
        pep_first = None;
        pep_conf = None;
    }

    // Cross-run protein quantities: flat `pg_idx.len() * n_runs` table streamed via
    // `for_each_batch`, retaining only printable protein groups; dropped right after proteins.tsv.
    let prot_lfq: Option<Vec<f64>> = p
        .protein_lfq
        .map(|path| load_prot_lfq(path, &pg_idx, n_runs))
        .transpose()?;

    // Protein groups: best experiment-wide q first, unique; filter before sorting.
    let mut porder: Vec<usize> = (0..m)
        .filter(|&j| accepted(j, &pg_q) && !pg[j].is_empty())
        .collect();
    porder.sort_by(|&a, &b| pg_q[a].total_cmp(&pg_q[b]));
    let mut pseen: HashSet<&str> = HashSet::new();
    let mut nprot = 0u64;
    write_tsv(p.out_proteins, |w2| {
        write!(w2, "protein_group\tq_value\tn_runs")?;
        if p.protein_lfq.is_some() {
            for name in &run_names {
                write!(w2, "\tlfq_{name}")?;
            }
        }
        write!(w2, "\tis_transferred\ttransfer_q")?;
        annotation_header(w2)?;
        writeln!(w2)?;
        for &j in &porder {
            if !pseen.insert(pg[j].as_str()) {
                continue;
            }
            let pg_id = pg_idx[pg[j].as_str()];
            write!(
                w2,
                "{}\t{:.6}\t{}",
                tsv_safe(&pg[j]),
                pg_q[j],
                pg_bits.count(pg_id)
            )?;
            if let Some(ref lfq_vals) = prot_lfq {
                // 0 in the matrix is a run in which the group has no feature: a missing value,
                // printed empty as in precursors.tsv, not an abundance of zero.
                for &x in &lfq_vals[pg_id * n_runs..(pg_id + 1) * n_runs] {
                    let x = if x > 0.0 { x } else { f64::NAN };
                    w2.write_all(b"\t")?;
                    write_qcell(w2, x)?;
                }
            }
            write_transfer_cells(w2, &is_transferred, &transfer_q, j)?;
            annotation_cells(w2, &mut ann_cache, &pg[j])?;
            writeln!(w2)?;
            nprot += 1;
        }
        Ok(())
    })?;
    drop(porder);
    drop(pseen);
    drop(prot_lfq);
    drop(pg_idx);
    drop(pg_bits);
    drop(pg_q);

    // Precursors: every accepted (peptidoform, charge) on the experiment-wide
    // `precursor_q`, one row each (its winning row across the runs), with `n_runs` on
    // `run_psm_q` and the per-run columns of peptides.tsv plus the cross-run normalised
    // precursor quantity.
    let mut nprec: Option<u64> = None;
    if let (Some(out), Some(ref order), Some(ref groups)) =
        (p.out_precursors, &prec_order, &group_q)
    {
        let pep_runs_prec = pep_runs.take().expect("pep_runs kept for precursors.tsv");
        if !p.peptide_quants_normalised.is_empty() && p.peptide_quants_normalised.len() != n_runs {
            anyhow::bail!(
                "experiment report: {} normalised quant tables for {n_runs} runs",
                p.peptide_quants_normalised.len()
            );
        }
        let prec_idx: Option<HashMap<&str, ChargeSlots>> =
            (p.precursor_lfq.is_some() || !p.peptide_quants_normalised.is_empty()).then(|| {
                let mut idx: HashMap<&str, ChargeSlots> = HashMap::new();
                for (pos, &j) in order.iter().enumerate() {
                    let mut next = pos;
                    match idx.entry(pform[j].as_str()) {
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(ChargeSlots::One(charge[j], pos));
                        }
                        std::collections::hash_map::Entry::Occupied(mut e) => {
                            e.get_mut().get_or_insert(charge[j], &mut next);
                        }
                    }
                }
                idx
            });
        let prec_lfq: Option<Vec<f64>> = p
            .precursor_lfq
            .map(|path| {
                load_prec_lfq(
                    path,
                    prec_idx.as_ref().expect("prec_idx built"),
                    order.len(),
                    n_runs,
                )
            })
            .transpose()?;
        // The recipe's per-run quantity (`quantity_normalised`), streamed into a flat matrix; a
        // null or non-positive value is an unquantified precursor, as for `quantity_<run>`.
        let recipe: Option<Vec<f64>> = (!p.peptide_quants_normalised.is_empty())
            .then(|| {
                load_quant_column(
                    p.peptide_quants_normalised,
                    "quantity_normalised",
                    prec_idx.as_ref().expect("prec_idx built"),
                    order.len(),
                )
            })
            .transpose()?;
        write_tsv(out, |w3| {
            write!(w3, "{PRECURSOR_HEADER_HEAD}\tn_runs")?;
            if pep_quant.is_some() {
                for name in &run_names {
                    write!(w3, "\tquantity_{name}")?;
                }
            }
            if p.precursor_lfq.is_some() {
                for name in &run_names {
                    write!(w3, "\tnormalised_{name}")?;
                }
            }
            if recipe.is_some() {
                for name in &run_names {
                    write!(w3, "\trecipe_{name}")?;
                }
            }
            if pep_first.is_some() {
                for name in &run_names {
                    write!(w3, "\tfirst_pass_{name}")?;
                }
            }
            if pep_conf.is_some() {
                write!(w3, "\tprecursor_quant_confidence")?;
                for name in &run_names {
                    write!(w3, "\tquant_confidence_{name}")?;
                }
            }
            write!(w3, "\tis_transferred\ttransfer_q")?;
            if let Some(c) = &site_cells {
                write!(w3, "{}", c.header())?;
            }
            annotation_header(w3)?;
            writeln!(w3)?;
            for (pos, &j) in order.iter().enumerate() {
                precursor_head_cells(
                    w3,
                    &pform[j],
                    charge[j],
                    &protein[j],
                    &pg[j],
                    prec_q[j],
                    groups.peptide(base[j]),
                    groups.protein_group(&pg[j]),
                    score[j],
                )?;
                let pep_id = pep_runs_prec
                    .id(&pform[j], charge[j])
                    .expect("printable precursor indexed");
                write!(w3, "\t{}", pep_runs_prec.bits.count(pep_id))?;
                if let Some(ref qvals) = pep_quant {
                    for &x in &qvals[pep_id * n_runs..(pep_id + 1) * n_runs] {
                        w3.write_all(b"\t")?;
                        write_qcell(w3, x)?;
                    }
                }
                if let Some(ref lfq_vals) = prec_lfq {
                    // The matrix stores 0 for a run in which the precursor has no quantity;
                    // that is a missing value, not an abundance of zero, so it prints empty,
                    // as an unquantified `quantity_<run>` does.
                    for &x in &lfq_vals[pos * n_runs..(pos + 1) * n_runs] {
                        let x = if x > 0.0 { x } else { f64::NAN };
                        w3.write_all(b"\t")?;
                        write_qcell(w3, x)?;
                    }
                }
                if let Some(ref rvals) = recipe {
                    for &x in &rvals[pos * n_runs..(pos + 1) * n_runs] {
                        let x = if x > 0.0 { x } else { f64::NAN };
                        w3.write_all(b"\t")?;
                        write_qcell(w3, x)?;
                    }
                }
                if let Some(ref grid) = pep_first {
                    for r in 0..n_runs {
                        match grid.get(pep_id, r) {
                            Some(true) => w3.write_all(b"\ttrue")?,
                            Some(false) => w3.write_all(b"\tfalse")?,
                            None => w3.write_all(b"\t")?,
                        }
                    }
                }
                if let Some(ref cvals) = pep_conf {
                    let row = &cvals[pep_id * n_runs..(pep_id + 1) * n_runs];
                    let vals: Vec<f64> = row.iter().copied().filter(|v| v.is_finite()).collect();
                    let agg = crate::stages::quant_pattern::aggregate_precursor_confidence(&vals);
                    write!(w3, "\t{}", conf_cell(agg))?;
                    for &c in row {
                        write!(w3, "\t{}", conf_cell(Some(c)))?;
                    }
                }
                write_transfer_cells(w3, &is_transferred, &transfer_q, j)?;
                if let Some(cells) = &site_cells {
                    write!(w3, "{}", cells.cells(source[j], &pform[j], charge[j]))?;
                }
                annotation_cells(w3, &mut ann_cache, &protein[j])?;
                writeln!(w3)?;
            }
            Ok(())
        })?;
        nprec = Some(order.len() as u64);
    }
    drop(pep_quant);
    drop(pep_first);
    drop(pep_conf);
    drop(pep_runs);
    drop(site_cells);
    drop(group_q);
    drop(prec_order);
    drop(prec_q);
    drop(base);
    drop(source);
    drop(pform);
    drop(charge);
    drop(protein);
    drop(pg);
    drop(score);
    drop(transfer_q);
    drop(is_transferred);
    drop(rows);
    drop(ann_cache);
    drop(ann);

    if let Some(l) = loc {
        let names: Vec<String> = if p.peptide_quants.is_empty() {
            Vec::new()
        } else {
            run_names.iter().map(|n| format!("quantity_{n}")).collect()
        };
        l.write_sites_streaming(&names, p.peptide_quants)?;
    }
    tracing::info!(
        precursors = npep,
        stripped_sequences = n_stripped,
        protein_groups = nprot,
        runs = n_runs,
        printable_rows = m,
        scored_rows = t.nrows,
        "report: experiment-wide done (rows are precursors selected on the experiment-wide \
         peptide_q_value; n_runs counts per-run acceptances on run_psm_q)"
    );
    if let Some(n) = nprec {
        tracing::info!(
            precursors_at_precursor_q = n,
            "report: experiment-wide precursors.tsv (rows selected on the experiment-wide \
             precursor_q)"
        );
    }
    Ok(ReportCounts {
        peptide_rows: npep,
        protein_groups: nprot,
        precursor_rows: nprec,
    })
}

/// The three `peptides.tsv` columns the `localise` stage adds.
const LOCALISATION_HEADER: &str = "\tsite_probability\tlocalised\tbest_site_peptidoform";
/// The three more an experiment-level combination adds.
const EXPERIMENT_LOCALISATION_HEADER: &str =
    "\texperiment_site_probability\texperiment_localised\texperiment_best_site_peptidoform";

/// The `localise` stage's tables, for the report (docs/36_ptm_localisation.md).
pub struct Localisation<'a> {
    /// One `localisation.parquet` per run; each carries its run's `source`.
    pub tables: &'a [String],
    /// The experiment-level `localisation_experiment.parquet`, when the runs were combined.
    pub experiment: Option<&'a str>,
    /// A FASTA to number the sites on their proteins; without one `protein_position` is
    /// empty.
    pub fasta: Option<&'a str>,
    /// Where `sites.tsv` goes.
    pub out_sites: &'a str,
}

/// Per (source, peptidoform, charge): the localisation cells of `peptides.tsv`.
pub struct SiteCells {
    index: HashMap<(u32, String, i32), usize>,
    cells: Vec<String>,
    /// Whether the key ignores the source (a single-run report).
    any_source: bool,
    /// Whether the experiment-level columns follow.
    experiment: bool,
}

impl SiteCells {
    /// The header cells of the localisation columns.
    fn header(&self) -> String {
        if self.experiment {
            format!("{LOCALISATION_HEADER}{EXPERIMENT_LOCALISATION_HEADER}")
        } else {
            LOCALISATION_HEADER.to_string()
        }
    }

    /// `\t<site_probability>\t<localised>\t<best_site_peptidoform>` (and the three
    /// experiment-level cells), empty cells for a precursor the stage did not localise.
    fn cells(&self, source: u32, pf: &str, charge: i32) -> &str {
        let s = if self.any_source { 0 } else { source };
        self.index
            .get(&(s, pf.to_string(), charge))
            .map(|&id| self.cells[id].as_str())
            .unwrap_or(if self.experiment {
                "\t\t\t\t\t\t"
            } else {
                "\t\t\t"
            })
    }
}

/// One quantity column of `sites.tsv`: its name and that run's precursor quantities by
/// (peptidoform, charge).
type SiteQuant<'a> = (String, &'a HashMap<(String, i32), f64>);

/// One level's best observation of a site: its probability and the false localisation rates
/// at it, the placement, the site's 1-based position in the placement's peptide (the
/// N-terminus at the first residue), and the precursor the placement was localised on.
struct SiteBest {
    prob: f64,
    flr_model: Option<f64>,
    flr_decoy: Option<f64>,
    best: String,
    at: usize,
    precursor: (String, i32),
}

/// `(protein, protein position, peptide, peptide position, residue, modification)`.
/// An N-terminal site is numbered at the first residue, with residue `N-term`.
type SiteKey = (String, Option<usize>, String, usize, String, String);

/// One localised site of `sites.tsv`, keyed by protein and position.
struct SiteRow {
    /// The best over the runs' localised peak representatives that name the site.
    run: Option<SiteBest>,
    sources: std::collections::BTreeSet<u32>,
    /// The experiment level: the best over the localised consensus peaks that name the site,
    /// and the runs summed into it.
    experiment: Option<(SiteBest, u32)>,
}

const MAX_SPLIT_CACHE_ENTRIES: usize = 500_000;

/// Parsed `hypotheses::split` result cached by `(localised_mod, best_site_peptidoform)`.
struct ParsedSplit {
    peptide: String,
    n_res: usize,
    /// `(site_slot, at_1based, residue_byte_or_none_for_nterm)`.
    sites: Vec<(usize, usize, Option<u8>)>,
}

fn parse_split(best: &str, modi: &str) -> Option<ParsedSplit> {
    let split = hypotheses::split(best, modi)?;
    let n_res = split.residues.len();
    let peptide = String::from_utf8_lossy(&split.residues).into_owned();
    let sites = split
        .sites
        .iter()
        .map(|&site| {
            let at = if site < n_res { site + 1 } else { 1 };
            (site, at, split.residue_at(site))
        })
        .collect();
    Some(ParsedSplit {
        peptide,
        n_res,
        sites,
    })
}

/// Interned raw site key `(acc_id, pep_id, at_1based, res_id, mod_id)`.
type RawSiteKey = (u32, u32, u32, u32, u32);

struct RawBest {
    prob: f64,
    seq_no: u64,
    flr_model: Option<f64>,
    flr_decoy: Option<f64>,
    best: String,
    at: usize,
    precursor: (String, i32),
}

impl RawBest {
    fn clone_best(&self) -> Self {
        Self {
            prob: self.prob,
            seq_no: self.seq_no,
            flr_model: self.flr_model,
            flr_decoy: self.flr_decoy,
            best: self.best.clone(),
            at: self.at,
            precursor: self.precursor.clone(),
        }
    }

    fn into_site_best(self) -> SiteBest {
        SiteBest {
            prob: self.prob,
            flr_model: self.flr_model,
            flr_decoy: self.flr_decoy,
            best: self.best,
            at: self.at,
            precursor: self.precursor,
        }
    }
}

struct RawSiteRow {
    run: Option<RawBest>,
    sources: std::collections::BTreeSet<u32>,
    experiment: Option<(RawBest, u32)>,
}

/// Tie-break rule matching row-by-row `prob > r.prob`: higher probability wins, and on exact
/// equality the earlier row (`seq_no`) wins.
#[inline]
fn beats(cand_prob: f64, cand_seq: u64, cur: &RawBest) -> bool {
    cand_prob > cur.prob || (cand_prob == cur.prob && cand_seq < cur.seq_no)
}

/// Populate `out` with `(slot, probability)` pairs from a `site_probabilities` cell of a
/// peptide of `n_res` residues, reusing `out`'s allocation across rows.
fn slot_probabilities_into(cell: &str, n_res: usize, out: &mut Vec<(usize, f64)>) {
    out.clear();
    for c in cell.split(';') {
        let Some((label, v)) = c.split_once(':') else {
            continue;
        };
        let (Some(slot), Ok(prob)) = (hypotheses::parse_slot_label(label, n_res), v.parse::<f64>())
        else {
            continue;
        };
        out.push((slot, prob));
    }
}

/// Lookup matching `HashMap::from_iter(...).get(&site)`: LAST duplicate label wins.
#[inline]
fn slot_prob_get(slots: &[(usize, f64)], site: usize) -> Option<f64> {
    slots
        .iter()
        .rev()
        .find(|&&(s, _)| s == site)
        .map(|&(_, v)| v)
}

/// Resolve a required `Utf8` or `Dictionary(Int32, Utf8)` `localised_mod` batch into interned
/// `u32` ids, rejecting nulls (including null dictionary keys/values) on every row.
fn resolve_mod_batch(
    col: &arrow::array::ArrayRef,
    path: &str,
    row_offset: usize,
    intern: &mut StrInterner,
    out_ids: &mut Vec<u32>,
) -> Result<()> {
    let view = StrBatch::of(col).ok_or_else(|| anyhow!("column 'localised_mod' is not utf8"))?;
    intern.begin(&view);
    out_ids.clear();
    out_ids.reserve(col.len());
    for k in 0..col.len() {
        let id = intern.row(&view, k).ok_or_else(|| {
            anyhow!(
                "column 'localised_mod' has a NULL at row {}, but it is a required column in \
                 {path}",
                row_offset + k
            )
        })?;
        out_ids.push(id);
    }
    Ok(())
}

/// Stream a FASTA file keeping only accessions in `needed`, matching `digest::parse_fasta`
/// (line-1 UTF-8 BOM strip, CRLF handling, headerless-line warning, empty `>` header error
/// on every header, ASCII uppercasing, and last duplicate header winning).
fn read_fasta_needed(path: &str, needed: &HashSet<&str>) -> Result<HashMap<String, String>> {
    use std::io::BufRead;

    let file = std::fs::File::open(path).with_context(|| format!("reading fasta {path}"))?;
    let mut reader = std::io::BufReader::with_capacity(256 << 10, file);
    let mut line_buf = String::with_capacity(256);
    let mut out: HashMap<String, String> = HashMap::new();
    let mut cur_acc = String::new();
    let mut cur_seq = String::new();
    let mut saw_header = false;
    let mut keep = false;
    let mut headerless = 0usize;
    let mut line_no = 0usize;

    loop {
        line_buf.clear();
        let n = reader
            .read_line(&mut line_buf)
            .with_context(|| format!("reading fasta {path}"))?;
        if n == 0 {
            break;
        }
        let mut line = line_buf.as_str();
        if line_no == 0 {
            line = line.strip_prefix('\u{feff}').unwrap_or(line);
        }
        line = line.strip_suffix('\n').unwrap_or(line);
        line = line.strip_suffix('\r').unwrap_or(line);
        if let Some(rest) = line.strip_prefix('>') {
            if keep && !cur_acc.is_empty() {
                out.insert(std::mem::take(&mut cur_acc), std::mem::take(&mut cur_seq));
            }
            let acc = rest.split_whitespace().next().unwrap_or("");
            if acc.is_empty() {
                anyhow::bail!(
                    "reading fasta {path}: line {}: a '>' header without an accession; every \
                     protein needs a name",
                    line_no + 1
                );
            }
            saw_header = true;
            keep = needed.contains(acc);
            cur_acc.clear();
            cur_seq.clear();
            if keep {
                cur_acc.push_str(acc);
            }
        } else if !saw_header {
            if !line.trim().is_empty() {
                headerless += 1;
            }
        } else if keep {
            let tr = line.trim();
            if tr.is_ascii() {
                cur_seq.reserve(tr.len());
                for &b in tr.as_bytes() {
                    cur_seq.push(b.to_ascii_uppercase() as char);
                }
            } else {
                cur_seq.push_str(&tr.to_ascii_uppercase());
            }
        }
        line_no += 1;
    }
    if keep && !cur_acc.is_empty() {
        out.insert(cur_acc, cur_seq);
    }
    if headerless > 0 {
        tracing::warn!(
            lines = headerless,
            "fasta: text before the first '>' header was ignored"
        );
    }
    Ok(out)
}

/// Whether the placement `best`, as `localise` renders it, is the peptidoform `pf`: the same
/// residues with modification `m` on the same sites, the same other modifications on the
/// same residues and termini, and both or neither a decoy. Compared as sites and not as
/// text: a library may write the modification as a mass (`S[+79.9663]`) where the rendered
/// placement names it (`S[Phospho]`), and such a row was never `localised`.
fn same_placement(best: &str, pf: &str, m: &str) -> bool {
    if best == pf {
        return true;
    }
    use mumdia_core::constants::DECOY_PREFIX;
    if best.starts_with(DECOY_PREFIX) != pf.starts_with(DECOY_PREFIX) {
        return false;
    }
    let (Some(a), Some(b)) = (hypotheses::split(best, m), hypotheses::split(pf, m)) else {
        return false;
    };
    // Every other modification by its mass in 1e-4 Da, as `hypotheses::composition_key`
    // reads it: a different modification on the same residue is a different peptidoform.
    let others = |s: &hypotheses::Split| -> Vec<i64> {
        s.base_mods
            .iter()
            .chain([&s.n_term, &s.c_term])
            .map(|d| (*d * 1e4).round() as i64)
            .collect()
    };
    a.sites == b.sites && a.residues == b.residues && others(&a) == others(&b)
}

/// Every start of `peptide` in `seq`, overlapping ones included: a protein with a tandem
/// repeat holds the peptide more than once, and each copy carries the site.
fn occurrences(seq: &str, peptide: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(k) = seq.get(from..).and_then(|s| s.find(peptide)) {
        out.push(from + k);
        from += k + 1;
    }
    out
}

/// The consensus peaks of `localisation_experiment.parquet`, by the `(source,
/// isomer_peak_id)` of each run peak they combine: `(site_probabilities, localised, best
/// placement)`.
type ExperimentPeaks = HashMap<(u32, i32), (Option<String>, bool, Option<String>)>;

fn experiment_peaks(
    path: &str,
    wanted_peaks: Option<&HashSet<(u32, i32)>>,
) -> Result<ExperimentPeaks> {
    let t = TableFile::open(path)?;
    let mut out = HashMap::new();
    let skip_all = wanted_peaks.is_some_and(|w| w.is_empty());
    let mut row_offset = 0usize;
    t.for_each_batch(
        Some(&[
            "runs",
            "site_probabilities",
            "localised",
            "best_site_peptidoform",
        ]),
        REPORT_BATCH_ROWS,
        |b| {
            let runs = col_str(b, "runs", t.path(), row_offset)?;
            let probs = col_opt_str(b, "site_probabilities")?;
            let localised = col_bool(b, "localised", t.path(), row_offset)?;
            let best = col_opt_str(b, "best_site_peptidoform")?;
            if !skip_all {
                let probs_has_nulls = probs.null_count() > 0;
                let best_has_nulls = best.null_count() > 0;
                for k in 0..b.num_rows() {
                    for m in runs.value(k).split(';').filter(|m| !m.is_empty()) {
                        let Some((s, p)) = m.split_once(':') else {
                            continue;
                        };
                        let (Ok(s), Ok(p)) = (s.parse::<u32>(), p.parse::<i32>()) else {
                            continue;
                        };
                        if let Some(want) = wanted_peaks {
                            if !want.contains(&(s, p)) {
                                continue;
                            }
                        }
                        let prob_val = (!(probs_has_nulls && probs.is_null(k)))
                            .then(|| probs.value(k).to_string());
                        let best_val = (!(best_has_nulls && best.is_null(k)))
                            .then(|| best.value(k).to_string());
                        out.insert((s, p), (prob_val, localised.value(k), best_val));
                    }
                }
            }
            row_offset += b.num_rows();
            Ok(())
        },
    )?;
    Ok(out)
}

/// A site probability as a cell: four decimals, empty for none or a value that is not finite.
fn probability_cell(v: Option<f64>) -> String {
    v.filter(|x| x.is_finite())
        .map(|x| format!("{x:.4}"))
        .unwrap_or_default()
}

impl Localisation<'_> {
    /// The cells of every attempted row. A row is `localised` when its own placement is the
    /// peak's localised best placement ([`same_placement`]); its `site_probability` is the
    /// smallest site probability of its own sites. With the experiment level, the same three
    /// of the consensus peak its run peak joined.
    ///
    /// A precursor with more than one row (several tables read into a single-run report)
    /// keeps the cells of the row with the highest finite site probability, the first of
    /// equals; the last row read used to win.
    fn lookup(&self, per_source: bool, wanted: Option<&SiteFilter<'_>>) -> Result<SiteCells> {
        use std::collections::hash_map::Entry;
        use std::fmt::Write as _;

        let has_experiment = self.experiment.is_some();
        let mut index: HashMap<(u32, String, i32), usize> = HashMap::new();
        let mut ranks: Vec<f64> = Vec::new();
        let mut cells: Vec<String> = Vec::new();
        let mut exp_meta: Vec<(Option<(u32, i32)>, String)> = Vec::new();

        let cols: &[&str] = if has_experiment {
            &[
                "source",
                "peptidoform",
                "charge",
                "own_site_prob",
                "localised",
                "localised_mod",
                "best_site_peptidoform",
                "isomer_peak_id",
            ]
        } else {
            &[
                "source",
                "peptidoform",
                "charge",
                "own_site_prob",
                "localised",
                "localised_mod",
                "best_site_peptidoform",
            ]
        };

        for path in self.tables {
            let t = TableFile::open(path)?;
            let mut row_offset = 0usize;
            t.for_each_batch(Some(cols), REPORT_BATCH_ROWS, |b| {
                let source = col_u32(b, "source", t.path(), row_offset)?;
                let pf = col_str(b, "peptidoform", t.path(), row_offset)?;
                let charge = col_i32(b, "charge", t.path(), row_offset)?;
                let own = col_f64(b, "own_site_prob")?;
                let localised = col_bool(b, "localised", t.path(), row_offset)?;
                let mods = col_str(b, "localised_mod", t.path(), row_offset)?;
                let best = col_opt_str(b, "best_site_peptidoform")?;
                let peak = if has_experiment {
                    Some(col_opt_i32(b, "isomer_peak_id")?)
                } else {
                    None
                };
                let source_vals = source.values();
                let charge_vals = charge.values();
                let own_vals = own.values();
                let own_has_nulls = own.null_count() > 0;
                let best_has_nulls = best.null_count() > 0;
                for k in 0..b.num_rows() {
                    if best_has_nulls && best.is_null(k) {
                        continue;
                    }
                    let raw_s = source_vals[k];
                    let s = if per_source { raw_s } else { 0 };
                    let pf_s = pf.value(k);
                    let ch = charge_vals[k];
                    if let Some(w) = wanted {
                        if !w.contains(s, pf_s, ch) {
                            continue;
                        }
                    }
                    let own_val = if own_has_nulls && own.is_null(k) {
                        None
                    } else {
                        Some(own_vals[k])
                    };
                    let rank = own_val
                        .filter(|v| v.is_finite())
                        .unwrap_or(f64::NEG_INFINITY);
                    let key = (s, pf_s.to_string(), ch);
                    let slot = match index.entry(key) {
                        Entry::Vacant(e) => {
                            let id = cells.len();
                            e.insert(id);
                            ranks.push(rank);
                            cells.push(String::new());
                            if has_experiment {
                                exp_meta.push((None, String::new()));
                            }
                            Some(id)
                        }
                        Entry::Occupied(e) => {
                            let id = *e.get();
                            if rank > ranks[id] {
                                ranks[id] = rank;
                                Some(id)
                            } else {
                                None
                            }
                        }
                    };
                    let Some(id) = slot else { continue };
                    let b_str = best.value(k);
                    let m_str = mods.value(k);
                    let own_localised = localised.value(k) && same_placement(b_str, pf_s, m_str);
                    cells[id] = format!(
                        "\t{}\t{own_localised}\t{}",
                        probability_cell(own_val),
                        tsv_safe(b_str)
                    );
                    if let Some(pk_arr) = peak {
                        let pk = (!pk_arr.is_null(k)).then(|| (raw_s, pk_arr.value(k)));
                        exp_meta[id] = (pk, m_str.to_string());
                    }
                }
                row_offset += b.num_rows();
                Ok(())
            })?;
        }
        drop(ranks);

        if let Some(exp_path) = self.experiment {
            let needed_peaks: HashSet<(u32, i32)> =
                exp_meta.iter().filter_map(|(pk, _)| *pk).collect();
            let experiment = experiment_peaks(exp_path, Some(&needed_peaks))?;
            let mut slot_buf: Vec<(usize, f64)> = Vec::new();
            for ((_, pf, _), &id) in &index {
                let (pk, ref m_str) = exp_meta[id];
                match pk.and_then(|p| experiment.get(&p)) {
                    Some((Some(ps), loc, Some(xb))) => {
                        let own_p = hypotheses::split(pf, m_str).and_then(|sp| {
                            slot_probabilities_into(ps, sp.residues.len(), &mut slot_buf);
                            let mut min_p = f64::INFINITY;
                            for &s in &sp.sites {
                                min_p = min_p.min(slot_prob_get(&slot_buf, s)?);
                            }
                            Some(min_p)
                        });
                        let _ = write!(
                            cells[id],
                            "\t{}\t{}\t{}",
                            probability_cell(own_p),
                            *loc && same_placement(xb, pf, m_str),
                            tsv_safe(xb)
                        );
                    }
                    _ => cells[id].push_str("\t\t\t"),
                }
            }
        }

        Ok(SiteCells {
            index,
            cells,
            any_source: !per_source,
            experiment: has_experiment,
        })
    }

    /// `sites.tsv`: one row per localised site of a target peak representative, keyed by
    /// protein accession and protein position (peptide and peptide position when the FASTA
    /// does not hold the peptide), with the best site probability over the runs, the false
    /// localisation rates at it and the number of runs it was localised in. With the
    /// experiment level, also every site of a localised target consensus peak, and five more
    /// columns: its best experiment-level probability, the rates at it, the placement and the
    /// number of runs combined into it (a site localised only per run has them empty, one
    /// localised only at the experiment level the per-run ones).
    ///
    /// A peptide its protein holds more than once (a tandem repeat) is a site at every copy.
    /// A site whose probability the table does not give is no row.
    ///
    /// `quant`, each run's column name and precursor quantities: with any, the row ends with
    /// the precursor the site's best placement was localised on (`precursor`, `charge`: the
    /// peak representative of the best per-run observation, else the anchor of the best
    /// consensus peak) and that precursor's quantity in each run. It is one precursor's
    /// quantity, not a site's: co-eluting positional isomers are each quantified on the same
    /// fragments (docs/36, section 8).
    fn collect_sites(&self) -> Result<std::collections::BTreeMap<SiteKey, SiteRow>> {
        let mut acc_intern = StrInterner::new();
        let mut pep_intern = StrInterner::new();
        let mut res_intern = StrInterner::new();
        let mut mod_intern = StrInterner::new();
        pep_intern.intern("");
        let mut split_cache: HashMap<String, HashMap<String, Option<ParsedSplit>>> = HashMap::new();
        let mut split_cache_entries = 0usize;
        let mut local_split: Option<ParsedSplit> = None;
        let mut slot_buf: Vec<(usize, f64)> = Vec::new();
        let mut is_target = Vec::new();
        let mut label_memo = Vec::new();
        let mut mod_ids = Vec::new();
        let mut res_buf = [0u8; 4];
        let mut raw_sites: HashMap<RawSiteKey, RawSiteRow> = HashMap::new();

        let record_row =
            |is_exp: bool,
             seq_no: u64,
             src: u32,
             n_runs_exp: u32,
             pf_s: &str,
             ch: i32,
             protein_s: &str,
             m_id: u32,
             b_s: &str,
             ps_s: &str,
             fm: Option<f64>,
             fd: Option<f64>,
             mod_intern: &StrInterner,
             acc_intern: &mut StrInterner,
             pep_intern: &mut StrInterner,
             res_intern: &mut StrInterner,
             split_cache: &mut HashMap<String, HashMap<String, Option<ParsedSplit>>>,
             split_cache_entries: &mut usize,
             local_split: &mut Option<ParsedSplit>,
             slot_buf: &mut Vec<(usize, f64)>,
             res_buf: &mut [u8; 4],
             raw_sites: &mut HashMap<RawSiteKey, RawSiteRow>| {
                let m_s = mod_intern.values()[m_id as usize].as_str();
                let cached = split_cache
                    .get(m_s)
                    .and_then(|inner| inner.get(b_s))
                    .is_some();
                let split_ref: Option<&ParsedSplit> = if cached {
                    split_cache
                        .get(m_s)
                        .and_then(|inner| inner.get(b_s))
                        .and_then(Option::as_ref)
                } else {
                    let parsed = parse_split(b_s, m_s);
                    if *split_cache_entries < MAX_SPLIT_CACHE_ENTRIES {
                        let inner = split_cache.entry(m_s.to_string()).or_default();
                        *split_cache_entries += 1;
                        inner.entry(b_s.to_string()).or_insert(parsed);
                        split_cache
                            .get(m_s)
                            .and_then(|inner| inner.get(b_s))
                            .and_then(Option::as_ref)
                    } else {
                        *local_split = parsed;
                        local_split.as_ref()
                    }
                };
                let Some(sp) = split_ref else { return };
                slot_probabilities_into(ps_s, sp.n_res, slot_buf);
                let pep_id = pep_intern.intern(&sp.peptide);
                for acc in protein_s.split(';').filter(|a| !a.is_empty()) {
                    let acc_id = acc_intern.intern(acc);
                    for &(site, at, res_opt) in &sp.sites {
                        let prob = slot_prob_get(slot_buf, site).unwrap_or(f64::NAN);
                        if !prob.is_finite() {
                            continue;
                        }
                        let res_str = match res_opt {
                            Some(c) => (c as char).encode_utf8(res_buf),
                            None => hypotheses::N_TERM_LABEL,
                        };
                        let res_id = res_intern.intern(res_str);
                        let at_u32 = u32::try_from(at).expect("peptide position fits in u32");
                        let key: RawSiteKey = (acc_id, pep_id, at_u32, res_id, m_id);
                        let e = raw_sites.entry(key).or_insert_with(|| RawSiteRow {
                            run: None,
                            sources: Default::default(),
                            experiment: None,
                        });
                        if is_exp {
                            if e.experiment.as_ref().is_none_or(|(cur, _)| prob > cur.prob) {
                                e.experiment = Some((
                                    RawBest {
                                        prob,
                                        seq_no,
                                        flr_model: fm,
                                        flr_decoy: fd,
                                        best: b_s.to_string(),
                                        at,
                                        precursor: (pf_s.to_string(), ch),
                                    },
                                    n_runs_exp,
                                ));
                            }
                        } else {
                            e.sources.insert(src);
                            if e.run.as_ref().is_none_or(|cur| prob > cur.prob) {
                                e.run = Some(RawBest {
                                    prob,
                                    seq_no,
                                    flr_model: fm,
                                    flr_decoy: fd,
                                    best: b_s.to_string(),
                                    at,
                                    precursor: (pf_s.to_string(), ch),
                                });
                            }
                        }
                    }
                }
            };

        let run_cols = [
            "source",
            "peptidoform",
            "charge",
            "label",
            "protein",
            "is_peak_representative",
            "localised",
            "localised_mod",
            "best_site_peptidoform",
            "site_probabilities",
            "site_flr_model",
            "site_flr_decoy",
        ];
        let mut run_seq = 0u64;
        for path in self.tables {
            let t = TableFile::open(path)?;
            check_col_type(
                &t.schema,
                path,
                "source",
                |ty| ty == &DataType::UInt32,
                "u32",
            )?;
            check_col_type(
                &t.schema,
                path,
                "peptidoform",
                |ty| ty == &DataType::Utf8,
                "utf8",
            )?;
            check_col_type(
                &t.schema,
                path,
                "charge",
                |ty| ty == &DataType::Int32,
                "i32",
            )?;
            check_col_type(&t.schema, path, "label", is_utf8_or_dict, "utf8")?;
            check_col_type(
                &t.schema,
                path,
                "protein",
                |ty| ty == &DataType::Utf8,
                "utf8",
            )?;
            check_col_type(
                &t.schema,
                path,
                "is_peak_representative",
                |ty| ty == &DataType::Boolean,
                "bool",
            )?;
            check_col_type(
                &t.schema,
                path,
                "localised",
                |ty| ty == &DataType::Boolean,
                "bool",
            )?;
            check_col_type(&t.schema, path, "localised_mod", is_utf8_or_dict, "utf8")?;
            check_col_type(
                &t.schema,
                path,
                "best_site_peptidoform",
                |ty| ty == &DataType::Utf8,
                "utf8",
            )?;
            check_col_type(
                &t.schema,
                path,
                "site_probabilities",
                |ty| ty == &DataType::Utf8,
                "utf8",
            )?;
            check_col_type(
                &t.schema,
                path,
                "site_flr_model",
                |ty| ty == &DataType::Float64,
                "f64",
            )?;
            check_col_type(
                &t.schema,
                path,
                "site_flr_decoy",
                |ty| ty == &DataType::Float64,
                "f64",
            )?;
            let reader = t.batches_dict(
                Some(&run_cols),
                REPORT_BATCH_ROWS,
                &["label", "localised_mod"],
            )?;
            let mut row_offset = 0usize;
            for b in reader {
                let b = b?;
                let source = col_u32(&b, "source", path, row_offset)?;
                let pf = col_str(&b, "peptidoform", path, row_offset)?;
                let charge = col_i32(&b, "charge", path, row_offset)?;
                let label_idx = b.schema().index_of("label")?;
                resolve_str_eq_batch(
                    b.column(label_idx),
                    "target",
                    "label",
                    path,
                    row_offset,
                    &mut is_target,
                    &mut label_memo,
                )?;
                let protein = col_str(&b, "protein", path, row_offset)?;
                let rep = col_bool(&b, "is_peak_representative", path, row_offset)?;
                let localised = col_bool(&b, "localised", path, row_offset)?;
                let mod_idx = b.schema().index_of("localised_mod")?;
                resolve_mod_batch(
                    b.column(mod_idx),
                    path,
                    row_offset,
                    &mut mod_intern,
                    &mut mod_ids,
                )?;
                let best = col_opt_str(&b, "best_site_peptidoform")?;
                let probs = col_opt_str(&b, "site_probabilities")?;
                let flr_m = col_f64(&b, "site_flr_model")?;
                let flr_d = col_f64(&b, "site_flr_decoy")?;
                let src_v = source.values();
                let ch_v = charge.values();
                let best_hn = best.null_count() > 0;
                let probs_hn = probs.null_count() > 0;
                let fm_hn = flr_m.null_count() > 0;
                let fd_hn = flr_d.null_count() > 0;
                let fm_v = flr_m.values();
                let fd_v = flr_d.values();
                for k in 0..b.num_rows() {
                    let seq_no = run_seq;
                    run_seq += 1;
                    if !(rep.value(k) && localised.value(k) && is_target[k]) {
                        continue;
                    }
                    if (best_hn && best.is_null(k)) || (probs_hn && probs.is_null(k)) {
                        continue;
                    }
                    let fm = if fm_hn && flr_m.is_null(k) {
                        None
                    } else {
                        Some(fm_v[k])
                    };
                    let fd = if fd_hn && flr_d.is_null(k) {
                        None
                    } else {
                        Some(fd_v[k])
                    };
                    record_row(
                        false,
                        seq_no,
                        src_v[k],
                        0,
                        pf.value(k),
                        ch_v[k],
                        protein.value(k),
                        mod_ids[k],
                        best.value(k),
                        probs.value(k),
                        fm,
                        fd,
                        &mod_intern,
                        &mut acc_intern,
                        &mut pep_intern,
                        &mut res_intern,
                        &mut split_cache,
                        &mut split_cache_entries,
                        &mut local_split,
                        &mut slot_buf,
                        &mut res_buf,
                        &mut raw_sites,
                    );
                }
                row_offset += b.num_rows();
            }
        }

        if let Some(x) = self.experiment {
            let exp_cols = [
                "peptidoform",
                "charge",
                "label",
                "protein",
                "localised",
                "localised_mod",
                "best_site_peptidoform",
                "site_probabilities",
                "site_flr_model",
                "site_flr_decoy",
                "n_runs",
            ];
            let t = TableFile::open(x)?;
            check_col_type(
                &t.schema,
                x,
                "peptidoform",
                |ty| ty == &DataType::Utf8,
                "utf8",
            )?;
            check_col_type(&t.schema, x, "charge", |ty| ty == &DataType::Int32, "i32")?;
            check_col_type(&t.schema, x, "label", is_utf8_or_dict, "utf8")?;
            check_col_type(&t.schema, x, "protein", |ty| ty == &DataType::Utf8, "utf8")?;
            check_col_type(
                &t.schema,
                x,
                "localised",
                |ty| ty == &DataType::Boolean,
                "bool",
            )?;
            check_col_type(&t.schema, x, "localised_mod", is_utf8_or_dict, "utf8")?;
            check_col_type(
                &t.schema,
                x,
                "best_site_peptidoform",
                |ty| ty == &DataType::Utf8,
                "utf8",
            )?;
            check_col_type(
                &t.schema,
                x,
                "site_probabilities",
                |ty| ty == &DataType::Utf8,
                "utf8",
            )?;
            check_col_type(
                &t.schema,
                x,
                "site_flr_model",
                |ty| ty == &DataType::Float64,
                "f64",
            )?;
            check_col_type(
                &t.schema,
                x,
                "site_flr_decoy",
                |ty| ty == &DataType::Float64,
                "f64",
            )?;
            check_col_type(&t.schema, x, "n_runs", |ty| ty == &DataType::UInt32, "u32")?;
            let reader = t.batches_dict(
                Some(&exp_cols),
                REPORT_BATCH_ROWS,
                &["label", "localised_mod"],
            )?;
            let mut row_offset = 0usize;
            let mut exp_seq = 0u64;
            for b in reader {
                let b = b?;
                let pf = col_str(&b, "peptidoform", x, row_offset)?;
                let charge = col_i32(&b, "charge", x, row_offset)?;
                let label_idx = b.schema().index_of("label")?;
                resolve_str_eq_batch(
                    b.column(label_idx),
                    "target",
                    "label",
                    x,
                    row_offset,
                    &mut is_target,
                    &mut label_memo,
                )?;
                let protein = col_str(&b, "protein", x, row_offset)?;
                let localised = col_bool(&b, "localised", x, row_offset)?;
                let mod_idx = b.schema().index_of("localised_mod")?;
                resolve_mod_batch(
                    b.column(mod_idx),
                    x,
                    row_offset,
                    &mut mod_intern,
                    &mut mod_ids,
                )?;
                let best = col_opt_str(&b, "best_site_peptidoform")?;
                let probs = col_opt_str(&b, "site_probabilities")?;
                let flr_m = col_f64(&b, "site_flr_model")?;
                let flr_d = col_f64(&b, "site_flr_decoy")?;
                let n_runs = col_u32(&b, "n_runs", x, row_offset)?;
                let ch_v = charge.values();
                let nr_v = n_runs.values();
                let best_hn = best.null_count() > 0;
                let probs_hn = probs.null_count() > 0;
                let fm_hn = flr_m.null_count() > 0;
                let fd_hn = flr_d.null_count() > 0;
                let fm_v = flr_m.values();
                let fd_v = flr_d.values();
                for k in 0..b.num_rows() {
                    let seq_no = exp_seq;
                    exp_seq += 1;
                    if !(localised.value(k) && is_target[k]) {
                        continue;
                    }
                    if (best_hn && best.is_null(k)) || (probs_hn && probs.is_null(k)) {
                        continue;
                    }
                    let fm = if fm_hn && flr_m.is_null(k) {
                        None
                    } else {
                        Some(fm_v[k])
                    };
                    let fd = if fd_hn && flr_d.is_null(k) {
                        None
                    } else {
                        Some(fd_v[k])
                    };
                    record_row(
                        true,
                        seq_no,
                        0,
                        nr_v[k],
                        pf.value(k),
                        ch_v[k],
                        protein.value(k),
                        mod_ids[k],
                        best.value(k),
                        probs.value(k),
                        fm,
                        fd,
                        &mod_intern,
                        &mut acc_intern,
                        &mut pep_intern,
                        &mut res_intern,
                        &mut split_cache,
                        &mut split_cache_entries,
                        &mut local_split,
                        &mut slot_buf,
                        &mut res_buf,
                        &mut raw_sites,
                    );
                }
                row_offset += b.num_rows();
            }
        }
        drop(split_cache);
        drop(local_split);
        drop(slot_buf);
        drop(is_target);
        drop(label_memo);
        drop(mod_ids);

        let mut sites: std::collections::BTreeMap<SiteKey, SiteRow> = Default::default();
        if let Some(f) = self.fasta {
            // Read FASTA even when `needed_accs` is empty so missing/corrupt FASTA or empty `>`
            // headers fail identically to `digest::read_fasta(f)?`.
            let needed_accs: HashSet<&str> = raw_sites
                .keys()
                .map(|&(acc_id, _, _, _, _)| acc_intern.values()[acc_id as usize].as_str())
                .collect();
            let proteins = read_fasta_needed(f, &needed_accs)?;
            drop(needed_accs);
            let mut occ_cache: HashMap<u32, HashMap<u32, Vec<usize>>> = HashMap::new();
            let mut merged: std::collections::BTreeMap<SiteKey, RawSiteRow> = Default::default();

            let mut merge_into = |key: SiteKey,
                                  run: Option<RawBest>,
                                  sources: &std::collections::BTreeSet<u32>,
                                  exp: Option<(RawBest, u32)>| {
                let e = merged.entry(key).or_insert_with(|| RawSiteRow {
                    run: None,
                    sources: Default::default(),
                    experiment: None,
                });
                e.sources.extend(sources.iter().copied());
                if let Some(rb) = run {
                    if e.run
                        .as_ref()
                        .is_none_or(|cur| beats(rb.prob, rb.seq_no, cur))
                    {
                        e.run = Some(rb);
                    }
                }
                if let Some((xb, nr)) = exp {
                    if e.experiment
                        .as_ref()
                        .is_none_or(|(cur, _)| beats(xb.prob, xb.seq_no, cur))
                    {
                        e.experiment = Some((xb, nr));
                    }
                }
            };

            for ((acc_id, pep_id, at_u32, res_id, mod_id), raw) in raw_sites {
                let acc = acc_intern.values()[acc_id as usize].as_str();
                let pep = pep_intern.values()[pep_id as usize].as_str();
                let res = res_intern.values()[res_id as usize].as_str();
                let modi = mod_intern.values()[mod_id as usize].as_str();
                let at = at_u32 as usize;

                let starts: &[usize] = if let Some(seq) = proteins.get(acc) {
                    let by_pep = occ_cache.entry(acc_id).or_default();
                    by_pep
                        .entry(pep_id)
                        .or_insert_with(|| occurrences(seq, pep))
                        .as_slice()
                } else {
                    &[]
                };
                if starts.is_empty() {
                    let key: SiteKey = (
                        acc.to_string(),
                        None,
                        pep.to_string(),
                        at,
                        res.to_string(),
                        modi.to_string(),
                    );
                    merge_into(key, raw.run, &raw.sources, raw.experiment);
                } else {
                    for (idx, &start) in starts.iter().enumerate() {
                        let key: SiteKey = (
                            acc.to_string(),
                            Some(start + at),
                            String::new(),
                            0,
                            res.to_string(),
                            modi.to_string(),
                        );
                        if idx + 1 == starts.len() {
                            merge_into(key, raw.run, &raw.sources, raw.experiment);
                            break;
                        }
                        let run_c = raw.run.as_ref().map(RawBest::clone_best);
                        let exp_c = raw.experiment.as_ref().map(|(b, nr)| (b.clone_best(), *nr));
                        merge_into(key, run_c, &raw.sources, exp_c);
                    }
                }
            }
            for (k, r) in merged {
                sites.insert(
                    k,
                    SiteRow {
                        run: r.run.map(RawBest::into_site_best),
                        sources: r.sources,
                        experiment: r.experiment.map(|(b, nr)| (b.into_site_best(), nr)),
                    },
                );
            }
        } else {
            for ((acc_id, pep_id, at_u32, res_id, mod_id), raw) in raw_sites {
                let key: SiteKey = (
                    acc_intern.values()[acc_id as usize].clone(),
                    None,
                    pep_intern.values()[pep_id as usize].clone(),
                    at_u32 as usize,
                    res_intern.values()[res_id as usize].clone(),
                    mod_intern.values()[mod_id as usize].clone(),
                );
                sites.insert(
                    key,
                    SiteRow {
                        run: raw.run.map(RawBest::into_site_best),
                        sources: raw.sources,
                        experiment: raw.experiment.map(|(b, nr)| (b.into_site_best(), nr)),
                    },
                );
            }
        }
        Ok(sites)
    }

    fn emit_sites(
        &self,
        sites: &std::collections::BTreeMap<SiteKey, SiteRow>,
        col_names: &[&str],
        get_q: impl Fn(&str, i32, usize) -> f64,
    ) -> Result<()> {
        write_tsv(self.out_sites, |w| {
            write!(
                w,
                "protein\tprotein_position\tresidue\tmodification\tpeptide\tpeptide_position\t\
                 site_probability\tsite_flr_model\tsite_flr_decoy\tbest_site_peptidoform\tn_runs"
            )?;
            if self.experiment.is_some() {
                write!(
                    w,
                    "\texperiment_site_probability\texperiment_site_flr_model\t\
                     experiment_site_flr_decoy\texperiment_best_site_peptidoform\texperiment_n_runs"
                )?;
            }
            if !col_names.is_empty() {
                write!(w, "\tprecursor\tcharge")?;
                for name in col_names {
                    write!(w, "\t{}", tsv_safe(name))?;
                }
            }
            writeln!(w)?;
            for ((acc, ppos, pep, pepos, res, m), r) in sites {
                // the observation that names the peptide: the per-run best, else the
                // experiment's
                let Some(named) = r.run.as_ref().or(r.experiment.as_ref().map(|x| &x.0)) else {
                    continue;
                };
                write!(w, "{}\t", tsv_safe(acc))?;
                if let Some(p) = ppos {
                    write!(w, "{p}")?;
                }
                write!(w, "\t{res}\t{}\t", tsv_safe(m))?;
                if ppos.is_some() {
                    // numbered on the protein: name the peptide of the best placement
                    write!(
                        w,
                        "{}\t{}\t",
                        tsv_safe(&base_sequence(&named.best)),
                        named.at
                    )?;
                } else {
                    write!(w, "{}\t{pepos}\t", tsv_safe(pep))?;
                }
                match &r.run {
                    None => w.write_all(b"\t\t\t\t0")?,
                    Some(b) => {
                        write!(w, "{:.4}\t", b.prob)?;
                        write_opt_f64(w, b.flr_model)?;
                        w.write_all(b"\t")?;
                        write_opt_f64(w, b.flr_decoy)?;
                        write!(w, "\t{}\t{}", tsv_safe(&b.best), r.sources.len())?;
                    }
                }
                if self.experiment.is_some() {
                    match &r.experiment {
                        Some((b, n)) => {
                            write!(w, "\t{:.4}\t", b.prob)?;
                            write_opt_f64(w, b.flr_model)?;
                            w.write_all(b"\t")?;
                            write_opt_f64(w, b.flr_decoy)?;
                            write!(w, "\t{}\t{n}", tsv_safe(&b.best))?;
                        }
                        None => w.write_all(b"\t\t\t\t\t")?,
                    }
                }
                if !col_names.is_empty() {
                    write!(
                        w,
                        "\t{}\t{}",
                        tsv_safe(&named.precursor.0),
                        named.precursor.1
                    )?;
                    for r_idx in 0..col_names.len() {
                        w.write_all(b"\t")?;
                        write_qcell(w, get_q(&named.precursor.0, named.precursor.1, r_idx))?;
                    }
                }
                writeln!(w)?;
            }
            Ok(())
        })?;
        tracing::info!(
            sites = sites.len(),
            out = self.out_sites,
            "report: sites.tsv"
        );
        Ok(())
    }

    fn write_sites(&self, quant: &[SiteQuant]) -> Result<()> {
        let sites = self.collect_sites()?;
        let names: Vec<&str> = quant.iter().map(|(n, _)| n.as_str()).collect();
        self.emit_sites(&sites, &names, |pf, charge, r| {
            quant[r]
                .1
                .get(&(pf.to_string(), charge))
                .copied()
                .unwrap_or(f64::NAN)
        })
    }

    fn write_sites_streaming(&self, col_names: &[String], quant_paths: &[String]) -> Result<()> {
        let sites = self.collect_sites()?;
        if quant_paths.is_empty() {
            return self.emit_sites(&sites, &[], |_, _, _| f64::NAN);
        }
        let names: Vec<&str> = col_names.iter().map(String::as_str).collect();
        let n_runs = quant_paths.len();
        let mut site_idx: HashMap<&str, ChargeSlots> = HashMap::new();
        let mut n_site_precs = 0usize;
        for row in sites.values() {
            let Some(named) = row.run.as_ref().or(row.experiment.as_ref().map(|x| &x.0)) else {
                continue;
            };
            match site_idx.entry(named.precursor.0.as_str()) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(ChargeSlots::One(named.precursor.1, n_site_precs));
                    n_site_precs += 1;
                }
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    e.get_mut()
                        .get_or_insert(named.precursor.1, &mut n_site_precs);
                }
            }
        }
        let site_quants = if n_site_precs == 0 {
            Vec::new()
        } else {
            load_quant_column(quant_paths, "quantity", &site_idx, n_site_precs)?
        };
        self.emit_sites(&sites, &names, |pf, charge, r| {
            site_idx
                .get(pf)
                .and_then(|s| s.get(charge))
                .map(|id| site_quants[id * n_runs + r])
                .unwrap_or(f64::NAN)
        })
    }
}

#[cfg(test)]
mod tests;
