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

use anyhow::{Context, Result};
use mumdia_io::table::TableFile;

use crate::protein_annotations::{tsv_safe, ProteinAnnotations};
use crate::quant_lfq::base_sequence;
use crate::stages::localise::hypotheses;

mod precursor_long;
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
    fn read(t: &TableFile) -> Result<GroupQ> {
        let target = t.str_eq("label", "target")?;
        let peptide = peptide_winner_q(t, &target)?;
        let (rows, qs) = winner_rows(t, &target, "pg_q_value")?;
        let pg = t.str_rows("protein_group", &rows)?;
        let mut protein_group: HashMap<String, f64> = HashMap::new();
        for (g, q) in pg.into_iter().zip(qs) {
            let e = protein_group.entry(g).or_insert(q);
            *e = e.min(q);
        }
        Ok(GroupQ {
            peptide,
            protein_group,
        })
    }

    fn peptide(&self, base: u32) -> f64 {
        self.peptide.get(&base).copied().unwrap_or(1.0)
    }

    fn protein_group(&self, pg: &str) -> f64 {
        self.protein_group.get(pg).copied().unwrap_or(1.0)
    }
}

/// The columns of the printable rows `precursors.tsv` needs beyond those of
/// `peptides.tsv`, read only when it is written.
struct PrecursorCols {
    prec_q: Vec<f64>,
    base: Vec<u32>,
    groups: GroupQ,
}

impl PrecursorCols {
    fn read(t: &TableFile, rows: &[usize]) -> Result<PrecursorCols> {
        Ok(PrecursorCols {
            prec_q: t.f64_rows("precursor_q", rows)?,
            base: t.u32_rows("base_peptide_id", rows)?,
            groups: GroupQ::read(t)?,
        })
    }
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
    ann: &Option<ProteinAnnotations>,
    protein: &str,
) -> Result<()> {
    match ann {
        Some(a) => write!(w, "{}", a.cells(protein))?,
        None => write!(w, "\t\t\t")?,
    }
    Ok(())
}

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

/// Pass 1 of a report: the rows it can print, ascending, and their transfer flags.
///
/// A report prints a row only when it is a target that was transferred or has one of
/// `q_cols` at or below the threshold (the `accepted` rule of both reports; a NaN q fails
/// `<=`, as it does there). Everything else only fed the two full sorts. On the
/// 258.75M-row pooled immunopeptidomics table, holding four string columns for every row
/// was ~55 GB and a billion allocations to print ~10^5 rows. This reads `label`, the flag
/// and the q columns as bits and a fold, 3 bytes a row, so pass 2 reads the printed
/// columns for the returned rows only.
fn printable_rows(
    t: &TableFile,
    q_cols: &[&str],
    q_threshold: f64,
) -> Result<(Vec<usize>, Vec<bool>)> {
    let n = t.nrows;
    let target = t.str_eq("label", "target")?;
    let flag = transfer_flag(t)?;
    let mut hit = vec![false; n];
    for name in q_cols {
        t.visit_f64(name, |first, v| {
            let Some(slot) = hit.get_mut(first..first + v.len()) else {
                anyhow::bail!("report: column '{name}' has more rows than the table's {n}");
            };
            for (h, &q) in slot.iter_mut().zip(v) {
                *h |= q <= q_threshold;
            }
            Ok(())
        })?;
    }
    if target.len() != n {
        anyhow::bail!("report: `label` has {} rows against {n}", target.len());
    }
    let rows: Vec<usize> = (0..n)
        .filter(|&i| target[i] && (flag.as_ref().is_some_and(|f| f[i]) || hit[i]))
        .collect();
    let flags = match &flag {
        Some(f) => rows.iter().map(|&i| f[i]).collect(),
        None => vec![false; rows.len()],
    };
    Ok((rows, flags))
}

/// The `is_transferred` and `transfer_q` cells of printable row `j`. The acceptance basis is
/// exported with every row because the acceptance rule is otherwise invisible in the TSV: a
/// transferred row keeps its grouped q, usually 1.0, and a tighter threshold does not revoke a
/// transfer that already passed `mbr.q_transfer` (docs/29 #19). A transfer is a peptide-level
/// acceptance and not protein-group confidence; a group admitted through one carries the flag
/// so a reader can tell.
fn transfer_cells(is_transferred: &[bool], transfer_q: &[f64], j: usize) -> String {
    if is_transferred[j] {
        let q = if transfer_q[j].is_nan() {
            String::new()
        } else {
            format!("{:.6}", transfer_q[j])
        };
        format!("\ttrue\t{q}")
    } else {
        "\tfalse\t".to_string()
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
    let with_precursors = precursors_writable(&t, p.out_precursors, p.scored);
    // Match-between-runs acceptance, when this table has been through `mumdia mbr`.
    // MBR lowers the three PSM-level q columns and neither of the two grouped columns
    // this stage filters on, so without this a `mumdia mbr` followed by `mumdia report`
    // showed no transfers at all. Same contract as `quant`: a transfer has already
    // passed `mbr.q_transfer`, and a decoy is still never reported.
    let mut q_cols = vec!["peptide_q_value", "pg_q_value"];
    if with_precursors {
        q_cols.push("precursor_q");
    }
    let (rows, is_transferred) = printable_rows(&t, &q_cols, p.q_threshold)?;
    let pform = t.str_rows("peptidoform", &rows)?;
    let charge = t.i32_rows("charge", &rows)?;
    let protein = t.str_rows("protein", &rows)?;
    let pep_q = t.f64_rows("peptide_q_value", &rows)?;
    let pg = t.str_rows("protein_group", &rows)?;
    let pg_q = t.f64_rows("pg_q_value", &rows)?;
    let score = t.f64_rows("score", &rows)?;
    let transfer_q = transfer_q_rows(&t, &rows)?;
    let prec_cols = if with_precursors {
        Some(PrecursorCols::read(&t, &rows)?)
    } else {
        None
    };
    let m = rows.len();
    // Every printable row is a target (pass 1), so this is the one-pass rule
    // `label == "target" && (is_transferred || q <= threshold)` on them.
    let accepted = |j: usize, q: &[f64]| is_transferred[j] || q[j] <= p.q_threshold;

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

    // Peptides, best q first, unique by (peptidoform, charge).
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| pep_q[a].total_cmp(&pep_q[b]));
    let mut seen: HashSet<(String, i32)> = HashSet::new();
    let mut seen_strip: HashSet<String> = HashSet::new();
    let site_cells = match loc {
        Some(l) => Some(l.lookup(false)?),
        None => None,
    };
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
            if !accepted(j, &pep_q) {
                continue;
            }
            seen_strip.insert(base_sequence(&pform[j]));
            let key = (pform[j].clone(), charge[j]);
            if !seen.insert(key.clone()) {
                continue;
            }
            let qv = pep_quant.get(&key).copied().unwrap_or(f64::NAN);
            write!(
                w,
                "{}\t{}\t{}\t{}\t{:.6}\t{:.4}\t{}{}",
                tsv_safe(&pform[j]),
                tsv_safe(&base_sequence(&pform[j])),
                charge[j],
                tsv_safe(&protein[j]),
                pep_q[j],
                score[j],
                qcell(qv),
                transfer_cells(&is_transferred, &transfer_q, j)
            )?;
            if let Some(cells) = &site_cells {
                write!(w, "{}", cells.cells(0, &pform[j], charge[j]))?;
            }
            annotation_cells(w, &ann, &protein[j])?;
            writeln!(w)?;
            npep += 1;
        }
        Ok(())
    })?;

    // Protein groups, best q first, unique.
    let mut porder: Vec<usize> = (0..m).collect();
    porder.sort_by(|&a, &b| pg_q[a].total_cmp(&pg_q[b]));
    let mut pseen: HashSet<String> = HashSet::new();
    let mut nprot = 0u64;
    write_tsv(p.out_proteins, |w2| {
        write!(
            w2,
            "protein_group\tq_value\tquantity\tis_transferred\ttransfer_q"
        )?;
        annotation_header(w2)?;
        writeln!(w2)?;
        for &j in &porder {
            if !accepted(j, &pg_q) || pg[j].is_empty() {
                continue;
            }
            if !pseen.insert(pg[j].clone()) {
                continue;
            }
            let qv = prot_quant.get(&pg[j]).copied().unwrap_or(f64::NAN);
            write!(
                w2,
                "{}\t{:.6}\t{}{}",
                tsv_safe(&pg[j]),
                pg_q[j],
                qcell(qv),
                transfer_cells(&is_transferred, &transfer_q, j)
            )?;
            annotation_cells(w2, &ann, &pg[j])?;
            writeln!(w2)?;
            nprot += 1;
        }
        Ok(())
    })?;

    // Precursors: every accepted (peptidoform, charge) on `precursor_q`, with the q of
    // its base peptide and protein group read from their winning rows.
    let mut nprec: Option<u64> = None;
    if let (Some(out), Some(pc)) = (p.out_precursors, &prec_cols) {
        let apex_rt = if t.has_column("apex_rt") {
            t.f64_rows("apex_rt", &rows)?
        } else {
            vec![f64::NAN; m]
        };
        let order = precursor_order(&pform, &charge, &pc.prec_q, &is_transferred, p.q_threshold);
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
            for &j in &order {
                precursor_head_cells(
                    w3,
                    &pform[j],
                    charge[j],
                    &protein[j],
                    &pg[j],
                    pc.prec_q[j],
                    pc.groups.peptide(pc.base[j]),
                    pc.groups.protein_group(&pg[j]),
                    score[j],
                )?;
                let rt = if apex_rt[j].is_finite() {
                    format!("{:.2}", apex_rt[j])
                } else {
                    String::new()
                };
                let key = (pform[j].clone(), charge[j]);
                let qv = pep_quant.get(&key).copied().unwrap_or(f64::NAN);
                write!(w3, "\t{rt}\t{}", qcell(qv))?;
                if let Some(cm) = &pep_conf {
                    write!(w3, "\t{}", conf_cell(cm.get(&key).copied().flatten()))?;
                }
                write!(w3, "{}", transfer_cells(&is_transferred, &transfer_q, j))?;
                if let Some(cells) = &site_cells {
                    write!(w3, "{}", cells.cells(0, &pform[j], charge[j]))?;
                }
                annotation_cells(w3, &ann, &protein[j])?;
                writeln!(w3)?;
            }
            Ok(())
        })?;
        nprec = Some(order.len() as u64);
    }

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
        stripped_sequences = seen_strip.len() as u64,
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
    let with_precursors = precursors_writable(&t, p.out_precursors, p.scored);
    // Two passes, as in `run`: the printable rows (a target, transferred or at the
    // threshold on the experiment-wide peptide or protein-group q, or on its own
    // `run_psm_q` for `n_runs`), then their printed columns only.
    let mut q_cols = vec!["peptide_q_value", "pg_q_value", "run_psm_q"];
    if with_precursors {
        q_cols.push("precursor_q");
    }
    let (rows, is_transferred) = printable_rows(&t, &q_cols, p.q_threshold)?;
    let pform = t.str_rows("peptidoform", &rows)?;
    let charge = t.i32_rows("charge", &rows)?;
    let protein = t.str_rows("protein", &rows)?;
    let pep_q = t.f64_rows("peptide_q_value", &rows)?;
    let pg = t.str_rows("protein_group", &rows)?;
    let pg_q = t.f64_rows("pg_q_value", &rows)?;
    let score = t.f64_rows("score", &rows)?;
    let source = t.u32_rows("source", &rows)?;
    let run_q = t.f64_rows("run_psm_q", &rows)?;
    let transfer_q = transfer_q_rows(&t, &rows)?;
    let prec_cols = if with_precursors {
        Some(PrecursorCols::read(&t, &rows)?)
    } else {
        None
    };
    let m = rows.len();
    // Every printable row is a target, so this is the one-pass rule on them.
    let accepted = |j: usize, q: &[f64]| is_transferred[j] || q[j] <= p.q_threshold;

    // Runs in which each precursor / protein group was identified on its own per-run FDR.
    let mut pep_runs: HashMap<(String, i32), Vec<bool>> = HashMap::new();
    let mut pg_runs: HashMap<String, Vec<bool>> = HashMap::new();
    for j in 0..m {
        if !accepted(j, &run_q) {
            continue;
        }
        let s = source[j] as usize;
        if s >= n_runs {
            anyhow::bail!(
                "experiment report: row {} of {} has source {s} but only {n_runs} run names \
                 were given",
                rows[j],
                p.scored
            );
        }
        pep_runs
            .entry((pform[j].clone(), charge[j]))
            .or_insert_with(|| vec![false; n_runs])[s] = true;
        if !pg[j].is_empty() {
            pg_runs
                .entry(pg[j].clone())
                .or_insert_with(|| vec![false; n_runs])[s] = true;
        }
    }
    let count = |v: Option<&Vec<bool>>| v.map(|b| b.iter().filter(|&&x| x).count()).unwrap_or(0);

    // Per-run precursor quantities, one map per run, NaN for an unquantified precursor.
    let mut pep_quant: Vec<HashMap<(String, i32), f64>> =
        Vec::with_capacity(p.peptide_quants.len());
    // Per-run first-pass flags (`peptide_quant` v3, `mbr.first_pass_flag`) and per-run
    // quantification confidence (`peptide_quant` v5, `quant.quant_confidence`). Each is
    // emitted only when every table carries the column, so a report without it keeps its
    // bytes.
    let first_pass_col = crate::stages::quant::FIRST_PASS_ID;
    let conf_col = crate::stages::quant::QUANT_CONFIDENCE;
    let mut all_flagged = !p.peptide_quants.is_empty();
    let mut all_conf = !p.peptide_quants.is_empty();
    for path in p.peptide_quants {
        let tf = TableFile::open(path)?;
        all_flagged &= tf.has_column(first_pass_col);
        all_conf &= tf.has_column(conf_col);
    }
    let mut pep_first: Vec<HashMap<(String, i32), bool>> = Vec::new();
    let mut pep_conf: Vec<HashMap<(String, i32), Option<f64>>> = Vec::new();
    for path in p.peptide_quants {
        let q = TableFile::open(path)?;
        let qp = q.str("peptidoform")?;
        let qc = q.i32("charge")?;
        let qq = q.f64("quantity")?;
        if all_conf {
            let qconf = q.opt_f64(conf_col).with_context(|| {
                format!(
                    "experiment report: `{conf_col}` of {path} is present but not a float column"
                )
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
            pep_quant.push(mq);
            pep_conf.push(mc);
        } else {
            pep_quant.push(largest_quantities(
                (0..q.nrows).map(|i| ((qp[i].clone(), qc[i]), qq[i])),
            ));
        }
        if all_flagged {
            let qf = q.bool(first_pass_col).with_context(|| {
                format!(
                    "experiment report: `{first_pass_col}` of {path} is present but not a \
                     boolean column"
                )
            })?;
            let mut flags: HashMap<(String, i32), bool> = HashMap::new();
            for i in 0..q.nrows {
                *flags.entry((qp[i].clone(), qc[i])).or_insert(false) |= qf[i];
            }
            pep_first.push(flags);
        }
    }
    // Cross-run protein quantities: protein_group -> per-run MaxLFQ value, NaN for none.
    let mut prot_lfq: HashMap<String, Vec<f64>> = HashMap::new();
    if let Some(path) = p.protein_lfq {
        let l = TableFile::open(path)?;
        let lg = l.str("protein_group")?;
        let lr = l.i32("run")?;
        let lq = l.f64("quantity")?;
        for i in 0..l.nrows {
            if lr[i] < 0 || lr[i] as usize >= n_runs {
                continue;
            }
            prot_lfq
                .entry(lg[i].clone())
                .or_insert_with(|| vec![f64::NAN; n_runs])[lr[i] as usize] = lq[i];
        }
    }

    // Precursors: best experiment-wide q first, unique by (peptidoform, charge). The
    // winner carries the grouped q; its copies in other runs carry 1.0 and are skipped
    // here but counted in `n_runs` above.
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| pep_q[a].total_cmp(&pep_q[b]));
    let mut seen: HashSet<(String, i32)> = HashSet::new();
    let mut seen_strip: HashSet<String> = HashSet::new();
    let site_cells = match loc {
        Some(l) => Some(l.lookup(true)?),
        None => None,
    };
    let mut npep = 0u64;
    write_tsv(p.out_peptides, |w| {
        write!(
            w,
            "precursor\tstripped_sequence\tcharge\tprotein\tq_value\tscore\tn_runs"
        )?;
        if !pep_quant.is_empty() {
            for name in &run_names {
                write!(w, "\tquantity_{name}")?;
            }
        }
        for name in run_names.iter().take(pep_first.len()) {
            write!(w, "\tfirst_pass_{name}")?;
        }
        write!(w, "\tis_transferred\ttransfer_q")?;
        if let Some(c) = &site_cells {
            write!(w, "{}", c.header())?;
        }
        annotation_header(w)?;
        writeln!(w)?;
        for &j in &order {
            if !accepted(j, &pep_q) {
                continue;
            }
            seen_strip.insert(base_sequence(&pform[j]));
            let key = (pform[j].clone(), charge[j]);
            if !seen.insert(key.clone()) {
                continue;
            }
            write!(
                w,
                "{}\t{}\t{}\t{}\t{:.6}\t{:.4}\t{}",
                tsv_safe(&pform[j]),
                tsv_safe(&base_sequence(&pform[j])),
                charge[j],
                tsv_safe(&protein[j]),
                pep_q[j],
                score[j],
                count(pep_runs.get(&key))
            )?;
            for quant in &pep_quant {
                write!(
                    w,
                    "\t{}",
                    qcell(quant.get(&key).copied().unwrap_or(f64::NAN))
                )?;
            }
            // Empty where the run has no quant row for the precursor, as its quantity cell is.
            for flags in &pep_first {
                match flags.get(&key) {
                    Some(true) => write!(w, "\ttrue")?,
                    Some(false) => write!(w, "\tfalse")?,
                    None => write!(w, "\t")?,
                }
            }
            write!(w, "{}", transfer_cells(&is_transferred, &transfer_q, j))?;
            if let Some(cells) = &site_cells {
                write!(w, "{}", cells.cells(source[j], &pform[j], charge[j]))?;
            }
            annotation_cells(w, &ann, &protein[j])?;
            writeln!(w)?;
            npep += 1;
        }
        Ok(())
    })?;

    // Protein groups: best experiment-wide q first, unique.
    let mut porder: Vec<usize> = (0..m).collect();
    porder.sort_by(|&a, &b| pg_q[a].total_cmp(&pg_q[b]));
    let mut pseen: HashSet<String> = HashSet::new();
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
            if !accepted(j, &pg_q) || pg[j].is_empty() {
                continue;
            }
            if !pseen.insert(pg[j].clone()) {
                continue;
            }
            write!(
                w2,
                "{}\t{:.6}\t{}",
                tsv_safe(&pg[j]),
                pg_q[j],
                count(pg_runs.get(&pg[j]))
            )?;
            if p.protein_lfq.is_some() {
                let none = vec![f64::NAN; n_runs];
                // 0 in the matrix is a run in which the group has no feature: a missing value,
                // printed empty as in precursors.tsv, not an abundance of zero.
                for &x in prot_lfq.get(&pg[j]).unwrap_or(&none) {
                    let x = if x > 0.0 { x } else { f64::NAN };
                    write!(w2, "\t{}", qcell(x))?;
                }
            }
            write!(w2, "{}", transfer_cells(&is_transferred, &transfer_q, j))?;
            annotation_cells(w2, &ann, &pg[j])?;
            writeln!(w2)?;
            nprot += 1;
        }
        Ok(())
    })?;

    // Precursors: every accepted (peptidoform, charge) on the experiment-wide
    // `precursor_q`, one row each (its winning row across the runs), with `n_runs` on
    // `run_psm_q` and the per-run columns of peptides.tsv plus the cross-run normalised
    // precursor quantity.
    let mut nprec: Option<u64> = None;
    if let (Some(out), Some(pc)) = (p.out_precursors, &prec_cols) {
        let mut prec_lfq: HashMap<(String, i32), Vec<f64>> = HashMap::new();
        if let Some(path) = p.precursor_lfq {
            let l = TableFile::open(path)?;
            let lg = l.str("group")?;
            let lz = l.i32("charge")?;
            let lr = l.i32("run")?;
            let lq = l.f64("quantity")?;
            for i in 0..l.nrows {
                if lr[i] < 0 || lr[i] as usize >= n_runs {
                    continue;
                }
                prec_lfq
                    .entry((lg[i].clone(), lz[i]))
                    .or_insert_with(|| vec![f64::NAN; n_runs])[lr[i] as usize] = lq[i];
            }
        }
        // The recipe's per-run quantity (`quantity_normalised`), one map per run; a null or
        // non-positive value is an unquantified precursor, as for `quantity_<run>`.
        if !p.peptide_quants_normalised.is_empty() && p.peptide_quants_normalised.len() != n_runs {
            anyhow::bail!(
                "experiment report: {} normalised quant tables for {n_runs} runs",
                p.peptide_quants_normalised.len()
            );
        }
        let mut recipe: Vec<HashMap<(String, i32), f64>> =
            Vec::with_capacity(p.peptide_quants_normalised.len());
        for path in p.peptide_quants_normalised {
            let q = TableFile::open(path)?;
            let qp = q.str("peptidoform")?;
            let qc = q.i32("charge")?;
            let qq = q.opt_f64("quantity_normalised")?;
            recipe.push(largest_quantities(
                (0..q.nrows).map(|i| ((qp[i].clone(), qc[i]), qq[i].unwrap_or(f64::NAN))),
            ));
        }
        let order = precursor_order(&pform, &charge, &pc.prec_q, &is_transferred, p.q_threshold);
        write_tsv(out, |w3| {
            write!(w3, "{PRECURSOR_HEADER_HEAD}\tn_runs")?;
            if !pep_quant.is_empty() {
                for name in &run_names {
                    write!(w3, "\tquantity_{name}")?;
                }
            }
            if p.precursor_lfq.is_some() {
                for name in &run_names {
                    write!(w3, "\tnormalised_{name}")?;
                }
            }
            for name in run_names.iter().take(recipe.len()) {
                write!(w3, "\trecipe_{name}")?;
            }
            for name in run_names.iter().take(pep_first.len()) {
                write!(w3, "\tfirst_pass_{name}")?;
            }
            if !pep_conf.is_empty() {
                write!(w3, "\tprecursor_quant_confidence")?;
                for name in run_names.iter().take(pep_conf.len()) {
                    write!(w3, "\tquant_confidence_{name}")?;
                }
            }
            write!(w3, "\tis_transferred\ttransfer_q")?;
            if let Some(c) = &site_cells {
                write!(w3, "{}", c.header())?;
            }
            annotation_header(w3)?;
            writeln!(w3)?;
            let none = vec![f64::NAN; n_runs];
            for &j in &order {
                precursor_head_cells(
                    w3,
                    &pform[j],
                    charge[j],
                    &protein[j],
                    &pg[j],
                    pc.prec_q[j],
                    pc.groups.peptide(pc.base[j]),
                    pc.groups.protein_group(&pg[j]),
                    score[j],
                )?;
                let key = (pform[j].clone(), charge[j]);
                write!(w3, "\t{}", count(pep_runs.get(&key)))?;
                for quant in &pep_quant {
                    write!(
                        w3,
                        "\t{}",
                        qcell(quant.get(&key).copied().unwrap_or(f64::NAN))
                    )?;
                }
                if p.precursor_lfq.is_some() {
                    // The matrix stores 0 for a run in which the precursor has no quantity;
                    // that is a missing value, not an abundance of zero, so it prints empty,
                    // as an unquantified `quantity_<run>` does.
                    for &x in prec_lfq.get(&key).unwrap_or(&none) {
                        let x = if x > 0.0 { x } else { f64::NAN };
                        write!(w3, "\t{}", qcell(x))?;
                    }
                }
                for quant in &recipe {
                    let x = quant.get(&key).copied().unwrap_or(f64::NAN);
                    write!(w3, "\t{}", qcell(if x > 0.0 { x } else { f64::NAN }))?;
                }
                for flags in &pep_first {
                    match flags.get(&key) {
                        Some(true) => write!(w3, "\ttrue")?,
                        Some(false) => write!(w3, "\tfalse")?,
                        None => write!(w3, "\t")?,
                    }
                }
                if !pep_conf.is_empty() {
                    let vals: Vec<f64> = pep_conf
                        .iter()
                        .filter_map(|m| m.get(&key).copied().flatten().filter(|v| v.is_finite()))
                        .collect();
                    let agg = crate::stages::quant_pattern::aggregate_precursor_confidence(&vals);
                    write!(w3, "\t{}", conf_cell(agg))?;
                    for m in &pep_conf {
                        write!(w3, "\t{}", conf_cell(m.get(&key).copied().flatten()))?;
                    }
                }
                write!(w3, "{}", transfer_cells(&is_transferred, &transfer_q, j))?;
                if let Some(cells) = &site_cells {
                    write!(w3, "{}", cells.cells(source[j], &pform[j], charge[j]))?;
                }
                annotation_cells(w3, &ann, &protein[j])?;
                writeln!(w3)?;
            }
            Ok(())
        })?;
        nprec = Some(order.len() as u64);
    }

    if let Some(l) = loc {
        let quant: Vec<SiteQuant> = run_names
            .iter()
            .zip(&pep_quant)
            .map(|(name, q)| (format!("quantity_{name}"), q))
            .collect();
        l.write_sites(&quant)?;
    }
    tracing::info!(
        precursors = npep,
        stripped_sequences = seen_strip.len() as u64,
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
    by: HashMap<(u32, String, i32), String>,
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
    fn cells(&self, source: u32, pf: &str, charge: i32) -> String {
        let s = if self.any_source { 0 } else { source };
        self.by
            .get(&(s, pf.to_string(), charge))
            .cloned()
            .unwrap_or_else(|| {
                if self.experiment {
                    "\t\t\t\t\t\t".to_string()
                } else {
                    "\t\t\t".to_string()
                }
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

/// One localised site of `sites.tsv`, keyed by protein and position.
struct SiteRow {
    /// The best over the runs' localised peak representatives that name the site.
    run: Option<SiteBest>,
    sources: std::collections::BTreeSet<u32>,
    /// The experiment level: the best over the localised consensus peaks that name the site,
    /// and the runs summed into it.
    experiment: Option<(SiteBest, u32)>,
}

/// The site probability of every slot in a `site_probabilities` cell of a peptide of
/// `n_res` residues.
fn slot_probabilities(cell: &str, n_res: usize) -> HashMap<usize, f64> {
    cell.split(';')
        .filter_map(|c| {
            let (label, v) = c.split_once(':')?;
            Some((
                hypotheses::parse_slot_label(label, n_res)?,
                v.parse::<f64>().ok()?,
            ))
        })
        .collect()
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

fn experiment_peaks(path: &str) -> Result<ExperimentPeaks> {
    let t = TableFile::open(path)?;
    let runs = t.str("runs")?;
    let probs = t.opt_str("site_probabilities")?;
    let localised = t.bool("localised")?;
    let best = t.opt_str("best_site_peptidoform")?;
    let mut out = HashMap::new();
    for i in 0..t.nrows {
        for m in runs[i].split(';').filter(|m| !m.is_empty()) {
            let Some((s, p)) = m.split_once(':') else {
                continue;
            };
            let (Ok(s), Ok(p)) = (s.parse::<u32>(), p.parse::<i32>()) else {
                continue;
            };
            out.insert((s, p), (probs[i].clone(), localised[i], best[i].clone()));
        }
    }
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
    fn lookup(&self, per_source: bool) -> Result<SiteCells> {
        use std::collections::hash_map::Entry;
        let experiment = match self.experiment {
            Some(x) => Some(experiment_peaks(x)?),
            None => None,
        };
        let mut by: HashMap<(u32, String, i32), (f64, String)> = HashMap::new();
        for path in self.tables {
            let t = TableFile::open(path)?;
            let source = t.u32("source")?;
            let pf = t.str("peptidoform")?;
            let charge = t.i32("charge")?;
            let own = t.opt_f64("own_site_prob")?;
            let localised = t.bool("localised")?;
            let mods = t.str("localised_mod")?;
            let best = t.opt_str("best_site_peptidoform")?;
            let peak = if experiment.is_some() {
                t.opt_i32("isomer_peak_id")?
            } else {
                Vec::new()
            };
            for i in 0..t.nrows {
                let Some(b) = &best[i] else { continue };
                let own_localised = localised[i] && same_placement(b, &pf[i], &mods[i]);
                let s = if per_source { source[i] } else { 0 };
                let mut cells = format!(
                    "\t{}\t{own_localised}\t{}",
                    probability_cell(own[i]),
                    tsv_safe(b)
                );
                if let Some(x) = &experiment {
                    let found = peak[i].and_then(|pk| x.get(&(source[i], pk)));
                    match found {
                        Some((Some(ps), loc, Some(xb))) => {
                            let own_p = hypotheses::split(&pf[i], &mods[i]).and_then(|sp| {
                                let by_slot = slot_probabilities(ps, sp.residues.len());
                                sp.sites
                                    .iter()
                                    .map(|s| by_slot.get(s).copied())
                                    .collect::<Option<Vec<f64>>>()
                                    .map(|v| v.into_iter().fold(f64::INFINITY, f64::min))
                            });
                            cells.push_str(&format!(
                                "\t{}\t{}\t{}",
                                probability_cell(own_p),
                                *loc && same_placement(xb, &pf[i], &mods[i]),
                                tsv_safe(xb)
                            ));
                        }
                        _ => cells.push_str("\t\t\t"),
                    }
                }
                let rank = own[i]
                    .filter(|v| v.is_finite())
                    .unwrap_or(f64::NEG_INFINITY);
                match by.entry((s, pf[i].clone(), charge[i])) {
                    Entry::Vacant(e) => {
                        e.insert((rank, cells));
                    }
                    Entry::Occupied(mut e) if rank > e.get().0 => {
                        e.insert((rank, cells));
                    }
                    Entry::Occupied(_) => {}
                }
            }
        }
        Ok(SiteCells {
            by: by.into_iter().map(|(k, v)| (k, v.1)).collect(),
            any_source: !per_source,
            experiment: experiment.is_some(),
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
    fn write_sites(&self, quant: &[SiteQuant]) -> Result<()> {
        let proteins: HashMap<String, String> = match self.fasta {
            Some(f) => crate::stages::digest::read_fasta(f)?.into_iter().collect(),
            None => HashMap::new(),
        };
        // (protein, protein position, peptide, peptide position, residue, modification); an
        // N-terminal site is numbered at the first residue, with residue `N-term`
        type Key = (String, Option<usize>, String, usize, String, String);
        let mut sites: std::collections::BTreeMap<Key, SiteRow> = Default::default();
        // The keys of every site of placement `best` of modification `m` on `protein`, each
        // with its site probability from `ps` and its 1-based position in the peptide.
        let keys_of = |protein: &str, best: &str, ps: &str, m: &str| -> Vec<(Key, f64, usize)> {
            let Some(split) = hypotheses::split(best, m) else {
                return Vec::new();
            };
            let n_res = split.residues.len();
            let by_slot = slot_probabilities(ps, n_res);
            let peptide = String::from_utf8_lossy(&split.residues).into_owned();
            let mut out = Vec::new();
            for acc in protein.split(';').filter(|a| !a.is_empty()) {
                let starts = proteins
                    .get(acc)
                    .map(|seq| occurrences(seq, &peptide))
                    .unwrap_or_default();
                for &site in &split.sites {
                    let prob = by_slot.get(&site).copied().unwrap_or(f64::NAN);
                    // 1-based position in the peptide; the N-terminus at the first residue
                    let at = if site < n_res { site + 1 } else { 1 };
                    let residue = match split.residue_at(site) {
                        Some(c) => (c as char).to_string(),
                        None => hypotheses::N_TERM_LABEL.to_string(),
                    };
                    let key = |ppos: Option<usize>| -> Key {
                        (
                            acc.to_string(),
                            ppos,
                            if ppos.is_some() {
                                String::new()
                            } else {
                                peptide.clone()
                            },
                            if ppos.is_some() { 0 } else { at },
                            residue.clone(),
                            m.to_string(),
                        )
                    };
                    if starts.is_empty() {
                        out.push((key(None), prob, at));
                    }
                    for &start in &starts {
                        out.push((key(Some(start + at)), prob, at));
                    }
                }
            }
            out
        };
        let empty_row = || SiteRow {
            run: None,
            sources: Default::default(),
            experiment: None,
        };
        for path in self.tables {
            let t = TableFile::open(path)?;
            let source = t.u32("source")?;
            let pf = t.str("peptidoform")?;
            let charge = t.i32("charge")?;
            let label = t.str("label")?;
            let protein = t.str("protein")?;
            let rep = t.bool("is_peak_representative")?;
            let localised = t.bool("localised")?;
            let mods = t.str("localised_mod")?;
            let best = t.opt_str("best_site_peptidoform")?;
            let probs = t.opt_str("site_probabilities")?;
            let flr_m = t.opt_f64("site_flr_model")?;
            let flr_d = t.opt_f64("site_flr_decoy")?;
            for i in 0..t.nrows {
                if !(rep[i] && localised[i] && label[i] == "target") {
                    continue;
                }
                let (Some(b), Some(ps)) = (&best[i], &probs[i]) else {
                    continue;
                };
                for (key, prob, at) in keys_of(&protein[i], b, ps, &mods[i]) {
                    // a site the table gives no probability for is not a site of the row
                    if !prob.is_finite() {
                        continue;
                    }
                    let e = sites.entry(key).or_insert_with(empty_row);
                    e.sources.insert(source[i]);
                    if e.run.as_ref().is_none_or(|r| prob > r.prob) {
                        e.run = Some(SiteBest {
                            prob,
                            flr_model: flr_m[i],
                            flr_decoy: flr_d[i],
                            best: b.clone(),
                            at,
                            precursor: (pf[i].clone(), charge[i]),
                        });
                    }
                }
            }
        }
        if let Some(x) = self.experiment {
            let t = TableFile::open(x)?;
            let pf = t.str("peptidoform")?;
            let charge = t.i32("charge")?;
            let label = t.str("label")?;
            let protein = t.str("protein")?;
            let localised = t.bool("localised")?;
            let mods = t.str("localised_mod")?;
            let best = t.opt_str("best_site_peptidoform")?;
            let probs = t.opt_str("site_probabilities")?;
            let flr_m = t.opt_f64("site_flr_model")?;
            let flr_d = t.opt_f64("site_flr_decoy")?;
            let n_runs = t.u32("n_runs")?;
            for i in 0..t.nrows {
                if !(localised[i] && label[i] == "target") {
                    continue;
                }
                let (Some(b), Some(ps)) = (&best[i], &probs[i]) else {
                    continue;
                };
                for (key, prob, at) in keys_of(&protein[i], b, ps, &mods[i]) {
                    if !prob.is_finite() {
                        continue;
                    }
                    let e = sites.entry(key).or_insert_with(empty_row);
                    if e.experiment.as_ref().is_none_or(|x| prob > x.0.prob) {
                        e.experiment = Some((
                            SiteBest {
                                prob,
                                flr_model: flr_m[i],
                                flr_decoy: flr_d[i],
                                best: b.clone(),
                                at,
                                precursor: (pf[i].clone(), charge[i]),
                            },
                            n_runs[i],
                        ));
                    }
                }
            }
        }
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
            if !quant.is_empty() {
                write!(w, "\tprecursor\tcharge")?;
                for (name, _) in quant {
                    write!(w, "\t{}", tsv_safe(name))?;
                }
            }
            writeln!(w)?;
            let opt = |v: Option<f64>| v.map(|x| format!("{x:.4}")).unwrap_or_default();
            for ((acc, ppos, pep, pepos, res, m), r) in &sites {
                // the observation that names the peptide: the per-run best, else the
                // experiment's
                let Some(named) = r.run.as_ref().or(r.experiment.as_ref().map(|x| &x.0)) else {
                    continue;
                };
                let (pep_cell, pos_cell) = if ppos.is_some() {
                    // numbered on the protein: name the peptide of the best placement
                    (base_sequence(&named.best), named.at.to_string())
                } else {
                    (pep.clone(), pepos.to_string())
                };
                let run_cells = match &r.run {
                    None => "\t\t\t\t0".to_string(),
                    Some(b) => format!(
                        "{:.4}\t{}\t{}\t{}\t{}",
                        b.prob,
                        opt(b.flr_model),
                        opt(b.flr_decoy),
                        tsv_safe(&b.best),
                        r.sources.len()
                    ),
                };
                write!(
                    w,
                    "{}\t{}\t{res}\t{}\t{}\t{pos_cell}\t{run_cells}",
                    tsv_safe(acc),
                    ppos.map(|p| p.to_string()).unwrap_or_default(),
                    tsv_safe(m),
                    tsv_safe(&pep_cell),
                )?;
                if self.experiment.is_some() {
                    match &r.experiment {
                        Some((b, n)) => write!(
                            w,
                            "\t{:.4}\t{}\t{}\t{}\t{n}",
                            b.prob,
                            opt(b.flr_model),
                            opt(b.flr_decoy),
                            tsv_safe(&b.best)
                        )?,
                        None => write!(w, "\t\t\t\t\t")?,
                    }
                }
                if !quant.is_empty() {
                    write!(
                        w,
                        "\t{}\t{}",
                        tsv_safe(&named.precursor.0),
                        named.precursor.1
                    )?;
                    for (_, by_precursor) in quant {
                        let q = by_precursor.get(&named.precursor).copied();
                        write!(w, "\t{}", qcell(q.unwrap_or(f64::NAN)))?;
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
}

#[cfg(test)]
mod tests;
