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

    let pep_quant: HashMap<(String, i32), f64> = match p.peptide_quant {
        Some(path) => {
            let q = TableFile::open(path)?;
            let qp = q.str("peptidoform")?;
            let qc = q.i32("charge")?;
            let qq = q.f64("quantity")?;
            largest_quantities((0..q.nrows).map(|i| ((qp[i].clone(), qc[i]), qq[i])))
        }
        None => HashMap::new(),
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
            write!(
                w3,
                "{PRECURSOR_HEADER_HEAD}\tapex_rt\tquantity\tis_transferred\ttransfer_q"
            )?;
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
                let qv = pep_quant
                    .get(&(pform[j].clone(), charge[j]))
                    .copied()
                    .unwrap_or(f64::NAN);
                write!(
                    w3,
                    "\t{rt}\t{}{}",
                    qcell(qv),
                    transfer_cells(&is_transferred, &transfer_q, j)
                )?;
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
    // Per-run first-pass flags (`peptide_quant` v3, `mbr.first_pass_flag`): true where any
    // row of the precursor had a first-pass identification in that run. Only when every
    // table carries the column, so a report without it keeps its bytes.
    let first_pass_col = crate::stages::quant::FIRST_PASS_ID;
    let mut all_flagged = !p.peptide_quants.is_empty();
    for path in p.peptide_quants {
        all_flagged &= TableFile::open(path)?.has_column(first_pass_col);
    }
    let mut pep_first: Vec<HashMap<(String, i32), bool>> = Vec::new();
    for path in p.peptide_quants {
        let q = TableFile::open(path)?;
        let qp = q.str("peptidoform")?;
        let qc = q.i32("charge")?;
        let qq = q.f64("quantity")?;
        pep_quant.push(largest_quantities(
            (0..q.nrows).map(|i| ((qp[i].clone(), qc[i]), qq[i])),
        ));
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
            for name in run_names.iter().take(pep_first.len()) {
                write!(w3, "\tfirst_pass_{name}")?;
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
                for flags in &pep_first {
                    match flags.get(&key) {
                        Some(true) => write!(w3, "\ttrue")?,
                        Some(false) => write!(w3, "\tfalse")?,
                        None => write!(w3, "\t")?,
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
    // Reuse `mumdia_core::constants::DECOY_PREFIX` once #419 has merged.
    if best.starts_with("DECOY_") != pf.starts_with("DECOY_") {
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
mod tests {
    use super::*;
    use mumdia_io::table::{write_table, Col};

    /// Of several quant rows of one key the largest quantity is reported, wherever the row
    /// without one sits: read into a map row by row, the last row won, and a trailing null
    /// reported no quantity for a precursor that had one.
    #[test]
    fn duplicate_quant_rows_keep_their_largest_quantity() {
        let fold = |rows: &[(&str, f64)]| {
            largest_quantities(rows.iter().map(|&(k, q)| (k.to_string(), q)))
        };
        let m = fold(&[
            ("a", 5000.0),
            ("a", f64::NAN),
            ("b", f64::NAN),
            ("b", 20.0),
            ("b", 70.0),
            ("b", 30.0),
            ("c", 0.0),
            ("d", f64::NAN),
            ("e", f64::NAN),
            ("e", 0.0),
            ("f", 8.0),
            ("f", f64::INFINITY),
        ]);
        assert_eq!(m["a"], 5000.0);
        assert_eq!(m["b"], 70.0);
        // A key on one row keeps the value as read, whatever it is.
        assert_eq!(m["c"], 0.0);
        assert!(m["d"].is_nan());
        // No row with a quantity: the last one, as before.
        assert_eq!(m["e"], 0.0);
        assert_eq!(m["f"], 8.0);
        assert_eq!(m.len(), 6);
    }

    // The one-pass report as it was before the two-pass read (Q3 of the 2026-09-25
    // performance survey), kept verbatim so the tests can compare the TSV bytes.
    /// The match-between-runs acceptance basis of every row: the flag and the q it was
    /// accepted at, or all-false and all-NaN when the table has never been through
    /// `mumdia mbr`.
    ///
    /// Absent means absent; present means readable. A present column of the wrong type used
    /// to be swallowed by an `Err(_) => vec![false; n]` arm, so a boolean written as a
    /// nullable dtype or as int8 (which `mbr_worker.py` writes through pandas) silently
    /// removed EVERY transfer from both TSVs at exit 0, indistinguishable from an MBR run
    /// that transferred nothing while the parquet still showed them (docs/31 F2). This is the
    /// absent-versus-malformed rule `quant` and `audit` already follow.
    fn legacy_transfer_columns(t: &TableFile, n: usize) -> Result<(Vec<bool>, Vec<f64>)> {
        let flag = if t.has_column("is_transferred") {
            t.bool("is_transferred").with_context(|| {
                "report: `is_transferred` is present but not a boolean column; it is written by \
                 `mumdia mbr` and decides which rows are reported"
            })?
        } else {
            vec![false; n]
        };
        let q = if t.has_column("transfer_q") {
            t.f64("transfer_q")
                .with_context(|| "report: `transfer_q` is present but not a float column")?
        } else {
            vec![f64::NAN; n]
        };
        if flag.len() != n || q.len() != n {
            anyhow::bail!(
                "report: the transfer columns have {} and {} rows against {n} scored rows",
                flag.len(),
                q.len()
            );
        }
        Ok((flag, q))
    }

    /// Write peptides.tsv + proteins.tsv from a scored PSM table. Returns
    /// (n_peptides, n_protein_groups) at the FDR threshold.
    fn legacy_run(p: ReportParams) -> Result<(u64, u64)> {
        let t = TableFile::open(p.scored)?;
        let pform = t.str("peptidoform")?;
        let charge = t.i32("charge")?;
        let protein = t.str("protein")?;
        let label = t.str("label")?;
        let pep_q = t.f64("peptide_q_value")?;
        let pg = t.str("protein_group")?;
        let pg_q = t.f64("pg_q_value")?;
        let score = t.f64("score")?;
        let n = t.nrows;
        // Match-between-runs acceptance, when this table has been through `mumdia mbr`.
        // MBR lowers the three PSM-level q columns and neither of the two grouped columns
        // this stage filters on, so without this a `mumdia mbr` followed by `mumdia report`
        // showed no transfers at all. Same contract as `quant`: a transfer has already
        // passed `mbr.q_transfer`, and a decoy is still never reported.
        let (is_transferred, transfer_q) = legacy_transfer_columns(&t, n)?;
        let accepted = |i: usize, q: &[f64]| {
            label[i] == "target" && (is_transferred[i] || q[i] <= p.q_threshold)
        };
        // The acceptance basis is exported with every row (`is_transferred`, `transfer_q`),
        // because the rule above is otherwise invisible in the TSV: a transferred row keeps
        // its grouped q, usually 1.0, and a tighter threshold does not revoke a transfer that
        // already passed `mbr.q_transfer` (docs/29 #19). A transfer is a peptide-level
        // acceptance and not protein-group confidence; a group admitted through one carries
        // the flag so a reader can tell.
        let transfer_cells = |i: usize| -> String {
            if is_transferred[i] {
                let q = if transfer_q[i].is_nan() {
                    String::new()
                } else {
                    format!("{:.6}", transfer_q[i])
                };
                format!("\ttrue\t{q}")
            } else {
                "\tfalse\t".to_string()
            }
        };

        let pep_quant: HashMap<(String, i32), f64> = match p.peptide_quant {
            Some(path) => {
                let q = TableFile::open(path)?;
                let qp = q.str("peptidoform")?;
                let qc = q.i32("charge")?;
                let qq = q.f64("quantity")?;
                (0..q.nrows)
                    .map(|i| ((qp[i].clone(), qc[i]), qq[i]))
                    .collect()
            }
            None => HashMap::new(),
        };
        let prot_quant: HashMap<String, f64> = match p.protein_quant {
            Some(path) => {
                let q = TableFile::open(path)?;
                let qg = q.str("protein_group")?;
                let qq = q.f64("quantity")?;
                (0..q.nrows).map(|i| (qg[i].clone(), qq[i])).collect()
            }
            None => HashMap::new(),
        };

        // Peptides, best q first, unique by (peptidoform, charge).
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| pep_q[a].total_cmp(&pep_q[b]));
        let mut seen: HashSet<(String, i32)> = HashSet::new();
        let mut seen_strip: HashSet<String> = HashSet::new();
        // Atomic, like every parquet and json artifact. These two TSVs were the only
        // outputs still written straight to their final path, so an interruption left a
        // truncated `peptides.tsv` under the canonical name -- and unlike a truncated
        // parquet, which fails to open because its footer is missing, a short TSV parses
        // perfectly and simply has fewer peptides in it. That is the worst failure shape
        // available: a plausible wrong answer.
        let pep_target = mumdia_io::table::AtomicPath::new(p.out_peptides)?;
        let mut w = std::io::BufWriter::new(std::fs::File::create(pep_target.tmp())?);
        // The row unit here is the precursor (peptidoform + charge), NOT the stripped
        // sequence; the header and the returned count reflect that.
        writeln!(
            w,
            "precursor\tstripped_sequence\tcharge\tprotein\tq_value\tscore\tquantity\t\
             is_transferred\ttransfer_q"
        )?;
        let mut npep = 0u64;
        for &i in &order {
            if !accepted(i, &pep_q) {
                continue;
            }
            seen_strip.insert(base_sequence(&pform[i]));
            let key = (pform[i].clone(), charge[i]);
            if !seen.insert(key.clone()) {
                continue;
            }
            let qv = pep_quant.get(&key).copied().unwrap_or(f64::NAN);
            writeln!(
                w,
                "{}\t{}\t{}\t{}\t{:.6}\t{:.4}\t{}{}",
                pform[i],
                base_sequence(&pform[i]),
                charge[i],
                protein[i],
                pep_q[i],
                score[i],
                qcell(qv),
                transfer_cells(i)
            )?;
            npep += 1;
        }
        w.flush()?;
        drop(w);
        pep_target.publish()?;

        // Protein groups, best q first, unique.
        let mut porder: Vec<usize> = (0..n).collect();
        porder.sort_by(|&a, &b| pg_q[a].total_cmp(&pg_q[b]));
        let mut pseen: HashSet<String> = HashSet::new();
        let prot_target = mumdia_io::table::AtomicPath::new(p.out_proteins)?;
        let mut w2 = std::io::BufWriter::new(std::fs::File::create(prot_target.tmp())?);
        writeln!(
            w2,
            "protein_group\tq_value\tquantity\tis_transferred\ttransfer_q"
        )?;
        let mut nprot = 0u64;
        for &i in &porder {
            if !accepted(i, &pg_q) || pg[i].is_empty() {
                continue;
            }
            if !pseen.insert(pg[i].clone()) {
                continue;
            }
            let qv = prot_quant.get(&pg[i]).copied().unwrap_or(f64::NAN);
            writeln!(
                w2,
                "{}\t{:.6}\t{}{}",
                pg[i],
                pg_q[i],
                qcell(qv),
                transfer_cells(i)
            )?;
            nprot += 1;
        }
        w2.flush()?;
        drop(w2);
        prot_target.publish()?;

        tracing::info!(
            precursors = npep,
            stripped_sequences = seen_strip.len() as u64,
            protein_groups = nprot,
            "report: done (peptides.tsv rows are precursors, not stripped sequences)"
        );
        Ok((npep, nprot))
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
    /// MaxLFQ matrix). Returns (n_precursors, n_protein_groups) at the threshold.
    fn legacy_run_experiment(p: ExperimentReportParams) -> Result<(u64, u64)> {
        let n_runs = p.run_names.len();
        if !p.peptide_quants.is_empty() && p.peptide_quants.len() != n_runs {
            anyhow::bail!(
                "experiment report: {n_runs} run names but {} per-run quant tables",
                p.peptide_quants.len()
            );
        }
        let t = TableFile::open(p.scored)?;
        let pform = t.str("peptidoform")?;
        let charge = t.i32("charge")?;
        let protein = t.str("protein")?;
        let label = t.str("label")?;
        let pep_q = t.f64("peptide_q_value")?;
        let pg = t.str("protein_group")?;
        let pg_q = t.f64("pg_q_value")?;
        let score = t.f64("score")?;
        let source = t.u32("source")?;
        let run_q = t.f64("run_psm_q")?;
        let n = t.nrows;
        let (is_transferred, transfer_q) = legacy_transfer_columns(&t, n)?;
        let accepted = |i: usize, q: &[f64]| {
            label[i] == "target" && (is_transferred[i] || q[i] <= p.q_threshold)
        };
        // The acceptance basis is exported with every row (`is_transferred`, `transfer_q`),
        // because the rule above is otherwise invisible in the TSV: a transferred row keeps
        // its grouped q, usually 1.0, and a tighter threshold does not revoke a transfer that
        // already passed `mbr.q_transfer` (docs/29 #19). A transfer is a peptide-level
        // acceptance and not protein-group confidence; a group admitted through one carries
        // the flag so a reader can tell.
        let transfer_cells = |i: usize| -> String {
            if is_transferred[i] {
                let q = if transfer_q[i].is_nan() {
                    String::new()
                } else {
                    format!("{:.6}", transfer_q[i])
                };
                format!("\ttrue\t{q}")
            } else {
                "\tfalse\t".to_string()
            }
        };

        // Runs in which each precursor / protein group was identified on its own per-run FDR.
        let mut pep_runs: HashMap<(String, i32), Vec<bool>> = HashMap::new();
        let mut pg_runs: HashMap<String, Vec<bool>> = HashMap::new();
        for i in 0..n {
            if !accepted(i, &run_q) {
                continue;
            }
            let s = source[i] as usize;
            if s >= n_runs {
                anyhow::bail!(
                    "experiment report: row {i} of {} has source {s} but only {n_runs} run names \
                     were given",
                    p.scored
                );
            }
            pep_runs
                .entry((pform[i].clone(), charge[i]))
                .or_insert_with(|| vec![false; n_runs])[s] = true;
            if !pg[i].is_empty() {
                pg_runs
                    .entry(pg[i].clone())
                    .or_insert_with(|| vec![false; n_runs])[s] = true;
            }
        }
        let count =
            |v: Option<&Vec<bool>>| v.map(|b| b.iter().filter(|&&x| x).count()).unwrap_or(0);

        // Per-run precursor quantities, one map per run, NaN for an unquantified precursor.
        let mut pep_quant: Vec<HashMap<(String, i32), f64>> =
            Vec::with_capacity(p.peptide_quants.len());
        for path in p.peptide_quants {
            let q = TableFile::open(path)?;
            let qp = q.str("peptidoform")?;
            let qc = q.i32("charge")?;
            let qq = q.f64("quantity")?;
            pep_quant.push(
                (0..q.nrows)
                    .map(|i| ((qp[i].clone(), qc[i]), qq[i]))
                    .collect(),
            );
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
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| pep_q[a].total_cmp(&pep_q[b]));
        let mut seen: HashSet<(String, i32)> = HashSet::new();
        let mut seen_strip: HashSet<String> = HashSet::new();
        let pep_target = mumdia_io::table::AtomicPath::new(p.out_peptides)?;
        let mut w = std::io::BufWriter::new(std::fs::File::create(pep_target.tmp())?);
        write!(
            w,
            "precursor\tstripped_sequence\tcharge\tprotein\tq_value\tscore\tn_runs"
        )?;
        if !pep_quant.is_empty() {
            for name in p.run_names {
                write!(w, "\tquantity_{name}")?;
            }
        }
        write!(w, "\tis_transferred\ttransfer_q")?;
        writeln!(w)?;
        let mut npep = 0u64;
        for &i in &order {
            if !accepted(i, &pep_q) {
                continue;
            }
            seen_strip.insert(base_sequence(&pform[i]));
            let key = (pform[i].clone(), charge[i]);
            if !seen.insert(key.clone()) {
                continue;
            }
            write!(
                w,
                "{}\t{}\t{}\t{}\t{:.6}\t{:.4}\t{}",
                pform[i],
                base_sequence(&pform[i]),
                charge[i],
                protein[i],
                pep_q[i],
                score[i],
                count(pep_runs.get(&key))
            )?;
            for m in &pep_quant {
                write!(w, "\t{}", qcell(m.get(&key).copied().unwrap_or(f64::NAN)))?;
            }
            write!(w, "{}", transfer_cells(i))?;
            writeln!(w)?;
            npep += 1;
        }
        w.flush()?;
        drop(w);
        pep_target.publish()?;

        // Protein groups: best experiment-wide q first, unique.
        let mut porder: Vec<usize> = (0..n).collect();
        porder.sort_by(|&a, &b| pg_q[a].total_cmp(&pg_q[b]));
        let mut pseen: HashSet<String> = HashSet::new();
        let prot_target = mumdia_io::table::AtomicPath::new(p.out_proteins)?;
        let mut w2 = std::io::BufWriter::new(std::fs::File::create(prot_target.tmp())?);
        write!(w2, "protein_group\tq_value\tn_runs")?;
        if p.protein_lfq.is_some() {
            for name in p.run_names {
                write!(w2, "\tlfq_{name}")?;
            }
        }
        write!(w2, "\tis_transferred\ttransfer_q")?;
        writeln!(w2)?;
        let mut nprot = 0u64;
        for &i in &porder {
            if !accepted(i, &pg_q) || pg[i].is_empty() {
                continue;
            }
            if !pseen.insert(pg[i].clone()) {
                continue;
            }
            write!(
                w2,
                "{}\t{:.6}\t{}",
                pg[i],
                pg_q[i],
                count(pg_runs.get(&pg[i]))
            )?;
            if p.protein_lfq.is_some() {
                let none = vec![f64::NAN; n_runs];
                for x in prot_lfq.get(&pg[i]).unwrap_or(&none) {
                    write!(w2, "\t{}", qcell(*x))?;
                }
            }
            write!(w2, "{}", transfer_cells(i))?;
            writeln!(w2)?;
            nprot += 1;
        }
        w2.flush()?;
        drop(w2);
        prot_target.publish()?;

        tracing::info!(
            precursors = npep,
            stripped_sequences = seen_strip.len() as u64,
            protein_groups = nprot,
            runs = n_runs,
            "report: experiment-wide done (rows are precursors selected on the experiment-wide \
             peptide_q_value; n_runs counts per-run acceptances on run_psm_q)"
        );
        Ok((npep, nprot))
    }

    #[test]
    fn experiment_report_selects_experiment_wide_and_writes_one_column_per_run() {
        // Two runs. PEPTIDEK/2 is the experiment-wide winner in run 0; its run-1 copy
        // carries the loser's 1.0 but passes on its own run_psm_q, so n_runs = 2 and the
        // precursor is written once. SECONDK/3 exists in run 1 only. The decoy has the
        // best q and score everywhere and must not appear. LATEK is above threshold.
        let scored = tmp("scored_combined.parquet");
        write_table(
            &scored,
            vec![
                Col::Str(
                    "peptidoform".into(),
                    vec![
                        "PEPTIDEK".into(),
                        "PEPTIDEK".into(),
                        "SECONDK".into(),
                        "DECOY_KEDITPEP".into(),
                        "LATEK".into(),
                    ],
                ),
                Col::I32("charge".into(), vec![2, 2, 3, 2, 2]),
                Col::Str(
                    "protein".into(),
                    vec![
                        "P1".into(),
                        "P1".into(),
                        "P2".into(),
                        "DECOY_P1".into(),
                        "P1".into(),
                    ],
                ),
                Col::Str(
                    "label".into(),
                    vec![
                        "target".into(),
                        "target".into(),
                        "target".into(),
                        "decoy".into(),
                        "target".into(),
                    ],
                ),
                Col::F64(
                    "peptide_q_value".into(),
                    vec![0.001, 1.0, 0.005, 0.0001, 0.5],
                ),
                Col::Str(
                    "protein_group".into(),
                    vec![
                        "PG1".into(),
                        "PG1".into(),
                        "PG2".into(),
                        "DECOY_PG1".into(),
                        "PG1".into(),
                    ],
                ),
                Col::F64("pg_q_value".into(), vec![0.002, 1.0, 0.5, 0.0001, 1.0]),
                Col::F64("score".into(), vec![3.5, 3.0, 2.0, 9.9, 0.1]),
                Col::U32("source".into(), vec![0, 1, 1, 0, 0]),
                Col::F64("run_psm_q".into(), vec![0.001, 0.004, 0.005, 0.0001, 0.5]),
            ],
        )
        .unwrap();
        let qa = tmp("a_peptide_quant.parquet");
        write_table(
            &qa,
            vec![
                Col::Str("peptidoform".into(), vec!["PEPTIDEK".into()]),
                Col::I32("charge".into(), vec![2]),
                Col::F64("quantity".into(), vec![100.0]),
            ],
        )
        .unwrap();
        let qb = tmp("b_peptide_quant.parquet");
        write_table(
            &qb,
            vec![
                Col::Str(
                    "peptidoform".into(),
                    vec!["PEPTIDEK".into(), "SECONDK".into()],
                ),
                Col::I32("charge".into(), vec![2, 3]),
                Col::F64("quantity".into(), vec![120.0, 50.0]),
            ],
        )
        .unwrap();
        let lfq = tmp("lfq_maxlfq.parquet");
        write_table(
            &lfq,
            vec![
                Col::Str("protein_group".into(), vec!["PG1".into(), "PG1".into()]),
                Col::I32("run".into(), vec![0, 1]),
                Col::F64("quantity".into(), vec![1000.0, 1200.0]),
            ],
        )
        .unwrap();
        let out = tmp("exp_report");
        std::fs::create_dir_all(&out).unwrap();
        let peptides = format!("{out}/peptides.tsv");
        let proteins = format!("{out}/proteins.tsv");
        let names = vec!["a".to_string(), "b".to_string()];
        let quants = [qa, qb];
        let report = || {
            run_experiment(
                ExperimentReportParams {
                    scored: &scored,
                    run_names: &names,
                    peptide_quants: &quants,
                    protein_lfq: Some(&lfq),
                    precursor_lfq: None,
                    out_peptides: &peptides,
                    out_proteins: &proteins,
                    out_precursors: None,
                    q_threshold: 0.01,
                    protein_annotations: None,
                },
                None,
            )
            .unwrap()
        };
        let ReportCounts {
            peptide_rows: n_pep,
            protein_groups: n_prot,
            ..
        } = report();
        assert_eq!((n_pep, n_prot), (2, 1));

        let text = std::fs::read_to_string(&peptides).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[0],
            "precursor\tstripped_sequence\tcharge\tprotein\tq_value\tscore\tn_runs\tquantity_a\tquantity_b\tis_transferred\ttransfer_q\tprotein_ids\tprotein_names\tgenes"
        );
        assert_eq!(lines.len(), 3, "header plus two precursors:\n{text}");
        assert!(
            !text.contains("DECOY_") && !text.contains("LATEK"),
            "{text}"
        );
        let pep: Vec<&str> = lines[1].split('\t').collect();
        assert_eq!(
            (pep[0], pep[2], pep[6], pep[7], pep[8]),
            ("PEPTIDEK", "2", "2", "100.0", "120.0")
        );
        let sec: Vec<&str> = lines[2].split('\t').collect();
        // Identified in one run, quantified there only: the run-a cell is empty, not 0.
        assert_eq!(
            (sec[0], sec[6], sec[7], sec[8]),
            ("SECONDK", "1", "", "50.0")
        );

        let prot = std::fs::read_to_string(&proteins).unwrap();
        let plines: Vec<&str> = prot.lines().collect();
        assert_eq!(
            plines[0],
            "protein_group\tq_value\tn_runs\tlfq_a\tlfq_b\tis_transferred\ttransfer_q\tprotein_ids\tprotein_names\tgenes"
        );
        assert_eq!(
            plines.len(),
            2,
            "PG2 is above threshold, the decoy group is a decoy:\n{prot}"
        );
        let pg: Vec<&str> = plines[1].split('\t').collect();
        assert_eq!(
            (pg[0], pg[2], pg[3], pg[4]),
            ("PG1", "2", "1000.0", "1200.0")
        );

        // The matrix holds 0 for a run in which the group has no feature: a missing value,
        // printed empty as in precursors.tsv, not an abundance of zero.
        write_table(
            &lfq,
            vec![
                Col::Str("protein_group".into(), vec!["PG1".into(), "PG1".into()]),
                Col::I32("run".into(), vec![0, 1]),
                Col::F64("quantity".into(), vec![1000.0, 0.0]),
            ],
        )
        .unwrap();
        report();
        let prot = std::fs::read_to_string(&proteins).unwrap();
        let pg: Vec<&str> = prot.lines().nth(1).unwrap().split('\t').collect();
        assert_eq!((pg[0], pg[3], pg[4]), ("PG1", "1000.0", ""));
    }

    /// `peptide_quant` v3 tables (`mbr.first_pass_flag`) add one `first_pass_<run>` column
    /// per run after the quantity columns: `true` / `false` from the run's flag, empty where
    /// the run has no quant row. A table without the column in any run writes none, so the
    /// report keeps its bytes.
    #[test]
    fn experiment_report_writes_first_pass_columns_only_from_flagged_tables() {
        let scored = tmp("fp_scored_combined.parquet");
        write_table(
            &scored,
            vec![
                Col::Str(
                    "peptidoform".into(),
                    vec!["PEPTIDEK".into(), "PEPTIDEK".into(), "SECONDK".into()],
                ),
                Col::I32("charge".into(), vec![2, 2, 3]),
                Col::Str(
                    "protein".into(),
                    vec!["P1".into(), "P1".into(), "P2".into()],
                ),
                Col::Str("label".into(), vec!["target".into(); 3]),
                Col::F64("peptide_q_value".into(), vec![0.001, 1.0, 0.005]),
                Col::Str(
                    "protein_group".into(),
                    vec!["PG1".into(), "PG1".into(), "PG2".into()],
                ),
                Col::F64("pg_q_value".into(), vec![0.002, 1.0, 0.003]),
                Col::F64("score".into(), vec![3.5, 3.0, 2.0]),
                Col::U32("source".into(), vec![0, 1, 1]),
                Col::F64("run_psm_q".into(), vec![0.001, 0.004, 0.005]),
            ],
        )
        .unwrap();
        let quant = |name: &str, pf: Vec<&str>, z: Vec<i32>, q: Vec<f64>, fp: Option<Vec<bool>>| {
            let path = tmp(name);
            let mut cols = vec![
                Col::Str(
                    "peptidoform".into(),
                    pf.into_iter().map(String::from).collect(),
                ),
                Col::I32("charge".into(), z),
                Col::F64("quantity".into(), q),
            ];
            if let Some(v) = fp {
                cols.push(Col::Bool("first_pass_id".into(), v));
            }
            write_table(&path, cols).unwrap();
            path
        };
        let qa = quant(
            "fp_a.parquet",
            vec!["PEPTIDEK"],
            vec![2],
            vec![100.0],
            Some(vec![true]),
        );
        let qb = quant(
            "fp_b.parquet",
            vec!["PEPTIDEK", "SECONDK"],
            vec![2, 3],
            vec![120.0, 50.0],
            Some(vec![false, true]),
        );
        let qb_plain = quant(
            "fp_b_plain.parquet",
            vec!["PEPTIDEK", "SECONDK"],
            vec![2, 3],
            vec![120.0, 50.0],
            None,
        );
        let names = vec!["a".to_string(), "b".to_string()];
        let report = |tables: &[String], tag: &str| -> Vec<String> {
            let peptides = tmp(&format!("fp_{tag}_peptides.tsv"));
            let proteins = tmp(&format!("fp_{tag}_proteins.tsv"));
            run_experiment(
                ExperimentReportParams {
                    scored: &scored,
                    run_names: &names,
                    peptide_quants: tables,
                    protein_lfq: None,
                    precursor_lfq: None,
                    out_peptides: &peptides,
                    out_proteins: &proteins,
                    out_precursors: None,
                    q_threshold: 0.01,
                    protein_annotations: None,
                },
                None,
            )
            .unwrap();
            std::fs::read_to_string(&peptides)
                .unwrap()
                .lines()
                .map(String::from)
                .collect()
        };

        let lines = report(&[qa.clone(), qb], "flagged");
        assert_eq!(
            lines[0],
            "precursor\tstripped_sequence\tcharge\tprotein\tq_value\tscore\tn_runs\tquantity_a\t\
             quantity_b\tfirst_pass_a\tfirst_pass_b\tis_transferred\ttransfer_q\tprotein_ids\tprotein_names\tgenes"
        );
        let pep: Vec<&str> = lines[1].split('\t').collect();
        assert_eq!(
            (pep[0], pep[7], pep[8], pep[9], pep[10], pep[11]),
            ("PEPTIDEK", "100.0", "120.0", "true", "false", "false")
        );
        let sec: Vec<&str> = lines[2].split('\t').collect();
        assert_eq!(
            (sec[0], sec[7], sec[8], sec[9], sec[10], sec[11]),
            ("SECONDK", "", "50.0", "", "true", "false")
        );

        // One run without the column: no first-pass column at all.
        let mixed = report(&[qa, qb_plain], "mixed");
        assert_eq!(
            mixed[0],
            "precursor\tstripped_sequence\tcharge\tprotein\tq_value\tscore\tn_runs\tquantity_a\t\
             quantity_b\tis_transferred\ttransfer_q\tprotein_ids\tprotein_names\tgenes"
        );
    }

    fn tmp(name: &str) -> String {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!("mumdia_report_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        dir.join(format!("{n}_{name}"))
            .to_string_lossy()
            .into_owned()
    }

    /// A scored table with one confident target, one target above threshold, and
    /// one decoy that would win on score if the label were ignored.
    fn scored_table() -> String {
        let path = tmp("scored.parquet");
        write_table(
            &path,
            vec![
                Col::Str(
                    "peptidoform".into(),
                    vec![
                        "PEPTIDEK".into(),
                        "M[Oxidation]EGVDGHK".into(),
                        "DECOY_KEDITPEP".into(),
                        "LATEPEPTIDEK".into(),
                    ],
                ),
                Col::I32("charge".into(), vec![2, 3, 2, 2]),
                Col::Str(
                    "protein".into(),
                    vec!["P1".into(), "P2".into(), "DECOY_P1".into(), "P1".into()],
                ),
                Col::Str(
                    "label".into(),
                    vec![
                        "target".into(),
                        "target".into(),
                        "decoy".into(),
                        "target".into(),
                    ],
                ),
                Col::F64("peptide_q_value".into(), vec![0.001, 0.005, 0.0001, 0.5]),
                Col::Str(
                    "protein_group".into(),
                    vec!["PG1".into(), "PG2".into(), "DECOY_PG1".into(), "".into()],
                ),
                Col::F64("pg_q_value".into(), vec![0.002, 0.9, 0.0001, 1.0]),
                Col::F64("score".into(), vec![3.5, 2.5, 9.9, 0.1]),
            ],
        )
        .unwrap();
        path
    }

    /// With a localisation table the report appends the three columns (empty for a
    /// precursor the stage did not localise) and writes sites.tsv numbered on the FASTA;
    /// without one it writes exactly what `run` writes.
    #[test]
    fn localisation_columns_and_sites_tsv() {
        let scored = tmp("loc_scored.parquet");
        write_table(
            &scored,
            vec![
                Col::Str(
                    "peptidoform".into(),
                    vec![
                        "PEPS[Phospho]TIDEK".into(),
                        "PEPST[Phospho]IDEK".into(),
                        "LATEK".into(),
                    ],
                ),
                Col::I32("charge".into(), vec![2, 2, 2]),
                Col::Str(
                    "protein".into(),
                    vec!["P1".into(), "P1".into(), "P2".into()],
                ),
                Col::Str("label".into(), vec!["target".into(); 3]),
                Col::F64("peptide_q_value".into(), vec![0.001, 0.002, 0.003]),
                Col::Str(
                    "protein_group".into(),
                    vec!["PG1".into(), "PG1".into(), "PG2".into()],
                ),
                Col::F64("pg_q_value".into(), vec![0.001, 1.0, 0.002]),
                Col::F64("score".into(), vec![3.0, 2.0, 1.0]),
            ],
        )
        .unwrap();
        let loc = tmp("localisation.parquet");
        write_table(
            &loc,
            vec![
                Col::U32("source".into(), vec![0, 0]),
                Col::Str(
                    "peptidoform".into(),
                    vec!["PEPS[Phospho]TIDEK".into(), "PEPST[Phospho]IDEK".into()],
                ),
                Col::I32("charge".into(), vec![2, 2]),
                Col::Str("label".into(), vec!["target".into(); 2]),
                Col::Str("protein".into(), vec!["P1".into(); 2]),
                Col::Bool("is_peak_representative".into(), vec![true, false]),
                Col::Bool("localised".into(), vec![true, true]),
                Col::Str("localised_mod".into(), vec!["Phospho".into(); 2]),
                Col::OptStr(
                    "best_site_peptidoform".into(),
                    vec![Some("PEPS[Phospho]TIDEK".into()); 2],
                ),
                Col::OptStr(
                    "site_probabilities".into(),
                    vec![Some("S4:0.9500;T5:0.0500".into()); 2],
                ),
                Col::OptF64("own_site_prob".into(), vec![Some(0.95), Some(0.05)]),
                Col::OptF64("site_flr_model".into(), vec![Some(0.05); 2]),
                Col::OptF64("site_flr_decoy".into(), vec![Some(0.04); 2]),
            ],
        )
        .unwrap();
        let fasta = tmp("p.fasta");
        std::fs::write(&fasta, ">P1 test\nAAPEPSTIDEKAA\n>P2\nLATEK\n").unwrap();
        let out = tmp("loc_out");
        std::fs::create_dir_all(&out).unwrap();
        let (pep, prot, sites) = (
            format!("{out}/peptides.tsv"),
            format!("{out}/proteins.tsv"),
            format!("{out}/sites.tsv"),
        );
        let params = || ReportParams {
            scored: &scored,
            peptide_quant: None,
            protein_quant: None,
            out_peptides: &pep,
            out_proteins: &prot,
            out_precursors: None,
            q_threshold: 0.01,
            protein_annotations: None,
        };
        run(params(), None).unwrap();
        assert!(!std::path::Path::new(&sites).exists());

        let tables = vec![loc.clone()];
        let l = Localisation {
            tables: &tables,
            experiment: None,
            fasta: Some(&fasta),
            out_sites: &sites,
        };
        run(params(), Some(&l)).unwrap();
        let text = std::fs::read_to_string(&pep).unwrap();
        let mut lines = text.lines();
        assert!(lines.next().unwrap().ends_with(
            "\tsite_probability\tlocalised\tbest_site_peptidoform\tprotein_ids\tprotein_names\tgenes"
        ));
        let rows: Vec<&str> = lines.collect();
        assert!(
            rows[0].ends_with("\t0.9500\ttrue\tPEPS[Phospho]TIDEK\t\t\t"),
            "{}",
            rows[0]
        );
        assert!(
            rows[1].ends_with("\t0.0500\tfalse\tPEPS[Phospho]TIDEK\t\t\t"),
            "{}",
            rows[1]
        );
        assert!(rows[2].ends_with("\t\t\t\t\t\t"), "{:?}", rows[2]);
        let s = std::fs::read_to_string(&sites).unwrap();
        let site_rows: Vec<&str> = s.lines().skip(1).collect();
        assert_eq!(site_rows.len(), 1, "{s}");
        // AAPEPSTIDEKAA: the peptide starts at residue 3, its S4 is protein residue 6
        assert!(
            site_rows[0].starts_with("P1\t6\tS\tPhospho\tPEPSTIDEK\t4\t0.9500\t0.0500\t0.0400\t"),
            "{}",
            site_rows[0]
        );
        assert!(site_rows[0].ends_with("\tPEPS[Phospho]TIDEK\t1"));
    }

    /// An N-terminal site is a row of its own in sites.tsv, residue `N-term`, numbered at the
    /// peptide's first residue (protein position 2 after the initiator methionine), apart
    /// from a site on that residue's side chain.
    #[test]
    fn sites_tsv_numbers_an_n_terminal_site() {
        let loc = tmp("loc_nterm.parquet");
        write_table(
            &loc,
            vec![
                Col::U32("source".into(), vec![0, 1]),
                Col::Str(
                    "peptidoform".into(),
                    vec!["[Acetyl]-KAPEPTIDR".into(), "K[Acetyl]APEPTIDR".into()],
                ),
                Col::I32("charge".into(), vec![2, 2]),
                Col::Str("label".into(), vec!["target".into(); 2]),
                Col::Str("protein".into(), vec!["P3".into(); 2]),
                Col::Bool("is_peak_representative".into(), vec![true, true]),
                Col::Bool("localised".into(), vec![true, true]),
                Col::Str("localised_mod".into(), vec!["Acetyl".into(); 2]),
                Col::OptStr(
                    "best_site_peptidoform".into(),
                    vec![
                        Some("[Acetyl]-KAPEPTIDR".into()),
                        Some("K[Acetyl]APEPTIDR".into()),
                    ],
                ),
                Col::OptStr(
                    "site_probabilities".into(),
                    vec![
                        Some("K1:0.0400;N-term:0.9600".into()),
                        Some("K1:0.9000;N-term:0.1000".into()),
                    ],
                ),
                Col::OptF64("site_flr_model".into(), vec![Some(0.01); 2]),
                Col::OptF64("site_flr_decoy".into(), vec![Some(0.02); 2]),
            ],
        )
        .unwrap();
        let fasta = tmp("nterm.fasta");
        std::fs::write(&fasta, ">P3\nMKAPEPTIDRGG\n").unwrap();
        let sites = tmp("nterm_sites.tsv");
        let tables = vec![loc];
        Localisation {
            tables: &tables,
            experiment: None,
            fasta: Some(&fasta),
            out_sites: &sites,
        }
        .write_sites(&[])
        .unwrap();
        let s = std::fs::read_to_string(&sites).unwrap();
        let rows: Vec<&str> = s.lines().skip(1).collect();
        assert_eq!(rows.len(), 2, "{s}");
        assert!(
            rows.iter()
                .any(|r| r.starts_with("P3\t2\tK\tAcetyl\tKAPEPTIDR\t1\t0.9000\t")),
            "{s}"
        );
        assert!(
            rows.iter()
                .any(|r| r.starts_with("P3\t2\tN-term\tAcetyl\tKAPEPTIDR\t1\t0.9600\t")),
            "{s}"
        );
    }

    /// With the experiment-level table, peptides.tsv gains three cells from the consensus
    /// peak a row's run peak joined, and sites.tsv five columns: a site localised per run only
    /// has them empty, a site localised at the experiment level only has the per-run ones
    /// empty and `n_runs` 0.
    #[test]
    fn experiment_level_cells_and_sites() {
        let loc = tmp("loc_run_x.parquet");
        write_table(
            &loc,
            vec![
                Col::U32("source".into(), vec![0, 0]),
                Col::Str(
                    "peptidoform".into(),
                    vec!["PEPS[Phospho]TIDEK".into(), "PEPST[Phospho]IDEK".into()],
                ),
                Col::I32("charge".into(), vec![2, 2]),
                Col::Str("label".into(), vec!["target".into(); 2]),
                Col::Str("protein".into(), vec!["P1".into(); 2]),
                Col::OptI32("isomer_peak_id".into(), vec![Some(0), Some(0)]),
                Col::Bool("is_peak_representative".into(), vec![true, false]),
                Col::Bool("localised".into(), vec![true, true]),
                Col::Str("localised_mod".into(), vec!["Phospho".into(); 2]),
                Col::OptStr(
                    "best_site_peptidoform".into(),
                    vec![Some("PEPS[Phospho]TIDEK".into()); 2],
                ),
                Col::OptStr(
                    "site_probabilities".into(),
                    vec![Some("S4:0.9500;T5:0.0500".into()); 2],
                ),
                Col::OptF64("own_site_prob".into(), vec![Some(0.95), Some(0.05)]),
                Col::OptF64("site_flr_model".into(), vec![Some(0.05); 2]),
                Col::OptF64("site_flr_decoy".into(), vec![Some(0.04); 2]),
            ],
        )
        .unwrap();
        let xp = tmp("loc_experiment.parquet");
        write_table(
            &xp,
            vec![
                Col::Str("runs".into(), vec!["0:0;1:3".into()]),
                Col::Str("peptidoform".into(), vec!["PEPST[Phospho]IDEK".into()]),
                Col::I32("charge".into(), vec![2]),
                Col::Str("label".into(), vec!["target".into()]),
                Col::Str("protein".into(), vec!["P1".into()]),
                Col::Bool("localised".into(), vec![true]),
                Col::Str("localised_mod".into(), vec!["Phospho".into()]),
                Col::OptStr(
                    "best_site_peptidoform".into(),
                    vec![Some("PEPST[Phospho]IDEK".into())],
                ),
                Col::OptStr(
                    "site_probabilities".into(),
                    vec![Some("S4:0.1000;T5:0.9000".into())],
                ),
                Col::OptF64("site_flr_model".into(), vec![Some(0.02)]),
                Col::OptF64("site_flr_decoy".into(), vec![Some(0.03)]),
                Col::U32("n_runs".into(), vec![2]),
            ],
        )
        .unwrap();
        let fasta = tmp("x.fasta");
        std::fs::write(&fasta, ">P1\nAAPEPSTIDEKAA\n").unwrap();
        let sites = tmp("x_sites.tsv");
        let tables = vec![loc];
        let l = Localisation {
            tables: &tables,
            experiment: Some(&xp),
            fasta: Some(&fasta),
            out_sites: &sites,
        };
        let cells = l.lookup(true).unwrap();
        assert!(cells.header().ends_with(
            "\texperiment_site_probability\texperiment_localised\texperiment_best_site_peptidoform"
        ));
        assert_eq!(
            cells.cells(0, "PEPS[Phospho]TIDEK", 2),
            "\t0.9500\ttrue\tPEPS[Phospho]TIDEK\t0.1000\tfalse\tPEPST[Phospho]IDEK"
        );
        assert_eq!(
            cells.cells(0, "PEPST[Phospho]IDEK", 2),
            "\t0.0500\tfalse\tPEPS[Phospho]TIDEK\t0.9000\ttrue\tPEPST[Phospho]IDEK"
        );
        assert_eq!(cells.cells(0, "LATEK", 2), "\t\t\t\t\t\t");
        l.write_sites(&[]).unwrap();
        let s = std::fs::read_to_string(&sites).unwrap();
        let mut lines = s.lines();
        assert!(lines.next().unwrap().ends_with("\texperiment_n_runs"));
        let rows: Vec<&str> = lines.collect();
        assert_eq!(rows.len(), 2, "{s}");
        // S6 of P1: localised per run only
        assert!(
            rows[0].starts_with("P1\t6\tS\tPhospho\tPEPSTIDEK\t4\t0.9500\t0.0500\t0.0400\t")
                && rows[0].ends_with("\t1\t\t\t\t\t"),
            "{}",
            rows[0]
        );
        // T7 of P1: localised at the experiment level only
        assert_eq!(
            rows[1],
            "P1\t7\tT\tPhospho\tPEPSTIDEK\t5\t\t\t\t\t0\t0.9000\t0.0200\t0.0300\t\
             PEPST[Phospho]IDEK\t2"
        );
        // With the runs' quantities each row ends with the precursor its best placement was
        // localised on and that precursor's quantity per run: the run's peak representative
        // for S6, the consensus peak's anchor for T7; empty where a run has none.
        let quantities = |rows: &[(&str, f64)]| -> HashMap<(String, i32), f64> {
            rows.iter()
                .map(|(pf, q)| ((pf.to_string(), 2), *q))
                .collect()
        };
        let run_a = quantities(&[("PEPS[Phospho]TIDEK", 1000.0), ("PEPST[Phospho]IDEK", 50.0)]);
        let run_b = quantities(&[("PEPST[Phospho]IDEK", 75.0)]);
        let quant = vec![
            ("quantity_a".to_string(), &run_a),
            ("quantity_b".to_string(), &run_b),
        ];
        l.write_sites(&quant).unwrap();
        let s = std::fs::read_to_string(&sites).unwrap();
        let mut lines = s.lines();
        assert!(lines
            .next()
            .unwrap()
            .ends_with("\texperiment_n_runs\tprecursor\tcharge\tquantity_a\tquantity_b"));
        let with_quant: Vec<&str> = lines.collect();
        assert_eq!(
            with_quant[0],
            format!("{}\tPEPS[Phospho]TIDEK\t2\t1000.0\t", rows[0])
        );
        assert_eq!(
            with_quant[1],
            format!("{}\tPEPST[Phospho]IDEK\t2\t50.0\t75.0", rows[1])
        );
    }

    /// A row whose peptidoform writes the modification as a mass is `localised` when its
    /// sites are the peak's best placement, which `localise` writes with the modification's
    /// name: the two are compared as sites, not as text.
    #[test]
    fn a_modification_written_as_a_mass_is_localised_on_its_sites() {
        assert!(same_placement(
            "PEPS[Phospho]TIDEK",
            "PEPS[+79.9663]TIDEK",
            "Phospho"
        ));
        assert!(same_placement(
            "PEPS[Phospho]TIDEK",
            "PEPS[Phospho]TIDEK",
            "Phospho"
        ));
        assert!(!same_placement(
            "PEPS[Phospho]TIDEK",
            "PEPST[+79.9663]IDEK",
            "Phospho"
        ));
        // another modification must sit on the same residue, however it is written
        assert!(same_placement(
            "M[Oxidation]PEPS[Phospho]MK",
            "M[+15.9949]PEPS[+79.9663]MK",
            "Phospho"
        ));
        assert!(!same_placement(
            "M[Oxidation]PEPS[Phospho]MK",
            "MPEPS[+79.9663]M[+15.9949]K",
            "Phospho"
        ));
        // not the modification at all
        assert!(!same_placement(
            "PEPS[Phospho]TIDEK",
            "PEPSTIDEK",
            "Phospho"
        ));
        // a different modification on the same residue is another peptidoform
        assert!(!same_placement(
            "M[Oxidation]PEPS[Phospho]MK",
            "M[Dioxidation]PEPS[+79.9663]MK",
            "Phospho"
        ));
        assert!(!same_placement(
            "[Acetyl]-PEPS[Phospho]MK",
            "[Propionyl]-PEPS[+79.9663]MK",
            "Phospho"
        ));
        // a decoy's placement is a decoy row's only
        assert!(!same_placement(
            "DECOY_PEPS[Phospho]TIDEK",
            "PEPS[+79.9663]TIDEK",
            "Phospho"
        ));
        assert!(same_placement(
            "DECOY_PEPS[Phospho]TIDEK",
            "DECOY_PEPS[+79.9663]TIDEK",
            "Phospho"
        ));

        let loc = tmp("loc_mass.parquet");
        let pf = "PEPS[+79.9663]TIDEK";
        write_table(
            &loc,
            vec![
                Col::U32("source".into(), vec![0, 0]),
                Col::Str(
                    "peptidoform".into(),
                    vec![pf.into(), "PEPST[+79.9663]IDEK".into()],
                ),
                Col::I32("charge".into(), vec![2, 2]),
                Col::Bool("localised".into(), vec![true, true]),
                Col::Str("localised_mod".into(), vec!["Phospho".into(); 2]),
                Col::OptStr(
                    "best_site_peptidoform".into(),
                    vec![Some("PEPS[Phospho]TIDEK".into()); 2],
                ),
                Col::OptF64("own_site_prob".into(), vec![Some(0.95), Some(f64::NAN)]),
            ],
        )
        .unwrap();
        let tables = vec![loc];
        let cells = Localisation {
            tables: &tables,
            experiment: None,
            fasta: None,
            out_sites: "",
        }
        .lookup(false)
        .unwrap();
        assert_eq!(cells.cells(0, pf, 2), "\t0.9500\ttrue\tPEPS[Phospho]TIDEK");
        // the other isomer of the peak is not the best placement; a probability that is not
        // finite is an empty cell
        assert_eq!(
            cells.cells(0, "PEPST[+79.9663]IDEK", 2),
            "\t\tfalse\tPEPS[Phospho]TIDEK"
        );
    }

    /// A precursor two tables carry (a single-run report over several) keeps the row with
    /// the highest site probability, whichever table is read last.
    #[test]
    fn a_precursor_in_two_tables_keeps_its_best_row() {
        let table = |name: &str, own: Option<f64>, localised: bool| {
            let path = tmp(name);
            write_table(
                &path,
                vec![
                    Col::U32("source".into(), vec![0]),
                    Col::Str("peptidoform".into(), vec!["PEPS[Phospho]TIDEK".into()]),
                    Col::I32("charge".into(), vec![2]),
                    Col::Bool("localised".into(), vec![localised]),
                    Col::Str("localised_mod".into(), vec!["Phospho".into()]),
                    Col::OptStr(
                        "best_site_peptidoform".into(),
                        vec![Some("PEPS[Phospho]TIDEK".into())],
                    ),
                    Col::OptF64("own_site_prob".into(), vec![own]),
                ],
            )
            .unwrap();
            path
        };
        let high = table("dup_high.parquet", Some(0.97), true);
        let low = table("dup_low.parquet", Some(0.40), false);
        let none = table("dup_none.parquet", None, false);
        for order in [
            [&high, &low, &none],
            [&none, &low, &high],
            [&low, &high, &none],
        ] {
            let tables: Vec<String> = order.iter().map(|s| s.to_string()).collect();
            let cells = Localisation {
                tables: &tables,
                experiment: None,
                fasta: None,
                out_sites: "",
            }
            .lookup(false)
            .unwrap();
            assert_eq!(
                cells.cells(0, "PEPS[Phospho]TIDEK", 2),
                "\t0.9700\ttrue\tPEPS[Phospho]TIDEK"
            );
        }
    }

    /// A peptide its protein holds twice (a tandem repeat, here overlapping) is a site at
    /// each copy, numbered there; and a site the table gives no probability for is no row
    /// (it used to be one, with probability `-inf` and no placement).
    #[test]
    fn sites_tsv_lists_every_copy_of_a_repeat_and_no_site_without_a_probability() {
        let loc = tmp("loc_repeat.parquet");
        write_table(
            &loc,
            vec![
                Col::U32("source".into(), vec![0, 0]),
                Col::Str(
                    "peptidoform".into(),
                    vec!["AS[Phospho]AK".into(), "GT[Phospho]PEK".into()],
                ),
                Col::I32("charge".into(), vec![2, 2]),
                Col::Str("label".into(), vec!["target".into(); 2]),
                Col::Str("protein".into(), vec!["P7".into(); 2]),
                Col::Bool("is_peak_representative".into(), vec![true, true]),
                Col::Bool("localised".into(), vec![true, true]),
                Col::Str("localised_mod".into(), vec!["Phospho".into(); 2]),
                Col::OptStr(
                    "best_site_peptidoform".into(),
                    vec![Some("AS[Phospho]AK".into()), Some("GT[Phospho]PEK".into())],
                ),
                // the second row's cell does not name its site
                Col::OptStr(
                    "site_probabilities".into(),
                    vec![Some("S2:0.9900".into()), Some("S9:0.9900".into())],
                ),
                Col::OptF64("site_flr_model".into(), vec![Some(0.01); 2]),
                Col::OptF64("site_flr_decoy".into(), vec![Some(0.02); 2]),
            ],
        )
        .unwrap();
        // ASAK at residues 3 to 6 and 9 to 12
        let fasta = tmp("repeat.fasta");
        std::fs::write(&fasta, ">P7\nGGASAKGGASAKGTPEK\n").unwrap();
        let sites = tmp("repeat_sites.tsv");
        let tables = vec![loc];
        Localisation {
            tables: &tables,
            experiment: None,
            fasta: Some(&fasta),
            out_sites: &sites,
        }
        .write_sites(&[])
        .unwrap();
        let s = std::fs::read_to_string(&sites).unwrap();
        let rows: Vec<&str> = s.lines().skip(1).collect();
        assert_eq!(rows.len(), 2, "{s}");
        assert!(
            rows[0].starts_with("P7\t4\tS\tPhospho\tASAK\t2\t0.9900\t"),
            "{s}"
        );
        assert!(
            rows[1].starts_with("P7\t10\tS\tPhospho\tASAK\t2\t0.9900\t"),
            "{s}"
        );
        assert!(!s.contains("inf") && !s.contains("NaN"), "{s}");
        assert_eq!(occurrences("AKAKAKA", "AKA"), vec![0, 2, 4]);
        assert_eq!(occurrences("AKAKAKA", "KK"), Vec::<usize>::new());
    }

    /// A tab or a line break inside a text cell would split the row: it is written as a
    /// space, and the row keeps its cells.
    #[test]
    fn a_tab_in_a_text_cell_does_not_split_the_row() {
        let scored = tmp("tab_scored.parquet");
        write_table(
            &scored,
            vec![
                Col::Str("peptidoform".into(), vec!["PEPTIDEK".into()]),
                Col::I32("charge".into(), vec![2]),
                Col::Str("protein".into(), vec!["sp|P1|A\tB\nC".into()]),
                Col::Str("label".into(), vec!["target".into()]),
                Col::F64("peptide_q_value".into(), vec![0.001]),
                Col::Str("protein_group".into(), vec!["PG\t1".into()]),
                Col::F64("pg_q_value".into(), vec![0.001]),
                Col::F64("score".into(), vec![3.5]),
            ],
        )
        .unwrap();
        let (pep, prot) = (tmp("tab_peptides.tsv"), tmp("tab_proteins.tsv"));
        run(
            ReportParams {
                scored: &scored,
                peptide_quant: None,
                protein_quant: None,
                out_peptides: &pep,
                out_proteins: &prot,
                out_precursors: None,
                q_threshold: 0.01,
                protein_annotations: None,
            },
            None,
        )
        .unwrap();
        for path in [&pep, &prot] {
            let text = std::fs::read_to_string(path).unwrap();
            let lines: Vec<&str> = text.lines().collect();
            assert_eq!(lines.len(), 2, "{text:?}");
            assert_eq!(
                lines[0].split('\t').count(),
                lines[1].split('\t').count(),
                "{text:?}"
            );
        }
        let text = std::fs::read_to_string(&pep).unwrap();
        assert!(text.contains("\tsp|P1|A B C\t"), "{text:?}");
    }

    #[test]
    fn report_filters_by_label_and_threshold_and_never_writes_a_decoy() {
        let scored = scored_table();
        let out = tmp("report_dir");
        std::fs::create_dir_all(&out).unwrap();
        let peptides = format!("{out}/peptides.tsv");
        let proteins = format!("{out}/proteins.tsv");
        let ReportCounts {
            peptide_rows: n_pep,
            protein_groups: n_prot,
            ..
        } = run(
            ReportParams {
                scored: &scored,
                peptide_quant: None,
                protein_quant: None,
                out_peptides: &peptides,
                out_proteins: &proteins,
                out_precursors: None,
                q_threshold: 0.01,
                protein_annotations: None,
            },
            None,
        )
        .unwrap();

        // Two targets pass; the decoy has the best q and the best score and must
        // still be excluded. A decoy in a user-facing report is not a cosmetic
        // problem: it is reported as an identification.
        assert_eq!((n_pep, n_prot), (2, 1));
        let text = std::fs::read_to_string(&peptides).unwrap();
        assert!(
            !text.contains("DECOY_"),
            "decoy leaked into peptides.tsv:\n{text}"
        );
        assert!(text.contains("PEPTIDEK"));
        assert!(text.contains("M[Oxidation]EGVDGHK"));
        // Above-threshold target excluded.
        assert!(!text.contains("LATEPEPTIDEK"));
        // The stripped column must be the modification-free sequence, since that
        // is the unit `peptide_q_value` controls.
        assert!(
            text.contains("MEGVDGHK"),
            "stripped sequence missing:\n{text}"
        );
        // Quantity is empty when no quant table was supplied, not zero: absence of
        // a measurement is not a measurement of zero. Nothing here is a transfer.
        let data_line = text.lines().nth(1).unwrap();
        let cells: Vec<&str> = data_line.split('\t').collect();
        assert_eq!(
            (cells[6], cells[7], cells[8]),
            ("", "false", ""),
            "expected an empty quantity cell and no transfer: {data_line:?}"
        );

        let prot = std::fs::read_to_string(&proteins).unwrap();
        assert!(prot.contains("PG1"));
        assert!(!prot.contains("DECOY_PG1"));
        // An empty protein_group must not become a row.
        assert_eq!(prot.lines().count(), 2, "header plus one group:\n{prot}");
    }

    /// The same table after `mumdia mbr`: the above-threshold target is an accepted
    /// transfer (`is_transferred`, with the transfer q the worker accepted it at).
    fn scored_table_with_transfer() -> String {
        let path = tmp("scored_mbr.parquet");
        write_table(
            &path,
            vec![
                Col::Str(
                    "peptidoform".into(),
                    vec![
                        "PEPTIDEK".into(),
                        "M[Oxidation]EGVDGHK".into(),
                        "DECOY_KEDITPEP".into(),
                        "LATEPEPTIDEK".into(),
                    ],
                ),
                Col::I32("charge".into(), vec![2, 3, 2, 2]),
                Col::Str(
                    "protein".into(),
                    vec!["P1".into(), "P2".into(), "DECOY_P1".into(), "P1".into()],
                ),
                Col::Str(
                    "label".into(),
                    vec![
                        "target".into(),
                        "target".into(),
                        "decoy".into(),
                        "target".into(),
                    ],
                ),
                Col::F64("peptide_q_value".into(), vec![0.001, 0.005, 0.0001, 0.5]),
                Col::Str(
                    "protein_group".into(),
                    vec!["PG1".into(), "PG2".into(), "DECOY_PG1".into(), "".into()],
                ),
                Col::F64("pg_q_value".into(), vec![0.002, 0.9, 0.0001, 1.0]),
                Col::F64("score".into(), vec![3.5, 2.5, 9.9, 0.1]),
                Col::Bool("is_transferred".into(), vec![false, false, false, true]),
                Col::F64(
                    "transfer_q".into(),
                    vec![f64::NAN, f64::NAN, f64::NAN, 0.004],
                ),
            ],
        )
        .unwrap();
        path
    }

    #[test]
    fn a_malformed_transfer_column_is_an_error_not_a_silent_loss_of_every_transfer() {
        // docs/31 F2: `mbr_worker.py` writes `is_transferred` through pandas, so a
        // nullable dtype or int8 0/1 reaches this stage. The old `Err(_) => vec![false; n]`
        // arm turned that into "no transfers", removing every match-between-runs
        // identification from both TSVs at exit 0 while the parquet still showed them.
        let path = tmp("scored_int_flag.parquet");
        write_table(
            &path,
            vec![
                Col::Str("peptidoform".into(), vec!["PEPTIDEK".into()]),
                Col::I32("charge".into(), vec![2]),
                Col::Str("protein".into(), vec!["P1".into()]),
                Col::Str("label".into(), vec!["target".into()]),
                Col::F64("peptide_q_value".into(), vec![0.5]),
                Col::Str("protein_group".into(), vec!["PG1".into()]),
                Col::F64("pg_q_value".into(), vec![0.5]),
                Col::F64("score".into(), vec![1.0]),
                // The flag as an integer, which is what a pandas round-trip can produce.
                Col::I32("is_transferred".into(), vec![1]),
                Col::F64("transfer_q".into(), vec![0.004]),
            ],
        )
        .unwrap();
        let out = tmp("report_badflag");
        std::fs::create_dir_all(&out).unwrap();
        let e = run(
            ReportParams {
                scored: &path,
                peptide_quant: None,
                protein_quant: None,
                out_peptides: &format!("{out}/peptides.tsv"),
                out_proteins: &format!("{out}/proteins.tsv"),
                out_precursors: None,
                q_threshold: 0.01,
                protein_annotations: None,
            },
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("is_transferred"), "{e}");
    }

    #[test]
    fn a_table_that_never_saw_mbr_reports_no_transfers_without_complaint() {
        // The absent case stays absent: `mumdia report` on a plain scored table must not
        // start demanding columns only `mumdia mbr` writes.
        let scored = scored_table();
        let out = tmp("report_nombr");
        std::fs::create_dir_all(&out).unwrap();
        let ReportCounts {
            peptide_rows: n_pep,
            ..
        } = run(
            ReportParams {
                scored: &scored,
                peptide_quant: None,
                protein_quant: None,
                out_peptides: &format!("{out}/peptides.tsv"),
                out_proteins: &format!("{out}/proteins.tsv"),
                out_precursors: None,
                q_threshold: 0.01,
                protein_annotations: None,
            },
            None,
        )
        .unwrap();
        assert_eq!(n_pep, 2);
        let text = std::fs::read_to_string(format!("{out}/peptides.tsv")).unwrap();
        for line in text.lines().skip(1) {
            let c: Vec<&str> = line.split('\t').collect();
            assert_eq!((c[7], c[8]), ("false", ""));
        }
    }

    #[test]
    fn report_exports_the_transfer_basis_and_a_tighter_threshold_does_not_revoke_it() {
        // docs/29 #19: the acceptance rule admits any target flagged `is_transferred`
        // whatever its grouped q, and the TSV has to show that basis rather than a
        // `q_value` of 0.5 next to a 1% threshold with no explanation.
        let scored = scored_table_with_transfer();
        let out = tmp("report_mbr");
        std::fs::create_dir_all(&out).unwrap();
        let peptides = format!("{out}/peptides.tsv");
        let proteins = format!("{out}/proteins.tsv");
        let report = |q: f64| {
            run(
                ReportParams {
                    scored: &scored,
                    peptide_quant: None,
                    protein_quant: None,
                    out_peptides: &peptides,
                    out_proteins: &proteins,
                    out_precursors: None,
                    q_threshold: q,
                    protein_annotations: None,
                },
                None,
            )
            .unwrap()
        };

        let n_pep = report(0.01).peptide_rows;
        assert_eq!(n_pep, 3, "two confident targets plus the transfer");
        let text = std::fs::read_to_string(&peptides).unwrap();
        let header = text.lines().next().unwrap();
        assert!(
            header.ends_with(
                "\tquantity\tis_transferred\ttransfer_q\tprotein_ids\tprotein_names\tgenes"
            ),
            "{header}"
        );
        let late = text
            .lines()
            .find(|l| l.starts_with("LATEPEPTIDEK"))
            .expect("the transfer is reported");
        let cells: Vec<&str> = late.split('\t').collect();
        // The grouped q is preserved as it is (0.5), and the basis is next to it.
        assert_eq!(
            (cells[4], cells[7], cells[8]),
            ("0.500000", "true", "0.004000")
        );
        let first = text.lines().nth(1).unwrap();
        let c: Vec<&str> = first.split('\t').collect();
        assert_eq!(
            (c[7], c[8]),
            ("false", ""),
            "a scored row is not a transfer: {first}"
        );

        // Protein rows carry the same two columns; PG1 was admitted on its own q.
        let prot = std::fs::read_to_string(&proteins).unwrap();
        let plines: Vec<&str> = prot.lines().collect();
        assert_eq!(
            plines[0],
            "protein_group\tq_value\tquantity\tis_transferred\ttransfer_q\tprotein_ids\tprotein_names\tgenes"
        );
        let pg: Vec<&str> = plines[1].split('\t').collect();
        assert_eq!((pg[0], pg[3], pg[4]), ("PG1", "false", ""));

        // Tighter threshold: the 0.005 target drops, the transfer stays. This is the
        // rule the columns exist to make visible, not a new one.
        let n_pep = report(0.001).peptide_rows;
        assert_eq!(n_pep, 2);
        let text = std::fs::read_to_string(&peptides).unwrap();
        assert!(text.contains("LATEPEPTIDEK\t"), "{text}");
        assert!(!text.contains("M[Oxidation]EGVDGHK"), "{text}");
    }

    #[test]
    fn report_writes_header_only_when_nothing_passes() {
        // A run that identifies nothing at the threshold still has to produce the
        // files, with headers, so a downstream reader fails on empty data rather
        // than on a missing file. This is the state the fixture run hits for
        // proteins.tsv, where 16 groups cannot reach 1 percent FDR.
        let scored = scored_table();
        let out = tmp("report_empty");
        std::fs::create_dir_all(&out).unwrap();
        let peptides = format!("{out}/peptides.tsv");
        let proteins = format!("{out}/proteins.tsv");
        let ReportCounts {
            peptide_rows: n_pep,
            protein_groups: n_prot,
            ..
        } = run(
            ReportParams {
                scored: &scored,
                peptide_quant: None,
                protein_quant: None,
                out_peptides: &peptides,
                out_proteins: &proteins,
                out_precursors: None,
                q_threshold: 0.0,
                protein_annotations: None,
            },
            None,
        )
        .unwrap();
        assert_eq!((n_pep, n_prot), (0, 0));
        for path in [&peptides, &proteins] {
            let text = std::fs::read_to_string(path).unwrap();
            assert_eq!(text.lines().count(), 1, "expected header only in {path}");
            assert!(text.starts_with("precursor\t") || text.starts_with("protein_group\t"));
        }
    }

    #[test]
    fn report_joins_quantities_and_leaves_unquantified_rows_empty() {
        let scored = scored_table();
        let quant = tmp("peptide_quant.parquet");
        // Only the first passing precursor is quantified.
        write_table(
            &quant,
            vec![
                Col::Str("peptidoform".into(), vec!["PEPTIDEK".into()]),
                Col::I32("charge".into(), vec![2]),
                Col::F64("quantity".into(), vec![1234.5]),
            ],
        )
        .unwrap();
        let out = tmp("report_quant");
        std::fs::create_dir_all(&out).unwrap();
        let peptides = format!("{out}/peptides.tsv");
        let proteins = format!("{out}/proteins.tsv");
        run(
            ReportParams {
                scored: &scored,
                peptide_quant: Some(&quant),
                protein_quant: None,
                out_peptides: &peptides,
                out_proteins: &proteins,
                out_precursors: None,
                q_threshold: 0.01,
                protein_annotations: None,
            },
            None,
        )
        .unwrap();
        let text = std::fs::read_to_string(&peptides).unwrap();
        let mut quantified = 0;
        let mut empty = 0;
        for line in text.lines().skip(1) {
            // The quantity column, by position: the transfer columns follow it.
            let cell = line.split('\t').nth(6).unwrap();
            if cell.is_empty() {
                empty += 1;
            } else {
                assert_eq!(cell, "1234.5");
                quantified += 1;
            }
        }
        assert_eq!((quantified, empty), (1, 1));
    }

    /// A pooled scored table of `n` rows in small row groups, drawn from a fixed-seed
    /// generator: repeated precursors across runs, decoys, NaN and tied q values, empty
    /// protein groups, and (when `mbr`) transfers with and without a transfer q.
    fn random_scored(n: usize, n_runs: u32, mbr: bool) -> String {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let pool = [
            "PEPTIDEK",
            "M[Oxidation]EGVDGHK",
            "SECONDK",
            "AAAK",
            "C[Carbamidomethyl]DEFK",
            "LATEK",
            "VVVK",
            "QQQR",
        ];
        let qs = [
            0.0,
            0.001,
            0.005,
            0.005,
            0.01,
            0.0100001,
            0.2,
            1.0,
            f64::NAN,
        ];
        let (mut pf, mut ch, mut prot, mut lab, mut pq, mut pg, mut pgq) =
            (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        let (mut sc, mut src, mut rq, mut tr, mut tq) = (vec![], vec![], vec![], vec![], vec![]);
        let (mut prq, mut bp, mut art) = (vec![], vec![], vec![]);
        for i in 0..n {
            let r = next();
            let decoy = r % 5 == 0;
            let base = pool[(r >> 8) as usize % pool.len()];
            let form = if decoy {
                format!("DECOY_{base}{}", (r >> 16) % 40)
            } else {
                format!("{base}{}", (r >> 16) % 40)
            };
            pf.push(form);
            ch.push(2 + ((r >> 24) % 3) as i32);
            prot.push(format!("P{}", (r >> 28) % 30));
            lab.push(if decoy { "decoy" } else { "target" }.to_string());
            pq.push(qs[(r >> 32) as usize % qs.len()]);
            pg.push(if (r >> 36) % 7 == 0 {
                String::new()
            } else {
                format!("PG{}", (r >> 40) % 25)
            });
            pgq.push(qs[(r >> 44) as usize % qs.len()]);
            sc.push(((r >> 48) % 1000) as f64 / 7.0);
            // Contiguous runs, as rescore writes them.
            src.push((i as u64 * n_runs as u64 / n as u64) as u32);
            rq.push(qs[(next() >> 3) as usize % qs.len()]);
            prq.push(qs[(next() >> 5) as usize % qs.len()]);
            bp.push(((r >> 8) as usize % pool.len()) as u32);
            art.push(((r >> 20) % 3600) as f64 + 0.125);
            let t = mbr && (r >> 52) % 11 == 0;
            tr.push(t);
            tq.push(if t && (r >> 56) % 3 != 0 {
                0.004
            } else {
                f64::NAN
            });
        }
        let path = tmp("random_scored.parquet");
        let mut cols = vec![
            Col::Str("peptidoform".into(), pf),
            Col::I32("charge".into(), ch),
            Col::Str("protein".into(), prot),
            Col::Str("label".into(), lab),
            Col::F64("peptide_q_value".into(), pq),
            Col::Str("protein_group".into(), pg),
            Col::F64("pg_q_value".into(), pgq),
            Col::F64("score".into(), sc),
            Col::U32("source".into(), src),
            Col::F64("run_psm_q".into(), rq),
            Col::F64("precursor_q".into(), prq),
            Col::U32("base_peptide_id".into(), bp),
            Col::F64("apex_rt".into(), art),
        ];
        if mbr {
            cols.push(Col::Bool("is_transferred".into(), tr));
            cols.push(Col::F64("transfer_q".into(), tq));
        }
        let mut w = mumdia_io::table::TableWriter::new(&path).with_row_group_rows(9_973);
        w.write_cols(cols).unwrap();
        w.close().unwrap();
        path
    }

    /// The two-pass reports write the one-pass reports' bytes: single-run and
    /// experiment-wide, with and without MBR columns, with quantities, at thresholds that
    /// print nothing, some rows and almost every row, over more rows than one decode
    /// batch.
    #[test]
    fn the_two_pass_reports_write_the_one_pass_bytes() {
        let n_runs = 3u32;
        let names: Vec<String> = (0..n_runs).map(|i| format!("r{i}")).collect();
        let quants: Vec<String> = (0..n_runs)
            .map(|r| {
                let q = tmp(&format!("pq{r}.parquet"));
                write_table(
                    &q,
                    vec![
                        Col::Str(
                            "peptidoform".into(),
                            vec!["PEPTIDEK1".into(), "SECONDK2".into()],
                        ),
                        Col::I32("charge".into(), vec![2, 3]),
                        Col::F64("quantity".into(), vec![10.0 + r as f64, 20.5]),
                    ],
                )
                .unwrap();
                q
            })
            .collect();
        let lfq = tmp("lfq.parquet");
        write_table(
            &lfq,
            vec![
                Col::Str("protein_group".into(), vec!["PG1".into(), "PG2".into()]),
                Col::I32("run".into(), vec![0, 2]),
                Col::F64("quantity".into(), vec![3.25, 7.0]),
            ],
        )
        .unwrap();
        for mbr in [false, true] {
            let scored = random_scored(70_001, n_runs, mbr);
            for q_threshold in [0.0, 0.01, 1.0] {
                let out = tmp("two_pass");
                std::fs::create_dir_all(&out).unwrap();
                let f = |n: &str| format!("{out}/{n}");
                let got = run(
                    ReportParams {
                        scored: &scored,
                        peptide_quant: Some(&quants[0]),
                        protein_quant: None,
                        out_peptides: &f("p1.tsv"),
                        out_proteins: &f("g1.tsv"),
                        out_precursors: Some(&f("c1.tsv")),
                        q_threshold,
                        protein_annotations: None,
                    },
                    None,
                )
                .unwrap();
                let want = legacy_run(ReportParams {
                    scored: &scored,
                    peptide_quant: Some(&quants[0]),
                    protein_quant: None,
                    out_peptides: &f("p1_old.tsv"),
                    out_proteins: &f("g1_old.tsv"),
                    out_precursors: None,
                    q_threshold,
                    protein_annotations: None,
                })
                .unwrap();
                assert_eq!(
                    (got.peptide_rows, got.protein_groups),
                    want,
                    "single run, mbr {mbr}, threshold {q_threshold}"
                );
                let got_e = run_experiment(
                    ExperimentReportParams {
                        scored: &scored,
                        run_names: &names,
                        peptide_quants: &quants,
                        protein_lfq: Some(&lfq),
                        precursor_lfq: None,
                        out_peptides: &f("pe.tsv"),
                        out_proteins: &f("ge.tsv"),
                        out_precursors: Some(&f("ce.tsv")),
                        q_threshold,
                        protein_annotations: None,
                    },
                    None,
                )
                .unwrap();
                let want_e = legacy_run_experiment(ExperimentReportParams {
                    scored: &scored,
                    run_names: &names,
                    peptide_quants: &quants,
                    protein_lfq: Some(&lfq),
                    precursor_lfq: None,
                    out_peptides: &f("pe_old.tsv"),
                    out_proteins: &f("ge_old.tsv"),
                    out_precursors: None,
                    q_threshold,
                    protein_annotations: None,
                })
                .unwrap();
                assert_eq!(
                    (got_e.peptide_rows, got_e.protein_groups),
                    want_e,
                    "experiment, mbr {mbr}, threshold {q_threshold}"
                );
                for (a, b) in [
                    ("p1.tsv", "p1_old.tsv"),
                    ("g1.tsv", "g1_old.tsv"),
                    ("pe.tsv", "pe_old.tsv"),
                    ("ge.tsv", "ge_old.tsv"),
                ] {
                    let (x, y) = (
                        std::fs::read_to_string(f(a)).unwrap(),
                        std::fs::read_to_string(f(b)).unwrap(),
                    );
                    // The one-pass report predates the annotation columns every report now
                    // ends with, empty without annotations.
                    let y: String = y
                        .lines()
                        .enumerate()
                        .map(|(k, l)| match k {
                            0 => format!("{l}{}\n", crate::protein_annotations::TSV_HEADER),
                            _ => format!("{l}\t\t\t\n"),
                        })
                        .collect();
                    assert!(
                        x == y,
                        "{a} differs from the one-pass report (mbr {mbr}, threshold \
                         {q_threshold})"
                    );
                }
                if q_threshold == 0.01 {
                    assert!(
                        got.peptide_rows > 0 && got.protein_groups > 0 && got_e.peptide_rows > 0,
                        "rows are printed"
                    );
                }
                // precursors.tsv holds exactly the distinct accepted (peptidoform, charge)
                // of the targets on precursor_q, recomputed here from the whole table.
                let t = TableFile::open(&scored).unwrap();
                let (pf, ch, lab, pq) = (
                    t.str("peptidoform").unwrap(),
                    t.i32("charge").unwrap(),
                    t.str("label").unwrap(),
                    t.f64("precursor_q").unwrap(),
                );
                let tr = if mbr {
                    t.bool("is_transferred").unwrap()
                } else {
                    vec![false; t.nrows]
                };
                let want: HashSet<(String, i32)> = (0..t.nrows)
                    .filter(|&i| lab[i] == "target" && (tr[i] || pq[i] <= q_threshold))
                    .map(|i| (pf[i].clone(), ch[i]))
                    .collect();
                for name in ["c1.tsv", "ce.tsv"] {
                    let text = std::fs::read_to_string(f(name)).unwrap();
                    let got: HashSet<(String, i32)> = text
                        .lines()
                        .skip(1)
                        .map(|l| {
                            let c: Vec<&str> = l.split('\t').collect();
                            (c[0].to_string(), c[2].parse().unwrap())
                        })
                        .collect();
                    assert_eq!(
                        text.lines().count() - 1,
                        got.len(),
                        "{name}: one row per precursor"
                    );
                    assert_eq!(got, want, "{name}, mbr {mbr}, threshold {q_threshold}");
                }
            }
        }
        // A source outside the run names is still refused, at the same row.
        let scored = random_scored(1_000, 4, false);
        let e_new = run_experiment(
            ExperimentReportParams {
                scored: &scored,
                run_names: &names,
                peptide_quants: &[],
                protein_lfq: None,
                precursor_lfq: None,
                out_peptides: &tmp("x1.tsv"),
                out_proteins: &tmp("x2.tsv"),
                out_precursors: None,
                q_threshold: 0.01,
                protein_annotations: None,
            },
            None,
        )
        .unwrap_err()
        .to_string();
        let e_old = legacy_run_experiment(ExperimentReportParams {
            scored: &scored,
            run_names: &names,
            peptide_quants: &[],
            protein_lfq: None,
            precursor_lfq: None,
            out_peptides: &tmp("x3.tsv"),
            out_proteins: &tmp("x4.tsv"),
            out_precursors: None,
            q_threshold: 0.01,
            protein_annotations: None,
        })
        .unwrap_err()
        .to_string();
        assert_eq!(e_new, e_old);
    }

    /// The scored table of the precursors.tsv tests: PEPTIDEK at charges 2 and 3 (the
    /// charge-2 row is the base peptide's winner, the charge-3 row a loser with the stored
    /// 1.0, both accepted on precursor_q), its paired decoy with the best q of all,
    /// SECONDK/2 on another protein group whose winner is a row above threshold, and
    /// LATEK/2 rejected on precursor_q.
    fn precursor_fixture(with_source: bool) -> String {
        let scored = tmp("prec_scored.parquet");
        let mut cols = vec![
            Col::Str(
                "peptidoform".into(),
                vec![
                    "PEPTIDEK".into(),
                    "PEPTIDEK".into(),
                    "DECOY_KEDITPEP".into(),
                    "SECONDK".into(),
                    "LATEK".into(),
                    "M[Oxidation]SECONDK".into(),
                ],
            ),
            Col::I32("charge".into(), vec![2, 3, 2, 2, 2, 3]),
            Col::Str(
                "protein".into(),
                vec![
                    "P1".into(),
                    "P1".into(),
                    "DECOY_P1".into(),
                    "P2".into(),
                    "P1".into(),
                    "P2".into(),
                ],
            ),
            Col::Str(
                "label".into(),
                vec![
                    "target".into(),
                    "target".into(),
                    "decoy".into(),
                    "target".into(),
                    "target".into(),
                    "target".into(),
                ],
            ),
            Col::U32("base_peptide_id".into(), vec![7, 7, 7, 9, 11, 9]),
            Col::F64(
                "peptide_q_value".into(),
                vec![0.001, 1.0, 0.0001, 0.02, 0.5, 1.0],
            ),
            Col::Str(
                "protein_group".into(),
                vec![
                    "PG1".into(),
                    "PG1".into(),
                    "DECOY_PG1".into(),
                    "PG2".into(),
                    "PG1".into(),
                    "PG2".into(),
                ],
            ),
            Col::F64(
                "pg_q_value".into(),
                vec![0.002, 1.0, 0.0001, 1.0, 1.0, 0.03],
            ),
            Col::F64(
                "precursor_q".into(),
                vec![0.001, 0.004, 0.0001, 0.006, 0.5, 0.008],
            ),
            Col::F64("score".into(), vec![3.5, 3.0, 9.9, 2.0, 0.1, 1.5]),
            Col::F64(
                "apex_rt".into(),
                vec![600.0, 601.25, 10.0, 900.5, 30.0, 950.0],
            ),
        ];
        if with_source {
            cols.push(Col::U32("source".into(), vec![0, 1, 0, 1, 0, 0]));
            cols.push(Col::F64(
                "run_psm_q".into(),
                vec![0.001, 0.004, 0.0001, 0.006, 0.5, 0.2],
            ));
        }
        write_table(&scored, cols).unwrap();
        scored
    }

    fn rows_of(path: &str) -> (String, Vec<Vec<String>>) {
        let text = std::fs::read_to_string(path).unwrap();
        let mut lines = text.lines();
        let header = lines.next().unwrap().to_string();
        let rows = lines
            .map(|l| l.split('\t').map(String::from).collect())
            .collect();
        (header, rows)
    }

    #[test]
    fn single_run_precursors_list_every_accepted_precursor_with_its_groups_q() {
        let scored = precursor_fixture(false);
        let quant = tmp("prec_pq.parquet");
        write_table(
            &quant,
            vec![
                Col::Str(
                    "peptidoform".into(),
                    vec!["PEPTIDEK".into(), "PEPTIDEK".into()],
                ),
                Col::I32("charge".into(), vec![2, 3]),
                Col::F64("quantity".into(), vec![100.0, 40.0]),
            ],
        )
        .unwrap();
        let out = tmp("prec_single");
        std::fs::create_dir_all(&out).unwrap();
        let f = |n: &str| format!("{out}/{n}");
        let c = run(
            ReportParams {
                scored: &scored,
                peptide_quant: Some(&quant),
                protein_quant: None,
                out_peptides: &f("peptides.tsv"),
                out_proteins: &f("proteins.tsv"),
                out_precursors: Some(&f("precursors.tsv")),
                q_threshold: 0.01,
                protein_annotations: None,
            },
            None,
        )
        .unwrap();
        // peptides.tsv has the peptide winner only; precursors.tsv has both charges of
        // PEPTIDEK, SECONDK (its peptide q is 0.02) and the oxidised form.
        assert_eq!(c.peptide_rows, 1);
        assert_eq!(c.precursor_rows, Some(4));
        let (header, rows) = rows_of(&f("precursors.tsv"));
        assert_eq!(
            header,
            "precursor\tstripped_sequence\tcharge\tprecursor_mz\tprotein\tprotein_group\t\
             q_value\tpeptide_q_value\tprotein_group_q_value\tscore\tapex_rt\tquantity\t\
             is_transferred\ttransfer_q\tprotein_ids\tprotein_names\tgenes"
        );
        let keys: Vec<(&str, &str)> = rows
            .iter()
            .map(|r| (r[0].as_str(), r[2].as_str()))
            .collect();
        assert_eq!(
            keys,
            vec![
                ("PEPTIDEK", "2"),
                ("PEPTIDEK", "3"),
                ("SECONDK", "2"),
                ("M[Oxidation]SECONDK", "3")
            ],
            "best precursor_q first, no decoy, no LATEK"
        );
        // The charge-3 row stores peptide q 1.0 and pg q 1.0; it is reported at its
        // groups' q, read from the charge-2 winner.
        assert_eq!(rows[1][6], "0.004000");
        assert_eq!(rows[1][7], "0.001000");
        assert_eq!(rows[1][8], "0.002000");
        // SECONDK: its own peptide q (above the threshold) and the protein group's q from
        // the oxidised form, which won PG2.
        assert_eq!(rows[2][7], "0.020000");
        assert_eq!(rows[2][8], "0.030000");
        assert_eq!(rows[3][7], "0.020000", "same base peptide as SECONDK");
        // m/z from the shared mass model.
        let mz2 = mumdia_core::mass::parse_peptidoform("PEPTIDEK")
            .unwrap()
            .precursor_mz(2);
        assert_eq!(rows[0][3], format!("{mz2:.5}"));
        assert_eq!(rows[1][10], "601.25");
        assert_eq!(
            (rows[0][11].as_str(), rows[1][11].as_str()),
            ("100.0", "40.0")
        );
        assert_eq!(rows[2][11], "", "no quant row: empty, not zero");
        assert_eq!(&rows[0][12..], ["false", "", "", "", ""]);
    }

    #[test]
    fn experiment_precursors_have_one_row_per_precursor_and_normalised_columns() {
        let scored = precursor_fixture(true);
        let lfq = tmp("prec_lfq.parquet.precursor.parquet");
        write_table(
            &lfq,
            vec![
                Col::Str(
                    "group".into(),
                    vec![
                        "PEPTIDEK".into(),
                        "PEPTIDEK".into(),
                        "SECONDK".into(),
                        "SECONDK".into(),
                    ],
                ),
                Col::I32("charge".into(), vec![2, 2, 2, 2]),
                Col::I32("run".into(), vec![0, 1, 0, 1]),
                // The matrix's 0 for a run without a quantity prints empty.
                Col::F64("quantity".into(), vec![11.0, 12.5, 0.0, 7.0]),
            ],
        )
        .unwrap();
        let out = tmp("prec_exp");
        std::fs::create_dir_all(&out).unwrap();
        let f = |n: &str| format!("{out}/{n}");
        let names = vec!["a".to_string(), "b".to_string()];
        for with_lfq in [true, false] {
            let dst = if with_lfq { "p_lfq.tsv" } else { "p_plain.tsv" };
            let c = run_experiment(
                ExperimentReportParams {
                    scored: &scored,
                    run_names: &names,
                    peptide_quants: &[],
                    protein_lfq: None,
                    precursor_lfq: with_lfq.then_some(lfq.as_str()),
                    out_peptides: &f("peptides.tsv"),
                    out_proteins: &f("proteins.tsv"),
                    out_precursors: Some(&f(dst)),
                    q_threshold: 0.01,
                    protein_annotations: None,
                },
                None,
            )
            .unwrap();
            assert_eq!(c.precursor_rows, Some(4));
            let (header, rows) = rows_of(&f(dst));
            let head = "precursor\tstripped_sequence\tcharge\tprecursor_mz\tprotein\t\
                        protein_group\tq_value\tpeptide_q_value\tprotein_group_q_value\t\
                        score\tn_runs";
            if with_lfq {
                assert_eq!(
                    header,
                    format!("{head}\tnormalised_a\tnormalised_b\tis_transferred\ttransfer_q\tprotein_ids\tprotein_names\tgenes")
                );
                assert_eq!(&rows[0][11..13], ["11.0", "12.5"]);
                assert_eq!(&rows[2][11..13], ["", "7.0"]);
                assert_eq!(&rows[3][11..13], ["", ""]);
            } else {
                assert_eq!(
                    header,
                    format!(
                        "{head}\tis_transferred\ttransfer_q\tprotein_ids\tprotein_names\tgenes"
                    )
                );
            }
            // n_runs on run_psm_q: PEPTIDEK/2 in run 0 only; the oxidised form has an
            // experiment-wide precursor q of 0.008 but no run where its run_psm_q passes.
            assert_eq!(rows[0][10], "1");
            assert_eq!(rows[1][10], "1");
            assert_eq!(rows[3][10], "0");
        }
    }

    #[test]
    fn a_scored_table_without_precursor_q_is_reported_without_precursors_tsv() {
        let scored = random_scored(500, 1, false);
        // Rewrite it without the precursor columns, as a table from before them.
        let t = TableFile::open(&scored).unwrap();
        let old = tmp("old_scored.parquet");
        write_table(
            &old,
            vec![
                Col::Str("peptidoform".into(), t.str("peptidoform").unwrap()),
                Col::I32("charge".into(), t.i32("charge").unwrap()),
                Col::Str("protein".into(), t.str("protein").unwrap()),
                Col::Str("label".into(), t.str("label").unwrap()),
                Col::F64("peptide_q_value".into(), t.f64("peptide_q_value").unwrap()),
                Col::Str("protein_group".into(), t.str("protein_group").unwrap()),
                Col::F64("pg_q_value".into(), t.f64("pg_q_value").unwrap()),
                Col::F64("score".into(), t.f64("score").unwrap()),
            ],
        )
        .unwrap();
        let out = tmp("old_out");
        std::fs::create_dir_all(&out).unwrap();
        let f = |n: &str| format!("{out}/{n}");
        let c = run(
            ReportParams {
                scored: &old,
                peptide_quant: None,
                protein_quant: None,
                out_peptides: &f("peptides.tsv"),
                out_proteins: &f("proteins.tsv"),
                out_precursors: Some(&f("precursors.tsv")),
                q_threshold: 0.01,
                protein_annotations: None,
            },
            None,
        )
        .unwrap();
        assert_eq!(c.precursor_rows, None);
        assert!(!std::path::Path::new(&f("precursors.tsv")).exists());
        assert!(c.peptide_rows > 0);
    }

    /// The three files end with `protein_ids`, `protein_names` and `genes` with or without
    /// annotations, single-run and experiment-wide (#299): without them the cells are empty,
    /// with them each line is the unannotated line with its three cells filled, and nothing
    /// else changes. A protein group without a row keeps empty cells. A library precursor
    /// table that carries the annotation columns fills them exactly as the side table it
    /// amounts to.
    #[test]
    fn protein_annotations_fill_the_three_columns_and_change_nothing_else() {
        let n_runs = 2u32;
        let names: Vec<String> = (0..n_runs).map(|i| format!("r{i}")).collect();
        let scored = random_scored(20_000, n_runs, true);
        let ann = tmp("protein_annotations.parquet");
        let mut keys: Vec<String> = (0..30).map(|i| format!("P{i}")).collect();
        keys.extend((0..25).step_by(2).map(|i| format!("PG{i}")));
        keys.sort();
        let cell = |k: &str, what: &str| format!("{what}_{k}");
        write_table(
            &ann,
            vec![
                Col::Str("protein".into(), keys.clone()),
                Col::Str(
                    "protein_ids".into(),
                    keys.iter().map(|k| cell(k, "acc")).collect(),
                ),
                Col::Str(
                    "protein_names".into(),
                    keys.iter().map(|k| cell(k, "name")).collect(),
                ),
                Col::Str(
                    "genes".into(),
                    keys.iter().map(|k| cell(k, "gene")).collect(),
                ),
                Col::Str("description".into(), vec![String::new(); keys.len()]),
            ],
        )
        .unwrap();
        // The same annotations in a library precursor table's columns, with decoy rows whose
        // values differ, which must not be read.
        let lib = tmp("annotated_lib_precursors.parquet");
        let mut lib_rows: Vec<(String, String, String)> = Vec::new();
        for k in &keys {
            lib_rows.push((k.clone(), "target".into(), k.clone()));
            lib_rows.push((format!("DECOY_{k}"), "decoy".into(), k.clone()));
        }
        write_table(
            &lib,
            vec![
                Col::U32("candidate_id".into(), (0..lib_rows.len() as u32).collect()),
                Col::Str(
                    "label".into(),
                    lib_rows.iter().map(|r| r.1.clone()).collect(),
                ),
                Col::Str(
                    "protein".into(),
                    lib_rows.iter().map(|r| r.0.clone()).collect(),
                ),
                Col::Str(
                    "protein_ids".into(),
                    lib_rows.iter().map(|r| cell(&r.2, "acc")).collect(),
                ),
                Col::Str(
                    "protein_names".into(),
                    lib_rows.iter().map(|r| cell(&r.2, "name")).collect(),
                ),
                Col::Str(
                    "genes".into(),
                    lib_rows
                        .iter()
                        .map(|r| match r.1.as_str() {
                            "target" => cell(&r.2, "gene"),
                            _ => "DECOY_GENE".to_string(),
                        })
                        .collect(),
                ),
            ],
        )
        .unwrap();
        let expect = |k: &str| -> String {
            if keys.iter().any(|x| x == k) {
                format!(
                    "\t{}\t{}\t{}",
                    cell(k, "acc"),
                    cell(k, "name"),
                    cell(k, "gene")
                )
            } else {
                "\t\t\t".to_string()
            }
        };
        // (file, column of the key the annotation is joined on)
        let files = [
            ("peptides.tsv", 3usize),
            ("precursors.tsv", 4),
            ("proteins.tsv", 0),
        ];
        let check = |plain: &str, annotated: &str| {
            for (name, key_col) in files {
                let a = std::fs::read_to_string(format!("{plain}/{name}")).unwrap();
                let b = std::fs::read_to_string(format!("{annotated}/{name}")).unwrap();
                let (a, b): (Vec<&str>, Vec<&str>) = (a.lines().collect(), b.lines().collect());
                assert_eq!(a.len(), b.len(), "{name}: same rows");
                assert!(a.len() > 1, "{name}: the fixture prints rows");
                assert_eq!(a[0], b[0], "{name}: one header with or without annotations");
                assert!(a[0].ends_with(crate::protein_annotations::TSV_HEADER));
                for (x, y) in a.iter().zip(&b).skip(1) {
                    let stem = x
                        .strip_suffix("\t\t\t")
                        .expect("empty annotation cells without annotations");
                    let key = x.split('\t').nth(key_col).unwrap();
                    assert_eq!(*y, format!("{stem}{}", expect(key)), "{name}");
                }
            }
        };
        let same = |x: &str, y: &str| {
            for (name, _) in files {
                assert_eq!(
                    std::fs::read(format!("{x}/{name}")).unwrap(),
                    std::fs::read(format!("{y}/{name}")).unwrap(),
                    "{name}: a library's columns fill the cells as its side table does"
                );
            }
        };
        let dirs = [tmp("ann_plain"), tmp("ann_on"), tmp("ann_lib")];
        for (d, a) in dirs
            .iter()
            .zip([None, Some(ann.as_str()), Some(lib.as_str())])
        {
            std::fs::create_dir_all(d).unwrap();
            run(
                ReportParams {
                    scored: &scored,
                    peptide_quant: None,
                    protein_quant: None,
                    out_peptides: &format!("{d}/peptides.tsv"),
                    out_proteins: &format!("{d}/proteins.tsv"),
                    out_precursors: Some(&format!("{d}/precursors.tsv")),
                    q_threshold: 0.01,
                    protein_annotations: a,
                },
                None,
            )
            .unwrap();
        }
        check(&dirs[0], &dirs[1]);
        same(&dirs[1], &dirs[2]);
        let dirs = [tmp("ann_exp_plain"), tmp("ann_exp_on"), tmp("ann_exp_lib")];
        for (d, a) in dirs
            .iter()
            .zip([None, Some(ann.as_str()), Some(lib.as_str())])
        {
            std::fs::create_dir_all(d).unwrap();
            run_experiment(
                ExperimentReportParams {
                    scored: &scored,
                    run_names: &names,
                    peptide_quants: &[],
                    protein_lfq: None,
                    precursor_lfq: None,
                    out_peptides: &format!("{d}/peptides.tsv"),
                    out_proteins: &format!("{d}/proteins.tsv"),
                    out_precursors: Some(&format!("{d}/precursors.tsv")),
                    q_threshold: 0.01,
                    protein_annotations: a,
                },
                None,
            )
            .unwrap();
        }
        check(&dirs[0], &dirs[1]);
        same(&dirs[1], &dirs[2]);
    }
}
