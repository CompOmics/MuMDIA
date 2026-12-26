use super::*;
use mumdia_io::table::{write_table, Col};

/// Of several quant rows of one key the largest quantity is reported, wherever the row
/// without one sits: read into a map row by row, the last row won, and a trailing null
/// reported no quantity for a precursor that had one.
#[test]
fn duplicate_quant_rows_keep_their_largest_quantity() {
    let fold =
        |rows: &[(&str, f64)]| largest_quantities(rows.iter().map(|&(k, q)| (k.to_string(), q)));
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
    let accepted =
        |i: usize, q: &[f64]| label[i] == "target" && (is_transferred[i] || q[i] <= p.q_threshold);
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
    let accepted =
        |i: usize, q: &[f64]| label[i] == "target" && (is_transferred[i] || q[i] <= p.q_threshold);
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
    let count = |v: Option<&Vec<bool>>| v.map(|b| b.iter().filter(|&&x| x).count()).unwrap_or(0);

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
                peptide_quants_normalised: &[],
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
                peptide_quants_normalised: &[],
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
    let cells = l.lookup(true, None).unwrap();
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
    .lookup(false, None)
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
        .lookup(false, None)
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
        header
            .ends_with("\tquantity\tis_transferred\ttransfer_q\tprotein_ids\tprotein_names\tgenes"),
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
                    peptide_quants_normalised: &[],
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
                peptide_quants_normalised: &[],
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
            peptide_quants_normalised: &[],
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
        peptide_quants_normalised: &[],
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
                peptide_quants_normalised: &[],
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
                format!("{head}\tis_transferred\ttransfer_q\tprotein_ids\tprotein_names\tgenes")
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
fn experiment_precursors_carry_the_recipe_quantity_of_the_normalised_tables() {
    let scored = precursor_fixture(true);
    let table = |name: &str, pf: Vec<&str>, z: Vec<i32>, q: Vec<Option<f64>>| {
        let path = tmp(name);
        write_table(
            &path,
            vec![
                Col::Str(
                    "peptidoform".into(),
                    pf.into_iter().map(String::from).collect(),
                ),
                Col::I32("charge".into(), z),
                Col::OptF64("quantity_normalised".into(), q),
            ],
        )
        .unwrap();
        path
    };
    // Run a: PEPTIDEK/2 twice (the larger value is kept). Run b: a null quantity.
    let tables = [
        table(
            "recipe_a.parquet",
            vec!["PEPTIDEK", "PEPTIDEK"],
            vec![2, 2],
            vec![Some(90.0), Some(95.5)],
        ),
        table(
            "recipe_b.parquet",
            vec!["PEPTIDEK", "SECONDK"],
            vec![2, 2],
            vec![None, Some(40.0)],
        ),
    ];
    let out = tmp("prec_recipe");
    std::fs::create_dir_all(&out).unwrap();
    let f = |n: &str| format!("{out}/{n}");
    let names = vec!["a".to_string(), "b".to_string()];
    let report = |normalised: &[String], dst: &str| {
        run_experiment(
            ExperimentReportParams {
                scored: &scored,
                run_names: &names,
                peptide_quants: &[],
                protein_lfq: None,
                precursor_lfq: None,
                peptide_quants_normalised: normalised,
                out_peptides: &f("peptides.tsv"),
                out_proteins: &f("proteins.tsv"),
                out_precursors: Some(&f(dst)),
                q_threshold: 0.01,
                protein_annotations: None,
            },
            None,
        )
    };
    report(&tables, "p_recipe.tsv").unwrap();
    let (header, rows) = rows_of(&f("p_recipe.tsv"));
    assert!(
        header.contains("\tn_runs\trecipe_a\trecipe_b\tis_transferred\t"),
        "{header}"
    );
    let row = |pf: &str| rows.iter().find(|r| r[0] == pf && r[2] == "2").unwrap();
    assert_eq!(&row("PEPTIDEK")[11..13], ["95.5", ""]);
    assert_eq!(&row("SECONDK")[11..13], ["", "40.0"]);

    // Without the tables the report is the one written before the columns existed.
    report(&[], "p_plain.tsv").unwrap();
    let (plain, _) = rows_of(&f("p_plain.tsv"));
    assert!(!plain.contains("recipe_"), "{plain}");
    // One table for two runs is refused rather than misaligned.
    let err = report(&tables[..1], "p_bad.tsv").unwrap_err();
    assert!(format!("{err:#}").contains("1 normalised quant tables for 2 runs"));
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
                peptide_quants_normalised: &[],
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

#[test]
fn long_report_keeps_pooled_quantities_and_their_own_run_scores() {
    let scored = tmp("long_scored.parquet");
    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), vec![7, 7, 9, 10, 11]),
            Col::U32("source".into(), vec![0, 1, 1, 1, 1]),
            Col::Str(
                "label".into(),
                ["target", "target", "target", "decoy", "target"]
                    .map(String::from)
                    .to_vec(),
            ),
            Col::Str(
                "peptidoform".into(),
                ["AAA", "AAA", "BBB", "CCC", "DDD"]
                    .map(String::from)
                    .to_vec(),
            ),
            Col::I32("charge".into(), vec![2; 5]),
            Col::Str("protein".into(), vec!["P".into(); 5]),
            Col::F64("score".into(), vec![12., 8., 3., 55., 9.]),
            Col::F64("run_psm_q".into(), vec![0.001, 0.012, 0.003, 0., 0.005]),
            Col::F64("precursor_q".into(), vec![0.002, 1., 0.02, 0., 0.009]),
        ],
    )
    .unwrap();
    let quants = [tmp("long_a.parquet"), tmp("long_b.parquet")];
    for (i, path) in quants.iter().enumerate() {
        write_table(
            path,
            vec![
                Col::U32("candidate_id".into(), vec![7]),
                Col::Str("peptidoform".into(), vec!["AAA".into()]),
                Col::I32("charge".into(), vec![2]),
                Col::OptF64("quantity".into(), vec![Some(123.5 + i as f64)]),
                Col::I32("n_fragments_used".into(), vec![3]),
                Col::Str("quant_status".into(), vec!["quantified".into()]),
            ],
        )
        .unwrap();
    }
    let p = ExperimentReportParams {
        scored: &scored,
        run_names: &["a".into(), "b".into()],
        peptide_quants: &quants,
        protein_lfq: None,
        precursor_lfq: None,
        peptide_quants_normalised: &[],
        out_peptides: "",
        out_proteins: "",
        out_precursors: None,
        q_threshold: 0.01,
        protein_annotations: None,
    };
    let out = tmp("precursors_long.parquet");
    assert_eq!(
        write_long_precursors(
            &p,
            &[LongRunInputs::default(), LongRunInputs::default()],
            false,
            Some(&out),
            None
        )
        .unwrap(),
        3
    );
    let table = TableFile::open(&out).unwrap();
    assert_eq!(table.str("run").unwrap(), ["a", "b", "b"]);
    assert_eq!(table.f64("global_q_value").unwrap(), [0.002, 0.002, 0.009]);
    assert_eq!(table.f64("run_q_value").unwrap(), [0.001, 0.012, 0.005]);
    assert_eq!(table.f64("run_score").unwrap(), [12., 8., 9.]);
    assert_eq!(
        table.opt_f64("quantity").unwrap(),
        [Some(123.5), Some(124.5), None]
    );
    assert_eq!(table.str("quant_status").unwrap()[2], "no_quant_row");
}

/// Two candidates of one peptidoform ion in ONE run, where the larger quantity and the
/// better score and q belong to DIFFERENT candidates. The documented rule takes the
/// largest measured quantity first, so the row must come wholly from that candidate:
/// its quantity, its score, its q, its integration bounds and its fragment count, never
/// a mixture. The smoke test's dictionary keeps whichever row it reads last and so
/// cannot see this.
#[test]
fn a_repeated_precursor_in_one_run_is_taken_whole_from_the_largest_quantity() {
    let scored = tmp("dup_scored.parquet");
    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), vec![1, 2]),
            Col::U32("source".into(), vec![0, 0]),
            Col::Str(
                "label".into(),
                ["target", "target"].map(String::from).to_vec(),
            ),
            Col::Str(
                "peptidoform".into(),
                ["AAA", "AAA"].map(String::from).to_vec(),
            ),
            Col::I32("charge".into(), vec![2, 2]),
            Col::Str("protein".into(), vec!["P".into(); 2]),
            // Candidate 2 scores better and has the lower run q.
            Col::F64("score".into(), vec![10., 99.]),
            Col::F64("run_psm_q".into(), vec![0.004, 0.001]),
            Col::F64("precursor_q".into(), vec![0.002, 1.]),
        ],
    )
    .unwrap();
    let quant = tmp("dup_quant.parquet");
    write_table(
        &quant,
        vec![
            Col::U32("candidate_id".into(), vec![1, 2]),
            Col::Str(
                "peptidoform".into(),
                ["AAA", "AAA"].map(String::from).to_vec(),
            ),
            Col::I32("charge".into(), vec![2, 2]),
            // ... but candidate 1 carries the larger quantity, which is what decides.
            Col::OptF64("quantity".into(), vec![Some(900.0), Some(100.0)]),
            Col::I32("n_fragments_used".into(), vec![7, 3]),
            Col::Str(
                "quant_status".into(),
                ["quantified", "quantified"].map(String::from).to_vec(),
            ),
            Col::OptF64("integration_apex_rt".into(), vec![Some(61.0), Some(62.0)]),
        ],
    )
    .unwrap();
    let quants = [quant];
    let p = ExperimentReportParams {
        scored: &scored,
        run_names: &["a".into()],
        peptide_quants: &quants,
        protein_lfq: None,
        precursor_lfq: None,
        peptide_quants_normalised: &[],
        out_peptides: "",
        out_proteins: "",
        out_precursors: None,
        q_threshold: 0.01,
        protein_annotations: None,
    };
    let out = tmp("dup_precursors_long.parquet");
    assert_eq!(
        write_long_precursors(&p, &[LongRunInputs::default()], false, Some(&out), None).unwrap(),
        1,
        "the two candidates are one peptidoform ion in one run"
    );
    let t = TableFile::open(&out).unwrap();
    assert_eq!(t.opt_f64("quantity").unwrap(), [Some(900.0)]);
    assert_eq!(t.f64("run_score").unwrap(), [10.0], "score of candidate 1");
    assert_eq!(t.f64("run_q_value").unwrap(), [0.004], "q of candidate 1");
    assert_eq!(t.opt_f64("integration_apex_rt").unwrap(), [Some(61.0)]);
    assert_eq!(t.i32("n_fragments_used").unwrap(), [7]);
    // Not an MBR transfer: the acceptance basis travels with the row.
    assert_eq!(t.bool("is_transferred").unwrap(), [false]);
}

#[test]
fn long_report_sanitizes_non_finite_bounds_and_interleaved_fragments() {
    let scored = tmp("nan_scored.parquet");
    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), vec![10, 20]),
            Col::U32("source".into(), vec![0, 0]),
            Col::Str("label".into(), vec!["target".into(), "target".into()]),
            Col::Str("peptidoform".into(), vec!["AAA".into(), "BBB".into()]),
            Col::I32("charge".into(), vec![2, 2]),
            Col::Str("protein".into(), vec!["P1".into(), "P1".into()]),
            Col::F64("score".into(), vec![10.0, 9.0]),
            Col::F64("run_psm_q".into(), vec![0.001, 0.002]),
            Col::F64("precursor_q".into(), vec![0.001, 0.002]),
        ],
    )
    .unwrap();
    let quant = tmp("nan_quant.parquet");
    write_table(
        &quant,
        vec![
            Col::U32("candidate_id".into(), vec![10, 20]),
            Col::Str("peptidoform".into(), vec!["AAA".into(), "BBB".into()]),
            Col::I32("charge".into(), vec![2, 2]),
            Col::OptF64("quantity".into(), vec![Some(50.0), Some(f64::NAN)]),
            Col::I32("n_fragments_used".into(), vec![2, 1]),
            Col::Str(
                "quant_status".into(),
                vec!["quantified".into(), "quantified".into()],
            ),
            Col::OptF64(
                "integration_lo_rt".into(),
                vec![Some(f64::NAN), Some(100.0)],
            ),
            Col::OptF64(
                "integration_apex_rt".into(),
                vec![Some(f64::INFINITY), Some(105.0)],
            ),
            Col::OptF64(
                "integration_hi_rt".into(),
                vec![Some(f64::NEG_INFINITY), Some(110.0)],
            ),
        ],
    )
    .unwrap();
    // Interleaved fragment rows across candidates 10 and 20, plus NaN/Inf area and apex.
    let frags = tmp("nan_frags.parquet");
    write_table(
        &frags,
        vec![
            Col::U32("candidate_id".into(), vec![10, 20, 10, 20]),
            Col::Str(
                "fragment_name".into(),
                ["y3", "b2", "y5", "y7"].map(String::from).to_vec(),
            ),
            Col::F64("area".into(), vec![20.0, f64::INFINITY, f64::NAN, 30.0]),
            Col::Bool("selected".into(), vec![true, true, false, true]),
            Col::Str("rule".into(), vec!["observed_area".into(); 4]),
            Col::OptF64(
                "apex_intensity".into(),
                vec![Some(5.0), Some(f64::NAN), Some(f64::INFINITY), Some(8.0)],
            ),
        ],
    )
    .unwrap();

    let quants = [quant];
    let p = ExperimentReportParams {
        scored: &scored,
        run_names: &["r0".into()],
        peptide_quants: &quants,
        protein_lfq: None,
        precursor_lfq: None,
        peptide_quants_normalised: &[],
        out_peptides: "",
        out_proteins: "",
        out_precursors: None,
        q_threshold: 0.01,
        protein_annotations: None,
    };
    let inputs = [LongRunInputs {
        normalised: None,
        fragments: Some(frags),
        fragment_version: Some(2),
        fragments_unavailable: false,
    }];
    let out_pq = tmp("nan_long.parquet");
    let out_tsv = tmp("nan_long.tsv");
    assert_eq!(
        write_long_precursors(&p, &inputs, true, Some(&out_pq), Some(&out_tsv)).unwrap(),
        2
    );

    let t = TableFile::open(&out_pq).unwrap();
    assert_eq!(t.opt_f64("quantity").unwrap(), [Some(50.0), None]);
    assert_eq!(t.opt_f64("integration_lo_rt").unwrap(), [None, Some(100.0)]);
    assert_eq!(
        t.opt_f64("integration_apex_rt").unwrap(),
        [None, Some(105.0)]
    );
    assert_eq!(t.opt_f64("integration_hi_rt").unwrap(), [None, Some(110.0)]);

    let tsv = std::fs::read_to_string(&out_tsv).unwrap();
    let lines: Vec<&str> = tsv.lines().collect();
    assert_eq!(lines.len(), 3);
    let r0: Vec<&str> = lines[1].split('\t').collect();
    let r1: Vec<&str> = lines[2].split('\t').collect();
    // No NaN or inf strings anywhere; interleaved fragments stay in candidate order.
    assert!(!tsv.contains("NaN") && !tsv.contains("inf"));
    assert_eq!(r0[22], "y3;y5");
    assert_eq!(r0[23], "20.0;");
    assert_eq!(r0[24], "5.0;");
    assert_eq!(r1[22], "b2;y7");
    assert_eq!(r1[23], ";30.0");
    assert_eq!(r1[24], ";8.0");
}

#[test]
fn report_writes_quant_confidence_in_precursors_tsv_and_long_report() {
    let scored = tmp("conf_scored.parquet");
    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), vec![1, 2, 1, 3]),
            Col::U32("source".into(), vec![0, 0, 1, 1]),
            Col::U32("base_peptide_id".into(), vec![10, 10, 10, 20]),
            Col::Str("label".into(), vec!["target".into(); 4]),
            Col::Str(
                "peptidoform".into(),
                ["AAA", "AAA", "AAA", "BBB"].map(String::from).to_vec(),
            ),
            Col::I32("charge".into(), vec![2; 4]),
            Col::Str("protein".into(), vec!["P1".into(); 4]),
            Col::Str("protein_group".into(), vec!["P1".into(); 4]),
            Col::F64("score".into(), vec![10.0, 9.0, 8.0, 7.0]),
            Col::F64("run_psm_q".into(), vec![0.001, 0.002, 0.003, 0.004]),
            Col::F64("precursor_q".into(), vec![0.001, 1.0, 1.0, 0.002]),
            Col::F64("peptide_q_value".into(), vec![0.001, 1.0, 1.0, 0.002]),
            Col::F64("pg_q_value".into(), vec![0.001, 1.0, 1.0, 1.0]),
            Col::F64("apex_rt".into(), vec![100.0, 101.0, 102.0, 200.0]),
        ],
    )
    .unwrap();
    // Run 0 has duplicate candidates 1 & 2 for AAA/2: candidate 1 has the larger quantity,
    // so both `quantity_r0` and `quant_confidence_r0` must come from candidate 1 (0.80).
    let q0 = tmp("conf_q0.parquet");
    write_table(
        &q0,
        vec![
            Col::U32("candidate_id".into(), vec![1, 2]),
            Col::Str("peptidoform".into(), vec!["AAA".into(), "AAA".into()]),
            Col::I32("charge".into(), vec![2, 2]),
            Col::OptF64("quantity".into(), vec![Some(500.0), Some(100.0)]),
            Col::I32("n_fragments_used".into(), vec![6, 3]),
            Col::Str("quant_status".into(), vec!["quantified".into(); 2]),
            Col::OptF64(
                crate::stages::quant::QUANT_CONFIDENCE.into(),
                vec![Some(0.80), Some(0.20)],
            ),
        ],
    )
    .unwrap();
    let q1 = tmp("conf_q1.parquet");
    write_table(
        &q1,
        vec![
            Col::U32("candidate_id".into(), vec![1, 3]),
            Col::Str("peptidoform".into(), vec!["AAA".into(), "BBB".into()]),
            Col::I32("charge".into(), vec![2, 2]),
            Col::OptF64("quantity".into(), vec![Some(400.0), None]),
            Col::I32("n_fragments_used".into(), vec![6, 0]),
            Col::Str(
                "quant_status".into(),
                vec!["quantified".into(), "no_signal".into()],
            ),
            Col::OptF64(
                crate::stages::quant::QUANT_CONFIDENCE.into(),
                vec![Some(0.50), None],
            ),
        ],
    )
    .unwrap();

    let out_pep = tmp("conf_peptides.tsv");
    let out_prot = tmp("conf_proteins.tsv");
    let out_prec = tmp("conf_precursors.tsv");
    let quants = [q0.clone(), q1.clone()];
    let p = ExperimentReportParams {
        scored: &scored,
        run_names: &["r0".into(), "r1".into()],
        peptide_quants: &quants,
        protein_lfq: None,
        precursor_lfq: None,
        peptide_quants_normalised: &[],
        out_peptides: &out_pep,
        out_proteins: &out_prot,
        out_precursors: Some(&out_prec),
        q_threshold: 0.01,
        protein_annotations: None,
    };
    run_experiment(p, None).unwrap();

    let prec_tsv = std::fs::read_to_string(&out_prec).unwrap();
    let lines: Vec<&str> = prec_tsv.lines().collect();
    let hdr: Vec<&str> = lines[0].split('\t').collect();
    let idx = |name: &str| hdr.iter().position(|&h| h == name).unwrap();
    let c_agg = idx("precursor_quant_confidence");
    let c_r0 = idx("quant_confidence_r0");
    let c_r1 = idx("quant_confidence_r1");
    assert_eq!(c_r0, c_agg + 1);
    assert_eq!(c_r1, c_agg + 2);
    // Row 1 is AAA/2 (best precursor_q 0.001): confs [0.80, 0.50] -> botH_gmean = min = 0.5000.
    let r_aaa: Vec<&str> = lines[1].split('\t').collect();
    assert_eq!(r_aaa[0], "AAA");
    assert_eq!(r_aaa[c_agg], "0.5000");
    assert_eq!(r_aaa[c_r0], "0.8000");
    assert_eq!(r_aaa[c_r1], "0.5000");
    // Row 2 is BBB/2: unquantified -> empty confidence cells.
    let r_bbb: Vec<&str> = lines[2].split('\t').collect();
    assert_eq!(r_bbb[0], "BBB");
    assert_eq!(r_bbb[c_agg], "");
    assert_eq!(r_bbb[c_r0], "");
    assert_eq!(r_bbb[c_r1], "");
    // peptides.tsv stays untouched (no confidence columns added).
    let pep_hdr = std::fs::read_to_string(&out_pep)
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .to_string();
    assert!(!pep_hdr.contains("quant_confidence"));

    // Long report carries `quant_confidence` with winning-row values.
    let out_long = tmp("conf_long.parquet");
    write_long_precursors(
        &ExperimentReportParams {
            scored: &scored,
            run_names: &["r0".into(), "r1".into()],
            peptide_quants: &quants,
            protein_lfq: None,
            precursor_lfq: None,
            peptide_quants_normalised: &[],
            out_peptides: &out_pep,
            out_proteins: &out_prot,
            out_precursors: None,
            q_threshold: 0.01,
            protein_annotations: None,
        },
        &[LongRunInputs::default(), LongRunInputs::default()],
        false,
        Some(&out_long),
        None,
    )
    .unwrap();
    let lt = TableFile::open(&out_long).unwrap();
    assert_eq!(
        lt.opt_f64("quant_confidence").unwrap(),
        [Some(0.80), Some(0.50), None]
    );

    // Single-run precursors.tsv emits `quant_confidence` when present in `peptide_quant`.
    let sr_prec = tmp("conf_sr_precursors.tsv");
    run(
        ReportParams {
            scored: &scored,
            peptide_quant: Some(&q0),
            protein_quant: None,
            out_peptides: &tmp("conf_sr_pep.tsv"),
            out_proteins: &tmp("conf_sr_prot.tsv"),
            out_precursors: Some(&sr_prec),
            q_threshold: 0.01,
            protein_annotations: None,
        },
        None,
    )
    .unwrap();
    let sr_txt = std::fs::read_to_string(&sr_prec).unwrap();
    let sr_lines: Vec<&str> = sr_txt.lines().collect();
    let sr_hdr: Vec<&str> = sr_lines[0].split('\t').collect();
    let sr_ci = sr_hdr
        .iter()
        .position(|&h| h == "quant_confidence")
        .unwrap();
    let sr_aaa: Vec<&str> = sr_lines[1].split('\t').collect();
    assert_eq!(sr_aaa[0], "AAA");
    assert_eq!(sr_aaa[sr_ci], "0.8000");
}

#[test]
fn run_bitsets_handles_multi_word_runs_above_64() {
    for n_runs in [0usize, 1, 64, 65, 130] {
        let mut bs = RunBitsets::new(3, n_runs);
        match n_runs {
            0 => {
                bs.set(0, 0);
                assert_eq!(bs.count(0), 0);
                assert_eq!(bs.count(1), 0);
            }
            1 => {
                bs.set(0, 0);
                bs.set(0, 0);
                assert_eq!(bs.count(0), 1);
                assert_eq!(bs.count(1), 0);
            }
            64 => {
                bs.set(0, 0);
                bs.set(0, 63);
                bs.set(0, 63);
                bs.set(1, 63);
                assert_eq!((bs.count(0), bs.count(1), bs.count(2)), (2, 1, 0));
            }
            65 => {
                bs.set(0, 0);
                bs.set(0, 63);
                bs.set(0, 64);
                bs.set(2, 64);
                assert_eq!((bs.count(0), bs.count(1), bs.count(2)), (3, 0, 1));
            }
            130 => {
                for run in [0usize, 63, 64, 65, 127, 128, 129] {
                    bs.set(1, run);
                }
                for run in [0usize, 63, 64, 65, 127, 128, 129] {
                    bs.set(1, run);
                }
                assert_eq!((bs.count(0), bs.count(1), bs.count(2)), (0, 7, 0));
            }
            _ => unreachable!(),
        }
    }

    let n_runs = 70usize;
    let names: Vec<String> = (0..n_runs).map(|i| format!("r{i}")).collect();
    let scored = tmp("bitsets_70_scored.parquet");
    // Target PEPTIDEK/2 (PG1) accepted on run_psm_q in runs {0, 63, 64, 69} (64 duplicated),
    // plus a decoy at run 65 that must not be counted.
    write_table(
        &scored,
        vec![
            Col::Str("peptidoform".into(), vec!["PEPTIDEK".into(); 6]),
            Col::I32("charge".into(), vec![2; 6]),
            Col::Str("protein".into(), vec!["P1".into(); 6]),
            Col::Str(
                "label".into(),
                vec![
                    "target".into(),
                    "target".into(),
                    "target".into(),
                    "target".into(),
                    "target".into(),
                    "decoy".into(),
                ],
            ),
            Col::F64(
                "peptide_q_value".into(),
                vec![0.001, 1.0, 1.0, 1.0, 1.0, 1.0],
            ),
            Col::Str("protein_group".into(), vec!["PG1".into(); 6]),
            Col::F64("pg_q_value".into(), vec![0.001, 1.0, 1.0, 1.0, 1.0, 1.0]),
            Col::F64("precursor_q".into(), vec![0.001, 1.0, 1.0, 1.0, 1.0, 1.0]),
            Col::U32("base_peptide_id".into(), vec![0; 6]),
            Col::F64("score".into(), vec![10.0, 5.0, 5.0, 5.0, 5.0, 9.0]),
            Col::U32("source".into(), vec![0, 63, 64, 64, 69, 65]),
            Col::F64(
                "run_psm_q".into(),
                vec![0.001, 0.005, 0.005, 0.005, 0.005, 0.001],
            ),
        ],
    )
    .unwrap();
    let prot_lfq = tmp("bitsets_70_prot_lfq.parquet");
    write_table(
        &prot_lfq,
        vec![
            Col::Str("protein_group".into(), vec!["PG1".into(); 4]),
            Col::I32("run".into(), vec![0, 63, 64, 69]),
            Col::F64("quantity".into(), vec![10.0, 20.0, 30.0, 40.0]),
        ],
    )
    .unwrap();
    let prec_lfq = tmp("bitsets_70_prec_lfq.parquet");
    write_table(
        &prec_lfq,
        vec![
            Col::Str("group".into(), vec!["PEPTIDEK".into(); 4]),
            Col::I32("charge".into(), vec![2; 4]),
            Col::I32("run".into(), vec![0, 63, 64, 69]),
            Col::F64("quantity".into(), vec![100.0, 200.0, 300.0, 400.0]),
        ],
    )
    .unwrap();
    let out_pep = tmp("bitsets_70_peptides.tsv");
    let out_prot = tmp("bitsets_70_proteins.tsv");
    let out_prec = tmp("bitsets_70_precursors.tsv");
    run_experiment(
        ExperimentReportParams {
            scored: &scored,
            run_names: &names,
            peptide_quants: &[],
            protein_lfq: Some(&prot_lfq),
            precursor_lfq: Some(&prec_lfq),
            peptide_quants_normalised: &[],
            out_peptides: &out_pep,
            out_proteins: &out_prot,
            out_precursors: Some(&out_prec),
            q_threshold: 0.01,
            protein_annotations: None,
        },
        None,
    )
    .unwrap();

    let pep_text = std::fs::read_to_string(&out_pep).unwrap();
    let pep_cols: Vec<&str> = pep_text.lines().nth(1).unwrap().split('\t').collect();
    assert_eq!(pep_cols[6], "4");

    let prot_text = std::fs::read_to_string(&out_prot).unwrap();
    let prot_cols: Vec<&str> = prot_text.lines().nth(1).unwrap().split('\t').collect();
    assert_eq!(prot_cols[2], "4");
    for run in 0..n_runs {
        let want = match run {
            0 => "10.0",
            63 => "20.0",
            64 => "30.0",
            69 => "40.0",
            _ => "",
        };
        assert_eq!(prot_cols[3 + run], want, "lfq_r{run}");
    }

    let prec_text = std::fs::read_to_string(&out_prec).unwrap();
    let prec_cols: Vec<&str> = prec_text.lines().nth(1).unwrap().split('\t').collect();
    assert_eq!(prec_cols[10], "4");
    for run in 0..n_runs {
        let want = match run {
            0 => "100.0",
            63 => "200.0",
            64 => "300.0",
            69 => "400.0",
            _ => "",
        };
        assert_eq!(prec_cols[11 + run], want, "normalised_r{run}");
    }
}

#[test]
fn streaming_n_runs_excludes_non_printable_run_psm_q_rows_and_validates_source_bounds() {
    let n_runs = 3usize;
    let names: Vec<String> = (0..n_runs).map(|i| format!("r{i}")).collect();
    let scored = tmp("stream_n_runs_scored.parquet");
    let mut pf = Vec::new();
    let mut ch = Vec::new();
    let mut prot = Vec::new();
    let mut lab = Vec::new();
    let mut pq = Vec::new();
    let mut pg = Vec::new();
    let mut pgq = Vec::new();
    let mut prq = Vec::new();
    let mut bp = Vec::new();
    let mut sc = Vec::new();
    let mut src = Vec::new();
    let mut rq = Vec::new();
    let mut tr = Vec::new();
    let mut tq = Vec::new();

    // Row 0: printable winner in run 0.
    pf.push("PEPTIDEK".into());
    ch.push(2);
    prot.push("P1".into());
    lab.push("target".into());
    pq.push(0.002);
    pg.push("PG1".into());
    pgq.push(0.002);
    prq.push(0.002);
    bp.push(0u32);
    sc.push(12.0);
    src.push(0u32);
    rq.push(0.002);
    tr.push(false);
    tq.push(f64::NAN);

    // Rows 1..=20: non-printable target rows accepted only on run_psm_q in run 1.
    for _ in 0..20 {
        pf.push("PEPTIDEK".into());
        ch.push(2);
        prot.push("P1".into());
        lab.push("target".into());
        pq.push(1.0);
        pg.push("PG1".into());
        pgq.push(1.0);
        prq.push(1.0);
        bp.push(0u32);
        sc.push(5.0);
        src.push(1u32);
        rq.push(0.005);
        tr.push(false);
        tq.push(f64::NAN);
    }

    // Row 21: non-printable precursor accepted only on run_psm_q in run 2.
    pf.push("OTHERK".into());
    ch.push(2);
    prot.push("P2".into());
    lab.push("target".into());
    pq.push(1.0);
    pg.push("PG2".into());
    pgq.push(1.0);
    prq.push(1.0);
    bp.push(1u32);
    sc.push(6.0);
    src.push(2u32);
    rq.push(0.001);
    tr.push(false);
    tq.push(f64::NAN);

    // Row 22: MBR-transferred copy of PEPTIDEK/2 in run 2 with run_psm_q = NaN.
    pf.push("PEPTIDEK".into());
    ch.push(2);
    prot.push("P1".into());
    lab.push("target".into());
    pq.push(1.0);
    pg.push("PG1".into());
    pgq.push(1.0);
    prq.push(1.0);
    bp.push(0u32);
    sc.push(4.0);
    src.push(2u32);
    rq.push(f64::NAN);
    tr.push(true);
    tq.push(0.004);

    write_table(
        &scored,
        vec![
            Col::Str("peptidoform".into(), pf),
            Col::I32("charge".into(), ch),
            Col::Str("protein".into(), prot),
            Col::Str("label".into(), lab),
            Col::F64("peptide_q_value".into(), pq),
            Col::Str("protein_group".into(), pg),
            Col::F64("pg_q_value".into(), pgq),
            Col::F64("precursor_q".into(), prq),
            Col::U32("base_peptide_id".into(), bp),
            Col::F64("score".into(), sc),
            Col::U32("source".into(), src),
            Col::F64("run_psm_q".into(), rq),
            Col::Bool("is_transferred".into(), tr),
            Col::F64("transfer_q".into(), tq),
        ],
    )
    .unwrap();

    let t = TableFile::open(&scored).unwrap();
    let (rows, _) =
        printable_rows(&t, &["peptide_q_value", "pg_q_value", "precursor_q"], 0.01).unwrap();
    assert_eq!(
        rows,
        vec![0, 22],
        "run_psm_q-only rows must not inflate rows"
    );

    let dir = tmp("stream_n_runs");
    std::fs::create_dir_all(&dir).unwrap();
    let f = |n: &str| format!("{dir}/{n}");
    run_experiment(
        ExperimentReportParams {
            scored: &scored,
            run_names: &names,
            peptide_quants: &[],
            protein_lfq: None,
            precursor_lfq: None,
            peptide_quants_normalised: &[],
            out_peptides: &f("pe.tsv"),
            out_proteins: &f("ge.tsv"),
            out_precursors: Some(&f("ce.tsv")),
            q_threshold: 0.01,
            protein_annotations: None,
        },
        None,
    )
    .unwrap();
    legacy_run_experiment(ExperimentReportParams {
        scored: &scored,
        run_names: &names,
        peptide_quants: &[],
        protein_lfq: None,
        precursor_lfq: None,
        peptide_quants_normalised: &[],
        out_peptides: &f("pe_old.tsv"),
        out_proteins: &f("ge_old.tsv"),
        out_precursors: None,
        q_threshold: 0.01,
        protein_annotations: None,
    })
    .unwrap();
    for (a, b) in [("pe.tsv", "pe_old.tsv"), ("ge.tsv", "ge_old.tsv")] {
        let x = std::fs::read_to_string(f(a)).unwrap();
        let y: String = std::fs::read_to_string(f(b))
            .unwrap()
            .lines()
            .enumerate()
            .map(|(k, l)| match k {
                0 => format!("{l}{}\n", crate::protein_annotations::TSV_HEADER),
                _ => format!("{l}\t\t\t\n"),
            })
            .collect();
        assert_eq!(x, y, "{a} must match legacy_run_experiment byte-for-byte");
    }
    let pe_text = std::fs::read_to_string(f("pe.tsv")).unwrap();
    let pe_cols: Vec<&str> = pe_text.lines().nth(1).unwrap().split('\t').collect();
    assert_eq!(pe_cols[6], "3");

    // Out-of-range source on a non-printable run_psm_q-accepted target row must still fail
    // with the exact row-index error of legacy_run_experiment; a decoy before it is ignored.
    let bad = tmp("stream_n_runs_bad_source.parquet");
    write_table(
        &bad,
        vec![
            Col::Str(
                "peptidoform".into(),
                vec!["PEPTIDEK".into(), "DECOYK".into(), "UNPRINTEDK".into()],
            ),
            Col::I32("charge".into(), vec![2, 2, 2]),
            Col::Str(
                "protein".into(),
                vec!["P1".into(), "P1".into(), "P2".into()],
            ),
            Col::Str(
                "label".into(),
                vec!["target".into(), "decoy".into(), "target".into()],
            ),
            Col::F64("peptide_q_value".into(), vec![0.001, 1.0, 1.0]),
            Col::Str(
                "protein_group".into(),
                vec!["PG1".into(), "PG1".into(), "PG2".into()],
            ),
            Col::F64("pg_q_value".into(), vec![0.001, 1.0, 1.0]),
            Col::F64("score".into(), vec![10.0, 5.0, 4.0]),
            Col::U32("source".into(), vec![0, 99, 5]),
            Col::F64("run_psm_q".into(), vec![0.001, 0.001, 0.001]),
        ],
    )
    .unwrap();
    let e_new = run_experiment(
        ExperimentReportParams {
            scored: &bad,
            run_names: &names,
            peptide_quants: &[],
            protein_lfq: None,
            precursor_lfq: None,
            peptide_quants_normalised: &[],
            out_peptides: &f("bad_pe.tsv"),
            out_proteins: &f("bad_ge.tsv"),
            out_precursors: None,
            q_threshold: 0.01,
            protein_annotations: None,
        },
        None,
    )
    .unwrap_err()
    .to_string();
    let e_old = legacy_run_experiment(ExperimentReportParams {
        scored: &bad,
        run_names: &names,
        peptide_quants: &[],
        protein_lfq: None,
        precursor_lfq: None,
        peptide_quants_normalised: &[],
        out_peptides: &f("bad_pe_old.tsv"),
        out_proteins: &f("bad_ge_old.tsv"),
        out_precursors: None,
        q_threshold: 0.01,
        protein_annotations: None,
    })
    .unwrap_err()
    .to_string();
    assert_eq!(e_new, e_old);
    assert!(e_new.contains("row 2"), "{e_new}");
}

#[test]
fn streaming_lfq_filters_to_printable_keys_and_matches_full_read_across_batches() {
    let n_runs = 3usize;
    let names: Vec<String> = (0..n_runs).map(|i| format!("r{i}")).collect();
    let prot_lfq = tmp("stream_prot_lfq.parquet");
    let prec_lfq = tmp("stream_prec_lfq.parquet");

    // Non-canonical column order: (quantity, run, [charge,] key), 3 chunks * 35 rows with
    // row_group_rows = 32 so reads cross multiple row groups.
    let mut pw = mumdia_io::table::TableWriter::new(&prot_lfq).with_row_group_rows(32);
    let mut qw = mumdia_io::table::TableWriter::new(&prec_lfq).with_row_group_rows(32);
    let prot_chunks: Vec<Vec<(&str, i32, Option<f64>)>> = vec![
        {
            let mut v = vec![
                ("PG1", 0, Some(10.0)),
                ("PG1", 0, Some(25.5)), // last-write-wins overwrite
                ("PG1", 1, Some(0.0)),
                ("PG1", 2, Some(-3.0)),
                ("PG1", -1, Some(999.0)),
                ("PG1", 3, Some(888.0)),
                ("UNPRINTED_PG_A", 0, Some(100.0)),
                ("UNPRINTED_PG_A", 1, Some(200.0)),
                ("UNPRINTED_PG_A", 2, Some(300.0)),
                ("PG2", 0, Some(50.0)),
            ];
            for i in 0..25i32 {
                v.push(("UNPRINTED_PG_B", i % 3, Some(i as f64 + 1.0)));
            }
            v
        },
        {
            let mut v = vec![
                ("PG2", 0, Some(f64::NAN)), // trailing NaN overwrites 50.0
                ("PG2", 1, Some(77.2)),
                ("PG2", 2, Some(12.3)),
                ("PG2", 2, None), // trailing null overwrites 12.3
            ];
            for i in 0..31i32 {
                v.push(("UNPRINTED_PG_C", i % 3, Some(i as f64)));
            }
            v
        },
        {
            let mut v = vec![
                ("PG1", 1, Some(0.0)),
                ("PG1", 1, Some(14.4)), // positive overwrites 0.0
                ("PG2", 1, Some(77.2)),
            ];
            for i in 0..32i32 {
                v.push(("UNPRINTED_PG_D", i % 3, None));
            }
            v
        },
    ];
    for chunk in &prot_chunks {
        pw.write_cols(vec![
            Col::OptF64("quantity".into(), chunk.iter().map(|r| r.2).collect()),
            Col::I32("run".into(), chunk.iter().map(|r| r.1).collect()),
            Col::Str(
                "protein_group".into(),
                chunk.iter().map(|r| r.0.to_string()).collect(),
            ),
        ])
        .unwrap();
    }
    pw.close().unwrap();

    type PrecLfqRow<'a> = (&'a str, i32, i32, Option<f64>);
    let prec_chunks: Vec<Vec<PrecLfqRow<'_>>> = vec![
        {
            let mut v = vec![
                ("PEPTIDEK", 2, 0, Some(11.0)),
                ("PEPTIDEK", 2, 0, Some(33.3)), // last-write-wins
                ("PEPTIDEK", 2, 1, Some(0.0)),
                ("PEPTIDEK", 2, 2, Some(-1.0)),
                ("PEPTIDEK", 2, -1, Some(500.0)),
                ("PEPTIDEK", 2, 3, Some(600.0)),
                ("PEPTIDEK", 3, 0, Some(44.4)),
                ("PEPTIDEK", 3, 1, Some(55.5)),
                ("SECONDK", 2, 0, Some(66.6)),
                ("SECONDK", 2, 1, None),
            ];
            for i in 0..25i32 {
                v.push(("UNPRINTED_PF_A", 2, i % 3, Some(i as f64 + 1.0)));
            }
            v
        },
        {
            let mut v = vec![
                ("SECONDK", 2, 0, Some(f64::NAN)), // trailing NaN overwrites 66.6
                ("SECONDK", 2, 2, Some(88.8)),
                ("SECONDK", 2, 2, None), // trailing null overwrites 88.8
                ("PEPTIDEK", 3, 2, Some(99.9)),
            ];
            for i in 0..31i32 {
                v.push(("UNPRINTED_PF_B", 3, i % 3, Some(i as f64)));
            }
            v
        },
        {
            let mut v = vec![
                ("PEPTIDEK", 2, 1, Some(19.1)), // positive overwrites 0.0
                ("PEPTIDEK", 3, 1, Some(55.5)),
                ("UNPRINTED_PF_C", 2, 0, Some(123.0)),
            ];
            for i in 0..32i32 {
                v.push(("UNPRINTED_PF_C", 2, i % 3, None));
            }
            v
        },
    ];
    for chunk in &prec_chunks {
        qw.write_cols(vec![
            Col::OptF64("quantity".into(), chunk.iter().map(|r| r.3).collect()),
            Col::I32("run".into(), chunk.iter().map(|r| r.2).collect()),
            Col::I32("charge".into(), chunk.iter().map(|r| r.1).collect()),
            Col::Str(
                "group".into(),
                chunk.iter().map(|r| r.0.to_string()).collect(),
            ),
        ])
        .unwrap();
    }
    qw.close().unwrap();

    // Direct comparison against naive full-table read.
    let mut pg_idx = HashMap::new();
    pg_idx.insert("PG1", 0usize);
    pg_idx.insert("PG2", 1usize);
    let got_prot = load_prot_lfq(&prot_lfq, &pg_idx, n_runs).unwrap();
    let mut want_prot = vec![f64::NAN; pg_idx.len() * n_runs];
    let pt = TableFile::open(&prot_lfq).unwrap();
    let (lg, lr, lq) = (
        pt.str("protein_group").unwrap(),
        pt.i32("run").unwrap(),
        pt.f64("quantity").unwrap(),
    );
    for i in 0..pt.nrows {
        if lr[i] >= 0 && (lr[i] as usize) < n_runs {
            if let Some(&id) = pg_idx.get(lg[i].as_str()) {
                want_prot[id * n_runs + lr[i] as usize] = lq[i];
            }
        }
    }
    for (g, w) in got_prot.iter().zip(&want_prot) {
        if w.is_nan() {
            assert!(g.is_nan(), "expected NaN, got {g}");
        } else {
            assert_eq!(g.to_bits(), w.to_bits());
        }
    }

    let mut prec_idx: HashMap<&str, ChargeSlots> = HashMap::new();
    let mut next_id = 0usize;
    for (pf, z) in [("PEPTIDEK", 2), ("PEPTIDEK", 3), ("SECONDK", 2)] {
        match prec_idx.entry(pf) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(ChargeSlots::One(z, next_id));
                next_id += 1;
            }
            std::collections::hash_map::Entry::Occupied(mut e) => {
                e.get_mut().get_or_insert(z, &mut next_id);
            }
        }
    }
    let got_prec = load_prec_lfq(&prec_lfq, &prec_idx, next_id, n_runs).unwrap();
    let mut want_prec = vec![f64::NAN; next_id * n_runs];
    let qt = TableFile::open(&prec_lfq).unwrap();
    let (qg, qz, qr, qq) = (
        qt.str("group").unwrap(),
        qt.i32("charge").unwrap(),
        qt.i32("run").unwrap(),
        qt.f64("quantity").unwrap(),
    );
    for i in 0..qt.nrows {
        if qr[i] >= 0 && (qr[i] as usize) < n_runs {
            if let Some(pos) = prec_idx.get(qg[i].as_str()).and_then(|s| s.get(qz[i])) {
                want_prec[pos * n_runs + qr[i] as usize] = qq[i];
            }
        }
    }
    for (g, w) in got_prec.iter().zip(&want_prec) {
        if w.is_nan() {
            assert!(g.is_nan(), "expected NaN, got {g}");
        } else {
            assert_eq!(g.to_bits(), w.to_bits());
        }
    }

    // End-to-end run_experiment check of proteins.tsv and precursors.tsv cells.
    let scored = tmp("stream_lfq_scored.parquet");
    write_table(
        &scored,
        vec![
            Col::Str(
                "peptidoform".into(),
                vec!["PEPTIDEK".into(), "PEPTIDEK".into(), "SECONDK".into()],
            ),
            Col::I32("charge".into(), vec![2, 3, 2]),
            Col::Str(
                "protein".into(),
                vec!["P1".into(), "P1".into(), "P2".into()],
            ),
            Col::Str("label".into(), vec!["target".into(); 3]),
            Col::F64("peptide_q_value".into(), vec![0.001, 1.0, 0.002]),
            Col::Str(
                "protein_group".into(),
                vec!["PG1".into(), "PG1".into(), "PG2".into()],
            ),
            Col::F64("pg_q_value".into(), vec![0.001, 1.0, 0.002]),
            Col::F64("precursor_q".into(), vec![0.001, 0.002, 0.003]),
            Col::U32("base_peptide_id".into(), vec![0, 0, 1]),
            Col::F64("score".into(), vec![10.0, 9.0, 8.0]),
            Col::U32("source".into(), vec![0, 1, 2]),
            Col::F64("run_psm_q".into(), vec![0.001, 0.002, 0.003]),
        ],
    )
    .unwrap();
    let out_pep = tmp("stream_lfq_peptides.tsv");
    let out_prot = tmp("stream_lfq_proteins.tsv");
    let out_prec = tmp("stream_lfq_precursors.tsv");
    run_experiment(
        ExperimentReportParams {
            scored: &scored,
            run_names: &names,
            peptide_quants: &[],
            protein_lfq: Some(&prot_lfq),
            precursor_lfq: Some(&prec_lfq),
            peptide_quants_normalised: &[],
            out_peptides: &out_pep,
            out_proteins: &out_prot,
            out_precursors: Some(&out_prec),
            q_threshold: 0.01,
            protein_annotations: None,
        },
        None,
    )
    .unwrap();

    let prot_text = std::fs::read_to_string(&out_prot).unwrap();
    let prot_rows: Vec<Vec<&str>> = prot_text
        .lines()
        .skip(1)
        .map(|l| l.split('\t').collect())
        .collect();
    assert_eq!(prot_rows.len(), 2);
    assert_eq!(
        (prot_rows[0][0], &prot_rows[0][3..6]),
        ("PG1", &["25.5", "14.4", ""][..])
    );
    assert_eq!(
        (prot_rows[1][0], &prot_rows[1][3..6]),
        ("PG2", &["", "77.2", ""][..])
    );

    let prec_text = std::fs::read_to_string(&out_prec).unwrap();
    let prec_rows: Vec<Vec<&str>> = prec_text
        .lines()
        .skip(1)
        .map(|l| l.split('\t').collect())
        .collect();
    assert_eq!(prec_rows.len(), 3);
    assert_eq!(
        (prec_rows[0][0], prec_rows[0][2], &prec_rows[0][11..14]),
        ("PEPTIDEK", "2", &["33.3", "19.1", ""][..])
    );
    assert_eq!(
        (prec_rows[1][0], prec_rows[1][2], &prec_rows[1][11..14]),
        ("PEPTIDEK", "3", &["44.4", "55.5", "99.9"][..])
    );
    assert_eq!(
        (prec_rows[2][0], prec_rows[2][2], &prec_rows[2][11..14]),
        ("SECONDK", "2", &["", "", ""][..])
    );
}

#[test]
fn localisation_lookup_and_experiment_peaks_prefilter_to_wanted_keys() {
    let loc = tmp("prefilter_loc.parquet");
    let xp = tmp("prefilter_loc_exp.parquet");

    let mut lw = mumdia_io::table::TableWriter::new(&loc).with_row_group_rows(32);
    type LocTestRow<'a> = (
        u32,
        String,
        i32,
        String,
        Option<i32>,
        bool,
        bool,
        Option<&'a str>,
        Option<&'a str>,
        Option<f64>,
    );
    let mut chunk0: Vec<LocTestRow<'_>> = vec![
        // Losing row before winner (peak 9 must be overwritten by peak 0).
        (
            0,
            "PEPS[Phospho]TIDEK".into(),
            2,
            "P1".into(),
            Some(9),
            false,
            false,
            Some("PEPS[Phospho]TIDEK"),
            Some("S4:0.4000;T5:0.6000"),
            Some(0.40),
        ),
        // Winning row (peak 0).
        (
            0,
            "PEPS[Phospho]TIDEK".into(),
            2,
            "P1".into(),
            Some(0),
            true,
            true,
            Some("PEPS[Phospho]TIDEK"),
            Some("S4:0.9500;T5:0.0500"),
            Some(0.95),
        ),
        // Equal-rank tie after winner (strict `>` keeps peak 0, localised = true).
        (
            0,
            "PEPS[Phospho]TIDEK".into(),
            2,
            "P1".into(),
            Some(8),
            false,
            false,
            Some("PEPS[Phospho]TIDEK"),
            Some("S4:0.9500;T5:0.0500"),
            Some(0.95),
        ),
        // precursor_q-only printable precursor (peak 0).
        (
            0,
            "PEPST[Phospho]IDEK".into(),
            2,
            "P1".into(),
            Some(0),
            false,
            true,
            Some("PEPS[Phospho]TIDEK"),
            Some("S4:0.9500;T5:0.0500"),
            Some(0.05),
        ),
        // Non-printable target peak representative (must be filtered out of lookup, kept in sites.tsv).
        (
            0,
            "AAS[Phospho]AADEK".into(),
            2,
            "P2".into(),
            Some(7),
            true,
            true,
            Some("AAS[Phospho]AADEK"),
            Some("S3:0.9800"),
            Some(0.98),
        ),
        // Null best_site_peptidoform row (skipped).
        (
            0,
            "AAAS[Phospho]DEK".into(),
            2,
            "P3".into(),
            Some(6),
            false,
            false,
            None,
            None,
            None,
        ),
    ];
    for i in 0..29usize {
        chunk0.push((
            0,
            format!(
                "{}S[Phospho]{}K",
                "A".repeat(1 + (i % 4)),
                "D".repeat(1 + (i / 4))
            ),
            2,
            "P9".into(),
            Some(100 + i as i32),
            false,
            false,
            Some("AS[Phospho]DK"),
            Some("S2:0.5000"),
            Some(0.50),
        ));
    }
    let mut chunk1 = Vec::new();
    for i in 29..64usize {
        chunk1.push((
            0u32,
            format!(
                "{}S[Phospho]{}K",
                "A".repeat(1 + (i % 4)),
                "D".repeat(1 + (i / 9))
            ),
            2i32,
            "P9".to_string(),
            Some(100 + i as i32),
            false,
            false,
            Some("AS[Phospho]DK"),
            Some("S2:0.5000"),
            Some(0.50),
        ));
    }
    for chunk in [&chunk0, &chunk1] {
        let n = chunk.len();
        lw.write_cols(vec![
            Col::U32("source".into(), chunk.iter().map(|r| r.0).collect()),
            Col::Str(
                "peptidoform".into(),
                chunk.iter().map(|r| r.1.clone()).collect(),
            ),
            Col::I32("charge".into(), chunk.iter().map(|r| r.2).collect()),
            Col::Str("label".into(), vec!["target".into(); n]),
            Col::Str(
                "protein".into(),
                chunk.iter().map(|r| r.3.clone()).collect(),
            ),
            Col::OptI32("isomer_peak_id".into(), chunk.iter().map(|r| r.4).collect()),
            Col::Bool(
                "is_peak_representative".into(),
                chunk.iter().map(|r| r.5).collect(),
            ),
            Col::Bool("localised".into(), chunk.iter().map(|r| r.6).collect()),
            Col::Str("localised_mod".into(), vec!["Phospho".into(); n]),
            Col::OptStr(
                "best_site_peptidoform".into(),
                chunk.iter().map(|r| r.7.map(str::to_string)).collect(),
            ),
            Col::OptStr(
                "site_probabilities".into(),
                chunk.iter().map(|r| r.8.map(str::to_string)).collect(),
            ),
            Col::OptF64("own_site_prob".into(), chunk.iter().map(|r| r.9).collect()),
            Col::OptF64("site_flr_model".into(), vec![Some(0.05); n]),
            Col::OptF64("site_flr_decoy".into(), vec![Some(0.04); n]),
        ])
        .unwrap();
    }
    lw.close().unwrap();

    let mut xw = mumdia_io::table::TableWriter::new(&xp).with_row_group_rows(32);
    let mut xrows: Vec<(String, bool, Option<&str>, Option<&str>)> = vec![
        (
            "0:0;1:3".into(),
            true,
            Some("PEPST[Phospho]IDEK"),
            Some("S4:0.1000;T5:0.9000"),
        ),
        (
            "0:7".into(),
            true,
            Some("AAS[Phospho]AADEK"),
            Some("S3:0.9900"),
        ),
        (
            "0:8".into(),
            false,
            Some("PEPS[Phospho]TIDEK"),
            Some("S4:0.5000;T5:0.5000"),
        ),
        (
            "0:9".into(),
            false,
            Some("PEPS[Phospho]TIDEK"),
            Some("S4:0.4000;T5:0.6000"),
        ),
    ];
    for i in 0..40usize {
        xrows.push((
            format!("0:{}", 100 + i),
            false,
            Some("AS[Phospho]DK"),
            Some("S2:0.5000"),
        ));
    }
    for chunk in xrows.chunks(35) {
        let n = chunk.len();
        xw.write_cols(vec![
            Col::Str("runs".into(), chunk.iter().map(|r| r.0.clone()).collect()),
            Col::Str("peptidoform".into(), vec!["PEPST[Phospho]IDEK".into(); n]),
            Col::I32("charge".into(), vec![2; n]),
            Col::Str("label".into(), vec!["target".into(); n]),
            Col::Str("protein".into(), vec!["P1".into(); n]),
            Col::Bool("localised".into(), chunk.iter().map(|r| r.1).collect()),
            Col::Str("localised_mod".into(), vec!["Phospho".into(); n]),
            Col::OptStr(
                "best_site_peptidoform".into(),
                chunk.iter().map(|r| r.2.map(str::to_string)).collect(),
            ),
            Col::OptStr(
                "site_probabilities".into(),
                chunk.iter().map(|r| r.3.map(str::to_string)).collect(),
            ),
            Col::OptF64("site_flr_model".into(), vec![Some(0.02); n]),
            Col::OptF64("site_flr_decoy".into(), vec![Some(0.03); n]),
            Col::U32("n_runs".into(), vec![2; n]),
        ])
        .unwrap();
    }
    xw.close().unwrap();

    let fasta = tmp("prefilter.fasta");
    std::fs::write(&fasta, ">P1\nAAPEPSTIDEKAA\n>P2\nAASAADEK\n").unwrap();
    let sites_path = tmp("prefilter_sites.tsv");
    let tables = vec![loc];
    let l = Localisation {
        tables: &tables,
        experiment: Some(&xp),
        fasta: Some(&fasta),
        out_sites: &sites_path,
    };

    // (a) SiteFilter keeps only wanted keys and matches unfiltered lookup on them.
    let mut wanted = SiteFilter::new();
    wanted.insert(0, "PEPS[Phospho]TIDEK", 2);
    wanted.insert(0, "PEPST[Phospho]IDEK", 2);
    let filtered = l.lookup(true, Some(&wanted)).unwrap();
    let full = l.lookup(true, None).unwrap();
    assert_eq!(filtered.index.len(), 2);
    for pf in ["PEPS[Phospho]TIDEK", "PEPST[Phospho]IDEK"] {
        assert!(filtered.index.contains_key(&(0, pf.to_string(), 2)));
        assert_eq!(filtered.cells(0, pf, 2), full.cells(0, pf, 2));
    }
    assert_eq!(filtered.cells(0, "AAS[Phospho]AADEK", 2), "\t\t\t\t\t\t");
    assert_eq!(
        filtered.cells(0, "PEPS[Phospho]TIDEK", 2),
        "\t0.9500\ttrue\tPEPS[Phospho]TIDEK\t0.1000\tfalse\tPEPST[Phospho]IDEK"
    );
    assert_eq!(
        filtered.cells(0, "PEPST[Phospho]IDEK", 2),
        "\t0.0500\tfalse\tPEPS[Phospho]TIDEK\t0.9000\ttrue\tPEPST[Phospho]IDEK"
    );

    // (b) experiment_peaks filters to wanted_peaks and handles empty wanted_peaks.
    let only_zero: HashSet<(u32, i32)> = [(0, 0)].into_iter().collect();
    let peaks = experiment_peaks(&xp, Some(&only_zero)).unwrap();
    assert_eq!(peaks.len(), 1);
    assert!(peaks.contains_key(&(0, 0)));
    let empty_peaks = experiment_peaks(&xp, Some(&HashSet::new())).unwrap();
    assert!(empty_peaks.is_empty());

    // (c) End-to-end run and run_experiment preserve precursor_q-only cells and all sites.
    let scored = tmp("prefilter_scored.parquet");
    write_table(
        &scored,
        vec![
            Col::Str(
                "peptidoform".into(),
                vec!["PEPS[Phospho]TIDEK".into(), "PEPST[Phospho]IDEK".into()],
            ),
            Col::I32("charge".into(), vec![2, 2]),
            Col::Str("protein".into(), vec!["P1".into(), "P1".into()]),
            Col::Str("label".into(), vec!["target".into(); 2]),
            Col::F64("peptide_q_value".into(), vec![0.001, 1.0]),
            Col::Str("protein_group".into(), vec!["PG1".into(), "PG1".into()]),
            Col::F64("pg_q_value".into(), vec![0.001, 1.0]),
            Col::F64("precursor_q".into(), vec![0.001, 0.002]),
            Col::U32("base_peptide_id".into(), vec![0, 0]),
            Col::F64("score".into(), vec![10.0, 9.0]),
            Col::U32("source".into(), vec![0, 0]),
            Col::F64("run_psm_q".into(), vec![0.001, 0.002]),
        ],
    )
    .unwrap();

    let dir = tmp("prefilter_e2e");
    std::fs::create_dir_all(&dir).unwrap();
    let f = |n: &str| format!("{dir}/{n}");
    run(
        ReportParams {
            scored: &scored,
            peptide_quant: None,
            protein_quant: None,
            out_peptides: &f("r_pep.tsv"),
            out_proteins: &f("r_prot.tsv"),
            out_precursors: Some(&f("r_prec.tsv")),
            q_threshold: 0.01,
            protein_annotations: None,
        },
        Some(&Localisation {
            tables: &tables,
            experiment: Some(&xp),
            fasta: Some(&fasta),
            out_sites: &f("r_sites.tsv"),
        }),
    )
    .unwrap();
    let names = vec!["r0".to_string()];
    run_experiment(
        ExperimentReportParams {
            scored: &scored,
            run_names: &names,
            peptide_quants: &[],
            protein_lfq: None,
            precursor_lfq: None,
            peptide_quants_normalised: &[],
            out_peptides: &f("e_pep.tsv"),
            out_proteins: &f("e_prot.tsv"),
            out_precursors: Some(&f("e_prec.tsv")),
            q_threshold: 0.01,
            protein_annotations: None,
        },
        Some(&Localisation {
            tables: &tables,
            experiment: Some(&xp),
            fasta: Some(&fasta),
            out_sites: &f("e_sites.tsv"),
        }),
    )
    .unwrap();

    for (prec_file, sites_file) in [("r_prec.tsv", "r_sites.tsv"), ("e_prec.tsv", "e_sites.tsv")] {
        let prec_text = std::fs::read_to_string(f(prec_file)).unwrap();
        let isomer_line = prec_text
            .lines()
            .find(|l| l.starts_with("PEPST[Phospho]IDEK\t"))
            .unwrap();
        assert!(
            isomer_line.contains(
                "\t0.0500\tfalse\tPEPS[Phospho]TIDEK\t0.9000\ttrue\tPEPST[Phospho]IDEK\t"
            ),
            "{prec_file}: {isomer_line}"
        );
        let sites_text = std::fs::read_to_string(f(sites_file)).unwrap();
        assert!(
            sites_text
                .lines()
                .any(|l| l.starts_with("P1\t6\tS\tPhospho\t")),
            "{sites_file}: {sites_text}"
        );
        assert!(
            sites_text
                .lines()
                .any(|l| l.starts_with("P2\t3\tS\tPhospho\t")),
            "{sites_file}: non-printable precursor site must stay in sites.tsv: {sites_text}"
        );
    }
}

#[test]
fn flat_quant_first_pass_and_recipe_matrices_match_legacy_and_cover_edge_cases() {
    // 1. FirstPassGrid across byte and u64 boundaries: all 3 states and all 6 OR transitions.
    for &n_runs in &[0usize, 1, 4, 5, 64, 65, 70] {
        let mut g = FirstPassGrid::new(3, n_runs);
        for key in 0..3 {
            for r in 0..n_runs {
                assert_eq!(g.get(key, r), None);
            }
        }
        if n_runs > 0 {
            let mut test_runs: Vec<usize> = [0, 1, 3, 4, 63, 64, n_runs - 1]
                .into_iter()
                .filter(|&r| r < n_runs)
                .collect();
            test_runs.sort_unstable();
            test_runs.dedup();
            for &r in &test_runs {
                // None -> false -> false -> true -> false -> true
                g.record(0, r, false);
                assert_eq!(g.get(0, r), Some(false), "n_runs={n_runs} r={r}");
                g.record(0, r, false);
                assert_eq!(g.get(0, r), Some(false), "n_runs={n_runs} r={r}");
                g.record(0, r, true);
                assert_eq!(g.get(0, r), Some(true), "n_runs={n_runs} r={r}");
                g.record(0, r, false);
                assert_eq!(g.get(0, r), Some(true), "n_runs={n_runs} r={r}");
                g.record(0, r, true);
                assert_eq!(g.get(0, r), Some(true), "n_runs={n_runs} r={r}");
                // None -> true directly; key 2 stays None untouched.
                g.record(1, r, true);
                assert_eq!(g.get(1, r), Some(true), "n_runs={n_runs} r={r}");
                assert_eq!(g.get(2, r), None, "n_runs={n_runs} r={r}");
            }
        }
    }

    // 2. update_largest_quantity matches largest_quantities bit-for-bit on every edge sequence.
    let seqs: &[&[f64]] = &[
        &[5000.0, f64::NAN],
        &[f64::NAN, 20.0, 70.0, 30.0],
        &[0.0],
        &[f64::NAN],
        &[f64::NAN, 0.0],
        &[8.0, f64::INFINITY],
        &[10.0, 20.0],
        &[0.0, f64::NAN],
        &[-0.0],
        &[f64::NAN, -5.0],
        &[0.0, -0.0],
    ];
    for seq in seqs {
        let map = largest_quantities(seq.iter().map(|&v| (0u32, v)));
        let want = map.get(&0).copied().unwrap_or(f64::NAN);
        let mut got = f64::NAN;
        for &v in *seq {
            update_largest_quantity(&mut got, v);
        }
        if got.is_nan() && want.is_nan() {
            continue;
        }
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "seq={seq:?}: got={got:?} want={want:?}"
        );
    }

    // 3. End-to-end run_experiment with multi-row-group non-canonical columns, duplicates,
    //    first_pass_id, peptide_quant_normalised, protein_lfq, precursor_lfq, and a
    //    non-printable target site precursor quantified in peptide_quant.parquet.
    let scored = tmp("r2_scored.parquet");
    write_table(
        &scored,
        vec![
            Col::Str(
                "peptidoform".into(),
                vec![
                    "PEPTIDEK".into(),
                    "PEPTIDEK".into(),
                    "AAMS[Phospho]TIDEK".into(),
                    "AANS[Phospho]ADEK".into(),
                ],
            ),
            Col::I32("charge".into(), vec![2, 2, 2, 2]),
            Col::Str(
                "protein".into(),
                vec!["P1".into(), "P1".into(), "P1".into(), "P2".into()],
            ),
            Col::Str("label".into(), vec!["target".into(); 4]),
            Col::F64("peptide_q_value".into(), vec![0.001, 1.0, 0.5, 0.8]),
            Col::Str(
                "protein_group".into(),
                vec!["PG1".into(), "PG1".into(), "PG1".into(), "PG2".into()],
            ),
            Col::F64("pg_q_value".into(), vec![0.002, 1.0, 0.5, 0.8]),
            Col::F64("precursor_q".into(), vec![0.001, 1.0, 0.003, 0.8]),
            Col::U32("base_peptide_id".into(), vec![0, 0, 1, 2]),
            Col::F64("score".into(), vec![5.0, 4.0, 3.0, 2.0]),
            Col::U32("source".into(), vec![0, 1, 1, 0]),
            Col::F64("run_psm_q".into(), vec![0.001, 0.004, 0.003, 0.8]),
        ],
    )
    .unwrap();

    // Multi-row-group peptide_quant with non-canonical column order (quantity, first_pass_id,
    // charge, peptidoform) and duplicate rows.
    let write_pq = |path: &str, rows: &[(&str, i32, Option<f64>, bool)]| {
        let mut w = mumdia_io::table::TableWriter::new(path).with_row_group_rows(2);
        for chunk in rows.chunks(2) {
            w.write_cols(vec![
                Col::OptF64("quantity".into(), chunk.iter().map(|r| r.2).collect()),
                Col::Bool("first_pass_id".into(), chunk.iter().map(|r| r.3).collect()),
                Col::I32("charge".into(), chunk.iter().map(|r| r.1).collect()),
                Col::Str(
                    "peptidoform".into(),
                    chunk.iter().map(|r| r.0.to_string()).collect(),
                ),
            ])
            .unwrap();
        }
        w.close().unwrap();
    };
    let qa = tmp("r2_qa.parquet");
    write_pq(
        &qa,
        &[
            ("PEPTIDEK", 2, Some(100.0), false),
            ("PEPTIDEK", 2, Some(f64::NAN), true), // keeps 100.0, ORs first_pass -> true
            ("PEPTIDEK", 2, Some(250.0), false),   // upgrades qty -> 250.0, stays true
            ("AANS[Phospho]ADEK", 2, Some(777.0), false), // non-printable site precursor
            ("UNRELATEDK", 2, Some(999.0), true),
        ],
    );
    let qb = tmp("r2_qb.parquet");
    write_pq(
        &qb,
        &[
            ("PEPTIDEK", 2, Some(0.0), false),
            ("AAMS[Phospho]TIDEK", 2, Some(333.0), false),
            ("AANS[Phospho]ADEK", 2, Some(888.0), true),
        ],
    );

    let write_norm = |path: &str, rows: &[(&str, i32, Option<f64>)]| {
        let mut w = mumdia_io::table::TableWriter::new(path).with_row_group_rows(2);
        for chunk in rows.chunks(2) {
            w.write_cols(vec![
                Col::OptF64(
                    "quantity_normalised".into(),
                    chunk.iter().map(|r| r.2).collect(),
                ),
                Col::Str(
                    "peptidoform".into(),
                    chunk.iter().map(|r| r.0.to_string()).collect(),
                ),
                Col::I32("charge".into(), chunk.iter().map(|r| r.1).collect()),
            ])
            .unwrap();
        }
        w.close().unwrap();
    };
    let na = tmp("r2_na.parquet");
    write_norm(
        &na,
        &[
            ("PEPTIDEK", 2, Some(240.0)),
            ("PEPTIDEK", 2, None), // trailing null must not clobber 240.0
            ("AAMS[Phospho]TIDEK", 2, Some(0.0)),
        ],
    );
    let nb = tmp("r2_nb.parquet");
    write_norm(
        &nb,
        &[
            ("PEPTIDEK", 2, Some(-1.0)),
            ("AAMS[Phospho]TIDEK", 2, Some(320.0)),
        ],
    );

    let prot_lfq = tmp("r2_prot_lfq.parquet");
    write_table(
        &prot_lfq,
        vec![
            Col::Str("protein_group".into(), vec!["PG1".into(), "PG1".into()]),
            Col::I32("run".into(), vec![0, 1]),
            Col::F64("quantity".into(), vec![500.0, 600.0]),
        ],
    )
    .unwrap();
    let prec_lfq = tmp("r2_prec_lfq.parquet");
    write_table(
        &prec_lfq,
        vec![
            Col::Str(
                "group".into(),
                vec![
                    "PEPTIDEK".into(),
                    "PEPTIDEK".into(),
                    "AAMS[Phospho]TIDEK".into(),
                ],
            ),
            Col::I32("charge".into(), vec![2, 2, 2]),
            Col::I32("run".into(), vec![0, 1, 1]),
            Col::F64("quantity".into(), vec![250.0, 0.0, 333.0]),
        ],
    )
    .unwrap();

    let loc_tab = tmp("r2_loc.parquet");
    write_table(
        &loc_tab,
        vec![
            Col::U32("source".into(), vec![0]),
            Col::Str("peptidoform".into(), vec!["AANS[Phospho]ADEK".into()]),
            Col::I32("charge".into(), vec![2]),
            Col::Str("label".into(), vec!["target".into()]),
            Col::Str("protein".into(), vec!["P2".into()]),
            Col::Bool("is_peak_representative".into(), vec![true]),
            Col::Bool("localised".into(), vec![true]),
            Col::Str("localised_mod".into(), vec!["Phospho".into()]),
            Col::OptStr(
                "best_site_peptidoform".into(),
                vec![Some("AANS[Phospho]ADEK".into())],
            ),
            Col::OptStr("site_probabilities".into(), vec![Some("S4:0.9800".into())]),
            Col::OptF64("own_site_prob".into(), vec![Some(0.98)]),
            Col::OptF64("site_flr_model".into(), vec![Some(0.01)]),
            Col::OptF64("site_flr_decoy".into(), vec![Some(0.01)]),
        ],
    )
    .unwrap();
    let fasta = tmp("r2.fasta");
    std::fs::write(&fasta, ">P2\nGGAANSADEKGG\n").unwrap();

    let names = vec!["a".to_string(), "b".to_string()];
    let quants = [qa.clone(), qb.clone()];
    let norms = [na.clone(), nb.clone()];
    let loc_tables = vec![loc_tab];
    let dir = tmp("r2_out");
    std::fs::create_dir_all(&dir).unwrap();
    let f = |n: &str| format!("{dir}/{n}");

    run_experiment(
        ExperimentReportParams {
            scored: &scored,
            run_names: &names,
            peptide_quants: &quants,
            protein_lfq: Some(&prot_lfq),
            precursor_lfq: Some(&prec_lfq),
            peptide_quants_normalised: &norms,
            out_peptides: &f("pep.tsv"),
            out_proteins: &f("prot.tsv"),
            out_precursors: Some(&f("prec.tsv")),
            q_threshold: 0.01,
            protein_annotations: None,
        },
        Some(&Localisation {
            tables: &loc_tables,
            experiment: None,
            fasta: Some(&fasta),
            out_sites: &f("sites.tsv"),
        }),
    )
    .unwrap();

    let pep_text = std::fs::read_to_string(f("pep.tsv")).unwrap();
    let pep_lines: Vec<&str> = pep_text.lines().collect();
    assert_eq!(pep_lines.len(), 2, "{pep_text}");
    assert!(
        pep_lines[0].contains("\tquantity_a\tquantity_b\tfirst_pass_a\tfirst_pass_b\t"),
        "{pep_text}"
    );
    let p0: Vec<&str> = pep_lines[1].split('\t').collect();
    assert_eq!(
        (p0[0], p0[6], p0[7], p0[8], p0[9], p0[10]),
        ("PEPTIDEK", "2", "250.0", "0.0", "true", "false"),
        "{pep_text}"
    );

    let prec_text = std::fs::read_to_string(f("prec.tsv")).unwrap();
    let prec_lines: Vec<&str> = prec_text.lines().collect();
    assert_eq!(prec_lines.len(), 3, "{prec_text}");
    assert!(
        prec_lines[0].contains(
            "\tquantity_a\tquantity_b\tnormalised_a\tnormalised_b\trecipe_a\trecipe_b\tfirst_pass_a\tfirst_pass_b\t"
        ),
        "{prec_text}"
    );
    assert!(
        prec_lines[1].contains("\t250.0\t0.0\t250.0\t\t240.0\t\ttrue\tfalse\t"),
        "{prec_text}"
    );
    assert!(
        prec_lines[2].contains("\t\t333.0\t\t333.0\t\t320.0\t\tfalse\t"),
        "{prec_text}"
    );

    // Non-printable target site precursor MUST receive its exact per-run quantities in sites.tsv.
    let sites_text = std::fs::read_to_string(f("sites.tsv")).unwrap();
    let site_line = sites_text
        .lines()
        .find(|l| l.starts_with("P2\t6\tS\tPhospho\t"))
        .unwrap_or_else(|| panic!("missing non-printable site row:\n{sites_text}"));
    assert!(
        site_line.ends_with("\tAANS[Phospho]ADEK\t2\t777.0\t888.0"),
        "site row lost per-run quantities: {site_line}"
    );

    // 4. Empty-pass (q_threshold = 0.0, n_pep_keys == 0) still emits all column headers.
    run_experiment(
        ExperimentReportParams {
            scored: &scored,
            run_names: &names,
            peptide_quants: &quants,
            protein_lfq: Some(&prot_lfq),
            precursor_lfq: Some(&prec_lfq),
            peptide_quants_normalised: &norms,
            out_peptides: &f("empty_pep.tsv"),
            out_proteins: &f("empty_prot.tsv"),
            out_precursors: Some(&f("empty_prec.tsv")),
            q_threshold: 0.0,
            protein_annotations: None,
        },
        None,
    )
    .unwrap();
    let empty_pep = std::fs::read_to_string(f("empty_pep.tsv")).unwrap();
    assert!(
        empty_pep
            .lines()
            .next()
            .unwrap()
            .contains("\tquantity_a\tquantity_b\tfirst_pass_a\tfirst_pass_b\t"),
        "{empty_pep}"
    );
    let empty_prec = std::fs::read_to_string(f("empty_prec.tsv")).unwrap();
    assert!(
        empty_prec.lines().next().unwrap().contains(
            "\tquantity_a\tquantity_b\tnormalised_a\tnormalised_b\trecipe_a\trecipe_b\tfirst_pass_a\tfirst_pass_b\t"
        ),
        "{empty_prec}"
    );

    // 5a. Malformed first_pass_id (Int32) fails loudly naming `first_pass_id`.
    let bad_q = tmp("r2_bad_fp.parquet");
    write_table(
        &bad_q,
        vec![
            Col::Str("peptidoform".into(), vec!["PEPTIDEK".into()]),
            Col::I32("charge".into(), vec![2]),
            Col::F64("quantity".into(), vec![100.0]),
            Col::I32("first_pass_id".into(), vec![1]),
        ],
    )
    .unwrap();
    let bad_err = run_experiment(
        ExperimentReportParams {
            scored: &scored,
            run_names: &names,
            peptide_quants: &[bad_q.clone(), bad_q],
            protein_lfq: None,
            precursor_lfq: None,
            peptide_quants_normalised: &[],
            out_peptides: &f("bad_pep.tsv"),
            out_proteins: &f("bad_prot.tsv"),
            out_precursors: None,
            q_threshold: 0.01,
            protein_annotations: None,
        },
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(
        bad_err.contains("first_pass_id"),
        "expected error naming first_pass_id, got: {bad_err}"
    );

    // 5b. Mixed presence (run 0 flagged, run 1 unflagged) omits first_pass_<run> columns cleanly.
    let unflagged_b = tmp("r2_unflagged_b.parquet");
    write_table(
        &unflagged_b,
        vec![
            Col::Str("peptidoform".into(), vec!["PEPTIDEK".into()]),
            Col::I32("charge".into(), vec![2]),
            Col::F64("quantity".into(), vec![120.0]),
        ],
    )
    .unwrap();
    run_experiment(
        ExperimentReportParams {
            scored: &scored,
            run_names: &names,
            peptide_quants: &[qa, unflagged_b],
            protein_lfq: None,
            precursor_lfq: None,
            peptide_quants_normalised: &[],
            out_peptides: &f("mixed_pep.tsv"),
            out_proteins: &f("mixed_prot.tsv"),
            out_precursors: None,
            q_threshold: 0.01,
            protein_annotations: None,
        },
        None,
    )
    .unwrap();
    let mixed_pep = std::fs::read_to_string(f("mixed_pep.tsv")).unwrap();
    assert!(
        !mixed_pep.lines().next().unwrap().contains("first_pass_"),
        "{mixed_pep}"
    );
}

#[test]
fn consolidated_passes_match_legacy_bytes_and_preserve_errors() {
    use arrow::array::{DictionaryArray, Int32Array};
    use arrow::datatypes::Int32Type;
    use std::sync::Arc;

    // 1. Parity across `run` and `run_experiment` (with/without precursors, MBR, apex_rt, q_threshold).
    let scored = tmp("r5_scored.parquet");
    let rows_n = 12usize;
    let mut labels = Vec::with_capacity(rows_n);
    let mut pfs = Vec::with_capacity(rows_n);
    let mut chs = Vec::with_capacity(rows_n);
    let mut prots = Vec::with_capacity(rows_n);
    let mut pgs = Vec::with_capacity(rows_n);
    let mut pep_qs = Vec::with_capacity(rows_n);
    let mut pg_qs = Vec::with_capacity(rows_n);
    let mut prec_qs = Vec::with_capacity(rows_n);
    let mut run_qs = Vec::with_capacity(rows_n);
    let mut scores = Vec::with_capacity(rows_n);
    let mut sources = Vec::with_capacity(rows_n);
    let mut bases = Vec::with_capacity(rows_n);
    let mut tr = Vec::with_capacity(rows_n);
    let mut tr_q = Vec::with_capacity(rows_n);
    let mut apex_rt = Vec::with_capacity(rows_n);
    for i in 0..rows_n {
        labels.push(if i == 11 { "decoy" } else { "target" }.to_string());
        pfs.push(format!("PEP{i}K"));
        chs.push(2 + (i % 2) as i32);
        prots.push(format!("P{i}"));
        pgs.push(if i == 9 {
            String::new()
        } else {
            format!("PG{}", i % 4)
        });
        // Non-printable winning row (i == 5) contributes GroupQ for printable precursor i == 6.
        pep_qs.push(match i {
            0 => 0.005,
            5 => 0.002,
            8 => f64::NAN,
            _ => 1.0,
        });
        pg_qs.push(match i {
            0 => 0.004,
            5 => 0.003,
            8 => f64::NAN,
            _ => 1.0,
        });
        prec_qs.push(match i {
            0 | 6 => 0.006,
            _ => 0.5,
        });
        run_qs.push(if i % 3 == 0 { 0.005 } else { 0.2 });
        scores.push(10.0 + i as f64);
        sources.push((i % 2) as u32);
        bases.push(if i == 5 || i == 6 { 42 } else { i as u32 });
        tr.push(i == 2);
        tr_q.push(if i == 2 { None } else { Some(0.02) });
        apex_rt.push(if i == 6 { None } else { Some(100.0 + i as f64) });
    }
    write_table(
        &scored,
        vec![
            Col::Str("label".into(), labels),
            Col::Str("peptidoform".into(), pfs),
            Col::I32("charge".into(), chs),
            Col::Str("protein".into(), prots),
            Col::Str("protein_group".into(), pgs),
            Col::F64("peptide_q_value".into(), pep_qs),
            Col::F64("pg_q_value".into(), pg_qs),
            Col::F64("precursor_q".into(), prec_qs),
            Col::F64("run_psm_q".into(), run_qs),
            Col::F64("score".into(), scores),
            Col::U32("source".into(), sources),
            Col::U32("base_peptide_id".into(), bases),
            Col::Bool("is_transferred".into(), tr),
            Col::OptF64("transfer_q".into(), tr_q),
            Col::OptF64("apex_rt".into(), apex_rt),
        ],
    )
    .unwrap();
    for q_thr in [0.0, 0.01, 1.0] {
        let lp = tmp("r5_leg_p.tsv");
        let lg = tmp("r5_leg_g.tsv");
        let np = tmp("r5_new_p.tsv");
        let ng = tmp("r5_new_g.tsv");
        let npr = tmp("r5_new_prec.tsv");
        let (lc_p, lc_g) = legacy_run(ReportParams {
            scored: &scored,
            peptide_quant: None,
            protein_quant: None,
            out_peptides: &lp,
            out_proteins: &lg,
            out_precursors: None,
            q_threshold: q_thr,
            protein_annotations: None,
        })
        .unwrap();
        let rc = run(
            ReportParams {
                scored: &scored,
                peptide_quant: None,
                protein_quant: None,
                out_peptides: &np,
                out_proteins: &ng,
                out_precursors: Some(&npr),
                q_threshold: q_thr,
                protein_annotations: None,
            },
            None,
        )
        .unwrap();
        let with_empty_ann = |p: &str| -> String {
            let text = std::fs::read_to_string(p).unwrap();
            let mut out = String::with_capacity(text.len() + 64);
            for (i, line) in text.lines().enumerate() {
                out.push_str(line);
                out.push_str(if i == 0 {
                    crate::protein_annotations::TSV_HEADER
                } else {
                    "\t\t\t"
                });
                out.push('\n');
            }
            out
        };
        assert_eq!((rc.peptide_rows, rc.protein_groups), (lc_p, lc_g));
        assert_eq!(std::fs::read_to_string(&np).unwrap(), with_empty_ann(&lp));
        assert_eq!(std::fs::read_to_string(&ng).unwrap(), with_empty_ann(&lg));
        let prec_tsv = std::fs::read_to_string(&npr).unwrap();
        if q_thr >= 0.01 {
            // Row 6 (base 42) must inherit winning peptide_q 0.002 from row 5, and NULL apex_rt -> "".
            let line6 = prec_tsv
                .lines()
                .find(|l| l.starts_with("PEP6K\t"))
                .expect("PEP6K row");
            let fields: Vec<&str> = line6.split('\t').collect();
            assert_eq!(fields[7], "0.002000");
            assert_eq!(fields[10], "");
        }

        let rnames = vec!["r0".to_string(), "r1".to_string()];
        let elp = tmp("r5_exp_leg_p.tsv");
        let elg = tmp("r5_exp_leg_g.tsv");
        let enp = tmp("r5_exp_new_p.tsv");
        let eng = tmp("r5_exp_new_g.tsv");
        let enpr = tmp("r5_exp_new_prec.tsv");
        let (elc_p, elc_g) = legacy_run_experiment(ExperimentReportParams {
            scored: &scored,
            run_names: &rnames,
            peptide_quants: &[],
            protein_lfq: None,
            precursor_lfq: None,
            peptide_quants_normalised: &[],
            out_peptides: &elp,
            out_proteins: &elg,
            out_precursors: None,
            q_threshold: q_thr,
            protein_annotations: None,
        })
        .unwrap();
        let erc = run_experiment(
            ExperimentReportParams {
                scored: &scored,
                run_names: &rnames,
                peptide_quants: &[],
                protein_lfq: None,
                precursor_lfq: None,
                peptide_quants_normalised: &[],
                out_peptides: &enp,
                out_proteins: &eng,
                out_precursors: Some(&enpr),
                q_threshold: q_thr,
                protein_annotations: None,
            },
            None,
        )
        .unwrap();
        assert_eq!((erc.peptide_rows, erc.protein_groups), (elc_p, elc_g));
        assert_eq!(std::fs::read_to_string(&enp).unwrap(), with_empty_ann(&elp));
        assert_eq!(std::fs::read_to_string(&eng).unwrap(), with_empty_ann(&elg));
    }

    // 2. Zero-row table with malformed `is_transferred` and `transfer_q` still fails with exact context.
    let bad_tr = tmp("r5_bad_tr.parquet");
    write_table(
        &bad_tr,
        vec![
            Col::Str("label".into(), vec![]),
            Col::Str("peptidoform".into(), vec![]),
            Col::I32("charge".into(), vec![]),
            Col::Str("protein".into(), vec![]),
            Col::Str("protein_group".into(), vec![]),
            Col::F64("peptide_q_value".into(), vec![]),
            Col::F64("pg_q_value".into(), vec![]),
            Col::F64("score".into(), vec![]),
            Col::I32("is_transferred".into(), vec![]),
        ],
    )
    .unwrap();
    let e = run(
        ReportParams {
            scored: &bad_tr,
            peptide_quant: None,
            protein_quant: None,
            out_peptides: &tmp("x1.tsv"),
            out_proteins: &tmp("x2.tsv"),
            out_precursors: None,
            q_threshold: 0.01,
            protein_annotations: None,
        },
        None,
    )
    .unwrap_err();
    assert!(
        format!("{e:#}").contains("`is_transferred` is present but not a boolean column"),
        "{e:#}"
    );

    let bad_tq = tmp("r5_bad_tq.parquet");
    write_table(
        &bad_tq,
        vec![
            Col::Str("label".into(), vec![]),
            Col::Str("peptidoform".into(), vec![]),
            Col::I32("charge".into(), vec![]),
            Col::Str("protein".into(), vec![]),
            Col::Str("protein_group".into(), vec![]),
            Col::F64("peptide_q_value".into(), vec![]),
            Col::F64("pg_q_value".into(), vec![]),
            Col::F64("score".into(), vec![]),
            Col::Str("transfer_q".into(), vec![]),
        ],
    )
    .unwrap();
    let e = run(
        ReportParams {
            scored: &bad_tq,
            peptide_quant: None,
            protein_quant: None,
            out_peptides: &tmp("x3.tsv"),
            out_proteins: &tmp("x4.tsv"),
            out_precursors: None,
            q_threshold: 0.01,
            protein_annotations: None,
        },
        None,
    )
    .unwrap_err();
    assert!(
        format!("{e:#}").contains("`transfer_q` is present but not a float column"),
        "{e:#}"
    );

    // 3. Nullable required column with NULL on a NON-printable row must fall back and reject NULL.
    let null_unprinted = tmp("r5_null_unprinted.parquet");
    write_table(
        &null_unprinted,
        vec![
            Col::Str("label".into(), vec!["target".into(), "target".into()]),
            Col::OptStr("peptidoform".into(), vec![Some("OKK".into()), None]),
            Col::I32("charge".into(), vec![2, 2]),
            Col::Str("protein".into(), vec!["P1".into(), "P2".into()]),
            Col::Str("protein_group".into(), vec!["PG1".into(), "PG2".into()]),
            Col::F64("peptide_q_value".into(), vec![0.001, 0.9]),
            Col::F64("pg_q_value".into(), vec![0.001, 0.9]),
            Col::F64("score".into(), vec![5.0, 1.0]),
        ],
    )
    .unwrap();
    let e = run(
        ReportParams {
            scored: &null_unprinted,
            peptide_quant: None,
            protein_quant: None,
            out_peptides: &tmp("x5.tsv"),
            out_proteins: &tmp("x6.tsv"),
            out_precursors: None,
            q_threshold: 0.01,
            protein_annotations: None,
        },
        None,
    )
    .unwrap_err();
    let msg = format!("{e:#}");
    assert!(
        msg.contains("peptidoform") && msg.contains("row 1"),
        "{msg}"
    );

    // 4. `source >= n_runs` on accepted target row still errors with exact message and row offset.
    let e = run_experiment(
        ExperimentReportParams {
            scored: &scored,
            run_names: &["only_one".to_string()],
            peptide_quants: &[],
            protein_lfq: None,
            precursor_lfq: None,
            peptide_quants_normalised: &[],
            out_peptides: &tmp("x7.tsv"),
            out_proteins: &tmp("x8.tsv"),
            out_precursors: None,
            q_threshold: 0.01,
            protein_annotations: None,
        },
        None,
    )
    .unwrap_err();
    let msg = format!("{e:#}");
    assert!(
        msg.contains("has source 1 but only 1 run names were given"),
        "{msg}"
    );

    // 5. `resolve_str_eq_batch` rejects both null dictionary keys and null dictionary values.
    let mut out = Vec::new();
    let mut memo = Vec::new();
    let null_key_dict: arrow::array::ArrayRef = Arc::new(
        DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![Some(0), None]),
            Arc::new(StringArray::from(vec!["target"])),
        )
        .unwrap(),
    );
    let e = resolve_str_eq_batch(
        &null_key_dict,
        "target",
        "label",
        "f.parquet",
        10,
        &mut out,
        &mut memo,
    )
    .unwrap_err();
    assert!(format!("{e:#}").contains("row 11"), "{e:#}");

    let null_val_dict: arrow::array::ArrayRef = Arc::new(
        DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![Some(0), Some(1)]),
            Arc::new(StringArray::from(vec![Some("decoy"), None])),
        )
        .unwrap(),
    );
    let e = resolve_str_eq_batch(
        &null_val_dict,
        "target",
        "label",
        "f.parquet",
        20,
        &mut out,
        &mut memo,
    )
    .unwrap_err();
    assert!(format!("{e:#}").contains("row 21"), "{e:#}");
}

#[test]
fn report_memoized_annotations_match_direct_with_large_shared_groups() {
    let ann_path = tmp("pa_memo.parquet");
    let mut prots = Vec::new();
    let mut ids = Vec::new();
    let mut names = Vec::new();
    let mut genes = Vec::new();
    for i in 0..50 {
        prots.push(format!("P{i:02}"));
        ids.push(format!("ACC{i:02}"));
        names.push(format!("NM{i:02}"));
        genes.push(format!("GN{i:02}"));
    }
    write_table(
        &ann_path,
        vec![
            Col::Str("protein".into(), prots),
            Col::Str("protein_ids".into(), ids),
            Col::Str("protein_names".into(), names),
            Col::Str("genes".into(), genes),
        ],
    )
    .unwrap();
    let shared_group = (0..50)
        .map(|i| format!("P{i:02}"))
        .collect::<Vec<_>>()
        .join(";");
    let scored = tmp("pa_memo_scored.parquet");
    write_table(
        &scored,
        vec![
            Col::Str("label".into(), vec!["target".into(); 4]),
            Col::Str(
                "peptidoform".into(),
                vec!["AAK".into(), "BBK".into(), "CCK".into(), "DDK".into()],
            ),
            Col::I32("charge".into(), vec![2, 2, 2, 2]),
            Col::Str("protein".into(), vec![shared_group.clone(); 4]),
            Col::Str("protein_group".into(), vec![shared_group.clone(); 4]),
            Col::F64("peptide_q_value".into(), vec![0.001, 0.002, 0.003, 0.004]),
            Col::F64("pg_q_value".into(), vec![0.001, 1.0, 1.0, 1.0]),
            Col::F64("precursor_q".into(), vec![0.001, 0.002, 0.003, 0.004]),
            Col::F64("run_psm_q".into(), vec![0.001; 4]),
            Col::F64("score".into(), vec![10.0; 4]),
            Col::U32("source".into(), vec![0, 0, 1, 1]),
            Col::U32("base_peptide_id".into(), vec![0, 1, 2, 3]),
        ],
    )
    .unwrap();
    let ann = ProteinAnnotations::load(&ann_path).unwrap();
    let want_tail = ann.cells(&shared_group);
    let op = tmp("pa_p.tsv");
    let og = tmp("pa_g.tsv");
    let opr = tmp("pa_pr.tsv");
    run_experiment(
        ExperimentReportParams {
            scored: &scored,
            run_names: &["r0".to_string(), "r1".to_string()],
            peptide_quants: &[],
            protein_lfq: None,
            precursor_lfq: None,
            peptide_quants_normalised: &[],
            out_peptides: &op,
            out_proteins: &og,
            out_precursors: Some(&opr),
            q_threshold: 0.01,
            protein_annotations: Some(&ann_path),
        },
        None,
    )
    .unwrap();
    for path in [&op, &og, &opr] {
        let text = std::fs::read_to_string(path).unwrap();
        for line in text.lines().skip(1) {
            assert!(line.ends_with(&want_tail), "{path}: {line}");
        }
    }
}

#[test]
fn collect_sites_streaming_matches_reference_for_repeats_missed_cleavage_ties_and_fasta_edges() {
    // 1. Duplicate slot label: last value wins, matching HashMap::from_iter.
    let mut slot_buf = Vec::new();
    slot_probabilities_into("S2:0.3;S2:0.9", 5, &mut slot_buf);
    assert_eq!(slot_prob_get(&slot_buf, 1), Some(0.9));

    // 2. Missed-cleavage collapse with equal prob: earlier row wins and sources union.
    let loc0 = tmp("r6_loc0.parquet");
    let loc1 = tmp("r6_loc1.parquet");
    write_table(
        &loc0,
        vec![
            Col::U32("source".into(), vec![0]),
            Col::Str("peptidoform".into(), vec!["KPEPTIDES[Phospho]R".into()]),
            Col::I32("charge".into(), vec![2]),
            Col::Str("label".into(), vec!["target".into()]),
            Col::Str("protein".into(), vec!["P1".into()]),
            Col::Bool("is_peak_representative".into(), vec![true]),
            Col::Bool("localised".into(), vec![true]),
            Col::Str("localised_mod".into(), vec!["Phospho".into()]),
            Col::OptStr(
                "best_site_peptidoform".into(),
                vec![Some("KPEPTIDES[Phospho]R".into())],
            ),
            Col::OptStr("site_probabilities".into(), vec![Some("S9:0.95".into())]),
            Col::OptF64("site_flr_model".into(), vec![None]),
            Col::OptF64("site_flr_decoy".into(), vec![Some(f64::NAN)]),
        ],
    )
    .unwrap();
    write_table(
        &loc1,
        vec![
            Col::U32("source".into(), vec![1]),
            Col::Str("peptidoform".into(), vec!["PEPTIDES[Phospho]R".into()]),
            Col::I32("charge".into(), vec![2]),
            Col::Str("label".into(), vec!["target".into()]),
            Col::Str("protein".into(), vec!["P1".into()]),
            Col::Bool("is_peak_representative".into(), vec![true]),
            Col::Bool("localised".into(), vec![true]),
            Col::Str("localised_mod".into(), vec!["Phospho".into()]),
            Col::OptStr(
                "best_site_peptidoform".into(),
                vec![Some("PEPTIDES[Phospho]R".into())],
            ),
            Col::OptStr("site_probabilities".into(), vec![Some("S8:0.95".into())]),
            Col::OptF64("site_flr_model".into(), vec![Some(0.01)]),
            Col::OptF64("site_flr_decoy".into(), vec![Some(0.02)]),
        ],
    )
    .unwrap();
    let fasta = tmp("r6_bom.fasta");
    // Leading BOM, headerless text, CRLF, duplicate P1 (last wins), lowercase sequence.
    std::fs::write(
        &fasta,
        "\u{feff}headerless note\r\n>P1 first\r\nAAAA\r\n>P1 second\r\nmkpeptidesr\r\n",
    )
    .unwrap();
    let out_sites = tmp("r6_sites.tsv");
    let loc = Localisation {
        tables: &[loc0, loc1],
        experiment: None,
        fasta: Some(&fasta),
        out_sites: &out_sites,
    };
    loc.write_sites(&[]).unwrap();
    let sites_tsv = std::fs::read_to_string(&out_sites).unwrap();
    let data_line = sites_tsv.lines().nth(1).expect("one site row");
    let cols: Vec<&str> = data_line.split('\t').collect();
    assert_eq!(cols[0], "P1");
    assert_eq!(cols[1], "10"); // M(1)K(2)P(3)E(4)P(5)T(6)I(7)D(8)E(9)S(10)R(11)
    assert_eq!(cols[6], "0.9500");
    assert_eq!(cols[7], ""); // None -> ""
    assert_eq!(cols[8], "NaN"); // Some(NaN) -> "NaN"
    assert_eq!(cols[9], "KPEPTIDES[Phospho]R"); // Earlier row wins tie
    assert_eq!(cols[10], "2"); // Sources {0, 1}

    // 3. `read_fasta_needed`: empty `>` header on unneeded protein still errors; empty needed on missing file still errors.
    let bad_fasta = tmp("r6_bad.fasta");
    std::fs::write(&bad_fasta, ">P1\nACDE\n>   \nFGHI\n").unwrap();
    let needed: HashSet<&str> = ["P1"].into();
    assert!(read_fasta_needed(&bad_fasta, &needed).is_err());
    let empty_needed: HashSet<&str> = HashSet::new();
    assert!(read_fasta_needed(&tmp("does_not_exist.fasta"), &empty_needed).is_err());

    // 4. `write_qcell` matches `qcell` for NaN and finite values.
    let mut b = Vec::new();
    write_qcell(&mut b, f64::NAN).unwrap();
    assert_eq!(String::from_utf8(b).unwrap(), qcell(f64::NAN));
    let mut b2 = Vec::new();
    write_qcell(&mut b2, 123.45).unwrap();
    assert_eq!(String::from_utf8(b2).unwrap(), qcell(123.45));
}
