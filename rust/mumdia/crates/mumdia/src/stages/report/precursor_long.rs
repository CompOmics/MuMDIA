//! Long peptidoform-ion report, one row per run, peptidoform and charge.

mod protein;
mod rollup;
pub use protein::{Inference as ProteinInference, ProteinReport};

use super::{
    base_sequence, load_annotations, transfer_flag, ExperimentReportParams, ProteinAnnotations,
};
use anyhow::{ensure, Context, Result};
use arrow::array::{Array, ListArray};
use arrow::array::{
    ArrayRef, BooleanBuilder, Float64Array, Float64Builder, Int32Array, ListBuilder, StringArray,
    StringBuilder,
};
use arrow::datatypes::{Field, Schema};
use arrow::record_batch::RecordBatch;
use arrow::util::display::{ArrayFormatter, FormatOptions};
use mumdia_io::table::{BatchWriter, TableFile};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::Arc;

/// Optional tables in manifest run order. A pruned run keeps its slot.
#[derive(Default)]
pub struct LongRunInputs {
    pub normalised: Option<String>,
    pub fragments: Option<String>,
    pub fragment_version: Option<u64>,
}

struct Fragment {
    name: String,
    area: f64,
    apex: Option<f64>,
    selected: bool,
}

#[derive(Default)]
struct Measurement {
    raw: Option<f64>,
    normalised: Option<f64>,
    shift: Option<f64>,
    lo: Option<f64>,
    apex: Option<f64>,
    hi: Option<f64>,
    n: i32,
    status: String,
    rule: Option<String>,
    fragments: Vec<Fragment>,
    has_apex: bool,
}

struct Row {
    run: usize,
    candidate: u32,
    form: String,
    charge: i32,
    protein: String,
    group: Option<Arc<protein::Group>>,
    score: f64,
    run_q: f64,
    global_q: f64,
    quant: Measurement,
}

fn observations(p: &ExperimentReportParams<'_>) -> Result<Vec<Row>> {
    let t = TableFile::open(p.scored)?;
    // Experiment quant can gate on pooled PSM q. Keep its actual observations even
    // when a run q would reject them, but only for globally admitted precursors.
    let saved: Vec<HashSet<u32>> = p
        .peptide_quants
        .iter()
        .map(|path| {
            Ok(TableFile::open(path)?
                .u32("candidate_id")?
                .into_iter()
                .collect())
        })
        .collect::<Result<_>>()?;
    let target = t.str_eq("label", "target")?;
    let transfer = transfer_flag(&t)?.unwrap_or_else(|| vec![false; t.nrows]);
    let sources = t.u32("source")?;
    let candidates = t.u32("candidate_id")?;
    let run_q = t.f64("run_psm_q")?;
    let global = t.f64("precursor_q")?;
    let mut rows = Vec::new();
    for i in 0..t.nrows {
        if !target[i] {
            continue;
        }
        let run = sources[i] as usize;
        ensure!(run < saved.len(), "{}: unknown run index {run}", p.scored);
        if transfer[i]
            || global[i] <= p.q_threshold
            || run_q[i] <= p.q_threshold
            || saved[run].contains(&candidates[i])
        {
            rows.push(i);
        }
    }
    drop(saved);
    let transferred: Vec<_> = rows.iter().map(|&i| transfer[i]).collect();
    let precursor_q: Vec<_> = rows.iter().map(|&i| global[i]).collect();
    let forms = t.str_rows("peptidoform", &rows)?;
    let charges = t.i32_rows("charge", &rows)?;
    let mut proteins = t.str_rows("protein", &rows)?;
    let scores = t.f64_rows("score", &rows)?;
    let winners =
        super::precursor_order(&forms, &charges, &precursor_q, &transferred, p.q_threshold);
    let groups: HashMap<_, _> = winners
        .into_iter()
        .map(|i| ((forms[i].as_str(), charges[i]), precursor_q[i]))
        .collect();
    // Only one scored row carries the group's q. The other runs carry a placeholder.
    let mut result = Vec::with_capacity(rows.len());
    for i in 0..rows.len() {
        let Some(&q) = groups.get(&(forms[i].as_str(), charges[i])) else {
            continue;
        };
        let source_row = rows[i];
        result.push(Row {
            run: sources[source_row] as usize,
            candidate: candidates[source_row],
            form: forms[i].clone(),
            charge: charges[i],
            protein: std::mem::take(&mut proteins[i]),
            group: None,
            score: scores[i],
            run_q: run_q[source_row],
            global_q: q,
            quant: Measurement {
                status: "no_quant_row".into(),
                ..Default::default()
            },
        });
    }
    Ok(result)
}

fn optional_floats(t: &TableFile, name: &str) -> Result<Vec<Option<f64>>> {
    if t.has_column(name) {
        t.opt_f64(name)
    } else {
        Ok(vec![None; t.nrows])
    }
}

fn load_run(
    path: &str,
    input: &LongRunInputs,
    indices: &HashMap<u32, usize>,
    rows: &mut [Row],
) -> Result<()> {
    let t = TableFile::open(path)?;
    let ids = t.u32("candidate_id")?;
    let forms = t.str("peptidoform")?;
    let charges = t.i32("charge")?;
    let raw = t.opt_f64("quantity")?;
    let status = t.str("quant_status")?;
    let counts = t.i32("n_fragments_used")?;
    let lo = optional_floats(&t, "integration_lo_rt")?;
    let apex = optional_floats(&t, "integration_apex_rt")?;
    let hi = optional_floats(&t, "integration_hi_rt")?;
    let norm = if let Some(path) = &input.normalised {
        let table = TableFile::open(path)?;
        ensure!(
            table.str("peptidoform")? == forms
                && table.i32("charge")? == charges
                && (!table.has_column("candidate_id") || table.u32("candidate_id")? == ids),
            "{path}: normalised rows do not match the original quant table"
        );
        Some((
            table.opt_f64("quantity_normalised")?,
            table.f64("normalisation_log2_shift")?,
        ))
    } else {
        None
    };
    for (i, id) in ids.iter().enumerate() {
        let Some(&j) = indices.get(id) else { continue };
        let row = &mut rows[j];
        ensure!(
            row.form == forms[i] && row.charge == charges[i],
            "{path}: candidate {id} disagrees with the scored table"
        );
        let q = &mut row.quant;
        ensure!(
            q.status == "no_quant_row",
            "{path}: duplicate candidate {id}"
        );
        q.raw = raw[i].filter(|v| v.is_finite());
        q.status.clone_from(&status[i]);
        q.n = counts[i];
        q.lo = lo[i];
        q.apex = apex[i];
        q.hi = hi[i];
        if let Some((values, shift)) = &norm {
            q.normalised = values[i].filter(|v| v.is_finite());
            q.shift = shift[i].is_finite().then_some(shift[i]);
        }
    }
    let Some(path) = &input.fragments else {
        return Ok(());
    };
    let d = TableFile::open(path)?;
    let ids = d.u32("candidate_id")?;
    let names = d.str("fragment_name")?;
    let areas = d.f64("area")?;
    let flags = d.bool("selected")?;
    let rules = d.str("rule")?;
    // Older manifests may record only the path. A declared v2 always
    // requires the column, even though individual samples can be null.
    let has_apex = match input.fragment_version {
        Some(1) => false,
        Some(2) => {
            ensure!(
                d.has_column("apex_intensity"),
                "{path}: quant_fragments v2 requires apex_intensity"
            );
            true
        }
        Some(v) => anyhow::bail!("{path}: unsupported quant_fragments schema version {v}"),
        None => d.has_column("apex_intensity"),
    };
    let apex = if has_apex {
        Some(d.opt_f64("apex_intensity")?)
    } else {
        None
    };
    for (i, id) in ids.iter().enumerate() {
        let Some(&j) = indices.get(id) else { continue };
        let q = &mut rows[j].quant;
        ensure!(
            q.status != "no_quant_row",
            "{path}: no quant row for candidate {id}"
        );
        q.has_apex = has_apex;
        let rule = q.rule.get_or_insert_with(|| rules[i].clone());
        ensure!(
            *rule == rules[i],
            "{path}: inconsistent rules for candidate {id}"
        );
        q.fragments.push(Fragment {
            name: names[i].clone(),
            area: areas[i],
            selected: flags[i],
            apex: apex.as_ref().and_then(|values| values[i]),
        });
    }
    Ok(())
}

/// Write the long report alongside the TSVs, reading only final fragment accounts
/// registered by this experiment. An old or pruned experiment may have none.
pub fn write_long_precursors(
    p: &ExperimentReportParams<'_>,
    run_inputs: &[LongRunInputs],
    include_fragments: bool,
    parquet: Option<&str>,
    tsv: Option<&str>,
    protein: Option<&ProteinReport>,
    loc: Option<&super::Localisation<'_>>,
) -> Result<u64> {
    ensure!(
        parquet.is_some() || tsv.is_some(),
        "no long report format selected"
    );
    let n = p.run_names.len();
    ensure!(
        run_inputs.len() == n && p.peptide_quants.len() == n,
        "precursor report: inconsistent number of run tables"
    );
    let group_paths = protein
        .into_iter()
        .flat_map(|p| [p.parquet.as_deref(), p.tsv.as_deref()]);
    let outputs = [parquet, tsv].into_iter().chain(group_paths).flatten();
    super::check_experiment_paths(p, loc, run_inputs, outputs)?;
    let mut rows = observations(p)?;
    if let Some(p) = protein {
        protein::assign(&mut rows, p.inference);
    }
    let ann = load_annotations(p.protein_annotations)?;
    let mut indices = vec![HashMap::new(); n];
    for (i, r) in rows.iter().enumerate() {
        ensure!(
            indices[r.run].insert(r.candidate, i).is_none(),
            "duplicate candidate {} in run {}",
            r.candidate,
            r.run
        );
    }
    for (run, path) in p.peptide_quants.iter().enumerate() {
        let input = &run_inputs[run];
        if include_fragments && input.fragments.is_none() {
            tracing::warn!(
                run = %p.run_names[run],
                "no final fragment detail: fragment fields are null (enable quant.fragment_detail when searching)"
            );
        }
        load_run(path, input, &indices[run], &mut rows)
            .with_context(|| format!("reading precursor quantities for {}", p.run_names[run]))?;
    }
    drop(indices);
    rows.sort_by(|a, b| {
        (&a.form, a.charge, a.run)
            .cmp(&(&b.form, b.charge, b.run))
            .then_with(|| {
                b.quant
                    .raw
                    .partial_cmp(&a.quant.raw)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.run_q.total_cmp(&b.run_q))
            .then_with(|| b.score.total_cmp(&a.score))
    });
    rows.dedup_by(|a, b| a.form == b.form && a.charge == b.charge && a.run == b.run);
    if let Some(report) = protein {
        report.write(&rows, p.run_names, ann.as_ref())?;
    }
    write_batches(&rows, parquet, tsv, |part| {
        record_batch(
            part,
            p.run_names,
            ann.as_ref(),
            include_fragments,
            protein.is_some(),
        )
    })?;
    Ok(rows.len() as u64)
}

fn write_batches<T>(
    rows: &[T],
    parquet: Option<&str>,
    tsv: Option<&str>,
    batch: impl Fn(&[T]) -> Result<RecordBatch>,
) -> Result<()> {
    let schema = batch(&[])?.schema();
    let write = |mut text: Option<&mut dyn Write>| -> Result<()> {
        let mut writer = parquet
            .map(|path| BatchWriter::new(path, schema.clone()))
            .transpose()?;
        if let Some(w) = text.as_deref_mut() {
            let header: Vec<_> = schema.fields().iter().map(|f| f.name().as_str()).collect();
            writeln!(w, "{}", header.join("\t"))?;
        }
        for chunk in rows.chunks(8192) {
            let data = batch(chunk)?;
            if let Some(w) = text.as_deref_mut() {
                write_tsv_batch(w, &data)?;
            }
            if let Some(w) = &mut writer {
                w.write(&data)?;
            }
        }
        if let Some(w) = writer {
            w.close()?;
        }
        Ok(())
    };
    if let Some(path) = tsv {
        super::write_tsv(path, |w| write(Some(w)))?;
    } else {
        write(None)?;
    }
    Ok(())
}

/// Format the same Arrow columns as Parquet. Keep null list elements in position
/// so that each intensity and selection flag still matches its fragment name.
fn write_tsv_batch(w: &mut dyn Write, batch: &RecordBatch) -> Result<()> {
    let options = FormatOptions::default().with_null("");
    let mut columns = Vec::with_capacity(batch.num_columns());
    for array in batch.columns() {
        let list = array.as_any().downcast_ref::<ListArray>();
        let values = list.map_or(array, |a| a.values());
        columns.push((list, ArrayFormatter::try_new(values.as_ref(), &options)?));
    }
    let mut cell = String::new();
    for row in 0..batch.num_rows() {
        for (col, (list, formatter)) in columns.iter().enumerate() {
            if col > 0 {
                w.write_all(b"\t")?;
            }
            cell.clear();
            if let Some(list) = list {
                if list.is_null(row) {
                    continue;
                }
                let offsets = list.value_offsets();
                for i in offsets[row]..offsets[row + 1] {
                    if i != offsets[row] {
                        cell.push(';');
                    }
                    formatter.value(i as usize).write(&mut cell)?;
                }
            } else {
                formatter.value(row).write(&mut cell)?;
            }
            w.write_all(super::tsv_safe(&cell).as_bytes())?;
        }
        w.write_all(b"\n")?;
    }
    Ok(())
}

fn add_members(builder: &mut ListBuilder<StringBuilder>, value: &str, required: bool) {
    let mut present = required;
    for member in value.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        builder.values().append_value(member);
        present = true;
    }
    builder.append(present);
}

fn annotation_lists<'a>(
    keys: impl Iterator<Item = &'a str>,
    annotations: Option<&ProteinAnnotations>,
) -> [ArrayRef; 4] {
    let mut proteins = ListBuilder::new(StringBuilder::new());
    let mut ids = ListBuilder::new(StringBuilder::new());
    let mut entries = ListBuilder::new(StringBuilder::new());
    let mut genes = ListBuilder::new(StringBuilder::new());
    for key in keys {
        add_members(&mut proteins, key, true);
        if let Some(table) = annotations {
            let a = table.lookup(key);
            add_members(&mut ids, &a.protein_ids, false);
            add_members(&mut entries, &a.protein_names, false);
            add_members(&mut genes, &a.genes, false);
        } else {
            ids.append(false);
            entries.append(false);
            genes.append(false);
        }
    }
    [
        Arc::new(proteins.finish()),
        Arc::new(ids.finish()),
        Arc::new(entries.finish()),
        Arc::new(genes.finish()),
    ]
}

fn record_batch(
    rows: &[Row],
    names: &[String],
    annotations: Option<&ProteinAnnotations>,
    include_fragments: bool,
    inferred: bool,
) -> Result<RecordBatch> {
    let mut fields = Vec::new();
    let mut arrays = Vec::new();
    let mut add = |name, nullable, array: ArrayRef| {
        fields.push(Field::new(name, array.data_type().clone(), nullable));
        arrays.push(array);
    };
    add(
        "run",
        false,
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| &names[r.run]),
        )),
    );
    add(
        "stripped_sequence",
        false,
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| base_sequence(&r.form)),
        )),
    );
    add(
        "peptidoform",
        false,
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| &r.form))),
    );
    add(
        "charge",
        false,
        Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.charge))),
    );
    let [proteins, ids, entries, genes] =
        annotation_lists(rows.iter().map(|r| r.protein.as_str()), annotations);
    add("protein", false, proteins);
    add("protein_ids", true, ids);
    add("protein_names", true, entries);
    add("genes", true, genes);
    let floats =
        |get: fn(&Row) -> Option<f64>| Arc::new(Float64Array::from_iter(rows.iter().map(get)));
    add("run_score", false, floats(|r| Some(r.score)));
    add("run_q_value", false, floats(|r| Some(r.run_q)));
    add("global_q_value", false, floats(|r| Some(r.global_q)));
    add("quantity", true, floats(|r| r.quant.raw));
    add("quantity_normalised", true, floats(|r| r.quant.normalised));
    add("normalisation_log2_shift", true, floats(|r| r.quant.shift));
    add("integration_lo_rt", true, floats(|r| r.quant.lo));
    add("integration_apex_rt", true, floats(|r| r.quant.apex));
    add("integration_hi_rt", true, floats(|r| r.quant.hi));
    add(
        "n_fragments_used",
        false,
        Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.quant.n))),
    );
    add(
        "quant_status",
        false,
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| &r.quant.status),
        )),
    );
    if include_fragments {
        let mut fragment = ListBuilder::new(StringBuilder::new());
        let mut areas = ListBuilder::new(Float64Builder::new());
        let mut apex = ListBuilder::new(Float64Builder::new());
        let mut selected = ListBuilder::new(BooleanBuilder::new());
        for r in rows {
            let present = !r.quant.fragments.is_empty();
            for f in &r.quant.fragments {
                fragment.values().append_value(&f.name);
                areas.values().append_value(f.area);
                if r.quant.has_apex {
                    apex.values().append_option(f.apex);
                }
                selected.values().append_value(f.selected);
            }
            fragment.append(present);
            areas.append(present);
            apex.append(present && r.quant.has_apex);
            selected.append(present);
        }
        add("fragment_name", true, Arc::new(fragment.finish()));
        add("fragment_area", true, Arc::new(areas.finish()));
        add("fragment_apex_intensity", true, Arc::new(apex.finish()));
        add("fragment_selected", true, Arc::new(selected.finish()));
        add(
            "rollup_method",
            true,
            Arc::new(StringArray::from_iter(
                rows.iter().map(|r| r.quant.rule.as_deref()),
            )),
        );
    }
    if inferred {
        add(
            "protein_group",
            true,
            Arc::new(StringArray::from_iter(
                rows.iter()
                    .map(|r| r.group.as_ref().map(|g| g.key.as_str())),
            )),
        );
    }
    // A report, not an artifact: no manifest record, no `.report.json` beside it and no
    // schema version in the footer, as for the three wide TSVs. Giving it a version here
    // would be a contract nothing writes a record for and nothing reads.
    Ok(RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example(run: usize) -> Row {
        let mut row = Row {
            run,
            candidate: 42,
            form: "PEPTIDE".into(),
            charge: 2,
            protein: "sp|P1|ONE;sp|P2|TWO".into(),
            group: None,
            score: 9.,
            run_q: 0.002,
            global_q: 0.001,
            quant: Measurement::default(),
        };
        for (name, area, selected) in [("b2", 10., true), ("y5", 40., true), ("y6", 10000., false)]
        {
            row.quant.fragments.push(Fragment {
                name: name.into(),
                area,
                selected,
                apex: None,
            });
        }
        row
    }

    #[test]
    fn shared_sequence_has_one_group_across_modifications_charges_and_runs() {
        let mut rows = [example(0), example(1), example(0), example(1), example(1)];
        rows[1].form = "PEP[+80]TIDE".into();
        rows[1].charge = 3;
        rows[2].form = "ALPHA".into();
        rows[2].protein = "sp|P1|ONE".into();
        rows[3].form = "BETA".into();
        rows[3].protein = "sp|P2|TWO".into();
        rows[4].form = "UNASSIGNED".into();
        rows[4].protein.clear();
        protein::assign(&mut rows, protein::Inference::Prozor);
        assert_eq!(rows[0].protein, "sp|P1|ONE;sp|P2|TWO");
        assert_eq!(rows[0].group.as_ref().unwrap().key, "sp|P1|ONE");
        assert_eq!(rows[0].group, rows[1].group);
        assert_eq!(rows[3].group.as_ref().unwrap().key, "sp|P2|TWO");
        assert!(rows[4].group.is_none());
    }

    #[test]
    fn pout2prot_groups_proteins_that_share_a_peptide() {
        use protein::Inference::{Pout2protAntiOccam, Pout2protOccam};
        // A shared peptide of P1 and P2, and a peptide of P1 alone.
        let mut rows = [example(0), example(1)];
        rows[1].form = "ALPHA".into();
        rows[1].protein = "sp|P1|ONE".into();
        protein::assign(&mut rows, Pout2protAntiOccam);
        let group = rows[0].group.as_ref().unwrap();
        assert_eq!(group.key, "sp|P1|ONE;sp|P2|TWO");
        assert!(group.subsumed.is_empty());
        assert_eq!(rows[0].group, rows[1].group);
        // Occam's razor removes P2, which has nothing of its own.
        protein::assign(&mut rows, Pout2protOccam);
        let group = rows[0].group.as_ref().unwrap();
        assert_eq!(group.key, "sp|P1|ONE");
        assert_eq!(group.subsumed, ["sp|P2|TWO"]);
        assert_eq!(rows[0].group, rows[1].group);
    }

    #[test]
    fn group_key_only_includes_winners() {
        let mut rows = [example(0), example(1)];
        rows[0].protein = "O43524;A0A2Z4LIS9".into();
        rows[1].form = "UNIQUE".into();
        rows[1].protein = "O43524".into();
        protein::assign(&mut rows, protein::Inference::Prozor);
        let group = rows[0].group.as_ref().unwrap();
        assert_eq!(group.key, "O43524");
        assert_eq!(group.subsumed, ["A0A2Z4LIS9"]);
        assert_eq!(rows[0].group, rows[1].group);
        protein::assign(&mut rows[..1], protein::Inference::Prozor);
        let joint = rows[0].group.as_ref().unwrap();
        assert_eq!(joint.key, "A0A2Z4LIS9;O43524");
        assert!(joint.subsumed.is_empty());
    }

    #[test]
    fn tsv_preserves_fragment_positions_and_plain_protein_ids() {
        let mut row = example(0);
        row.quant.has_apex = true;
        row.quant.fragments[1].apex = Some(7.5);
        let batch = record_batch(&[row], &["run\t1".into()], None, true, false).unwrap();
        let mut bytes = Vec::new();
        write_tsv_batch(&mut bytes, &batch).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        let fields: Vec<_> = text.trim_end_matches('\n').split('\t').collect();
        assert_eq!(fields.len(), 24);
        assert_eq!(fields[0], "run 1");
        assert_eq!(fields[4], "sp|P1|ONE;sp|P2|TWO");
        assert_eq!(fields[5], "");
        assert_eq!(fields[19], "b2;y5;y6");
        assert_eq!(fields[21], ";7.5;");
        assert_eq!(fields[22], "true;true;false");
    }

    #[test]
    fn optional_lists_include_unselected_fragments_and_preserve_legacy_nulls() {
        let mut rows = [example(0), example(1)];
        rows[1].quant.has_apex = true;
        rows[1].quant.fragments[1].apex = Some(7.5);
        let names = ["a".into(), "b".into()];
        let basic = record_batch(&rows, &names, None, false, false).unwrap();
        let full = record_batch(&rows, &names, None, true, false).unwrap();
        assert_eq!((basic.num_columns(), full.num_columns()), (19, 24));
        assert_eq!(basic.columns(), &full.columns()[..19]);
        let list = |name| {
            full.column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap()
        };
        assert_eq!(list("protein").value_length(0), 2);
        assert!(list("protein_ids").is_null(0));
        assert_eq!(list("fragment_name").value_length(0), 3);
        assert!(list("fragment_apex_intensity").is_null(0));
        let intensities = list("fragment_apex_intensity").value(1);
        let intensities = intensities.as_any().downcast_ref::<Float64Array>().unwrap();
        assert!(intensities.is_null(0));
        assert_eq!(intensities.value(1), 7.5);
        let selected = list("fragment_selected").value(0);
        assert!(!selected
            .as_any()
            .downcast_ref::<arrow::array::BooleanArray>()
            .unwrap()
            .value(2));
    }
}
