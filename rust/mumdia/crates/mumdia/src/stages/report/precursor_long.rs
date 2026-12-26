//! Long peptidoform-ion report, one row per run, peptidoform and charge.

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
    /// True when the manifest recorded a fragment table for this run, but it was missing
    /// or rejected (e.g. hash mismatch) and a warning was already emitted by the caller.
    pub fragments_unavailable: bool,
}

/// Compact string interner to avoid repeating identical fragment names, statuses, rules
/// and protein strings across hundreds of thousands of rows and millions of fragments.
#[derive(Default)]
struct StringPool {
    values: Vec<String>,
    index: HashMap<String, u32>,
}

impl StringPool {
    fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.index.get(s) {
            return id;
        }
        let id = self.values.len() as u32;
        self.values.push(s.to_owned());
        self.index.insert(s.to_owned(), id);
        id
    }

    fn get(&self, id: u32) -> &str {
        &self.values[id as usize]
    }
}

/// One fragment observation stored in a single flat arena (24 bytes, no per-fragment heap
/// allocation). Non-finite `area` or `apex` (`NaN`) represents null.
#[derive(Clone, Copy)]
struct Fragment {
    name: u32,
    selected: bool,
    area: f64,
    apex: f64,
}

impl Default for Fragment {
    fn default() -> Self {
        Self {
            name: 0,
            selected: false,
            area: f64::NAN,
            apex: f64::NAN,
        }
    }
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
    status: u32,
    confidence: Option<f64>,
    rule: Option<u32>,
    frag_start: usize,
    frag_len: u32,
    has_apex: bool,
}

struct Row {
    run: usize,
    candidate: u32,
    form: String,
    charge: i32,
    protein: u32,
    score: f64,
    run_q: f64,
    global_q: f64,
    /// The acceptance basis, as the wide reports carry it. `mumdia mbr` was removed in
    /// 0.15.0, so a table any current engine writes has no transfers and these stay
    /// `false` and null. A scored table an older engine wrote can hold them, and
    /// [`observations`] admits such a row on its transfer rather than on its run q, which
    /// is invisible without these columns because the row keeps its grouped q, usually 1.
    transferred: bool,
    transfer_q: Option<f64>,
    quant: Measurement,
}

fn observations(
    p: &ExperimentReportParams<'_>,
    pool: &mut StringPool,
    no_quant_status: u32,
) -> Result<Vec<Row>> {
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
    let proteins = t.str_rows("protein", &rows)?;
    let scores = t.f64_rows("score", &rows)?;
    let transfer_q = super::transfer_q_rows(&t, &rows)?;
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
        let protein = pool.intern(&proteins[i]);
        result.push(Row {
            run: sources[source_row] as usize,
            candidate: candidates[source_row],
            form: forms[i].clone(),
            charge: charges[i],
            protein,
            score: scores[i],
            run_q: run_q[source_row],
            global_q: q,
            transferred: transferred[i],
            transfer_q: transferred[i]
                .then(|| transfer_q[i])
                .filter(|v| v.is_finite()),
            quant: Measurement {
                status: no_quant_status,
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
    pool: &mut StringPool,
    frag_arena: &mut Vec<Fragment>,
    no_quant_status: u32,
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
    let conf = optional_floats(&t, crate::stages::quant::QUANT_CONFIDENCE)?;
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
            q.status == no_quant_status,
            "{path}: duplicate candidate {id}"
        );
        q.raw = raw[i].filter(|v| v.is_finite());
        q.status = pool.intern(&status[i]);
        q.n = counts[i];
        q.lo = lo[i].filter(|v| v.is_finite());
        q.apex = apex[i].filter(|v| v.is_finite());
        q.hi = hi[i].filter(|v| v.is_finite());
        q.confidence = conf[i].filter(|v| v.is_finite());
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

    // Pass 1: count fragments per matched row so each candidate gets a single contiguous
    // slice in the flat arena, even if fragment rows are interleaved across candidates.
    let mut frag_counts: HashMap<usize, u32> = HashMap::new();
    let mut total_frags = 0usize;
    for (i, id) in ids.iter().enumerate() {
        let Some(&j) = indices.get(id) else { continue };
        let q = &mut rows[j].quant;
        ensure!(
            q.status != no_quant_status,
            "{path}: no quant row for candidate {id}"
        );
        q.has_apex = has_apex;
        let rule_id = pool.intern(&rules[i]);
        let rule = q.rule.get_or_insert(rule_id);
        ensure!(
            *rule == rule_id,
            "{path}: inconsistent rules for candidate {id}"
        );
        *frag_counts.entry(j).or_insert(0) += 1;
        total_frags += 1;
    }

    let base_offset = frag_arena.len();
    frag_arena.resize(base_offset + total_frags, Fragment::default());
    let mut write_pos: HashMap<usize, usize> = HashMap::with_capacity(frag_counts.len());
    let mut cursor = base_offset;
    for (&j, &cnt) in &frag_counts {
        rows[j].quant.frag_start = cursor;
        rows[j].quant.frag_len = cnt;
        write_pos.insert(j, cursor);
        cursor += cnt as usize;
    }

    // Pass 2: scatter fragments into their contiguous arena slices in original file order.
    for (i, id) in ids.iter().enumerate() {
        let Some(&j) = indices.get(id) else { continue };
        let slot = write_pos
            .get_mut(&j)
            .expect("matched candidate was counted in pass 1");
        let name = pool.intern(&names[i]);
        let area = if areas[i].is_finite() {
            areas[i]
        } else {
            f64::NAN
        };
        let apex_val = apex
            .as_ref()
            .and_then(|values| values[i])
            .filter(|v| v.is_finite())
            .unwrap_or(f64::NAN);
        frag_arena[*slot] = Fragment {
            name,
            selected: flags[i],
            area,
            apex: apex_val,
        };
        *slot += 1;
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
    let mut inputs = vec![("pooled scored table", p.scored)];
    inputs.extend(
        p.peptide_quants
            .iter()
            .chain(p.peptide_quants_normalised)
            .chain(
                run_inputs
                    .iter()
                    .flat_map(|r| r.normalised.iter().chain(&r.fragments)),
            )
            .map(|path| ("per-run table", path.as_str())),
    );
    if let Some(path) = p.protein_annotations {
        inputs.push(("protein annotations", path));
    }
    for path in [parquet, tsv].into_iter().flatten() {
        mumdia_io::refuse_output_over_input(path, &inputs)?;
    }
    let mut pool = StringPool::default();
    let no_quant_status = pool.intern("no_quant_row");
    let mut rows = observations(p, &mut pool, no_quant_status)?;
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
    let mut frag_arena = Vec::new();
    for (run, path) in p.peptide_quants.iter().enumerate() {
        let input = &run_inputs[run];
        if include_fragments && input.fragments.is_none() && !input.fragments_unavailable {
            tracing::warn!(
                run = %p.run_names[run],
                "no final fragment detail: fragment fields are null (enable quant.fragment_detail when searching)"
            );
        }
        load_run(
            path,
            input,
            &indices[run],
            &mut rows,
            &mut pool,
            &mut frag_arena,
            no_quant_status,
        )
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
    let batch = |part: &[Row]| {
        record_batch(
            part,
            p.run_names,
            &pool,
            &frag_arena,
            ann.as_ref(),
            include_fragments,
        )
    };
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
    Ok(rows.len() as u64)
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

fn record_batch(
    rows: &[Row],
    names: &[String],
    pool: &StringPool,
    frag_arena: &[Fragment],
    annotations: Option<&ProteinAnnotations>,
    include_fragments: bool,
) -> Result<RecordBatch> {
    let mut proteins = ListBuilder::new(StringBuilder::new());
    let mut ids = ListBuilder::new(StringBuilder::new());
    let mut entries = ListBuilder::new(StringBuilder::new());
    let mut genes = ListBuilder::new(StringBuilder::new());
    for r in rows {
        let prot = pool.get(r.protein);
        add_members(&mut proteins, prot, true);
        if let Some(table) = annotations {
            let a = table.lookup(prot);
            add_members(&mut ids, &a.protein_ids, false);
            add_members(&mut entries, &a.protein_names, false);
            add_members(&mut genes, &a.genes, false);
        } else {
            ids.append(false);
            entries.append(false);
            genes.append(false);
        }
    }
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
    add("protein", false, Arc::new(proteins.finish()));
    add("protein_ids", true, Arc::new(ids.finish()));
    add("protein_names", true, Arc::new(entries.finish()));
    add("genes", true, Arc::new(genes.finish()));
    let floats =
        |get: fn(&Row) -> Option<f64>| Arc::new(Float64Array::from_iter(rows.iter().map(get)));
    add("run_score", false, floats(|r| Some(r.score)));
    add("run_q_value", false, floats(|r| Some(r.run_q)));
    add("global_q_value", false, floats(|r| Some(r.global_q)));
    // The acceptance basis, beside the q-values it qualifies, as in the wide reports.
    add(
        "is_transferred",
        false,
        Arc::new(arrow::array::BooleanArray::from_iter(
            rows.iter().map(|r| Some(r.transferred)),
        )),
    );
    add("transfer_q", true, floats(|r| r.transfer_q));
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
            rows.iter().map(|r| pool.get(r.quant.status)),
        )),
    );
    add("quant_confidence", true, floats(|r| r.quant.confidence));
    if include_fragments {
        let mut fragment = ListBuilder::new(StringBuilder::new());
        let mut areas = ListBuilder::new(Float64Builder::new());
        let mut apex = ListBuilder::new(Float64Builder::new());
        let mut selected = ListBuilder::new(BooleanBuilder::new());
        for r in rows {
            let len = r.quant.frag_len as usize;
            let present = len > 0;
            if present {
                let slice = &frag_arena[r.quant.frag_start..r.quant.frag_start + len];
                for f in slice {
                    fragment.values().append_value(pool.get(f.name));
                    areas
                        .values()
                        .append_option(f.area.is_finite().then_some(f.area));
                    if r.quant.has_apex {
                        apex.values()
                            .append_option(f.apex.is_finite().then_some(f.apex));
                    }
                    selected.values().append_value(f.selected);
                }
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
                rows.iter().map(|r| r.quant.rule.map(|id| pool.get(id))),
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

    fn example(run: usize, pool: &mut StringPool, arena: &mut Vec<Fragment>) -> Row {
        let status = pool.intern("");
        let protein = pool.intern("sp|P1|ONE;sp|P2|TWO");
        let start = arena.len();
        for (name, area, selected) in [("b2", 10., true), ("y5", 40., true), ("y6", 10000., false)]
        {
            arena.push(Fragment {
                name: pool.intern(name),
                area,
                selected,
                apex: f64::NAN,
            });
        }
        Row {
            run,
            candidate: 42,
            form: "PEPTIDE".into(),
            charge: 2,
            protein,
            score: 9.,
            run_q: 0.002,
            global_q: 0.001,
            transferred: false,
            transfer_q: None,
            quant: Measurement {
                status,
                frag_start: start,
                frag_len: 3,
                ..Default::default()
            },
        }
    }

    #[test]
    fn tsv_preserves_fragment_positions_and_plain_protein_ids() {
        let mut pool = StringPool::default();
        let mut arena = Vec::new();
        let mut row = example(0, &mut pool, &mut arena);
        row.quant.has_apex = true;
        arena[row.quant.frag_start + 1].apex = 7.5;
        let batch = record_batch(&[row], &["run\t1".into()], &pool, &arena, None, true).unwrap();
        let mut bytes = Vec::new();
        write_tsv_batch(&mut bytes, &batch).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        let fields: Vec<_> = text.trim_end_matches('\n').split('\t').collect();
        assert_eq!(fields.len(), 27);
        assert_eq!(fields[0], "run 1");
        assert_eq!(fields[4], "sp|P1|ONE;sp|P2|TWO");
        assert_eq!(fields[5], "");
        assert_eq!(fields[22], "b2;y5;y6");
        assert_eq!(fields[24], ";7.5;");
        assert_eq!(fields[25], "true;true;false");
    }

    #[test]
    fn optional_lists_include_unselected_fragments_and_preserve_legacy_nulls() {
        let mut pool = StringPool::default();
        let mut arena = Vec::new();
        let mut rows = [
            example(0, &mut pool, &mut arena),
            example(1, &mut pool, &mut arena),
        ];
        rows[1].quant.has_apex = true;
        arena[rows[1].quant.frag_start + 1].apex = 7.5;
        let names = ["a".into(), "b".into()];
        let basic = record_batch(&rows, &names, &pool, &arena, None, false).unwrap();
        let full = record_batch(&rows, &names, &pool, &arena, None, true).unwrap();
        assert_eq!((basic.num_columns(), full.num_columns()), (22, 27));
        assert_eq!(basic.columns(), &full.columns()[..22]);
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

    #[test]
    fn non_finite_fragment_area_and_apex_become_null_in_parquet_and_tsv() {
        let mut pool = StringPool::default();
        let mut arena = Vec::new();
        let mut row = example(0, &mut pool, &mut arena);
        row.quant.has_apex = true;
        arena[row.quant.frag_start + 1].area = f64::NAN;
        arena[row.quant.frag_start + 2].area = f64::INFINITY;
        arena[row.quant.frag_start].apex = f64::NEG_INFINITY;
        arena[row.quant.frag_start + 1].apex = 12.5;
        let batch = record_batch(&[row], &["r0".into()], &pool, &arena, None, true).unwrap();

        let areas_list = batch
            .column_by_name("fragment_area")
            .unwrap()
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        let areas = areas_list.value(0);
        let areas = areas.as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(areas.value(0), 10.0);
        assert!(areas.is_null(1));
        assert!(areas.is_null(2));

        let mut bytes = Vec::new();
        write_tsv_batch(&mut bytes, &batch).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        let fields: Vec<_> = text.trim_end_matches('\n').split('\t').collect();
        assert_eq!(fields[23], "10.0;;");
        assert_eq!(fields[24], ";12.5;");
    }
}
