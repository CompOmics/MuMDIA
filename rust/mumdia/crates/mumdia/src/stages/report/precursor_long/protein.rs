//! Group the admitted peptides once, before reducing repeated run observations.
use super::{
    annotation_lists, base_sequence,
    rollup::{profiles, Profile},
    write_batches, ProteinAnnotations, Row,
};
use anyhow::Result;
use arrow::array::{ArrayRef, Float64Array, Int32Array, ListBuilder, StringArray, StringBuilder};
use arrow::datatypes::{Field, Schema};
use arrow::record_batch::RecordBatch;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

/// The method of `--protein-inference`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Inference {
    /// Greedy parsimony (`mumdia-prozor`). `protein_group` names the winners and
    /// `subsumed_proteins` the proteins whose last peptide the group took.
    #[default]
    Prozor,
    /// Pout2Prot with Occam's razor (`crate::pout2prot`). `protein_group` names the
    /// proteins that stay connected by shared peptides once the unnecessary ones are
    /// removed, `subsumed_proteins` the removed proteins that match a peptide of the group.
    Pout2protOccam,
    /// Pout2Prot without it: `protein_group` names every protein connected by shared
    /// peptides, and `subsumed_proteins` is empty.
    Pout2protAntiOccam,
}

impl Inference {
    /// The values `--protein-inference` takes.
    pub const NAMES: [&'static str; 3] = ["prozor", "pout2prot_occam", "pout2prot_anti_occam"];

    pub fn parse(name: &str) -> Option<Self> {
        let all = [Self::Prozor, Self::Pout2protOccam, Self::Pout2protAntiOccam];
        Self::NAMES.iter().position(|n| *n == name).map(|i| all[i])
    }

    /// The method as a message names it.
    pub fn label(self) -> &'static str {
        match self {
            Self::Prozor => "Prozor",
            Self::Pout2protOccam => "Pout2Prot Occam",
            Self::Pout2protAntiOccam => "Pout2Prot anti-Occam",
        }
    }
}

pub struct ProteinReport {
    pub inference: Inference,
    pub parquet: Option<String>,
    pub tsv: Option<String>,
    pub maxlfq: bool,
    pub rlm: bool,
    pub medpolish: bool,
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Group {
    pub key: String,
    pub subsumed: Vec<String>,
}

pub(super) fn assign(rows: &mut [Row], inference: Inference) {
    let sequences: Vec<_> = rows.iter().map(|r| base_sequence(&r.form)).collect();
    let edges = rows
        .iter()
        .zip(&sequences)
        .filter(|(_, seq)| !seq.is_empty())
        .flat_map(|(r, seq)| {
            r.protein
                .split(';')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(move |id| (seq.as_str(), id))
        });
    let mut assignments = HashMap::new();
    // Every method gives each peptide one group: its proteins, the proteins it leaves
    // out, and its peptides.
    let mut put = |proteins: Vec<&str>, subsumed: Vec<&str>, peptides: Vec<&str>| {
        let key = Arc::new(Group {
            key: proteins.join(";"),
            subsumed: subsumed.into_iter().map(str::to_owned).collect(),
        });
        for sequence in peptides {
            assignments.insert(sequence.to_owned(), key.clone());
        }
    };
    match inference {
        Inference::Prozor => {
            for g in mumdia_prozor::greedy_parsimony(edges) {
                put(g.proteins, g.subsumed_proteins, g.peptides);
            }
        }
        Inference::Pout2protOccam | Inference::Pout2protAntiOccam => {
            let r = crate::pout2prot::infer(edges, inference == Inference::Pout2protOccam);
            if r.occam_stopped > 0 {
                tracing::warn!(
                    groups = r.occam_stopped,
                    max_attempts = crate::pout2prot::OCCAM_MAX_ATTEMPTS,
                    "Pout2Prot: the Occam search of some groups stopped at its limit; their \
                     undecided proteins are all kept"
                );
            }
            for g in r.groups {
                put(g.proteins, g.removed, g.peptides);
            }
        }
    }
    for (row, seq) in rows.iter_mut().zip(&sequences) {
        row.group = assignments.get(seq.as_str()).cloned();
    }
}

struct GroupRun {
    group: Arc<Group>,
    run: usize,
    profile: Profile,
    peptides: i32,
    precursors: i32,
}

impl ProteinReport {
    pub(super) fn write(
        &self,
        rows: &[Row],
        names: &[String],
        annotations: Option<&ProteinAnnotations>,
    ) -> Result<()> {
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        for row in rows {
            if let Some(key) = &row.group {
                groups.entry(key).or_default().push(row);
            }
        }
        if !rows.is_empty() && groups.is_empty() {
            tracing::warn!("no peptide to protein matches available for protein inference");
        }
        if !rows.is_empty() && rows.iter().all(|r| r.quant.normalised.is_none()) {
            tracing::warn!("no normalised precursor quantities available for protein rollups");
        }
        let n = names.len();
        let mut output = Vec::new();
        let mut failed = 0;
        let mut limited = 0;
        for (group, members) in groups {
            let mut matrix = BTreeMap::new();
            let mut peptides = vec![HashSet::new(); n];
            let mut counts = vec![0i32; n];
            for row in members {
                if let Some(x) = row.quant.normalised.filter(|&x| x > 0. && x.is_finite()) {
                    let key = (row.form.as_str(), row.charge);
                    matrix.entry(key).or_insert_with(|| vec![None; n])[row.run] = Some(x);
                    peptides[row.run].insert(base_sequence(&row.form));
                    counts[row.run] += 1;
                }
            }
            let matrix: Vec<_> = matrix.into_values().collect();
            let (fits, capped) = profiles(&matrix, n, self.maxlfq, self.rlm, self.medpolish);
            limited += capped;
            for (run, profile) in fits.into_iter().enumerate() {
                if self.rlm && counts[run] > 0 && profile.rlm.is_none() {
                    failed += 1;
                }
                output.push(GroupRun {
                    group: group.clone(),
                    run,
                    profile,
                    peptides: peptides[run].len().try_into()?,
                    precursors: counts[run],
                });
            }
        }
        if limited > 0 {
            tracing::warn!(
                components = limited,
                "median polish reached 10 iterations, using last estimates"
            );
        }
        if failed > 0 {
            tracing::warn!(rows = failed, "RLM fit unavailable for measured group rows");
        }
        write_batches(
            &output,
            self.parquet.as_deref(),
            self.tsv.as_deref(),
            |part| batch(part, names, annotations),
        )
    }
}

fn batch(
    rows: &[GroupRun],
    names: &[String],
    annotations: Option<&ProteinAnnotations>,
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
        "protein_group",
        false,
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.group.key.as_str()),
        )),
    );
    add(
        "component_id",
        true,
        Arc::new(Int32Array::from_iter(
            rows.iter().map(|r| r.profile.component_id),
        )),
    );
    let [proteins, ids, entries, genes] =
        annotation_lists(rows.iter().map(|r| r.group.key.as_str()), annotations);
    add("protein", false, proteins);
    let mut subsumed = ListBuilder::new(StringBuilder::new());
    for row in rows {
        for id in &row.group.subsumed {
            subsumed.values().append_value(id);
        }
        subsumed.append(true);
    }
    add("subsumed_proteins", false, Arc::new(subsumed.finish()));
    add("protein_ids", true, ids);
    add("protein_names", true, entries);
    add("genes", true, genes);
    // The original scored groups have different membership. Their q-values
    // cannot be transferred to groups inferred from target evidence alone.
    let nulls = Arc::new(Float64Array::new_null(rows.len()));
    add("pg_q_value", true, nulls.clone());
    add("global_pg_q_value", true, nulls);
    let values = |f: fn(&Profile) -> Option<f64>| {
        Arc::new(Float64Array::from_iter(rows.iter().map(|r| f(&r.profile))))
    };
    add("pg_maxlfq", true, values(|p| p.maxlfq));
    add("pg_rlm", true, values(|p| p.rlm));
    add("pg_medpolish", true, values(|p| p.medpolish));
    add("pg_maxlfq_r2", true, values(|p| p.maxlfq_r2));
    add("pg_rlm_r2", true, values(|p| p.rlm_r2));
    add("pg_medpolish_r2", true, values(|p| p.medpolish_r2));
    add(
        "n_peptides",
        false,
        Arc::new(Int32Array::from_iter_values(
            rows.iter().map(|r| r.peptides),
        )),
    );
    add(
        "n_precursors",
        false,
        Arc::new(Int32Array::from_iter_values(
            rows.iter().map(|r| r.precursors),
        )),
    );
    Ok(RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)?)
}
