//! Stage A2 `mumdia peptidoforms`: expand stripped peptides into peptidoforms
//! (docs/05_digest_peptidoforms.md). Fixed + variable modification enumeration
//! and charge states, emitted as ProForma strings with UniMod names.
//! Experiment-wide.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use arrow::array::{
    Array, BooleanArray, Int32Array, Int32Builder, StringArray, StringBuilder, UInt32Array,
    UInt32Builder,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use mumdia_core::config::{Config, ModPosition, PeptidoformsConfig, ResidueMod, UnknownModPolicy};
use mumdia_core::constants::{mass_to_mz, residue_mass, WATER};
use mumdia_core::mass::unimod_mass;
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
#[cfg(test)]
use mumdia_io::table::Col;
use mumdia_io::table::{
    require_no_nulls, BatchWriter, StrBatch, TableFile, WriteOptions, WRITE_TABLE_CHUNK_ROWS,
};
use rayon::prelude::*;
use serde_json::json;
use tracing::{info, warn};

/// The slot of the N-terminal group in a peptide's site numbering: slot 0 is the N-terminus
/// and slot `i + 1` is residue `i`, so a terminal site sorts before every residue site and
/// the residue sites keep their relative order.
const N_TERM_SLOT: usize = 0;

/// The slot of residue `i`.
fn residue_slot(i: usize) -> usize {
    i + 1
}

/// Pre-resolved modification entry: `(unimod_name, monoisotopic_mass)`.
type ResolvedMod<'a> = (&'a str, f64);

/// Write a ProForma-lite string from a stripped peptide and slot-sorted, unique-slot
/// pre-resolved modification assignments into `out` (clears `out` first).
fn write_proforma_resolved_into(pep: &str, mods: &[(usize, ResolvedMod<'_>)], out: &mut String) {
    out.clear();
    if mods.is_empty() {
        out.push_str(pep);
        return;
    }
    let extra: usize = mods
        .iter()
        .map(|&(slot, (name, _))| name.len() + if slot == N_TERM_SLOT { 3 } else { 2 })
        .sum();
    out.reserve(pep.len() + extra);
    let mut m_idx = 0usize;
    if let Some(&(slot, (name, _))) = mods.first() {
        if slot == N_TERM_SLOT {
            out.push('[');
            out.push_str(name);
            out.push_str("]-");
            m_idx = 1;
        }
    }
    if m_idx == mods.len() {
        out.push_str(pep);
        return;
    }
    if pep.is_ascii() {
        let mut start = 0usize;
        while let Some(&(m_slot, (name, _))) = mods.get(m_idx) {
            if m_slot > pep.len() || m_slot <= start {
                break;
            }
            out.push_str(&pep[start..m_slot]);
            out.push('[');
            out.push_str(name);
            out.push(']');
            start = m_slot;
            m_idx += 1;
        }
        out.push_str(&pep[start..]);
    } else {
        for (i, c) in pep.chars().enumerate() {
            out.push(c);
            let slot = residue_slot(i);
            if let Some(&(m_slot, (name, _))) = mods.get(m_idx) {
                if m_slot == slot {
                    out.push('[');
                    out.push_str(name);
                    out.push(']');
                    m_idx += 1;
                }
            }
        }
    }
}

/// Legacy char-by-char reference formatter kept for parity tests.
#[cfg(test)]
fn write_proforma_into(pep: &str, mods: &[(usize, &str)], out: &mut String) {
    out.clear();
    let mut m_idx = 0usize;
    if let Some(&(slot, name)) = mods.first() {
        if slot == N_TERM_SLOT {
            out.push('[');
            out.push_str(name);
            out.push_str("]-");
            m_idx = 1;
        }
    }
    for (i, c) in pep.chars().enumerate() {
        out.push(c);
        let slot = residue_slot(i);
        if let Some(&(m_slot, name)) = mods.get(m_idx) {
            if m_slot == slot {
                out.push('[');
                out.push_str(name);
                out.push(']');
                m_idx += 1;
            }
        }
    }
}

/// Build a ProForma-lite string from a stripped peptide and slot -> mod-name assignments
/// ([`N_TERM_SLOT`] for the N-terminal group, written `[Name]-` before the first residue,
/// and [`residue_slot`] for a residue).
#[cfg(test)]
fn proforma(pep: &str, mods: &[(usize, &str)]) -> String {
    let mut sorted: Vec<(usize, ResolvedMod<'_>)> = mods
        .iter()
        .map(|&(slot, name)| (slot, (name, 0.0)))
        .collect();
    sorted.sort_by_key(|(pos, _)| *pos);
    let mut s = String::with_capacity(pep.len() + sorted.len() * 12);
    write_proforma_resolved_into(pep, &sorted, &mut s);
    s
}

/// Expand the alternative modification choices for one selected set of residue
/// sites, invoking `f` for each assignment without allocating per combination.
fn expand_site_choices_cb<T: Copy>(
    sites: &[(usize, &[T])],
    selected: &[usize],
    depth: usize,
    current: &mut Vec<(usize, T)>,
    f: &mut impl FnMut(&[(usize, T)]) -> Result<()>,
) -> Result<()> {
    if depth == selected.len() {
        return f(current);
    }
    let (position, alternatives) = sites[selected[depth]];
    for &item in alternatives {
        current.push((position, item));
        expand_site_choices_cb(sites, selected, depth + 1, current, f)?;
        current.pop();
    }
    Ok(())
}

/// Enumerate variable-mod combinations up to `max_var` modified residue sites via callback,
/// reusing `current` and `idx` scratch buffers. Emits `k = 0`, then `k = 1..=max_var.min(n)`
/// in exact residue/config order.
fn for_each_variable_combo<T: Copy>(
    sites: &[(usize, &[T])],
    max_var: usize,
    current: &mut Vec<(usize, T)>,
    idx: &mut Vec<usize>,
    f: &mut impl FnMut(&[(usize, T)]) -> Result<()>,
) -> Result<()> {
    f(&[])?;
    let n = sites.len();
    for k in 1..=max_var.min(n) {
        idx.clear();
        idx.extend(0..k);
        loop {
            current.clear();
            expand_site_choices_cb(sites, idx, 0, current, f)?;
            // advance combination
            let mut i = k;
            while i > 0 && idx[i - 1] == n - k + (i - 1) {
                i -= 1;
            }
            if i == 0 {
                break;
            }
            idx[i - 1] += 1;
            for j in i..k {
                idx[j] = idx[j - 1] + 1;
            }
        }
    }
    Ok(())
}

/// Enumerate variable-mod combinations up to `max_var` modified residue sites.
/// Every site contributes zero or one of its configured alternatives; two
/// modifications can therefore never be stacked on the same residue. Forms are
/// emitted by modified-site count and then by residue/config order, preserving
/// the legacy order when each residue has one possible variable modification.
#[cfg(test)]
fn variable_combos<'a>(
    sites: &[(usize, Vec<&'a str>)],
    max_var: usize,
) -> Vec<Vec<(usize, &'a str)>> {
    let refs: Vec<(usize, &[&'a str])> = sites
        .iter()
        .map(|(pos, alts)| (*pos, alts.as_slice()))
        .collect();
    let mut out = Vec::new();
    let mut current = Vec::new();
    let mut idx = Vec::new();
    for_each_variable_combo(&refs, max_var, &mut current, &mut idx, &mut |combo| {
        out.push(combo.to_vec());
        Ok(())
    })
    .expect("infallible collector");
    out
}

fn known_mods<'a>(
    mods: &'a [ResidueMod],
    kind: &str,
    policy: UnknownModPolicy,
) -> Result<Vec<&'a ResidueMod>> {
    let mut out = Vec::with_capacity(mods.len());
    for m in mods {
        if m.residue == '*' && m.position.is_anywhere() {
            anyhow::bail!(
                "unsupported '*' residue for {kind} modification '{}'; a wildcard residue \
                 is valid only for a terminal rule (position peptide_n_term or \
                 protein_n_term)",
                m.name
            );
        }
        if unimod_mass(&m.name).is_none() {
            match policy {
                UnknownModPolicy::Error => {
                    anyhow::bail!("unknown {kind} modification '{}' in config", m.name)
                }
                UnknownModPolicy::Skip => {
                    warn!(
                        modification = %m.name,
                        residue = %m.residue,
                        mod_kind = kind,
                        "peptidoforms: skipping unknown modification"
                    );
                    continue;
                }
            }
        }
        out.push(m);
    }
    Ok(out)
}

/// Validate and normalize modification/charge rules before expanding any
/// peptides. Exact duplicate variable alternatives are removed in config order;
/// distinct alternatives on one residue remain valid choices.
type ModRule<'a> = (char, &'a str);

/// A rule on the N-terminal amine: where it applies, and the modification name.
type TermRule<'a> = (ModPosition, &'a str);

/// The validated rules: residue rules as before, plus the N-terminal ones.
#[derive(Debug)]
struct Rules<'a> {
    fixed: Vec<ModRule<'a>>,
    variable: Vec<ModRule<'a>>,
    /// At most one fixed N-terminal rule ([`PeptidoformsConfig::terminal_rule_problem`]).
    fixed_n_term: Option<TermRule<'a>>,
    /// The variable N-terminal alternatives, in configuration order, duplicates removed.
    variable_n_term: Vec<TermRule<'a>>,
}

impl Rules<'_> {
    /// Whether a rule applies at the protein N-terminus only, so the stage needs the
    /// digest's `protein_n_term` flag.
    fn needs_protein_flag(&self) -> bool {
        self.fixed_n_term
            .iter()
            .chain(&self.variable_n_term)
            .any(|(p, _)| *p == ModPosition::ProteinNTerm)
    }

    fn has_n_term(&self) -> bool {
        self.fixed_n_term.is_some() || !self.variable_n_term.is_empty()
    }
}

/// Whether an N-terminal rule at `position` applies to a peptide whose protein-N-terminus
/// flag is `starts_protein`.
fn term_rule_applies(position: ModPosition, starts_protein: bool) -> bool {
    match position {
        ModPosition::PeptideNTerm => true,
        ModPosition::ProteinNTerm => starts_protein,
        _ => false,
    }
}

fn validated_rules(cfg: &PeptidoformsConfig) -> Result<Rules<'_>> {
    if cfg.charge_min < 1 {
        anyhow::bail!(
            "peptidoforms.charge_min must be >= 1 (got {})",
            cfg.charge_min
        );
    }
    if cfg.charge_min > cfg.charge_max {
        anyhow::bail!(
            "peptidoforms charge range is empty: charge_min {} > charge_max {}",
            cfg.charge_min,
            cfg.charge_max
        );
    }

    if let Some(problem) = cfg.terminal_rule_problem() {
        anyhow::bail!(problem);
    }
    let fixed_all = known_mods(&cfg.fixed_mods, "fixed", cfg.unknown_modification)?;
    let variable_all = known_mods(&cfg.variable_mods, "variable", cfg.unknown_modification)?;
    let fixed: Vec<ModRule> = fixed_all
        .iter()
        .filter(|m| m.position.is_anywhere())
        .map(|m| (m.residue, m.name.as_str()))
        .collect();
    let variable: Vec<ModRule> = variable_all
        .iter()
        .filter(|m| m.position.is_anywhere())
        .map(|m| (m.residue, m.name.as_str()))
        .collect();
    let fixed_n_term = fixed_all
        .iter()
        .find(|m| m.position.is_n_term())
        .map(|m| (m.position, m.name.as_str()));
    let mut variable_n_term: Vec<TermRule> = Vec::new();
    for m in variable_all.iter().filter(|m| m.position.is_n_term()) {
        let rule = (m.position, m.name.as_str());
        if variable_n_term.contains(&rule) {
            warn!(
                modification = %m.name,
                position = m.position.name(),
                "peptidoforms: ignoring duplicate variable N-terminal modification rule"
            );
            continue;
        }
        variable_n_term.push(rule);
    }

    // At most one fixed modification may target a residue: otherwise every
    // matching peptide site would require an unsupported stacked assignment.
    let mut fixed_by_residue: BTreeMap<char, &str> = BTreeMap::new();
    for &(residue, name) in &fixed {
        if let Some(previous) = fixed_by_residue.insert(residue, name) {
            anyhow::bail!(
                "multiple fixed modifications target residue '{residue}' \
                 ('{previous}' and '{name}'); stacked fixed modifications are unsupported"
            );
        }
    }

    // Duplicate variable config entries must not duplicate candidate rows.
    let mut seen_variable: HashSet<(char, &str)> = HashSet::new();
    let mut variable_dedup = Vec::with_capacity(variable.len());
    for (residue, name) in variable {
        if !seen_variable.insert((residue, name)) {
            warn!(
                modification = name,
                residue = %residue,
                "peptidoforms: ignoring duplicate variable modification rule"
            );
            continue;
        }
        if let Some(fixed_name) = fixed_by_residue.get(&residue) {
            anyhow::bail!(
                "residue '{residue}' has fixed modification '{fixed_name}' and variable \
                 modification '{name}'; fixed-variable stacking on one site is unsupported"
            );
        }
        variable_dedup.push((residue, name));
    }

    Ok(Rules {
        fixed,
        variable: variable_dedup,
        fixed_n_term,
        variable_n_term,
    })
}

/// The precursor m/z limits (`peptidoforms.precursor_mz_min` / `precursor_mz_max`), both
/// inclusive; an unset end is unbounded.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MzRange {
    lo: f64,
    hi: f64,
}

impl MzRange {
    /// The configured range, or `None` when neither end is set (the default, where the
    /// stage emits every charge state exactly as before).
    fn of(cfg: &PeptidoformsConfig) -> Option<MzRange> {
        if cfg.precursor_mz_min.is_none() && cfg.precursor_mz_max.is_none() {
            return None;
        }
        Some(MzRange {
            lo: cfg.precursor_mz_min.unwrap_or(f64::NEG_INFINITY),
            hi: cfg.precursor_mz_max.unwrap_or(f64::INFINITY),
        })
    }

    fn contains(&self, mz: f64) -> bool {
        mz >= self.lo && mz <= self.hi
    }
}

/// The summed residue mass of a stripped peptide, independent of the residue order (each
/// residue's mass times its count, in a fixed residue order), so a target and its
/// composition-preserving decoy give the same number to the last bit. `None` for a residue
/// without a mass (B, J, O, U, X, Z), whose forms the m/z filter then keeps and leaves to
/// predict-frag.
fn composition_mass(peptide: &str) -> Option<f64> {
    let mut counts = [0u32; 26];
    for b in peptide.bytes() {
        let u = b.to_ascii_uppercase();
        if !u.is_ascii_uppercase() {
            return None;
        }
        counts[(u - b'A') as usize] += 1;
    }
    let mut m = 0.0;
    for (i, &n) in counts.iter().enumerate() {
        if n > 0 {
            m += residue_mass(b'A' + i as u8)? * f64::from(n);
        }
    }
    Some(m)
}

/// The precursor m/z the range is decided on: the composition mass of the pair's TARGET,
/// plus water and this form's modification masses summed in ascending order, at charge
/// `z`. Every row of a target/decoy pair (same base peptide, charge and modification
/// multiset, the key predict-frag pairs on) gets the same value, so the pair is kept or
/// dropped together even under a decoy scheme that changed the residue composition.
const COMP_MISSING: f64 = f64::NEG_INFINITY;

/// Lazy target-composition lookup used only when an input `peptides.parquet` places a
/// decoy row whose target did not immediately precede it.
enum TargetCompositions {
    Dense(Vec<f64>),
    Sparse(HashMap<u32, Option<f64>>),
}

impl TargetCompositions {
    fn build(t: &TableFile, path: &str) -> Result<Self> {
        let max_dense = t.nrows.saturating_mul(2).max(1 << 16);
        let mut state = TargetCompositions::Dense(vec![COMP_MISSING; t.nrows]);
        let cols = ["id", "peptide", "target_id"];
        let reader = t.batches(Some(&cols), WRITE_TABLE_CHUNK_ROWS)?;
        let schema = reader.schema();
        let id_i = schema.index_of("id")?;
        let pep_i = schema.index_of("peptide")?;
        let tid_i = schema.index_of("target_id")?;
        let mut row_offset = 0usize;
        for batch in reader {
            let batch = batch?;
            let id_col = batch.column(id_i);
            let pep_col = batch.column(pep_i);
            let tid_col = batch.column(tid_i);
            require_no_nulls(id_col.as_ref(), "id", path, row_offset)?;
            require_no_nulls(pep_col.as_ref(), "peptide", path, row_offset)?;
            require_no_nulls(tid_col.as_ref(), "target_id", path, row_offset)?;
            let ids = id_col
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow::anyhow!("column 'id' is not u32 in {path}"))?;
            let peps = pep_col
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| anyhow::anyhow!("column 'peptide' is not utf8 in {path}"))?;
            let tids = tid_col
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| anyhow::anyhow!("column 'target_id' is not i32 in {path}"))?;
            for k in 0..batch.num_rows() {
                if tids.value(k) < 0 {
                    state.insert(
                        ids.value(k),
                        composition_mass(peps.value(k)),
                        max_dense,
                        t.nrows,
                    );
                }
            }
            row_offset += batch.num_rows();
        }
        Ok(state)
    }

    fn insert(&mut self, id: u32, comp: Option<f64>, max_dense: usize, nrows: usize) {
        let idx = id as usize;
        if let TargetCompositions::Dense(v) = self {
            if idx <= max_dense {
                if idx >= v.len() {
                    v.resize(idx + 1, COMP_MISSING);
                }
                v[idx] = comp.unwrap_or(f64::NAN);
                return;
            }
            let mut map = HashMap::with_capacity(nrows / 2);
            for (i, &val) in v.iter().enumerate() {
                if val != COMP_MISSING {
                    map.insert(i as u32, (!val.is_nan()).then_some(val));
                }
            }
            *self = TargetCompositions::Sparse(map);
        }
        if let TargetCompositions::Sparse(map) = self {
            map.insert(id, comp);
        }
    }

    fn get(&self, id: u32) -> Option<Option<f64>> {
        match self {
            TargetCompositions::Dense(v) => {
                let &val = v.get(id as usize)?;
                if val == COMP_MISSING {
                    None
                } else if val.is_nan() {
                    Some(None)
                } else {
                    Some(Some(val))
                }
            }
            TargetCompositions::Sparse(map) => map.get(&id).copied(),
        }
    }
}

/// Borrow row `k` of a required string batch after `require_no_nulls` checked key validity,
/// refusing out-of-bounds dictionary keys or NULL dictionary values.
fn str_batch_value<'a>(
    view: &StrBatch<'a>,
    k: usize,
    name: &str,
    path: &str,
    row_offset: usize,
) -> Result<&'a str> {
    match view {
        StrBatch::Plain(a) => Ok(a.value(k)),
        StrBatch::Dict { keys, values, .. } => {
            let raw_key = keys[k];
            let key = usize::try_from(raw_key)
                .ok()
                .filter(|&i| i < values.len())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "column '{name}' has out-of-bounds dictionary key {raw_key} at row {} in {path}",
                        row_offset + k
                    )
                })?;
            if values.is_null(key) {
                return Err(anyhow::anyhow!(
                    "column '{name}' has a NULL at row {} in {path}, but it is a required column",
                    row_offset + k
                ));
            }
            Ok(values.value(key))
        }
    }
}

fn peptidoforms_arrow_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        Field::new("peptide_id", DataType::UInt32, false),
        Field::new("base_peptide_id", DataType::UInt32, false),
        Field::new("peptide", DataType::Utf8, false),
        Field::new("peptidoform", DataType::Utf8, false),
        Field::new("charge", DataType::Int32, false),
        Field::new("label", DataType::Utf8, false),
        Field::new("protein", DataType::Utf8, false),
    ]))
}

struct PeptidoformRow<'a> {
    id: u32,
    peptide_id: u32,
    base_peptide_id: u32,
    peptide: &'a str,
    peptidoform: &'a str,
    charge: i32,
    label: &'a str,
    protein: &'a str,
}

struct PeptidoformBatchBuilders {
    id: UInt32Builder,
    peptide_id: UInt32Builder,
    base_peptide_id: UInt32Builder,
    peptide: StringBuilder,
    peptidoform: StringBuilder,
    charge: Int32Builder,
    label: StringBuilder,
    protein: StringBuilder,
    len: usize,
}

impl PeptidoformBatchBuilders {
    fn new() -> Self {
        let cap = WRITE_TABLE_CHUNK_ROWS;
        Self {
            id: UInt32Builder::with_capacity(cap),
            peptide_id: UInt32Builder::with_capacity(cap),
            base_peptide_id: UInt32Builder::with_capacity(cap),
            peptide: StringBuilder::with_capacity(cap, cap * 16),
            peptidoform: StringBuilder::with_capacity(cap, cap * 24),
            charge: Int32Builder::with_capacity(cap),
            label: StringBuilder::with_capacity(cap, cap * 6),
            protein: StringBuilder::with_capacity(cap, cap * 16),
            len: 0,
        }
    }

    #[inline]
    fn push_row(&mut self, row: PeptidoformRow<'_>) {
        self.id.append_value(row.id);
        self.peptide_id.append_value(row.peptide_id);
        self.base_peptide_id.append_value(row.base_peptide_id);
        self.peptide.append_value(row.peptide);
        self.peptidoform.append_value(row.peptidoform);
        self.charge.append_value(row.charge);
        self.label.append_value(row.label);
        self.protein.append_value(row.protein);
        self.len += 1;
    }

    fn flush(
        &mut self,
        writer: &mut Option<BatchWriter>,
        out: &str,
        schema: &Arc<Schema>,
    ) -> Result<()> {
        if self.len == 0 {
            return Ok(());
        }
        let cap = WRITE_TABLE_CHUNK_ROWS;
        let id_arr = Arc::new(self.id.finish());
        self.id = UInt32Builder::with_capacity(cap);
        let peptide_id_arr = Arc::new(self.peptide_id.finish());
        self.peptide_id = UInt32Builder::with_capacity(cap);
        let base_peptide_id_arr = Arc::new(self.base_peptide_id.finish());
        self.base_peptide_id = UInt32Builder::with_capacity(cap);
        let peptide_arr = Arc::new(self.peptide.finish());
        self.peptide = StringBuilder::with_capacity(cap, cap * 16);
        let peptidoform_arr = Arc::new(self.peptidoform.finish());
        self.peptidoform = StringBuilder::with_capacity(cap, cap * 24);
        let charge_arr = Arc::new(self.charge.finish());
        self.charge = Int32Builder::with_capacity(cap);
        let label_arr = Arc::new(self.label.finish());
        self.label = StringBuilder::with_capacity(cap, cap * 6);
        let protein_arr = Arc::new(self.protein.finish());
        self.protein = StringBuilder::with_capacity(cap, cap * 16);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                id_arr,
                peptide_id_arr,
                base_peptide_id_arr,
                peptide_arr,
                peptidoform_arr,
                charge_arr,
                label_arr,
                protein_arr,
            ],
        )?;
        if writer.is_none() {
            *writer = Some(BatchWriter::with_options(
                out,
                schema.clone(),
                WriteOptions::new().content_hash(),
            )?);
        }
        writer.as_mut().expect("opened above").write(&batch)?;
        self.len = 0;
        Ok(())
    }
}

pub struct PeptidoformsParams<'a> {
    pub peptides: &'a str,
    pub out: &'a str,
    pub cfg: &'a PeptidoformsConfig,
}

/// The warning for a search on an imported library whose configuration sets library m/z
/// limits: they act while MuMDIA builds a library (peptidoforms, predict-frag), and an
/// imported library is used as it is. `None` when no limit is set or the library is built.
pub fn mz_limits_ignored_warning(cfg: &Config, library_input: bool) -> Option<String> {
    let set: Vec<&str> = [
        (
            "peptidoforms.precursor_mz_min",
            cfg.peptidoforms.precursor_mz_min,
        ),
        (
            "peptidoforms.precursor_mz_max",
            cfg.peptidoforms.precursor_mz_max,
        ),
        (
            "predict_frag.fragment_mz_min",
            cfg.predict_frag.fragment_mz_min,
        ),
        (
            "predict_frag.fragment_mz_max",
            cfg.predict_frag.fragment_mz_max,
        ),
    ]
    .into_iter()
    .filter_map(|(name, v)| v.map(|_| name))
    .collect();
    (library_input && !set.is_empty()).then(|| {
        format!(
            "{} only apply while MuMDIA builds a library from a FASTA; the imported library \
             is searched as it is (filter it with `mumdia sub-library` first)",
            set.join(", ")
        )
    })
}

/// Warn when the configured precursor m/z range leaves part of a run's isolation windows
/// uncovered: a library built with it has no precursor there, so whatever elutes in that
/// part of the windows cannot be identified. Reads `isolation_windows.parquet` (`lower`,
/// `upper`); no warning without a limit, or when the range covers every window.
pub fn warn_if_windows_outside_range(cfg: &PeptidoformsConfig, isolation_windows: &str) {
    let Some(range) = MzRange::of(cfg) else {
        return;
    };
    let span = TableFile::open(isolation_windows).and_then(|t| {
        let (lo, hi) = (t.f64("lower")?, t.f64("upper")?);
        Ok((
            lo.iter().copied().fold(f64::INFINITY, f64::min),
            hi.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ))
    });
    match span {
        Ok((lo, hi)) if lo.is_finite() && hi.is_finite() => {
            if lo < range.lo || hi > range.hi {
                warn!(
                    precursor_mz_min = ?cfg.precursor_mz_min,
                    precursor_mz_max = ?cfg.precursor_mz_max,
                    windows_lower = lo,
                    windows_upper = hi,
                    "the library's precursor m/z range does not cover this run's isolation \
                     windows; precursors in the uncovered part are not in a library built \
                     with it and cannot be identified"
                );
            }
        }
        Ok(_) => {}
        Err(e) => warn!(
            error = %e,
            path = isolation_windows,
            "could not read the isolation windows to check the precursor m/z range"
        ),
    }
}

const PAR_MIN_BATCH_ROWS: usize = 512;
const PAR_SLICE_ROWS: usize = 256;

struct CompiledRules<'a> {
    all_ascii: bool,
    fixed_lut: [Option<ResolvedMod<'a>>; 128],
    var_lut: Vec<Vec<ResolvedMod<'a>>>,
    non_ascii_fixed: BTreeMap<char, ResolvedMod<'a>>,
    non_ascii_var: BTreeMap<char, Vec<ResolvedMod<'a>>>,
    fixed_n_term: Option<(ModPosition, ResolvedMod<'a>)>,
    n_term_alts_internal: Vec<ResolvedMod<'a>>,
    n_term_alts_protein: Vec<ResolvedMod<'a>>,
}

impl<'a> CompiledRules<'a> {
    fn from_rules(rules: &Rules<'a>) -> Self {
        let resolve = |name: &'a str| -> ResolvedMod<'a> {
            (name, unimod_mass(name).expect("validated by known_mods"))
        };
        let all_ascii = rules
            .fixed
            .iter()
            .chain(&rules.variable)
            .all(|&(c, _)| c.is_ascii());
        let mut fixed_lut: [Option<ResolvedMod<'a>>; 128] = [None; 128];
        let mut non_ascii_fixed: BTreeMap<char, ResolvedMod<'a>> = BTreeMap::new();
        for &(residue, name) in &rules.fixed {
            let r = resolve(name);
            if residue.is_ascii() {
                fixed_lut[residue as usize] = Some(r);
            } else {
                non_ascii_fixed.insert(residue, r);
            }
        }
        let mut var_lut: Vec<Vec<ResolvedMod<'a>>> = vec![Vec::new(); 128];
        let mut non_ascii_var: BTreeMap<char, Vec<ResolvedMod<'a>>> = BTreeMap::new();
        for &(residue, name) in &rules.variable {
            let r = resolve(name);
            if residue.is_ascii() {
                var_lut[residue as usize].push(r);
            } else {
                non_ascii_var.entry(residue).or_default().push(r);
            }
        }
        let fixed_n_term = rules.fixed_n_term.map(|(pos, name)| (pos, resolve(name)));
        // Order-preserving, deduplicated N-terminal alternatives per protein-start state.
        let mut n_term_alts_internal: Vec<ResolvedMod<'a>> = Vec::new();
        let mut n_term_alts_protein: Vec<ResolvedMod<'a>> = Vec::new();
        for &(position, name) in &rules.variable_n_term {
            let r = resolve(name);
            if term_rule_applies(position, false)
                && !n_term_alts_internal.iter().any(|&(n, _)| n == name)
            {
                n_term_alts_internal.push(r);
            }
            if term_rule_applies(position, true)
                && !n_term_alts_protein.iter().any(|&(n, _)| n == name)
            {
                n_term_alts_protein.push(r);
            }
        }
        Self {
            all_ascii,
            fixed_lut,
            var_lut,
            non_ascii_fixed,
            non_ascii_var,
            fixed_n_term,
            n_term_alts_internal,
            n_term_alts_protein,
        }
    }
}

#[inline]
fn merge_sorted_mods<'a>(
    fixed: &[(usize, ResolvedMod<'a>)],
    combo: &[(usize, ResolvedMod<'a>)],
    out: &mut Vec<(usize, ResolvedMod<'a>)>,
) {
    out.clear();
    out.reserve(fixed.len() + combo.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < fixed.len() && j < combo.len() {
        if fixed[i].0 <= combo[j].0 {
            out.push(fixed[i]);
            i += 1;
        } else {
            out.push(combo[j]);
            j += 1;
        }
    }
    out.extend_from_slice(&fixed[i..]);
    out.extend_from_slice(&combo[j..]);
}

#[inline]
fn charge_bounds(cfg: &PeptidoformsConfig, pep: &str) -> (i32, i32) {
    // Composition-based precursor charge range (opt-in). The maximum charge a peptide can
    // physically hold is one proton on the N-terminus plus one per basic residue (Arg, His,
    // Lys); when enabled, emit charges 1..=cap and ignore the fixed charge_min/charge_max.
    if cfg.charge_by_basic_residues {
        let n_basic = pep
            .bytes()
            .filter(|b| matches!(b, b'R' | b'H' | b'K'))
            .count() as i32;
        (1, 1 + n_basic)
    } else {
        (cfg.charge_min, cfg.charge_max)
    }
}

fn resolve_pair_composition(
    row_pep_id: u32,
    pep: &str,
    tid: i32,
    last_target: &mut Option<(u32, Option<f64>)>,
    fallback: &mut Option<TargetCompositions>,
    table: &TableFile,
    path: &str,
) -> Result<Option<f64>> {
    if tid < 0 {
        let comp = composition_mass(pep);
        *last_target = Some((row_pep_id, comp));
        Ok(comp)
    } else {
        let want = tid as u32;
        match *last_target {
            Some((id, comp)) if id == want => Ok(comp),
            _ => {
                if fallback.is_none() {
                    *fallback = Some(TargetCompositions::build(table, path)?);
                }
                Ok(fallback
                    .as_ref()
                    .expect("populated above")
                    .get(want)
                    .unwrap_or_else(|| composition_mass(pep)))
            }
        }
    }
}

fn populate_sites<'c, 'r>(
    compiled: &'r CompiledRules<'c>,
    pep: &str,
    row_starts_protein: bool,
    fixed_buf: &mut Vec<(usize, ResolvedMod<'c>)>,
    var_sites_buf: &mut Vec<(usize, &'r [ResolvedMod<'c>])>,
) {
    fixed_buf.clear();
    if let Some((position, rmod)) = compiled.fixed_n_term {
        if term_rule_applies(position, row_starts_protein) {
            fixed_buf.push((N_TERM_SLOT, rmod));
        }
    }
    var_sites_buf.clear();
    let n_term_alts = if row_starts_protein {
        compiled.n_term_alts_protein.as_slice()
    } else {
        compiled.n_term_alts_internal.as_slice()
    };
    if !n_term_alts.is_empty() {
        var_sites_buf.push((N_TERM_SLOT, n_term_alts));
    }
    if compiled.all_ascii && pep.is_ascii() {
        for (i, b) in pep.bytes().enumerate() {
            let slot = residue_slot(i);
            if let Some(rmod) = compiled.fixed_lut[b as usize] {
                fixed_buf.push((slot, rmod));
            }
            let alts = compiled.var_lut[b as usize].as_slice();
            if !alts.is_empty() {
                var_sites_buf.push((slot, alts));
            }
        }
    } else {
        for (i, c) in pep.chars().enumerate() {
            let slot = residue_slot(i);
            if c.is_ascii() {
                if let Some(rmod) = compiled.fixed_lut[c as usize] {
                    fixed_buf.push((slot, rmod));
                }
                let alts = compiled.var_lut[c as usize].as_slice();
                if !alts.is_empty() {
                    var_sites_buf.push((slot, alts));
                }
            } else {
                if let Some(&rmod) = compiled.non_ascii_fixed.get(&c) {
                    fixed_buf.push((slot, rmod));
                }
                if let Some(alts) = compiled.non_ascii_var.get(&c) {
                    var_sites_buf.push((slot, alts.as_slice()));
                }
            }
        }
    }
}

#[inline]
fn next_row_id(next: &mut u64) -> Result<u32> {
    let id = u32::try_from(*next).map_err(|_| {
        anyhow::anyhow!(
            "peptidoforms: more than {} peptidoform rows, which their id \
             column cannot number; narrow the search space (variable \
             modifications, charge range, digest) or split the FASTA",
            u32::MAX
        )
    })?;
    *next += 1;
    Ok(id)
}

struct FormRun {
    /// Byte span in `SliceOut::pf_bytes`; `pf_len == 0` means unmodified (`pep`).
    pf_start: u64,
    pf_len: u32,
    has_n_term: bool,
    n_charges: u32,
}

struct PeptideRun {
    /// Index of the input row within the current `RecordBatch`.
    k: u32,
    form_start: u32,
    form_len: u32,
}

struct SliceOut {
    runs: Vec<PeptideRun>,
    forms: Vec<FormRun>,
    charges: Vec<i32>,
    pf_bytes: Vec<u8>,
    n_enumerated: u64,
    n_out_of_range: u64,
}

struct WorkerScratch<'c, 'r> {
    fixed_buf: Vec<(usize, ResolvedMod<'c>)>,
    var_sites_buf: Vec<(usize, &'r [ResolvedMod<'c>])>,
    combo_buf: Vec<(usize, ResolvedMod<'c>)>,
    combo_idx: Vec<usize>,
    mods_buf: Vec<(usize, ResolvedMod<'c>)>,
    form_buf: String,
    mod_masses_buf: Vec<f64>,
}

impl<'c, 'r> WorkerScratch<'c, 'r> {
    fn new() -> Self {
        Self {
            fixed_buf: Vec::new(),
            var_sites_buf: Vec::new(),
            combo_buf: Vec::new(),
            combo_idx: Vec::new(),
            mods_buf: Vec::new(),
            form_buf: String::with_capacity(64),
            mod_masses_buf: Vec::new(),
        }
    }
}

struct ExpandCtx<'c, 'r, 'b> {
    compiled: &'r CompiledRules<'c>,
    cfg: &'b PeptidoformsConfig,
    mz_range: Option<MzRange>,
    peps: &'b StringArray,
    nterms: Option<&'b BooleanArray>,
    pair_comps: &'b [Option<f64>],
}

fn expand_slice<'c, 'r>(
    ctx: &ExpandCtx<'c, 'r, '_>,
    range: std::ops::Range<usize>,
    scratch: &mut WorkerScratch<'c, 'r>,
) -> Result<SliceOut> {
    let mut out = SliceOut {
        runs: Vec::with_capacity(range.len()),
        forms: Vec::new(),
        charges: Vec::new(),
        pf_bytes: Vec::new(),
        n_enumerated: 0,
        n_out_of_range: 0,
    };
    for k in range {
        let pep = ctx.peps.value(k);
        let row_starts_protein = ctx.nterms.is_some_and(|a| a.value(k));
        let (z_lo, z_hi) = charge_bounds(ctx.cfg, pep);
        let pair_comp = ctx.pair_comps.get(k).copied().flatten();
        populate_sites(
            ctx.compiled,
            pep,
            row_starts_protein,
            &mut scratch.fixed_buf,
            &mut scratch.var_sites_buf,
        );
        let run_form_start = out.forms.len();
        let fixed_buf = &scratch.fixed_buf;
        let mods_buf = &mut scratch.mods_buf;
        let form_buf = &mut scratch.form_buf;
        let mod_masses_buf = &mut scratch.mod_masses_buf;
        for_each_variable_combo(
            &scratch.var_sites_buf,
            ctx.cfg.max_variable_mods,
            &mut scratch.combo_buf,
            &mut scratch.combo_idx,
            &mut |combo| {
                merge_sorted_mods(fixed_buf, combo, mods_buf);
                let has_n_term = mods_buf
                    .first()
                    .is_some_and(|(slot, _)| *slot == N_TERM_SLOT);
                let neutral_opt = pair_comp.map(|comp| {
                    mod_masses_buf.clear();
                    for &(_, (_, mass)) in mods_buf.iter() {
                        mod_masses_buf.push(mass);
                    }
                    mod_masses_buf.sort_by(f64::total_cmp);
                    WATER + comp + mod_masses_buf.iter().sum::<f64>()
                });
                let form_start_idx = out.charges.len();
                let mut wrote_form = false;
                let mut pf_start = 0u64;
                let mut pf_len = 0u32;
                for z in z_lo..=z_hi {
                    if let Some(mz_r) = ctx.mz_range {
                        out.n_enumerated += 1;
                        if let Some(neutral) = neutral_opt {
                            if !mz_r.contains(mass_to_mz(neutral, z)) {
                                out.n_out_of_range += 1;
                                continue;
                            }
                        }
                    }
                    if !wrote_form && !mods_buf.is_empty() {
                        write_proforma_resolved_into(pep, mods_buf, form_buf);
                        pf_start = out.pf_bytes.len() as u64;
                        pf_len = u32::try_from(form_buf.len()).map_err(|_| {
                            anyhow::anyhow!(
                                "peptidoforms: formatted peptidoform exceeds {} bytes",
                                u32::MAX
                            )
                        })?;
                        out.pf_bytes.extend_from_slice(form_buf.as_bytes());
                        wrote_form = true;
                    }
                    out.charges.push(z);
                }
                let n_charges = (out.charges.len() - form_start_idx) as u32;
                if n_charges > 0 {
                    out.forms.push(FormRun {
                        pf_start,
                        pf_len,
                        has_n_term,
                        n_charges,
                    });
                }
                Ok(())
            },
        )?;
        let form_len = out.forms.len() - run_form_start;
        if form_len > 0 {
            out.runs.push(PeptideRun {
                k: k as u32,
                form_start: u32::try_from(run_form_start).map_err(|_| {
                    anyhow::anyhow!("peptidoforms: slice form count exceeds u32::MAX")
                })?,
                form_len: u32::try_from(form_len).map_err(|_| {
                    anyhow::anyhow!("peptidoforms: peptide form count exceeds u32::MAX")
                })?,
            });
        }
    }
    Ok(out)
}

pub fn run(p: PeptidoformsParams) -> Result<u64> {
    run_hashed(p).map(|w| w.rows)
}

/// [`run`], returning the output's row count and the content hash its report records, so
/// an orchestrator can record the artifact without reading and hashing it again.
pub fn run_hashed(p: PeptidoformsParams) -> Result<Written> {
    let t0 = Instant::now();
    let rules = validated_rules(p.cfg)?;
    let t = TableFile::open(p.peptides)?;
    // The digest's protein N-terminus flag, needed only by a protein-N-terminal rule. A
    // table without it was digested without such a rule, and reading every peptide as
    // internal would silently search no terminal form at all.
    let need_protein_flag = rules.needs_protein_flag();
    if need_protein_flag && !t.has_column("protein_n_term") {
        anyhow::bail!(
            "{}: no protein_n_term column, so it was digested without a protein \
             N-terminal modification rule. Run digest again with this configuration \
             (a rule with position protein_n_term makes the digest record the flag)",
            p.peptides
        );
    }
    let mut n_term_rows = 0u64;

    // Precompute ASCII lookup tables, non-ASCII fallback maps, and monoisotopic masses once.
    let compiled = CompiledRules::from_rules(&rules);

    // The precursor m/z limits, when set. Normal paired inputs hit the 16-byte `last_target`
    // cache; out-of-order inputs lazily build `fallback` once.
    let mz_range = MzRange::of(p.cfg);
    let mut last_target: Option<(u32, Option<f64>)> = None;
    let mut fallback: Option<TargetCompositions> = None;
    let mut n_out_of_range = 0u64;
    let mut n_enumerated = 0u64;

    let mut cols = vec!["id", "peptide", "protein", "label", "target_id"];
    if need_protein_flag {
        cols.push("protein_n_term");
    }
    let reader = t.batches_dict(Some(&cols), WRITE_TABLE_CHUNK_ROWS, &["label", "protein"])?;
    let in_schema = reader.schema();
    let id_i = in_schema.index_of("id")?;
    let pep_i = in_schema.index_of("peptide")?;
    let prot_i = in_schema.index_of("protein")?;
    let label_i = in_schema.index_of("label")?;
    let tid_i = in_schema.index_of("target_id")?;
    let nterm_i = need_protein_flag
        .then(|| in_schema.index_of("protein_n_term"))
        .transpose()?;

    let arrow_schema = peptidoforms_arrow_schema();
    let mut builders = PeptidoformBatchBuilders::new();
    let mut writer: Option<BatchWriter> = None;
    let mut next: u64 = 0;

    // Reusable per-row scratch buffers hoisted outside the batch loop for the serial path.
    let mut serial_scratch = WorkerScratch::new();
    let mut pair_comps: Vec<Option<f64>> = Vec::new();
    let n_threads = rayon::current_num_threads();

    let mut row_offset = 0usize;
    for batch in reader {
        let batch = batch?;
        let id_col = batch.column(id_i);
        let pep_col = batch.column(pep_i);
        let prot_col = batch.column(prot_i);
        let label_col = batch.column(label_i);
        let tid_col = batch.column(tid_i);
        require_no_nulls(id_col.as_ref(), "id", p.peptides, row_offset)?;
        require_no_nulls(pep_col.as_ref(), "peptide", p.peptides, row_offset)?;
        require_no_nulls(prot_col.as_ref(), "protein", p.peptides, row_offset)?;
        require_no_nulls(label_col.as_ref(), "label", p.peptides, row_offset)?;
        require_no_nulls(tid_col.as_ref(), "target_id", p.peptides, row_offset)?;
        let ids = id_col
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'id' is not u32 in {}", p.peptides))?;
        let peps = pep_col
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| anyhow::anyhow!("column 'peptide' is not utf8 in {}", p.peptides))?;
        let prot_view = StrBatch::of(prot_col)
            .ok_or_else(|| anyhow::anyhow!("column 'protein' is not utf8 in {}", p.peptides))?;
        let label_view = StrBatch::of(label_col)
            .ok_or_else(|| anyhow::anyhow!("column 'label' is not utf8 in {}", p.peptides))?;
        let tids = tid_col
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'target_id' is not i32 in {}", p.peptides))?;
        let nterms = match nterm_i {
            Some(i) => {
                let col = batch.column(i);
                require_no_nulls(col.as_ref(), "protein_n_term", p.peptides, row_offset)?;
                Some(col.as_any().downcast_ref::<BooleanArray>().ok_or_else(|| {
                    anyhow::anyhow!("column 'protein_n_term' is not bool in {}", p.peptides)
                })?)
            }
            None => None,
        };

        let n_rows = batch.num_rows();
        if n_threads <= 1 || n_rows < PAR_MIN_BATCH_ROWS {
            for k in 0..n_rows {
                let row_pep_id = ids.value(k);
                let pep = peps.value(k);
                let row_prot = str_batch_value(&prot_view, k, "protein", p.peptides, row_offset)?;
                let row_label = str_batch_value(&label_view, k, "label", p.peptides, row_offset)?;
                let tid = tids.value(k);
                let row_starts_protein = nterms.is_some_and(|a| a.value(k));
                let (z_lo, z_hi) = charge_bounds(p.cfg, pep);
                let base_pep_id = if tid >= 0 { tid as u32 } else { row_pep_id };
                let pair_comp = if mz_range.is_some() {
                    resolve_pair_composition(
                        row_pep_id,
                        pep,
                        tid,
                        &mut last_target,
                        &mut fallback,
                        &t,
                        p.peptides,
                    )?
                } else {
                    None
                };

                populate_sites(
                    &compiled,
                    pep,
                    row_starts_protein,
                    &mut serial_scratch.fixed_buf,
                    &mut serial_scratch.var_sites_buf,
                );
                let fixed_buf = &serial_scratch.fixed_buf;
                let mods_buf = &mut serial_scratch.mods_buf;
                let form_buf = &mut serial_scratch.form_buf;
                let mod_masses_buf = &mut serial_scratch.mod_masses_buf;
                for_each_variable_combo(
                    &serial_scratch.var_sites_buf,
                    p.cfg.max_variable_mods,
                    &mut serial_scratch.combo_buf,
                    &mut serial_scratch.combo_idx,
                    &mut |combo| {
                        merge_sorted_mods(fixed_buf, combo, mods_buf);
                        let has_n_term = mods_buf
                            .first()
                            .is_some_and(|(slot, _)| *slot == N_TERM_SLOT);
                        let neutral_opt = pair_comp.map(|comp| {
                            mod_masses_buf.clear();
                            for &(_, (_, mass)) in mods_buf.iter() {
                                mod_masses_buf.push(mass);
                            }
                            mod_masses_buf.sort_by(f64::total_cmp);
                            WATER + comp + mod_masses_buf.iter().sum::<f64>()
                        });
                        let mut wrote_form = false;
                        for z in z_lo..=z_hi {
                            if let Some(range) = mz_range {
                                n_enumerated += 1;
                                if let Some(neutral) = neutral_opt {
                                    if !range.contains(mass_to_mz(neutral, z)) {
                                        n_out_of_range += 1;
                                        continue;
                                    }
                                }
                            }
                            if !wrote_form && !mods_buf.is_empty() {
                                write_proforma_resolved_into(pep, mods_buf, form_buf);
                                wrote_form = true;
                            }
                            let id = next_row_id(&mut next)?;
                            let form_str = if mods_buf.is_empty() {
                                pep
                            } else {
                                form_buf.as_str()
                            };
                            builders.push_row(PeptidoformRow {
                                id,
                                peptide_id: row_pep_id,
                                base_peptide_id: base_pep_id,
                                peptide: pep,
                                peptidoform: form_str,
                                charge: z,
                                label: row_label,
                                protein: row_prot,
                            });
                            n_term_rows += u64::from(has_n_term);
                            if builders.len == WRITE_TABLE_CHUNK_ROWS {
                                builders.flush(&mut writer, p.out, &arrow_schema)?;
                            }
                        }
                        Ok(())
                    },
                )?;
            }
        } else {
            // Validate dictionary keys and resolve paired target compositions serially in
            // file order before dispatching bounded slices to Rayon.
            let mut row_prots = Vec::with_capacity(n_rows);
            let mut row_labels = Vec::with_capacity(n_rows);
            pair_comps.clear();
            if mz_range.is_some() {
                pair_comps.reserve(n_rows);
            }
            for k in 0..n_rows {
                let row_pep_id = ids.value(k);
                let pep = peps.value(k);
                row_prots.push(str_batch_value(
                    &prot_view, k, "protein", p.peptides, row_offset,
                )?);
                row_labels.push(str_batch_value(
                    &label_view,
                    k,
                    "label",
                    p.peptides,
                    row_offset,
                )?);
                if mz_range.is_some() {
                    pair_comps.push(resolve_pair_composition(
                        row_pep_id,
                        pep,
                        tids.value(k),
                        &mut last_target,
                        &mut fallback,
                        &t,
                        p.peptides,
                    )?);
                }
            }
            let ctx = ExpandCtx {
                compiled: &compiled,
                cfg: p.cfg,
                mz_range,
                peps,
                nterms,
                pair_comps: &pair_comps,
            };
            let sub_rows = (n_threads * 4 * PAR_SLICE_ROWS).min(n_rows);
            for sub_start in (0..n_rows).step_by(sub_rows) {
                let sub_end = (sub_start + sub_rows).min(n_rows);
                let sub_len = sub_end - sub_start;
                let slice_len = (sub_len / (n_threads * 4)).clamp(1, PAR_SLICE_ROWS);
                let ranges: Vec<std::ops::Range<usize>> = (sub_start..sub_end)
                    .step_by(slice_len)
                    .map(|s| s..(s + slice_len).min(sub_end))
                    .collect();
                let slices: Vec<Result<SliceOut>> = ranges
                    .into_par_iter()
                    .map_init(WorkerScratch::new, |scratch, range| {
                        expand_slice(&ctx, range, scratch)
                    })
                    .collect();
                for slice_res in slices {
                    let slice = slice_res?;
                    n_enumerated += slice.n_enumerated;
                    n_out_of_range += slice.n_out_of_range;
                    let mut c_idx = 0usize;
                    for run in &slice.runs {
                        let k = run.k as usize;
                        let row_pep_id = ids.value(k);
                        let pep = peps.value(k);
                        let tid = tids.value(k);
                        let base_pep_id = if tid >= 0 { tid as u32 } else { row_pep_id };
                        let row_prot = row_prots[k];
                        let row_label = row_labels[k];
                        let f_start = run.form_start as usize;
                        let f_end = f_start + run.form_len as usize;
                        for form in &slice.forms[f_start..f_end] {
                            let form_str = if form.pf_len == 0 {
                                pep
                            } else {
                                let s = form.pf_start as usize;
                                let e = s + form.pf_len as usize;
                                std::str::from_utf8(&slice.pf_bytes[s..e]).expect("valid utf8")
                            };
                            let n_z = form.n_charges as usize;
                            for &z in &slice.charges[c_idx..c_idx + n_z] {
                                let id = next_row_id(&mut next)?;
                                builders.push_row(PeptidoformRow {
                                    id,
                                    peptide_id: row_pep_id,
                                    base_peptide_id: base_pep_id,
                                    peptide: pep,
                                    peptidoform: form_str,
                                    charge: z,
                                    label: row_label,
                                    protein: row_prot,
                                });
                                n_term_rows += u64::from(form.has_n_term);
                                if builders.len == WRITE_TABLE_CHUNK_ROWS {
                                    builders.flush(&mut writer, p.out, &arrow_schema)?;
                                }
                            }
                            c_idx += n_z;
                        }
                    }
                }
            }
        }
        row_offset += n_rows;
    }

    if let Some(range) = mz_range {
        if next == 0 && n_enumerated > 0 {
            anyhow::bail!(
                "peptidoforms: the precursor m/z range [{}, {}] excludes all {n_enumerated} \
                 charge states of these peptides (charges {}..={}); widen \
                 peptidoforms.precursor_mz_min / precursor_mz_max, the charge range or the \
                 digest length range",
                range.lo,
                range.hi,
                p.cfg.charge_min,
                p.cfg.charge_max
            );
        }
        let share = if n_enumerated > 0 {
            n_out_of_range as f64 / n_enumerated as f64
        } else {
            0.0
        };
        info!(
            precursor_mz_min = ?p.cfg.precursor_mz_min,
            precursor_mz_max = ?p.cfg.precursor_mz_max,
            out_of_range = n_out_of_range,
            enumerated = n_enumerated,
            share_dropped = %format!("{:.1}%", share * 100.0),
            "peptidoforms: charge states outside the precursor m/z range were not emitted"
        );
    }

    // Flush the trailing chunk, or open an empty file so a 0-row input keeps its 8-column schema.
    builders.flush(&mut writer, p.out, &arrow_schema)?;
    let writer = match writer {
        Some(w) => w,
        None => BatchWriter::with_options(p.out, arrow_schema, WriteOptions::new().content_hash())?,
    };
    let file = writer.close_hashed()?;
    let rows = file.rows;

    let elapsed = t0.elapsed().as_millis();
    let show = |m: &ResidueMod| {
        if m.position.is_anywhere() {
            format!("{}:{}", m.residue, m.name)
        } else {
            format!("{}:{}", m.position.name(), m.name)
        }
    };
    let mut stats = std::collections::BTreeMap::new();
    if rules.has_n_term() {
        // Recorded only with a terminal rule, so every other report is what it was.
        stats.insert("n_term_modified_rows".to_string(), json!(n_term_rows));
    }
    let mut params = json!({
        "fixed_mods": p.cfg.fixed_mods.iter().map(show).collect::<Vec<_>>(),
        "variable_mods": p.cfg.variable_mods.iter().map(show).collect::<Vec<_>>(),
        "max_variable_mods": p.cfg.max_variable_mods,
        "charges": format!("{}..{}", p.cfg.charge_min, p.cfg.charge_max),
    });
    if mz_range.is_some() {
        // Recorded only with a limit, so every other report is what it was.
        params["precursor_mz_min"] = json!(p.cfg.precursor_mz_min);
        params["precursor_mz_max"] = json!(p.cfg.precursor_mz_max);
        stats.insert("out_of_mz_range_rows".to_string(), json!(n_out_of_range));
    }
    let report = ArtifactReport {
        logical_name: artifact::PEPTIDOFORMS.0.to_string(),
        schema_name: artifact::PEPTIDOFORMS.0.to_string(),
        schema_version: artifact::PEPTIDOFORMS.1,
        stage: "peptidoforms".to_string(),
        rows,
        content_hash: file.content_hash,
        params,
        stats,
        model_identity: None,
        elapsed_ms: elapsed,
    };
    report.write_for(p.out)?;

    info!(rows, elapsed_ms = elapsed, "peptidoforms: done");
    const LARGE_PEPTIDOFORMS_WARN: u64 = 30_000_000;
    if rows > LARGE_PEPTIDOFORMS_WARN {
        warn!(
            rows,
            threshold = LARGE_PEPTIDOFORMS_WARN,
            "peptidoforms: library holds {rows} precursors (>{LARGE_PEPTIDOFORMS_WARN}); \
             unbanded extraction may require large memory. Consider narrowing \
             peptidoforms.precursor_mz_min/max, digest.min_len..max_len, \
             peptidoforms.max_variable_mods, or setting groups.window_groups = \"auto\""
        );
    }
    Ok(report.written())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proforma_places_mods() {
        let s = proforma(
            "PEPCM",
            &[
                (residue_slot(3), "Carbamidomethyl"),
                (residue_slot(4), "Oxidation"),
            ],
        );
        assert_eq!(s, "PEPC[Carbamidomethyl]M[Oxidation]");
    }

    /// The N-terminal group is written before the first residue with a dash, and a
    /// modification on that first residue still follows it.
    #[test]
    fn proforma_writes_the_n_terminal_group() {
        assert_eq!(proforma("SEK", &[(N_TERM_SLOT, "Acetyl")]), "[Acetyl]-SEK");
        assert_eq!(
            proforma(
                "SEK",
                &[(N_TERM_SLOT, "Acetyl"), (residue_slot(0), "Phospho")]
            ),
            "[Acetyl]-S[Phospho]EK"
        );
    }

    #[test]
    fn combos_bounded() {
        let sites = vec![
            (1usize, vec!["Oxidation"]),
            (4, vec!["Oxidation"]),
            (7, vec!["Oxidation"]),
        ];
        // max 1 variable mod -> empty + 3 singles = 4
        assert_eq!(variable_combos(&sites, 1).len(), 4);
        // max 2 -> empty + 3 singles + 3 pairs = 7
        assert_eq!(variable_combos(&sites, 2).len(), 7);
    }

    #[test]
    fn default_rules_and_form_order_are_preserved() {
        let cfg = PeptidoformsConfig::default();
        let rules = validated_rules(&cfg).unwrap();
        assert_eq!(rules.fixed, vec![('C', "Carbamidomethyl")]);
        assert_eq!(rules.variable, vec![('M', "Oxidation")]);
        assert!(!rules.has_n_term());
        assert!(!cfg.has_protein_n_term_rule());

        let sites = vec![(1usize, vec!["Oxidation"]), (4usize, vec!["Oxidation"])];
        assert_eq!(
            variable_combos(&sites, cfg.max_variable_mods),
            vec![vec![], vec![(1, "Oxidation")], vec![(4, "Oxidation")],]
        );
    }

    #[test]
    fn same_site_alternatives_never_stack_and_are_deterministic() {
        let sites = vec![(1usize, vec!["Oxidation", "Acetyl"]), (4, vec!["Phospho"])];
        let combos = variable_combos(&sites, 2);
        assert_eq!(
            combos,
            vec![
                vec![],
                vec![(1, "Oxidation")],
                vec![(1, "Acetyl")],
                vec![(4, "Phospho")],
                vec![(1, "Oxidation"), (4, "Phospho")],
                vec![(1, "Acetyl"), (4, "Phospho")],
            ]
        );
        assert!(combos.iter().all(|combo| {
            let positions: HashSet<usize> = combo.iter().map(|(position, _)| *position).collect();
            positions.len() == combo.len()
        }));
    }

    #[test]
    fn homocysteine_thiolactone_on_lysine_is_a_known_variable_modification() {
        // Issue #234: N-homocysteinylation (UniMod 1270) offered as a variable K site.
        let mut cfg = PeptidoformsConfig::default();
        cfg.variable_mods.push(ResidueMod {
            residue: 'K',
            name: "HCysThiolactone".to_string(),
            position: ModPosition::Anywhere,
        });
        let rules = validated_rules(&cfg).unwrap();
        assert_eq!(
            rules.variable,
            vec![('M', "Oxidation"), ('K', "HCysThiolactone")]
        );
        let sites = vec![(residue_slot(4), vec!["HCysThiolactone"])];
        let forms: Vec<String> = variable_combos(&sites, 1)
            .iter()
            .map(|c| proforma("PEPTKIDER", c))
            .collect();
        assert_eq!(forms, vec!["PEPTKIDER", "PEPTK[HCysThiolactone]IDER"]);
        let delta = mumdia_core::mass::parse_peptidoform(&forms[1])
            .unwrap()
            .neutral_mass()
            - mumdia_core::mass::parse_peptidoform(&forms[0])
                .unwrap()
                .neutral_mass();
        assert!((delta - 117.024_835).abs() < 1e-5, "delta = {delta}");
    }

    #[test]
    fn skip_policy_removes_unknown_modification() {
        let mut cfg = PeptidoformsConfig::default();
        cfg.variable_mods.push(ResidueMod {
            residue: 'M',
            name: "DefinitelyNotAUnimodName".to_string(),
            position: ModPosition::Anywhere,
        });
        cfg.unknown_modification = UnknownModPolicy::Skip;
        let rules = validated_rules(&cfg).unwrap();
        assert_eq!(rules.variable, vec![('M', "Oxidation")]);
    }

    #[test]
    fn fixed_stacking_and_fixed_variable_overlap_are_rejected() {
        let mut stacked = PeptidoformsConfig::default();
        stacked.fixed_mods.push(ResidueMod {
            residue: 'C',
            name: "Oxidation".to_string(),
            position: ModPosition::Anywhere,
        });
        let err = validated_rules(&stacked).unwrap_err().to_string();
        assert!(err.contains("multiple fixed modifications"));

        let mut overlap = PeptidoformsConfig::default();
        overlap.variable_mods.push(ResidueMod {
            residue: 'C',
            name: "Oxidation".to_string(),
            position: ModPosition::Anywhere,
        });
        let err = validated_rules(&overlap).unwrap_err().to_string();
        assert!(err.contains("fixed-variable stacking"));
    }

    #[test]
    fn invalid_charges_and_wildcard_modifications_are_rejected() {
        let zero_charge = PeptidoformsConfig {
            charge_min: 0,
            ..PeptidoformsConfig::default()
        };
        assert!(validated_rules(&zero_charge)
            .unwrap_err()
            .to_string()
            .contains("charge_min must be >= 1"));

        let reversed = PeptidoformsConfig {
            charge_min: 4,
            charge_max: 3,
            ..PeptidoformsConfig::default()
        };
        assert!(validated_rules(&reversed)
            .unwrap_err()
            .to_string()
            .contains("charge range is empty"));

        let mut wildcard = PeptidoformsConfig::default();
        wildcard.variable_mods.push(ResidueMod {
            residue: '*',
            name: "Oxidation".to_string(),
            position: ModPosition::Anywhere,
        });
        assert!(validated_rules(&wildcard)
            .unwrap_err()
            .to_string()
            .contains("unsupported '*' residue"));
    }

    fn term(name: &str, residue: char, position: ModPosition) -> ResidueMod {
        ResidueMod {
            residue,
            name: name.to_string(),
            position,
        }
    }

    /// Acetyl at the protein N-terminus as a variable rule on top of the defaults.
    fn acetyl_cfg(max_variable_mods: usize) -> PeptidoformsConfig {
        let mut cfg = PeptidoformsConfig {
            max_variable_mods,
            charge_min: 2,
            charge_max: 2,
            ..PeptidoformsConfig::default()
        };
        cfg.variable_mods
            .push(term("Acetyl", '*', ModPosition::ProteinNTerm));
        cfg
    }

    #[test]
    fn terminal_rule_conflicts_are_refused() {
        let msg = |cfg: &PeptidoformsConfig| validated_rules(cfg).unwrap_err().to_string();
        // A fixed and a variable rule on the one N-terminus.
        let mut both = acetyl_cfg(1);
        both.fixed_mods
            .push(term("Propionyl", '*', ModPosition::PeptideNTerm));
        assert!(msg(&both).contains("cannot be combined"), "{}", msg(&both));
        // Two fixed N-terminal groups.
        let mut two = PeptidoformsConfig::default();
        two.fixed_mods
            .push(term("Acetyl", '*', ModPosition::ProteinNTerm));
        two.fixed_mods
            .push(term("Propionyl", '*', ModPosition::PeptideNTerm));
        assert!(msg(&two).contains("two fixed N-terminal"), "{}", msg(&two));
        // A terminal rule restricted to one residue.
        let mut restricted = PeptidoformsConfig::default();
        restricted
            .variable_mods
            .push(term("Acetyl", 'S', ModPosition::ProteinNTerm));
        assert!(
            msg(&restricted).contains("takes residue '*'"),
            "{}",
            msg(&restricted)
        );
        // The C-terminal positions.
        for position in [ModPosition::PeptideCTerm, ModPosition::ProteinCTerm] {
            let mut c_term = PeptidoformsConfig::default();
            c_term.variable_mods.push(term("Amidated", '*', position));
            assert!(msg(&c_term).contains("C-terminal"), "{}", msg(&c_term));
        }
        // The same checks at configuration load.
        let json = r#"{"peptidoforms":{"variable_mods":[
            {"residue":"*","name":"Acetyl","position":"protein_c_term"}]}}"#;
        assert!(mumdia_core::config::Config::from_json(json).is_err());
        let json = r#"{"peptidoforms":{"variable_mods":[
            {"residue":"*","name":"Acetyl","position":"protein_n_term"}]}}"#;
        let cfg = mumdia_core::config::Config::from_json(json).unwrap();
        assert!(cfg.peptidoforms.has_protein_n_term_rule());
        // A variable residue Acetyl on S and an N-terminal one are different sites.
        let mut residue_and_term = acetyl_cfg(2);
        residue_and_term
            .variable_mods
            .push(term("Phospho", 'S', ModPosition::Anywhere));
        let rules = validated_rules(&residue_and_term).unwrap();
        assert_eq!(
            rules.variable_n_term,
            vec![(ModPosition::ProteinNTerm, "Acetyl")]
        );
        assert_eq!(rules.variable, vec![('M', "Oxidation"), ('S', "Phospho")]);
    }

    /// Expand a hand-written peptides table (`peptide`, `label`, flag) and return
    /// (peptidoform, label) per row.
    fn expand(
        tag: &str,
        rows: &[(&str, &str, bool)],
        cfg: &PeptidoformsConfig,
        with_flag: bool,
    ) -> Result<Vec<(String, String)>> {
        expand_charged(tag, rows, cfg, with_flag)
            .map(|v| v.into_iter().map(|(f, l, _, _)| (f, l)).collect())
    }

    /// [`expand`], returning (peptidoform, label, charge, base_peptide_id) per row.
    fn expand_charged(
        tag: &str,
        rows: &[(&str, &str, bool)],
        cfg: &PeptidoformsConfig,
        with_flag: bool,
    ) -> Result<Vec<(String, String, i32, u32)>> {
        let dir = std::env::temp_dir().join(format!("mumdia_pfx_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = |n: &str| dir.join(n).to_string_lossy().into_owned();
        let n = rows.len();
        let mut target_id = Vec::with_capacity(n);
        let mut last_target = -1i32;
        for (i, r) in rows.iter().enumerate() {
            if r.1 == "target" {
                last_target = i as i32;
                target_id.push(-1);
            } else {
                target_id.push(last_target);
            }
        }
        let mut cols = vec![
            Col::U32("id".into(), (0..n as u32).collect()),
            Col::Str(
                "peptide".into(),
                rows.iter().map(|r| r.0.to_string()).collect(),
            ),
            Col::Str(
                "protein".into(),
                rows.iter().map(|_| "P1".to_string()).collect(),
            ),
            Col::I32("start".into(), vec![0; n]),
            Col::I32("end".into(), vec![0; n]),
            Col::Str(
                "label".into(),
                rows.iter().map(|r| r.1.to_string()).collect(),
            ),
            Col::I32("target_id".into(), target_id),
            Col::Str("decoy_strategy".into(), vec!["reverse".to_string(); n]),
        ];
        if with_flag {
            cols.push(Col::Bool(
                "protein_n_term".into(),
                rows.iter().map(|r| r.2).collect(),
            ));
        }
        mumdia_io::table::write_table(&path("peptides.parquet"), cols).unwrap();
        let out = path("pf.parquet");
        let result = run(PeptidoformsParams {
            peptides: &path("peptides.parquet"),
            out: &out,
            cfg,
        })
        .map(|_| {
            let t = TableFile::open(&out).unwrap();
            let (pf, label) = (t.str("peptidoform").unwrap(), t.str("label").unwrap());
            let (z, base) = (t.i32("charge").unwrap(), t.u32("base_peptide_id").unwrap());
            pf.into_iter()
                .zip(label)
                .zip(z.into_iter().zip(base))
                .map(|((f, l), (z, b))| (f, l, z, b))
                .collect()
        });
        let _ = std::fs::remove_dir_all(&dir);
        result
    }

    /// One eligible target (and its reversed decoy, which inherits the flag) and one
    /// internal target. Under max 1 the acetylated form and the oxidised form are
    /// alternatives, never combined; under max 2 they combine. Target and decoy expand
    /// into the same number of forms in the same order of modification content.
    #[test]
    fn protein_n_term_acetyl_expands_eligible_peptides_only() {
        let rows = [
            ("SMEQK", "target", true),
            ("QEMSK", "decoy", true),
            ("LMNPK", "target", false),
            ("PNMLK", "decoy", false),
        ];
        let forms = expand("max1", &rows, &acetyl_cfg(1), true).unwrap();
        let of = |label: &str, prefix: &str| -> Vec<String> {
            forms
                .iter()
                .filter(|(f, l)| {
                    l == label
                        && f.replace("[Acetyl]-", "")
                            .replace("[Oxidation]", "")
                            .starts_with(prefix)
                })
                .map(|(f, _)| f.clone())
                .collect()
        };
        assert_eq!(
            of("target", "SMEQK"),
            ["SMEQK", "[Acetyl]-SMEQK", "SM[Oxidation]EQK"]
        );
        assert_eq!(
            of("decoy", "QEMSK"),
            ["QEMSK", "[Acetyl]-QEMSK", "QEM[Oxidation]SK"]
        );
        assert_eq!(of("target", "LMNPK"), ["LMNPK", "LM[Oxidation]NPK"]);
        assert_eq!(of("decoy", "PNMLK"), ["PNMLK", "PNM[Oxidation]LK"]);
        let acetyl = |label: &str| {
            forms
                .iter()
                .filter(|(f, l)| l == label && f.starts_with("[Acetyl]-"))
                .count()
        };
        assert_eq!(acetyl("target"), 1);
        assert_eq!(acetyl("decoy"), 1);

        let forms2 = expand("max2", &rows, &acetyl_cfg(2), true).unwrap();
        let target2: Vec<&str> = forms2
            .iter()
            .filter(|(f, l)| l == "target" && f.contains("SM"))
            .map(|(f, _)| f.as_str())
            .collect();
        assert_eq!(
            target2,
            [
                "SMEQK",
                "[Acetyl]-SMEQK",
                "SM[Oxidation]EQK",
                "[Acetyl]-SM[Oxidation]EQK"
            ]
        );
        let n = |label: &str| forms2.iter().filter(|(_, l)| l == label).count();
        assert_eq!(n("target"), n("decoy"));
        // The acetylated forms weigh one acetyl more, on the precursor and on every b ion.
        let plain = mumdia_core::mass::parse_peptidoform("SMEQK").unwrap();
        let ac = mumdia_core::mass::parse_peptidoform("[Acetyl]-SMEQK").unwrap();
        assert!((ac.neutral_mass() - plain.neutral_mass() - 42.010_565).abs() < 1e-5);
        let (fp, fa) = (plain.fragments(&[1]), ac.fragments(&[1]));
        for (a, b) in fa.iter().zip(&fp) {
            let shift = if a.ion_type == mumdia_core::mass::IonType::B {
                42.010_565
            } else {
                0.0
            };
            assert!(
                (a.mz - b.mz - shift).abs() < 1e-5,
                "{} {}",
                a.name(),
                b.name()
            );
        }
    }

    /// A peptide-N-terminal rule applies to every peptide and needs no digest flag; a
    /// fixed one is placed on every form.
    #[test]
    fn peptide_n_term_rules_apply_to_every_peptide() {
        let rows = [("SMEQK", "target", false), ("QEMSK", "decoy", false)];
        let mut fixed = PeptidoformsConfig::default();
        fixed
            .fixed_mods
            .push(term("Propionyl", '*', ModPosition::PeptideNTerm));
        let forms = expand("pepfixed", &rows, &fixed, false).unwrap();
        assert!(
            forms.iter().all(|(f, _)| f.starts_with("[Propionyl]-")),
            "{forms:?}"
        );
        assert_eq!(forms.len(), 2 * 2 * 2);
    }

    /// The same variable modification with a `peptide_n_term` and a `protein_n_term` rule is
    /// one N-terminal alternative on a peptide that starts a protein, not two: no form is
    /// emitted twice, and such a peptide gets the forms an internal one gets.
    #[test]
    fn one_modification_on_both_n_terminal_positions_is_emitted_once() {
        let rows = [
            ("SMEQK", "target", true),
            ("QEMSK", "decoy", true),
            ("LMNPK", "target", false),
            ("PNMLK", "decoy", false),
        ];
        let mut cfg = acetyl_cfg(2);
        cfg.variable_mods
            .push(term("Acetyl", '*', ModPosition::PeptideNTerm));
        let forms = expand("bothterm", &rows, &cfg, true).unwrap();
        let unique: HashSet<&(String, String)> = forms.iter().collect();
        assert_eq!(unique.len(), forms.len(), "{forms:?}");
        let acetyl = |pep: &str| {
            forms
                .iter()
                .filter(|(f, _)| *f == format!("[Acetyl]-{pep}"))
                .count()
        };
        assert_eq!((acetyl("SMEQK"), acetyl("QEMSK")), (1, 1));
        assert_eq!((acetyl("LMNPK"), acetyl("PNMLK")), (1, 1));
        // unmodified, acetyl, oxidation, both: four forms per peptide
        assert_eq!(forms.len(), 4 * 4);
    }

    #[test]
    fn a_protein_n_term_rule_needs_the_digest_flag() {
        let rows = [("SMEQK", "target", true), ("QEMSK", "decoy", true)];
        let err = expand("noflag", &rows, &acetyl_cfg(1), false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no protein_n_term column"), "{err}");
    }

    /// The default configuration writes no `position`, so the canonical configuration,
    /// the configuration hash and the library-cache key of every existing configuration
    /// are unchanged; a terminal rule writes its position.
    #[test]
    fn the_default_position_stays_out_of_the_serialised_configuration() {
        let json = serde_json::to_string(&PeptidoformsConfig::default()).unwrap();
        assert!(!json.contains("position"), "{json}");
        assert!(
            json.contains(r#"{"residue":"C","name":"Carbamidomethyl"}"#),
            "{json}"
        );
        let json = serde_json::to_string(&acetyl_cfg(1)).unwrap();
        assert!(
            json.contains(r#"{"residue":"*","name":"Acetyl","position":"protein_n_term"}"#),
            "{json}"
        );
    }

    /// The precursor m/z of one emitted row, as predict-frag computes it.
    fn mz_of(form: &str, z: i32) -> f64 {
        mumdia_core::mass::parse_peptidoform(form)
            .unwrap()
            .precursor_mz(z)
    }

    /// With limits, every emitted charge state lies inside them (inclusive), the ones
    /// outside are not emitted, and a target and its decoy keep the same charge states
    /// and forms.
    #[test]
    fn precursor_mz_limits_drop_charge_states_outside_and_keep_pairs_together() {
        let rows = [
            ("SAMPLEMK", "target", false),
            ("EMLPMASK", "decoy", false),
            ("PEPTIDEWWWWR", "target", false),
            ("WWWWEDITPEPR", "decoy", false),
        ];
        let mut cfg = PeptidoformsConfig {
            charge_min: 1,
            charge_max: 4,
            ..PeptidoformsConfig::default()
        };
        let all = expand_charged("mzall", &rows, &cfg, false).unwrap();
        // Bounds chosen from the unfiltered table: the middle of the m/z values.
        let mut mzs: Vec<f64> = all.iter().map(|(f, _, z, _)| mz_of(f, *z)).collect();
        mzs.sort_by(f64::total_cmp);
        let (lo, hi) = (mzs[mzs.len() / 4], mzs[3 * mzs.len() / 4]);
        cfg.precursor_mz_min = Some(lo - 1e-6);
        cfg.precursor_mz_max = Some(hi + 1e-6);
        let kept = expand_charged("mzlim", &rows, &cfg, false).unwrap();
        assert!(!kept.is_empty() && kept.len() < all.len());
        for (f, _, z, _) in &kept {
            let mz = mz_of(f, *z);
            assert!(mz >= lo - 1e-6 && mz <= hi + 1e-6, "{f} {z}+ at {mz}");
        }
        // Exactly the rows of the unfiltered table that lie inside, in the same order.
        let inside: Vec<_> = all
            .iter()
            .filter(|(f, _, z, _)| {
                let mz = mz_of(f, *z);
                mz >= lo - 1e-6 && mz <= hi + 1e-6
            })
            .cloned()
            .collect();
        assert_eq!(kept, inside);
        // Pairs: per base peptide and charge, as many decoy rows as target rows.
        let mut count: BTreeMap<(u32, i32, String), i64> = BTreeMap::new();
        for (_, l, z, b) in &kept {
            *count.entry((*b, *z, String::new())).or_default() +=
                if l == "target" { 1 } else { -1 };
        }
        assert!(count.values().all(|&c| c == 0), "{count:?}");
    }

    /// The bounds are inclusive, an open end is unbounded, and a range that excludes every
    /// charge state is an error rather than an empty library.
    #[test]
    fn precursor_mz_limits_are_inclusive_and_an_empty_result_is_refused() {
        let rows = [("PEPTIDEK", "target", false), ("EDITPEPK", "decoy", false)];
        let base = PeptidoformsConfig {
            variable_mods: vec![],
            ..PeptidoformsConfig::default()
        };
        let mz2 = mz_of("PEPTIDEK", 2);
        let mz3 = mz_of("PEPTIDEK", 3);
        let at = |lo: Option<f64>, hi: Option<f64>, tag: &str| {
            let cfg = PeptidoformsConfig {
                precursor_mz_min: lo,
                precursor_mz_max: hi,
                ..base.clone()
            };
            expand_charged(tag, &rows, &cfg, false)
        };
        let charges = |v: Vec<(String, String, i32, u32)>| -> Vec<i32> {
            v.into_iter().map(|(_, _, z, _)| z).collect()
        };
        // The decision value differs from predict-frag's in the last bits at most.
        assert_eq!(
            charges(at(Some(mz2 - 1e-9), None, "lo").unwrap()),
            vec![2, 2]
        );
        assert_eq!(
            charges(at(None, Some(mz3 + 1e-9), "hi").unwrap()),
            vec![3, 3]
        );
        assert_eq!(
            charges(at(Some(mz3 - 1e-9), Some(mz2 + 1e-9), "both").unwrap()),
            vec![2, 3, 2, 3]
        );
        let err = at(Some(mz2 + 1.0), None, "none").unwrap_err().to_string();
        assert!(err.contains("excludes all"), "{err}");
        // Without limits the table is the one the stage always wrote.
        assert_eq!(
            charges(at(None, None, "default").unwrap()),
            vec![2, 3, 2, 3]
        );
    }

    /// The decision is made on the target's composition, so a decoy whose residues were
    /// changed (a scheme that does not preserve the composition) still follows its target.
    #[test]
    fn the_precursor_mz_decision_follows_the_target() {
        // The "decoy" here is far heavier than its target; it must still be kept exactly
        // when its target is.
        let rows = [("PEPTIDEK", "target", false), ("WWWWWWWK", "decoy", false)];
        let mz2 = mz_of("PEPTIDEK", 2);
        let cfg = PeptidoformsConfig {
            variable_mods: vec![],
            precursor_mz_min: Some(mz2 - 0.01),
            precursor_mz_max: Some(mz2 + 0.01),
            ..PeptidoformsConfig::default()
        };
        let kept = expand_charged("follow", &rows, &cfg, false).unwrap();
        assert_eq!(
            kept.iter()
                .map(|(f, l, z, _)| (f.as_str(), l.as_str(), *z))
                .collect::<Vec<_>>(),
            vec![("PEPTIDEK", "target", 2), ("WWWWWWWK", "decoy", 2)]
        );
    }

    #[test]
    fn composition_mass_ignores_order_and_refuses_unknown_residues() {
        assert_eq!(composition_mass("PEPTIDEK"), composition_mass("KEDITPEP"));
        assert_eq!(composition_mass("PEPTIDEK"), composition_mass("peptidek"));
        assert_eq!(composition_mass("PEPXIDEK"), None);
        assert_eq!(composition_mass("PEP1"), None);
    }

    #[test]
    fn streaming_peptidoforms_multi_chunk_and_out_of_order_mz_fallback() {
        let dir = std::env::temp_dir().join(format!("mumdia_pfx_stream_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = |n: &str| dir.join(n).to_string_lossy().into_owned();

        // (a) Multi-chunk (> 65_536 output rows): 16,500 peptides * 4 charges = 66,000 rows.
        let n_peps = 16_500usize;
        let big_in = path("big_peptides.parquet");
        let big_out = path("big_pf.parquet");
        let peps: Vec<String> = (0..n_peps).map(|i| format!("AA{}PEK", i % 10)).collect();
        mumdia_io::table::write_table(
            &big_in,
            vec![
                Col::U32("id".into(), (0..n_peps as u32).collect()),
                Col::Str("peptide".into(), peps),
                Col::Str("protein".into(), vec!["P1".to_string(); n_peps]),
                Col::I32("start".into(), vec![0; n_peps]),
                Col::I32("end".into(), vec![6; n_peps]),
                Col::Str("label".into(), vec!["target".to_string(); n_peps]),
                Col::I32("target_id".into(), vec![-1; n_peps]),
                Col::Str("decoy_strategy".into(), vec!["none".to_string(); n_peps]),
            ],
        )
        .unwrap();
        let cfg_big = PeptidoformsConfig {
            variable_mods: vec![],
            charge_min: 1,
            charge_max: 4,
            ..PeptidoformsConfig::default()
        };
        let written = run_hashed(PeptidoformsParams {
            peptides: &big_in,
            out: &big_out,
            cfg: &cfg_big,
        })
        .unwrap();
        assert_eq!(written.rows, (n_peps * 4) as u64);
        assert!(written.rows > WRITE_TABLE_CHUNK_ROWS as u64);
        assert_eq!(
            written.content_hash,
            mumdia_io::hash::blake3_file(&big_out).unwrap()
        );
        let t_big = TableFile::open(&big_out).unwrap();
        assert_eq!(
            t_big.u32("id").unwrap(),
            (0..written.rows as u32).collect::<Vec<_>>()
        );

        // (b) m/z filtering on paired, targets-then-decoys, decoys-before-targets, unknown
        // residue `'X'` target whose decoy stays kept (`Some(None)`), absent `target_id`
        // fallback, and sparse `target_id` promotion (`> 1 << 16`).
        let mz2 = mz_of("PEPTIDEK", 2);
        let cfg_mz = PeptidoformsConfig {
            variable_mods: vec![],
            charge_min: 2,
            charge_max: 3,
            precursor_mz_min: Some(mz2 - 0.5),
            precursor_mz_max: Some(mz2 + 0.5),
            ..PeptidoformsConfig::default()
        };
        let write_peps = |name: &str, rows: &[(u32, &str, &str, i32)]| -> String {
            let p = path(name);
            let n = rows.len();
            mumdia_io::table::write_table(
                &p,
                vec![
                    Col::U32("id".into(), rows.iter().map(|r| r.0).collect()),
                    Col::Str(
                        "peptide".into(),
                        rows.iter().map(|r| r.1.to_string()).collect(),
                    ),
                    Col::Str("protein".into(), vec!["P1".to_string(); n]),
                    Col::I32("start".into(), vec![0; n]),
                    Col::I32("end".into(), vec![8; n]),
                    Col::Str(
                        "label".into(),
                        rows.iter().map(|r| r.2.to_string()).collect(),
                    ),
                    Col::I32("target_id".into(), rows.iter().map(|r| r.3).collect()),
                    Col::Str("decoy_strategy".into(), vec!["reverse".to_string(); n]),
                ],
            )
            .unwrap();
            p
        };
        let read_rows = |p: &str| -> Vec<(String, i32, String, u32)> {
            let t = TableFile::open(p).unwrap();
            let pf = t.str("peptidoform").unwrap();
            let z = t.i32("charge").unwrap();
            let l = t.str("label").unwrap();
            let b = t.u32("base_peptide_id").unwrap();
            (0..t.nrows)
                .map(|i| (pf[i].clone(), z[i], l[i].clone(), b[i]))
                .collect()
        };
        let paired = [
            (0, "PEPTIDEK", "target", -1),
            (1, "WWWWWWWK", "decoy", 0),   // kept with target mass (z=2)
            (2, "PEPXIDEK", "target", -1), // unknown residue -> Some(None), kept for z=2,3
            (3, "WWWWWWWR", "decoy", 2),   // must inherit Some(None), kept for z=2,3
            (4, "EDITPEPK", "decoy", 99),  // absent target -> own mass (z=2)
        ];
        let targets_first = [paired[0], paired[2], paired[1], paired[3], paired[4]];
        let decoys_first = [paired[1], paired[3], paired[4], paired[0], paired[2]];
        let sparse = [
            (70_000, "PEPTIDEK", "target", -1),
            (70_001, "WWWWWWWK", "decoy", 70_000),
            (70_002, "PEPXIDEK", "target", -1),
            (70_003, "WWWWWWWR", "decoy", 70_002),
            (70_004, "EDITPEPK", "decoy", 99),
        ];
        let out_paired = path("paired.parquet");
        let out_tf = path("targets_first.parquet");
        let out_df = path("decoys_first.parquet");
        let out_sparse = path("sparse.parquet");
        let p_paired = write_peps("paired.parquet.in", &paired);
        let p_tf = write_peps("tf.parquet.in", &targets_first);
        let p_df = write_peps("df.parquet.in", &decoys_first);
        let p_sparse = write_peps("sparse.parquet.in", &sparse);
        for (inp, outp) in [
            (&p_paired, &out_paired),
            (&p_tf, &out_tf),
            (&p_df, &out_df),
            (&p_sparse, &out_sparse),
        ] {
            run(PeptidoformsParams {
                peptides: inp,
                out: outp,
                cfg: &cfg_mz,
            })
            .unwrap();
        }
        let mut r_paired = read_rows(&out_paired);
        let mut r_tf = read_rows(&out_tf);
        let mut r_df = read_rows(&out_df);
        r_paired.sort();
        r_tf.sort();
        r_df.sort();
        assert_eq!(r_paired, r_tf);
        assert_eq!(r_paired, r_df);
        assert!(r_paired.iter().any(|r| r.0 == "WWWWWWWR" && r.1 == 3));
        assert!(r_paired.iter().any(|r| r.0 == "WWWWWWWK" && r.1 == 2));
        assert!(!r_paired.iter().any(|r| r.0 == "WWWWWWWK" && r.1 == 3));
        assert!(r_paired.iter().any(|r| r.0 == "EDITPEPK" && r.1 == 2));
        let r_sparse = read_rows(&out_sparse);
        assert_eq!(r_sparse.len(), r_paired.len());
        assert!(r_sparse.iter().any(|r| r.0 == "WWWWWWWR" && r.1 == 3));

        // (c) Empty 0-row input produces a valid 0-row 8-column table.
        let empty_in = path("empty_peps.parquet");
        let empty_out = path("empty_pf.parquet");
        write_peps("empty_peps.parquet", &[]);
        let w_empty = run_hashed(PeptidoformsParams {
            peptides: &empty_in,
            out: &empty_out,
            cfg: &PeptidoformsConfig::default(),
        })
        .unwrap();
        assert_eq!(w_empty.rows, 0);
        let t_empty = TableFile::open(&empty_out).unwrap();
        assert_eq!(t_empty.nrows, 0);
        assert_eq!(
            t_empty.column_names(),
            vec![
                "id",
                "peptide_id",
                "base_peptide_id",
                "peptide",
                "peptidoform",
                "charge",
                "label",
                "protein"
            ]
        );

        // (d) NULL in a required column is refused with column name and row number.
        let null_in = path("null_peps.parquet");
        let null_out = path("null_pf.parquet");
        mumdia_io::table::write_table(
            &null_in,
            vec![
                Col::U32("id".into(), vec![0, 1]),
                Col::OptStr("peptide".into(), vec![Some("PEPTIDEK".into()), None]),
                Col::Str("protein".into(), vec!["P1".into(), "P1".into()]),
                Col::I32("start".into(), vec![0, 0]),
                Col::I32("end".into(), vec![8, 8]),
                Col::Str("label".into(), vec!["target".into(), "target".into()]),
                Col::I32("target_id".into(), vec![-1, -1]),
                Col::Str("decoy_strategy".into(), vec!["none".into(), "none".into()]),
            ],
        )
        .unwrap();
        let err = run(PeptidoformsParams {
            peptides: &null_in,
            out: &null_out,
            cfg: &PeptidoformsConfig::default(),
        })
        .unwrap_err();
        let err = format!("{err:#}");
        assert!(err.contains("peptide") && err.contains("row 1"), "{err}");

        // Also test NULL in dictionary-decoded required column (`label`).
        let null_dict_in = path("null_dict_peps.parquet");
        let null_dict_out = path("null_dict_pf.parquet");
        mumdia_io::table::write_table(
            &null_dict_in,
            vec![
                Col::U32("id".into(), vec![0, 1]),
                Col::Str("peptide".into(), vec!["PEPTIDEK".into(), "AAAPEK".into()]),
                Col::Str("protein".into(), vec!["P1".into(), "P1".into()]),
                Col::I32("start".into(), vec![0, 0]),
                Col::I32("end".into(), vec![8, 6]),
                Col::OptStr("label".into(), vec![Some("target".into()), None]),
                Col::I32("target_id".into(), vec![-1, -1]),
                Col::Str("decoy_strategy".into(), vec!["none".into(), "none".into()]),
            ],
        )
        .unwrap();
        let err = run(PeptidoformsParams {
            peptides: &null_dict_in,
            out: &null_dict_out,
            cfg: &PeptidoformsConfig::default(),
        })
        .unwrap_err();
        let err = format!("{err:#}");
        assert!(err.contains("label") && err.contains("row 1"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_sorted_mods_matches_sort_by_key() {
        let mut out = Vec::new();
        type ModSlice<'a> = &'a [(usize, ResolvedMod<'a>)];
        let cases: &[(ModSlice<'_>, ModSlice<'_>)] = &[
            (&[], &[]),
            (&[(0, ("Acetyl", 42.0))], &[]),
            (&[], &[(0, ("Acetyl", 42.0)), (3, ("Oxidation", 16.0))]),
            (
                &[(0, ("Propionyl", 56.0)), (4, ("Carbamidomethyl", 57.0))],
                &[(2, ("Phospho", 80.0)), (5, ("Oxidation", 16.0))],
            ),
            (
                &[
                    (1, ("Carbamidomethyl", 57.0)),
                    (3, ("Carbamidomethyl", 57.0)),
                ],
                &[
                    (0, ("Acetyl", 42.0)),
                    (2, ("Phospho", 80.0)),
                    (4, ("Oxidation", 16.0)),
                ],
            ),
        ];
        for &(fixed, combo) in cases {
            merge_sorted_mods(fixed, combo, &mut out);
            let mut expected = Vec::new();
            expected.extend_from_slice(fixed);
            expected.extend_from_slice(combo);
            expected.sort_by_key(|(pos, _)| *pos);
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn write_proforma_into_ascii_fast_path_matches_char_loop() {
        let cases: &[(&str, &[(usize, &str)])] = &[
            ("", &[]),
            ("", &[(N_TERM_SLOT, "Acetyl")]),
            ("PEPTIDEK", &[]),
            ("SEK", &[(N_TERM_SLOT, "Acetyl")]),
            ("SEK", &[(residue_slot(0), "Phospho")]),
            ("PEPTIDEK", &[(residue_slot(3), "Phospho")]),
            ("PEPTIDEK", &[(residue_slot(7), "Oxidation")]),
            (
                "PEPCM",
                &[
                    (residue_slot(3), "Carbamidomethyl"),
                    (residue_slot(4), "Oxidation"),
                ],
            ),
            (
                "CMSK",
                &[
                    (N_TERM_SLOT, "Acetyl"),
                    (residue_slot(0), "Carbamidomethyl"),
                    (residue_slot(1), "Oxidation"),
                    (residue_slot(2), "Phospho"),
                    (residue_slot(3), "HCysThiolactone"),
                ],
            ),
        ];
        let mut fast = String::new();
        let mut legacy = String::new();
        for &(pep, mods) in cases {
            let resolved: Vec<(usize, ResolvedMod<'_>)> = mods
                .iter()
                .map(|&(slot, name)| (slot, (name, 0.0)))
                .collect();
            write_proforma_resolved_into(pep, &resolved, &mut fast);
            write_proforma_into(pep, mods, &mut legacy);
            assert_eq!(fast, legacy, "pep={pep:?} mods={mods:?}");
        }
    }

    #[test]
    fn parallel_peptidoforms_matches_serial_byte_for_byte() {
        let dir = std::env::temp_dir().join(format!("mumdia_pfx_par_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = |n: &str| dir.join(n).to_string_lossy().into_owned();

        // 1,100 target rows followed by 1,100 out-of-order decoy rows (2,200 >= PAR_MIN_BATCH_ROWS),
        // exercising fixed C, var M/S/T/Y, ProteinNTerm Acetyl, unknown residue X, and out-of-order
        // TargetCompositions fallback across >65,536 emitted rows.
        let half = 1_100usize;
        let n = half * 2;
        let mut ids = Vec::with_capacity(n);
        let mut peps = Vec::with_capacity(n);
        let mut labels = Vec::with_capacity(n);
        let mut tids = Vec::with_capacity(n);
        let mut flags = Vec::with_capacity(n);
        for i in 0..half {
            ids.push(i as u32);
            peps.push(if i == 17 {
                "MCAXSYSMK".to_string()
            } else {
                "MCATSYSMK".to_string()
            });
            labels.push("target".to_string());
            tids.push(-1i32);
            flags.push(i % 4 == 0);
        }
        for i in 0..half {
            ids.push((half + i) as u32);
            peps.push(if i == 17 {
                "MSYSXACMK".to_string()
            } else {
                "MSYSTACMK".to_string()
            });
            labels.push("decoy".to_string());
            tids.push(i as i32);
            flags.push(i % 4 == 0);
        }
        let in_path = path("peps.parquet");
        mumdia_io::table::write_table(
            &in_path,
            vec![
                Col::U32("id".into(), ids),
                Col::Str("peptide".into(), peps),
                Col::Str("protein".into(), vec!["P1".to_string(); n]),
                Col::I32("start".into(), vec![0; n]),
                Col::I32("end".into(), vec![9; n]),
                Col::Str("label".into(), labels),
                Col::I32("target_id".into(), tids),
                Col::Str("decoy_strategy".into(), vec!["reverse".to_string(); n]),
                Col::Bool("protein_n_term".into(), flags),
            ],
        )
        .unwrap();

        let base_cfg = PeptidoformsConfig {
            fixed_mods: vec![term("Carbamidomethyl", 'C', ModPosition::Anywhere)],
            variable_mods: vec![
                term("Oxidation", 'M', ModPosition::Anywhere),
                term("Phospho", 'S', ModPosition::Anywhere),
                term("Phospho", 'T', ModPosition::Anywhere),
                term("Phospho", 'Y', ModPosition::Anywhere),
                term("Acetyl", '*', ModPosition::ProteinNTerm),
            ],
            max_variable_mods: 2,
            charge_min: 2,
            charge_max: 4,
            ..PeptidoformsConfig::default()
        };
        let mz_cfg = PeptidoformsConfig {
            precursor_mz_min: Some(350.0),
            precursor_mz_max: Some(650.0),
            ..base_cfg.clone()
        };

        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for (tag, cfg) in [("nomz", &base_cfg), ("mz", &mz_cfg)] {
            let out1 = path(&format!("{tag}_1.parquet"));
            let out4 = path(&format!("{tag}_4.parquet"));
            let w1 = pool1
                .install(|| {
                    run_hashed(PeptidoformsParams {
                        peptides: &in_path,
                        out: &out1,
                        cfg,
                    })
                })
                .unwrap();
            let w4 = pool4
                .install(|| {
                    run_hashed(PeptidoformsParams {
                        peptides: &in_path,
                        out: &out4,
                        cfg,
                    })
                })
                .unwrap();
            assert!(
                w1.rows > WRITE_TABLE_CHUNK_ROWS as u64,
                "{tag}: rows={}",
                w1.rows
            );
            assert_eq!(w1.rows, w4.rows, "{tag}");
            assert_eq!(w1.content_hash, w4.content_hash, "{tag}");
            assert_eq!(
                std::fs::read(&out1).unwrap(),
                std::fs::read(&out4).unwrap(),
                "{tag}"
            );
            let t1 = TableFile::open(&out1).unwrap();
            assert_eq!(
                t1.u32("id").unwrap(),
                (0..w1.rows as u32).collect::<Vec<_>>()
            );
        }

        // 0-row input under parallel pool keeps valid 8-column schema.
        let empty_in = path("empty_par_in.parquet");
        let empty_out = path("empty_par_out.parquet");
        mumdia_io::table::write_table(
            &empty_in,
            vec![
                Col::U32("id".into(), vec![]),
                Col::Str("peptide".into(), vec![]),
                Col::Str("protein".into(), vec![]),
                Col::I32("start".into(), vec![]),
                Col::I32("end".into(), vec![]),
                Col::Str("label".into(), vec![]),
                Col::I32("target_id".into(), vec![]),
                Col::Str("decoy_strategy".into(), vec![]),
                Col::Bool("protein_n_term".into(), vec![]),
            ],
        )
        .unwrap();
        let we = pool4
            .install(|| {
                run_hashed(PeptidoformsParams {
                    peptides: &empty_in,
                    out: &empty_out,
                    cfg: &base_cfg,
                })
            })
            .unwrap();
        assert_eq!(we.rows, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mz_range_all_charges_dropped_skips_proforma_formatting() {
        let dir = std::env::temp_dir().join(format!("mumdia_pfx_drop_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = |n: &str| dir.join(n).to_string_lossy().into_owned();
        let in_path = path("drop_in.parquet");
        let out_all = path("all.parquet");
        let out_lim = path("lim.parquet");
        mumdia_io::table::write_table(
            &in_path,
            vec![
                Col::U32("id".into(), vec![0, 1]),
                Col::Str("peptide".into(), vec!["PEPTIDEK".into(), "MWWWWWK".into()]),
                Col::Str("protein".into(), vec!["P1".into(), "P2".into()]),
                Col::I32("start".into(), vec![0, 0]),
                Col::I32("end".into(), vec![8, 7]),
                Col::Str("label".into(), vec!["target".into(), "target".into()]),
                Col::I32("target_id".into(), vec![-1, -1]),
                Col::Str("decoy_strategy".into(), vec!["none".into(), "none".into()]),
            ],
        )
        .unwrap();
        let mz2 = mz_of("PEPTIDEK", 2);
        let cfg_all = PeptidoformsConfig {
            charge_min: 2,
            charge_max: 3,
            ..PeptidoformsConfig::default()
        };
        let cfg_lim = PeptidoformsConfig {
            precursor_mz_min: Some(mz2 - 0.5),
            precursor_mz_max: Some(mz2 + 0.5),
            ..cfg_all.clone()
        };
        let w_all = run_hashed(PeptidoformsParams {
            peptides: &in_path,
            out: &out_all,
            cfg: &cfg_all,
        })
        .unwrap();
        let w_lim = run_hashed(PeptidoformsParams {
            peptides: &in_path,
            out: &out_lim,
            cfg: &cfg_lim,
        })
        .unwrap();
        let rep: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out_lim}.report.json")).unwrap();
        assert_eq!(w_lim.rows, 1);
        assert_eq!(
            rep["stats"]["out_of_mz_range_rows"].as_u64().unwrap(),
            w_all.rows - w_lim.rows
        );
        let t = TableFile::open(&out_lim).unwrap();
        assert_eq!(t.str("peptidoform").unwrap(), vec!["PEPTIDEK"]);
        assert_eq!(t.i32("charge").unwrap(), vec![2]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
