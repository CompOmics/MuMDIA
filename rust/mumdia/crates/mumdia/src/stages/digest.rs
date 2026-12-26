//! Stage A `mumdia digest`: enzymatic (tryptic) or non-specific enumeration + decoy
//! pairing (docs/05_digest_peptidoforms.md). Experiment-wide, computed once. MVP uses a
//! documented, clean-room decoy scheme (reverse or seeded scramble); the DIA-NN
//! terminal shift map is a later license-checked addition
//! (docs/14_build_test_deploy_gotchas.md).

#[cfg(test)]
use std::collections::HashSet;
use std::collections::{BTreeMap, HashMap};
use std::io::BufRead;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use arrow::array::{ArrayRef, BooleanBuilder, Int32Builder, StringBuilder, UInt32Builder};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use mumdia_core::cleavage::CleavageRule;
use mumdia_core::config::{DecoyStrategy, DigestConfig};
use mumdia_core::constants::is_standard_residue;
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{BatchWriter, WriteOptions, WRITE_TABLE_CHUNK_ROWS};
use rayon::prelude::*;
use serde_json::json;
use tracing::{info, warn};

/// Proteins digested in parallel before their peptides are merged in FASTA order: bounds
/// the enumerated peptides held at once (a semi-specific human protein gives thousands).
const DIGEST_BLOCK_PROTEINS: usize = 256;

/// Cap streamed protein blocks by both protein count and total sequence bytes
/// so a single block of huge scaffolds/polyproteins never spikes memory.
const DIGEST_BLOCK_BYTES: usize = 16 << 20; // 16 MiB
const FASTA_BUF_BYTES: usize = 256 << 10; // 256 KiB BufReader

/// Targets resolved per parallel decoy-generation block (pairs with `WRITE_TABLE_CHUNK_ROWS`).
const DECOY_BLOCK_TARGETS: usize = 32_768;

/// Tag bit in [`AccLists::first`] indicating an index into [`AccLists::overflow`].
const ACC_OVERFLOW_BIT: u32 = 1u32 << 31;

/// A bounded retry count keeps decoy construction deterministic and prevents a
/// pathological low-complexity peptide from looping forever. If no collision-free
/// permutation exists, the target/decoy pair is dropped together so the emitted
/// library retains a one-to-one target-decoy population.
const MAX_DECOY_ATTEMPTS: usize = 64;

/// Stream a FASTA file one record at a time using one reusable line buffer and
/// one reusable sequence buffer.
///
/// Callback arguments: `(accession, header_after_gt, uppercased_seq_bytes)`.
/// - `accession`: first whitespace-delimited token of `header_after_gt` (non-empty;
///   bails with 1-based line number on empty headers).
/// - `header_after_gt`: raw line after `>` with trailing `\r`/`\n` stripped,
///   validated as UTF-8; directly accepted by
///   `crate::protein_annotations::from_fasta_header`.
/// - `uppercased_seq_bytes`: concatenated trimmed sequence lines with ASCII
///   lowercase letters uppercased in place (UTF-8 validated on any non-ASCII line).
///
/// Preserves UTF-8 BOM stripping on line 1, headerless-line warning at EOF,
/// CRLF/`\n`/no-trailing-newline handling, and empty-sequence records.
pub(crate) fn for_each_fasta_record(
    path: &str,
    mut on_record: impl FnMut(&str, &str, &[u8]) -> Result<()>,
) -> Result<()> {
    let file = std::fs::File::open(path).with_context(|| format!("reading fasta {path}"))?;
    let reader = std::io::BufReader::with_capacity(FASTA_BUF_BYTES, file);
    for_each_fasta_reader(reader, &mut on_record).with_context(|| format!("reading fasta {path}"))
}

fn for_each_fasta_reader(
    mut reader: impl BufRead,
    on_record: &mut impl FnMut(&str, &str, &[u8]) -> Result<()>,
) -> Result<()> {
    let mut line_buf: Vec<u8> = Vec::with_capacity(256);
    let mut cur_acc = String::new();
    let mut cur_header = String::new();
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut headerless = 0usize;
    let mut line_no = 0usize;

    loop {
        line_buf.clear();
        let n = reader.read_until(b'\n', &mut line_buf)?;
        if n == 0 {
            break;
        }
        line_no += 1;
        let mut line = line_buf.as_slice();
        if line_no == 1 {
            // A UTF-8 byte order mark, which Windows editors write: with it the first line
            // does not start with `>`, so the first protein's sequence would be read under
            // no accession and dropped at the second header.
            if let Some(rest) = line.strip_prefix(b"\xEF\xBB\xBF") {
                line = rest;
            }
        }
        if let Some(rest) = line.strip_suffix(b"\n") {
            line = rest;
        }
        if let Some(rest) = line.strip_suffix(b"\r") {
            line = rest;
        }
        if let Some(after_gt) = line.strip_prefix(b">") {
            if !cur_acc.is_empty() {
                on_record(&cur_acc, &cur_header, &cur_seq)?;
            }
            let header = std::str::from_utf8(after_gt)
                .with_context(|| format!("line {line_no}: FASTA header is not valid UTF-8"))?;
            let acc = header.split_whitespace().next().unwrap_or("");
            // A header without an accession has no name to report its protein under.
            if acc.is_empty() {
                anyhow::bail!(
                    "line {line_no}: a '>' header without an accession; every protein needs a name"
                );
            }
            cur_acc.clear();
            cur_acc.push_str(acc);
            cur_header.clear();
            cur_header.push_str(header);
            cur_seq.clear();
        } else if cur_acc.is_empty() {
            // Before the first header: nothing to attach it to.
            let is_non_empty = if line.is_ascii() && !line.contains(&0x0B) {
                !line.trim_ascii().is_empty()
            } else {
                !std::str::from_utf8(line)
                    .with_context(|| format!("line {line_no}: FASTA line is not valid UTF-8"))?
                    .trim()
                    .is_empty()
            };
            headerless += usize::from(is_non_empty);
        } else if line.is_ascii() && !line.contains(&0x0B) {
            // FASTA sequence case is not biologically meaningful. Normalizing here avoids
            // silently discarding otherwise valid lowercase proteins in `digest_spans`.
            let trimmed = line.trim_ascii();
            let start = cur_seq.len();
            cur_seq.extend_from_slice(trimmed);
            cur_seq[start..].make_ascii_uppercase();
        } else {
            let s = std::str::from_utf8(line)
                .with_context(|| format!("line {line_no}: FASTA sequence is not valid UTF-8"))?;
            let trimmed = s.trim();
            let start = cur_seq.len();
            cur_seq.extend_from_slice(trimmed.as_bytes());
            cur_seq[start..].make_ascii_uppercase();
        }
    }
    if !cur_acc.is_empty() {
        on_record(&cur_acc, &cur_header, &cur_seq)?;
    }
    if headerless > 0 {
        warn!(
            lines = headerless,
            "fasta: text before the first '>' header was ignored"
        );
    }
    Ok(())
}

/// Parse a FASTA file into (accession, sequence) pairs.
pub fn read_fasta(path: &str) -> Result<Vec<(String, String)>> {
    let mut out = Vec::new();
    for_each_fasta_record(path, |acc, _header, seq| {
        let seq_str =
            String::from_utf8(seq.to_vec()).context("FASTA sequence is not valid UTF-8")?;
        out.push((acc.to_string(), seq_str));
        Ok(())
    })?;
    Ok(out)
}

/// [`read_fasta`] on the file's text.
#[cfg(test)]
fn parse_fasta(text: &str) -> Result<Vec<(String, String)>> {
    let mut out = Vec::new();
    for_each_fasta_reader(text.as_bytes(), &mut |acc, _header, seq| {
        let seq_str =
            String::from_utf8(seq.to_vec()).context("FASTA sequence is not valid UTF-8")?;
        out.push((acc.to_string(), seq_str));
        Ok(())
    })?;
    Ok(out)
}

/// Refuse `rows` row ids that do not fit their column, naming the stage and the limit.
///
/// The ids are `u32`, and a decoy names its target in an `i32` column (-1 for none), so
/// the digest's limit is `i32::MAX`: past it `id as i32` wrapped negative, the decoy read
/// as having no target, and the two rows of a pair stopped sharing a `base_peptide_id`,
/// which is what the peptide-level target-decoy competition pairs on. Only a non-specific
/// or very large semi-specific digest gets near it.
pub(crate) fn ensure_ids_fit(stage: &str, what: &str, rows: usize, limit: usize) -> Result<()> {
    if rows > limit {
        anyhow::bail!(
            "{stage}: {rows} {what} are more than the {limit} their id column can number; \
             narrow the search space (digest length range, missed cleavages, specificity, \
             variable modifications, charge range) or split the FASTA"
        );
    }
    Ok(())
}

/// Enumerate the peptides of one protein under `cfg`'s rule; see [`digest_with`].
#[cfg(test)]
fn digest_protein(seq: &[u8], cfg: &DigestConfig) -> Vec<(usize, usize, String)> {
    digest_with(seq, cfg, &cfg.rule().unwrap())
}

/// Enumerate the peptides of one protein with owned strings (test wrapper over [`digest_spans`]).
#[cfg(test)]
fn digest_with(seq: &[u8], cfg: &DigestConfig, rule: &CleavageRule) -> Vec<(usize, usize, String)> {
    digest_spans(seq, cfg, rule)
        .into_iter()
        .map(|(start, end)| {
            (
                start,
                end,
                String::from_utf8_lossy(&seq[start..end]).to_string(),
            )
        })
        .collect()
}

/// Enumerate the `(start, end)` spans of one protein: the spans between cleavage sites of
/// `rule` with up to `missed_cleavages` missed cleavages, or every span of an allowed length
/// when the rule cuts every bond; length bounds respected, ambiguous residues dropped.
fn digest_spans(seq: &[u8], cfg: &DigestConfig, rule: &CleavageRule) -> Vec<(usize, usize)> {
    if rule.is_non_specific() {
        return digest_non_specific_spans(seq, cfg);
    }
    if cfg.semi_specific {
        return digest_semi_spans(seq, cfg, rule);
    }
    let sites = rule.sites(seq);
    let mut out = Vec::new();
    for i in 0..sites.len().saturating_sub(1) {
        for j in (i + 1)..sites.len() {
            let missed = j - i - 1;
            if missed > cfg.missed_cleavages as usize {
                break;
            }
            let (start, end) = (sites[i], sites[j]);
            let sub = &seq[start..end];
            let len = end - start;
            // The ordinary form and the Met-excised form are judged independently. The
            // ordinary form used to be rejected with `continue`, which also skipped the
            // excision below, so an N-terminal peptide of `max_len + 1` residues produced
            // nothing although its excised form was in range (docs/29 #9).
            if len >= cfg.min_len
                && len <= cfg.max_len
                && sub.iter().all(|&c| is_standard_residue(c))
            {
                out.push((start, end));
            }

            // N-terminal methionine excision: for a peptide anchored at the
            // protein N-terminus whose first residue is the initiator Met, also
            // emit the Met-removed form (start shifted to 1). The excised peptide
            // is checked against the length bounds and standard-residue rule on its
            // own. This mirrors DIA-NN's `--met-excision`; without it the search
            // database cannot contain these (biologically dominant) peptides.
            if cfg.n_term_met_excision && start == 0 && seq.first() == Some(&b'M') {
                let ex = &seq[1..end];
                let ex_len = ex.len();
                if ex_len >= cfg.min_len.max(1)
                    && ex_len <= cfg.max_len
                    && ex.iter().all(|&c| is_standard_residue(c))
                {
                    out.push((1, end));
                }
            }
        }
    }
    out
}

/// Semi-specific span enumeration (`digest.semi_specific`): every peptide of an allowed
/// length with at most `missed_cleavages` cleavage sites inside it whose N-terminus is
/// specific (a cleavage site, the protein N-terminus, or residue 1 after an initiator Met
/// under `n_term_met_excision`) or whose C-terminus is a cleavage site or the protein
/// C-terminus. First every peptide with a specific N-terminus, by start then end; then those
/// specific at the C-terminus only, by end then decreasing start, so no span is emitted
/// twice. A non-standard residue ends the extension in either direction.
fn digest_semi_spans(seq: &[u8], cfg: &DigestConfig, rule: &CleavageRule) -> Vec<(usize, usize)> {
    let n = seq.len();
    let mut is_site = vec![false; n + 1];
    for s in rule.sites(seq) {
        is_site[s] = true;
    }
    let mut n_specific = is_site.clone();
    if cfg.n_term_met_excision && n > 1 && seq[0] == b'M' {
        n_specific[1] = true;
    }
    let max_missed = cfg.missed_cleavages as usize;
    let mut out = Vec::new();
    for start in (0..n).filter(|&s| n_specific[s]) {
        let mut missed = 0;
        for end in (start + 1)..=n.min(start + cfg.max_len) {
            if !is_standard_residue(seq[end - 1]) {
                break;
            }
            if end - start >= cfg.min_len {
                out.push((start, end));
            }
            // A site at `end` lies inside every longer peptide from `start`.
            if is_site[end] {
                missed += 1;
                if missed > max_missed {
                    break;
                }
            }
        }
    }
    for end in (1..=n).filter(|&e| is_site[e]) {
        let mut missed = 0;
        for start in (end.saturating_sub(cfg.max_len)..end).rev() {
            if !is_standard_residue(seq[start]) {
                break;
            }
            if end - start >= cfg.min_len && !n_specific[start] {
                out.push((start, end));
            }
            if is_site[start] {
                missed += 1;
                if missed > max_missed {
                    break;
                }
            }
        }
    }
    out
}

/// Every span of `min_len..=max_len` residues, by start then length, that contains only
/// standard residues. `missed_cleavages` does not apply, and N-terminal Met excision adds
/// nothing because the excised form is the peptide starting at position 1. A run of standard
/// residues is found once per start, so the scan is O(residues x lengths).
fn digest_non_specific_spans(seq: &[u8], cfg: &DigestConfig) -> Vec<(usize, usize)> {
    let n = seq.len();
    // next_bad[i]: the first position >= i holding a non-standard residue (n if none).
    let mut next_bad = vec![n; n + 1];
    for i in (0..n).rev() {
        next_bad[i] = if is_standard_residue(seq[i]) {
            next_bad[i + 1]
        } else {
            i
        };
    }
    let mut out = Vec::new();
    for (start, &nb) in next_bad.iter().enumerate().take(n) {
        let stop = nb.min(start + cfg.max_len).min(n);
        for end in (start + cfg.min_len)..=stop {
            out.push((start, end));
        }
    }
    out
}

/// Peptides (with repeats) a non-specific digest of a protein of length `n` enumerates
/// before de-duplication.
fn non_specific_windows_for_len(n: usize, cfg: &DigestConfig) -> u64 {
    let mut total = 0u64;
    for len in cfg.min_len..=cfg.max_len.min(n) {
        total += (n - len + 1) as u64;
    }
    total
}

/// Peptides (with repeats) a non-specific digest of these proteins enumerates before
/// de-duplication: the count to warn about before holding them all in memory.
#[cfg(test)]
fn non_specific_upper_bound(proteins: &[(String, String)], cfg: &DigestConfig) -> u64 {
    let mut total = 0u64;
    for (_, seq) in proteins {
        total += non_specific_windows_for_len(seq.len(), cfg);
    }
    total
}

/// Fast streaming estimate of the precursor count a FASTA + `cfg` produces,
/// reusing [`digest_spans`] and accounting for variable modifications via the
/// truncated elementary symmetric polynomial, charge range (fixed or basic-residue
/// capped), optional precursor m/z bounds, and decoy pairing.
///
/// Deduplicates target peptide hashes in a `HashMap<u64, bool>` capped at
/// `40_000_000` entries (the bool tracks whether the sequence was already counted
/// as protein-N-terminal). When `stop_above` is `Some(limit)`, returns early as
/// soon as the running estimate exceeds `limit`. Returns `Ok(0)` if `fasta` is not
/// an existing file.
pub(crate) fn estimate_fasta_precursors(
    fasta: &str,
    cfg: &mumdia_core::config::Config,
    stop_above: Option<u64>,
) -> Result<u64> {
    use mumdia_core::config::ModPosition;
    use std::io::{BufRead, BufReader};

    const MAX_SEEN_PEPTIDES: usize = 40_000_000;

    if !std::path::Path::new(fasta).is_file() {
        return Ok(0);
    }
    let rule = cfg.digest.rule().map_err(|m| anyhow::anyhow!("{m}"))?;
    let pf = &cfg.peptidoforms;
    let max_var = pf.max_variable_mods;

    // Deduplicate variable mod names per target residue / N-terminal position so
    // duplicate config entries do not inflate the combinatorial count.
    let has_fixed_n_term = pf.fixed_mods.iter().any(|m| m.position.is_n_term());
    let mut var_res_seen: Vec<(u8, &str)> = Vec::new();
    let mut var_counts = [0u32; 26];
    let mut var_pep_nt_names: Vec<&str> = Vec::new();
    let mut var_prot_nt_names: Vec<&str> = Vec::new();
    if max_var > 0 {
        for m in &pf.variable_mods {
            match m.position {
                ModPosition::Anywhere => {
                    let r = m.residue.to_ascii_uppercase();
                    if r.is_ascii_uppercase() {
                        let b = r as u8;
                        let pair = (b, m.name.as_str());
                        if !var_res_seen.contains(&pair) {
                            var_res_seen.push(pair);
                            var_counts[(b - b'A') as usize] += 1;
                        }
                    }
                }
                ModPosition::PeptideNTerm
                    if !has_fixed_n_term && !var_pep_nt_names.contains(&m.name.as_str()) =>
                {
                    var_pep_nt_names.push(m.name.as_str());
                }
                ModPosition::ProteinNTerm
                    if !has_fixed_n_term && !var_prot_nt_names.contains(&m.name.as_str()) =>
                {
                    var_prot_nt_names.push(m.name.as_str());
                }
                _ => {}
            }
        }
    }
    let pep_nt_k = var_pep_nt_names.len() as u32;
    let mut prot_nt_union_k = pep_nt_k;
    for name in &var_prot_nt_names {
        if !var_pep_nt_names.contains(name) {
            prot_nt_union_k += 1;
        }
    }
    let has_prot_nt_extra = prot_nt_union_k > pep_nt_k;

    let decoy_mult = if cfg.digest.decoy.strategy == DecoyStrategy::None {
        1.0f64
    } else {
        2.0f64
    };
    let mz_min = pf.precursor_mz_min;
    let mz_max = pf.precursor_mz_max;

    let mut dp = vec![0.0f64; max_var + 1];
    let mut modified_forms = |sub: &[u8], starts_protein: bool| -> f64 {
        if max_var == 0 {
            return 1.0;
        }
        dp.fill(0.0);
        dp[0] = 1.0;
        let term_k = if starts_protein {
            prot_nt_union_k
        } else {
            pep_nt_k
        };
        if term_k > 0 {
            let kf = term_k as f64;
            for d in (1..=max_var).rev() {
                dp[d] += dp[d - 1] * kf;
            }
        }
        for &b in sub {
            if b.is_ascii_uppercase() {
                let k = var_counts[(b - b'A') as usize];
                if k > 0 {
                    let kf = k as f64;
                    for d in (1..=max_var).rev() {
                        dp[d] += dp[d - 1] * kf;
                    }
                }
            }
        }
        dp.iter().copied().sum()
    };

    let fnv1a_64 = |bytes: &[u8]| -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    };

    let file = std::fs::File::open(fasta).with_context(|| format!("reading fasta {fasta}"))?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut seq: Vec<u8> = Vec::new();
    let mut in_prot = false;
    let mut first_line = true;
    let mut seen: HashMap<u64, bool> = HashMap::new();
    let mut est: f64 = 0.0;

    let mut flush_protein = |seq: &[u8], est: &mut f64, seen: &mut HashMap<u64, bool>| -> bool {
        if seq.is_empty() {
            return false;
        }
        for (start, end) in digest_spans(seq, &cfg.digest, &rule) {
            let sub = &seq[start..end];
            let starts_protein = start == 0
                || (cfg.digest.n_term_met_excision && start == 1 && seq.first() == Some(&b'M'));

            let (z_lo, z_hi) = if pf.charge_by_basic_residues {
                let n_basic = sub
                    .iter()
                    .filter(|&&b| matches!(b, b'R' | b'H' | b'K'))
                    .count() as i32;
                (1, 1 + n_basic)
            } else {
                (pf.charge_min, pf.charge_max)
            };
            let mass = sub.len() as f64 * 111.1 + 18.01;
            let mut kept_charges = 0u32;
            for z in z_lo..=z_hi {
                if z < 1 {
                    continue;
                }
                let mz = (mass + z as f64 * 1.007) / z as f64;
                if mz_min.is_none_or(|lo| mz >= lo) && mz_max.is_none_or(|hi| mz <= hi) {
                    kept_charges += 1;
                }
            }
            if kept_charges == 0 {
                continue;
            }
            let mult = kept_charges as f64 * decoy_mult;

            let key = fnv1a_64(sub);
            if let Some(was_prot_nt) = seen.get_mut(&key) {
                if !*was_prot_nt && starts_protein && has_prot_nt_extra {
                    *was_prot_nt = true;
                    let delta = (modified_forms(sub, true) - modified_forms(sub, false)) * mult;
                    *est += delta;
                } else {
                    continue;
                }
            } else {
                if seen.len() < MAX_SEEN_PEPTIDES {
                    seen.insert(key, starts_protein);
                }
                let forms = modified_forms(sub, starts_protein);
                *est += forms * mult;
            }
            if stop_above.is_some_and(|lim| *est > lim as f64) {
                return true;
            }
        }
        false
    };

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .with_context(|| format!("reading fasta {fasta}"))?;
        if n == 0 {
            break;
        }
        let s = if first_line {
            first_line = false;
            line.strip_prefix('\u{feff}').unwrap_or(&line)
        } else {
            &line
        };
        if s.starts_with('>') {
            if in_prot {
                if flush_protein(&seq, &mut est, &mut seen) {
                    return Ok(est.ceil() as u64);
                }
                seq.clear();
            }
            in_prot = true;
        } else if in_prot {
            for b in s.trim().bytes() {
                seq.push(b.to_ascii_uppercase());
            }
        }
    }
    if in_prot {
        let _ = flush_protein(&seq, &mut est, &mut seen);
    }
    Ok(est.max(0.0).ceil() as u64)
}

/// Above this many enumerated peptides a non-specific digest warns: every distinct
/// peptide, its decoy and the collision sets are held in memory (roughly 100 bytes each).
const NON_SPECIFIC_WARN_PEPTIDES: u64 = 300_000_000;

/// Flat byte arena for unique target peptide sequences (`offsets.len() == n_peptides + 1`).
/// `u64` offsets avoid 32-bit overflow past 4 GiB.
struct PeptideArena {
    bytes: Vec<u8>,
    offsets: Vec<u64>,
}

impl PeptideArena {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            offsets: vec![0],
        }
    }

    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    fn get(&self, idx: usize) -> &[u8] {
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        &self.bytes[start..end]
    }

    #[inline]
    fn push(&mut self, pep: &[u8]) -> u32 {
        let idx = (self.offsets.len() - 1) as u32;
        self.bytes.extend_from_slice(pep);
        self.offsets.push(self.bytes.len() as u64);
        idx
    }
}

/// Inline-1 + overflow accession lists per peptide.
/// If bit 31 is 0: sole `acc_id`. If bit 31 is 1: `ACC_OVERFLOW_BIT | overflow_idx`.
struct AccLists {
    first: Vec<u32>,
    overflow: Vec<Vec<u32>>,
}

impl AccLists {
    fn new() -> Self {
        Self {
            first: Vec::new(),
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn push_new(&mut self, acc_id: u32) {
        debug_assert!(acc_id < ACC_OVERFLOW_BIT);
        self.first.push(acc_id);
    }

    #[inline]
    fn add_existing(&mut self, pep_idx: usize, acc_id: u32, is_new_acc: bool) {
        let slot = self.first[pep_idx];
        if slot & ACC_OVERFLOW_BIT == 0 {
            if slot != acc_id {
                let ov_idx = self.overflow.len() as u32;
                debug_assert!(ov_idx < ACC_OVERFLOW_BIT);
                self.overflow.push(vec![slot, acc_id]);
                self.first[pep_idx] = ACC_OVERFLOW_BIT | ov_idx;
            }
        } else {
            let list = &mut self.overflow[(slot & !ACC_OVERFLOW_BIT) as usize];
            let absent = if is_new_acc {
                list.last() != Some(&acc_id)
            } else {
                !list.contains(&acc_id)
            };
            if absent {
                list.push(acc_id);
            }
        }
    }

    #[inline]
    fn accs(&self, pep_idx: usize) -> &[u32] {
        let slot = self.first[pep_idx];
        if slot & ACC_OVERFLOW_BIT == 0 {
            std::slice::from_ref(&self.first[pep_idx])
        } else {
            &self.overflow[(slot & !ACC_OVERFLOW_BIT) as usize]
        }
    }
}

/// Compact packed bit vector for optional `protein_n_term` flags.
struct BitVec {
    words: Vec<u64>,
    len: usize,
}

impl BitVec {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, val: bool) {
        let i = self.len;
        if i & 63 == 0 {
            self.words.push(0);
        }
        if val {
            self.words[i >> 6] |= 1u64 << (i & 63);
        }
        self.len = i + 1;
    }

    #[inline]
    fn or_set(&mut self, i: usize, val: bool) {
        if val {
            self.words[i >> 6] |= 1u64 << (i & 63);
        }
    }

    #[inline]
    fn get(&self, i: usize) -> bool {
        (self.words[i >> 6] >> (i & 63)) & 1 != 0
    }
}

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline(always)]
fn norm_il(b: u8) -> u8 {
    if b == b'I' {
        b'L'
    } else {
        b
    }
}

#[inline]
fn hash_bytes_exact(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (bytes.len() as u64);
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    mix64(h)
}

#[inline]
fn hash_bytes_il(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (bytes.len() as u64);
    for &b in bytes {
        h ^= norm_il(b) as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    mix64(h)
}

#[inline]
fn eq_il(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| norm_il(x) == norm_il(y))
}

/// Safe open-addressing hash table mapping hashes to `u32` indices with 1-byte fingerprint
/// tags (`0` = empty) and load factor `<= 0.75`.
struct IndexTable {
    slots: Vec<u32>,
    tags: Vec<u8>,
    len: usize,
}

impl IndexTable {
    #[inline]
    fn tag_of(hash: u64) -> u8 {
        let t = (hash >> 56) as u8;
        if t == 0 {
            1
        } else {
            t
        }
    }

    fn with_capacity_for(expected: usize) -> Self {
        let need = expected.saturating_mul(4).div_ceil(3).max(16);
        let cap = need
            .checked_next_power_of_two()
            .expect("hash table capacity overflow");
        Self {
            slots: vec![0; cap],
            tags: vec![0; cap],
            len: 0,
        }
    }

    #[inline]
    fn find_or_slot(
        &self,
        hash: u64,
        mut eq: impl FnMut(u32) -> bool,
    ) -> std::result::Result<u32, usize> {
        let mask = self.slots.len() - 1;
        let tag = Self::tag_of(hash);
        let mut pos = (hash as usize) & mask;
        loop {
            let t = self.tags[pos];
            if t == 0 {
                return Err(pos);
            }
            if t == tag {
                let idx = self.slots[pos];
                if eq(idx) {
                    return Ok(idx);
                }
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    fn contains(&self, hash: u64, eq: impl FnMut(u32) -> bool) -> bool {
        self.find_or_slot(hash, eq).is_ok()
    }

    #[inline]
    fn insert_at(&mut self, pos: usize, idx: u32, hash: u64) {
        debug_assert_eq!(self.tags[pos], 0);
        debug_assert!((self.len + 1).saturating_mul(4) <= self.slots.len().saturating_mul(3));
        self.tags[pos] = Self::tag_of(hash);
        self.slots[pos] = idx;
        self.len += 1;
    }

    fn insert_growing(&mut self, pos: usize, idx: u32, hash: u64, rehash: impl Fn(u32) -> u64) {
        if (self.len + 1).saturating_mul(4) <= self.slots.len().saturating_mul(3) {
            self.tags[pos] = Self::tag_of(hash);
            self.slots[pos] = idx;
            self.len += 1;
            return;
        }
        self.grow(rehash);
        let mask = self.slots.len() - 1;
        let mut p = (hash as usize) & mask;
        while self.tags[p] != 0 {
            p = (p + 1) & mask;
        }
        self.tags[p] = Self::tag_of(hash);
        self.slots[p] = idx;
        self.len += 1;
    }

    fn grow(&mut self, rehash: impl Fn(u32) -> u64) {
        let new_cap = self
            .slots
            .len()
            .checked_mul(2)
            .expect("hash table capacity overflow");
        let mut new_slots = vec![0u32; new_cap];
        let mut new_tags = vec![0u8; new_cap];
        let mask = new_cap - 1;
        for (&old_tag, &idx) in self.tags.iter().zip(&self.slots) {
            if old_tag != 0 {
                let h = rehash(idx);
                let mut p = (h as usize) & mask;
                while new_tags[p] != 0 {
                    p = (p + 1) & mask;
                }
                new_tags[p] = Self::tag_of(h);
                new_slots[p] = idx;
            }
        }
        self.slots = new_slots;
        self.tags = new_tags;
    }
}

/// Write the decoy of `pep` for `strategy` and effective PRNG seed `prng_seed` into `out`.
/// Preserves the exact Fisher-Yates interior shuffle over `0..pep.len() - 1` (fixing C-term).
fn write_decoy_bytes(
    pep: &[u8],
    strategy: DecoyStrategy,
    prng_seed: u64,
    out: &mut Vec<u8>,
) -> bool {
    let n = pep.len();
    if n < 3 {
        return false;
    }
    match strategy {
        DecoyStrategy::Reverse => {
            out.clear();
            out.reserve(n);
            out.extend(pep[..n - 1].iter().rev().copied());
            out.push(pep[n - 1]);
            true
        }
        DecoyStrategy::Scramble => {
            out.clear();
            out.extend_from_slice(pep);
            let mut state = prng_seed;
            for i in (1..n - 1).rev() {
                state = splitmix64(&mut state);
                let j = (state % (i as u64 + 1)) as usize;
                out.swap(i, j);
            }
            true
        }
        DecoyStrategy::DiannShift | DecoyStrategy::None => false,
    }
}

/// Decoy for `attempt` inside `collision_safe_decoy` / `run_hashed`.
/// Preserves the XOR cancellation between `collision_safe_decoy`
/// (`seed ^ attempt * 0xD1B5_4A32_D192_ED03 ^ fnv1a(pep)`) and `make_decoy` (`^ fnv1a(pep)`),
/// yielding exact effective state `rng_seed ^ (attempt as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)`.
#[inline]
fn decoy_for_attempt(
    pep: &[u8],
    strategy: DecoyStrategy,
    rng_seed: u64,
    attempt: usize,
    out: &mut Vec<u8>,
) -> bool {
    let transform = if attempt == 0 {
        strategy
    } else {
        DecoyStrategy::Scramble
    };
    let prng_seed = rng_seed ^ (attempt as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    write_decoy_bytes(pep, transform, prng_seed, out)
}

/// Make a decoy sequence from a target (docs/05_digest_peptidoforms.md). Reverse
/// keeps the C-terminal residue fixed; scramble seeded-shuffles the interior.
#[cfg(test)]
fn make_decoy(pep: &str, strategy: DecoyStrategy, seed: u64) -> Option<String> {
    let mut buf = Vec::with_capacity(pep.len());
    let prng_seed = seed ^ fnv1a(pep);
    write_decoy_bytes(pep.as_bytes(), strategy, prng_seed, &mut buf)
        .then(|| String::from_utf8(buf).unwrap())
}

/// A sequence as the instrument sees it. I and L are isobaric (same residue mass, so
/// the same precursor and fragment m/z), so two sequences that differ only by I/L are
/// one peptide: the reversal of IEVNVELR, LEVNVEIR, is that target to the instrument.
#[cfg(test)]
fn il_key(sequence: &str) -> String {
    sequence.replace('I', "L")
}

/// Construct a deterministic decoy that is different from its paired target,
/// does not collide with any target peptide, and is unique among emitted decoys,
/// all compared up to I/L ([`il_key`]). `targets` and `used_decoys` hold I/L keys.
///
/// The configured transform is tried first. A collision is retried with interior
/// scrambles seeded per attempt (the same permutation for every peptide of one length,
/// see `make_decoy`) while preserving the C terminus. Returns the sequence and number of
/// collision retries.
#[cfg(test)]
fn collision_safe_decoy(
    pep: &str,
    strategy: DecoyStrategy,
    seed: u64,
    targets: &HashSet<String>,
    used_decoys: &HashSet<String>,
) -> Option<(String, usize)> {
    let pep_il = il_key(pep);
    for attempt in 0..MAX_DECOY_ATTEMPTS {
        let attempt_seed = seed ^ (attempt as u64).wrapping_mul(0xD1B5_4A32_D192_ED03) ^ fnv1a(pep);
        let transform = if attempt == 0 {
            strategy
        } else {
            DecoyStrategy::Scramble
        };
        let decoy = make_decoy(pep, transform, attempt_seed)?;
        let key = il_key(&decoy);
        if key != pep_il && !targets.contains(&key) && !used_decoys.contains(&key) {
            return Some((decoy, attempt));
        }
    }
    None
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
fn fnv1a(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn peptides_arrow_schema(protein_n_term: bool) -> Arc<Schema> {
    let mut fields = vec![
        Field::new("id", DataType::UInt32, false),
        Field::new("peptide", DataType::Utf8, false),
        Field::new("protein", DataType::Utf8, false),
        Field::new("start", DataType::Int32, false),
        Field::new("end", DataType::Int32, false),
        Field::new("label", DataType::Utf8, false),
        Field::new("target_id", DataType::Int32, false),
        Field::new("decoy_strategy", DataType::Utf8, false),
    ];
    if protein_n_term {
        fields.push(Field::new("protein_n_term", DataType::Boolean, false));
    }
    Arc::new(Schema::new(fields))
}

struct PeptideRow<'a> {
    id: u32,
    peptide: &'a str,
    protein: &'a str,
    start: i32,
    end: i32,
    label: &'a str,
    target_id: i32,
    decoy_strategy: &'a str,
    protein_n_term: bool,
}

struct PeptideBatchBuilders {
    id: UInt32Builder,
    peptide: StringBuilder,
    protein: StringBuilder,
    start: Int32Builder,
    end: Int32Builder,
    label: StringBuilder,
    target_id: Int32Builder,
    decoy_strategy: StringBuilder,
    protein_n_term: Option<BooleanBuilder>,
    len: usize,
}

impl PeptideBatchBuilders {
    fn new(with_protein_n_term: bool) -> Self {
        let cap = WRITE_TABLE_CHUNK_ROWS;
        Self {
            id: UInt32Builder::with_capacity(cap),
            peptide: StringBuilder::with_capacity(cap, cap * 16),
            protein: StringBuilder::with_capacity(cap, cap * 16),
            start: Int32Builder::with_capacity(cap),
            end: Int32Builder::with_capacity(cap),
            label: StringBuilder::with_capacity(cap, cap * 6),
            target_id: Int32Builder::with_capacity(cap),
            decoy_strategy: StringBuilder::with_capacity(cap, cap * 8),
            protein_n_term: with_protein_n_term.then(|| BooleanBuilder::with_capacity(cap)),
            len: 0,
        }
    }

    #[inline]
    fn push_row(&mut self, row: PeptideRow<'_>) {
        self.id.append_value(row.id);
        self.peptide.append_value(row.peptide);
        self.protein.append_value(row.protein);
        self.start.append_value(row.start);
        self.end.append_value(row.end);
        self.label.append_value(row.label);
        self.target_id.append_value(row.target_id);
        self.decoy_strategy.append_value(row.decoy_strategy);
        if let Some(b) = &mut self.protein_n_term {
            b.append_value(row.protein_n_term);
        }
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
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(self.id.finish()),
            Arc::new(self.peptide.finish()),
            Arc::new(self.protein.finish()),
            Arc::new(self.start.finish()),
            Arc::new(self.end.finish()),
            Arc::new(self.label.finish()),
            Arc::new(self.target_id.finish()),
            Arc::new(self.decoy_strategy.finish()),
        ];
        if let Some(b) = &mut self.protein_n_term {
            arrays.push(Arc::new(b.finish()));
        }
        let batch = RecordBatch::try_new(schema.clone(), arrays)?;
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

fn format_protein(buf: &mut String, accs: &[u32], acc_names: &[String]) {
    buf.clear();
    buf.push_str("DECOY_");
    for (k, &a) in accs.iter().enumerate() {
        if k > 0 {
            buf.push(';');
        }
        buf.push_str(&acc_names[a as usize]);
    }
}

pub struct DigestParams<'a> {
    pub fasta: &'a str,
    pub out: &'a str,
    pub cfg: &'a DigestConfig,
    pub rng_seed: u64,
    /// Record which peptides start a protein, as the Boolean column `protein_n_term`
    /// (peptides v2). Set when a modification rule is placed at the protein N-terminus
    /// ([`mumdia_core::config::PeptidoformsConfig::has_protein_n_term_rule`]); without it
    /// the table is v1, byte for byte.
    pub protein_n_term: bool,
}

/// Whether a peptide that starts at `start` in `seq` starts the protein: at position 0, or
/// at position 1 as the initiator-Met-excised form when `digest.n_term_met_excision` is on.
/// The peptide at position 1 of a protein that does not begin with `M` (one following an
/// N-terminal K, say) is an ordinary cleavage product and does not.
fn starts_protein(seq: &[u8], start: usize, cfg: &DigestConfig) -> bool {
    start == 0 || (start == 1 && cfg.n_term_met_excision && seq.first() == Some(&b'M'))
}

static ANNOTATIONS_TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Sibling staged output file removed on drop unless explicitly committed.
struct PendingFile(Option<std::path::PathBuf>);

impl PendingFile {
    fn stage_beside(target: &std::path::Path) -> Result<Self> {
        if let Some(parent) = target.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("creating output directory {}", parent.display()))?;
            }
        }
        let n = ANNOTATIONS_TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = std::path::PathBuf::from(format!(
            "{}.tmp-{}-{n}",
            target.display(),
            std::process::id()
        ));
        Ok(Self(Some(tmp)))
    }

    fn path(&self) -> &std::path::Path {
        self.0.as_deref().expect("pending file not yet committed")
    }

    fn commit(mut self, target: &std::path::Path) -> Result<()> {
        let tmp = self.0.take().expect("pending file not yet committed");
        std::fs::rename(&tmp, target)
            .with_context(|| format!("publishing {} -> {}", tmp.display(), target.display()))?;
        Ok(())
    }
}

impl Drop for PendingFile {
    fn drop(&mut self) {
        if let Some(tmp) = self.0.take() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

struct DigestAccum {
    acc_names: Vec<String>,
    acc_index: IndexTable,
    arena: PeptideArena,
    acc_lists: AccLists,
    pep_pos: Vec<(i32, i32)>,
    pep_starts: BitVec,
    pep_index: IndexTable,
}

impl DigestAccum {
    fn new() -> Self {
        Self {
            acc_names: Vec::new(),
            acc_index: IndexTable::with_capacity_for(1024),
            arena: PeptideArena::new(),
            acc_lists: AccLists::new(),
            pep_pos: Vec::new(),
            // Peptides that start a protein in at least one of the proteins they occur in.
            // The position kept in `pep_pos` is the first occurrence's only, so the flag is
            // an OR over every occurrence rather than a property of that one.
            pep_starts: BitVec::new(),
            pep_index: IndexTable::with_capacity_for(1024),
        }
    }

    fn flush_block(
        &mut self,
        block: &mut Vec<(String, Vec<u8>)>,
        spare: &mut Vec<(String, Vec<u8>)>,
        block_bytes: &mut usize,
        cfg: &DigestConfig,
        rule: &CleavageRule,
        protein_n_term: bool,
    ) -> Result<()> {
        if block.is_empty() {
            return Ok(());
        }
        let digested: Vec<Vec<(usize, usize)>> = block
            .par_iter()
            .map(|(_, seq)| digest_spans(seq, cfg, rule))
            .collect();
        for ((mut acc, seq), spans) in block.drain(..).zip(digested) {
            let ah = hash_bytes_exact(acc.as_bytes());
            let (acc_id, is_new_acc) = match self
                .acc_index
                .find_or_slot(ah, |idx| self.acc_names[idx as usize] == acc)
            {
                Ok(id) => (id, false),
                Err(pos) => {
                    let next_acc = self.acc_names.len();
                    ensure_ids_fit(
                        "digest",
                        "proteins",
                        next_acc + 1,
                        (ACC_OVERFLOW_BIT - 1) as usize,
                    )?;
                    let id = next_acc as u32;
                    self.acc_names.push(std::mem::take(&mut acc));
                    let acc_names = &self.acc_names;
                    self.acc_index.insert_growing(pos, id, ah, |i| {
                        hash_bytes_exact(acc_names[i as usize].as_bytes())
                    });
                    (id, true)
                }
            };
            let bytes = seq.as_slice();
            for (start, end) in spans {
                let pep = &bytes[start..end];
                let starts = protein_n_term && starts_protein(bytes, start, cfg);
                let h = hash_bytes_exact(pep);
                let arena = &self.arena;
                match self
                    .pep_index
                    .find_or_slot(h, |idx| arena.get(idx as usize) == pep)
                {
                    Ok(i) => {
                        let i = i as usize;
                        self.acc_lists.add_existing(i, acc_id, is_new_acc);
                        if protein_n_term {
                            self.pep_starts.or_set(i, starts);
                        }
                    }
                    Err(pos) => {
                        ensure_ids_fit(
                            "digest",
                            "peptides",
                            self.arena.len() + 1,
                            u32::MAX as usize,
                        )?;
                        let idx = self.arena.push(pep);
                        let arena = &self.arena;
                        self.pep_index.insert_growing(pos, idx, h, |i| {
                            hash_bytes_exact(arena.get(i as usize))
                        });
                        self.acc_lists.push_new(acc_id);
                        self.pep_pos.push((start as i32, end as i32));
                        if protein_n_term {
                            self.pep_starts.push(starts);
                        }
                    }
                }
            }
            spare.push((acc, seq));
        }
        *block_bytes = 0;
        Ok(())
    }
}

pub fn run(p: DigestParams) -> Result<u64> {
    run_hashed(p).map(|w| w.rows)
}

/// [`run`], returning the output's row count and the content hash its report records, so
/// an orchestrator can record the artifact without reading and hashing it again.
pub fn run_hashed(p: DigestParams) -> Result<Written> {
    run_hashed_with_block_limits(p, DIGEST_BLOCK_PROTEINS, DIGEST_BLOCK_BYTES)
}

fn run_hashed_with_block_limits(
    p: DigestParams,
    max_block_proteins: usize,
    max_block_bytes: usize,
) -> Result<Written> {
    let t0 = Instant::now();
    let rule = p.cfg.rule().map_err(anyhow::Error::msg)?;
    let is_non_specific = rule.is_non_specific();
    if p.cfg.semi_specific {
        info!(
            missed_cleavages = p.cfg.missed_cleavages,
            min_len = p.cfg.min_len,
            max_len = p.cfg.max_len,
            "digest: semi-specific (peptides specific at one terminus or both); the search \
             space is about seventeen times that of the specific digest on a human proteome"
        );
    }

    // Stream FASTA once: digest bounded protein blocks in parallel, merge in FASTA order
    // into a flat byte arena with inline-1 accession lists and an owned `acc_index`, and
    // collect header annotations in the same pass.
    let mut accum = DigestAccum::new();
    let mut annotations_map: BTreeMap<String, crate::protein_annotations::Annotation> =
        BTreeMap::new();
    let mut block: Vec<(String, Vec<u8>)> = Vec::new();
    let mut spare: Vec<(String, Vec<u8>)> = Vec::new();
    let mut block_bytes = 0usize;
    let mut n_proteins = 0usize;
    let mut ns_bound = 0u64;
    let mut warned_ns = false;
    for_each_fasta_record(p.fasta, |acc, header, seq| {
        n_proteins += 1;
        if let Some((key, ann)) = crate::protein_annotations::from_fasta_header(header) {
            annotations_map.entry(key).or_insert(ann);
        }
        if is_non_specific {
            ns_bound = ns_bound.saturating_add(non_specific_windows_for_len(seq.len(), p.cfg));
            if !warned_ns && ns_bound > NON_SPECIFIC_WARN_PEPTIDES {
                warn!(
                    enumerated_upper_bound = ns_bound,
                    "digest: a non-specific digest of this FASTA and length range enumerates more \
                     than {NON_SPECIFIC_WARN_PEPTIDES} peptides before de-duplication; memory and \
                     the predictors scale with it. Narrow digest.min_len..max_len or the FASTA if \
                     that is more than intended"
                );
                warned_ns = true;
            }
        }
        let (mut a_buf, mut s_buf) = spare.pop().unwrap_or_default();
        a_buf.clear();
        a_buf.push_str(acc);
        s_buf.clear();
        s_buf.extend_from_slice(seq);
        block_bytes += s_buf.len();
        block.push((a_buf, s_buf));
        if block.len() >= max_block_proteins || block_bytes >= max_block_bytes {
            accum.flush_block(
                &mut block,
                &mut spare,
                &mut block_bytes,
                p.cfg,
                &rule,
                p.protein_n_term,
            )?;
        }
        Ok(())
    })?;
    accum.flush_block(
        &mut block,
        &mut spare,
        &mut block_bytes,
        p.cfg,
        &rule,
        p.protein_n_term,
    )?;
    info!(proteins = n_proteins, "digest: read fasta");
    if is_non_specific {
        info!(
            enumerated_upper_bound = ns_bound,
            min_len = p.cfg.min_len,
            max_len = p.cfg.max_len,
            "digest: non-specific cleavage (every peptide bond; digest.missed_cleavages and \
             N-terminal Met excision do not apply)"
        );
    }

    // Free Phase 1 hash tables and block buffers, and stage/drop annotations before Phase 2
    // allocates decoy collision sets.
    let DigestAccum {
        acc_names,
        acc_index,
        arena,
        acc_lists,
        pep_pos,
        pep_starts,
        pep_index,
    } = accum;
    drop(pep_index);
    drop(acc_index);
    drop(block);
    drop(spare);

    let annotations = crate::protein_annotations::beside(p.out);
    let mut pending_ann: Option<PendingFile> = None;
    let mut n_annotated = 0u64;
    if !annotations_map.is_empty() {
        let pending = PendingFile::stage_beside(&annotations)?;
        n_annotated =
            crate::protein_annotations::write(&annotations_map, &pending.path().to_string_lossy())?;
        pending_ann = Some(pending);
    }
    drop(annotations_map);

    let n_unique = arena.len();
    // Two rows per peptide when decoys are materialised here; every id must fit an i32.
    let with_decoys = matches!(
        p.cfg.decoy.strategy,
        DecoyStrategy::Reverse | DecoyStrategy::Scramble
    );
    ensure_ids_fit(
        "digest",
        "peptide rows",
        n_unique.saturating_mul(1 + usize::from(with_decoys)),
        i32::MAX as usize,
    )?;

    let strategy = format!("{:?}", p.cfg.decoy.strategy).to_lowercase();
    let arrow_schema = peptides_arrow_schema(p.protein_n_term);
    let mut builders = PeptideBatchBuilders::new(p.protein_n_term);
    let mut writer: Option<BatchWriter> = None;
    let mut prot_buf = String::with_capacity(64);
    let mut decoy_collision_retries = 0usize;
    let mut dropped_pairs = 0usize;
    let mut n_targets = 0usize;
    let mut n_decoys = 0usize;
    let mut n_protein_n_term_targets = 0usize;
    let mut next_row_id = 0u32;

    if !with_decoys {
        for (src, &(st, en)) in pep_pos.iter().enumerate().take(n_unique) {
            let pep_bytes = arena.get(src);
            let pep_str = std::str::from_utf8(pep_bytes).expect("standard residues are ASCII");
            let starts = p.protein_n_term && pep_starts.get(src);
            format_protein(&mut prot_buf, acc_lists.accs(src), &acc_names);
            builders.push_row(PeptideRow {
                id: next_row_id,
                peptide: pep_str,
                protein: &prot_buf[6..],
                start: st,
                end: en,
                label: "target",
                target_id: -1,
                decoy_strategy: &strategy,
                protein_n_term: starts,
            });
            next_row_id += 1;
            n_targets += 1;
            n_protein_n_term_targets += usize::from(starts);
            if builders.len == WRITE_TABLE_CHUNK_ROWS {
                builders.flush(&mut writer, p.out, &arrow_schema)?;
            }
        }
    } else if n_unique > 0 {
        let mut target_il_table = IndexTable::with_capacity_for(n_unique);
        for src in 0..n_unique {
            let pep = arena.get(src);
            let h = hash_bytes_il(pep);
            if let Err(slot) =
                target_il_table.find_or_slot(h, |idx| eq_il(arena.get(idx as usize), pep))
            {
                target_il_table.insert_at(slot, src as u32, h);
            }
        }
        let mut used_decoys = IndexTable::with_capacity_for(n_unique);
        let mut decoy_attempt: Vec<u8> = vec![u8::MAX; n_unique];
        let mut cand_buf = Vec::with_capacity(64);
        let mut probe_buf = Vec::with_capacity(64);

        for block_start in (0..n_unique).step_by(DECOY_BLOCK_TARGETS) {
            let block_end = (block_start + DECOY_BLOCK_TARGETS).min(n_unique);
            let pre_results: Vec<Option<(u8, u64)>> = (block_start..block_end)
                .into_par_iter()
                .map_init(
                    || Vec::with_capacity(64),
                    |cand, src| {
                        let pep = arena.get(src);
                        for attempt in 0..MAX_DECOY_ATTEMPTS {
                            if !decoy_for_attempt(
                                pep,
                                p.cfg.decoy.strategy,
                                p.rng_seed,
                                attempt,
                                cand,
                            ) {
                                return None;
                            }
                            if eq_il(cand, pep) {
                                continue;
                            }
                            let h = hash_bytes_il(cand);
                            if !target_il_table
                                .contains(h, |idx| eq_il(arena.get(idx as usize), cand))
                            {
                                return Some((attempt as u8, h));
                            }
                        }
                        None
                    },
                )
                .collect();

            for (offset, pre) in pre_results.into_iter().enumerate() {
                let src = block_start + offset;
                let Some((first_att, first_hash)) = pre else {
                    dropped_pairs += 1;
                    continue;
                };
                let pep = arena.get(src);
                let mut winner: Option<(usize, u64, usize)> = None;
                for attempt in (first_att as usize)..MAX_DECOY_ATTEMPTS {
                    if !decoy_for_attempt(
                        pep,
                        p.cfg.decoy.strategy,
                        p.rng_seed,
                        attempt,
                        &mut cand_buf,
                    ) {
                        break;
                    }
                    if attempt > first_att as usize && eq_il(&cand_buf, pep) {
                        continue;
                    }
                    let h = if attempt == first_att as usize {
                        first_hash
                    } else {
                        hash_bytes_il(&cand_buf)
                    };
                    if attempt > first_att as usize
                        && target_il_table
                            .contains(h, |idx| eq_il(arena.get(idx as usize), &cand_buf))
                    {
                        continue;
                    }
                    let found = used_decoys.find_or_slot(h, |ex| {
                        let ex_att = decoy_attempt[ex as usize] as usize;
                        decoy_for_attempt(
                            arena.get(ex as usize),
                            p.cfg.decoy.strategy,
                            p.rng_seed,
                            ex_att,
                            &mut probe_buf,
                        );
                        eq_il(&probe_buf, &cand_buf)
                    });
                    if let Err(slot) = found {
                        winner = Some((attempt, h, slot));
                        break;
                    }
                }
                let Some((win_att, win_hash, win_slot)) = winner else {
                    dropped_pairs += 1;
                    continue;
                };
                decoy_attempt[src] = win_att as u8;
                used_decoys.insert_at(win_slot, src as u32, win_hash);
                decoy_collision_retries += win_att;

                let (st, en) = pep_pos[src];
                let starts = p.protein_n_term && pep_starts.get(src);
                format_protein(&mut prot_buf, acc_lists.accs(src), &acc_names);
                let pep_str = std::str::from_utf8(pep).expect("standard residues are ASCII");
                let dec_str = std::str::from_utf8(&cand_buf).expect("decoy bytes are ASCII");
                let tid = next_row_id;
                builders.push_row(PeptideRow {
                    id: tid,
                    peptide: pep_str,
                    protein: &prot_buf[6..],
                    start: st,
                    end: en,
                    label: "target",
                    target_id: -1,
                    decoy_strategy: &strategy,
                    protein_n_term: starts,
                });
                next_row_id += 1;
                n_targets += 1;
                n_protein_n_term_targets += usize::from(starts);
                if builders.len == WRITE_TABLE_CHUNK_ROWS {
                    builders.flush(&mut writer, p.out, &arrow_schema)?;
                }
                builders.push_row(PeptideRow {
                    id: next_row_id,
                    peptide: dec_str,
                    protein: &prot_buf,
                    start: st,
                    end: en,
                    label: "decoy",
                    target_id: tid as i32,
                    decoy_strategy: &strategy,
                    // A decoy takes its target's eligibility, never its own sequence's: the
                    // pair then expands into the same terminal forms and stays exchangeable.
                    protein_n_term: starts,
                });
                next_row_id += 1;
                n_decoys += 1;
                if builders.len == WRITE_TABLE_CHUNK_ROWS {
                    builders.flush(&mut writer, p.out, &arrow_schema)?;
                }
            }
        }
        drop(target_il_table);
        drop(used_decoys);
        drop(decoy_attempt);
    }

    drop(arena);
    drop(acc_lists);
    drop(pep_pos);
    drop(pep_starts);
    drop(acc_names);

    if dropped_pairs > 0 {
        warn!(
            dropped_pairs,
            max_attempts = MAX_DECOY_ATTEMPTS,
            "digest: dropped target/decoy pairs with no collision-free decoy permutation"
        );
    }
    // An empty library would otherwise surface much later, at a predictor or the seed's
    // library load, as an error that points away from the FASTA.
    if n_targets == 0 {
        anyhow::bail!(
            "digest: {} gives no peptide ({} proteins read, lengths {}..={}, {dropped_pairs} \
             target/decoy pairs dropped without a collision-free decoy); --fasta must be a \
             protein FASTA with a '>' header line before each sequence",
            p.fasta,
            n_proteins,
            p.cfg.min_len,
            p.cfg.max_len
        );
    }
    let schema = artifact::peptides(p.protein_n_term);
    builders.flush(&mut writer, p.out, &arrow_schema)?;
    let file = writer
        .expect("n_targets > 0 guarantees at least one flushed batch")
        .close_hashed()?;
    let rows = file.rows;
    // Publish the annotations staged at the end of Phase 1 now that `n_targets > 0` and
    // `peptides.parquet` is closed. Any failure earlier drops `pending_ann` and cleans up.
    if let Some(pending) = pending_ann {
        pending.commit(&annotations)?;
    }
    info!(proteins = n_annotated, path = %annotations.display(), "digest: protein annotations");

    let elapsed = t0.elapsed().as_millis();
    let mut stats = std::collections::BTreeMap::new();
    stats.insert("n_targets".to_string(), json!(n_targets));
    stats.insert("n_decoys".to_string(), json!(n_decoys));
    stats.insert(
        "decoy_collision_retries".to_string(),
        json!(decoy_collision_retries),
    );
    stats.insert(
        "dropped_target_decoy_pairs".to_string(),
        json!(dropped_pairs),
    );
    if p.protein_n_term {
        stats.insert(
            "protein_n_term_targets".to_string(),
            json!(n_protein_n_term_targets),
        );
    }
    let report = ArtifactReport {
        logical_name: schema.0.to_string(),
        schema_name: schema.0.to_string(),
        schema_version: schema.1,
        stage: "digest".to_string(),
        rows,
        content_hash: file.content_hash,
        params: json!({
            "enzyme": format!("{:?}", p.cfg.enzyme),
            // Not applied under a non-specific rule, so not recorded as if it were.
            "missed_cleavages": (!rule.is_non_specific()).then_some(p.cfg.missed_cleavages),
            "min_len": p.cfg.min_len, "max_len": p.cfg.max_len,
            "decoy_strategy": format!("{:?}", p.cfg.decoy.strategy),
            "rng_seed": p.rng_seed,
            "max_decoy_attempts": MAX_DECOY_ATTEMPTS,
        }),
        stats,
        model_identity: None,
        elapsed_ms: elapsed,
    };
    let mut report = report;
    if let Some(rule) = &p.cfg.cleavage_rule {
        // Recorded only for a custom rule, so a preset's report is what it always was.
        report.params["cleavage_rule"] = json!(rule);
    }
    if p.cfg.semi_specific {
        // Recorded only when on, so a specific digest's report is what it always was.
        report.params["semi_specific"] = json!(true);
    }
    report.write_for(p.out)?;

    info!(
        targets = n_targets,
        decoys = n_decoys,
        rows,
        elapsed_ms = elapsed,
        "digest: done"
    );
    Ok(report.written())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_core::config::Enzyme;

    #[test]
    fn trypsin_p_cleaves_after_kr() {
        let cfg = DigestConfig {
            missed_cleavages: 0,
            min_len: 1,
            max_len: 50,
            ..Default::default()
        };
        // MKRPADEK: cut after K(1), R(2), K(7). TrypsinP cuts before P too.
        let peps: Vec<String> = digest_protein(b"MKRPADEK", &cfg)
            .into_iter()
            .map(|(_, _, p)| p)
            .collect();
        // no-missed-cleavage peptides: MK, R, PADEK
        assert!(peps.contains(&"MK".to_string()), "{peps:?}");
        assert!(peps.contains(&"R".to_string()), "{peps:?}");
        assert!(peps.contains(&"PADEK".to_string()), "{peps:?}");
    }

    /// Non-specific: every window of an allowed length, whatever the residues and the
    /// missed-cleavage setting; a non-standard residue splits the sequence; Met excision
    /// adds no extra rows (the excised form is the window starting at 1).
    /// The trypsin site finder this module had before cleavage rules, kept as the
    /// reference the rule-driven one must reproduce exactly.
    fn legacy_tryptic_sites(seq: &[u8], trypsin_p: bool) -> Vec<usize> {
        let mut sites = vec![0usize];
        for i in 0..seq.len() {
            let c = seq[i];
            if c == b'K' || c == b'R' {
                let before_p = i + 1 < seq.len() && seq[i + 1] == b'P';
                if trypsin_p || !before_p {
                    sites.push(i + 1);
                }
            }
        }
        if *sites.last().unwrap() != seq.len() {
            sites.push(seq.len());
        }
        sites
    }

    /// The `trypsin_p` and `trypsin` presets cut exactly where the hard-coded trypsin did,
    /// on random sequences rich in K, R and P, so a tryptic library is unchanged.
    #[test]
    fn trypsin_presets_reproduce_the_legacy_sites() {
        let alphabet = b"KRPKRPACDEFGHILMNQSTVWY";
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for (enzyme, tp) in [(Enzyme::TrypsinP, true), (Enzyme::Trypsin, false)] {
            let rule = DigestConfig {
                enzyme,
                ..Default::default()
            }
            .rule()
            .unwrap();
            for _ in 0..2000 {
                state = splitmix64(&mut state);
                let n = 1 + (state % 60) as usize;
                let seq: Vec<u8> = (0..n)
                    .map(|_| {
                        state = splitmix64(&mut state);
                        alphabet[(state % alphabet.len() as u64) as usize]
                    })
                    .collect();
                assert_eq!(
                    rule.sites(&seq),
                    legacy_tryptic_sites(&seq, tp),
                    "{enzyme:?} {}",
                    String::from_utf8_lossy(&seq)
                );
            }
        }
    }

    /// A preset and a custom rule with the same text digest alike; Asp-N cuts before D.
    #[test]
    fn presets_and_custom_rules_digest_alike() {
        let asp = DigestConfig {
            enzyme: Enzyme::AspN,
            missed_cleavages: 0,
            min_len: 1,
            ..Default::default()
        };
        let custom = DigestConfig {
            enzyme: Enzyme::Custom,
            cleavage_rule: Some("*D".into()),
            ..asp.clone()
        };
        let peps = |c: &DigestConfig| -> Vec<String> {
            digest_protein(b"AADKKDAA", c)
                .into_iter()
                .map(|(_, _, p)| p)
                .collect()
        };
        assert_eq!(peps(&asp), vec!["AA", "DKK", "DAA"]);
        assert_eq!(peps(&asp), peps(&custom));
    }

    #[test]
    fn non_specific_enumerates_every_window_of_the_allowed_lengths() {
        let cfg = DigestConfig {
            enzyme: Enzyme::NonSpecific,
            missed_cleavages: 0,
            min_len: 10,
            max_len: 10,
            ..Default::default()
        };
        let seq = b"MAEGKRSTVLDPQWYHNFIC";
        let got = digest_protein(seq, &cfg);
        assert_eq!(got.len(), seq.len() - 10 + 1, "{got:?}");
        for (k, (s, e, p)) in got.iter().enumerate() {
            assert_eq!((*s, *e), (k, k + 10));
            assert_eq!(p.as_bytes(), &seq[k..k + 10]);
        }

        let cfg = DigestConfig {
            min_len: 3,
            max_len: 4,
            ..cfg
        };
        // X splits PEPT|IDE: windows of 3-4 inside each run only.
        let peps: Vec<String> = digest_protein(b"PEPTXIDE", &cfg)
            .into_iter()
            .map(|(_, _, p)| p)
            .collect();
        assert_eq!(peps, vec!["PEP", "PEPT", "EPT", "IDE"], "{peps:?}");
    }

    /// The upper bound the non-specific warning reads is the window count before
    /// de-duplication.
    #[test]
    fn non_specific_upper_bound_counts_windows() {
        let cfg = DigestConfig {
            enzyme: Enzyme::NonSpecific,
            min_len: 8,
            max_len: 12,
            ..Default::default()
        };
        let prots = vec![
            ("a".to_string(), "A".repeat(20)),
            ("b".to_string(), "A".repeat(9)),
        ];
        // 20 residues: 13+12+11+10+9 = 55; 9 residues: lengths 8, 9 -> 2+1 = 3.
        assert_eq!(non_specific_upper_bound(&prots, &cfg), 58);
    }

    #[test]
    fn met_excision_emits_both_n_term_forms() {
        // MAKPEPTIDEK: cut after K(2) -> N-term peptide "MAK" (pos 0..3).
        // With excision on, "AK" (pos 1..3) is also emitted; internal "PEPTIDEK"
        // is unaffected. Off, only the Met-retained "MAK" appears.
        let base = DigestConfig {
            missed_cleavages: 0,
            min_len: 1,
            max_len: 50,
            ..Default::default()
        };
        let on = DigestConfig {
            n_term_met_excision: true,
            ..base.clone()
        };
        let off = DigestConfig {
            n_term_met_excision: false,
            ..base
        };
        let peps = |c: &DigestConfig| -> Vec<String> {
            digest_protein(b"MAKPEPTIDEK", c)
                .into_iter()
                .map(|(_, _, p)| p)
                .collect()
        };
        let with = peps(&on);
        assert!(with.contains(&"MAK".to_string()), "{with:?}");
        assert!(with.contains(&"AK".to_string()), "{with:?}");
        assert!(with.contains(&"PEPTIDEK".to_string()), "{with:?}");
        let without = peps(&off);
        assert!(without.contains(&"MAK".to_string()), "{without:?}");
        assert!(!without.contains(&"AK".to_string()), "{without:?}");
    }

    #[test]
    fn met_excision_only_at_protein_n_terminus() {
        // The interior "M" in "AKMDER" (a fragment starting mid-protein) must not
        // be excised: excision keys on protein position 0, not any leading M.
        let cfg = DigestConfig {
            missed_cleavages: 0,
            min_len: 1,
            max_len: 50,
            n_term_met_excision: true,
            ..Default::default()
        };
        // AKMDER: cut after K(2) -> "AK" (0..2) and "MDER" (2..6). "MDER" starts
        // with M but at protein position 2, so no "DER" excision variant.
        let peps: Vec<String> = digest_protein(b"AKMDER", &cfg)
            .into_iter()
            .map(|(_, _, p)| p)
            .collect();
        assert!(peps.contains(&"MDER".to_string()), "{peps:?}");
        assert!(!peps.contains(&"DER".to_string()), "{peps:?}");
    }

    #[test]
    fn met_excision_applies_when_only_the_excised_form_is_in_range() {
        // MPEPTIDK is eight residues; with a length window of exactly seven the
        // Met-retained form is too long and the excised PEPTIDK is the only valid
        // peptide. The length rejection used to `continue` past the excision (docs/29
        // #9), so the digest returned nothing.
        let peps = |min_len: usize, max_len: usize| -> Vec<String> {
            let cfg = DigestConfig {
                missed_cleavages: 0,
                min_len,
                max_len,
                n_term_met_excision: true,
                ..Default::default()
            };
            digest_protein(b"MPEPTIDK", &cfg)
                .into_iter()
                .map(|(_, _, p)| p)
                .collect()
        };
        assert_eq!(peps(7, 7), vec!["PEPTIDK".to_string()]);
        // With room for both, both appear, Met-retained first.
        assert_eq!(
            peps(7, 8),
            vec!["MPEPTIDK".to_string(), "PEPTIDK".to_string()]
        );
        // The excised form is judged on its own length too: at min_len 8 only the
        // ordinary form is in range.
        assert_eq!(peps(8, 8), vec!["MPEPTIDK".to_string()]);
    }

    #[test]
    fn reverse_decoy_keeps_cterm() {
        let d = make_decoy("PEPTIDER", DecoyStrategy::Reverse, 0).unwrap();
        assert_eq!(d.as_bytes()[d.len() - 1], b'R');
        assert_eq!(d, "EDITPEPR"); // reverse of PEPTIDE (->EDITPEP) + R
    }

    #[test]
    fn scramble_is_deterministic() {
        let a = make_decoy("PEPTIDEK", DecoyStrategy::Scramble, 42).unwrap();
        let b = make_decoy("PEPTIDEK", DecoyStrategy::Scramble, 42).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.as_bytes()[a.len() - 1], b'K');
    }

    #[test]
    fn collision_safe_decoy_avoids_targets_and_other_decoys() {
        // The direct reverse of PEPTIDEK is EDITPEPK, which is deliberately
        // present as another target. Construction must retry with a scramble.
        let targets = HashSet::from([il_key("PEPTIDEK"), il_key("EDITPEPK")]);
        let used = HashSet::new();
        let (decoy, retries) =
            collision_safe_decoy("PEPTIDEK", DecoyStrategy::Reverse, 42, &targets, &used)
                .expect("a collision-free scramble exists");
        assert!(retries > 0);
        assert!(!targets.contains(&il_key(&decoy)));
        assert_ne!(decoy, "PEPTIDEK");

        let used = HashSet::from([il_key(&decoy)]);
        let (second, _) =
            collision_safe_decoy("EDITPEPK", DecoyStrategy::Reverse, 42, &targets, &used)
                .expect("a distinct collision-free scramble exists");
        assert!(!targets.contains(&il_key(&second)));
        assert!(!used.contains(&il_key(&second)));
    }

    /// The reversal of IEVNVELR is LEVNVEIR, which differs from it only by I/L and is
    /// therefore the same peptide to the instrument (found as a high-scoring "decoy" on
    /// an Astral HYE run). It must be rejected like an exact palindrome, and so must a
    /// decoy that equals ANOTHER target up to I/L.
    #[test]
    fn a_decoy_equal_to_a_target_up_to_i_l_is_a_collision() {
        assert_eq!(
            make_decoy("IEVNVELR", DecoyStrategy::Reverse, 0).unwrap(),
            "LEVNVEIR"
        );
        let targets = HashSet::from([il_key("IEVNVELR")]);
        let (decoy, retries) = collision_safe_decoy(
            "IEVNVELR",
            DecoyStrategy::Reverse,
            42,
            &targets,
            &HashSet::new(),
        )
        .expect("a collision-free scramble exists");
        assert!(retries > 0, "the plain reversal must be refused");
        assert_ne!(il_key(&decoy), il_key("IEVNVELR"));

        // The reversal of PEPTLDEK is EDLTPEPK, which equals ANOTHER target, EDITPEPK,
        // up to I/L.
        let targets = HashSet::from([il_key("PEPTLDEK"), il_key("EDITPEPK")]);
        let (decoy, retries) = collision_safe_decoy(
            "PEPTLDEK",
            DecoyStrategy::Reverse,
            42,
            &targets,
            &HashSet::new(),
        )
        .expect("a collision-free scramble exists");
        assert!(retries > 0);
        assert!(!targets.contains(&il_key(&decoy)));
    }

    fn semi(missed: u32, min_len: usize, max_len: usize, excision: bool) -> DigestConfig {
        DigestConfig {
            missed_cleavages: missed,
            min_len,
            max_len,
            n_term_met_excision: excision,
            semi_specific: true,
            ..Default::default()
        }
    }

    fn sorted_peptides(v: Vec<(usize, usize, String)>) -> Vec<String> {
        let mut p: Vec<String> = v.into_iter().map(|x| x.2).collect();
        p.sort();
        p
    }

    /// ACKDER under Trypsin/P (sites 0, 3, 6), derived by hand: with no missed cleavage the
    /// N-specific A, AC, ACK, D, DE, DER and the C-specific-only K, CK, R, ER; one missed
    /// cleavage adds ACKD, ACKDE, ACKDER, KDER and CKDER. The six spans specific at neither
    /// end (C, CKD, CKDE, KD, KDE, E) never appear.
    #[test]
    fn semi_specific_matches_a_hand_derived_list() {
        let mut want0 = vec!["A", "AC", "ACK", "D", "DE", "DER", "K", "CK", "R", "ER"];
        want0.sort();
        assert_eq!(
            sorted_peptides(digest_protein(b"ACKDER", &semi(0, 1, 50, true))),
            want0
        );
        let mut want1 = want0.clone();
        want1.extend(["ACKD", "ACKDE", "ACKDER", "KDER", "CKDER"]);
        want1.sort();
        assert_eq!(
            sorted_peptides(digest_protein(b"ACKDER", &semi(1, 1, 50, true))),
            want1
        );
        // Length bounds: 2..=3 residues of the missed-cleavage-0 list.
        let mut want_len: Vec<&str> = want0
            .iter()
            .copied()
            .filter(|p| (2..=3).contains(&p.len()))
            .collect();
        want_len.sort();
        assert_eq!(
            sorted_peptides(digest_protein(b"ACKDER", &semi(0, 2, 3, true))),
            want_len
        );
    }

    /// The initiator-Met-excised start is a specific N-terminus: MACKDER gives AC (from
    /// residue 1) only with excision, and ACK both ways (it ends at a site).
    #[test]
    fn semi_specific_treats_the_met_excised_start_as_specific() {
        let on = sorted_peptides(digest_protein(b"MACKDER", &semi(0, 2, 50, true)));
        let off = sorted_peptides(digest_protein(b"MACKDER", &semi(0, 2, 50, false)));
        assert!(on.contains(&"AC".to_string()), "{on:?}");
        assert!(!off.contains(&"AC".to_string()), "{off:?}");
        assert!(on.contains(&"ACK".to_string()) && off.contains(&"ACK".to_string()));
        assert!(on.contains(&"MAC".to_string()) && off.contains(&"MAC".to_string()));
    }

    /// On random sequences the semi-specific digest is exactly the brute-force set (every
    /// span of an allowed length, standard residues only, at most `missed` sites inside, a
    /// specific start or a site at its end), emits no span twice, and contains the specific
    /// digest.
    #[test]
    fn semi_specific_equals_brute_force_and_contains_the_specific_digest() {
        let alphabet = b"KRPKRPMACDEFGHILMNQSTVWYX";
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for enzyme in [
            Enzyme::TrypsinP,
            Enzyme::Trypsin,
            Enzyme::LysN,
            Enzyme::AspN,
        ] {
            for _ in 0..400 {
                state = splitmix64(&mut state);
                let n = 1 + (state % 40) as usize;
                let seq: Vec<u8> = (0..n)
                    .map(|_| alphabet[(splitmix64(&mut state) % alphabet.len() as u64) as usize])
                    .collect();
                let missed = (splitmix64(&mut state) % 3) as u32;
                let excision = splitmix64(&mut state).is_multiple_of(2);
                let (min_len, max_len) = (1 + (state % 4) as usize, 4 + (state % 20) as usize);
                let cfg = DigestConfig {
                    enzyme,
                    ..semi(missed, min_len, max_len, excision)
                };
                let rule = cfg.rule().unwrap();
                let sites = rule.sites(&seq);
                let site = |i: usize| sites.contains(&i);
                let n_spec = |i: usize| site(i) || (excision && i == 1 && seq[0] == b'M');
                let mut brute = Vec::new();
                for start in 0..n {
                    for end in start + 1..=n {
                        let len = end - start;
                        let inside = (start + 1..end).filter(|&k| site(k)).count();
                        if len >= min_len
                            && len <= max_len
                            && seq[start..end].iter().all(|&c| is_standard_residue(c))
                            && inside <= missed as usize
                            && (n_spec(start) || site(end))
                        {
                            brute.push((start, end));
                        }
                    }
                }
                let got: Vec<(usize, usize)> = digest_with(&seq, &cfg, &rule)
                    .into_iter()
                    .map(|(a, b, _)| (a, b))
                    .collect();
                let mut got_sorted = got.clone();
                got_sorted.sort();
                got_sorted.dedup();
                assert_eq!(got_sorted.len(), got.len(), "a span twice: {got:?}");
                brute.sort();
                assert_eq!(
                    got_sorted,
                    brute,
                    "{} {cfg:?}",
                    String::from_utf8_lossy(&seq)
                );
                let specific = DigestConfig {
                    semi_specific: false,
                    ..cfg.clone()
                };
                for (a, b, _) in digest_with(&seq, &specific, &rule) {
                    assert!(
                        got_sorted.binary_search(&(a, b)).is_ok(),
                        "({a}, {b}) missing"
                    );
                }
            }
        }
    }

    /// Through the stage: every semi-specific target gets one paired decoy, no decoy equals a
    /// target up to I/L, the protein-N-terminal flag covers the semi peptides from residue 1
    /// after the initiator Met, and the report records the setting.
    #[test]
    fn semi_specific_digest_keeps_decoys_paired_and_flags_protein_starts() {
        let dir = std::env::temp_dir().join(format!("mumdia_digest_semi_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fa = dir.join("p.fasta").to_string_lossy().into_owned();
        let out = dir.join("peptides.parquet").to_string_lossy().into_owned();
        std::fs::write(&fa, NTERM_FASTA).unwrap();
        let count = |semi_specific: bool| {
            let cfg = DigestConfig {
                missed_cleavages: 1,
                min_len: 5,
                semi_specific,
                ..Default::default()
            };
            run(DigestParams {
                fasta: &fa,
                out: &out,
                cfg: &cfg,
                rng_seed: 7,
                protein_n_term: true,
            })
            .unwrap();
            mumdia_io::table::TableFile::open(&out).unwrap()
        };
        let specific = count(false).nrows;
        let t = count(true);
        assert!(t.nrows > 3 * specific, "{} against {specific}", t.nrows);
        let (pep, label, tid, flag) = (
            t.str("peptide").unwrap(),
            t.str("label").unwrap(),
            t.i32("target_id").unwrap(),
            t.bool("protein_n_term").unwrap(),
        );
        let targets: HashSet<String> = (0..t.nrows)
            .filter(|&i| label[i] == "target")
            .map(|i| il_key(&pep[i]))
            .collect();
        assert_eq!(2 * targets.len(), t.nrows, "one decoy per target");
        for i in (0..t.nrows).filter(|&i| label[i] == "decoy") {
            assert_eq!(label[i - 1], "target");
            assert_eq!(tid[i], i as i32 - 1);
            assert!(!targets.contains(&il_key(&pep[i])), "{}", pep[i]);
            assert_eq!(flag[i], flag[i - 1]);
        }
        let flagged = |p: &str| (0..t.nrows).any(|i| pep[i] == p && flag[i]);
        assert!(
            flagged("SEQPE"),
            "a semi peptide from residue 1 after the Met"
        );
        assert!(!flagged("EQPEP"));
        let report: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out}.report.json")).unwrap();
        assert_eq!(report["params"]["semi_specific"], json!(true));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Digest `fasta` into a scratch directory with `protein_n_term` set as given, and read
    /// back (peptide, label, target_id, flag) per row plus the report's schema version.
    #[allow(clippy::type_complexity)]
    fn digest_fasta(
        tag: &str,
        fasta: &str,
        protein_n_term: bool,
    ) -> (Vec<(String, String, i32, Option<bool>)>, Vec<String>, u64) {
        let dir = std::env::temp_dir().join(format!("mumdia_digest_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fa = dir.join("p.fasta").to_string_lossy().into_owned();
        let out = dir.join("peptides.parquet").to_string_lossy().into_owned();
        std::fs::write(&fa, fasta).unwrap();
        let cfg = DigestConfig {
            missed_cleavages: 0,
            min_len: 5,
            ..Default::default()
        };
        run(DigestParams {
            fasta: &fa,
            out: &out,
            cfg: &cfg,
            rng_seed: 7,
            protein_n_term,
        })
        .unwrap();
        let t = mumdia_io::table::TableFile::open(&out).unwrap();
        let names = t.column_names();
        let flags = t
            .has_column("protein_n_term")
            .then(|| t.bool("protein_n_term").unwrap());
        let (pep, label, tid) = (
            t.str("peptide").unwrap(),
            t.str("label").unwrap(),
            t.i32("target_id").unwrap(),
        );
        let rows = (0..t.nrows)
            .map(|i| {
                (
                    pep[i].clone(),
                    label[i].clone(),
                    tid[i],
                    flags.as_ref().map(|f| f[i]),
                )
            })
            .collect();
        let report: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out}.report.json")).unwrap();
        let version = report["schema_version"].as_u64().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        (rows, names, version)
    }

    /// P1 starts with M (its first peptide and the Met-excised form start the protein); the
    /// peptide WNDLLSTEFR is internal in P2, which is read first, and N-terminal in P3, so
    /// the flag is an OR over occurrences; VLDEFGHIK starts at position 1 after a K, which
    /// is a cleavage product and not a protein N-terminus.
    const NTERM_FASTA: &str = ">P1\nMSEQPEPTIDEKAAAGGGLLLR\n>P2\nGGGAAAKWNDLLSTEFRK\n\
                               >P3\nWNDLLSTEFRAGHIPEDK\n>P4\nKVLDEFGHIKR\n";

    #[test]
    fn protein_n_term_flag_marks_every_peptide_that_starts_a_protein() {
        let (rows, names, version) = digest_fasta("flag", NTERM_FASTA, true);
        assert_eq!(version, 2);
        assert_eq!(names.last().map(String::as_str), Some("protein_n_term"));
        let flag = |p: &str| {
            rows.iter()
                .find(|r| r.0 == p && r.1 == "target")
                .unwrap_or_else(|| panic!("{p} not digested: {rows:?}"))
                .3
                .unwrap()
        };
        for p in ["MSEQPEPTIDEK", "SEQPEPTIDEK", "GGGAAAK", "WNDLLSTEFR"] {
            assert!(flag(p), "{p} starts a protein");
        }
        for p in ["AAAGGGLLLR", "AGHIPEDK", "VLDEFGHIK"] {
            assert!(!flag(p), "{p} does not start a protein");
        }
        // Every decoy carries its target's flag, whatever its own sequence.
        let mut n_decoys = 0;
        for (i, r) in rows.iter().enumerate() {
            if r.1 == "decoy" {
                n_decoys += 1;
                let target = rows.iter().take(i).rev().find(|t| t.1 == "target").unwrap();
                assert_eq!(r.3, target.3, "decoy {} of {}", r.0, target.0);
            }
        }
        assert!(n_decoys >= 7);
        let flagged = |label: &str| {
            rows.iter()
                .filter(|r| r.1 == label && r.3 == Some(true))
                .count()
        };
        assert_eq!(flagged("target"), flagged("decoy"));
    }

    #[test]
    fn a_byte_order_mark_does_not_cost_the_first_protein() {
        let plain = ">P1 first\nPEPTIDEK\npeptider\n>P2\nAAAK\n";
        let want = vec![
            ("P1".to_string(), "PEPTIDEKPEPTIDER".to_string()),
            ("P2".to_string(), "AAAK".to_string()),
        ];
        assert_eq!(parse_fasta(plain).unwrap(), want);
        // With the mark a Windows editor writes, and with CRLF line ends.
        assert_eq!(parse_fasta(&format!("\u{feff}{plain}")).unwrap(), want);
        assert_eq!(
            parse_fasta(&format!("\u{feff}{}", plain.replace('\n', "\r\n"))).unwrap(),
            want
        );
        // Text before the first header is ignored (and warned about), blank lines too.
        assert_eq!(
            parse_fasta(&format!("; a comment\n\n{plain}")).unwrap(),
            want
        );
        // A header without an accession names its line instead of dropping the protein.
        for bad in [">\nPEPTIDEK\n", ">P1\nAAAK\n>   \nPEPTIDEK\n"] {
            let e = parse_fasta(bad).unwrap_err().to_string();
            assert!(e.contains("without an accession"), "{e}");
        }
        assert!(parse_fasta(">P1\nAAAK\n>   \nPEPTIDEK\n")
            .unwrap_err()
            .to_string()
            .contains("line 3"));
    }

    #[test]
    fn row_ids_past_their_column_are_refused_by_name() {
        let limit = i32::MAX as usize;
        assert!(ensure_ids_fit("digest", "peptide rows", 0, limit).is_ok());
        assert!(ensure_ids_fit("digest", "peptide rows", limit, limit).is_ok());
        let e = ensure_ids_fit("digest", "peptide rows", limit + 1, limit)
            .unwrap_err()
            .to_string();
        assert!(e.starts_with("digest: 2147483648 peptide rows"), "{e}");
        assert!(e.contains("2147483647"), "{e}");
    }

    #[test]
    fn without_a_protein_n_term_rule_the_table_is_version_1() {
        let (rows, names, version) = digest_fasta("noflag", NTERM_FASTA, false);
        assert_eq!(version, 1);
        assert_eq!(
            names,
            [
                "id",
                "peptide",
                "protein",
                "start",
                "end",
                "label",
                "target_id",
                "decoy_strategy"
            ]
        );
        assert!(rows.iter().all(|r| r.3.is_none()));
        // The rows themselves are those of the flagged digest.
        let (flagged, _, _) = digest_fasta("noflag2", NTERM_FASTA, true);
        let strip = |v: &[(String, String, i32, Option<bool>)]| {
            v.iter()
                .map(|r| (r.0.clone(), r.1.clone(), r.2))
                .collect::<Vec<_>>()
        };
        assert_eq!(strip(&rows), strip(&flagged));
    }

    /// The columns built per written chunk: ids are row indices, a peptide's accessions are
    /// joined in first-seen order with a repeated accession counted once, a decoy follows
    /// its target with the `DECOY_` prefix, and the report's hash is the file's.
    #[test]
    fn the_table_joins_accessions_and_hashes_the_file_it_wrote() {
        let dir = std::env::temp_dir().join(format!("mumdia_digest_cols_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fa = dir.join("p.fasta").to_string_lossy().into_owned();
        let out = dir.join("peptides.parquet").to_string_lossy().into_owned();
        std::fs::write(
            &fa,
            ">A\nPEPTIDEKAAAGGGLLLR\n>B\nPEPTIDEKWNDLLSTEFR\n>A\nPEPTIDEK\n",
        )
        .unwrap();
        let cfg = DigestConfig {
            missed_cleavages: 0,
            min_len: 5,
            ..Default::default()
        };
        let written = run_hashed(DigestParams {
            fasta: &fa,
            out: &out,
            cfg: &cfg,
            rng_seed: 7,
            protein_n_term: false,
        })
        .unwrap();
        assert_eq!(
            written.content_hash,
            mumdia_io::hash::blake3_file(&out).unwrap()
        );
        let t = mumdia_io::table::TableFile::open(&out).unwrap();
        let (id, pep, prot) = (
            t.u32("id").unwrap(),
            t.str("peptide").unwrap(),
            t.str("protein").unwrap(),
        );
        let (label, tid, strat) = (
            t.str("label").unwrap(),
            t.i32("target_id").unwrap(),
            t.str("decoy_strategy").unwrap(),
        );
        assert_eq!(id, (0..t.nrows as u32).collect::<Vec<_>>());
        let targets: Vec<(&str, &str)> = (0..t.nrows)
            .filter(|&i| label[i] == "target")
            .map(|i| (pep[i].as_str(), prot[i].as_str()))
            .collect();
        assert_eq!(
            targets,
            [
                ("PEPTIDEK", "A;B"),
                ("AAAGGGLLLR", "A"),
                ("WNDLLSTEFR", "B")
            ]
        );
        let strategy = format!("{:?}", cfg.decoy.strategy).to_lowercase();
        for i in 0..t.nrows {
            assert_eq!(strat[i], strategy);
            if label[i] == "decoy" {
                assert_eq!(tid[i], id[i - 1] as i32);
                assert_eq!(prot[i], format!("DECOY_{}", prot[i - 1]));
            } else {
                assert_eq!(tid[i], -1);
            }
        }
        assert_eq!(t.nrows, 6);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn met_excision_off_leaves_position_1_unflagged() {
        let cfg = DigestConfig {
            n_term_met_excision: false,
            ..Default::default()
        };
        assert!(starts_protein(b"MSEQK", 0, &cfg));
        assert!(!starts_protein(b"MSEQK", 1, &cfg));
        let on = DigestConfig::default();
        assert!(starts_protein(b"MSEQK", 1, &on));
        assert!(!starts_protein(b"KSEQK", 1, &on));
        assert!(!starts_protein(b"MSEQK", 2, &on));
    }

    #[test]
    fn impossible_low_complexity_decoy_drops_pair() {
        let targets = HashSet::from([il_key("AAAAAK")]);
        assert!(collision_safe_decoy(
            "AAAAAK",
            DecoyStrategy::Reverse,
            42,
            &targets,
            &HashSet::new()
        )
        .is_none());
    }

    #[test]
    fn a_fasta_without_a_peptide_is_an_error() {
        let dir = std::env::temp_dir().join(format!("mumdia_digest_empty_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fa = dir.join("p.fasta").to_string_lossy().into_owned();
        // Sequence lines without a '>' header give no protein.
        std::fs::write(&fa, "MSEQPEPTIDEKAAAGGGLLLR\n").unwrap();
        let err = run(DigestParams {
            fasta: &fa,
            out: &dir.join("peptides.parquet").to_string_lossy(),
            cfg: &DigestConfig::default(),
            rng_seed: 0,
            protein_n_term: false,
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("gives no peptide (0 proteins"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn decoy_for_attempt_matches_legacy_make_decoy_cancellation() {
        let mut buf = Vec::new();
        for pep in ["AK", "PEPTIDEK", "IEVNVELR", "MSEQPEPTIDER"] {
            for strategy in [DecoyStrategy::Reverse, DecoyStrategy::Scramble] {
                for seed in [0u64, 7, 42, 0xDEAD_BEEF] {
                    for attempt in 0..16usize {
                        let attempt_seed = seed
                            ^ (attempt as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
                            ^ fnv1a(pep);
                        let transform = if attempt == 0 {
                            strategy
                        } else {
                            DecoyStrategy::Scramble
                        };
                        let expected = make_decoy(pep, transform, attempt_seed);
                        let ok =
                            decoy_for_attempt(pep.as_bytes(), strategy, seed, attempt, &mut buf);
                        let got = ok.then(|| String::from_utf8(buf.clone()).unwrap());
                        assert_eq!(
                            got, expected,
                            "{pep} {strategy:?} seed={seed} att={attempt}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn streaming_digest_matches_multi_chunk_collisions_and_is_deterministic() {
        let dir = std::env::temp_dir().join(format!("mumdia_digest_stream_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fa = dir.join("coll.fasta").to_string_lossy().into_owned();
        let out = dir.join("peptides.parquet").to_string_lossy().into_owned();
        // Shared across 3 proteins (exercises AccLists inline -> overflow), I/L collisions
        // (IEVNVELR palindrome, PEPTLDEK vs EDITPEPK), decoy-decoy collision (PEPTIDEK vs
        // PEPTLDEK), impossible AAAAAK drop, and protein_n_term across met-excision.
        std::fs::write(
            &fa,
            ">P1\nMPEPTIDEKAAAAAKIEVNVELR\n>P2\nPEPTIDEKPEPTLDEKEDITPEPK\n>P3\nPEPTIDEK\n",
        )
        .unwrap();
        for strategy in [
            DecoyStrategy::None,
            DecoyStrategy::Reverse,
            DecoyStrategy::Scramble,
        ] {
            for protein_n_term in [false, true] {
                let mut cfg = DigestConfig {
                    missed_cleavages: 0,
                    min_len: 5,
                    ..Default::default()
                };
                cfg.decoy.strategy = strategy;
                let written = run_hashed(DigestParams {
                    fasta: &fa,
                    out: &out,
                    cfg: &cfg,
                    rng_seed: 42,
                    protein_n_term,
                })
                .unwrap();
                assert_eq!(
                    written.content_hash,
                    mumdia_io::hash::blake3_file(&out).unwrap()
                );
                let t = mumdia_io::table::TableFile::open(&out).unwrap();
                let ids = t.u32("id").unwrap();
                assert_eq!(ids, (0..t.nrows as u32).collect::<Vec<_>>());
                let peps = t.str("peptide").unwrap();
                let prots = t.str("protein").unwrap();
                let labels = t.str("label").unwrap();
                let tids = t.i32("target_id").unwrap();
                let idx = peps
                    .iter()
                    .zip(&labels)
                    .position(|(p, l)| p == "PEPTIDEK" && l == "target")
                    .unwrap();
                assert_eq!(prots[idx], "P1;P2;P3");
                if strategy == DecoyStrategy::None {
                    assert!(labels.iter().all(|l| l == "target"));
                    assert!(tids.iter().all(|&x| x == -1));
                    assert!(peps.iter().any(|p| p == "AAAAAK"));
                } else {
                    assert!(!peps.iter().any(|p| p == "AAAAAK"));
                    let targets: HashSet<String> = (0..t.nrows)
                        .filter(|&i| labels[i] == "target")
                        .map(|i| il_key(&peps[i]))
                        .collect();
                    let mut used = HashSet::new();
                    for i in (0..t.nrows).filter(|&i| labels[i] == "decoy") {
                        assert_eq!(labels[i - 1], "target");
                        assert_eq!(tids[i], ids[i - 1] as i32);
                        let key = il_key(&peps[i]);
                        assert!(!targets.contains(&key), "decoy {} hit target", peps[i]);
                        assert!(used.insert(key), "duplicate decoy {}", peps[i]);
                        assert_eq!(prots[i], format!("DECOY_{}", prots[i - 1]));
                    }
                    assert_eq!(used.len() * 2, t.nrows);
                }
                assert_eq!(t.has_column("protein_n_term"), protein_n_term);
            }
        }

        // Multi-chunk (> 65_536 rows) non-specific digest: deterministic across thread counts.
        let aa = b"ACDEFGHIKLMNPQRSTVWY";
        let mut st = 0xCAFE_BABE_1234_5678u64;
        let mut seq = String::with_capacity(3_000);
        for _ in 0..3_000 {
            st = splitmix64(&mut st);
            seq.push(aa[(st % aa.len() as u64) as usize] as char);
        }
        let big_fa = dir.join("big.fasta").to_string_lossy().into_owned();
        let big_out1 = dir.join("big1.parquet").to_string_lossy().into_owned();
        let big_out2 = dir.join("big2.parquet").to_string_lossy().into_owned();
        std::fs::write(&big_fa, format!(">BIG\n{seq}\n")).unwrap();
        let big_cfg = DigestConfig {
            enzyme: Enzyme::NonSpecific,
            min_len: 8,
            max_len: 20,
            ..Default::default()
        };
        let w1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                run_hashed(DigestParams {
                    fasta: &big_fa,
                    out: &big_out1,
                    cfg: &big_cfg,
                    rng_seed: 7,
                    protein_n_term: false,
                })
            })
            .unwrap();
        let w2 = run_hashed(DigestParams {
            fasta: &big_fa,
            out: &big_out2,
            cfg: &big_cfg,
            rng_seed: 7,
            protein_n_term: false,
        })
        .unwrap();
        assert!(w1.rows > WRITE_TABLE_CHUNK_ROWS as u64, "rows={}", w1.rows);
        assert_eq!(w1.rows, w2.rows);
        assert_eq!(w1.content_hash, w2.content_hash);
        assert_eq!(
            w1.content_hash,
            mumdia_io::hash::blake3_file(&big_out1).unwrap()
        );
        let t_big = mumdia_io::table::TableFile::open(&big_out1).unwrap();
        assert_eq!(
            t_big.u32("id").unwrap(),
            (0..w1.rows as u32).collect::<Vec<_>>()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn acc_lists_is_new_acc_matches_repeated_headers_and_tandem_repeats() {
        // Direct AccLists check covering inline->overflow, new-acc tandem repeat skip, and
        // repeated earlier header preserving unsorted first-seen order `[1, 2, 0]`.
        let mut lists = AccLists::new();
        lists.push_new(1); // B
        lists.add_existing(0, 1, false); // B repeat
        lists.add_existing(0, 2, true); // C (inline -> overflow [1, 2])
        lists.add_existing(0, 2, true); // C tandem repeat (O(1) tail skip)
        lists.add_existing(0, 0, false); // repeated >A absent from B's slot -> [1, 2, 0]
        lists.add_existing(0, 0, false); // duplicate >A skipped
        assert_eq!(lists.accs(0), &[1, 2, 0]);

        // End-to-end FASTA check: >A lacks PEPTIDEK first, then >B, >C (twice), >A (twice).
        let dir = std::env::temp_dir().join(format!("mumdia_digest_accl_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fa = dir.join("rep.fasta").to_string_lossy().into_owned();
        let out = dir.join("peptides.parquet").to_string_lossy().into_owned();
        std::fs::write(
            &fa,
            ">A\nAAAGGGLLLR\n>B\nPEPTIDEK\n>C\nPEPTIDEKPEPTIDEK\n>A\nPEPTIDEKPEPTIDEK\n",
        )
        .unwrap();
        let cfg = DigestConfig {
            missed_cleavages: 0,
            min_len: 5,
            ..Default::default()
        };
        run(DigestParams {
            fasta: &fa,
            out: &out,
            cfg: &cfg,
            rng_seed: 7,
            protein_n_term: false,
        })
        .unwrap();
        let t = mumdia_io::table::TableFile::open(&out).unwrap();
        let peps = t.str("peptide").unwrap();
        let prots = t.str("protein").unwrap();
        let labels = t.str("label").unwrap();
        let idx = peps
            .iter()
            .zip(&labels)
            .position(|(p, l)| p == "PEPTIDEK" && l == "target")
            .unwrap();
        assert_eq!(prots[idx], "B;C;A");

        // Shared across >500 unique proteins preserves exact P0;P1;...;P500 order.
        let mut many = String::new();
        let mut expected = Vec::with_capacity(501);
        for i in 0..501 {
            let name = format!("P{i}");
            many.push_str(&format!(">{name}\nPEPTIDEK\n"));
            expected.push(name);
        }
        let many_fa = dir.join("many.fasta").to_string_lossy().into_owned();
        let many_out = dir.join("many.parquet").to_string_lossy().into_owned();
        std::fs::write(&many_fa, many).unwrap();
        run(DigestParams {
            fasta: &many_fa,
            out: &many_out,
            cfg: &cfg,
            rng_seed: 7,
            protein_n_term: false,
        })
        .unwrap();
        let tm = mumdia_io::table::TableFile::open(&many_out).unwrap();
        let mpeps = tm.str("peptide").unwrap();
        let mprots = tm.str("protein").unwrap();
        let mlabels = tm.str("label").unwrap();
        let midx = mpeps
            .iter()
            .zip(&mlabels)
            .position(|(p, l)| p == "PEPTIDEK" && l == "target")
            .unwrap();
        assert_eq!(mprots[midx], expected.join(";"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_fasta_matches_bom_crlf_empty_seq_non_ascii_ws_and_errors() {
        // BOM + CRLF + headerless comment + blank line + empty-seq P1 + lowercase/VT ws + no trailing newline.
        let input = "\u{feff}; comment\r\n\r\n>P1\r\n>P2 desc\r\n\x0Bpeptider\x0B\r\nPEPTIDEK";
        let got = parse_fasta(input).unwrap();
        assert_eq!(
            got,
            vec![
                ("P1".to_string(), String::new()),
                ("P2".to_string(), "PEPTIDERPEPTIDEK".to_string()),
            ]
        );
        // Empty header reports exact 1-based line number.
        let err = parse_fasta(">P1\nAAAK\n>   \nPEPTIDEK\n")
            .unwrap_err()
            .to_string();
        assert!(err.contains("line 3"), "{err}");
        // Invalid UTF-8 in header and sequence both fail with line numbers.
        let bad_hdr = b">bad\xFF\nAAAK\n";
        let err_hdr = for_each_fasta_reader(&bad_hdr[..], &mut |_, _, _| Ok(()))
            .unwrap_err()
            .to_string();
        assert!(
            err_hdr.contains("line 1") && err_hdr.contains("UTF-8"),
            "{err_hdr}"
        );
        let bad_seq = b">P1\nAAA\xFFK\n";
        let err_seq = for_each_fasta_reader(&bad_seq[..], &mut |_, _, _| Ok(()))
            .unwrap_err()
            .to_string();
        assert!(
            err_seq.contains("line 2") && err_seq.contains("UTF-8"),
            "{err_seq}"
        );
    }

    #[test]
    fn digest_block_byte_cap_matches_single_block_byte_for_byte() {
        let dir = std::env::temp_dir().join(format!("mumdia_digest_bcap_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fa = dir.join("bcap.fasta").to_string_lossy().into_owned();
        let mut text = String::new();
        for i in 0..20 {
            let extra = if i % 3 == 0 { "peptider" } else { "WNDLLSTEFR" };
            text.push_str(&format!(
                ">sp|P{i:02}|E{i}_HUMAN Protein {i} OS=Homo sapiens GN=G{i}\nMPEPTIDEK{extra}AAAGGGLLLR\n"
            ));
        }
        // Repeated header accession keeps first header annotation and exercises is_new_acc=false.
        text.push_str(">sp|P00|E0_HUMAN Second desc OS=Homo sapiens GN=OTHER\nPEPTIDEK\n");
        std::fs::write(&fa, text).unwrap();
        let d_small = dir.join("small");
        let d_big = dir.join("big");
        std::fs::create_dir_all(&d_small).unwrap();
        std::fs::create_dir_all(&d_big).unwrap();
        let out_small = d_small
            .join("peptides.parquet")
            .to_string_lossy()
            .into_owned();
        let out_big = d_big
            .join("peptides.parquet")
            .to_string_lossy()
            .into_owned();
        let cfg = DigestConfig {
            missed_cleavages: 1,
            min_len: 5,
            ..Default::default()
        };
        let ws = run_hashed_with_block_limits(
            DigestParams {
                fasta: &fa,
                out: &out_small,
                cfg: &cfg,
                rng_seed: 7,
                protein_n_term: true,
            },
            1,
            8,
        )
        .unwrap();
        let wb = run_hashed_with_block_limits(
            DigestParams {
                fasta: &fa,
                out: &out_big,
                cfg: &cfg,
                rng_seed: 7,
                protein_n_term: true,
            },
            usize::MAX,
            usize::MAX,
        )
        .unwrap();
        assert_eq!(ws.content_hash, wb.content_hash);
        assert_eq!(
            std::fs::read(&out_small).unwrap(),
            std::fs::read(&out_big).unwrap()
        );
        let ann_small = crate::protein_annotations::beside(&out_small);
        let ann_big = crate::protein_annotations::beside(&out_big);
        assert_eq!(
            mumdia_io::hash::blake3_file(&ann_small.to_string_lossy()).unwrap(),
            mumdia_io::hash::blake3_file(&ann_big.to_string_lossy()).unwrap()
        );
        assert_eq!(
            std::fs::read(&ann_small).unwrap(),
            std::fs::read(&ann_big).unwrap()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn digest_zero_targets_after_decoy_drop_leaves_no_annotations_file() {
        let dir = std::env::temp_dir().join(format!("mumdia_digest_zdrop_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fa = dir.join("only_a.fasta").to_string_lossy().into_owned();
        let out = dir.join("peptides.parquet").to_string_lossy().into_owned();
        std::fs::write(&fa, ">P1\nAAAAAK\n").unwrap();
        let mut cfg = DigestConfig {
            missed_cleavages: 0,
            min_len: 5,
            ..Default::default()
        };
        cfg.decoy.strategy = DecoyStrategy::Reverse;
        let err = run(DigestParams {
            fasta: &fa,
            out: &out,
            cfg: &cfg,
            rng_seed: 7,
            protein_n_term: false,
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("gives no peptide"), "{err}");
        let ann = crate::protein_annotations::beside(&out);
        assert!(
            !ann.exists(),
            "protein_annotations.parquet should not exist"
        );
        for ent in std::fs::read_dir(&dir).unwrap().flatten() {
            let name = ent.file_name().to_string_lossy().into_owned();
            assert!(!name.contains(".tmp-"), "leftover temp file: {name}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn for_each_fasta_record_matches_read_fasta_and_filters_for_r6() {
        let dir = std::env::temp_dir().join(format!("mumdia_digest_r6_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fa = dir.join("r6.fasta").to_string_lossy().into_owned();
        std::fs::write(
            &fa,
            "\u{feff}>sp|P01|A_HUMAN Alpha OS=Homo sapiens GN=ALPA\r\npeptidek\r\n>sp|P02|B_HUMAN Beta OS=Homo sapiens GN=BETA\nAAAK\n",
        )
        .unwrap();
        let via_read = read_fasta(&fa).unwrap();
        let mut via_cb = Vec::new();
        let mut anns = Vec::new();
        for_each_fasta_record(&fa, |acc, header, seq| {
            via_cb.push((acc.to_string(), std::str::from_utf8(seq)?.to_string()));
            if let Some((key, ann)) = crate::protein_annotations::from_fasta_header(header) {
                assert_eq!(key, acc);
                anns.push(ann);
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(via_cb, via_read);
        assert_eq!(anns.len(), 2);
        assert_eq!(anns[0].protein_ids, "P01");
        assert_eq!(anns[0].protein_names, "A_HUMAN");
        assert_eq!(anns[0].genes, "ALPA");
        assert_eq!(anns[0].description, "Alpha");
        assert_eq!(anns[1].genes, "BETA");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
