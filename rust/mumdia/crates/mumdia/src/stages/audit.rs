//! Candidate audit `mumdia audit` (sensitivity program,
//! docs/20_sensitivity_and_quantification_playbook.md, backlog P0.3 / P0.4).
//!
//! Non-destructive, post-hoc observability: reconstruct, for every candidate in
//! the search space (the library precursors), the pipeline stage flags and the
//! EARLIEST rejection reason, by tracking which `candidate_id`s survive across the
//! artifact chain library -> psms(extract) -> competed(compete) -> scored(rescore).
//! Writes `candidate_audit.parquet` and prints the identification-loss waterfall.
//!
//! This stage never re-runs compute and never changes any pipeline output, so it
//! is safe to run after any search. It answers "where was each candidate first
//! lost?" at the resolution the artifacts allow. Extract writes no per-candidate
//! table, so "no fragment traces", "traces but no accepted peak" and every gate
//! rejection are one observable event (a candidate is in `psms` or it is not),
//! labelled `DID_NOT_SURVIVE_EXTRACTION`.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use anyhow::{Context, Result};
use mumdia_core::rejection::RejectionReason;
use mumdia_io::table::{Col, TableFile, TableWriter, WRITE_TABLE_CHUNK_ROWS};
use serde_json::json;
use tracing::info;

pub struct AuditParams<'a> {
    /// Library precursors parquet: the full candidate search space.
    pub library_precursors: &'a str,
    /// psms parquet written by `extract` (candidates that produced an accepted peak).
    pub psms: &'a str,
    /// competed parquet written by `compete` (survivors of within-group competition).
    pub competed: &'a str,
    /// scored parquet written by `rescore` (candidate_id + q_value).
    pub scored: &'a str,
    /// Output `candidate_audit.parquet`.
    pub out: &'a str,
    /// Precursor q-value threshold for `passed_precursor_fdr` / `reported`, applied to
    /// the scored table's `precursor_q` (the PSM `q_value` only on an older table
    /// without that column; `<out>.metrics.json` records which, as `q_unit`).
    pub q_threshold: f64,
    /// Run identifier stamped on every row.
    pub run_id: &'a str,
    /// Optional protein-substring marking entrapment candidates (e.g. `_HUMAN` for
    /// an E. coli sample vs an HYE library). Empty = no entrapment labelling.
    pub entrapment_substr: &'a str,
}

pub fn run(p: AuditParams) -> Result<u64> {
    let t0 = Instant::now();
    // `--out` must not be one of this stage's own inputs: every input is read
    // before the output is published, so writing over one replaces it and exits 0
    // (docs/31 F6). The shared guard existed and was wired into two stages.
    mumdia_io::refuse_output_over_input(
        p.out,
        &[
            ("--lib-precursors", p.library_precursors),
            ("--psms", p.psms),
            ("--competed", p.competed),
            ("--psms-scored", p.scored),
        ],
    )?;

    // Search space = all library precursors.
    let lib = TableFile::open(p.library_precursors)
        .with_context(|| format!("audit: reading library precursors {}", p.library_precursors))?;
    let cid = lib.u32("candidate_id")?;
    let mut pform = lib.str("peptidoform")?;
    let charge = lib.i32("charge")?;
    let mut label = lib.str("label")?;
    let protein = if p.entrapment_substr.is_empty() {
        None
    } else {
        Some(lib.str("protein")?)
    };
    let n = cid.len();

    // Survivor sets keyed by candidate_id from each downstream artifact. Projected: the
    // competed and scored artifacts carry ~390 feature columns and the audit wants three of
    // them, so an unprojected read decodes (and holds) the whole feature matrix for nothing.
    let extracted: HashSet<u32> = TableFile::open(p.psms)?
        .u32("candidate_id")?
        .into_iter()
        .collect();
    let competed: HashSet<u32> = TableFile::open(p.competed)?
        .u32("candidate_id")?
        .into_iter()
        .collect();
    let scored_t = TableFile::open(p.scored)?;
    // One run only. Every survivor set and q lookup here is keyed by candidate_id, so a
    // pooled table (several `source` values) would overwrite one run's q with another's
    // and attribute the last run's fate to every run (docs/29 #16). The split tables of
    // `run-experiment` are no way round it: they keep the experiment-wide grouped q, which
    // sits on one winning row across all runs, so a precursor accepted in every run would
    // fail the gates in every run but its winner's.
    if let Some(n_sources) = crate::stages::quant::pooled_source_count(&scored_t, p.scored)? {
        if n_sources > 1 {
            anyhow::bail!(
                "audit: {} is a pooled scored table with {n_sources} sources; the audit is \
                 per run and keys on candidate_id, so it needs the scored table of a \
                 single-file `mumdia run`. A run-experiment split table \
                 (<experiment>/<run>/scored.parquet) is no substitute: its precursor and \
                 peptide q are experiment-wide, on one winning row across all runs (the \
                 per-run unit there is run_psm_q)",
                p.scored
            );
        }
    }
    let scored_cid = scored_t.u32("candidate_id")?;
    // The gate is named `passed_precursor_fdr`, so it reads the precursor q. It read
    // the PSM `q_value` (docs/29 #16), a different unit: a PSM can pass at 1% while
    // its precursor group does not, and the other way round. Older scored tables have
    // no `precursor_q`; there the PSM q is used and the metrics say so.
    let (scored_q, q_unit) = if scored_t.has_column("precursor_q") {
        // Present means present: a column of the wrong type is an error, not a reason to
        // read another unit in its place (docs/30 R7, the absent-versus-malformed rule
        // quant applies to `source`).
        let v = scored_t
            .f64("precursor_q")
            .with_context(|| format!("audit: reading precursor_q from {}", p.scored))?;
        (v, "precursor_q")
    } else {
        tracing::warn!(
            scored = p.scored,
            "audit: no `precursor_q` column; the precursor gate falls back to the PSM \
             q_value, which is not the same unit"
        );
        (scored_t.f64("q_value")?, "q_value")
    };
    let q_by_cid: HashMap<u32, f64> = scored_cid.iter().copied().zip(scored_q).collect();
    // The peptide gate, when the table has a peptide q (present means present, as for
    // `precursor_q`). `rescore` writes `peptide_q_value` to each base peptide's winning row
    // only and 1.0 to its other precursors, so a target reads its base peptide's winner q,
    // as `precursors.tsv` does; a decoy keeps its own cell.
    let mut pepq_by_cid: HashMap<u32, f64> = HashMap::new();
    if scored_t.has_column("peptide_q_value") {
        let stored = scored_t
            .f64("peptide_q_value")
            .with_context(|| format!("audit: reading peptide_q_value from {}", p.scored))?;
        let target = scored_t.str_eq("label", "target")?;
        let base = scored_t.u32("base_peptide_id")?;
        let winner = crate::stages::report::peptide_winner_q(&scored_t, &target)?;
        for (i, c) in scored_cid.iter().enumerate() {
            let q = if target[i] {
                winner.get(&base[i]).copied().unwrap_or(1.0)
            } else {
                stored[i]
            };
            pepq_by_cid.insert(*c, q);
        }
    }

    // Output columns.
    // The library's own columns (candidate_id, peptidoform, charge, label) are written as
    // read: the table has one row per library row, in library order. Written a chunk at a
    // time, in the chunks `write_table` cuts a whole table into (so the file is the same
    // file): the run id and the reason are one string per row, and for a library of tens of
    // millions of candidates the two columns held whole were gigabytes of copies of a
    // handful of strings.
    let mut writer = TableWriter::new(p.out);
    let mut n_traced = 0u64;

    // Waterfall counters.
    let mut waterfall: HashMap<&'static str, u64> = HashMap::new();

    let mut start = 0usize;
    loop {
        let end = (start + WRITE_TABLE_CHUNK_ROWS).min(n);
        let k = end - start;
        let mut entrap_c: Vec<bool> = Vec::with_capacity(k);
        let mut f_traces: Vec<bool> = Vec::with_capacity(k);
        let mut f_variant: Vec<bool> = Vec::with_capacity(k);
        let mut f_td_winner: Vec<bool> = Vec::with_capacity(k);
        let mut f_prec_fdr: Vec<bool> = Vec::with_capacity(k);
        let mut f_pep_fdr: Vec<bool> = Vec::with_capacity(k);
        let mut f_reported: Vec<bool> = Vec::with_capacity(k);
        let mut reason_c: Vec<String> = Vec::with_capacity(k);
        for i in start..end {
            let c = cid[i];
            let is_decoy = label[i] == "decoy";
            let traces = extracted.contains(&c);
            let variant = competed.contains(&c);
            let q = q_by_cid.get(&c).copied();
            let in_scored = q.is_some();
            let passed_prec = q.map(|v| v <= p.q_threshold).unwrap_or(false);
            let passed_pep = pepq_by_cid
                .get(&c)
                .map(|v| *v <= p.q_threshold)
                .unwrap_or(passed_prec); // fall back to precursor gate when no peptide-q

            // Earliest rejection reason along the ladder.
            let reason: RejectionReason = if !traces {
                // Extraction produced no accepted row for this candidate; it records no reason.
                RejectionReason::DidNotSurviveExtraction
            } else if !variant {
                if is_decoy {
                    RejectionReason::OutcompetedByDecoy
                } else {
                    RejectionReason::OutcompetedByTarget
                }
            } else if !in_scored {
                // Competed, and no row of the scored table: the rescore prefilter
                // (`rescore.prefilter_keep_decoys`) removed it before the classifier, so it
                // has no q to fail. It used to read as a failed precursor FDR.
                RejectionReason::PrefilteredBeforeRescore
            } else if !passed_prec {
                RejectionReason::FailedPrecursorFdr
            } else if !passed_pep {
                RejectionReason::FailedPeptideFdr
            } else if is_decoy {
                // Passed every gate, and the report never writes a decoy (docs/30 R7).
                RejectionReason::RemovedDuringReporting
            } else {
                RejectionReason::Reported
            };
            *waterfall.entry(reason.code()).or_insert(0) += 1;
            n_traced += traces as u64;

            entrap_c.push(
                protein
                    .as_ref()
                    .is_some_and(|pr| pr[i].contains(p.entrapment_substr)),
            );
            f_traces.push(traces);
            f_variant.push(variant);
            f_td_winner.push(in_scored);
            f_prec_fdr.push(passed_prec);
            // The precursor gate and the peptide gate, as the column is documented.
            f_pep_fdr.push(passed_pep && passed_prec);
            // One definition of "reported": the rejection reason. The flag used to repeat
            // the precursor gate alone, so a row could read `reported = true` next to
            // `FAILED_PEPTIDE_FDR`, and a decoy could be reported (docs/30 R7). The gate
            // diagnostics keep their own columns above.
            f_reported.push(reason == RejectionReason::Reported);
            reason_c.push(reason.code().to_string());
        }
        writer.write_cols(vec![
            Col::Str("run_id".into(), vec![p.run_id.to_string(); k]),
            Col::U32("precursor_id".into(), cid[start..end].to_vec()),
            Col::Str(
                "modified_sequence".into(),
                pform[start..end].iter_mut().map(std::mem::take).collect(),
            ),
            Col::I32("charge".into(), charge[start..end].to_vec()),
            Col::Str(
                "target_decoy_label".into(),
                label[start..end].iter_mut().map(std::mem::take).collect(),
            ),
            Col::Bool("entrapment_label".into(), entrap_c),
            // in the search space by construction
            Col::Bool("candidate_generated".into(), vec![true; k]),
            // artifact resolution: an accepted peak == present in psms
            Col::Bool("traces_extracted".into(), f_traces.clone()),
            Col::Bool("peak_generated".into(), f_traces.clone()),
            Col::Bool("peak_selected".into(), f_traces),
            Col::Bool("variant_selected".into(), f_variant),
            Col::Bool("target_decoy_winner".into(), f_td_winner),
            Col::Bool("passed_precursor_fdr".into(), f_prec_fdr),
            Col::Bool("passed_peptide_fdr".into(), f_pep_fdr),
            Col::Bool("reported".into(), f_reported),
            Col::Str("rejection_reason".into(), reason_c),
        ])?;
        start = end;
        // A zero-row library still writes its one empty chunk, which fixes the schema.
        if start >= n {
            break;
        }
    }
    let rows = writer.close()?;

    // Stage-level metrics + waterfall (P0.4), written next to the audit table.
    let n_extracted = extracted.len() as u64;
    let n_competed = competed.len() as u64;
    // The recall counts the library's candidates that were extracted. `extracted` counts
    // every id of the psms table, and against another library than the one it was extracted
    // from that is more ids than the library has: a recall above 1.
    if n_extracted > n_traced {
        tracing::warn!(
            psms = p.psms,
            extracted = n_extracted,
            in_library = n_traced,
            "audit: the psms table holds candidates the library does not; is it this \
             library's extraction?"
        );
    }
    let n_reported = *waterfall.get("REPORTED").unwrap_or(&0);
    let metrics = json!({
        "run_id": p.run_id,
        "q_threshold": p.q_threshold,
        "q_unit": q_unit,
        "search_space": n,
        "extracted": n_extracted,
        "competed": n_competed,
        "reported": n_reported,
        "trace_recall": n_traced as f64 / (n.max(1) as f64),
        "waterfall": waterfall.iter().map(|(k, v)| (k.to_string(), *v)).collect::<std::collections::BTreeMap<_, _>>(),
    });
    mumdia_io::json::write_json(&format!("{}.metrics.json", p.out), &metrics)?;

    let elapsed = t0.elapsed().as_millis();
    let mut wf: Vec<(&&str, &u64)> = waterfall.iter().collect();
    wf.sort_by_key(|(_, v)| std::cmp::Reverse(**v));
    let wf_str: String = wf
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(" ");
    info!(
        search_space = n,
        extracted = n_extracted,
        competed = n_competed,
        reported = n_reported,
        elapsed_ms = elapsed,
        "audit: done"
    );
    info!("audit waterfall: {wf_str}");
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_io::table::write_table;

    /// A candidate that competed and is no row of the scored table was removed by the
    /// rescore prefilter: it has no q to fail, and says so. Over more rows than one chunk,
    /// so the chunked writer's seams are read back too; and candidates of the psms table
    /// that the library does not hold do not lift the recall above 1.
    #[test]
    fn a_prefiltered_candidate_is_not_a_failed_precursor_fdr() {
        let n = WRITE_TABLE_CHUNK_ROWS as u32 + 5_000;
        let lib = tmp("lib_pre.parquet");
        let psms = tmp("psms_pre.parquet");
        let comp = tmp("comp_pre.parquet");
        let scored = tmp("scored_pre.parquet");
        let out = tmp("audit_pre.parquet");
        let cids: Vec<u32> = (0..n).collect();
        let labels: Vec<&str> = cids
            .iter()
            .map(|c| if c % 5 == 4 { "decoy" } else { "target" })
            .collect();
        write_lib(&lib, &cids, &labels);
        // Every candidate extracted and competed, with ten ids of another library; the
        // prefilter kept every third, of which every second fails the precursor q.
        let mut extracted = cids.clone();
        extracted.extend(n + 100..n + 110);
        write_cid_only(&psms, &extracted);
        write_cid_only(&comp, &cids);
        let kept: Vec<u32> = cids.iter().copied().filter(|c| c % 3 == 0).collect();
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), kept.clone()),
                Col::F64(
                    "precursor_q".into(),
                    kept.iter()
                        .map(|c| if c % 2 == 0 { 0.001 } else { 0.5 })
                        .collect(),
                ),
            ],
        )
        .unwrap();
        let rows = run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap();
        assert_eq!(rows, n as u64);
        let a = TableFile::open(&out).unwrap();
        assert_eq!(a.u32("precursor_id").unwrap(), cids);
        assert_eq!(a.str("target_decoy_label").unwrap(), labels);
        assert!(a.str("run_id").unwrap().iter().all(|r| r == "t"));
        let reason = a.str("rejection_reason").unwrap();
        let winner = a.bool("target_decoy_winner").unwrap();
        let passed = a.bool("passed_precursor_fdr").unwrap();
        for &c in &[0u32, 1, 2, 3, 4, 9, 65_535, 65_536, 65_537, 65_538, n - 1] {
            let i = c as usize;
            let want = if c % 3 != 0 {
                "PREFILTERED_BEFORE_RESCORE"
            } else if c % 2 != 0 {
                "FAILED_PRECURSOR_FDR"
            } else if labels[i] == "decoy" {
                "REMOVED_DURING_REPORTING"
            } else {
                "REPORTED"
            };
            assert_eq!(reason[i], want, "candidate {c}");
            assert_eq!(winner[i], c % 3 == 0, "candidate {c}");
            assert_eq!(passed[i], c % 6 == 0, "candidate {c}");
        }
        assert_eq!(
            a.str("modified_sequence").unwrap()[65_537],
            "PEP65537",
            "the library's own strings survive the chunk seam"
        );
        let m: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out}.metrics.json")).unwrap();
        let prefiltered = cids.iter().filter(|c| *c % 3 != 0).count();
        assert_eq!(m["waterfall"]["PREFILTERED_BEFORE_RESCORE"], prefiltered);
        assert_eq!(m["extracted"], n as u64 + 10);
        assert_eq!(m["trace_recall"], 1.0);
    }

    fn tmp(name: &str) -> String {
        // Unique per process: a fixed name races when two `cargo test` runs share a
        // machine, which is the convention docs/14 states and four other test modules
        // already follow.
        let dir = std::env::temp_dir().join(format!("mumdia_audit_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name).to_str().unwrap().to_string()
    }

    fn write_lib(path: &str, cids: &[u32], labels: &[&str]) {
        write_table(
            path,
            vec![
                Col::U32("candidate_id".into(), cids.to_vec()),
                Col::Str(
                    "peptidoform".into(),
                    cids.iter().map(|c| format!("PEP{c}")).collect(),
                ),
                Col::I32("charge".into(), cids.iter().map(|_| 2i32).collect()),
                Col::Str(
                    "label".into(),
                    labels.iter().map(|s| s.to_string()).collect(),
                ),
                Col::Str(
                    "protein".into(),
                    cids.iter().map(|_| "sp|X|ECOLI".to_string()).collect(),
                ),
            ],
        )
        .unwrap();
    }
    fn write_cid_only(path: &str, cids: &[u32]) {
        write_table(path, vec![Col::U32("candidate_id".into(), cids.to_vec())]).unwrap();
    }

    #[test]
    fn waterfall_assigns_earliest_loss_per_candidate() {
        // 6 candidates in the library. Fates:
        //  1 target  -> reported          (extract+compete+scored q<=0.01)
        //  2 target  -> failed precursor  (scored q=0.5)
        //  3 target  -> outcompeted       (extract yes, compete no)
        //  4 target  -> did not survive extraction (not extracted)
        //  5 decoy   -> outcompeted decoy (extract yes, compete no)
        //  6 decoy   -> did not survive extraction (not extracted)
        let lib = tmp("lib.parquet");
        let psms = tmp("psms.parquet");
        let comp = tmp("comp.parquet");
        let scored = tmp("scored.parquet");
        let out = tmp("candidate_audit.parquet");
        write_lib(
            &lib,
            &[1, 2, 3, 4, 5, 6],
            &["target", "target", "target", "target", "decoy", "decoy"],
        );
        write_cid_only(&psms, &[1, 2, 3, 5]); // 4,6 never extracted
        write_cid_only(&comp, &[1, 2]); // 3,5 outcompeted
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::F64("q_value".into(), vec![0.001, 0.5]),
            ],
        )
        .unwrap();

        let rows = run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap();
        assert_eq!(rows, 6);

        let a = TableFile::open(&out).unwrap();
        let cid = a.u32("precursor_id").unwrap();
        let reason = a.str("rejection_reason").unwrap();
        let reported = a.bool("reported").unwrap();
        let by: std::collections::HashMap<u32, (String, bool)> = cid
            .iter()
            .cloned()
            .zip(reason.into_iter().zip(reported))
            .collect();
        assert_eq!(by[&1].0, "REPORTED");
        assert!(by[&1].1);
        assert_eq!(by[&2].0, "FAILED_PRECURSOR_FDR");
        assert!(!by[&2].1);
        assert_eq!(by[&3].0, "OUTCOMPETED_BY_TARGET");
        assert_eq!(by[&4].0, "DID_NOT_SURVIVE_EXTRACTION");
        assert_eq!(by[&5].0, "OUTCOMPETED_BY_DECOY");
        assert_eq!(by[&6].0, "DID_NOT_SURVIVE_EXTRACTION");
    }

    #[test]
    fn the_precursor_gate_reads_precursor_q_not_psm_q() {
        // Two candidates whose PSM and precursor q lie on opposite sides of 1%. The
        // label `passed_precursor_fdr` has to follow `precursor_q` (docs/29 #16).
        let lib = tmp("lib_q.parquet");
        let psms = tmp("psms_q.parquet");
        let comp = tmp("comp_q.parquet");
        let scored = tmp("scored_q.parquet");
        let out = tmp("audit_q.parquet");
        write_lib(&lib, &[1, 2], &["target", "target"]);
        write_cid_only(&psms, &[1, 2]);
        write_cid_only(&comp, &[1, 2]);
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::F64("q_value".into(), vec![0.001, 0.5]),
                Col::F64("precursor_q".into(), vec![0.5, 0.001]),
            ],
        )
        .unwrap();
        run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap();
        let a = TableFile::open(&out).unwrap();
        let cid = a.u32("precursor_id").unwrap();
        let reason = a.str("rejection_reason").unwrap();
        let passed = a.bool("passed_precursor_fdr").unwrap();
        let by: std::collections::HashMap<u32, (String, bool)> = cid
            .iter()
            .cloned()
            .zip(reason.into_iter().zip(passed))
            .collect();
        // PSM q 0.001 but precursor q 0.5: fails the precursor gate.
        assert_eq!(by[&1], ("FAILED_PRECURSOR_FDR".to_string(), false));
        // PSM q 0.5 but precursor q 0.001: passes it.
        assert_eq!(by[&2], ("REPORTED".to_string(), true));
        let m: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out}.metrics.json")).unwrap();
        assert_eq!(m["q_unit"], "precursor_q");
    }

    #[test]
    fn the_reported_flag_follows_the_reason_and_the_report_rules() {
        // docs/30 R7: a target passing the precursor gate but not the peptide gate, a
        // target passing both, and a decoy passing both. Only the second is reported,
        // the flag says so, and the metrics count the same row.
        let lib = tmp("lib_rep.parquet");
        let psms = tmp("psms_rep.parquet");
        let comp = tmp("comp_rep.parquet");
        let scored = tmp("scored_rep.parquet");
        let out = tmp("audit_rep.parquet");
        write_lib(&lib, &[1, 2, 3], &["target", "target", "decoy"]);
        write_cid_only(&psms, &[1, 2, 3]);
        write_cid_only(&comp, &[1, 2, 3]);
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2, 3]),
                Col::Str(
                    "label".into(),
                    vec!["target".into(), "target".into(), "decoy".into()],
                ),
                Col::U32("base_peptide_id".into(), vec![10, 20, 30]),
                Col::F64("q_value".into(), vec![0.001, 0.001, 0.001]),
                Col::F64("precursor_q".into(), vec![0.001, 0.001, 0.001]),
                Col::F64("peptide_q_value".into(), vec![0.5, 0.001, 0.001]),
            ],
        )
        .unwrap();
        run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap();
        let a = TableFile::open(&out).unwrap();
        let cid = a.u32("precursor_id").unwrap();
        let reason = a.str("rejection_reason").unwrap();
        let reported = a.bool("reported").unwrap();
        let by: std::collections::HashMap<u32, (String, bool)> = cid
            .iter()
            .cloned()
            .zip(reason.into_iter().zip(reported))
            .collect();
        assert_eq!(by[&1], ("FAILED_PEPTIDE_FDR".to_string(), false));
        assert_eq!(by[&2], ("REPORTED".to_string(), true));
        assert_eq!(by[&3], ("REMOVED_DURING_REPORTING".to_string(), false));
        let m: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out}.metrics.json")).unwrap();
        assert_eq!(m["reported"], 1);
    }

    #[test]
    fn a_target_reads_its_base_peptides_winner_q_and_a_decoy_its_own() {
        // rescore writes peptide_q_value to each base peptide's winning row and 1.0 to the
        // rest. 1 and 2 are two charges of one accepted peptide (base 7, winner 1), 3 is
        // their decoy; 4 is a target whose base peptide (9) its decoy 5 won.
        let lib = tmp("lib_sib.parquet");
        let psms = tmp("psms_sib.parquet");
        let comp = tmp("comp_sib.parquet");
        let scored = tmp("scored_sib.parquet");
        let out = tmp("audit_sib.parquet");
        let cids = [1, 2, 3, 4, 5];
        let labels = ["target", "target", "decoy", "target", "decoy"];
        write_lib(&lib, &cids, &labels);
        write_cid_only(&psms, &cids);
        write_cid_only(&comp, &cids);
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), cids.to_vec()),
                Col::Str(
                    "label".into(),
                    labels.iter().map(|s| s.to_string()).collect(),
                ),
                Col::U32("base_peptide_id".into(), vec![7, 7, 7, 9, 9]),
                Col::F64("q_value".into(), vec![0.001; 5]),
                Col::F64(
                    "precursor_q".into(),
                    vec![0.001, 0.004, 0.001, 0.001, 0.001],
                ),
                Col::F64("peptide_q_value".into(), vec![0.001, 1.0, 1.0, 1.0, 0.001]),
            ],
        )
        .unwrap();
        run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap();
        let a = TableFile::open(&out).unwrap();
        let reason = a.str("rejection_reason").unwrap();
        let passed = a.bool("passed_peptide_fdr").unwrap();
        assert_eq!(
            reason,
            [
                "REPORTED",
                "REPORTED",
                "FAILED_PEPTIDE_FDR",
                "FAILED_PEPTIDE_FDR",
                "REMOVED_DURING_REPORTING"
            ]
        );
        assert_eq!(passed, [true, true, false, false, true]);
    }

    #[test]
    fn a_present_but_malformed_peptide_q_column_is_an_error() {
        let lib = tmp("lib_badpep.parquet");
        let psms = tmp("psms_badpep.parquet");
        let comp = tmp("comp_badpep.parquet");
        let scored = tmp("scored_badpep.parquet");
        let out = tmp("audit_badpep.parquet");
        write_lib(&lib, &[1], &["target"]);
        write_cid_only(&psms, &[1]);
        write_cid_only(&comp, &[1]);
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![1]),
                Col::F64("precursor_q".into(), vec![0.001]),
                Col::I32("peptide_q_value".into(), vec![0]),
            ],
        )
        .unwrap();
        let e = run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("peptide_q_value"), "{e}");
    }

    #[test]
    fn a_present_but_malformed_precursor_q_column_is_an_error_not_a_fallback() {
        let lib = tmp("lib_bad.parquet");
        let psms = tmp("psms_bad.parquet");
        let comp = tmp("comp_bad.parquet");
        let scored = tmp("scored_bad.parquet");
        let out = tmp("audit_bad.parquet");
        write_lib(&lib, &[1], &["target"]);
        write_cid_only(&psms, &[1]);
        write_cid_only(&comp, &[1]);
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![1]),
                Col::F64("q_value".into(), vec![0.001]),
                Col::I32("precursor_q".into(), vec![0]),
            ],
        )
        .unwrap();
        let e = run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("precursor_q"), "{e}");
    }

    #[test]
    fn a_pooled_scored_table_is_refused() {
        // Keyed by candidate_id alone, a two-source table would let the second run's q
        // overwrite the first's. The audit reads a single-file `run`'s table.
        let lib = tmp("lib_pool.parquet");
        let psms = tmp("psms_pool.parquet");
        let comp = tmp("comp_pool.parquet");
        let scored = tmp("scored_pool.parquet");
        let out = tmp("audit_pool.parquet");
        write_lib(&lib, &[1], &["target"]);
        write_cid_only(&psms, &[1]);
        write_cid_only(&comp, &[1]);
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![1, 1]),
                Col::U32("source".into(), vec![0, 1]),
                Col::F64("q_value".into(), vec![0.001, 0.5]),
                Col::F64("precursor_q".into(), vec![0.001, 0.5]),
            ],
        )
        .unwrap();
        let e = run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "",
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("pooled") && e.contains("2 sources"), "{e}");
    }

    #[test]
    fn entrapment_label_from_protein_substring() {
        let lib = tmp("lib2.parquet");
        // one ECOLI, one HUMAN protein
        write_table(
            &lib,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::Str("peptidoform".into(), vec!["A".into(), "B".into()]),
                Col::I32("charge".into(), vec![2, 3]),
                Col::Str("label".into(), vec!["target".into(), "target".into()]),
                Col::Str(
                    "protein".into(),
                    vec!["sp|X|EFTU_ECOLI".into(), "sp|Y|ALBU_HUMAN".into()],
                ),
            ],
        )
        .unwrap();
        let psms = tmp("psms2.parquet");
        let comp = tmp("comp2.parquet");
        let scored = tmp("scored2.parquet");
        let out = tmp("audit2.parquet");
        write_cid_only(&psms, &[1, 2]);
        write_cid_only(&comp, &[1, 2]);
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::F64("q_value".into(), vec![0.001, 0.001]),
            ],
        )
        .unwrap();
        run(AuditParams {
            library_precursors: &lib,
            psms: &psms,
            competed: &comp,
            scored: &scored,
            out: &out,
            q_threshold: 0.01,
            run_id: "t",
            entrapment_substr: "_HUMAN",
        })
        .unwrap();
        let a = TableFile::open(&out).unwrap();
        let entrap = a.bool("entrapment_label").unwrap();
        assert_eq!(entrap, vec![false, true]);
    }
}
