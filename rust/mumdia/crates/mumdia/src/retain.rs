//! Output retention (`output.retain`, docs/01_overview_and_dataflow.md "Output retention").
//!
//! After a successful `run` or `run-experiment` the orchestrator removes the files its
//! retention tier does not keep. The rules are the ones `scripts/prune_outputs.py` applies to
//! a finished directory, and the two must stay in step: a file has a class
//! ([`Class`]), decided by its path alone and by whether the second pass applied, and a tier
//! keeps a fixed set of classes. A file the rules do not know is never removed, and neither
//! is a file the run was given as input ([`Layout::inputs`]).
//!
//! Every `.json` and `.tsv` file is a result: the reports, schemas and summaries of the
//! removed tables stay, so the provenance of what was computed survives what was deleted.
//!
//! One file is rewritten rather than removed: under `evidence` each run's
//! `spectra_ms2.parquet` is thinned in place to the apex scans of its scored rows at
//! `run_psm_q <= ` [`THIN_Q_MAX`] ([`thin`]).

use anyhow::{Context, Result};
use mumdia_core::config::Retain;
use mumdia_core::manifest::{RemovedFile, Retention, ThinnedFile};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use tracing::{info, warn};

/// What a file is, for retention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Kept by every tier.
    Results,
    /// Kept by `evidence`, `viewer` and `all`: the evidence tables.
    Viewer,
    /// Kept by `viewer` and `all`: the converted peak tables, which `convert` writes again
    /// from the input. Under `evidence` the MS2 table is thinned instead ([`thin`]).
    Spectra,
    /// Kept by `all` only: superseded or working tables nothing reads after the run.
    Intermediate,
    /// Kept by `all` only: sidecar handoff files.
    Scratch,
    /// Not known to the rules; never removed.
    Unknown,
}

impl Class {
    pub fn as_str(self) -> &'static str {
        match self {
            Class::Results => "results",
            Class::Viewer => "viewer",
            Class::Spectra => "spectra",
            Class::Intermediate => "intermediate",
            Class::Scratch => "scratch",
            Class::Unknown => "unknown",
        }
    }
}

/// Whether `tier` keeps a file of class `c`.
pub fn keeps(tier: Retain, c: Class) -> bool {
    match tier {
        Retain::All => true,
        Retain::Viewer => matches!(
            c,
            Class::Results | Class::Viewer | Class::Spectra | Class::Unknown
        ),
        Retain::Evidence => matches!(c, Class::Results | Class::Viewer | Class::Unknown),
        Retain::Results => matches!(c, Class::Results | Class::Unknown),
    }
}

/// The shape of an output directory.
#[derive(Clone, Debug, Default)]
pub struct Layout {
    /// `run-experiment` (run directories under the root) rather than a single `run`.
    pub experiment: bool,
    /// The run directory names of an experiment.
    pub runs: BTreeSet<String>,
    /// The experiment's `experiment.second_pass` is not null.
    pub second_pass: bool,
    /// The run's own input files that lie in the output directory ([`inputs_in`]). They are
    /// the user's, so no tier removes them, whatever their name: a library built by an
    /// earlier run into this directory and searched from it would otherwise go with the
    /// FASTA-built library of the same name.
    pub inputs: BTreeSet<String>,
}

/// The input paths of a run that lie in `out_dir`, relative to it and `/`-separated, for
/// [`Layout::inputs`].
/// shortcut: compares absolute paths as written (no symbolic link or letter case is
/// resolved); resolve them if an input is ever reached through a link into the directory.
pub fn inputs_in<'a>(out_dir: &str, paths: impl IntoIterator<Item = &'a str>) -> BTreeSet<String> {
    let base = absolute(Path::new(out_dir));
    paths
        .into_iter()
        .filter_map(|p| {
            let abs = absolute(Path::new(p));
            let rel = abs.strip_prefix(&base).ok()?;
            Some(
                rel.components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/"),
            )
        })
        .collect()
}

const ROOT_RESULTS: &[&str] = &[
    "scored_combined.parquet",
    "scored_mbr.parquet",
    "mbr_transferred.parquet",
    "lfq_maxlfq.parquet",
    "lfq_maxlfq.parquet.peptide.parquet",
    "lfq_maxlfq.parquet.precursor.parquet",
    "quant_normalisation.parquet",
    "localisation_experiment.parquet",
    // The report's protein annotations (`protein_annotations`), read by `mumdia report`.
    "protein_annotations.parquet",
];
/// A FASTA-built library in the output directory: the searched library, which a viewer
/// shows predicted fragments from; the empirical library replaces it under a second pass.
const ROOT_LIBRARY: &[&str] = &[
    "fragment_library_precursors.parquet",
    "fragment_library_fragments.parquet",
];
const ROOT_INTERMEDIATE: &[&str] = &[
    "peptides.parquet",
    "peptidoforms.parquet",
    "fragment_library_precursors_deeplc.parquet",
];
const RUN_RESULTS: &[&str] = &[
    "scored.parquet",
    "psms_scored.parquet",
    "peptide_quant.parquet",
    "protein_group_quant.parquet",
    "fragment_quant.parquet",
    "quant_fragments.parquet",
    "localisation.parquet",
];
/// A run's evidence tables. Under a second pass these first-pass copies are not read.
pub const RUN_EVIDENCE: &[&str] = &[
    "run_windows.parquet",
    "chromatograms.parquet",
    // `extract.q1_traces`: the same traces on Q1 cycles (SCIEX ZT Scan DIA).
    "chromatograms_q1.parquet",
    "features.parquet",
    "psms_competed.parquet",
    "psms_extracted.parquet",
    "psms_extracted.parquet.peaks.parquet",
    "seed_psms.parquet",
];
/// The peak tables of `<run>/spectra/`. The directory's other tables (the isolation windows
/// and the MS2-to-MS1 map) are megabytes and stay with the evidence.
const SPECTRA_PEAKS: &[&str] = &["spectra_ms1.parquet", "spectra_ms2.parquet"];
const RUN_INTERMEDIATE: &[&str] = &[
    "fragment_library_precursors_multihead.parquet",
    "fragment_library_precursors_ft.parquet",
    "fragment_library_precursors_deeplc.parquet",
    "library_tag_prefiltered_precursors.parquet",
    "library_tag_prefiltered_fragments.parquet",
    "peptidoforms_tag_prefiltered.parquet",
    "candidate_audit.parquet",
    "run.pin",
];

/// `<name>.tmp-<pid>-<n>`: an unfinished atomic write.
fn is_tmp(name: &str) -> bool {
    let Some(i) = name.rfind(".tmp-") else {
        return false;
    };
    let rest = &name[i + 5..];
    let mut it = rest.splitn(2, '-');
    let (a, b) = (it.next().unwrap_or(""), it.next().unwrap_or(""));
    !a.is_empty()
        && !b.is_empty()
        && a.bytes().all(|c| c.is_ascii_digit())
        && b.bytes().all(|c| c.is_ascii_digit())
}

/// The class of the file at `rel` (relative to the output directory, `/`-separated).
pub fn classify(rel: &str, layout: &Layout) -> Class {
    let parts: Vec<&str> = rel.split('/').filter(|s| !s.is_empty()).collect();
    let Some(&name) = parts.last() else {
        return Class::Unknown;
    };
    if is_tmp(name) || layout.inputs.contains(rel) {
        return Class::Unknown;
    }
    if parts[..parts.len() - 1].contains(&"sidecar_work") {
        return Class::Scratch;
    }
    if name.ends_with(".json") || name.ends_with(".tsv") {
        return Class::Results;
    }
    let second = layout.second_pass;
    if !layout.experiment {
        return run_class(&parts, false, true);
    }
    if parts.len() == 1 {
        return root_class(name, second);
    }
    match parts[0] {
        // The first-pass rescore: superseded by the second pass's, or copied up to the
        // experiment root when the second pass did not apply.
        "first_pass" => Class::Intermediate,
        "second_pass" => {
            if parts[1] == "library" {
                Class::Results
            } else if parts.len() >= 3 && layout.runs.contains(parts[1]) && second {
                Class::Viewer
            } else {
                Class::Unknown
            }
        }
        r if layout.runs.contains(r) => run_class(&parts[1..], second, false),
        _ => Class::Unknown,
    }
}

fn root_class(name: &str, second: bool) -> Class {
    if ROOT_RESULTS.contains(&name) {
        Class::Results
    } else if ROOT_LIBRARY.contains(&name) {
        if second {
            Class::Intermediate
        } else {
            Class::Viewer
        }
    } else if ROOT_INTERMEDIATE.contains(&name) {
        Class::Intermediate
    } else {
        Class::Unknown
    }
}

fn run_class(parts: &[&str], second: bool, root: bool) -> Class {
    let name = parts[parts.len() - 1];
    let evidence = if second {
        Class::Intermediate
    } else {
        Class::Viewer
    };
    if parts.len() == 1 {
        if root {
            let c = root_class(name, second);
            if c != Class::Unknown {
                return c;
            }
        }
        return if RUN_RESULTS.contains(&name) {
            Class::Results
        } else if RUN_EVIDENCE.contains(&name) {
            evidence
        } else if RUN_INTERMEDIATE.contains(&name) {
            Class::Intermediate
        } else {
            Class::Unknown
        };
    }
    match parts[0] {
        "spectra" if SPECTRA_PEAKS.contains(&name) => Class::Spectra,
        "spectra" => Class::Viewer,
        "rt_bootstrap" => Class::Intermediate,
        // Window-group bands (docs/33): each band's evidence tables and the overlap losers.
        "groups" => evidence,
        _ => Class::Unknown,
    }
}

/// Every regular file under `dir`, relative and `/`-separated, sorted. Symbolic links are
/// skipped (never followed or removed), and so is a `.d` directory.
fn walk(dir: &Path) -> Result<Vec<(String, std::fs::Metadata)>> {
    fn rec(base: &Path, dir: &Path, out: &mut Vec<(String, std::fs::Metadata)>) -> Result<()> {
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .with_context(|| format!("listing {}", dir.display()))?
            .collect::<std::io::Result<_>>()?;
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            let path = e.path();
            let ft = e.file_type()?;
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                let n = e.file_name().to_string_lossy().to_ascii_lowercase();
                if !n.ends_with(".d") {
                    rec(base, &path, out)?;
                }
            } else if ft.is_file() {
                let rel = path
                    .strip_prefix(base)
                    .expect("under the base")
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                out.push((rel, e.metadata()?));
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    rec(dir, dir, &mut out)?;
    Ok(out)
}

#[cfg(unix)]
fn inode(m: &std::fs::Metadata) -> Option<((u64, u64), u64)> {
    use std::os::unix::fs::MetadataExt;
    Some(((m.dev(), m.ino()), m.nlink()))
}
#[cfg(not(unix))]
fn inode(_m: &std::fs::Metadata) -> Option<((u64, u64), u64)> {
    None
}

/// The content hashes a manifest recorded, by path relative to `out_dir`. `records` are the
/// `(path, content_hash)` pairs of its artifacts, paths as the orchestrator wrote them
/// (`<out_dir>/<rel>`).
pub fn hashes_by_rel<'a>(
    out_dir: &str,
    records: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> BTreeMap<String, String> {
    let base = Path::new(out_dir);
    let mut m = BTreeMap::new();
    for (path, hash) in records {
        if let Ok(rel) = Path::new(path).strip_prefix(base) {
            let rel = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            m.insert(rel, hash.to_string());
        }
    }
    m
}

/// What `tier` removes from `out_dir`. `None` under `all`.
pub fn plan(
    out_dir: &Path,
    tier: Retain,
    layout: &Layout,
    hashes: &BTreeMap<String, String>,
) -> Result<Option<Retention>> {
    if tier == Retain::All {
        return Ok(None);
    }
    let files = walk(out_dir)?;
    let mut links_in_dir: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    for (_, m) in &files {
        if let Some((ino, _)) = inode(m) {
            *links_in_dir.entry(ino).or_default() += 1;
        }
    }
    let removed: Vec<(String, Class, std::fs::Metadata)> = files
        .into_iter()
        .filter(|(rel, _)| rel != "pruned.json")
        .filter_map(|(rel, m)| {
            let c = classify(&rel, layout);
            (!keeps(tier, c)).then_some((rel, c, m))
        })
        .collect();
    let mut removed_links: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    for (_, _, m) in &removed {
        if let Some((ino, _)) = inode(m) {
            *removed_links.entry(ino).or_default() += 1;
        }
    }
    let mut freed = 0u64;
    let mut seen = BTreeSet::new();
    for (_, _, m) in &removed {
        match inode(m) {
            None => freed += m.len(),
            Some((ino, nlink)) => {
                if removed_links[&ino] == links_in_dir[&ino]
                    && links_in_dir[&ino] == nlink
                    && seen.insert(ino)
                {
                    freed += m.len();
                }
            }
        }
    }
    let mut files: Vec<RemovedFile> = removed
        .iter()
        .map(|(rel, c, m)| RemovedFile {
            content_hash: hashes.get(rel).cloned(),
            path: rel.clone(),
            class: c.as_str().to_string(),
            bytes: m.len(),
        })
        .collect();
    let mut bytes_removed: u64 = files.iter().map(|f| f.bytes).sum();
    // What the run already removed while it ran ([`remove_early`]). Read, not taken: the
    // list is emptied by [`remove`], so planning twice names these files both times. An
    // early removal does not know the file's hash; the manifest's records do.
    for (mut f, f_freed) in early_under(out_dir, false) {
        if f.content_hash.is_none() {
            f.content_hash = hashes.get(&f.path).cloned();
        }
        bytes_removed += f.bytes;
        freed += f_freed;
        files.push(f);
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(Some(Retention {
        tier: tier.as_str().to_string(),
        second_pass: layout.second_pass,
        bytes_removed,
        bytes_freed: freed,
        removed: files,
        thinned: Vec::new(),
    }))
}

/// Largest `run_psm_q` of a scored row whose apex scan keeps its peaks under `evidence`,
/// targets and decoys alike. Without a cut a run with no second pass keeps most of its scans,
/// because its scored table holds every first-pass candidate: measured on one run, 3.04 M
/// scored rows put an apex on 57.0% of the MS2 scans (71.8% of the peaks), and the rows at
/// this cut on 5.5% (7.6%). `scripts/prune_outputs.py` carries the same value.
pub const THIN_Q_MAX: f64 = 0.05;

/// The `apex_rt` values, as bits, of the rows of the scored table `scored` at `run_psm_q <=`
/// [`THIN_Q_MAX`] (`q_value` in a table without that column). `None` when the table is
/// missing or has no `apex_rt` or no q column.
fn apex_rt_bits(scored: &Path) -> Result<Option<BTreeSet<u64>>> {
    if !scored.is_file() {
        return Ok(None);
    }
    let t = mumdia_io::table::TableFile::open(&scored.to_string_lossy())?;
    let q = ["run_psm_q", "q_value"]
        .into_iter()
        .find(|c| t.has_column(c));
    let (true, Some(q)) = (t.has_column("apex_rt"), q) else {
        return Ok(None);
    };
    Ok(Some(
        t.f64("apex_rt")?
            .into_iter()
            .zip(t.f64(q)?)
            .filter(|&(_, q)| q <= THIN_Q_MAX)
            .map(|(rt, _)| rt.to_bits())
            .collect(),
    ))
}

/// Under `evidence`, thin each run's `spectra_ms2.parquet` in place instead of removing it,
/// and move it in `r` from `removed` to `thinned` ([`crate::spectra::thin_ms2`]). A scan
/// keeps its peaks when its retention time is, bit for bit, the `apex_rt` of a row of the
/// run's final scored table (`<run>/scored.parquet` in an experiment, `psms_scored.parquet`
/// in a single run) at `run_psm_q <=` [`THIN_Q_MAX`], targets and decoys. A run without that
/// table or its columns keeps the plan: its peak table is removed, with a warning. Called after
/// [`plan`] and before the manifest is written, so the manifest records the result; a
/// failure is the run's.
/// The runs' tables are thinned `THIN_IN_FLIGHT` (8) at a time.
pub fn thin(out_dir: &Path, layout: &Layout, r: &mut Option<Retention>) -> Result<()> {
    use rayon::prelude::*;
    let Some(r) = r.as_mut().filter(|r| r.tier == Retain::Evidence.as_str()) else {
        return Ok(());
    };
    let scored_name = if layout.experiment {
        "scored.parquet"
    } else {
        "psms_scored.parquet"
    };
    let mut todo: Vec<(RemovedFile, PathBuf, BTreeSet<u64>)> = Vec::new();
    for f in std::mem::take(&mut r.removed) {
        let path = out_dir.join(&f.path);
        let run = f
            .path
            .strip_suffix("spectra/spectra_ms2.parquet")
            .filter(|_| f.class == Class::Spectra.as_str() && path.is_file());
        let Some(run) = run else {
            r.removed.push(f);
            continue;
        };
        let scored = out_dir.join(format!("{run}{scored_name}"));
        let Some(apex) = apex_rt_bits(&scored)? else {
            warn!(
                table = %path.display(),
                scored = %scored.display(),
                "output.retain = evidence: no scored table with apex_rt and run_psm_q, so the peak table is removed rather than thinned"
            );
            r.removed.push(f);
            continue;
        };
        todo.push((f, path, apex));
    }
    if todo.is_empty() {
        return Ok(());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(THIN_IN_FLIGHT.min(rayon::current_num_threads()).max(1))
        .build()
        .context("output.retain: the thinning pool")?;
    // Collected in path order, so the manifest lists the tables as a serial pass would, and
    // the first error in that order is the one reported.
    let done: Vec<Result<ThinnedFile>> = pool.install(|| {
        todo.into_par_iter()
            .map(|(f, path, apex)| thin_one(f, &path, &apex))
            .collect()
    });
    for t in done {
        let t = t?;
        // shortcut: assumes the plan counted the whole table as freed, which holds while
        // the engine never hard-links a spectra table; revisit if one ever is.
        r.bytes_removed -= t.bytes_before;
        r.bytes_freed = r.bytes_freed.saturating_sub(t.bytes_after);
        r.thinned.push(t);
    }
    Ok(())
}

/// Tables thinned at once by [`thin`]. Each one streams a table from disk and writes its
/// thinned copy beside it before the rename, so the count bounds the disk the pass needs
/// on top of the tables (one thinned copy each) and how many sequential reads share the
/// disk; a thinning holds one batch of scans and one row group, tens of megabytes.
/// shortcut: 8 is not measured against other counts; measure on a large experiment before
/// changing it.
const THIN_IN_FLIGHT: usize = 8;

/// Thin one run's MS2 peak table at `path` (the planned removal `f`) to the scans at `apex`,
/// and add what was done to the table's report.
fn thin_one(f: RemovedFile, path: &Path, apex: &BTreeSet<u64>) -> Result<ThinnedFile> {
    let path_s = path.to_string_lossy().into_owned();
    let st = crate::spectra::thin_ms2(&path_s, apex)?;
    let bytes_after = std::fs::metadata(path)
        .with_context(|| format!("output.retain: sizing {path_s}"))?
        .len();
    // The table's report keeps the full table's hash and gains what was done to it.
    let report = format!("{path_s}.report.json");
    if Path::new(&report).is_file() {
        let mut rep: mumdia_io::report::ArtifactReport = mumdia_io::json::read_json(&report)?;
        for (k, v) in [
            ("thinned", crate::spectra::THINNED_APEX_SCANS.into()),
            ("thinned_scans", st.scans.into()),
            ("thinned_scans_kept", st.scans_kept.into()),
            ("thinned_peaks_before", st.peaks_before.into()),
            ("thinned_peaks_after", st.peaks_after.into()),
        ] {
            rep.stats.insert(k.to_string(), v);
        }
        rep.write_for(&path_s)?;
    }
    if st.apex_unmatched > 0 {
        warn!(
            table = %path_s,
            apex_unmatched = st.apex_unmatched,
            "output.retain = evidence: some apex retention times are no scan's; those rows have no spectrum in the thinned table"
        );
    }
    info!(
        table = %path_s,
        scans = st.scans,
        scans_kept = st.scans_kept,
        peaks_before = st.peaks_before,
        peaks_after = st.peaks_after,
        gb_before = format!("{:.2}", f.bytes as f64 / 1e9),
        gb_after = format!("{:.2}", bytes_after as f64 / 1e9),
        "output.retain = evidence: thinned the MS2 peak table to the apex scans"
    );
    Ok(ThinnedFile {
        path: f.path,
        bytes_before: f.bytes,
        bytes_after,
        scans: st.scans,
        scans_kept: st.scans_kept,
        content_hash: f.content_hash,
    })
}

/// Files removed during a run, before the end ([`remove_early`]): absolute path, record and
/// the bytes the removal released.
static EARLY: std::sync::Mutex<Vec<(PathBuf, RemovedFile, u64)>> =
    std::sync::Mutex::new(Vec::new());

fn absolute(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

/// The early removals under `out_dir`, with their paths made relative to it. With `take`
/// they also leave the process-wide list.
fn early_under(out_dir: &Path, take: bool) -> Vec<(RemovedFile, u64)> {
    let base = absolute(out_dir);
    let mut g = EARLY.lock().unwrap_or_else(|e| e.into_inner());
    let mine = g
        .iter()
        .filter(|(p, _, _)| p.starts_with(&base))
        .map(|(p, f, freed)| {
            let mut f = f.clone();
            f.path = p
                .strip_prefix(&base)
                .expect("filtered on it")
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            (f, *freed)
        })
        .collect();
    if take {
        g.retain(|(p, _, _)| !p.starts_with(&base));
    }
    mine
}

/// Warn, when a run starts, about the outputs its configuration asks for and its tier
/// removes when it ends: the PIN export (`features.emit_pin`) and the candidate audit
/// (`extract.emit_candidate_audit`) are kept by `all` only (`RUN_INTERMEDIATE`), and the
/// default tier is not `all`.
pub fn warn_opt_in_outputs(cfg: &mumdia_core::config::Config) {
    let tier = cfg.output.retain;
    if tier == Retain::All {
        return;
    }
    for (on, key, file) in [
        (cfg.features.emit_pin, "features.emit_pin", "run.pin"),
        (
            cfg.extract.emit_candidate_audit,
            "extract.emit_candidate_audit",
            "candidate_audit.parquet",
        ),
    ] {
        if on {
            warn!(
                "{key} is set, and output.retain = {} removes {file} from the run directory \
                 when the run ends; run with --retain all to keep it",
                tier.as_str()
            );
        }
    }
}

/// Forget the early removals recorded under `out_dir`. Called when a run into `out_dir`
/// starts: the list is process-wide, and a run that failed before its end (or ran under
/// `output.retain = all`) never reached [`remove`], so without this the next run into the
/// same directory in this process reported that run's removals as its own.
pub fn begin(out_dir: &Path) {
    early_under(out_dir, true);
}

/// Remove `path` now, during the run, because the tier will not keep it and nothing later
/// in the run reads it (`output.retain` below `all`: the run's peak disk, not only its end
/// state). The removal is recorded and joins the manifest's `retention` block. A missing
/// file is skipped; a failure to remove is a warning, and the end of the run tries again.
pub fn remove_early(path: &str, class: Class, why: &str) {
    let p = Path::new(path);
    let Ok(m) = std::fs::symlink_metadata(p) else {
        return;
    };
    if !m.is_file() {
        return;
    }
    let freed = match inode(&m) {
        Some((_, nlink)) if nlink > 1 => 0,
        _ => m.len(),
    };
    match std::fs::remove_file(p) {
        Ok(()) => {
            tracing::debug!(path, bytes = m.len(), why, "output.retain: removed early");
            EARLY.lock().unwrap_or_else(|e| e.into_inner()).push((
                absolute(p),
                RemovedFile {
                    path: String::new(),
                    class: class.as_str().to_string(),
                    bytes: m.len(),
                    content_hash: None,
                },
                freed,
            ));
        }
        Err(e) => warn!(path, error = %e, "output.retain: could not remove early"),
    }
}

/// [`remove_early`] for every file of `dir` (not recursing) that `keep` rejects, by name.
pub fn remove_early_in(dir: &str, class: Class, why: &str, remove: impl Fn(&str) -> bool) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut names: Vec<String> = rd
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    for n in names {
        if remove(&n) {
            remove_early(&format!("{dir}/{n}"), class, why);
        }
    }
}

/// Remove the files of `r` from `out_dir`, then the directories that left empty. A file
/// already gone is not an error.
pub fn remove(out_dir: &Path, r: &Retention) -> Result<()> {
    // The early removals are in `r` now ([`plan`] read them); this is where they leave the
    // list, once, however often the plan was made.
    early_under(out_dir, true);
    let mut emptied: BTreeSet<PathBuf> = BTreeSet::new();
    for f in &r.removed {
        let p = out_dir.join(&f.path);
        match std::fs::remove_file(&p) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(e).with_context(|| format!("output.retain: removing {}", p.display()))
            }
        }
        let mut d = p.parent().map(Path::to_path_buf);
        while let Some(dir) = d {
            if dir == out_dir || !dir.starts_with(out_dir) {
                break;
            }
            d = dir.parent().map(Path::to_path_buf);
            emptied.insert(dir);
        }
    }
    let mut dirs: Vec<PathBuf> = emptied.into_iter().collect();
    dirs.sort_by_key(|d| std::cmp::Reverse(d.components().count()));
    for d in dirs {
        let empty = std::fs::read_dir(&d)
            .map(|mut it| it.next().is_none())
            .unwrap_or(false);
        if empty {
            if let Err(e) = std::fs::remove_dir(&d) {
                warn!(dir = %d.display(), error = %e, "output.retain: could not remove an emptied directory");
            }
        }
    }
    info!(
        tier = %r.tier,
        files = r.removed.len(),
        thinned = r.thinned.len(),
        gb_freed = format!("{:.2}", r.bytes_freed as f64 / 1e9),
        second_pass = r.second_pass,
        "output.retain: removed what the tier does not keep (recorded under `retention` in the manifest)"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exp(second: bool) -> Layout {
        Layout {
            experiment: true,
            // An index-named run and one named after its input (`experiment.run_naming`).
            runs: ["r0".to_string(), "HYE_A01".to_string()].into(),
            second_pass: second,
            inputs: BTreeSet::new(),
        }
    }

    /// The table `scripts/prune_outputs.py` applies (tests/python/test_prune_outputs.py
    /// checks the same paths there).
    #[test]
    fn classes_follow_the_second_pass() {
        let l = exp(true);
        for (rel, c) in [
            ("experiment_manifest.json", Class::Results),
            ("scored_combined.parquet", Class::Results),
            ("lfq_maxlfq.parquet.peptide.parquet", Class::Results),
            ("peptides.tsv", Class::Results),
            ("first_pass/scored_combined.parquet", Class::Intermediate),
            (
                "first_pass/scored_combined.parquet.report.json",
                Class::Results,
            ),
            ("sidecar_work/x.npy", Class::Scratch),
            ("second_pass/library/lib_fragments.parquet", Class::Results),
            (
                "second_pass/library/lib_fragments_predicted.parquet",
                Class::Results,
            ),
            ("second_pass/r0/chromatograms.parquet", Class::Viewer),
            ("second_pass/r0/cal.json", Class::Results),
            ("r0/scored.parquet", Class::Results),
            ("r0/fragment_quant.parquet", Class::Results),
            ("r0/spectra/spectra_ms2.parquet", Class::Spectra),
            ("r0/spectra/spectra_ms1.parquet", Class::Spectra),
            ("r0/spectra/isolation_windows.parquet", Class::Viewer),
            ("r0/spectra/ms2_to_ms1.parquet", Class::Viewer),
            ("r0/spectra/spectra_ms2.parquet.report.json", Class::Results),
            ("r0/chromatograms.parquet", Class::Intermediate),
            ("r0/psms_competed.parquet", Class::Intermediate),
            (
                "r0/psms_extracted.parquet.peaks.parquet",
                Class::Intermediate,
            ),
            ("r0/seed_psms.parquet.masscal.json", Class::Results),
            (
                "r0/fragment_library_precursors_multihead.parquet",
                Class::Intermediate,
            ),
            ("r0/rt_bootstrap/run_windows.parquet", Class::Intermediate),
            ("r0/rt_bootstrap/cal.json", Class::Results),
            ("r0/chromatograms.parquet.tmp-12-0", Class::Unknown),
            ("HYE_A01/scored.parquet", Class::Results),
            ("HYE_A01/chromatograms.parquet", Class::Intermediate),
            ("second_pass/HYE_A01/chromatograms.parquet", Class::Viewer),
            ("HYE_A02/chromatograms.parquet", Class::Unknown),
            ("r9/chromatograms.parquet", Class::Unknown),
            ("notes.txt", Class::Unknown),
        ] {
            assert_eq!(classify(rel, &l), c, "{rel}");
        }
        let l = exp(false);
        assert_eq!(classify("r0/chromatograms.parquet", &l), Class::Viewer);
        assert_eq!(
            classify("r0/groups/g00/features.parquet", &l),
            Class::Viewer
        );
        assert_eq!(
            classify("r0/fragment_library_precursors_multihead.parquet", &l),
            Class::Intermediate
        );
        let single = Layout::default();
        assert_eq!(classify("psms_scored.parquet", &single), Class::Results);
        assert_eq!(classify("features.parquet", &single), Class::Viewer);
        assert_eq!(
            classify("fragment_library_fragments.parquet", &single),
            Class::Viewer
        );
        assert_eq!(
            classify("peptidoforms.parquet", &single),
            Class::Intermediate
        );
        assert_eq!(
            classify("spectra/spectra_ms1.parquet", &single),
            Class::Spectra
        );
    }

    /// A library the run was given as input is the user's file: under an applied second
    /// pass the default tier removes the FASTA-built library of that name from the
    /// experiment root, and must not remove the input.
    #[test]
    fn an_input_in_the_output_directory_is_never_removed() {
        let dir = std::env::temp_dir().join(format!("mumdia_retain_input_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let lib = dir.join("fragment_library_precursors.parquet");
        std::fs::write(&lib, b"library").unwrap();
        std::fs::write(dir.join("fragment_library_fragments.parquet"), b"built").unwrap();
        let out = dir.to_string_lossy().into_owned();
        let mut l = exp(true);
        l.inputs = inputs_in(&out, [lib.to_str().unwrap(), "elsewhere/lib.parquet"]);
        assert_eq!(
            l.inputs,
            ["fragment_library_precursors.parquet".to_string()].into()
        );
        let r = plan(&dir, Retain::default(), &l, &BTreeMap::new())
            .unwrap()
            .unwrap();
        let paths: Vec<&str> = r.removed.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(paths, ["fragment_library_fragments.parquet"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn early_removals_survive_a_second_plan_carry_their_hash_and_leave_with_the_removal() {
        let dir = std::env::temp_dir().join(format!("mumdia_retain_early_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("r0")).unwrap();
        let early = dir.join("r0").join("psms_extracted.parquet");
        std::fs::write(&early, vec![b'x'; 9]).unwrap();
        std::fs::write(dir.join("r0").join("scored.parquet"), b"kept").unwrap();
        let l = Layout {
            experiment: true,
            runs: ["r0".to_string()].into(),
            second_pass: false,
            inputs: BTreeSet::new(),
        };
        let early_s = early.to_string_lossy().into_owned();
        let hashes = hashes_by_rel(&dir.to_string_lossy(), [(early_s.as_str(), "abc")]);
        // A run that failed left a removal recorded; the next run into the directory starts
        // without it.
        remove_early(&early_s, Class::Intermediate, "test");
        begin(&dir);
        assert!(plan(&dir, Retain::Results, &l, &hashes)
            .unwrap()
            .unwrap()
            .removed
            .is_empty());
        // This run's own early removal is in every plan, with the manifest's hash.
        std::fs::write(&early, vec![b'x'; 9]).unwrap();
        remove_early(&early_s, Class::Intermediate, "test");
        let first = plan(&dir, Retain::Results, &l, &hashes).unwrap().unwrap();
        let second = plan(&dir, Retain::Results, &l, &hashes).unwrap().unwrap();
        assert_eq!(
            first, second,
            "planning must not consume the early removals"
        );
        assert_eq!(first.removed.len(), 1);
        assert_eq!(first.removed[0].path, "r0/psms_extracted.parquet");
        assert_eq!(first.removed[0].content_hash.as_deref(), Some("abc"));
        assert_eq!(first.bytes_removed, 9);
        // The removal takes them off the list.
        remove(&dir, &first).unwrap();
        assert!(plan(&dir, Retain::Results, &l, &hashes)
            .unwrap()
            .unwrap()
            .removed
            .is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `evidence` thins a run's MS2 peak table in place and records it under `thinned`; the
    /// MS1 table is removed, and so is the MS2 table of a run whose scored table has no
    /// `apex_rt`. The other tiers are left as planned.
    #[test]
    fn evidence_thins_the_ms2_peak_table_instead_of_removing_it() {
        use mumdia_io::report::ArtifactReport;
        use mumdia_io::table::{write_table, Col, TableFile};
        let dir = std::env::temp_dir().join(format!("mumdia_retain_thin_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let at = |rel: &str| dir.join(rel).to_string_lossy().into_owned();
        for run in ["a", "b"] {
            std::fs::create_dir_all(dir.join(run).join("spectra")).unwrap();
            write_table(
                &at(&format!("{run}/spectra/spectra_ms2.parquet")),
                vec![
                    Col::U32("scan_index".into(), vec![0, 1, 2, 3]),
                    Col::F64("rt_seconds".into(), vec![1.0, 2.0, 3.0, 4.0]),
                    Col::LargeListF32("mz".into(), vec![vec![1.0; 3]; 4]),
                    Col::LargeListF32("intensity".into(), vec![vec![2.0; 3]; 4]),
                ],
            )
            .unwrap();
            std::fs::write(at(&format!("{run}/spectra/spectra_ms1.parquet")), b"ms1").unwrap();
            std::fs::write(
                at(&format!("{run}/spectra/isolation_windows.parquet")),
                b"w",
            )
            .unwrap();
        }
        let ms2 = at("a/spectra/spectra_ms2.parquet");
        ArtifactReport {
            logical_name: "spectra_ms2".into(),
            schema_name: "spectra_ms2".into(),
            schema_version: 1,
            stage: "convert".into(),
            rows: 4,
            content_hash: "full".into(),
            params: serde_json::json!({}),
            stats: Default::default(),
            model_identity: None,
            elapsed_ms: 1,
        }
        .write_for(&ms2)
        .unwrap();
        // Run a: two rows at one apex (one of them past the q cut), one at another on the
        // cut, and one past the cut at a scan of its own, which keeps no peaks. Run b: a
        // scored table without apex_rt.
        write_table(
            &at("a/scored.parquet"),
            vec![
                Col::F64("apex_rt".into(), vec![2.0, 2.0, 4.0, 3.0]),
                Col::F64("run_psm_q".into(), vec![0.01, 0.2, THIN_Q_MAX, 0.06]),
            ],
        )
        .unwrap();
        write_table(
            &at("b/scored.parquet"),
            vec![Col::F64("score".into(), vec![1.0])],
        )
        .unwrap();
        let l = Layout {
            experiment: true,
            runs: ["a".to_string(), "b".to_string()].into(),
            second_pass: false,
            inputs: BTreeSet::new(),
        };
        let hashes = hashes_by_rel(&dir.to_string_lossy(), [(ms2.as_str(), "full")]);

        for tier in [Retain::All, Retain::Viewer, Retain::Results] {
            let planned = plan(&dir, tier, &l, &hashes).unwrap();
            let mut r = planned.clone();
            thin(&dir, &l, &mut r).unwrap();
            assert_eq!(r, planned, "{tier:?} thins nothing");
        }
        let planned = plan(&dir, Retain::Evidence, &l, &hashes).unwrap().unwrap();
        let bytes_before = std::fs::metadata(&ms2).unwrap().len();
        let mut r = Some(planned.clone());
        thin(&dir, &l, &mut r).unwrap();
        let r = r.unwrap();
        let bytes_after = std::fs::metadata(&ms2).unwrap().len();
        assert_eq!(
            r.thinned,
            [ThinnedFile {
                path: "a/spectra/spectra_ms2.parquet".into(),
                bytes_before,
                bytes_after,
                scans: 4,
                scans_kept: 2,
                content_hash: Some("full".into()),
            }]
        );
        let paths: Vec<&str> = r.removed.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "a/spectra/spectra_ms1.parquet",
                "b/spectra/spectra_ms1.parquet",
                "b/spectra/spectra_ms2.parquet"
            ]
        );
        assert_eq!(r.bytes_removed, planned.bytes_removed - bytes_before);
        assert_eq!(r.bytes_freed, planned.bytes_freed - bytes_after);

        remove(&dir, &r).unwrap();
        assert!(!Path::new(&at("a/spectra/spectra_ms1.parquet")).exists());
        assert!(!Path::new(&at("b/spectra/spectra_ms2.parquet")).exists());
        assert!(Path::new(&at("b/spectra/isolation_windows.parquet")).exists());
        let t = TableFile::open(&ms2).unwrap();
        assert_eq!(
            t.metadata_value(crate::spectra::THINNED_KEY).as_deref(),
            Some("apex_scans")
        );
        assert_eq!(
            t.list_f32("mz").unwrap(),
            [vec![], vec![1.0; 3], vec![], vec![1.0; 3]]
        );
        // The report keeps the full table's hash and says what the table is now.
        let rep: ArtifactReport =
            mumdia_io::json::read_json(&format!("{ms2}.report.json")).unwrap();
        assert_eq!(rep.content_hash, "full");
        assert_eq!(rep.stats["thinned"], "apex_scans");
        assert_eq!(
            ["scans", "scans_kept", "peaks_before", "peaks_after"]
                .map(|k| rep.stats[&format!("thinned_{k}")].as_u64().unwrap()),
            [4, 2, 12, 6]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn plan_and_remove() {
        let dir = std::env::temp_dir().join(format!("mumdia_retain_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let w = |rel: &str, n: usize| {
            let p = dir.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, vec![b'x'; n]).unwrap();
        };
        w("experiment_manifest.json", 3);
        w("r0/scored.parquet", 5);
        w("r0/features.parquet", 7);
        std::fs::hard_link(
            dir.join("r0/features.parquet"),
            dir.join("r0/psms_competed.parquet"),
        )
        .unwrap();
        w("r0/features.parquet.schema.json", 2);
        w("r0/rt_bootstrap/run_windows.parquet", 11);
        w("r0/spectra/spectra_ms2.parquet", 13);
        w("r0/spectra/isolation_windows.parquet", 4);
        w("second_pass/r0/features.parquet", 17);
        w("notes.txt", 1);
        let l = Layout {
            experiment: true,
            runs: ["r0".to_string()].into(),
            second_pass: true,
            inputs: BTreeSet::new(),
        };
        let hashes = hashes_by_rel(
            &dir.to_string_lossy(),
            [(
                dir.join("r0")
                    .join("features.parquet")
                    .to_string_lossy()
                    .into_owned(),
                "abc".to_string(),
            )]
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str())),
        );
        assert!(plan(&dir, Retain::All, &l, &hashes).unwrap().is_none());
        let v = plan(&dir, Retain::Viewer, &l, &hashes).unwrap().unwrap();
        let paths: Vec<&str> = v.removed.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "r0/features.parquet",
                "r0/psms_competed.parquet",
                "r0/rt_bootstrap/run_windows.parquet"
            ]
        );
        assert_eq!(v.removed[0].content_hash.as_deref(), Some("abc"));
        assert_eq!(v.bytes_removed, 7 + 7 + 11);
        if cfg!(unix) {
            assert_eq!(v.bytes_freed, 7 + 11);
        }
        // `evidence` plans the peak tables for removal and keeps the isolation windows;
        // [`thin`] then takes the MS2 table out of the plan when it can thin it.
        let e = plan(&dir, Retain::Evidence, &l, &hashes).unwrap().unwrap();
        let paths: Vec<&str> = e.removed.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "r0/features.parquet",
                "r0/psms_competed.parquet",
                "r0/rt_bootstrap/run_windows.parquet",
                "r0/spectra/spectra_ms2.parquet"
            ]
        );
        assert_eq!(e.removed[3].class, "spectra");
        assert_eq!(e.bytes_removed, v.bytes_removed + 13);
        let r = plan(&dir, Retain::Results, &l, &hashes).unwrap().unwrap();
        assert_eq!(r.removed.len(), 6);
        remove(&dir, &r).unwrap();
        assert!(dir.join("r0/scored.parquet").exists());
        assert!(dir.join("r0/features.parquet.schema.json").exists());
        assert!(dir.join("notes.txt").exists());
        assert!(!dir.join("r0/rt_bootstrap").exists());
        assert!(!dir.join("second_pass/r0/features.parquet").exists());
        assert!(!dir.join("r0/spectra").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
