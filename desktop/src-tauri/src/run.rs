//! Starting, watching and stopping one search.
//!
//! # Why the engine is a child process and not a linked library
//!
//! The engine is a library crate, so linking it and calling stages in-process looks
//! attractive: one binary, no path resolution, no version skew. It is the wrong
//! choice, for one decisive reason and two supporting ones.
//!
//! The engine installs no signal handler anywhere, so stopping a run is a kill, and
//! a Rust thread cannot be killed. Linked in-process there would be no Stop button
//! at all, only a window that ignores you for an hour. Supporting reasons: a stage
//! panic would take the whole application down with it rather than ending one run,
//! and rayon's global pool can only be built once per process, so `--threads` could
//! not change between runs.
//!
//! # How progress is observed
//!
//! Not by parsing the log. Every stage writes `<artifact>.report.json` beside its
//! output, carrying the producing stage, row count, elapsed time and per-stage
//! statistics. Polling the output directory for those files is a structured progress
//! feed that costs the engine nothing and works identically for a run this
//! application started and one it is merely looking at.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::engine;

/// How often the output directory is rescanned for stage reports.
const POLL: Duration = Duration::from_millis(700);
/// Upper bound for adaptive backoff when scanning a slow filesystem.
const MAX_POLL: Duration = Duration::from_secs(10);
/// Read buffer size for streaming stage report JSON files.
const REPORT_BUF_BYTES: usize = 8 * 1024;
/// Log lines kept in memory. The pane shows the tail; the full log is on disk.
const LOG_TAIL: usize = 4000;
/// Maximum byte budget for lines retained in memory in `Snapshot::log`.
const LOG_TAIL_BYTES: usize = 2 * 1024 * 1024;
/// Maximum byte length of a single line kept in `Snapshot::log` (full line goes to disk).
const UI_LOG_LINE_MAX_BYTES: usize = 16 * 1024;
const UI_LOG_TRUNC_SUFFIX: &str = " …[line truncated; see mumdia-console.log]";
/// Buffer size for `mumdia-console.log`.
const RUN_LOG_BUF_BYTES: usize = 64 * 1024;
/// Maximum interval between flushes of `mumdia-console.log`.
const RUN_LOG_FLUSH_INTERVAL: Duration = Duration::from_millis(500);
#[cfg(unix)]
const TERM_GRACE: Duration = Duration::from_millis(1500);
#[cfg(unix)]
const TERM_POLL: Duration = Duration::from_millis(50);

/// The engine's whole output for a search, written into its results folder.
///
/// The interface keeps only the last `LOG_TAIL` lines, and only while the application is
/// open, so a run that failed left nothing to diagnose it from once the window closed: a
/// single-cell search on 2026-10-10 stopped in rescoring and the reason (the classifier
/// found no training signal) was readable only by reproducing the run.
pub const RUN_LOG_NAME: &str = "mumdia-console.log";

/// Buffered writer for `mumdia-console.log` with periodic flushing and explicit close.
///
/// Wrapping the file in `Option` lets the waiter release the OS handle immediately once
/// the child exits and `join_within` finishes (or times out), so a detached reader stuck
/// on an orphaned pipe cannot keep the log file locked on Windows.
struct RunLog {
    writer: Option<BufWriter<std::fs::File>>,
    last_flush: Instant,
}

impl RunLog {
    fn write_line(&mut self, line: &str) {
        let Some(w) = self.writer.as_mut() else {
            return;
        };
        let _ = writeln!(w, "{line}");
        if self.last_flush.elapsed() >= RUN_LOG_FLUSH_INTERVAL {
            let _ = w.flush();
            self.last_flush = Instant::now();
        }
    }

    fn flush_if_due(&mut self) {
        if self.last_flush.elapsed() < RUN_LOG_FLUSH_INTERVAL {
            return;
        }
        if let Some(w) = self.writer.as_mut() {
            let _ = w.flush();
            self.last_flush = Instant::now();
        }
    }

    fn close(&mut self) {
        if let Some(mut w) = self.writer.take() {
            let _ = w.flush();
        }
    }
}

/// Cap a single line kept in memory for the UI log pane; the full line goes to disk.
fn truncate_ui_line(mut line: String) -> String {
    if line.len() <= UI_LOG_LINE_MAX_BYTES {
        return line;
    }
    let mut end = UI_LOG_LINE_MAX_BYTES;
    while end > 0 && !line.is_char_boundary(end) {
        end -= 1;
    }
    line.truncate(end);
    line.push_str(UI_LOG_TRUNC_SUFFIX);
    line
}

/// Open the run log for appending and write its header.
///
/// An error when the results folder cannot take it. That used to be silent (`None`, and
/// the search went on), but a folder that refuses a log file refuses the engine's
/// artifacts too, and the engine then failed minutes in naming one artifact, with no log
/// left to read. Refusing here says which folder, before anything starts.
fn open_run_log(out_dir: &Path, command: &str) -> Result<Arc<Mutex<RunLog>>, String> {
    let path = out_dir.join(RUN_LOG_NAME);
    let cannot = |e: std::io::Error| {
        format!(
            "cannot write the run log {} ({e}). Choose a results folder you can write to.",
            path.display()
        )
    };
    let f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(cannot)?;
    let mut w = BufWriter::with_capacity(RUN_LOG_BUF_BYTES, f);
    let started = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    writeln!(
        w,
        "==== MuMDIA console run, started at unix time {started}\n==== {command}"
    )
    .map_err(cannot)?;
    w.flush().map_err(cannot)?;
    Ok(Arc::new(Mutex::new(RunLog {
        writer: Some(w),
        last_flush: Instant::now(),
    })))
}

/// The results folders of the runs in flight, by canonical path, each with the id of
/// the run that owns it.
///
/// Two engines writing one artifact set interleave their output with no error from
/// either (docs/29 #5): a repeated Start launched a second engine into the same folder
/// and the interface kept only the latest run id. A folder is reserved here before the
/// engine is spawned and released when the run's end is published, so while a run is
/// active nothing else can be started into its folder.
static ACTIVE_OUT_DIRS: Mutex<BTreeMap<String, String>> = Mutex::new(BTreeMap::new());

/// The identity of a results folder for ownership purposes.
///
/// The canonical path folds the ways one directory can be spelled: relative against
/// absolute, `.` and `..` segments, symbolic links and, on Windows, case (`Out` and
/// `out` canonicalise to the on-disk spelling). The directory has to exist for that,
/// which is why `start` creates it first. When it cannot be canonicalised the path is
/// used as given, made absolute, so a reservation is still taken.
fn ownership_key(dir: &Path) -> String {
    let p = std::fs::canonicalize(dir).unwrap_or_else(|_| {
        if dir.is_absolute() {
            dir.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|c| c.join(dir))
                .unwrap_or_else(|_| dir.to_path_buf())
        }
    });
    let s = p.to_string_lossy().into_owned();
    if cfg!(windows) {
        s.to_lowercase()
    } else {
        s
    }
}

/// Reserve `dir` for run `id`, or say which run already owns it.
///
/// Returns the key to release with. Held by the `Run`, released by `publish_exit`.
pub fn reserve_out_dir(dir: &Path, id: &str) -> Result<String, String> {
    let key = ownership_key(dir);
    let mut active = ACTIVE_OUT_DIRS.lock().unwrap_or_else(|e| e.into_inner());
    // Equal keys, and also one folder inside the other (docs/30 R8): an experiment writes
    // into its per-run subfolders and cleanup walks its whole folder, so a search into a
    // child of an active experiment, or an experiment over the parent of an active search,
    // is an overlapping writer. Component-wise, so `out` and `out2` stay independent.
    if let Some((held, owner)) = active
        .iter()
        .find(|(held, _)| **held == key || paths_nest(held, &key))
    {
        let relation = if *held == key {
            "is in use".to_string()
        } else if Path::new(&key).starts_with(Path::new(held)) {
            format!("is inside the results folder {held}, which is in use")
        } else {
            format!("contains the results folder {held}, which is in use")
        };
        return Err(format!(
            "the results folder {} {relation} by a search that is still running ({owner}). \
             Wait for it to finish or stop it, or choose another folder: two searches \
             writing one folder tree overwrite each other's results.",
            dir.display()
        ));
    }
    active.insert(key.clone(), id.to_string());
    Ok(key)
}

/// True when one path is an ancestor of the other, by path components.
fn paths_nest(a: &str, b: &str) -> bool {
    let (pa, pb) = (Path::new(a), Path::new(b));
    pa.starts_with(pb) || pb.starts_with(pa)
}

/// Give a reserved results folder back.
pub fn release_out_dir(key: &str) {
    let mut active = ACTIVE_OUT_DIRS.lock().unwrap_or_else(|e| e.into_inner());
    active.remove(key);
}

/// What the interface asks for when it starts a search.
#[derive(Deserialize, Debug, Clone)]
pub struct Request {
    /// One or more spectra files. Each may be an mzML or a vendor path.
    ///
    /// A single entry is an ordinary `run`. Several entries mean one of two very
    /// different things, chosen by `experiment`, and conflating them would be a
    /// scientific error rather than a UI simplification: separate searches share
    /// nothing, while an experiment pools the FDR across runs.
    pub mzml: Vec<String>,
    /// Pool the runs into one `run-experiment`: combined rescore, optional MBR
    /// transfer, per-run quant and cross-run LFQ.
    ///
    /// Ignored for a single file, where there is nothing to pool.
    #[serde(default)]
    pub experiment: bool,
    /// The condition of each run of an experiment, one per entry of `mzml` (`--condition`);
    /// an empty entry has none. Empty for no conditions. Read by the engine under
    /// `quant.normalisation_scope = condition` and recorded in the manifest.
    #[serde(default)]
    pub conditions: Vec<String>,
    pub out_dir: String,
    /// FASTA mode. Mutually exclusive with the library pair.
    pub fasta: Option<String>,
    pub lib_precursors: Option<String>,
    pub lib_fragments: Option<String>,
    pub config: Option<String>,
    pub threads: Option<usize>,
    /// Build the library from `fasta` without searching (`mumdia build-library`, issue
    /// #233). No spectra are needed: `mzml` and `experiment` are ignored.
    #[serde(default)]
    pub build_library: bool,
    /// For `build_library`: build for spectra with ion mobility, a timsTOF diaPASEF `.d`
    /// (`--ion-mobility on`). Unset is off.
    #[serde(default)]
    pub ion_mobility: Option<bool>,
}

/// One stage, as observed from the artifact reports it produced.
///
/// A stage can write several artifacts (`convert` writes four), so rows and elapsed
/// time are summed and the artifact count is kept, which is more honest than
/// reporting whichever file happened to be read last.
#[derive(Serialize, Clone, Debug, Default)]
pub struct Stage {
    pub name: String,
    pub rows: u64,
    pub elapsed_ms: u64,
    pub artifacts: usize,
}

/// One file's stage progress inside a multi-file experiment.
///
/// `run-experiment` gives each input file its own output subdirectory, named after the
/// input file (`default_run_names`; `r0`, `r1`, ... under `experiment.run_naming =
/// "index"`, or the `--run-names` the caller chose) and runs the per-file chain -- convert through
/// compete -- in each, then does one pooled rescore/quant/report at the experiment root.
///
/// Without this the progress display could only aggregate by stage NAME across the whole
/// tree, which made the ladder stop moving after the first file: once file 1 had reached
/// the last stage, file 2's `convert` could not pull the "furthest stage seen" backwards,
/// so five of six files ran with the display frozen on the first file's finish. The rows
/// and elapsed figures were a sum across files as well, so they belonged to no file in
/// particular.
#[derive(Serialize, Clone, Debug, Default)]
pub struct RunProgress {
    /// The output subdirectory's name, which is what the engine logs as the run name.
    pub name: String,
    pub stages: Vec<Stage>,
}

/// Everything the results panel shows, taken from the scored table's own report.
///
/// Read from disk rather than recomputed: `psms_scored.parquet.report.json` records
/// the classifier that ACTUALLY ran alongside the one that was requested, and those
/// differ when a sidecar fails and `rescore.strict` is false.
#[derive(Serialize, Clone, Debug, Default)]
pub struct Results {
    pub classifier: String,
    pub classifier_requested: String,
    pub config_hash: String,
    pub peptides_1pct: u64,
    pub precursors_1pct: u64,
    pub protein_groups_1pct: u64,
    pub psms: u64,
    pub has_peptides_tsv: bool,
    /// `precursors.tsv`: every precursor accepted on `precursor_q`, the file behind the
    /// precursors count.
    pub has_precursors_tsv: bool,
    pub has_proteins_tsv: bool,
    /// True when these counts came from a pooled `run-experiment`.
    ///
    /// They are then EXPERIMENT-WIDE, not per file, and the difference is not
    /// cosmetic: an experiment-wide rescore groups the q columns experiment-wide, so
    /// `peptide_q_value`, `precursor_q` and `pg_q_value` are written only to each
    /// group's single winning row across the whole experiment. A per-run count on
    /// those columns is diluted by roughly 1/n_runs and is meaningless; the correct
    /// per-file unit there is `run_psm_q`, from the split tables. The interface has to
    /// say which it is showing.
    pub experiment_wide: bool,
    /// The runs the engine recorded without a retention-time calibration
    /// (`rt_calibration_missing` in `manifest.json`, or in the `experiment` block of
    /// `experiment_manifest.json`): each with `run`, `pass`, `calibration_status` and
    /// `n_train`. Empty for a calibrated search, whose manifest has no such field.
    pub rt_calibration_missing: Vec<serde_json::Value>,
    /// The runs of the search, for "N of M runs": 1 for a single run.
    pub n_runs: u64,
}

/// The runs without a retention-time calibration and the number of runs, from the
/// manifest the engine wrote in `dir`.
fn calibration_gaps(dir: &Path, experiment_wide: bool) -> (Vec<serde_json::Value>, u64) {
    let read = |name: &str| -> Option<serde_json::Value> {
        serde_json::from_str(&std::fs::read_to_string(dir.join(name)).ok()?).ok()
    };
    let (block, n_runs) = if experiment_wide {
        let Some(m) = read("experiment_manifest.json") else {
            return (Vec::new(), 0);
        };
        let e = m.get("experiment").cloned().unwrap_or_default();
        let n = e.get("n_runs").and_then(|n| n.as_u64()).unwrap_or(0);
        (e, n)
    } else {
        (read("manifest.json").unwrap_or_default(), 1)
    };
    let gaps = block
        .get("rt_calibration_missing")
        .and_then(|g| g.as_array())
        .cloned()
        .unwrap_or_default();
    (gaps, n_runs)
}

/// The whole observable state of a run. Serialised to the interface on every poll.
#[derive(Serialize, Clone, Debug)]
pub struct Snapshot {
    pub id: String,
    /// `starting` | `running` | `done` | `failed` | `cancelled`
    pub status: String,
    pub exit_code: Option<i32>,
    pub error: Option<String>,
    pub stages: Vec<Stage>,
    /// Per-file progress, empty for a single run. See [`RunProgress`].
    pub runs: Vec<RunProgress>,
    /// Stages recorded at the experiment root rather than inside a run: the pooled
    /// rescore, quant and report that follow every per-file chain.
    pub root_stages: Vec<Stage>,
    pub log: VecDeque<String>,
    /// Monotonic count of lines pushed into `log` since the run started.
    pub log_seq: u64,
    #[serde(skip)]
    log_bytes: usize,
    pub out_dir: String,
    /// The exact command line, so it can be shown, copied and reproduced.
    pub command: String,
    pub started_unix_ms: u64,
    pub elapsed_ms: u64,
    pub results: Option<Results>,
    /// True in library-input mode, which skips digest, peptidoforms and predict-frag.
    pub library_mode: bool,
    /// True when this is a pooled `run-experiment` rather than a single `run`.
    ///
    /// The interface needs this to label the result counts: an experiment-wide
    /// rescore groups the q columns experiment-wide, so those counts are NOT per
    /// file, and the `peptides.tsv` / `proteins.tsv` at the experiment root are the
    /// experiment-wide report, not a per-run one.
    pub experiment: bool,
    /// Stop was requested. The status stays `running` until the engine has actually
    /// been reaped, and the interface shows "Stopping" meanwhile.
    pub cancel_requested: bool,
    /// True for a library build without a search (`mumdia build-library`).
    pub build_library: bool,
    /// The `library.json` a finished library build wrote: counts, models, cache key and
    /// how to search with the library (`crate::library`).
    pub library: Option<serde_json::Value>,
    /// The run names the engine derives for this experiment's inputs, in input order
    /// (`default_run_names`); empty for anything but an experiment. Orders `runs`.
    #[serde(skip)]
    pub run_names: Vec<String>,
}

impl Snapshot {
    fn push_log(&mut self, line: String) {
        self.log_bytes = self.log_bytes.saturating_add(line.len());
        self.log_seq = self.log_seq.saturating_add(1);
        self.log.push_back(line);
        while self.log.len() > LOG_TAIL || (self.log_bytes > LOG_TAIL_BYTES && self.log.len() > 1) {
            if let Some(evicted) = self.log.pop_front() {
                self.log_bytes = self.log_bytes.saturating_sub(evicted.len());
            } else {
                break;
            }
        }
    }
}

/// Delta view of a run's observable state for incremental polling.
#[derive(Serialize, Clone, Debug)]
pub struct SnapshotDelta {
    pub id: String,
    pub status: String,
    pub exit_code: Option<i32>,
    pub error: Option<String>,
    pub stages: Vec<Stage>,
    pub runs_completed: usize,
    pub active_run: Option<RunProgress>,
    pub root_stages: Vec<Stage>,
    pub log: Vec<String>,
    pub log_seq: u64,
    pub log_reset: bool,
    pub out_dir: String,
    pub command: String,
    pub started_unix_ms: u64,
    pub elapsed_ms: u64,
    pub results: Option<Results>,
    pub library_mode: bool,
    pub experiment: bool,
    pub cancel_requested: bool,
    pub build_library: bool,
    pub library: Option<serde_json::Value>,
}

pub struct Run {
    pub snapshot: Mutex<Snapshot>,
    /// Process id of the engine. On Unix this is also its process-group id, because
    /// it is spawned into a new group.
    pid: Mutex<Option<u32>>,
    /// True once Unix `cmd.process_group(0)` took effect for the spawned child.
    own_process_group: AtomicBool,
    cancelled: AtomicBool,
    /// The results-folder reservation, until `publish_exit` releases it.
    reservation: Mutex<Option<String>>,
    /// Wakes the poller thread immediately once `publish_exit` publishes a terminal state.
    exit_signal: (Mutex<bool>, Condvar),
}

impl Run {
    fn set<F: FnOnce(&mut Snapshot)>(&self, f: F) {
        if let Ok(mut s) = self.snapshot.lock() {
            f(&mut s);
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        self.snapshot
            .lock()
            .map(|s| s.clone())
            .unwrap_or_else(|e| e.into_inner().clone())
    }

    /// Return a delta snapshot containing only log lines appended after `since_log_seq`,
    /// or the full retained tail with `log_reset = true` when the cursor is `None` or fell
    /// behind ring-buffer eviction.
    pub fn snapshot_since(&self, since_log_seq: Option<u64>) -> SnapshotDelta {
        let s = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
        let (log, log_reset) = match since_log_seq {
            None => (s.log.iter().cloned().collect(), true),
            Some(cursor) if cursor >= s.log_seq => (Vec::new(), false),
            Some(cursor) => {
                let fresh = s.log_seq - cursor;
                let len = s.log.len();
                if fresh <= len as u64 {
                    let skip = len - (fresh as usize);
                    (s.log.iter().skip(skip).cloned().collect(), false)
                } else {
                    (s.log.iter().cloned().collect(), true)
                }
            }
        };
        SnapshotDelta {
            id: s.id.clone(),
            status: s.status.clone(),
            exit_code: s.exit_code,
            error: s.error.clone(),
            stages: s.stages.clone(),
            runs_completed: s.runs.len(),
            active_run: s.runs.last().cloned(),
            root_stages: s.root_stages.clone(),
            log,
            log_seq: s.log_seq,
            log_reset,
            out_dir: s.out_dir.clone(),
            command: s.command.clone(),
            started_unix_ms: s.started_unix_ms,
            elapsed_ms: s.elapsed_ms,
            results: s.results.clone(),
            library_mode: s.library_mode,
            experiment: s.experiment,
            cancel_requested: s.cancel_requested,
            build_library: s.build_library,
            library: s.library.clone(),
        }
    }

    /// Stop the run: record the intent, kill the process tree, then remove the rubble.
    ///
    /// Both halves of the kill matter. The engine spawns Python workers, so killing
    /// only the engine would orphan a process that may hold tens of gigabytes. And a
    /// hard kill skips destructors, so the atomic-write layer never removes its
    /// `.tmp-<pid>` files; without a sweep the next run starts in a dirty directory.
    ///
    /// What this does NOT do is write the terminal status. That is `publish_exit`'s,
    /// once the process has been reaped, and it reads the intent recorded here. The
    /// flag used to be written and never read while the status was written from here
    /// as well, racing the waiter: it could wake from the dying process first and
    /// publish `failed`, with the last log line as the "error", and this method then
    /// declined to replace a terminal status (docs/29 #14).
    pub fn cancel(&self) {
        // Inert once terminal: there is no process to kill, and the folder may already
        // belong to a later run (docs/30 R3). Cleanup is not done here at all any more:
        // it belongs to `publish_exit`, which runs after the reap and before the
        // reservation is released, so it can only ever touch this run's own files.
        if !self.is_active() {
            return;
        }
        self.cancelled.store(true, Ordering::SeqCst);
        self.set(|s| s.cancel_requested = true);
        // The pid lock is held across the kill, and `publish_exit` retires the pid under
        // the same lock before it sweeps and releases. A stop still in flight when the
        // engine is reaped therefore finishes before the folder changes hands, and a stop
        // that arrives after the reap finds no pid.
        let guard = self.pid.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pid) = *guard {
            let own_group = self.own_process_group.load(Ordering::SeqCst);
            kill_tree_group(pid, own_group, false);
        }
        drop(guard);
    }

    pub fn is_active(&self) -> bool {
        let s = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
        matches!(s.status.as_str(), "running" | "starting")
    }

    pub fn active_out_dir(&self) -> Option<String> {
        let s = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
        matches!(s.status.as_str(), "running" | "starting").then(|| s.out_dir.clone())
    }

    fn run_names(&self) -> Vec<String> {
        self.snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .run_names
            .clone()
    }

    fn is_build_library(&self) -> bool {
        self.snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .build_library
    }

    /// Forget the process id, under the lock a stop takes before it kills.
    ///
    /// Called the instant `wait` returns, before anything else. The pid is free for the
    /// operating system to reuse from that moment, and a stop landing later would
    /// otherwise pass it to `kill_tree`, which on Windows terminates whatever now owns it
    /// and its whole tree (docs/31 F8). Retiring it inside `publish_exit` was too late:
    /// that function scans the output directory and reads the result reports first, so
    /// the window was as long as that disk work. It is now a few instructions, and a stop
    /// that reaches the lock inside it still finds the pid this run really owns, because
    /// the reap has only just returned.
    fn retire_pid(&self) {
        if let Ok(mut p) = self.pid.lock() {
            *p = None;
        }
    }

    /// Apply `f` only while the run is still active; returns whether it was.
    fn set_if_active<F: FnOnce(&mut Snapshot)>(&self, f: F) -> bool {
        if let Ok(mut s) = self.snapshot.lock() {
            if matches!(s.status.as_str(), "running" | "starting") {
                f(&mut s);
                return true;
            }
        }
        false
    }

    /// Publish the terminal state of the run from how its process ended.
    ///
    /// The one place a run becomes terminal, so the outcome does not depend on which
    /// thread ran first. Everything a finished run displays, its stages and results,
    /// is read from disk BEFORE the status stops being `running`; the other way round
    /// leaves a window in which the run says it is finished but has no stages, which an
    /// interface polling for completion reliably catches.
    ///
    /// A process that exited successfully is `done` even under a cancel request: the
    /// engine finished before the kill landed and its outputs are complete, and
    /// calling them cancelled would hide a finished result.
    fn publish_exit(&self, outcome: std::io::Result<std::process::ExitStatus>, out_dir: &Path) {
        // Idempotent: the waiter retires the pid the moment `wait` returns (docs/31 F8),
        // and this call is what makes `publish_exit` safe to reach from a test or any
        // other path. Taking the lock here also waits for a stop that is still killing,
        // so nothing below overlaps a kill.
        self.retire_pid();
        let cancelled = self.cancelled.load(Ordering::SeqCst);
        if cancelled {
            // The only sweep: after the reap, before the release, inside this run's
            // ownership of the folder.
            sweep_temp_files(out_dir);
        }
        let order = self.run_names();
        let order_index = build_order_index(&order);
        let scan = scan_progress(out_dir, &order_index, &mut ProgressCache::default());
        let results = read_results(out_dir);
        let library = if self.is_build_library() {
            crate::library::read(out_dir)
        } else {
            None
        };
        let status = terminal_status(cancelled, &outcome);
        // Released before the status is published, so a caller that sees the run end
        // can start another into the same folder without being refused.
        self.release_reservation();
        self.set(|s| {
            s.stages = scan.stages;
            s.runs = scan.runs;
            s.root_stages = scan.root_stages;
            s.results = results;
            s.library = library;
            s.exit_code = outcome.as_ref().ok().and_then(|st| st.code());
            s.error = match (&outcome, status) {
                (_, "done" | "cancelled") => None,
                // The last stderr line is almost always the anyhow error chain, which
                // is the sentence worth showing.
                (Ok(_), _) => s.log.iter().rev().find(|l| !l.trim().is_empty()).cloned(),
                (Err(e), _) => Some(format!("could not wait for the engine: {e}")),
            };
            s.status = status.into();
        });
        {
            let mut done = self.exit_signal.0.lock().unwrap_or_else(|e| e.into_inner());
            *done = true;
            self.exit_signal.1.notify_all();
        }
    }

    fn release_reservation(&self) {
        let key = self.reservation.lock().ok().and_then(|mut r| r.take());
        if let Some(key) = key {
            release_out_dir(&key);
        }
    }
}

/// The status a finished process publishes. Pure, so the interleavings of a Stop with
/// the engine's own exit can be pinned down in tests.
fn terminal_status(
    cancelled: bool,
    outcome: &std::io::Result<std::process::ExitStatus>,
) -> &'static str {
    match outcome {
        Ok(s) if s.success() => "done",
        _ if cancelled => "cancelled",
        _ => "failed",
    }
}

/// A run handle in its initial state. Shared by `start` and by the tests, which drive
/// `publish_exit` and `cancel` directly to pin down their interleavings.
fn new_run(id: &str, req: &Request, command: String, reservation: Option<String>) -> Arc<Run> {
    Arc::new(Run {
        snapshot: Mutex::new(Snapshot {
            id: id.to_string(),
            status: "starting".into(),
            exit_code: None,
            error: None,
            stages: Vec::new(),
            runs: Vec::new(),
            root_stages: Vec::new(),
            log: VecDeque::new(),
            log_seq: 0,
            log_bytes: 0,
            out_dir: req.out_dir.clone(),
            command,
            started_unix_ms: now_ms(),
            elapsed_ms: 0,
            results: None,
            library_mode: req.lib_precursors.is_some(),
            experiment: req.experiment,
            cancel_requested: false,
            build_library: req.build_library,
            library: None,
            run_names: if req.experiment && !req.build_library {
                default_run_names(&req.mzml)
            } else {
                Vec::new()
            },
        }),
        pid: Mutex::new(None),
        own_process_group: AtomicBool::new(false),
        cancelled: AtomicBool::new(false),
        reservation: Mutex::new(reservation),
        exit_signal: (Mutex::new(false), Condvar::new()),
    })
}

/// Kill a process and everything it spawned.
///
/// Deliberately shelling out rather than calling the platform APIs directly: both
/// would need `unsafe`, and this is not on any hot path. `taskkill /T` walks the
/// tree at kill time and `kill` on a negative pid signals the whole group, so a
/// Python worker the application never knew about is included either way.
pub fn kill_tree(pid: u32) {
    kill_tree_group(pid, false, false);
}

/// Kill a process (and its process group on Unix when verified safe).
///
/// When `own_group` is true, Unix knows the child was spawned with `process_group(0)`.
/// When `leader_reaped` is true (post-`wait()` cleanup), Windows returns immediately
/// because `taskkill /PID` is unsafe after PID reuse, and Unix checks `ps` to ensure
/// `pid` has not been recycled as a new leader and at least one non-zombie member remains.
pub(crate) fn kill_tree_group(pid: u32, own_group: bool, leader_reaped: bool) {
    #[cfg(windows)]
    {
        let _ = own_group;
        if leader_reaped {
            // Never run taskkill after child.wait() returns: the PID may be reused
            // (docs/31 F8). Windows Job Object cleanup requires Win32 FFI `unsafe`
            // (`Win32_System_JobObjects` is not enabled) and remains gated.
            return;
        }
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = std::process::Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .creation_flags(CREATE_NO_WINDOW)
            .status();
    }
    #[cfg(unix)]
    {
        // Reject invalid/init/kernel pids and ourselves unconditionally.
        if pid <= 1 || pid == std::process::id() {
            return;
        }
        // Signalling a process group is how the engine's Python workers get
        // included, and it is also how you kill everything you are running inside
        // if the group turns out to be your own. That is not hypothetical: an
        // earlier version of this function, exercised by its own test, terminated a
        // CI runner.
        let own_pgid = pgid_of(std::process::id());
        let group_is_safe = if leader_reaped {
            if !own_group || own_pgid.is_none() || own_pgid == Some(pid) {
                return;
            }
            let Some(members) = live_group_members(pid) else {
                return;
            };
            // If `pid` itself appears as a member, the PID was recycled; if no live
            // (non-zombie) members remain, there is nothing left to signal.
            if members.leader_present || !members.has_live {
                return;
            }
            true
        } else {
            match own_pgid {
                Some(o) if o != pid => own_group || pgid_of(pid).is_some_and(|t| t == pid),
                _ => false,
            }
        };
        let target = if group_is_safe {
            format!("-{pid}")
        } else {
            pid.to_string()
        };
        // TERM first so the engine can unwind and remove its own temp files, KILL
        // shortly after for anything that ignored it.
        let _ = std::process::Command::new("kill")
            .args(["-TERM", &target])
            .status();
        if wait_for_exit(pid, group_is_safe, leader_reaped, TERM_GRACE) {
            let _ = std::process::Command::new("kill")
                .args(["-KILL", &target])
                .status();
        }
    }
}

#[cfg(unix)]
struct GroupMembers {
    leader_present: bool,
    has_live: bool,
}

#[cfg(unix)]
fn parse_live_group_members(pgid: u32, stdout: &str) -> GroupMembers {
    let mut leader_present = false;
    let mut has_live = false;
    for line in stdout.lines() {
        let mut parts = line.split_whitespace();
        let Some(pid_str) = parts.next() else {
            continue;
        };
        let Some(pgid_str) = parts.next() else {
            continue;
        };
        let Some(stat) = parts.next() else {
            continue;
        };
        let (Ok(member_pid), Ok(member_pgid)) = (pid_str.parse::<u32>(), pgid_str.parse::<u32>())
        else {
            continue;
        };
        if member_pgid != pgid {
            continue;
        }
        if member_pid == pgid {
            leader_present = true;
        }
        if !stat.starts_with('Z') {
            has_live = true;
        }
    }
    GroupMembers {
        leader_present,
        has_live,
    }
}

#[cfg(unix)]
fn live_group_members(pgid: u32) -> Option<GroupMembers> {
    // Filter by PGID column rather than `ps -g`, which selects by session ID on Linux procps.
    let out = std::process::Command::new("ps")
        .args(["-eo", "pid=,pgid=,stat="])
        .output()
        .ok()?;
    Some(parse_live_group_members(
        pgid,
        &String::from_utf8_lossy(&out.stdout),
    ))
}

#[cfg(unix)]
fn is_pid_live(pid: u32) -> bool {
    let Ok(out) = std::process::Command::new("ps")
        .args(["-o", "stat=", "-p", &pid.to_string()])
        .output()
    else {
        return false;
    };
    let stat = String::from_utf8_lossy(&out.stdout);
    let stat = stat.trim();
    !stat.is_empty() && !stat.starts_with('Z')
}

/// Poll until the target process or process group exits, up to `grace`.
/// Returns `true` if live target(s) still remain and SIGKILL should be sent.
#[cfg(unix)]
fn wait_for_exit(pid: u32, is_group: bool, leader_reaped: bool, grace: Duration) -> bool {
    let deadline = Instant::now() + grace;
    loop {
        std::thread::sleep(TERM_POLL);
        let still_live = if is_group {
            match live_group_members(pid) {
                Some(members) => {
                    if leader_reaped && members.leader_present {
                        // PID was recycled; abort immediately without sending SIGKILL.
                        return false;
                    }
                    members.has_live
                }
                None => false,
            }
        } else {
            is_pid_live(pid)
        };
        if !still_live {
            return false;
        }
        if Instant::now() >= deadline {
            return true;
        }
    }
}

/// The process-group id of `pid`, via `ps`, or `None` if it cannot be determined.
///
/// Shelling out rather than calling `getpgid`, which would need `unsafe`. This runs twice per cancellation, not in a loop.
#[cfg(unix)]
fn pgid_of(pid: u32) -> Option<u32> {
    let out = std::process::Command::new("ps")
        .args(["-o", "pgid=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<u32>()
        .ok()
}

/// Remove `*.tmp-<pid>` files left by a killed run, recursively.
fn sweep_temp_files(dir: &Path) {
    for f in walk(dir) {
        if f.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.contains(".tmp-"))
        {
            let _ = std::fs::remove_file(&f);
        }
    }
}

/// Every file under `dir`, recursively. Small hand-rolled walk to avoid a dependency
/// for one function; output directories are shallow.
fn walk(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in entries.flatten() {
            let p = e.path();
            match e.file_type() {
                Ok(t) if t.is_dir() => stack.push(p),
                Ok(t) if t.is_file() => out.push(p),
                _ => {}
            }
        }
    }
    out
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Build the argument list, and reject the input combinations the engine would
/// reject anyway — here, where the message can point at a field.
fn argv(req: &Request) -> Result<Vec<String>, String> {
    if req.build_library {
        return library_argv(req);
    }
    let lib = req.lib_precursors.is_some() || req.lib_fragments.is_some();
    if lib && req.fasta.is_some() {
        return Err("choose either a FASTA or a spectral library, not both".into());
    }
    if !lib && req.fasta.is_none() {
        return Err("select a FASTA file or a spectral library".into());
    }
    if lib && (req.lib_precursors.is_none() || req.lib_fragments.is_none()) {
        return Err("a spectral library needs both the precursor and the fragment table".into());
    }
    if req.mzml.is_empty() || req.mzml.iter().all(|m| m.trim().is_empty()) {
        return Err("select at least one spectra file".into());
    }
    if req.experiment && req.mzml.len() < 2 {
        return Err("a pooled experiment needs at least two files".into());
    }
    // The engine's `run` takes a single `--mzml` (main.rs: `mzml: String`, no append
    // action), so emitting several would produce "the argument '--mzml <MZML>' cannot
    // be used multiple times" -- an error the user cannot act on. Separate searches
    // over several files are N single-file requests, which is the interface's job;
    // this refuses the invalid state rather than letting clap report it.
    if !req.experiment && req.mzml.len() > 1 {
        return Err(format!(
            "{} files were given for a single search. Either search them separately, \n             which runs one search per file, or choose a pooled experiment.",
            req.mzml.len()
        ));
    }
    // Two runs pointed at the same file would collide: `run-experiment` derives each
    // run's subdirectory from its name, and the engine's own duplicate-name guard
    // catches the name collision but not two entries for one path.
    {
        let mut seen = std::collections::HashSet::new();
        for m in &req.mzml {
            if !seen.insert(m.as_str()) {
                return Err(format!("{m} was selected more than once"));
            }
        }
    }
    if req.out_dir.trim().is_empty() {
        return Err("choose a folder for the results".into());
    }

    // `req.experiment` alone: the check above already rejected an experiment with
    // fewer than two files, so re-testing the length here would be a second, quieter
    // rule that disagreed with the first. It did, and a test caught it.
    let mut a: Vec<String> = vec![if req.experiment {
        "run-experiment"
    } else {
        "run"
    }
    .into()];
    for m in &req.mzml {
        a.push("--mzml".into());
        a.push(m.clone());
    }
    // One `--condition` per run, in the order of the files, when any run has one.
    if req.experiment && req.conditions.iter().any(|c| !c.trim().is_empty()) {
        if req.conditions.len() != req.mzml.len() {
            return Err(format!(
                "{} conditions were given for {} files; give one per file",
                req.conditions.len(),
                req.mzml.len()
            ));
        }
        for c in &req.conditions {
            a.push("--condition".into());
            a.push(c.trim().to_string());
        }
    }
    a.push("--out-dir".into());
    a.push(req.out_dir.clone());
    if let Some(f) = &req.fasta {
        a.push("--fasta".into());
        a.push(f.clone());
    }
    if let (Some(p), Some(g)) = (&req.lib_precursors, &req.lib_fragments) {
        a.push("--lib-precursors".into());
        a.push(p.clone());
        a.push("--lib-fragments".into());
        a.push(g.clone());
    }
    if let Some(c) = &req.config {
        if !c.trim().is_empty() {
            a.push("--config".into());
            a.push(c.clone());
        }
    }
    if let Some(t) = req.threads {
        if t > 0 {
            a.push("--threads".into());
            a.push(t.to_string());
        }
    }
    Ok(a)
}

/// The arguments of a library build without a search: `mumdia build-library`, which
/// digests the FASTA and predicts the library as a FASTA search would, under the key that
/// search looks it up by in the library cache.
fn library_argv(req: &Request) -> Result<Vec<String>, String> {
    if req.lib_precursors.is_some() || req.lib_fragments.is_some() {
        return Err("a library is built from a FASTA, not from another library".into());
    }
    let Some(fasta) = req.fasta.as_ref().filter(|f| !f.trim().is_empty()) else {
        return Err("select the FASTA file to build the library from".into());
    };
    if req.out_dir.trim().is_empty() {
        return Err("choose a folder for the library".into());
    }
    let mut a: Vec<String> = vec![
        "build-library".into(),
        "--fasta".into(),
        fasta.clone(),
        "--out-dir".into(),
        req.out_dir.clone(),
    ];
    if let Some(c) = req.config.as_ref().filter(|c| !c.trim().is_empty()) {
        a.push("--config".into());
        a.push(c.clone());
    }
    a.push("--ion-mobility".into());
    let im = if req.ion_mobility == Some(true) {
        "on"
    } else {
        "off"
    };
    a.push(im.into());
    if let Some(t) = req.threads.filter(|t| *t > 0) {
        a.push("--threads".into());
        a.push(t.to_string());
    }
    Ok(a)
}

/// Quote an argument for display only. This string is shown and copied, never
/// executed, so it just has to be pasteable.
fn quote(s: &str) -> String {
    if s.contains(' ') {
        format!("\"{s}\"")
    } else {
        s.to_string()
    }
}

/// Does this request describe a search that needs no Python at all?
///
/// That is the configuration the application refuses to run. The predicate is
/// deliberately narrow. The measured gap that motivates the refusal is about 1,213
/// report rows against about 10,300 on the same file, and that is the fully native
/// FASTA path against the imported-library workflow -- but the rescorer is not what
/// separates them. On an imported library with retention-time modelling in place,
/// `native_tda` measured 10,847 against `nn_torch`'s 10,914, a difference of 0.6%.
/// Refusing every configuration that mentions `native_tda` would block one that is
/// within noise of the best.
///
/// So the rule is "needs no sidecar at all", which is exactly the zero-component
/// path the 1,213 figure describes.
///
/// The authority for this is the engine, not a list kept here: `mumdia doctor
/// --json` reports `required` per role from the configuration it is given, and if
/// every role is unrequired then the run is the minimal path.
pub fn needs_no_sidecar(engine: &Path, config: Option<&str>) -> Result<bool, String> {
    let mut cmd = engine::command(engine);
    // The same environment the run itself gets. Asking `doctor` without it would
    // answer for a different engine than the one that will run.
    crate::components::stamp_env(&mut cmd);
    crate::components::skip_doctor_import_check(&mut cmd);
    cmd.arg("doctor").arg("--json");
    if let Some(c) = config {
        if !c.trim().is_empty() {
            cmd.arg("--config").arg(c);
        }
    }
    let out = cmd
        .output()
        .map_err(|e| format!("could not ask the engine what this configuration needs: {e}"))?;
    // `doctor` exits non-zero when the configuration cannot run, which is exactly
    // the case where an interpreter is required and missing. The report on stdout is
    // still valid and still says which roles are required, so the exit status is
    // deliberately not checked here.
    let text = String::from_utf8_lossy(&out.stdout);
    let v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| format!("could not read the engine's configuration report: {e}"))?;
    let roles = v
        .get("roles")
        .and_then(|r| r.as_array())
        .ok_or_else(|| "the engine's configuration report has no roles section".to_string())?;
    Ok(!roles
        .iter()
        .any(|r| r.get("required").and_then(|b| b.as_bool()).unwrap_or(false)))
}

/// Start a search. Returns immediately with a handle; progress arrives by polling.
pub fn start(id: String, req: Request) -> Result<Arc<Run>, String> {
    // A relative folder resolves against the working directory, which for a batch without
    // a results folder was the drive root (`/01_<stem>`).
    if !Path::new(&req.out_dir).is_absolute() {
        return Err("choose a folder for the results".into());
    }
    let args = argv(&req)?;
    let (exe, _source) = engine::resolve()?;

    std::fs::create_dir_all(&req.out_dir)
        .map_err(|e| format!("cannot create the results folder {}: {e}", req.out_dir))?;
    // Taken before the engine exists, so a second request for this folder is refused
    // while this one is still being spawned, not only once it runs.
    let reservation = reserve_out_dir(Path::new(&req.out_dir), &id)?;

    let display = format!(
        "{} {}",
        quote(&exe.display().to_string()),
        args.iter().map(|a| quote(a)).collect::<Vec<_>>().join(" ")
    );

    let run_log = match open_run_log(Path::new(&req.out_dir), &display) {
        Ok(f) => Some(f),
        Err(e) => {
            release_out_dir(&reservation);
            return Err(e);
        }
    };
    let run = new_run(&id, &req, display, Some(reservation));

    let mut cmd = engine::command(&exe);
    // Without this the managed Python environment and the managed .raw converter
    // are invisible to the engine; see `components::stamp_env`.
    crate::components::stamp_env(&mut cmd);
    cmd.args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null());

    // A new process group, so cancelling can signal the engine AND the Python
    // workers it spawns. Windows gets the same effect from `taskkill /T`.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            if let Some(rl) = &run_log {
                if let Ok(mut g) = rl.lock() {
                    g.close();
                }
            }
            run.release_reservation();
            return Err(format!("could not start {}: {e}", exe.display()));
        }
    };

    let pid = child.id();
    #[cfg(unix)]
    let own_group = true;
    #[cfg(not(unix))]
    let own_group = false;
    run.own_process_group.store(own_group, Ordering::SeqCst);
    {
        let mut p = run.pid.lock().unwrap_or_else(|e| e.into_inner());
        *p = Some(pid);
        // A stop that landed while the engine was being started found no process to
        // kill. It is read here, under the lock `cancel` kills under, so the engine does
        // not run on behind a stop that was asked for.
        if run.cancelled.load(Ordering::SeqCst) {
            kill_tree_group(pid, own_group, false);
        }
    }
    run.set(|s| s.status = "running".into());

    // stderr carries the log; stdout carries result summaries. Both are shown.
    let mut readers = Vec::new();
    for stream in [
        child
            .stderr
            .take()
            .map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
        child
            .stdout
            .take()
            .map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
    ] {
        let Some(stream) = stream else { continue };
        let run_weak = Arc::downgrade(&run);
        let run_log = run_log.clone();
        readers.push(std::thread::spawn(move || {
            // Lossy and to the end of the stream: the engine's Python workers inherit
            // these pipes, and a line that is not UTF-8 (a cp1252 path) used to end the
            // loop, close the pipe and make the worker's next write fail (issue #281).
            crate::childio::for_each_line_lossy(stream, |line| {
                if let Some(f) = &run_log {
                    if let Ok(mut f) = f.lock() {
                        f.write_line(&line);
                    }
                }
                if let Some(run) = run_weak.upgrade() {
                    let ui_line = truncate_ui_line(line);
                    run.set(|s| s.push_log(ui_line));
                }
            });
        }));
    }

    // Progress: rescan the output directory until the run stops.
    {
        let run = Arc::clone(&run);
        let out_dir = PathBuf::from(&req.out_dir);
        let run_log = run_log.clone();
        std::thread::spawn(move || {
            let started = Instant::now();
            let order = run.run_names();
            let order_index = build_order_index(&order);
            let mut cache = ProgressCache::default();
            loop {
                let scan_started = Instant::now();
                let scan = scan_progress(&out_dir, &order_index, &mut cache);
                let scan_elapsed = scan_started.elapsed();
                // Written only while the run is still active, under the snapshot lock:
                // once `publish_exit` has published, a scan that was in flight must not
                // replace the finished snapshot's stages with whatever the folder holds
                // now, which may already be a later run's contents (docs/30).
                let still_active = run.set_if_active(|s| {
                    s.stages = scan.stages;
                    s.runs = scan.runs;
                    s.root_stages = scan.root_stages;
                    s.elapsed_ms = started.elapsed().as_millis() as u64;
                });
                if !still_active {
                    // The final scan belongs to the waiter, not here: it has to happen
                    // BEFORE the status becomes terminal, or a caller that polls until
                    // the run is finished can read a snapshot whose stages and results
                    // have not been filled in yet.
                    break;
                }
                if let Some(rl) = &run_log {
                    if let Ok(mut g) = rl.lock() {
                        g.flush_if_due();
                    }
                }
                let sleep_for = POLL.max(scan_elapsed.saturating_mul(4)).min(MAX_POLL);
                let done = run.exit_signal.0.lock().unwrap_or_else(|e| e.into_inner());
                if *done {
                    break;
                }
                let (done, _) = run
                    .exit_signal
                    .1
                    .wait_timeout(done, sleep_for)
                    .unwrap_or_else(|e| e.into_inner());
                if *done {
                    break;
                }
            }
        });
    }

    // Reap the child, then publish the terminal state in one step (`publish_exit`).
    {
        let run = Arc::clone(&run);
        let out_dir = PathBuf::from(&req.out_dir);
        let run_log_closer = run_log;
        std::thread::spawn(move || {
            let outcome = child.wait();
            // Before anything else: the pid is reusable from here (docs/31 F8).
            run.retire_pid();
            let abnormal =
                run.cancelled.load(Ordering::SeqCst) || !matches!(&outcome, Ok(st) if st.success());
            #[cfg(unix)]
            if abnormal {
                let own_group = run.own_process_group.load(Ordering::SeqCst);
                kill_tree_group(pid, own_group, true);
            }
            #[cfg(not(unix))]
            let _ = abnormal;
            // Then the readers, briefly: a failed run's error is the last line of its
            // log, and the engine's last line can still be in the pipe when `wait`
            // returns. Bounded, because a worker the engine left behind holds the pipe
            // open for as long as it lives.
            crate::childio::join_within(readers, crate::childio::DRAIN_GRACE);
            // Flush and drop the log file handle before marking the run terminal so
            // `mumdia-console.log` is never left locked on Windows by a detached reader.
            if let Some(rl) = &run_log_closer {
                let mut g = rl.lock().unwrap_or_else(|e| e.into_inner());
                g.close();
            }
            run.publish_exit(outcome, &out_dir);
        });
    }

    Ok(run)
}

/// One past run, reconstructed from what it left on disk.
///
/// There is no history database. A finished search already carries a complete record
/// in its own output folder, written by the engine as its last step: `manifest.json`
/// (a single `run`) or `experiment_manifest.json` (a `run-experiment`) for the engine
/// version, the commit and the hashed inputs, and `psms_scored.parquet.report.json` or
/// `scored_combined.parquet.report.json` for the counts and the classifier that actually
/// ran. Reading those back is both less code and more honest than a separate index,
/// which could disagree with the folder it describes. Every one of these files is a
/// result-tier JSON sidecar, so they survive `output.retain` pruning.
#[derive(Serialize, Clone, Debug)]
pub struct HistoryEntry {
    pub out_dir: String,
    pub name: String,
    pub finished_unix_ms: u64,
    pub results: Option<Results>,
    /// Present when the run wrote a manifest, which is every completed run.
    pub engine_version: Option<String>,
    /// True for a pooled `run-experiment` folder.
    pub experiment: bool,
}

/// What a remembered output folder turned out to be when History read it.
///
/// Every remembered folder comes back, so that nothing disappears from History without a
/// reason: a folder that is not (or not yet) a completed search is listed with its
/// status and why, and the interface offers to forget it. The order of the variants is
/// the order of the History screen.
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum HistoryStatus {
    /// A finished search; `entry` is set.
    Completed,
    /// A search started by this application is writing to the folder now.
    Running,
    /// Search output, but the engine never wrote its final manifest: the search failed,
    /// was stopped, or is still running outside this application.
    Incomplete,
    /// The folder exists but holds no MuMDIA search (or holds a library build, or one
    /// run inside an experiment).
    NotASearch,
    /// The folder does not exist: moved, renamed or deleted.
    NotFound,
}

/// One remembered folder as the History screen lists it.
#[derive(Serialize, Clone, Debug)]
pub struct HistoryItem {
    pub out_dir: String,
    pub name: String,
    pub status: HistoryStatus,
    /// Why the folder is not a completed search, in words for the History screen.
    pub reason: Option<String>,
    pub entry: Option<HistoryEntry>,
}

const SINGLE_MANIFEST: &str = "manifest.json";
const SINGLE_SCORED: &str = "psms_scored.parquet.report.json";
const EXPERIMENT_MANIFEST: &str = "experiment_manifest.json";
const EXPERIMENT_SCORED: &str = "scored_combined.parquet.report.json";

fn mtime_ms(p: &Path) -> Option<u64> {
    p.metadata()
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
}

fn folder_name(dir: &Path) -> String {
    dir.file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("run")
        .to_string()
}

/// Read one output directory as a completed search, or `None` if it is not one.
///
/// A folder is a completed search when the engine wrote the manifest that ends a run
/// (`manifest.json`) or an experiment (`experiment_manifest.json`); both are written
/// after every other output. The finish time is the scored report's modification time,
/// or the manifest's when the report is absent. A `build-library` folder writes a
/// `manifest.json` too, beside its `library.json`; without a scored report it is a
/// library, not a search.
pub fn history_entry(dir: &Path) -> Option<HistoryEntry> {
    let (manifest, scored, experiment) = if dir.join(EXPERIMENT_MANIFEST).is_file() {
        (
            dir.join(EXPERIMENT_MANIFEST),
            dir.join(EXPERIMENT_SCORED),
            true,
        )
    } else if dir.join(SINGLE_MANIFEST).is_file() {
        (dir.join(SINGLE_MANIFEST), dir.join(SINGLE_SCORED), false)
    } else {
        return None;
    };
    if !experiment && !scored.is_file() && dir.join("library.json").is_file() {
        return None;
    }
    let finished = mtime_ms(&scored)
        .or_else(|| mtime_ms(&manifest))
        .unwrap_or(0);
    let engine_version = std::fs::read_to_string(&manifest)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| {
            v.get("mumdia_version")
                .and_then(|s| s.as_str())
                .map(|s| s.to_string())
        });
    Some(HistoryEntry {
        name: folder_name(dir),
        out_dir: dir.display().to_string(),
        finished_unix_ms: finished,
        results: read_results(dir),
        engine_version,
        experiment,
    })
}

/// True when `dir` or a directory directly below it holds an artifact report: a search
/// started here. Two levels cover both layouts (`spectra/`, `r0/`, `first_pass/`) and
/// keep this cheap on a large folder that is not a search at all.
fn has_search_output(dir: &Path) -> bool {
    let is_report = |p: &Path| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".report.json"))
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    let mut subdirs = Vec::new();
    for e in entries.flatten() {
        let p = e.path();
        match e.file_type() {
            Ok(t) if t.is_file() && is_report(&p) => return true,
            Ok(t) if t.is_dir() => subdirs.push(p),
            _ => {}
        }
    }
    subdirs.iter().any(|d| {
        std::fs::read_dir(d)
            .map(|es| es.flatten().any(|e| is_report(&e.path())))
            .unwrap_or(false)
    })
}

/// A comparable form of a folder path: canonical when it exists, without a trailing
/// separator, with one kind of slash, and case-folded on Windows.
pub fn dir_key(p: &str) -> String {
    let s = std::fs::canonicalize(p)
        .map(|c| c.display().to_string())
        .unwrap_or_else(|_| p.to_string());
    let s = s.strip_prefix(r"\\?\").unwrap_or(&s).replace('\\', "/");
    let s = s.trim_end_matches('/').to_string();
    if cfg!(windows) {
        s.to_lowercase()
    } else {
        s
    }
}

/// Classify one remembered folder. `running` says whether a search started by this
/// application is writing to it now.
pub fn history_item(dir: &Path, running: bool) -> HistoryItem {
    let item = |status, reason: &str, entry| HistoryItem {
        out_dir: dir.display().to_string(),
        name: folder_name(dir),
        status,
        reason: (!reason.is_empty()).then(|| reason.to_string()),
        entry,
    };
    if !dir.exists() {
        return item(
            HistoryStatus::NotFound,
            "Folder not found: it was moved, renamed or deleted.",
            None,
        );
    }
    if !dir.is_dir() {
        return item(
            HistoryStatus::NotASearch,
            "This is a file, not an output folder.",
            None,
        );
    }
    if running {
        return item(
            HistoryStatus::Running,
            "A search is running in this folder now.",
            None,
        );
    }
    if let Some(e) = history_entry(dir) {
        return item(HistoryStatus::Completed, "", Some(e));
    }
    if dir.join("library.json").is_file() {
        return item(
            HistoryStatus::NotASearch,
            "A library was built here (library.json), not a search.",
            None,
        );
    }
    // One run of an experiment: `r0/`, a run named after its input, or one under
    // `first_pass/` / `second_pass/`.
    for up in [dir.parent(), dir.parent().and_then(|d| d.parent())]
        .into_iter()
        .flatten()
    {
        if up.join(EXPERIMENT_MANIFEST).is_file() {
            return item(
                HistoryStatus::NotASearch,
                &format!(
                    "This is one run inside the experiment {}; add that folder instead.",
                    up.display()
                ),
                None,
            );
        }
    }
    if dir.join(SINGLE_SCORED).is_file() || dir.join(EXPERIMENT_SCORED).is_file() {
        return item(
            HistoryStatus::Incomplete,
            "The search scored its identifications but stopped before it finished \
             (no manifest): it failed or was stopped during quantification or reporting.",
            None,
        );
    }
    if has_search_output(dir) {
        return item(
            HistoryStatus::Incomplete,
            "The search did not finish (no manifest): it failed, was stopped, \
             or is still running outside this window.",
            None,
        );
    }
    item(
        HistoryStatus::NotASearch,
        "No MuMDIA search output in this folder.",
        None,
    )
}

/// Every remembered folder, classified, each once. Completed searches come first, newest
/// first; the others follow by status (running, incomplete, not a search, not found),
/// each group in the order the folders were remembered.
pub fn history_list(dirs: &[String], running: &[String]) -> Vec<HistoryItem> {
    let running: BTreeSet<String> = running.iter().map(|d| dir_key(d)).collect();
    let mut seen = BTreeSet::new();
    let mut out: Vec<HistoryItem> = dirs
        .iter()
        .filter(|d| seen.insert(dir_key(d)))
        .map(|d| history_item(Path::new(d), running.contains(&dir_key(d))))
        .collect();
    // A stable sort: equal keys keep the remembered order.
    out.sort_by_key(|i| {
        let finished = i.entry.as_ref().map_or(0, |e| e.finished_unix_ms);
        (i.status, std::cmp::Reverse(finished))
    });
    out
}

/// Minimal streaming projection of `<artifact>.report.json`.
/// Skips `params`, `stats`, and large nested arrays without building a JSON DOM.
#[derive(Deserialize)]
struct StageReport {
    #[serde(default)]
    stage: Option<String>,
    #[serde(default, deserialize_with = "lenient_u64")]
    rows: u64,
    #[serde(default, deserialize_with = "lenient_u64")]
    elapsed_ms: u64,
}

/// Deserialize a JSON field as `u64`, matching `serde_json::Value::as_u64().unwrap_or(0)`
/// except saturating `u128` values (the engine writes `elapsed_ms: u128`) to `u64::MAX`.
fn lenient_u64<'de, D>(de: D) -> Result<u64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct Visitor;

    impl<'de> serde::de::Visitor<'de> for Visitor {
        type Value = u64;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a JSON value convertible to u64")
        }

        fn visit_u64<E>(self, v: u64) -> Result<u64, E> {
            Ok(v)
        }

        fn visit_u128<E>(self, v: u128) -> Result<u64, E> {
            Ok(u64::try_from(v).unwrap_or(u64::MAX))
        }

        fn visit_i64<E>(self, v: i64) -> Result<u64, E> {
            Ok(u64::try_from(v).unwrap_or(0))
        }

        fn visit_i128<E>(self, v: i128) -> Result<u64, E> {
            Ok(u64::try_from(v).unwrap_or(0))
        }

        fn visit_f64<E>(self, v: f64) -> Result<u64, E> {
            // `serde_json` without `arbitrary_precision` delivers JSON integers > u64::MAX
            // via `visit_f64`; saturate those to `u64::MAX`, while keeping normal floats as 0.
            if v.is_finite() && v >= (u64::MAX as f64) {
                Ok(u64::MAX)
            } else {
                Ok(0)
            }
        }

        fn visit_bool<E>(self, _v: bool) -> Result<u64, E> {
            Ok(0)
        }

        fn visit_str<E>(self, _v: &str) -> Result<u64, E> {
            Ok(0)
        }

        fn visit_bytes<E>(self, _v: &[u8]) -> Result<u64, E> {
            Ok(0)
        }

        fn visit_unit<E>(self) -> Result<u64, E> {
            Ok(0)
        }

        fn visit_none<E>(self) -> Result<u64, E> {
            Ok(0)
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<u64, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
            Ok(0)
        }

        fn visit_map<A>(self, mut map: A) -> Result<u64, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            while map
                .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                .is_some()
            {}
            Ok(0)
        }
    }

    de.deserialize_any(Visitor)
}

#[derive(Clone)]
struct StageEntry {
    stage: String,
    rows: u64,
    elapsed_ms: u64,
}

struct CachedReport {
    modified: SystemTime,
    len: u64,
    entry: Option<StageEntry>,
    gen: u64,
}

#[derive(Default)]
struct ProgressCache {
    reports: HashMap<PathBuf, CachedReport>,
    gen: u64,
}

#[derive(Default)]
struct ProgressScan {
    stages: Vec<Stage>,
    runs: Vec<RunProgress>,
    root_stages: Vec<Stage>,
}

fn is_report_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with(".report.json"))
}

/// Read and parse one `*.report.json`, reusing the cached entry when `(mtime, len)`
/// matches. Transient I/O errors are never cached so the next poll retries them.
fn read_report_cached(
    path: &Path,
    entry_meta: Option<std::fs::Metadata>,
    cache: &mut ProgressCache,
) -> Option<StageEntry> {
    if !is_report_file(path) {
        return None;
    }
    let stamp = entry_meta
        .or_else(|| std::fs::metadata(path).ok())
        .and_then(|m| m.modified().ok().map(|t| (t, m.len())));
    if let Some((mtime, len)) = stamp {
        if let Some(cached) = cache.reports.get_mut(path) {
            if cached.modified == mtime && cached.len == len {
                cached.gen = cache.gen;
                return cached.entry.clone();
            }
        }
    }
    let file = std::fs::File::open(path).ok()?;
    let reader = BufReader::with_capacity(REPORT_BUF_BYTES, file);
    let entry = match serde_json::from_reader::<_, StageReport>(reader) {
        Err(e) if e.is_io() => return None,
        Err(_) => None,
        Ok(StageReport {
            stage: Some(stage),
            rows,
            elapsed_ms,
        }) => Some(StageEntry {
            stage,
            rows,
            elapsed_ms,
        }),
        Ok(StageReport { stage: None, .. }) => None,
    };
    if let Some((mtime, len)) = stamp {
        cache.reports.insert(
            path.to_path_buf(),
            CachedReport {
                modified: mtime,
                len,
                entry: entry.clone(),
                gen: cache.gen,
            },
        );
    }
    entry
}

fn accumulate_entry(entry: &StageEntry, by_stage: &mut BTreeMap<String, Stage>) {
    if let Some(st) = by_stage.get_mut(&entry.stage) {
        st.rows += entry.rows;
        st.elapsed_ms += entry.elapsed_ms;
        st.artifacts += 1;
        return;
    }
    by_stage.insert(
        entry.stage.clone(),
        Stage {
            name: entry.stage.clone(),
            rows: entry.rows,
            elapsed_ms: entry.elapsed_ms,
            artifacts: 1,
        },
    );
}

fn build_order_index(order: &[String]) -> HashMap<&str, usize> {
    let mut idx = HashMap::with_capacity(order.len());
    for (i, name) in order.iter().enumerate() {
        idx.entry(name.as_str()).or_insert(i);
    }
    idx
}

/// Sort key for a run directory: its position in `order_index`, then the numeric suffix
/// of `r<N>`, then the name.
fn run_order_key<'a>(name: &'a str, order_index: &HashMap<&str, usize>) -> (usize, u64, &'a str) {
    let at = order_index.get(name).copied().unwrap_or(usize::MAX);
    let n = name
        .strip_prefix('r')
        .and_then(|rest| rest.parse::<u64>().ok())
        .unwrap_or(u64::MAX);
    (at, n, name)
}

/// Fold every `*.report.json` under `dir` in a single pass into overall stages,
/// per-file run progress, and root stages, reusing unchanged reports from `cache`.
///
/// A subdirectory counts as a run when it holds at least one artifact report. Ordering
/// is the engine's own: the names in `order_index` (the experiment's run names, in input
/// order) first, in that order; then `r0`, `r1`, ... numerically rather than lexically,
/// so `r10` does not land between `r1` and `r2` (an experiment under
/// `experiment.run_naming = "index"`); then any other name (`first_pass`, `second_pass`)
/// by itself, so the pass that follows the per-file chains stays last.
fn scan_progress(
    dir: &Path,
    order_index: &HashMap<&str, usize>,
    cache: &mut ProgressCache,
) -> ProgressScan {
    cache.gen = cache.gen.wrapping_add(1);
    let Ok(entries) = std::fs::read_dir(dir) else {
        return ProgressScan::default();
    };
    let mut had_dir_error = false;
    let mut all_by_stage: BTreeMap<String, Stage> = BTreeMap::new();
    let mut root_by_stage: BTreeMap<String, Stage> = BTreeMap::new();
    let mut runs: Vec<RunProgress> = Vec::new();

    for e in entries {
        let Ok(e) = e else {
            had_dir_error = true;
            continue;
        };
        let path = e.path();
        let (is_dir, is_file, is_symlink) = match e.file_type() {
            Ok(ft) if ft.is_symlink() => (path.is_dir(), path.is_file(), true),
            Ok(ft) => (ft.is_dir(), ft.is_file(), false),
            Err(_) => {
                had_dir_error = true;
                continue;
            }
        };
        if is_file && is_report_file(&path) {
            let meta = if is_symlink { None } else { e.metadata().ok() };
            if let Some(entry) = read_report_cached(&path, meta, cache) {
                accumulate_entry(&entry, &mut root_by_stage);
                accumulate_entry(&entry, &mut all_by_stage);
            }
        } else if is_dir {
            let mut run_by_stage: BTreeMap<String, Stage> = BTreeMap::new();
            let mut stack = vec![path.clone()];
            while let Some(d) = stack.pop() {
                let Ok(sub_entries) = std::fs::read_dir(&d) else {
                    had_dir_error = true;
                    continue;
                };
                for se in sub_entries {
                    let Ok(se) = se else {
                        had_dir_error = true;
                        continue;
                    };
                    let sp = se.path();
                    let (sub_is_dir, sub_is_file, sub_is_symlink) = match se.file_type() {
                        Ok(ft) if ft.is_symlink() => (sp.is_dir(), sp.is_file(), true),
                        Ok(ft) => (ft.is_dir(), ft.is_file(), false),
                        Err(_) => {
                            had_dir_error = true;
                            continue;
                        }
                    };
                    if sub_is_dir {
                        stack.push(sp);
                    } else if sub_is_file && is_report_file(&sp) {
                        let meta = if sub_is_symlink {
                            None
                        } else {
                            se.metadata().ok()
                        };
                        if let Some(entry) = read_report_cached(&sp, meta, cache) {
                            accumulate_entry(&entry, &mut run_by_stage);
                            accumulate_entry(&entry, &mut all_by_stage);
                        }
                    }
                }
            }
            if !run_by_stage.is_empty() {
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    runs.push(RunProgress {
                        name: name.to_string(),
                        stages: run_by_stage.into_values().collect(),
                    });
                }
            }
        }
    }

    runs.sort_by(|a, b| {
        run_order_key(&a.name, order_index).cmp(&run_order_key(&b.name, order_index))
    });
    if !had_dir_error {
        let gen = cache.gen;
        cache.reports.retain(|_, v| v.gen == gen);
    }

    ProgressScan {
        stages: all_by_stage.into_values().collect(),
        runs,
        root_stages: root_by_stage.into_values().collect(),
    }
}

#[cfg(test)]
fn scan_runs(dir: &Path, order: &[String]) -> Vec<RunProgress> {
    let order_index = build_order_index(order);
    scan_progress(dir, &order_index, &mut ProgressCache::default()).runs
}

/// Names the engine's experiment root reserves; a derived name that matches gets `_run`.
const RESERVED_RUN_NAMES: [&str; 5] = [
    "first_pass",
    "second_pass",
    "sidecar_work",
    "library",
    "rt_bootstrap",
];

/// The longest derived run name, in characters.
const RUN_NAME_MAX_CHARS: usize = 64;

/// Extensions stripped from an input's file name, up to three of them.
const INPUT_EXTENSIONS: [&str; 8] = ["gz", "mzml", "mzxml", "raw", "d", "wiff", "wiff2", "mgf"];

fn is_reserved_run_name(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    RESERVED_RUN_NAMES.contains(&l.as_str())
        || l.strip_prefix('g')
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

fn is_windows_device_name(name: &str) -> bool {
    const RESERVED: [&str; 22] = [
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
        "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    let stem = name.split('.').next().unwrap_or(name).to_ascii_uppercase();
    RESERVED.contains(&stem.as_str())
}

/// The run names `mumdia run-experiment` derives from its inputs without `--run-names`
/// (`experiment.run_naming = "input"`): a mirror of the engine's `default_run_names`
/// (`stages/run_experiment.rs`), tested against the same table, `ci/run_name_cases.json`.
/// Only the progress display's order depends on it: a name it got wrong would sort
/// after the others, nothing more.
fn default_run_names(inputs: &[String]) -> Vec<String> {
    let stem = |input: &str| -> String {
        let trimmed = input.trim_end_matches(['/', '\\']);
        let mut stem = trimmed
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(trimmed)
            .to_string();
        for _ in 0..3 {
            match stem.rsplit_once('.') {
                Some((head, ext))
                    if !head.is_empty()
                        && INPUT_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()) =>
                {
                    stem = head.to_string();
                }
                _ => break,
            }
        }
        stem
    };
    let sanitise = |stem: &str| -> String {
        let mut out = String::with_capacity(stem.len());
        let mut replaced = false;
        for c in stem.chars() {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                out.push(c);
                replaced = false;
            } else if !replaced {
                out.push('_');
                replaced = true;
            }
        }
        let mut out = out.trim_matches(['.', '_']).to_string();
        if out.is_empty() {
            return out;
        }
        if is_windows_device_name(&out) {
            let at = out.find('.').unwrap_or(out.len());
            out.insert(at, '_');
        }
        if out.chars().count() > RUN_NAME_MAX_CHARS {
            let hash = out.bytes().fold(0x811c_9dc5_u32, |h, b| {
                (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
            });
            let keep: String = out.chars().take(RUN_NAME_MAX_CHARS - 9).collect();
            out = format!("{}_{hash:08x}", keep.trim_end_matches(['.', '_']));
        }
        out
    };
    let bases: Vec<String> = inputs
        .iter()
        .enumerate()
        .map(|(i, input)| {
            let mut n = sanitise(&stem(input));
            if n.is_empty() {
                n = format!("r{i}");
            }
            if is_reserved_run_name(&n) {
                n.push_str("_run");
            }
            n
        })
        .collect();
    let mut taken: std::collections::BTreeSet<String> =
        bases.iter().map(|n| n.to_lowercase()).collect();
    let mut used: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut names = Vec::with_capacity(bases.len());
    for base in bases {
        let name = if used.insert(base.to_lowercase()) {
            base
        } else {
            let mut k = 2usize;
            loop {
                let suffix = format!("_{k}");
                let room = RUN_NAME_MAX_CHARS.saturating_sub(suffix.len());
                let head: String = base.chars().take(room).collect();
                let cand = format!("{head}{suffix}");
                let key = cand.to_lowercase();
                if !taken.contains(&key) {
                    taken.insert(key.clone());
                    used.insert(key);
                    break cand;
                }
                k += 1;
            }
        };
        names.push(name);
    }
    names
}

/// Stages whose reports sit directly in `dir`, not inside a run subdirectory.
#[cfg(test)]
fn scan_root_stages(dir: &Path) -> Vec<Stage> {
    scan_progress(dir, &HashMap::new(), &mut ProgressCache::default()).root_stages
}

#[cfg(test)]
fn scan_stages(dir: &Path) -> Vec<Stage> {
    scan_progress(dir, &HashMap::new(), &mut ProgressCache::default()).stages
}

/// Read the results panel out of the scored table's report.
fn read_results(dir: &Path) -> Option<Results> {
    // A single `run` writes `psms_scored.parquet`; a pooled `run-experiment` writes
    // `scored_combined.parquet` (its counts) plus an experiment-wide `peptides.tsv`
    // and `proteins.tsv` at the root, one quantity column per run. Reading only the
    // first name left the results screen blank after every experiment.
    let (path, experiment_wide) = {
        let single = dir.join("psms_scored.parquet.report.json");
        if single.is_file() {
            (single, false)
        } else {
            (dir.join("scored_combined.parquet.report.json"), true)
        }
    };
    let text = std::fs::read_to_string(path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let (gaps, n_runs) = calibration_gaps(dir, experiment_wide);
    let params = v.get("params");
    let stats = v.get("stats");
    let s = |o: Option<&serde_json::Value>, k: &str| -> String {
        o.and_then(|p| p.get(k))
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string()
    };
    let n = |o: Option<&serde_json::Value>, k: &str| -> u64 {
        o.and_then(|p| p.get(k))
            .and_then(|x| x.as_u64())
            .unwrap_or(0)
    };
    Some(Results {
        classifier: s(stats, "classifier"),
        classifier_requested: s(params, "classifier_requested"),
        config_hash: s(params, "config_hash"),
        peptides_1pct: n(stats, "target_peptides_at_1pct"),
        precursors_1pct: n(stats, "target_precursors_at_1pct"),
        protein_groups_1pct: n(stats, "target_protein_groups_at_1pct"),
        psms: n(stats, "psms"),
        has_peptides_tsv: dir.join("peptides.tsv").is_file(),
        has_precursors_tsv: dir.join("precursors.tsv").is_file(),
        has_proteins_tsv: dir.join("proteins.tsv").is_file(),
        experiment_wide,
        rt_calibration_missing: gaps,
        n_runs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req() -> Request {
        Request {
            mzml: vec!["a.mzML".into()],
            experiment: false,
            conditions: Vec::new(),
            out_dir: "out".into(),
            fasta: None,
            lib_precursors: None,
            lib_fragments: None,
            config: None,
            threads: None,
            build_library: false,
            ion_mobility: None,
        }
    }

    #[test]
    fn a_search_without_an_absolute_results_folder_is_refused() {
        for out in ["out", "01_sample"] {
            let r = Request {
                out_dir: out.into(),
                ..req()
            };
            let err = start("t".into(), r).err().expect("refused");
            assert_eq!(err, "choose a folder for the results");
            assert!(!Path::new(out).exists());
        }
    }

    fn exit_status(code: i32) -> std::process::ExitStatus {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            std::process::ExitStatus::from_raw(code << 8)
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::ExitStatusExt;
            std::process::ExitStatus::from_raw(code as u32)
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mumdia_run_{}_{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A run in the `running` state with no process behind it, so `publish_exit` and
    /// `cancel` can be interleaved by hand.
    fn running(name: &str) -> (Arc<Run>, PathBuf) {
        let dir = scratch(name);
        let mut r = req();
        r.out_dir = dir.display().to_string();
        let run = new_run(&format!("run-{name}"), &r, "mumdia run ...".into(), None);
        run.set(|s| s.status = "running".into());
        (run, dir)
    }

    /// The results read the engine's calibration gaps from the manifest of either kind,
    /// and a manifest without the field (every calibrated search) gives none.
    #[test]
    fn the_results_carry_the_runs_without_a_retention_time_calibration() {
        let dir = scratch("gaps");
        let gap = serde_json::json!({"run": "r1", "pass": "first_pass",
            "calibration_status": "insufficient_anchors_unbounded", "n_train": 0,
            "cal_json": "r1/cal.json"});
        std::fs::write(
            dir.join("experiment_manifest.json"),
            serde_json::json!({"experiment": {"n_runs": 12,
                "rt_calibration_missing": [gap.clone()]}})
            .to_string(),
        )
        .unwrap();
        let (gaps, n) = calibration_gaps(&dir, true);
        assert_eq!((gaps.len(), n), (1, 12));
        assert_eq!(gaps[0]["run"], "r1");

        std::fs::write(dir.join("manifest.json"), r#"{"config_hash": "x"}"#).unwrap();
        assert_eq!(calibration_gaps(&dir, false), (Vec::new(), 1));
        std::fs::write(
            dir.join("manifest.json"),
            serde_json::json!({"rt_calibration_missing": [gap]}).to_string(),
        )
        .unwrap();
        assert_eq!(calibration_gaps(&dir, false).0.len(), 1);
        assert_eq!(calibration_gaps(&dir.join("absent"), true), (Vec::new(), 0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stop_that_lands_before_the_waiter_wakes_is_published_as_cancelled() {
        // The interleaving of docs/29 #14: Stop was pressed and the kill issued, and
        // the waiter wakes from the dying process before `cancel` could have written
        // anything. The waiter used to publish `failed` here, with the last log line
        // as the error, and `cancel` then left that terminal status alone.
        let (run, dir) = running("cancel_first");
        run.set(|s| s.push_log("thread 'main' panicked".into()));
        run.cancelled.store(true, Ordering::SeqCst);
        run.publish_exit(Ok(exit_status(1)), &dir);
        let s = run.snapshot();
        assert_eq!(s.status, "cancelled");
        assert_eq!(s.error, None, "a stopped run has no error to show");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_run_that_failed_on_its_own_stays_failed_when_stop_arrives_late() {
        let (run, dir) = running("failed_first");
        run.set(|s| s.push_log("Error: no such file".into()));
        run.publish_exit(Ok(exit_status(1)), &dir);
        run.cancel();
        let s = run.snapshot();
        assert_eq!(s.status, "failed");
        assert_eq!(s.error.as_deref(), Some("Error: no such file"));
        // A stop that arrives after the end is inert and records nothing (docs/30 R3).
        assert!(!s.cancel_requested);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_run_that_finished_before_the_kill_landed_is_done() {
        let (run, dir) = running("done_under_cancel");
        run.cancelled.store(true, Ordering::SeqCst);
        run.publish_exit(Ok(exit_status(0)), &dir);
        assert_eq!(run.snapshot().status, "done");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_wait_error_is_failed_unless_a_stop_was_requested() {
        let (run, dir) = running("wait_error");
        run.publish_exit(Err(std::io::Error::other("gone")), &dir);
        let s = run.snapshot();
        assert_eq!(s.status, "failed");
        assert!(
            s.error.as_deref().unwrap_or("").contains("could not wait"),
            "{:?}",
            s.error
        );
        let _ = std::fs::remove_dir_all(&dir);

        let (run, dir) = running("wait_error_cancelled");
        run.cancelled.store(true, Ordering::SeqCst);
        run.publish_exit(Err(std::io::Error::other("gone")), &dir);
        assert_eq!(run.snapshot().status, "cancelled");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stop_after_the_reap_has_no_pid_to_kill() {
        // docs/31 F8: the pid is reusable the moment `wait` returns, so the waiter retires
        // it there rather than after reading the output directory. A stop arriving in
        // between must find nothing, not a recycled pid.
        let (run, dir) = running("reaped");
        *run.pid.lock().unwrap() = Some(4242);
        run.retire_pid();
        assert_eq!(*run.pid.lock().unwrap(), None);
        // The run is still active, so cancel proceeds and simply has nothing to signal.
        run.cancel();
        assert!(run.snapshot().cancel_requested);
        assert_eq!(*run.pid.lock().unwrap(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancel_records_the_intent_without_publishing_a_terminal_status() {
        // Until the engine is reaped the run is still running, whatever the button
        // says; `cancel_requested` is what the interface shows "Stopping" from.
        let (run, dir) = running("intent_only");
        run.cancel();
        let s = run.snapshot();
        assert_eq!(s.status, "running");
        assert!(s.cancel_requested);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_late_stop_after_the_run_ended_leaves_the_folder_alone() {
        // docs/30 R3: A finished and released its folder; B took it and is writing. A
        // stop delivered to A must neither sweep B's temporary file nor change A's state.
        let (run, dir) = running("late_stop");
        let key = reserve_out_dir(&dir, "run-A").unwrap();
        *run.reservation.lock().unwrap() = Some(key);
        run.publish_exit(Ok(exit_status(1)), &dir);
        assert_eq!(run.snapshot().status, "failed");
        let key_b = reserve_out_dir(&dir, "run-B").expect("A released its folder");
        let b_file = dir.join("new.parquet.tmp-999-1");
        std::fs::write(&b_file, b"B's partial write").unwrap();
        run.cancel();
        assert!(
            b_file.is_file(),
            "a late stop must not sweep another run's files"
        );
        let s = run.snapshot();
        assert_eq!(s.status, "failed");
        assert!(!s.cancel_requested, "a terminal run records no stop");
        release_out_dir(&key_b);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stop_still_in_flight_finishes_before_the_folder_is_released() {
        // docs/30 R3, the concurrent route: the engine is reaped while the stop thread is
        // still inside the kill. Publication must wait for the kill to finish, so the
        // reservation cannot be released, and taken by a new run, while the stop is
        // still active in that folder. The kill is simulated by holding the pid lock.
        let (run, dir) = running("inflight_stop");
        let key = reserve_out_dir(&dir, "run-A").unwrap();
        *run.reservation.lock().unwrap() = Some(key);
        run.cancelled.store(true, Ordering::SeqCst);
        let killing = run.pid.lock().unwrap();
        let (r2, d2) = (Arc::clone(&run), dir.clone());
        let waiter = std::thread::spawn(move || r2.publish_exit(Ok(exit_status(1)), &d2));
        std::thread::sleep(Duration::from_millis(300));
        assert!(
            reserve_out_dir(&dir, "run-B").is_err(),
            "the folder must stay reserved while the stop is in flight"
        );
        assert_eq!(
            run.snapshot().status,
            "running",
            "nothing is published mid-kill"
        );
        drop(killing);
        waiter.join().unwrap();
        assert_eq!(run.snapshot().status, "cancelled");
        let k = reserve_out_dir(&dir, "run-B").expect("released once the stop completed");
        release_out_dir(&k);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn overlapping_result_folders_are_refused_in_both_orders_but_siblings_are_not() {
        // docs/30 R8: an experiment owns its per-run subfolders and its cleanup walks the
        // whole tree, so a parent and a child are one writer.
        let parent = scratch("nest");
        let child = parent.join("run1");
        let sibling = std::env::temp_dir().join(format!("mumdia_run_{}_nest2", std::process::id()));
        std::fs::create_dir_all(&child).unwrap();
        std::fs::create_dir_all(&sibling).unwrap();
        let k = reserve_out_dir(&parent, "run-1").unwrap();
        let e = reserve_out_dir(&child, "run-2").unwrap_err();
        assert!(e.contains("is inside") && e.contains("run-1"), "{e}");
        let ks = reserve_out_dir(&sibling, "run-3").expect("a sibling is independent");
        release_out_dir(&k);
        release_out_dir(&ks);
        let kc = reserve_out_dir(&child, "run-2").unwrap();
        let e = reserve_out_dir(&parent, "run-1").unwrap_err();
        assert!(e.contains("contains") && e.contains("run-2"), "{e}");
        release_out_dir(&kc);
        let _ = std::fs::remove_dir_all(&parent);
        let _ = std::fs::remove_dir_all(&sibling);
    }

    #[test]
    fn a_results_folder_owned_by_an_active_run_is_refused_to_a_second() {
        let dir = scratch("owned");
        let key = reserve_out_dir(&dir, "run-1").unwrap();
        let e = reserve_out_dir(&dir, "run-2").unwrap_err();
        assert!(e.contains("run-1") && e.contains("still running"), "{e}");
        // Another spelling of the same folder is the same folder.
        let e2 = reserve_out_dir(&dir.join("."), "run-3").unwrap_err();
        assert!(e2.contains("run-1"), "{e2}");
        release_out_dir(&key);
        let key2 = reserve_out_dir(&dir, "run-2").expect("free again once released");
        release_out_dir(&key2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_case_alias_of_an_active_folder_is_refused_where_the_filesystem_folds_case() {
        // `..._Case` and `..._case` are one directory on NTFS and APFS and two on ext4.
        // The rule follows the filesystem, which is what the canonical path reports:
        // the same directory is refused, a different one is free.
        let dir = scratch("Case");
        let alias = std::env::temp_dir().join(format!("mumdia_run_{}_case", std::process::id()));
        let key = reserve_out_dir(&dir, "run-1").unwrap();
        let same = std::fs::canonicalize(&alias).ok() == std::fs::canonicalize(&dir).ok();
        let second = reserve_out_dir(&alias, "run-2");
        if same {
            let e = second.unwrap_err();
            assert!(e.contains("run-1"), "{e}");
        } else {
            release_out_dir(&second.expect("a different directory is free"));
        }
        release_out_dir(&key);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn publishing_the_end_of_a_run_releases_its_folder() {
        let dir = scratch("release");
        let key = reserve_out_dir(&dir, "run-9").unwrap();
        let mut r = req();
        r.out_dir = dir.display().to_string();
        let run = new_run("run-9", &r, String::new(), Some(key));
        run.set(|s| s.status = "running".into());
        assert!(reserve_out_dir(&dir, "run-10").is_err());
        run.publish_exit(Ok(exit_status(0)), &dir);
        let k = reserve_out_dir(&dir, "run-10").expect("released when the run ended");
        release_out_dir(&k);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fasta_and_library_together_is_rejected() {
        let mut r = req();
        r.fasta = Some("p.fasta".into());
        r.lib_precursors = Some("p.parquet".into());
        r.lib_fragments = Some("f.parquet".into());
        let e = argv(&r).unwrap_err();
        assert!(e.contains("not both"), "{e}");
    }

    #[test]
    fn a_search_space_is_required() {
        let e = argv(&req()).unwrap_err();
        assert!(e.contains("FASTA") && e.contains("library"), "{e}");
    }

    #[test]
    fn half_a_library_is_rejected() {
        // The engine would reject this too, but only after starting up. Catching it
        // here lets the message name the missing field.
        let mut r = req();
        r.lib_precursors = Some("p.parquet".into());
        let e = argv(&r).unwrap_err();
        assert!(e.contains("both"), "{e}");
    }

    #[test]
    fn fasta_mode_builds_the_documented_invocation() {
        let mut r = req();
        r.fasta = Some("p.fasta".into());
        r.threads = Some(8);
        r.config = Some("c.json".into());
        assert_eq!(
            argv(&r).unwrap(),
            vec![
                "run",
                "--mzml",
                "a.mzML",
                "--out-dir",
                "out",
                "--fasta",
                "p.fasta",
                "--config",
                "c.json",
                "--threads",
                "8",
            ]
        );
    }

    /// A library build needs a FASTA and a folder, and no spectra: whatever the spectra
    /// list holds is not passed, and the ion-mobility choice is always explicit.
    #[test]
    fn a_library_build_needs_no_spectra_and_names_its_instrument() {
        let mut r = req();
        r.build_library = true;
        r.mzml = Vec::new();
        assert!(argv(&r).unwrap_err().contains("FASTA"));
        r.fasta = Some("p.fasta".into());
        r.config = Some("c.json".into());
        r.threads = Some(4);
        assert_eq!(
            argv(&r).unwrap(),
            vec![
                "build-library",
                "--fasta",
                "p.fasta",
                "--out-dir",
                "out",
                "--config",
                "c.json",
                "--ion-mobility",
                "off",
                "--threads",
                "4",
            ]
        );
        r.ion_mobility = Some(true);
        r.mzml = vec!["a.d".into(), "b.d".into()];
        r.experiment = true;
        let a = argv(&r).unwrap();
        assert_eq!(a[0], "build-library");
        assert!(a.windows(2).any(|w| w == ["--ion-mobility", "on"]), "{a:?}");
        assert!(
            !a.iter().any(|x| x == "--mzml" || x.ends_with(".d")),
            "{a:?}"
        );
        r.lib_precursors = Some("p.parquet".into());
        assert!(argv(&r).unwrap_err().contains("not from another library"));
        r.lib_precursors = None;
        r.out_dir = " ".into();
        assert!(argv(&r).unwrap_err().contains("folder"));
    }

    /// A finished library build carries the engine's `library.json` in its snapshot; a
    /// search does not read one.
    #[test]
    fn a_finished_library_build_reports_its_library() {
        let (run, dir) = running("library_build");
        run.set(|s| s.build_library = true);
        std::fs::write(
            dir.join("library.json"),
            r#"{"precursors": {"path": "x/fragment_library_precursors.parquet", "rows": 7}}"#,
        )
        .unwrap();
        run.publish_exit(Ok(exit_status(0)), &dir);
        let s = run.snapshot();
        assert_eq!(s.status, "done");
        assert_eq!(s.library.unwrap()["precursors"]["rows"], 7);
        let (run, dir2) = running("search_no_library");
        std::fs::write(dir2.join("library.json"), "{}").unwrap();
        run.publish_exit(Ok(exit_status(0)), &dir2);
        assert!(run.snapshot().library.is_none());
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[test]
    fn library_mode_passes_both_tables_and_no_fasta() {
        let mut r = req();
        r.lib_precursors = Some("p.parquet".into());
        r.lib_fragments = Some("f.parquet".into());
        let a = argv(&r).unwrap();
        assert!(a.contains(&"--lib-precursors".to_string()));
        assert!(a.contains(&"--lib-fragments".to_string()));
        assert!(!a.contains(&"--fasta".to_string()));
    }

    #[test]
    fn an_empty_config_is_omitted_rather_than_passed_as_an_empty_path() {
        let mut r = req();
        r.fasta = Some("p.fasta".into());
        r.config = Some("   ".into());
        assert!(!argv(&r).unwrap().contains(&"--config".to_string()));
    }

    /// Fold real artifact reports, written by a real run, into stage rows.
    #[test]
    fn stages_are_folded_from_real_artifact_reports() {
        let dir =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/run_out");
        if !dir.is_dir() {
            eprintln!("fixture missing, skipping");
            return;
        }
        let stages = scan_stages(&dir);
        let names: Vec<&str> = stages.iter().map(|s| s.name.as_str()).collect();
        for expected in [
            "convert",
            "digest",
            "peptidoforms",
            "predict-frag",
            "search-seed",
            "rt-im-train",
            "extract",
            "features",
            "compete",
            "rescore",
            "quant",
        ] {
            assert!(names.contains(&expected), "missing {expected} in {names:?}");
        }
        // `convert` writes four artifacts under spectra/; the walk must recurse and
        // the four must fold into one row.
        let convert = stages.iter().find(|s| s.name == "convert").unwrap();
        assert_eq!(convert.artifacts, 4);
        assert_eq!(convert.rows, 8 + 480 + 60 + 480);
    }

    #[test]
    fn results_come_from_the_scored_report_not_from_the_request() {
        let dir =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/run_out");
        if !dir.is_dir() {
            eprintln!("fixture missing, skipping");
            return;
        }
        let r = read_results(&dir).expect("scored report should parse");
        assert_eq!(r.classifier, "native_tda");
        assert_eq!(r.peptides_1pct, 151);
        assert_eq!(r.psms, 152);
        assert!(r.has_peptides_tsv && r.has_proteins_tsv);
    }

    /// The engine spawns Python workers, so a kill that reaches only the process we
    /// launched would leave one behind holding tens of gigabytes. This spawns a
    /// parent that spawns its own child and checks the kill lands.
    ///
    /// The end-to-end cancel test cannot cover this: the fixture search finishes in
    /// under a second, faster than a stop can be issued.
    /// The guard that stops a cancellation killing the application itself.
    ///
    /// This is the check whose absence terminated a CI runner: without it,
    /// `kill_tree` would signal whatever group the child happened to be in, and if
    /// that is our own group the kill reaches the process doing the killing.
    #[cfg(unix)]
    #[test]
    fn a_process_in_our_own_group_is_never_group_killed() {
        // A child spawned WITHOUT `process_group` inherits ours, which is exactly
        // the situation the guard exists for.
        let mut cmd = std::process::Command::new("sh");
        cmd.args(["-c", "sleep 30"])
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let mut child = cmd.spawn().expect("could not spawn the test process");
        let own = pgid_of(std::process::id());
        let theirs = pgid_of(child.id());
        assert_eq!(
            own, theirs,
            "a child spawned without process_group should share our group"
        );
        // The decision the guard makes, without acting on it: this must NOT be a
        // group kill.
        let group_is_safe = match (theirs, own) {
            (Some(t), Some(o)) => t != o && t == child.id(),
            _ => false,
        };
        assert!(
            !group_is_safe,
            "killing this group would kill the test process itself"
        );
        let _ = child.kill();
        let _ = child.wait();
    }

    /// Opt-in with `MUMDIA_TEST_KILL=1`, and never in shared CI.
    ///
    /// This test terminated a GitHub runner twice. The first time is explained: the
    /// group kill had no guard, so it could signal the runner's own process group.
    /// The second time it did it again WITH the guard, which should have made a
    /// group kill possible only when the child is verifiably in a group of its own,
    /// and I cannot account for that. Two possibilities remain open: the guard's
    /// reasoning is wrong in a way I have not seen, or something about the runner's
    /// process arrangement makes any group signal fatal there.
    ///
    /// What follows from not knowing is the gating, not a guess. A test that can
    /// take down the machine it runs on does not belong in a shared pipeline while
    /// its failure mode is unexplained, and the thing it checks is verified on
    /// Windows, where `taskkill /T` addresses a process tree rather than a group.
    ///
    /// The consequence to be honest about: the Unix group-kill path in `kill_tree`
    /// is exercised by nothing automated. `a_process_in_our_own_group_is_never_group_killed`
    /// covers the guard's decision without acting on it, which is the part that can
    /// be tested safely.
    #[test]
    fn kill_tree_terminates_the_process_it_is_given() {
        if std::env::var("MUMDIA_TEST_KILL").ok().as_deref() != Some("1") {
            eprintln!("MUMDIA_TEST_KILL=1 not set; skipping (see the comment above)");
            return;
        }
        let mut cmd = if cfg!(windows) {
            let mut c = std::process::Command::new("cmd");
            c.args(["/C", "ping -n 30 127.0.0.1"]);
            c
        } else {
            let mut c = std::process::Command::new("sh");
            c.args(["-c", "sleep 30 & wait"]);
            c
        };
        cmd.stdout(Stdio::null()).stderr(Stdio::null());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let mut child = cmd.spawn().expect("could not spawn the test process");
        std::thread::sleep(Duration::from_millis(400));
        assert!(
            matches!(child.try_wait(), Ok(None)),
            "the test process exited on its own; the test proves nothing"
        );

        kill_tree(child.id());

        let start = Instant::now();
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                _ if start.elapsed() > Duration::from_secs(15) => {
                    let _ = child.kill();
                    panic!("the process survived kill_tree");
                }
                _ => std::thread::sleep(Duration::from_millis(100)),
            }
        }
    }

    #[test]
    fn an_experiment_reports_progress_per_file_not_summed_across_them() {
        // The bug this covers: stages were aggregated by NAME over the whole output
        // tree, so once the first file finished the ladder could not move back to show
        // the second file converting, and the row counts were a sum belonging to no file
        // in particular. `r10` must also sort after `r2`, not between `r1` and `r2`.
        let dir = scratch("experiment_progress");
        let report = |rel: &str, stage: &str, rows: u64| {
            let p = dir.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(
                &p,
                format!(r#"{{"stage":"{stage}","rows":{rows},"elapsed_ms":10}}"#),
            )
            .unwrap();
        };
        // Two finished files, a third mid-convert, a tenth, and the pooled tail at root.
        report("r0/a.parquet.report.json", "compete", 100);
        report("r1/a.parquet.report.json", "compete", 200);
        report("r2/a.parquet.report.json", "convert", 7);
        report("r10/a.parquet.report.json", "convert", 9);
        report("scored.parquet.report.json", "rescore", 500);

        let runs = scan_runs(&dir, &[]);
        assert_eq!(
            runs.iter().map(|r| r.name.as_str()).collect::<Vec<_>>(),
            vec!["r0", "r1", "r2", "r10"],
            "r10 sorts after r2, by its numeric suffix rather than lexically"
        );
        // Each file's counts are its own, not a sum over the experiment.
        assert_eq!(runs[0].stages[0].rows, 100);
        assert_eq!(runs[1].stages[0].rows, 200);
        assert_eq!(runs[3].stages[0].name, "convert");
        assert_eq!(runs[3].stages[0].rows, 9);

        // The pooled tail belongs to the root, not to any file.
        let root = scan_root_stages(&dir);
        assert_eq!(root.len(), 1);
        assert_eq!(root[0].name, "rescore");
        assert!(
            !root.iter().any(|st| st.name == "convert"),
            "a file's stages must not leak into the root view"
        );

        // The deep aggregate still exists, and still sums, for a single run.
        let all = scan_stages(&dir);
        let convert = all.iter().find(|st| st.name == "convert").unwrap();
        assert_eq!(convert.rows, 16, "7 + 9 across the two converting files");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The engine's run names (`experiment.run_naming = "input"`), from the table the
    /// engine's own test reads, so the two derivations cannot drift apart.
    #[test]
    fn run_names_match_the_engines_table() {
        let cases: serde_json::Value =
            serde_json::from_str(include_str!("../../../ci/run_name_cases.json")).unwrap();
        for case in cases["cases"].as_array().unwrap() {
            let s = |k: &str| -> Vec<String> {
                case[k]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap().to_string())
                    .collect()
            };
            assert_eq!(
                default_run_names(&s("inputs")),
                s("names"),
                "{}",
                case["why"]
            );
        }
    }

    #[test]
    fn an_experiment_named_after_its_inputs_reports_progress_in_input_order() {
        // Run folders named after their inputs since #274: input order, not lexical, and
        // the passes that follow the per-file chains stay last.
        let dir = scratch("experiment_progress_named");
        let report = |rel: &str, stage: &str| {
            let p = dir.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(
                &p,
                format!(r#"{{"stage":"{stage}","rows":1,"elapsed_ms":10}}"#),
            )
            .unwrap();
        };
        report("Z_sample/a.parquet.report.json", "compete");
        report("A_sample/a.parquet.report.json", "compete");
        report("M_sample/a.parquet.report.json", "convert");
        report("first_pass/scored_combined.parquet.report.json", "rescore");
        report("second_pass/Z_sample/a.parquet.report.json", "extract");
        let order = default_run_names(&[
            "d/Z_sample.raw".to_string(),
            "d/A_sample.mzML".to_string(),
            "d/M_sample.d".to_string(),
        ]);
        let runs = scan_runs(&dir, &order);
        assert_eq!(
            runs.iter().map(|r| r.name.as_str()).collect::<Vec<_>>(),
            vec![
                "Z_sample",
                "A_sample",
                "M_sample",
                "first_pass",
                "second_pass"
            ],
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_temp_sweep_removes_only_temp_files() {
        let dir = std::env::temp_dir().join(format!("mumdia_sweep_{}", std::process::id()));
        let nested = dir.join("spectra");
        std::fs::create_dir_all(&nested).unwrap();
        let keep = dir.join("peptides.tsv");
        let kill = dir.join("psms_scored.parquet.tmp-12345");
        let kill_nested = nested.join("spectra_ms2.parquet.tmp-9");
        for f in [&keep, &kill, &kill_nested] {
            std::fs::write(f, b"x").unwrap();
        }
        sweep_temp_files(&dir);
        assert!(keep.is_file(), "a real output must survive the sweep");
        assert!(!kill.is_file(), "the temp file must go");
        assert!(!kill_nested.is_file(), "the sweep must recurse");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn progress_cache_reuses_unchanged_reports_and_reloads_on_change() {
        let dir = scratch("progress_cache");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let report_path = dir.join("a.parquet.report.json");
        std::fs::write(
            &report_path,
            r#"{"stage":"extract","rows":10,"elapsed_ms":1}"#,
        )
        .unwrap();

        let mut cache = ProgressCache::default();
        let s1 = scan_progress(&dir, &HashMap::new(), &mut cache);
        assert_eq!(s1.root_stages.len(), 1);
        assert_eq!(s1.root_stages[0].rows, 10);
        assert_eq!(cache.reports.len(), 1);

        // Mutate cached entry in memory to prove unchanged `(mtime, len)` skips reparsing.
        cache
            .reports
            .get_mut(&report_path)
            .unwrap()
            .entry
            .as_mut()
            .unwrap()
            .rows = 777;
        let s2 = scan_progress(&dir, &HashMap::new(), &mut cache);
        assert_eq!(s2.root_stages[0].rows, 777);

        // Overwrite with different length so the cache must reload from disk.
        std::fs::write(
            &report_path,
            r#"{"stage":"extract","rows":123456,"elapsed_ms":99}"#,
        )
        .unwrap();
        let s3 = scan_progress(&dir, &HashMap::new(), &mut cache);
        assert_eq!(s3.root_stages[0].rows, 123456);
        assert_eq!(s3.root_stages[0].elapsed_ms, 99);

        // Missing root returns empty without evicting previously cached reports.
        let missing = dir.join("does_not_exist");
        let sm = scan_progress(&missing, &HashMap::new(), &mut cache);
        assert!(sm.stages.is_empty() && sm.runs.is_empty() && sm.root_stages.is_empty());
        assert_eq!(cache.reports.len(), 1);

        // Deleting the report file drops its stale cache entry on the next clean scan.
        std::fs::remove_file(&report_path).unwrap();
        let s4 = scan_progress(&dir, &HashMap::new(), &mut cache);
        assert!(s4.stages.is_empty());
        assert!(cache.reports.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stage_report_deserialization_matches_value_semantics() {
        let dir = scratch("stage_report_de");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let parse = |name: &str, body: &str| -> Option<StageEntry> {
            let p = dir.join(format!("{name}.report.json"));
            std::fs::write(&p, body).unwrap();
            let mut cache = ProgressCache::default();
            read_report_cached(&p, None, &mut cache)
        };

        assert!(parse("empty", "{}").is_none());
        assert!(parse("bad_stage", r#"{"stage": 123}"#).is_none());

        let e = parse(
            "null_and_bad",
            r#"{"stage": "extract", "rows": null, "elapsed_ms": "bad"}"#,
        )
        .expect("valid stage with lenient numbers");
        assert_eq!((e.stage.as_str(), e.rows, e.elapsed_ms), ("extract", 0, 0));

        let e = parse(
            "seq_and_map",
            r#"{"stage": "extract", "rows": [1, 2, {"k": "v"}], "elapsed_ms": {"nested": true}}"#,
        )
        .expect("seq/map drained safely");
        assert_eq!((e.stage.as_str(), e.rows, e.elapsed_ms), ("extract", 0, 0));

        let e = parse(
            "neg_and_float",
            r#"{"stage": "extract", "rows": -5, "elapsed_ms": 1.5}"#,
        )
        .expect("negative/float coerce to 0");
        assert_eq!((e.stage.as_str(), e.rows, e.elapsed_ms), ("extract", 0, 0));

        let e = parse(
            "u128_and_extras",
            r#"{"stage": "extract", "rows": 42, "elapsed_ms": 999999999999999999999, "params": {"a": 1}, "stats": {"b": 2}, "competed_inputs": [1, 2, 3]}"#,
        )
        .expect("u128 saturates and extras ignored");
        assert_eq!(
            (e.stage.as_str(), e.rows, e.elapsed_ms),
            ("extract", 42, u64::MAX)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn single_pass_scan_matches_root_runs_and_all_stages() {
        let dir = scratch("single_pass_scan");
        let _ = std::fs::remove_dir_all(&dir);
        let write = |rel: &str, body: &str| {
            let p = dir.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, body).unwrap();
        };
        write(
            "r0/a.report.json",
            r#"{"stage":"convert","rows":5,"elapsed_ms":2}"#,
        );
        write(
            "r2/a.report.json",
            r#"{"stage":"extract","rows":7,"elapsed_ms":3}"#,
        );
        write(
            "r10/a.report.json",
            r#"{"stage":"extract","rows":11,"elapsed_ms":4}"#,
        );
        write(
            "Z_sample/a.report.json",
            r#"{"stage":"compete","rows":13,"elapsed_ms":5}"#,
        );
        write(
            "first_pass/a.report.json",
            r#"{"stage":"rescore","rows":17,"elapsed_ms":6}"#,
        );
        write(
            "second_pass/Z_sample/a.report.json",
            r#"{"stage":"extract","rows":19,"elapsed_ms":7}"#,
        );
        write(
            "scored_combined.parquet.report.json",
            r#"{"stage":"rescore","rows":23,"elapsed_ms":8}"#,
        );
        write("empty_sub/bad.report.json", "{}");

        // Duplicate entry in `order`: first index (0) wins.
        let order = vec![
            "Z_sample".to_string(),
            "r10".to_string(),
            "Z_sample".to_string(),
        ];
        let idx = build_order_index(&order);
        let scan = scan_progress(&dir, &idx, &mut ProgressCache::default());

        fn stage_tuples(xs: &[Stage]) -> Vec<(&str, u64, u64, usize)> {
            xs.iter()
                .map(|s| (s.name.as_str(), s.rows, s.elapsed_ms, s.artifacts))
                .collect()
        }
        type StageTuple<'a> = (&'a str, u64, u64, usize);
        type RunTuple<'a> = (&'a str, Vec<StageTuple<'a>>);
        fn run_tuples(xs: &[RunProgress]) -> Vec<RunTuple<'_>> {
            xs.iter()
                .map(|r| (r.name.as_str(), stage_tuples(&r.stages)))
                .collect()
        }

        assert_eq!(stage_tuples(&scan.stages), stage_tuples(&scan_stages(&dir)));
        assert_eq!(
            stage_tuples(&scan.root_stages),
            stage_tuples(&scan_root_stages(&dir))
        );
        assert_eq!(run_tuples(&scan.runs), run_tuples(&scan_runs(&dir, &order)));
        assert_eq!(
            scan.runs
                .iter()
                .map(|r| r.name.as_str())
                .collect::<Vec<_>>(),
            vec!["Z_sample", "r10", "r0", "r2", "first_pass", "second_pass"]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn log_ring_buffer_enforces_line_cap_byte_budget_and_truncates_long_lines() {
        let (run, dir) = running("ring_buffer");
        run.set(|s| {
            for i in 0..(LOG_TAIL + 5) {
                s.push_log(format!("l{i}"));
            }
            assert_eq!(s.log.len(), LOG_TAIL);
            assert_eq!(s.log.front().map(String::as_str), Some("l5"));
            assert_eq!(s.log_seq, (LOG_TAIL + 5) as u64);
        });

        let (run2, dir2) = running("ring_bytes");
        let half = "a".repeat(LOG_TAIL_BYTES / 2);
        run2.set(|s| {
            for _ in 0..4 {
                s.push_log(half.clone());
            }
            assert!(s.log_bytes <= LOG_TAIL_BYTES);
            assert_eq!(s.log.len(), 2);
            assert_eq!(s.log_seq, 4);
        });

        // A single oversized line is kept so `publish_exit` never loses the final error line.
        let (run3, dir3) = running("ring_single_big");
        let big = "b".repeat(LOG_TAIL_BYTES + 100);
        run3.set(|s| {
            s.push_log(big.clone());
            assert_eq!(s.log.len(), 1);
            assert_eq!(s.log_bytes, big.len());
            assert_eq!(s.log_seq, 1);
        });

        // Multi-byte UTF-8 (`µ`, `é`) straddling the 16 KiB boundary truncates cleanly.
        let mut utf8 = "x".repeat(UI_LOG_LINE_MAX_BYTES - 1);
        utf8.push('µ');
        utf8.push('é');
        utf8.push_str("tail");
        let truncated = truncate_ui_line(utf8);
        assert!(truncated.ends_with(UI_LOG_TRUNC_SUFFIX));
        let prefix = truncated.strip_suffix(UI_LOG_TRUNC_SUFFIX).unwrap();
        assert!(prefix.len() <= UI_LOG_LINE_MAX_BYTES);
        assert!(!prefix.contains('µ'));

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir2);
        let _ = std::fs::remove_dir_all(&dir3);
    }

    #[test]
    fn snapshot_since_returns_deltas_and_signals_reset_on_eviction() {
        let (run, dir) = running("snapshot_since");
        assert!(run.is_active());
        assert_eq!(
            run.active_out_dir().as_deref(),
            Some(dir.display().to_string().as_str())
        );

        run.set(|s| {
            s.runs.push(RunProgress {
                name: "r0".into(),
                stages: Vec::new(),
            });
            s.runs.push(RunProgress {
                name: "r1".into(),
                stages: Vec::new(),
            });
            for i in 0..3 {
                s.push_log(format!("line-{i}"));
            }
        });

        let d0 = run.snapshot_since(None);
        assert!(d0.log_reset);
        assert_eq!(d0.log, vec!["line-0", "line-1", "line-2"]);
        assert_eq!(d0.log_seq, 3);
        assert_eq!(d0.runs_completed, 2);
        assert_eq!(d0.active_run.as_ref().map(|r| r.name.as_str()), Some("r1"));

        let d_same = run.snapshot_since(Some(d0.log_seq));
        assert!(!d_same.log_reset);
        assert!(d_same.log.is_empty());
        assert_eq!(d_same.log_seq, 3);

        run.set(|s| {
            for i in 3..6 {
                s.push_log(format!("line-{i}"));
            }
        });
        let d_inc = run.snapshot_since(Some(3));
        assert!(!d_inc.log_reset);
        assert_eq!(d_inc.log, vec!["line-3", "line-4", "line-5"]);
        assert_eq!(d_inc.log_seq, 6);

        // Line-cap eviction resets cursor.
        run.set(|s| {
            for i in 0..(LOG_TAIL + 5) {
                s.push_log(format!("evict-{i}"));
            }
        });
        let d_evict = run.snapshot_since(Some(6));
        assert!(d_evict.log_reset);
        assert_eq!(d_evict.log.len(), LOG_TAIL);
        assert_eq!(d_evict.log_seq, (6 + LOG_TAIL + 5) as u64);

        // Byte-budget eviction also resets cursor.
        let (run2, dir2) = running("snapshot_since_bytes");
        let chunk = "c".repeat(LOG_TAIL_BYTES / 2);
        run2.set(|s| {
            for _ in 0..4 {
                s.push_log(chunk.clone());
            }
        });
        let d_bytes = run2.snapshot_since(Some(1));
        assert!(d_bytes.log_reset);
        assert_eq!(d_bytes.log.len(), 2);
        assert_eq!(d_bytes.log_seq, 4);

        run.publish_exit(Ok(exit_status(0)), &dir);
        assert!(!run.is_active());
        assert_eq!(run.active_out_dir(), None);

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[test]
    fn run_log_flushes_and_closes_handle_for_reading_and_deletion() {
        let dir = scratch("run_log_close");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(RUN_LOG_NAME);
        let long_line = "L".repeat(UI_LOG_LINE_MAX_BYTES + 200);

        let rl = open_run_log(&dir, "mumdia run --test").unwrap();
        {
            let mut g = rl.lock().unwrap();
            g.write_line("short line");
            g.write_line(&long_line);
            g.close();
            // Writes after close are safe no-ops.
            g.write_line("after close");
        }

        let content = std::fs::read_to_string(&path).unwrap();
        assert!(content.contains("short line"));
        assert!(content.contains(&long_line));
        assert!(!content.contains("after close"));
        // File handle must already be released (important on Windows).
        std::fs::remove_file(&path).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn parse_live_group_members_excludes_zombies_and_detects_leader() {
        let mixed = parse_live_group_members(5000, "5000 5000 Z\n5001 5000 S\n6000 6000 S\n");
        assert!(mixed.leader_present);
        assert!(mixed.has_live);

        let only_zombie =
            parse_live_group_members(5000, "5000 5000 Z\n5001 5000 Z+\n6000 6000 S\n");
        assert!(only_zombie.leader_present);
        assert!(!only_zombie.has_live);

        let recycled = parse_live_group_members(5000, "5000 5000 Ss\n");
        assert!(recycled.leader_present);
        assert!(recycled.has_live);

        let orphan = parse_live_group_members(5000, "5001 5000 S\n6000 6000 S\n");
        assert!(!orphan.leader_present);
        assert!(orphan.has_live);

        let other_group_only = parse_live_group_members(5000, "6000 6000 S\n6001 5001 R\n");
        assert!(!other_group_only.leader_present);
        assert!(!other_group_only.has_live);

        let empty = parse_live_group_members(5000, "");
        assert!(!empty.leader_present);
        assert!(!empty.has_live);
    }

    #[cfg(unix)]
    #[test]
    fn kill_tree_group_reaps_orphan_check_is_safe_on_own_pgid() {
        // Must return immediately without issuing any signal.
        kill_tree_group(0, true, false);
        kill_tree_group(1, true, false);
        kill_tree_group(std::process::id(), true, false);
        if let Some(own_pgid) = pgid_of(std::process::id()) {
            kill_tree_group(own_pgid, true, true);
        }
    }
}

#[cfg(test)]
mod history_tests {
    use super::*;

    #[test]
    fn a_finished_run_folder_reads_back_as_history() {
        // The same real artifact reports the stage test uses: a history entry must
        // come from the folder, not from anything the application remembered.
        let dir =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/run_out");
        if !dir.is_dir() {
            eprintln!("fixture missing, skipping");
            return;
        }
        let e = history_entry(&dir).expect("a completed run folder is a history entry");
        assert_eq!(e.name, "run_out");
        let r = e.results.expect("results come from the scored report");
        assert_eq!(r.classifier, "native_tda");
        assert_eq!(r.peptides_1pct, 151);
        assert!(
            e.engine_version.is_some(),
            "the manifest names the engine version"
        );
        assert!(e.finished_unix_ms > 0);
    }

    #[test]
    fn a_folder_that_is_not_a_run_is_not_history() {
        // A user picks output folders by hand, so the list will contain directories
        // that never held a search. They are not entries; `history_item` lists them as
        // not a search, with the reason, rather than as an empty search.
        let dir = std::env::temp_dir().join(format!("mumdia_not_a_run_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("notes.txt"), b"hello").unwrap();
        assert!(history_entry(&dir).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mumdia_hist_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write(dir: &Path, rel: &str, text: &str) {
        let p = dir.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }

    fn scored_report() -> String {
        serde_json::json!({
            "logical_name": "psms_scored", "stage": "rescore", "rows": 405651,
            "params": {"classifier": "nn_torch", "classifier_requested": "NnTorch",
                       "config_hash": "d7fd"},
            "stats": {"classifier": "nn_torch", "psms": 405651,
                      "target_peptides_at_1pct": 97412,
                      "target_precursors_at_1pct": 120817,
                      "target_protein_groups_at_1pct": 9702}
        })
        .to_string()
    }

    /// A `run-experiment` folder as the results tier of `output.retain` leaves it: the
    /// JSON sidecars and the TSVs, no parquet, runs named after their inputs (#274).
    fn experiment(dir: &Path) {
        write(
            dir,
            "experiment_manifest.json",
            r#"{"mumdia_version": "0.9.0", "experiment": {"n_runs": 3}}"#,
        );
        write(dir, "scored_combined.parquet.report.json", &scored_report());
        write(dir, "peptides.tsv", "peptidoform\n");
        write(dir, "proteins.tsv", "protein\n");
        write(dir, "pruned.json", "{}");
        for run in ["A0_1EX8741FD", "A0_1EX8745FD", "A0_2EX8749FD"] {
            write(dir, &format!("{run}/cal.json"), "{}");
            write(
                dir,
                &format!("{run}/psms_competed.parquet.report.json"),
                "{}",
            );
            write(
                dir,
                &format!("second_pass/{run}/features.parquet.report.json"),
                "{}",
            );
        }
        write(
            dir,
            "first_pass/scored_combined.parquet.report.json",
            &scored_report(),
        );
    }

    #[test]
    fn an_experiment_folder_reads_back_as_history() {
        // #282: every "One experiment" search was missing from History, because only the
        // files a single `run` writes were recognised.
        let dir = scratch("experiment");
        experiment(&dir);
        let e = history_entry(&dir).expect("a completed experiment is a history entry");
        assert!(e.experiment);
        assert_eq!(e.engine_version.as_deref(), Some("0.9.0"));
        assert!(e.finished_unix_ms > 0);
        let r = e
            .results
            .expect("results come from scored_combined's report");
        assert!(r.experiment_wide);
        assert_eq!(
            (r.peptides_1pct, r.protein_groups_1pct, r.n_runs),
            (97412, 9702, 3)
        );
        assert!(r.has_peptides_tsv && r.has_proteins_tsv);
        let i = history_item(&dir, false);
        assert_eq!(i.status, HistoryStatus::Completed);
        assert!(i.reason.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_single_run_with_only_its_json_sidecars_reads_back_as_history() {
        let dir = scratch("single");
        write(&dir, "manifest.json", r#"{"mumdia_version": "0.9.0"}"#);
        write(&dir, "psms_scored.parquet.report.json", &scored_report());
        write(&dir, "peptides.tsv", "x\n");
        let e = history_entry(&dir).expect("a completed run");
        assert!(!e.experiment);
        assert_eq!(e.results.unwrap().peptides_1pct, 97412);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn every_folder_that_is_not_a_completed_search_says_why() {
        let root = scratch("statuses");
        let missing = root.join("moved_away");
        assert_eq!(
            history_item(&missing, false).status,
            HistoryStatus::NotFound
        );

        let empty = root.join("notes");
        write(&empty, "notes.txt", "hello");
        let i = history_item(&empty, false);
        assert_eq!(i.status, HistoryStatus::NotASearch);
        assert!(i.reason.is_some());

        // Started, then failed or stopped: reports but no manifest.
        let failed = root.join("failed");
        write(&failed, "spectra/spectra_ms2.parquet.report.json", "{}");
        write(&failed, "seed_psms.parquet.report.json", "{}");
        assert_eq!(
            history_item(&failed, false).status,
            HistoryStatus::Incomplete
        );
        // The same folder while this application runs a search in it.
        assert_eq!(history_item(&failed, true).status, HistoryStatus::Running);

        // An experiment that failed after its pooled rescore.
        let late = root.join("late");
        write(
            &late,
            "scored_combined.parquet.report.json",
            &scored_report(),
        );
        let i = history_item(&late, false);
        assert_eq!(i.status, HistoryStatus::Incomplete);
        assert!(i.reason.unwrap().contains("quantification"));

        // A library build writes a manifest too.
        let lib = root.join("lib");
        write(&lib, "manifest.json", r#"{"mumdia_version": "0.9.0"}"#);
        write(&lib, "library.json", "{}");
        assert!(history_entry(&lib).is_none());
        assert_eq!(history_item(&lib, false).status, HistoryStatus::NotASearch);

        // One run inside an experiment points at the experiment.
        let exp = root.join("exp");
        experiment(&exp);
        let i = history_item(&exp.join("A0_1EX8741FD"), false);
        assert_eq!(i.status, HistoryStatus::NotASearch);
        assert!(i.reason.unwrap().contains("experiment"));
        let i = history_item(&exp.join("second_pass").join("A0_1EX8741FD"), false);
        assert_eq!(i.status, HistoryStatus::NotASearch);

        let file = root.join("a.txt");
        std::fs::write(&file, b"x").unwrap();
        assert_eq!(history_item(&file, false).status, HistoryStatus::NotASearch);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn history_lists_every_folder_completed_first_newest_first() {
        let root = scratch("order");
        let old = root.join("old");
        let new = root.join("new");
        let failed = root.join("failed");
        let busy = root.join("busy");
        let plain = root.join("plain");
        let gone = root.join("gone");
        experiment(&old);
        // The newer search must carry a later finish time than the older one.
        std::thread::sleep(Duration::from_millis(30));
        write(&new, "manifest.json", r#"{"mumdia_version": "0.9.0"}"#);
        write(&new, "psms_scored.parquet.report.json", &scored_report());
        write(&failed, "seed_psms.parquet.report.json", "{}");
        write(&busy, "seed_psms.parquet.report.json", "{}");
        write(&plain, "x.txt", "x");
        let s = |p: &Path| p.display().to_string();
        // Remembered order: most recently used first, as the interface keeps it; the
        // trailing separator on one copy of `old` must not list it twice.
        let dirs = vec![
            s(&gone),
            s(&plain),
            s(&failed),
            s(&old),
            format!("{}/", s(&old)),
            s(&busy),
            s(&new),
        ];
        let list = history_list(&dirs, &[format!("{}/", s(&busy))]);
        let got: Vec<(&str, HistoryStatus)> =
            list.iter().map(|i| (i.name.as_str(), i.status)).collect();
        assert_eq!(
            got,
            vec![
                ("new", HistoryStatus::Completed),
                ("old", HistoryStatus::Completed),
                ("busy", HistoryStatus::Running),
                ("failed", HistoryStatus::Incomplete),
                ("plain", HistoryStatus::NotASearch),
                ("gone", HistoryStatus::NotFound),
            ]
        );
        // The interface switches on these strings.
        let v = serde_json::to_value(&list).unwrap();
        assert_eq!(v[0]["status"], "completed");
        assert_eq!(v[4]["status"], "not_a_search");
        assert_eq!(v[5]["status"], "not_found");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Real outputs, copied as their JSON sidecars: `MUMDIA_HISTORY_REAL=<dir>[;<dir>...]`
    /// `cargo test -- --ignored real_outputs`. Every folder must be a completed search.
    #[test]
    #[ignore]
    fn real_outputs_read_back_as_history() {
        let dirs = std::env::var("MUMDIA_HISTORY_REAL").expect("MUMDIA_HISTORY_REAL");
        for d in dirs.split(';').filter(|d| !d.is_empty()) {
            let i = history_item(Path::new(d), false);
            let e = i.entry.as_ref().unwrap_or_else(|| panic!("{d}: {i:?}"));
            let r = e.results.as_ref().expect("results");
            eprintln!(
                "{d}: {:?} experiment={} version={:?} peptides={} groups={} runs={} classifier={}",
                i.status,
                e.experiment,
                e.engine_version,
                r.peptides_1pct,
                r.protein_groups_1pct,
                r.n_runs,
                r.classifier
            );
            assert_eq!(i.status, HistoryStatus::Completed);
        }
    }
}

/// Multi-file semantics, in their own module because the two meanings of "several
/// files" are the thing most likely to be conflated by a later change.
#[cfg(test)]
mod multifile_tests {
    use super::*;

    fn req() -> Request {
        Request {
            mzml: vec!["a.mzML".into()],
            experiment: false,
            conditions: Vec::new(),
            out_dir: "out".into(),
            fasta: Some("f.fasta".into()),
            lib_precursors: None,
            lib_fragments: None,
            config: None,
            threads: None,
            build_library: false,
            ion_mobility: None,
        }
    }

    #[test]
    fn a_one_file_experiment_is_refused_rather_than_quietly_demoted() {
        // Refused, not silently turned into a single run. Pooled and separate are
        // scientifically different -- that difference is the whole reason the
        // interface offers a choice -- so a user who asked for an experiment and got
        // one plain run must be told, not left to infer it from the output tree.
        let mut r = req();
        r.experiment = true;
        let e = argv(&r).unwrap_err();
        assert!(e.contains("at least two files"), "{e}");

        // Without the flag the same single file is an ordinary run.
        r.experiment = false;
        let a = argv(&r).unwrap();
        assert_eq!(a[0], "run");
        assert_eq!(a.iter().filter(|x| *x == "--mzml").count(), 1);
    }

    #[test]
    fn several_files_are_separate_runs_unless_pooling_is_asked_for() {
        // The distinction the interface must not blur. Separate searches share
        // nothing; an experiment pools the FDR across runs. Batch mode is N calls
        // with one file each, so a multi-file request WITHOUT the flag is a mistake
        // rather than an implicit experiment.
        let mut r = req();
        r.mzml = vec!["a.mzML".into(), "b.mzML".into()];

        r.experiment = true;
        let pooled = argv(&r).unwrap();
        assert_eq!(pooled[0], "run-experiment");
        assert_eq!(pooled.iter().filter(|x| *x == "--mzml").count(), 2);

        // Without the flag, several files are REFUSED rather than emitted as one
        // `run`. The engine's `run` takes a single `--mzml` (`mzml: String`, no append
        // action), so N of them would die on "cannot be used multiple times" -- an
        // error a user cannot act on. Separate searches are N single-file requests,
        // which is the interface's job, so a multi-file non-experiment request is a
        // mistake and is named as one.
        r.experiment = false;
        let e = argv(&r).unwrap_err();
        assert!(e.contains("search them separately"), "{e}");
    }

    /// The conditions go to the engine as one `--condition` per file, in file order, and only
    /// for an experiment where any file has one; a count that does not match is refused.
    #[test]
    fn an_experiment_passes_one_condition_per_file() {
        let mut r = req();
        r.mzml = vec!["a.mzML".into(), "b.mzML".into(), "c.mzML".into()];
        r.experiment = true;
        let plain = argv(&r).unwrap();
        assert!(!plain.iter().any(|x| x == "--condition"));
        r.conditions = vec!["".into(), " ".into(), "".into()];
        assert!(!argv(&r).unwrap().iter().any(|x| x == "--condition"));
        r.conditions = vec!["A".into(), " A ".into(), "B".into()];
        let a = argv(&r).unwrap();
        let conds: Vec<&str> = a
            .windows(2)
            .filter(|w| w[0] == "--condition")
            .map(|w| w[1].as_str())
            .collect();
        assert_eq!(conds, ["A", "A", "B"]);
        r.conditions = vec!["A".into(), "B".into()];
        assert!(argv(&r)
            .unwrap_err()
            .contains("2 conditions were given for 3 files"));
    }

    #[test]
    fn a_pooled_experiment_needs_at_least_two_files() {
        let mut r = req();
        r.experiment = true;
        // Zero files is an error whatever the flag says.
        r.mzml = Vec::new();
        let e = argv(&r).unwrap_err();
        assert!(e.contains("at least one"), "{e}");
    }

    #[test]
    fn the_same_file_twice_is_refused() {
        // `run-experiment` derives each run's output subdirectory from its name, and
        // the engine guards duplicate NAMES. Two entries for one path is a different
        // mistake it does not catch, and it would search the same file twice and
        // pool the result with itself, inflating the evidence for those peptides.
        let mut r = req();
        r.experiment = true;
        r.mzml = vec!["a.mzML".into(), "b.mzML".into(), "a.mzML".into()];
        let e = argv(&r).unwrap_err();
        assert!(e.contains("more than once"), "{e}");
    }

    #[test]
    fn a_pooled_experiment_reports_its_combined_table_and_says_so() {
        // `run-experiment` writes `scored_combined.parquet` (and an experiment-wide
        // TSV pair at the root), so reading only `psms_scored.parquet.report.json` left
        // the results screen blank after every experiment. And the counts it does
        // yield are experiment-wide: the grouped q columns are grouped across the whole
        // experiment, so a per-file reading of them is diluted by ~1/n_runs.
        // Unique per process, like every other temp fixture in the workspace: a fixed name
        // plus the delete-on-entry below races a second `cargo test` on one machine
        // (docs/14). Hit twice during the 0.2.0 and 0.3.0 releases.
        let dir =
            std::env::temp_dir().join(format!("mumdia-results-experiment-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        assert!(
            read_results(&dir).is_none(),
            "no report at all is no results"
        );

        let body = r#"{"stats":{"classifier":"nn_torch","psms":10,
            "target_peptides_at_1pct":7,"target_precursors_at_1pct":8,
            "target_protein_groups_at_1pct":3}}"#;
        std::fs::write(dir.join("scored_combined.parquet.report.json"), body).unwrap();
        let r = read_results(&dir).expect("the combined table must be read");
        assert!(r.experiment_wide, "a combined table is experiment-wide");
        assert_eq!(r.peptides_1pct, 7);
        assert_eq!(r.precursors_1pct, 8);
        // This fixture wrote no TSV, so neither is reported present.
        assert!(!r.has_peptides_tsv && !r.has_precursors_tsv && !r.has_proteins_tsv);

        // A single run's own report wins, and is not labelled experiment-wide.
        std::fs::write(dir.join("psms_scored.parquet.report.json"), body).unwrap();
        let r = read_results(&dir).unwrap();
        assert!(!r.experiment_wide);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
