//! Work the orchestrators do before their first stage: hashing the inputs for the
//! manifest off the critical path.
//!
//! `run` and `run-experiment` record a blake3 hash of every input file (docs/29 #15).
//! The hash used to be taken serially, one input after another, before the first stage
//! started. On a large experiment that is minutes of wall time with nothing else running:
//! `blake3_file` is a single-threaded sequential read, and seven mzML files plus a ~30 GB
//! fragment table at the array's cold read rate is about four minutes for the fragments
//! alone (perf survey critic item 4). [`InputHashes`] takes the same hashes on one
//! background thread while the pipeline starts, and the orchestrator joins it only when it
//! writes the manifest, so the recorded values are the ones the serial loop produced.
//!
//! [`PreStageTimer`] measures the rest of that stretch: from process start and from the
//! orchestrator's entry to its first stage, split into the steps in between (interpreter
//! discovery, preflight, provenance). It writes one log line and changes nothing else
//! (perf survey P0 and critic item 15).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::Result;
use mumdia_core::manifest::Manifest;
use tracing::{info, warn};

/// One hashed input: its manifest role, its path, and `(bytes, blake3)` or why not.
struct Hashed {
    role: String,
    path: String,
    result: Result<(u64, String)>,
}

/// `(bytes, blake3)` of a directory input, the timsTOF `.d` that the native reader takes:
/// the blake3 of one `<name>\t<blake3>\n` line per regular file directly inside it, in name
/// order, and their summed size. One level, as the acquisition files sit there.
fn hash_dir(path: &str, cancel: &AtomicBool) -> Result<Option<(u64, String)>> {
    let mut files: Vec<(String, std::path::PathBuf)> = std::fs::read_dir(path)?
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
        .collect();
    files.sort();
    let (mut bytes, mut listing) = (0u64, String::new());
    for (name, p) in files {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let p = p.to_string_lossy();
        bytes += std::fs::metadata(p.as_ref())?.len();
        let Some(digest) = mumdia_io::hash::blake3_file_cancellable(&p, cancel)? else {
            return Ok(None);
        };
        listing.push_str(&format!("{name}\t{digest}\n"));
    }
    Ok(Some((bytes, mumdia_io::hash::blake3_str(&listing))))
}

/// Which inputs the hash thread has read so far, so a caller can wait for one before it
/// deletes it (`convert.keep_converted_mzml = false`, [`crate::raw::discard_converted`]).
#[derive(Default)]
pub struct HashProgress {
    state: Mutex<(BTreeSet<String>, bool)>,
    changed: Condvar,
}

impl HashProgress {
    fn mark(&self, path: &str) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.0.insert(path.to_string());
        self.changed.notify_all();
    }

    fn finish(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.1 = true;
        self.changed.notify_all();
    }

    /// Block until `path` has been hashed, or the thread has finished.
    pub fn wait_for(&self, path: &str) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !g.1 && !g.0.contains(path) {
            g = self.changed.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Marks the thread finished however it ends, a panic included.
struct FinishOnDrop(Arc<HashProgress>);
impl Drop for FinishOnDrop {
    fn drop(&mut self) {
        self.0.finish();
    }
}

/// Whether an input is a spectra/mzML input that should be hashed ahead of multi-GB
/// spectral libraries so `raw::discard_converted` (`HashProgress::wait_for`) never blocks
/// behind a 30 GB `lib_fragments` hash and so mzML reads stay page-cache warm with `convert`.
fn is_mzml_input(role: &str, path: &str) -> bool {
    role == "mzml" || role.starts_with("mzml[") || path.to_ascii_lowercase().ends_with(".mzml")
}

/// Stable partition placing all spectra/mzML inputs first while preserving relative order
/// within each group. `Manifest::inputs` is a `BTreeMap` keyed by role, so hashing order
/// does not change a byte of the manifest.
fn prioritize_mzml(inputs: Vec<(String, String)>) -> Vec<(String, String)> {
    let (mut mzmls, rest): (Vec<_>, Vec<_>) = inputs
        .into_iter()
        .partition(|(role, path)| is_mzml_input(role, path));
    mzmls.extend(rest);
    mzmls
}

fn hash_all(
    what: &str,
    inputs: Vec<(String, String)>,
    progress: &HashProgress,
    cancel: &AtomicBool,
) -> Vec<Hashed> {
    let t0 = Instant::now();
    let mut bytes_total = 0u64;
    let mut out = Vec::with_capacity(inputs.len());
    for (role, path) in inputs {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let outcome = std::fs::metadata(&path)
            .map_err(anyhow::Error::from)
            .and_then(|m| {
                if m.is_dir() {
                    hash_dir(&path, cancel)
                } else {
                    match mumdia_io::hash::blake3_file_cancellable(&path, cancel)? {
                        Some(h) => Ok(Some((m.len(), h))),
                        None => Ok(None),
                    }
                }
            });
        match outcome {
            Ok(Some((b, h))) => {
                bytes_total += b;
                progress.mark(&path);
                out.push(Hashed {
                    role,
                    path,
                    result: Ok((b, h)),
                });
            }
            Ok(None) => return out,
            Err(e) => {
                progress.mark(&path);
                out.push(Hashed {
                    role,
                    path,
                    result: Err(e),
                });
            }
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return out;
    }
    let secs = t0.elapsed().as_secs_f64();
    info!(
        inputs = out.len(),
        bytes = bytes_total,
        elapsed_ms = t0.elapsed().as_millis(),
        mb_per_s = if secs > 0.0 {
            bytes_total as f64 / 1e6 / secs
        } else {
            0.0
        },
        "{what}: inputs hashed for the manifest (background thread)"
    );
    out
}

/// Input hashes being taken on a background thread.
///
/// The thread reads each input once, sequentially, in the order given, which the callers
/// choose to match the order the pipeline reads them, so the two reads of one file are
/// close together and the second tends to come from the page cache. It is joined by
/// [`InputHashes::record`], which records exactly what the old serial loop recorded: the
/// same roles, paths, byte counts and hashes, in a `BTreeMap` keyed by role, so neither the
/// thread's timing nor the order of the list reaches the manifest.
pub struct InputHashes {
    what: &'static str,
    state: Option<State>,
    progress: Arc<HashProgress>,
    cancel: Arc<AtomicBool>,
}

enum State {
    Running(JoinHandle<Vec<Hashed>>),
    /// The thread could not be spawned, so the hashes were taken inline.
    Done(Vec<Hashed>),
}

impl InputHashes {
    /// Start hashing `(role, path)` pairs, prioritizing mzML/spectra inputs ahead of
    /// library tables. `what` names the orchestrator in the log.
    pub fn spawn(what: &'static str, inputs: Vec<(String, String)>) -> Self {
        let inputs = prioritize_mzml(inputs);
        let for_thread = inputs.clone();
        let progress = Arc::new(HashProgress::default());
        let cancel = Arc::new(AtomicBool::new(false));
        let p = Arc::clone(&progress);
        let c = Arc::clone(&cancel);
        let state = match std::thread::Builder::new()
            .name("mumdia-input-hash".into())
            .spawn(move || {
                let done = FinishOnDrop(p);
                hash_all(what, for_thread, &done.0, &c)
            }) {
            Ok(h) => State::Running(h),
            Err(e) => {
                warn!(error = %e, "{what}: cannot start the input-hash thread; hashing inline");
                let done = FinishOnDrop(Arc::clone(&progress));
                State::Done(hash_all(what, inputs, &done.0, &cancel))
            }
        };
        Self {
            what,
            state: Some(state),
            progress,
            cancel,
        }
    }

    /// Which inputs have been hashed so far.
    pub fn progress(&self) -> Arc<HashProgress> {
        Arc::clone(&self.progress)
    }

    /// Wait for the hashes, record each in `man`, and return the hash of every input that
    /// hashed, keyed by role, for a caller that records the same file as an artifact.
    ///
    /// An input that could not be read is left out of the manifest with a warning, as the
    /// serial loop did: a missing input is a preflight error, so one that became unreadable
    /// since then is better reported than turned into a failed run at the very end.
    pub fn record(mut self, man: &mut Manifest) -> BTreeMap<String, String> {
        let t_wait = Instant::now();
        let hashed = match self.state.take() {
            Some(State::Running(h)) => match h.join() {
                Ok(v) => v,
                Err(_) => {
                    warn!(
                        "{}: the input-hash thread panicked; the manifest records no input \
                         hashes",
                        self.what
                    );
                    Vec::new()
                }
            },
            Some(State::Done(v)) => v,
            None => Vec::new(),
        };
        let waited = t_wait.elapsed().as_millis();
        if waited > 1000 {
            // The pipeline finished before the hashes did, which only happens on a short
            // run over large inputs; say so, because it is time the run spent waiting.
            info!(
                waited_ms = waited,
                "{}: waited for the input hashes before writing the manifest", self.what
            );
        }
        let mut by_role = BTreeMap::new();
        for h in hashed {
            match h.result {
                Ok((bytes, hash)) => {
                    man.record_input(&h.role, &h.path, bytes, hash.clone());
                    by_role.insert(h.role, hash);
                }
                Err(e) => warn!(
                    role = %h.role,
                    path = %h.path,
                    error = %format!("{e:#}"),
                    "{}: could not hash input for the manifest",
                    self.what
                ),
            }
        }
        by_role
    }
}

impl Drop for InputHashes {
    fn drop(&mut self) {
        if let Some(State::Running(h)) = self.state.take() {
            self.cancel.store(true, Ordering::Relaxed);
            // Wait for the worker to exit after its current <= 4 MiB chunk so an aborted
            // orchestrator does not leave background disk I/O or open Windows file handles
            // behind. `FinishOnDrop` on the worker wakes any `HashProgress::wait_for` waiter.
            let _ = h.join();
        }
    }
}

/// When the process started, as far as the engine can tell: the first call to
/// [`mark_process_start`], which `main` makes before it parses the command line.
static PROCESS_START: OnceLock<Instant> = OnceLock::new();

/// Record the process start for [`PreStageTimer`]. Later calls change nothing.
pub fn mark_process_start() {
    PROCESS_START.get_or_init(Instant::now);
}

/// The time an orchestrator spends before its first stage, by step.
///
/// Created at the orchestrator's entry; [`PreStageTimer::step`] closes the step that has
/// been running since the previous mark, and [`PreStageTimer::first_stage`] closes the
/// last one and writes the line: every step's milliseconds, the total since the entry, and
/// the time since process start, which also covers what `main` did first (loading the
/// configuration, converting vendor inputs). On a short run the line says what fraction of
/// the wall time is setup; on a large one it is the measurement critic item 15 asked for.
pub struct PreStageTimer {
    what: &'static str,
    entry: Instant,
    last: Instant,
    steps: Vec<(&'static str, u128)>,
    logged: bool,
}

impl PreStageTimer {
    /// Start timing at the orchestrator's entry. `what` names it in the log.
    pub fn start(what: &'static str) -> Self {
        let now = Instant::now();
        Self {
            what,
            entry: now,
            last: now,
            steps: Vec::new(),
            logged: false,
        }
    }

    /// Close the step that ran since the previous mark, under `name`.
    pub fn step(&mut self, name: &'static str) {
        let now = Instant::now();
        self.steps
            .push((name, now.duration_since(self.last).as_millis()));
        self.last = now;
    }

    /// The steps as `name=ms` pairs, in order.
    fn steps_text(&self) -> String {
        self.steps
            .iter()
            .map(|(n, ms)| format!("{n}={ms}ms"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Close the last step as `setup` and log the pre-stage line, naming the stage that
    /// starts now. Only the first call logs.
    pub fn first_stage(&mut self, stage: &str) {
        if self.logged {
            return;
        }
        self.step("setup");
        self.logged = true;
        let since_process_ms = PROCESS_START
            .get()
            .map(|t| t.elapsed().as_millis())
            .unwrap_or(0);
        info!(
            first_stage = stage,
            pre_stage_ms = self.entry.elapsed().as_millis(),
            since_process_start_ms = since_process_ms,
            steps = %self.steps_text(),
            "{}: pre-stage time, from the orchestrator's entry to its first stage",
            self.what
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pre_stage_timer_closes_each_step_and_logs_once() {
        let mut t = PreStageTimer::start("test");
        t.step("resolve");
        t.step("preflight");
        t.first_stage("digest");
        assert!(t.logged);
        let names: Vec<&str> = t.steps.iter().map(|(n, _)| *n).collect();
        assert_eq!(names, ["resolve", "preflight", "setup"]);
        // A second call neither logs nor adds a step.
        t.first_stage("convert");
        assert_eq!(t.steps.len(), 3);
        assert!(t.steps_text().starts_with("resolve="));
    }

    #[test]
    fn background_hashes_equal_the_serial_ones_and_skip_unreadable_inputs() {
        let dir = std::env::temp_dir().join(format!("mumdia_prestage_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.bin");
        let b = dir.join("b.bin");
        std::fs::write(&a, vec![7u8; 200_000]).unwrap();
        std::fs::write(&b, b"small").unwrap();
        let a = a.to_str().unwrap().to_string();
        let b = b.to_str().unwrap().to_string();
        let missing = dir.join("missing.bin").to_str().unwrap().to_string();

        let mut serial = Manifest::new("{}".into(), "c".repeat(64));
        for (role, path) in [("mzml", &a), ("fasta", &b)] {
            let bytes = std::fs::metadata(path).unwrap().len();
            serial.record_input(
                role,
                path,
                bytes,
                mumdia_io::hash::blake3_file(path).unwrap(),
            );
        }

        let mut bg = Manifest::new("{}".into(), "c".repeat(64));
        // A different order and an unreadable input: neither reaches the manifest.
        let hashes = InputHashes::spawn(
            "test",
            vec![
                ("fasta".into(), b.clone()),
                ("lib_precursors".into(), missing),
                ("mzml".into(), a.clone()),
            ],
        );
        let by_role = hashes.record(&mut bg);
        assert_eq!(
            serde_json::to_string(&serial.inputs).unwrap(),
            serde_json::to_string(&bg.inputs).unwrap()
        );
        assert_eq!(by_role.len(), 2);
        assert_eq!(by_role["mzml"], serial.inputs["mzml"].content_hash);
    }

    #[test]
    fn prioritize_mzml_moves_all_mzml_inputs_ahead_of_libraries_stably() {
        let inputs: Vec<(String, String)> = [
            ("mzml[0]", "a.mzML"),
            ("fasta", "f.fa"),
            ("lib_fragments", "frag.parquet"),
            ("mzml[1]", "b.d"),
            ("lib_precursors", "prec.parquet"),
            ("mzml[2]", "c.raw"),
            ("extra", "x.MZML"),
        ]
        .into_iter()
        .map(|(r, p)| (r.to_string(), p.to_string()))
        .collect();
        let roles: Vec<String> = prioritize_mzml(inputs)
            .into_iter()
            .map(|(r, _)| r)
            .collect();
        assert_eq!(
            roles,
            [
                "mzml[0]",
                "mzml[1]",
                "mzml[2]",
                "extra",
                "fasta",
                "lib_fragments",
                "lib_precursors",
            ]
        );
    }

    #[test]
    fn dropping_input_hashes_cancels_the_worker_and_wakes_waiters() {
        let dir = std::env::temp_dir().join(format!("mumdia_prestage_drop_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let big = dir.join("big.parquet");
        std::fs::write(&big, vec![9u8; 12 << 20]).unwrap();
        let small = dir.join("small.bin");
        std::fs::write(&small, b"ok").unwrap();

        let hashes = InputHashes::spawn(
            "test",
            vec![("lib_fragments".into(), big.to_str().unwrap().to_string())],
        );
        let progress = hashes.progress();
        let cancel = Arc::clone(&hashes.cancel);
        drop(hashes);
        assert!(cancel.load(Ordering::Relaxed));
        progress.wait_for("never_hashed.mzML");

        let mut man = Manifest::new("{}".into(), "d".repeat(64));
        let h2 = InputHashes::spawn(
            "test",
            vec![("fasta".into(), small.to_str().unwrap().to_string())],
        );
        let cancel2 = Arc::clone(&h2.cancel);
        let _ = h2.record(&mut man);
        assert!(!cancel2.load(Ordering::Relaxed));

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
