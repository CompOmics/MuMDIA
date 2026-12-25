//! Whether a managed environment's packages LOAD, not only whether they are installed.
//!
//! # Why `find_spec` is not enough
//!
//! The routine check (`components::status_of`) asks `importlib.util.find_spec`, which
//! locates a package without executing it and therefore never loads a native library.
//! That is what makes it cheap enough to run every time the setup screen is shown, and
//! it is also why it passed an environment whose torch could not load at all: on a
//! Windows machine without a current Microsoft Visual C++ runtime, every component showed
//! green, and the first search stopped two minutes in, when the DeepLC worker's
//! `import deeplc` reached `torch\lib\c10.dll`:
//!
//! ```text
//! OSError: [WinError 1114] A dynamic link library (DLL) initialization routine failed.
//! Error loading "...\torch\lib\c10.dll" or one of its dependencies.
//! ```
//!
//! So the application imports the packages for real, in a subprocess with a time limit,
//! at the two moments that decide whether an environment is usable: when an installation
//! finishes, and the first time a session finds an environment already installed. The
//! refresh in between stays on `find_spec`.
//!
//! # Shared with the engine
//!
//! The probe script, the reading of its output and the hint are the engine's
//! (`rust/mumdia/crates/mumdia/src/python.rs`, which `mumdia doctor` runs), repeated here
//! because this crate does not link the engine. Change both together.
//!
//! Only `std`: the module compiles and tests without Tauri.

use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long one environment's import may take. A cold `import deeplc` loads torch and
/// takes seconds; the first one after an installation can take much longer on Windows
/// while the new files are scanned.
pub const TIMEOUT: Duration = Duration::from_secs(120);

/// Process-wide limit on concurrent import probes (`components.rs` can trigger up to 3
/// at once, each importing torch/numpy).
const MAX_CONCURRENT_PROBES: usize = 1;
const STDOUT_CAP: usize = 64 * 1024;
const STDERR_TAIL_CAP: usize = 256 * 1024;
const LINE_MARKER_CAP: usize = 256;
const READ_CHUNK: usize = 8 * 1024;
const READER_QUICK_WAIT: Duration = Duration::from_millis(50);

static PROBE_ACTIVE: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

struct ProbePermit;

impl Drop for ProbePermit {
    fn drop(&mut self) {
        let mut active = PROBE_ACTIVE.0.lock().unwrap_or_else(|e| e.into_inner());
        *active = active.saturating_sub(1);
        PROBE_ACTIVE.1.notify_one();
    }
}

fn acquire_probe_permit() -> ProbePermit {
    let mut active = PROBE_ACTIVE.0.lock().unwrap_or_else(|e| e.into_inner());
    while *active >= MAX_CONCURRENT_PROBES {
        active = PROBE_ACTIVE
            .1
            .wait(active)
            .unwrap_or_else(|e| e.into_inner());
    }
    *active += 1;
    ProbePermit
}

/// What to do when PyTorch cannot load its DLLs on Windows. Word for word the engine's
/// `python::VC_RUNTIME_HINT`.
pub const VC_RUNTIME_HINT: &str = "PyTorch cannot load its DLLs on this machine. This is \
     usually a missing or outdated Microsoft Visual C++ 2015-2022 x64 runtime: install the \
     latest one from https://aka.ms/vs/17/release/vc_redist.x64.exe, reboot, then check \
     again. If it is already installed, an older msvcp140.dll or vcruntime140.dll earlier \
     on PATH can be loaded instead of it: `where msvcp140.dll` lists every copy Windows \
     finds, in the order it tries them. See docs/17_troubleshooting.md.";

/// The fix for an import failure, when its output names one this module recognises:
/// PyTorch's Windows DLL failures (`[WinError 1114]`, `[WinError 126]`, `DLL load failed`
/// under `torch`), which a missing or outdated Visual C++ runtime produces.
pub fn load_failure_hint(text: &str) -> Option<&'static str> {
    let t = text.to_ascii_lowercase();
    let names_torch = t.contains("c10.dll") || t.contains("torch");
    let dll_error = t.contains("winerror 1114")
        || t.contains("winerror 126")
        || t.contains("dll load failed")
        || t.contains("dll initialization routine failed");
    (names_torch && dll_error).then_some(VC_RUNTIME_HINT)
}

/// What a real import found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Every installed module imported, and torch ran an operation.
    Loaded,
    /// `module` is installed but raising, or crashing the interpreter, on import.
    /// `detail` is the end of the interpreter's stderr.
    Unloadable { module: String, detail: String },
    /// The import had not finished after `seconds`.
    TimedOut { seconds: u64 },
    /// The interpreter could not be started.
    NotRun(String),
}

/// The probe: import each module for real, `deeplc` first because that is the order every
/// DeepLC worker imports in (docs/13_sidecars.md), skip what `find_spec` cannot locate (the
/// routine check reports that), and run one torch operation. Each import is announced
/// first, so a module that kills the interpreter is still named.
pub fn script(modules: &[&str]) -> String {
    let mut order: Vec<&str> = modules.iter().copied().filter(|m| *m == "deeplc").collect();
    order.extend(modules.iter().copied().filter(|m| *m != "deeplc"));
    let list = order
        .iter()
        .map(|m| format!("'{m}'"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "import importlib.util, sys, traceback\n\
         for m in [{list}]:\n\
         \x20   if importlib.util.find_spec(m) is None:\n\
         \x20       continue\n\
         \x20   print('MUMDIA_TRY ' + m, flush=True)\n\
         \x20   try:\n\
         \x20       __import__(m)\n\
         \x20       if m == 'torch':\n\
         \x20           sys.modules['torch'].set_num_threads(1)\n\
         \x20           sys.modules['torch'].zeros(1)\n\
         \x20   except BaseException:\n\
         \x20       traceback.print_exc()\n\
         \x20       sys.stderr.flush()\n\
         \x20       print('MUMDIA_UNLOADABLE ' + m, flush=True)\n\
         \x20       sys.exit(3)\n\
         print('MUMDIA_IMPORT_OK', flush=True)\n"
    )
}

/// Read the probe's output.
pub fn judge(success: bool, stdout: &str, stderr: &str) -> Outcome {
    let mut tried = None;
    for line in stdout.lines() {
        let line = line.trim();
        if line == "MUMDIA_IMPORT_OK" && success {
            return Outcome::Loaded;
        }
        if let Some(m) = line.strip_prefix("MUMDIA_UNLOADABLE ") {
            return Outcome::Unloadable {
                module: m.to_string(),
                detail: tail(stderr, 15),
            };
        }
        if let Some(m) = line.strip_prefix("MUMDIA_TRY ") {
            tried = Some(m.to_string());
        }
    }
    Outcome::Unloadable {
        module: tried.unwrap_or_else(|| "python".to_string()),
        detail: tail(stderr, 15),
    }
}

/// The last `n` non-empty lines of `s`.
pub fn tail(s: &str, n: usize) -> String {
    let lines: Vec<&str> = s.lines().filter(|l| !l.trim().is_empty()).collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

struct StdoutCapture {
    head: Vec<u8>,
    bytes_dropped: bool,
    cur_line: Vec<u8>,
    line_overflow: bool,
    last_tried: Option<String>,
    first_unloadable: Option<String>,
    saw_ok: bool,
    unloadable_before_ok: bool,
}

impl StdoutCapture {
    fn new() -> Self {
        Self {
            head: Vec::new(),
            bytes_dropped: false,
            cur_line: Vec::new(),
            line_overflow: false,
            last_tried: None,
            first_unloadable: None,
            saw_ok: false,
            unloadable_before_ok: false,
        }
    }

    fn push_chunk(&mut self, chunk: &[u8]) {
        if self.head.len() < STDOUT_CAP {
            let room = STDOUT_CAP - self.head.len();
            let take = room.min(chunk.len());
            self.head.extend_from_slice(&chunk[..take]);
            if take < chunk.len() {
                self.bytes_dropped = true;
            }
        } else if !chunk.is_empty() {
            self.bytes_dropped = true;
        }
        for &b in chunk {
            if b == b'\n' || b == b'\r' {
                self.finish_line();
            } else if !self.line_overflow {
                if self.cur_line.len() < LINE_MARKER_CAP {
                    self.cur_line.push(b);
                } else {
                    self.line_overflow = true;
                }
            }
        }
    }

    fn finish_line(&mut self) {
        if !self.line_overflow && !self.cur_line.is_empty() {
            let s = String::from_utf8_lossy(&self.cur_line);
            let line = s.trim();
            if line == "MUMDIA_IMPORT_OK" {
                self.saw_ok = true;
            } else if let Some(m) = line.strip_prefix("MUMDIA_UNLOADABLE ") {
                if self.first_unloadable.is_none() {
                    self.first_unloadable = Some(m.to_string());
                    if !self.saw_ok {
                        self.unloadable_before_ok = true;
                    }
                }
            } else if let Some(m) = line.strip_prefix("MUMDIA_TRY ") {
                self.last_tried = Some(m.to_string());
            }
        }
        self.cur_line.clear();
        self.line_overflow = false;
    }

    fn finish_text(&mut self) -> String {
        self.finish_line();
        if !self.bytes_dropped {
            return String::from_utf8_lossy(&self.head).into_owned();
        }
        let mut out = String::new();
        if let Some(m) = &self.last_tried {
            out.push_str("MUMDIA_TRY ");
            out.push_str(m);
            out.push('\n');
        }
        if self.unloadable_before_ok {
            if let Some(m) = &self.first_unloadable {
                out.push_str("MUMDIA_UNLOADABLE ");
                out.push_str(m);
                out.push('\n');
            }
            if self.saw_ok {
                out.push_str("MUMDIA_IMPORT_OK\n");
            }
        } else {
            if self.saw_ok {
                out.push_str("MUMDIA_IMPORT_OK\n");
            }
            if let Some(m) = &self.first_unloadable {
                out.push_str("MUMDIA_UNLOADABLE ");
                out.push_str(m);
                out.push('\n');
            }
        }
        out
    }
}

struct StderrTail {
    buf: Vec<u8>,
}

impl StderrTail {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn push_chunk(&mut self, chunk: &[u8]) {
        if chunk.len() >= STDERR_TAIL_CAP {
            self.buf.clear();
            self.buf
                .extend_from_slice(&chunk[chunk.len() - STDERR_TAIL_CAP..]);
            return;
        }
        self.buf.extend_from_slice(chunk);
        if self.buf.len() > STDERR_TAIL_CAP * 2 {
            let drop = self.buf.len() - STDERR_TAIL_CAP;
            self.buf.drain(0..drop);
        }
    }

    fn finish_text(&mut self) -> String {
        if self.buf.len() > STDERR_TAIL_CAP {
            let drop = self.buf.len() - STDERR_TAIL_CAP;
            self.buf.drain(0..drop);
        }
        String::from_utf8_lossy(&self.buf).into_owned()
    }
}

fn spawn_stdout_reader<R: Read + Send + 'static>(
    r: Option<R>,
    cap: Arc<Mutex<StdoutCapture>>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let Some(mut r) = r else { return };
        let mut chunk = [0u8; READ_CHUNK];
        loop {
            match r.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    let mut g = cap.lock().unwrap_or_else(|e| e.into_inner());
                    g.push_chunk(&chunk[..n]);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
    })
}

fn spawn_stderr_reader<R: Read + Send + 'static>(
    r: Option<R>,
    cap: Arc<Mutex<StderrTail>>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let Some(mut r) = r else { return };
        let mut chunk = [0u8; READ_CHUNK];
        loop {
            match r.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    let mut g = cap.lock().unwrap_or_else(|e| e.into_inner());
                    g.push_chunk(&chunk[..n]);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
    })
}

fn stop_probe_child(child: &mut Child, own_group: bool, readers: Vec<JoinHandle<()>>) {
    crate::run::kill_tree_group(child.id(), own_group, false);
    let _ = child.wait();
    crate::childio::join_within(readers, crate::childio::DRAIN_GRACE);
}

/// Run the probe for `modules` with `cmd`, an interpreter command the caller built (the
/// application's own `engine::command`, which keeps a console window from opening).
pub fn probe(mut cmd: Command, modules: &[&str], timeout: Duration) -> Outcome {
    let _permit = acquire_probe_permit();
    cmd.args(["-c", &script(modules)])
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("OMP_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("NUMEXPR_NUM_THREADS", "1")
        .env("VECLIB_MAXIMUM_THREADS", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let own_group = cfg!(unix);
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return Outcome::NotRun(e.to_string()),
    };
    // Drained on their own threads with bounded buffers so a noisy or huge traceback
    // cannot block the child or grow memory unboundedly.
    let stdout_cap = Arc::new(Mutex::new(StdoutCapture::new()));
    let stderr_cap = Arc::new(Mutex::new(StderrTail::new()));
    let readers = vec![
        spawn_stdout_reader(child.stdout.take(), Arc::clone(&stdout_cap)),
        spawn_stderr_reader(child.stderr.take(), Arc::clone(&stderr_cap)),
    ];
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) if Instant::now() >= deadline => {
                stop_probe_child(&mut child, own_group, readers);
                return Outcome::TimedOut {
                    seconds: timeout.as_secs(),
                };
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => {
                stop_probe_child(&mut child, own_group, readers);
                return Outcome::NotRun(e.to_string());
            }
        }
    };
    let quick_deadline = Instant::now() + READER_QUICK_WAIT;
    while readers.iter().any(|r| !r.is_finished()) && Instant::now() < quick_deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    #[cfg(unix)]
    if readers.iter().any(|r| !r.is_finished()) {
        crate::run::kill_tree_group(child.id(), own_group, true);
    }
    crate::childio::join_within(readers, crate::childio::DRAIN_GRACE);
    let stdout = stdout_cap
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .finish_text();
    let stderr = stderr_cap
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .finish_text();
    judge(status.success(), &stdout, &stderr)
}

/// What the interface shows for a failed probe: the sentence for the banner, and the
/// lines for the installation log (the end of the traceback, then the hint). `None` for
/// an environment that loads.
pub fn report(outcome: &Outcome) -> Option<(String, Vec<String>)> {
    let mut log = vec!["== checking that the packages load".to_string()];
    let message = match outcome {
        Outcome::Loaded => return None,
        Outcome::Unloadable { module, detail } => {
            log.extend(detail.lines().map(str::to_string));
            match load_failure_hint(detail) {
                Some(hint) => {
                    log.push(hint.to_string());
                    format!(
                        "The packages are installed, but `{module}` cannot be loaded. {hint} \
                         Re-check runs this test again."
                    )
                }
                None => format!(
                    "The packages are installed, but importing `{module}` fails, so a search \
                     would stop the first time it needs it. The end of the error is in the \
                     log below; installing again repairs a damaged package."
                ),
            }
        }
        Outcome::TimedOut { seconds } => {
            log.push(format!("the import did not finish within {seconds} s"));
            format!(
                "Importing the packages did not finish within {seconds} s. The first import \
                 after an installation can be slow while the new files are scanned; press \
                 Re-check. If it stops again, a search would stop the same way."
            )
        }
        Outcome::NotRun(e) => {
            log.push(e.clone());
            format!("The environment's interpreter could not be started to test it: {e}")
        }
    };
    Some((message, log))
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINERROR_1114: &str = r#"Traceback (most recent call last):
  File "C:\Program Files\MuMDIA\binaries\scripts/deeplc_finetune.py", line 67, in <module>
    import deeplc   # import before numpy (OpenMP load order)
  File "C:\Users\x\AppData\Roaming\MuMDIA\python\Lib\site-packages\deeplc\core.py", line 10, in <module>
    import torch
  File "C:\Users\x\AppData\Roaming\MuMDIA\python\Lib\site-packages\torch\__init__.py", line 292, in _load_dll_libraries
    raise err
OSError: [WinError 1114] A dynamic link library (DLL) initialization routine failed. Error loading "C:\Users\x\AppData\Roaming\MuMDIA\python\Lib\site-packages\torch\lib\c10.dll" or one of its dependencies."#;

    #[test]
    fn the_windows_torch_dll_failures_get_the_runtime_hint() {
        assert_eq!(load_failure_hint(WINERROR_1114), Some(VC_RUNTIME_HINT));
        assert_eq!(
            load_failure_hint(
                r#"OSError: [WinError 126] The specified module could not be found. Error loading "C:\env\torch\lib\fbgemm.dll" or one of its dependencies."#
            ),
            Some(VC_RUNTIME_HINT)
        );
        assert_eq!(
            load_failure_hint("ImportError: DLL load failed while importing _C (torch)"),
            Some(VC_RUNTIME_HINT)
        );
        for text in [
            "ModuleNotFoundError: No module named 'torch'",
            r#"OSError: [WinError 126] Error loading "C:\env\duckdb\duckdb.dll""#,
            "",
        ] {
            assert_eq!(load_failure_hint(text), None, "{text}");
        }
        assert!(VC_RUNTIME_HINT.contains("https://aka.ms/vs/17/release/vc_redist.x64.exe"));
        assert!(VC_RUNTIME_HINT.contains("where msvcp140.dll"));
    }

    #[test]
    fn the_hint_is_the_engines_word_for_word() {
        // The engine's copy, read from the source tree so the two cannot drift apart
        // silently. The desktop crate does not link the engine, hence the text match.
        let engine = include_str!("../../../rust/mumdia/crates/mumdia/src/python.rs");
        let start = engine
            .find("pub const VC_RUNTIME_HINT: &str = ")
            .expect("the engine defines VC_RUNTIME_HINT");
        let ours = include_str!("loadcheck.rs");
        let ours_start = ours.find("pub const VC_RUNTIME_HINT: &str = ").unwrap();
        let body = |s: &str| s[..s.find("\";").unwrap() + 2].replace("\r\n", "\n");
        assert_eq!(body(&engine[start..]), body(&ours[ours_start..]));
    }

    #[test]
    fn the_probe_imports_deeplc_first_and_runs_torch() {
        let s = script(&["torch", "psm_utils", "numpy", "deeplc"]);
        assert!(
            s.contains("for m in ['deeplc', 'torch', 'psm_utils', 'numpy']:"),
            "{s}"
        );
        assert!(s.contains("sys.modules['torch'].zeros(1)"));
    }

    #[test]
    fn the_output_is_judged_by_its_marker_lines() {
        assert_eq!(
            judge(true, "MUMDIA_TRY a\nMUMDIA_IMPORT_OK\n", ""),
            Outcome::Loaded
        );
        assert_eq!(
            judge(
                false,
                "MUMDIA_TRY deeplc\nMUMDIA_UNLOADABLE deeplc\n",
                WINERROR_1114
            ),
            Outcome::Unloadable {
                module: "deeplc".into(),
                detail: tail(WINERROR_1114, 15)
            }
        );
        assert!(matches!(
            judge(false, "MUMDIA_TRY deeplc\nMUMDIA_TRY torch\n", ""),
            Outcome::Unloadable { ref module, .. } if module == "torch"
        ));
    }

    #[test]
    fn a_failure_reports_a_sentence_and_the_log_lines() {
        assert!(report(&Outcome::Loaded).is_none());
        let (msg, log) = report(&Outcome::Unloadable {
            module: "deeplc".into(),
            detail: tail(WINERROR_1114, 15),
        })
        .unwrap();
        assert!(msg.contains("`deeplc` cannot be loaded"));
        assert!(msg.contains("vc_redist.x64.exe"));
        assert!(msg.contains("Re-check"));
        assert!(log.iter().any(|l| l.contains("WinError 1114")));
        assert_eq!(log.last().map(String::as_str), Some(VC_RUNTIME_HINT));

        let (msg, _) = report(&Outcome::Unloadable {
            module: "mokapot".into(),
            detail: "ImportError: cannot import name 'x'".into(),
        })
        .unwrap();
        assert!(!msg.contains("Visual C++"));
        assert!(msg.contains("installing again"));
        let (msg, _) = report(&Outcome::TimedOut { seconds: 120 }).unwrap();
        assert!(msg.contains("120 s"));
    }

    fn any_python() -> Option<&'static str> {
        ["python3", "python"].into_iter().find(|p| {
            Command::new(p)
                .args(["-c", "pass"])
                .output()
                .is_ok_and(|o| o.status.success())
        })
    }

    /// The incident in miniature: a package `find_spec` locates, whose import raises the
    /// error a torch without its runtime raises. The routine check passes it; the probe
    /// names it and earns the hint.
    #[test]
    fn a_package_that_cannot_load_passes_find_spec_and_fails_the_probe() {
        let Some(py) = any_python() else {
            eprintln!("skipped: no Python interpreter on this host");
            return;
        };
        let dir =
            std::env::temp_dir().join(format!("mumdia-console-loadcheck-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (name, body) in [
            ("okpkg", "VALUE = 1\n"),
            (
                "brokenpkg",
                "raise OSError(r'[WinError 1114] A dynamic link library (DLL) initialization \
                 routine failed. Error loading \"C:\\env\\torch\\lib\\c10.dll\" or one of its \
                 dependencies.')\n",
            ),
        ] {
            std::fs::create_dir_all(dir.join(name)).unwrap();
            std::fs::write(dir.join(name).join("__init__.py"), body).unwrap();
        }
        let path = dir.to_string_lossy().into_owned();

        let located = Command::new(py)
            .args([
                "-c",
                "import importlib.util as u; \
                 print([m for m in ['okpkg', 'brokenpkg'] if u.find_spec(m) is None])",
            ])
            .env("PYTHONPATH", &path)
            .output()
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&located.stdout).trim(), "[]");

        let mut cmd = Command::new(py);
        cmd.env("PYTHONPATH", &path);
        match probe(cmd, &["okpkg", "brokenpkg"], TIMEOUT) {
            Outcome::Unloadable { module, detail } => {
                assert_eq!(module, "brokenpkg");
                assert_eq!(load_failure_hint(&detail), Some(VC_RUNTIME_HINT));
            }
            other => panic!("the broken package must be reported: {other:?}"),
        }
        let mut cmd = Command::new(py);
        cmd.env("PYTHONPATH", &path);
        assert_eq!(
            probe(cmd, &["okpkg", "absent_mumdia"], TIMEOUT),
            Outcome::Loaded
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_probe_that_hangs_is_stopped() {
        let Some(py) = any_python() else {
            return;
        };
        // `-c` is given twice; Python runs the first and ignores what follows it as
        // arguments, so the hang stands in for an import that never returns.
        let mut cmd = Command::new(py);
        cmd.args(["-c", "import time; time.sleep(30)"]);
        let t = Instant::now();
        assert_eq!(
            probe(cmd, &["os"], Duration::from_millis(500)),
            Outcome::TimedOut { seconds: 0 }
        );
        assert!(t.elapsed() < Duration::from_secs(20));
    }

    #[test]
    fn script_caps_torch_threads_before_zeros() {
        let s = script(&["torch", "psm_utils", "deeplc"]);
        let deeplc_pos = s.find("'deeplc'").expect("deeplc present");
        let torch_pos = s.find("'torch'").expect("torch present");
        assert!(deeplc_pos < torch_pos, "deeplc must stay first: {s}");
        let set_pos = s
            .find("sys.modules['torch'].set_num_threads(1)")
            .expect("torch thread cap present");
        let zeros_pos = s
            .find("sys.modules['torch'].zeros(1)")
            .expect("torch zeros present");
        assert!(
            set_pos < zeros_pos,
            "set_num_threads(1) must precede zeros(1): {s}"
        );
    }

    #[test]
    fn stdout_capture_bounds_memory_and_preserves_markers() {
        let feed = |bytes: &[u8]| -> (usize, String) {
            let mut cap = StdoutCapture::new();
            for chunk in bytes.chunks(READ_CHUNK) {
                cap.push_chunk(chunk);
            }
            let head_len = cap.head.len();
            let text = cap.finish_text();
            (head_len, text)
        };

        // >128 KiB noise before and after unloadable marker.
        let mut data = "x".repeat(70 * 1024).into_bytes();
        data.extend_from_slice(b"\nMUMDIA_TRY deeplc\nMUMDIA_UNLOADABLE deeplc\n");
        data.extend_from_slice(&"y".repeat(70 * 1024).into_bytes());
        let (head_len, text) = feed(&data);
        assert!(head_len <= STDOUT_CAP);
        assert_eq!(
            judge(false, &text, ""),
            Outcome::Unloadable {
                module: "deeplc".into(),
                detail: String::new(),
            }
        );
        assert_eq!(
            judge(true, &text, ""),
            Outcome::Unloadable {
                module: "deeplc".into(),
                detail: String::new(),
            }
        );

        // >128 KiB without newlines (`\r` progress spam) followed by markers.
        let mut cr_data = vec![b'z'; 140 * 1024];
        cr_data.extend_from_slice(b"\rMUMDIA_TRY deeplc\rMUMDIA_UNLOADABLE deeplc\r");
        let (head_len, text) = feed(&cr_data);
        assert!(head_len <= STDOUT_CAP);
        assert_eq!(
            judge(false, &text, ""),
            Outcome::Unloadable {
                module: "deeplc".into(),
                detail: String::new(),
            }
        );

        // OK marker followed by >128 KiB noise preserves both OK and last TRY.
        let mut ok_data = b"MUMDIA_TRY a\nMUMDIA_IMPORT_OK\n".to_vec();
        ok_data.extend_from_slice(&"n".repeat(140 * 1024).into_bytes());
        let (head_len, text) = feed(&ok_data);
        assert!(head_len <= STDOUT_CAP);
        assert_eq!(judge(true, &text, ""), Outcome::Loaded);
        assert_eq!(
            judge(false, &text, ""),
            Outcome::Unloadable {
                module: "a".into(),
                detail: String::new(),
            }
        );

        // OK before UNLOADABLE: success=true is Loaded, success=false reports UNLOADABLE.
        let mut ok_first = b"MUMDIA_TRY a\nMUMDIA_IMPORT_OK\nMUMDIA_UNLOADABLE b\n".to_vec();
        ok_first.extend_from_slice(&"w".repeat(140 * 1024).into_bytes());
        let (head_len, text) = feed(&ok_first);
        assert!(head_len <= STDOUT_CAP);
        assert_eq!(judge(true, &text, ""), Outcome::Loaded);
        assert_eq!(
            judge(false, &text, ""),
            Outcome::Unloadable {
                module: "b".into(),
                detail: String::new(),
            }
        );

        // UNLOADABLE before OK: Unloadable wins even when success=true.
        let mut fail_first =
            b"MUMDIA_TRY deeplc\nMUMDIA_UNLOADABLE deeplc\nMUMDIA_IMPORT_OK\n".to_vec();
        fail_first.extend_from_slice(&"q".repeat(140 * 1024).into_bytes());
        let (head_len, text) = feed(&fail_first);
        assert!(head_len <= STDOUT_CAP);
        assert_eq!(
            judge(true, &text, ""),
            Outcome::Unloadable {
                module: "deeplc".into(),
                detail: String::new(),
            }
        );
    }

    #[test]
    fn stderr_tail_bounds_memory_and_keeps_traceback_end() {
        let mut cap = StderrTail::new();
        let line = "noise line for stderr tail test 0123456789\n";
        let mut payload = line.repeat(30_000).into_bytes();
        payload.extend_from_slice(WINERROR_1114.as_bytes());
        assert!(payload.len() > 1024 * 1024);
        for chunk in payload.chunks(READ_CHUNK) {
            cap.push_chunk(chunk);
        }
        let text = cap.finish_text();
        assert!(cap.buf.len() <= STDERR_TAIL_CAP);
        assert!(text.len() <= STDERR_TAIL_CAP);
        let t = tail(&text, 15);
        assert!(
            t.ends_with(WINERROR_1114),
            "tail lost end of traceback: {t}"
        );
        assert_eq!(load_failure_hint(&t), Some(VC_RUNTIME_HINT));
    }

    #[test]
    fn probe_sets_thread_cap_env_vars() {
        let Some(py) = any_python() else {
            eprintln!("skipped: no Python interpreter on this host");
            return;
        };
        let out =
            std::env::temp_dir().join(format!("mumdia-loadcheck-env-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&out);
        let mut cmd = Command::new(py);
        cmd.args([
            "-c",
            "import os; keys=['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',\
             'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']; \
             open(os.environ['TEST_OUT'],'w').write('\\n'.join(k+'='+os.environ.get(k,'') for k in keys))",
        ])
        .env("TEST_OUT", &out);
        let _ = probe(cmd, &["os"], TIMEOUT);
        let got = std::fs::read_to_string(&out).expect("probe script wrote env report");
        let _ = std::fs::remove_file(&out);
        for key in [
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ] {
            let expected = format!("{key}=1");
            assert!(
                got.lines().any(|l| l == expected),
                "missing {expected} in {got:?}"
            );
        }
    }

    #[test]
    fn probe_serializes_concurrent_calls() {
        let Some(py) = any_python() else {
            eprintln!("skipped: no Python interpreter on this host");
            return;
        };
        let dir =
            std::env::temp_dir().join(format!("mumdia-loadcheck-serial-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let lock_dir = dir.join("lock");
        let overlap_file = dir.join("overlap");
        let snippet = r#"import os, time
ld = os.environ['TEST_LOCK_DIR']
ov = os.environ['TEST_OVERLAP']
try:
    os.mkdir(ld)
except FileExistsError:
    open(ov, 'a').write('overlap\n')
    raise SystemExit(2)
try:
    time.sleep(0.15)
finally:
    os.rmdir(ld)
print('MUMDIA_IMPORT_OK', flush=True)
"#;
        let handles: Vec<_> = (0..3)
            .map(|_| {
                let mut cmd = Command::new(py);
                cmd.args(["-c", snippet])
                    .env("TEST_LOCK_DIR", &lock_dir)
                    .env("TEST_OVERLAP", &overlap_file);
                std::thread::spawn(move || probe(cmd, &["os"], Duration::from_secs(15)))
            })
            .collect();
        let outcomes: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let overlapped = overlap_file.exists();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(!overlapped, "concurrent probes overlapped");
        for o in outcomes {
            assert_eq!(o, Outcome::Loaded);
        }
    }

    #[test]
    fn probe_does_not_hang_when_grandchild_holds_pipe() {
        let Some(py) = any_python() else {
            eprintln!("skipped: no Python interpreter on this host");
            return;
        };
        let pid_file =
            std::env::temp_dir().join(format!("mumdia-loadcheck-gpid-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&pid_file);
        let snippet = "import os, subprocess, sys\n\
            p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'], close_fds=False)\n\
            open(os.environ['TEST_GPID_FILE'], 'w').write(str(p.pid))\n\
            print('MUMDIA_IMPORT_OK', flush=True)\n";
        let mut cmd = Command::new(py);
        cmd.args(["-c", snippet]).env("TEST_GPID_FILE", &pid_file);
        let t = Instant::now();
        let outcome = probe(cmd, &["os"], Duration::from_secs(15));
        let elapsed = t.elapsed();
        assert_eq!(outcome, Outcome::Loaded);
        assert!(
            elapsed < Duration::from_secs(6),
            "probe hung waiting for grandchild pipe: {elapsed:?}"
        );
        if let Ok(text) = std::fs::read_to_string(&pid_file) {
            if let Ok(gpid) = text.trim().parse::<u32>() {
                #[cfg(unix)]
                {
                    let deadline = Instant::now() + Duration::from_secs(1);
                    let mut gone = false;
                    while Instant::now() < deadline {
                        let out = Command::new("ps")
                            .args(["-o", "stat=", "-p", &gpid.to_string()])
                            .output();
                        let alive = out.is_ok_and(|o| {
                            let s = String::from_utf8_lossy(&o.stdout);
                            let s = s.trim();
                            !s.is_empty() && !s.starts_with('Z')
                        });
                        if !alive {
                            gone = true;
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    assert!(gone, "grandchild pid {gpid} survived orphan-group reap");
                }
                #[cfg(windows)]
                {
                    crate::run::kill_tree(gpid);
                }
            }
        }
        let _ = std::fs::remove_file(&pid_file);
    }
}
