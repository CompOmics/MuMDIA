//! visDIA, the results viewer: start it on a results folder and show it in the browser.
//!
//! visDIA (`mumdia-viewer`, github.com/CompOmics/visDIA) is a local web application. It
//! serves one results folder at `http://127.0.0.1:<port>/<token>/`, where the random
//! token keeps other users of a shared machine out, and runs until it is stopped. This
//! module starts it from the managed environment (`components::Env::Visdia`) with
//! `--no-browser`, reads the address it prints, and opens that address itself, so the
//! same code path serves a first open and a repeat.
//!
//! One viewer per folder. Opening a folder whose viewer still runs shows that viewer
//! again instead of starting a second server on the same data, unless a FASTA is asked
//! for that it was not started with: the viewer reads its protein sequences at start, so
//! it is then started again. Every viewer is stopped when the application closes; nothing
//! else would, because it has no window of its own.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::childio;
use crate::components::{self, Env};

/// How long to wait for the viewer to print its address. Opening a large experiment
/// indexes its tables first, which takes a while on a slow disk.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(300);

/// The lines of the viewer's output kept for an error message.
const TAIL_LINES: usize = 20;

struct Running {
    child: Child,
    url: String,
    /// The FASTA it was started with, if any.
    fasta: Option<String>,
}

/// Whether a running viewer can be shown again for a request with `asked`. It can when no
/// FASTA is asked for (a result opened from a screen that knows none must not lose the
/// sequences it has), or when it was started with that same FASTA.
fn serves(started_with: Option<&str>, asked: Option<&str>) -> bool {
    asked.is_none() || started_with == asked
}

/// The viewers this application started, keyed by results folder.
#[derive(Default)]
pub struct Viewers {
    live: Mutex<BTreeMap<String, Running>>,
}

impl Viewers {
    /// Whether any viewer is still running (it holds the visDIA environment open).
    pub fn any_running(&self) -> bool {
        self.live
            .lock()
            .map(|mut m| {
                m.retain(|_, r| matches!(r.child.try_wait(), Ok(None)));
                !m.is_empty()
            })
            .unwrap_or(false)
    }

    /// Keep a started viewer under its results folder, so it is found again and stopped
    /// when the application closes.
    fn register(&self, key: String, child: Child, url: String, fasta: Option<String>) {
        let mut m = self.live.lock().unwrap_or_else(|e| e.into_inner());
        // A second open of the same folder replaced a viewer that had exited, or one
        // started meanwhile; either way nothing else would stop the old process. It is
        // waited for as well: killed and not reaped, it stays a zombie on Unix for as long
        // as the application runs.
        if let Some(mut old) = m.insert(key, Running { child, url, fasta }) {
            crate::run::kill_tree(old.child.id());
            let _ = old.child.kill();
            let _ = old.child.wait();
        }
    }

    /// Stop every viewer. Called when the application closes.
    pub fn stop_all(&self) {
        if let Ok(mut m) = self.live.lock() {
            for (_, mut r) in std::mem::take(&mut *m) {
                crate::run::kill_tree(r.child.id());
                let _ = r.child.wait();
            }
        }
    }
}

/// The address in a line the viewer prints once it is serving:
/// `mumdia-viewer: serving <dir> (<kind>) at http://127.0.0.1:<port>/<token>/`.
fn serving_url(line: &str) -> Option<String> {
    if !line.contains("mumdia-viewer: serving ") {
        return None;
    }
    let url = line.rsplit(" at ").next()?.trim();
    is_local_url(url).then(|| url.to_string())
}

/// Only a loopback http address is ever opened: it is the one thing the viewer prints,
/// and this keeps a malformed line from becoming an arbitrary launch.
///
/// Parsed, not matched by its beginning. `http://127.0.0.1:80@example.org/` begins like a
/// loopback address and is another host, with `127.0.0.1:80` as the user name; so the
/// whole of it must be `http://127.0.0.1:<port>` with a port of 1 to 65535, and then
/// nothing, or a path of the characters the viewer's own address has (letters, digits,
/// `/`, `-`, `_`, `.`, `~`). No `@`, no query or fragment, no escape, quote, backslash,
/// space or control character, none of which the viewer prints.
fn is_local_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("http://127.0.0.1:") else {
        return false;
    };
    let (port, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
    port.len() <= 5
        && port.bytes().all(|b| b.is_ascii_digit())
        && port.parse::<u16>().is_ok_and(|p| p != 0)
        && path
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~'))
}

fn open_in_browser(url: &str) -> Result<(), String> {
    if !is_local_url(url) {
        return Err(format!("{url} is not a local viewer address"));
    }
    // For the integration test, which must not open windows on the machine running it.
    if std::env::var_os("MUMDIA_VIEWER_NO_BROWSER").is_some() {
        return Ok(());
    }
    #[cfg(windows)]
    let r = std::process::Command::new("rundll32")
        .args(["url.dll,FileProtocolHandler", url])
        .spawn();
    #[cfg(target_os = "macos")]
    let r = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = std::process::Command::new("xdg-open").arg(url).spawn();
    r.map(|_| ())
        .map_err(|e| format!("could not open {url}: {e}"))
}

/// The command that starts visDIA on `dir`.
fn viewer_command(python: &Path, dir: &str, fasta: Option<&str>, engine: Option<&Path>) -> Command {
    let mut cmd = crate::engine::command(python);
    cmd.args(["-m", "mumdia_viewer", dir, "--no-browser"]);
    if let Some(f) = fasta.filter(|f| Path::new(f).is_file()) {
        cmd.args(["--fasta", f]);
    }
    // The engine this application runs, for the raw mobilogram of a diaPASEF run (visDIA
    // calls `mumdia mobilogram`). Passed as `MUMDIA_BIN` rather than `--engine`, so that a
    // viewer installed before that option existed still starts.
    if let Some(engine) = engine {
        cmd.env("MUMDIA_BIN", engine);
    }
    // Python buffers a piped stdout, and the address line would then arrive only when
    // the buffer filled, which for a quiet server is never.
    cmd.env("PYTHONUNBUFFERED", "1");
    // UTF-8 on the pipe whatever the code page. Without it Python on Windows writes the
    // results path in cp1252, and a folder named with a non-ASCII character (µ) made the
    // address line invalid UTF-8 (issue #281).
    childio::python_utf8(&mut cmd);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    cmd
}

/// Show `dir` in visDIA, starting a viewer if none is running for it, and return the
/// address. `fasta` gives the protein sequences for the coverage views when the run
/// did not record one (a search on a library); a path that is not a file is left out.
/// A viewer that runs without that FASTA is replaced by one started with it.
pub fn open(viewers: &Viewers, dir: &str, fasta: Option<&str>) -> Result<String, String> {
    let fasta = fasta.filter(|f| Path::new(f).is_file());
    let python = components::managed_python(Env::Visdia);
    if !python.is_file() {
        return Err(
            "visDIA is not installed. Install it on the Setup screen, under \"visDIA results \
             viewer\"."
                .into(),
        );
    }
    if let Some(e) = components::base_interpreter_gone(&components::venv_dir(Env::Visdia)) {
        return Err(e);
    }
    let root = Path::new(dir);
    if !root.is_dir() {
        return Err(format!("{dir} is not a folder"));
    }
    let key = std::fs::canonicalize(root)
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| dir.to_string());

    // A viewer for this folder that still runs: show it again, or stop it when it lacks
    // the FASTA asked for.
    if let Ok(mut m) = viewers.live.lock() {
        if let Some(mut r) = m.remove(&key) {
            if matches!(r.child.try_wait(), Ok(None)) {
                if serves(r.fasta.as_deref(), fasta) {
                    let url = r.url.clone();
                    m.insert(key, r);
                    drop(m);
                    open_in_browser(&url)?;
                    return Ok(url);
                }
                crate::run::kill_tree(r.child.id());
                let _ = r.child.wait();
            }
        }
    }

    let engine = crate::engine::resolve().ok().map(|(e, _)| e);
    let mut cmd = viewer_command(&python, dir, fasta, engine.as_deref());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("visDIA did not start ({}): {e}", python.display()))?;

    // Both streams on their own threads, for the life of the viewer: a pipe nobody
    // reads fills up and stalls the server.
    let (tx, rx) = mpsc::channel::<String>();
    for stream in [
        child
            .stdout
            .take()
            .map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
        child
            .stderr
            .take()
            .map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
    ]
    .into_iter()
    .flatten()
    {
        let tx = tx.clone();
        std::thread::spawn(move || {
            // To the end of the stream, whatever it contains: a reader that stops closes
            // the pipe, and the viewer's next write to it fails (issue #281). After the
            // address has been read nobody receives; the sends fail and draining goes on.
            childio::for_each_line_lossy(stream, |line| {
                let _ = tx.send(line);
            });
        });
    }
    drop(tx);

    let started = Instant::now();
    let mut tail: Vec<String> = Vec::new();
    let url = loop {
        match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(line) => {
                if let Some(url) = serving_url(&line) {
                    break url;
                }
                tail.push(line);
                if tail.len() > TAIL_LINES {
                    tail.remove(0);
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                // Both streams closed: the viewer has exited.
                let _ = child.wait();
                return Err(failure("visDIA stopped before it was ready", &tail));
            }
        }
        if let Ok(Some(status)) = child.try_wait() {
            // Collect what it said on the way out before reporting.
            while let Ok(line) = rx.recv_timeout(Duration::from_millis(200)) {
                tail.push(line);
            }
            return Err(failure(&format!("visDIA exited ({status})"), &tail));
        }
        if started.elapsed() > STARTUP_TIMEOUT {
            crate::run::kill_tree(child.id());
            let _ = child.wait();
            return Err(failure(
                "visDIA did not report an address within five minutes",
                &tail,
            ));
        }
    };

    // Registered before the browser is asked. When the address could not be opened the
    // viewer is running all the same: returning first left it with nothing to stop it when
    // the application closes, and a second one was started by the next open.
    viewers.register(key, child, url.clone(), fasta.map(str::to_string));
    open_in_browser(&url)?;
    Ok(url)
}

/// An error that carries the viewer's own last words, which name the actual problem
/// (a folder that is not a MuMDIA result, a schema it does not read).
fn failure(what: &str, tail: &[String]) -> String {
    let said: Vec<&str> = tail
        .iter()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    if said.is_empty() {
        format!("{what}.")
    } else {
        format!("{what}:\n{}", said.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_address_is_read_from_the_serving_line_only() {
        let line = "mumdia-viewer: serving C:\\res\\run (run) at http://127.0.0.1:8050/AbC_12xyz/";
        assert_eq!(
            serving_url(line).as_deref(),
            Some("http://127.0.0.1:8050/AbC_12xyz/")
        );
        // The remote-server hint carries an address too, and must not be taken for it.
        assert_eq!(
            serving_url("remote server: ssh -L 8050:127.0.0.1:8050 <user>@<server>, then open http://127.0.0.1:8050/x/"),
            None
        );
        // Anything that is not a loopback http address is refused.
        assert_eq!(
            serving_url("mumdia-viewer: serving x (run) at http://0.0.0.0:8050/x/"),
            None
        );
        assert_eq!(
            serving_url("mumdia-viewer: serving x (run) at file:///etc/passwd"),
            None
        );
    }

    /// A running viewer is shown again unless a FASTA is asked for that it does not have.
    #[test]
    fn a_running_viewer_is_replaced_only_for_a_fasta_it_lacks() {
        // No FASTA asked for (History, for a folder without one): keep what runs.
        assert!(serves(None, None));
        assert!(serves(Some("a.fasta"), None));
        // The same FASTA: nothing to gain from a restart.
        assert!(serves(Some("a.fasta"), Some("a.fasta")));
        // Started without it, or with another one: only a new viewer can show it.
        assert!(!serves(None, Some("a.fasta")));
        assert!(!serves(Some("a.fasta"), Some("b.fasta")));
    }

    #[test]
    fn only_a_whole_loopback_address_is_opened() {
        for ok in [
            "http://127.0.0.1:8050/AbC_12xyz/",
            "http://127.0.0.1:8050/a-b_c.d~e/f/",
            "http://127.0.0.1:1/",
            "http://127.0.0.1:65535",
            "http://127.0.0.1:8050",
        ] {
            assert!(is_local_url(ok), "{ok}");
        }
        for bad in [
            // Another host, with the loopback address as the user name.
            "http://127.0.0.1:80@evil.example/",
            "http://127.0.0.1:@evil.example/",
            "http://127.0.0.1:8050/@evil.example/",
            "http://127.0.0.1:x@evil.example:80/",
            // Another host that begins the same way.
            "http://127.0.0.1:8050.evil.example/",
            "http://127.0.0.1:8050evil.example/",
            "http://127.0.0.1.evil.example:8050/",
            "http://127.0.0.11:8050/",
            // Not a port.
            "http://127.0.0.1:/x/",
            "http://127.0.0.1:0/",
            "http://127.0.0.1:65536/",
            "http://127.0.0.1:123456/",
            "http://127.0.0.1:+80/",
            "http://127.0.0.1:80:80/",
            "http://127.0.0.1/",
            // Anything the viewer's address never has.
            "http://127.0.0.1:8050/x?next=http://evil.example/",
            "http://127.0.0.1:8050/x#frag",
            "http://127.0.0.1:8050/%40evil.example",
            "http://127.0.0.1:8050/x\\y",
            "http://127.0.0.1:8050/x y",
            "http://127.0.0.1:8050/x\"&calc",
            "http://127.0.0.1:8050/x'",
            "http://127.0.0.1:8050/x\r\nHost: evil.example",
            "http://127.0.0.1:8050/x\u{0}",
            "http://127.0.0.1:8050/\u{e9}",
            " http://127.0.0.1:8050/x/",
            "https://127.0.0.1:8050/x/",
            "HTTP://127.0.0.1:8050/x/",
            "http://localhost:8050/x/",
            "",
        ] {
            assert!(!is_local_url(bad), "{bad:?}");
            assert!(open_in_browser(bad).is_err(), "{bad:?}");
            // (The serving line is trimmed before it is judged, so not the padded one.)
            if bad.trim() == bad {
                let line = format!("mumdia-viewer: serving x (run) at {bad}");
                assert_eq!(serving_url(&line), None, "{bad:?}");
            }
        }
    }

    /// A registered viewer is found and stopped, and one replaced under the same folder is
    /// stopped and reaped. Opt-in with `MUMDIA_TEST_KILL=1`, like `run`'s `kill_tree` test
    /// and for its reason: this kills real processes.
    #[test]
    fn a_registered_viewer_is_stopped_and_a_replaced_one_reaped() {
        if std::env::var("MUMDIA_TEST_KILL").ok().as_deref() != Some("1") {
            eprintln!("MUMDIA_TEST_KILL=1 not set; skipping");
            return;
        }
        let sleeper = || {
            let mut cmd = if cfg!(windows) {
                let mut c = Command::new("ping");
                c.args(["-n", "60", "127.0.0.1"]);
                c
            } else {
                let mut c = Command::new("sleep");
                c.arg("60");
                c
            };
            cmd.stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap()
        };
        let viewers = Viewers::default();
        let first = sleeper();
        let first_id = first.id();
        viewers.register("folder".into(), first, "http://127.0.0.1:1/a/".into(), None);
        assert!(viewers.any_running());
        // The same folder again: the first is gone by the time this returns.
        let started = Instant::now();
        viewers.register(
            "folder".into(),
            sleeper(),
            "http://127.0.0.1:1/b/".into(),
            None,
        );
        assert!(started.elapsed() < Duration::from_secs(30));
        {
            let m = viewers.live.lock().unwrap();
            assert_eq!(m.len(), 1);
            assert_ne!(m["folder"].child.id(), first_id);
            assert_eq!(m["folder"].url, "http://127.0.0.1:1/b/");
        }
        assert!(viewers.any_running());
        viewers.stop_all();
        assert!(!viewers.any_running());
    }

    #[test]
    fn the_viewer_is_started_with_utf8_output() {
        let cmd = viewer_command(
            Path::new("python"),
            "D:/Données_µ/run",
            None,
            Some(Path::new("mumdia")),
        );
        let env: BTreeMap<String, String> = cmd
            .get_envs()
            .filter_map(|(k, v)| {
                Some((
                    k.to_string_lossy().into_owned(),
                    v?.to_string_lossy().into_owned(),
                ))
            })
            .collect();
        assert_eq!(env.get("PYTHONUTF8").map(String::as_str), Some("1"));
        assert_eq!(
            env.get("PYTHONIOENCODING").map(String::as_str),
            Some("utf-8")
        );
        assert_eq!(env.get("PYTHONUNBUFFERED").map(String::as_str), Some("1"));
        assert_eq!(env.get("MUMDIA_BIN").map(String::as_str), Some("mumdia"));
        // The folder reaches the child as it is, not as a lossy rendering.
        let args: Vec<&std::ffi::OsStr> = cmd.get_args().collect();
        assert_eq!(args[2], std::ffi::OsStr::new("D:/Données_µ/run"));
    }

    /// The address line of a viewer whose folder name its Python wrote in cp1252 is still
    /// found, and the lines after it are still read.
    #[test]
    fn the_address_is_found_in_a_cp1252_line() {
        let mut bytes = b"mumdia-viewer: serving C:/Donn".to_vec();
        bytes.push(0xE9);
        bytes.extend_from_slice(b"es_");
        bytes.push(0xB5);
        bytes.extend_from_slice(b"/run01 (run) at http://127.0.0.1:8050/AbC/\r\n");
        bytes.extend_from_slice(b" * Serving Flask app\n");
        let mut lines = Vec::new();
        childio::for_each_line_lossy(&bytes[..], |l| lines.push(l));
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert_eq!(
            serving_url(&lines[0]).as_deref(),
            Some("http://127.0.0.1:8050/AbC/")
        );
        assert_eq!(lines[1], " * Serving Flask app");
    }

    #[test]
    fn opening_without_the_environment_says_where_to_install_it() {
        if components::managed_python(Env::Visdia).is_file() {
            return; // installed on this machine; the refusal path is not reachable
        }
        let err = open(&Viewers::default(), ".", None).unwrap_err();
        assert!(err.contains("Setup"), "{err}");
    }

    /// The real thing: start visDIA from the managed environment on a MuMDIA results
    /// folder, fetch its page, and stop it. Needs the environment installed and
    /// `MUMDIA_TEST_VISDIA_DIR` naming a results folder; `MUMDIA_TEST_VISDIA_FASTA` adds
    /// the restart with a FASTA.
    #[test]
    #[ignore]
    fn a_results_folder_is_served_and_stopped() {
        use std::io::{Read, Write};
        let Some(dir) = std::env::var_os("MUMDIA_TEST_VISDIA_DIR") else {
            return;
        };
        std::env::set_var("MUMDIA_VIEWER_NO_BROWSER", "1");
        let viewers = Viewers::default();
        let dir = dir.to_string_lossy().to_string();
        let url = open(&viewers, &dir, None).expect("the viewer starts");
        assert!(is_local_url(&url), "{url}");
        // A second open of the same folder reuses the running viewer.
        assert_eq!(open(&viewers, &dir, None).unwrap(), url);
        assert!(viewers.any_running());

        let rest = url.trim_start_matches("http://");
        let (host, path) = rest.split_once('/').unwrap();
        let mut s = std::net::TcpStream::connect(host).unwrap();
        write!(
            s,
            "GET /{path} HTTP/1.0
Host: {host}

"
        )
        .unwrap();
        let mut body = String::new();
        s.read_to_string(&mut body).unwrap();
        assert!(
            body.starts_with("HTTP/1.1 200") || body.starts_with("HTTP/1.0 200"),
            "{}",
            &body[..body.len().min(200)]
        );

        // With `MUMDIA_TEST_VISDIA_FASTA`: asking for a FASTA the running viewer was not
        // started with replaces it, and the new one is then shown again with or without
        // the FASTA being asked for.
        if let Some(fasta) = std::env::var_os("MUMDIA_TEST_VISDIA_FASTA") {
            let fasta = fasta.to_string_lossy().to_string();
            let with = open(&viewers, &dir, Some(&fasta)).expect("the viewer starts again");
            assert_ne!(with, url, "a new viewer, at a new address");
            assert_eq!(open(&viewers, &dir, None).unwrap(), with);
            assert_eq!(open(&viewers, &dir, Some(&fasta)).unwrap(), with);
            let live = viewers.live.lock().unwrap().len();
            assert_eq!(live, 1, "the viewer without the FASTA was stopped");
        }

        viewers.stop_all();
        assert!(!viewers.any_running());
        assert!(
            std::net::TcpStream::connect(host).is_err(),
            "the server is gone"
        );
    }

    #[test]
    fn a_failure_carries_what_the_viewer_said() {
        let msg = failure(
            "visDIA exited (exit code: 1)",
            &["".into(), "mumdia-viewer: x is not a MuMDIA result".into()],
        );
        assert!(
            msg.ends_with("mumdia-viewer: x is not a MuMDIA result"),
            "{msg}"
        );
        assert_eq!(failure("visDIA stopped", &[]), "visDIA stopped.");
    }
}
