//! Reading a child process's piped output, and making Python children write UTF-8.
//!
//! Every child this application starts with piped output (the engine, visDIA, uv,
//! DIA-NN) is read here, line by line, on a thread of its own. Two rules hold for all of
//! them.
//!
//! The output is read as bytes and decoded lossily. `BufRead::lines` returns an error on
//! the first line that is not valid UTF-8, and `.map_while(Result::ok)` then ended the
//! loop, which dropped the reader and closed the pipe. On Windows a Python child writes
//! a piped stdout in the ANSI code page (cp1252), so a results folder named
//! `Données_µ` printed a `0xB5` byte, the reader stopped, and the child's next write to
//! the closed pipe failed with `OSError: [Errno 22] Invalid argument` (issue #281). The
//! same applied to the engine, whose Python workers inherit its stdout and stderr.
//!
//! The reader never stops before the end of the stream. A pipe nobody drains fills up and
//! stalls the child; a pipe that is closed makes its next write fail.
//!
//! [`python_utf8`] removes the cause for Python children: with `PYTHONIOENCODING=utf-8`
//! (and `PYTHONUTF8=1`) Python writes UTF-8 to a pipe whatever the code page is.

use std::io::{BufRead, BufReader, ErrorKind, Read};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long the readers of a child that has ended are waited for. What it wrote last
/// arrives within milliseconds; anything longer is a grandchild that still holds the pipe,
/// and may hold it for ever.
pub const DRAIN_GRACE: Duration = Duration::from_secs(2);

/// Wait, for at most `grace`, for the reader threads of a child that has ended, so that
/// its last lines are in the log before the log is read for an outcome or an error
/// message. Returns whether every reader finished; the others go on draining unwatched.
pub fn join_within(readers: Vec<JoinHandle<()>>, grace: Duration) -> bool {
    let deadline = Instant::now() + grace;
    while readers.iter().any(|r| !r.is_finished()) {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    for r in readers {
        let _ = r.join();
    }
    true
}

/// Run `cmd` to its end and return what it wrote, standard output then standard error, or
/// `None` when it did not start or was still running after `timeout` (and was killed).
///
/// Both streams are drained on threads of their own while the child runs. Waiting for the
/// exit first and reading afterwards stalls any child that writes more than a pipe holds:
/// it blocks on the write, never exits, and a working program is reported as one that
/// timed out.
pub fn output_within(cmd: &mut Command, timeout: Duration) -> Option<String> {
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    let mut parts = Vec::new();
    let mut readers = Vec::new();
    for stream in [
        child
            .stdout
            .take()
            .map(|s| Box::new(s) as Box<dyn Read + Send>),
        child
            .stderr
            .take()
            .map(|s| Box::new(s) as Box<dyn Read + Send>),
    ]
    .into_iter()
    .flatten()
    {
        let part = Arc::new(Mutex::new(String::new()));
        parts.push(Arc::clone(&part));
        readers.push(std::thread::spawn(move || {
            for_each_line_lossy(stream, |line| {
                if let Ok(mut p) = part.lock() {
                    p.push_str(&line);
                    p.push('\n');
                }
            });
        }));
    }
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) | Err(_) => break,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
        }
    }
    join_within(readers, DRAIN_GRACE);
    Some(
        parts
            .iter()
            .map(|p| p.lock().map(|p| p.clone()).unwrap_or_default())
            .collect(),
    )
}

/// Call `each` with every line of `stream`, decoded as UTF-8 with invalid bytes replaced,
/// until the stream ends. A trailing `\n` or `\r\n` is removed. A line that is not valid
/// UTF-8 is passed on with U+FFFD in place of the bad bytes, never skipped and never the
/// end of the reading. Only the end of the stream, or a read error other than an
/// interruption (the child has gone), stops it.
pub fn for_each_line_lossy<R: Read>(stream: R, mut each: impl FnMut(String)) {
    let mut reader = BufReader::new(stream);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) => break,
            Ok(_) => {
                if buf.last() == Some(&b'\n') {
                    buf.pop();
                    if buf.last() == Some(&b'\r') {
                        buf.pop();
                    }
                }
                each(String::from_utf8_lossy(&buf).into_owned());
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
}

/// Make a Python child write its standard streams as UTF-8, whatever the console or ANSI
/// code page is. `PYTHONUTF8=1` is Python's UTF-8 mode (stdio, `open()` defaults and the
/// file-system encoding); `PYTHONIOENCODING=utf-8` covers the streams on an interpreter
/// that predates UTF-8 mode.
pub fn python_utf8(cmd: &mut Command) {
    cmd.env("PYTHONUTF8", "1").env("PYTHONIOENCODING", "utf-8");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(bytes: &[u8]) -> Vec<String> {
        let mut out = Vec::new();
        for_each_line_lossy(bytes, |l| out.push(l));
        out
    }

    #[test]
    fn a_cp1252_line_is_decoded_lossily_and_reading_goes_on() {
        // "µ" in cp1252 is the single byte 0xB5, which is not valid UTF-8.
        let mut bytes = b"mumdia-viewer: serving D:\\Donn".to_vec();
        bytes.push(0xE9); // cp1252 "é"
        bytes.extend_from_slice(b"es_");
        bytes.push(0xB5);
        bytes.extend_from_slice(b"\\run (run) at http://127.0.0.1:8050/tok/\r\n");
        bytes.extend_from_slice(b" * Serving Flask app 'x'\n");
        bytes.extend_from_slice(b"last line without newline");
        let got = lines(&bytes);
        assert_eq!(got.len(), 3, "{got:?}");
        assert!(got[0].contains('\u{FFFD}'), "{}", got[0]);
        assert!(
            got[0].ends_with("at http://127.0.0.1:8050/tok/"),
            "{}",
            got[0]
        );
        assert_eq!(got[1], " * Serving Flask app 'x'");
        assert_eq!(got[2], "last line without newline");
    }

    #[test]
    fn utf8_lines_are_unchanged() {
        let got = lines("D:\\Données_µ\\run\n\nzwei\n".as_bytes());
        assert_eq!(got, vec!["D:\\Données_µ\\run", "", "zwei"]);
    }

    #[test]
    fn a_failing_stream_ends_the_reading_without_a_panic() {
        struct Broken(bool);
        impl Read for Broken {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.0 {
                    return Err(std::io::Error::new(ErrorKind::BrokenPipe, "gone"));
                }
                self.0 = true;
                let line = b"one\n";
                buf[..line.len()].copy_from_slice(line);
                Ok(line.len())
            }
        }
        let mut out = Vec::new();
        for_each_line_lossy(Broken(false), |l| out.push(l));
        assert_eq!(out, vec!["one"]);
    }

    /// A child that writes far more than a pipe holds, on both streams, and then exits:
    /// this test itself, run again by name with `MUMDIA_TEST_CHATTY` set.
    #[test]
    fn a_child_that_fills_both_pipes_is_read_to_its_end() {
        const NAME: &str = "childio::tests::a_child_that_fills_both_pipes_is_read_to_its_end";
        if std::env::var_os("MUMDIA_TEST_CHATTY").is_some() {
            use std::io::Write;
            let line = "x".repeat(199);
            let (mut out, mut err) = (std::io::stdout().lock(), std::io::stderr().lock());
            for _ in 0..3000 {
                let _ = writeln!(out, "{line}");
                let _ = writeln!(err, "{line}");
            }
            let _ = writeln!(out, "the last line of standard output");
            let _ = writeln!(err, "the last line of standard error");
            return;
        }
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", NAME, "--nocapture", "--test-threads", "1"])
            .env("MUMDIA_TEST_CHATTY", "1")
            .stdin(Stdio::null());
        let started = Instant::now();
        let text = output_within(&mut cmd, Duration::from_secs(120))
            .expect("the child ends by itself once its output is read");
        assert!(text.len() > 1_000_000, "{} bytes", text.len());
        assert!(text.contains("the last line of standard output"));
        assert!(text.contains("the last line of standard error"));
        assert!(started.elapsed() < Duration::from_secs(100));
    }

    #[test]
    fn a_child_that_does_not_end_is_killed_at_the_timeout() {
        // `ping` is the portable "wait a while" on Windows (`timeout` needs a console).
        let mut cmd = if cfg!(windows) {
            let mut c = Command::new("ping");
            c.args(["-n", "60", "127.0.0.1"]);
            c
        } else {
            let mut c = Command::new("sleep");
            c.arg("60");
            c
        };
        cmd.stdin(Stdio::null());
        let started = Instant::now();
        assert_eq!(output_within(&mut cmd, Duration::from_millis(300)), None);
        assert!(started.elapsed() < Duration::from_secs(30));
        // A program that does not exist is not a hang either.
        let mut missing = Command::new("mumdia-no-such-program");
        assert_eq!(output_within(&mut missing, Duration::from_secs(5)), None);
    }

    #[test]
    fn readers_are_waited_for_only_so_long() {
        let quick = std::thread::spawn(|| {});
        assert!(join_within(vec![quick], Duration::from_secs(5)));
        // A reader whose pipe a grandchild still holds: given up on, not waited out.
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let stuck = std::thread::spawn(move || {
            let _ = rx.recv();
        });
        let started = Instant::now();
        assert!(!join_within(vec![stuck], Duration::from_millis(100)));
        assert!(started.elapsed() < Duration::from_secs(5));
        drop(tx);
    }

    #[test]
    fn python_children_are_told_to_write_utf8() {
        let mut cmd = Command::new("never-run");
        python_utf8(&mut cmd);
        let env: Vec<(String, String)> = cmd
            .get_envs()
            .filter_map(|(k, v)| {
                Some((
                    k.to_string_lossy().into_owned(),
                    v?.to_string_lossy().into_owned(),
                ))
            })
            .collect();
        assert!(env.contains(&("PYTHONUTF8".into(), "1".into())), "{env:?}");
        assert!(
            env.contains(&("PYTHONIOENCODING".into(), "utf-8".into())),
            "{env:?}"
        );
    }
}
