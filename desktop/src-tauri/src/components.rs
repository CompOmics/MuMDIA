//! Installing and detecting the Python analysis components.
//!
//! # Why this exists at all
//!
//! MuMDIA runs with no Python: the native predictors and the `native_tda` rescorer
//! are the shipped defaults. It is tempting to build a zero-dependency application
//! on that basis. The recorded numbers say otherwise -- on the same file, the fully
//! native FASTA path returns about 1,213 report rows against about 10,300 for the
//! imported-library workflow with DeepLC and neural rescoring. Two things differ
//! between those, the library source as well as the predictors, so the gap is not
//! attributable to Python alone; it is large enough to settle the design. An
//! application that avoids installing Python ships the weak path, so this one
//! installs it, and `preflight` refuses to search without it.
//!
//! # Why `uv` and not conda
//!
//! Reading `env/mumdia-deeplc.yml`, conda contributes `python=3.11` and `pip`, and
//! every dependency that matters is already pip. `uv` supplies the interpreter as
//! well, as one self-contained binary, so "install Miniconda first, create two
//! environments, then edit the config to point at the right interpreters" -- the
//! step where an external user gives up -- disappears entirely.
//!
//! # One environment, and the role it cannot cover
//!
//! Rescoring, DeepLC and match-between-runs share one interpreter happily, and that
//! is the whole recommended workflow. MS2PIP cannot join them: at the versions this
//! project tests, `deeplc==4.4.0` needs `sqlalchemy>=2` through `psm-utils` and
//! `ms2pip==4.0.0` needs `sqlalchemy<2`, which `uv` reports as unsatisfiable.
//!
//! This was checked rather than assumed, and the assumption was wrong. `ms2pip>=4.1`
//! does resolve alongside DeepLC, but MS2PIP's version changes predicted fragment
//! intensities, so taking that upgrade to simplify packaging would trade a
//! convenience for a results change. MS2PIP therefore gets its own environment,
//! installed only on request, and it is needed only for FASTA-mode library building
//! with predicted intensities.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};

use serde::Serialize;

/// Where the managed environment lives, and the state of the last install.
#[derive(Serialize, Clone, Debug, Default)]
pub struct Status {
    /// Absolute path to the managed interpreter, if it exists.
    pub python: Option<String>,
    /// True when that interpreter has everything every role needs, at the pinned
    /// versions, and its packages load (`load_check` is `ok`).
    pub complete: bool,
    /// Modules the managed interpreter cannot import.
    pub missing: Vec<String>,
    /// Versions of the packages whose version changes results.
    pub versions: std::collections::BTreeMap<String, String>,
    /// `idle` | `installing` | `done` | `failed`
    pub install_status: String,
    pub install_log: Vec<String>,
    pub error: Option<String>,
    /// Whether a bundled `uv` was found, without which nothing can be installed.
    pub uv: Option<String>,
    /// Packages this application pins exactly whose installed version differs, as
    /// `name installed -> pinned`, and packages pinned to a source URL (`name @ url`) that
    /// were installed from another one, as `name <installed commit> -> <pinned commit>`. Non-empty means the environment is not `complete`:
    /// the engine refuses a DeepLC below its floor (4.5.0 since 2026-09-28), so an
    /// environment installed by an older release would import cleanly and then fail
    /// every search that needs DeepLC. Installing again upgrades it in place.
    pub outdated: Vec<String>,
    /// The real import of the packages (`loadcheck`): empty when it has not run for this
    /// interpreter (nothing installed, or a package missing), otherwise `running`, `ok` or
    /// `failed`. Only `ok` leaves the environment `complete`.
    pub load_check: String,
    /// Why the real import failed, as the interface shows it, when it did.
    pub load_error: Option<String>,
    /// How many lines were ever added to `install_log`, which is capped by dropping the
    /// oldest: the elevated helper (`crate::elevate`) streams the lines added since it last
    /// looked.
    #[serde(skip)]
    pub log_seq: u64,
}

/// Every module the primary environment must provide.
///
/// This is the union of what the rescore, DeepLC and match-between-runs roles
/// import: the whole recommended workflow. MS2PIP is deliberately absent -- it
/// cannot share an environment with DeepLC (see the module documentation) and lives
/// in its own, which `MS2PIP_MODULES` describes.
///
/// Kept here rather than asked of the engine because it is needed BEFORE any
/// configuration exists: the setup screen runs on first launch, when there is
/// nothing to point `doctor` at. `doctor --json` remains the authority once a
/// configuration is in play, and the application shows that too.
const REQUIRED_MODULES: &[&str] = &[
    "deeplc",
    "torch",
    "psm_utils",
    "mokapot",
    "sklearn",
    "numpy",
    "pandas",
    "pyarrow",
];

/// The optional MS2PIP environment's modules.
const MS2PIP_MODULES: &[&str] = &["ms2pip", "numpy", "pandas"];

/// The optional visDIA environment's modules: the viewer and the stack it serves with.
const VISDIA_MODULES: &[&str] = &["mumdia_viewer", "dash", "duckdb", "pyarrow"];

/// Which managed environment a call is about.
///
/// Two exist because they must: MS2PIP and DeepLC cannot share one. Everything else
/// about them is identical, so the create-and-install path is written once.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Env {
    /// Rescoring, DeepLC and match-between-runs: the recommended workflow.
    Primary,
    /// MS2PIP, for FASTA-mode library building with predicted intensities.
    Ms2pip,
    /// visDIA, the results viewer behind "Open in visDIA". Separate so its Dash and
    /// DuckDB pins never meet the analysis packages.
    Visdia,
}

impl Env {
    /// The id the interface and the command line use (`primary`, `ms2pip`, `visdia`).
    pub fn id(self) -> &'static str {
        match self {
            Env::Primary => "primary",
            Env::Ms2pip => "ms2pip",
            Env::Visdia => "visdia",
        }
    }

    /// The environment an id names.
    pub fn from_id(id: &str) -> Option<Env> {
        [Env::Primary, Env::Ms2pip, Env::Visdia]
            .into_iter()
            .find(|e| e.id() == id)
    }

    fn dir_name(self) -> &'static str {
        match self {
            Env::Primary => "python",
            Env::Ms2pip => "python-ms2pip",
            Env::Visdia => "python-visdia",
        }
    }

    fn requirements_name(self) -> &'static str {
        match self {
            Env::Primary => "console-requirements.txt",
            Env::Ms2pip => "console-ms2pip-requirements.txt",
            Env::Visdia => "console-visdia-requirements.txt",
        }
    }

    pub fn modules(self) -> &'static [&'static str] {
        match self {
            Env::Primary => REQUIRED_MODULES,
            Env::Ms2pip => MS2PIP_MODULES,
            Env::Visdia => VISDIA_MODULES,
        }
    }

    /// Python version for this environment. MS2PIP pulls `pandas<2`, which has no
    /// cp312 wheel, which is why both stay on 3.11; visDIA needs 3.11 or newer and takes
    /// the same.
    fn python_version(self) -> &'static str {
        "3.11"
    }
}

/// Packages whose version is worth reporting, because it changes results.
const REPORT_VERSIONS: &[&str] = &[
    "deeplc",
    "torch",
    "mokapot",
    "ms2pip",
    "numpy",
    "mumdia-viewer",
];

/// Lowercase hex of a digest.
///
/// `sha2` 0.11 returns `hybrid_array::Array` from `finalize()` rather than the old
/// `GenericArray`, and that type does not implement `LowerHex`, so the `format!("{:x}",
/// ..)` this replaced stopped compiling. Writing the bytes out keeps the string
/// identical, which matters: these digests are compared against published checksums and
/// used as cache directory names, so a changed spelling would reject good downloads and
/// miss every existing cache entry.
pub fn hex(bytes: impl AsRef<[u8]>) -> String {
    use std::fmt::Write as _;
    bytes.as_ref().iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// Per-user application data: predicted libraries, saved settings, and (exported to the
/// engine) caches, temporary files and model downloads. The storage folder chosen on the
/// Setup screen, else the default folder (`crate::storage`). Per-user in both scopes.
///
/// Never beside the executable: on Windows that is under Program Files, which a normal
/// user cannot write to.
pub fn data_dir() -> PathBuf {
    crate::storage::storage_dir()
}

/// Where the managed Python environments and the downloaded tools (ThermoRawFileParser,
/// DIA-NN) live.
///
/// In the user scope, the default per-user folder, unless the user moved them with the
/// storage folder (`crate::storage`), because a moved environment has to be installed
/// again. This is the default because an installer that needs administrator rights to
/// finish its first run is not the easy installation this exists to provide.
///
/// In the machine scope, which the administrator chose in the installer
/// (`crate::scope`), `components\` in the program folder, shared by every user and changed
/// only by an administrator ([`install`] asks Windows for permission through
/// `crate::elevate`).
pub fn tools_dir() -> PathBuf {
    crate::storage::tools_dir()
}

/// Where the components of this process are: each user's folder or the program folder.
pub fn scope() -> crate::scope::Scope {
    crate::storage::layout().scope
}

/// Whether changing the components needs an administrator: they are in the program folder
/// and this process cannot write there. Never inside the elevated helper itself, which
/// checked that it can write before it started, so an installation cannot ask for
/// elevation from an elevated process in a loop.
pub fn needs_administrator(layout: &crate::storage::Layout) -> bool {
    layout.scope == crate::scope::Scope::Machine
        && !crate::elevate::in_helper()
        && crate::storage::writable_without_creating(&layout.tools).is_err()
}

/// The folder in the program folder that keeps the elevated helper's logs, which every
/// user can read (`crate::elevate`).
pub const LOGS_DIR_NAME: &str = "logs";

/// Whether this process may be changing the program folder with an administrator's
/// rights: the elevated helper (`crate::elevate`), or any process in the machine scope,
/// which installs there itself when an administrator started it elevated.
///
/// What such a process installs is run by every user of the computer, and what it starts
/// runs as the administrator. The user who asked for it, or anything running as that
/// user, still chooses its environment variables and its working folder, so nothing that
/// decides which program runs or which packages are installed is taken from them:
/// `uv` only from beside the application ([`find_uv`]), Python isolated
/// ([`isolate_python`]), `uv` without the user's settings and with its cache in the
/// program folder ([`machine_uv_env`]), and Windows' own tools from the system directory
/// Windows reports (`vcruntime::win::system_dir`).
fn hardened() -> bool {
    // `scope::current` and not [`scope`]: asked before every Python start, and that one
    // reads `storage.json` each time.
    crate::elevate::in_helper() || crate::scope::current() == crate::scope::Scope::Machine
}

/// Whether a variable is one Python reads about itself (`PYTHONPATH`, `PYTHONSTARTUP`,
/// `PYTHONHOME`, ...) or `uv` reads as a setting (`UV_INDEX_URL`, `UV_CACHE_DIR`,
/// `UV_CONFIG_FILE`, ...). Names are compared without case, as Windows does.
fn names_a_python_or_uv_setting(name: &std::ffi::OsStr) -> bool {
    let name = name.to_string_lossy().to_ascii_uppercase();
    name.starts_with("PYTHON") || name.starts_with("UV_")
}

/// Remove from `cmd` every variable of this process for which `drop` holds.
fn scrub_env(cmd: &mut std::process::Command, drop: impl Fn(&std::ffi::OsStr) -> bool) {
    for (name, _) in std::env::vars_os() {
        if drop(&name) {
            cmd.env_remove(name);
        }
    }
}

/// Make `cmd`, a Python that has no arguments yet, ignore the environment and the
/// folders of whoever started this process: `-I` leaves out the `PYTHON*` variables, the
/// user's own site-packages and the script and working folders from the module path. The
/// variables are removed as well, for a Python that starts another. An environment's own
/// packages are still found: that is `pyvenv.cfg`, not a variable.
///
/// Without it `PYTHONPATH` decided what `python -m compileall` ran, as administrator.
pub fn isolate_python(cmd: &mut std::process::Command) {
    scrub_env(cmd, names_a_python_or_uv_setting);
    cmd.arg("-I");
}

/// A command for a managed environment's interpreter, isolated ([`isolate_python`]) in a
/// process that may be acting for every user ([`hardened`]).
fn python_command(python: &Path) -> std::process::Command {
    let mut cmd = crate::engine::command(python);
    if hardened() {
        isolate_python(&mut cmd);
    }
    cmd
}

/// The `uv` settings of an installation into the program folder, `tools`.
///
/// - `UV_PYTHON_INSTALL_DIR`: the interpreter `uv venv` downloads goes beside the
///   environments. By default it goes to the installing user's own roaming folder, and an
///   environment refers to its interpreter by absolute path, so every other user would get
///   an environment whose interpreter they cannot read.
/// - `UV_PYTHON_PREFERENCE=only-managed`: never base the environment on a Python found on
///   the installing administrator's `PATH` or in their profile, for the same reason.
/// - `UV_LINK_MODE=copy`: `uv` hard-links packages from its cache by default, and a hard
///   link shares the file's permissions with the cache copy in the administrator's
///   profile, which other users cannot read. A copy takes the program folder's.
///
/// Not `UV_COMPILE_BYTECODE`: uv's compile step writes a script into its cache first, and
/// on Windows that write failed once with `os error 1224` (a file another process had
/// mapped) and failed the whole installation of packages that were already in place.
/// [`compile_bytecode`] compiles afterwards instead, where a failure is only a warning.
///
/// Two more, which like `UV_LINK_MODE` are set in the machine scope alone
/// (`MACHINE_ONLY_UV`), where the installation runs with an administrator's rights for
/// every user:
///
/// - `UV_CACHE_DIR`: the package cache in the program folder too. `uv` installs from its
///   cache, which is otherwise in the installing user's profile (or wherever that user's
///   storage folder or `UV_CACHE_DIR` says), where that user can change what is installed
///   for everyone.
/// - `UV_NO_CONFIG`: no `uv.toml` or `pyproject.toml` from the user's settings or the
///   working folder, which can name another package index.
///
/// Set over anything in the environment: each of them is needed for the installation to
/// work for the other users.
pub fn machine_uv_env(tools: &Path) -> Vec<(&'static str, std::ffi::OsString)> {
    vec![
        (
            "UV_PYTHON_INSTALL_DIR",
            tools
                .join(crate::storage::UV_PYTHON_SUBDIR)
                .into_os_string(),
        ),
        ("UV_PYTHON_PREFERENCE", "only-managed".into()),
        ("UV_LINK_MODE", "copy".into()),
        (
            "UV_CACHE_DIR",
            tools.join(crate::storage::UV_CACHE_SUBDIR).into_os_string(),
        ),
        ("UV_NO_CONFIG", "1".into()),
    ]
}

/// The [`machine_uv_env`] settings a user-scope installation does not take: there the
/// cache and the settings are the user's own, as is everything they install.
const MACHINE_ONLY_UV: &[&str] = &["UV_LINK_MODE", "UV_CACHE_DIR", "UV_NO_CONFIG"];

/// Give `cmd`, a `uv` command, where it keeps its files for an installation into `tools`.
///
/// In the user scope: the storage folder's cache when one was chosen
/// (`storage::apply`), and the interpreter in the application's own folder, never from
/// elsewhere: an environment based on a Python that is later removed stops starting
/// ([`base_interpreter_gone`]).
///
/// In the machine scope: nothing of the user's. Every `UV_*` and `PYTHON*` variable of
/// this process is removed, the storage folder is not consulted, and all of
/// [`machine_uv_env`] is set.
fn uv_env(cmd: &mut std::process::Command, tools: &Path, machine: bool) {
    if machine {
        scrub_env(cmd, names_a_python_or_uv_setting);
    } else {
        crate::storage::apply(cmd);
    }
    for (k, v) in machine_uv_env(tools) {
        if machine || !MACHINE_ONLY_UV.contains(&k) {
            cmd.env(k, v);
        }
    }
}

/// The folder of the interpreter an environment was created from: the `home` line of its
/// `pyvenv.cfg`, which `uv venv` writes. `None` when the file or the line is missing.
pub fn interpreter_home(venv: &Path) -> Option<PathBuf> {
    let text = std::fs::read_to_string(venv.join("pyvenv.cfg")).ok()?;
    text.lines().find_map(|line| {
        let (key, value) = line.split_once('=')?;
        (key.trim().eq_ignore_ascii_case("home") && !value.trim().is_empty())
            .then(|| PathBuf::from(value.trim()))
    })
}

/// Why the environment `venv` cannot start although its `python.exe` exists, or `None`.
///
/// On Windows a uv environment's `python.exe` is a launcher for the interpreter named by
/// the `home` line of `pyvenv.cfg`. When that interpreter is deleted (uv's own folder
/// cleaned, a roaming profile reset), every call fails with "uv trampoline failed to spawn
/// Python", while the environment still looks installed. `uv venv --allow-existing`
/// repoints it at a fresh interpreter, so Install repairs it without the packages.
pub fn base_interpreter_gone(venv: &Path) -> Option<String> {
    if !cfg!(windows) {
        return None;
    }
    let home = interpreter_home(venv)?;
    (!home.join("python.exe").is_file()).then(|| {
        format!(
            "The Python this environment was made from ({}) is gone, so the environment              cannot start. Press Install to repair it.",
            home.display()
        )
    })
}

/// What [`compile_bytecode`] compiles for the environment `venv`: its packages, and the
/// standard library of the interpreter it was created from. Windows layout, the only one
/// with a machine scope.
pub fn bytecode_dirs(venv: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![venv.join("Lib").join("site-packages")];
    if let Some(home) = interpreter_home(venv) {
        dirs.push(home.join("Lib"));
    }
    dirs.into_iter().filter(|d| d.is_dir()).collect()
}

/// The arguments of `python -m compileall` for `dirs`: quiet but for errors, every
/// processor, and test folders left out, because some packages ship test data written for
/// another Python version, which never compiles and is never imported.
pub fn compileall_args(dirs: &[PathBuf]) -> Vec<std::ffi::OsString> {
    let mut args: Vec<std::ffi::OsString> = ["-m", "compileall", "-q", "-j", "0", "-x"]
        .iter()
        .map(Into::into)
        .collect();
    args.push(r"[\\/]tests?[\\/]".into());
    args.extend(dirs.iter().map(|d| d.as_os_str().to_owned()));
    args
}

/// Compile an environment in the program folder to bytecode, so that no user has to.
///
/// Users cannot write the `__pycache__` folders there, so a module without its bytecode
/// is compiled again in memory on every import, by every user. That only costs time:
/// a module that does not compile here is compiled when imported, as it would have been
/// anyway. A failure is therefore returned as the warning to log, never as a failed
/// installation.
pub fn compile_bytecode(python: &Path, venv: &Path) -> Result<(), String> {
    let dirs = bytecode_dirs(venv);
    if dirs.is_empty() {
        return Ok(());
    }
    // Always isolated: this runs only for the program folder, with an administrator's
    // rights, and `-m compileall` would otherwise be whatever `PYTHONPATH` finds first.
    let mut cmd = crate::engine::command(python);
    isolate_python(&mut cmd);
    let out = cmd
        .args(compileall_args(&dirs))
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("could not run {}: {e}", python.display()))?;
    if out.status.success() {
        return Ok(());
    }
    let mut text = String::from_utf8_lossy(&out.stdout).to_string();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    Err(format!(
        "some modules were not compiled ahead ({}); they are compiled when they are \
         imported instead, which only makes that import slower: {}",
        out.status,
        crate::loadcheck::tail(&text, 3)
    ))
}

/// The folders whose permissions an installation of `venv` into the program folder,
/// `tools`, resets: the environment itself and the interpreters `uv` keeps beside it.
/// Not the whole of `tools`: the other environments are not this installation's, and
/// resetting tens of thousands of their files took minutes per installation.
pub fn permission_dirs(tools: &Path, venv: &Path) -> Vec<PathBuf> {
    [
        venv.to_path_buf(),
        tools.join(crate::storage::UV_PYTHON_SUBDIR),
    ]
    .into_iter()
    .filter(|d| d.is_dir())
    .collect()
}

/// Give every file under `dir` the permissions it inherits from the program folder
/// (`icacls <dir> /reset /T /Q`), so every user can read and run what an
/// administrator installed there.
///
/// Belt and braces beside [`machine_uv_env`]: a file created elsewhere and renamed into
/// the program folder keeps the permissions of the folder it was created in, and that is
/// a user's profile for anything a tool unpacks in its temporary folder first. Windows
/// only; elsewhere there is no machine scope and nothing to do.
///
/// Without `/C`, so the first file it cannot reset stops it with a failing exit code and
/// the installation is reported as failed. The folder is checked first, because icacls
/// treats a path that does not exist as a pattern that matches nothing and succeeds.
pub fn reset_permissions(dir: &Path) -> Result<(), String> {
    if !dir.is_dir() {
        return Err(format!(
            "the permissions of {} could not be reset: it is not a folder",
            dir.display()
        ));
    }
    #[cfg(windows)]
    {
        // From the system directory Windows reports, not `%SystemRoot%`: this runs with
        // an administrator's rights, and the variable is the user's to set.
        let icacls = crate::vcruntime::win::system_dir().join("icacls.exe");
        let out = crate::engine::command(&icacls)
            .arg(dir)
            .args(["/reset", "/T", "/Q"])
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("could not run icacls: {e}"))?;
        if out.status.success() {
            return Ok(());
        }
        let mut text = String::from_utf8_lossy(&out.stdout).to_string();
        text.push_str(&String::from_utf8_lossy(&out.stderr));
        Err(format!(
            "the permissions of {} could not be reset, so other users may not be able to \
             read the components ({}): {}",
            dir.display(),
            out.status,
            crate::loadcheck::tail(&text, 3)
        ))
    }
    #[cfg(not(windows))]
    {
        Ok(())
    }
}

pub fn venv_dir(env: Env) -> PathBuf {
    tools_dir().join(env.dir_name())
}

/// The interpreter inside a managed environment, whether or not it exists yet.
pub fn managed_python(env: Env) -> PathBuf {
    let v = venv_dir(env);
    if cfg!(windows) {
        v.join("Scripts").join("python.exe")
    } else {
        v.join("bin").join("python")
    }
}

/// Point an engine child process at every tool this application manages.
///
/// # Why this is needed at all
///
/// The engine resolves `"auto"` interpreters from `MUMDIA_PYTHON_*`, then an
/// activated conda/virtualenv, then `PATH` (`python.rs::candidates`). It does not
/// know about this application's data directory and should not: the engine is
/// usable without it.
///
/// So without this, an environment installed by the Setup screen was invisible to
/// every search it was installed for. `preflight` reported the components ready,
/// the run started, and the engine's own discovery fell through to whatever
/// `python` happened to be on `PATH` -- which is either absent, or present and
/// lacking DeepLC and torch. Under `rescore.strict = true` that is a failure hours
/// in; without it, a silent downgrade to `native_tda`.
///
/// Every engine invocation must go through this, `doctor` included, or the
/// application asks one question of an engine that can see the environment and
/// another of one that cannot, and gets inconsistent answers.
pub fn stamp_env(cmd: &mut std::process::Command) {
    // Per-role rather than the blanket `MUMDIA_PYTHON`, because the two
    // environments are not interchangeable: MS2PIP cannot share the primary one.
    let primary = managed_python(Env::Primary);
    if primary.is_file() && base_interpreter_gone(&venv_dir(Env::Primary)).is_none() {
        // IM2Deep is installed into the primary environment (`console-requirements.txt`).
        for var in [
            "MUMDIA_PYTHON_RESCORE",
            "MUMDIA_PYTHON_DEEPLC",
            "MUMDIA_PYTHON_IM2DEEP",
        ] {
            cmd.env(var, &primary);
        }
    }
    let ms2pip = managed_python(Env::Ms2pip);
    if ms2pip.is_file() && base_interpreter_gone(&venv_dir(Env::Ms2pip)).is_none() {
        cmd.env("MUMDIA_PYTHON_MS2PIP", &ms2pip);
    }
    // The Thermo .raw converter -- but only if it RUNS.
    //
    // The engine accepts `MUMDIA_THERMO_PARSER` on `is_file()` alone
    // (`raw::locate`), and `ensure_mzml` falls back to msconvert only when locating
    // the Thermo parser returns an error. So exporting a half-unpacked or
    // non-startable converter made `locate_parser` succeed, which made the msconvert
    // fallback unreachable and killed the run inside a converter that never worked --
    // while `ConvertConfig::msconvert`'s own documentation promises it is "the Thermo
    // fallback when no ThermoRawFileParser is found".
    if let Some(p) = runnable_thermo_parser() {
        cmd.env("MUMDIA_THERMO_PARSER", p);
    }
    // The engine's Python workers inherit its stdout and stderr, which this application
    // reads. Without this a worker writes them in the ANSI code page on Windows, and a
    // path with a non-ASCII character in it is not UTF-8 by the time it reaches the log
    // (issue #281). Only the streams: `PYTHONUTF8` would also change the default
    // encoding of every `open()` in every worker, which the engine sets per worker where
    // it is wanted. Never over a value the user set.
    if std::env::var_os("PYTHONIOENCODING").is_none() {
        cmd.env("PYTHONIOENCODING", "utf-8");
    }
    // The storage folder's caches, temporary files and model downloads, when one was
    // chosen on the Setup screen; never over a variable the user set.
    crate::storage::apply(cmd);
}

/// Mark a `mumdia doctor` call as a question about the configuration (which roles it
/// needs, which converters it finds), so the engine skips its real import of every
/// interpreter's packages. That import costs seconds per role, these calls sit on paths
/// the user waits on, and the managed environments get their own (`loadcheck`). An
/// environment variable rather than `--no-import-check` so that an engine from before the
/// flag, found on PATH, still answers instead of rejecting the argument.
pub fn skip_doctor_import_check(cmd: &mut std::process::Command) {
    cmd.env("MUMDIA_DOCTOR_IMPORT_CHECK", "0");
}

/// Where a managed ThermoRawFileParser is unpacked.
pub fn thermo_dir() -> PathBuf {
    tools_dir().join(THERMO_DIR_NAME)
}

/// Shared with [`inventory`], which offers to remove this directory.
pub const THERMO_DIR_NAME: &str = "ThermoRawFileParser";

/// The managed ThermoRawFileParser, but only when it actually executes.
///
/// `thermo_parser` answers "is it on disk", which is the right question for showing
/// install state. This answers "will it convert", which is the only question worth
/// putting in an environment variable the engine treats as an explicit choice.
///
/// Every engine call asks, so a success is remembered for the same file and modified
/// time; a failure is not, so a one-off timeout is probed again.
pub fn runnable_thermo_parser() -> Option<PathBuf> {
    static OK: std::sync::Mutex<Option<(PathBuf, std::time::SystemTime)>> =
        std::sync::Mutex::new(None);
    let p = thermo_parser()?;
    let modified = std::fs::metadata(&p).and_then(|m| m.modified()).ok();
    let mut ok = OK.lock().unwrap_or_else(|e| e.into_inner());
    if modified.is_some() && ok.as_ref().map(|(q, t)| (q, Some(*t))) == Some((&p, modified)) {
        return Some(p);
    }
    if !crate::thermo::runs(&p) {
        return None;
    }
    *ok = modified.map(|t| (p.clone(), t));
    Some(p)
}

/// The managed ThermoRawFileParser executable, if it is installed.
pub fn thermo_parser() -> Option<PathBuf> {
    thermo_parser_in(&thermo_dir())
}

/// The ThermoRawFileParser executable in `dir`, if there is one: [`thermo_parser`] for a
/// folder that is not the installed one yet (`thermo::replace_with_unpacked`).
pub fn thermo_parser_in(dir: &Path) -> Option<PathBuf> {
    for name in ["ThermoRawFileParser.exe", "ThermoRawFileParser"] {
        let c = dir.join(name);
        if c.is_file() {
            return Some(c);
        }
    }
    None
}

/// Locate `uv`: bundled beside the application first, then whatever is on PATH.
///
/// PATH is accepted because a developer very likely has it already, and refusing to
/// use it would mean nobody could test this without building a bundle. Never in a
/// process that may be installing into the program folder (`hardened`): PATH is the
/// user's, and the `uv` found there would run as the administrator.
pub fn find_uv() -> Option<PathBuf> {
    find_uv_on(std::env::var_os("PATH").filter(|_| !hardened()).as_deref())
}

/// [`find_uv`] with the PATH to fall back on, or `None` for the bundled `uv` alone.
fn find_uv_on(path: Option<&std::ffi::OsStr>) -> Option<PathBuf> {
    let exe_name = if cfg!(windows) { "uv.exe" } else { "uv" };
    // Same reasoning as the engine lookup: an AppImage's resources are not beside
    // the executable, and only the shell knows where they are.
    if let Some(res) = crate::engine::resource_dir() {
        for cand in [res.join("binaries").join(exe_name), res.join(exe_name)] {
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for cand in [dir.join(exe_name), dir.join("binaries").join(exe_name)] {
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    std::env::split_paths(path?)
        .map(|d| d.join(exe_name))
        .find(|p| p.is_file())
}

/// The two requirement sets, compiled in for the same reason as the settings
/// schema: a file that is not a file cannot go missing from a bundle, and these
/// change only when the application itself is rebuilt.
const REQUIREMENTS_PRIMARY: &str = include_str!("../../../env/console-requirements.txt");
const REQUIREMENTS_MS2PIP: &str = include_str!("../../../env/console-ms2pip-requirements.txt");
const REQUIREMENTS_VISDIA: &str = include_str!("../../../env/console-visdia-requirements.txt");

/// The compiled-in requirements of `env`.
fn requirements_text(env: Env) -> &'static str {
    match env {
        Env::Primary => REQUIREMENTS_PRIMARY,
        Env::Ms2pip => REQUIREMENTS_MS2PIP,
        Env::Visdia => REQUIREMENTS_VISDIA,
    }
}

/// The pinned packages of `requirements` that the environment does not match: an exact
/// pin (`name==version`) whose installed version in `versions` differs, as
/// `name installed -> pinned`, and a URL pin (`name @ url`) whose installed source in
/// `urls` (the package's `direct_url.json`) is another URL, as
/// `name <installed> -> <pinned>`, each shortened to its commit when it has one. A package
/// that is not among the reported versions or URLs, or pinned another way, is not compared.
fn outdated_pins(
    requirements: &str,
    versions: &std::collections::BTreeMap<String, String>,
    urls: &std::collections::BTreeMap<String, String>,
) -> Vec<String> {
    let mut out = Vec::new();
    for line in requirements.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if let Some((name, pinned)) = line.split_once(" @ ") {
            let (name, pinned) = (name.trim().to_ascii_lowercase(), pinned.trim());
            if let Some(installed) = urls.get(&name) {
                if installed != pinned {
                    out.push(format!(
                        "{name} {} -> {}",
                        short_source(installed),
                        short_source(pinned)
                    ));
                }
            }
            continue;
        }
        let Some((name, pinned)) = line.split_once("==") else {
            continue;
        };
        let (name, pinned) = (name.trim().to_ascii_lowercase(), pinned.trim());
        if name.is_empty() || name.contains(|c: char| " ;[<>!~".contains(c)) {
            continue;
        }
        if let Some(installed) = versions.get(&name) {
            if installed != pinned {
                out.push(format!("{name} {installed} -> {pinned}"));
            }
        }
    }
    out
}

/// Write the requirements for `env` where `uv` can read them, and return the path.
///
/// Into the managed data directory rather than a temporary file, so that when an
/// installation fails the exact input is still on disk to look at.
pub fn requirements(env: Env) -> Result<PathBuf, String> {
    let text = requirements_text(env);
    let dir = tools_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let path = dir.join(env.requirements_name());
    std::fs::write(&path, text).map_err(|e| format!("could not write {}: {e}", path.display()))?;
    Ok(path)
}

/// Ask an interpreter which of `modules` it cannot import.
///
/// One process for the whole list: nine separate probes cost about a second each on
/// Windows, which is long enough to be visible on a screen that exists to feel
/// responsive.
fn missing_modules(python: &Path, modules: &[&str]) -> Result<Vec<String>, String> {
    let script = format!(
        "import importlib.util as u\n\
         print('\\n'.join(m for m in {:?} if u.find_spec(m) is None))",
        modules
    );
    let out = python_command(python)
        .args(["-c", &script])
        .output()
        .map_err(|e| format!("could not run {}: {e}", python.display()))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect())
}

/// A source URL as the user can read it: the commit of a GitHub archive or `@`-pinned
/// URL, shortened to seven characters, otherwise the URL itself.
fn short_source(url: &str) -> String {
    let tail = url.rsplit(['/', '@']).next().unwrap_or(url);
    let stem = tail.strip_suffix(".zip").unwrap_or(tail);
    if stem.len() >= 7 && stem.chars().all(|c| c.is_ascii_hexdigit()) {
        stem[..7].to_string()
    } else {
        url.to_string()
    }
}

/// The source URL each of `packages` was installed from, as its `direct_url.json` records
/// it (a package installed from an index has none and is left out).
fn direct_urls(python: &Path, packages: &[&str]) -> std::collections::BTreeMap<String, String> {
    let script = format!(
        "import importlib.metadata as m, json\n\
         for name in {:?}:\n\
         \x20   try:\n\
         \x20       d = m.distribution(name).read_text('direct_url.json')\n\
         \x20       if d: print(name, json.loads(d).get('url', ''))\n\
         \x20   except Exception: pass",
        packages
    );
    let mut out = std::collections::BTreeMap::new();
    if let Ok(o) = python_command(python).args(["-c", &script]).output() {
        for line in String::from_utf8_lossy(&o.stdout).lines() {
            if let Some((k, v)) = line.trim().split_once(' ') {
                if !v.is_empty() {
                    out.insert(k.to_string(), v.to_string());
                }
            }
        }
    }
    out
}

fn versions(python: &Path, modules: &[&str]) -> std::collections::BTreeMap<String, String> {
    let script = format!(
        "import importlib.metadata as m\n\
         for name in {:?}:\n\
         \x20   try: print(name, m.version(name))\n\
         \x20   except Exception: pass",
        modules
    );
    let mut out = std::collections::BTreeMap::new();
    if let Ok(o) = python_command(python).args(["-c", &script]).output() {
        for line in String::from_utf8_lossy(&o.stdout).lines() {
            if let Some((k, v)) = line.trim().split_once(' ') {
                out.insert(k.to_string(), v.to_string());
            }
        }
    }
    out
}

/// Inspect a managed environment as it stands.
pub fn status_of(env: Env) -> Status {
    let mut s = Status {
        install_status: "idle".into(),
        uv: find_uv().map(|p| p.display().to_string()),
        ..Default::default()
    };
    let py = managed_python(env);
    let gone = base_interpreter_gone(&venv_dir(env));
    if !py.is_file() || gone.is_some() {
        s.missing = env.modules().iter().map(|m| m.to_string()).collect();
        s.error = gone;
        return s;
    }
    s.python = Some(py.display().to_string());
    match missing_modules(&py, env.modules()) {
        Ok(missing) => {
            s.complete = missing.is_empty();
            s.missing = missing;
            if s.complete {
                // `sklearn` is imported as `sklearn` but distributed as
                // `scikit-learn`, so ask metadata for the name pip knows.
                s.versions = versions(&py, REPORT_VERSIONS);
                let urls = direct_urls(&py, REPORT_VERSIONS);
                s.outdated = outdated_pins(requirements_text(env), &s.versions, &urls);
                s.complete = s.outdated.is_empty();
            }
        }
        Err(e) => {
            s.error = Some(e);
            s.missing = env.modules().iter().map(|m| m.to_string()).collect();
        }
    }
    s
}

/// Why a search cannot start on `s`, an environment that is not `complete`: the sentence
/// the pre-flight check shows.
pub fn blocker(s: &Status) -> String {
    match s.load_check.as_str() {
        "running" => "The analysis components are still being tested (a real import of \
                      DeepLC and PyTorch, which takes a few seconds). Try again in a moment."
            .into(),
        "failed" => format!(
            "The analysis components are installed but cannot be used: {}",
            s.load_error
                .as_deref()
                .unwrap_or("their packages do not load")
        ),
        _ if s.error.is_some() => s.error.clone().unwrap_or_default(),
        _ => format!(
            "The analysis components are not installed{}.",
            if s.missing.is_empty() {
                String::new()
            } else {
                format!(" (missing {})", s.missing.join(", "))
            }
        ),
    }
}

/// The last real import of one environment's packages (`loadcheck`), and what it was
/// run against.
#[derive(Clone, Debug)]
struct Probe {
    /// The interpreter and the package versions the result belongs to (`probe_key`). A
    /// result for another key is stale: the environment was replaced or upgraded.
    key: String,
    /// `None` while the import runs.
    outcome: Option<crate::loadcheck::Outcome>,
}

/// What a probe result belongs to. The versions are part of it, so an environment that
/// was upgraded in place is tested again.
fn probe_key(s: &Status) -> String {
    let mut key = s.python.clone().unwrap_or_default();
    for (k, v) in &s.versions {
        key.push_str(&format!("|{k}={v}"));
    }
    key
}

/// Fold the real-import result into a status from `status_of`. Returns true when no
/// result exists for this interpreter yet, so the caller should start one.
///
/// Only an environment `find_spec` and the pins call complete is tested: a missing or
/// outdated package is already reported, and installing again is the fix for those.
fn apply_probe(s: &mut Status, probe: Option<&Probe>) -> bool {
    if !s.complete || s.python.is_none() {
        return false;
    }
    let key = probe_key(s);
    let current = probe.filter(|p| p.key == key);
    match current.map(|p| &p.outcome) {
        None => {
            s.complete = false;
            s.load_check = "running".into();
            true
        }
        Some(None) => {
            s.complete = false;
            s.load_check = "running".into();
            false
        }
        Some(Some(outcome)) => {
            match crate::loadcheck::report(outcome) {
                None => s.load_check = "ok".into(),
                Some((message, log)) => {
                    s.complete = false;
                    s.load_check = "failed".into();
                    s.load_error = Some(message.clone());
                    if s.error.is_none() {
                        s.error = Some(message);
                    }
                    if s.install_status == "idle" {
                        // Found on an environment that was already there: the log card
                        // shows the traceback, as it would after an installation.
                        s.install_status = "failed".into();
                        s.install_log = log;
                    }
                }
            }
            false
        }
    }
}

/// Run the real import for `env`'s interpreter. Blocking; callers put it on a thread.
fn run_probe(env: Env, python: &Path) -> crate::loadcheck::Outcome {
    crate::loadcheck::probe(
        python_command(python),
        env.modules(),
        crate::loadcheck::TIMEOUT,
    )
}

/// Shared, mutable install state so the interface can poll while it runs.
#[derive(Default)]
pub struct Installer {
    primary: Mutex<Status>,
    ms2pip: Mutex<Status>,
    visdia: Mutex<Status>,
    /// The real-import results, by environment directory name. Shared with the threads
    /// that compute them, and kept for the session: the import costs seconds, so it runs
    /// once per environment and version set rather than on every refresh.
    probes: Arc<Mutex<std::collections::BTreeMap<&'static str, Probe>>>,
}

impl Installer {
    fn slot(&self, env: Env) -> &Mutex<Status> {
        match env {
            Env::Primary => &self.primary,
            Env::Ms2pip => &self.ms2pip,
            Env::Visdia => &self.visdia,
        }
    }

    /// Add one line to `env`'s installation log, dropping the oldest beyond 2000.
    fn push_log(&self, env: Env, line: String) {
        if let Ok(mut s) = self.slot(env).lock() {
            push_line(&mut s, line);
        }
    }

    /// The lines added to `env`'s log since `seen` (updated), and the state as it stands.
    /// For the elevated helper, which prints an installation's log as it grows.
    pub fn log_since(&self, env: Env, seen: &mut u64) -> (Vec<String>, Status) {
        let Ok(s) = self.slot(env).lock() else {
            return (Vec::new(), Status::default());
        };
        let fresh = s
            .log_seq
            .saturating_sub(*seen)
            .min(s.install_log.len() as u64) as usize;
        *seen = s.log_seq;
        let lines = s.install_log[s.install_log.len() - fresh..].to_vec();
        (lines, s.clone())
    }

    /// Forget a finished installation's outcome, after its files were removed.
    ///
    /// `refresh` preserves a terminal `done` or `failed` on purpose (see below), so
    /// without this a removed environment would keep reporting itself installed until
    /// the application restarted.
    pub fn forget(&self, env: Env) {
        if let Ok(mut p) = self.probes.lock() {
            p.remove(env.dir_name());
        }
        if let Ok(mut s) = self.slot(env).lock() {
            *s = status_of(env);
        }
    }

    /// Test again whether an environment's packages load, after the user changed
    /// something outside the application (installed the Visual C++ runtime, for one).
    ///
    /// Forgets the last result and the failure it caused; the next `refresh` starts a new
    /// import in the background.
    pub fn recheck(&self, env: Env) -> Result<(), String> {
        if self.busy(env) {
            return Err("an installation is running; it tests the packages when it ends".into());
        }
        if let Ok(mut p) = self.probes.lock() {
            p.remove(env.dir_name());
        }
        if let Ok(mut s) = self.slot(env).lock() {
            *s = Status::default();
            s.install_status = "idle".into();
        }
        Ok(())
    }

    /// Fold the real-import result into `fresh`, starting the import on a thread of its
    /// own when this interpreter has none yet. Never blocks on Python.
    fn with_probe(&self, env: Env, fresh: &mut Status) {
        let Ok(mut probes) = self.probes.lock() else {
            return;
        };
        if !apply_probe(fresh, probes.get(env.dir_name())) {
            return;
        }
        let key = probe_key(fresh);
        let python = PathBuf::from(fresh.python.clone().unwrap_or_default());
        probes.insert(
            env.dir_name(),
            Probe {
                key: key.clone(),
                outcome: None,
            },
        );
        drop(probes);
        let shared = Arc::clone(&self.probes);
        std::thread::spawn(move || {
            let outcome = run_probe(env, &python);
            if let Ok(mut p) = shared.lock() {
                // Recorded only if nothing newer replaced the entry meanwhile.
                if p.get(env.dir_name()).is_some_and(|e| e.key == key) {
                    p.insert(
                        env.dir_name(),
                        Probe {
                            key,
                            outcome: Some(outcome),
                        },
                    );
                }
            }
        });
    }

    /// Whether an installation is running, without probing the interpreter.
    ///
    /// `refresh` spawns Python to ask what it can import, which is far too expensive
    /// for a guard that runs before every removal.
    pub fn busy(&self, env: Env) -> bool {
        self.slot(env)
            .lock()
            .map(|s| s.install_status == "installing")
            .unwrap_or(false)
    }

    /// Refresh one environment from disk. Cheap enough to call whenever the screen
    /// is shown.
    pub fn refresh(&self, env: Env) -> Status {
        // An installation tests the packages itself when it ends (`record_outcome`);
        // starting the environment's Python underneath it would test a half-written one.
        if self.busy(env) {
            if let Ok(s) = self.slot(env).lock() {
                return s.clone();
            }
        }
        let mut fresh = status_of(env);
        self.with_probe(env, &mut fresh);
        if let Ok(mut s) = self.slot(env).lock() {
            *s = carry_outcome(&s, fresh);
            return s.clone();
        }
        fresh
    }

    /// Mark `env` as installing before `install` returns to the interface, so the first
    /// status poll after the click already says "installing", for every environment
    /// alike. Refuses a second installation of the same environment.
    fn begin(&self, env: Env) -> Result<(), String> {
        {
            let mut s = self
                .slot(env)
                .lock()
                .map_err(|_| "internal state is poisoned".to_string())?;
            if s.install_status == "installing" {
                return Err("an installation is already running".into());
            }
            s.install_status = "installing".into();
            s.install_log.clear();
            s.error = None;
        }
        // The environment is about to change, so the last real-import result no longer
        // describes it.
        if let Ok(mut p) = self.probes.lock() {
            p.remove(env.dir_name());
        }
        Ok(())
    }
}

/// Append `line` to an installation log, keeping the newest 2000 lines.
fn push_line(s: &mut Status, line: String) {
    s.install_log.push(line);
    s.log_seq += 1;
    if s.install_log.len() > 2000 {
        let drop = s.install_log.len() - 2000;
        s.install_log.drain(0..drop);
    }
}

/// A refreshed status, `fresh` from disk, with what an installation put in `prev`.
///
/// Anything an installation put there outlives a refresh. Keeping only "installing"
/// lost the outcome: the install thread would set "done", the next refresh would
/// overwrite it with the "idle" a fresh probe carries, and a caller watching for the
/// transition would wait for ever.
fn carry_outcome(prev: &Status, fresh: Status) -> Status {
    let mut s = fresh;
    s.log_seq = prev.log_seq;
    if prev.install_status != "idle" && !prev.install_status.is_empty() {
        s.install_status = prev.install_status.clone();
        s.install_log = prev.install_log.clone();
        // A failure message is part of the outcome and must survive too.
        if s.error.is_none() {
            s.error = prev.error.clone();
        }
    }
    s
}

/// Create the managed environment and install everything into it.
///
/// Runs on its own thread and streams both streams into the shared log, because a
/// several-hundred-megabyte download with no visible progress is indistinguishable
/// from a hang.
///
/// In the machine scope, from a process that cannot write to the program folder, the
/// installation runs in an elevated copy of this application instead
/// ([`install_as_administrator`]); in the elevated copy, or in an application an
/// administrator started elevated, it runs here with [`machine_uv_env`] and ends with
/// [`compile_bytecode`] and [`reset_permissions`] on [`permission_dirs`].
pub fn install(installer: Arc<Installer>, env: Env) -> Result<(), String> {
    let layout = crate::storage::layout();
    if needs_administrator(&layout) {
        return install_as_administrator(installer, env);
    }
    let machine = layout.scope == crate::scope::Scope::Machine;
    let tools = layout.tools.clone();
    let uv = find_uv().ok_or_else(|| {
        if hardened() {
            "the installer component `uv` was not found beside the application (a `uv` on PATH \
             is not used to install into the program folder)"
                .to_string()
        } else {
            "the installer component `uv` was not found beside the application or on PATH"
                .to_string()
        }
    })?;
    let reqs = requirements(env)?;
    let venv = venv_dir(env);
    std::fs::create_dir_all(&tools)
        .map_err(|e| format!("cannot create {}: {e}", tools.display()))?;

    installer.begin(env)?;

    std::thread::spawn(move || {
        let log = |installer: &Installer, line: String| installer.push_log(env, line);

        // Two steps: an interpreter, then the packages. `uv venv` downloads a
        // standalone CPython if the machine has none, which is the whole point.
        let steps: Vec<(&str, Vec<String>)> = vec![
            (
                "creating the Python environment",
                vec![
                    "venv".into(),
                    // Without this, `uv venv` refuses a directory that already
                    // exists, so Install would fail for ever after the first
                    // attempt -- including after a FAILED attempt that left a
                    // partial environment behind, which is exactly when someone
                    // presses it again. `--clear` would also work but throws away
                    // a several-hundred-megabyte download to repair one package.
                    "--allow-existing".into(),
                    "--python".into(),
                    env.python_version().into(),
                    venv.display().to_string(),
                ],
            ),
            (
                "installing the analysis packages",
                vec![
                    "pip".into(),
                    "install".into(),
                    // Consider every index for every package, rather than stopping at
                    // the first index that happens to carry the name.
                    //
                    // `env/console-requirements.txt` adds the PyTorch CPU index for
                    // `torch==2.14.0+cpu`, and uv gives an `--extra-index-url` PRIORITY
                    // over PyPI. That index also carries an old vendored `setuptools`
                    // (<= 78.1.0), so under uv's default `first-index` strategy the
                    // resolver found `setuptools` there, never looked at PyPI, and the
                    // `setuptools>=83` line that closes PYSEC-2026-3447 made the whole
                    // environment unsatisfiable:
                    //
                    //   Because only setuptools<=78.1.0 is available and you require
                    //   setuptools>=83, we can conclude that your requirements are
                    //   unsatisfiable.
                    //
                    // That is the install failing on a first run, which is the only run
                    // most users get. `unsafe-best-match` is what uv's own PyTorch
                    // documentation prescribes here; the name is about dependency
                    // confusion between a trusted and an untrusted index, and both of
                    // these are first-party ones this application already downloads
                    // from. Resolved this way: setuptools 84.0.0 from PyPI, torch
                    // 2.14.0+cpu from the PyTorch index.
                    //
                    // `ci/check_console_envs.py` resolves both requirement files with
                    // this same flag, and asserts this argument is still here.
                    "--index-strategy".into(),
                    "unsafe-best-match".into(),
                    "--python".into(),
                    venv.display().to_string(),
                    "-r".into(),
                    reqs.display().to_string(),
                ],
            ),
        ];

        for (title, args) in steps {
            log(&installer, format!("== {title}"));
            let mut cmd = crate::engine::command(&uv);
            uv_env(&mut cmd, &tools, machine);
            cmd.args(&args)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(e) => {
                    if let Ok(mut s) = installer.slot(env).lock() {
                        s.install_status = "failed".into();
                        s.error = Some(format!("could not run uv: {e}"));
                    }
                    return;
                }
            };
            let mut readers = Vec::new();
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
                let installer = Arc::clone(&installer);
                readers.push(std::thread::spawn(move || {
                    // Lossy and to the end: a package build's Python writes in the
                    // code page, and a reader that stopped would close the pipe.
                    crate::childio::for_each_line_lossy(stream, |line| {
                        installer.push_log(env, line);
                    });
                }));
            }
            let ended = child.wait();
            // What `uv` wrote last is in the log before the outcome is: the elevated
            // helper stops printing the log the moment the status says the installation
            // ended, and the reason for a failure is in those last lines.
            crate::childio::join_within(readers, crate::childio::DRAIN_GRACE);
            match ended {
                Ok(st) if st.success() => {}
                Ok(st) => {
                    if let Ok(mut s) = installer.slot(env).lock() {
                        s.install_status = "failed".into();
                        s.error = Some(format!(
                            "{title} failed ({st}). The log above says why; a failed download \
                             can simply be retried."
                        ));
                    }
                    return;
                }
                Err(e) => {
                    if let Ok(mut s) = installer.slot(env).lock() {
                        s.install_status = "failed".into();
                        s.error = Some(format!("{title} could not be waited for: {e}"));
                    }
                    return;
                }
            }
        }

        if machine {
            log(
                &installer,
                "== compiling the packages, which no user can do later".into(),
            );
            if let Err(e) = compile_bytecode(&managed_python(env), &venv) {
                log(&installer, format!("warning: {e}"));
            }
            log(
                &installer,
                "== giving every user of this computer read access to the components".into(),
            );
            for dir in permission_dirs(&tools, &venv) {
                if let Err(e) = reset_permissions(&dir) {
                    if let Ok(mut s) = installer.slot(env).lock() {
                        s.install_status = "failed".into();
                        s.error = Some(e);
                    }
                    return;
                }
            }
        }

        record_outcome(&installer, env);
    });

    Ok(())
}

/// Install `env` into the program folder through an elevated copy of this application
/// (`crate::elevate`): Windows asks for permission, the elevated copy runs [`install`],
/// and its log is shown here as it grows. The packages are then tested by a real import
/// as this user, who is the one who has to be able to load them.
fn install_as_administrator(installer: Arc<Installer>, env: Env) -> Result<(), String> {
    installer.begin(env)?;
    std::thread::spawn(move || {
        installer.push_log(
            env,
            format!(
                "== installing into the program folder, {}, as administrator. Windows asks \
                 for permission.",
                tools_dir().display()
            ),
        );
        let ran = crate::elevate::run_helper(&[crate::elevate::INSTALL_FLAG, env.id()], &mut |l| {
            installer.push_log(env, l)
        });
        match ran {
            Ok(()) => record_outcome(&installer, env),
            Err(e) => {
                if let Ok(mut s) = installer.slot(env).lock() {
                    s.install_status = "failed".into();
                    s.error = Some(e);
                }
            }
        }
    });
    Ok(())
}

/// After the packages were installed: check that they are all there and that they load,
/// and publish the outcome.
fn record_outcome(installer: &Installer, env: Env) {
    let log = |installer: &Installer, line: String| installer.push_log(env, line);
    // Verify rather than assume: uv exiting zero says the packages resolved, not
    // that the interpreter can load them. That takes two checks. `status_of` asks
    // `find_spec`, which locates each package without executing it, so it reports a
    // package that is absent and nothing more. It cannot see one that is installed
    // but does not load: a torch whose DLLs fail to initialise (on Windows, for want
    // of the Visual C++ runtime) passes it, and the first search then stops minutes
    // in. The real import (`loadcheck`) is the second check, and it is the one that
    // catches that.
    let mut fresh = status_of(env);
    if fresh.complete {
        log(
            installer,
            "== checking that the packages load (a real import, deeplc first)".into(),
        );
        let python = PathBuf::from(fresh.python.clone().unwrap_or_default());
        let outcome = run_probe(env, &python);
        if let Ok(mut p) = installer.probes.lock() {
            p.insert(
                env.dir_name(),
                Probe {
                    key: probe_key(&fresh),
                    outcome: Some(outcome.clone()),
                },
            );
        }
        match crate::loadcheck::report(&outcome) {
            None => {
                fresh.load_check = "ok".into();
                log(installer, "all packages load".into());
            }
            Some((message, lines)) => {
                // The heading is already in the log.
                for line in lines.into_iter().skip(1) {
                    log(installer, line);
                }
                fresh.complete = false;
                fresh.load_check = "failed".into();
                fresh.load_error = Some(message);
            }
        }
    }
    if let Ok(mut s) = installer.slot(env).lock() {
        let log_so_far = s.install_log.clone();
        let seq = s.log_seq;
        *s = fresh;
        s.install_log = log_so_far;
        s.log_seq = seq;
        if s.complete {
            s.install_status = "done".into();
        } else {
            s.install_status = "failed".into();
            s.error = Some(match &s.load_error {
                Some(e) => e.clone(),
                None => format!(
                    "the packages installed but the interpreter still cannot import: {}",
                    s.missing.join(", ")
                ),
            });
        }
    }
}

// -- removing managed data ---------------------------------------------------
//
// # Why the application has to offer this
//
// Everything above is created at runtime under [`data_dir`] by the running
// application: two Python environments, the Thermo converter, an optionally
// downloaded DIA-NN, the predicted-library cache and the saved settings. The MSI
// removes exactly what it placed under Program Files, so an uninstall leaves all of
// it behind. Measured on one development machine: 8.9 GB, with nothing in the
// interface that could remove it.
//
// In the machine scope (`crate::scope`) the components are in `components\` in the
// program folder, but the MSI did not place them there either: an administrator's
// elevated copy of this application did, after the installation. So an uninstall leaves
// them too, and they are removed here, as administrator, like the rest.
//
// That the installer leaves it is not itself the bug. An upgrade reinstalls over the
// same data directory and reuses a several-hundred-megabyte download and a library
// cache that costs hours to rebuild, and an MSI "uninstall" also runs during some
// upgrade paths, so deleting either as a side effect of a version change would be
// worse than leaving files behind. The removal therefore lives here, where it is
// explicit, itemised with its size, and undone by reinstalling the component.

/// One removable piece of managed data.
#[derive(Serialize, Clone, Debug, PartialEq, Eq)]
pub struct Removable {
    /// Stable key the interface passes back to [`remove`].
    pub id: String,
    pub label: String,
    /// What is lost, and what getting it back costs.
    pub detail: String,
    /// Absolute paths this item covers. Every one of them exists.
    pub paths: Vec<String>,
    pub bytes: u64,
    /// Removing this discards work measured in hours rather than minutes, so the
    /// interface warns rather than merely confirming.
    pub costly: bool,
    /// In the program folder, shared by every user of the computer (the machine scope):
    /// removing it removes it for everyone, and needs an administrator.
    pub shared: bool,
}

/// The items that are installed components rather than the user's own data: in the
/// machine scope these are the program folder's, and a user's own leftover copies of them
/// are offered as [`USER_COPY_PREFIX`] items.
pub const COMPONENT_IDS: &[&str] = &["primary", "ms2pip", "visdia", "thermo", "diann", "runtime"];

/// The id prefix of a component left in the user's own folder from before the components
/// moved to the program folder, which the application no longer uses.
pub const USER_COPY_PREFIX: &str = "user-";

/// Bytes under `p`: the file itself, or everything below a directory.
///
/// Links count as nothing and are never followed. A link into the user's own data
/// would otherwise inflate the figure shown on the confirmation, and worse, imply
/// that removing a component frees space it does not own.
fn size_on_disk(p: &Path) -> u64 {
    let Ok(md) = std::fs::symlink_metadata(p) else {
        return 0;
    };
    if md.file_type().is_symlink() {
        0
    } else if md.is_dir() {
        std::fs::read_dir(p)
            .map(|rd| rd.flatten().map(|e| size_on_disk(&e.path())).sum())
            .unwrap_or(0)
    } else {
        md.len()
    }
}

/// What this application has created under `root`, as removable items.
///
/// Only paths it writes itself are listed, each through the constant the module that
/// owns it exports, so a renamed directory cannot quietly become unremovable. An item
/// with nothing on disk is omitted: the interface shows what exists rather than a
/// catalogue of what could.
///
/// The environments and the downloaded tools are under `tools`, what the application
/// builds and saves under `data` (the storage folder), and the DIA-NN state under
/// `user_tools` (`crate::storage::Layout::user_tools`); without a storage folder and in the
/// user scope the three are the same directory.
fn inventory(tools: &Path, data: &Path, user_tools: &Path) -> Vec<Removable> {
    let root = tools;
    // The interpreter the environments were created from, where uv put it beside them
    // (always in the machine scope; in the user scope when they moved with the storage
    // folder), and the elevated helper's logs. Offered only once no environment is left,
    // because every environment needs the interpreter to run.
    let envs_left = [Env::Primary, Env::Ms2pip, Env::Visdia]
        .iter()
        .any(|e| root.join(e.dir_name()).exists());
    let runtime = if envs_left {
        Vec::new()
    } else {
        vec![
            root.join(crate::storage::UV_PYTHON_SUBDIR),
            // `uv`'s package cache, beside the environments in the machine scope
            // ([`machine_uv_env`]) and when they moved with the storage folder.
            root.join(crate::storage::UV_CACHE_SUBDIR),
            root.join(LOGS_DIR_NAME),
        ]
    };
    let items: Vec<(&str, &str, &str, bool, Vec<PathBuf>)> = vec![
        (
            "primary",
            "Required components",
            "The managed Python environment for retention-time modelling and rescoring. \
             Reinstalling it downloads a few hundred megabytes again.",
            false,
            vec![
                root.join(Env::Primary.dir_name()),
                root.join(Env::Primary.requirements_name()),
            ],
        ),
        (
            "ms2pip",
            "MS2PIP environment",
            "The optional second Python environment, needed only to build a library from \
             a FASTA with predicted fragment intensities.",
            false,
            vec![
                root.join(Env::Ms2pip.dir_name()),
                root.join(Env::Ms2pip.requirements_name()),
            ],
        ),
        (
            "visdia",
            "visDIA results viewer",
            "The optional Python environment behind \"Open in visDIA\". Your results are \
             not affected; the viewer only reads them.",
            false,
            vec![
                root.join(Env::Visdia.dir_name()),
                root.join(Env::Visdia.requirements_name()),
            ],
        ),
        (
            "thermo",
            "Thermo .raw converter",
            "ThermoRawFileParser, downloaded to convert Thermo .raw files to mzML. mzML \
             files it already produced are not affected.",
            false,
            vec![root.join(THERMO_DIR_NAME)],
        ),
        (
            "diann",
            "DIA-NN 1.8.1",
            "The copy of DIA-NN 1.8.1 that earlier versions of this application \
             downloaded. No feature uses it. A DIA-NN you installed yourself lives \
             elsewhere and is not touched.",
            false,
            vec![root.join(crate::diann::MANAGED_DIR_NAME)],
        ),
        (
            "runtime",
            "Python interpreter",
            "The Python the environments were created from, the downloaded packages kept \
             for the next installation, and the installation logs. Offered once no \
             environment uses it; installing an environment downloads it again.",
            false,
            runtime,
        ),
        (
            "libraries",
            "Predicted spectral libraries",
            "Libraries DIA-NN predicted from your FASTA files, kept so that the same \
             library is not predicted twice. Rebuilding one means running the prediction \
             again, which takes hours on a whole proteome.",
            true,
            vec![data.join(crate::diann::LIBRARY_CACHE_NAME)],
        ),
        (
            "settings",
            "Saved settings",
            "Configurations saved from the Settings screen, and the path of the DIA-NN you \
             located. A few kilobytes; searches and their results are untouched.",
            false,
            vec![
                data.join(crate::settings::CONFIG_DIR_NAME),
                user_tools.join(crate::diann::STATE_FILE_NAME),
            ],
        ),
    ];

    items
        .into_iter()
        .filter_map(|(id, label, detail, costly, paths)| {
            // `symlink_metadata` rather than `exists`, so a broken link is still
            // reported and can still be removed.
            let paths: Vec<PathBuf> = paths
                .into_iter()
                .filter(|p| std::fs::symlink_metadata(p).is_ok())
                .collect();
            if paths.is_empty() {
                return None;
            }
            Some(Removable {
                id: id.into(),
                label: label.into(),
                detail: detail.into(),
                bytes: paths.iter().map(|p| size_on_disk(p)).sum(),
                paths: paths.iter().map(|p| p.display().to_string()).collect(),
                costly,
                shared: false,
            })
        })
        .collect()
}

/// What [`removable`] lists for a layout: the inventory, and in the machine scope the
/// program folder's components marked `shared` plus the user's own leftover copies of
/// components from before the components moved there.
fn inventory_of(l: &crate::storage::Layout) -> Vec<Removable> {
    let mut items = inventory(&l.tools, &l.storage, &l.user_tools);
    if l.scope != crate::scope::Scope::Machine {
        return items;
    }
    for it in items.iter_mut() {
        it.shared = COMPONENT_IDS.contains(&it.id.as_str());
    }
    let leftovers = inventory(&l.default_root, &l.storage, &l.default_root)
        .into_iter()
        .filter(|r| COMPONENT_IDS.contains(&r.id.as_str()))
        .map(|mut r| {
            r.id = format!("{USER_COPY_PREFIX}{}", r.id);
            r.label = format!("{} (your own copy, no longer used)", r.label);
            r.detail = format!(
                "Installed in your own folder before the components on this computer moved \
                 to the program folder. MuMDIA uses the program folder's now, so this only \
                 takes space. {}",
                r.detail
            );
            r
        });
    items.extend(leftovers);
    items
}

/// Delete one inventory item under `tools`, `data` or `user_tools` (see [`inventory`]),
/// returning the bytes freed.
pub(crate) fn remove_in(
    tools: &Path,
    data: &Path,
    user_tools: &Path,
    id: &str,
) -> Result<u64, String> {
    let item = inventory(tools, data, user_tools)
        .into_iter()
        .find(|r| r.id == id)
        .ok_or_else(|| format!("`{id}` is not a removable component, or is not installed"))?;

    // A recursive delete driven by a string from the interface, so containment is
    // checked before anything is touched -- and checked on the real PARENT directory,
    // because canonicalising the item itself would follow a link and resolve to the
    // target this then deletes.
    // A root that does not exist holds no item, so it is simply not a candidate.
    let real_roots: Vec<PathBuf> = [tools, data, user_tools]
        .iter()
        .filter_map(|r| r.canonicalize().ok())
        .collect();
    let mut freed = 0u64;
    for path in &item.paths {
        let p = PathBuf::from(path);
        let parent = p
            .parent()
            .ok_or_else(|| format!("{path} has no parent directory"))?
            .canonicalize()
            .map_err(|e| format!("cannot resolve the parent of {path}: {e}"))?;
        if !real_roots.iter().any(|r| parent.starts_with(r)) {
            return Err(format!(
                "refusing to remove {path}: it resolves outside {} and {}",
                tools.display(),
                data.display()
            ));
        }
        let md =
            std::fs::symlink_metadata(&p).map_err(|e| format!("cannot inspect {path}: {e}"))?;
        if md.file_type().is_symlink() {
            return Err(format!(
                "refusing to remove {path}: it is a link, and this application creates none \
                 here, so what it points at is not this application's to delete"
            ));
        }
        freed += size_on_disk(&p);
        let done = if md.is_dir() {
            std::fs::remove_dir_all(&p)
        } else {
            std::fs::remove_file(&p)
        };
        done.map_err(|e| {
            format!(
                "could not remove {path}: {e}. Close whatever is holding it open -- on \
                 Windows a running Python or an open file manager window will -- and try \
                 again."
            )
        })?;
    }
    Ok(freed)
}

/// What this application has created under [`data_dir`], as removable items, and the
/// engine's own caches when they hold anything.
pub fn removable() -> Vec<Removable> {
    let mut items = inventory_of(&crate::storage::layout());
    items.extend(
        engine_cache_json(&["cache", "--json"])
            .ok()
            .and_then(|v| engine_caches_item(&v)),
    );
    items
}

/// Delete one removable item, returning the bytes freed.
///
/// Callers must first establish that nothing is using the files: an installation
/// writing into an environment, or a search reading from one.
pub fn remove(id: &str) -> Result<u64, String> {
    if id == ENGINE_CACHES_ID {
        return clear_engine_caches();
    }
    remove_with(&crate::storage::layout(), id)
}

/// [`remove`] for the folders of `l`.
fn remove_with(l: &crate::storage::Layout, id: &str) -> Result<u64, String> {
    if let Some(own) = id.strip_prefix(USER_COPY_PREFIX) {
        // A leftover copy exists only beside the program folder's, and only components.
        if l.scope != crate::scope::Scope::Machine || !COMPONENT_IDS.contains(&own) {
            return Err(format!(
                "`{id}` is not a removable component, or is not installed"
            ));
        }
        return remove_in(&l.default_root, &l.storage, &l.default_root, own);
    }
    remove_in(&l.tools, &l.storage, &l.user_tools, id)
}

/// Whether removing `id` needs an administrator: a component in the program folder, from
/// a process that cannot write there.
pub fn removal_needs_administrator(id: &str) -> bool {
    let l = crate::storage::layout();
    COMPONENT_IDS.contains(&id) && needs_administrator(&l)
}

/// [`remove`], through the elevated helper when the item is in the program folder and
/// this process cannot write there (`crate::elevate`). Returns the bytes freed.
pub fn remove_as_needed(id: &str) -> Result<u64, String> {
    if !removal_needs_administrator(id) {
        return remove(id);
    }
    let before = removable()
        .into_iter()
        .find(|r| r.id == id)
        .map(|r| r.bytes)
        .ok_or_else(|| format!("`{id}` is not a removable component, or is not installed"))?;
    crate::elevate::run_helper(&[crate::elevate::REMOVE_FLAG, id], &mut |_| {})?;
    Ok(before)
}

/// The `id` of the engine's caches among the [`removable`] items.
pub const ENGINE_CACHES_ID: &str = "engine_caches";

/// Run the engine with `args` (a `mumdia cache ... --json` call) and parse its JSON.
///
/// The engine's caches are not this module's files. On Linux and macOS they live in the
/// per-user cache directory, outside [`data_dir`], and on Windows in `cache\` inside it;
/// either way only the engine knows which names in them are its own (a key-named entry,
/// or a temporary directory derived from one), so the listing and the removal both ask
/// it rather than walking the directory here. An engine too old to have the command
/// prints no JSON, and the item is simply not offered.
fn engine_cache_json(args: &[&str]) -> Result<serde_json::Value, String> {
    let (exe, _) = crate::engine::resolve()?;
    let mut cmd = crate::engine::command(&exe);
    stamp_env(&mut cmd);
    let out = cmd
        .args(args)
        .output()
        .map_err(|e| format!("could not run the engine: {e}"))?;
    serde_json::from_slice(&out.stdout).map_err(|_| {
        String::from_utf8_lossy(&out.stderr)
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("the engine did not report its caches")
            .trim()
            .to_string()
    })
}

/// The removable item for `mumdia cache --json` output, or `None` when the caches hold
/// nothing (or the output is not that report).
fn engine_caches_item(v: &serde_json::Value) -> Option<Removable> {
    let caches = v.get("caches")?.as_array()?;
    let bytes: u64 = caches.iter().filter_map(|c| c.get("bytes")?.as_u64()).sum();
    let paths: Vec<String> = caches
        .iter()
        .filter(|c| c.get("entries").and_then(|e| e.as_u64()).unwrap_or(0) > 0)
        .filter_map(|c| c.get("dir")?.as_str().map(str::to_string))
        .collect();
    if bytes == 0 || paths.is_empty() {
        return None;
    }
    let limit = match v.get("max_bytes").and_then(|m| m.as_u64()) {
        Some(b) => format!("{:.0} GB", b as f64 / (1u64 << 30) as f64),
        None => "no limit".to_string(),
    };
    Some(Removable {
        id: ENGINE_CACHES_ID.into(),
        label: "Search caches".into(),
        detail: format!(
            "Libraries the engine built from FASTA files and the retention-time projections \
             DeepLC computed, kept so that a repeated search skips that work. The engine keeps \
             them within {limit} (MUMDIA_CACHE_MAX_GB), removing the least recently used first; \
             clearing them costs the next search the time to build them again."
        ),
        paths,
        bytes,
        costly: true,
        shared: false,
    })
}

/// `mumdia cache clear`: every entry of the engine's caches, returning the bytes freed.
fn clear_engine_caches() -> Result<u64, String> {
    let v = engine_cache_json(&["cache", "clear", "--json"])?;
    let failed: Vec<String> = v
        .get("failed")
        .and_then(|f| f.as_array())
        .map(|f| {
            f.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    if !failed.is_empty() {
        return Err(format!(
            "the engine could not remove {} cache entries ({}). Close whatever is holding \
             them open and try again.",
            failed.len(),
            failed.join("; ")
        ));
    }
    Ok(v.get("removed")
        .and_then(|r| r.get("bytes"))
        .and_then(|b| b.as_u64())
        .unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch data directory of this process's own, so two concurrent `cargo test`
    /// runs cannot delete each other's files.
    fn scratch(name: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("mumdia-inventory-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn file(p: &Path, bytes: usize) {
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(p, vec![b'x'; bytes]).unwrap();
    }

    #[test]
    fn the_engine_caches_are_offered_only_when_they_hold_something() {
        let report = |lib: (u64, u64), proj: (u64, u64)| {
            serde_json::json!({
                "root": "/home/u/.cache/mumdia",
                "root_source": "HOME",
                "max_bytes": 107374182400u64,
                "caches": [
                    {"field": "predict_frag.library_cache", "setting": "auto",
                     "dir": "/home/u/.cache/mumdia/libraries", "auto": true,
                     "entries": lib.0, "bytes": lib.1},
                    {"field": "rt_im_train.deeplc_projection_cache", "setting": "auto",
                     "dir": "/home/u/.cache/mumdia/deeplc_projections", "auto": true,
                     "entries": proj.0, "bytes": proj.1},
                ]
            })
        };
        assert!(engine_caches_item(&report((0, 0), (0, 0))).is_none());
        let item = engine_caches_item(&report((2, 3000), (0, 0))).expect("a non-empty cache");
        assert_eq!(item.id, ENGINE_CACHES_ID);
        assert_eq!(item.bytes, 3000);
        assert_eq!(
            item.paths,
            vec!["/home/u/.cache/mumdia/libraries".to_string()]
        );
        assert!(item.detail.contains("100 GB"), "{}", item.detail);
        let both = engine_caches_item(&report((1, 10), (1, 20))).unwrap();
        assert_eq!((both.bytes, both.paths.len()), (30, 2));
        // Anything that is not the report (an older engine's usage text) offers nothing.
        assert!(engine_caches_item(&serde_json::json!({"error": "x"})).is_none());
    }

    #[test]
    fn the_inventory_lists_only_what_is_on_disk() {
        let d = scratch("listing");
        assert!(
            inventory(&d, &d, &d).is_empty(),
            "an empty data directory has nothing to remove"
        );

        file(&d.join("python").join("pyvenv.cfg"), 10);
        file(&d.join("console-requirements.txt"), 5);
        file(
            &d.join(crate::diann::LIBRARY_CACHE_NAME)
                .join("abc")
                .join("lib_precursors.parquet"),
            100,
        );

        let inv = inventory(&d, &d, &d);
        let ids: Vec<&str> = inv.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["primary", "libraries"],
            "in a fixed order, only what exists"
        );

        let primary = &inv[0];
        assert_eq!(
            primary.bytes, 15,
            "the environment and its requirements file"
        );
        assert_eq!(primary.paths.len(), 2);
        assert!(!primary.costly);
        // The library cache is the one item whose loss is measured in hours.
        assert_eq!(inv[1].bytes, 100);
        assert!(
            inv[1].costly,
            "rebuilding a predicted library is a prediction, not a download"
        );

        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn removing_an_item_deletes_exactly_its_own_paths() {
        let d = scratch("removal");
        file(&d.join("python").join("lib").join("torch.so"), 2048);
        file(&d.join("console-requirements.txt"), 12);
        file(
            &d.join(crate::settings::CONFIG_DIR_NAME).join("my.json"),
            30,
        );

        let freed = remove_in(&d, &d, &d, "primary").unwrap();
        assert_eq!(freed, 2060, "everything the item covers, and nothing else");
        assert!(!d.join("python").exists());
        assert!(!d.join("console-requirements.txt").exists());
        // A neighbouring item is untouched, and is still offered.
        assert!(d
            .join(crate::settings::CONFIG_DIR_NAME)
            .join("my.json")
            .is_file());
        assert_eq!(
            inventory(&d, &d, &d)
                .iter()
                .map(|r| r.id.clone())
                .collect::<Vec<_>>(),
            vec!["settings".to_string()]
        );

        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn with_a_storage_folder_the_items_come_from_both_folders() {
        // The environments stay where they were installed; libraries and saved settings
        // follow the storage folder (`crate::storage`).
        let tools = scratch("two-roots-tools");
        let data = scratch("two-roots-data");
        file(&tools.join("python").join("pyvenv.cfg"), 10);
        file(&tools.join(crate::diann::STATE_FILE_NAME), 3);
        file(
            &data
                .join(crate::diann::LIBRARY_CACHE_NAME)
                .join("k")
                .join("lib_precursors.parquet"),
            100,
        );
        file(
            &data.join(crate::settings::CONFIG_DIR_NAME).join("a.json"),
            7,
        );
        // A library left in the default folder is not the storage folder's.
        file(
            &tools
                .join(crate::diann::LIBRARY_CACHE_NAME)
                .join("old")
                .join("x.parquet"),
            1000,
        );
        let inv = inventory(&tools, &data, &tools);
        let by = |id: &str| inv.iter().find(|r| r.id == id).cloned().unwrap();
        assert_eq!(by("primary").bytes, 10);
        assert_eq!(by("libraries").bytes, 100);
        assert_eq!(
            by("settings").bytes,
            10,
            "the saved settings and the DIA-NN state"
        );
        assert_eq!(remove_in(&tools, &data, &tools, "settings").unwrap(), 10);
        assert!(!data.join(crate::settings::CONFIG_DIR_NAME).exists());
        assert!(!tools.join(crate::diann::STATE_FILE_NAME).exists());
        assert_eq!(remove_in(&tools, &data, &tools, "libraries").unwrap(), 100);
        assert!(tools.join(crate::diann::LIBRARY_CACHE_NAME).exists());
        let _ = std::fs::remove_dir_all(&tools);
        let _ = std::fs::remove_dir_all(&data);
    }

    /// A machine-scope layout over scratch folders: the program folder's components,
    /// and a user's default folder.
    fn machine_layout(name: &str) -> crate::storage::Layout {
        let components = scratch(&format!("{name}-components"));
        let root = scratch(&format!("{name}-user"));
        crate::storage::Layout {
            default_root: root.clone(),
            storage: root.clone(),
            tools: components,
            user_tools: root,
            configured: false,
            move_environments: false,
            scope: crate::scope::Scope::Machine,
        }
    }

    #[test]
    fn in_the_machine_scope_the_components_are_shared_and_the_rest_is_the_users() {
        let l = machine_layout("machine-inventory");
        file(&l.tools.join("python").join("pyvenv.cfg"), 10);
        file(
            &l.tools
                .join(THERMO_DIR_NAME)
                .join("ThermoRawFileParser.exe"),
            20,
        );
        file(
            &l.tools
                .join(crate::storage::UV_PYTHON_SUBDIR)
                .join("py.exe"),
            30,
        );
        file(&l.user_tools.join(crate::diann::STATE_FILE_NAME), 3);
        file(
            &l.storage
                .join(crate::settings::CONFIG_DIR_NAME)
                .join("a.json"),
            7,
        );
        // A copy the user installed before the components moved to the program folder.
        file(&l.default_root.join("python").join("pyvenv.cfg"), 1000);

        let inv = inventory_of(&l);
        let by = |id: &str| inv.iter().find(|r| r.id == id).cloned();
        let primary = by("primary").expect("the shared environment");
        assert!(primary.shared, "removing it removes it for every user");
        assert!(primary.paths[0].starts_with(&l.tools.display().to_string()));
        assert!(by("thermo").unwrap().shared);
        // The interpreter is not offered while an environment needs it.
        assert!(by("runtime").is_none());
        let settings = by("settings").expect("the user's own settings");
        assert!(!settings.shared);
        assert_eq!(
            settings.bytes, 10,
            "the saved settings and the DIA-NN state"
        );
        let own = by("user-primary").expect("the user's own leftover copy");
        assert!(!own.shared);
        assert_eq!(own.bytes, 1000);
        assert!(own.label.contains("no longer used"), "{}", own.label);
        // Only components have leftover copies: the settings are listed once.
        assert!(by("user-settings").is_none());

        // The leftover copy goes, the shared environment stays.
        assert_eq!(remove_with(&l, "user-primary").unwrap(), 1000);
        assert!(!l.default_root.join("python").exists());
        assert!(l.tools.join("python").join("pyvenv.cfg").is_file());
        // Removing the shared environment (as the elevated helper does) leaves the
        // interpreter, which is then offered on its own.
        assert_eq!(remove_with(&l, "primary").unwrap(), 10);
        let runtime = inventory_of(&l)
            .into_iter()
            .find(|r| r.id == "runtime")
            .expect("the interpreter, now that no environment needs it");
        assert!(runtime.shared);
        assert_eq!(runtime.bytes, 30);
        // A leftover id names only components, and only in the machine scope.
        assert!(remove_with(&l, "user-settings").is_err());
        let mut user = l.clone();
        user.scope = crate::scope::Scope::User;
        assert!(remove_with(&user, "user-thermo").is_err());
        let _ = std::fs::remove_dir_all(&l.tools);
        let _ = std::fs::remove_dir_all(&l.default_root);
    }

    #[test]
    fn a_machine_installation_keeps_its_interpreter_and_packages_in_the_program_folder() {
        let tools = PathBuf::from(if cfg!(windows) {
            r"C:\Program Files\MuMDIA\components"
        } else {
            "/opt/MuMDIA/components"
        });
        let env: std::collections::BTreeMap<_, _> = machine_uv_env(&tools).into_iter().collect();
        assert_eq!(
            env["UV_PYTHON_INSTALL_DIR"],
            tools
                .join(crate::storage::UV_PYTHON_SUBDIR)
                .into_os_string()
        );
        assert_eq!(env["UV_PYTHON_PREFERENCE"], "only-managed");
        assert_eq!(env["UV_LINK_MODE"], "copy");
        // Compiled afterwards by `compile_bytecode`, where a failure is only a warning.
        assert!(!env.contains_key("UV_COMPILE_BYTECODE"));
        // The package cache and the settings are not the installing user's either.
        assert_eq!(
            env["UV_CACHE_DIR"],
            tools.join(crate::storage::UV_CACHE_SUBDIR).into_os_string()
        );
        assert_eq!(env["UV_NO_CONFIG"], "1");
    }

    /// What `cmd` sets (`Some`) and removes (`None`), by name.
    fn env_of(
        cmd: &std::process::Command,
    ) -> std::collections::BTreeMap<String, Option<std::ffi::OsString>> {
        cmd.get_envs()
            .map(|(k, v)| (k.to_string_lossy().into_owned(), v.map(|v| v.to_owned())))
            .collect()
    }

    #[test]
    fn an_installation_into_the_program_folder_takes_nothing_from_the_users_environment() {
        let tools = scratch("uv-env");
        let mut machine = std::process::Command::new("uv");
        uv_env(&mut machine, &tools, true);
        let env = env_of(&machine);
        // Everything `uv` is given is the program folder's.
        for (k, v) in machine_uv_env(&tools) {
            assert_eq!(env[k].as_ref(), Some(&v), "{k}");
        }
        // And nothing else that Python or `uv` reads is passed on: every such variable of
        // this process is removed, whatever it is.
        for (k, v) in &env {
            if names_a_python_or_uv_setting(std::ffi::OsStr::new(k))
                && !machine_uv_env(&tools).iter().any(|(m, _)| m == k)
            {
                assert_eq!(v, &None, "{k} was passed on");
            }
        }
        for (k, _) in std::env::vars_os() {
            if names_a_python_or_uv_setting(&k) {
                assert!(env.contains_key(&*k.to_string_lossy()), "{k:?} was left in");
            }
        }

        // In the user scope the cache and the settings stay the user's own.
        let mut user = std::process::Command::new("uv");
        uv_env(&mut user, &tools, false);
        let env = env_of(&user);
        assert_eq!(env["UV_PYTHON_PREFERENCE"], Some("only-managed".into()));
        assert!(!env.contains_key("UV_LINK_MODE"));
        assert!(!env.contains_key("UV_NO_CONFIG"));
        assert_ne!(
            env.get("UV_CACHE_DIR").cloned().flatten(),
            Some(tools.join(crate::storage::UV_CACHE_SUBDIR).into_os_string())
        );
        assert!(env.values().all(|v| v.is_some()), "nothing is removed");
        let _ = std::fs::remove_dir_all(&tools);
    }

    #[test]
    fn the_variables_python_and_uv_read_are_recognised_without_case() {
        for name in [
            "PYTHONPATH",
            "PYTHONSTARTUP",
            "PYTHONHOME",
            "PythonPath",
            "pythonuserbase",
            "UV_CACHE_DIR",
            "UV_INDEX_URL",
            "UV_EXTRA_INDEX_URL",
            "UV_CONFIG_FILE",
            "uv_python_install_mirror",
        ] {
            assert!(
                names_a_python_or_uv_setting(std::ffi::OsStr::new(name)),
                "{name}"
            );
        }
        for name in [
            "PATH",
            "TEMP",
            "HTTPS_PROXY",
            "UVICORN",
            "MUMDIA_DATA_DIR",
            "PY",
        ] {
            assert!(
                !names_a_python_or_uv_setting(std::ffi::OsStr::new(name)),
                "{name}"
            );
        }
    }

    #[test]
    fn an_isolated_python_is_started_with_i_before_anything_else() {
        let mut cmd = std::process::Command::new("python");
        isolate_python(&mut cmd);
        cmd.args(compileall_args(&[PathBuf::from("site-packages")]));
        let args: Vec<_> = cmd.get_args().map(|a| a.to_string_lossy()).collect();
        assert_eq!(&args[..3], ["-I", "-m", "compileall"], "{args:?}");
        // Nothing it sets; what it removes is Python's and `uv`'s own.
        for (k, v) in env_of(&cmd) {
            assert_eq!(v, None, "{k}");
            assert!(
                names_a_python_or_uv_setting(std::ffi::OsStr::new(&k)),
                "{k}"
            );
        }
        // The unit tests run in the user scope and outside the helper, where a managed
        // interpreter is started as it always was.
        assert!(!hardened());
        assert_eq!(python_command(Path::new("python")).get_args().count(), 0);
    }

    #[test]
    fn uv_on_path_is_used_only_when_path_is_given() {
        let d = scratch("uv-path");
        let name = if cfg!(windows) { "uv.exe" } else { "uv" };
        let dirs = [d.join("empty"), d.join("has")];
        for dir in &dirs {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::write(dirs[1].join(name), b"not really uv").unwrap();
        let path = std::env::join_paths(&dirs).unwrap();
        let bundled = find_uv_on(None);
        // No `uv` is bundled beside a test binary; one that is would be found first.
        match &bundled {
            None => assert_eq!(find_uv_on(Some(&path)), Some(dirs[1].join(name))),
            Some(b) => assert_eq!(find_uv_on(Some(&path)).as_ref(), Some(b)),
        }
        // Without a PATH to fall back on, the one planted there is never the answer.
        assert_ne!(bundled, Some(dirs[1].join(name)));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_package_cache_in_the_components_folder_goes_with_the_interpreter() {
        let d = scratch("runtime-cache");
        let (tools, data) = (d.join("components"), d.join("data"));
        let file = |p: PathBuf, n: usize| {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, vec![0u8; n]).unwrap();
        };
        file(tools.join(crate::storage::UV_PYTHON_SUBDIR).join("py"), 30);
        file(
            tools.join(crate::storage::UV_CACHE_SUBDIR).join("wheel"),
            500,
        );
        file(tools.join(LOGS_DIR_NAME).join("install-1-2.log"), 4);
        file(tools.join(Env::Primary.dir_name()).join("pyvenv.cfg"), 1);
        std::fs::create_dir_all(&data).unwrap();
        let runtime = |tools: &Path| {
            inventory(tools, &data, tools)
                .into_iter()
                .find(|r| r.id == "runtime")
        };
        // Not while an environment is left: it needs the interpreter.
        assert!(runtime(&tools).is_none());
        remove_in(&tools, &data, &tools, "primary").unwrap();
        let item = runtime(&tools).expect("offered once no environment is left");
        assert_eq!(item.bytes, 534);
        assert_eq!(item.paths.len(), 3);
        assert_eq!(remove_in(&tools, &data, &tools, "runtime").unwrap(), 534);
        assert!(!tools.join(crate::storage::UV_CACHE_SUBDIR).exists());
        assert!(!tools.join(LOGS_DIR_NAME).exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn an_environment_whose_base_python_was_deleted_is_reported_gone() {
        let d = scratch("pyvenv-gone");
        let venv = d.join("python");
        std::fs::create_dir_all(&venv).unwrap();
        // No pyvenv.cfg: nothing to judge, so not gone.
        assert_eq!(base_interpreter_gone(&venv), None);
        let home = d.join("uv-python").join("cpython-3.11");
        std::fs::write(
            venv.join("pyvenv.cfg"),
            format!("home = {}\n", home.display()),
        )
        .unwrap();
        let gone = base_interpreter_gone(&venv);
        if cfg!(windows) {
            assert!(gone.unwrap().contains("Press Install to repair it"));
        } else {
            assert_eq!(gone, None);
        }
        std::fs::create_dir_all(&home).unwrap();
        std::fs::write(home.join("python.exe"), b"").unwrap();
        assert_eq!(base_interpreter_gone(&venv), None);
    }

    #[test]
    fn the_interpreter_of_an_environment_is_read_from_its_pyvenv_cfg() {
        let d = scratch("pyvenv-home");
        let venv = d.join("python");
        std::fs::create_dir_all(&venv).unwrap();
        assert_eq!(interpreter_home(&venv), None);
        let home = d
            .join("uv-python")
            .join("cpython-3.11.14-windows-x86_64-none");
        std::fs::write(
            venv.join("pyvenv.cfg"),
            format!(
                "implementation = CPython\nHome = {}\nuv = 0.10.6\n",
                home.display()
            ),
        )
        .unwrap();
        assert_eq!(interpreter_home(&venv), Some(home.clone()));
        // Compiled: the packages, and the standard library once it exists.
        std::fs::create_dir_all(venv.join("Lib").join("site-packages")).unwrap();
        assert_eq!(
            bytecode_dirs(&venv),
            vec![venv.join("Lib").join("site-packages")]
        );
        std::fs::create_dir_all(home.join("Lib")).unwrap();
        assert_eq!(
            bytecode_dirs(&venv),
            vec![venv.join("Lib").join("site-packages"), home.join("Lib")]
        );
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn compileall_is_quiet_parallel_and_leaves_test_folders_out() {
        let dirs = vec![PathBuf::from("a"), PathBuf::from("b")];
        let args: Vec<String> = compileall_args(&dirs)
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args,
            [
                "-m",
                "compileall",
                "-q",
                "-j",
                "0",
                "-x",
                r"[\\/]tests?[\\/]",
                "a",
                "b"
            ]
        );
    }

    #[test]
    fn an_installation_resets_the_permissions_of_its_own_environment_only() {
        let tools = scratch("permission-dirs");
        let venv = tools.join("python-visdia");
        assert!(permission_dirs(&tools, &venv).is_empty());
        std::fs::create_dir_all(&venv).unwrap();
        std::fs::create_dir_all(tools.join("python")).unwrap();
        assert_eq!(permission_dirs(&tools, &venv), vec![venv.clone()]);
        std::fs::create_dir_all(tools.join(crate::storage::UV_PYTHON_SUBDIR)).unwrap();
        assert_eq!(
            permission_dirs(&tools, &venv),
            vec![venv.clone(), tools.join(crate::storage::UV_PYTHON_SUBDIR)]
        );
        std::fs::remove_dir_all(&tools).ok();
    }

    #[test]
    fn resetting_the_permissions_of_a_folder_succeeds_and_keeps_its_files() {
        // The real `icacls /reset` on Windows (a no-op elsewhere), on a folder this process
        // owns, as the end of an installation into the program folder runs it.
        let d = scratch("icacls");
        file(&d.join("sub").join("module.pyc"), 16);
        reset_permissions(&d).unwrap();
        assert_eq!(
            std::fs::read(d.join("sub").join("module.pyc"))
                .unwrap()
                .len(),
            16
        );
        // A folder that is not there is an error, not a success that reset nothing.
        assert!(reset_permissions(&d.join("not-there")).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_user_scope_never_needs_an_administrator() {
        let d = scratch("no-admin");
        let l = crate::storage::Layout {
            default_root: d.clone(),
            storage: d.clone(),
            tools: d.clone(),
            user_tools: d.clone(),
            configured: false,
            move_environments: false,
            scope: crate::scope::Scope::User,
        };
        assert!(!needs_administrator(&l));
        // A writable program folder (an administrator's elevated window) needs no prompt.
        let mut m = l.clone();
        m.scope = crate::scope::Scope::Machine;
        assert!(!needs_administrator(&m));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn env_ids_round_trip() {
        for e in [Env::Primary, Env::Ms2pip, Env::Visdia] {
            assert_eq!(Env::from_id(e.id()), Some(e));
        }
        assert_eq!(Env::from_id("thermo"), None);
    }

    #[test]
    fn the_log_since_a_point_survives_the_cap() {
        let inst = Installer::default();
        let mut seen = 0;
        for i in 0..5 {
            inst.push_log(Env::Primary, format!("line {i}"));
        }
        let (lines, _) = inst.log_since(Env::Primary, &mut seen);
        assert_eq!(lines.len(), 5);
        assert!(inst.log_since(Env::Primary, &mut seen).0.is_empty());
        // More lines than the cap keeps: only what is still there is returned.
        for i in 0..2500 {
            inst.push_log(Env::Primary, format!("more {i}"));
        }
        let (lines, s) = inst.log_since(Env::Primary, &mut seen);
        assert_eq!(lines.len(), 2000);
        assert_eq!(lines.last().unwrap(), "more 2499");
        assert_eq!(s.install_log.len(), 2000);
        inst.push_log(Env::Primary, "last".into());
        assert_eq!(
            inst.log_since(Env::Primary, &mut seen).0,
            vec!["last".to_string()]
        );
    }

    #[test]
    fn an_unknown_or_absent_item_is_refused_rather_than_guessed() {
        let d = scratch("unknown");
        // A recursive delete taking a string from the interface: anything that is not
        // one of the known ids must fail before the disk is touched.
        for id in ["", "..", "python", "primary", "../../Users"] {
            let e = remove_in(&d, &d, &d, id).unwrap_err();
            assert!(e.contains("not a removable component"), "{id}: {e}");
        }
        // `primary` is refused above only because nothing is installed. Once it is, the
        // same id works: the guard is presence, not a name filter.
        file(&d.join("python").join("pyvenv.cfg"), 1);
        assert!(remove_in(&d, &d, &d, "primary").is_ok());

        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_size_is_zero_rather_than_an_error_when_there_is_nothing_there() {
        let d = scratch("sizes");
        file(&d.join("outside.bin"), 4096);
        assert_eq!(size_on_disk(&d.join("outside.bin")), 4096);
        assert_eq!(
            size_on_disk(&d.join("missing")),
            0,
            "an absent path contributes nothing, and does not fail the listing"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn hex_matches_the_lowerhex_spelling_it_replaced() {
        // These strings are compared against published SHA-256 checksums and used as
        // cache directory names, so the spelling is a compatibility surface, not a
        // detail: a changed one would reject good downloads and miss every existing
        // cache entry. `sha2` 0.11 stopped implementing `LowerHex` on its digest type,
        // which is why the formatting moved here.
        use sha2::{Digest, Sha256};
        assert_eq!(
            hex(Sha256::digest(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "the empty-input SHA-256, as every other tool prints it"
        );
        assert_eq!(
            hex(Sha256::digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // Zero-padded, lowercase, no separators, and an empty input is an empty string.
        assert_eq!(hex([0x00u8, 0x0f, 0xff]), "000fff");
        assert_eq!(hex([]), "");
    }

    #[test]
    fn both_requirement_sets_are_compiled_in_and_look_right() {
        // Requirement lines only. The comments legitimately discuss MS2PIP at
        // length, explaining why it is absent, and a substring search over the whole
        // file reads that prose as a dependency.
        fn requirement_lines(text: &str) -> Vec<&str> {
            text.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("--"))
                .collect()
        }
        let primary = requirement_lines(REQUIREMENTS_PRIMARY);
        assert!(
            primary.iter().any(|l| l.starts_with("deeplc==")),
            "the primary set pins DeepLC: {primary:?}"
        );
        assert!(
            primary.iter().any(|l| l.starts_with("torch==")),
            "the primary set pins torch: {primary:?}"
        );
        // The whole reason there are two environments: they cannot be one.
        assert!(
            !primary.iter().any(|l| l.starts_with("ms2pip")),
            "MS2PIP must not be in the primary set; it conflicts with DeepLC: {primary:?}"
        );
        assert!(
            requirement_lines(REQUIREMENTS_MS2PIP)
                .iter()
                .any(|l| l.starts_with("ms2pip==")),
            "the optional set pins MS2PIP"
        );
    }

    #[test]
    fn the_two_environments_do_not_share_a_directory() {
        // They must not: installing one would then half-overwrite the other.
        assert_ne!(venv_dir(Env::Primary), venv_dir(Env::Ms2pip));
        assert_ne!(
            requirements_name_of(Env::Primary),
            requirements_name_of(Env::Ms2pip)
        );
    }

    fn requirements_name_of(e: Env) -> &'static str {
        e.requirements_name()
    }

    #[test]
    fn the_managed_paths_are_per_user_and_platform_shaped() {
        let py = managed_python(Env::Primary);
        let s = py.display().to_string();
        assert!(s.contains("MuMDIA"), "{s}");
        if cfg!(windows) {
            assert!(s.ends_with("python.exe"), "{s}");
            assert!(s.contains("Scripts"), "{s}");
        } else {
            assert!(s.ends_with("bin/python"), "{s}");
        }
        // In the user scope, never inside the installation directory, which is not
        // user-writable on Windows. (The machine scope puts them there on purpose; it is
        // tested through `inventory_of` and `crate::storage`.)
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|p| p.to_path_buf()));
        if let Some(d) = exe_dir {
            assert!(
                !py.starts_with(d),
                "the environment must not live beside the exe"
            );
        }
    }

    #[test]
    fn a_viewer_installed_from_another_commit_is_outdated() {
        let pin = "https://github.com/CompOmics/visDIA/archive/f06aad697a61ff41dc9c0e638815ccb6d0cfe6d0.zip";
        let reqs = format!("# viewer\nmumdia-viewer @ {pin}\n");
        let urls = |u: &str| {
            [("mumdia-viewer".to_string(), u.to_string())]
                .into_iter()
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        let versions = std::collections::BTreeMap::new();
        assert!(outdated_pins(&reqs, &versions, &urls(pin)).is_empty());
        let old = "https://github.com/CompOmics/visDIA/archive/c674f9fad94f640750559076d2d88c8a564e2102.zip";
        assert_eq!(
            outdated_pins(&reqs, &versions, &urls(old)),
            vec!["mumdia-viewer c674f9f -> f06aad6".to_string()]
        );
        // Not installed from a URL at all: nothing to compare.
        assert!(outdated_pins(&reqs, &versions, &std::collections::BTreeMap::new()).is_empty());
        // The shipped viewer requirement is a URL pin, which is what makes this work.
        assert!(REQUIREMENTS_VISDIA
            .lines()
            .any(|l| l.trim_start().starts_with("mumdia-viewer @ ")));
    }

    #[test]
    fn an_environment_behind_the_pins_is_outdated() {
        let reqs = "--extra-index-url https://download.pytorch.org/whl/cpu\n\
                    # comment\n\
                    deeplc==4.5.0\n\
                    torch==2.14.0+cpu\n\
                    mokapot==0.10.0  # a trailing comment\n\
                    numpy\n\
                    setuptools>=83\n";
        let v = |pairs: &[(&str, &str)]| {
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        let current = v(&[
            ("deeplc", "4.5.0"),
            ("torch", "2.14.0+cpu"),
            ("mokapot", "0.10.0"),
            ("numpy", "2.4.6"),
        ]);
        let no_urls = std::collections::BTreeMap::new();
        assert!(outdated_pins(reqs, &current, &no_urls).is_empty());
        let old = v(&[
            ("deeplc", "4.4.0"),
            ("torch", "2.14.0+cpu"),
            ("numpy", "1.26.4"),
        ]);
        assert_eq!(
            outdated_pins(reqs, &old, &no_urls),
            vec!["deeplc 4.4.0 -> 4.5.0".to_string()]
        );
        // The shipped requirements pin DeepLC exactly, which is what makes this work.
        assert!(REQUIREMENTS_PRIMARY
            .lines()
            .any(|l| l.trim_start().starts_with("deeplc==")));
    }

    fn complete_status() -> Status {
        let mut s = Status {
            python: Some("/env/bin/python".into()),
            complete: true,
            install_status: "idle".into(),
            ..Default::default()
        };
        s.versions.insert("torch".into(), "2.14.0+cpu".into());
        s
    }

    #[test]
    fn every_environment_reports_installing_before_install_returns() {
        // The optional environments go through the same path as the primary one, so the
        // first poll after the click sees "installing" for each of them.
        for env in [Env::Primary, Env::Ms2pip, Env::Visdia] {
            let installer = Installer::default();
            {
                let mut s = installer.slot(env).lock().unwrap();
                s.install_status = "failed".into();
                s.install_log = vec!["the previous attempt".into()];
                s.error = Some("the previous error".into());
            }
            installer.probes.lock().unwrap().insert(
                env.dir_name(),
                Probe {
                    key: "old".into(),
                    outcome: None,
                },
            );
            installer.begin(env).unwrap();
            let s = installer.slot(env).lock().unwrap().clone();
            assert_eq!(s.install_status, "installing", "{env:?}");
            assert!(s.install_log.is_empty(), "{env:?}");
            assert!(s.error.is_none(), "{env:?}");
            assert!(installer.busy(env), "{env:?}");
            assert!(!installer
                .probes
                .lock()
                .unwrap()
                .contains_key(env.dir_name()));
            // A second click while it runs is refused, and the other environments are
            // not affected.
            assert!(installer
                .begin(env)
                .unwrap_err()
                .contains("already running"));
            for other in [Env::Primary, Env::Ms2pip, Env::Visdia] {
                if other != env {
                    assert!(!installer.busy(other), "{env:?} made {other:?} busy");
                }
            }
        }
    }

    #[test]
    fn a_refresh_keeps_the_installation_until_its_outcome_and_after() {
        let disk = || Status {
            install_status: "idle".into(),
            ..Default::default()
        };
        // Running: the status and the streamed log survive a refresh from disk.
        let running = Status {
            install_status: "installing".into(),
            install_log: vec!["Resolved 42 packages".into()],
            ..Default::default()
        };
        let s = carry_outcome(&running, disk());
        assert_eq!(s.install_status, "installing");
        assert_eq!(s.install_log, ["Resolved 42 packages"]);

        // Finished: "done" (or "failed" with its message) outlives every later refresh,
        // so a poll that missed the moment still sees the outcome.
        let done = Status {
            install_status: "done".into(),
            complete: true,
            ..running.clone()
        };
        let mut fresh = disk();
        fresh.complete = true;
        let s = carry_outcome(&done, fresh);
        assert_eq!(s.install_status, "done");
        assert!(s.complete);
        let failed = Status {
            install_status: "failed".into(),
            error: Some("uv exited with status 1".into()),
            ..running
        };
        let s = carry_outcome(&carry_outcome(&failed, disk()), disk());
        assert_eq!(s.install_status, "failed");
        assert_eq!(s.error.as_deref(), Some("uv exited with status 1"));

        // Nothing installed this session (the slot's initial, empty status): the refresh
        // is taken as it is, including a load failure it found on its own.
        let mut found = disk();
        found.install_status = "failed".into();
        found.install_log = vec!["Traceback".into()];
        let s = carry_outcome(&Status::default(), found);
        assert_eq!(s.install_status, "failed");
        assert_eq!(s.install_log, ["Traceback"]);
        assert_eq!(
            carry_outcome(&Status::default(), disk()).install_status,
            "idle"
        );
    }

    #[test]
    fn a_complete_environment_is_tested_once_and_held_back_until_it_loads() {
        // No result yet: start one, and the environment is not usable meanwhile.
        let mut s = complete_status();
        assert!(apply_probe(&mut s, None));
        assert!(!s.complete);
        assert_eq!(s.load_check, "running");

        // Running: wait, do not start a second.
        let running = Probe {
            key: probe_key(&complete_status()),
            outcome: None,
        };
        let mut s = complete_status();
        assert!(!apply_probe(&mut s, Some(&running)));
        assert_eq!(s.load_check, "running");
        assert!(!s.complete);

        // Loaded: complete, nothing to start.
        let loaded = Probe {
            key: probe_key(&complete_status()),
            outcome: Some(crate::loadcheck::Outcome::Loaded),
        };
        let mut s = complete_status();
        assert!(!apply_probe(&mut s, Some(&loaded)));
        assert!(s.complete);
        assert_eq!(s.load_check, "ok");
        assert!(s.error.is_none());

        // A result for other versions is stale: the environment was upgraded.
        let mut upgraded = complete_status();
        upgraded
            .versions
            .insert("torch".into(), "2.15.0+cpu".into());
        assert!(apply_probe(&mut upgraded, Some(&loaded)));
    }

    #[test]
    fn a_torch_that_cannot_load_fails_the_environment_with_the_runtime_hint() {
        let failed = Probe {
            key: probe_key(&complete_status()),
            outcome: Some(crate::loadcheck::Outcome::Unloadable {
                module: "deeplc".into(),
                detail: "OSError: [WinError 1114] A dynamic link library (DLL) initialization \
                         routine failed. Error loading \"C:\\env\\torch\\lib\\c10.dll\""
                    .into(),
            }),
        };
        let mut s = complete_status();
        assert!(!apply_probe(&mut s, Some(&failed)));
        assert!(!s.complete);
        assert_eq!(s.load_check, "failed");
        let msg = s.load_error.clone().unwrap();
        assert!(msg.contains("vc_redist.x64.exe"), "{msg}");
        assert_eq!(s.error.as_deref(), Some(msg.as_str()));
        // Found on an existing environment, it opens the log with the traceback.
        assert_eq!(s.install_status, "failed");
        assert!(s.install_log.iter().any(|l| l.contains("WinError 1114")));
    }

    #[test]
    fn the_preflight_sentence_says_which_check_stopped_the_search() {
        let mut s = Status {
            missing: vec!["torch".into()],
            ..Default::default()
        };
        assert_eq!(
            blocker(&s),
            "The analysis components are not installed (missing torch)."
        );
        s.missing.clear();
        s.load_check = "running".into();
        assert!(blocker(&s).contains("still being tested"));
        s.load_check = "failed".into();
        s.load_error = Some("`deeplc` cannot be loaded.".into());
        assert!(blocker(&s).ends_with("cannot be used: `deeplc` cannot be loaded."));
    }

    #[test]
    fn an_incomplete_environment_is_not_import_tested() {
        // Missing or outdated packages are reported already; installing is the fix.
        let mut s = complete_status();
        s.complete = false;
        s.missing = vec!["torch".into()];
        assert!(!apply_probe(&mut s, None));
        assert_eq!(s.load_check, "");
        let mut s = Status::default();
        assert!(!apply_probe(&mut s, None));
    }

    #[test]
    fn status_of_an_absent_environment_lists_everything_as_missing() {
        // Nothing is installed under a temp HOME, so this exercises the cold path
        // without touching a real installation.
        let s = if managed_python(Env::Primary).is_file() {
            eprintln!("a managed environment exists on this machine; checking the warm path");
            let s = status_of(Env::Primary);
            assert!(s.python.is_some());
            return;
        } else {
            status_of(Env::Primary)
        };
        assert!(s.python.is_none());
        assert!(!s.complete);
        assert_eq!(s.missing.len(), REQUIRED_MODULES.len());
    }

    #[test]
    fn every_role_the_engine_defines_is_covered_by_the_required_modules() {
        // The engine's own lists, transcribed from python.rs. If a role gains a
        // dependency there and not here, the setup screen would report a complete
        // installation that a run then fails on.
        for role_modules in [
            vec!["torch", "numpy", "pandas", "pyarrow"],
            vec!["mokapot", "sklearn", "numpy", "pandas", "pyarrow"],
            vec!["deeplc", "numpy", "pandas", "pyarrow", "torch", "psm_utils"],
            vec!["numpy", "pyarrow"],
        ] {
            for m in role_modules {
                assert!(
                    REQUIRED_MODULES.contains(&m),
                    "{m} is imported by a sidecar role but is not installed"
                );
            }
        }
    }

    /// MS2PIP is excluded on purpose, not by oversight. If someone "fixes" the list
    /// by adding it, the environment stops resolving; this says so at test time
    /// rather than at install time on a user's machine.
    #[test]
    fn ms2pip_is_deliberately_not_in_the_primary_environment() {
        assert!(
            !REQUIRED_MODULES.contains(&"ms2pip"),
            "ms2pip==4.0.0 needs sqlalchemy<2 and deeplc==4.4.0 needs sqlalchemy>=2;              they cannot share an environment"
        );
        assert!(MS2PIP_MODULES.contains(&"ms2pip"));
    }

    #[test]
    fn the_engine_environment_names_every_role_the_engine_reads() {
        // The bug this guards: the Setup screen installed an environment the engine
        // could not see. The engine resolves `"auto"` from `MUMDIA_PYTHON_*`, an
        // activated conda/virtualenv, then PATH -- never this application's data
        // directory -- so without a stamped environment the managed interpreter was
        // invisible to every search it was installed for, and the engine fell
        // through to whatever `python` was on PATH.
        //
        // Asserted against the same role list the engine defines, so a new role
        // cannot be added there and silently left unstamped here.
        let mut cmd = std::process::Command::new("cmd-that-is-never-run");
        stamp_env(&mut cmd);

        let stamped: Vec<String> = cmd
            .get_envs()
            .filter_map(|(k, v)| v.map(|_| k.to_string_lossy().into_owned()))
            .collect();

        // Only meaningful once something is installed; on a bare machine there is
        // nothing to point at and stamping nothing is correct.
        if managed_python(Env::Primary).is_file() {
            for var in [
                "MUMDIA_PYTHON_RESCORE",
                "MUMDIA_PYTHON_DEEPLC",
                "MUMDIA_PYTHON_IM2DEEP",
            ] {
                assert!(
                    stamped.iter().any(|s| s == var),
                    "the primary environment must be stamped as {var}: {stamped:?}"
                );
            }
            // MS2PIP must NOT get the primary interpreter: the two environments are
            // not interchangeable, which is why there are two.
            assert!(
                !stamped.iter().any(|s| s == "MUMDIA_PYTHON_MS2PIP")
                    || managed_python(Env::Ms2pip).is_file(),
                "MS2PIP was stamped without its own environment existing"
            );
            // The blanket variable would apply the primary interpreter to MS2PIP too.
            assert!(
                !stamped.iter().any(|s| s == "MUMDIA_PYTHON"),
                "the blanket MUMDIA_PYTHON must not be used: {stamped:?}"
            );
        }
        if thermo_parser().is_some() {
            assert!(stamped.iter().any(|s| s == "MUMDIA_THERMO_PARSER"));
        }
    }

    #[test]
    fn nothing_installed_means_nothing_is_stamped() {
        // A stamped variable pointing at a path that does not exist would be worse
        // than no variable: the engine treats an explicit interpreter as a
        // deliberate choice and fails on it rather than searching on.
        let mut cmd = std::process::Command::new("cmd-that-is-never-run");
        stamp_env(&mut cmd);
        for (k, v) in cmd.get_envs() {
            let Some(v) = v else { continue };
            let key = k.to_string_lossy();
            // The interpreters and the converter; the storage folder's directories
            // (`MUMDIA_CACHE_DIR` and the like) are folders the engine creates.
            if key.starts_with("MUMDIA_PYTHON") || key == "MUMDIA_THERMO_PARSER" {
                assert!(
                    std::path::Path::new(v).is_file(),
                    "{key} was stamped with {v:?}, which is not a file"
                );
            }
        }
    }
}
