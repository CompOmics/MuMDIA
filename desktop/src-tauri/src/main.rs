// A release build must not open a console window behind the application. Debug
// builds keep it, because that is where the developer's own `println!` goes.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use mumdia_console::{
    components, diann, elevate, engine, predictors, preflight as pf, run, settings, setups, sizing,
    thermo, viewer,
};

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use tauri::Manager;

type EnvSig = (bool, bool, String, String);

#[derive(Default)]
struct AppState {
    runs: Arc<Mutex<HashMap<String, Arc<run::Run>>>>,
    next_id: AtomicU64,
    installer: Arc<components::Installer>,
    diann: Arc<diann::Builder>,
    thermo: Arc<thermo::Installer>,
    viewers: Arc<viewer::Viewers>,
    vcruntime: Arc<mumdia_console::vcruntime::Installer>,
    last_env_sig: Arc<Mutex<Option<EnvSig>>>,
    /// Opened by the installer's Finish button to install the components
    /// (`--install-components-on-start`); answered once by `startup_request`.
    install_on_start: AtomicBool,
}

const DOCTOR_LIGHT_TIMEOUT: Duration = Duration::from_secs(30);

static PRESET_DIR_CACHE: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();

fn preset_cache() -> &'static Mutex<Option<PathBuf>> {
    PRESET_DIR_CACHE.get_or_init(|| Mutex::new(None))
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SnapshotKey {
    engine: (PathBuf, Option<SystemTime>, u64),
    has_config: bool,
    config_sha256: [u8; 32],
    env: Vec<(String, Option<String>)>,
}

static DOCTOR_SNAPSHOT_CACHE: OnceLock<
    predictors::SingleFlightCache<SnapshotKey, Result<serde_json::Value, String>>,
> = OnceLock::new();

fn doctor_snapshot_cache(
) -> &'static predictors::SingleFlightCache<SnapshotKey, Result<serde_json::Value, String>> {
    DOCTOR_SNAPSHOT_CACHE.get_or_init(predictors::SingleFlightCache::new)
}

fn invalidate_doctor_caches() {
    predictors::invalidate_doctor_cache();
    preset_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    doctor_snapshot_cache().invalidate();
}

/// Shared cached `mumdia doctor --json [--config ...]` probe (with import checks skipped).
/// Caches valid JSON reports even when `doctor` exits non-zero; never caches spawn errors,
/// timeouts, or malformed output.
fn doctor_snapshot_cached(exe: &Path, config: Option<&str>) -> Result<serde_json::Value, String> {
    let cfg = config.map(str::trim).filter(|c| !c.is_empty());
    let (has_config, config_sha256) = match cfg {
        Some(c) => {
            let bytes = std::fs::read(c).map_err(|e| format!("could not read {c}: {e}"))?;
            (true, predictors::sha256_bytes(&bytes))
        }
        None => (false, [0u8; 32]),
    };
    let mut cmd = engine::command(exe);
    components::stamp_env(&mut cmd);
    components::skip_doctor_import_check(&mut cmd);
    let key = SnapshotKey {
        engine: predictors::file_sig(exe),
        has_config,
        config_sha256,
        env: predictors::env_snapshot(&cmd),
    };
    doctor_snapshot_cache().get_or_run(
        key,
        Err("configuration report stopped unexpectedly".into()),
        || {
            cmd.arg("doctor").arg("--json");
            if let Some(c) = cfg {
                cmd.arg("--config").arg(c);
            }
            match predictors::run_output_within(&mut cmd, DOCTOR_LIGHT_TIMEOUT) {
                Err(predictors::RunTimeoutError::Spawn(e)) => (
                    Err(format!(
                        "could not ask the engine what this configuration needs: {e}"
                    )),
                    false,
                ),
                Err(predictors::RunTimeoutError::TimedOut) => {
                    (Err("the engine did not answer within 30 s".into()), false)
                }
                Ok(out) => match serde_json::from_slice::<serde_json::Value>(&out.stdout) {
                    Ok(v) => (Ok(v), true),
                    Err(e) => (
                        Err(format!(
                            "could not read the engine's configuration report: {e}"
                        )),
                        false,
                    ),
                },
            }
        },
    )
}

fn needs_no_sidecar_of(v: &serde_json::Value) -> Result<bool, String> {
    let roles = v
        .get("roles")
        .and_then(|r| r.as_array())
        .ok_or_else(|| "the engine's configuration report has no roles section".to_string())?;
    Ok(!roles
        .iter()
        .any(|r| r.get("required").and_then(|b| b.as_bool()).unwrap_or(false)))
}

fn converter_of(v: Option<&serde_json::Value>) -> thermo::Converter {
    let field = |k: &str| {
        v.and_then(|c| c.get(k))
            .and_then(|s| s.as_str())
            .map(|s| s.to_string())
    };
    thermo::Converter {
        configured: field("configured").unwrap_or_default(),
        path: field("path"),
        detail: field("detail"),
    }
}

fn converters_of(v: &serde_json::Value) -> thermo::Converters {
    thermo::Converters {
        thermo: converter_of(v.get("thermo")),
        msconvert: converter_of(v.get("msconvert")),
    }
}

/// Show a results folder in visDIA, starting the viewer if needed, and return its
/// address. Blocking work (the viewer indexes the results before it serves), so it runs
/// off the main thread.
#[tauri::command]
async fn visdia_open(
    state: tauri::State<'_, AppState>,
    dir: String,
    fasta: Option<String>,
) -> Result<String, String> {
    let viewers = Arc::clone(&state.viewers);
    tauri::async_runtime::spawn_blocking(move || viewer::open(&viewers, &dir, fasta.as_deref()))
        .await
        .map_err(|e| format!("the viewer task failed: {e}"))?
}

/// Whether a DIA-NN the user installed is present, and whether it runs.
///
/// MuMDIA does not install DIA-NN. See `diann::LICENCE_NOTICE` for why this is a
/// detection rather than an installation like the Python components.
///
/// Off the interface thread: detecting DIA-NN runs it.
#[tauri::command]
async fn diann_status() -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(|| {
        serde_json::json!({
            "status": diann::detect(),
            "notice": diann::LICENCE_NOTICE,
        })
    })
    .await
    .map_err(|e| format!("the DIA-NN check stopped unexpectedly: {e}"))
}

/// Remember a DIA-NN the user pointed at, or forget it when `path` is absent.
#[tauri::command]
async fn diann_set_path(path: Option<String>) -> Result<diann::Status, String> {
    tauri::async_runtime::spawn_blocking(move || diann::set_path(path.as_deref()))
        .await
        .map_err(|e| format!("the DIA-NN path update stopped unexpectedly: {e}"))?
}

/// Record that the licence notice was read and accepted. Nothing runs before it is.
#[tauri::command]
async fn diann_acknowledge(accepted: bool) -> Result<diann::Status, String> {
    tauri::async_runtime::spawn_blocking(move || diann::acknowledge_licence(accepted))
        .await
        .map_err(|e| format!("the DIA-NN acknowledgement stopped unexpectedly: {e}"))?
}

/// Predict a spectral library from a FASTA with the user's DIA-NN, then convert it
/// into the two tables a search consumes.
#[tauri::command]
async fn diann_build(
    state: tauri::State<'_, AppState>,
    req: diann::BuildRequest,
) -> Result<(), String> {
    let diann = Arc::clone(&state.diann);
    tauri::async_runtime::spawn_blocking(move || diann::build(diann, req))
        .await
        .map_err(|e| format!("the DIA-NN build task failed: {e}"))?
}

/// Convert a DIA-NN library the user already has (`.parquet` or `.speclib`) into the two
/// tables a search consumes, with DIA-NN predicting the decoys' spectra. Progress is the
/// library build's (`diann_build_state`).
#[tauri::command]
async fn diann_import(
    state: tauri::State<'_, AppState>,
    req: diann::ImportRequest,
) -> Result<(), String> {
    let diann = Arc::clone(&state.diann);
    tauri::async_runtime::spawn_blocking(move || diann::import(diann, req))
        .await
        .map_err(|e| format!("the DIA-NN import task failed: {e}"))?
}

/// Merge an empirical MS2 library into a predicted MuMDIA library without requiring DIA-NN.
/// Progress is the library build's (`diann_build_state`).
#[tauri::command]
async fn diann_merge(
    state: tauri::State<'_, AppState>,
    req: diann::MergeRequest,
) -> Result<(), String> {
    let diann = Arc::clone(&state.diann);
    tauri::async_runtime::spawn_blocking(move || diann::merge(diann, req))
        .await
        .map_err(|e| format!("the library merge task failed: {e}"))?
}

/// Progress of the library build, polled while it runs.
#[tauri::command]
fn diann_build_state(state: tauri::State<'_, AppState>) -> diann::BuildState {
    state.diann.snapshot()
}

/// Whether the Thermo `.raw` converter is installed, and the last install's progress.
///
/// Off the interface thread: once the converter is installed, this runs it.
#[tauri::command]
async fn thermo_status(state: tauri::State<'_, AppState>) -> Result<thermo::Status, String> {
    let thermo = Arc::clone(&state.thermo);
    tauri::async_runtime::spawn_blocking(move || thermo.refresh())
        .await
        .map_err(|e| format!("the converter check stopped unexpectedly: {e}"))
}

/// Download and unpack ThermoRawFileParser.
///
/// Unlike DIA-NN this needs no licence gate: it is Apache-2.0 and redistributable.
#[tauri::command]
async fn thermo_install(state: tauri::State<'_, AppState>) -> Result<(), String> {
    let thermo = Arc::clone(&state.thermo);
    tauri::async_runtime::spawn_blocking(move || {
        let res = thermo::install(thermo);
        if res.is_ok() {
            invalidate_doctor_caches();
        }
        res
    })
    .await
    .map_err(|e| format!("the converter install task failed: {e}"))?
}

/// Open one of a fixed set of project URLs in the user's browser.
///
/// An allowlist rather than an arbitrary opener. The frontend is our own code, but
/// `open_url` is reachable from anything running in the webview, and handing a
/// shell-adjacent opener an arbitrary string is how a link becomes a command.
#[tauri::command]
fn open_url(url: String) -> Result<(), String> {
    const ALLOWED: &[&str] = &[
        "https://proteowizard.sourceforge.io/",
        "https://github.com/compomics/ThermoRawFileParser",
        "https://github.com/vdemichev/DiaNN",
    ];
    if !ALLOWED.contains(&url.as_str()) {
        return Err(format!(
            "{url} is not one of the links this application opens"
        ));
    }
    #[cfg(windows)]
    let r = std::process::Command::new("rundll32")
        .args(["url.dll,FileProtocolHandler", &url])
        .spawn();
    #[cfg(target_os = "macos")]
    let r = std::process::Command::new("open").arg(&url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = std::process::Command::new("xdg-open").arg(&url).spawn();
    r.map(|_| ())
        .map_err(|e| format!("could not open {url}: {e}"))
}

/// Classify a spectra path once via `thermo::classify` (single SQLite probe for a `.d` directory).
fn classify_vendor(path: &str) -> (&'static str, &'static str) {
    let (label, needs) = thermo::classify(path);
    let needs_s = match needs {
        thermo::Needs::Nothing => "Nothing",
        thermo::Needs::ThermoParser => "ThermoParser",
        thermo::Needs::Msconvert => "Msconvert",
    };
    (label, needs_s)
}

/// What a chosen spectra path is, and which converter it needs.
///
/// Answered in the backend because the file-versus-directory distinction decides it
/// -- a `.raw` file is Thermo, a `.raw` directory is Waters -- and the webview
/// cannot stat a path.
#[tauri::command]
async fn vendor_of(path: String) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let (label, needs) = classify_vendor(&path);
        serde_json::json!({
            "label": label,
            "needs": needs,
        })
    })
    .await
    .map_err(|e| format!("the vendor check stopped unexpectedly: {e}"))
}

/// Batched vendor classification for multiple paths (deduplicated, one SQLite probe per `.d`).
#[tauri::command]
async fn vendors_of(paths: Vec<String>) -> Result<Vec<serde_json::Value>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for path in paths {
            if !seen.insert(path.clone()) {
                continue;
            }
            let (label, needs) = classify_vendor(&path);
            out.push(serde_json::json!({
                "path": path,
                "label": label,
                "needs": needs,
            }));
        }
        out
    })
    .await
    .map_err(|e| format!("the vendor check stopped unexpectedly: {e}"))
}

/// Path to msconvert, if the engine can find one.
#[tauri::command]
async fn msconvert_status() -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(thermo::msconvert_available)
        .await
        .map_err(|e| format!("the msconvert check stopped unexpectedly: {e}"))
}

/// What a FASTA-mode search would do about its library: reuse one, or build it.
///
/// Asked before the search starts, so the interface can say "already built" or "this
/// takes a while" instead of the user discovering which after pressing Start.
#[tauri::command]
async fn diann_library_plan(req: diann::BuildRequest) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || diann::library_plan(req))
        .await
        .map_err(|e| format!("the library plan task failed: {e}"))?
}

/// Stop a running library build.
///
/// Separate from `cancel_run`, which only knows about engine runs: a DIA-NN
/// prediction is not one, so before this a multi-hour build could not be stopped. Off the
/// interface thread: the kill waits for the process tree.
#[tauri::command]
async fn diann_cancel(state: tauri::State<'_, AppState>) -> Result<(), String> {
    let diann = Arc::clone(&state.diann);
    tauri::async_runtime::spawn_blocking(move || diann.cancel())
        .await
        .map_err(|e| format!("the DIA-NN cancel task failed: {e}"))
}

/// Which engine will be used, and does it execute.
#[tauri::command]
async fn engine_info() -> Result<engine::Info, String> {
    tauri::async_runtime::spawn_blocking(engine::info)
        .await
        .map_err(|e| format!("the engine check stopped unexpectedly: {e}"))?
}

/// The state of the managed Python environment.
///
/// Off the interface thread, like every command here that starts a process: a command
/// without `async` runs on the thread that draws the window, and this one starts Python
/// up to three times per environment. The Setup screen polls it every 900 ms while
/// anything installs or is tested; on that thread, nine Python starts per call stacked
/// up until Windows reported the window as not responding.
#[tauri::command]
async fn components_status(state: tauri::State<'_, AppState>) -> Result<serde_json::Value, String> {
    let installer = Arc::clone(&state.installer);
    let vcruntime = Arc::clone(&state.vcruntime);
    let last_env_sig = Arc::clone(&state.last_env_sig);
    tauri::async_runtime::spawn_blocking(move || {
        // Refresh all three environments in parallel (independent venvs, bounded probes).
        let (primary, ms2pip, visdia) = std::thread::scope(|s| {
            let p = s.spawn(|| installer.refresh(components::Env::Primary));
            // Reported separately because it is optional and cannot share the primary
            // environment: MS2PIP and DeepLC pin incompatible sqlalchemy majors.
            let m = s.spawn(|| installer.refresh(components::Env::Ms2pip));
            // Optional, for "Open in visDIA" on the Results and History screens.
            let v = s.spawn(|| installer.refresh(components::Env::Visdia));
            (
                p.join()
                    .unwrap_or_else(|_| installer.refresh(components::Env::Primary)),
                m.join()
                    .unwrap_or_else(|_| installer.refresh(components::Env::Ms2pip)),
                v.join()
                    .unwrap_or_else(|_| installer.refresh(components::Env::Visdia)),
            )
        });
        let sig = (
            primary.complete,
            ms2pip.complete,
            primary.load_check.clone(),
            ms2pip.load_check.clone(),
        );
        let changed = {
            let mut prev = last_env_sig.lock().unwrap_or_else(|e| e.into_inner());
            if prev.as_ref() != Some(&sig) {
                *prev = Some(sig);
                true
            } else {
                false
            }
        };
        if changed {
            invalidate_doctor_caches();
        }
        // Whether to offer "Install Visual C++ runtime": on Windows, when a real import
        // failed on a torch DLL. Read from the statuses above, so it cannot disagree with
        // the cards.
        let vc_needed = mumdia_console::vcruntime::available()
            && [&primary, &ms2pip, &visdia]
                .iter()
                .any(|s| mumdia_console::vcruntime::applies(s.load_error.as_deref()));
        // Where the components are, so the screen can say so, and whether changing them
        // needs an administrator (the program folder, from a window that cannot write to
        // it).
        let layout = mumdia_console::storage::layout();
        serde_json::json!({
            "primary": primary,
            "ms2pip": ms2pip,
            "visdia": visdia,
            "location": {
                "scope": layout.scope,
                "dir": layout.tools.display().to_string(),
                "needs_administrator": components::needs_administrator(&layout),
            },
            "vc_runtime": {
                "available": mumdia_console::vcruntime::available(),
                "needed": vc_needed,
                "state": vcruntime.snapshot(),
            },
        })
    })
    .await
    .map_err(|e| format!("the component check stopped unexpectedly: {e}"))
}

/// Create the managed environment and install the analysis packages into it.
///
/// Returns as soon as the work is under way; the interface polls
/// `components_status` for the log and the outcome.
#[tauri::command]
async fn components_install(
    state: tauri::State<'_, AppState>,
    env: Option<components::Env>,
) -> Result<(), String> {
    let installer = Arc::clone(&state.installer);
    let target = env.unwrap_or(components::Env::Primary);
    tauri::async_runtime::spawn_blocking(move || {
        let res = components::install(installer, target);
        if res.is_ok() {
            invalidate_doctor_caches();
        }
        res
    })
    .await
    .map_err(|e| format!("the component install task failed: {e}"))?
}

/// Whether this window was opened by the installer's Finish button to install the
/// components (`--install-components-on-start`, `wix/components-scope.wxs`). True once: a
/// reload of the interface must not start a second installation.
#[tauri::command]
fn startup_request(state: tauri::State<'_, AppState>) -> serde_json::Value {
    serde_json::json!({
        "install_components": state.install_on_start.swap(false, Ordering::Relaxed),
    })
}

/// Test again whether an environment's packages load (`components::Installer::recheck`),
/// for after the user fixed something outside the application, such as installing the
/// Visual C++ runtime. The interface polls `components_status` for the result.
#[tauri::command]
fn components_recheck(
    state: tauri::State<'_, AppState>,
    env: Option<components::Env>,
) -> Result<(), String> {
    let res = state
        .installer
        .recheck(env.unwrap_or(components::Env::Primary));
    if res.is_ok() {
        invalidate_doctor_caches();
    }
    res
}

/// Download Microsoft's Visual C++ x64 runtime installer, check that it is signed by
/// Microsoft, and run it elevated (`vcruntime::install`). Only ever on the user's click;
/// Windows shows its permission prompt. When it leaves the runtime installed, every
/// environment whose packages failed to load is tested again, as Re-check does. The
/// interface polls `vcruntime_state`.
#[tauri::command]
fn vcruntime_install(state: tauri::State<'_, AppState>) -> Result<(), String> {
    let installer = Arc::clone(&state.installer);
    mumdia_console::vcruntime::install(Arc::clone(&state.vcruntime), move || {
        for env in [
            components::Env::Primary,
            components::Env::Ms2pip,
            components::Env::Visdia,
        ] {
            if installer.load_check(env) == "failed" {
                let _ = installer.recheck(env);
            }
        }
    })
}

/// Where the Visual C++ runtime installation is (`vcruntime::State`).
#[tauri::command]
fn vcruntime_state(state: tauri::State<'_, AppState>) -> mumdia_console::vcruntime::State {
    state.vcruntime.snapshot()
}

/// What is running that would make removing managed data unsafe, if anything.
///
/// Every answer names something the user can see and wait for, because that is what
/// the message asks them to do. A poisoned lock counts as busy: refusing a delete is
/// the safe reading of "the state cannot be established".
fn managed_work_in_progress_arc(
    runs: &Mutex<HashMap<String, Arc<run::Run>>>,
    installer: &components::Installer,
    thermo: &thermo::Installer,
    diann: &diann::Builder,
    viewers: &viewer::Viewers,
) -> Option<String> {
    let searching = runs
        .lock()
        .map(|r| r.values().any(|run| run.is_active()))
        .unwrap_or(true);
    if searching {
        return Some("a search is running".into());
    }
    if installer.busy(components::Env::Primary) {
        return Some("the required components are being installed".into());
    }
    if installer.busy(components::Env::Ms2pip) {
        return Some("MS2PIP is being installed".into());
    }
    if installer.busy(components::Env::Visdia) {
        return Some("visDIA is being installed".into());
    }
    if viewers.any_running() {
        return Some("visDIA is showing results (close the application to stop it)".into());
    }
    if thermo.busy() {
        return Some("the Thermo converter is being installed".into());
    }
    if diann.snapshot().status == "running" {
        return Some("a spectral library is being built".into());
    }
    None
}

/// What the application has created under its data directory, and how big each is.
///
/// Nothing else can tell the user this. The installer removes what it placed under the
/// program folder; every item here is written at runtime and survives an uninstall.
///
/// Off the interface thread: measuring the sizes walks every file of the environments
/// (tens of thousands) and asks the engine about its caches.
#[tauri::command]
async fn components_removable() -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(|| {
        serde_json::json!({
            "dir": components::data_dir().display().to_string(),
            "components_dir": components::tools_dir().display().to_string(),
            "scope": components::scope(),
            "items": components::removable(),
        })
    })
    .await
    .map_err(|e| format!("measuring the managed data stopped unexpectedly: {e}"))
}

/// The storage folder: where it is, how much room it has, and whether it can be written
/// (`storage::info`).
#[tauri::command]
async fn storage_info() -> Result<mumdia_console::storage::Info, String> {
    tauri::async_runtime::spawn_blocking(mumdia_console::storage::info)
        .await
        .map_err(|e| format!("reading the storage folder stopped unexpectedly: {e}"))
}

/// Choose the storage folder (`folder: null` goes back to the default) and whether the
/// Python environments move with it, then return the new state.
///
/// Refused while anything is running, for the same reason as a removal: a search, an
/// installation or a library build is reading or writing the folders this moves, and
/// would carry on in the old place. Nothing is copied: the caches, libraries and models
/// are rebuilt or downloaded again where the new folder is, and the old folder can be
/// cleared from the Managed data card before the change or removed by hand.
#[tauri::command]
async fn storage_set(
    state: tauri::State<'_, AppState>,
    folder: Option<String>,
    move_environments: bool,
) -> Result<mumdia_console::storage::Info, String> {
    let runs = Arc::clone(&state.runs);
    let installer = Arc::clone(&state.installer);
    let thermo = Arc::clone(&state.thermo);
    let diann = Arc::clone(&state.diann);
    let viewers = Arc::clone(&state.viewers);
    tauri::async_runtime::spawn_blocking(move || {
        // Off the window thread now, so two clicks could otherwise interleave their writes.
        // Lock order: `SET` -> (`runs`, `installer`, `thermo`, `diann`, `viewers`) ->
        // `BOOTSTRAP_CACHE` -> cache invalidations.
        static SET: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = SET.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(busy) =
            managed_work_in_progress_arc(&runs, &installer, &thermo, &diann, &viewers)
        {
            return Err(format!(
                "{busy}. Wait for it to finish, or stop it, before changing the storage folder."
            ));
        }
        mumdia_console::storage::set(folder.as_deref(), move_environments)?;
        // The install trackers keep a terminal state that describes the old folders.
        for env in [
            components::Env::Primary,
            components::Env::Ms2pip,
            components::Env::Visdia,
        ] {
            installer.forget(env);
        }
        thermo.forget();
        diann.forget();
        invalidate_doctor_caches();
        Ok(mumdia_console::storage::info())
    })
    .await
    .map_err(|e| format!("updating the storage folder stopped unexpectedly: {e}"))?
}

/// Delete one managed component's data, and return the bytes freed with the new list.
///
/// Destructive, so it refuses while anything might be reading those files: a search
/// holds the Python environment open, an installation is writing into it, and a
/// library build is writing the cache. A component in the program folder is removed by an
/// elevated copy of the application (`components::remove_as_needed`), which waits for the
/// permission prompt, so the work runs off the interface thread.
#[tauri::command]
async fn components_remove(
    state: tauri::State<'_, AppState>,
    id: String,
) -> Result<serde_json::Value, String> {
    let runs = Arc::clone(&state.runs);
    let installer = Arc::clone(&state.installer);
    let thermo = Arc::clone(&state.thermo);
    let diann = Arc::clone(&state.diann);
    let viewers = Arc::clone(&state.viewers);
    tauri::async_runtime::spawn_blocking(move || {
        if let Some(busy) =
            managed_work_in_progress_arc(&runs, &installer, &thermo, &diann, &viewers)
        {
            return Err(format!(
                "{busy}. Wait for it to finish, or stop it, before removing anything."
            ));
        }
        let freed = components::remove_as_needed(&id)?;
        // The install trackers keep a terminal `done` on purpose, so without this a removed
        // component would go on reporting itself installed until the application restarted.
        match id.strip_prefix(components::USER_COPY_PREFIX).unwrap_or(&id) {
            "primary" => installer.forget(components::Env::Primary),
            "ms2pip" => installer.forget(components::Env::Ms2pip),
            "visdia" => installer.forget(components::Env::Visdia),
            "thermo" => thermo.forget(),
            "libraries" => diann.forget(),
            _ => {}
        }
        invalidate_doctor_caches();
        Ok(serde_json::json!({
            "freed_bytes": freed,
            "dir": components::data_dir().display().to_string(),
            "items": components::removable(),
        }))
    })
    .await
    .map_err(|e| format!("the removal stopped unexpectedly: {e}"))?
}

/// Everything that must be true before a search can start.
///
/// Checked here rather than at the moment of starting, so the interface can explain
/// and offer a fix instead of reporting a failure.
#[tauri::command]
async fn preflight(
    state: tauri::State<'_, AppState>,
    req: run::Request,
) -> Result<serde_json::Value, String> {
    let installer = Arc::clone(&state.installer);
    tauri::async_runtime::spawn_blocking(move || {
        let (exe, _) = engine::resolve()?;
        let mut blockers: Vec<String> = Vec::new();
        let mut warnings: Vec<String> = Vec::new();

        // One shared cached `doctor --json --config` answers both the sidecar requirement
        // and the vendor-converter verdict (2 -> 1 spawn cold, 868 -> 1 across a batch).
        match doctor_snapshot_cached(&exe, req.config.as_deref()) {
            Ok(v) => {
                match needs_no_sidecar_of(&v) {
                    Ok(true) => blockers.push(
                        "This configuration would run without any of the analysis components, which \
                         identifies far fewer peptides. Choose a preset that uses retention-time \
                         modelling, or install the components."
                            .into(),
                    ),
                    Ok(false) => {}
                    Err(e) => blockers.push(e),
                }
                let conv = converters_of(&v);
                let (b, notes) = thermo::converter_verdict(&req.mzml, &conv);
                blockers.extend(b);
                warnings.extend(notes);
            }
            Err(e) => {
                blockers.push(e);
                if req
                    .mzml
                    .iter()
                    .any(|m| thermo::needs(m) != thermo::Needs::Nothing)
                {
                    warnings.push(
                        "Could not ask the engine which vendor converters it would use; the \
                         selected vendor files will be converted when the search starts, or \
                         fail there."
                            .into(),
                    );
                }
            }
        }

        // A FASTA search predicts its library with whatever the configuration names, and the
        // engine default is the native models, which the engine refuses. Blocked here too, not
        // only by `builtin_plan`, so a configuration from the settings editor or a batch is
        // covered as well; the missing-1/K0 warning likewise.
        if req.fasta.is_some() {
            if let Ok(cfg) = predictors::read_preset(req.config.as_deref()) {
                let diapasef = predictors::any_diapasef(&req.mzml);
                let p = predictors::Predictors::of(&cfg);
                if let Some(b) = predictors::blocked(&p, diapasef) {
                    blockers.push(b);
                } else if let Some(w) = predictors::warning(&p, diapasef) {
                    warnings.push(w);
                }
            }
        }

        let comp = installer.refresh(components::Env::Primary);
        if !comp.complete {
            blockers.push(components::blocker(&comp));
        }

        // Where the search writes: the results folder and a chosen storage folder must take a
        // write and a rename; a network or OneDrive location, or a nearly full storage folder,
        // is a warning (`storage::preflight`).
        let (b, w) = mumdia_console::storage::preflight(&req.out_dir);
        blockers.extend(b);
        warnings.extend(w);

        // Room on disk. The engine cannot resume, so filling the volume at hour three
        // loses the whole search; this is the cheapest possible moment to notice.
        // One run scales with its own file. A pooled experiment keeps every run's
        // intermediates under one output directory, so the relevant input size is the
        // total: estimating from a single file would understate an eight-run experiment
        // roughly eightfold, and the engine cannot resume.
        let disk = if req.experiment && req.mzml.len() > 1 {
            pf::disk_multi(&req.mzml, &req.out_dir)
        } else {
            pf::disk(
                req.mzml.first().map(|s| s.as_str()).unwrap_or(""),
                &req.out_dir,
            )
        };

        // The INPUT volume, separately. `raw::ensure_mzml` writes the converted mzML
        // beside the input whenever that directory is writable, typically two to four
        // times the vendor file, but the estimate above only ever asked about the output
        // volume. A vendor file on a nearly-full acquisition drive with results aimed at a
        // roomy one passed preflight and then filled the acquisition drive mid-conversion,
        // and the engine cannot resume.
        let conversion = pf::conversion_space(&req.mzml);
        for w in conversion {
            warnings.push(w);
        }
        if !disk.unknown && !disk.enough {
            let gb = |b: u64| format!("{:.1} GB", b as f64 / 1e9);
            warnings.push(format!(
                "This search may need about {} and the drive has {} free. A search cannot \
                 resume, so running out part-way loses all of it.",
                gb(disk.estimated_output_bytes),
                gb(disk.free_bytes)
            ));
        }

        Ok(serde_json::json!({
            "ok": blockers.is_empty(),
            "blockers": blockers,
            "warnings": warnings,
            "disk": disk,
            "components_complete": comp.complete,
        }))
    })
    .await
    .map_err(|e| format!("preflight stopped unexpectedly: {e}"))?
}

/// The output folders of searches this application is running now.
fn running_dirs(runs: &Mutex<HashMap<String, Arc<run::Run>>>) -> Vec<String> {
    runs.lock()
        .map(|r| r.values().filter_map(|h| h.active_out_dir()).collect())
        .unwrap_or_default()
}

/// Past runs, read back from the folders they wrote.
///
/// The interface remembers which folders it has used; the content of each entry
/// comes from the folder itself. Every remembered folder comes back with a status, so
/// a search moved on disk, one that failed or one still running is listed with the
/// reason rather than silently left out (#282): completed searches first, newest first,
/// then the others.
#[tauri::command]
async fn history(
    state: tauri::State<'_, AppState>,
    dirs: Vec<String>,
) -> Result<Vec<run::HistoryItem>, String> {
    let runs = Arc::clone(&state.runs);
    tauri::async_runtime::spawn_blocking(move || run::history_list(&dirs, &running_dirs(&runs)))
        .await
        .map_err(|e| format!("reading history stopped unexpectedly: {e}"))
}

/// Classify one folder the user picked with "Add an existing output folder", so the
/// interface can add it to History or say why it does not.
#[tauri::command]
async fn history_check(
    state: tauri::State<'_, AppState>,
    dir: String,
) -> Result<run::HistoryItem, String> {
    let runs = Arc::clone(&state.runs);
    tauri::async_runtime::spawn_blocking(move || {
        let key = run::dir_key(&dir);
        let running = running_dirs(&runs).iter().any(|d| run::dir_key(d) == key);
        run::history_item(Path::new(&dir), running)
    })
    .await
    .map_err(|e| format!("checking the folder stopped unexpectedly: {e}"))
}

/// Peaks per MS2 spectrum for a chosen file, so the peak cap can be set from the
/// file rather than from another acquisition.
#[tauri::command]
async fn peak_census(mzml: String) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || pf::peak_census(&mzml))
        .await
        .map_err(|e| format!("the peak census stopped unexpectedly: {e}"))?
}

/// How the engine would read the isolation windows of each selected mzML
/// (`ztscan::probe_all`): a SCIEX ZT Scan DIA file names its quadrupole positions and not
/// its window, and is refused without `convert.isolation_half_width`, so the interface says
/// so and fills in the half-width before a search starts. Off the interface thread: each
/// file costs an engine process of about two seconds.
#[tauri::command]
async fn scanning_probe(mzml: Vec<String>) -> Result<Vec<mumdia_console::ztscan::Probe>, String> {
    tauri::async_runtime::spawn_blocking(move || mumdia_console::ztscan::probe_all(&mzml))
        .await
        .map_err(|e| e.to_string())
}

/// The ZT Scan analysis turned off, as overrides on top of the chosen preset
/// (`ztscan::off_overrides`): the engine runs it for ZT Scan files by itself.
#[tauri::command]
fn ztscan_off() -> Result<std::collections::BTreeMap<String, serde_json::Value>, String> {
    mumdia_console::ztscan::off_overrides()
}

/// The settings schema the editor renders its form from.
#[tauri::command]
fn config_schema() -> Result<settings::Schema, String> {
    settings::load_schema()
}

/// Write an override set, then ask the engine whether it accepts it.
///
/// Validating here rather than at run time is the point: a value the engine would
/// reject is reported next to the field while it is being edited. The engine is asked
/// before the file is replaced (`settings::derive_checked`), so a refused edit leaves the
/// saved settings as they were. Off the interface thread: the check runs the engine.
#[tauri::command]
async fn save_settings(
    name: String,
    overrides: std::collections::BTreeMap<String, serde_json::Value>,
) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        settings::derive_checked(&name, None, overrides, &settings::validate)
    })
    .await
    .map_err(|e| format!("saving settings stopped unexpectedly: {e}"))?
}

/// Ask the engine whether an override set (the Settings screen's values, relative to the
/// engine defaults) is a configuration it accepts, without making it the one in use: how a
/// setup is checked before its summary is shown, so a setup the engine refuses changes
/// nothing (#297). Written to a scratch file of its own, never to the file a search uses,
/// and under a name no other check has, so two checks at once do not remove each other's.
#[tauri::command]
async fn check_settings(
    overrides: std::collections::BTreeMap<String, serde_json::Value>,
) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        settings::check_with(None, &overrides, &settings::validate)
    })
    .await
    .map_err(|e| format!("checking settings stopped unexpectedly: {e}"))?
}

/// The named setups (`setups::list_in`) and the folder they are kept in.
#[tauri::command]
async fn setups_list() -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let dir = setups::dir();
        serde_json::json!({
            "dir": dir.display().to_string(),
            "items": setups::list_in(&dir),
        })
    })
    .await
    .map_err(|e| format!("listing setups stopped unexpectedly: {e}"))
}

/// Keep a setup under a name. One already saved under that name is replaced only with
/// `overwrite`; otherwise its name comes back, for the interface to ask.
#[tauri::command]
async fn setups_save(
    name: String,
    settings: serde_json::Value,
    overwrite: bool,
) -> Result<setups::SaveOutcome, String> {
    tauri::async_runtime::spawn_blocking(move || {
        setups::save_in(&setups::dir(), &name, &settings, overwrite)
    })
    .await
    .map_err(|e| format!("saving the setup stopped unexpectedly: {e}"))?
}

/// One named setup, read and brought up to the current format, for the interface to check
/// and show before it is applied.
#[tauri::command]
async fn setups_read(id: String) -> Result<setups::Document, String> {
    tauri::async_runtime::spawn_blocking(move || setups::read_in(&setups::dir(), &id))
        .await
        .map_err(|e| format!("reading the setup stopped unexpectedly: {e}"))?
}

#[tauri::command]
async fn setups_rename(id: String, name: String) -> Result<setups::Item, String> {
    tauri::async_runtime::spawn_blocking(move || setups::rename_in(&setups::dir(), &id, &name))
        .await
        .map_err(|e| format!("renaming the setup stopped unexpectedly: {e}"))?
}

#[tauri::command]
async fn setups_delete(id: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || setups::delete_in(&setups::dir(), &id))
        .await
        .map_err(|e| format!("deleting the setup stopped unexpectedly: {e}"))?
}

/// Write a named setup to a file the user chose, exactly as it is kept.
#[tauri::command]
async fn setups_export(id: String, path: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || setups::export_in(&setups::dir(), &id, &path))
        .await
        .map_err(|e| format!("exporting the setup stopped unexpectedly: {e}"))?
}

/// Write the current setup to a file the user chose ("Save to a file").
#[tauri::command]
async fn setup_write(
    path: String,
    name: String,
    settings: serde_json::Value,
) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || setups::write_file(&path, &name, &settings))
        .await
        .map_err(|e| format!("writing the setup stopped unexpectedly: {e}"))?
}

/// Read a settings file the user chose ("Load from a file"), for the interface to check and
/// show before it is applied.
#[tauri::command]
async fn setup_read(path: String) -> Result<setups::Document, String> {
    tauri::async_runtime::spawn_blocking(move || setups::read_file(&path))
        .await
        .map_err(|e| format!("reading the setup file stopped unexpectedly: {e}"))?
}

/// The run configuration for the built-in library path: the chosen preset (or the
/// engine defaults when none) with the Search screen's digest fields merged on top,
/// validated by the engine like a saved settings file.
///
/// `other` writes the configuration of the files of a batch searched separately that take
/// other bands than its diaPASEF files, to a file of its own: the batch reads both, one run
/// after another, so neither may replace the other.
#[tauri::command]
async fn derive_config(
    base: Option<String>,
    overrides: std::collections::BTreeMap<String, serde_json::Value>,
    other: Option<bool>,
) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        // The Search screen's m/z limits, before a configuration is written: a highest
        // fragment m/z of 1 is a positive number the engine would accept, and an empty library.
        mumdia_console::mzlimits::MzLimits::of_overrides(&overrides)?.check()?;
        let name = if other.unwrap_or(false) {
            "search-derived-other"
        } else {
            "search-derived"
        };
        settings::derive_checked(name, base.as_deref(), overrides, &settings::validate)
    })
    .await
    .map_err(|e| format!("deriving the configuration stopped unexpectedly: {e}"))?
}

/// What a FASTA search on the built-in path will predict its library with, and the
/// configuration its settings are derived from (`predictors::plan`).
///
/// The preset selected by default is the imported-library one, which names no fragment
/// predictor; deriving from it ran FASTA searches on the native models. A preset that names
/// none is therefore replaced by the first recipe whose interpreters the engine finds: the
/// diaPASEF recipe for a timsTOF diaPASEF `.d`, then MS2PIP or AlphaPeptDeep with DeepLC.
/// Each candidate costs one `mumdia doctor`, so this runs off the interface thread.
///
/// `diapasef` says which acquisition the library is for. Unset, it is read from the
/// selected spectra; a library built without spectra (issue #233) passes the choice the
/// user made on the Search screen.
#[tauri::command]
async fn builtin_plan(
    preset: Option<String>,
    mzml: Vec<String>,
    diapasef: Option<bool>,
) -> Result<predictors::Plan, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let selected = predictors::read_preset(preset.as_deref())?;
        let diapasef = diapasef.unwrap_or_else(|| predictors::any_diapasef(&mzml));
        let dir = materialise_presets()?;
        // A preset this application ships (or the engine defaults) may be replaced by a
        // recipe; a settings file the user saved may not, since that would drop the edits.
        let replaceable = preset
            .as_deref()
            .filter(|p| !p.trim().is_empty())
            .map(|p| {
                Path::new(p)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| PRESET_FILES.iter().any(|(name, _)| *name == n))
            })
            .unwrap_or(true);
        let engine = engine::resolve().ok().map(|(p, _)| p);
        let usable = |cfg: &Path| {
            engine
                .as_deref()
                .is_some_and(|e| predictors::doctor_ok(e, cfg))
        };
        Ok(predictors::plan(
            preset.as_deref(),
            &selected,
            replaceable,
            diapasef,
            &dir,
            &usable,
        ))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// The modifications the engine knows by name, with the Search tab's quick sets: the
/// engine's own catalogue file, so the list offered is the list the engine accepts.
#[tauri::command]
fn modifications() -> Result<serde_json::Value, String> {
    serde_json::from_str(mumdia_console::mods::CATALOGUE_JSON)
        .map_err(|e| format!("the modification catalogue does not parse: {e}"))
}

/// The cleavage presets the engine's digest and the DIA-NN build both apply
/// (`mumdia-core/src/enzymes.json`), for the Search screen's Cleavage choice.
#[tauri::command]
fn enzymes() -> Vec<mumdia_console::enzymes::Preset> {
    mumdia_console::enzymes::presets()
}

/// The size of the chosen search space and the band plan this machine would use for it.
///
/// Reading a whole proteome takes a moment, so it runs off the interface thread.
#[tauri::command]
async fn search_space(req: sizing::SpaceRequest) -> Result<serde_json::Value, String> {
    let gen = sizing::next_estimate_generation();
    tauri::async_runtime::spawn_blocking(move || {
        let engine = engine::resolve().ok().map(|(p, _)| p);
        sizing::estimate_with_cancel(&req, engine.as_deref(), Some(gen))
    })
    .await
    .map_err(|e| e.to_string())
    .and_then(|s| serde_json::to_value(s).map_err(|e| e.to_string()))
}

/// The override set a preset file amounts to, so the settings editor can start from
/// the preset selected on the Search screen instead of from the engine defaults.
#[tauri::command]
async fn config_overrides(
    path: String,
) -> Result<std::collections::BTreeMap<String, serde_json::Value>, String> {
    tauri::async_runtime::spawn_blocking(move || settings::overrides_of(&path))
        .await
        .map_err(|e| format!("reading preset overrides stopped unexpectedly: {e}"))?
}

/// Start a search. Returns the run id used by every subsequent call.
#[tauri::command]
async fn start_run(state: tauri::State<'_, AppState>, req: run::Request) -> Result<String, String> {
    let runs = Arc::clone(&state.runs);
    let id = format!("run-{}", state.next_id.fetch_add(1, Ordering::SeqCst) + 1);
    tauri::async_runtime::spawn_blocking(move || {
        let handle = run::start(id.clone(), req)?;
        runs.lock()
            .map_err(|_| "internal state is poisoned".to_string())?
            .insert(id.clone(), handle);
        Ok(id)
    })
    .await
    .map_err(|e| format!("starting the run stopped unexpectedly: {e}"))?
}

/// Poll one run. The interface calls this on a timer; everything it displays is here.
#[tauri::command]
fn run_state(state: tauri::State<'_, AppState>, id: String) -> Option<run::Snapshot> {
    let runs = state.runs.lock().ok()?;
    runs.get(&id).map(|r| r.snapshot())
}

/// Stop a run: kill the process tree, then sweep the temporary files it left.
#[tauri::command]
fn cancel_run(state: tauri::State<'_, AppState>, id: String) -> Result<(), String> {
    let handle = {
        let runs = state
            .runs
            .lock()
            .map_err(|_| "internal state is poisoned".to_string())?;
        runs.get(&id).cloned()
    };
    match handle {
        Some(r) => {
            // Killing waits for SIGTERM to be given a chance on Unix, so do it off
            // the command thread and let the interface keep polling meanwhile.
            std::thread::spawn(move || r.cancel());
            Ok(())
        }
        None => Err(format!("no such run: {id}")),
    }
}

/// The engine's `library.json` beside a precursor table, when it describes that table:
/// a library `build-library` wrote. `None` for any other table.
#[tauri::command]
async fn library_info(precursors: String) -> Result<Option<serde_json::Value>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        mumdia_console::library::info_for(Path::new(&precursors))
    })
    .await
    .map_err(|e| format!("reading library metadata stopped unexpectedly: {e}"))
}

/// Copy a library's tables (with their reports and `library.json`) into a folder the user
/// chose; returns the copied precursor and fragment tables.
#[tauri::command]
async fn copy_library(
    precursors: String,
    fragments: String,
    dest: String,
) -> Result<(String, String), String> {
    // A whole-proteome library is gigabytes, so the copy runs off the interface thread.
    tauri::async_runtime::spawn_blocking(move || {
        mumdia_console::library::copy_to(
            Path::new(&precursors),
            Path::new(&fragments),
            Path::new(&dest),
        )
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Open a folder in the platform file manager.
#[tauri::command]
async fn reveal(path: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        let p = Path::new(&path);
        // A folder only: opening a file would start whatever program it is.
        if !p.is_dir() {
            return Err(format!("{path} is not a folder"));
        }
        #[cfg(windows)]
        let r = std::process::Command::new("explorer").arg(p).spawn();
        #[cfg(target_os = "macos")]
        let r = std::process::Command::new("open").arg(p).spawn();
        #[cfg(all(unix, not(target_os = "macos")))]
        let r = std::process::Command::new("xdg-open").arg(p).spawn();
        // `explorer` returns a non-zero exit code even on success, so only the spawn
        // itself is checked.
        r.map(|_| ())
            .map_err(|e| format!("could not open {path}: {e}"))
    })
    .await
    .map_err(|e| format!("opening the folder stopped unexpectedly: {e}"))?
}

/// Configuration presets shipped beside the engine, for the input screen.
///
/// Found rather than hard-coded: the release archive carries `configs/examples/`, and
/// listing what is actually there means a preset cannot be offered that does not
/// exist. An empty list is a valid answer and the interface says so.
#[tauri::command]
async fn presets() -> Result<Vec<serde_json::Value>, String> {
    tauri::async_runtime::spawn_blocking(presets_sync)
        .await
        .map_err(|e| format!("listing presets stopped unexpectedly: {e}"))
}

fn presets_sync() -> Vec<serde_json::Value> {
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();

    // Materialised copies first: in a packaged build this is the only place they
    // exist. See `materialise_presets` for why they are compiled in rather than
    // shipped as bundle resources.
    let materialised = match materialise_presets() {
        Ok(d) => {
            dirs.push(d.clone());
            Some(d)
        }
        Err(e) => {
            eprintln!("could not write the bundled presets: {e}");
            None
        }
    };

    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            // A copy placed beside the application by hand, or by a release archive,
            // wins over the compiled-in ones: someone who drops a config there means
            // it.
            dirs.insert(0, d.join("configs").join("examples"));
            // Three levels from `desktop/target/<profile>/` to the repository root,
            // not four. The development case, and it must beat the materialised
            // copies so an edited example config takes effect without reinstalling.
            dirs.insert(1, d.join("../../../configs/examples"));
        }
    }

    // A preset this application refuses to run must not be offered. `preflight`
    // blocks a configuration needing no Python sidecar, so `native.json` -- a valid
    // configuration for a command-line user -- was listed and then rejected, and the
    // rejection told the reader to choose a preset that uses retention-time
    // modelling. Offering a choice that cannot be taken is worse than not offering
    // it.
    //
    // Decided by asking the engine rather than by filename, which is the same
    // authority `preflight` uses; a renamed or added native-only config is filtered
    // for the same reason without anyone remembering to update a list.
    let engine = engine::resolve().ok().map(|(exe, _)| exe);

    let mut out = Vec::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        // The compiled-in presets share their folder with what the application writes
        // there (`settings::config_dir`: "My settings", a search's derived configuration),
        // which are not presets. Listed, the last search's derived configuration was offered
        // as a preset, and a setup (#297) could name it: only the compiled-in names are
        // offered from that folder.
        let shipped_only = materialised.as_deref() == Some(dir.as_path());
        let mut found: Vec<_> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "json"))
            .filter(|p| !shipped_only || is_shipped_preset(p))
            .collect();
        found.sort();
        let needs_no_sidecar: Vec<Option<bool>> = if let Some(exe) = &engine {
            let paths: Vec<String> = found.iter().map(|p| p.display().to_string()).collect();
            std::thread::scope(|s| {
                let handles: Vec<_> = paths
                    .iter()
                    .map(|path| {
                        s.spawn(move || {
                            doctor_snapshot_cached(exe, Some(path.as_str()))
                                .ok()
                                .and_then(|v| needs_no_sidecar_of(&v).ok())
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().ok().flatten())
                    .collect()
            })
        } else {
            vec![None; found.len()]
        };
        for (i, p) in found.into_iter().enumerate() {
            // Only a definite "needs nothing" excludes a preset. An engine that
            // cannot answer must not silently empty the list.
            if needs_no_sidecar.get(i).copied().flatten() == Some(true) {
                continue;
            }
            let path = p.display().to_string();
            let name = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("config")
                .to_string();
            out.push(serde_json::json!({
                "name": name,
                "path": path,
            }));
        }
        if !out.is_empty() {
            break;
        }
    }
    out
}

/// The example configurations, compiled in.
///
/// # Why compiled in and not bundle resources
///
/// They live at `configs/examples/` in the repository, outside `src-tauri`, and a
/// Tauri resource path containing `..` does not work: the list form places it in a
/// literal `_up_` directory and the map form fails with "Access is denied". The
/// settings schema and the two requirement files are compiled in for exactly this
/// reason, so this follows them.
///
/// # Why this is not optional
///
/// `preflight` refuses to start a search that needs no Python sidecar at all,
/// because that is the weak native path. The engine's own defaults ARE that path, so
/// a run with no configuration is always blocked. With no presets to choose from,
/// the packaged application therefore could not run anything: the blocker told the
/// user to "choose a preset that uses retention-time modelling" while the preset
/// list was empty. Found by extracting the MSI, not by any test.
const PRESET_FILES: &[(&str, &str)] = &[
    (
        "diann-library.json",
        include_str!("../../../configs/examples/diann-library.json"),
    ),
    // The diaPASEF recipe, which `builtin_plan` chooses for a timsTOF diaPASEF `.d` when
    // its interpreters are found.
    (
        "diapasef.json",
        include_str!("../../../configs/examples/diapasef.json"),
    ),
    // The SCIEX ZT Scan DIA recipe: the imported-library recipe plus the keys of the ZT Scan
    // analysis, set explicitly (`ztscan::RECIPE`). The engine turns the same keys on for ZT
    // Scan files by itself under any preset; the search screen only turns them off on request.
    ("ztscan.json", mumdia_console::ztscan::RECIPE),
    (
        "fasta-sidecars.json",
        include_str!("../../../configs/examples/fasta-sidecars.json"),
    ),
    (
        "fasta-peptdeep.json",
        include_str!("../../../configs/examples/fasta-peptdeep.json"),
    ),
    (
        "native.json",
        include_str!("../../../configs/examples/native.json"),
    ),
];

/// Whether `path` is named like one of the compiled-in presets.
fn is_shipped_preset(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| PRESET_FILES.iter().any(|(name, _)| *name == n))
}

/// Write the compiled-in presets into the per-user data directory and return it.
///
/// Rewritten every call rather than only when absent, so that upgrading the
/// application updates the configurations it ships. A file the user edited in place
/// is therefore overwritten, which is why `save_settings` writes elsewhere and why
/// the interface never offers these as editable.
fn materialise_presets() -> Result<PathBuf, String> {
    let dir = components::data_dir().join("configs");
    {
        let guard = preset_cache().lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref() == Some(&dir) {
            return Ok(dir);
        }
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    for (name, body) in PRESET_FILES {
        let path = dir.join(name);
        // Compare before writing: this runs on every visit to the search screen, and
        // rewriting three files each time would churn the disk for nothing.
        let same = std::fs::read_to_string(&path).is_ok_and(|existing| existing == *body);
        if !same {
            std::fs::write(&path, body)
                .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        }
    }
    *preset_cache().lock().unwrap_or_else(|e| e.into_inner()) = Some(dir.clone());
    Ok(dir)
}

fn main() {
    // `--install-components` / `--remove-components`: the elevated helper the Setup screen
    // starts for the program folder, or an administrator's deployment script
    // (`elevate`). It does its work and exits without opening a window.
    let args: Vec<String> = std::env::args_os()
        .skip(1)
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    if let Some(parsed) = elevate::parse(&args) {
        let code = match parsed {
            Ok(inv) => elevate::helper_main(&inv),
            Err(e) => {
                use std::io::Write as _;
                let _ = writeln!(std::io::stderr(), "{e}");
                elevate::EXIT_USAGE
            }
        };
        std::process::exit(code);
    }
    let state = AppState::default();
    state
        .install_on_start
        .store(elevate::wants_install_on_start(&args), Ordering::Relaxed);

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(state)
        .setup(|app| {
            // Tell the engine and component lookups where the bundler put things.
            // Without this an AppImage cannot find its own engine: its resources live
            // under `usr/lib/<app>/`, not beside the executable, so every
            // `exe.parent()` candidate misses.
            match app.path().resource_dir() {
                Ok(dir) => engine::set_resource_dir(dir),
                Err(e) => eprintln!("could not resolve the resource directory: {e}"),
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            engine_info,
            builtin_plan,
            components_status,
            components_install,
            components_removable,
            components_remove,
            components_recheck,
            startup_request,
            storage_info,
            storage_set,
            vcruntime_install,
            vcruntime_state,
            config_schema,
            save_settings,
            check_settings,
            setups_list,
            setups_save,
            setups_read,
            setups_rename,
            setups_delete,
            setups_export,
            setup_write,
            setup_read,
            derive_config,
            modifications,
            enzymes,
            search_space,
            config_overrides,
            peak_census,
            scanning_probe,
            ztscan_off,
            history,
            history_check,
            preflight,
            start_run,
            run_state,
            cancel_run,
            reveal,
            library_info,
            copy_library,
            presets,
            diann_status,
            diann_set_path,
            diann_acknowledge,
            diann_build,
            diann_import,
            diann_merge,
            diann_build_state,
            thermo_status,
            thermo_install,
            open_url,
            vendor_of,
            vendors_of,
            msconvert_status,
            diann_library_plan,
            diann_cancel,
            visdia_open
        ])
        .on_window_event(|window, event| {
            // Closing the window must not leave an engine, or a Python worker, running
            // with no way to reach it. Every live run is stopped first.
            if let tauri::WindowEvent::Destroyed = event {
                if let Some(state) = window.app_handle().try_state::<AppState>() {
                    let handles: Vec<_> = state
                        .runs
                        .lock()
                        .map(|r| r.values().cloned().collect())
                        .unwrap_or_default();
                    // `cancel` is inert on a finished run, and one still starting is
                    // stopped as soon as its process exists.
                    for h in handles {
                        h.cancel();
                    }
                    // A viewer has no window of its own; nothing else would stop it.
                    state.viewers.stop_all();
                    // A library build runs DIA-NN, which would outlive the window too.
                    state.diann.cancel();
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("failed to start the MuMDIA console");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_compiled_in_preset_parses_and_needs_a_sidecar() {
        // Two properties, and the second is the one whose absence made a packaged
        // application unable to run anything at all.
        //
        // `preflight` blocks a configuration that needs no Python sidecar, because
        // that is the weak native path. The engine's defaults ARE that path, so a run
        // with no configuration is always blocked. If the preset list is empty, or
        // every preset in it is native-only, the user is told to choose a preset that
        // uses retention-time modelling and has nothing to choose.
        assert!(!PRESET_FILES.is_empty(), "there must be presets to offer");

        let mut sidecar_presets = 0;
        for (name, body) in PRESET_FILES {
            let v: serde_json::Value = serde_json::from_str(body)
                .unwrap_or_else(|e| panic!("{name} is not valid JSON: {e}"));

            // A preset that reaches for a Python role. Checked structurally rather
            // than by name, so the assertion survives a renamed file.
            let reaches_python = ["rescore", "predict_frag", "mbr"].iter().any(|section| {
                v.get(section).is_some_and(|s| {
                    s.get("python").is_some()
                        || s.get("deeplc_python").is_some()
                        || s.get("ms2pip_python").is_some()
                        || s.get("rt_predictor").is_some_and(|r| r != "native")
                        || s.get("predictor").is_some_and(|r| r != "native")
                        || s.get("classifier").is_some_and(|c| c != "native_tda")
                })
            });
            if reaches_python {
                sidecar_presets += 1;
            }
        }
        assert!(
            sidecar_presets > 0,
            "at least one preset must use a Python sidecar, or `preflight` blocks \
             every run a packaged application can start"
        );
    }

    #[test]
    fn presets_are_materialised_where_a_packaged_build_can_find_them() {
        // The packaged MSI ships no `configs/` directory: the examples live outside
        // `src-tauri` and a Tauri resource path containing `..` does not work. So they
        // are compiled in and written out, and this asserts the writing works.
        let dir = materialise_presets().expect("presets must materialise");
        for (name, body) in PRESET_FILES {
            let path = dir.join(name);
            assert!(path.is_file(), "{} was not written", path.display());
            assert_eq!(
                std::fs::read_to_string(&path).unwrap(),
                *body,
                "{name} was written with different content"
            );
        }
        // Idempotent: this runs on every visit to the search screen.
        let again = materialise_presets().expect("second call must also succeed");
        assert_eq!(again, dir);
    }

    #[test]
    fn a_preset_the_application_refuses_to_run_is_not_offered() {
        // `native.json` is native-only, and `preflight` blocks exactly that. It was
        // offered and then rejected, with the rejection advising the reader to pick a
        // preset that uses retention-time modelling.
        //
        // Requires a resolvable engine, because the filter asks the engine.
        if engine::resolve().is_err() {
            eprintln!("no engine resolvable; skipping");
            return;
        }
        let names: Vec<String> = presets_sync()
            .into_iter()
            .map(|p| p["name"].as_str().unwrap_or_default().to_string())
            .collect();
        assert!(
            !names.iter().any(|n| n == "native"),
            "the native-only preset must not be offered: {names:?}"
        );
        assert!(
            names.iter().any(|n| n == "diann-library"),
            "the sidecar presets must survive the filter: {names:?}"
        );
    }

    #[test]
    fn what_the_application_writes_beside_the_presets_is_not_offered_as_one() {
        // "My settings" and a search's derived configuration are written in the folder the
        // compiled-in presets are materialised into; neither is a preset.
        let dir = materialise_presets().expect("presets must materialise");
        let stray = dir.join(format!("zz-not-a-preset-{}.json", std::process::id()));
        std::fs::write(&stray, r#"{"rescore": {"classifier": "nn_torch"}}"#).unwrap();
        let listed: Vec<String> = presets_sync()
            .into_iter()
            .filter_map(|p| p["path"].as_str().map(str::to_string))
            .collect();
        let _ = std::fs::remove_file(&stray);
        assert!(
            !listed.iter().any(|p| p.contains("zz-not-a-preset")),
            "{listed:?}"
        );
        assert!(is_shipped_preset(Path::new("/x/diann-library.json")));
        assert!(!is_shipped_preset(Path::new("/x/console.json")));
        assert!(!is_shipped_preset(Path::new("/x/search-derived.json")));
    }

    #[test]
    fn presets_lists_something() {
        // The end-to-end version of the above, through the command the interface
        // actually calls. An empty list here is the blocker.
        let list = presets_sync();
        assert!(
            !list.is_empty(),
            "the interface must be offered at least one preset"
        );
        for p in &list {
            let path = p["path"].as_str().expect("a preset needs a path");
            assert!(
                std::path::Path::new(path).is_file(),
                "{path} is offered but does not exist"
            );
        }
    }

    #[test]
    fn classify_vendor_matches_thermo_label_and_needs() {
        let base = std::env::temp_dir().join(format!("mumdia-classify-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let raw_dir = base.join("waters.raw");
        std::fs::create_dir_all(&raw_dir).unwrap();
        let raw_file = base.join("thermo.raw");
        std::fs::write(&raw_file, b"").unwrap();
        let plain_d = base.join("plain.d");
        std::fs::create_dir_all(&plain_d).unwrap();
        let agilent_d = base.join("agilent.d");
        std::fs::create_dir_all(agilent_d.join("AcqData")).unwrap();
        let wiff = base.join("sciex.wiff");
        let wiff2 = base.join("sciex.wiff2");
        let mzml = base.join("run.mzML");

        for path in [mzml, wiff, wiff2, raw_file, raw_dir, plain_d, agilent_d] {
            let s = path.display().to_string();
            let expected_needs = match thermo::needs(&s) {
                thermo::Needs::Nothing => "Nothing",
                thermo::Needs::ThermoParser => "ThermoParser",
                thermo::Needs::Msconvert => "Msconvert",
            };
            assert_eq!(
                classify_vendor(&s),
                (thermo::label(&s), expected_needs),
                "{s}"
            );
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn needs_no_sidecar_of_and_converters_of_parse_one_doctor_report() {
        let native_only = serde_json::json!({
            "roles": [{"name": "deeplc", "required": false}],
            "thermo": {"configured": "auto", "path": "/usr/bin/trfp", "detail": null},
            "msconvert": {"configured": "/opt/msconvert", "path": null, "detail": "missing"}
        });
        assert_eq!(needs_no_sidecar_of(&native_only), Ok(true));
        let conv = converters_of(&native_only);
        assert_eq!(conv.thermo.configured, "auto");
        assert_eq!(conv.thermo.path.as_deref(), Some("/usr/bin/trfp"));
        assert!(!conv.thermo.explicit());
        assert_eq!(conv.msconvert.configured, "/opt/msconvert");
        assert_eq!(conv.msconvert.path, None);
        assert_eq!(conv.msconvert.detail.as_deref(), Some("missing"));
        assert!(conv.msconvert.explicit());

        let with_sidecar = serde_json::json!({
            "roles": [
                {"name": "rescore", "required": false},
                {"name": "deeplc", "required": true}
            ]
        });
        assert_eq!(needs_no_sidecar_of(&with_sidecar), Ok(false));
        let missing_conv = converters_of(&with_sidecar);
        assert_eq!(missing_conv.thermo.configured, "");
        assert_eq!(missing_conv.msconvert.path, None);

        let missing_roles = serde_json::json!({});
        assert!(needs_no_sidecar_of(&missing_roles).is_err());
    }
}
