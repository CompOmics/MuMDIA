//! Reuse of a FASTA-built spectral library across runs (`predict_frag.library_cache`).
//!
//! A FASTA-mode `run` digests the FASTA, expands peptidoforms and predicts fragment
//! intensities and retention times on every invocation, and one `run` per file is the
//! documented way to search files separately, so each file paid the whole library build
//! again: about an hour of predict-frag on the 9.8M-peptidoform HYE library (perf survey
//! critic item 3). With `predict_frag.library_cache` on (`"auto"`, the default:
//! `libraries/` under the engine's cache root, [`crate::cache`]; or a directory), the
//! orchestrator looks the library up there under a key of everything that determines it,
//! publishes a hit at the paths a build would have written, and stores a miss after
//! building it. The cache is bounded by `MUMDIA_CACHE_MAX_GB` together with the DeepLC
//! projection cache ([`crate::cache::enforce_for`]); a restore and a store record the
//! entry's last use.
//!
//! The key ([`LibraryCache::for_config`]) covers the FASTA's content hash, the `digest`,
//! `peptidoforms` and `predict_frag` sections (all but the cache directory itself), the
//! RNG seed that scrambles decoys, whether the iRT is a deferred DeepLC placeholder, the
//! installed MS2PIP, AlphaPeptDeep, DeepLC and IM2Deep versions that the build would use, the
//! worker scripts' content, and the running executable's content, so a rebuilt engine or
//! an upgraded predictor never picks up an old library. When a version cannot be
//! determined the library is neither looked up nor stored, and the run builds as usual.
//!
//! The run stays in FASTA mode: every decision the orchestrator makes on "is this an
//! imported library" is the one a rebuild would make, and only the three build stages are
//! skipped. A hit is byte-identical to a rebuild when the build is deterministic, which
//! the native predictors are; a sidecar predictor's run-to-run variation is frozen at the
//! stored draw, as reusing any library would.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use mumdia_core::config::{Config, FragPredictorKind, ImPredictorKind, RtPredictorKind};
use mumdia_io::report::{ArtifactReport, Written};
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

/// Bumped when the layout of a cache entry or the key material changes, so an older
/// engine's entries are misses rather than misreadings.
const CACHE_FORMAT: u32 = 1;

/// The two library tables of a FASTA build, by their file names in the run directory.
const TABLES: [&str; 2] = [
    "fragment_library_precursors.parquet",
    "fragment_library_fragments.parquet",
];

/// Free space a library store must leave on the cache's disk, in GiB, when
/// `MUMDIA_CACHE_MIN_FREE_GB` is unset.
const MIN_FREE_AFTER_STORE_GB: f64 = 10.0;
const GIB: f64 = (1u64 << 30) as f64;

/// The free space a library store must leave: `MUMDIA_CACHE_MIN_FREE_GB` (GiB, `0` for no
/// margin), else 10 GiB.
fn min_free_after_store() -> u64 {
    match std::env::var("MUMDIA_CACHE_MIN_FREE_GB")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
    {
        Some(g) if g.is_finite() && g >= 0.0 => (g * GIB) as u64,
        _ => (MIN_FREE_AFTER_STORE_GB * GIB) as u64,
    }
}

/// One stored file in `entry.json`.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
struct StoredFile {
    bytes: u64,
    blake3: String,
    /// Post-publish file modification time (ns since Unix epoch) for fast metadata
    /// validation on zero-copy hardlink hits. `#[serde(default)]` preserves
    /// compatibility with existing `entry.json` files (do NOT bump `CACHE_FORMAT`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mtime_ns: Option<u64>,
}

fn mtime_unix_ns(md: &std::fs::Metadata) -> Option<u64> {
    md.modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos()
        .try_into()
        .ok()
}

#[cfg(unix)]
fn set_readonly_unix(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    if let Ok(md) = std::fs::metadata(path) {
        let mut p = md.permissions();
        if p.mode() & 0o222 != 0 {
            p.set_mode(0o444);
            let _ = std::fs::set_permissions(path, p);
        }
    }
}

#[cfg(unix)]
fn same_filesystem(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(ma), Ok(mb)) => ma.dev() == mb.dev(),
        _ => false,
    }
}

#[cfg(not(unix))]
fn same_filesystem(_a: &Path, _b: &Path) -> bool {
    false
}

/// Publish `src` at `dest`, using a zero-copy hard link on Unix when `allow_hardlink`
/// is true and falling back to a hashed byte copy on Windows, cross-FS, or link error.
/// Returns `(hardlinked, copy_blake3)`.
fn publish_cached_file(
    src: &Path,
    dest: &Path,
    allow_hardlink: bool,
    make_readonly_unix: bool,
    free_check_dir: Option<&Path>,
    margin: u64,
) -> Result<(bool, Option<String>)> {
    let dest_s = dest.to_string_lossy();
    let src_s = src.to_string_lossy();
    #[cfg(unix)]
    if allow_hardlink {
        let target = mumdia_io::table::AtomicPath::new(&dest_s)?;
        let tmp = target.tmp().to_path_buf();
        let _ = std::fs::remove_file(&tmp);
        if std::fs::hard_link(src, &tmp).is_ok() {
            if make_readonly_unix {
                set_readonly_unix(&tmp);
            }
            target.publish()?;
            // POSIX rename is a no-op when both names refer to the same inode; remove
            // the surviving temp link so no `.tmp-*` file remains.
            if tmp.exists() {
                let _ = std::fs::remove_file(&tmp);
            }
            return Ok((true, None));
        }
    }
    #[cfg(not(unix))]
    let _ = allow_hardlink;

    if let Some(dir) = free_check_dir {
        if let Some(free) = crate::storage::free_space(dir) {
            let src_bytes = std::fs::metadata(src)
                .with_context(|| format!("reading {}", src.display()))?
                .len();
            anyhow::ensure!(
                free >= src_bytes.saturating_add(margin),
                "{} has {:.2} GiB free; copying {} ({:.2} GiB) after hard link fallback \
                 would leave less than {:.2} GiB (MUMDIA_CACHE_MIN_FREE_GB)",
                dir.display(),
                free as f64 / GIB,
                src.display(),
                src_bytes as f64 / GIB,
                margin as f64 / GIB
            );
        }
    }
    let digest = mumdia_io::table::publish_byte_copy_hashed(&src_s, &dest_s)?;
    #[cfg(unix)]
    if make_readonly_unix {
        set_readonly_unix(dest);
    }
    #[cfg(not(unix))]
    let _ = make_readonly_unix;
    Ok((false, Some(digest)))
}

/// `entry.json` of one cache entry: the key material and the size and content hash of
/// every stored file.
#[derive(Serialize, Deserialize)]
struct Entry {
    cache_format: u32,
    key: String,
    material: serde_json::Value,
    /// File name (a table or its `.report.json`) to its size and blake3.
    files: std::collections::BTreeMap<String, StoredFile>,
}

/// The four file names an entry holds: each table and its report.
fn entry_files() -> Vec<String> {
    TABLES
        .iter()
        .flat_map(|t| [t.to_string(), format!("{t}.report.json")])
        .collect()
}

/// Remove the digest and peptidoform tables (and their reports) a previous build left in
/// `out_dir`, after a cache hit published a library they did not produce. A missing file
/// is the normal case; any other failure is a warning.
pub fn remove_build_intermediates(out_dir: &str) {
    for name in [
        "peptides.parquet",
        "peptides.parquet.report.json",
        "peptidoforms.parquet",
        "peptidoforms.parquet.report.json",
    ] {
        let path = Path::new(out_dir).join(name);
        match std::fs::remove_file(&path) {
            Ok(()) => info!(
                file = %path.display(),
                "library cache: removed an earlier build's table, which did not produce the \
                 reused library"
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => warn!(
                file = %path.display(),
                error = %e,
                "library cache: could not remove an earlier build's table beside the reused \
                 library"
            ),
        }
    }
}

/// One library's place in the cache.
pub struct LibraryCache {
    dir: PathBuf,
    key: String,
    material: serde_json::Value,
}

impl LibraryCache {
    /// The cache entry for a FASTA build under `cfg`, or `None` when no cache is
    /// configured or the key cannot be determined (the reason is logged).
    ///
    /// `engine` is `(version, git_sha)` from the manifest, recorded for a reader of
    /// `entry.json`; the executable's own hash is what makes the key safe for a dirty or
    /// unversioned build.
    ///
    /// `run_has_im` is the build's `PredictFragParams::run_has_im`, which decides what
    /// `predict_frag.im_predictor = auto` predicts and so what the library holds.
    pub fn for_config(
        cfg: &Config,
        fasta: &str,
        rt_placeholder: bool,
        run_has_im: bool,
        engine: (&str, &str),
    ) -> Option<Self> {
        match Self::keyed(cfg, fasta, rt_placeholder, run_has_im, engine)? {
            Ok(cache) => Some(cache),
            Err(e) => {
                warn!(
                    error = %format!("{e:#}"),
                    "library cache: cannot key this library, so it is built and not stored \
                     (predict_frag.library_cache)"
                );
                None
            }
        }
    }

    /// [`LibraryCache::for_config`] without the log: `None` when no cache is configured, an
    /// error when the key cannot be determined.
    fn keyed(
        cfg: &Config,
        fasta: &str,
        rt_placeholder: bool,
        run_has_im: bool,
        engine: (&str, &str),
    ) -> Option<Result<Self>> {
        // `"auto"` is `libraries/` under the engine's cache root (`crate::cache`).
        let dir = crate::cache::library_dir(cfg)?.path;
        Some(
            key_material(cfg, fasta, rt_placeholder, run_has_im, engine).map(|material| {
                let text = serde_json::to_string(&material).expect("key material serializes");
                let key = mumdia_io::hash::blake3_str(&text)[..24].to_string();
                Self { dir, key, material }
            }),
        )
    }

    /// Whether the cache holds this FASTA's library as a build without a placeholder iRT
    /// stores it (`build-library`'s, with DeepLC's retention times), by the size check a
    /// restore makes first. False when no cache is configured or the key cannot be read.
    pub fn holds_predicted(
        cfg: &Config,
        fasta: &str,
        run_has_im: bool,
        engine: (&str, &str),
    ) -> bool {
        Self::keyed(cfg, fasta, false, run_has_im, engine)
            .and_then(Result::ok)
            .is_some_and(|c| c.validate(&c.entry_dir(), false).is_ok())
    }

    /// The entry's directory.
    pub fn entry_dir(&self) -> PathBuf {
        self.dir.join(&self.key)
    }

    /// The key this library is stored under: the first 24 hex digits of the blake3 of the
    /// key material.
    pub fn key(&self) -> &str {
        &self.key
    }

    /// The cache directory the entry lives in.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The predictor models the key names (`fragment`, `rt` and, when 1/K0 is predicted,
    /// `im`), as recorded in `entry.json`.
    pub fn models(&self) -> &serde_json::Value {
        &self.material["models"]
    }

    /// The entry at `entry_dir`, if it is usable: an `entry.json` of this format and key
    /// that lists exactly the four files, each present at its stored size. With `deep`,
    /// every file's content hash is checked as well.
    fn validate(&self, entry_dir: &Path, deep: bool) -> Result<Entry> {
        let entry_path = entry_dir.join("entry.json");
        let entry: Entry = mumdia_io::json::read_json(&entry_path.to_string_lossy())?;
        anyhow::ensure!(
            entry.cache_format == CACHE_FORMAT && entry.key == self.key,
            "entry.json is for format {} key {}",
            entry.cache_format,
            entry.key
        );
        let want: std::collections::BTreeSet<String> = entry_files().into_iter().collect();
        anyhow::ensure!(
            entry
                .files
                .keys()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>()
                == want,
            "entry.json lists {:?}, not the two tables and their reports",
            entry.files.keys().collect::<Vec<_>>()
        );
        for (name, stored) in &entry.files {
            let path = entry_dir.join(name);
            let md = std::fs::metadata(&path).with_context(|| format!("stored file {name}"))?;
            let got = md.len();
            anyhow::ensure!(
                got == stored.bytes,
                "{name} is {got} bytes, stored at {}; it was changed after it was stored",
                stored.bytes
            );
            if !deep {
                if let Some(want_mtime) = stored.mtime_ns {
                    if let Some(got_mtime) = mtime_unix_ns(&md) {
                        anyhow::ensure!(
                            got_mtime == want_mtime,
                            "{name} modification time changed after it was stored"
                        );
                    }
                }
            }
            if deep {
                let h = mumdia_io::hash::blake3_file(&path.to_string_lossy())?;
                anyhow::ensure!(
                    h == stored.blake3,
                    "{name} no longer has the content it was stored with"
                );
            }
        }
        Ok(entry)
    }

    /// On a hit, publish the stored tables and their reports at `lib_p` and `lib_f` and
    /// return what their reports record. `None` is a miss: no entry, or one whose files
    /// are missing or not the size, mtime, or content they were stored with, which is
    /// logged and then rebuilt over (and replaced by [`LibraryCache::store_with_hashes`]).
    ///
    /// On Unix same-filesystem hits use read-only (`0444`) hard links (all engine writers
    /// rename into place, and POSIX allows unlinking/renaming over `0444` files in a
    /// writable directory). Windows and cross-filesystem hits fall back to hashed byte
    /// copies verified against `entry.json`.
    pub fn restore(&self, lib_p: &str, lib_f: &str) -> Option<(Written, Written)> {
        let entry_dir = self.entry_dir();
        if !entry_dir.join("entry.json").is_file() {
            info!(
                key = %self.key,
                cache = %self.dir.display(),
                "library cache: no stored library for this FASTA and configuration; building it"
            );
            return None;
        }
        // Marked before the copy, so the cache's eviction (`crate::cache`), which keeps an
        // entry used within the last hour, cannot remove it from under this read.
        crate::cache::mark_used(&entry_dir);
        match self.try_restore(&entry_dir, lib_p, lib_f) {
            Ok(w) => {
                info!(
                    key = %self.key,
                    entry = %entry_dir.display(),
                    precursors = w.0.rows,
                    fragments = w.1.rows,
                    "library cache: reusing the stored library; digest, peptidoforms and \
                     predict-frag are skipped (predict_frag.library_cache)"
                );
                Some(w)
            }
            Err(e) => {
                warn!(
                    key = %self.key,
                    entry = %entry_dir.display(),
                    error = %format!("{e:#}"),
                    "library cache: the stored library is unusable; rebuilding it, and the \
                     rebuild replaces the entry"
                );
                None
            }
        }
    }

    fn try_restore(
        &self,
        entry_dir: &Path,
        lib_p: &str,
        lib_f: &str,
    ) -> Result<(Written, Written)> {
        let entry = self.validate(entry_dir, false)?;
        let mut written = Vec::with_capacity(2);
        for (table, out) in TABLES.iter().zip([lib_p, lib_f]) {
            let out_report = format!("{out}.report.json");
            for (name, dest) in [
                (table.to_string(), out.to_string()),
                (format!("{table}.report.json"), out_report.clone()),
            ] {
                let src = entry_dir.join(&name);
                let (_hardlinked, copy_blake3) =
                    publish_cached_file(&src, Path::new(&dest), cfg!(unix), false, None, 0)?;
                if let Some(got) = copy_blake3 {
                    anyhow::ensure!(
                        got == entry.files[&name].blake3,
                        "{name} no longer has the content it was stored with"
                    );
                }
            }
            let report: ArtifactReport = mumdia_io::json::read_json(&out_report)?;
            written.push(report.written());
        }
        let frag = written.pop().expect("two tables");
        let prec = written.pop().expect("two tables");
        Ok((prec, frag))
    }

    /// Store a library just built at `lib_p` and `lib_f` (with their reports). Best
    /// effort: a failure is a warning, since the run's own library is complete either way.
    pub fn store(&self, lib_p: &str, lib_f: &str) {
        self.store_with_hashes(lib_p, lib_f, None, &[]);
    }

    /// Store a library just built at `lib_p` and `lib_f` (with their reports), reusing
    /// `precomputed` `(precursors_blake3, fragments_blake3)` when hardlinked and evicting
    /// LRU entries across `evict_dirs` before checking free space.
    ///
    /// On Unix same-filesystem files are published as read-only (`0444`) hard links into a
    /// private temporary directory beside the entry, which is then renamed into place, so
    /// a reader sees a complete entry or none. Windows and cross-filesystem stores fall
    /// back to hashed byte copies verified against `precomputed` when given. When another
    /// run stored a usable copy of the same key first, this copy is discarded; an unusable
    /// entry is moved aside and replaced. Temporary directories that a killed run left
    /// behind are removed first.
    pub fn store_with_hashes(
        &self,
        lib_p: &str,
        lib_f: &str,
        precomputed: Option<(&str, &str)>,
        evict_dirs: &[PathBuf],
    ) {
        match self.try_store(lib_p, lib_f, precomputed, evict_dirs) {
            Ok(true) => info!(
                key = %self.key,
                entry = %self.entry_dir().display(),
                "library cache: stored this library for later runs (predict_frag.library_cache)"
            ),
            Ok(false) => info!(
                key = %self.key,
                "library cache: another run stored this library first; keeping that copy"
            ),
            Err(e) => warn!(
                key = %self.key,
                cache = %self.dir.display(),
                error = %format!("{e:#}"),
                "library cache: could not store this library; later runs will build it again"
            ),
        }
    }

    /// Move an unusable entry out of the way and remove it. Another run may have done
    /// so already, which is not an error.
    fn set_aside(&self, final_dir: &Path, why: &anyhow::Error) {
        warn!(
            key = %self.key,
            entry = %final_dir.display(),
            error = %format!("{why:#}"),
            "library cache: the stored library is unusable; replacing it with this build"
        );
        let aside = crate::cache::unique_sibling(&self.entry_dir(), "broken");
        if std::fs::rename(final_dir, &aside).is_ok() {
            // A reader on a platform that keeps open files undeletable can make this fail;
            // a later sweep retries it once nothing has written it for an hour.
            let _ = std::fs::remove_dir_all(&aside);
        }
    }

    fn try_store(
        &self,
        lib_p: &str,
        lib_f: &str,
        precomputed: Option<(&str, &str)>,
        evict_dirs: &[PathBuf],
    ) -> Result<bool> {
        std::fs::create_dir_all(&self.dir)
            .with_context(|| format!("creating {}", self.dir.display()))?;
        // The temporary directories of stores that died, and of entries set aside, that
        // nothing has written for an hour.
        crate::cache::remove_stale_leftovers(&self.dir, std::time::SystemTime::now());
        // Check/repair an existing entry before eviction or free-space checks so a valid
        // entry written by another run never triggers spurious eviction or disk errors.
        let final_dir = self.entry_dir();
        if final_dir.exists() {
            // The run that reaches here built its library for an hour, so checking every
            // stored file's content is cheap; a same-size change would otherwise never be
            // repaired.
            match self.validate(&final_dir, true) {
                Ok(_) => return Ok(false),
                Err(e) => self.set_aside(&final_dir, &e),
            }
        }
        let logical_need: u64 = TABLES
            .iter()
            .zip([lib_p, lib_f])
            .flat_map(|(_, src)| [src.to_string(), format!("{src}.report.json")])
            .filter_map(|f| std::fs::metadata(&f).ok().map(|m| m.len()))
            .sum();
        let will_hardlink = cfg!(unix)
            && same_filesystem(Path::new(lib_p), &self.dir)
            && same_filesystem(Path::new(lib_f), &self.dir);
        if !evict_dirs.is_empty() {
            let r = crate::cache::enforce_budget_for_incoming(evict_dirs, logical_need);
            if r.evicted.entries > 0 || r.leftovers_freed > 0 {
                info!(
                    evicted = r.evicted.entries,
                    evicted_bytes = r.evicted.bytes,
                    leftovers_freed = r.leftovers_freed,
                    "library cache: evicted least recently used entries before storing"
                );
            }
        }
        // The cache must not take the space the rest of this run, or anything else on the
        // disk, needs: extract alone writes tens of GB on a large library. Unknown free
        // space (a network share, no `df`) does not block the store.
        let copy_need = if will_hardlink { 0 } else { logical_need };
        let margin = min_free_after_store();
        if let Some(free) = crate::storage::free_space(&self.dir) {
            anyhow::ensure!(
                free >= copy_need.saturating_add(margin),
                "{} has {:.2} GiB free; storing this {:.2} GiB library would leave less than \
                 {:.2} GiB (MUMDIA_CACHE_MIN_FREE_GB), so it is not stored; MUMDIA_CACHE_DIR \
                 moves the cache",
                self.dir.display(),
                free as f64 / GIB,
                copy_need as f64 / GIB,
                margin as f64 / GIB
            );
        }
        let tmp = crate::cache::unique_sibling(&self.entry_dir(), "partial");
        std::fs::create_dir_all(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        let result = (|| -> Result<bool> {
            let mut files = std::collections::BTreeMap::new();
            for (i, (table, src)) in TABLES.iter().zip([lib_p, lib_f]).enumerate() {
                let table_expected = precomputed.map(|(hp, hf)| if i == 0 { hp } else { hf });
                for (name, from, expected) in [
                    (table.to_string(), src.to_string(), table_expected),
                    (
                        format!("{table}.report.json"),
                        format!("{src}.report.json"),
                        None,
                    ),
                ] {
                    let to = tmp.join(&name);
                    let (hardlinked, copy_blake3) = publish_cached_file(
                        Path::new(&from),
                        &to,
                        cfg!(unix),
                        true,
                        Some(&self.dir),
                        margin,
                    )?;
                    let blake3 = if hardlinked {
                        match expected {
                            Some(exp) => exp.to_string(),
                            None => mumdia_io::hash::blake3_file(&to.to_string_lossy())?,
                        }
                    } else {
                        let got = copy_blake3.expect("byte copy returns blake3");
                        if let Some(exp) = expected {
                            anyhow::ensure!(
                                got == exp,
                                "{name} changed while storing into the library cache"
                            );
                        }
                        got
                    };
                    let md = std::fs::metadata(&to)
                        .with_context(|| format!("reading {}", to.display()))?;
                    files.insert(
                        name,
                        StoredFile {
                            bytes: md.len(),
                            blake3,
                            mtime_ns: mtime_unix_ns(&md),
                        },
                    );
                }
            }
            let entry = Entry {
                cache_format: CACHE_FORMAT,
                key: self.key.clone(),
                material: self.material.clone(),
                files,
            };
            mumdia_io::json::write_json(&tmp.join("entry.json").to_string_lossy(), &entry)?;
            // The entry's last use, which the cache's eviction orders entries by; not one of
            // the stored files, so `entry.json` does not list it.
            crate::cache::mark_used(&tmp);
            match std::fs::rename(&tmp, &final_dir) {
                Ok(()) => Ok(true),
                // Another run renamed its copy into place between the check and here.
                Err(_) if self.validate(&final_dir, false).is_ok() => Ok(false),
                Err(e) => Err(e).with_context(|| {
                    format!("renaming {} to {}", tmp.display(), final_dir.display())
                }),
            }
        })();
        if !matches!(result, Ok(true)) {
            let _ = std::fs::remove_dir_all(&tmp);
        }
        result
    }
}

/// The predictor models a FASTA build under `cfg` runs, by name and installed version
/// (`fragment`, `rt`, and `im` when 1/K0 is predicted), as the cache key names them. An
/// error when the version of a sidecar predictor cannot be read.
pub fn model_identities(
    cfg: &Config,
    rt_placeholder: bool,
    run_has_im: bool,
) -> Result<serde_json::Value> {
    models_and_workers(cfg, rt_placeholder, run_has_im).map(|(models, _)| models)
}

/// The models of [`model_identities`] and the worker scripts that run them.
fn models_and_workers(
    cfg: &Config,
    rt_placeholder: bool,
    run_has_im: bool,
) -> Result<(serde_json::Value, Vec<&'static str>)> {
    let pf = &cfg.predict_frag;
    let version = |python: &Option<String>, module: &str, field: &str| -> Result<String> {
        let py = python
            .as_deref()
            .with_context(|| format!("predict_frag.{field} is not set"))?;
        let v = crate::sidecar::module_version(py, module)
            .with_context(|| format!("cannot read the installed {module} version through {py}"))?;
        Ok(format!("{module}-{v}"))
    };
    let mut workers: Vec<&'static str> = Vec::new();
    let fragment_model = match pf.predictor {
        FragPredictorKind::Native => "native".to_string(),
        FragPredictorKind::Ms2pip => {
            workers.push("ms2pip_worker.py");
            version(&pf.ms2pip_python, "ms2pip", "ms2pip_python")?
        }
        FragPredictorKind::Peptdeep => {
            workers.push("peptdeep_worker.py");
            version(&pf.peptdeep_python, "peptdeep", "peptdeep_python")?
        }
    };
    let rt_model = match pf.rt_predictor {
        RtPredictorKind::Native => "native".to_string(),
        RtPredictorKind::Deeplc if rt_placeholder => "deferred-placeholder".to_string(),
        RtPredictorKind::Deeplc => {
            workers.push("deeplc_worker.py");
            version(&pf.deeplc_python, "deeplc", "deeplc_python")?
        }
    };
    // The 1/K0 prediction is part of the library (`predicted_im`), so an IM2Deep upgrade must
    // miss like a fragment or retention-time predictor upgrade. Named only when a predictor
    // runs, so the key of a library without 1/K0 is the one it had before IM existed.
    let im_model = match pf.im_predictor_for(run_has_im) {
        ImPredictorKind::None => None,
        ImPredictorKind::Im2deep | ImPredictorKind::Auto => {
            workers.push("im2deep_worker.py");
            Some(version(&pf.im2deep_python, "im2deep", "im2deep_python")?)
        }
    };
    let mut models = serde_json::json!({ "fragment": fragment_model, "rt": rt_model });
    if let Some(im) = im_model {
        models["im"] = serde_json::Value::String(im);
    }
    Ok((models, workers))
}

/// Everything that determines a FASTA build's library, as JSON.
fn key_material(
    cfg: &Config,
    fasta: &str,
    rt_placeholder: bool,
    run_has_im: bool,
    engine: (&str, &str),
) -> Result<serde_json::Value> {
    let pf = &cfg.predict_frag;
    let mut predict_frag = serde_json::to_value(pf)?;
    if let Some(o) = predict_frag.as_object_mut() {
        // Where the library is kept does not change it.
        o.remove("library_cache");
    }
    let (models, workers) = models_and_workers(cfg, rt_placeholder, run_has_im)?;
    let mut worker_hashes = serde_json::Map::new();
    for w in workers {
        let path = crate::sidecar::resolve_script(&pf.sidecar_script_dir, w);
        let h = mumdia_io::hash::blake3_file(&path)
            .with_context(|| format!("hashing the worker script {path}"))?;
        worker_hashes.insert(w.to_string(), serde_json::Value::String(h));
    }
    let exe = std::env::current_exe().context("locating the running executable")?;
    let exe_hash = mumdia_io::hash::blake3_file(&exe.to_string_lossy())
        .with_context(|| format!("hashing the running executable {}", exe.display()))?;
    let fasta_hash = mumdia_io::hash::blake3_file(fasta)?;
    Ok(serde_json::json!({
        "cache_format": CACHE_FORMAT,
        "fasta_blake3": fasta_hash,
        "rng_seed": cfg.rng_seed,
        "digest": serde_json::to_value(&cfg.digest)?,
        "peptidoforms": serde_json::to_value(&cfg.peptidoforms)?,
        "predict_frag": predict_frag,
        "rt_placeholder": rt_placeholder,
        "models": models,
        "workers": worker_hashes,
        "engine": { "version": engine.0, "git_sha": engine.1, "exe_blake3": exe_hash },
    }))
}

/// The `--lib-*` invocation that searches another file against a library this run just
/// built from the FASTA, logged when no cache is configured, or `None` when reusing it
/// that way would not reproduce this run.
///
/// Library-input mode decides the retention-time handling differently from FASTA mode
/// (`Config::deeplc_rt_source`, `RtImTrainConfig::repredicts_library_irt`), so the line
/// names the `rt_im_train.library_irt` value under which the two agree: `deeplc` when
/// this run's multi-head calibration is on DeepLC retention times, `library` otherwise
/// (no base-model re-prediction, the same head count). A library whose iRT is a deferred
/// DeepLC placeholder must not be reused as a library at all, and gets no line.
pub fn reuse_hint(cfg: &Config, lib_p: &str, lib_f: &str, rt_placeholder: bool) -> Option<String> {
    if rt_placeholder {
        return None;
    }
    let library_irt = reuse_library_irt(cfg);
    Some(format!(
        "--lib-precursors {lib_p} --lib-fragments {lib_f} (in place of --fasta) with \
         rt_im_train.library_irt = \"{library_irt}\""
    ))
}

/// The `rt_im_train.library_irt` under which a library-input search of a library this
/// configuration built from the FASTA decides its retention-time handling as the FASTA
/// search would ([`reuse_hint`]): `deeplc` when the multi-head calibration runs on DeepLC
/// retention times, `library` otherwise (no base-model re-prediction, the same head count).
pub fn reuse_library_irt(cfg: &Config) -> &'static str {
    let has_deeplc = cfg.predict_frag.deeplc_python.is_some();
    let heads = cfg
        .rt_im_train
        .multihead_heads(has_deeplc, cfg.deeplc_rt_source(false, has_deeplc));
    if heads > 0 && cfg.predict_frag.rt_predictor == RtPredictorKind::Deeplc {
        "deeplc"
    } else {
        "library"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mumdia_libcache_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn fake_build(dir: &Path, tag: &str) -> (String, String) {
        std::fs::create_dir_all(dir).unwrap();
        let mut out = Vec::new();
        for (i, t) in TABLES.iter().enumerate() {
            let p = dir.join(t);
            // Published by rename, as every engine writer does.
            let tmp = dir.join(format!("{t}.tmp"));
            std::fs::write(&tmp, format!("{tag}-{i}").repeat(100)).unwrap();
            std::fs::rename(&tmp, &p).unwrap();
            let report = ArtifactReport {
                logical_name: t.to_string(),
                schema_name: t.to_string(),
                schema_version: 1,
                stage: "predict-frag".into(),
                rows: 10 + i as u64,
                content_hash: format!("hash-{tag}-{i}"),
                params: serde_json::Value::Null,
                stats: Default::default(),
                model_identity: None,
                elapsed_ms: 0,
            };
            report.write_for(&p.to_string_lossy()).unwrap();
            out.push(p.to_string_lossy().into_owned());
        }
        (out[0].clone(), out[1].clone())
    }

    fn cache_for(dir: &Path, fasta: &Path, cfg: &mut Config) -> LibraryCache {
        cfg.predict_frag.library_cache = Some(dir.to_string_lossy().into_owned());
        LibraryCache::for_config(cfg, &fasta.to_string_lossy(), false, false, ("0", "sha"))
            .expect("native predictors key without any interpreter")
    }

    #[test]
    fn the_key_names_an_im_model_only_when_one_predicts() {
        let root = tmp("imkey");
        let fasta = root.join("x.fasta");
        std::fs::write(&fasta, ">P1\nPEPTIDEK\n").unwrap();
        let f = fasta.to_string_lossy().into_owned();
        // At the default the key material is the one it was before 1/K0 existed: no `im`
        // model, no IM2Deep worker hash and no new `predict_frag` field.
        let cfg = Config::default();
        let m = key_material(&cfg, &f, false, false, ("0", "sha")).unwrap();
        assert_eq!(
            m["models"],
            serde_json::json!({"fragment": "native", "rt": "native"})
        );
        assert_eq!(m["workers"], serde_json::json!({}));
        let pf = m["predict_frag"].as_object().unwrap();
        assert!(!pf.contains_key("im_predictor") && !pf.contains_key("im2deep_python"));
        // `auto` without an interpreter, or on a run without 1/K0, resolves to no
        // prediction, and keys as such apart from the setting itself.
        let mut auto = Config::default();
        auto.predict_frag.im_predictor = ImPredictorKind::Auto;
        for run_has_im in [false, true] {
            let ma = key_material(&auto, &f, false, run_has_im, ("0", "sha")).unwrap();
            assert_eq!(ma["models"], m["models"]);
            assert_eq!(ma["predict_frag"]["im_predictor"], "auto");
        }
        // With an interpreter (here one whose version cannot be read), `auto` on a 3D run
        // still predicts nothing and keys without an `im` model; on a 4D run it predicts.
        auto.predict_frag.im2deep_python = Some("/definitely/not/an/interpreter".into());
        let ma = key_material(&auto, &f, false, false, ("0", "sha")).unwrap();
        assert_eq!(ma["models"], m["models"]);
        assert!(key_material(&auto, &f, false, true, ("0", "sha")).is_err());
        // An IM2Deep build whose version cannot be read is neither looked up nor stored.
        let mut im = Config::default();
        im.predict_frag.im_predictor = ImPredictorKind::Im2deep;
        assert!(key_material(&im, &f, false, false, ("0", "sha")).is_err());
        im.predict_frag.library_cache = Some(root.join("cache").to_string_lossy().into_owned());
        assert!(LibraryCache::for_config(&im, &f, false, false, ("0", "sha")).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The library m/z limits enter the key only when set: at their defaults the key
    /// material carries neither, so every existing cache entry stays valid, and a set
    /// precursor or fragment range is a different library and a different key.
    #[test]
    fn the_mz_limits_move_the_key_only_when_set() {
        let root = tmp("mzkey");
        let fasta = root.join("x.fasta");
        std::fs::write(&fasta, ">P1\nPEPTIDEK\n").unwrap();
        let f = fasta.to_string_lossy().into_owned();
        let m = key_material(&Config::default(), &f, false, false, ("0", "sha")).unwrap();
        let text = m.to_string();
        assert!(
            !text.contains("precursor_mz") && !text.contains("fragment_mz"),
            "{text}"
        );
        let key = |cfg: &mut Config| {
            cache_for(&root.join("cache"), &fasta, cfg)
                .key()
                .to_string()
        };
        let base = key(&mut Config::default());
        let mut prec = Config::default();
        prec.peptidoforms.precursor_mz_min = Some(400.0);
        prec.peptidoforms.precursor_mz_max = Some(1000.0);
        let mut frag = Config::default();
        frag.predict_frag.fragment_mz_min = Some(150.0);
        let (k_prec, k_frag) = (key(&mut prec), key(&mut frag));
        assert_ne!(base, k_prec);
        assert_ne!(base, k_frag);
        assert_ne!(k_prec, k_frag);
        assert_eq!(key(&mut Config::default()), base);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// `build-library --ion-mobility on` passes `run_has_im = true`, as a search of a
    /// diaPASEF `.d` does: under `im_predictor = auto` with an IM2Deep interpreter that is a
    /// different library and a different key, and the two keys a search of either kind
    /// computes are the ones the build stored under. The interpreter is a stand-in that
    /// answers any version query.
    #[cfg(unix)]
    #[test]
    fn the_ion_mobility_flag_moves_the_key_when_it_changes_the_library() {
        use std::os::unix::fs::PermissionsExt;
        let root = tmp("imflag");
        let fasta = root.join("x.fasta");
        std::fs::write(&fasta, ">P1\nPEPTIDEK\n").unwrap();
        let f = fasta.to_string_lossy().into_owned();
        let py = root.join("python");
        std::fs::write(&py, "#!/bin/sh\necho 1.0.0\n").unwrap();
        std::fs::set_permissions(&py, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::write(root.join("im2deep_worker.py"), "# stand-in\n").unwrap();
        let mut cfg = Config::default();
        cfg.predict_frag.im_predictor = ImPredictorKind::Auto;
        cfg.predict_frag.im2deep_python = Some(py.to_string_lossy().into_owned());
        cfg.predict_frag.sidecar_script_dir = root.to_string_lossy().into_owned();
        cfg.predict_frag.library_cache = Some(root.join("cache").to_string_lossy().into_owned());
        let key = |cfg: &Config, im: bool| {
            LibraryCache::for_config(cfg, &f, false, im, ("0", "sha"))
                .expect("keyed")
                .key()
                .to_string()
        };
        assert_ne!(key(&cfg, true), key(&cfg, false));
        assert_eq!(key(&cfg, true), key(&cfg, true));
        let on = LibraryCache::for_config(&cfg, &f, false, true, ("0", "sha")).unwrap();
        assert_eq!(on.models()["im"], "im2deep-1.0.0");
        assert_eq!(
            model_identities(&cfg, false, true).unwrap(),
            on.models().clone()
        );
        // With no 1/K0 predicted the flag changes nothing: one library, one key.
        cfg.predict_frag.im_predictor = ImPredictorKind::None;
        assert_eq!(key(&cfg, true), key(&cfg, false));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_stored_library_is_restored_and_a_changed_input_misses() {
        let root = tmp("roundtrip");
        let fasta = root.join("x.fasta");
        std::fs::write(&fasta, ">P1\nPEPTIDEK\n").unwrap();
        let mut cfg = Config::default();
        let cache = cache_for(&root.join("cache"), &fasta, &mut cfg);

        let run1 = root.join("run1");
        std::fs::create_dir_all(&run1).unwrap();
        let (p1, f1) = fake_build(&run1, "a");
        let run2 = root.join("run2");
        std::fs::create_dir_all(&run2).unwrap();
        let p2 = run2.join(TABLES[0]).to_string_lossy().into_owned();
        let f2 = run2.join(TABLES[1]).to_string_lossy().into_owned();
        assert!(cache.restore(&p2, &f2).is_none(), "empty cache is a miss");
        let holds = |cfg: &Config| {
            LibraryCache::holds_predicted(cfg, &fasta.to_string_lossy(), false, ("0", "sha"))
        };
        assert!(!holds(&cfg));

        cache.store(&p1, &f1);
        assert!(
            holds(&cfg),
            "the entry a build without a placeholder stored"
        );
        let (wp, wf) = cache.restore(&p2, &f2).expect("stored library is a hit");
        assert_eq!((wp.rows, wf.rows), (10, 11));
        assert_eq!(wp.content_hash, "hash-a-0");
        assert_eq!(std::fs::read(&p2).unwrap(), std::fs::read(&p1).unwrap());
        assert_eq!(std::fs::read(&f2).unwrap(), std::fs::read(&f1).unwrap());
        // Storing again keeps the first copy.
        cache.store(&p1, &f1);

        // Rebuilding run1's output does not reach the stored copy (every writer renames).
        let (_p1b, _f1b) = fake_build(&run1, "b");
        let run3 = root.join("run3");
        std::fs::create_dir_all(&run3).unwrap();
        let p3 = run3.join(TABLES[0]).to_string_lossy().into_owned();
        let f3 = run3.join(TABLES[1]).to_string_lossy().into_owned();
        let (wp3, _) = cache.restore(&p3, &f3).expect("still a hit");
        assert_eq!(wp3.content_hash, "hash-a-0");

        // A different FASTA, seed or build setting is a different key.
        let base_key = cache.key.clone();
        std::fs::write(&fasta, ">P1\nPEPTIDER\n").unwrap();
        let other = cache_for(&root.join("cache"), &fasta, &mut cfg);
        assert_ne!(other.key, base_key);
        std::fs::write(&fasta, ">P1\nPEPTIDEK\n").unwrap();
        let mut seeded = cfg.clone();
        seeded.rng_seed = 7;
        assert_ne!(
            cache_for(&root.join("cache"), &fasta, &mut seeded).key,
            base_key
        );
        let mut digest = cfg.clone();
        digest.digest.missed_cleavages += 1;
        assert_ne!(
            cache_for(&root.join("cache"), &fasta, &mut digest).key,
            base_key
        );
        // A terminal rule's position is part of the key: the same rule at the protein
        // N-terminus and at every peptide N-terminus builds different libraries.
        let nterm = |position| {
            let mut c = cfg.clone();
            c.peptidoforms
                .variable_mods
                .push(mumdia_core::config::ResidueMod {
                    residue: '*',
                    name: "Acetyl".into(),
                    position,
                });
            c
        };
        let protein_key = cache_for(
            &root.join("cache"),
            &fasta,
            &mut nterm(mumdia_core::config::ModPosition::ProteinNTerm),
        )
        .key;
        assert_ne!(protein_key, base_key);
        assert_ne!(
            cache_for(
                &root.join("cache"),
                &fasta,
                &mut nterm(mumdia_core::config::ModPosition::PeptideNTerm),
            )
            .key,
            protein_key
        );
        // The cache directory is not part of the key.
        assert_eq!(
            cache_for(&root.join("elsewhere"), &fasta, &mut cfg).key,
            base_key
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The two table paths of a fresh run directory `name` under `root`.
    fn run_dir(root: &Path, name: &str) -> (String, String) {
        let d = root.join(name);
        std::fs::create_dir_all(&d).unwrap();
        (
            d.join(TABLES[0]).to_string_lossy().into_owned(),
            d.join(TABLES[1]).to_string_lossy().into_owned(),
        )
    }

    #[test]
    fn a_changed_entry_is_a_miss_and_the_next_store_repairs_it() {
        let root = tmp("tamper");
        let fasta = root.join("x.fasta");
        std::fs::write(&fasta, ">P1\nPEPTIDEK\n").unwrap();
        let mut cfg = Config::default();
        let cache = cache_for(&root.join("cache"), &fasta, &mut cfg);
        let (p1, f1) = fake_build(&root.join("run1"), "a");
        cache.store(&p1, &f1);
        let stored = cache.entry_dir().join(TABLES[1]);
        let original = std::fs::read(&stored).unwrap();

        // A shorter file, then a same-size one with other bytes: both are misses, and each
        // time the store that follows the rebuild replaces the entry, so the run after it
        // hits again instead of rebuilding for ever.
        let mut same_size = original.clone();
        same_size[0] ^= 1;
        for (i, bad) in [b"short".to_vec(), same_size].into_iter().enumerate() {
            // Replace via temp+rename so a Unix hardlink never mutates `f1` (and so `0o444`
            // cache files are replaced cleanly).
            let tamper_tmp = cache.entry_dir().join(format!("{}.tamper-{i}", TABLES[1]));
            std::fs::write(&tamper_tmp, &bad).unwrap();
            if i == 1 {
                let bumped = std::time::SystemTime::now() + std::time::Duration::from_secs(2);
                std::fs::File::options()
                    .write(true)
                    .open(&tamper_tmp)
                    .unwrap()
                    .set_modified(bumped)
                    .unwrap();
            }
            std::fs::rename(&tamper_tmp, &stored).unwrap();
            let (p, f) = run_dir(&root, &format!("miss{i}"));
            assert!(
                cache.restore(&p, &f).is_none(),
                "tampered entry {i} is a miss"
            );
            cache.store(&p1, &f1);
            assert_eq!(
                std::fs::read(&stored).unwrap(),
                original,
                "entry {i} repaired"
            );
            let (p, f) = run_dir(&root, &format!("hit{i}"));
            assert!(
                cache.restore(&p, &f).is_some(),
                "repaired entry {i} is a hit"
            );
        }

        // An entry directory without entry.json is replaced too.
        std::fs::remove_file(cache.entry_dir().join("entry.json")).unwrap();
        let (p, f) = run_dir(&root, "noentry");
        assert!(cache.restore(&p, &f).is_none());
        cache.store(&p1, &f1);
        assert!(cache.restore(&p, &f).is_some());

        let (hp, hf) = run_dir(&root, "inplace");
        cache.restore(&hp, &hf).expect("hit");
        let (op, of) = run_dir(&root, "other");
        cache.restore(&op, &of).expect("hit");

        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            let sm = std::fs::metadata(&stored).unwrap();
            let hm = std::fs::metadata(&hf).unwrap();
            let om = std::fs::metadata(&of).unwrap();
            let fm = std::fs::metadata(&f1).unwrap();
            assert_eq!((sm.dev(), sm.ino()), (hm.dev(), hm.ino()));
            assert_eq!((sm.dev(), sm.ino()), (om.dev(), om.ino()));
            assert_eq!((sm.dev(), sm.ino()), (fm.dev(), fm.ino()));
            assert_eq!(sm.permissions().mode() & 0o777, 0o444);
            let is_root = std::process::Command::new("id")
                .arg("-u")
                .output()
                .ok()
                .is_some_and(|o| String::from_utf8_lossy(&o.stdout).trim() == "0");
            if !is_root {
                let err = std::fs::OpenOptions::new()
                    .write(true)
                    .open(&hf)
                    .unwrap_err();
                assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
            }
            // Rewriting run1 via AtomicPath rename leaves cache and run2 intact.
            let _ = fake_build(&root.join("run1"), "b");
            assert_eq!(std::fs::read(&stored).unwrap(), original);
            assert_eq!(std::fs::read(&of).unwrap(), original);
            // cache::clear removes `0o444` hardlinked entries without failure.
            let cleared = crate::cache::clear(std::slice::from_ref(cache.dir()));
            assert!(cleared.failed.is_empty(), "{:?}", cleared.failed);
            assert_eq!(cleared.removed.entries, 1);
        }
        #[cfg(not(unix))]
        {
            // Windows keeps byte copies so rewriting in place reaches neither the cache
            // nor another run.
            for path in [&hf, &f1] {
                let mut file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
                std::io::Write::write_all(&mut file, b"XX").unwrap();
            }
            assert_eq!(std::fs::read(&stored).unwrap(), original);
            assert_eq!(std::fs::read(&of).unwrap(), original);
            let (p, f) = run_dir(&root, "after");
            assert!(cache.restore(&p, &f).is_some());
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn store_with_hashes_does_not_rehash_and_detects_cross_fs_mismatch() {
        let root = tmp("prehash");
        let fasta = root.join("x.fasta");
        std::fs::write(&fasta, ">P1\nPEPTIDEK\n").unwrap();
        let mut cfg = Config::default();
        let cache = cache_for(&root.join("cache"), &fasta, &mut cfg);
        let (p1, f1) = fake_build(&root.join("run1"), "a");
        #[cfg(unix)]
        {
            cache.store_with_hashes(&p1, &f1, Some(("bogus-p", "bogus-f")), &[]);
            let entry: Entry =
                mumdia_io::json::read_json(&cache.entry_dir().join("entry.json").to_string_lossy())
                    .unwrap();
            assert_eq!(entry.files[TABLES[0]].blake3, "bogus-p");
            assert_eq!(entry.files[TABLES[1]].blake3, "bogus-f");
            // Forced byte-copy fallback returns the real blake3 digest.
            let dest = root.join("copy_out");
            let (hardlinked, copy_hash) =
                publish_cached_file(Path::new(&p1), &dest, false, false, None, 0).unwrap();
            assert!(!hardlinked);
            let got = copy_hash.unwrap();
            assert_eq!(got, mumdia_io::hash::blake3_file(&p1).unwrap());
            assert_ne!(got, "bogus-p");
        }
        #[cfg(not(unix))]
        {
            let err = cache
                .try_store(&p1, &f1, Some(("bogus-p", "bogus-f")), &[])
                .unwrap_err()
                .to_string();
            assert!(err.contains("changed while storing"), "{err}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn store_evicts_lru_before_checking_free_space_and_repairs_broken_first() {
        let root = tmp("repairfirst");
        let fasta = root.join("x.fasta");
        std::fs::write(&fasta, ">P1\nPEPTIDEK\n").unwrap();
        let mut cfg = Config::default();
        let cache_dir = root.join("cache");
        let cache = cache_for(&cache_dir, &fasta, &mut cfg);
        let (p1, f1) = fake_build(&root.join("run1"), "a");
        let original = std::fs::read(&f1).unwrap();
        assert!(cache.try_store(&p1, &f1, None, &[]).unwrap());

        // An existing valid entry returns Ok(false) immediately without evicting.
        let old_dir = cache_dir.join("1".repeat(24));
        std::fs::create_dir_all(&old_dir).unwrap();
        std::fs::write(old_dir.join("data.bin"), vec![1u8; 100]).unwrap();
        crate::cache::mark_used(&old_dir);
        let old_time = std::time::SystemTime::now() - std::time::Duration::from_secs(3 * 3600);
        std::fs::File::options()
            .write(true)
            .open(old_dir.join(crate::cache::LAST_USED))
            .unwrap()
            .set_modified(old_time)
            .unwrap();
        assert!(!cache
            .try_store(&p1, &f1, None, std::slice::from_ref(&cache_dir))
            .unwrap());
        assert!(old_dir.exists());

        // A broken entry (same-size corrupted byte) is set aside and replaced.
        let stored = cache.entry_dir().join(TABLES[1]);
        let mut bad = original.clone();
        bad[0] ^= 0xFF;
        let tmp_bad = cache.entry_dir().join("bad.tmp");
        std::fs::write(&tmp_bad, &bad).unwrap();
        std::fs::rename(&tmp_bad, &stored).unwrap();
        assert!(cache.try_store(&p1, &f1, None, &[]).unwrap());
        assert_eq!(std::fs::read(&stored).unwrap(), original);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn entry_json_without_mtime_ns_stays_readable() {
        let root = tmp("legacymtime");
        let fasta = root.join("x.fasta");
        std::fs::write(&fasta, ">P1\nPEPTIDEK\n").unwrap();
        let mut cfg = Config::default();
        let cache = cache_for(&root.join("cache"), &fasta, &mut cfg);
        let (p1, f1) = fake_build(&root.join("run1"), "a");
        cache.store(&p1, &f1);
        let entry_path = cache.entry_dir().join("entry.json");
        let mut v: serde_json::Value =
            mumdia_io::json::read_json(&entry_path.to_string_lossy()).unwrap();
        for f in v["files"].as_object_mut().unwrap().values_mut() {
            f.as_object_mut().unwrap().remove("mtime_ns");
        }
        mumdia_io::json::write_json(&entry_path.to_string_lossy(), &v).unwrap();
        let (p2, f2) = run_dir(&root, "run2");
        assert!(cache.restore(&p2, &f2).is_some());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_store_leaves_recent_and_foreign_directories_alone() {
        let root = tmp("sweep");
        let fasta = root.join("x.fasta");
        std::fs::write(&fasta, ">P1\nPEPTIDEK\n").unwrap();
        let mut cfg = Config::default();
        let cache_dir = root.join("cache");
        let cache = cache_for(&cache_dir, &fasta, &mut cfg);
        let k = "0123456789abcdef01234567";
        let broken = cache_dir.join(format!("{k}.broken-1-2"));
        let fresh = cache_dir.join(format!("{k}.partial-1-2"));
        let foreign = cache_dir.join("notes.partial-1-2");
        for d in [&broken, &fresh, &foreign] {
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(d.join(TABLES[0]), b"x").unwrap();
        }
        let (p1, f1) = fake_build(&root.join("run1"), "a");
        cache.store(&p1, &f1);
        // The cache's one rule (`cache::remove_stale_leftovers`): an hour unwritten first.
        assert!(
            broken.exists(),
            "a set-aside entry written just now is kept"
        );
        assert!(
            fresh.exists(),
            "a store that is still writing is left alone"
        );
        assert!(
            foreign.exists(),
            "a directory that is not the cache's is never touched"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn a_partial_store_unwritten_for_an_hour_is_removed() {
        let root = tmp("stale");
        let fasta = root.join("x.fasta");
        std::fs::write(&fasta, ">P1\nPEPTIDEK\n").unwrap();
        let mut cfg = Config::default();
        let cache_dir = root.join("cache");
        let cache = cache_for(&cache_dir, &fasta, &mut cfg);
        let stale = cache_dir.join(format!("{}.partial-1-2", cache.key));
        std::fs::create_dir_all(&stale).unwrap();
        let file = stale.join(TABLES[0]);
        std::fs::write(&file, b"x").unwrap();
        let old = std::time::SystemTime::now() - std::time::Duration::from_secs(2 * 60 * 60);
        for p in [&file, &stale] {
            std::fs::File::open(p).unwrap().set_modified(old).unwrap();
        }
        let (p1, f1) = fake_build(&root.join("run1"), "a");
        cache.store(&p1, &f1);
        assert!(!stale.exists(), "an abandoned partial store is removed");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_sidecar_predictor_without_an_interpreter_is_not_cached() {
        let root = tmp("nokey");
        let fasta = root.join("x.fasta");
        std::fs::write(&fasta, ">P1\nPEPTIDEK\n").unwrap();
        let mut cfg = Config::default();
        cfg.predict_frag.library_cache = Some(root.join("cache").to_string_lossy().into_owned());
        cfg.predict_frag.predictor = FragPredictorKind::Ms2pip;
        cfg.predict_frag.ms2pip_python = None;
        assert!(LibraryCache::for_config(
            &cfg,
            &fasta.to_string_lossy(),
            false,
            false,
            ("0", "sha")
        )
        .is_none());
        cfg.predict_frag.library_cache = None;
        cfg.predict_frag.predictor = FragPredictorKind::Native;
        assert!(
            LibraryCache::for_config(&cfg, &fasta.to_string_lossy(), false, false, ("0", "sha"))
                .is_none(),
            "no cache configured"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_reuse_hint_names_the_library_irt_that_reproduces_the_run() {
        let mut cfg = Config::default();
        // Native RT: library-input mode must keep the library's iRT.
        let h = reuse_hint(&cfg, "p.parquet", "f.parquet", false).unwrap();
        assert!(h.contains("--lib-precursors p.parquet --lib-fragments f.parquet"));
        assert!(h.contains("library_irt = \"library\""), "{h}");
        // DeepLC RT with the automatic multi-head step: it must stay on.
        cfg.predict_frag.rt_predictor = RtPredictorKind::Deeplc;
        cfg.predict_frag.deeplc_python = Some("python".into());
        assert!(reuse_hint(&cfg, "p", "f", false)
            .unwrap()
            .contains("library_irt = \"deeplc\""));
        // Multi-head off: no base-model re-prediction either.
        cfg.rt_im_train.multihead_calibration = Some(0);
        assert!(reuse_hint(&cfg, "p", "f", false)
            .unwrap()
            .contains("library_irt = \"library\""));
        // Placeholder iRT: never reusable as a library.
        assert!(reuse_hint(&cfg, "p", "f", true).is_none());
        // The equivalence the hint rests on.
        for (rt, py, mh) in [
            (RtPredictorKind::Native, None, None),
            (RtPredictorKind::Deeplc, Some("python"), None),
            (RtPredictorKind::Deeplc, Some("python"), Some(0)),
            (RtPredictorKind::Native, Some("python"), Some(4)),
            (RtPredictorKind::Deeplc, None, None),
        ] {
            let mut c = Config::default();
            c.predict_frag.rt_predictor = rt;
            c.predict_frag.deeplc_python = py.map(str::to_string);
            c.rt_im_train.multihead_calibration = mh;
            let has = py.is_some();
            let fasta_heads = c
                .rt_im_train
                .multihead_heads(has, c.deeplc_rt_source(false, has));
            let hint = reuse_hint(&c, "p", "f", false).unwrap();
            c.rt_im_train.library_irt = if hint.contains("\"deeplc\"") {
                mumdia_core::config::LibraryIrt::Deeplc
            } else {
                mumdia_core::config::LibraryIrt::Library
            };
            let lib_heads = c
                .rt_im_train
                .multihead_heads(has, c.deeplc_rt_source(true, has));
            assert_eq!(fasta_heads, lib_heads, "{rt:?} {py:?} {mh:?}");
            assert!(
                !c.rt_im_train.repredicts_library_irt(true, has),
                "{rt:?} {py:?} {mh:?}: library-input mode would re-predict"
            );
        }
    }
}
