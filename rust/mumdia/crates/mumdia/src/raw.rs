//! Vendor-format input: deciding how the engine reads a spectra path, and converting a
//! vendor file to mzML first where that is needed (docs/04_convert.md).
//!
//! # Why conversion is a child process and not a linked reader
//!
//! `mzdata` can read several vendor formats directly, and that was rejected for the
//! default build on build grounds rather than capability. Those readers need the vendors'
//! own libraries and, for Thermo and SCIEX, a .NET runtime, while the workspace pins
//! `mzdata` to `default-features = false, features = ["mzml", "miniz_oxide"]`
//! so that building MuMDIA needs no vendor SDK, C++ or .NET toolchain. Linking a
//! vendor reader imposes that on every build on every platform, including the ones
//! that never see a vendor file. The Thermo reader is therefore opt-in (below).
//!
//! # The native readers: timsTOF diaPASEF, and Thermo on request
//!
//! A Thermo `.raw` is read directly only under `convert.thermo_native`, in an engine built
//! with the `thermo` feature, which no release build enables: mzdata's Thermo reader hosts
//! Thermo's RawFileReader on a .NET 8 runtime, and [`ensure_mzml`] passes the `.raw`
//! through unconverted.
//!
//! A Bruker `.d` holding diaPASEF frames is read by `stages::convert` itself, through
//! timsrust ([`Vendor::BrukerTdf`]). The format is an SQLite index plus zstd frames, so no
//! vendor library is involved, and msconvert would collapse the ion mobility the
//! acquisition exists for. The decision is made here, from the file's content: the `.d`
//! must hold `analysis.tdf` and `analysis.tdf_bin`, its `Frames` table must have diaPASEF
//! frames (`MsMsType` 9) and no ddaPASEF frames (8), which is timsrust's own rule, and its
//! frames must use the compression timsrust decodes ([`is_native_diapasef`]). Every other
//! Bruker `.d` (BAF, ddaPASEF, PRM, anything unrecognised) goes to msconvert as before.
//! There is no automatic msconvert retry after a native decode failure. The bundled
//! SQLite that timsrust links is C, as is the zstd-sys that parquet already builds, so no
//! new toolchain is required.
//!
//! # Two converters, and why
//!
//! ThermoRawFileParser handles Thermo `.raw`. It is Apache-2.0, from CompOmics,
//! and needs no licence acknowledgement, which is why the desktop application can
//! simply install it.
//!
//! Everything else goes through ProteoWizard `msconvert`, which is the only
//! practical converter for Bruker, SCIEX, Agilent and Waters. MuMDIA does not ship
//! or download it: ProteoWizard's own builds bundle vendor libraries under vendor
//! licences that the user accepts when they obtain it, and automating that
//! acceptance is not ours to do. It is located, not installed.
//!
//! # The honest state of each format
//!
//! Thermo is exercised end to end. The rest are wired, documented and unit-tested
//! at the dispatch level, and no Bruker, SCIEX, Agilent or Waters file has been
//! converted by this code. See `docs/04_convert.md`, "Vendor formats", which says
//! the same thing in the place a user looks.
//!
//! A Bruker file routed through msconvert loses its ion mobility, so a mobility-separated
//! acquisition loses the separation that makes it selective. `warn_about_ion_mobility`
//! says so at the point of use.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{bail, Context, Result};
use mumdia_core::config::ConvertConfig;
use tracing::{info, warn};

/// Executable names ThermoRawFileParser ships under.
///
/// The 2.x self-contained builds produce a native `ThermoRawFileParser`
/// (`.exe` on Windows); the 1.4.x line shipped a managed `.exe` that Linux users
/// ran under Mono, which `thermo_command` still handles.
const PARSER_NAMES: &[&str] = &["ThermoRawFileParser.exe", "ThermoRawFileParser"];

/// Executable names msconvert ships under.
const MSCONVERT_NAMES: &[&str] = &["msconvert.exe", "msconvert"];

/// What kind of input a spectra path is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vendor {
    /// mzML (or anything else `mzdata` reads as-is). No conversion.
    MzMl,
    /// Thermo `.raw`, which is a file.
    Thermo,
    /// Waters `.raw`, which is a DIRECTORY. Same extension as Thermo, different
    /// thing entirely; see `detect`.
    Waters,
    /// Bruker `.d` converted by msconvert: the older BAF, or a timsTOF TDF that is not
    /// diaPASEF (ddaPASEF, PRM) or that timsrust cannot decode.
    Bruker,
    /// Bruker timsTOF `.d` with diaPASEF frames, read natively by `stages::convert` with
    /// ion mobility kept ([`is_native_diapasef`]). No conversion.
    BrukerTdf,
    /// Agilent `.d`, which shares Bruker's extension and is also a directory.
    Agilent,
    /// SCIEX `.wiff` / `.wiff2`.
    Sciex,
}

impl Vendor {
    /// Human name, for messages.
    pub fn name(self) -> &'static str {
        match self {
            Vendor::MzMl => "mzML",
            Vendor::Thermo => "Thermo .raw",
            Vendor::Waters => "Waters .raw",
            Vendor::Bruker => "Bruker .d",
            Vendor::BrukerTdf => "Bruker timsTOF diaPASEF .d",
            Vendor::Agilent => "Agilent .d",
            Vendor::Sciex => "SCIEX .wiff",
        }
    }

    /// Does this need converting before the engine can read it? Not mzML, and not a
    /// diaPASEF `.d`, which `stages::convert` reads natively.
    pub fn needs_conversion(self) -> bool {
        !matches!(self, Vendor::MzMl | Vendor::BrukerTdf)
    }
}

/// Classify a spectra path.
///
/// # The `.raw` collision
///
/// Thermo and Waters both use `.raw`, and they are not remotely the same format:
/// Thermo's is a single file, Waters' is a directory of `_FUNC*.DAT` files. So the
/// extension alone cannot decide, and this uses the same discriminator every other
/// tool does, which is whether the path is a file or a directory. A `.raw`
/// directory routed to ThermoRawFileParser would fail with something unhelpful
/// about the file not being readable.
///
/// # The `.d` collision
///
/// Bruker and Agilent both use `.d`, and both are directories. Bruker's contains
/// `analysis.tdf` (timsTOF) or `analysis.baf` (older); Agilent's contains
/// `AcqData/`. A diaPASEF timsTOF `.d` is read natively ([`Vendor::BrukerTdf`]); every
/// other Bruker `.d` and every Agilent `.d` goes to msconvert, and the distinction between
/// those two exists only so that the ion-mobility warning fires for Bruker and not for
/// Agilent.
pub fn detect(path: &str) -> Vendor {
    let p = Path::new(path);
    let ext = p
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    match ext.as_str() {
        "raw" => {
            // A directory is Waters. A file, or something that does not exist yet
            // (the error then names the missing path rather than the format), is
            // Thermo, which is overwhelmingly the common case.
            if p.is_dir() {
                Vendor::Waters
            } else {
                Vendor::Thermo
            }
        }
        "d" => {
            if is_native_diapasef(p) {
                Vendor::BrukerTdf
            } else if p.join("analysis.tdf").exists() || p.join("analysis.baf").exists() {
                Vendor::Bruker
            } else if p.join("AcqData").exists() {
                Vendor::Agilent
            } else {
                // Unrecognised contents, or a path that does not exist. Bruker is
                // the far more common `.d` in DIA proteomics, and the warning it
                // carries is the one worth erring towards.
                Vendor::Bruker
            }
        }
        "wiff" | "wiff2" => Vendor::Sciex,
        _ => Vendor::MzMl,
    }
}

/// Does this `.d` hold diaPASEF frames that the native reader decodes?
///
/// A cheap read-only probe of `analysis.tdf`, which never touches the frame data: the
/// `.d` must hold `analysis.tdf` and `analysis.tdf_bin`, its `Frames` table must contain
/// diaPASEF frames (`MsMsType` 9) and no ddaPASEF frames (8), which is the rule timsrust
/// itself classifies by, and `GlobalMetadata.TimsCompressionType` must be 2, the only
/// compression timsrust is built to decode here. Anything that fails the probe, including
/// a file the probe cannot open, is not native and keeps the msconvert route.
pub fn is_native_diapasef(dir: &Path) -> bool {
    let tdf = dir.join("analysis.tdf");
    if !tdf.is_file() || !dir.join("analysis.tdf_bin").is_file() {
        return false;
    }
    match probe_tdf(&tdf) {
        Ok(native) => native,
        Err(e) => {
            tracing::debug!(
                tdf = %tdf.display(),
                error = %e,
                "convert: the timsTOF metadata could not be probed; not reading it natively"
            );
            false
        }
    }
}

/// The SQLite half of [`is_native_diapasef`].
fn probe_tdf(tdf: &Path) -> rusqlite::Result<bool> {
    use rusqlite::OptionalExtension;
    let con = rusqlite::Connection::open_with_flags(
        tdf,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    let has_frames_of = |msms_type: i64| -> rusqlite::Result<bool> {
        con.query_row(
            "SELECT EXISTS(SELECT 1 FROM Frames WHERE MsMsType = ?1)",
            [msms_type],
            |r| r.get(0),
        )
    };
    if has_frames_of(8)? || !has_frames_of(9)? {
        return Ok(false);
    }
    let compression: Option<String> = con
        .query_row(
            "SELECT Value FROM GlobalMetadata WHERE Key = 'TimsCompressionType'",
            [],
            |r| r.get(0),
        )
        .optional()?;
    Ok(compression.as_deref().map(str::trim) == Some("2"))
}

/// Locate ThermoRawFileParser.
///
/// An explicit path is taken as given, and its absence is an error rather than a
/// fallback to whatever else is on the machine. That is deliberate: vendor
/// conversion is not reproducible across converters or even across converter
/// versions, so silently using a different one than the configuration named would
/// change the spectra a search sees without saying so.
///
/// `"auto"` (or empty) searches `MUMDIA_THERMO_PARSER`, then beside the engine
/// binary, then `PATH`. The current working directory is deliberately NOT searched,
/// for the reason `python::resolve_script_dir` documents at length: an untrusted
/// input directory containing a file with the right name would otherwise be
/// executed.
pub fn locate_parser(configured: &str) -> Result<PathBuf> {
    // The literal read, rather than passing the name into the shared helper: the
    // documentation generator scans for `std::env::var_os(` with a literal argument
    // and cannot follow a `&str` parameter, so an indirected read disappears from
    // the generated environment-variable table.
    let from_env = std::env::var_os("MUMDIA_THERMO_PARSER");
    locate(
        configured,
        "convert.thermo_raw_parser",
        "MUMDIA_THERMO_PARSER",
        from_env,
        PARSER_NAMES,
        &["ThermoRawFileParser"],
        Vec::new(),
        "no ThermoRawFileParser was found, so a Thermo .raw file cannot be read. \
         Install it (https://github.com/compomics/ThermoRawFileParser, Apache-2.0), \
         then set convert.thermo_raw_parser or MUMDIA_THERMO_PARSER to its \
         executable. Alternatively convert to mzML yourself and pass that.",
    )
}

/// Locate ProteoWizard `msconvert`.
///
/// Same rules as `locate_parser`, plus the Windows install layout: ProteoWizard
/// installs into a version-stamped directory under Program Files, so those are
/// searched and the highest version wins.
pub fn locate_msconvert(configured: &str) -> Result<PathBuf> {
    let from_env = std::env::var_os("MUMDIA_MSCONVERT");
    let mut extra: Vec<PathBuf> = Vec::new();
    if cfg!(windows) {
        // Two plain `let` reads rather than a loop over the names, and rather than
        // `if let Some(v) = env::var_os("...")`. `ci/gen_config_reference.py`
        // resolves a read only from a literal argument in this position, so both a
        // loop variable and an `if let` binding are reported as unresolved reads and
        // these two roots go undocumented.
        let pf = std::env::var_os("ProgramFiles");
        let pf_x86 = std::env::var_os("ProgramFiles(x86)");
        let program_files: Vec<PathBuf> = [pf, pf_x86]
            .into_iter()
            .flatten()
            .map(PathBuf::from)
            .collect();
        for base in program_files {
            let root = base.join("ProteoWizard");
            let Ok(entries) = std::fs::read_dir(&root) else {
                continue;
            };
            let mut subs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            // Sorted so the choice between installed versions is deterministic, and
            // reversed so the newest wins. Version strings sort lexicographically
            // here because ProteoWizard stamps them `3.0.<build>.<hash>` with a
            // fixed-width build number.
            subs.sort();
            extra.extend(subs.into_iter().rev());
            extra.push(root);
        }
    }
    locate(
        configured,
        "convert.msconvert",
        "MUMDIA_MSCONVERT",
        from_env,
        MSCONVERT_NAMES,
        &[],
        extra,
        "no msconvert was found, so this vendor format cannot be read. Install \
         ProteoWizard (https://proteowizard.sourceforge.io/), then set \
         convert.msconvert or MUMDIA_MSCONVERT to msconvert. Alternatively convert \
         to mzML yourself and pass that. Note that ProteoWizard's vendor readers \
         carry the instrument vendors' own licence terms, which you accept when you \
         obtain it; MuMDIA neither ships nor downloads it.",
    )
}

/// The shared search. See `locate_parser` for the reasoning.
///
/// `from_env` is the already-read environment override; `extra` roots are appended
/// after the engine-relative ones and before `PATH`.
#[allow(clippy::too_many_arguments)]
fn locate(
    configured: &str,
    field: &str,
    env_var: &str,
    from_env: Option<std::ffi::OsString>,
    names: &[&str],
    subdirs: &[&str],
    extra: Vec<PathBuf>,
    not_found: &str,
) -> Result<PathBuf> {
    let configured = configured.trim();
    if !configured.is_empty() && configured != "auto" {
        let p = PathBuf::from(configured);
        if p.is_file() {
            return Ok(p);
        }
        bail!(
            "{field} is set to {configured}, which is not a file. Correct the path, \
             or set it to \"auto\" to search for a converter."
        );
    }

    if let Some(v) = from_env {
        let p = PathBuf::from(&v);
        if p.is_file() {
            return Ok(p);
        }
        warn!(
            path = %p.display(),
            "{env_var} is set but does not point at a file; continuing the search"
        );
    }

    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            roots.push(dir.to_path_buf());
            for sub in subdirs {
                roots.push(dir.join(sub));
                roots.push(dir.join("binaries").join(sub));
            }
        }
    }
    roots.extend(extra);
    if let Some(path) = std::env::var_os("PATH") {
        roots.extend(std::env::split_paths(&path));
    }
    for dir in roots {
        for name in names {
            let cand = dir.join(name);
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    bail!("{not_found}")
}

/// Was a converter path named explicitly, rather than left to the search?
///
/// `"auto"` and empty mean "search"; anything else is a deliberate choice whose
/// failure must not be papered over with a different program.
fn is_explicit(configured: &str) -> bool {
    let c = configured.trim();
    !c.is_empty() && c != "auto"
}

/// Build the command that runs ThermoRawFileParser.
///
/// A managed `.exe` on a Unix host is the 1.4.x distribution, which needs Mono. A
/// self-contained 2.x build is executed directly on both platforms.
fn thermo_command(parser: &Path) -> std::process::Command {
    let managed_exe_on_unix = cfg!(unix)
        && parser
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("exe"));
    if managed_exe_on_unix {
        let mut cmd = std::process::Command::new("mono");
        cmd.arg(parser);
        cmd
    } else {
        std::process::Command::new(parser)
    }
}

/// Is `candidate` newer than `source`?
///
/// Both times must be readable to answer yes. An unreadable timestamp means the
/// question cannot be settled, and the safe answer is to convert again rather than
/// to reuse a file that may predate the input.
///
/// For a directory input (Bruker/Agilent `.d`, Waters `.raw`) the directory's own
/// mtime is not reliable -- on some filesystems it does not change when a contained
/// file is rewritten -- so the newest mtime anywhere inside it is used.
fn is_newer_than(candidate: &Path, source: &Path) -> bool {
    let Ok(c) = std::fs::metadata(candidate).and_then(|m| m.modified()) else {
        return false;
    };
    let Some(s) = newest_mtime(source) else {
        return false;
    };
    c >= s
}

fn newest_mtime(path: &Path) -> Option<std::time::SystemTime> {
    let md = std::fs::metadata(path).ok()?;
    let mut newest = md.modified().ok()?;
    if md.is_dir() {
        // Every level: Bruker and Waters keep the acquisition files directly in the
        // folder, but an Agilent `.d` keeps them in `AcqData/`, one level down, where a
        // rewritten scan file did not make the converted mzML stale. A vendor folder
        // holds tens of files, and only their metadata is read. A link is not followed,
        // so a loop cannot form.
        let mut stack = vec![path.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for e in entries.flatten() {
                if let Ok(t) = e.metadata().and_then(|m| m.modified()) {
                    if t > newest {
                        newest = t;
                    }
                }
                if e.file_type().is_ok_and(|t| t.is_dir()) {
                    stack.push(e.path());
                }
            }
        }
    }
    Some(newest)
}

/// Can this directory be written to? Answered by trying, because a permission bit
/// is not the whole story on a network share.
fn is_writable(dir: &Path) -> bool {
    // A name of its own. With one fixed name, two conversions probing a directory at the
    // same time met each other's file while it was being deleted, which Windows answers
    // with "access denied": a writable folder read as read-only, and the conversion went
    // to the fallback directory.
    let probe = dir.join(format!(".mumdia-write-probe-{}", unique_tag()));
    let written = std::fs::write(&probe, b"").is_ok();
    // Removed whatever the write returned: a failed write can still have created it.
    let _ = std::fs::remove_file(&probe);
    written
}

/// Say, once and loudly, that ion mobility is discarded.
///
/// Only for a Bruker `.d` on the msconvert route: a diaPASEF `.d` that the native reader
/// takes ([`Vendor::BrukerTdf`]) keeps its mobility and never reaches this. Not an error.
/// Collapsing the mobility dimension costs sensitivity rather than FDR validity: targets
/// and decoys see the same added interference, so the threshold stays calibrated while
/// fewer things pass it. A user with non-PASEF Bruker DIA is also perfectly well served.
/// But a mobility-separated acquisition that is converted this way loses the separation it
/// exists to produce, and the user should read a low identification count as that cost.
fn warn_about_ion_mobility(vendor: Vendor) {
    if vendor != Vendor::Bruker {
        return;
    }
    warn!(
        "convert: this Bruker .d is converted by msconvert, which discards ion mobility. \
         Only a timsTOF .d with diaPASEF frames is read natively with its mobility kept \
         (docs/04_convert.md, \"Vendor formats\"). For a mobility-separated acquisition \
         this removes the separation that makes it selective, so expect more interference \
         and fewer identifications. The q values stay calibrated (targets and decoys see \
         the same interference); the sensitivity does not."
    );
}

/// The msconvert arguments for a vendor, before the user's own additions.
///
/// Vendor peak picking is requested where it exists and is better than the
/// local-maxima fallback in `stages::convert`. It is NOT requested for Bruker: TDF
/// data is already centroided and msconvert rejects the filter there. Bruker gets
/// `--combineIonMobilitySpectra` instead, which is what turns a mobility-resolved
/// frame into the 3D spectra this pipeline reads; without it the output is one
/// spectrum per mobility scan, which is both enormous and not what any downstream
/// stage expects.
///
/// Array widths are asked for per array rather than with one `--64`, because the
/// engine keeps only one of the two at 64 bits. `stages::convert` writes m/z at
/// f32 but computes on the f64 it read, and stores intensity as f32 unconditionally
/// (`convert.rs`, `Ms2Chunk::inten`), so a 64-bit intensity array is inflated by
/// msconvert, base64'd, deflated, inflated again by mzdata and then halved on the
/// first read. `--inten32` asks msconvert to do the same rounding once, at write
/// time. m/z keeps `--mz64`: that one IS read at full width.
fn msconvert_vendor_args(vendor: Vendor) -> Vec<String> {
    let mut a: Vec<String> = vec![
        "--mzML".into(),
        "--mz64".into(),
        "--inten32".into(),
        "--zlib".into(),
        // Indexed output, matching what the engine has always read.
        "--simAsSpectra".into(),
    ];
    // `--simAsSpectra` is harmless where SIM is absent and avoids silently dropping
    // SIM scans where it is not.
    match vendor {
        Vendor::Bruker | Vendor::BrukerTdf => a.push("--combineIonMobilitySpectra".into()),
        Vendor::MzMl | Vendor::Thermo | Vendor::Waters | Vendor::Agilent | Vendor::Sciex => {
            a.push("--filter".into());
            a.push("peakPicking vendor msLevel=1-".into());
        }
    }
    a
}

/// A short, stable discriminator for an input path.
///
/// Used to keep two inputs that share a file stem from colliding on one converted
/// mzML. Derived from the absolute path with blake3, so it is stable across runs and
/// across Rust releases (std's `DefaultHasher` may change between them, and a new name
/// converts the file again); the hash is truncated because it only has to separate the
/// handful of inputs in one experiment, not resist collision attacks.
fn path_discriminator(input: &Path) -> String {
    let abs = input
        .canonicalize()
        .unwrap_or_else(|_| input.to_path_buf())
        .to_string_lossy()
        .into_owned();
    mumdia_io::hash::blake3_str(&fold_case(&abs))[..8].to_string()
}

/// `s` as the platform's filesystems compare names: lower-cased on Windows and macOS,
/// where `Sample.raw` and `sample.raw` are one file, and unchanged elsewhere, where they
/// are two. Folding everywhere gave two Linux inputs that differ in case one
/// discriminator; folding nowhere let `Sample.raw` and `sample.d` share one mzML on
/// Windows.
fn fold_case(s: &str) -> std::borrow::Cow<'_, str> {
    if cfg!(any(windows, target_os = "macos")) {
        std::borrow::Cow::Owned(s.to_lowercase())
    } else {
        std::borrow::Cow::Borrowed(s)
    }
}

struct DirEntryInfo {
    path_str: String,
    name_folded: String,
    stem_folded: Option<String>,
}

#[derive(Default)]
struct DirListingCache {
    /// Keyed by `path_key(dir)`. `None` caches an unreadable directory so `N` inputs
    /// in one unreadable folder do not repeat `N` failed `read_dir` syscalls.
    dirs: std::sync::Mutex<
        std::collections::HashMap<PathBuf, Option<std::sync::Arc<Vec<DirEntryInfo>>>>,
    >,
}

fn path_key(path: &Path) -> PathBuf {
    let abs = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    PathBuf::from(fold_case(&abs.to_string_lossy()).into_owned())
}

fn read_dir_infos(dir: &Path) -> Option<std::sync::Arc<Vec<DirEntryInfo>>> {
    let rd = std::fs::read_dir(dir).ok()?;
    let mut infos = Vec::new();
    for entry in rd.flatten() {
        let path = entry.path();
        let name_folded = fold_case(&entry.file_name().to_string_lossy()).into_owned();
        let stem_folded = path
            .file_stem()
            .map(|f| fold_case(&f.to_string_lossy()).into_owned());
        infos.push(DirEntryInfo {
            path_str: path.to_string_lossy().into_owned(),
            name_folded,
            stem_folded,
        });
    }
    Some(std::sync::Arc::new(infos))
}

impl DirListingCache {
    fn get_or_read(&self, dir: &Path) -> Option<std::sync::Arc<Vec<DirEntryInfo>>> {
        let key = path_key(dir);
        let mut guard = self.dirs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = guard.get(&key) {
            return cached.clone();
        }
        let loaded = read_dir_infos(dir);
        guard.insert(key, loaded.clone());
        loaded
    }
}

/// Is there another vendor input in `dir` that would produce the same mzML name?
///
/// `sample.raw` and `sample.d` in one folder both reduce to `sample`, and the second
/// conversion would silently adopt the first's output through `reuse_converted`.
fn stem_is_ambiguous_cached(
    dir: &Path,
    stem: &str,
    this: &Path,
    cache: Option<&DirListingCache>,
) -> bool {
    let entries = match cache {
        Some(c) => c.get_or_read(dir),
        None => read_dir_infos(dir),
    };
    let Some(entries) = entries else {
        return false;
    };
    // `this` is left out by its file name, as the platform compares names: every entry is
    // in `dir` already, and a comparison of whole paths made a bare `sample.raw` (listed
    // as `./sample.raw`) or `SAMPLE.raw` given for `sample.raw` collide with itself.
    let this_name = this
        .file_name()
        .map(|n| fold_case(&n.to_string_lossy()).into_owned());
    let stem_folded = fold_case(stem).into_owned();
    entries.iter().any(|entry| {
        // 1. Cheap in-memory stem compare first (nanoseconds, zero syscalls).
        // 2. Exclude `this` by platform-folded filename.
        // 3. Call `detect()` (stat / SQLite TDF probe) ONLY on stem-matching siblings.
        entry.stem_folded.as_deref() == Some(stem_folded.as_str())
            && Some(entry.name_folded.as_str()) != this_name.as_deref()
            && detect(&entry.path_str).needs_conversion()
    })
}

#[cfg(test)]
fn stem_is_ambiguous(dir: &Path, stem: &str, this: &Path) -> bool {
    stem_is_ambiguous_cached(dir, stem, this, None)
}

/// Name the missing `.wiff.scan` when a SCIEX conversion fails without one.
///
/// SCIEX keeps the spectra in a `.wiff.scan` companion beside the `.wiff`; the `.wiff`
/// alone holds metadata and chromatograms, so a `.wiff` downloaded on its own converts to
/// nothing. msconvert reports that as `[ExperimentImpl::initializeBPC()] Error processing
/// ... Could not open data stream. Is a required 'scan' file missing?` (measured
/// 2026-09-06 on PRIDE-archived `.wiff` files that had no companion), which does not name
/// the file. `.wiff2` carries its own data and gets no hint.
fn sciex_scan_hint(src: &Path) -> Option<String> {
    let name = src.file_name()?.to_string_lossy().into_owned();
    if !name.to_ascii_lowercase().ends_with(".wiff") {
        return None;
    }
    let scan = src.with_file_name(format!("{name}.scan"));
    if scan.exists() {
        return None;
    }
    Some(format!(
        "\n\nNo {} beside the input. SCIEX stores the spectra in that companion file and \
         msconvert cannot convert a .wiff without it; copy both files together.",
        scan.display()
    ))
}

/// Call `f` with every line of `stream`, bytes that are not UTF-8 replaced.
///
/// `BufRead::lines` returns an error for a line that is not UTF-8, and the drain stopped
/// at the first one: a converter that printed a path in the system code page (an accented
/// folder name under CP1252) or a localised message then wrote into a pipe nobody read,
/// and stopped, or was killed, with its diagnostics lost. Reading goes on to the end of
/// the stream here; only a read error of the pipe itself ends it.
fn for_each_line_lossy(stream: impl std::io::Read, mut f: impl FnMut(&str)) {
    let mut reader = BufReader::new(stream);
    let mut buf: Vec<u8> = Vec::new();
    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => f(String::from_utf8_lossy(&buf).trim_end_matches(['\n', '\r'])),
        }
    }
}

/// The name a conversion writes to before the rename to `out_name`.
///
/// The marker sits in the stem and the `.mzML` extension stays last, because both
/// converters treat the output path's extension as theirs to fix up. ThermoRawFileParser
/// appends `.mzML` to an output path that does not end in it: given `-b x.mzML.partial` it
/// wrote `x.mzML.partial.mzML`, the success check found nothing at `x.mzML.partial`, and a
/// 6:48 conversion of a 3.7 GB Astral run was reported as "exited successfully but wrote no
/// file" and discarded (server A, 2026-09-06). msconvert's `--outfile` has the same habit. With
/// `x.partial.mzML` there is nothing for either to fix up.
fn partial_name(out_name: &str, tag: &str) -> String {
    let stem = out_name.strip_suffix(".mzML").unwrap_or(out_name);
    format!("{stem}.partial-{tag}.mzML")
}

/// A tag no other conversion in any process shares: process id plus a per-process
/// counter. Two searches converting one acquisition at the same time used to share
/// `<stem>.partial.mzML` (docs/30 R4).
fn unique_tag() -> String {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    format!(
        "{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    )
}

/// A claim on a conversion destination, held from before the temporary file is written
/// until the result has been renamed into place or the attempt has failed.
///
/// Two searches converting the same input concurrently wrote one temporary file:
/// converter B replaced A's partial output, A renamed B's bytes into place and reported
/// success, and B failed because its output had been renamed away (docs/30 R4). The
/// temporary name is unique now, and this lock beside the destination makes a second
/// converter wait for the first and reuse what it produced rather than convert again
/// into the same destination. Dropping the guard releases the lock.
struct ConvertLock {
    path: PathBuf,
    /// Written into the lock file and verified after creation, so a lock this process
    /// took cannot be one another process took a moment earlier, and `Drop` cannot
    /// delete a lock that is no longer ours.
    token: String,
}

impl ConvertLock {
    fn path_for(out: &Path) -> PathBuf {
        let mut name = out
            .file_name()
            .map(|n| n.to_os_string())
            .unwrap_or_default();
        name.push(".converting");
        out.with_file_name(name)
    }

    /// Take the lock for `out`, waiting for a holder to finish first. `Ok(None)` means the
    /// holder finished and left a usable conversion at `out`, which the caller reuses.
    ///
    /// Three things this has to survive, all of which the first version did not
    /// (docs/31 F9). A stale lock that cannot be deleted is bounded rather than retried
    /// forever with no pause. Two waiters that both judge one lock stale cannot both come
    /// away holding it, because each writes a token and reads it back, and only the
    /// process whose token survives owns the lock. And waiting itself has a deadline, so
    /// a lock nothing will ever release fails the run with a message instead of hanging.
    fn acquire(out: &Path, src: &Path, reuse: bool) -> Result<Option<ConvertLock>> {
        const RETRY: std::time::Duration = std::time::Duration::from_secs(2);
        const MAX_TAKEOVERS: u32 = 8;
        const MAX_WAIT: std::time::Duration = std::time::Duration::from_secs(12 * 3600);
        let path = Self::path_for(out);
        let token = format!("{}:{}", std::process::id(), unique_tag());
        let waiting_since = std::time::Instant::now();
        let mut announced = false;
        let mut takeovers = 0u32;
        loop {
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(mut f) => {
                    use std::io::Write;
                    f.write_all(token.as_bytes())
                        .and_then(|()| f.sync_all())
                        .with_context(|| {
                            format!("writing the conversion lock {}", path.display())
                        })?;
                    drop(f);
                    // Read it back. If another waiter removed this file and created its
                    // own between the two calls, the token no longer matches and the lock
                    // is theirs; wait and try again rather than converting alongside them.
                    let held = std::fs::read_to_string(&path)
                        .map(|t| t.trim() == token)
                        .unwrap_or(false);
                    if held {
                        return Ok(Some(ConvertLock { path, token }));
                    }
                    std::thread::sleep(RETRY);
                    continue;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if lock_is_stale(&path, out) {
                        takeovers += 1;
                        if takeovers > MAX_TAKEOVERS {
                            bail!(
                                "the conversion lock {} looks abandoned but cannot be \
                                 removed after {MAX_TAKEOVERS} attempts. Delete it by hand \
                                 once nothing is converting {}, then rerun.",
                                path.display(),
                                out.display()
                            );
                        }
                        warn!(
                            lock = %path.display(),
                            attempt = takeovers,
                            "convert: removing a stale conversion lock; its holder stopped \
                             writing"
                        );
                        // A failed removal used to `continue` straight back into
                        // `create_new` with no pause, pinning a core and writing one
                        // warning per iteration for as long as the run lasted.
                        let _ = std::fs::remove_file(&path);
                        std::thread::sleep(RETRY);
                        continue;
                    }
                    if !announced {
                        info!(
                            mzml = %out.display(),
                            "convert: another process is converting this input; waiting for \
                             it rather than converting into the same destination"
                        );
                        announced = true;
                    }
                    if waiting_since.elapsed() > MAX_WAIT {
                        bail!(
                            "waited {} hours for the conversion lock {} and it is still \
                             held and still fresh. Check for another MuMDIA converting {}.",
                            MAX_WAIT.as_secs() / 3600,
                            path.display(),
                            out.display()
                        );
                    }
                    std::thread::sleep(RETRY);
                    if !path.exists() && reuse && out.is_file() && is_newer_than(out, src) {
                        return Ok(None);
                    }
                }
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!("creating the conversion lock {}", path.display())
                    })
                }
            }
        }
    }
}

impl Drop for ConvertLock {
    fn drop(&mut self) {
        // Only if it is still ours: a lock taken over after this one was judged stale
        // belongs to the taker, and removing it would leave two converters writing one
        // destination, which is the situation the lock exists to prevent.
        let ours = std::fs::read_to_string(&self.path)
            .map(|t| t.trim() == self.token)
            .unwrap_or(false);
        if ours {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// How long a lock and its partial output may go untouched before the holder counts as
/// gone.
const STALE_AFTER: std::time::Duration = std::time::Duration::from_secs(15 * 60);

/// Was `p` written within [`STALE_AFTER`]?
///
/// A modification time in the future counts as fresh. It is an unreadable clock, not
/// evidence that nobody is writing: `SystemTime::elapsed` returns `Err` for a future
/// timestamp, and treating that as "not fresh" made ordinary clock skew on a network
/// share declare a live lock stale one second after it was taken (docs/31 F9).
fn written_recently(p: &Path) -> bool {
    match std::fs::metadata(p).and_then(|m| m.modified()) {
        Ok(t) => match t.elapsed() {
            Ok(age) => age < STALE_AFTER,
            Err(_) => true,
        },
        Err(_) => false,
    }
}

/// The `<stem>.partial-` prefix of the temporary files belonging to one destination.
fn partial_prefix(out: &Path) -> String {
    let name = out.file_name().unwrap_or_default().to_string_lossy();
    let stem = name.strip_suffix(".mzML").unwrap_or(&name);
    format!("{stem}.partial-")
}

/// A lock whose holder has stopped: neither the lock nor a partial conversion file OF
/// THIS DESTINATION has been written for [`STALE_AFTER`]. Converters write continuously,
/// so a live conversion keeps its partial file fresh; a crashed or killed holder leaves
/// both untouched.
///
/// Matching this destination's prefix rather than any `.partial-` name is what makes the
/// probe mean anything with several conversions in one directory: it used to accept any
/// partial file, so one live conversion kept a dead peer's lock fresh indefinitely, and
/// with `experiment.parallel_runs > 1` that is the normal case (docs/31 F9).
fn lock_is_stale(lock: &Path, out: &Path) -> bool {
    if written_recently(lock) {
        return false;
    }
    let dir = mumdia_io::parent_or_dot(lock);
    let prefix = partial_prefix(out);
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with(&prefix) && written_recently(&e.path()) {
                return false;
            }
        }
    }
    true
}

/// Remove this destination's abandoned partial conversions.
///
/// Called with the lock held, so anything matching that is older than [`STALE_AFTER`]
/// belongs to a conversion that died. Giving every attempt a unique temporary name fixed
/// one bug and created this one: the pre-conversion `remove_file` then named a file that
/// cannot exist yet, so a killed conversion left its multi-gigabyte partial mzML beside
/// the input for ever and nothing anywhere deleted it (docs/31 F9).
fn sweep_stale_partials(out_dir: &Path, out: &Path) {
    let prefix = partial_prefix(out);
    let Ok(rd) = std::fs::read_dir(out_dir) else {
        return;
    };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.starts_with(&prefix) || !name.ends_with(".mzML") {
            continue;
        }
        let path = e.path();
        if written_recently(&path) {
            continue;
        }
        match std::fs::remove_file(&path) {
            Ok(()) => warn!(
                partial = %path.display(),
                "convert: removed an abandoned partial conversion"
            ),
            Err(e) => warn!(
                partial = %path.display(),
                error = %e,
                "convert: could not remove an abandoned partial conversion"
            ),
        }
    }
}

/// Outcome of [`ensure_mzml_detailed`]: `created` is `true` ONLY when this invocation
/// ran a converter and renamed its temporary output into `path` (never for pass-through
/// inputs, `reuse_converted` hits, or concurrent `ConvertLock` reuses).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnsureOutcome {
    pub path: String,
    pub created: bool,
}

/// Paths reused (not created) by `ensure_mzml*` in this process, keyed by `path_key`.
/// Consulted by [`converted_paths`] so read-only callers (`main.rs`) cannot delete a
/// pre-existing or concurrently produced mzML under `keep_converted_mzml = false`.
static REUSED_MZMLS: std::sync::Mutex<std::collections::BTreeSet<PathBuf>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

fn record_reused(path: &Path) {
    let key = path_key(path);
    REUSED_MZMLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key);
}

fn record_created(path: &Path) {
    let key = path_key(path);
    REUSED_MZMLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
}

fn was_reused(path: &Path) -> bool {
    let key = path_key(path);
    REUSED_MZMLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key)
}

/// The mzML files freshly created by `ensure_mzml*_detailed` (never pass-through or reused).
pub fn created_paths(outcomes: &[EnsureOutcome]) -> Vec<String> {
    outcomes
        .iter()
        .filter(|o| o.created && o.path.to_ascii_lowercase().ends_with(".mzml"))
        .map(|o| o.path.clone())
        .collect()
}

/// The mzML files `ensure_mzml` converted from vendor inputs (`inputs[i]` became
/// `converted[i]`): every returned path that differs from its input, is an mzML, and was
/// not recorded as reused by `ensure_mzml*` in this process.
pub fn converted_paths(inputs: &[String], converted: &[String]) -> Vec<String> {
    inputs
        .iter()
        .zip(converted)
        .filter(|(i, c)| {
            c.to_ascii_lowercase().ends_with(".mzml")
                && path_key(Path::new(i.as_str())) != path_key(Path::new(c.as_str()))
                && !was_reused(Path::new(c.as_str()))
        })
        .map(|(_, c)| c.clone())
        .collect()
}

/// Converted mzML files to delete once their spectra are written
/// (`convert.keep_converted_mzml = false`), each with the input-hash progress it must wait
/// for so the manifest still records its hash.
static DISCARD: std::sync::Mutex<
    std::collections::BTreeMap<String, std::sync::Arc<crate::prestage::HashProgress>>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Register `paths` for deletion after conversion ([`discard_converted`]).
pub fn discard_after_convert(
    paths: &[String],
    progress: std::sync::Arc<crate::prestage::HashProgress>,
) {
    let mut g = DISCARD.lock().unwrap_or_else(|e| e.into_inner());
    for p in paths {
        g.insert(p.clone(), std::sync::Arc::clone(&progress));
    }
}

/// Called by the orchestrators once `mzml`'s spectra are written: when `mzml` was
/// registered by [`discard_after_convert`], wait for its input hash and delete it. The
/// deletion is reported, and a failure to delete is a warning, never an error.
pub fn discard_converted(mzml: &str) {
    let progress = DISCARD
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(mzml);
    let Some(progress) = progress else {
        return;
    };
    progress.wait_for(mzml);
    let bytes = std::fs::metadata(mzml).map(|m| m.len()).unwrap_or(0);
    match std::fs::remove_file(mzml) {
        Ok(()) => info!(
            mzml,
            bytes,
            "convert: deleted the converted mzML now that its spectra are written \
             (convert.keep_converted_mzml = false)"
        ),
        Err(e) => warn!(mzml, error = %e, "convert: could not delete the converted mzML"),
    }
}

/// Convert every vendor input among `inputs` to mzML, at most
/// `cfg.parallel_conversions` at once, and return the mzML paths in input order.
///
/// `run` and `run-experiment` convert all of their inputs before the first run starts,
/// and did so one after another, so an experiment of N vendor files paid N converter
/// runs of several minutes each before any search began (perf survey critic item 4).
/// Each conversion is its own child process writing its own destination under its own
/// conversion lock, so running several at once changes nothing but the wall time: the
/// returned paths, and the files behind them, are what the serial loop produced. An
/// mzML input passes through without taking a slot.
///
/// A failure is reported for the FIRST failing input in input order, as the serial loop
/// did, and no conversion is started after one has failed. Conversions already running
/// are allowed to finish, because killing a converter mid-write only leaves a partial
/// file for the next run to sweep; a finished one is simply reused by that run.
/// Convert every vendor input among `inputs` to mzML, at most
/// `cfg.parallel_conversions` at once, and return the [`EnsureOutcome`]s in input order.
pub fn ensure_mzml_all_detailed(
    inputs: &[String],
    cfg: &ConvertConfig,
    fallback_dir: Option<&Path>,
) -> Result<Vec<EnsureOutcome>> {
    let vendor = inputs
        .iter()
        .filter(|m| detect(m).needs_conversion())
        .count();
    const LARGE_COHORT_VENDOR_WARN: usize = 16;
    if cfg.keep_converted_mzml && vendor >= LARGE_COHORT_VENDOR_WARN {
        warn!(
            vendor_inputs = vendor,
            "convert: keep_converted_mzml = true on {vendor} vendor inputs retains every \
             converted mzML on disk (typically 5-15 GB/run). Set \
             convert.keep_converted_mzml = false to delete each mzML after its spectra are \
             written, or use convert.thermo_native = true on Thermo .raw (requires the \
             `thermo` build feature)."
        );
    }
    let limit = cfg.parallel_conversions.max(1).min(vendor.max(1));
    if vendor > 1 && limit > 1 {
        info!(
            vendor_inputs = vendor,
            at_once = limit,
            "convert: converting the vendor inputs concurrently (convert.parallel_conversions)"
        );
    }
    let dir_cache = DirListingCache::default();
    crate::sched::map_bounded(inputs, limit, |m| {
        ensure_mzml_inner(m, cfg, fallback_dir, Some(&dir_cache))
    })
}

pub fn ensure_mzml_all(
    inputs: &[String],
    cfg: &ConvertConfig,
    fallback_dir: Option<&Path>,
) -> Result<Vec<String>> {
    Ok(ensure_mzml_all_detailed(inputs, cfg, fallback_dir)?
        .into_iter()
        .map(|o| o.path)
        .collect())
}

/// Return an mzML path for `input`, converting a vendor file first if needed.
///
/// Anything already readable is returned unchanged, so every caller can route its
/// spectra path through this without caring what format it is.
///
/// The converted file goes beside the input when that directory is writable, which
/// makes it reusable across runs and findable afterwards, and into `fallback_dir`
/// otherwise (a read-only share being the ordinary case). With
/// `convert.reuse_converted` an mzML already sitting beside the input and newer
/// than it is used as-is.
pub fn ensure_mzml(
    input: &str,
    cfg: &ConvertConfig,
    fallback_dir: Option<&Path>,
) -> Result<String> {
    Ok(ensure_mzml_inner(input, cfg, fallback_dir, None)?.path)
}

/// [`ensure_mzml`] returning whether this invocation freshly created the returned mzML.
pub fn ensure_mzml_detailed(
    input: &str,
    cfg: &ConvertConfig,
    fallback_dir: Option<&Path>,
) -> Result<EnsureOutcome> {
    ensure_mzml_inner(input, cfg, fallback_dir, None)
}

fn ensure_mzml_inner(
    input: &str,
    cfg: &ConvertConfig,
    fallback_dir: Option<&Path>,
    dir_cache: Option<&DirListingCache>,
) -> Result<EnsureOutcome> {
    let vendor = detect(input);
    if !vendor.needs_conversion() {
        return Ok(EnsureOutcome {
            path: input.to_string(),
            created: false,
        });
    }
    let src = Path::new(input);
    // `exists`, not `is_file`: Bruker/Agilent `.d` and Waters `.raw` are directories.
    if !src.exists() {
        bail!("{input} does not exist");
    }
    // `convert.thermo_native`: the `.raw` goes to `convert` as it is, which reads it through
    // mzdata (`stages::convert`, `Source::Thermo`).
    if vendor == Vendor::Thermo && cfg.thermo_native {
        if !cfg!(feature = "thermo") {
            bail!(
                "convert.thermo_native is set, but this MuMDIA was built without the `thermo` \
                 feature, so it cannot read {input} directly. Use a build with that feature, \
                 or unset convert.thermo_native to convert it with ThermoRawFileParser"
            );
        }
        info!(
            raw = input,
            "convert: reading the Thermo .raw directly (convert.thermo_native)"
        );
        return Ok(EnsureOutcome {
            path: input.to_string(),
            created: false,
        });
    }
    let stem = src
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "converted".to_string());
    // `.` for a bare `sample.raw`: its `parent()` is the empty path, which no directory
    // listing opens and which a converter cannot take as its output directory.
    let src_dir = mumdia_io::parent_or_dot(src);

    // The converted name. Plain `<stem>.mzML` is the useful default -- it is what
    // msconvert would have produced and what a user expects to find beside their data
    // -- but it is only safe while no other vendor input in the same directory shares
    // the stem. When one does, both would resolve to the same file and the second
    // would silently adopt the first's conversion.
    let mzml_name = if stem_is_ambiguous_cached(src_dir, &stem, src, dir_cache) {
        let d = path_discriminator(src);
        warn!(
            stem = %stem,
            dir = %src_dir.display(),
            "convert: another vendor file in this directory has the same name, so the \
             converted mzML is disambiguated rather than shared"
        );
        format!("{stem}.{d}.mzML")
    } else {
        format!("{stem}.mzML")
    };

    // A usable conversion may already be there from a previous run.
    let beside = src_dir.join(&mzml_name);
    if cfg.reuse_converted && beside.is_file() && is_newer_than(&beside, src) {
        info!(
            mzml = %beside.display(),
            vendor = vendor.name(),
            "convert: reusing the existing mzML beside the input (convert.reuse_converted)"
        );
        record_reused(&beside);
        return Ok(EnsureOutcome {
            path: beside.to_string_lossy().into_owned(),
            created: false,
        });
    }

    warn_about_ion_mobility(vendor);

    // Thermo prefers ThermoRawFileParser, because it needs no vendor licence and the
    // desktop application can install it; msconvert is a legitimate alternative
    // there and the only option everywhere else.
    //
    // The fallback applies ONLY when the parser was left at `"auto"` and nothing was
    // found. An explicitly configured path that is wrong is an error, exactly as
    // `locate_parser` documents: falling through to a different converter would
    // convert with a program the configuration did not name, and vendor conversion
    // is not reproducible across converters.
    let (exe, is_thermo) = if vendor == Vendor::Thermo {
        match locate_parser(&cfg.thermo_raw_parser) {
            Ok(p) => (p, true),
            Err(e) if is_explicit(&cfg.thermo_raw_parser) => return Err(e),
            Err(thermo_err) => match locate_msconvert(&cfg.msconvert) {
                Ok(p) => (p, false),
                // Name both ways out. The Apache-2.0 converter is the easier one to
                // obtain and the one the desktop application installs.
                Err(e) => bail!(
                    "{thermo_err}

msconvert was not usable either: {e}"
                ),
            },
        }
    } else {
        (locate_msconvert(&cfg.msconvert)?, false)
    };

    let out_dir = if is_writable(src_dir) {
        src_dir.to_path_buf()
    } else if let Some(d) = fallback_dir {
        std::fs::create_dir_all(d)
            .with_context(|| format!("creating {} for the converted mzML", d.display()))?;
        warn!(
            src_dir = %src_dir.display(),
            out_dir = %d.display(),
            "convert: the input directory is not writable, so the converted mzML goes to \
             the output directory and will be converted again on the next run"
        );
        d.to_path_buf()
    } else {
        bail!(
            "{} is not writable and no output directory was given, so there is nowhere \
             to put the converted mzML",
            src_dir.display()
        );
    };
    // Writing into the fallback (output) directory pools inputs from EVERY source
    // directory into one place, so the stem alone is never enough there: two runs at
    // /a/sample.raw and /b/sample.raw would land on one file, and an experiment would
    // pool two copies of one run. The discriminator is unconditional in that case.
    let out_name = if out_dir == src_dir {
        mzml_name.clone()
    } else {
        format!("{stem}.{}.mzML", path_discriminator(src))
    };
    let out = out_dir.join(&out_name);
    // One converter per destination at a time; a concurrent one waits and reuses.
    let _lock = match ConvertLock::acquire(&out, src, cfg.reuse_converted)? {
        Some(lock) => lock,
        None => {
            info!(
                mzml = %out.display(),
                "convert: reusing the mzML a concurrent conversion of this input just wrote"
            );
            record_reused(&out);
            return Ok(EnsureOutcome {
                path: out.to_string_lossy().into_owned(),
                created: false,
            });
        }
    };
    // Convert to a temporary name and rename only on success.
    //
    // Writing straight to `out` meant a killed run, a power loss or a converter crash
    // left a TRUNCATED mzML at the final path. It is newer than its source, so
    // `reuse_converted` accepted it on every later run: a partial acquisition searched
    // silently, for ever, presenting as unexplained low identification counts with
    // nothing in the interface to reveal it. Neither failure path removed it.
    // Under the lock, so every abandoned partial of THIS destination is dead by
    // definition. The unique name below cannot collide with a live one.
    sweep_stale_partials(&out_dir, &out);
    let tmp_name = partial_name(&out_name, &unique_tag());
    let tmp = out_dir.join(&tmp_name);

    let args: Vec<String> = if is_thermo {
        // `-f 2` is indexed mzML, which is what msconvert produces by default and so
        // what the engine has always read. `-m 2` suppresses the metadata sidecar,
        // which nothing here consumes. Peak picking is ON by default and is left on:
        // the native Thermo centroiding is better than the local-maxima fallback in
        // `stages::convert`, which then sees centroided input and does nothing.
        vec![
            "-i".into(),
            src.to_string_lossy().into_owned(),
            "-b".into(),
            tmp.to_string_lossy().into_owned(),
            "-f".into(),
            "2".into(),
            "-m".into(),
            "2".into(),
        ]
    } else {
        let mut a = vec![src.to_string_lossy().into_owned()];
        a.extend(msconvert_vendor_args(vendor));
        a.extend(cfg.msconvert_args.iter().cloned());
        // `--outfile` rather than relying on msconvert's naming, so the reuse check
        // above looks for the file this actually wrote.
        a.push("-o".into());
        a.push(out_dir.to_string_lossy().into_owned());
        a.push("--outfile".into());
        a.push(tmp_name.clone());
        a
    };

    info!(
        converter = %exe.display(),
        vendor = vendor.name(),
        input = %src.display(),
        mzml = %out.display(),
        "convert: converting to mzML (this takes minutes for a large file)"
    );

    let started = std::time::Instant::now();
    let mut cmd = if is_thermo {
        thermo_command(&exe)
    } else {
        std::process::Command::new(&exe)
    };
    cmd.args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .with_context(|| format!("starting {}", exe.display()))?;

    // Both streams on their own threads, and NOT sequentially.
    //
    // Draining stdout to EOF and only then reading stderr deadlocks: a converter that
    // fills the stderr pipe (~64 KB) while this thread is blocked on stdout stops
    // being scheduled, so it never closes stdout, so this never moves on to stderr.
    // Both msconvert and ThermoRawFileParser write progress to both streams on a
    // multi-gigabyte file, which is exactly when it would hang -- and the hang would
    // look like a slow conversion, the one thing the streaming exists to rule out.
    //
    // `diann.rs::run_step` already did this correctly; this function did not, which is
    // the argument for the two sharing an implementation rather than each growing one.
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
        readers.push(std::thread::spawn(move || {
            let mut tail: Vec<String> = Vec::new();
            for_each_line_lossy(stream, |line| {
                let line = line.trim().to_string();
                if line.is_empty() {
                    return;
                }
                info!(target: "vendor_converter", "{line}");
                tail.push(line);
                if tail.len() > 40 {
                    tail.remove(0);
                }
            });
            tail
        }));
    }
    let mut tail: Vec<String> = Vec::new();
    for r in readers {
        if let Ok(part) = r.join() {
            tail.extend(part);
        }
    }
    if tail.len() > 80 {
        let drop = tail.len() - 80;
        tail.drain(0..drop);
    }
    let status = child
        .wait()
        .with_context(|| format!("waiting for {}", exe.display()))?;
    if !status.success() {
        let _ = std::fs::remove_file(&tmp);
        let hint = if vendor == Vendor::Sciex {
            sciex_scan_hint(src).unwrap_or_default()
        } else {
            String::new()
        };
        bail!(
            "{} failed ({}). Last output:\n{}{}",
            exe.file_name().unwrap_or_default().to_string_lossy(),
            status
                .code()
                .map(|c| format!("exit {c}"))
                .unwrap_or_else(|| "killed by a signal".into()),
            tail.join("\n"),
            hint
        );
    }
    // A zero exit with no file is a real outcome, not a hypothetical: both
    // converters report some input problems on stdout and still exit cleanly.
    if !tmp.is_file() {
        bail!(
            "the converter exited successfully but wrote no {}. Last output:\n{}",
            tmp.display(),
            tail.join("\n")
        );
    }
    // Rename last: until this succeeds there is no file at `out`, so a crash
    // anywhere above leaves nothing for `reuse_converted` to mistake for a
    // finished conversion.
    std::fs::rename(&tmp, &out).with_context(|| {
        format!(
            "renaming {} to {} after conversion",
            tmp.display(),
            out.display()
        )
    })?;
    info!(
        mzml = %out.display(),
        elapsed_s = started.elapsed().as_secs(),
        "convert: converted"
    );
    record_created(&out);
    Ok(EnsureOutcome {
        path: out.to_string_lossy().into_owned(),
        created: true,
    })
}

/// A minimal timsTOF `.d`: `analysis.tdf` with a `Frames` table holding one frame of
/// each given `MsMsType`, the compression type in `GlobalMetadata`, and an
/// `analysis.tdf_bin` when `with_bin`. For the routing tests here and in the orchestrators.
#[cfg(test)]
pub(crate) fn tdf_fixture(dir: &Path, msms_types: &[i64], compression: &str, with_bin: bool) {
    std::fs::create_dir_all(dir).unwrap();
    let con = rusqlite::Connection::open(dir.join("analysis.tdf")).unwrap();
    con.execute_batch(
        "CREATE TABLE Frames (Id INTEGER PRIMARY KEY, MsMsType INTEGER);
         CREATE TABLE GlobalMetadata (Key TEXT PRIMARY KEY, Value TEXT);",
    )
    .unwrap();
    for (i, t) in msms_types.iter().enumerate() {
        con.execute(
            "INSERT INTO Frames (Id, MsMsType) VALUES (?1, ?2)",
            [i as i64 + 1, *t],
        )
        .unwrap();
    }
    con.execute(
        "INSERT INTO GlobalMetadata VALUES ('TimsCompressionType', ?1)",
        [compression],
    )
    .unwrap();
    if with_bin {
        std::fs::write(dir.join("analysis.tdf_bin"), b"").unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `convert.keep_converted_mzml = false`: a registered converted mzML is deleted after
    /// its input hash is taken, and only a registered one.
    #[test]
    fn a_registered_converted_mzml_is_deleted_after_its_hash() {
        let d = std::env::temp_dir().join(format!("mumdia_discard_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let conv = d.join("run.mzML");
        let user = d.join("user.mzML");
        std::fs::write(&conv, b"converted").unwrap();
        std::fs::write(&user, b"given").unwrap();
        let (conv, user) = (
            conv.to_string_lossy().into_owned(),
            user.to_string_lossy().into_owned(),
        );
        let inputs = vec![
            d.join("run.raw").to_string_lossy().into_owned(),
            user.clone(),
        ];
        let out = vec![conv.clone(), user.clone()];
        assert_eq!(converted_paths(&inputs, &out), vec![conv.clone()]);
        let hashes = crate::prestage::InputHashes::spawn(
            "test",
            vec![
                ("mzml[0]".into(), conv.clone()),
                ("mzml[1]".into(), user.clone()),
            ],
        );
        discard_after_convert(std::slice::from_ref(&conv), hashes.progress());
        discard_converted(&user);
        discard_converted(&conv);
        assert!(!std::path::Path::new(&conv).exists());
        assert!(std::path::Path::new(&user).exists());
        let mut man = mumdia_core::manifest::Manifest::new(String::new(), String::new());
        let by_role = hashes.record(&mut man);
        assert!(
            by_role.contains_key("mzml[0]"),
            "hashed before it was deleted"
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mumdia-raw-{name}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_wiff_without_its_scan_companion_gets_a_named_hint() {
        // msconvert's own message for this is "Is a required 'scan' file missing?", which
        // names no file; the hint names the one that is missing, and only for `.wiff`.
        let d = tmp("wiff_scan_hint");
        let wiff = d.join("run.wiff");
        std::fs::write(&wiff, b"").unwrap();
        let hint = sciex_scan_hint(&wiff).expect("a lone .wiff must produce a hint");
        assert!(hint.contains("run.wiff.scan"), "{hint}");
        std::fs::write(d.join("run.wiff.scan"), b"").unwrap();
        assert!(
            sciex_scan_hint(&wiff).is_none(),
            "companion present: no hint"
        );
        assert!(
            sciex_scan_hint(&d.join("run.wiff2")).is_none(),
            ".wiff2 needs none"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_partial_name_keeps_the_mzml_extension() {
        // The regression this guards: `x.mzML.partial` made ThermoRawFileParser write
        // `x.mzML.partial.mzML`, and the conversion was thrown away as "wrote no file".
        assert_eq!(partial_name("run.mzML", "7-0"), "run.partial-7-0.mzML");
        assert_eq!(
            partial_name("run.1a2b3c4d.mzML", "7-1"),
            "run.1a2b3c4d.partial-7-1.mzML"
        );
        assert!(partial_name("odd", "1-1").ends_with(".mzML"));
        assert_ne!(partial_name("run.mzML", "1-1"), "run.mzML");
        // Two conversions in one process never share a temporary file (docs/30 R4).
        assert_ne!(unique_tag(), unique_tag());
    }

    #[test]
    fn a_conversion_lock_is_exclusive_and_released_on_drop() {
        let d = tmp("lock");
        let out = d.join("run.mzML");
        let src = d.join("run.raw");
        std::fs::write(&src, b"raw").unwrap();
        let first = ConvertLock::acquire(&out, &src, true)
            .unwrap()
            .expect("first holder");
        assert!(ConvertLock::path_for(&out).is_file());
        // A second claim cannot be taken while the first is held; the probe below asks
        // the primitive directly rather than waiting through `acquire`.
        let taken = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(ConvertLock::path_for(&out));
        assert!(taken.is_err(), "the lock must be exclusive");
        drop(first);
        assert!(
            !ConvertLock::path_for(&out).exists(),
            "dropping releases the lock"
        );
        let second = ConvertLock::acquire(&out, &src, true).unwrap();
        assert!(second.is_some(), "free again once released");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Backdate a file's modification time by `secs`.
    fn age(path: &Path, secs: u64) {
        let t = std::time::SystemTime::now() - std::time::Duration::from_secs(secs);
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(t)
            .unwrap();
    }

    #[test]
    fn a_stale_lock_is_broken_and_a_fresh_one_is_honoured() {
        let d = tmp("stale");
        let out = d.join("run.mzML");
        let lock = d.join("run.mzML.converting");
        std::fs::write(&lock, b"1").unwrap();
        assert!(
            !lock_is_stale(&lock, &out),
            "a lock written a moment ago is live"
        );
        age(&lock, 20 * 60);
        assert!(
            lock_is_stale(&lock, &out),
            "an old lock with no live partial file is stale"
        );
        // A partial file of THIS destination, still being written, keeps an old lock alive.
        std::fs::write(d.join("run.partial-99-0.mzML"), b"...").unwrap();
        assert!(!lock_is_stale(&lock, &out));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn another_destinations_partial_does_not_keep_this_lock_alive() {
        // docs/31 F9: the probe accepted any `.partial-` name, so one live conversion in a
        // shared directory kept a dead peer's lock fresh for ever. With
        // `experiment.parallel_runs > 1` that is the ordinary case.
        let d = tmp("peer");
        let out = d.join("dead.mzML");
        let lock = d.join("dead.mzML.converting");
        std::fs::write(&lock, b"1").unwrap();
        age(&lock, 20 * 60);
        std::fs::write(d.join("alive.partial-1-0.mzML"), b"...").unwrap();
        assert!(
            lock_is_stale(&lock, &out),
            "a peer's live partial file must not vouch for this destination"
        );
        std::fs::write(d.join("dead.partial-1-0.mzML"), b"...").unwrap();
        assert!(!lock_is_stale(&lock, &out), "its own partial file does");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_future_modification_time_reads_as_fresh_not_stale() {
        // Clock skew on a network share, not evidence that nobody is writing.
        let d = tmp("skew");
        let f = d.join("run.mzML.converting");
        std::fs::write(&f, b"1").unwrap();
        let future = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&f)
            .unwrap()
            .set_modified(future)
            .unwrap();
        assert!(written_recently(&f));
        assert!(!lock_is_stale(&f, &d.join("run.mzML")));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn abandoned_partials_are_swept_and_live_ones_are_not() {
        let d = tmp("sweep");
        let out = d.join("run.mzML");
        let dead = d.join("run.partial-1-0.mzML");
        let live = d.join("run.partial-2-0.mzML");
        let peer = d.join("other.partial-3-0.mzML");
        let real = d.join("run.mzML");
        for f in [&dead, &live, &peer, &real] {
            std::fs::write(f, b"x").unwrap();
        }
        age(&dead, 20 * 60);
        age(&peer, 20 * 60);
        sweep_stale_partials(&d, &out);
        assert!(
            !dead.is_file(),
            "an abandoned partial of this destination goes"
        );
        assert!(live.is_file(), "a partial still being written stays");
        assert!(
            peer.is_file(),
            "another destination's partial is not ours to remove"
        );
        assert!(real.is_file(), "the converted mzML itself is untouched");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_lock_is_only_removed_by_the_holder_that_still_owns_it() {
        // docs/31 F9: two waiters that both judged a lock stale each removed it and each
        // created their own, so the second unlinked the first's and both believed they
        // held it; the first's Drop then removed the second's.
        let d = tmp("token");
        let out = d.join("run.mzML");
        std::fs::write(d.join("run.raw"), b"raw").unwrap();
        let first = ConvertLock::acquire(&out, &d.join("run.raw"), true)
            .unwrap()
            .expect("first holder");
        // Simulate a take-over: another process replaces the lock with its own token.
        std::fs::write(ConvertLock::path_for(&out), b"9999:other").unwrap();
        drop(first);
        assert!(
            ConvertLock::path_for(&out).is_file(),
            "dropping a lock we no longer own must not remove the new holder's"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn mzml_and_unknown_extensions_need_no_conversion() {
        for p in ["a.mzML", "a.mzml", "a.mzXML", "noextension", "a.txt"] {
            assert_eq!(detect(p), Vendor::MzMl, "{p}");
            assert!(!detect(p).needs_conversion(), "{p}");
        }
    }

    #[test]
    fn a_raw_file_is_thermo_and_a_raw_directory_is_waters() {
        // The collision that extension matching alone gets wrong. A Waters `.raw`
        // directory handed to ThermoRawFileParser fails with something unhelpful
        // about an unreadable file.
        let d = tmp("raw-collision");
        let file = d.join("thermo.raw");
        std::fs::write(&file, b"x").unwrap();
        let dir = d.join("waters.raw");
        std::fs::create_dir_all(&dir).unwrap();

        assert_eq!(detect(file.to_str().unwrap()), Vendor::Thermo);
        assert_eq!(detect(dir.to_str().unwrap()), Vendor::Waters);
        // A path that does not exist yet is treated as Thermo, which is both the
        // common case and the one whose error message names the missing file.
        assert_eq!(detect("/nowhere/x.raw"), Vendor::Thermo);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_d_directory_is_bruker_or_agilent_by_its_contents() {
        // Both are directories with the same extension. The distinction exists only
        // so the ion-mobility warning fires for Bruker and not for Agilent.
        let d = tmp("d-collision");

        let tdf = d.join("tims.d");
        std::fs::create_dir_all(&tdf).unwrap();
        std::fs::write(tdf.join("analysis.tdf"), b"x").unwrap();
        assert_eq!(detect(tdf.to_str().unwrap()), Vendor::Bruker);

        let baf = d.join("old.d");
        std::fs::create_dir_all(&baf).unwrap();
        std::fs::write(baf.join("analysis.baf"), b"x").unwrap();
        assert_eq!(detect(baf.to_str().unwrap()), Vendor::Bruker);

        let agilent = d.join("agilent.d");
        std::fs::create_dir_all(agilent.join("AcqData")).unwrap();
        assert_eq!(detect(agilent.to_str().unwrap()), Vendor::Agilent);

        // Unrecognised contents fall to Bruker, which is the commoner `.d` here and
        // the one that carries the warning worth erring towards.
        let empty = d.join("empty.d");
        std::fs::create_dir_all(&empty).unwrap();
        assert_eq!(detect(empty.to_str().unwrap()), Vendor::Bruker);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn only_a_diapasef_tdf_is_read_natively() {
        let d = tmp("tdf-routing");
        let route = |name: &str, types: &[i64], compression: &str, bin: bool| {
            let p = d.join(name);
            tdf_fixture(&p, types, compression, bin);
            detect(p.to_str().unwrap())
        };
        // diaPASEF: MS1 frames (0) and diaPASEF frames (9).
        assert_eq!(route("dia.d", &[0, 9, 9], "2", true), Vendor::BrukerTdf);
        // ddaPASEF (8) wins over any 9, as in timsrust; MS1-only and PRM (10) are not DIA.
        assert_eq!(route("dda.d", &[0, 8, 9], "2", true), Vendor::Bruker);
        assert_eq!(route("ms1.d", &[0, 0], "2", true), Vendor::Bruker);
        assert_eq!(route("prm.d", &[0, 10], "2", true), Vendor::Bruker);
        // A compression the native reader does not decode, or no frame data.
        assert_eq!(route("old.d", &[0, 9], "1", true), Vendor::Bruker);
        assert_eq!(route("nobin.d", &[0, 9], "2", false), Vendor::Bruker);

        assert!(!Vendor::BrukerTdf.needs_conversion());
        assert!(Vendor::Bruker.needs_conversion());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_diapasef_d_passes_through_and_any_other_d_goes_to_msconvert() {
        let d = tmp("tdf-ensure");
        let cfg = ConvertConfig {
            msconvert: "/definitely/not/here".to_string(),
            reuse_converted: false,
            ..ConvertConfig::default()
        };
        // Native: returned as given, without looking for a converter.
        let dia = d.join("dia.d");
        tdf_fixture(&dia, &[0, 9], "2", true);
        let dia = dia.to_str().unwrap();
        assert_eq!(ensure_mzml(dia, &cfg, Some(&d)).unwrap(), dia);
        // Not diaPASEF: the msconvert route, which fails here on the configured path.
        let dda = d.join("dda.d");
        tdf_fixture(&dda, &[0, 8], "2", true);
        let err = ensure_mzml(dda.to_str().unwrap(), &cfg, Some(&d))
            .unwrap_err()
            .to_string();
        assert!(err.contains("convert.msconvert"), "{err}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn sciex_covers_both_wiff_generations() {
        assert_eq!(detect("a.wiff"), Vendor::Sciex);
        assert_eq!(detect("a.wiff2"), Vendor::Sciex);
        assert_eq!(detect("a.WIFF"), Vendor::Sciex);
    }

    #[test]
    fn a_non_vendor_path_is_returned_untouched_and_needs_no_converter() {
        // The point of routing every caller through `ensure_mzml`: an mzML user must
        // not need any converter to exist, so this path cannot consult one.
        let cfg = ConvertConfig {
            thermo_raw_parser: "/definitely/not/here".to_string(),
            msconvert: "/definitely/not/here".to_string(),
            msconvert_args: Vec::new(),
            reuse_converted: true,
            parallel_conversions: 4,
            ..ConvertConfig::default()
        };
        assert_eq!(ensure_mzml("run.mzML", &cfg, None).unwrap(), "run.mzML");
    }

    #[test]
    fn an_explicit_converter_path_that_is_wrong_is_an_error_not_a_fallback() {
        for (err, field) in [
            (
                locate_parser("/definitely/not/here/ThermoRawFileParser").unwrap_err(),
                "convert.thermo_raw_parser",
            ),
            (
                locate_msconvert("/definitely/not/here/msconvert").unwrap_err(),
                "convert.msconvert",
            ),
        ] {
            let msg = err.to_string();
            assert!(msg.contains("not a file"), "{msg}");
            assert!(
                msg.contains(field),
                "the message must name the field: {msg}"
            );
            assert!(msg.contains("auto"), "and how to search: {msg}");
        }
    }

    #[test]
    fn the_msconvert_error_states_who_owns_the_vendor_licences() {
        // MuMDIA does not ship or download ProteoWizard, and the reason is that its
        // vendor readers carry the instrument vendors' terms. Someone hitting this
        // message is exactly the person who needs to know that.
        let err = locate_msconvert("auto");
        if let Err(e) = err {
            let m = e.to_string();
            assert!(m.contains("vendor"), "{m}");
            assert!(m.contains("neither ships nor downloads"), "{m}");
        }
    }

    #[test]
    fn the_auto_search_never_looks_in_the_working_directory() {
        // Same hazard `python::resolve_script_dir` documents: an untrusted input
        // directory holding a file with this name would otherwise be executed.
        let dir = tmp("cwd-probe");
        for name in [
            "ThermoRawFileParser",
            "ThermoRawFileParser.exe",
            "msconvert",
            "msconvert.exe",
        ] {
            std::fs::write(dir.join(name), b"not a real converter").unwrap();
        }
        let previous = std::env::current_dir().ok();
        // `set_current_dir` is process-wide and the suite is threaded, so this only
        // asserts the negative: whatever is found, it must not be from here.
        std::env::set_current_dir(&dir).unwrap();
        let found = [locate_parser("auto"), locate_msconvert("auto")];
        if let Some(p) = previous {
            let _ = std::env::set_current_dir(p);
        }
        for f in found.into_iter().flatten() {
            let parent = f.parent().and_then(|p| p.canonicalize().ok());
            assert_ne!(
                parent,
                dir.canonicalize().ok(),
                "the working directory must never win the converter search"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stale_neighbouring_mzml_is_not_reused() {
        // Reuse is keyed on the mzML being NEWER than the input. An mzML that
        // predates it is either from a different file of the same name or from
        // before the input was re-acquired, and using it would search the wrong data.
        let d = tmp("staleness");
        let mzml = d.join("x.mzML");
        let raw = d.join("x.raw");
        std::fs::write(&mzml, b"old").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&raw, b"new").unwrap();

        assert!(!is_newer_than(&mzml, &raw));
        assert!(is_newer_than(&raw, &mzml));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn staleness_looks_into_the_folders_of_a_directory_input() {
        // An Agilent `.d` keeps its scans in `AcqData/`, one level down.
        let d = tmp("nested-staleness");
        let acq = d.join("run.d").join("AcqData");
        std::fs::create_dir_all(&acq).unwrap();
        std::fs::write(acq.join("MSScan.bin"), b"v1").unwrap();
        let mzml = d.join("run.mzML");
        std::fs::write(&mzml, b"converted").unwrap();
        assert!(is_newer_than(&mzml, &d.join("run.d")));
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(acq.join("MSScan.bin"), b"v2").unwrap();
        assert!(
            !is_newer_than(&mzml, &d.join("run.d")),
            "a rewritten file in a folder of the .d must invalidate the cached mzML"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn converter_output_that_is_not_utf8_is_read_to_the_end() {
        // A path in the system code page (CP1252 bytes 0xE9 and 0xF4, which are not
        // UTF-8) between two ordinary lines, CRLF line ends, and a last line without one.
        let bytes: &[u8] = b"first\r\nreading D\xe9p\xf4t/run.raw\r\n\r\nlast";
        let mut lines: Vec<String> = Vec::new();
        for_each_line_lossy(bytes, |l| lines.push(l.to_string()));
        assert_eq!(lines.len(), 4, "{lines:?}");
        assert_eq!(lines[0], "first");
        assert!(lines[1].starts_with("reading D") && lines[1].ends_with("t/run.raw"));
        assert!(
            lines[1].contains('\u{fffd}'),
            "the bytes are replaced, not dropped"
        );
        assert_eq!(lines[2], "");
        assert_eq!(lines[3], "last");
    }

    #[test]
    fn names_are_compared_the_way_the_platform_compares_them() {
        let d = tmp("stem-case");
        let raw = d.join("Sample.raw");
        std::fs::write(&raw, b"x").unwrap();
        let dotd = d.join("sample.d");
        std::fs::create_dir_all(&dotd).unwrap();
        std::fs::write(dotd.join("analysis.tdf"), b"x").unwrap();
        // One mzML name on Windows and macOS (`Sample.mzML` is `sample.mzML` there), two
        // on Linux.
        let one_name = cfg!(any(windows, target_os = "macos"));
        assert_eq!(stem_is_ambiguous(&d, "Sample", &raw), one_name);
        assert_eq!(stem_is_ambiguous(&d, "sample", &dotd), one_name);
        // And two inputs that differ in case alone are two files where case matters.
        let (upper, lower) = (
            Path::new("/definitely/not/here/A.raw"),
            Path::new("/definitely/not/here/a.raw"),
        );
        assert_eq!(
            path_discriminator(upper) == path_discriminator(lower),
            one_name
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn staleness_of_a_directory_input_looks_inside_it() {
        // A `.d` directory's own mtime does not necessarily change when a contained
        // acquisition file is rewritten, so a stale mzML would have looked reusable.
        let d = tmp("dir-staleness");
        let acq = d.join("run.d");
        std::fs::create_dir_all(&acq).unwrap();
        std::fs::write(acq.join("analysis.tdf"), b"v1").unwrap();
        let mzml = d.join("run.mzML");
        std::fs::write(&mzml, b"converted").unwrap();
        assert!(is_newer_than(&mzml, &acq), "fresh conversion is reusable");

        std::thread::sleep(std::time::Duration::from_millis(20));
        // Re-acquired: a file inside changes, the directory mtime may not.
        std::fs::write(acq.join("analysis.tdf"), b"v2").unwrap();
        assert!(
            !is_newer_than(&mzml, &acq),
            "a rewritten file inside the .d must invalidate the cached mzML"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_writable_directory_is_detected_by_writing_to_it() {
        let d = tmp("writable");
        assert!(is_writable(&d));
        // And no probe file must survive the check, whatever it was called.
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0);
        assert!(!is_writable(&d.join("does-not-exist")));
        // Many probes of one directory at once all find it writable: with one shared probe
        // name they deleted each other's file.
        let all_writable = std::thread::scope(|s| {
            let handles: Vec<_> = (0..16)
                .map(|_| s.spawn(|| (0..50).all(|_| is_writable(&d))))
                .collect();
            handles.into_iter().all(|h| h.join().unwrap())
        });
        assert!(all_writable);
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn bruker_gets_mobility_combining_and_no_vendor_peak_picking() {
        // Both halves matter. Without `--combineIonMobilitySpectra` the output is one
        // spectrum per mobility scan, which no downstream stage expects. And
        // msconvert rejects `peakPicking vendor` on TDF, which is already centroided.
        let b = msconvert_vendor_args(Vendor::Bruker).join(" ");
        assert!(b.contains("--combineIonMobilitySpectra"), "{b}");
        assert!(!b.contains("peakPicking"), "{b}");

        for v in [Vendor::Sciex, Vendor::Waters, Vendor::Agilent] {
            let a = msconvert_vendor_args(v).join(" ");
            assert!(a.contains("peakPicking vendor"), "{}: {a}", v.name());
            assert!(!a.contains("combineIonMobility"), "{}: {a}", v.name());
        }
    }

    #[test]
    fn msconvert_is_asked_for_the_widths_the_engine_actually_reads() {
        // The old argument was a bare `--64`, which is msconvert's default anyway
        // and set BOTH arrays to 64 bits. `stages::convert` stores intensity as
        // f32 unconditionally, so every intensity was written, compressed,
        // decompressed and then immediately halved. Ask for the narrower array at
        // write time instead. m/z stays 64-bit: convert reads that at full width.
        for v in [
            Vendor::Thermo,
            Vendor::Waters,
            Vendor::Bruker,
            Vendor::Agilent,
            Vendor::Sciex,
        ] {
            let a = msconvert_vendor_args(v);
            assert!(a.iter().any(|s| s == "--mz64"), "{}: {a:?}", v.name());
            assert!(a.iter().any(|s| s == "--inten32"), "{}: {a:?}", v.name());
            // A bare `--64` after them would put the intensity array back.
            assert!(!a.iter().any(|s| s == "--64"), "{}: {a:?}", v.name());
            assert!(!a.iter().any(|s| s == "--inten64"), "{}: {a:?}", v.name());
            // m/z at 32 bits would be a real loss: the ppm predicates are computed
            // on the value convert reads.
            assert!(!a.iter().any(|s| s == "--mz32"), "{}: {a:?}", v.name());
        }
    }

    #[test]
    fn every_vendor_that_needs_conversion_has_a_name_and_a_route() {
        // A new variant must not be able to reach `ensure_mzml` without arguments.
        for v in [
            Vendor::Thermo,
            Vendor::Waters,
            Vendor::Bruker,
            Vendor::Agilent,
            Vendor::Sciex,
        ] {
            assert!(v.needs_conversion(), "{}", v.name());
            assert!(!v.name().is_empty());
            assert!(
                !msconvert_vendor_args(v).is_empty(),
                "{} has no msconvert arguments",
                v.name()
            );
        }
        assert!(!Vendor::MzMl.needs_conversion());
    }

    #[test]
    fn an_explicit_thermo_parser_that_is_wrong_does_not_fall_back_to_msconvert() {
        // The contract `locate_parser` documents, asserted at the dispatch level:
        // converting with a program the configuration did not name would change the
        // spectra a search sees, because vendor conversion is not reproducible
        // across converters. Only `"auto"` may fall through.
        assert!(is_explicit("/some/path"));
        assert!(!is_explicit("auto"));
        assert!(!is_explicit(""));
        assert!(!is_explicit("  "));

        let d = tmp("explicit-no-fallback");
        let raw = d.join("x.raw");
        std::fs::write(&raw, b"x").unwrap();
        let cfg = ConvertConfig {
            thermo_raw_parser: "/definitely/not/here/ThermoRawFileParser".to_string(),
            // Left searchable on purpose: even a usable msconvert must not be
            // substituted for an explicitly named parser.
            msconvert: "auto".to_string(),
            msconvert_args: Vec::new(),
            reuse_converted: false,
            parallel_conversions: 4,
            ..ConvertConfig::default()
        };
        let err = ensure_mzml(raw.to_str().unwrap(), &cfg, Some(&d)).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("convert.thermo_raw_parser"), "{msg}");
        assert!(
            !msg.contains("msconvert was not usable"),
            "an explicit parser path must fail on its own terms, not report a fallback: {msg}"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn two_inputs_sharing_a_stem_do_not_collapse_onto_one_mzml() {
        // The corrupting case. Under `run-experiment` every input is mapped through
        // `ensure_mzml` with the output directory as the fallback, so two runs at
        // /a/sample.raw and /b/sample.raw on a read-only share both resolved to
        // out_dir/sample.mzML: the second conversion overwrote the first and the
        // returned list held one path twice, so the experiment pooled two copies of a
        // single run under two run names.
        let d = tmp("stem-collision");
        let a = d.join("plateA");
        let b = d.join("plateB");
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        let ra = a.join("sample.raw");
        let rb = b.join("sample.raw");
        std::fs::write(&ra, b"a").unwrap();
        std::fs::write(&rb, b"b").unwrap();

        assert_ne!(
            path_discriminator(&ra),
            path_discriminator(&rb),
            "two different inputs must not share a discriminator"
        );
        // Stable across calls, or the cache would miss every run, and across toolchains:
        // a path that does not exist is hashed as written.
        assert_eq!(path_discriminator(&ra), path_discriminator(&ra));
        assert_eq!(
            path_discriminator(Path::new("/definitely/not/here/sample.raw")),
            "d6c6055a"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_vendor_file_beside_a_same_named_directory_input_is_disambiguated() {
        // `sample.raw` and `sample.d` in one folder both reduce to `sample`, so the
        // second would have adopted the first's conversion through `reuse_converted`.
        let d = tmp("stem-ambiguous");
        let raw = d.join("sample.raw");
        std::fs::write(&raw, b"x").unwrap();
        let dotd = d.join("sample.d");
        std::fs::create_dir_all(&dotd).unwrap();
        std::fs::write(dotd.join("analysis.tdf"), b"x").unwrap();

        assert!(
            stem_is_ambiguous(&d, "sample", &raw),
            "a same-stemmed sibling vendor input must be detected"
        );
        assert!(stem_is_ambiguous(&d, "sample", &dotd));

        // An mzML sibling is not a vendor input and must not trigger it: that is the
        // ordinary reuse case, not a collision.
        let e = tmp("stem-unambiguous");
        let only = e.join("sample.raw");
        std::fs::write(&only, b"x").unwrap();
        std::fs::write(e.join("sample.mzML"), b"x").unwrap();
        assert!(!stem_is_ambiguous(&e, "sample", &only));
        let _ = std::fs::remove_dir_all(&d);
        let _ = std::fs::remove_dir_all(&e);
    }

    #[test]
    fn an_input_is_never_ambiguous_with_itself_however_its_path_is_spelt() {
        // One vendor input alone in its folder. `ensure_mzml` lists the folder as
        // `parent_or_dot` gives it, so a bare `sample.raw` is listed as `./sample.raw`,
        // and on Windows and macOS the name may be typed in another case than it has on
        // disk: neither is a second input.
        let d = tmp("stem-self");
        std::fs::write(d.join("sample.raw"), b"x").unwrap();
        for this in ["sample.raw", "./sample.raw", "SAMPLE.raw", "./Sample.RAW"] {
            let stem = Path::new(this).file_stem().unwrap().to_string_lossy();
            assert!(
                !stem_is_ambiguous(&d, &stem, Path::new(this)),
                "{this} collided with itself"
            );
        }
        // A real second input of the same stem is still found, for a bare path too, and
        // one that differs in case alone where the platform folds case.
        let dotd = d.join("sample.d");
        std::fs::create_dir_all(&dotd).unwrap();
        std::fs::write(dotd.join("analysis.tdf"), b"x").unwrap();
        for this in ["sample.raw", "./sample.raw", "sample.d"] {
            assert!(stem_is_ambiguous(&d, "sample", Path::new(this)), "{this}");
        }
        std::fs::remove_dir_all(&dotd).unwrap();
        let cased = d.join("Sample.d");
        std::fs::create_dir_all(&cased).unwrap();
        std::fs::write(cased.join("analysis.tdf"), b"x").unwrap();
        assert_eq!(
            stem_is_ambiguous(&d, "sample", Path::new("sample.raw")),
            cfg!(any(windows, target_os = "macos"))
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn converting_many_inputs_returns_the_serial_paths_in_order() {
        // Reused conversions and mzML inputs, which need no converter, through the
        // concurrent entry point: the paths must be exactly the serial loop's.
        let d = tmp("ensure-all");
        let mut inputs = Vec::new();
        for name in ["a", "b", "c"] {
            let raw = d.join(format!("{name}.raw"));
            std::fs::write(&raw, b"x").unwrap();
            inputs.push(raw.to_string_lossy().into_owned());
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        for name in ["a", "b", "c"] {
            std::fs::write(d.join(format!("{name}.mzML")), b"converted").unwrap();
        }
        inputs.insert(1, "plain.mzML".to_string());
        let cfg = ConvertConfig {
            thermo_raw_parser: "/definitely/not/here".to_string(),
            msconvert: "/definitely/not/here".to_string(),
            msconvert_args: Vec::new(),
            reuse_converted: true,
            parallel_conversions: 3,
            ..ConvertConfig::default()
        };
        let serial: Vec<String> = inputs
            .iter()
            .map(|m| ensure_mzml(m, &cfg, Some(&d)).unwrap())
            .collect();
        let concurrent = ensure_mzml_all(&inputs, &cfg, Some(&d)).unwrap();
        assert_eq!(serial, concurrent);
        assert_eq!(concurrent[1], "plain.mzML");
        assert!(concurrent[3].ends_with("c.mzML"), "{}", concurrent[3]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The converter run, with a stand-in ThermoRawFileParser that writes 190 KB to each
    /// stream before its output: both pipes are drained at once (draining one to its end
    /// first deadlocked once the other filled), the mzML lands at `<stem>.mzML` with no
    /// partial left behind, and a zero exit that wrote nothing is an error. On a helper
    /// thread, so a deadlock fails the test instead of hanging the suite.
    #[cfg(unix)]
    #[test]
    fn a_converter_run_drains_both_streams_and_renames_only_a_written_file() {
        use std::os::unix::fs::PermissionsExt;
        let d = tmp("converter-run");
        let raw = d.join("sample.raw");
        std::fs::write(&raw, b"x").unwrap();
        let convert = |name: &str, write: &str| {
            let parser = d.join(name);
            std::fs::write(
                &parser,
                format!(
                    "#!/bin/sh\n\
                     while [ $# -gt 0 ]; do [ \"$1\" = -b ] && out=$2; shift; done\n\
                     yes progress-on-stderr | head -n 10000 >&2\n\
                     yes progress-on-stdout | head -n 10000\n\
                     {write}\n"
                ),
            )
            .unwrap();
            std::fs::set_permissions(&parser, std::fs::Permissions::from_mode(0o755)).unwrap();
            let cfg = ConvertConfig {
                thermo_raw_parser: parser.to_string_lossy().into_owned(),
                reuse_converted: false,
                ..ConvertConfig::default()
            };
            let input = raw.to_string_lossy().into_owned();
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _ = tx.send(ensure_mzml(&input, &cfg, None));
            });
            rx.recv_timeout(std::time::Duration::from_secs(60))
                .expect("the converter run deadlocked")
        };
        let out = convert("writes", "printf '<mzML/>' > \"$out\"").unwrap();
        assert_eq!(out, d.join("sample.mzML").to_string_lossy());
        assert_eq!(std::fs::read(&out).unwrap(), b"<mzML/>");
        let msg = convert("writes-nothing", "").unwrap_err().to_string();
        assert!(msg.contains("exited successfully but wrote no"), "{msg}");
        let partials = std::fs::read_dir(&d)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".partial-"))
            .count();
        assert_eq!(partials, 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn reused_mzml_is_never_reported_by_converted_paths_or_created_paths() {
        let d = tmp("reused-not-deleted");
        let raw = d.join("sample.raw");
        let mzml = d.join("sample.mzML");
        std::fs::write(&raw, b"raw").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&mzml, b"existing-mzml").unwrap();
        let cfg = ConvertConfig {
            thermo_raw_parser: "/definitely/not/here".to_string(),
            msconvert: "/definitely/not/here".to_string(),
            reuse_converted: true,
            ..ConvertConfig::default()
        };
        let raw_s = raw.to_string_lossy().into_owned();
        let mzml_s = mzml.to_string_lossy().into_owned();
        let outcome = ensure_mzml_detailed(&raw_s, &cfg, Some(&d)).unwrap();
        assert!(!outcome.created);
        assert_eq!(outcome.path, mzml_s);
        assert!(created_paths(std::slice::from_ref(&outcome)).is_empty());
        assert!(converted_paths(
            std::slice::from_ref(&raw_s),
            std::slice::from_ref(&outcome.path)
        )
        .is_empty());

        record_created(&mzml);
        assert_eq!(converted_paths(&[raw_s], &[outcome.path]), vec![mzml_s]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn dir_listing_cache_deduplicates_reads_and_matches_uncached_stem_is_ambiguous() {
        let d = tmp("dir-cache");
        let raw = d.join("sample.raw");
        std::fs::write(&raw, b"x").unwrap();
        let dia = d.join("sample.d");
        tdf_fixture(&dia, &[0, 9], "2", true);
        let other = d.join("other.raw");
        std::fs::write(&other, b"x").unwrap();
        std::fs::write(d.join("sample.mzML"), b"x").unwrap();
        for i in 0..25 {
            std::fs::write(d.join(format!("note_{i:02}.txt")), b"x").unwrap();
            tdf_fixture(&d.join(format!("run_{i:02}.d")), &[0, 8], "2", true);
        }

        let d2 = tmp("dir-cache-dda");
        let raw2 = d2.join("sample.raw");
        std::fs::write(&raw2, b"x").unwrap();
        let dda = d2.join("sample.d");
        tdf_fixture(&dda, &[0, 8], "2", true);

        let cache = DirListingCache::default();
        for p in [&raw, &dia, &other] {
            let stem = p.file_stem().unwrap().to_string_lossy();
            let uncached = stem_is_ambiguous(&d, &stem, p);
            let cold = stem_is_ambiguous_cached(&d, &stem, p, Some(&cache));
            let warm = stem_is_ambiguous_cached(&d, &stem, p, Some(&cache));
            assert_eq!(cold, uncached, "{}", p.display());
            assert_eq!(warm, uncached, "{}", p.display());
        }
        assert!(stem_is_ambiguous_cached(&d2, "sample", &raw2, Some(&cache)));
        assert_eq!(
            stem_is_ambiguous_cached(&d2, "sample", &raw2, Some(&cache)),
            stem_is_ambiguous(&d2, "sample", &raw2)
        );
        let missing = d.join("does-not-exist");
        assert!(!stem_is_ambiguous_cached(
            &missing,
            "sample",
            &raw,
            Some(&cache)
        ));
        assert!(cache.get_or_read(&missing).is_none());
        assert_eq!(cache.dirs.lock().unwrap().len(), 3);

        let _ = std::fs::remove_dir_all(&d);
        let _ = std::fs::remove_dir_all(&d2);
    }

    #[test]
    fn ensure_mzml_all_detailed_matches_ensure_mzml_all_order_and_created_flags() {
        let d = tmp("ensure-all-detailed");
        let raw = d.join("reused.raw");
        let reused_mzml = d.join("reused.mzML");
        std::fs::write(&raw, b"raw").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&reused_mzml, b"converted").unwrap();
        let dia = d.join("native.d");
        tdf_fixture(&dia, &[0, 9], "2", true);
        let inputs = vec![
            "plain.mzML".to_string(),
            raw.to_string_lossy().into_owned(),
            dia.to_string_lossy().into_owned(),
        ];
        let cfg = ConvertConfig {
            thermo_raw_parser: "/definitely/not/here".to_string(),
            msconvert: "/definitely/not/here".to_string(),
            reuse_converted: true,
            parallel_conversions: 2,
            ..ConvertConfig::default()
        };
        let detailed = ensure_mzml_all_detailed(&inputs, &cfg, Some(&d)).unwrap();
        let paths = ensure_mzml_all(&inputs, &cfg, Some(&d)).unwrap();
        let detailed_paths: Vec<String> = detailed.iter().map(|o| o.path.clone()).collect();
        assert_eq!(detailed_paths, paths);
        assert!(detailed.iter().all(|o| !o.created));
        assert!(created_paths(&detailed).is_empty());
        assert!(converted_paths(&inputs, &paths).is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn path_key_folds_case_only_where_platform_does() {
        let base = std::env::temp_dir().join(format!("mumdia-path-key-{}", std::process::id()));
        let upper = base.join("Sample.raw");
        let lower = base.join("sample.raw");
        assert_eq!(
            path_key(&upper) == path_key(&lower),
            cfg!(any(windows, target_os = "macos"))
        );
    }
}
