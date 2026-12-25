//! What this machine can search at once: its memory, the size of the chosen search space,
//! and the window-group (band) plan the Search tab proposes from the two.
//!
//! The band plan is a proposal, not a measurement. Its 3D memory model is fitted to the
//! measured peaks of `docs/33_window_groups.md` (about 4 GiB fixed per band plus about
//! 2 GiB per million library precursors in the band, scaled by a logarithmic spectral-density
//! skew factor when split into bands); diaPASEF 4D and ZT Scan models carry higher fixed
//! and per-million peaks because neither can be split into bands. Bands do not change what
//! is identified once the calibration is pooled (docs/33 section 8); they cost repeated
//! fixed work, which is why the plan bands only when the unbanded search would not fit.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{BufRead, BufReader};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// One binary gibibyte in bytes.
const GIB: f64 = (1u64 << 30) as f64;
/// Fixed memory of one 3D band, GiB: decoded spectra, fragment index and accumulator.
const STANDARD_FIXED_GIB: f64 = 4.0;
/// Memory per million library precursors searched in one 3D band, GiB.
const STANDARD_GIB_PER_M: f64 = 2.0;
/// Incremental pooled memory per extra run in a 3D multi-run experiment, GiB.
const STANDARD_POOLED_PER_RUN_GIB: f64 = 0.35;
/// Fixed memory of an unbanded 4D diaPASEF search, GiB.
const DIAPASEF_FIXED_GIB: f64 = 12.0;
/// Memory per million library precursors in a 4D diaPASEF search, GiB.
const DIAPASEF_GIB_PER_M: f64 = 3.0;
/// Incremental pooled memory per extra run in a diaPASEF multi-run experiment, GiB.
const DIAPASEF_POOLED_PER_RUN_GIB: f64 = 0.60;
/// Fixed memory of an unbanded ZT Scan search, GiB.
const ZTSCAN_FIXED_GIB: f64 = 10.0;
/// Memory per million library precursors in a ZT Scan search, GiB.
const ZTSCAN_GIB_PER_M: f64 = 4.2;
/// Incremental pooled memory per extra run in a ZT Scan multi-run experiment, GiB.
const ZTSCAN_POOLED_PER_RUN_GIB: f64 = 0.60;
/// Shared library memory per million precursors in a multi-run experiment, GiB.
const SHARED_LIB_GIB_PER_M: f64 = 0.6;
/// Safety multiplier applied to incremental per-chain peak in multi-run experiments.
const PARALLEL_RUN_SAFETY: f64 = 1.15;
/// Minimum threads allocated per parallel band.
const MIN_THREADS_PER_BAND: usize = 16;
/// Minimum search budget (GiB) before automatic parallel bands activate.
const MIN_PARALLEL_BAND_BUDGET_GIB: f64 = 64.0;
/// Cap on automatic bands executed concurrently.
const MAX_AUTO_PARALLEL_BANDS: usize = 4;
/// Beyond about 64 bands extra bands cost CPU and no memory worth having (docs/33 section 8),
/// and a band cannot be smaller than one isolation window.
const MAX_BANDS: usize = 64;
/// Distinct peptides tracked exactly before migrating to the fixed-size Bloom filter.
const EXACT_DEDUP_LIMIT: usize = 3_500_000;
/// 2^29 bits (64 MiB) Bloom filter with k = 3 hash probes.
const BLOOM_BITS_LOG2: u32 = 29;
/// Cap on distinct protein-N-terminal peptide hashes tracked exactly.
const PROTEIN_STARTS_LIMIT: usize = 2_000_000;
/// Maximum entries kept in each bounded LRU cache.
const CACHE_CAP: usize = 16;
/// Streaming buffer capacity for FASTA scanning.
const FASTA_READ_BUF_BYTES: usize = 256 * 1024;
/// Check cancellation token every this many emitted peptides (power of two).
const CANCEL_CHECK_INTERVAL: u64 = 4096;
/// Timeout for footer-only `mumdia inspect` calls.
const LIBRARY_INSPECT_TIMEOUT: Duration = Duration::from_secs(15);

/// Global generation counter for cancelling superseded desktop sizing requests.
static ESTIMATE_GEN: AtomicU64 = AtomicU64::new(0);

/// Advance the global estimate generation so any in-flight `estimate_with_cancel` call
/// carrying an older token aborts promptly.
pub fn next_estimate_generation() -> u64 {
    ESTIMATE_GEN.fetch_add(1, Ordering::AcqRel) + 1
}

fn is_cancelled(gen: Option<u64>) -> bool {
    gen.is_some_and(|g| ESTIMATE_GEN.load(Ordering::Acquire) != g)
}

/// Physical or cgroup-capped memory reported for this host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostMemory {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub cgroup_limited: bool,
}

/// The machine the search would run on.
#[derive(Clone, Debug, Serialize)]
pub struct Machine {
    pub total_memory_bytes: Option<u64>,
    pub available_memory_bytes: Option<u64>,
    pub cgroup_limited: bool,
    pub threads: usize,
}

pub fn machine() -> Machine {
    let mem = host_memory();
    Machine {
        total_memory_bytes: mem.map(|h| h.total_bytes),
        available_memory_bytes: mem.map(|h| h.available_bytes),
        cgroup_limited: mem.is_some_and(|h| h.cgroup_limited),
        threads: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
    }
}

/// Physical memory and currently available headroom, capped by any Linux cgroup limit.
pub fn host_memory() -> Option<HostMemory> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut s = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        // SAFETY: `s` is a correctly sized MEMORYSTATUSEX with `dwLength` set, as the
        // function requires; it writes only into that struct.
        let ok = unsafe { GlobalMemoryStatusEx(&mut s) };
        if ok != 0 && s.total_phys > 0 {
            return Some(HostMemory {
                total_bytes: s.total_phys,
                available_bytes: s.avail_phys.min(s.total_phys),
                cgroup_limited: false,
            });
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let proc_cgroup = std::fs::read_to_string("/proc/self/cgroup").ok();
        linux_host_memory_in(
            &meminfo,
            proc_cgroup.as_deref(),
            Path::new("/sys/fs/cgroup"),
            Path::new("/sys/fs/cgroup/memory"),
        )
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        let n: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
        (n > 0).then_some(HostMemory {
            total_bytes: n,
            available_bytes: n,
            cgroup_limited: false,
        })
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// Physical memory, or the cgroup limit when a container imposes a smaller one.
pub fn total_memory_bytes() -> Option<u64> {
    host_memory().map(|h| h.total_bytes)
}

#[cfg(any(target_os = "linux", test))]
fn parse_meminfo_total(meminfo: &str) -> Option<u64> {
    parse_meminfo_field(meminfo, "MemTotal:")
}

#[cfg(any(target_os = "linux", test))]
fn parse_meminfo_field(meminfo: &str, name: &str) -> Option<u64> {
    let line = meminfo.lines().find(|l| l.starts_with(name))?;
    let kb: u64 = line[name.len()..].split_whitespace().next()?.parse().ok()?;
    kb.checked_mul(1024)
}

/// A cgroup memory limit file: `Some(None)` for unlimited (v2 `"max"` or v1
/// `PAGE_COUNTER_MAX`), `Some(Some(bytes))` for a finite limit, `None` when malformed.
#[cfg(any(target_os = "linux", test))]
fn cgroup_limit(text: &str) -> Option<Option<u64>> {
    let t = text.trim();
    if t == "max" {
        return Some(None);
    }
    let n: u64 = t.parse().ok()?;
    // v1 reports "unlimited" as PAGE_COUNTER_MAX pages, about 2^63 bytes.
    Some(if n >= 1u64 << 62 { None } else { Some(n) })
}

/// The `name value` line of a cgroup `memory.stat`.
#[cfg(any(target_os = "linux", test))]
fn stat_field(text: &str, name: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let mut it = l.split_whitespace();
        if it.next()? != name {
            return None;
        }
        it.next()?.parse().ok()
    })
}

#[cfg(any(target_os = "linux", test))]
struct CgroupDir {
    dir: PathBuf,
    is_v2: bool,
    usage_file: &'static str,
    inactive_key: &'static str,
}

/// Mirrors `rust/mumdia/crates/mumdia/src/sched.rs::memory_cgroup_dirs`: collects the
/// process's memory cgroup and its ancestors under `v2_root`/`v1_root`, falling back to
/// the mount root when the namespaced path is not visible.
#[cfg(any(target_os = "linux", test))]
fn memory_cgroup_dirs(proc_cgroup: &str, v2_root: &Path, v1_root: &Path) -> Vec<CgroupDir> {
    let mut out = Vec::new();
    for line in proc_cgroup.lines() {
        let mut parts = line.splitn(3, ':');
        let (Some(_id), Some(controllers), Some(rel)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let (root, is_v2, usage_file, inactive_key) = if controllers.is_empty() {
            (v2_root, true, "memory.current", "inactive_file")
        } else if controllers.split(',').any(|c| c == "memory") {
            (
                v1_root,
                false,
                "memory.usage_in_bytes",
                "total_inactive_file",
            )
        } else {
            continue;
        };
        let mut dir = root.join(rel.trim_start_matches('/'));
        if !dir.is_dir() {
            dir = root.to_path_buf();
        }
        loop {
            out.push(CgroupDir {
                dir: dir.clone(),
                is_v2,
                usage_file,
                inactive_key,
            });
            if dir.as_path() == root {
                break;
            }
            match dir.parent() {
                Some(p) if p.starts_with(root) => dir = p.to_path_buf(),
                _ => break,
            }
        }
    }
    out
}

#[cfg(any(target_os = "linux", test))]
fn read_cgroup_limit(dir: &Path, limit_file: &str) -> Option<u64> {
    std::fs::read_to_string(dir.join(limit_file))
        .ok()
        .and_then(|t| cgroup_limit(&t))
        .flatten()
}

/// Effective limit of a cgroup directory: on v2 takes `min(memory.max, memory.high)`
/// whenever either or both are finite; on v1 reads `memory.limit_in_bytes`.
#[cfg(any(target_os = "linux", test))]
fn read_cgroup_effective_limit(dir: &Path, is_v2: bool) -> Option<u64> {
    if is_v2 {
        let max = read_cgroup_limit(dir, "memory.max");
        let high = read_cgroup_limit(dir, "memory.high");
        match (max, high) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    } else {
        read_cgroup_limit(dir, "memory.limit_in_bytes")
    }
}

#[cfg(any(target_os = "linux", test))]
fn linux_host_memory_in(
    meminfo: &str,
    proc_cgroup: Option<&str>,
    v2_root: &Path,
    v1_root: &Path,
) -> Option<HostMemory> {
    let phys_total = parse_meminfo_total(meminfo)?;
    if phys_total == 0 {
        return None;
    }
    let phys_avail = parse_meminfo_field(meminfo, "MemAvailable:")
        .unwrap_or(phys_total)
        .min(phys_total);
    let mut best_limit: Option<u64> = None;
    let mut best_headroom: Option<u64> = None;
    if let Some(text) = proc_cgroup {
        for cg in memory_cgroup_dirs(text, v2_root, v1_root) {
            if let Some(limit) = read_cgroup_effective_limit(&cg.dir, cg.is_v2) {
                best_limit = Some(best_limit.map_or(limit, |b| b.min(limit)));
                if let Some(usage) = std::fs::read_to_string(cg.dir.join(cg.usage_file))
                    .ok()
                    .and_then(|t| t.trim().parse::<u64>().ok())
                {
                    let inactive = std::fs::read_to_string(cg.dir.join("memory.stat"))
                        .ok()
                        .and_then(|t| stat_field(&t, cg.inactive_key))
                        .unwrap_or(0);
                    let working_set = usage.saturating_sub(inactive);
                    let headroom = limit.saturating_sub(working_set);
                    best_headroom = Some(best_headroom.map_or(headroom, |b| b.min(headroom)));
                }
            }
        }
    }
    let (total_bytes, total_capped) = match best_limit {
        Some(lim) if lim < phys_total => (lim, true),
        _ => (phys_total, false),
    };
    let (available_bytes, avail_capped) = match best_headroom {
        Some(h) if h < phys_avail => (h.min(total_bytes), true),
        _ => (phys_avail.min(total_bytes), false),
    };
    Some(HostMemory {
        total_bytes,
        available_bytes,
        cgroup_limited: total_capped || avail_capped,
    })
}

/// One modification as the Search tab selects it.
#[derive(Clone, Debug, Deserialize)]
pub struct ModChoice {
    pub name: String,
    pub residue: char,
    /// `peptide_n_term` or `protein_n_term` for a terminal choice (residue `*`); empty, or
    /// `anywhere`, for a residue.
    #[serde(default)]
    pub position: String,
}

/// The search space the Search tab describes.
#[derive(Clone, Debug, Deserialize)]
pub struct SpaceRequest {
    /// `fasta` or `library`.
    pub mode: String,
    #[serde(default)]
    pub fasta: Option<String>,
    #[serde(default)]
    pub lib_precursors: Option<String>,
    /// The cleavage preset (`enzymes.json`), Trypsin/P by default.
    #[serde(default = "default_enzyme")]
    pub enzyme: String,
    /// The rule of `enzyme = "custom"`.
    #[serde(default)]
    pub cleavage_rule: Option<String>,
    #[serde(default = "one")]
    pub missed_cleavages: usize,
    /// `digest.semi_specific`: also the peptides specific at one terminus only.
    #[serde(default)]
    pub semi_specific: bool,
    #[serde(default = "seven")]
    pub min_len: usize,
    #[serde(default = "thirty")]
    pub max_len: usize,
    #[serde(default = "two")]
    pub min_charge: usize,
    #[serde(default = "three")]
    pub max_charge: usize,
    #[serde(default)]
    pub variable: Vec<ModChoice>,
    #[serde(default = "one")]
    pub max_variable_mods: usize,
    /// Fraction of the library a prescreen before prediction is expected to keep (1 when
    /// none is chosen), so the plan sizes the library that is actually searched.
    #[serde(default = "unity")]
    pub keep_fraction: f64,
    /// `--threads`, when the Search tab sets it.
    #[serde(default)]
    pub threads: Option<usize>,
    /// The precursor m/z limits the Digest card sets (`peptidoforms.precursor_mz_min` /
    /// `precursor_mz_max`), unset by default. The FASTA estimate then counts only the
    /// charge states whose approximate m/z lies inside (`charges_in_range`).
    #[serde(default)]
    pub precursor_mz_min: Option<f64>,
    #[serde(default)]
    pub precursor_mz_max: Option<f64>,
    /// A selected input is a timsTOF diaPASEF `.d`, which the engine reads with its ion
    /// mobility. The engine searches such spectra in one piece: it refuses
    /// `groups.window_groups > 1` on them (`refuse_unsupported_on_4d`, docs/35_diapasef.md),
    /// so the plan is one band ([`in_one_piece`]).
    #[serde(default)]
    pub diapasef: bool,
    /// ZT Scan DIA analysis is active; searched in one piece with a higher peak model.
    #[serde(default)]
    pub ztscan: bool,
    /// Number of spectra files in the search.
    #[serde(default = "one")]
    pub n_runs: usize,
    /// True when multiple runs are searched as one pooled `run-experiment`.
    #[serde(default)]
    pub experiment: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Modality {
    Standard3d,
    DiaPasef4d,
    ZtScan,
}

impl Modality {
    fn from_flags(diapasef: bool, ztscan: bool) -> Self {
        if diapasef {
            Self::DiaPasef4d
        } else if ztscan {
            Self::ZtScan
        } else {
            Self::Standard3d
        }
    }

    fn fixed_gib(self) -> f64 {
        match self {
            Self::Standard3d => STANDARD_FIXED_GIB,
            Self::DiaPasef4d => DIAPASEF_FIXED_GIB,
            Self::ZtScan => ZTSCAN_FIXED_GIB,
        }
    }

    fn gib_per_million(self) -> f64 {
        match self {
            Self::Standard3d => STANDARD_GIB_PER_M,
            Self::DiaPasef4d => DIAPASEF_GIB_PER_M,
            Self::ZtScan => ZTSCAN_GIB_PER_M,
        }
    }

    fn pooled_per_run_gib(self) -> f64 {
        match self {
            Self::Standard3d => STANDARD_POOLED_PER_RUN_GIB,
            Self::DiaPasef4d => DIAPASEF_POOLED_PER_RUN_GIB,
            Self::ZtScan => ZTSCAN_POOLED_PER_RUN_GIB,
        }
    }
}

/// The mean monoisotopic residue mass of a tryptic proteome, in Da: the estimate's stand-in
/// for a peptide's composition, which it does not track. An estimate, not the engine's
/// mass model, which decides the actual library.
const MEAN_RESIDUE_MASS: f64 = 111.1;
/// Water plus one proton per charge, rounded: the estimate's terminal and charge masses.
const TERMINI_MASS: f64 = 18.01;
const CHARGE_MASS: f64 = 1.007;

/// How many of the charges `min_charge..=max_charge` put a peptide of `len` residues inside
/// the precursor m/z limits, from its approximate mass (`len` times
/// [`MEAN_RESIDUE_MASS`]); every charge when no limit is set. Modifications are not
/// counted: the estimate sizes the search, the engine's mass model draws the line.
fn charges_in_range(len: usize, req: &SpaceRequest) -> f64 {
    if req.max_charge < req.min_charge || req.max_charge == 0 {
        return 0.0;
    }
    let lo_z = req.min_charge.max(1);
    let all = (req.max_charge.saturating_sub(lo_z) + 1) as f64;
    if req.precursor_mz_min.is_none() && req.precursor_mz_max.is_none() {
        return all;
    }
    let (lo, hi) = (
        req.precursor_mz_min.unwrap_or(f64::NEG_INFINITY),
        req.precursor_mz_max.unwrap_or(f64::INFINITY),
    );
    let mass = len as f64 * MEAN_RESIDUE_MASS + TERMINI_MASS;
    (lo_z..=req.max_charge)
        .filter(|&z| {
            let mz = (mass + z as f64 * CHARGE_MASS) / z as f64;
            mz >= lo && mz <= hi
        })
        .count() as f64
}

fn charge_table(req: &SpaceRequest) -> Vec<f64> {
    if req.max_charge < req.min_charge || req.max_charge == 0 {
        return vec![0.0; req.max_len.saturating_add(1)];
    }
    let mut table = Vec::with_capacity(req.max_len.saturating_add(1));
    for len in 0..=req.max_len {
        table.push(charges_in_range(len, req));
    }
    table
}

fn one() -> usize {
    1
}
fn default_enzyme() -> String {
    crate::enzymes::DEFAULT_ENZYME.to_string()
}
fn two() -> usize {
    2
}
fn three() -> usize {
    3
}
fn seven() -> usize {
    7
}
fn thirty() -> usize {
    30
}
fn unity() -> f64 {
    1.0
}

/// The size of the search space, and how it was obtained.
#[derive(Clone, Debug, Serialize)]
pub struct Space {
    /// Library precursors, targets and decoys, before any prescreen.
    pub precursors: Option<u64>,
    /// Distinct target peptide sequences (FASTA mode only).
    pub peptides: Option<u64>,
    /// True when the count was read from the library itself rather than estimated.
    pub exact: bool,
    /// Library precursors the search is expected to load after the prescreen.
    pub searched_precursors: Option<u64>,
    pub machine: Machine,
    pub plan: BandPlan,
    /// Why the estimate is missing, when it is.
    pub reason: Option<String>,
}

/// The proposed window-group plan.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct BandPlan {
    pub bands: usize,
    pub parallel: usize,
    pub budget_gb: f64,
    pub unbanded_gb: Option<f64>,
    pub band_gb: Option<f64>,
    pub note: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub overrides: BTreeMap<String, Value>,
}

pub fn estimate(req: &SpaceRequest, engine: Option<&Path>) -> Space {
    estimate_with_cancel(req, engine, None)
}

pub fn estimate_with_cancel(req: &SpaceRequest, engine: Option<&Path>, gen: Option<u64>) -> Space {
    let m = machine();
    let (precursors, peptides, exact, reason) = if is_cancelled(gen) {
        (None, None, false, Some("Estimate superseded.".to_string()))
    } else {
        match req.mode.as_str() {
            "library" => match req.lib_precursors.as_deref().filter(|p| !p.is_empty()) {
                None => (
                    None,
                    None,
                    false,
                    Some("No precursor table selected.".to_string()),
                ),
                Some(p) => match engine.map(|e| library_rows(e, p)) {
                    Some(Ok(n)) => (Some(n), None, true, None),
                    Some(Err(e)) => (None, None, false, Some(e)),
                    None => (None, None, false, Some("The engine was not found.".into())),
                },
            },
            _ => match req.fasta.as_deref().filter(|p| !p.is_empty()) {
                None => (None, None, false, Some("No FASTA selected.".to_string())),
                Some(f) => match fasta_space_with_cancel(Path::new(f), req, gen) {
                    Ok((pep, prec)) => (Some(prec), Some(pep), false, None),
                    Err(e) => (None, None, false, Some(e)),
                },
            },
        }
    };
    let modality = Modality::from_flags(req.diapasef, req.ztscan);
    // The engine refuses the prescreen on diaPASEF input (`refuse_unsupported_on_4d`), so
    // nothing is dropped before such a search and the plan sizes the whole library.
    let keep = if modality == Modality::DiaPasef4d || !req.keep_fraction.is_finite() {
        1.0
    } else {
        req.keep_fraction.clamp(0.0, 1.0)
    };
    let searched = precursors.map(|p| (p as f64 * keep).round() as u64);
    let threads = req.threads.filter(|&t| t > 0).unwrap_or(m.threads);
    let mem = m.total_memory_bytes.filter(|&t| t > 0).map(|t| HostMemory {
        total_bytes: t,
        available_bytes: m.available_memory_bytes.unwrap_or(t).min(t),
        cgroup_limited: m.cgroup_limited,
    });
    let base = band_plan_with(searched, mem, threads, modality, req.n_runs, req.experiment);
    let plan = match modality {
        Modality::DiaPasef4d => in_one_piece(base, req.mode == "library"),
        Modality::ZtScan => in_one_piece_ztscan(base, req.mode == "library"),
        Modality::Standard3d => base,
    };
    Space {
        precursors,
        peptides,
        exact,
        searched_precursors: searched,
        machine: m,
        plan,
        reason,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LibCacheKey {
    path: PathBuf,
    file_len: u64,
    modified_ns: Option<u128>,
    engine: PathBuf,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FastaCacheKey {
    path: PathBuf,
    file_len: u64,
    modified_ns: Option<u128>,
    enzyme: String,
    cleavage_rule: Option<String>,
    missed_cleavages: usize,
    semi_specific: bool,
    min_len: usize,
    max_len: usize,
    min_charge: usize,
    max_charge: usize,
    max_variable_mods: usize,
    n_term_any: u32,
    n_term_protein: u32,
    residue_alts: Vec<(u8, u32)>,
    precursor_mz_min_bits: Option<u64>,
    precursor_mz_max_bits: Option<u64>,
}

type LruCache<K, V> = OnceLock<Mutex<VecDeque<(K, V)>>>;

static FASTA_CACHE: LruCache<FastaCacheKey, (u64, u64)> = OnceLock::new();
static LIB_CACHE: LruCache<LibCacheKey, u64> = OnceLock::new();

fn lru_get<K: PartialEq, V: Clone>(cache: &'static LruCache<K, V>, key: &K) -> Option<V> {
    let mut guard = cache
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let pos = guard.iter().position(|(k, _)| k == key)?;
    let entry = guard.remove(pos)?;
    let val = entry.1.clone();
    guard.push_back(entry);
    Some(val)
}

fn lru_put<K: PartialEq, V>(cache: &'static LruCache<K, V>, key: K, val: V) {
    let mut guard = cache
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
        guard.remove(pos);
    }
    while guard.len() >= CACHE_CAP {
        guard.pop_front();
    }
    guard.push_back((key, val));
}

fn file_stamp(path: &Path) -> Option<(u64, Option<u128>)> {
    let meta = std::fs::metadata(path).ok()?;
    let modified_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos());
    Some((meta.len(), modified_ns))
}

fn norm_f64_bits(v: Option<f64>) -> Option<u64> {
    v.map(|x| {
        if x.is_nan() {
            f64::NAN.to_bits()
        } else if x == 0.0 {
            0.0f64.to_bits()
        } else {
            x.to_bits()
        }
    })
}

/// Rows of a library precursor table, from the engine's footer-only `inspect`.
fn library_rows(engine: &Path, table: &str) -> Result<u64, String> {
    let cache_key = file_stamp(Path::new(table)).map(|(file_len, modified_ns)| LibCacheKey {
        path: std::fs::canonicalize(table).unwrap_or_else(|_| PathBuf::from(table)),
        file_len,
        modified_ns,
        engine: engine.to_path_buf(),
    });
    if let Some(ref k) = cache_key {
        if let Some(rows) = lru_get(&LIB_CACHE, k) {
            return Ok(rows);
        }
    }
    let mut cmd = crate::engine::command(engine);
    cmd.stdin(Stdio::null());
    cmd.args(["inspect", table]);
    let out = crate::childio::output_within(&mut cmd, LIBRARY_INSPECT_TIMEOUT)
        .ok_or_else(|| "The engine timed out or could not be started.".to_string())?;
    let rows = out
        .lines()
        .find_map(|l| l.strip_prefix("rows: "))
        .and_then(|n| n.trim().parse().ok())
        .ok_or_else(|| "The engine could not read this precursor table.".to_string())?;
    if let Some(k) = cache_key {
        lru_put(&LIB_CACHE, k, rows);
    }
    Ok(rows)
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn hash_peptide(pep: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in pep {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    splitmix64(h)
}

#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        self.0 = h;
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

type IdSet = HashSet<u64, BuildHasherDefault<IdentityHasher>>;

struct BloomFilter {
    words: Vec<u64>,
    mask: u64,
}

impl BloomFilter {
    fn new(bits_log2: u32) -> Self {
        let bits = 1usize << bits_log2;
        Self {
            words: vec![0u64; bits / 64],
            mask: (bits as u64) - 1,
        }
    }

    fn positions(&self, hash: u64) -> [usize; 3] {
        let h1 = hash;
        let h2 = splitmix64(hash.rotate_left(31) ^ 0x517c_c1b7_2722_0a95);
        [
            (h1 & self.mask) as usize,
            (h1.wrapping_add(h2) & self.mask) as usize,
            (h1.wrapping_add(h2.wrapping_mul(2)) & self.mask) as usize,
        ]
    }

    fn insert(&mut self, hash: u64) {
        for p in self.positions(hash) {
            self.words[p >> 6] |= 1u64 << (p & 63);
        }
    }

    /// Returns `true` if already probably present; otherwise inserts and returns `false`.
    fn check_and_insert(&mut self, hash: u64) -> bool {
        let mut all_set = true;
        for p in self.positions(hash) {
            let word = &mut self.words[p >> 6];
            let bit = 1u64 << (p & 63);
            if (*word & bit) == 0 {
                all_set = false;
                *word |= bit;
            }
        }
        all_set
    }
}

enum PeptideDedup {
    Exact(IdSet),
    Bloom(BloomFilter),
}

impl PeptideDedup {
    fn new() -> Self {
        Self::Exact(IdSet::default())
    }

    /// Returns `true` if `hash` is newly inserted, `false` if already seen.
    fn insert(&mut self, hash: u64, exact_limit: usize, bloom_log2: u32) -> bool {
        match self {
            Self::Exact(set) => {
                if !set.insert(hash) {
                    return false;
                }
                if set.len() >= exact_limit {
                    let mut bloom = BloomFilter::new(bloom_log2);
                    // Take and drop the exact set immediately after migrating its hashes.
                    let old = std::mem::take(set);
                    for h in old {
                        bloom.insert(h);
                    }
                    *self = Self::Bloom(bloom);
                }
                true
            }
            Self::Bloom(bloom) => !bloom.check_and_insert(hash),
        }
    }
}

fn mod_alternatives(variable: &[ModChoice]) -> ([u32; 256], u32, u32) {
    let mut alternatives = [0u32; 256];
    let (mut n_term_any, mut n_term_protein) = (0u32, 0u32);
    for m in variable {
        match m.position.as_str() {
            "peptide_n_term" => n_term_any += 1,
            "protein_n_term" => n_term_protein += 1,
            _ => {
                let r = m.residue.to_ascii_uppercase();
                if r.is_ascii_uppercase() {
                    alternatives[r as usize] += 1;
                }
            }
        }
    }
    (alternatives, n_term_any, n_term_protein)
}

fn fasta_cache_key(
    path: &Path,
    req: &SpaceRequest,
    alternatives: &[u32; 256],
    n_term_any: u32,
    n_term_protein: u32,
) -> Option<FastaCacheKey> {
    let (file_len, modified_ns) = file_stamp(path)?;
    let mut residue_alts = Vec::new();
    for (aa, &count) in alternatives.iter().enumerate() {
        if count > 0 {
            residue_alts.push((aa as u8, count));
        }
    }
    Some(FastaCacheKey {
        path: std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()),
        file_len,
        modified_ns,
        enzyme: req.enzyme.clone(),
        cleavage_rule: req.cleavage_rule.clone(),
        missed_cleavages: req.missed_cleavages,
        semi_specific: req.semi_specific,
        min_len: req.min_len,
        max_len: req.max_len,
        min_charge: req.min_charge,
        max_charge: req.max_charge,
        max_variable_mods: req.max_variable_mods,
        n_term_any,
        n_term_protein,
        residue_alts,
        precursor_mz_min_bits: norm_f64_bits(req.precursor_mz_min),
        precursor_mz_max_bits: norm_f64_bits(req.precursor_mz_max),
    })
}

/// Distinct target peptides and library precursors (targets plus their decoys) a FASTA
/// gives under the Search tab's digest and modification settings.
///
/// Mirrors the native digest closely enough for sizing, not exactly: the chosen cleavage
/// rule (Trypsin/P by default) with the configured missed cleavages, or every window of the
/// length range under a non-specific rule; N-terminal methionine excision (the default),
/// every charge in range, and one paired decoy per target peptidoform. Each distinct
/// peptide's modified forms are counted exactly: with `a_i` variable alternatives at site
/// `i`, the forms with at most `k` modified sites are the elementary symmetric polynomials
/// `e_0..e_k` of the `a_i`, summed.
pub fn fasta_space(path: &Path, req: &SpaceRequest) -> Result<(u64, u64), String> {
    fasta_space_with_cancel(path, req, None)
}

fn fasta_space_with_cancel(
    path: &Path,
    req: &SpaceRequest,
    gen: Option<u64>,
) -> Result<(u64, u64), String> {
    fasta_space_with_limits(path, req, gen, EXACT_DEDUP_LIMIT, BLOOM_BITS_LOG2)
}

fn fasta_space_with_limits(
    path: &Path,
    req: &SpaceRequest,
    gen: Option<u64>,
    exact_limit: usize,
    bloom_log2: u32,
) -> Result<(u64, u64), String> {
    let rule = crate::enzymes::Rule::parse(&crate::enzymes::resolve(
        &req.enzyme,
        req.cleavage_rule.as_deref(),
    )?)?;
    let (alternatives, n_term_any, n_term_protein) = mod_alternatives(&req.variable);
    let cache_key = if exact_limit == EXACT_DEDUP_LIMIT && bloom_log2 == BLOOM_BITS_LOG2 {
        fasta_cache_key(path, req, &alternatives, n_term_any, n_term_protein)
    } else {
        None
    };
    if let Some(ref k) = cache_key {
        if let Some(hit) = lru_get(&FASTA_CACHE, k) {
            return Ok(hit);
        }
    }
    if is_cancelled(gen) {
        return Err("Estimate superseded.".to_string());
    }
    let file = File::open(path).map_err(|e| format!("could not read the FASTA: {e}"))?;
    let mut reader = BufReader::with_capacity(FASTA_READ_BUF_BYTES, file);
    let mut line_buf: Vec<u8> = Vec::with_capacity(256);
    let mut seq_buf: Vec<u8> = Vec::with_capacity(4096);
    let mut digest_scratch = DigestScratch::default();
    let mut form_scratch: Vec<f64> = Vec::new();
    let charges = charge_table(req);
    let mut dedup = PeptideDedup::new();
    // Exact OR over every occurrence for protein N-terminal modifications; stays empty
    // (zero heap allocation) when `n_term_protein == 0`.
    let mut protein_starts = IdSet::default();
    let mut peptides = 0u64;
    let mut forms = 0f64;
    let mut emitted = 0u64;

    let mut process_protein = |seq: &[u8]| -> ControlFlow<()> {
        if is_cancelled(gen) {
            return ControlFlow::Break(());
        }
        digest_with(seq, req, &rule, &mut digest_scratch, &mut |pep, starts| {
            emitted = emitted.wrapping_add(1);
            if emitted & (CANCEL_CHECK_INTERVAL - 1) == 0 && is_cancelled(gen) {
                return ControlFlow::Break(());
            }
            let key = hash_peptide(pep);
            let charge_count = charges.get(pep.len()).copied().unwrap_or(0.0);
            if dedup.insert(key, exact_limit, bloom_log2) {
                peptides += 1;
                if starts && n_term_protein > 0 && protein_starts.len() < PROTEIN_STARTS_LIMIT {
                    protein_starts.insert(key);
                }
                let n_term = n_term_any + if starts { n_term_protein } else { 0 };
                let f = modified_forms_with(
                    pep,
                    &alternatives,
                    req.max_variable_mods,
                    n_term,
                    &mut form_scratch,
                );
                forms += f * charge_count;
            } else if starts
                && n_term_protein > 0
                && protein_starts.len() < PROTEIN_STARTS_LIMIT
                && protein_starts.insert(key)
            {
                let f_start = modified_forms_with(
                    pep,
                    &alternatives,
                    req.max_variable_mods,
                    n_term_any + n_term_protein,
                    &mut form_scratch,
                );
                let f_int = modified_forms_with(
                    pep,
                    &alternatives,
                    req.max_variable_mods,
                    n_term_any,
                    &mut form_scratch,
                );
                forms += (f_start - f_int) * charge_count;
            }
            ControlFlow::Continue(())
        })
    };

    loop {
        line_buf.clear();
        let n = reader
            .read_until(b'\n', &mut line_buf)
            .map_err(|e| format!("could not read the FASTA: {e}"))?;
        if n == 0 {
            if !seq_buf.is_empty() && process_protein(&seq_buf).is_break() {
                return Err("Estimate superseded.".to_string());
            }
            break;
        }
        if line_buf.first() == Some(&b'>') {
            if !seq_buf.is_empty() {
                let flow = process_protein(&seq_buf);
                seq_buf.clear();
                if flow.is_break() {
                    return Err("Estimate superseded.".to_string());
                }
            }
            continue;
        }
        for &b in &line_buf {
            if b.is_ascii_alphabetic() {
                seq_buf.push(b.to_ascii_uppercase());
            }
        }
    }
    // `forms` already counts each form once per charge state the precursor m/z limits
    // keep; two labels (target and paired decoy).
    let result = (peptides, (forms * 2.0).round() as u64);
    if let Some(k) = cache_key {
        lru_put(&FASTA_CACHE, k, result);
    }
    Ok(result)
}

#[derive(Default)]
struct DigestScratch {
    sites: Vec<usize>,
    is_site: Vec<bool>,
}

/// The peptides of one protein under `rule`: the spans between its sites with up to
/// `missed_cleavages` missed cleavages and N-terminal Met excision, or every window of the
/// length range when the rule cuts every bond. Each comes with whether it starts the
/// protein: at position 0, or at 1 after an initiator methionine (the engine's
/// `protein_n_term` flag under the default Met excision).
#[cfg(test)]
fn digest(
    seq: &[u8],
    req: &SpaceRequest,
    rule: &crate::enzymes::Rule,
    emit: &mut impl FnMut(&[u8], bool),
) {
    let mut scratch = DigestScratch::default();
    let _ = digest_with(seq, req, rule, &mut scratch, &mut |pep, starts| {
        emit(pep, starts);
        ControlFlow::Continue(())
    });
}

fn digest_with(
    seq: &[u8],
    req: &SpaceRequest,
    rule: &crate::enzymes::Rule,
    scratch: &mut DigestScratch,
    emit: &mut impl FnMut(&[u8], bool) -> ControlFlow<()>,
) -> ControlFlow<()> {
    if seq.is_empty() || req.max_len < req.min_len {
        return ControlFlow::Continue(());
    }
    let starts_protein = |from: usize| from == 0 || (from == 1 && seq.first() == Some(&b'M'));
    if rule.is_non_specific() {
        for start in 0..seq.len() {
            let lo = start.saturating_add(req.min_len);
            let hi = start.saturating_add(req.max_len).min(seq.len());
            if lo <= hi {
                for end in lo..=hi {
                    emit(&seq[start..end], starts_protein(start))?;
                }
            }
        }
        return ControlFlow::Continue(());
    }
    scratch.sites.clear();
    scratch.sites.push(0);
    for i in 1..seq.len() {
        if rule.cuts(seq[i - 1], seq[i]) {
            scratch.sites.push(i);
        }
    }
    if *scratch.sites.last().unwrap() != seq.len() {
        scratch.sites.push(seq.len());
    }
    if req.semi_specific {
        return digest_semi_with(seq, req, scratch, emit);
    }
    let sites = &scratch.sites;
    let num_starts = sites.len().saturating_sub(1);
    for s in 0..num_starts {
        let from = sites[s];
        let max_end = sites
            .len()
            .min(s.saturating_add(2).saturating_add(req.missed_cleavages));
        for &to in &sites[(s + 1)..max_end] {
            let len = to - from;
            if len >= req.min_len && len <= req.max_len {
                emit(&seq[from..to], starts_protein(from))?;
            }
        }
    }
    if seq.first() == Some(&b'M') && sites.len() > 1 && sites[1] > 1 {
        // The Met-excised forms of the N-terminal peptides start at residue 1.
        let max_end = sites.len().min(req.missed_cleavages.saturating_add(2));
        for &to in &sites[1..max_end] {
            let len = to - 1;
            if len >= req.min_len && len <= req.max_len {
                emit(&seq[1..to], true)?;
            }
        }
    }
    ControlFlow::Continue(())
}

/// The engine's semi-specific digest (`digest_semi` in its `stages/digest.rs`): every span of
/// the length range with at most `missed_cleavages` sites inside that starts at a site (or at
/// residue 1 after an initiator methionine) or ends at one; each span once.
fn digest_semi_with(
    seq: &[u8],
    req: &SpaceRequest,
    scratch: &mut DigestScratch,
    emit: &mut impl FnMut(&[u8], bool) -> ControlFlow<()>,
) -> ControlFlow<()> {
    let n = seq.len();
    scratch.is_site.clear();
    scratch.is_site.resize(n + 1, false);
    for &s in &scratch.sites {
        scratch.is_site[s] = true;
    }
    let met_exc = n > 1 && seq[0] == b'M';
    let is_n_spec = |i: usize| scratch.is_site[i] || (met_exc && i == 1);
    let starts_protein = |from: usize| from == 0 || (from == 1 && seq[0] == b'M');
    for start in 0..n {
        if !is_n_spec(start) {
            continue;
        }
        let mut missed = 0;
        let max_end = n.min(start.saturating_add(req.max_len));
        for end in (start + 1)..=max_end {
            if end - start >= req.min_len {
                emit(&seq[start..end], starts_protein(start))?;
            }
            missed += scratch.is_site[end] as usize;
            if missed > req.missed_cleavages {
                break;
            }
        }
    }
    for end in 1..=n {
        if !scratch.is_site[end] {
            continue;
        }
        let mut missed = 0;
        let min_start = end.saturating_sub(req.max_len);
        for start in (min_start..end).rev() {
            if end - start >= req.min_len && !is_n_spec(start) {
                emit(&seq[start..end], false)?;
            }
            missed += scratch.is_site[start] as usize;
            if missed > req.missed_cleavages {
                break;
            }
        }
    }
    ControlFlow::Continue(())
}

fn accumulate_sym_poly(e: &mut [f64], pep: &[u8], alternatives: &[u32; 256], n_term: u32) {
    let max_var = e.len() - 1;
    if n_term > 0 {
        let a = n_term as f64;
        for j in (1..=max_var).rev() {
            e[j] += e[j - 1] * a;
        }
    }
    for &aa in pep {
        let alt = alternatives[aa as usize];
        if alt > 0 {
            let a = alt as f64;
            for j in (1..=max_var).rev() {
                e[j] += e[j - 1] * a;
            }
        }
    }
}

/// Zero-allocation elementary symmetric polynomial sum for `max_var < 16`, falling back to
/// the reusable `scratch` vector above that cap.
fn modified_forms_with(
    pep: &[u8],
    alternatives: &[u32; 256],
    max_var: usize,
    n_term: u32,
    scratch: &mut Vec<f64>,
) -> f64 {
    if max_var == 0 {
        return 1.0;
    }
    const STACK_CAP: usize = 16;
    if max_var < STACK_CAP {
        let mut e = [0f64; STACK_CAP];
        e[0] = 1.0;
        let slice = &mut e[..=max_var];
        accumulate_sym_poly(slice, pep, alternatives, n_term);
        slice.iter().sum()
    } else {
        scratch.clear();
        scratch.resize(max_var + 1, 0.0);
        scratch[0] = 1.0;
        accumulate_sym_poly(scratch, pep, alternatives, n_term);
        scratch.iter().sum()
    }
}

/// The modified forms of `pep` with at most `max_var` variable sites; `n_term` is the
/// number of N-terminal alternatives that apply to it, one more site when nonzero.
#[cfg(test)]
fn modified_forms(pep: &[u8], alternatives: &[u32; 256], max_var: usize, n_term: u32) -> f64 {
    let mut scratch = Vec::new();
    modified_forms_with(pep, alternatives, max_var, n_term, &mut scratch)
}

/// Binary GiB budget from physical/cgroup total memory and optional free headroom.
fn effective_budget_gib(total_bytes: u64, available_bytes: Option<u64>) -> (f64, f64) {
    let total_gib = total_bytes as f64 / GIB;
    let total_budget = (0.6 * total_gib).min(total_gib - 6.0);
    let capped = match available_bytes {
        Some(avail) => {
            let avail_gib = avail as f64 / GIB;
            total_budget.min((0.7 * avail_gib).min(avail_gib - 2.0))
        }
        None => total_budget,
    };
    (total_gib, capped.max(1.0))
}

fn band_skew(bands: usize) -> f64 {
    if bands <= 1 {
        1.0
    } else {
        (1.0 + 0.65 * (bands as f64).ln()).min(3.75)
    }
}

fn band_peak_gib(millions: f64, bands: usize) -> f64 {
    let b = bands.max(1) as f64;
    STANDARD_FIXED_GIB + band_skew(bands) * STANDARD_GIB_PER_M * millions / b
}

fn round_half_down(x: f64) -> f64 {
    (x * 2.0).floor() / 2.0
}

fn emit_shard_override(
    overrides: &mut BTreeMap<String, Value>,
    threads: usize,
    budget_gib: f64,
    eff_peak: f64,
) {
    let auto_shards = (threads.min(64) / 8).clamp(1, 8);
    if auto_shards > 1 && (budget_gib <= 24.0 || eff_peak > 0.75 * budget_gib) {
        let max_shards = ((budget_gib * 0.25) / 2.0)
            .floor()
            .clamp(1.0, auto_shards as f64) as usize;
        if max_shards < auto_shards {
            overrides.insert(
                "rt_im_train.deeplc_predict_shards".into(),
                json!(max_shards),
            );
        }
    }
}

/// The proposed plan for `precursors` library precursors on a machine with `memory` bytes.
pub fn band_plan(precursors: Option<u64>, memory: Option<u64>, threads: usize) -> BandPlan {
    let mem = memory.filter(|&b| b > 0).map(|t| HostMemory {
        total_bytes: t,
        available_bytes: t,
        cgroup_limited: false,
    });
    band_plan_with(precursors, mem, threads, Modality::Standard3d, 1, false)
}

fn band_plan_with(
    precursors: Option<u64>,
    memory: Option<HostMemory>,
    threads: usize,
    modality: Modality,
    n_runs: usize,
    experiment: bool,
) -> BandPlan {
    let mem = memory.filter(|h| h.total_bytes > 0);
    let budget = mem.map(|h| {
        let avail = (h.available_bytes < h.total_bytes).then_some(h.available_bytes);
        effective_budget_gib(h.total_bytes, avail)
    });
    let budget_gib = budget.map(|(_, b)| b).unwrap_or(0.0);
    let (Some(p), Some((total, budget_gib))) = (precursors, budget) else {
        return BandPlan {
            bands: 1,
            parallel: 1,
            budget_gb: budget_gib,
            unbanded_gb: None,
            band_gb: None,
            note: if mem.is_none() {
                "The memory of this machine could not be read, so no bands are proposed.".into()
            } else {
                "No search-space size yet, so no bands are proposed.".into()
            },
            overrides: BTreeMap::new(),
        };
    };
    let millions = p as f64 / 1e6;
    let single_run_gib = modality.fixed_gib() + modality.gib_per_million() * millions;
    let is_exp = experiment && n_runs > 1;
    let auto_par = (threads / 16).clamp(1, n_runs.max(1));
    let shared_lib_gib = (SHARED_LIB_GIB_PER_M * millions).min(0.4 * single_run_gib);
    let delta_per_chain = single_run_gib - shared_lib_gib;
    let pooled_gib =
        single_run_gib + (n_runs.saturating_sub(1) as f64) * modality.pooled_per_run_gib();

    let mut overrides = BTreeMap::new();
    let unbanded_safe_par = if is_exp {
        (1..=auto_par)
            .rev()
            .find(|&k| {
                shared_lib_gib + (k as f64) * delta_per_chain * PARALLEL_RUN_SAFETY <= budget_gib
            })
            .unwrap_or(1)
    } else {
        1
    };
    let unbanded_eff_peak = if is_exp {
        (shared_lib_gib + (unbanded_safe_par as f64) * delta_per_chain * PARALLEL_RUN_SAFETY)
            .max(pooled_gib)
    } else {
        single_run_gib
    };

    // Unbanded modalities (4D diaPASEF, ZT Scan) and 3D searches that fit in one piece.
    if modality != Modality::Standard3d || single_run_gib <= budget_gib {
        if is_exp && unbanded_safe_par < auto_par {
            overrides.insert("experiment.parallel_runs".into(), json!(unbanded_safe_par));
        }
        if modality == Modality::Standard3d {
            if unbanded_eff_peak > 0.85 * budget_gib && budget_gib <= 32.0 {
                overrides.insert("extract.windows_in_flight".into(), json!(4));
            }
        } else if unbanded_eff_peak > budget_gib {
            overrides.insert("extract.windows_in_flight".into(), json!(1));
        } else if unbanded_eff_peak > 0.75 * budget_gib {
            overrides.insert("extract.windows_in_flight".into(), json!(2));
        }
        if unbanded_eff_peak > budget_gib {
            overrides.insert("extract.memory_budget_gib".into(), json!("auto"));
        } else if unbanded_eff_peak > 0.70 * budget_gib {
            overrides.insert(
                "extract.memory_budget_gib".into(),
                json!(round_half_down(budget_gib)),
            );
        }
        emit_shard_override(&mut overrides, threads, budget_gib, unbanded_eff_peak);
        let mut note = if single_run_gib <= budget_gib {
            format!(
                "About {single_run_gib:.0} GiB unbanded fits in the {budget_gib:.0} GiB this \
                 {total:.0} GiB machine can give a search, so it is not split."
            )
        } else {
            format!(
                "About {single_run_gib:.0} GiB unbanded exceeds the {budget_gib:.0} GiB this \
                 {total:.0} GiB machine can give a search."
            )
        };
        if is_exp && unbanded_safe_par < auto_par {
            note.push_str(&format!(
                " Multi-run experiment capped at {unbanded_safe_par} concurrent run(s) \
                 (of {auto_par}) to fit the memory budget."
            ));
        }
        return BandPlan {
            bands: 1,
            parallel: 1,
            budget_gb: budget_gib,
            unbanded_gb: Some(single_run_gib),
            band_gb: Some(single_run_gib),
            note,
            overrides,
        };
    }

    // 3D search exceeds budget: splitting requires at least 2 threads.
    if threads <= 1 {
        if is_exp && unbanded_safe_par < auto_par {
            overrides.insert("experiment.parallel_runs".into(), json!(unbanded_safe_par));
        }
        overrides.insert("extract.windows_in_flight".into(), json!(2));
        overrides.insert("extract.memory_budget_gib".into(), json!("auto"));
        emit_shard_override(&mut overrides, threads, budget_gib, unbanded_eff_peak);
        let note = format!(
            "About {single_run_gib:.0} GiB unbanded exceeds the {budget_gib:.0} GiB this \
             {total:.0} GiB machine can give a search, but splitting into bands requires at least \
             2 threads, so it stays in one band."
        );
        return BandPlan {
            bands: 1,
            parallel: 1,
            budget_gb: budget_gib,
            unbanded_gb: Some(single_run_gib),
            band_gb: Some(single_run_gib),
            note,
            overrides,
        };
    }

    // Direct feasibility search over (parallel, bands) with spectral-density skew.
    let by_threads = (threads / MIN_THREADS_PER_BAND)
        .max(1)
        .min(threads.saturating_sub(1).max(1));
    let by_memory = ((budget_gib / MIN_PARALLEL_BAND_BUDGET_GIB).floor() as usize).max(1);
    let max_parallel = by_threads.min(by_memory).min(MAX_AUTO_PARALLEL_BANDS);

    let mut chosen = None;
    for p in (1..=max_parallel).rev() {
        for b in p.max(2)..=MAX_BANDS {
            let peak = band_peak_gib(millions, b);
            if (p as f64) * peak <= budget_gib {
                chosen = Some((b, p, peak));
                break;
            }
        }
        if chosen.is_some() {
            break;
        }
    }
    let (bands, parallel, band_gb) =
        chosen.unwrap_or((MAX_BANDS, 1, band_peak_gib(millions, MAX_BANDS)));

    let eff_peak = if is_exp {
        let safe_par = (budget_gib / ((parallel as f64) * band_gb * PARALLEL_RUN_SAFETY))
            .floor()
            .clamp(1.0, auto_par as f64) as usize;
        if safe_par < auto_par {
            overrides.insert("experiment.parallel_runs".into(), json!(safe_par));
        }
        ((parallel as f64) * band_gb).max(pooled_gib)
    } else {
        (parallel as f64) * band_gb
    };
    if band_gb > budget_gib {
        overrides.insert("extract.windows_in_flight".into(), json!(2));
    }
    if eff_peak > budget_gib {
        overrides.insert("extract.memory_budget_gib".into(), json!("auto"));
    } else {
        overrides.insert(
            "extract.memory_budget_gib".into(),
            json!(round_half_down(budget_gib)),
        );
    }
    emit_shard_override(&mut overrides, threads, budget_gib, eff_peak);

    let mut note = format!(
        "About {single_run_gib:.0} GiB unbanded exceeds the {budget_gib:.0} GiB this {total:.0} \
         GiB machine can give a search: {bands} bands of about {band_gb:.0} GiB each, {parallel} \
         at a time."
    );
    if band_gb > budget_gib {
        note.push_str(
            " Even the smallest useful band may not fit; consider a prescreen before prediction \
             or a smaller search space.",
        );
    }
    BandPlan {
        bands,
        parallel,
        budget_gb: budget_gib,
        unbanded_gb: Some(single_run_gib),
        band_gb: Some(band_gb),
        note,
        overrides,
    }
}

fn one_piece_plan(mut plan: BandPlan, why: &str, library: bool) -> BandPlan {
    let smaller = if library {
        "a smaller library (built with fewer variable modifications, missed cleavages or \
         charges)"
    } else {
        "a smaller search space (fewer variable modifications, missed cleavages or charges)"
    };
    let already_auto = plan
        .overrides
        .get("extract.memory_budget_gib")
        .and_then(|v| v.as_str())
        == Some("auto");
    let note = match plan.unbanded_gb {
        Some(gb) if gb > plan.budget_gb || already_auto => {
            if gb > plan.budget_gb {
                plan.overrides
                    .insert("extract.windows_in_flight".into(), json!(1));
                plan.overrides
                    .insert("extract.memory_budget_gib".into(), json!("auto"));
            }
            format!(
                "{why} About {gb:.0} GiB estimated, more than the {:.0} GiB this machine can give \
                 a search, so it may run out of memory. Setting extract.windows_in_flight to 1 \
                 (Settings) lowers the memory extraction needs without changing the results; \
                 {smaller} or a machine with more memory also helps.",
                plan.budget_gb
            )
        }
        Some(gb) => {
            if gb > 0.75 * plan.budget_gb {
                plan.overrides
                    .entry("extract.windows_in_flight".into())
                    .or_insert_with(|| json!(2));
            }
            if gb > 0.70 * plan.budget_gb {
                plan.overrides
                    .entry("extract.memory_budget_gib".into())
                    .or_insert_with(|| json!(round_half_down(plan.budget_gb)));
            }
            format!(
                "{why} About {gb:.0} GiB estimated, within the {:.0} GiB this machine can give a \
                 search.",
                plan.budget_gb
            )
        }
        None => format!("{why} {}", plan.note),
    };
    BandPlan {
        bands: 1,
        parallel: 1,
        band_gb: plan.unbanded_gb,
        note,
        ..plan
    }
}

/// The plan for diaPASEF input: one band, whatever the memory.
///
/// The engine refuses window groups on spectra that carry 1/K0
/// (`stages::run::refuse_unsupported_on_4d`): the grouped search pools its bands' seeds and
/// calibrations on m/z only, so the bands would lose the 1/K0 calibration and windows
/// (docs/35_diapasef.md; implementing them is issue #350). The diaPASEF recipe also turns on
/// retrace, which config validation refuses with bands. Splitting is therefore no answer to
/// a search that does not fit, and the note names the lever that is:
/// `extract.windows_in_flight`, a memory setting with identical output.
pub fn in_one_piece(plan: BandPlan, library: bool) -> BandPlan {
    const WHY: &str = "diaPASEF spectra are searched in one piece: the engine does not split \
                       them into bands yet.";
    one_piece_plan(plan, WHY, library)
}

/// The plan for ZT Scan DIA input: one band, whatever the memory.
pub fn in_one_piece_ztscan(plan: BandPlan, library: bool) -> BandPlan {
    const WHY: &str = "ZT Scan analysis calibrates the Q1 sweep of the whole run, so it is \
                       searched in one piece.";
    one_piece_plan(plan, WHY, library)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(variable: &[(&str, char)], max_var: usize) -> SpaceRequest {
        SpaceRequest {
            mode: "fasta".into(),
            fasta: None,
            lib_precursors: None,
            enzyme: default_enzyme(),
            cleavage_rule: None,
            missed_cleavages: 1,
            semi_specific: false,
            min_len: 3,
            max_len: 30,
            min_charge: 2,
            max_charge: 3,
            variable: variable
                .iter()
                .map(|(n, r)| ModChoice {
                    name: n.to_string(),
                    residue: *r,
                    position: String::new(),
                })
                .collect(),
            max_variable_mods: max_var,
            keep_fraction: 1.0,
            threads: None,
            precursor_mz_min: None,
            precursor_mz_max: None,
            diapasef: false,
            ztscan: false,
            n_runs: 1,
            experiment: false,
        }
    }

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mumdia-sizing-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Precursor m/z limits shrink the FASTA estimate by the charge states they exclude:
    /// a 10-residue peptide (about 1,129 Da) sits near 565 at 2+ and 377 at 3+, so a limit
    /// at 400 keeps the 2+ only, and no limit keeps both.
    #[test]
    fn the_precursor_mz_limits_shrink_the_estimate() {
        let mut r = req(&[], 1);
        assert_eq!(charges_in_range(10, &r), 2.0);
        r.precursor_mz_min = Some(400.0);
        assert_eq!(charges_in_range(10, &r), 1.0);
        r.precursor_mz_max = Some(500.0);
        assert_eq!(charges_in_range(10, &r), 0.0);
        let dir = temp_dir("mz");
        let f = dir.join("t.fasta");
        std::fs::write(&f, b">a\nPEPTIDEPEK\n").unwrap();
        let mut r = req(&[], 1);
        r.min_len = 7;
        let (_, all) = fasta_space(&f, &r).unwrap();
        assert_eq!(all, 4);
        r.precursor_mz_min = Some(400.0);
        let (_, kept) = fasta_space(&f, &r).unwrap();
        assert_eq!(kept, 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn modified_forms_are_the_elementary_symmetric_sums() {
        let mut alt = [0u32; 256];
        alt[b'S' as usize] = 1;
        alt[b'M' as usize] = 2;
        // Sites S, M, S: a = (1, 2, 1). e0 = 1, e1 = 4, e2 = 1*2 + 1*1 + 2*1 = 5, e3 = 2.
        assert_eq!(modified_forms(b"ASMSK", &alt, 0, 0), 1.0);
        assert_eq!(modified_forms(b"ASMSK", &alt, 1, 0), 5.0);
        assert_eq!(modified_forms(b"ASMSK", &alt, 2, 0), 10.0);
        assert_eq!(modified_forms(b"ASMSK", &alt, 3, 0), 12.0);
        // One N-terminal alternative is one more site, counted toward the maximum.
        assert_eq!(modified_forms(b"ASMSK", &alt, 1, 1), 6.0);
        assert_eq!(modified_forms(b"ASMSK", &alt, 2, 1), 15.0);
    }

    /// A protein N-terminal choice adds forms to the peptides that start a protein, the
    /// Met-retained and Met-excised ones, including a peptide first seen inside another
    /// protein.
    #[test]
    fn protein_n_terminal_choices_count_on_protein_starts_only() {
        let dir = temp_dir("nt");
        let f = dir.join("t.fasta");
        // a: MAGGGK | SSSR; b: GGGRSSSR -> GGGR, SSSR (starts b), GGGRSSSR (starts b).
        std::fs::write(&f, ">a\nMAGGGKSSSR\n>b\nSSSRGGGR\n").unwrap();
        let mut r = req(&[], 1);
        r.missed_cleavages = 0;
        let (pep, plain) = fasta_space(&f, &r).unwrap();
        // MAGGGK, AGGGK (excised), SSSR, GGGR: 4 peptides, 4 forms x 2 charges x 2 labels.
        assert_eq!((pep, plain), (4, 16));
        r.variable.push(ModChoice {
            name: "Acetyl".into(),
            residue: '*',
            position: "protein_n_term".into(),
        });
        // MAGGGK, AGGGK and SSSR (internal in a, first in b) gain one form each.
        let (_, acetyl) = fasta_space(&f, &r).unwrap();
        assert_eq!(acetyl, (4 + 3) * 2 * 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_digest_counts_missed_cleavages_lengths_and_met_excision() {
        let mut got: Vec<String> = Vec::new();
        let r = req(&[], 1);
        let rule = crate::enzymes::Rule::parse("K*,R*").unwrap();
        digest(b"MAKPEPRGGK", &r, &rule, &mut |p, _| {
            got.push(String::from_utf8(p.to_vec()).unwrap())
        });
        got.sort();
        // Trypsin/P cuts after K and R, before P as well: MAK | PEPR | GGK.
        assert_eq!(
            got,
            vec!["AK", "AKPEPR", "GGK", "MAK", "MAKPEPR", "PEPR", "PEPRGGK"]
                .into_iter()
                .filter(|p| p.len() >= 3)
                .collect::<Vec<_>>()
        );
    }

    /// Semi-specific: the engine's hand-derived list for ACKDER (sites 0, 3, 6) at no missed
    /// cleavage, every span specific at one end at least.
    #[test]
    fn the_semi_specific_digest_counts_spans_specific_at_one_end() {
        let mut r = req(&[], 1);
        r.semi_specific = true;
        r.missed_cleavages = 0;
        r.min_len = 1;
        let rule = crate::enzymes::Rule::parse("K*,R*").unwrap();
        let mut got: Vec<String> = Vec::new();
        digest(b"ACKDER", &r, &rule, &mut |p, _| {
            got.push(String::from_utf8(p.to_vec()).unwrap())
        });
        got.sort();
        let mut want = vec!["A", "AC", "ACK", "D", "DE", "DER", "K", "CK", "R", "ER"];
        want.sort();
        assert_eq!(got, want);
    }

    /// A non-specific rule counts every window of the length range (de-duplicated across
    /// proteins), and a custom rule is applied.
    #[test]
    fn other_cleavage_rules_are_counted() {
        let dir = temp_dir("ns");
        let f = dir.join("t.fasta");
        std::fs::write(&f, ">a\nACDEFGHIKLMN\n>b\nACDEFGHIKL\n").unwrap();
        let mut r = req(&[], 1);
        r.enzyme = "non_specific".into();
        r.min_len = 10;
        r.max_len = 10;
        // a: ACDEFGHIKL, CDEFGHIKLM, DEFGHIKLMN; b: ACDEFGHIKL again.
        let (pep, prec) = fasta_space(&f, &r).unwrap();
        assert_eq!((pep, prec), (3, 3 * 2 * 2));
        let mut c = req(&[], 0);
        c.enzyme = "custom".into();
        c.cleavage_rule = Some("*D".into());
        c.missed_cleavages = 0;
        // Before D: AC | DEFGHIKLMN (10) and AC | DEFGHIKL (8); length >= 3 keeps those two.
        assert_eq!(fasta_space(&f, &c).unwrap().0, 2);
        c.cleavage_rule = Some("DD D".into());
        assert!(fasta_space(&f, &c).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_prescreen_is_not_counted_on_diapasef_input() {
        let dir = temp_dir("pre");
        let f = dir.join("t.fasta");
        std::fs::write(&f, ">a\nGGGKSSSR\n").unwrap();
        let mut r = req(&[], 1);
        r.fasta = Some(f.to_string_lossy().into_owned());
        r.keep_fraction = 0.5;
        let s = estimate(&r, None);
        let all = s.precursors.unwrap();
        assert_eq!(
            s.searched_precursors,
            Some((all as f64 * 0.5).round() as u64)
        );
        // The engine refuses the prescreen on diaPASEF input: the whole library is searched.
        r.diapasef = true;
        let s = estimate(&r, None);
        assert_eq!(s.searched_precursors, Some(all));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_fasta_estimate_counts_charges_decoys_and_shared_peptides_once() {
        let dir = temp_dir("shared");
        let f = dir.join("t.fasta");
        // The same protein twice: its peptides count once.
        std::fs::write(&f, ">a\nGGGKSSSR\n>b\nGGGK\nSSSR\n").unwrap();
        let (pep, prec) = fasta_space(&f, &req(&[("Phospho", 'S')], 1)).unwrap();
        // GGGK, SSSR, GGGKSSSR; forms 1, 1 + 3, 1 + 3 = 9; x 2 charges x 2 labels.
        assert_eq!(pep, 3);
        assert_eq!(prec, 36);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_library_that_fits_is_not_split() {
        // 10.9M precursors (HYE) on a 128 GB machine (119.2 GiB, budget 71.5 GiB).
        let p = band_plan(Some(10_900_000), Some(128_000_000_000), 32);
        assert_eq!((p.bands, p.parallel), (1, 1));
    }

    #[test]
    fn a_large_library_is_split_to_fit_the_budget() {
        // 203M precursors on 128 GB (119.2 GiB, budget 71.5 GiB): skew-aware model picks
        // 18 bands of ~68.9 GiB each, 1 at a time (parallel bands need >= 64 GiB budget and
        // >= 16 threads per band, so by_memory = 1).
        let p = band_plan(Some(203_000_000), Some(128_000_000_000), 32);
        assert_eq!(p.bands, 18);
        assert_eq!(p.parallel, 1);
        assert!(p.band_gb.unwrap() <= p.budget_gb);
        // On a 1 TB host (931.3 GiB, budget 558.8 GiB) 410 GiB fits unbanded.
        let big = band_plan(Some(203_000_000), Some(1_000_000_000_000), 128);
        assert_eq!((big.bands, big.parallel), (1, 1));
        // On a 512 GB host (476.8 GiB, budget 286.1 GiB) with 128 threads, 4 bands of
        // ~68.9 GiB fit concurrently in the budget.
        let mid = band_plan(Some(203_000_000), Some(512_000_000_000), 128);
        assert_eq!((mid.bands, mid.parallel), (18, 4));
        assert!(mid.parallel as f64 * mid.band_gb.unwrap() <= mid.budget_gb);
    }

    #[test]
    fn the_bands_in_flight_always_fit_the_budget_and_the_threads() {
        for gb in [16u64, 32, 64, 128, 256, 512, 1024] {
            for m in [1u64, 5, 11, 40, 100, 203, 500, 2000] {
                for threads in [2usize, 8, 32, 128] {
                    let p = band_plan(Some(m * 1_000_000), Some(gb * 1_000_000_000), threads);
                    let band = p.band_gb.unwrap();
                    assert!(p.bands >= 1 && p.bands <= MAX_BANDS, "{p:?}");
                    assert!(p.parallel >= 1 && p.parallel <= p.bands, "{p:?}");
                    assert!(p.parallel < threads, "{p:?}");
                    if p.parallel > 1 {
                        assert!(p.parallel as f64 * band <= p.budget_gb, "{p:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn diapasef_input_is_planned_in_one_piece_whatever_the_memory() {
        // 60M precursors on a 68 GB host (63.3 GiB, budget 38.0 GiB): skew-aware 3D splits
        // into 9 bands, 1 at a time. diaPASEF stays in one piece with actionable overrides.
        let split = band_plan(Some(60_000_000), Some(68_000_000_000), 24);
        assert_eq!((split.bands, split.parallel), (9, 1));
        let p = in_one_piece(split.clone(), false);
        assert_eq!((p.bands, p.parallel), (1, 1));
        assert_eq!(p.band_gb, split.unbanded_gb);
        assert_eq!(
            (p.budget_gb, p.unbanded_gb),
            (split.budget_gb, split.unbanded_gb)
        );
        assert!(
            p.note
                .starts_with("diaPASEF spectra are searched in one piece"),
            "{}",
            p.note
        );
        assert!(p.note.contains("GiB"), "{}", p.note);
        assert!(p.note.contains("may run out of memory"), "{}", p.note);
        assert!(p.note.contains("a smaller search space"), "{}", p.note);
        assert!(
            p.note.contains("extract.windows_in_flight to 1"),
            "{}",
            p.note
        );
        assert_eq!(
            p.overrides.get("extract.windows_in_flight"),
            Some(&json!(1))
        );
        assert_eq!(
            p.overrides.get("extract.memory_budget_gib"),
            Some(&json!("auto"))
        );
        // Existing library advice names a smaller library.
        let lib = in_one_piece(split.clone(), true);
        assert!(lib.note.contains("a smaller library"), "{}", lib.note);
        assert!(!lib.note.contains("search space"), "{}", lib.note);
        // A search that fits is one band with no warning and no overrides.
        let fits = in_one_piece(
            band_plan(Some(10_900_000), Some(128_000_000_000), 32),
            false,
        );
        assert_eq!((fits.bands, fits.parallel), (1, 1));
        assert!(fits.note.contains("within the"), "{}", fits.note);
        assert!(!fits.note.contains("run out of memory"), "{}", fits.note);
        assert!(!fits.note.contains("windows_in_flight"), "{}", fits.note);
        assert!(fits.overrides.is_empty(), "{:?}", fits.overrides);
        // Without an estimate the reason the plan gave is kept.
        let unknown = in_one_piece(band_plan(Some(60_000_000), None, 24), false);
        assert_eq!(unknown.bands, 1);
        assert!(
            unknown.note.contains("could not be read"),
            "{}",
            unknown.note
        );
    }

    #[test]
    fn a_request_without_the_diapasef_flag_reads_as_not_diapasef() {
        let r: SpaceRequest = serde_json::from_str(r#"{"mode": "fasta"}"#).unwrap();
        assert!(!r.diapasef);
        assert!(!r.ztscan);
        assert_eq!(r.n_runs, 1);
        assert!(!r.experiment);
        let r: SpaceRequest =
            serde_json::from_str(r#"{"mode": "fasta", "diapasef": true}"#).unwrap();
        assert!(r.diapasef);
    }

    #[test]
    fn unknown_memory_proposes_no_bands() {
        let p = band_plan(Some(203_000_000), None, 32);
        assert_eq!(p.bands, 1);
        // Zero memory is treated as unreadable.
        let z = band_plan(Some(203_000_000), Some(0), 32);
        assert_eq!(z.bands, 1);
        assert!(z.note.contains("could not be read"), "{}", z.note);
    }

    #[test]
    fn this_machine_reports_its_memory() {
        let m = total_memory_bytes().expect("memory is readable on every supported OS");
        assert!(m > 1_000_000_000, "{m} bytes");
    }

    #[test]
    fn meminfo_total_is_read_in_bytes() {
        assert_eq!(
            parse_meminfo_total("MemTotal:       16318408 kB\nMemFree: 1 kB\n"),
            Some(16_318_408 * 1024)
        );
    }

    #[test]
    fn linux_cgroup_v2_max_high_and_ancestor_limits_cap_memory() {
        let dir = temp_dir("cg");
        let v2 = dir.join("v2");
        let v1 = dir.join("v1");
        let parent = v2.join("job.slice");
        let child = parent.join("step0");
        std::fs::create_dir_all(&child).unwrap();
        std::fs::create_dir_all(&v1).unwrap();
        // Ancestor sets memory.max = 40 GiB, child sets memory.high = 32 GiB and
        // memory.current = 12 GiB with 4 GiB inactive_file => working set 8 GiB,
        // headroom 24 GiB.
        let gib = 1u64 << 30;
        std::fs::write(parent.join("memory.max"), format!("{}\n", 40 * gib)).unwrap();
        std::fs::write(parent.join("memory.current"), format!("{}\n", 10 * gib)).unwrap();
        std::fs::write(child.join("memory.max"), "max\n").unwrap();
        std::fs::write(child.join("memory.high"), format!("{}\n", 32 * gib)).unwrap();
        std::fs::write(child.join("memory.current"), format!("{}\n", 12 * gib)).unwrap();
        std::fs::write(
            child.join("memory.stat"),
            format!("inactive_file {}\n", 4 * gib),
        )
        .unwrap();
        let meminfo = format!(
            "MemTotal:       {} kB\nMemAvailable:   {} kB\n",
            128 * 1024 * 1024,
            100 * 1024 * 1024
        );
        let h = linux_host_memory_in(&meminfo, Some("0::/job.slice/step0\n"), &v2, &v1).unwrap();
        assert_eq!(h.total_bytes, 32 * gib);
        assert_eq!(h.available_bytes, 24 * gib);
        assert!(h.cgroup_limited);

        // Container namespace fallback: path missing, reads mount root instead.
        std::fs::write(v2.join("memory.max"), format!("{}\n", 20 * gib)).unwrap();
        std::fs::write(v2.join("memory.current"), format!("{}\n", 5 * gib)).unwrap();
        let h_ns = linux_host_memory_in(&meminfo, Some("0::/nonexistent\n"), &v2, &v1).unwrap();
        assert_eq!(h_ns.total_bytes, 20 * gib);
        assert_eq!(h_ns.available_bytes, 15 * gib);
        assert!(h_ns.cgroup_limited);

        // v1 PAGE_COUNTER_MAX is treated as unlimited.
        let v1_mem = v1.join("unlimited");
        std::fs::create_dir_all(&v1_mem).unwrap();
        std::fs::write(
            v1_mem.join("memory.limit_in_bytes"),
            format!("{}\n", 1u64 << 63),
        )
        .unwrap();
        let h_v1 = linux_host_memory_in(&meminfo, Some("5:memory:/unlimited\n"), &v2, &v1).unwrap();
        assert_eq!(h_v1.total_bytes, 128 * gib);
        assert_eq!(h_v1.available_bytes, 100 * gib);
        assert!(!h_v1.cgroup_limited);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn budget_uses_binary_gib_and_available_memory() {
        let gib = 1u64 << 30;
        let (total, b) = effective_budget_gib(128 * gib, None);
        assert!((total - 128.0).abs() < 1e-9);
        assert!((b - 76.8).abs() < 1e-9);
        // Tight free headroom caps below 0.6 * total.
        let (_, b_avail) = effective_budget_gib(128 * gib, Some(20 * gib));
        assert!((b_avail - 14.0).abs() < 1e-9);
        // Very small free headroom floors at 1.0 GiB.
        let (_, b_floor) = effective_budget_gib(128 * gib, Some(2 * gib));
        assert_eq!(b_floor, 1.0);
        // Small host uses total_gib - 6.0 when tighter than 0.6 * total.
        let (_, b_small) = effective_budget_gib(10 * gib, None);
        assert!((b_small - 4.0).abs() < 1e-9);
    }

    #[test]
    fn parallel_bands_activate_on_256_512_gib_and_stay_serial_on_16_128_gib() {
        let gib = 1u64 << 30;
        let p16 = band_plan(Some(203_000_000), Some(16 * gib), 64);
        assert_eq!(p16.parallel, 1, "{p16:?}");
        let p128 = band_plan(Some(203_000_000), Some(128 * gib), 64);
        assert_eq!(p128.parallel, 1, "{p128:?}");
        let p256 = band_plan(Some(203_000_000), Some(256 * gib), 64);
        assert!(p256.parallel >= 2, "{p256:?}");
        assert!(p256.parallel as f64 * p256.band_gb.unwrap() <= p256.budget_gb);
        let p512 = band_plan(Some(203_000_000), Some(512 * gib), 128);
        assert_eq!(p512.parallel, 4, "{p512:?}");
        // Single-threaded host never splits.
        let p1t = band_plan(Some(203_000_000), Some(128 * gib), 1);
        assert_eq!((p1t.bands, p1t.parallel), (1, 1));
        assert!(p1t.note.contains("2 threads"), "{}", p1t.note);
        // Zero threads treated cleanly without panic.
        let p0t = band_plan(Some(203_000_000), Some(128 * gib), 0);
        assert_eq!((p0t.bands, p0t.parallel), (1, 1));
    }

    #[test]
    fn ztscan_plans_in_one_piece_with_higher_peak_and_overrides() {
        let gib = 1u64 << 30;
        let mem = HostMemory {
            total_bytes: 64 * gib,
            available_bytes: 64 * gib,
            cgroup_limited: false,
        };
        let base = band_plan_with(Some(10_000_000), Some(mem), 32, Modality::ZtScan, 1, false);
        let plan = in_one_piece_ztscan(base, false);
        // ZT Scan peak: 10 + 4.2 * 10 = 52 GiB > 38.4 GiB budget.
        assert_eq!((plan.bands, plan.parallel), (1, 1));
        assert!((plan.unbanded_gb.unwrap() - 52.0).abs() < 1e-6);
        assert_eq!(
            plan.overrides.get("extract.windows_in_flight"),
            Some(&json!(1))
        );
        assert_eq!(
            plan.overrides.get("extract.memory_budget_gib"),
            Some(&json!("auto"))
        );
        assert!(plan.note.contains("ZT Scan"), "{}", plan.note);
        assert!(plan.note.contains("GiB"), "{}", plan.note);
    }

    #[test]
    fn diapasef_4d_model_warns_on_64gib_hye_and_fits_128gib() {
        let gib = 1u64 << 30;
        let m64 = HostMemory {
            total_bytes: 64 * gib,
            available_bytes: 64 * gib,
            cgroup_limited: false,
        };
        let m128 = HostMemory {
            total_bytes: 128 * gib,
            available_bytes: 128 * gib,
            cgroup_limited: false,
        };
        // HYE 10.9M: 12 + 3 * 10.9 = 44.7 GiB > 38.4 GiB (64 GiB), <= 76.8 GiB (128 GiB).
        let p64 = in_one_piece(
            band_plan_with(
                Some(10_900_000),
                Some(m64),
                32,
                Modality::DiaPasef4d,
                1,
                false,
            ),
            false,
        );
        assert!(p64.note.contains("may run out of memory"), "{}", p64.note);
        assert_eq!(
            p64.overrides.get("extract.windows_in_flight"),
            Some(&json!(1))
        );
        let p128 = in_one_piece(
            band_plan_with(
                Some(10_900_000),
                Some(m128),
                32,
                Modality::DiaPasef4d,
                1,
                false,
            ),
            false,
        );
        assert!(p128.note.contains("within the"), "{}", p128.note);
        assert!(!p128.overrides.contains_key("extract.windows_in_flight"));
    }

    #[test]
    fn multi_run_experiment_models_shared_library_and_caps_parallel_runs() {
        let gib = 1u64 << 30;
        let mem = HostMemory {
            total_bytes: 128 * gib,
            available_bytes: 128 * gib,
            cgroup_limited: false,
        };
        // 13M precursors: single = 30 GiB, shared = 7.8 GiB, delta = 22.2 GiB.
        // budget = 76.8 GiB, auto_par = 4: 2 runs = 58.86 GiB <= 76.8, 3 runs = 84.39 > 76.8.
        let p = band_plan_with(
            Some(13_000_000),
            Some(mem),
            64,
            Modality::Standard3d,
            4,
            true,
        );
        assert_eq!(p.overrides.get("experiment.parallel_runs"), Some(&json!(2)));
        assert_eq!(
            p.overrides.get("extract.memory_budget_gib"),
            Some(&json!(76.5))
        );
    }

    #[test]
    fn deeplc_predict_shards_bounded_on_tight_hosts_only() {
        let gib = 1u64 << 30;
        let tight = band_plan(Some(1_000_000), Some(16 * gib), 32);
        assert_eq!(
            tight.overrides.get("rt_im_train.deeplc_predict_shards"),
            Some(&json!(1))
        );
        let roomy = band_plan(Some(1_000_000), Some(128 * gib), 64);
        assert!(
            !roomy
                .overrides
                .contains_key("rt_im_train.deeplc_predict_shards"),
            "{:?}",
            roomy.overrides
        );
    }

    #[test]
    fn dedup_bloom_transition_preserves_counts_and_protein_n_term() {
        let dir = temp_dir("bloom");
        let f = dir.join("t.fasta");
        // Five distinct peptides, with AAAAK repeated internally and then at protein N-term.
        std::fs::write(&f, ">a\nBBBBKAAAAKCCCCK\n>b\nAAAAKDDDDK\n>c\nEEEEKEEEEK\n").unwrap();
        let mut r = req(&[], 1);
        r.missed_cleavages = 0;
        r.variable.push(ModChoice {
            name: "Acetyl".into(),
            residue: '*',
            position: "protein_n_term".into(),
        });
        let exact =
            fasta_space_with_limits(&f, &r, None, EXACT_DEDUP_LIMIT, BLOOM_BITS_LOG2).unwrap();
        // Force migration after just 2 peptides into a 2^16-bit Bloom filter.
        let bloomed = fasta_space_with_limits(&f, &r, None, 2, 16).unwrap();
        assert_eq!(exact, bloomed);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn fasta_cache_hits_on_threads_change_and_invalidates_on_mtime_or_digest_change() {
        let dir = temp_dir("cache");
        let f = dir.join("t.fasta");
        std::fs::write(&f, ">a\nGGGKSSSR\n").unwrap();
        let (alts, nt_any, nt_prot) = mod_alternatives(&[]);
        let mut r1 = req(&[], 1);
        r1.threads = Some(4);
        let mut r2 = r1.clone();
        r2.threads = Some(32);
        r2.keep_fraction = 0.25;
        r2.diapasef = true;
        r2.ztscan = true;
        r2.n_runs = 8;
        r2.experiment = true;
        let k1 = fasta_cache_key(&f, &r1, &alts, nt_any, nt_prot).unwrap();
        let k2 = fasta_cache_key(&f, &r2, &alts, nt_any, nt_prot).unwrap();
        assert_eq!(k1, k2);
        let res1 = fasta_space(&f, &r1).unwrap();
        assert_eq!(lru_get(&FASTA_CACHE, &k2), Some(res1));

        // Changing digest parameters invalidates the key.
        let mut r3 = r1.clone();
        r3.missed_cleavages = 2;
        let k3 = fasta_cache_key(&f, &r3, &alts, nt_any, nt_prot).unwrap();
        assert_ne!(k1, k3);

        // Bumping file mtime invalidates the key.
        let file = File::options().write(true).open(&f).unwrap();
        let bumped = file.metadata().unwrap().modified().unwrap() + Duration::from_secs(2);
        file.set_modified(bumped).unwrap();
        drop(file);
        let k4 = fasta_cache_key(&f, &r1, &alts, nt_any, nt_prot).unwrap();
        assert_ne!(k1, k4);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn fasta_scan_aborts_promptly_on_generation_change() {
        let dir = temp_dir("cancel");
        let f = dir.join("t.fasta");
        std::fs::write(&f, ">a\nGGGKSSSR\n").unwrap();
        let stale = next_estimate_generation();
        let _newer = next_estimate_generation();
        let err = fasta_space_with_cancel(&f, &req(&[], 1), Some(stale)).unwrap_err();
        assert!(err.contains("superseded"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn modified_forms_handles_max_var_above_stack_cap() {
        let mut alt = [0u32; 256];
        alt[b'S' as usize] = 1;
        // 20 modifiable sites, max_var = 18 > STACK_CAP (16): 2^20 - C(20,19) - C(20,20).
        let pep = [b'S'; 20];
        let want = ((1u64 << 20) - 20 - 1) as f64;
        assert_eq!(modified_forms(&pep, &alt, 18, 0), want);
    }

    #[test]
    fn inverted_charge_or_length_ranges_return_zero_without_panic() {
        let dir = temp_dir("inv");
        let f = dir.join("t.fasta");
        std::fs::write(&f, ">a\nGGGKSSSR\n").unwrap();
        let mut r_len = req(&[], 1);
        r_len.min_len = 20;
        r_len.max_len = 5;
        assert_eq!(fasta_space(&f, &r_len).unwrap(), (0, 0));

        let mut r_z = req(&[], 1);
        r_z.min_charge = 4;
        r_z.max_charge = 2;
        assert_eq!(charges_in_range(10, &r_z), 0.0);
        assert_eq!(fasta_space(&f, &r_z).unwrap().1, 0);

        let mut r_z0 = req(&[], 1);
        r_z0.min_charge = 0;
        r_z0.max_charge = 0;
        assert_eq!(charges_in_range(10, &r_z0), 0.0);
        assert_eq!(fasta_space(&f, &r_z0).unwrap().1, 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Against a real FASTA and the engine's own tables for it: set `MUMDIA_SIZING_FASTA`
    /// and run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn estimate_a_real_fasta() {
        let Ok(f) = std::env::var("MUMDIA_SIZING_FASTA") else {
            return;
        };
        let mut r = req(&[("Oxidation", 'M')], 1);
        r.missed_cleavages = 2;
        r.min_len = 5;
        r.max_len = 50;
        for semi in [false, true] {
            r.semi_specific = semi;
            let t = std::time::Instant::now();
            let (pep, prec) = fasta_space(Path::new(&f), &r).unwrap();
            println!(
                "semi {semi}: peptides {pep} precursors {prec} in {:?}",
                t.elapsed()
            );
        }
    }
}
