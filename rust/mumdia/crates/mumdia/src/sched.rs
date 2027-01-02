//! Bounded concurrency for the orchestrators: vendor conversions and per-run chains.
//!
//! Two things run several at once under `run` and `run-experiment` and must keep the
//! serial loop's results: converting vendor inputs to mzML (`convert.parallel_conversions`)
//! and the per-run search chains under `experiment.parallel_runs = "auto"`. Both go
//! through [`map_bounded`], which keeps item order and reports the first failure in item
//! order. [`RunConcurrency`] is the per-run plan: how many chains at once and how wide
//! each chain's own thread pool is.

use std::path::Path;

use anyhow::{bail, Context, Result};
use tracing::{info, warn};

/// The stack reserved for each thread that runs an orchestrator step concurrently: the
/// workers of [`map_bounded`] and of the per-run pools of [`RunConcurrency::map_pooled`].
///
/// The default 2 MiB is what the explicit `parallel_runs` path has always run its chains
/// on (rayon's global pool), but the orchestrators' frames are large without optimisation,
/// which is why `main` runs the CLI on a 256 MiB thread (docs/30 R9). 64 MiB is generous
/// for a debug build and costs nothing in a release one: only touched pages are committed.
pub const WORKER_STACK_BYTES: usize = 64 << 20;

/// Per-run chains this process runs at once ([`chains_in_flight`]).
static CHAINS_IN_FLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

/// How many per-run chains this process runs at once, as the orchestrator last declared it
/// ([`ChainsInFlight::declare`]); 1 outside `run-experiment`. An `"auto"`
/// `extract.memory_budget_gib` takes this share of the process's memory.
pub fn chains_in_flight() -> usize {
    CHAINS_IN_FLIGHT
        .load(std::sync::atomic::Ordering::Relaxed)
        .max(1)
}

/// Declares the chains in flight until dropped, then restores the previous count.
pub struct ChainsInFlight(usize);

impl ChainsInFlight {
    pub fn declare(n: usize) -> Self {
        Self(CHAINS_IN_FLIGHT.swap(n.max(1), std::sync::atomic::Ordering::Relaxed))
    }
}

impl Drop for ChainsInFlight {
    fn drop(&mut self) {
        CHAINS_IN_FLIGHT.store(self.0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Sets `failed` when dropped during a panic, so a panicking item stops the other workers
/// from claiming more items just as a returned error does.
struct SetOnPanic<'a>(&'a std::sync::atomic::AtomicBool);

impl Drop for SetOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

/// Apply `f` to every item on at most `limit` threads, returning the results in item
/// order, or the error of the lowest-index item that failed.
///
/// Once any item has failed or panicked no further item is started; a panic is re-raised
/// after the items already running have finished. With `limit <= 1` this is the plain
/// serial loop, on the calling thread.
pub fn map_bounded<T, R, F>(items: &[T], limit: usize, f: F) -> Result<Vec<R>>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> Result<R> + Sync,
{
    if limit <= 1 || items.len() <= 1 {
        return items.iter().map(&f).collect();
    }
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let slots: Vec<Mutex<Option<Result<R>>>> = items.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for w in 0..limit.min(items.len()) {
            std::thread::Builder::new()
                .name(format!("mumdia-bounded-{w}"))
                .stack_size(WORKER_STACK_BYTES)
                .spawn_scoped(scope, || loop {
                    if failed.load(Ordering::SeqCst) {
                        return;
                    }
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    let Some(item) = items.get(i) else {
                        return;
                    };
                    let guard = SetOnPanic(&failed);
                    let r = f(item);
                    drop(guard);
                    if r.is_err() {
                        failed.store(true, Ordering::SeqCst);
                    }
                    *slots[i].lock().unwrap_or_else(|p| p.into_inner()) = Some(r);
                })
                // `scope.spawn` panics on this failure too; the named builder only adds the
                // stack size.
                .expect("spawning a worker thread");
        }
    });
    // Items are claimed in index order, so the started items are a prefix of the list
    // and every failure lies inside it: walking the slots in order meets the
    // lowest-index error before it can meet a slot that was never started.
    let mut out = Vec::with_capacity(items.len());
    for (i, slot) in slots.into_iter().enumerate() {
        match slot.into_inner().unwrap_or_else(|p| p.into_inner()) {
            Some(r) => out.push(r?),
            None => bail!("internal: item {i} was never run and no earlier one failed"),
        }
    }
    Ok(out)
}

/// The fewest threads a concurrent per-run chain is given under `parallel_runs = "auto"`.
///
/// One run per this many threads of the budget: a chain's stages are parallel, and a
/// share much narrower than this turns a many-core host's concurrency into long serial
/// stages. The figure is the perf survey's (2026-09-25, O2), not a measured optimum.
pub const AUTO_THREADS_PER_RUN: usize = 16;

/// The share of the memory the process can count on that concurrent chains may fill,
/// under `parallel_runs = "auto"` with a memory reading.
pub const AUTO_MEMORY_FRACTION: f64 = 0.7;

/// How the per-run chains of `run-experiment` share the machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunConcurrency {
    /// Chains at once.
    pub par: usize,
    /// `Some(width)` under `"auto"`: each chain runs in a rayon pool of its own, this many
    /// threads wide, and the chains are pulled from a queue with no chunk barrier.
    /// `None` for an explicit count: chunks of `par` on the engine's one pool, as before.
    pub pool_threads: Option<usize>,
}

impl RunConcurrency {
    /// The plan for `setting` (`experiment.parallel_runs`, `0` for `"auto"`), `runs`
    /// chains and a budget of `threads`.
    pub fn resolve(setting: usize, runs: usize, threads: usize) -> Self {
        if setting > 0 {
            return Self {
                par: setting,
                pool_threads: None,
            };
        }
        let threads = threads.max(1);
        let par = (threads / AUTO_THREADS_PER_RUN).clamp(1, runs.max(1));
        Self {
            par,
            pool_threads: Some((threads / par).max(1)),
        }
    }

    /// Whether this is the automatic plan.
    pub fn is_auto(&self) -> bool {
        self.pool_threads.is_some()
    }

    /// Lower an automatic plan to at most `limit` chains at once, widening each chain's
    /// pool to the threads that frees. An explicit plan is never changed.
    pub fn bounded(self, limit: usize, threads: usize) -> Self {
        if !self.is_auto() || limit >= self.par {
            return self;
        }
        let par = limit.max(1);
        Self {
            par,
            pool_threads: Some((threads.max(1) / par).max(1)),
        }
    }

    /// Clamp `par` to `items_len` and widen `pool_threads` proportionally so small or tail
    /// waves do not leave allocated CPU budget idle. Preserves `total = par * width`.
    pub fn effective_for(self, items_len: usize) -> Self {
        if items_len == 0 {
            return self;
        }
        let Some(w) = self.pool_threads else {
            return Self {
                par: self.par.min(items_len).max(1),
                pool_threads: None,
            };
        };
        let eff_par = self.par.min(items_len).max(1);
        if eff_par == self.par {
            return self;
        }
        let total = self.par.max(1).saturating_mul(w.max(1));
        Self {
            par: eff_par,
            pool_threads: Some((total / eff_par).max(1)),
        }
    }

    /// Build a per-slot pooled plan for explicit `experiment.parallel_runs = N` (`N >= 1`).
    /// Avoids chunk barriers, global-pool oversubscription in `extract.rs`, and Torch thread
    /// oversubscription in `sidecar.rs` (`EI-24.4`).
    pub fn explicit_pooled(par: usize, items_len: usize, threads_budget: usize) -> Self {
        let eff_par = par.max(1).min(items_len.max(1));
        let width = (threads_budget.max(1) / eff_par).max(1);
        Self {
            par: eff_par,
            pool_threads: Some(width),
        }
    }

    /// Run `f` for every item under this plan and return the results in item order, or
    /// the first failure in item order.
    ///
    /// Each item runs inside a rayon pool of `pool_threads`, so
    /// `rayon::current_num_threads()` inside it is the chain's share, and a chain starts
    /// as soon as a slot is free. One chain at a time whose share is the calling pool's
    /// whole width needs no pool of its own: it runs on the calling thread, exactly as the
    /// explicit `parallel_runs = 1` loop does.
    pub fn map_pooled<T, R, F>(&self, items: &[T], f: F) -> Result<Vec<R>>
    where
        T: Sync,
        R: Send,
        F: Fn(&T) -> Result<R> + Sync,
    {
        PoolBank::new().map_pooled(*self, items, f)
    }
}

/// Reusable bank of per-run Rayon thread pools shared across all phases of one
/// `run-experiment` invocation, eliminating repeated thread-stack and mimalloc arena churn.
#[derive(Default)]
pub struct PoolBank {
    idle: std::sync::Mutex<Vec<(usize, rayon::ThreadPool)>>,
}

struct PoolSlot<'a> {
    bank: &'a PoolBank,
    width: usize,
    pool: Option<rayon::ThreadPool>,
}

impl Drop for PoolSlot<'_> {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            if let Some(pool) = self.pool.take() {
                self.bank
                    .idle
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push((self.width, pool));
            }
        }
    }
}

impl PoolBank {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn map_pooled<T, R, F>(&self, plan: RunConcurrency, items: &[T], f: F) -> Result<Vec<R>>
    where
        T: Sync,
        R: Send,
        F: Fn(&T) -> Result<R> + Sync,
    {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let eff = plan.effective_for(items.len());
        let calling_width = rayon::current_num_threads();
        let width = eff.pool_threads.unwrap_or(calling_width);
        if eff.par <= 1 && width >= calling_width {
            return map_bounded(items, 1, f);
        }
        let _chains = ChainsInFlight::declare(eff.par);
        // Drop any cached pools of a different width up front before building new ones so peak
        // OS threads and mimalloc arenas never hold two phase widths simultaneously.
        {
            let mut g = self.idle.lock().unwrap_or_else(|e| e.into_inner());
            g.retain(|(w, _)| *w == width);
        }
        map_bounded(items, eff.par, |item| {
            let waiting = {
                let mut g = self.idle.lock().unwrap_or_else(|e| e.into_inner());
                g.iter()
                    .position(|(w, _)| *w == width)
                    .map(|idx| g.swap_remove(idx).1)
            };
            let pool = match waiting {
                Some(pool) => pool,
                None => rayon::ThreadPoolBuilder::new()
                    .num_threads(width)
                    .thread_name(|i| format!("mumdia-run-{i}"))
                    .stack_size(WORKER_STACK_BYTES)
                    .build()
                    .context("building a per-run thread pool")?,
            };
            let slot = PoolSlot {
                bank: self,
                width,
                pool: Some(pool),
            };
            slot.pool
                .as_ref()
                .expect("pool held until drop")
                .install(|| f(item))
        })
    }
}

/// [`RunConcurrency::resolve`] for this host.
///
/// An automatic plan is bounded by memory: the conversions, the seeds and the chains each
/// run their first item alone and size the rest from its peak ([`run_first_alone`]).
/// Without a memory reading ([`host_memory_reading`]: Linux and Windows have one) the
/// thread-sized count would be no bound at all, and two chains of a large library on a
/// desktop can exhaust its memory, so the plan runs one chain at a time and says so. An
/// explicit count is returned as it is.
pub fn resolve_for_host(setting: usize, runs: usize, threads: usize) -> RunConcurrency {
    resolve_with_reading(setting, runs, threads, host_memory_reading().is_some())
}

/// [`resolve_for_host`] with the reading's presence passed in, so the fallback is testable
/// on every platform.
fn resolve_with_reading(
    setting: usize,
    runs: usize,
    threads: usize,
    readable: bool,
) -> RunConcurrency {
    let plan = RunConcurrency::resolve(setting, runs, threads);
    if plan.is_auto() && !readable && plan.par > 1 {
        info!(
            runs,
            threads,
            "parallel_runs = auto: no memory reading on this platform, so one run at a time; \
             give experiment.parallel_runs a number to run runs concurrently"
        );
        return plan.bounded(1, threads);
    }
    plan
}

fn deeplc_manual_thread_cap() -> bool {
    std::env::var("MUMDIA_DEEPLC_THREAD_CAP")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "" | "auto"))
        .unwrap_or(false)
}

/// Pure core of [`auto_overlap_threads_for`], testable on every platform.
fn auto_overlap_threads_with(
    threads: usize,
    physical_cores: Option<usize>,
    manual_cap: bool,
    available_bytes: Option<u64>,
    estimated_overlap_bytes: u64,
) -> usize {
    if manual_cap {
        return 0;
    }
    let spare = match physical_cores {
        Some(cores) if threads > cores => threads - cores,
        _ => return 0,
    };
    if estimated_overlap_bytes > 0 {
        let need = estimated_overlap_bytes.saturating_mul(2);
        match available_bytes {
            Some(avail) if avail >= need => {}
            _ => return 0,
        }
    }
    spare
}

/// The threads `experiment.overlap_front_threads = "auto"` gives the fronts of runs 2..N:
/// the budget beyond the physical cores the process may run on, which the DeepLC worker's
/// default thread cap leaves idle.
///
/// Run 1's DeepLC then asks for `threads - fronts` = the physical cores and is capped at
/// the same number it gets without the overlap (`min(threads, cores)`), so the adapted
/// library does not move. `0` wherever that cannot be guaranteed: the physical cores
/// cannot be read ([`physical_cores`], Linux only), the budget does not exceed them, or
/// `MUMDIA_DEEPLC_THREAD_CAP` sets the worker's cap by hand.
pub fn auto_overlap_threads(threads: usize) -> usize {
    auto_overlap_threads_for(threads, 0)
}

/// Like [`auto_overlap_threads`], but also requires free memory headroom
/// (`memory_reading().available >= 2 * estimated_overlap_bytes`) when
/// `estimated_overlap_bytes > 0`. Returns `0` if headroom is unreadable or below 2x.
pub fn auto_overlap_threads_for(threads: usize, estimated_overlap_bytes: u64) -> usize {
    let manual_cap = deeplc_manual_thread_cap();
    let cores = physical_cores();
    let needs_mem =
        !manual_cap && cores.is_some_and(|c| threads > c) && estimated_overlap_bytes > 0;
    let avail = if needs_mem {
        memory_reading().map(|m| m.available)
    } else {
        None
    };
    let overlap =
        auto_overlap_threads_with(threads, cores, manual_cap, avail, estimated_overlap_bytes);
    if overlap == 0 && needs_mem {
        info!(
            available_bytes = avail.unwrap_or(0),
            required_bytes = estimated_overlap_bytes.saturating_mul(2),
            estimated_overlap_bytes,
            "overlap_front_threads = auto: disabling front overlap because free memory \
             headroom is below 2x the estimated overlap footprint"
        );
    }
    overlap
}

/// The physical cores this process may run on: Linux only, the distinct cores behind the
/// CPUs it is allowed (`Cpus_allowed_list` in `/proc/self/status`, so a container's or a
/// `taskset` mask is respected). `None` elsewhere, or when a CPU has no topology.
///
/// The count the DeepLC worker caps its torch threads at on Linux
/// (`deeplc_finetune.py::physical_cores`), read the same way, so [`auto_overlap_threads`]
/// leaves DeepLC exactly the threads it takes anyway.
pub fn physical_cores() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let allowed = status
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?;
    let cpus = parse_cpu_list(allowed.trim())?;
    physical_cores_in(&cpus, Path::new("/sys/devices/system/cpu"))
}

/// The distinct physical cores behind `cpus` under a sysfs CPU directory: each CPU's
/// `topology/core_cpus_list` (`thread_siblings_list` before Linux 5.5) names the logical
/// CPUs that share its core, so the hyperthreads of one core count once, with the
/// `(physical_package_id, core_id)` pair as the fallback, as in the DeepLC worker.
fn physical_cores_in(cpus: &[usize], sysfs: &Path) -> Option<usize> {
    let mut cores = std::collections::BTreeSet::new();
    for cpu in cpus {
        let topo = sysfs.join(format!("cpu{cpu}")).join("topology");
        let read = |name: &str| std::fs::read_to_string(topo.join(name)).ok();
        let key = match read("core_cpus_list").or_else(|| read("thread_siblings_list")) {
            Some(list) => format!("cpus {}", list.trim()),
            None => format!(
                "pair {}/{}",
                read("physical_package_id")?.trim(),
                read("core_id")?.trim()
            ),
        };
        cores.insert(key);
    }
    (!cores.is_empty()).then_some(cores.len())
}

/// A kernel CPU list (`0-3,8,10-11`) as the CPUs it names; `None` when it is malformed.
fn parse_cpu_list(text: &str) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b): (usize, usize) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
                if b < a {
                    return None;
                }
                out.extend(a..=b);
            }
            None => out.push(part.parse().ok()?),
        }
    }
    Some(out)
}

/// What the process can count on: Linux `/proc` + cgroup, or Windows `winsafe`
/// (`GetProcessMemoryInfo` + `GlobalMemoryStatusEx`), with zero `unsafe` in workspace code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryReading {
    /// The process's resident high-water mark (`VmHWM`), since start or since the last
    /// [`PeakWindow::open`] that could reset it.
    pub peak: u64,
    /// The process's resident memory now (`VmRSS`).
    pub resident: u64,
    /// What the system can still give it: `MemAvailable`, lowered to the headroom of the
    /// process's memory cgroup when that is smaller.
    pub available: u64,
    /// Whether a cgroup limit set `available` (a container or a batch job's allocation).
    pub cgroup_limited: bool,
}

/// Validate raw `(peak, resident, available)` byte counts from a host memory query.
/// A zero resident set or a peak below what is currently resident is rejected.
#[cfg(any(windows, test))]
fn validated_memory_reading(peak: u64, resident: u64, available: u64) -> Option<MemoryReading> {
    if resident == 0 || peak < resident {
        return None;
    }
    Some(MemoryReading {
        peak,
        resident,
        available,
        cgroup_limited: false,
    })
}

/// Native Windows memory reading via `winsafe` (`GetProcessMemoryInfo` +
/// `GlobalMemoryStatusEx`), avoiding a PowerShell subprocess while respecting
/// `[workspace.lints.rust] unsafe_code = "forbid"`.
#[cfg(windows)]
fn windows_memory_reading() -> Option<MemoryReading> {
    let pmc = winsafe::HPROCESS::GetCurrentProcess()
        .GetProcessMemoryInfo()
        .ok()?;
    let mem = winsafe::GlobalMemoryStatusEx().ok()?;
    validated_memory_reading(
        pmc.PeakWorkingSetSize as u64,
        pmc.WorkingSetSize as u64,
        mem.ullAvailPhys,
    )
}

/// The process's memory: on Linux from `/proc/self/status` (`VmHWM`, `VmRSS`),
/// `/proc/meminfo` (`MemAvailable`) and the memory cgroup the process runs in (v2
/// `memory.max`, v1 `memory.limit_in_bytes`); on Windows from `GetProcessMemoryInfo`
/// (`PeakWorkingSetSize`, `WorkingSetSize`) and `GlobalMemoryStatusEx` (`ullAvailPhys`)
/// via `winsafe` (no `unsafe` in workspace code, no subprocess). `None` elsewhere, or when
/// a value is missing.
///
/// The cgroup matters on Linux because `/proc/meminfo` is not namespaced: inside a Docker
/// container or a SLURM or Kubernetes job with a memory limit, `MemAvailable` is the HOST's
/// free memory, and a 64 GB job on a 1 TB node would otherwise be sized as if it had the
/// node.
#[cfg(windows)]
pub fn memory_reading() -> Option<MemoryReading> {
    windows_memory_reading()
}

/// The process's memory: on Linux from `/proc/self/status` (`VmHWM`, `VmRSS`),
/// `/proc/<pid>/smaps_rollup` (`Pss:`, falling back to `VmRSS:`) across the process tree,
/// `/proc/meminfo` (`MemAvailable`) and the memory cgroup the process runs in (v2
/// `memory.max` / `memory.high`, v1 `memory.limit_in_bytes`); on Windows from
/// `GetProcessMemoryInfo` and `GlobalMemoryStatusEx` via `winsafe`. `None` elsewhere, or
/// when a value is missing.
#[cfg(not(windows))]
pub fn memory_reading() -> Option<MemoryReading> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mem_available = kib_field(&meminfo, "MemAvailable:")?;
    let cgroup = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|text| {
            cgroup_headroom_in(
                &text,
                Path::new("/sys/fs/cgroup"),
                Path::new("/sys/fs/cgroup/memory"),
            )
        });
    let (available, cgroup_limited) = match cgroup {
        Some(h) if h < mem_available => (h, true),
        _ => (mem_available, false),
    };
    let self_peak = kib_field(&status, "VmHWM:")?;
    let self_rss = kib_field(&status, "VmRSS:")?;
    let resident = process_tree_resident_in(Path::new("/proc"), std::process::id())
        .filter(|&b| b > 0)
        .unwrap_or(self_rss);
    // Preserve `peak >= resident` invariant when live children push tree RSS above self VmHWM.
    let peak = self_peak.max(resident);
    Some(MemoryReading {
        peak,
        resident,
        available,
        cgroup_limited,
    })
}

/// [`memory_reading`] for the orchestrator's plan of `parallel_runs = "auto"`: Linux and
/// Windows both read in-process without starting a child process; `None` elsewhere (macOS
/// has no safe non-FFI source for a process's resident high-water mark).
///
/// On Windows `peak` is the process's lifetime `PeakWorkingSetSize`, which nothing can
/// reset ([`PeakWindow`]), so it includes what ran before the measured step and errs
/// towards fewer chains.
pub fn host_memory_reading() -> Option<MemoryReading> {
    memory_reading()
}

#[cfg(any(not(windows), test))]
const MAX_PROCESS_TREE_NODES: usize = 4096;

/// Single-process resident bytes under `<proc_root>/<pid>`: prefers `Pss:` from
/// `smaps_rollup` (proportional set size, avoiding double-counting shared libraries
/// like `libtorch.so` across forked Python workers) and falls back to `VmRSS:` from
/// `status`.
#[cfg(any(not(windows), test))]
fn read_proc_resident(pid_dir: &Path) -> Option<u64> {
    std::fs::read_to_string(pid_dir.join("smaps_rollup"))
        .ok()
        .and_then(|t| kib_field(&t, "Pss:"))
        .or_else(|| {
            std::fs::read_to_string(pid_dir.join("status"))
                .ok()
                .and_then(|t| kib_field(&t, "VmRSS:"))
        })
}

/// Full process-tree resident bytes starting at `root_pid` by BFS over
/// `<proc_root>/<pid>/task/*/children`. Walking all `task/*` threads is required
/// because children spawned from rayon/scoped threads appear under that thread's TID.
/// Marks visited on enqueue to break cycles and caps traversal at `MAX_PROCESS_TREE_NODES`;
/// ignores transient TOCTOU read errors on disappearing threads/children.
#[cfg(any(not(windows), test))]
fn process_tree_resident_in(proc_root: &Path, root_pid: u32) -> Option<u64> {
    let mut visited = std::collections::BTreeSet::new();
    let mut queue = std::collections::VecDeque::new();
    visited.insert(root_pid);
    queue.push_back(root_pid);

    let mut total: u64 = 0;
    let mut root_read = false;

    while let Some(pid) = queue.pop_front() {
        let pid_dir = proc_root.join(pid.to_string());
        match read_proc_resident(&pid_dir) {
            Some(bytes) => {
                if pid == root_pid {
                    root_read = true;
                }
                total = total.saturating_add(bytes);
            }
            None if pid == root_pid => return None,
            None => continue, // Child exited mid-walk (TOCTOU).
        }
        if let Ok(tasks) = std::fs::read_dir(pid_dir.join("task")) {
            for entry in tasks.flatten() {
                if let Ok(children) = std::fs::read_to_string(entry.path().join("children")) {
                    for child_pid in children
                        .split_whitespace()
                        .filter_map(|tok| tok.parse::<u32>().ok())
                    {
                        if visited.len() < MAX_PROCESS_TREE_NODES && visited.insert(child_pid) {
                            queue.push_back(child_pid);
                        }
                    }
                }
            }
        }
    }

    root_read.then_some(total)
}

/// A `Name:   123 kB` line of a `/proc` file, in bytes.
#[cfg(any(not(windows), test))]
fn kib_field(text: &str, name: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with(name))?;
    let kib: u64 = line[name.len()..].split_whitespace().next()?.parse().ok()?;
    kib.checked_mul(1024)
}

/// A cgroup memory limit file: `Some(None)` for no limit (v2 `max`, or v1's page-counter
/// maximum, which is how v1 spells "unlimited"), `Some(Some(bytes))` for a limit, `None`
/// when the text is not a limit.
fn cgroup_limit(text: &str) -> Option<Option<u64>> {
    let t = text.trim();
    if t == "max" {
        return Some(None);
    }
    let n: u64 = t.parse().ok()?;
    // v1 reports "unlimited" as PAGE_COUNTER_MAX pages, about 2^63 bytes.
    Some(if n >= 1 << 62 { None } else { Some(n) })
}

/// The `name value` line of a cgroup `memory.stat`.
fn stat_field(text: &str, name: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let mut it = l.split_whitespace();
        if it.next()? != name {
            return None;
        }
        it.next()?.parse().ok()
    })
}

/// One memory cgroup directory along the process's hierarchy path.
struct CgroupDir {
    dir: std::path::PathBuf,
    is_v2: bool,
    usage_file: &'static str,
    inactive_key: &'static str,
}

/// The memory cgroup a process is in and its ancestors, each described as a [`CgroupDir`].
///
/// `proc_cgroup` is the text of `/proc/self/cgroup`; `v2_root` and `v1_root` are where the
/// unified hierarchy and the v1 memory controller are mounted. Ancestors count because a
/// batch system sets the limit on the job and runs the process in a step below it. When the
/// process's own path is not visible (a cgroup namespace shows it as `/`), the mount root is
/// read, which in a container is the container's own cgroup.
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

/// A cgroup directory's memory limit, `None` for no limit or none readable.
fn read_cgroup_limit(dir: &Path, limit_file: &str) -> Option<u64> {
    std::fs::read_to_string(dir.join(limit_file))
        .ok()
        .and_then(|t| cgroup_limit(&t))
        .flatten()
}

/// Effective limit of a cgroup directory: on v2 takes `min(memory.max, memory.high)`
/// whenever either or both are finite (exceeding `memory.high` triggers severe kernel
/// reclaim throttling even when `memory.max` is `"max"` or larger); on v1 reads
/// `memory.limit_in_bytes`.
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

/// The smallest headroom (limit minus working set) of the memory cgroup a process is in and
/// of its ancestors (`memory_cgroup_dirs`), or `None` when none of them has a limit.
///
/// The working set is the usage less the inactive file cache, which the kernel reclaims
/// before it enforces the limit (the figure `docker stats` and the kubelet use); counting
/// that cache as used would call a container that has read a large file full.
pub fn cgroup_headroom_in(proc_cgroup: &str, v2_root: &Path, v1_root: &Path) -> Option<u64> {
    let mut best: Option<u64> = None;
    for cg in memory_cgroup_dirs(proc_cgroup, v2_root, v1_root) {
        let limit = read_cgroup_effective_limit(&cg.dir, cg.is_v2);
        let usage = std::fs::read_to_string(cg.dir.join(cg.usage_file))
            .ok()
            .and_then(|t| t.trim().parse::<u64>().ok());
        if let (Some(limit), Some(usage)) = (limit, usage) {
            let inactive = std::fs::read_to_string(cg.dir.join("memory.stat"))
                .ok()
                .and_then(|t| stat_field(&t, cg.inactive_key))
                .unwrap_or(0);
            let working_set = usage.saturating_sub(inactive);
            let headroom = limit.saturating_sub(working_set);
            best = Some(best.map_or(headroom, |b| b.min(headroom)));
        }
    }
    best
}

/// The smallest memory limit of the cgroup a process is in and of its ancestors
/// (`memory_cgroup_dirs`), or `None` when none of them has one.
fn cgroup_memory_limit_in(proc_cgroup: &str, v2_root: &Path, v1_root: &Path) -> Option<u64> {
    memory_cgroup_dirs(proc_cgroup, v2_root, v1_root)
        .iter()
        .filter_map(|cg| read_cgroup_effective_limit(&cg.dir, cg.is_v2))
        .min()
}

/// This process's [`cgroup_memory_limit_in`]: a container's, or a SLURM or systemd job's
/// (Linux only).
pub(crate) fn cgroup_memory_limit() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    cgroup_memory_limit_in(
        &text,
        Path::new("/sys/fs/cgroup"),
        Path::new("/sys/fs/cgroup/memory"),
    )
}

/// Run-to-run peak variance and allocator-overhead safety multiplier for
/// `experiment.parallel_runs = "auto"`.
pub const SAFETY_FACTOR: f64 = 1.35;

/// How many concurrent chains fit in [`AUTO_MEMORY_FRACTION`] of `reading.available`,
/// reserving one-time `pinned_shared_bytes` (e.g., `extract::SharedLibrary` or
/// `search_seed::SeedLibrary`), applying `safety_factor` (typically [`SAFETY_FACTOR`]) to
/// each chain's incremental peak `per_run_delta_peak`, and capping `par` against
/// `groups_parallel` so `par * groups_parallel.max(1) <= max_concurrent_units`.
///
/// Uses `reading.available` directly (NOT `resident + available`) so clean reclaimable
/// page cache is never double-counted and baseline/pinned resident memory is not treated
/// as free headroom. Never returns below `1` (returns `usize::MAX` only when
/// `peak_bytes == 0` and `budget > pinned_shared_bytes`).
pub fn chains_that_fit_with_shared(
    reading: &MemoryReading,
    peak_bytes: u64,
    pinned_shared_bytes: u64,
    safety_factor: f64,
    groups_parallel: usize,
) -> usize {
    let gp = groups_parallel.max(1);
    let sf = if safety_factor.is_finite() && safety_factor > 0.0 {
        safety_factor.max(1.0)
    } else {
        SAFETY_FACTOR
    };
    let budget = reading.available as f64 * AUTO_MEMORY_FRACTION;
    let remaining = budget - pinned_shared_bytes as f64;
    if remaining <= 0.0 {
        return 1;
    }
    if peak_bytes == 0 {
        return usize::MAX;
    }
    // Remove the one shared copy included in the single-run peak, floored at 10% of
    // `peak_bytes` to prevent near-zero denominator explosions when `pinned ≈ peak`.
    // If `pinned >= peak`, `peak_bytes` cannot contain `pinned` plus a positive delta,
    // so fall back conservatively to `peak_bytes`.
    let per_run_delta_peak = if pinned_shared_bytes < peak_bytes {
        (peak_bytes - pinned_shared_bytes)
            .max(peak_bytes / 10)
            .max(1)
    } else {
        peak_bytes
    };
    let per_unit = per_run_delta_peak as f64 * sf;
    if !per_unit.is_finite() || per_unit <= 0.0 {
        return 1;
    }
    let max_concurrent_units = (remaining / per_unit).floor() as usize;
    (max_concurrent_units / gp).max(1)
}

/// How many chains of `peak` bytes fit at once in [`AUTO_MEMORY_FRACTION`] of `available`
/// with [`SAFETY_FACTOR`] headroom. Never below one.
pub fn chains_that_fit(peak: u64, resident: u64, available: u64) -> usize {
    chains_that_fit_with_shared(
        &MemoryReading {
            peak,
            resident,
            available,
            cgroup_limited: false,
        },
        peak,
        0,
        SAFETY_FACTOR,
        1,
    )
}

/// How much larger than a measured step a whole chain may peak before a plan sized on that
/// step stops fitting: the margin [`fits_unmeasured_part`] demands.
pub const UNMEASURED_MARGIN: u64 = 2;

/// Whether `plan`, sized on a step that left part of a chain out (the RT bootstrap search,
/// which does not retrace), still fits if a whole chain peaks at [`UNMEASURED_MARGIN`] times
/// that step. When it does, the part left out would have to more than double the peak to
/// lower the plan, and measuring a whole chain alone would only cost time.
pub fn fits_unmeasured_part(plan: RunConcurrency, m: MemoryReading) -> bool {
    fits_unmeasured_part_with_shared(plan, m, 0, 1)
}

/// Like [`fits_unmeasured_part`], accounting for one-time `pinned_shared_bytes` and
/// `groups_parallel` concurrency inside each chain.
pub fn fits_unmeasured_part_with_shared(
    plan: RunConcurrency,
    m: MemoryReading,
    pinned_shared_bytes: u64,
    groups_parallel: usize,
) -> bool {
    chains_that_fit_with_shared(
        &m,
        m.peak.saturating_mul(UNMEASURED_MARGIN),
        pinned_shared_bytes,
        SAFETY_FACTOR,
        groups_parallel,
    ) >= plan.par
}

/// The start of a step whose peak memory sizes what runs after it.
///
/// On Linux, opening a window resets the process's resident high-water mark to what it
/// holds now (`/proc/self/clear_refs`, value 5, Linux 4.0 and later), so the `VmHWM` read
/// after the step is that step's peak and not the peak of everything before it: the
/// concurrent conversions, or the seed library of an earlier phase. The reset is
/// process-wide and final: under `parallel_runs = "auto"` a lifetime peak read from the
/// process's resource usage (`/usr/bin/time -v`, a parent's `wait4`) covers only the time
/// since the last window opened, so measure an auto experiment's memory with a sampling
/// profiler such as `bench/mem_profile.py`. When the reset is refused the reading includes
/// the earlier phases, which overstates the step and errs towards fewer chains, and the log
/// says so.
#[derive(Clone, Copy, Debug)]
pub struct PeakWindow {
    reset: bool,
}

impl PeakWindow {
    /// Open a window now.
    pub fn open() -> Self {
        #[cfg(target_os = "linux")]
        let reset = std::fs::write("/proc/self/clear_refs", "5").is_ok();
        #[cfg(not(target_os = "linux"))]
        let reset = false;
        Self { reset }
    }
}

/// Bound an automatic plan by the peak memory of `step`, which ran alone since `window`
/// opened, and log the plan. An explicit plan is returned unchanged.
///
/// The peak counts only this process on Windows (and the process tree on Linux): a
/// sidecar's memory is not in a single-process reading (see
/// [`one_at_a_time_for_sidecars`]). Without a reading ([`host_memory_reading`]) the plan
/// stays the thread-sized one and the log says so.
pub fn bound_by_measured_peak(
    plan: RunConcurrency,
    threads: usize,
    what: &str,
    step: &str,
    window: PeakWindow,
) -> RunConcurrency {
    bound_by_measured_peak_with_shared(plan, threads, what, step, window, 0, 1)
}

/// Like [`bound_by_measured_peak`], accounting for one-time `pinned_shared_bytes` and
/// `groups_parallel` concurrency inside each chain.
pub fn bound_by_measured_peak_with_shared(
    plan: RunConcurrency,
    threads: usize,
    what: &str,
    step: &str,
    window: PeakWindow,
    pinned_shared_bytes: u64,
    groups_parallel: usize,
) -> RunConcurrency {
    if !plan.is_auto() {
        return plan;
    }
    let gp = groups_parallel.max(1);
    match host_memory_reading() {
        Some(m) => {
            let fit =
                chains_that_fit_with_shared(&m, m.peak, pinned_shared_bytes, SAFETY_FACTOR, gp);
            let bounded = plan.bounded(fit, threads);
            let note = if window.reset {
                ""
            } else {
                " (the high-water mark could not be reset, so the peak includes what ran \
                 before it)"
            };
            info!(
                peak_bytes = m.peak,
                resident_bytes = m.resident,
                available_bytes = m.available,
                cgroup_limited = m.cgroup_limited,
                peak_reset = window.reset,
                pinned_shared_bytes,
                groups_parallel = gp,
                safety_factor = SAFETY_FACTOR,
                chains_that_fit = fit,
                parallel_runs = bounded.par,
                pool_threads = bounded.pool_threads.unwrap_or(0),
                "{what}: parallel_runs = auto, sized from the thread budget and the measured \
                 peak of {step}, which ran alone{note}"
            );
            bounded
        }
        None => {
            info!(
                parallel_runs = plan.par,
                pool_threads = plan.pool_threads.unwrap_or(0),
                "{what}: parallel_runs = auto, sized from the thread budget only (no memory \
                 reading on this platform)"
            );
            plan
        }
    }
}

/// Run `items` under `plan`. When the plan is automatic, has more than one slot, there is
/// more than one item and a memory reading exists, the first item runs alone on the
/// calling thread and the rest run under the plan bounded by its peak
/// ([`bound_by_measured_peak`]); otherwise `rest` runs every item under the plan.
///
/// `one` runs a single item; `rest` runs a slice of items under a plan (the caller chooses
/// plain threads or per-run pools). The results are in item order, and a failure of the
/// first item returns before anything else starts, as the serial loop would.
pub fn run_first_alone<T, R>(
    plan: RunConcurrency,
    threads: usize,
    what: &str,
    step: &str,
    items: &[T],
    one: impl FnOnce(&T) -> Result<R>,
    rest: impl FnOnce(RunConcurrency, &[T]) -> Result<Vec<R>>,
) -> Result<Vec<R>> {
    run_first_alone_with_shared(plan, threads, what, step, 0, 1, items, one, rest)
}

/// Like [`run_first_alone`], bounding the remaining items via
/// [`bound_by_measured_peak_with_shared`].
#[allow(clippy::too_many_arguments)]
pub fn run_first_alone_with_shared<T, R>(
    plan: RunConcurrency,
    threads: usize,
    what: &str,
    step: &str,
    pinned_shared_bytes: u64,
    groups_parallel: usize,
    items: &[T],
    one: impl FnOnce(&T) -> Result<R>,
    rest: impl FnOnce(RunConcurrency, &[T]) -> Result<Vec<R>>,
) -> Result<Vec<R>> {
    let measurable = plan.is_auto() && host_memory_reading().is_some();
    first_alone_then(plan, measurable, items, one, rest, |p, window| {
        bound_by_measured_peak_with_shared(
            p,
            threads,
            what,
            step,
            window,
            pinned_shared_bytes,
            groups_parallel,
        )
    })
}

/// [`run_first_alone`] with the reading and the bound passed in, so the ordering is
/// testable on every platform.
fn first_alone_then<T, R>(
    plan: RunConcurrency,
    measurable: bool,
    items: &[T],
    one: impl FnOnce(&T) -> Result<R>,
    rest: impl FnOnce(RunConcurrency, &[T]) -> Result<Vec<R>>,
    bound: impl FnOnce(RunConcurrency, PeakWindow) -> RunConcurrency,
) -> Result<Vec<R>> {
    if !measurable || plan.par <= 1 || items.len() <= 1 {
        return rest(plan, items);
    }
    let window = PeakWindow::open();
    let first = one(&items[0])?;
    let bounded = bound(plan, window);
    let mut out = Vec::with_capacity(items.len());
    out.push(first);
    out.extend(rest(bounded, &items[1..])?);
    Ok(out)
}

/// Run an automatic plan's chains one at a time, because each chain launches its own
/// DeepLC adaptation (`rt_library_scope = per_run`, or a first run that produced no
/// library to share).
///
/// That worker is a child process, and with sharded prediction a tree of them; its memory
/// is in no reading of this process, and the multi-head calibration is where a run's
/// largest process-tree peak sits (13.2 GB on the Astral runs). Sizing concurrent chains
/// from this process's peak would admit several such workers without counting any, so the
/// automatic plan does not try. An explicit `parallel_runs` is the user's own statement of
/// what fits and is returned unchanged.
pub fn one_at_a_time_for_sidecars(
    plan: RunConcurrency,
    threads: usize,
    what: &str,
) -> RunConcurrency {
    if !plan.is_auto() || plan.par <= 1 {
        return plan;
    }
    warn!(
        parallel_runs = 1,
        "{what}: parallel_runs = auto runs the per-run chains one at a time, because each \
         runs its own DeepLC adaptation in a child process whose memory the engine cannot \
         measure; set experiment.parallel_runs to a number to run several at once"
    );
    plan.bounded(1, threads)
}

/// A reservation of reader or decoder threads against a process-wide budget, returned to it
/// on drop. One mechanism for every stage that reads a large table on extra threads: the
/// features stage's confident-bounds decoders and main-pass loaders, and retrace's
/// chromatogram readers, each against a budget of its own.
///
/// Process-wide because a stage is itself invoked from inside a rayon `par_iter` on
/// supported paths (`run_groups` under `groups.parallel > 1`, `run_experiment` under
/// `experiment.parallel_runs > 1`), where `rayon::current_num_threads` reports the whole
/// pool, so a per-call allowance would multiply with the concurrency.
///
/// Take-what-is-left rather than a blocking semaphore: a lease is acquired from inside a
/// rayon worker, and a worker that blocks cannot steal, so waiting for a permit would
/// stall the enclosing band-level or run-level parallelism (and would make progress depend
/// on the pool being large enough to run every permit holder). A call that finds the
/// budget empty gets zero and runs on its own one thread.
///
/// The bound this gives is `B + (C - 1)` concurrent threads for a budget of `B` and `C`
/// concurrent calls: the budget covers the first `B`, and every call that got nothing still
/// runs one thread of its own.
/// Lock-free permit pool with exact unwind-safe restoration (`avail - debt` is invariant
/// modulo active `BudgetGrowth` guards).
pub(crate) struct BudgetPool {
    /// Low 32 bits = currently available permits; high 32 bits = reclamation debt from
    /// `BudgetGrowth` guards that dropped while a `DecoderLease` was still checked out.
    state: std::sync::atomic::AtomicU64,
    /// Configured base capacity plus currently active `BudgetGrowth` additions.
    capacity: std::sync::atomic::AtomicUsize,
}

impl BudgetPool {
    pub(crate) const fn new(initial: usize) -> Self {
        assert!(initial <= u32::MAX as usize);
        Self {
            state: std::sync::atomic::AtomicU64::new(initial as u64),
            capacity: std::sync::atomic::AtomicUsize::new(initial),
        }
    }

    #[inline]
    fn unpack(raw: u64) -> (u64, u64) {
        (raw & 0xffff_ffff, raw >> 32)
    }

    #[inline]
    fn pack(avail: u64, debt: u64) -> u64 {
        assert!(avail <= u32::MAX as u64 && debt <= u32::MAX as u64);
        (debt << 32) | avail
    }

    fn return_permits(&self, n: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let n = n as u64;
        let mut cur = self.state.load(Acquire);
        loop {
            let (avail, debt) = Self::unpack(cur);
            let pay = n.min(debt);
            let avail_next = avail
                .checked_add(n - pay)
                .expect("BudgetPool avail overflow");
            let next = Self::pack(avail_next, debt - pay);
            match self.state.compare_exchange_weak(cur, next, AcqRel, Acquire) {
                Ok(_) => return,
                Err(seen) => cur = seen,
            }
        }
    }

    fn grow(&self, n: usize) {
        assert!(n <= u32::MAX as usize, "BudgetPool growth exceeds u32::MAX");
        // Cancel existing debt first before raising `avail`, then advertise added capacity.
        self.return_permits(n);
        self.capacity
            .fetch_add(n, std::sync::atomic::Ordering::Release);
    }

    fn shrink(&self, n: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
        self.capacity.fetch_sub(n, Release);
        let n = n as u64;
        let mut cur = self.state.load(Acquire);
        loop {
            let (avail, debt) = Self::unpack(cur);
            let take = n.min(avail);
            let debt_next = debt
                .checked_add(n - take)
                .expect("BudgetPool debt overflow");
            let next = Self::pack(avail - take, debt_next);
            match self.state.compare_exchange_weak(cur, next, AcqRel, Acquire) {
                Ok(_) => return,
                Err(seen) => cur = seen,
            }
        }
    }

    /// Base permits plus active `BudgetGrowth` additions.
    pub(crate) fn capacity(&self) -> usize {
        self.capacity.load(std::sync::atomic::Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn available(&self) -> usize {
        Self::unpack(self.state.load(std::sync::atomic::Ordering::SeqCst)).0 as usize
    }
}

pub(crate) struct DecoderLease {
    budget: &'static BudgetPool,
    n: usize,
}

impl DecoderLease {
    /// Take up to `want` threads from `budget`, however many it still holds. Never blocks.
    pub(crate) fn take_from(budget: &'static BudgetPool, want: usize) -> Self {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut cur = budget.state.load(Acquire);
        loop {
            let (avail, debt) = BudgetPool::unpack(cur);
            let n = want.min(avail as usize);
            let next = BudgetPool::pack(avail - n as u64, debt);
            match budget
                .state
                .compare_exchange_weak(cur, next, AcqRel, Acquire)
            {
                Ok(_) => return DecoderLease { budget, n },
                Err(seen) => cur = seen,
            }
        }
    }

    /// What the budget actually granted, which may be zero.
    pub(crate) fn granted(&self) -> usize {
        self.n
    }
}

impl Drop for DecoderLease {
    fn drop(&mut self) {
        self.budget.return_permits(self.n);
    }
}

/// More room in a [`DecoderLease`] budget while the guard lives.
///
/// The budgets are sized for a few concurrent calls. The per-run chains of an automatic
/// `run-experiment` plan are sized on the measured peak of a chain or a search that ran
/// alone and took a call's whole share, so while they run the budget grows to that share
/// per chain: a call that got nothing ran on one thread, and on the six HYE diaPASEF runs
/// three of five feature passes did, for 280-295 s against 95-104 s for the two that got
/// their loaders.
pub(crate) struct BudgetGrowth {
    budget: &'static BudgetPool,
    n: usize,
}

impl BudgetGrowth {
    /// Add `n` threads to `budget` until the guard drops.
    pub(crate) fn add(budget: &'static BudgetPool, n: usize) -> Self {
        budget.grow(n);
        BudgetGrowth { budget, n }
    }
}

impl Drop for BudgetGrowth {
    fn drop(&mut self) {
        self.budget.shrink(self.n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_map_keeps_item_order_and_the_concurrency_bound() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let items: Vec<usize> = (0..12).collect();
        let live = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let out = map_bounded(&items, 3, |&i| {
            let now = live.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(now, Ordering::SeqCst);
            // Later items finish first, so any reordering would show.
            std::thread::sleep(std::time::Duration::from_millis(30 - 2 * i as u64));
            live.fetch_sub(1, Ordering::SeqCst);
            Ok(i * 10)
        })
        .unwrap();
        assert_eq!(out, (0..12).map(|i| i * 10).collect::<Vec<_>>());
        let peak = peak.load(Ordering::SeqCst);
        assert!(peak <= 3, "at most `limit` at once, saw {peak}");
        assert!(
            peak >= 2,
            "the bound is a bound, not a serial loop: saw {peak}"
        );
    }

    #[test]
    fn bounded_map_reports_the_first_failure_in_item_order_and_stops() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let items: Vec<usize> = (0..40).collect();
        let started = AtomicUsize::new(0);
        let err = map_bounded(&items, 4, |&i| {
            started.fetch_add(1, Ordering::SeqCst);
            // Item 5 fails slowly, item 6 fails at once: the reported error must still be
            // item 5's, as the serial loop would have reported.
            match i {
                5 => {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    bail!("input 5 failed")
                }
                6 => bail!("input 6 failed"),
                // Slow enough that the other workers cannot claim every remaining item
                // before item 6's failure is seen.
                _ => {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    Ok(i)
                }
            }
        })
        .unwrap_err();
        assert_eq!(err.to_string(), "input 5 failed");
        assert!(
            started.load(Ordering::SeqCst) < items.len(),
            "no item may start after one has failed"
        );
        // Serial (limit 1) stops at the first failure too.
        let n = AtomicUsize::new(0);
        let err = map_bounded(&items, 1, |&i| {
            n.fetch_add(1, Ordering::SeqCst);
            if i == 2 {
                bail!("two")
            }
            Ok(i)
        })
        .unwrap_err();
        assert_eq!(err.to_string(), "two");
        assert_eq!(n.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn a_panicking_item_stops_the_queue_and_is_re_raised() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let items: Vec<usize> = (0..40).collect();
        let started = AtomicUsize::new(0);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            map_bounded(&items, 4, |&i| {
                started.fetch_add(1, Ordering::SeqCst);
                if i == 2 {
                    panic!("item 2 panicked");
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
                Ok(i)
            })
        }));
        assert!(r.is_err(), "the panic reaches the caller");
        assert!(
            started.load(Ordering::SeqCst) < items.len(),
            "no item may start after one has panicked, saw {}",
            started.load(Ordering::SeqCst)
        );
    }

    #[test]
    fn an_explicit_count_is_kept_and_auto_is_sized_from_the_threads() {
        assert_eq!(
            RunConcurrency::resolve(3, 6, 128),
            RunConcurrency {
                par: 3,
                pool_threads: None
            }
        );
        // One run per 16 threads, never more than the runs.
        let auto = RunConcurrency::resolve(0, 6, 128);
        assert_eq!((auto.par, auto.pool_threads), (6, Some(21)));
        let auto = RunConcurrency::resolve(0, 20, 64);
        assert_eq!((auto.par, auto.pool_threads), (4, Some(16)));
        // A small host runs one at a time on the whole pool.
        let auto = RunConcurrency::resolve(0, 6, 8);
        assert_eq!((auto.par, auto.pool_threads), (1, Some(8)));
        // A bound narrows the count and widens each pool; it never touches an explicit one.
        let b = RunConcurrency::resolve(0, 20, 64).bounded(2, 64);
        assert_eq!((b.par, b.pool_threads), (2, Some(32)));
        assert_eq!(RunConcurrency::resolve(5, 6, 64).bounded(1, 64).par, 5);
        // Chains that launch their own DeepLC worker run one at a time under auto only.
        let one = one_at_a_time_for_sidecars(RunConcurrency::resolve(0, 20, 64), 64, "t");
        assert_eq!((one.par, one.pool_threads), (1, Some(64)));
        assert_eq!(
            one_at_a_time_for_sidecars(RunConcurrency::resolve(3, 20, 64), 64, "t").par,
            3
        );
    }

    #[test]
    fn the_memory_bound_counts_available_headroom_with_safety_factor() {
        const G: u64 = 1 << 30;
        // 10 GB peak, 98 GB available: floor(0.7 * 98 / (10 * 1.35)) = 5.
        assert_eq!(chains_that_fit(10 * G, 2 * G, 98 * G), 5);
        // Resident memory is NOT added to available (avoids double-counting page cache).
        assert_eq!(chains_that_fit(10 * G, 50 * G, 98 * G), 5);
        // Never below one: a run that barely fit alone still runs.
        assert_eq!(chains_that_fit(100 * G, G, G), 1);
        assert_eq!(chains_that_fit(0, 2 * G, 98 * G), usize::MAX);
        assert_eq!(
            kib_field("Name:\tx\nVmHWM:\t  2048 kB\n", "VmHWM:"),
            Some(2048 * 1024)
        );
        assert_eq!(kib_field("VmRSS: 1 kB\n", "VmHWM:"), None);
        assert_eq!(
            kib_field(&format!("VmHWM:\t{} kB\n", u64::MAX), "VmHWM:"),
            None
        );
    }

    #[test]
    fn a_plan_fits_the_unmeasured_part_only_with_room_for_twice_the_peak() {
        const G: u64 = 1 << 30;
        let m = |peak| MemoryReading {
            peak: peak * G,
            resident: 2 * G,
            available: 98 * G,
            cgroup_limited: false,
        };
        let plan = |par| RunConcurrency {
            par,
            pool_threads: Some(16),
        };
        // 0.7 * 98 GB room: at 2x peak (20 GB) and 1.35x safety (27 GB), floor(68.6 / 27) = 2.
        assert!(fits_unmeasured_part(plan(2), m(10)));
        assert!(!fits_unmeasured_part(plan(3), m(10)));
        // A step that only just fits once leaves no room for anything it left out.
        assert!(!fits_unmeasured_part(plan(2), m(40)));
        assert!(fits_unmeasured_part(plan(1), m(40)));
    }

    #[test]
    fn cgroup_limits_parse_max_and_the_v1_unlimited_value() {
        assert_eq!(cgroup_limit("max\n"), Some(None));
        assert_eq!(cgroup_limit("68719476736\n"), Some(Some(68_719_476_736)));
        assert_eq!(cgroup_limit("9223372036854771712\n"), Some(None));
        assert_eq!(cgroup_limit("garbage"), None);
        assert_eq!(
            stat_field(
                "anon 5\ninactive_file 300\nactive_file 7\n",
                "inactive_file"
            ),
            Some(300)
        );
        assert_eq!(stat_field("anon 5\n", "inactive_file"), None);
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("mumdia_sched_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn the_windows_reading_is_three_byte_counts() {
        assert_eq!(
            validated_memory_reading(2000, 1000, 5000),
            Some(MemoryReading {
                peak: 2000,
                resident: 1000,
                available: 5000,
                cgroup_limited: false,
            })
        );
        assert_eq!(
            validated_memory_reading(1000, 1000, 0),
            Some(MemoryReading {
                peak: 1000,
                resident: 1000,
                available: 0,
                cgroup_limited: false,
            })
        );
        // Zero resident memory, or a peak below what is resident, is no reading.
        assert_eq!(validated_memory_reading(2000, 0, 5000), None);
        assert_eq!(validated_memory_reading(0, 0, 5000), None);
        assert_eq!(validated_memory_reading(500, 1000, 5000), None);
    }

    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn this_host_has_a_memory_reading() {
        let m = host_memory_reading().expect("a memory reading on Linux and Windows");
        assert!(m.peak >= m.resident && m.resident > 0, "{m:?}");
        let direct = memory_reading().expect("in-process memory reading on Linux and Windows");
        assert!(
            direct.peak >= direct.resident && direct.resident > 0,
            "{direct:?}"
        );
    }

    #[test]
    fn pooled_items_reuse_the_pools_of_finished_ones() {
        let plan = RunConcurrency {
            par: 2,
            pool_threads: Some(2),
        };
        let items: Vec<usize> = (0..7).collect();
        let seen = std::sync::Mutex::new(std::collections::BTreeSet::new());
        let out = plan
            .map_pooled(&items, |&i| {
                assert_eq!(rayon::current_num_threads(), 2);
                seen.lock().unwrap().insert(rayon::current_thread_index());
                Ok(i * 10)
            })
            .unwrap();
        assert_eq!(out, (0..7).map(|i| i * 10).collect::<Vec<_>>());
        assert!(seen.lock().unwrap().len() <= 2);
    }

    #[test]
    fn an_automatic_plan_without_a_memory_reading_runs_one_chain_at_a_time() {
        // With a reading the thread-sized plan stands (it is bounded later, from the first
        // item's peak); without one it is one chain on the whole budget; an explicit count
        // is never touched.
        let readable = resolve_with_reading(0, 6, 128, true);
        assert_eq!((readable.par, readable.pool_threads), (6, Some(21)));
        let blind = resolve_with_reading(0, 6, 128, false);
        assert_eq!((blind.par, blind.pool_threads), (1, Some(128)));
        assert!(blind.is_auto());
        let explicit = resolve_with_reading(3, 6, 128, false);
        assert_eq!((explicit.par, explicit.pool_threads), (3, None));
        let one = resolve_with_reading(0, 1, 128, false);
        assert_eq!(one.par, 1);
    }

    #[test]
    fn cpu_lists_parse_as_the_kernel_writes_them() {
        assert_eq!(
            parse_cpu_list("0-3,8,10-11"),
            Some(vec![0, 1, 2, 3, 8, 10, 11])
        );
        assert_eq!(parse_cpu_list("5"), Some(vec![5]));
        assert_eq!(parse_cpu_list("0-127").map(|v| v.len()), Some(128));
        assert_eq!(parse_cpu_list("3-1"), None);
        assert_eq!(parse_cpu_list("0-x"), None);
    }

    #[test]
    fn physical_cores_count_each_sibling_set_once_as_the_deeplc_worker_does() {
        // Four logical CPUs, two per core, and a fifth CPU with only the
        // (package, core) fallback: three physical cores.
        let root = scratch("topo");
        for (cpu, list) in [(0, "0,2"), (1, "1,3"), (2, "0,2"), (3, "1,3")] {
            write(
                &root.join(format!("cpu{cpu}")).join("topology"),
                &[("core_cpus_list", list)],
            );
        }
        write(
            &root.join("cpu4").join("topology"),
            &[("physical_package_id", "0\n"), ("core_id", "7\n")],
        );
        assert_eq!(physical_cores_in(&[0, 1, 2, 3, 4], &root), Some(3));
        // An affinity mask of one hyperthread per core counts both cores.
        assert_eq!(physical_cores_in(&[0, 1], &root), Some(2));
        // The pre-5.5 file name is read too.
        write(
            &root.join("cpu5").join("topology"),
            &[("thread_siblings_list", "5\n")],
        );
        assert_eq!(physical_cores_in(&[5], &root), Some(1));
        // A CPU with no topology at all leaves the count unknown.
        assert_eq!(physical_cores_in(&[0, 9], &root), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn write(dir: &Path, files: &[(&str, &str)]) {
        std::fs::create_dir_all(dir).unwrap();
        for (n, t) in files {
            std::fs::write(dir.join(n), t).unwrap();
        }
    }

    #[test]
    fn the_cgroup_headroom_is_the_tightest_limit_on_the_path_less_the_working_set() {
        let root = scratch("cg");
        let v2 = root.join("v2");
        let v1 = root.join("v1");
        // A job limit two levels up, the step itself unlimited ("max"): the job's limit
        // counts, less its working set (usage minus the reclaimable inactive file cache).
        write(
            &v2.join("job"),
            &[
                ("memory.max", "1000\n"),
                ("memory.current", "700\n"),
                ("memory.stat", "anon 400\ninactive_file 300\n"),
            ],
        );
        write(
            &v2.join("job/step"),
            &[("memory.max", "max\n"), ("memory.current", "650\n")],
        );
        assert_eq!(
            cgroup_headroom_in("0::/job/step\n", &v2, &v1),
            Some(1000 - (700 - 300))
        );
        // A tighter limit on the step wins.
        write(&v2.join("job/step"), &[("memory.max", "500\n")]);
        assert_eq!(cgroup_headroom_in("0::/job/step\n", &v2, &v1), Some(0));
        // A namespaced container sees "/" and its own cgroup at the mount root.
        write(
            &v2,
            &[("memory.max", "2000\n"), ("memory.current", "500\n")],
        );
        assert_eq!(cgroup_headroom_in("0::/\n", &v2, &v1), Some(1500));
        // A path that is not visible falls back to the mount root.
        assert_eq!(cgroup_headroom_in("0::/elsewhere\n", &v2, &v1), Some(1500));
        // v1: the memory controller's line, with v1's "unlimited" ignored.
        write(
            &v1.join("slurm/job_1"),
            &[
                ("memory.limit_in_bytes", "4096\n"),
                ("memory.usage_in_bytes", "1096\n"),
                ("memory.stat", "total_inactive_file 96\n"),
            ],
        );
        write(&v1, &[("memory.limit_in_bytes", "9223372036854771712\n")]);
        assert_eq!(
            cgroup_headroom_in("5:cpu,cpuacct:/x\n4:memory:/slurm/job_1\n", &v2, &v1),
            Some(4096 - 1000)
        );
        // No limit anywhere: no headroom to apply.
        let empty = root.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert_eq!(cgroup_headroom_in("0::/\n", &empty, &empty), None);
        assert_eq!(cgroup_headroom_in("", &v2, &v1), None);
        // The limit alone, the machine-memory ceiling's: the tightest on the path.
        assert_eq!(
            cgroup_memory_limit_in("0::/job/step\n", &v2, &v1),
            Some(500)
        );
        assert_eq!(cgroup_memory_limit_in("0::/job\n", &v2, &v1), Some(1000));
        assert_eq!(cgroup_memory_limit_in("0::/\n", &v2, &v1), Some(2000));
        assert_eq!(
            cgroup_memory_limit_in("4:memory:/slurm/job_1\n", &v2, &v1),
            Some(4096)
        );
        assert_eq!(cgroup_memory_limit_in("0::/\n", &empty, &empty), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_first_item_runs_alone_and_sizes_the_rest() {
        let auto = RunConcurrency::resolve(0, 5, 64);
        assert_eq!(auto.par, 4);
        let order = std::sync::Mutex::new(Vec::new());
        let out = first_alone_then(
            auto,
            true,
            &[10, 11, 12, 13, 14],
            |&x| {
                order.lock().unwrap().push(format!("alone {x}"));
                Ok(x)
            },
            |p, xs| {
                order
                    .lock()
                    .unwrap()
                    .push(format!("rest {} at {}", xs.len(), p.par));
                Ok(xs.to_vec())
            },
            |p, _| p.bounded(2, 64),
        )
        .unwrap();
        assert_eq!(out, vec![10, 11, 12, 13, 14]);
        assert_eq!(*order.lock().unwrap(), ["alone 10", "rest 4 at 2"]);
        // Without a reading, or with one slot, everything goes through `rest` unbounded.
        for (plan, measurable) in [(auto, false), (RunConcurrency::resolve(0, 5, 8), true)] {
            let out = first_alone_then(
                plan,
                measurable,
                &[1, 2, 3],
                |_| -> Result<i32> { panic!("not alone") },
                |p, xs| {
                    assert_eq!(p, plan);
                    Ok(xs.to_vec())
                },
                |_, _| panic!("no bound"),
            )
            .unwrap();
            assert_eq!(out, vec![1, 2, 3]);
        }
        // A failure of the first item starts nothing else.
        let err = first_alone_then(
            auto,
            true,
            &[1, 2, 3],
            |_| -> Result<i32> { bail!("first failed") },
            |_, _| panic!("rest must not run"),
            |_, _| panic!("no bound"),
        )
        .unwrap_err();
        assert_eq!(err.to_string(), "first failed");
    }

    #[test]
    fn pooled_chains_see_their_own_pool_width() {
        let plan = RunConcurrency {
            par: 2,
            pool_threads: Some(3),
        };
        let widths = plan
            .map_pooled(&[0usize, 1, 2, 3], |&i| {
                Ok((i, rayon::current_num_threads()))
            })
            .unwrap();
        assert_eq!(widths, vec![(0, 3), (1, 3), (2, 3), (3, 3)]);
        // One chain at a time over the calling pool's whole width runs on the calling
        // thread, as the explicit `parallel_runs = 1` loop does.
        let whole = RunConcurrency {
            par: 1,
            pool_threads: Some(rayon::current_num_threads()),
        };
        let caller = std::thread::current().id();
        let ids = whole
            .map_pooled(&[0usize, 1], |_| Ok(std::thread::current().id()))
            .unwrap();
        assert!(ids.iter().all(|&id| id == caller));
    }

    #[test]
    fn a_grown_budget_grants_more_while_the_guard_lives_and_returns_to_its_size() {
        static BUDGET: BudgetPool = BudgetPool::new(4);
        let a = DecoderLease::take_from(&BUDGET, 3);
        let b = DecoderLease::take_from(&BUDGET, 3);
        assert_eq!((a.granted(), b.granted()), (3, 1));
        drop((a, b));
        {
            let _grown = BudgetGrowth::add(&BUDGET, 8);
            assert_eq!(BUDGET.capacity(), 12);
            let leases: Vec<DecoderLease> = (0..4)
                .map(|_| DecoderLease::take_from(&BUDGET, 3))
                .collect();
            assert_eq!(
                leases.iter().map(DecoderLease::granted).collect::<Vec<_>>(),
                vec![3, 3, 3, 3]
            );
        }
        assert_eq!(BUDGET.available(), 4);
        assert_eq!(BUDGET.capacity(), 4);
        // A lease still out when the guard drops creates reclamation debt instead of
        // wrapping or leaking: returning the lease pays the debt first and restores 4.
        let grown = BudgetGrowth::add(&BUDGET, 2);
        let held = DecoderLease::take_from(&BUDGET, 6);
        drop(grown);
        assert_eq!(BUDGET.available(), 0);
        assert_eq!(BUDGET.capacity(), 4);
        drop(held);
        assert_eq!(BUDGET.available(), 4);
        assert_eq!(BUDGET.capacity(), 4);
    }

    #[test]
    fn budget_pool_nested_growth_and_panic_unwind_restore_exact_initial() {
        static BUDGET: BudgetPool = BudgetPool::new(4);
        let grown1 = BudgetGrowth::add(&BUDGET, 3);
        let held = DecoderLease::take_from(&BUDGET, 7);
        assert_eq!(held.granted(), 7);
        drop(grown1);
        assert_eq!(BUDGET.available(), 0);
        let grown2 = BudgetGrowth::add(&BUDGET, 2);
        // Adding 2 cancels 2 of the 3 debt before raising `avail`, so `avail` stays 0.
        assert_eq!(BUDGET.available(), 0);
        assert_eq!(BUDGET.capacity(), 6);
        drop(held);
        // Returning 7 pays the remaining 1 debt, leaving `avail == 6 == 4 + 2`.
        assert_eq!(BUDGET.available(), 6);
        drop(grown2);
        assert_eq!(BUDGET.available(), 4);
        assert_eq!(BUDGET.capacity(), 4);

        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _g = BudgetGrowth::add(&BUDGET, 5);
            let _l = DecoderLease::take_from(&BUDGET, 8);
            panic!("simulated unwind");
        }));
        assert!(unwound.is_err());
        assert_eq!(BUDGET.available(), 4);
        assert_eq!(BUDGET.capacity(), 4);
    }

    #[test]
    fn effective_for_clamps_par_and_widens_pool_without_breaking_full_waves() {
        let p = RunConcurrency {
            par: 4,
            pool_threads: Some(16),
        };
        assert_eq!(
            p.effective_for(2),
            RunConcurrency {
                par: 2,
                pool_threads: Some(32),
            }
        );
        assert_eq!(
            p.effective_for(1),
            RunConcurrency {
                par: 1,
                pool_threads: Some(64),
            }
        );
        assert_eq!(p.effective_for(4), p);
        assert_eq!(p.effective_for(0), p);
        let small = RunConcurrency {
            par: 2,
            pool_threads: Some(3),
        };
        assert_eq!(small.effective_for(4), small);
    }

    #[test]
    fn explicit_pooled_divides_threads_without_oversubscription() {
        assert_eq!(
            RunConcurrency::explicit_pooled(4, 2, 64),
            RunConcurrency {
                par: 2,
                pool_threads: Some(32),
            }
        );
        assert_eq!(
            RunConcurrency::explicit_pooled(4, 8, 64),
            RunConcurrency {
                par: 4,
                pool_threads: Some(16),
            }
        );
        assert_eq!(
            RunConcurrency::explicit_pooled(1, 4, 64),
            RunConcurrency {
                par: 1,
                pool_threads: Some(64),
            }
        );
        assert_eq!(
            RunConcurrency::explicit_pooled(8, 8, 4),
            RunConcurrency {
                par: 8,
                pool_threads: Some(1),
            }
        );
    }

    #[test]
    fn pool_bank_reuses_pools_across_phases_and_drops_mismatched_width() {
        use std::collections::HashSet;
        let bank = PoolBank::new();
        let plan = RunConcurrency {
            par: 2,
            pool_threads: Some(2),
        };
        // Every thread of each pool: an item runs on either one, so two phases that share a
        // pool need not land on the same thread.
        let ids1: HashSet<_> = bank
            .map_pooled(plan, &[0usize, 1, 2, 3], |_| {
                Ok(rayon::broadcast(|_| std::thread::current().id()))
            })
            .unwrap()
            .into_iter()
            .flatten()
            .collect();
        let n_idle = bank.idle.lock().unwrap().len();
        assert!((1..=2).contains(&n_idle), "unexpected idle len {n_idle}");
        assert!(bank.idle.lock().unwrap().iter().all(|(w, _)| *w == 2));

        let ids2: HashSet<_> = bank
            .map_pooled(plan, &[0usize, 1, 2, 3], |_| {
                Ok(rayon::broadcast(|_| std::thread::current().id()))
            })
            .unwrap()
            .into_iter()
            .flatten()
            .collect();
        assert!(
            ids1.intersection(&ids2).next().is_some(),
            "expected phase 2 to reuse pooled threads from phase 1"
        );
        assert!(bank.idle.lock().unwrap().iter().all(|(w, _)| *w == 2));

        // An error in item 1 still returns its pool cleanly and reports the first error in order.
        let err = bank
            .map_pooled(plan, &[0usize, 1, 2, 3], |&i| {
                if i == 1 {
                    bail!("item 1 failed");
                }
                if i == 2 {
                    bail!("item 2 failed");
                }
                Ok(i)
            })
            .unwrap_err();
        assert_eq!(err.to_string(), "item 1 failed");
        assert!(bank.idle.lock().unwrap().iter().all(|(w, _)| *w == 2));

        // Switching width drops the cached width-2 pools before allocating width-3 pools.
        let wider = RunConcurrency {
            par: 2,
            pool_threads: Some(3),
        };
        let widths = bank
            .map_pooled(wider, &[0usize, 1, 2], |_| Ok(rayon::current_num_threads()))
            .unwrap();
        assert_eq!(widths, vec![3, 3, 3]);
        assert!(bank.idle.lock().unwrap().iter().all(|(w, _)| *w == 3));

        // One chain at full calling width executes directly on the calling thread.
        let whole = RunConcurrency {
            par: 1,
            pool_threads: Some(rayon::current_num_threads()),
        };
        let caller = std::thread::current().id();
        let on_caller = bank
            .map_pooled(whole, &[0usize, 1], |_| Ok(std::thread::current().id()))
            .unwrap();
        assert!(on_caller.iter().all(|&id| id == caller));
    }

    #[test]
    fn cgroup_v2_headroom_and_limit_respect_memory_high_and_inactive_file_saturation() {
        let root = scratch("cg_v2_high");
        let empty = root.join("empty");
        std::fs::create_dir_all(&empty).unwrap();

        // 1. memory.high < memory.max: high=750, max=1000, current=700, inactive_file=300
        //    -> working_set = 400, headroom = 350, limit = 750.
        let v2_1 = root.join("case1");
        write(
            &v2_1,
            &[
                ("memory.max", "1000\n"),
                ("memory.high", "750\n"),
                ("memory.current", "700\n"),
                ("memory.stat", "anon 400\ninactive_file 300\n"),
            ],
        );
        assert_eq!(cgroup_headroom_in("0::/\n", &v2_1, &empty), Some(350));
        assert_eq!(cgroup_memory_limit_in("0::/\n", &v2_1, &empty), Some(750));

        // 2. memory.max = max + finite memory.high = 600.
        let v2_2 = root.join("case2");
        write(
            &v2_2,
            &[
                ("memory.max", "max\n"),
                ("memory.high", "600\n"),
                ("memory.current", "500\n"),
                ("memory.stat", "inactive_file 100\n"),
            ],
        );
        assert_eq!(cgroup_headroom_in("0::/\n", &v2_2, &empty), Some(200));
        assert_eq!(cgroup_memory_limit_in("0::/\n", &v2_2, &empty), Some(600));

        // 3. memory.max < memory.high: max=500 wins.
        let v2_3 = root.join("case3");
        write(
            &v2_3,
            &[
                ("memory.max", "500\n"),
                ("memory.high", "800\n"),
                ("memory.current", "200\n"),
                ("memory.stat", "inactive_file 0\n"),
            ],
        );
        assert_eq!(cgroup_headroom_in("0::/\n", &v2_3, &empty), Some(300));
        assert_eq!(cgroup_memory_limit_in("0::/\n", &v2_3, &empty), Some(500));

        // 4. memory.high = max + finite memory.max = 1000.
        let v2_4 = root.join("case4");
        write(
            &v2_4,
            &[
                ("memory.max", "1000\n"),
                ("memory.high", "max\n"),
                ("memory.current", "250\n"),
            ],
        );
        assert_eq!(cgroup_headroom_in("0::/\n", &v2_4, &empty), Some(750));
        assert_eq!(cgroup_memory_limit_in("0::/\n", &v2_4, &empty), Some(1000));

        // 5. inactive_file > memory.current saturates working_set to 0.
        let v2_5 = root.join("case5");
        write(
            &v2_5,
            &[
                ("memory.max", "1000\n"),
                ("memory.high", "max\n"),
                ("memory.current", "200\n"),
                ("memory.stat", "inactive_file 500\n"),
            ],
        );
        assert_eq!(cgroup_headroom_in("0::/\n", &v2_5, &empty), Some(1000));

        // 6. working_set > memory.high saturates headroom to 0.
        let v2_6 = root.join("case6");
        write(
            &v2_6,
            &[
                ("memory.max", "1000\n"),
                ("memory.high", "300\n"),
                ("memory.current", "600\n"),
                ("memory.stat", "inactive_file 100\n"),
            ],
        );
        assert_eq!(cgroup_headroom_in("0::/\n", &v2_6, &empty), Some(0));
        assert_eq!(cgroup_memory_limit_in("0::/\n", &v2_6, &empty), Some(300));

        // 7. Ancestor memory.high tighter than child memory.max: ancestor wins.
        let v2_7 = root.join("case7");
        write(
            &v2_7.join("slice"),
            &[
                ("memory.max", "2000\n"),
                ("memory.high", "400\n"),
                ("memory.current", "250\n"),
                ("memory.stat", "inactive_file 50\n"),
            ],
        );
        write(
            &v2_7.join("slice/app"),
            &[
                ("memory.max", "900\n"),
                ("memory.high", "max\n"),
                ("memory.current", "250\n"),
                ("memory.stat", "inactive_file 50\n"),
            ],
        );
        assert_eq!(
            cgroup_headroom_in("0::/slice/app\n", &v2_7, &empty),
            Some(200)
        );
        assert_eq!(
            cgroup_memory_limit_in("0::/slice/app\n", &v2_7, &empty),
            Some(400)
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn process_tree_resident_sums_pss_with_vmrss_fallback_breaks_cycles_and_tolerates_toctou() {
        let root = scratch("proctree");
        // Root 100: Pss 1000 kB (ignoring Pss_Dirty 900 kB), two task threads listing
        // children "200 201" and "202 999" (999 missing -> TOCTOU).
        write(
            &root.join("100"),
            &[("smaps_rollup", "Pss:\t  1000 kB\nPss_Dirty:\t  900 kB\n")],
        );
        write(&root.join("100/task/100"), &[("children", "200 201\n")]);
        write(&root.join("100/task/101"), &[("children", "202 999\n")]);
        // Child 200: Pss 2000 kB, child 300.
        write(&root.join("200"), &[("smaps_rollup", "Pss: 2000 kB\n")]);
        write(&root.join("200/task/200"), &[("children", "300\n")]);
        // Child 201: no smaps_rollup -> falls back to status VmRSS 500 kB.
        write(
            &root.join("201"),
            &[("status", "Name:\tchild201\nVmRSS:\t  500 kB\n")],
        );
        // Child 202: smaps_rollup without Pss: -> falls back to status VmRSS 300 kB.
        write(
            &root.join("202"),
            &[
                ("smaps_rollup", "Rss: 9999 kB\nPss_Anon: 100 kB\n"),
                ("status", "Name:\tchild202\nVmRSS:\t  300 kB\n"),
            ],
        );
        // Grandchild 300: Pss 400 kB, cyclic children "100 200".
        write(&root.join("300"), &[("smaps_rollup", "Pss: 400 kB\n")]);
        write(&root.join("300/task/300"), &[("children", "100 200\n")]);

        assert_eq!(
            process_tree_resident_in(&root, 100),
            Some((1000 + 2000 + 500 + 300 + 400) * 1024)
        );
        assert_eq!(process_tree_resident_in(&root, 404), None);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn chains_that_fit_with_shared_subtracts_pinned_applies_safety_and_caps_groups_parallel() {
        const M: u64 = 1 << 20;
        const G: u64 = 1 << 30;
        let reading = |resident, available| MemoryReading {
            peak: 0,
            resident,
            available,
            cgroup_limited: false,
        };

        // Non-double-counting: resident does not inflate result.
        assert_eq!(
            chains_that_fit_with_shared(&reading(2 * G, 100 * G), 20 * G, 10 * G, SAFETY_FACTOR, 1),
            chains_that_fit_with_shared(
                &reading(80 * G, 100 * G),
                20 * G,
                10 * G,
                SAFETY_FACTOR,
                1
            )
        );

        // Shared library + SAFETY_FACTOR = 1.35:
        // budget = 70G, remaining = 60G, delta = 10G, per_unit = 13.5G -> floor(60 / 13.5) = 4.
        assert_eq!(
            chains_that_fit_with_shared(&reading(2 * G, 100 * G), 20 * G, 10 * G, SAFETY_FACTOR, 1),
            4
        );
        // groups_parallel cap.
        assert_eq!(
            chains_that_fit_with_shared(&reading(2 * G, 100 * G), 20 * G, 10 * G, SAFETY_FACTOR, 2),
            2
        );
        assert_eq!(
            chains_that_fit_with_shared(&reading(2 * G, 100 * G), 20 * G, 10 * G, SAFETY_FACTOR, 3),
            1
        );
        assert_eq!(
            chains_that_fit_with_shared(&reading(2 * G, 100 * G), 20 * G, 10 * G, SAFETY_FACTOR, 8),
            1
        );
        assert_eq!(
            chains_that_fit_with_shared(&reading(2 * G, 100 * G), 20 * G, 10 * G, SAFETY_FACTOR, 0),
            4
        );

        // pinned_shared_bytes >= budget -> 1 even when peak == 0.
        assert_eq!(
            chains_that_fit_with_shared(&reading(G, 10 * G), 0, 7 * G, SAFETY_FACTOR, 1),
            1
        );
        assert_eq!(
            chains_that_fit_with_shared(&reading(G, 10 * G), 0, 12 * G, SAFETY_FACTOR, 1),
            1
        );
        // available == 0 -> 1; peak == 0 with pinned < budget -> usize::MAX.
        assert_eq!(
            chains_that_fit_with_shared(&reading(G, 0), 10 * G, 0, SAFETY_FACTOR, 1),
            1
        );
        assert_eq!(
            chains_that_fit_with_shared(&reading(G, 10 * G), 0, G, SAFETY_FACTOR, 1),
            usize::MAX
        );

        // pinned >= peak > 0 falls back conservatively to delta = peak.
        assert_eq!(
            chains_that_fit_with_shared(&reading(2 * G, 100 * G), 10 * G, 10 * G, SAFETY_FACTOR, 1),
            4
        );

        // Near-equal pinned ~ peak: 10% floor keeps delta at 10 MiB (5302, not 53022).
        assert_eq!(
            chains_that_fit_with_shared(
                &reading(2 * G, 100 * G),
                100 * M,
                99 * M,
                SAFETY_FACTOR,
                1
            ),
            5302
        );

        // Invalid safety_factor sanitized safely.
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                chains_that_fit_with_shared(&reading(2 * G, 100 * G), 20 * G, 10 * G, bad, 1),
                4
            );
        }
        // safety_factor < 1.0 clamped to 1.0 -> floor(60 / 10) = 6.
        assert_eq!(
            chains_that_fit_with_shared(&reading(2 * G, 100 * G), 20 * G, 10 * G, 0.5, 1),
            6
        );

        // fits_unmeasured_part_with_shared respects pinned_shared_bytes and groups_parallel.
        let plan = |par| RunConcurrency {
            par,
            pool_threads: Some(16),
        };
        let m_shared = MemoryReading {
            peak: 20 * G,
            resident: 2 * G,
            available: 100 * G,
            cgroup_limited: false,
        };
        // 2 * peak = 40G, remaining = 60G, delta = 30G, per_unit = 40.5G -> 1.
        assert!(fits_unmeasured_part_with_shared(
            plan(1),
            m_shared,
            10 * G,
            1
        ));
        assert!(!fits_unmeasured_part_with_shared(
            plan(2),
            m_shared,
            10 * G,
            1
        ));
        let m_gp = MemoryReading {
            peak: 10 * G,
            resident: 2 * G,
            available: 100 * G,
            cgroup_limited: false,
        };
        // 2 * peak = 20G, remaining = 70G, per_unit = 27G -> 2 units / gp 2 = 1.
        assert!(fits_unmeasured_part_with_shared(plan(1), m_gp, 0, 2));
        assert!(!fits_unmeasured_part_with_shared(plan(2), m_gp, 0, 2));
    }

    #[test]
    fn auto_overlap_threads_gates_on_memory_headroom() {
        // Exact 2x headroom passes.
        assert_eq!(
            auto_overlap_threads_with(32, Some(16), false, Some(200), 100),
            16
        );
        // One byte below 2x returns 0.
        assert_eq!(
            auto_overlap_threads_with(32, Some(16), false, Some(199), 100),
            0
        );
        // Unreadable headroom with estimated_overlap_bytes > 0 returns 0.
        assert_eq!(auto_overlap_threads_with(32, Some(16), false, None, 100), 0);
        // Unreadable headroom with estimated_overlap_bytes == 0 preserves legacy behavior.
        assert_eq!(auto_overlap_threads_with(32, Some(16), false, None, 0), 16);
        // Manual cap, no spare cores, or unknown core count returns 0.
        assert_eq!(
            auto_overlap_threads_with(32, Some(16), true, Some(1000), 100),
            0
        );
        assert_eq!(
            auto_overlap_threads_with(16, Some(16), false, Some(1000), 100),
            0
        );
        assert_eq!(
            auto_overlap_threads_with(8, Some(16), false, Some(1000), 100),
            0
        );
        assert_eq!(
            auto_overlap_threads_with(32, None, false, Some(1000), 100),
            0
        );
        // Saturating multiply avoids overflow on huge estimates.
        assert_eq!(
            auto_overlap_threads_with(32, Some(16), false, Some(u64::MAX - 1), u64::MAX / 2 + 1),
            0
        );
    }
}
