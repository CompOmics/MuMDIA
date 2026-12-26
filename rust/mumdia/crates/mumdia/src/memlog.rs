//! Payload accounting for the largest owned buffers of each stage.
//!
//! `bench/mem_profile.py` samples process RSS, which says how much a stage holds but not
//! what holds it. These reports name the specific structures the memory audit
//! (`docs/27_memory_footprint_audit.md` section 1) models, so a measured stage peak can be
//! attributed rather than argued from the source.
//!
//! What a report is: the payload bytes of the named buffers, `len * size_of::<T>()`
//! summed over the nested `Vec`s (with [`bytes_of_cap`] and [`bytes_of_nested_cap`] for
//! allocated `Vec` capacity including spare room), logged alongside live `rss_gib` and
//! `peak_rss_gib` from [`crate::sched::memory_reading`] (or `"-"` when unreadable). What it
//! is not: allocator slack, Arrow's own buffers, or anything the stage allocates transiently
//! between the reported points. A report is therefore a lower bound on the stage's RSS,
//! and the gap to the sampled peak is itself the interesting quantity: a large gap means
//! the model in section 1 is missing something.

use tracing::info;

const GIB: f64 = (1usize << 30) as f64;

/// Payload bytes of a slice of `T`, for the flat arrays.
#[inline]
pub fn bytes_of<T>(v: &[T]) -> usize {
    std::mem::size_of_val(v)
}

/// Payload bytes of a nested `Vec<Vec<T>>`: the inner values plus the outer spine of
/// `Vec` headers, which is itself gigabytes when there is one allocation per row.
pub fn bytes_of_nested<T>(v: &[Vec<T>]) -> usize {
    let spine = std::mem::size_of_val(v);
    let inner: usize = v.iter().map(|r| std::mem::size_of_val(r.as_slice())).sum();
    spine + inner
}

/// Allocated heap capacity bytes of a `Vec<T>`: `capacity * size_of::<T>()`, including
/// spare capacity omitted by [`bytes_of`].
#[inline]
pub fn bytes_of_cap<T>(v: &Vec<T>) -> usize {
    v.capacity().saturating_mul(std::mem::size_of::<T>())
}

/// Allocated capacity bytes of a nested `Vec<Vec<T>>`: outer `Vec` header spine capacity
/// plus each inner `Vec`'s allocated capacity.
pub fn bytes_of_nested_cap<T>(v: &Vec<Vec<T>>) -> usize {
    let spine = v.capacity().saturating_mul(std::mem::size_of::<Vec<T>>());
    let inner = v
        .iter()
        .fold(0usize, |acc, r| acc.saturating_add(bytes_of_cap(r)));
    spine.saturating_add(inner)
}

/// Log one buffer report: the total and each named part, plus live `rss_gib` and
/// `peak_rss_gib` when readable (else `"-"`), in GiB.
///
/// Emitted at `info` so it lands in the same stream the profiler already parses for
/// stage boundaries; grep for `mem:` to pull the accounting out of a run log.
pub fn report(what: &str, parts: &[(&str, usize)]) {
    let total: usize = parts.iter().map(|(_, b)| *b).sum();
    let detail = parts
        .iter()
        .map(|(name, b)| format!("{name}={:.3}", *b as f64 / GIB))
        .collect::<Vec<_>>()
        .join(" ");
    let mem = crate::sched::memory_reading();
    let rss_gib = mem.map(|m| format!("{:.3}", m.resident as f64 / GIB));
    let peak_rss_gib = mem.map(|m| format!("{:.3}", m.peak as f64 / GIB));
    info!(
        total_gib = total as f64 / GIB,
        rss_gib = rss_gib.as_deref().unwrap_or("-"),
        peak_rss_gib = peak_rss_gib.as_deref().unwrap_or("-"),
        parts_gib = %detail,
        "mem: {what}"
    );
}

/// The machine's physical memory in bytes, or the smallest memory limit of the cgroup the
/// process runs in and of its ancestors (a container, a SLURM or systemd job) when that is
/// smaller; `None` when it cannot be read. The ceiling `extract.max_footprint_gib`
/// falls back to when it is unset.
///
/// The workspace forbids `unsafe`, so this reads `/proc/meminfo` (and the cgroup limits,
/// `sched::cgroup_memory_limit`) on Linux, calls `winsafe::GlobalMemoryStatusEx` on Windows
/// (zero `unsafe` in workspace code, no subprocess), and asks `sysctl -n hw.memsize` on
/// macOS. A missing or refused source gives `None`. Read once per process: the answer does
/// not change.
pub fn total_memory() -> Option<u64> {
    static TOTAL: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *TOTAL.get_or_init(read_total_memory)
}

/// Combine host `MemTotal` and cgroup memory limit: take the smaller when both exist,
/// or whichever one is readable.
fn combine_total_and_cgroup_limit(total: Option<u64>, cgroup_limit: Option<u64>) -> Option<u64> {
    match (total, cgroup_limit) {
        (Some(t), Some(l)) => Some(t.min(l)),
        (Some(t), None) => Some(t),
        (None, Some(l)) => Some(l),
        (None, None) => None,
    }
}

fn read_total_memory() -> Option<u64> {
    if cfg!(target_os = "linux") {
        let total = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| parse_meminfo_total(&m));
        let limit = crate::sched::cgroup_memory_limit();
        return combine_total_and_cgroup_limit(total, limit);
    }
    #[cfg(windows)]
    {
        winsafe::GlobalMemoryStatusEx()
            .ok()
            .map(|m| m.ullTotalPhys)
            .filter(|&b| b > 0)
    }
    #[cfg(not(windows))]
    {
        let out = if cfg!(target_os = "macos") {
            std::process::Command::new("sysctl")
                .args(["-n", "hw.memsize"])
                .output()
                .ok()?
        } else {
            return None;
        };
        if !out.status.success() {
            return None;
        }
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse::<u64>()
            .ok()
            .filter(|&b| b > 0)
    }
}

/// `MemTotal` of `/proc/meminfo`, in bytes.
fn parse_meminfo_total(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kib.checked_mul(1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meminfo_total_is_read_in_bytes() {
        assert_eq!(
            parse_meminfo_total("MemTotal:       16318408 kB\nMemFree: 1 kB\n"),
            Some(16318408 * 1024)
        );
        assert_eq!(parse_meminfo_total("MemFree: 1 kB\n"), None);
        assert_eq!(
            parse_meminfo_total(&format!("MemTotal: {} kB\n", u64::MAX)),
            None
        );
    }

    #[test]
    fn combine_total_and_cgroup_limit_preserves_cgroup_when_meminfo_missing() {
        const G: u64 = 1 << 30;
        assert_eq!(
            combine_total_and_cgroup_limit(Some(16 * G), Some(8 * G)),
            Some(8 * G)
        );
        assert_eq!(
            combine_total_and_cgroup_limit(Some(8 * G), Some(16 * G)),
            Some(8 * G)
        );
        assert_eq!(
            combine_total_and_cgroup_limit(Some(16 * G), None),
            Some(16 * G)
        );
        assert_eq!(
            combine_total_and_cgroup_limit(None, Some(8 * G)),
            Some(8 * G)
        );
        assert_eq!(combine_total_and_cgroup_limit(None, None), None);
    }

    #[test]
    fn bytes_of_cap_and_nested_cap_count_allocated_capacity() {
        let mut flat: Vec<u64> = Vec::with_capacity(16);
        flat.extend([1, 2]);
        assert_eq!(bytes_of(&flat), 16);
        assert_eq!(bytes_of_cap(&flat), 128);

        let mut nested: Vec<Vec<f32>> = Vec::with_capacity(4);
        nested.push(Vec::with_capacity(10));
        nested.push(Vec::with_capacity(6));
        assert_eq!(
            bytes_of_nested_cap(&nested),
            4 * std::mem::size_of::<Vec<f32>>() + 64
        );

        let zst: Vec<()> = Vec::with_capacity(10);
        assert_eq!(bytes_of_cap(&zst), 0);
    }

    #[test]
    fn report_logs_with_live_memory_reading_without_panicking() {
        report("test_stage", &[("a", 1024), ("b", 2048)]);
    }

    #[test]
    fn the_machine_memory_is_readable_here() {
        // Every platform CI and the fleet run on answers; the value only has to be sane.
        let b = total_memory().expect("physical memory is readable");
        assert!(b > (256 << 20), "{b}");
    }

    #[test]
    fn nested_counts_spine_and_values() {
        let v: Vec<Vec<f32>> = vec![vec![0.0; 4], vec![0.0; 6]];
        // 2 x 24-byte Vec header + 10 f32 values
        assert_eq!(
            bytes_of_nested(&v),
            2 * std::mem::size_of::<Vec<f32>>() + 40
        );
    }

    #[test]
    fn flat_counts_values() {
        assert_eq!(bytes_of(&[0u32; 8]), 32);
    }
}
