//! Checks run before a search starts, so a problem is explained rather than hit.
//!
//! Everything here answers a question that is cheap now and expensive later. The
//! engine cannot resume: a run that fills the disk at hour three has lost the whole
//! search, and a peak cap carried from another acquisition silently deletes fragment
//! evidence rather than failing.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

/// Rough output size for a single-run search, as a multiple of the mzML.
///
/// From the fixture and the recorded benchmark runs, chromatogram extraction
/// dominates and the whole output lands within a small multiple of the input. This
/// is a guard rail, not a prediction: it exists to catch "you have 4 GB free and a
/// 12 GB input", which is the case that loses a day.
const OUTPUT_SIZE_MULTIPLE: u64 = 5;

#[derive(Serialize, Default, Clone, Debug)]
pub struct Disk {
    pub input_bytes: u64,
    pub estimated_output_bytes: u64,
    pub free_bytes: u64,
    /// False when the estimate does not fit in the free space.
    pub enough: bool,
    /// True when free space could not be determined, in which case `enough` is not
    /// a judgement and the interface should say nothing rather than guess.
    pub unknown: bool,
}

/// Parse the Available column (1024-byte blocks) of POSIX `df -kP` output from the right.
///
/// Finds the rightmost capacity percentage token (`<digits>%`) preceded by three unsigned
/// integers (`1024-blocks`, `Used`, `Available`) on the last non-empty data line and
/// returns `Available * 1024`. Right-to-left parsing prevents spaces in the filesystem
/// name or mount point (and `%` inside a mount point name) from shifting column indices.
#[cfg_attr(not(unix), allow(dead_code))]
fn parse_df_available(text: &str) -> Option<u64> {
    let mut non_empty = text.lines().filter(|l| !l.trim().is_empty());
    // Require at least a header line and one data line.
    let _header = non_empty.next()?;
    let line = non_empty.next_back()?;
    let fields: Vec<&str> = line.split_whitespace().collect();
    for pct in (3..fields.len()).rev() {
        let is_pct = fields[pct]
            .strip_suffix('%')
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
        if !is_pct {
            continue;
        }
        let (Ok(_total), Ok(_used), Ok(avail)) = (
            fields[pct - 3].parse::<u64>(),
            fields[pct - 2].parse::<u64>(),
            fields[pct - 1].parse::<u64>(),
        ) else {
            continue;
        };
        return avail.checked_mul(1024);
    }
    None
}

/// Free bytes available to the caller on the volume holding `path`.
///
/// Uses Win32 `GetDiskFreeSpaceExW` on Windows (supporting drive letters, mount points,
/// UNC shares and `\\?\` verbatim paths directly without spawning PowerShell) and POSIX
/// `df -kP` parsed right-to-left on Unix.
fn free_bytes(path: &Path) -> Option<u64> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

        let dir = if path.is_file() {
            path.parent().filter(|p| !p.as_os_str().is_empty())?
        } else {
            path
        };
        if dir.as_os_str().is_empty() {
            return None;
        }
        let mut wide: Vec<u16> = dir.as_os_str().encode_wide().collect();
        // `GetDiskFreeSpaceExW` requires a trailing backslash on UNC paths
        // (`\\server\share\`) and accepts one on any directory path.
        if !matches!(wide.last(), Some(&b) if b == b'\\' as u16 || b == b'/' as u16) {
            wide.push(b'\\' as u16);
        }
        wide.push(0);
        let mut available: u64 = 0;
        // SAFETY: plain Win32 FFI. `wide` is NUL-terminated and outlives the call,
        // `available` is a valid writable `u64`, and the optional total-bytes out-pointers
        // may be null.
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut available,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        (ok != 0).then_some(available)
    }
    #[cfg(unix)]
    {
        if path.as_os_str().is_empty() {
            return None;
        }
        let out = std::process::Command::new("df")
            .arg("-kP")
            .arg("--")
            .arg(path)
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        parse_df_available(&String::from_utf8_lossy(&out.stdout))
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = path;
        None
    }
}

/// Is there room for this search's output?
pub fn disk(mzml: &str, out_dir: &str) -> Disk {
    disk_multi(std::slice::from_ref(&mzml.to_string()), out_dir)
}

/// Size of the `.wiff.scan` companion file beside a SCIEX `.wiff`, or 0 when the input is
/// not a `.wiff` or has no companion. SCIEX keeps the spectra in `<name>.wiff.scan` while
/// the `.wiff` itself holds small metadata; `.wiff2` is self-contained and has no companion.
fn wiff_scan_size(path: &Path) -> u64 {
    let is_wiff = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wiff"));
    if !is_wiff {
        return 0;
    }
    let Some(name) = path.file_name() else {
        return 0;
    };
    for suffix in [".scan", ".SCAN"] {
        let mut candidate = name.to_os_string();
        candidate.push(suffix);
        if let Ok(m) = std::fs::metadata(path.with_file_name(candidate)) {
            if m.is_file() {
                return m.len();
            }
        }
    }
    0
}

/// Bytes an input occupies, whether it is a file (including a SCIEX `.wiff.scan` companion)
/// or an acquisition directory.
///
/// Recursive with a small depth cap, not one level. One level was wrong and the
/// codebase already knew it: an Agilent `.d` keeps its data under `AcqData/`, and
/// `thermo::label` identifies Agilent precisely by that subdirectory, so a one-level
/// sum measured an Agilent acquisition as 0 bytes and every space check on it was
/// trivially satisfied. The cap keeps a mistaken argument from walking a whole volume.
fn input_size(p: &str) -> u64 {
    fn dir_size(dir: &Path, depth: u32) -> u64 {
        if depth == 0 {
            return 0;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return 0;
        };
        entries
            .flatten()
            .map(|e| {
                let path = e.path();
                match e.metadata() {
                    Ok(m) if m.is_file() => m.len(),
                    Ok(m) if m.is_dir() => dir_size(&path, depth - 1),
                    _ => 0,
                }
            })
            .fold(0, u64::saturating_add)
    }
    let path = Path::new(p);
    match std::fs::metadata(path) {
        Ok(m) if m.is_file() => m.len().saturating_add(wiff_scan_size(path)),
        Ok(m) if m.is_dir() => dir_size(path, 4),
        _ => 0,
    }
}

/// Can this directory be written to? Answered by trying, because a permission bit is
/// not the whole story on a network share.
fn is_writable(dir: &Path) -> bool {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let probe = dir.join(format!(
        ".mumdia-preflight-probe-{}-{n}",
        std::process::id()
    ));
    match std::fs::write(&probe, b"") {
        Ok(()) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// Free bytes on the volume holding `dir`, walking up to the nearest existing
/// ancestor because the directory may not exist yet.
pub fn free_space(dir: &Path) -> Option<u64> {
    let mut probe = dir.to_path_buf();
    while !probe.exists() {
        match probe.parent() {
            Some(p) if p != probe && !p.as_os_str().is_empty() => probe = p.to_path_buf(),
            _ => break,
        }
    }
    if !probe.exists() {
        return None;
    }
    free_bytes(&probe)
}

/// Canonical identifier for the storage volume holding `dir`, so vendor inputs that write
/// converted mzMLs onto the same drive have their space needs summed together.
fn volume_key(dir: &Path) -> String {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::{
            GetVolumeNameForVolumeMountPointW, GetVolumePathNameW,
        };

        if !dir.as_os_str().is_empty() {
            let wide: Vec<u16> = dir
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let mut mount = vec![0u16; wide.len().max(1024) + 260];
            // SAFETY: `wide` is NUL-terminated; `mount` holds `mount.len()` UTF-16 units
            // and `GetVolumePathNameW` writes at most that many including the NUL.
            let ok = unsafe {
                GetVolumePathNameW(wide.as_ptr(), mount.as_mut_ptr(), mount.len() as u32)
            };
            if ok != 0 {
                // Local volumes map to a volume GUID (`\\?\Volume{...}\`, at most 50 UTF-16
                // units), grouping mount points and drive letters on the same NTFS volume.
                // UNC shares return 0 here and fall back to the lowercased mount root.
                let mut guid = [0u16; 64];
                // SAFETY: `mount` is NUL-terminated by `GetVolumePathNameW`; `guid` holds
                // 64 UTF-16 units.
                let has_guid = unsafe {
                    GetVolumeNameForVolumeMountPointW(
                        mount.as_ptr(),
                        guid.as_mut_ptr(),
                        guid.len() as u32,
                    )
                };
                let slice = if has_guid != 0 {
                    &guid[..guid.iter().position(|&c| c == 0).unwrap_or(guid.len())]
                } else {
                    &mount[..mount.iter().position(|&c| c == 0).unwrap_or(mount.len())]
                };
                return String::from_utf16_lossy(slice).to_ascii_lowercase();
            }
        }
        dir.canonicalize()
            .unwrap_or_else(|_| dir.to_path_buf())
            .to_string_lossy()
            .to_ascii_lowercase()
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let Ok(m) = std::fs::metadata(dir) {
            return format!("dev:{}", m.dev());
        }
        dir.canonicalize()
            .unwrap_or_else(|_| dir.to_path_buf())
            .to_string_lossy()
            .into_owned()
    }
    #[cfg(not(any(windows, unix)))]
    {
        dir.to_string_lossy().into_owned()
    }
}

/// Room for the CONVERTED mzMLs, accumulated per volume they are actually written to.
///
/// `raw::ensure_mzml` puts each converted mzML beside its input when that directory is
/// writable, and only falls back to the output directory otherwise. Multiple vendor inputs
/// on the same volume coexist as mzMLs, so their estimated converted sizes are summed per
/// volume rather than checked one file at a time. Returns one warning per volume whose
/// cumulative need exceeds its free space; an unreadable volume returns nothing rather than
/// a false alarm.
///
/// The multiplier is deliberately modest: an mzML is typically two to four times its
/// vendor file (the AIF `.raw` measured 887 MB against 664 MB from
/// ThermoRawFileParser and 1.10 GB from msconvert), so 4 is the pessimistic end of
/// what was actually observed rather than a guess.
pub fn conversion_space(inputs: &[String]) -> Vec<String> {
    let mut writable_cache: HashMap<PathBuf, bool> = HashMap::new();
    let mut check_writable = |dir: &Path| -> bool {
        if let Some(&ok) = writable_cache.get(dir) {
            return ok;
        }
        let ok = is_writable(dir);
        writable_cache.insert(dir.to_path_buf(), ok);
        ok
    };
    conversion_space_with(inputs, &mut check_writable, &volume_key, &free_space)
}

fn conversion_space_with(
    inputs: &[String],
    writable: &mut dyn FnMut(&Path) -> bool,
    volume: &dyn Fn(&Path) -> String,
    free: &dyn Fn(&Path) -> Option<u64>,
) -> Vec<String> {
    const MZML_SIZE_MULTIPLE: u64 = 4;

    struct VolumeBucket {
        sample_dir: PathBuf,
        names: Vec<String>,
        total_need: u64,
    }

    let mut index_by_vol: HashMap<String, usize> = HashMap::new();
    let mut buckets: Vec<VolumeBucket> = Vec::new();

    for input in inputs {
        let p = Path::new(input);
        let ext = p
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        // mzML needs no conversion, so no extra space, and neither does a diaPASEF `.d`,
        // which the engine reads natively and never writes an mzML for.
        if !matches!(ext.as_str(), "raw" | "d" | "wiff" | "wiff2")
            || crate::thermo::needs(input) == crate::thermo::Needs::Nothing
        {
            continue;
        }
        let dir = match p.parent() {
            Some(d) if !d.as_os_str().is_empty() => d,
            _ => Path::new("."),
        };
        // Only the beside-the-input case: if that directory is not writable the
        // engine uses the output directory, which `disk` already covers.
        if !writable(dir) {
            continue;
        }
        let need = input_size(input).saturating_mul(MZML_SIZE_MULTIPLE);
        let name = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let vol = volume(dir);
        if let Some(&idx) = index_by_vol.get(&vol) {
            let b = &mut buckets[idx];
            b.names.push(name);
            b.total_need = b.total_need.saturating_add(need);
        } else {
            let idx = buckets.len();
            index_by_vol.insert(vol, idx);
            buckets.push(VolumeBucket {
                sample_dir: dir.to_path_buf(),
                names: vec![name],
                total_need: need,
            });
        }
    }

    let mut out = Vec::new();
    let gb = |b: u64| format!("{:.1} GB", b as f64 / 1e9);
    for bucket in buckets {
        let Some(avail) = free(&bucket.sample_dir) else {
            continue;
        };
        if bucket.total_need > avail {
            if bucket.names.len() == 1 {
                out.push(format!(
                    "Converting {} to mzML needs roughly {} beside it, on a drive with {} \
                     free. The conversion writes next to the input, not into the results \
                     folder.",
                    bucket.names[0],
                    gb(bucket.total_need),
                    gb(avail)
                ));
            } else {
                out.push(format!(
                    "Converting {} files on the same drive to mzML needs roughly {} in all, \
                     on a drive with {} free. The conversion writes next to the inputs, not \
                     into the results folder.",
                    bucket.names.len(),
                    gb(bucket.total_need),
                    gb(avail)
                ));
            }
        }
    }
    out
}

/// The same estimate for several inputs, whose intermediates coexist.
///
/// A pooled experiment writes every run's artifacts under one output directory and
/// keeps them, so the input size that matters is the sum. Sizing from one file would
/// understate an eight-run experiment roughly eightfold, and the engine cannot
/// resume: running out of space at hour three loses all of it.
///
/// A directory input (Bruker/Agilent `.d`, Waters `.raw`) has its contents summed
/// recursively up to four levels deep, and a SCIEX `.wiff` includes its `.wiff.scan`
/// companion (`input_size`).
pub fn disk_multi(inputs: &[String], out_dir: &str) -> Disk {
    let input: u64 = inputs
        .iter()
        .map(|p| input_size(p))
        .fold(0, u64::saturating_add);
    let estimate = input.saturating_mul(OUTPUT_SIZE_MULTIPLE);

    match free_space(Path::new(out_dir)) {
        Some(free) => Disk {
            input_bytes: input,
            estimated_output_bytes: estimate,
            free_bytes: free,
            enough: free >= estimate,
            unknown: false,
        },
        None => Disk {
            input_bytes: input,
            estimated_output_bytes: estimate,
            free_bytes: 0,
            enough: true,
            unknown: true,
        },
    }
}

/// Peaks per MS2 spectrum for the chosen file, from the engine.
///
/// The interface shows this next to the peak cap. `docs/04_convert.md` is emphatic
/// that a cap is acquisition-specific: on one 50-window Orbitrap DIA run a 300-peak
/// cap discarded 78.6% of MS2 peaks and cost 60% of the peptides. The application
/// has the file, so it can answer the question instead of asking a user to guess.
pub fn peak_census(mzml: &str) -> Result<serde_json::Value, String> {
    peak_census_of(mzml, 2000)
}

/// [`peak_census`] of the first `max_spectra` spectra of the file.
pub fn peak_census_of(mzml: &str, max_spectra: usize) -> Result<serde_json::Value, String> {
    let (exe, _) = crate::engine::resolve()?;
    let mut cmd = crate::engine::command(&exe);
    // Every engine invocation gets the same environment; see `components::stamp_env`.
    crate::components::stamp_env(&mut cmd);
    let out = cmd
        .args(["peak-census", "--mzml", mzml, "--max-spectra"])
        .arg(max_spectra.to_string())
        .output()
        .map_err(|e| format!("could not run the engine: {e}"))?;
    serde_json::from_slice(&out.stdout).map_err(|_| {
        String::from_utf8_lossy(&out.stderr)
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("the engine could not read this mzML")
            .trim()
            .to_string()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_space_is_readable_for_a_directory_that_exists() {
        let d = disk(
            "does-not-exist.mzML",
            &std::env::temp_dir().display().to_string(),
        );
        // The input is missing, so the estimate is zero and there is trivially room;
        // what this asserts is that the free-space probe itself works on this
        // platform, because a silent `unknown` would disable the check for everyone.
        assert!(!d.unknown, "free space could not be read on this platform");
        assert!(d.free_bytes > 0, "a real volume reports some free space");
    }

    #[test]
    fn a_missing_output_directory_still_reports_its_volume() {
        // The directory a user picks usually does not exist yet.
        let missing = std::env::temp_dir().join("mumdia_no_such_dir_12345/deeper");
        let d = disk("does-not-exist.mzML", &missing.display().to_string());
        assert!(!d.unknown, "the nearest existing ancestor should answer");
    }

    #[test]
    fn the_estimate_scales_with_the_input() {
        let f = std::env::temp_dir().join("mumdia_preflight_probe.bin");
        std::fs::write(&f, vec![0u8; 1024]).unwrap();
        let d = disk(
            &f.display().to_string(),
            &std::env::temp_dir().display().to_string(),
        );
        assert_eq!(d.input_bytes, 1024);
        assert_eq!(d.estimated_output_bytes, 1024 * OUTPUT_SIZE_MULTIPLE);
        let _ = std::fs::remove_file(&f);
    }

    #[test]
    fn parse_df_available_handles_spaces_in_filesystem_mount_percent_and_wrapped_lines() {
        let standard = "\
Filesystem     1024-blocks      Used Available Capacity Mounted on
/dev/sda1        100000000  40000000  60000000      40% /
";
        assert_eq!(parse_df_available(standard), Some(60_000_000 * 1024));

        let spaces = "\
Filesystem     1024-blocks      Used Available Capacity Mounted on
//my server/data share 2000 500 1500 25% /mnt/my data drive
";
        assert_eq!(parse_df_available(spaces), Some(1500 * 1024));

        let pct_mount = "\
Filesystem 1024-blocks Used Available Capacity Mounted on
/dev/sdb1 5000 2000 3000 40% /mnt/100%
";
        assert_eq!(parse_df_available(pct_mount), Some(3000 * 1024));

        let pct_mount_with_space = "\
Filesystem 1024-blocks Used Available Capacity Mounted on
/dev/sdb1 5000 2000 3000 40% /mnt/foo 100%
";
        assert_eq!(parse_df_available(pct_mount_with_space), Some(3000 * 1024));

        let wrapped = "\
Filesystem 1024-blocks Used Available Capacity Mounted on
/dev/mapper/very-long-volume-group-name-here
    8192 2048 6144 25% /data
";
        assert_eq!(parse_df_available(wrapped), Some(6144 * 1024));

        assert_eq!(parse_df_available(""), None);
        assert_eq!(
            parse_df_available("Filesystem 1024-blocks Used Available Capacity Mounted on\n"),
            None
        );
    }

    #[test]
    fn free_space_handles_empty_path_and_file_path() {
        assert_eq!(free_space(Path::new("")), None);
        let f =
            std::env::temp_dir().join(format!("mumdia_preflight_file_{}.bin", std::process::id()));
        std::fs::write(&f, b"x").unwrap();
        let avail = free_bytes(&f);
        let _ = std::fs::remove_file(&f);
        assert!(avail.is_some_and(|b| b > 0));
    }

    #[test]
    fn wiff_input_size_includes_sibling_wiff_scan_but_wiff2_does_not() {
        let dir =
            std::env::temp_dir().join(format!("mumdia_preflight_wiff_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let wiff = dir.join("run.wiff");
        let wiff_scan = dir.join("run.wiff.scan");
        let wiff2 = dir.join("run.wiff2");
        let wiff2_scan = dir.join("run.wiff2.scan");
        std::fs::write(&wiff, vec![0u8; 128]).unwrap();
        std::fs::write(&wiff_scan, vec![0u8; 4096]).unwrap();
        std::fs::write(&wiff2, vec![0u8; 256]).unwrap();
        std::fs::write(&wiff2_scan, vec![0u8; 4096]).unwrap();

        let wiff_str = wiff.display().to_string();
        let wiff2_str = wiff2.display().to_string();
        assert_eq!(input_size(&wiff_str), 4224);
        let d = disk_multi(&[wiff_str], &dir.display().to_string());
        assert_eq!(d.input_bytes, 4224);
        assert_eq!(d.estimated_output_bytes, 4224 * OUTPUT_SIZE_MULTIPLE);
        assert_eq!(input_size(&wiff2_str), 256);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn conversion_space_accumulates_cumulatively_per_volume() {
        let root =
            std::env::temp_dir().join(format!("mumdia_preflight_conv_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir_a = root.join("a");
        let dir_b = root.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        let r1 = dir_a.join("r1.raw");
        let r2 = dir_a.join("r2.raw");
        let skip_mzml = dir_a.join("skip.mzML");
        let r3 = dir_b.join("r3.raw");
        let s1 = dir_b.join("s1.wiff");
        let s1_scan = dir_b.join("s1.wiff.scan");
        std::fs::write(&r1, vec![0u8; 2000]).unwrap();
        std::fs::write(&r2, vec![0u8; 2000]).unwrap();
        std::fs::write(&skip_mzml, vec![0u8; 5000]).unwrap();
        std::fs::write(&r3, vec![0u8; 2000]).unwrap();
        std::fs::write(&s1, vec![0u8; 1000]).unwrap();
        std::fs::write(&s1_scan, vec![0u8; 2000]).unwrap();

        let s = |p: &Path| p.display().to_string();

        // Two 2000 B .raw files -> 8000 B each; same volume with 10_000 B free warns once.
        let same_vol = conversion_space_with(
            &[s(&r1), s(&r2)],
            &mut |_| true,
            &|_| "vol-shared".to_string(),
            &|_| Some(10_000),
        );
        assert_eq!(same_vol.len(), 1, "{same_vol:?}");
        assert!(
            same_vol[0].contains("Converting 2 files on the same drive"),
            "{}",
            same_vol[0]
        );

        // Same size files on different volumes with 10_000 B free each fit without warning.
        let diff_vol = conversion_space_with(
            &[s(&r1), s(&r3)],
            &mut |_| true,
            &|d| d.to_string_lossy().into_owned(),
            &|_| Some(10_000),
        );
        assert!(diff_vol.is_empty(), "{diff_vol:?}");

        // Single file exceeding free space keeps the single-file warning text.
        let single =
            conversion_space_with(&[s(&r1)], &mut |_| true, &|_| "vol-a".to_string(), &|_| {
                Some(5_000)
            });
        assert_eq!(single.len(), 1, "{single:?}");
        assert!(
            single[0].contains("Converting r1.raw to mzML needs roughly"),
            "{}",
            single[0]
        );

        // Unwritable directory and .mzML inputs are skipped.
        let unwritable = conversion_space_with(
            &[s(&r1), s(&r2)],
            &mut |_| false,
            &|_| "vol-a".to_string(),
            &|_| Some(1),
        );
        assert!(unwritable.is_empty(), "{unwritable:?}");
        let mzml_only = conversion_space_with(
            &[s(&skip_mzml)],
            &mut |_| true,
            &|_| "vol-a".to_string(),
            &|_| Some(1),
        );
        assert!(mzml_only.is_empty(), "{mzml_only:?}");

        // .wiff (1000 B) + .wiff.scan (2000 B) -> 12_000 B need > 10_000 B free.
        let wiff =
            conversion_space_with(&[s(&s1)], &mut |_| true, &|_| "vol-b".to_string(), &|_| {
                Some(10_000)
            });
        assert_eq!(wiff.len(), 1, "{wiff:?}");
        assert!(
            wiff[0].contains("Converting s1.wiff to mzML needs roughly"),
            "{}",
            wiff[0]
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
