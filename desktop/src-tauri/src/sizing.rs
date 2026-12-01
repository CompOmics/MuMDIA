//! What this machine can search at once: its memory, the size of the chosen search space,
//! and the window-group (band) plan the Search tab proposes from the two.
//!
//! The band plan is a proposal, not a measurement. Its memory model is fitted to the
//! measured peaks of `docs/33_window_groups.md` (about 4 GB fixed per band plus about 2 GB
//! per million library precursors in the band: a 44.6M-precursor band of the 203M
//! immunopeptidomics library peaked at 96 GB, the unbanded 10.9M HYE library at 16.5 GiB),
//! which is conservative on tryptic data and about right on dense immunopeptidomics data.
//! Bands do not change what is identified once the calibration is pooled (docs/33 section
//! 8); they cost repeated fixed work, which is why the plan bands only when the unbanded
//! search would not fit.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Fixed memory of one band, GB: the run's decoded spectra, the band's fragment index and
/// the accumulator.
const BAND_FIXED_GB: f64 = 4.0;
/// Memory per million library precursors searched in one band, GB.
const GB_PER_MILLION_PRECURSORS: f64 = 2.0;
/// Beyond about 64 bands extra bands cost CPU and no memory worth having (docs/33 section 8),
/// and a band cannot be smaller than one isolation window.
const MAX_BANDS: usize = 64;
/// Distinct peptides tracked exactly before the estimate stops deduplicating.
const DEDUP_LIMIT: usize = 40_000_000;

/// The machine the search would run on.
#[derive(Clone, Debug, Serialize)]
pub struct Machine {
    pub total_memory_bytes: Option<u64>,
    pub threads: usize,
}

pub fn machine() -> Machine {
    Machine {
        total_memory_bytes: total_memory_bytes(),
        threads: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
    }
}

/// Physical memory, or the cgroup limit when a container imposes a smaller one.
pub fn total_memory_bytes() -> Option<u64> {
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
            return Some(s.total_phys);
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        let total = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| parse_meminfo_total(&m));
        let limit = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        match (total, limit) {
            (Some(t), Some(l)) => Some(t.min(l)),
            (t, _) => t,
        }
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        String::from_utf8_lossy(&out.stdout).trim().parse().ok()
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_meminfo_total(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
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
    /// charge states whose approximate m/z lies inside ([`charges_in_range`]).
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
    let all = (req.max_charge.saturating_sub(req.min_charge) + 1) as f64;
    if req.precursor_mz_min.is_none() && req.precursor_mz_max.is_none() {
        return all;
    }
    let (lo, hi) = (
        req.precursor_mz_min.unwrap_or(f64::NEG_INFINITY),
        req.precursor_mz_max.unwrap_or(f64::INFINITY),
    );
    let mass = len as f64 * MEAN_RESIDUE_MASS + TERMINI_MASS;
    (req.min_charge.max(1)..=req.max_charge)
        .filter(|&z| {
            let mz = (mass + z as f64 * CHARGE_MASS) / z as f64;
            mz >= lo && mz <= hi
        })
        .count() as f64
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
}

pub fn estimate(req: &SpaceRequest, engine: Option<&Path>) -> Space {
    let m = machine();
    let (precursors, peptides, exact, reason) = match req.mode.as_str() {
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
            Some(f) => match fasta_space(Path::new(f), req) {
                Ok((pep, prec)) => (Some(prec), Some(pep), false, None),
                Err(e) => (None, None, false, Some(e)),
            },
        },
    };
    // The engine refuses the prescreen on diaPASEF input (`refuse_unsupported_on_4d`), so
    // nothing is dropped before such a search and the plan sizes the whole library.
    let keep = if req.diapasef || !req.keep_fraction.is_finite() {
        1.0
    } else {
        req.keep_fraction.clamp(0.0, 1.0)
    };
    let searched = precursors.map(|p| (p as f64 * keep).round() as u64);
    let threads = req.threads.filter(|&t| t > 0).unwrap_or(m.threads);
    let plan = band_plan(searched, m.total_memory_bytes, threads);
    let plan = if req.diapasef {
        in_one_piece(plan, req.mode == "library")
    } else {
        plan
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

/// Rows of a library precursor table, from the engine's footer-only `inspect`.
fn library_rows(engine: &Path, table: &str) -> Result<u64, String> {
    let mut cmd = crate::engine::command(engine);
    crate::components::stamp_env(&mut cmd);
    let out = cmd
        .args(["inspect", table])
        .output()
        .map_err(|e| format!("could not run the engine: {e}"))?;
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|l| l.strip_prefix("rows: "))
        .and_then(|n| n.trim().parse().ok())
        .ok_or_else(|| "The engine could not read this precursor table.".to_string())
}

/// Distinct target peptides and library precursors (targets plus their decoys) a FASTA
/// gives under the Search tab's digest and modification settings.
///
/// Mirrors the native digest closely enough for sizing, not exactly: the chosen cleavage
/// rule (Trypsin/P by default) with the configured missed cleavages, or every window of the
/// length range under a non-specific rule; N-terminal methionine excision (the default),
/// every charge in range, and one paired decoy per target peptidoform. Each distinct peptide's modified forms are counted exactly: with `a_i`
/// variable alternatives at site `i`, the forms with at most `k` modified sites are the
/// elementary symmetric polynomials `e_0..e_k` of the `a_i`, summed.
pub fn fasta_space(path: &Path, req: &SpaceRequest) -> Result<(u64, u64), String> {
    let text = std::fs::read(path).map_err(|e| format!("could not read the FASTA: {e}"))?;
    let rule = crate::enzymes::Rule::parse(&crate::enzymes::resolve(
        &req.enzyme,
        req.cleavage_rule.as_deref(),
    )?)?;
    let mut alternatives = [0u32; 256];
    // N-terminal alternatives: on every peptide, and on a peptide that starts a protein.
    let (mut n_term_any, mut n_term_protein) = (0u32, 0u32);
    for m in &req.variable {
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
    // Peptide hash -> whether a protein starts with it. The engine's flag is an OR over
    // every occurrence, so a later occurrence at a protein N-terminus adds the forms the
    // first, internal one did not count.
    let mut seen: HashMap<u64, bool> = HashMap::new();
    let mut dedup = true;
    let mut peptides = 0u64;
    let mut forms = 0f64;
    let forms_of = |pep: &[u8], starts: bool| {
        let n_term = n_term_any + if starts { n_term_protein } else { 0 };
        modified_forms(pep, &alternatives, req.max_variable_mods, n_term)
    };
    let mut count = |pep: &[u8], starts: bool| {
        if dedup {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            pep.hash(&mut h);
            let key = h.finish();
            if let Some(flag) = seen.get_mut(&key) {
                if starts && !*flag && n_term_protein > 0 {
                    *flag = true;
                    forms += (forms_of(pep, true) - forms_of(pep, false))
                        * charges_in_range(pep.len(), req);
                }
                return;
            }
            seen.insert(key, starts);
            if seen.len() >= DEDUP_LIMIT {
                dedup = false;
            }
        }
        peptides += 1;
        forms += forms_of(pep, starts) * charges_in_range(pep.len(), req);
    };
    for seq in proteins(&text) {
        digest(&seq, req, &rule, &mut count);
    }
    // `forms` already counts each form once per charge state the precursor m/z limits
    // keep; two labels.
    let precursors = (forms * 2.0).round() as u64;
    Ok((peptides, precursors))
}

fn proteins(text: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    for line in text.split(|&b| b == b'\n') {
        if line.first() == Some(&b'>') {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            continue;
        }
        cur.extend(
            line.iter()
                .filter(|b| b.is_ascii_alphabetic())
                .map(|b| b.to_ascii_uppercase()),
        );
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// The peptides of one protein under `rule`: the spans between its sites with up to
/// `missed_cleavages` missed cleavages and N-terminal Met excision, or every window of the
/// length range when the rule cuts every bond. Each comes with whether it starts the
/// protein: at position 0, or at 1 after an initiator methionine (the engine's
/// `protein_n_term` flag under the default Met excision).
fn digest(
    seq: &[u8],
    req: &SpaceRequest,
    rule: &crate::enzymes::Rule,
    emit: &mut impl FnMut(&[u8], bool),
) {
    let starts_protein = |from: usize| from == 0 || (from == 1 && seq.first() == Some(&b'M'));
    if rule.is_non_specific() {
        for start in 0..seq.len() {
            for end in (start + req.min_len)..=(start + req.max_len).min(seq.len()) {
                emit(&seq[start..end], starts_protein(start));
            }
        }
        return;
    }
    let sites = rule.sites(seq);
    if req.semi_specific {
        return digest_semi(seq, req, &sites, emit);
    }
    let mut starts: Vec<(usize, usize)> = (0..sites.len() - 1).map(|s| (s, sites[s])).collect();
    if seq.first() == Some(&b'M') && sites.len() > 1 && sites[1] > 1 {
        // The Met-excised forms of the N-terminal peptides start at residue 1.
        starts.push((0, 1));
    }
    for (s, from) in starts {
        for end in (s + 1)..sites.len().min(s + 2 + req.missed_cleavages) {
            let len = sites[end] - from;
            if len >= req.min_len && len <= req.max_len {
                emit(&seq[from..sites[end]], starts_protein(from));
            }
        }
    }
}

/// The engine's semi-specific digest (`digest_semi` in its `stages/digest.rs`): every span of
/// the length range with at most `missed_cleavages` sites inside that starts at a site (or at
/// residue 1 after an initiator methionine) or ends at one; each span once.
fn digest_semi(
    seq: &[u8],
    req: &SpaceRequest,
    sites: &[usize],
    emit: &mut impl FnMut(&[u8], bool),
) {
    let n = seq.len();
    let mut is_site = vec![false; n + 1];
    for &s in sites {
        is_site[s] = true;
    }
    let mut n_specific = is_site.clone();
    if n > 1 && seq[0] == b'M' {
        n_specific[1] = true;
    }
    let starts_protein = |from: usize| from == 0 || (from == 1 && seq[0] == b'M');
    for start in (0..n).filter(|&s| n_specific[s]) {
        let mut missed = 0;
        for end in (start + 1)..=n.min(start + req.max_len) {
            if end - start >= req.min_len {
                emit(&seq[start..end], starts_protein(start));
            }
            missed += is_site[end] as usize;
            if missed > req.missed_cleavages {
                break;
            }
        }
    }
    for end in (1..=n).filter(|&e| is_site[e]) {
        let mut missed = 0;
        for start in (end.saturating_sub(req.max_len)..end).rev() {
            if end - start >= req.min_len && !n_specific[start] {
                emit(&seq[start..end], false);
            }
            missed += is_site[start] as usize;
            if missed > req.missed_cleavages {
                break;
            }
        }
    }
}

/// The modified forms of `pep` with at most `max_var` variable sites; `n_term` is the
/// number of N-terminal alternatives that apply to it, one more site when nonzero.
fn modified_forms(pep: &[u8], alternatives: &[u32; 256], max_var: usize, n_term: u32) -> f64 {
    let mut e = vec![0f64; max_var + 1];
    e[0] = 1.0;
    let sites = std::iter::once(n_term).chain(pep.iter().map(|&aa| alternatives[aa as usize]));
    for a in sites {
        let a = a as f64;
        if a > 0.0 {
            for j in (1..=max_var).rev() {
                e[j] += e[j - 1] * a;
            }
        }
    }
    e.iter().sum()
}

/// The proposed plan for `precursors` library precursors on a machine with `memory` bytes.
pub fn band_plan(precursors: Option<u64>, memory: Option<u64>, threads: usize) -> BandPlan {
    let total_gb = memory.map(|b| b as f64 / 1e9);
    // Leave room for the operating system and the rest of the desktop: 60% of the memory,
    // and never more than all of it but 6 GB.
    let budget_gb = total_gb
        .map(|t| (0.6 * t).min(t - 6.0).max(1.0))
        .unwrap_or(0.0);
    let (Some(p), Some(total)) = (precursors, total_gb) else {
        return BandPlan {
            bands: 1,
            parallel: 1,
            budget_gb,
            unbanded_gb: None,
            band_gb: None,
            note: if memory.is_none() {
                "The memory of this machine could not be read, so no bands are proposed.".into()
            } else {
                "No search-space size yet, so no bands are proposed.".into()
            },
        };
    };
    let millions = p as f64 / 1e6;
    let unbanded = BAND_FIXED_GB + GB_PER_MILLION_PRECURSORS * millions;
    if unbanded <= budget_gb {
        return BandPlan {
            bands: 1,
            parallel: 1,
            budget_gb,
            unbanded_gb: Some(unbanded),
            band_gb: Some(unbanded),
            note: format!(
                "About {unbanded:.0} GB unbanded fits in the {budget_gb:.0} GB this {total:.0} GB \
                 machine can give a search, so it is not split."
            ),
        };
    }
    let room = budget_gb - BAND_FIXED_GB;
    let mut bands = if room >= GB_PER_MILLION_PRECURSORS {
        (GB_PER_MILLION_PRECURSORS * millions / room).ceil() as usize
    } else {
        millions.ceil() as usize
    };
    bands = bands.clamp(2, MAX_BANDS);
    let band_gb = BAND_FIXED_GB + GB_PER_MILLION_PRECURSORS * millions / bands as f64;
    // Bands at a time: as many as the budget holds, below the thread count (a band in
    // flight parks one worker, docs/33 section 8) and with at least four threads each.
    let by_threads = (threads / 4).max(1).min(threads.saturating_sub(1).max(1));
    let parallel = ((budget_gb / band_gb).floor() as usize).clamp(1, bands.min(by_threads));
    let mut note = format!(
        "About {unbanded:.0} GB unbanded exceeds the {budget_gb:.0} GB this {total:.0} GB machine \
         can give a search: {bands} bands of about {band_gb:.0} GB each, {parallel} at a time."
    );
    if band_gb > budget_gb {
        note.push_str(
            " Even the smallest useful band may not fit; consider a prescreen before prediction \
             or a smaller search space.",
        );
    }
    BandPlan {
        bands,
        parallel,
        budget_gb,
        unbanded_gb: Some(unbanded),
        band_gb: Some(band_gb),
        note,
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
/// `extract.windows_in_flight`, a memory setting with identical output, which bounds
/// extraction's fragment-peak matches, the largest part of a diaPASEF search's memory
/// (docs/35_diapasef.md section 16). `library` says the size is an existing library's, which
/// the Search screen's digest fields do not change, so the advice is a smaller library.
pub fn in_one_piece(plan: BandPlan, library: bool) -> BandPlan {
    const WHY: &str = "diaPASEF spectra are searched in one piece: the engine does not split \
                       them into bands yet.";
    let smaller = if library {
        "a smaller library (built with fewer variable modifications, missed cleavages or \
         charges)"
    } else {
        "a smaller search space (fewer variable modifications, missed cleavages or charges)"
    };
    let note = match plan.unbanded_gb {
        Some(gb) if gb > plan.budget_gb => format!(
            "{WHY} About {gb:.0} GB estimated, more than the {:.0} GB this machine can give a \
             search, so it may run out of memory. Setting extract.windows_in_flight to 1 \
             (Settings) lowers the memory extraction needs without changing the results; \
             {smaller} or a machine with more memory also helps.",
            plan.budget_gb
        ),
        Some(gb) => format!(
            "{WHY} About {gb:.0} GB estimated, within the {:.0} GB this machine can give a \
             search.",
            plan.budget_gb
        ),
        None => format!("{WHY} {}", plan.note),
    };
    BandPlan {
        bands: 1,
        parallel: 1,
        band_gb: plan.unbanded_gb,
        note,
        ..plan
    }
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
        }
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
        let dir = std::env::temp_dir().join(format!("mumdia-sizing-mz-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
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
        let dir = std::env::temp_dir().join(format!("mumdia-sizing-nt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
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
        let dir = std::env::temp_dir().join(format!("mumdia-sizing-ns-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("t.fasta");
        std::fs::write(
            &f,
            ">a
ACDEFGHIKLMN
>b
ACDEFGHIKL
",
        )
        .unwrap();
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
        let dir = std::env::temp_dir().join(format!("mumdia-sizing-pre-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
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
        let dir = std::env::temp_dir().join(format!("mumdia-sizing-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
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
        // 10.9M precursors (HYE) on a 128 GB machine.
        let p = band_plan(Some(10_900_000), Some(128_000_000_000), 32);
        assert_eq!((p.bands, p.parallel), (1, 1));
    }

    #[test]
    fn a_large_library_is_split_to_fit_the_budget() {
        // 203M precursors (immunopeptidomics) on a 128 GB desktop: 60% is 76.8 GB, so
        // bands of about 74 GB, ceil(406 / 72.8) = 6 of them, one at a time.
        let p = band_plan(Some(203_000_000), Some(128_000_000_000), 32);
        assert_eq!(p.bands, 6);
        assert_eq!(p.parallel, 1);
        assert!(p.band_gb.unwrap() <= p.budget_gb);
        // On a 1 TB host the same library needs fewer bands and runs several at once.
        let big = band_plan(Some(203_000_000), Some(1_000_000_000_000), 128);
        assert_eq!(big.bands, 1);
        let mid = band_plan(Some(203_000_000), Some(512_000_000_000), 128);
        assert_eq!(mid.bands, 2);
        assert_eq!(mid.parallel, 1);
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
        // A phospho search space on a 68 GB desktop: 60% is 40.8 GB, so about 60M
        // precursors would be split into 4 bands, one at a time. The engine refuses that on
        // diaPASEF input, so the plan is one band and the note says it may not fit.
        let split = band_plan(Some(60_000_000), Some(68_000_000_000), 24);
        assert_eq!((split.bands, split.parallel), (4, 1));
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
        assert!(p.note.contains("may run out of memory"), "{}", p.note);
        assert!(p.note.contains("a smaller search space"), "{}", p.note);
        // The lever that works on diaPASEF input, since bands do not.
        assert!(
            p.note.contains("extract.windows_in_flight to 1"),
            "{}",
            p.note
        );
        // An existing library's size does not follow the Search screen's digest fields, so
        // the advice is a smaller library.
        let lib = in_one_piece(split.clone(), true);
        assert!(lib.note.contains("a smaller library"), "{}", lib.note);
        assert!(!lib.note.contains("search space"), "{}", lib.note);
        // A search that fits is one band as before, with no warning.
        let fits = in_one_piece(
            band_plan(Some(10_900_000), Some(128_000_000_000), 32),
            false,
        );
        assert_eq!((fits.bands, fits.parallel), (1, 1));
        assert!(fits.note.contains("within the"), "{}", fits.note);
        assert!(!fits.note.contains("run out of memory"), "{}", fits.note);
        assert!(!fits.note.contains("windows_in_flight"), "{}", fits.note);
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
        // A frontend from before the flag, or a search without spectra, plans as before.
        let r: SpaceRequest = serde_json::from_str(r#"{"mode": "fasta"}"#).unwrap();
        assert!(!r.diapasef);
        let r: SpaceRequest =
            serde_json::from_str(r#"{"mode": "fasta", "diapasef": true}"#).unwrap();
        assert!(r.diapasef);
    }

    #[test]
    fn unknown_memory_proposes_no_bands() {
        let p = band_plan(Some(203_000_000), None, 32);
        assert_eq!(p.bands, 1);
    }

    #[test]
    fn this_machine_reports_its_memory() {
        let m = total_memory_bytes().expect("memory is readable on every supported OS");
        assert!(m > 1_000_000_000, "{m} bytes");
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

    #[test]
    fn meminfo_total_is_read_in_bytes() {
        assert_eq!(
            parse_meminfo_total("MemTotal:       16318408 kB\nMemFree: 1 kB\n"),
            Some(16_318_408 * 1024)
        );
    }
}
