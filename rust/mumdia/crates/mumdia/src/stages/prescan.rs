//! Sequence-tag prescan `mumdia prescan`: keep only the modification-bearing library candidates
//! whose modification-anchored sequence trimers are actually observed in their own isolation
//! window and retention-time range.
//!
//! Purpose. A modification search multiplies the candidate space by the number of modforms per
//! peptide, and most of those hypotheses have no supporting signal in a given run. This stage
//! prunes them per file BEFORE the library is assembled, so extraction and rescoring see a search
//! space sized to the evidence rather than to the enumeration.
//!
//! What it is NOT. The screen cannot discriminate a true modified peptide from its decoy, and it is
//! not meant to. `anchored_tris` emits every trimer in both orientations, and a reverse decoy
//! preserves both composition and precursor m/z, so a decoy's anchored tag set is identical to its
//! target's: a decoy survives exactly when its target does. Measured target:decoy survival ratio is
//! 1.00 to two decimals on every run tested. That is the property that makes this safe, because it
//! leaves target/decoy exchangeability untouched and therefore leaves downstream FDR valid. Treat
//! it as a compute reduction, never as a discriminator.
//!
//! Both labels are screened by the identical criterion, each on its own sequence, m/z and RT
//! window. Screening only targets and then admitting their paired decoys makes the surviving
//! targets signal-enriched while their decoys are signal-blind, which biases the modification's
//! q-values anticonservatively.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use anyhow::Result;
use mumdia_core::config::PrescanConfig;
use mumdia_core::constants::{residue_mass, strip_decoy_prefix};
use mumdia_core::mass::unimod_mass;
use mumdia_core::schema::artifact;
use mumdia_io::report::ArtifactReport;
use mumdia_io::table::{write_table, Col, TableFile};
use rayon::prelude::*;
use serde_json::json;
use tracing::{info, warn};

pub struct PrescanParams<'a> {
    /// `spectra_ms2` for this run.
    pub ms2: &'a str,
    /// `isolation_windows` for this run.
    pub isolation_windows: &'a str,
    /// Library precursors: `candidate_id, peptidoform, precursor_mz, label`.
    pub library_precursors: &'a str,
    /// Per-candidate RT bounds (`candidate_id, rt_lo, rt_hi`), i.e. a `run_windows`-shaped table.
    pub run_windows: &'a str,
    pub out: &'a str,
    pub cfg: &'a PrescanConfig,
    pub config_hash: &'a str,
}

/// Residue alphabet for tags: the 20 standard residues with I/L merged (isobaric, so a mass delta
/// cannot tell them apart), plus one entry per configured modified residue.
///
/// Masses come from the shared model, never a local copy: `residue_mass` for the backbone and
/// `unimod_mass` for the modification delta. A modified residue's tag mass is residue + delta.
struct Alphabet {
    /// Every position anchors (`prescan.anchor_all`): the screen prunes any candidate, not only
    /// modification-bearing ones.
    anchor_all: bool,
    masses: Vec<f64>,
    /// (residue, mod name) -> alphabet index, for the modified entries.
    modded: HashMap<(u8, String), usize>,
    /// residue -> alphabet index, for the unmodified entries.
    plain: HashMap<u8, usize>,
    /// Alphabet indices that count as "the modification of interest" for anchoring.
    anchor: HashSet<usize>,
}

impl Alphabet {
    fn build(cfg: &PrescanConfig) -> Result<Self> {
        // I and L share an index: a residue-mass delta cannot distinguish them, so treating them
        // as distinct would invent tags the spectrum can never confirm or refute.
        const PLAIN: &[u8] = b"GASPVTCLNDQKEMHFRYW";
        let mut masses = Vec::new();
        let mut plain = HashMap::new();
        for &aa in PLAIN {
            let m = residue_mass(aa)
                .ok_or_else(|| anyhow::anyhow!("no residue mass for '{}'", aa as char))?;
            plain.insert(aa, masses.len());
            if aa == b'L' {
                plain.insert(b'I', masses.len());
            }
            masses.push(m);
        }
        let mut modded = HashMap::new();
        let mut anchor = HashSet::new();
        for spec in cfg.mods.iter().chain(cfg.anchor_mods.iter()) {
            let (residue, name) = parse_mod_spec(spec)?;
            let base = residue_mass(residue)
                .ok_or_else(|| anyhow::anyhow!("no residue mass for '{}'", residue as char))?;
            let delta = unimod_mass(&name).ok_or_else(|| {
                anyhow::anyhow!(
                    "prescan.mods/anchor_mods names an unknown modification '{name}'; \
                     add it to the shared mass model rather than hard-coding a delta here"
                )
            })?;
            let key = (residue, name);
            if let std::collections::hash_map::Entry::Vacant(e) = modded.entry(key.clone()) {
                e.insert(masses.len());
                masses.push(base + delta);
            }
        }
        // Anchors are resolved after every mod has an index, so an anchor also listed in `mods`
        // reuses the same entry instead of duplicating it.
        for spec in &cfg.anchor_mods {
            let (residue, name) = parse_mod_spec(spec)?;
            if let Some(&i) = modded.get(&(residue, name)) {
                anchor.insert(i);
            }
        }
        Ok(Alphabet {
            anchor_all: cfg.anchor_all,
            masses,
            modded,
            plain,
            anchor,
        })
    }

    /// Tokenise a ProForma-lite peptidoform into alphabet indices. `None` when the sequence
    /// contains a residue or modification outside the alphabet: such a candidate cannot be tagged
    /// meaningfully, so it is dropped rather than screened on a partial sequence.
    ///
    /// A leading N-terminal group (`[Acetyl]-`) is skipped when the mass model knows it: a tag
    /// is a mass difference between consecutive residues, which a terminal group does not
    /// change, so the candidate is screened on its residues as the unmodified form is. The
    /// group is never an anchor. An unknown group still drops the candidate.
    fn tokenise(&self, pform: &str) -> Option<Vec<usize>> {
        let pform = match pform.strip_prefix('[') {
            Some(rest) => {
                let close = rest.find("]-")?;
                unimod_mass(&rest[..close])?;
                &rest[close + 2..]
            }
            None => pform,
        };
        let b = pform.as_bytes();
        let mut out = Vec::with_capacity(b.len());
        let mut i = 0;
        while i < b.len() {
            let aa = b[i];
            if !aa.is_ascii_alphabetic() {
                return None;
            }
            i += 1;
            if i < b.len() && b[i] == b'[' {
                let end = pform[i..].find(']')? + i;
                let name = &pform[i + 1..end];
                out.push(*self.modded.get(&(aa, name.to_string()))?);
                i = end + 1;
            } else {
                out.push(*self.plain.get(&aa)?);
            }
        }
        Some(out)
    }

    /// Whether an anchored modification sits where no tag can see it or where a reverse decoy
    /// would be screened differently from its target: on the first residue, the last, or the
    /// one before the last. Such a candidate is kept unscreened ([`run`]).
    ///
    /// A tag is a difference between consecutive b or y ions, and those span the residues
    /// `1..=L-2` only: the first residue would need a b0 or the intact precursor, the last a
    /// y0, and neither is a fragment peak. A trimer through either terminus is therefore never
    /// observed for a real peptide, so a modification on the first residue (its only trimer)
    /// or on the last was pruned whatever the spectrum held. And a reverse decoy keeps its
    /// C-terminal residue (`digest::make_decoy`, `make_reverse_decoys.py`), so the first
    /// residue of a target is the one before the last of its decoy: screening one and not the
    /// other, or the two on different trimer counts, is a label-dependent screen. The three
    /// positions map onto themselves under that reversal, so target and decoy pass together.
    ///
    /// Never under `anchor_all`: every candidate has a first residue, and its interior
    /// trimers screen it.
    fn terminal_anchor(&self, idx: &[usize]) -> bool {
        let l = idx.len();
        !self.anchor_all && (0..l).any(|p| (p == 0 || p + 2 >= l) && self.anchor.contains(&idx[p]))
    }

    /// Trimers covering an anchored (modified) position, in both b and y orientation, sorted
    /// and without repeats.
    ///
    /// Anchoring is the point: a trimer elsewhere in the peptide is evidence for the backbone, not
    /// for the modification, and would let unmodified signal keep a modified hypothesis alive.
    ///
    /// No trimer includes the last residue. No spectrum shows one (see
    /// [`Alphabet::terminal_anchor`]), and a reverse decoy keeps that residue while the rest
    /// reverses: with it left out, the decoy's trimers are its target's read backwards, and
    /// since both orientations are emitted the two sets are the same set. With it in, an
    /// anchor three from the end had one trimer more than its decoy's.
    ///
    /// A sorted `Vec` rather than the per-candidate SipHash `HashSet` it was: a candidate holds
    /// a handful of trimers, and the screen only walks them, so building a hash table per
    /// candidate (hundreds of millions of them on a modification-expanded library) cost more
    /// than the membership it served.
    fn anchored_tris(&self, idx: &[usize]) -> Vec<Tri> {
        let mut tris = Vec::new();
        let l = idx.len();
        for p in 0..l {
            if !self.anchor_all && !self.anchor.contains(&idx[p]) {
                continue;
            }
            for a in p.saturating_sub(2)..=p {
                if a + 3 < l {
                    let t = (idx[a] as u32, idx[a + 1] as u32, idx[a + 2] as u32);
                    tris.push(t);
                    tris.push((t.2, t.1, t.0));
                }
            }
        }
        tris.sort_unstable();
        tris.dedup();
        tris
    }
}

fn parse_mod_spec(spec: &str) -> Result<(u8, String)> {
    // "C:Farnesyl" -> (b'C', "Farnesyl")
    let (r, name) = spec.split_once(':').ok_or_else(|| {
        anyhow::anyhow!("prescan mod spec '{spec}' must be RESIDUE:ModName, e.g. C:Farnesyl")
    })?;
    let rb = r.as_bytes();
    if rb.len() != 1 || !rb[0].is_ascii_alphabetic() {
        anyhow::bail!("prescan mod spec '{spec}' has a non-single-residue target '{r}'");
    }
    Ok((rb[0].to_ascii_uppercase(), name.to_string()))
}

/// One trimer tag: three alphabet indices in sequence order.
type Tri = (u32, u32, u32);

/// The isolation windows sorted by lower bound, for "which windows hold this m/z" by binary
/// search. A window holds `m` when `lower <= m && m < upper`, the test the screen always
/// applied; a window with a NaN bound holds nothing under that test and is left out. Every
/// window holding `m` is found, however they overlap or nest (also `stages::shadow`).
pub(crate) struct WindowLookup {
    /// `(lower, upper, window_id)`, ascending by `lower`.
    sorted: Vec<(f64, f64, u32)>,
    /// Running maximum of `upper` over `sorted[..=j]`: once it is `<= m`, no earlier window
    /// can hold `m`.
    upper_max: Vec<f64>,
}

impl WindowLookup {
    pub(crate) fn new(id: &[u32], lower: &[f64], upper: &[f64]) -> WindowLookup {
        let mut sorted: Vec<(f64, f64, u32)> = (0..id.len())
            .filter(|&w| !lower[w].is_nan() && !upper[w].is_nan())
            .map(|w| (lower[w], upper[w], id[w]))
            .collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
        let mut run = f64::NEG_INFINITY;
        let upper_max = sorted
            .iter()
            .map(|w| {
                run = run.max(w.1);
                run
            })
            .collect();
        WindowLookup { sorted, upper_max }
    }

    /// Call `f(window_id)` for every window holding `m`, stopping when `f` returns true.
    pub(crate) fn containing(&self, m: f64, mut f: impl FnMut(u32) -> bool) {
        let k = self.sorted.partition_point(|w| w.0 <= m);
        for j in (0..k).rev() {
            if self.upper_max[j] <= m {
                break;
            }
            let (lo, hi, wid) = self.sorted[j];
            if lo <= m && m < hi && f(wid) {
                return;
            }
        }
    }
}
/// Index cell key: (isolation window id, RT bin).
type Cell = (u32, i64);
/// Observed trimer tags per (isolation window, RT bin).
type ObsIndex = HashMap<Cell, HashSet<Tri>>;

/// Chained charge-1 residue-mass deltas within one spectrum -> observed trimer tags.
///
/// Deliberately permissive: raw peak deltas, no deisotoping and no charge deconvolution. A tag is
/// a cheap necessary condition, and a false tag only fails to prune, whereas a missed tag discards
/// a real candidate irrecoverably.
fn spectrum_trimers(mz: &[f64], alpha: &Alphabet, tol: f64) -> HashSet<Tri> {
    let n = mz.len();
    let mut succ: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
    for (r, &rm) in alpha.masses.iter().enumerate() {
        let mut j0 = 0usize;
        for i in 0..n {
            let lo = mz[i] + rm - tol;
            let hi = mz[i] + rm + tol;
            // mz is ascending, and lo grows with i, so the scan start only moves forward.
            if j0 < i + 1 {
                j0 = i + 1;
            }
            while j0 < n && mz[j0] < lo {
                j0 += 1;
            }
            let mut j = j0;
            while j < n && mz[j] <= hi {
                succ[i].push((j, r as u32));
                j += 1;
            }
        }
    }
    let mut tri = HashSet::new();
    for i in 0..n {
        for &(j, r1) in &succ[i] {
            for &(k, r2) in &succ[j] {
                for &(_, r3) in &succ[k] {
                    tri.insert((r1, r2, r3));
                }
            }
        }
    }
    tri
}

pub fn run(p: PrescanParams) -> Result<u64> {
    let t0 = Instant::now();
    // `--out` must not be one of the inputs. The library is fully read before the
    // survivors table is written, so writing over it replaced a complete precursor
    // library with a two-column list and exited 0.
    mumdia_io::refuse_output_over_input(
        p.out,
        &[
            ("--lib-precursors", p.library_precursors),
            ("--run-windows", p.run_windows),
            ("--ms2", p.ms2),
            ("--isolation-windows", p.isolation_windows),
        ],
    )?;
    let alpha = Alphabet::build(p.cfg)?;
    if alpha.anchor.is_empty() && !alpha.anchor_all {
        anyhow::bail!(
            "prescan.anchor_mods is empty, so no candidate can ever be anchored and every \
             modified candidate would be discarded; list the modifications to screen for, \
             or set prescan.anchor_all to screen every candidate on every trimer"
        );
    }
    if alpha.anchor_all {
        info!("prescan: anchor_all is set; every candidate is screened on every trimer of its sequence");
    }

    // The bin width divides every retention time. `Config::validate` refuses a value that is
    // not positive, but this stage is also a library call: a zero puts every spectrum in
    // one saturated bin and a negative one reverses them, with no error.
    let bin = p.cfg.rt_bin_s;
    if !(bin > 0.0 && bin.is_finite()) {
        anyhow::bail!("prescan.rt_bin_s must be a positive number of seconds, got {bin}");
    }

    // ---- observed tag index, parallel over spectra ----
    // The peak lists as one buffer each, not one allocation per spectrum.
    let ms2 = TableFile::open(p.ms2)?;
    crate::spectra::refuse_thinned(&ms2)?;
    let wid = ms2.u32("window_id")?;
    let rts = ms2.f64("rt_seconds")?;
    let (mz_off, mz_val) = ms2.list_f32_flat("mz")?;
    let (int_off, int_val) = ms2.list_f32_flat("intensity")?;
    let top = p.cfg.top_peaks;
    let tol = p.cfg.tol_da;

    let per_spectrum: Vec<(Cell, HashSet<Tri>)> = (0..ms2.nrows)
        .into_par_iter()
        .filter_map(|s| {
            // A spectrum without a retention time is in no bin (`NaN as i64` is 0, the
            // first bin of the run).
            if !rts[s].is_finite() {
                return None;
            }
            let raw = &mz_val[mz_off[s]..mz_off[s + 1]];
            if raw.len() < 4 {
                return None;
            }
            // Keep the `top` most intense peaks, then sort by m/z: the delta scan needs ascending
            // m/z, and the intensity cut bounds the O(peaks^2) edge search.
            let mut peaks: Vec<(f64, f32)> = raw
                .iter()
                .zip(int_val[int_off[s]..int_off[s + 1]].iter())
                .map(|(&m, &i)| (m as f64, i))
                .collect();
            if top > 0 && peaks.len() > top {
                // Tie-break by ascending m/z, not by whatever the sort happens to do. The cut is
                // deep in the peak distribution (median ~1300 peaks per spectrum here), so the
                // 150th and 151st peaks are often near-equal in intensity and the choice between
                // them is arbitrary. Measured: moving the cut by ONE peak changes the survivor set
                // by 3.2%, so an unspecified tie order would make reruns differ by more than most
                // parameter changes. Deterministic ordering is required wherever floats are
                // reduced; this is the same rule applied to peak selection.
                peaks.sort_unstable_by(|a, b| {
                    crate::stats::cmp_desc_nan_last_f32(a.1, b.1).then(a.0.total_cmp(&b.0))
                });
                peaks.truncate(top);
            }
            peaks.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let mz: Vec<f64> = peaks.into_iter().map(|(m, _)| m).collect();
            let tri = spectrum_trimers(&mz, &alpha, tol);
            if tri.is_empty() {
                return None;
            }
            Some(((wid[s], (rts[s] / bin).floor() as i64), tri))
        })
        .collect();
    let mut obs: ObsIndex = HashMap::new();
    for (k, v) in per_spectrum {
        obs.entry(k).or_default().extend(v);
    }
    // The spectra are read: only the tag index is needed from here on. Dropping the table
    // handle alone left every peak of the run resident through the library screen.
    let n_spectra = ms2.nrows;
    drop((ms2, wid, rts, mz_off, mz_val, int_off, int_val));
    // The full observed RT-bin range, for candidates whose RT window is unbounded (see
    // the screening loop). Empty when no spectrum produced a tag, in which case nothing
    // can survive on any path.
    let (bin_min, bin_max) = obs.keys().fold((i64::MAX, i64::MIN), |(lo, hi), &(_, b)| {
        (lo.min(b), hi.max(b))
    });
    info!(
        cells = obs.len(),
        spectra = n_spectra,
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "prescan: built observed tag index"
    );

    // ---- isolation windows ----
    let win = TableFile::open(p.isolation_windows)?;
    let w_id = win.u32("window_id")?;
    let w_lo = win.f64("lower")?;
    let w_hi = win.f64("upper")?;
    let windows = WindowLookup::new(&w_id, &w_lo, &w_hi);

    // ---- library + per-candidate RT bounds ----
    // The peptidoform text as one arena and the label interned: `Vec<String>` held one heap
    // block per precursor for each (26 s and 12 GB at 59M candidates), and the label only
    // feeds a target/decoy count and the survivors' own label column.
    let lib = TableFile::open(p.library_precursors)?;
    let cid = lib.u32("candidate_id")?;
    let (pform_off, pform_data) = lib.str_flat("peptidoform")?;
    let pform = |i: usize| &pform_data[pform_off[i]..pform_off[i + 1]];
    let pmz = lib.f64("precursor_mz")?;
    let (label_id, label_dict) = lib.str_interned("label")?;
    let label = |i: usize| label_dict[label_id[i] as usize].as_str();
    let rw = TableFile::open(p.run_windows)?;
    let r_cid = rw.u32("candidate_id")?;
    let r_lo = rw.f64_widening("rt_lo")?;
    let r_hi = rw.f64_widening("rt_hi")?;
    // Join by candidate_id through a dense lookup: both tables are row-aligned in practice, but
    // relying on that silently mismatches RT bounds if either is ever reordered.
    let maxc = cid.iter().copied().max().unwrap_or(0) as usize;
    let mut lo_by = vec![f64::NAN; maxc + 1];
    let mut hi_by = vec![f64::NAN; maxc + 1];
    for i in 0..rw.nrows {
        let c = r_cid[i] as usize;
        if c <= maxc {
            lo_by[c] = r_lo[i];
            hi_by[c] = r_hi[i];
        }
    }
    drop(rw);

    let slack = p.cfg.rt_slack_s;
    let t1 = Instant::now();
    // Candidates screened over the whole gradient because their RT window is unbounded.
    let unbounded = std::sync::atomic::AtomicU64::new(0);
    // Candidates kept unscreened because an anchor sits on a terminal position.
    let terminal = std::sync::atomic::AtomicU64::new(0);
    // Screening is independent per candidate, which is what makes this worth doing in Rust: the
    // equivalent Python loop was single-threaded and ~40% of the per-file wall clock.
    let mut surv: Vec<(u32, &str)> = (0..lib.nrows)
        .into_par_iter()
        .filter_map(|i| {
            // Decoy peptidoforms carry a "DECOY_" prefix that is not part of the sequence. Failing
            // to strip it makes every decoy untokenisable, which would silently screen targets
            // only and reintroduce the exchangeability bug this stage exists to avoid.
            let pf = strip_decoy_prefix(pform(i));
            let idx = alpha.tokenise(pf)?;
            // An anchor no tag can reach is not evidence of absence, and target and decoy
            // must be treated alike: both are kept (`Alphabet::terminal_anchor`).
            if alpha.terminal_anchor(&idx) {
                terminal.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Some((cid[i], label(i)));
            }
            let tris = alpha.anchored_tris(&idx);
            if tris.is_empty() {
                return None;
            }
            let c = cid[i] as usize;
            // An unbounded RT window is "search the whole gradient", not "cannot be
            // screened". `rt_im_train::candidate_window` writes (NaN, -inf, +inf) whenever
            // calibration is unavailable and documents the infinite bounds as recall-safe;
            // this guard used to read them as a screening failure and drop the candidate,
            // so a run with no confident seeds -- the documented FASTA/MS2PIP failure --
            // discarded the ENTIRE library and exited 0 (docs/31 F1). A candidate with no
            // run_windows row at all is the same case: unknown RT, not absent evidence.
            let (lo, hi) = match (lo_by.get(c), hi_by.get(c)) {
                (Some(&l), Some(&h)) => (l, h),
                _ => (f64::NEG_INFINITY, f64::INFINITY),
            };
            let (b0, b1) = if lo.is_finite() && hi.is_finite() {
                (
                    ((lo - slack) / bin).floor() as i64,
                    ((hi + slack) / bin).floor() as i64,
                )
            } else {
                unbounded.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                (bin_min, bin_max)
            };
            let m = pmz[i];
            // The windows holding `m` (`lower <= m < upper`), found from the sorted lower
            // bounds instead of testing every window. The screen is an existence test, so
            // the order the windows are visited in does not matter.
            let mut found = false;
            windows.containing(m, |wid| {
                found = (b0..=b1).any(|b| {
                    obs.get(&(wid, b))
                        .is_some_and(|o| tris.iter().any(|t| o.contains(t)))
                });
                found
            });
            found.then(|| (cid[i], label(i)))
        })
        .collect();
    // Deterministic output: rayon collects in index order, but sorting makes the artifact
    // independent of thread count for byte-comparable reruns.
    surv.sort_unstable();

    let n_t = surv.iter().filter(|(_, l)| *l == "target").count() as u64;
    let n_d = surv.len() as u64 - n_t;
    let ratio = if n_d > 0 {
        n_t as f64 / n_d as f64
    } else {
        f64::NAN
    };
    let n_unbounded = unbounded.load(std::sync::atomic::Ordering::Relaxed);
    let n_terminal = terminal.load(std::sync::atomic::Ordering::Relaxed);
    info!(
        screened = lib.nrows,
        survivors = surv.len(),
        targets = n_t,
        decoys = n_d,
        target_decoy_ratio = ratio,
        rt_unbounded = n_unbounded,
        terminal_anchor_unscreened = n_terminal,
        elapsed_ms = t1.elapsed().as_millis() as u64,
        "prescan: screened candidates"
    );
    if n_unbounded > 0 {
        warn!(
            candidates = n_unbounded,
            of = lib.nrows,
            "prescan: these candidates have no bounded RT window (no calibration, or no \
             run_windows row) and were screened over the whole gradient, which is the \
             recall-safe reading of the sentinel but a weaker screen"
        );
    }
    // Screening everything away is not a result. Before docs/31 F1 this was the silent
    // outcome of an uncalibrated run: every candidate dropped, a zero-row survivors table,
    // exit 0. The single-label bail below cannot see it, because it is gated on a
    // survivor count.
    if lib.nrows > 0 && surv.is_empty() {
        anyhow::bail!(
            "prescan screened {} candidates and none survived; a search would have no \
             candidates at all. Check that the observed tag index is not empty (spectra, \
             prescan.tol_da, prescan.top_peaks) and that prescan.anchor_mods matches the \
             modifications in this library",
            lib.nrows
        );
    }
    // A one-sided survival means the screen has become label-dependent and the modification's
    // null is gone. Fail loudly rather than emit a library whose modified q-values cannot be
    // estimated.
    if surv.len() > 1000 && (n_t == 0 || n_d == 0) {
        anyhow::bail!(
            "prescan survivors are single-label (targets {n_t}, decoys {n_d}); \
             target-decoy exchangeability is destroyed and downstream FDR would be invalid"
        );
    }

    let rows = write_table(
        p.out,
        vec![
            Col::U32(
                "candidate_id".into(),
                surv.iter().map(|(c, _)| *c).collect(),
            ),
            Col::Str(
                "label".into(),
                surv.iter().map(|(_, l)| (*l).to_string()).collect(),
            ),
        ],
    )?;

    let elapsed = t0.elapsed().as_millis();
    let mut stats: std::collections::BTreeMap<String, serde_json::Value> = Default::default();
    stats.insert("screened".into(), json!(lib.nrows));
    stats.insert("survivors".into(), json!(surv.len()));
    stats.insert("targets".into(), json!(n_t));
    stats.insert("decoys".into(), json!(n_d));
    stats.insert("target_decoy_ratio".into(), json!(ratio));
    stats.insert("index_cells".into(), json!(obs.len()));
    stats.insert("terminal_anchor_unscreened".into(), json!(n_terminal));
    ArtifactReport {
        logical_name: artifact::PRESCAN_SURVIVORS.0.to_string(),
        schema_name: artifact::PRESCAN_SURVIVORS.0.to_string(),
        schema_version: artifact::PRESCAN_SURVIVORS.1,
        stage: "prescan".to_string(),
        rows,
        content_hash: mumdia_io::hash::blake3_file(p.out)?,
        params: json!({
            "ms2": p.ms2,
            "library_precursors": p.library_precursors,
            "run_windows": p.run_windows,
            "tol_da": p.cfg.tol_da,
            "rt_slack_s": p.cfg.rt_slack_s,
            "rt_bin_s": p.cfg.rt_bin_s,
            "top_peaks": p.cfg.top_peaks,
            "mods": p.cfg.mods,
            "anchor_mods": p.cfg.anchor_mods,
            "config_hash": p.config_hash,
        }),
        stats,
        model_identity: None,
        elapsed_ms: elapsed,
    }
    .write_for(p.out)?;
    info!(out = p.out, rows, elapsed_ms = elapsed, "prescan: done");
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> PrescanConfig {
        PrescanConfig {
            mods: vec!["C:Carbamidomethyl".into(), "M:Oxidation".into()],
            anchor_mods: vec!["C:Farnesyl".into()],
            ..Default::default()
        }
    }

    #[test]
    fn tokenise_merges_i_and_l() {
        let a = Alphabet::build(&cfg()).unwrap();
        // I and L are isobaric, so a mass-delta tag cannot separate them; they must share an index
        // or the screen would look for tags no spectrum can produce.
        assert_eq!(
            a.tokenise("PEPTIDE").unwrap(),
            a.tokenise("PEPTLDE").unwrap()
        );
    }

    #[test]
    fn tokenise_rejects_unknown_modification() {
        let a = Alphabet::build(&cfg()).unwrap();
        assert!(a.tokenise("PEC[Phospho]K").is_none());
        assert!(a.tokenise("PEC[Carbamidomethyl]K").is_some());
    }

    /// An N-terminal group leaves the residue tokens as they are; an unknown or malformed
    /// group drops the candidate.
    #[test]
    fn tokenise_skips_a_known_n_terminal_group() {
        let a = Alphabet::build(&cfg()).unwrap();
        assert_eq!(
            a.tokenise("[Acetyl]-PEC[Carbamidomethyl]K").unwrap(),
            a.tokenise("PEC[Carbamidomethyl]K").unwrap()
        );
        assert!(a.tokenise("[NotAModification]-PEPK").is_none());
        assert!(a.tokenise("[Acetyl]PEPK").is_none());
    }

    #[test]
    fn anchor_all_screens_unmodified_candidates_on_every_trimer() {
        let mut c = cfg();
        c.anchor_mods.clear();
        c.anchor_all = true;
        let a = Alphabet::build(&c).unwrap();
        let idx = a.tokenise("AAGKAA").unwrap();
        let tris = a.anchored_tris(&idx);
        // Six residues give three trimers clear of the last residue (AAG, AGK, GKA), each in
        // both orientations: six entries.
        assert_eq!(tris.len(), 6);
        for &(x, y, z) in &tris {
            assert!(tris.contains(&(z, y, x)));
        }
        // Without the switch the same sequence has nothing to anchor on.
        let plain = Alphabet::build(&cfg()).unwrap();
        assert!(plain
            .anchored_tris(&plain.tokenise("AAGKAA").unwrap())
            .is_empty());
    }

    #[test]
    fn anchored_tris_only_cover_the_anchor_and_are_reversible() {
        let a = Alphabet::build(&cfg()).unwrap();
        // Anchor is Farnesyl on C; the CAM'd cysteine must NOT anchor.
        let anchored = a.tokenise("AAC[Farnesyl]AA").unwrap();
        let plain = a.tokenise("AAC[Carbamidomethyl]AA").unwrap();
        let t_anch = a.anchored_tris(&anchored);
        assert!(!t_anch.is_empty());
        assert!(a.anchored_tris(&plain).is_empty());
        // Both orientations present, which is why the screen is blind to reverse decoys.
        for &(x, y, z) in &t_anch {
            assert!(t_anch.contains(&(z, y, x)));
        }
    }

    #[test]
    fn modified_residue_mass_is_backbone_plus_delta() {
        let a = Alphabet::build(&cfg()).unwrap();
        let i = a.modded[&(b'C', "Farnesyl".to_string())];
        let expect = residue_mass(b'C').unwrap() + unimod_mass("Farnesyl").unwrap();
        assert!((a.masses[i] - expect).abs() < 1e-9);
    }

    #[test]
    fn spectrum_trimers_finds_a_planted_ladder() {
        let a = Alphabet::build(&cfg()).unwrap();
        // Build a b-ion ladder for A-A-A: successive deltas of residue mass A.
        let am = residue_mass(b'A').unwrap();
        let mz: Vec<f64> = (0..4).map(|k| 200.0 + k as f64 * am).collect();
        let tri = spectrum_trimers(&mz, &a, 0.005);
        let ia = a.plain[&b'A'] as u32;
        assert!(tri.contains(&(ia, ia, ia)));
    }

    /// The window lookup reports exactly the windows the linear `lower <= m < upper` scan
    /// accepted, over overlapping, nested, touching, infinite and NaN-bounded windows.
    #[test]
    fn the_window_lookup_finds_the_windows_the_linear_scan_found() {
        let id: Vec<u32> = (0..9).collect();
        let lower = vec![
            400.0,
            425.0,
            425.0,
            600.0,
            f64::NEG_INFINITY,
            700.0,
            f64::NAN,
            450.0,
            800.0,
        ];
        let upper = vec![
            450.0,
            450.0,
            1000.0,
            625.0,
            410.0,
            700.0,
            900.0,
            f64::NAN,
            f64::INFINITY,
        ];
        let lookup = WindowLookup::new(&id, &lower, &upper);
        let mut m = 350.0;
        while m < 1200.0 {
            let mut want: Vec<u32> = (0..id.len())
                .filter(|&w| lower[w] <= m && m < upper[w])
                .map(|w| id[w])
                .collect();
            let mut got: Vec<u32> = Vec::new();
            lookup.containing(m, |w| {
                got.push(w);
                false
            });
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(got, want, "m = {m}");
            m += 2.5;
        }
        for m in [f64::NAN, 450.0, 425.0, 700.0] {
            let mut got: Vec<u32> = Vec::new();
            lookup.containing(m, |w| {
                got.push(w);
                false
            });
            let mut want: Vec<u32> = (0..id.len())
                .filter(|&w| lower[w] <= m && m < upper[w])
                .map(|w| id[w])
                .collect();
            got.sort_unstable();
            want.sort_unstable();
            assert_eq!(got, want, "m = {m}");
        }
    }

    /// `run` end to end on one spectrum with an A-A-A ladder: a candidate with the
    /// (NaN, -inf, +inf) sentinel window or with no `run_windows` row is screened over the
    /// whole gradient and survives (docs/31 F1), one whose window misses the spectrum does
    /// not, and a library none of whose trimers occur is an error, not an empty table.
    #[test]
    fn run_keeps_unbounded_candidates_and_refuses_an_empty_survivor_set() {
        let dir = std::env::temp_dir().join(format!("mumdia_prescan_run_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = |n: &str| dir.join(n).to_string_lossy().into_owned();
        let ladder_of = |aa: u8| -> Vec<f32> {
            let m = residue_mass(aa).unwrap() as f32;
            (0..4).map(|k| 200.0 + k as f32 * m).collect()
        };
        // The second spectrum, a G-G-G ladder, has no retention time: it is in no bin, so it
        // supports no candidate (as bin 0 it would support the unbounded ones).
        write_table(
            &path("ms2.parquet"),
            vec![
                Col::U32("window_id".into(), vec![0, 0]),
                Col::F64("rt_seconds".into(), vec![100.0, f64::NAN]),
                Col::ListF32("mz".into(), vec![ladder_of(b'A'), ladder_of(b'G')]),
                Col::ListF32("intensity".into(), vec![vec![1.0; 4]; 2]),
            ],
        )
        .unwrap();
        write_table(
            &path("windows.parquet"),
            vec![
                Col::U32("window_id".into(), vec![0]),
                Col::F64("lower".into(), vec![400.0]),
                Col::F64("upper".into(), vec![1200.0]),
            ],
        )
        .unwrap();
        let library = |name: &str, peptidoforms: &[&str]| {
            let n = peptidoforms.len() as u32;
            write_table(
                &path(name),
                vec![
                    Col::U32("candidate_id".into(), (0..n).collect()),
                    Col::Str(
                        "peptidoform".into(),
                        peptidoforms.iter().map(|s| s.to_string()).collect(),
                    ),
                    Col::F64("precursor_mz".into(), vec![500.0; n as usize]),
                    Col::Str(
                        "label".into(),
                        (0..n)
                            .map(|i| if i == 1 { "decoy" } else { "target" }.to_string())
                            .collect(),
                    ),
                ],
            )
            .unwrap();
        };
        // Candidate 0 carries the sentinel, candidate 1 has no row, candidate 2's window is
        // far from the spectrum's 100 s.
        write_table(
            &path("run_windows.parquet"),
            vec![
                Col::U32("candidate_id".into(), vec![0, 2]),
                Col::F64("rt_lo".into(), vec![f64::NEG_INFINITY, 5000.0]),
                Col::F64("rt_hi".into(), vec![f64::INFINITY, 5100.0]),
            ],
        )
        .unwrap();
        let cfg = PrescanConfig {
            anchor_all: true,
            ..Default::default()
        };
        let screen = |lib: &str, out: &str, cfg: &PrescanConfig| {
            run(PrescanParams {
                ms2: &path("ms2.parquet"),
                isolation_windows: &path("windows.parquet"),
                library_precursors: &path(lib),
                run_windows: &path("run_windows.parquet"),
                out: &path(out),
                cfg,
                config_hash: "h",
            })
        };
        library("lib.parquet", &["GAAAK", "DECOY_AAAGK", "GAAAK"]);
        assert_eq!(screen("lib.parquet", "surv.parquet", &cfg).unwrap(), 2);
        let surv = TableFile::open(&path("surv.parquet")).unwrap();
        assert_eq!(surv.u32("candidate_id").unwrap(), [0, 1]);

        library("lib_none.parquet", &["GGGGK", "DECOY_GGGGK"]);
        let err = screen("lib_none.parquet", "surv_none.parquet", &cfg)
            .unwrap_err()
            .to_string();
        assert!(err.contains("none survived"), "{err}");

        // An anchor on the first residue has no tag a spectrum could show, and its reverse
        // decoy carries it one before the last: both are kept unscreened, while an interior
        // anchor without its tag is still pruned.
        let anchored = PrescanConfig {
            anchor_mods: vec!["C:Farnesyl".into()],
            ..Default::default()
        };
        library(
            "lib_term.parquet",
            &[
                "C[Farnesyl]GGGK",
                "DECOY_GGGC[Farnesyl]K",
                "GGC[Farnesyl]GGK",
            ],
        );
        assert_eq!(
            screen("lib_term.parquet", "surv_term.parquet", &anchored).unwrap(),
            2
        );
        let surv = TableFile::open(&path("surv_term.parquet")).unwrap();
        assert_eq!(surv.u32("candidate_id").unwrap(), [0, 1]);
        let rep: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(path("surv_term.parquet.report.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(rep["stats"]["terminal_anchor_unscreened"], 2);

        // A bin width that is not a positive number is refused, not saturated into one bin.
        for bad in [0.0, -25.0, f64::NAN] {
            let c = PrescanConfig {
                rt_bin_s: bad,
                anchor_all: true,
                ..Default::default()
            };
            let err = screen("lib.parquet", "surv_bad.parquet", &c)
                .unwrap_err()
                .to_string();
            assert!(err.contains("prescan.rt_bin_s"), "{err}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Target and reverse decoy (the C-terminal residue kept, the rest reversed) get the same
    /// treatment wherever the anchor sits: both unscreened on a terminal position, and the
    /// same set of trimers anywhere else. Neither held before: a target anchored on its first
    /// residue had one trimer and its decoy two.
    #[test]
    fn a_reverse_decoy_is_screened_exactly_as_its_target() {
        let anchored = Alphabet::build(&cfg()).unwrap();
        let mut all = cfg();
        all.anchor_all = true;
        let all = Alphabet::build(&all).unwrap();
        let far = anchored.modded[&(b'C', "Farnesyl".to_string())];
        let plain: Vec<usize> = b"GASPVTND".iter().map(|r| anchored.plain[r]).collect();
        let l = plain.len();
        let reverse = |t: &[usize]| -> Vec<usize> {
            let mut d: Vec<usize> = t[..l - 1].iter().rev().copied().collect();
            d.push(t[l - 1]);
            d
        };
        for p in 0..l {
            let mut target = plain.clone();
            target[p] = far;
            let decoy = reverse(&target);
            let terminal = p == 0 || p >= l - 2;
            assert_eq!(anchored.terminal_anchor(&target), terminal, "p = {p}");
            assert_eq!(anchored.terminal_anchor(&decoy), terminal, "p = {p}");
            let (t, d) = (
                anchored.anchored_tris(&target),
                anchored.anchored_tris(&decoy),
            );
            assert_eq!(t, d, "p = {p}");
            if !terminal {
                assert!(!t.is_empty(), "p = {p}");
            }
            // Under anchor_all nothing is passed unscreened and the sets are the same too.
            assert!(!all.terminal_anchor(&target));
            assert_eq!(all.anchored_tris(&target), all.anchored_tris(&decoy));
        }
        // A second anchor does not screen a candidate its terminal anchor exempts.
        let mut two = plain.clone();
        (two[0], two[4]) = (far, far);
        assert!(anchored.terminal_anchor(&two) && anchored.terminal_anchor(&reverse(&two)));
    }

    #[test]
    fn bad_mod_spec_is_an_error() {
        assert!(parse_mod_spec("Farnesyl").is_err());
        assert!(parse_mod_spec("CC:Farnesyl").is_err());
        assert!(parse_mod_spec("C:Farnesyl").is_ok());
    }
}
