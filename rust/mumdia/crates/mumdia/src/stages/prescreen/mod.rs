//! Fragment-rarity candidate prescreen `mumdia prescreen`: score every library candidate on the
//! spectra of its own isolation window and calibrated retention-time range, and keep the
//! candidates whose score exceeds a label-blind calibration quantile.
//!
//! Score. For each eligible spectrum (the spectrum's isolation window holds the precursor m/z,
//! `lower <= m < upper`, and its retention time lies inside the candidate's `run_windows`
//! bounds) and each orientation of the residue array (forward, and fully reversed when
//! `both_orientations`), the b and y fragments `k = 1..L-1` at charges `1..=min(max_frag_charge,
//! z)` are matched to the nearest peak within `frag_tol_da`. A matched peak counts once however
//! many fragments land on it and only when its intensity is positive. Each counted peak adds
//! `-ln p / sqrt(L)`, times `low_mz_weight` below `low_mz_threshold`, where `p` is the share of
//! the window's spectra holding a peak in the 0.01 Da bins `b-1..=b+1` around it (`b =
//! rint(100 m/z)`, a bin counted once per spectrum, `p = min(0.99999, (count + 0.5) / (n + 1))`).
//! The candidate's score is the maximum over spectra and orientations. The histogram reads the
//! spectra only; no identification, label or library enters it.
//!
//! Calibration. The in-scope candidates are split into a calibration and a reporting half by a
//! seeded hash of the candidate id. The cutoff is the `target` quantile of the calibration
//! half's scores by numpy's "higher" method (`sorted[ceil((n - 1) q)]`), and a candidate is kept
//! when its score is strictly greater. Out-of-scope candidates pass through. The reporting half
//! gives the reduction estimate that was not used to set the cutoff.
//!
//! Exchangeability. Targets and decoys are scored by the identical rule, each on its own residues,
//! m/z and RT window, and the label is read only for the survivors table and the report. With
//! `both_orientations` a candidate's score is invariant under the reversal of its WHOLE residue
//! array, which is the property the measured prototype checked: the reversed orientation of a
//! fully reversed decoy is its target's forward orientation. The decoys the engine builds keep
//! the C-terminal residue and reverse the rest (`digest::make_decoy`,
//! `make_reverse_decoys.py`), and for those the identity does not hold: a decoy's reversed
//! orientation starts with its target's last residue. The screen is label-blind either way,
//! which is what its validity rests on; reversing all but the last residue instead would make
//! the two scores equal, and is not done because it changes the measured score (docs/34).
//! Treat the stage as a compute reduction.
//!
//! Output. The survivors use the `prescan_survivors` contract (`candidate_id`, `label`, sorted),
//! so `extract --restrict-candidates` consumes either stage's table.
//!
//! Provenance: a port of the `tagbench` prototype's `advanced_candidates.scores` (the
//! `lowmz_half` column) and `advanced_filter.export` (docs/34_prescreen.md).

mod ext;
pub mod retrieval;
pub mod tags;

use std::collections::{BTreeMap, BinaryHeap};
use std::time::Instant;

use anyhow::Result;
use mumdia_core::config::{Config, PrescreenConfig, PrescreenScope, PrescreenScopeMatch};
use mumdia_core::constants::{residue_mass, strip_decoy_prefix, PROTON, WATER};
use mumdia_core::mass::{parse_peptidoform_into, unimod_mass, ParsedPeptidoform};
use mumdia_core::schema::artifact;
use mumdia_io::report::ArtifactReport;
use mumdia_io::table::{
    require_no_nulls, write_table_chunked_hashed, Col, StrBatch, StrInterner, TableFile,
    TableWriter, WRITE_TABLE_CHUNK_ROWS,
};
use rayon::prelude::*;
use serde_json::json;
use tracing::{info, warn};

pub struct PrescreenParams<'a> {
    /// `spectra_ms2` for this run.
    pub ms2: &'a str,
    /// Library precursors: `candidate_id, peptidoform, charge, precursor_mz, label`.
    pub library_precursors: &'a str,
    /// Per-candidate RT bounds (`candidate_id, rt_lo, rt_hi`). `None` screens every candidate
    /// over the whole gradient.
    pub run_windows: Option<&'a str>,
    pub out: &'a str,
    /// The whole configuration: the tag alphabet comes from its chemistry block.
    pub config: &'a Config,
    pub config_hash: &'a str,
    /// Tag prefilter: keep the candidates the database-free tags retrieve and compute no
    /// fragment score; the calibration and presets do not apply.
    pub tags_only: bool,
}

/// The highest m/z the 0.01 Da bins cover. Above every b or y fragment of a peptide (the
/// heaviest precursor a library holds is well under 10 kDa, and a fragment weighs less than
/// its precursor), so no match is lost; a peak beyond it is in no bin, as every reader of the
/// bins already treats a bin past their end.
const MAX_BINNED_MZ: f64 = 10_000.0;

/// Fragment-rarity bin of an m/z: `rint(100 m/z)`, ties to even as numpy's `rint`.
#[inline]
fn bin_of(mz: f64) -> i64 {
    (mz * 100.0).round_ties_even() as i64
}

/// Per-window spectrum-presence histogram over 0.01 Da bins.
struct Histogram {
    counts: Vec<u32>,
    n_spectra: u32,
}

impl Histogram {
    /// Count, per bin, the spectra holding at least one peak in it. `peaks` yields each
    /// spectrum's m/z values.
    fn build<'a>(spectra: impl Iterator<Item = &'a [f32]>, nbin: usize) -> Histogram {
        let mut counts = vec![0u32; nbin];
        let mut stamp = vec![u32::MAX; nbin];
        let mut n = 0u32;
        for mz in spectra {
            for &m in mz {
                let b = bin_of(m as f64);
                if b >= 0 && (b as usize) < nbin && stamp[b as usize] != n {
                    counts[b as usize] += 1;
                    stamp[b as usize] = n;
                }
            }
            n += 1;
        }
        Histogram {
            counts,
            n_spectra: n,
        }
    }

    /// `min(0.99999, (sum of bins b-1..=b+1 + 0.5) / (n + 1))`.
    fn probability(&self, mz: f64) -> f64 {
        self.probability_bin(bin_of(mz))
    }

    /// `probability` of any m/z in bin `b`: the weight depends on the bin alone.
    fn probability_bin(&self, b: i64) -> f64 {
        let mut c = 0u64;
        for k in b - 1..=b + 1 {
            if k >= 0 && (k as usize) < self.counts.len() {
                c += self.counts[k as usize] as u64;
            }
        }
        ((c as f64 + 0.5) / (self.n_spectra as f64 + 1.0)).min(0.99999)
    }
}

/// A window's peak-occupancy bitmap: one bit per 0.01 Da bin (`bin_of`) per spectrum, set when the
/// spectrum has any peak there. A peak within `tol` of `x` lies in the bins `bin_of(x - tol)` to
/// `bin_of(x + tol)`; the range is widened by one bin on each side so that rounding can never drop
/// a real match. A fragment whose range is empty in a spectrum cannot match it, so the binary
/// search is skipped: scores are identical, and most searches in dense data are skipped.
struct Occupancy {
    words: usize,
    n_spectra: usize,
    bits: Vec<u64>,
    /// Inverted index: the window's spectra (local index, ascending) holding a peak in bin `b`
    /// are `post[post_off[b]..post_off[b + 1]]`.
    post_off: Vec<u32>,
    post: Vec<u32>,
    /// `-ln p` of bin `b`, the rarity weight every peak in that bin carries.
    wbin: Vec<f64>,
}

impl Occupancy {
    fn build(sp: &Spectra, g: &WindowGroup, hist: &Histogram) -> Occupancy {
        let words = sp.nbin / 64 + 2;
        let nbits = words * 64;
        let mut bits = vec![0u64; g.count * words];
        bits.par_chunks_mut(words).enumerate().for_each(|(t, row)| {
            for &m in sp.peaks(g.first + t) {
                let b = bin_of(m as f64);
                if b >= 0 && (b as usize) < nbits {
                    row[b as usize / 64] |= 1u64 << (b as usize % 64);
                }
            }
        });
        // The inverted index from the bitmap rows, spectra ascending within each bin.
        let mut counts = vec![0u32; nbits + 1];
        for row in bits.chunks(words) {
            for (w, &word) in row.iter().enumerate() {
                let mut x = word;
                while x != 0 {
                    counts[w * 64 + x.trailing_zeros() as usize] += 1;
                    x &= x - 1;
                }
            }
        }
        let mut post_off = vec![0u32; nbits + 1];
        for b in 0..nbits {
            post_off[b + 1] = post_off[b] + counts[b];
        }
        let mut fill = post_off.clone();
        let mut post = vec![0u32; post_off[nbits] as usize];
        for (t, row) in bits.chunks(words).enumerate() {
            for (w, &word) in row.iter().enumerate() {
                let mut x = word;
                while x != 0 {
                    let b = w * 64 + x.trailing_zeros() as usize;
                    post[fill[b] as usize] = t as u32;
                    fill[b] += 1;
                    x &= x - 1;
                }
            }
        }
        let wbin = (0..nbits as i64)
            .map(|b| -hist.probability_bin(b).ln())
            .collect();
        Occupancy {
            words,
            n_spectra: g.count,
            bits,
            post_off,
            post,
            wbin,
        }
    }

    /// The window spectra (local index) with a peak in bin `b`, restricted to `lo..hi`.
    fn spectra_in(&self, b: i64, lo: usize, hi: usize) -> &[u32] {
        if lo >= hi || b < 0 || b as usize + 1 >= self.post_off.len() {
            return &[];
        }
        let all =
            &self.post[self.post_off[b as usize] as usize..self.post_off[b as usize + 1] as usize];
        if lo == 0 && hi >= self.n_spectra {
            return all;
        }
        let a = all.partition_point(|&t| (t as usize) < lo);
        let z = a + all[a..].partition_point(|&t| (t as usize) < hi);
        &all[a..z]
    }

    fn row(&self, t: usize) -> &[u64] {
        &self.bits[t * self.words..(t + 1) * self.words]
    }
}

/// One spectrum's occupancy bits and the fragments' bin ranges.
type OccupancyRow<'a> = (&'a [u64], &'a [(i64, i64)]);

/// Any bit set in `row` over the inclusive bin range (word-level bitmask).
#[inline]
fn any_bit(row: &[u64], lo: i64, hi: i64) -> bool {
    if row.is_empty() || hi < 0 || lo > hi {
        return false;
    }
    let max_bit = (row.len() * 64 - 1) as i64;
    if lo > max_bit {
        return false;
    }
    let lo = lo.max(0) as usize;
    let hi = hi.min(max_bit) as usize;
    let w0 = lo / 64;
    let w1 = hi / 64;
    let m0 = !0u64 << (lo & 63);
    let m1 = !0u64 >> (63 - (hi & 63));
    if w0 == w1 {
        (row[w0] & m0 & m1) != 0
    } else {
        (row[w0] & m0) != 0 || (row[w1] & m1) != 0 || ((w0 + 1)..w1).any(|w| row[w] != 0)
    }
}

/// The widened bin range a fragment's matches can lie in.
#[inline]
fn fragment_bins(x: f64, tol: f64) -> (i64, i64) {
    (bin_of(x - tol) - 1, bin_of(x + tol) + 1)
}

/// Index of the peak nearest `x` within `tol` in ascending `mz`, the first on a tie; the
/// prototype's `nearest_index`. Comparisons are in f64 on the widened f32 values.
#[inline]
fn nearest_index(mz: &[f32], x: f64, tol: f64) -> Option<usize> {
    let lo = x - tol;
    let hi = x + tol;
    let mut j = mz.partition_point(|&m| (m as f64) < lo);
    let mut best = None;
    let mut err = tol + 1.0;
    while j < mz.len() && (mz[j] as f64) <= hi {
        let d = (mz[j] as f64 - x).abs();
        if d < err {
            best = Some(j);
            err = d;
        }
        j += 1;
    }
    best
}

/// Compute forward prefix (`bm`) and backward suffix (`ym`) cumulative residue masses once per
/// candidate. Reversing the sequence swaps `bm` and `ym` identically (0 ULP).
fn prefix_suffix_masses(masses: &[f64], bm: &mut Vec<f64>, ym: &mut Vec<f64>) {
    let l = masses.len();
    let nc = l.saturating_sub(1);
    bm.clear();
    ym.clear();
    bm.reserve(nc);
    ym.reserve(nc);
    let (mut b, mut y) = (0.0, 0.0);
    for k in 0..nc {
        b += masses[k];
        y += masses[l - 1 - k];
        bm.push(b);
        ym.push(y);
    }
}

/// Emit theoretical b and y m/z values for charges `1..=nz` from precomputed prefix/suffix mass
/// arrays (`b_src = &bm, y_src = &ym` for forward; swapped for reversed).
fn emit_fragments(b_src: &[f64], y_src: &[f64], nz: i32, out: &mut Vec<f64>) {
    // The prototype's order: b at charge 1 (k = 1..L-1), y at charge 1, then charge 2. The
    // score sums distinct peaks, so only the repeat bonus's fragment ownership sees the order.
    out.clear();
    out.reserve(b_src.len() * 2 * nz.max(0) as usize);
    for z in 1..=nz {
        let zf = z as f64;
        out.extend(b_src.iter().map(|&m| m / zf + PROTON));
        out.extend(y_src.iter().map(|&m| (m + WATER) / zf + PROTON));
    }
}

/// Theoretical b and y m/z values for one orientation of a residue-mass array, `k = 1..L-1`,
/// charges `1..=nz`.
#[cfg(test)]
fn fragment_mz(masses: &[f64], reversed: bool, nz: i32, out: &mut Vec<f64>) {
    let (mut bm, mut ym) = (Vec::new(), Vec::new());
    prefix_suffix_masses(masses, &mut bm, &mut ym);
    if reversed {
        emit_fragments(&ym, &bm, nz, out);
    } else {
        emit_fragments(&bm, &ym, nz, out);
    }
}

/// Parse `pf` and fill `masses` with residue masses + modifications (terminal deltas folded
/// into the first and last residue), reusing caller buffers. Returns `false` on parse error or
/// empty peptide.
fn residue_masses_into(pf: &str, parsed: &mut ParsedPeptidoform, masses: &mut Vec<f64>) -> bool {
    masses.clear();
    if parse_peptidoform_into(pf, parsed).is_err() {
        return false;
    }
    let l = parsed.residues.len();
    if l == 0 {
        return false;
    }
    masses.reserve(l);
    for (&r, &d) in parsed.residues.iter().zip(&parsed.mods) {
        let Some(x) = residue_mass(r) else {
            masses.clear();
            return false;
        };
        masses.push(x + d);
    }
    masses[0] += parsed.n_term_mod;
    masses[l - 1] += parsed.c_term_mod;
    true
}

/// Residue masses with their modifications, the N-terminal delta folded into the first residue
/// and the C-terminal delta into the last, so a reversal moves each with its residue.
#[cfg(test)]
fn residue_masses(pf: &str) -> Option<Vec<f64>> {
    let mut parsed = ParsedPeptidoform::default();
    let mut masses = Vec::new();
    residue_masses_into(pf, &mut parsed, &mut masses).then_some(masses)
}

/// One `RESIDUE:Name` scope entry resolved to a residue (or terminus) and a mass delta.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ScopeSite {
    Residue(u8),
    NTerm,
    CTerm,
}

#[derive(Clone, Debug)]
pub(crate) struct ScopeMod {
    site: ScopeSite,
    delta: f64,
}

/// Mass agreement for "this residue carries that modification": the peptidoform parser sums a
/// residue's deltas, and named, `UNIMOD:` and numeric spellings all resolve to the same mass.
const SCOPE_MASS_TOL: f64 = 1e-3;

pub(crate) fn resolve_scope(specs: &[String]) -> Result<Vec<ScopeMod>> {
    specs
        .iter()
        .map(|s| {
            let (r, name) = s.split_once(':').ok_or_else(|| {
                anyhow::anyhow!("prescreen.scope_mods entry '{s}' must be RESIDUE:Name")
            })?;
            let delta = unimod_mass(name)
                .or_else(|| name.parse::<f64>().ok())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "prescreen.scope_mods names an unknown modification '{name}'; add it to \
                         the shared mass model or give the delta as a number"
                    )
                })?;
            let site = match r {
                "n" => ScopeSite::NTerm,
                "c" => ScopeSite::CTerm,
                _ => ScopeSite::Residue(single_residue(r).ok_or_else(|| {
                    anyhow::anyhow!(
                        "prescreen.scope_mods entry '{s}': '{r}' is not one residue letter, \
                         'n' or 'c' (RESIDUE:Name)"
                    )
                })?),
            };
            Ok(ScopeMod { site, delta })
        })
        .collect()
}

/// The residue a `RESIDUE:Name` entry names: one ASCII letter, upper-cased. `None` for
/// anything else. Taking the first byte unchecked indexed past the end of an empty prefix
/// (`:Oxidation` was a panic) and read a longer one as its first letter (`NTerm:Acetyl`
/// became N, asparagine).
pub(crate) fn single_residue(r: &str) -> Option<u8> {
    match r.as_bytes() {
        [b] if b.is_ascii_alphabetic() => Some(b.to_ascii_uppercase()),
        _ => None,
    }
}

/// Whether an already-parsed peptidoform falls in `scope = "modified"`.
pub(crate) fn in_scope_parsed(
    p: &ParsedPeptidoform,
    mods: &[ScopeMod],
    how: PrescreenScopeMatch,
) -> bool {
    let carries = |m: &ScopeMod| match m.site {
        ScopeSite::NTerm => (p.n_term_mod - m.delta).abs() < SCOPE_MASS_TOL,
        ScopeSite::CTerm => (p.c_term_mod - m.delta).abs() < SCOPE_MASS_TOL,
        ScopeSite::Residue(r) => p
            .residues
            .iter()
            .zip(&p.mods)
            .any(|(&x, &d)| x == r && (d - m.delta).abs() < SCOPE_MASS_TOL),
    };
    match how {
        PrescreenScopeMatch::Any => mods.iter().any(carries),
        PrescreenScopeMatch::All => mods.iter().all(carries),
    }
}

/// Whether a peptidoform falls in `scope = "modified"`.
#[cfg(test)]
pub(crate) fn in_scope(pf: &str, mods: &[ScopeMod], how: PrescreenScopeMatch) -> Option<bool> {
    let mut p = ParsedPeptidoform::default();
    parse_peptidoform_into(pf, &mut p).ok()?;
    Some(in_scope_parsed(&p, mods, how))
}

/// Seeded calibration/reporting split: SplitMix64 of `seed ^ candidate_id`, low bit 0 =
/// calibration. Independent of row order and thread count.
#[inline]
pub(crate) fn is_calibration(seed: u64, cid: u32) -> bool {
    let mut z = seed ^ (cid as u64);
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    z & 1 == 0
}

/// numpy `quantile(x, q, method="higher")` on an already sorted slice.
pub(crate) fn quantile_higher(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    let i = ((n - 1) as f64 * q).ceil() as usize;
    sorted[i.min(n - 1)]
}

/// Spectra of one isolation window (one distinct `(lower, upper)` pair), sorted by RT.
struct WindowGroup {
    lower: f64,
    upper: f64,
    /// Global spectrum indices into the reordered peak arrays, ascending RT.
    first: usize,
    count: usize,
}

/// The run's MS2 peaks reordered window by window and, inside a window, by retention time; each
/// spectrum's peaks ascending by m/z.
struct Spectra {
    rt: Vec<f64>,
    /// `offsets[s]..offsets[s + 1]` are spectrum `s`'s peaks.
    offsets: Vec<usize>,
    mz: Vec<f32>,
    /// Peak intensity > 0. A zero-intensity nearest peak is not a match, as in the prototype.
    positive: Vec<bool>,
    groups: Vec<WindowGroup>,
    nbin: usize,
}

impl Spectra {
    fn load(path: &str) -> Result<Spectra> {
        let t = TableFile::open(path)?;
        crate::spectra::refuse_thinned(&t)?;
        let rt = t.f64("rt_seconds")?;
        let lo = t.f64("window_lower")?;
        let hi = t.f64("window_upper")?;
        let (moff, mzs) = t.list_f32_flat("mz")?;
        let (ioff, ints) = t.list_f32_flat("intensity")?;
        drop(t);
        anyhow::ensure!(
            moff == ioff,
            "spectra_ms2: mz and intensity lists differ in length"
        );
        // Window groups by the exact bound pair, as the prototype's `np.unique(scans[:, 1:3])`.
        let mut order: Vec<usize> = (0..rt.len())
            .filter(|&s| lo[s].is_finite() && hi[s].is_finite())
            .collect();
        order.sort_by(|&a, &b| {
            lo[a]
                .total_cmp(&lo[b])
                .then(hi[a].total_cmp(&hi[b]))
                .then(rt[a].total_cmp(&rt[b]))
                .then(a.cmp(&b))
        });
        // Peaks kept per spectrum first; then each spectrum is sorted in a per-thread buffer and
        // written into its own slice, so no second copy of every peak is held.
        let usable = |m: f32| m.is_finite() && m >= 0.0;
        let counts: Vec<usize> = order
            .par_iter()
            .map(|&s| {
                mzs[moff[s]..moff[s + 1]]
                    .iter()
                    .filter(|&&m| usable(m))
                    .count()
            })
            .collect();
        let mut total = 0;
        let mut offsets = vec![0];
        for &c in &counts {
            total += c;
            offsets.push(total);
        }
        let mut mz = vec![0.0f32; total];
        let mut positive = vec![false; total];
        order
            .par_iter()
            .zip(split_mut(&mut mz, counts.iter().copied()))
            .zip(split_mut(&mut positive, counts.iter().copied()))
            .for_each_init(Vec::new, |p, ((&s, mz), positive)| {
                p.clear();
                p.extend(
                    mzs[moff[s]..moff[s + 1]]
                        .iter()
                        .copied()
                        .zip(ints[moff[s]..moff[s + 1]].iter().copied())
                        .filter(|&(m, _)| usable(m)),
                );
                p.sort_by(|a, b| a.0.total_cmp(&b.0));
                debug_assert_eq!(p.len(), mz.len());
                for (k, &(m, i)) in p.iter().enumerate() {
                    mz[k] = m;
                    positive[k] = i > 0.0;
                }
            });
        drop(mzs);
        drop(ints);
        // Each spectrum's last peak is its highest m/z. The bins stop at `MAX_BINNED_MZ`: one
        // stray peak at 1e6 m/z would otherwise size every window's histogram and every
        // spectrum's occupancy row by it.
        let max_mz = offsets
            .windows(2)
            .filter(|w| w[1] > w[0])
            .fold(0.0f64, |a, w| a.max(mz[w[1] - 1] as f64))
            .min(MAX_BINNED_MZ);
        let mut groups: Vec<WindowGroup> = Vec::new();
        for (k, &s) in order.iter().enumerate() {
            match groups.last_mut() {
                Some(g) if g.lower == lo[s] && g.upper == hi[s] => g.count += 1,
                _ => groups.push(WindowGroup {
                    lower: lo[s],
                    upper: hi[s],
                    first: k,
                    count: 1,
                }),
            }
        }
        let rt = order.iter().map(|&s| rt[s]).collect();
        Ok(Spectra {
            rt,
            offsets,
            mz,
            positive,
            groups,
            nbin: (max_mz * 100.0).ceil() as usize + 2,
        })
    }

    fn peaks(&self, s: usize) -> &[f32] {
        &self.mz[self.offsets[s]..self.offsets[s + 1]]
    }
}

/// `v` cut into consecutive slices of `lens`.
fn split_mut<T>(mut v: &mut [T], lens: impl Iterator<Item = usize>) -> Vec<&mut [T]> {
    lens.map(|n| {
        let (head, tail) = std::mem::take(&mut v).split_at_mut(n);
        v = tail;
        head
    })
    .collect()
}

/// Compact SoA candidate metadata (1 B/candidate without `run_windows`, replacing 32 B/candidate
/// `Vec<Option<Candidate>>`).
pub(crate) struct CandidateStore {
    /// 0 = unparsed or < 2 residues; 1..=255 = `max_frag_charge.min(charge).clamp(1, 255) as u8`.
    pub(crate) nz: Vec<u8>,
    /// Allocated ONLY when `run_windows.is_some()`. Stores pre-slacked
    /// `(rt_lo - slack, rt_hi + slack)`, or `(f64::NAN, f64::NAN)` when unbounded/missing.
    pub(crate) rt: Option<(Vec<f64>, Vec<f64>)>,
}

impl CandidateStore {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.nz.len()
    }

    #[inline]
    pub(crate) fn is_parsed(&self, i: usize) -> bool {
        self.nz[i] != 0
    }

    #[inline]
    pub(crate) fn rt(&self, i: usize) -> Option<(f64, f64)> {
        let (lo, hi) = self.rt.as_ref()?;
        let (l, h) = (lo[i], hi[i]);
        (l.is_finite() && h.is_finite()).then_some((l, h))
    }

    #[inline]
    pub(crate) fn has_any_rt(&self) -> bool {
        self.rt.is_some()
    }
}

/// Candidate inputs shared by every window (kept for unit-test wrappers).
#[cfg(test)]
struct Candidate {
    nz: i32,
    /// Inclusive RT bounds, or `None` for the whole gradient.
    rt: Option<(f64, f64)>,
}

/// Max-heap entry ordering largest `bound` first (NaN last), tie-breaking smallest `k` first.
#[derive(Clone, Copy)]
struct BoundEntry(f64, usize);

impl PartialEq for BoundEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for BoundEntry {}

impl Ord for BoundEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        crate::stats::cmp_desc_nan_last_f64(other.0, self.0).then(other.1.cmp(&self.1))
    }
}

impl PartialOrd for BoundEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Per-thread reusable scratch buffers for candidate parsing and scoring within a window group.
#[derive(Default)]
struct ScoreScratch {
    parsed: ParsedPeptidoform,
    masses: Vec<f64>,
    bm: Vec<f64>,
    ym: Vec<f64>,
    frag: Vec<f64>,
    fbins: Vec<(i64, i64)>,
    hits: Vec<usize>,
    trace: Vec<f64>,
    ub: Vec<f64>,
    touched: Vec<usize>,
    heap_vec: Vec<BoundEntry>,
}

/// Precompute per-spectrum crowding denominators for one window group (0-ULP identical to
/// `(n / mean_peaks.max(1e-12)).clamp(0.25, 4.0).powf(cfg.crowding_exponent)`).
fn compute_crowd_factor(sp: &Spectra, g: &WindowGroup, cfg: &PrescreenConfig) -> Option<Vec<f64>> {
    if cfg.crowding_exponent <= 0.0 {
        return None;
    }
    let base = sp.offsets[g.first];
    let mean_peaks = (sp.offsets[g.first + g.count] - base) as f64 / (g.count as f64).max(1.0);
    let denom = mean_peaks.max(1e-12);
    Some(
        (g.first..g.first + g.count)
            .map(|s| {
                let n = (sp.offsets[s + 1] - sp.offsets[s]) as f64;
                (n / denom).clamp(0.25, 4.0).powf(cfg.crowding_exponent)
            })
            .collect(),
    )
}

/// Score one candidate against the eligible spectra of one window group using reusable scratch.
#[allow(clippy::too_many_arguments)]
fn score_in_group_scratch(
    nz: i32,
    rt: Option<(f64, f64)>,
    masses: &[f64],
    sp: &Spectra,
    g: &WindowGroup,
    occ: Option<&Occupancy>,
    crowd_factor: Option<&[f64]>,
    neglnp: &[f64],
    cfg: &PrescreenConfig,
    scratch: &mut ScoreScratch,
) -> (f64, f64) {
    let rts = &sp.rt[g.first..g.first + g.count];
    let (a, b) = match rt {
        Some((lo, hi)) => (
            rts.partition_point(|&r| r < lo),
            rts.partition_point(|&r| r <= hi),
        ),
        None => (0, rts.len()),
    };
    if a >= b {
        return (0.0, 0.0);
    }
    let sqrt_l = (masses.len() as f64).sqrt();
    let base = sp.offsets[g.first];
    let mut best = 0.0f64;
    let mut best_repeat = 0.0f64;
    let repeat = cfg.repeat_bonus > 0.0;
    // Crowding: a spectrum's score divided by (its peaks / the window's mean)^exponent, the
    // ratio clamped to [0.25, 4] (phase 11 of the prototype).
    let mean_peaks = (sp.offsets[g.first + g.count] - base) as f64 / (g.count as f64).max(1.0);
    let crowd = |s: usize| match crowd_factor {
        Some(cf) => cf[s - g.first],
        None => {
            if cfg.crowding_exponent > 0.0 {
                let n = (sp.offsets[s + 1] - sp.offsets[s]) as f64;
                (n / mean_peaks.max(1e-12))
                    .clamp(0.25, 4.0)
                    .powf(cfg.crowding_exponent)
            } else {
                1.0
            }
        }
    };
    let orientations: &[bool] = if cfg.both_orientations {
        &[false, true]
    } else {
        &[false]
    };
    prefix_suffix_masses(masses, &mut scratch.bm, &mut scratch.ym);
    // Pruned exact path (no repeat bonus): an upper bound per spectrum from the inverted index,
    // then exact scores in descending bound order until no remaining bound can beat the best.
    if let (Some(o), false) = (occ, repeat) {
        let ne = b - a;
        if scratch.ub.len() < ne {
            scratch.ub.resize(ne, 0.0);
        }
        // A peak below `low_mz_threshold` counts `low_mz_weight` times its bin weight.
        let peak_weight = cfg.low_mz_weight.max(1.0);
        scratch.touched.clear();
        for &rev in orientations {
            if rev {
                emit_fragments(&scratch.ym, &scratch.bm, nz, &mut scratch.frag);
            } else {
                emit_fragments(&scratch.bm, &scratch.ym, nz, &mut scratch.frag);
            }
            scratch.fbins.clear();
            scratch.fbins.extend(
                scratch
                    .frag
                    .iter()
                    .map(|&x| fragment_bins(x, cfg.frag_tol_da)),
            );
            for (&x, &(lo, hi)) in scratch.frag.iter().zip(&scratch.fbins) {
                let frag_weight = if x + cfg.frag_tol_da < cfg.low_mz_threshold {
                    cfg.low_mz_weight.max(0.0)
                } else if x - cfg.frag_tol_da >= cfg.low_mz_threshold {
                    1.0
                } else {
                    peak_weight
                };
                if frag_weight <= 0.0 {
                    continue;
                }
                for bin in lo..=hi {
                    let w = match o.wbin.get(bin.max(0) as usize) {
                        Some(&w) if bin >= 0 => w,
                        _ => continue,
                    };
                    if w <= 0.0 {
                        continue;
                    }
                    for &t in o.spectra_in(bin, a, b) {
                        let k = t as usize - a;
                        if scratch.ub[k] == 0.0 {
                            scratch.touched.push(k);
                        }
                        scratch.ub[k] += w * frag_weight;
                    }
                }
            }
            scratch.heap_vec.clear();
            for &k in &scratch.touched {
                let s = g.first + a + k;
                // Always divide by crowd factor (0 ULP), never multiply by reciprocal.
                let bound = scratch.ub[k] / sqrt_l / crowd(s);
                if bound * (1.0 + 1e-9) > best {
                    scratch.heap_vec.push(BoundEntry(bound, k));
                }
            }
            let mut heap = BinaryHeap::from(std::mem::take(&mut scratch.heap_vec));
            while let Some(BoundEntry(bound, k)) = heap.pop() {
                // A 1e-9 relative margin keeps rounding from pruning the true maximum.
                if bound * (1.0 + 1e-9) <= best {
                    break;
                }
                let s = g.first + a + k;
                let (lo, hi) = (sp.offsets[s], sp.offsets[s + 1]);
                let total = spectrum_score(
                    &scratch.frag,
                    &sp.mz[lo..hi],
                    &sp.positive[lo..hi],
                    &neglnp[lo - base..hi - base],
                    sqrt_l,
                    cfg,
                    &mut scratch.hits,
                    None,
                    Some((o.row(s - g.first), scratch.fbins.as_slice())),
                ) / crowd(s);
                best = best.max(total);
            }
            scratch.heap_vec = heap.into_vec();
            scratch.heap_vec.clear();
            for &k in &scratch.touched {
                scratch.ub[k] = 0.0;
            }
            scratch.touched.clear();
        }
        return (best, 0.0);
    }
    for &rev in orientations {
        if rev {
            emit_fragments(&scratch.ym, &scratch.bm, nz, &mut scratch.frag);
        } else {
            emit_fragments(&scratch.bm, &scratch.ym, nz, &mut scratch.frag);
        }
        scratch.fbins.clear();
        scratch.fbins.extend(
            scratch
                .frag
                .iter()
                .map(|&x| fragment_bins(x, cfg.frag_tol_da)),
        );
        let nf = scratch.frag.len();
        let ne = b - a;
        if repeat {
            scratch.trace.clear();
            scratch.trace.resize(ne * nf, 0.0);
        }
        for (t, s) in (g.first + a..g.first + b).enumerate() {
            let (lo, hi) = (sp.offsets[s], sp.offsets[s + 1]);
            let row = if repeat {
                Some(&mut scratch.trace[t * nf..(t + 1) * nf])
            } else {
                None
            };
            let mut total = spectrum_score(
                &scratch.frag,
                &sp.mz[lo..hi],
                &sp.positive[lo..hi],
                &neglnp[lo - base..hi - base],
                sqrt_l,
                cfg,
                &mut scratch.hits,
                row,
                occ.map(|o| (o.row(s - g.first), scratch.fbins.as_slice())),
            );
            if cfg.crowding_exponent > 0.0 {
                total /= crowd(s);
            }
            best = best.max(total);
        }
        // Repeat support: each fragment counts as strongly as its weaker appearance between this
        // scan and its best neighbour within two eligible scans and 8 s (phase 11).
        if repeat {
            let rt_of = |t: usize| rts[a + t];
            for t in 0..ne {
                let mut sum = 0.0;
                for f in 0..nf {
                    let w = scratch.trace[t * nf + f];
                    if w <= 0.0 {
                        continue;
                    }
                    let mut nb = 0.0f64;
                    for v in t.saturating_sub(2)..(t + 3).min(ne) {
                        if v != t && (rt_of(v) - rt_of(t)).abs() <= 8.0 {
                            nb = nb.max(scratch.trace[v * nf + f]);
                        }
                    }
                    sum += w.min(nb);
                }
                best_repeat = best_repeat.max(sum / sqrt_l);
            }
        }
    }
    (best, best_repeat)
}

/// Score one candidate against the eligible spectra of one window group (test wrapper).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn score_in_group(
    c: &Candidate,
    masses: &[f64],
    sp: &Spectra,
    g: &WindowGroup,
    occ: Option<&Occupancy>,
    neglnp: &[f64],
    cfg: &PrescreenConfig,
    frag: &mut Vec<f64>,
    hits: &mut Vec<usize>,
    trace: &mut Vec<f64>,
) -> (f64, f64) {
    let mut scratch = ScoreScratch {
        frag: std::mem::take(frag),
        hits: std::mem::take(hits),
        trace: std::mem::take(trace),
        ..ScoreScratch::default()
    };
    let out = score_in_group_scratch(
        c.nz,
        c.rt,
        masses,
        sp,
        g,
        occ,
        None,
        neglnp,
        cfg,
        &mut scratch,
    );
    *frag = scratch.frag;
    *hits = scratch.hits;
    *trace = scratch.trace;
    out
}

/// One spectrum's score for one fragment list: every peak that is the nearest positive-intensity
/// peak of at least one fragment counts once, in ascending peak order, as
/// `-ln p / sqrt(L)` times the low-m/z weight. With `owners`, the first fragment matching each peak also records that peak's weight
/// in its slot (the repeat bonus's per-fragment trace).
#[allow(clippy::too_many_arguments)]
fn spectrum_score(
    frag: &[f64],
    mz: &[f32],
    positive: &[bool],
    neglnp: &[f64],
    sqrt_l: f64,
    cfg: &PrescreenConfig,
    hits: &mut Vec<usize>,
    owners: Option<&mut [f64]>,
    occupancy: Option<OccupancyRow>,
) -> f64 {
    hits.clear();
    // Skip the search for a fragment with no peak anywhere in its bin range (exact).
    let present = |f: usize| match occupancy {
        Some((row, bins)) => any_bit(row, bins[f].0, bins[f].1),
        None => true,
    };
    // One search per fragment. With `owners`, the first fragment matching a peak owns it;
    // its weight is the peak's rarity weight.
    let mut owners = owners;
    for (f, &x) in frag.iter().enumerate() {
        if !present(f) {
            continue;
        }
        if let Some(p) = nearest_index(mz, x, cfg.frag_tol_da) {
            if positive[p] {
                if let Some(row) = owners.as_deref_mut() {
                    if !hits.contains(&p) {
                        let low = if (mz[p] as f64) < cfg.low_mz_threshold {
                            cfg.low_mz_weight
                        } else {
                            1.0
                        };
                        row[f] = neglnp[p] * low;
                    }
                }
                hits.push(p);
            }
        }
    }
    hits.sort_unstable();
    hits.dedup();
    let mut total = 0.0;
    for &p in hits.iter() {
        let value = neglnp[p] / sqrt_l;
        let w = if (mz[p] as f64) < cfg.low_mz_threshold {
            cfg.low_mz_weight
        } else {
            1.0
        };
        total += value * w;
    }
    total
}

/// Candidate lists per window group: the groups whose bounds hold the precursor m/z.
fn group_members_compact(sp: &Spectra, cands: &CandidateStore, pmz: &[f64]) -> Vec<Vec<u32>> {
    let mut by_lower: Vec<(f64, f64, usize)> = sp
        .groups
        .iter()
        .enumerate()
        .map(|(i, g)| (g.lower, g.upper, i))
        .collect();
    by_lower.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
    // A window holding `m` has `lower > m - width`; twice the widest width leaves room for
    // the rounding of the widths, so the scan starts at the first window that can hold `m`.
    let reach = 2.0 * by_lower.iter().map(|w| w.1 - w.0).fold(0.0f64, f64::max);
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); sp.groups.len()];
    for (i, &m) in pmz.iter().enumerate().take(cands.len()) {
        if !cands.is_parsed(i) {
            continue;
        }
        let j = by_lower.partition_point(|w| w.0 < m - reach);
        let k = by_lower.partition_point(|w| w.0 <= m);
        for &(lo, hi, g) in &by_lower[j..k] {
            if lo <= m && m < hi {
                members[g].push(i as u32);
            }
        }
    }
    members
}

#[cfg(test)]
fn group_members(sp: &Spectra, cands: &[Option<Candidate>], pmz: &[f64]) -> Vec<Vec<u32>> {
    let store = candidate_store_from_slice(cands);
    group_members_compact(sp, &store, pmz)
}

#[cfg(test)]
fn candidate_store_from_slice(cands: &[Option<Candidate>]) -> CandidateStore {
    let mut nz = vec![0u8; cands.len()];
    let has_rt = cands
        .iter()
        .any(|c| matches!(c, Some(Candidate { rt: Some(_), .. })));
    let mut rt_lo = if has_rt {
        vec![f64::NAN; cands.len()]
    } else {
        Vec::new()
    };
    let mut rt_hi = if has_rt {
        vec![f64::NAN; cands.len()]
    } else {
        Vec::new()
    };
    for (i, c) in cands.iter().enumerate() {
        if let Some(cand) = c {
            nz[i] = cand.nz.clamp(1, u8::MAX as i32) as u8;
            if has_rt {
                if let Some((l, h)) = cand.rt {
                    rt_lo[i] = l;
                    rt_hi[i] = h;
                }
            }
        }
    }
    CandidateStore {
        nz,
        rt: has_rt.then_some((rt_lo, rt_hi)),
    }
}

/// Score every candidate chunk-by-chunk (capped at `1 << 20` candidates per chunk so `got`
/// stays <= 16 MB on 1-window AIF runs): NaN for a candidate whose peptidoform cannot be parsed.
#[allow(clippy::too_many_arguments)]
fn score_all_compact(
    sp: &Spectra,
    cands: &CandidateStore,
    members: &[Vec<u32>],
    cfg: &PrescreenConfig,
    fill_masses: &(dyn Fn(usize, &mut ParsedPeptidoform, &mut Vec<f64>) + Sync),
) -> (Vec<f64>, Vec<f64>) {
    const SCORE_CHUNK: usize = 1 << 20;
    let n = cands.len();
    let mut repeat = vec![0.0f64; if cfg.repeat_bonus > 0.0 { n } else { 0 }];
    let mut score: Vec<f64> = (0..n)
        .map(|i| if cands.is_parsed(i) { 0.0 } else { f64::NAN })
        .collect();
    for (gi, g) in sp.groups.iter().enumerate() {
        if members[gi].is_empty() {
            continue;
        }
        let hist = Histogram::build((g.first..g.first + g.count).map(|s| sp.peaks(s)), sp.nbin);
        let base = sp.offsets[g.first];
        let end = sp.offsets[g.first + g.count];
        let occ = Occupancy::build(sp, g, &hist);
        let crowd_factor = compute_crowd_factor(sp, g, cfg);
        let neglnp: Vec<f64> = sp.mz[base..end]
            .par_iter()
            .map(|&m| -hist.probability(m as f64).ln())
            .collect();
        drop(hist);
        let g_count = g.count;
        let use_pruned = cfg.repeat_bonus <= 0.0;
        for chunk in members[gi].chunks(SCORE_CHUNK) {
            let got: Vec<(f64, f64)> = chunk
                .par_iter()
                .map_init(
                    || ScoreScratch {
                        ub: if use_pruned {
                            vec![0.0f64; g_count]
                        } else {
                            Vec::new()
                        },
                        ..ScoreScratch::default()
                    },
                    |scratch, &i| {
                        let idx = i as usize;
                        debug_assert!(cands.is_parsed(idx));
                        fill_masses(idx, &mut scratch.parsed, &mut scratch.masses);
                        let mut masses = std::mem::take(&mut scratch.masses);
                        let res = score_in_group_scratch(
                            cands.nz[idx] as i32,
                            cands.rt(idx),
                            &masses,
                            sp,
                            g,
                            Some(&occ),
                            crowd_factor.as_deref(),
                            &neglnp,
                            cfg,
                            scratch,
                        );
                        masses.clear();
                        scratch.masses = masses;
                        res
                    },
                )
                .collect();
            for (&i, (v, r)) in chunk.iter().zip(got) {
                let s = &mut score[i as usize];
                *s = s.max(v);
                if let Some(q) = repeat.get_mut(i as usize) {
                    *q = q.max(r);
                }
            }
        }
    }
    (score, repeat)
}

/// Score every candidate (test wrapper).
#[cfg(test)]
fn score_all(
    sp: &Spectra,
    cands: &[Option<Candidate>],
    members: &[Vec<u32>],
    cfg: &PrescreenConfig,
    masses_of: &(dyn Fn(usize) -> Vec<f64> + Sync),
) -> (Vec<f64>, Vec<f64>) {
    let store = candidate_store_from_slice(cands);
    let fill = |i: usize, _parsed: &mut ParsedPeptidoform, out: &mut Vec<f64>| {
        *out = masses_of(i);
    };
    score_all_compact(sp, &store, members, cfg, &fill)
}

/// The orchestrators' hook: when `prescreen.enabled`, screen `lib_p` on this run's MS2 inside
/// the fitted `windows` and return the survivors table for extract's `restrict_candidates`.
pub fn run_if_enabled(
    cfg: &mumdia_core::config::Config,
    config_hash: &str,
    ms2: &str,
    lib_p: &str,
    windows: &str,
    out_dir: &str,
) -> Result<Option<String>> {
    if !cfg.prescreen.enabled {
        return Ok(None);
    }
    let out = format!("{out_dir}/prescreen_survivors.parquet");
    info!(stage = %"prescreen", "run: stage start");
    run(PrescreenParams {
        ms2,
        library_precursors: lib_p,
        run_windows: Some(windows),
        out: &out,
        config: cfg,
        config_hash,
        tags_only: false,
    })?;
    Ok(Some(out))
}

/// The orchestrator's hook before prediction, without any retention time: the database-free
/// tag prefilter (`prescreen.tag_prefilter`), the fragment-rarity score over the whole gradient
/// of each candidate's isolation window (`prescreen.score_before_prediction`, with the preset,
/// target and crowding settings of `prescreen`), or both, a candidate then having to pass both.
/// `table` is the peptidoform table or an imported library's precursors. Returns the survivors
/// table, or `None` when neither is set.
pub fn run_before_prediction(
    cfg: &Config,
    config_hash: &str,
    ms2: &str,
    table: &str,
    out_dir: &str,
) -> Result<Option<String>> {
    let p = &cfg.prescreen;
    if !p.tag_prefilter && !p.score_before_prediction {
        return Ok(None);
    }
    if p.tag_prefilter && p.score_before_prediction {
        return run_both_before_prediction(cfg, config_hash, ms2, table, out_dir);
    }
    let mut parts: Vec<String> = Vec::new();
    if p.tag_prefilter {
        let out = format!("{out_dir}/tag_prefilter_survivors.parquet");
        info!(stage = %"tag-prefilter", "run: stage start");
        run(PrescreenParams {
            ms2,
            library_precursors: table,
            run_windows: None,
            out: &out,
            config: cfg,
            config_hash,
            tags_only: true,
        })?;
        parts.push(out);
    }
    if p.score_before_prediction {
        let out = format!("{out_dir}/score_prefilter_survivors.parquet");
        info!(stage = %"score-prefilter", "run: stage start");
        run(PrescreenParams {
            ms2,
            library_precursors: table,
            run_windows: None,
            out: &out,
            config: cfg,
            config_hash,
            tags_only: false,
        })?;
        parts.push(out);
    }
    if parts.len() == 1 {
        return Ok(parts.pop());
    }
    // Both: a candidate must pass both.
    let out = format!("{out_dir}/prediction_prefilter_survivors.parquet");
    intersect_survivors(&parts[0], &parts[1], &out, config_hash)?;
    Ok(Some(out))
}

enum StreamStep<T> {
    Item(T),
    End,
    Unsorted,
}

struct SurvivorCursor<'a> {
    path: &'a str,
    reader: mumdia_io::table::BatchReader,
    batch: Option<(arrow::record_batch::RecordBatch, usize, usize)>,
    row: usize,
    row_offset: usize,
    interner: StrInterner,
    col_cid: usize,
    col_label: usize,
    prev: Option<(u32, u32)>,
    count: usize,
}

impl<'a> SurvivorCursor<'a> {
    fn open(path: &'a str) -> Result<SurvivorCursor<'a>> {
        let f = TableFile::open(path)?;
        let reader = f.batches_dict(Some(&["candidate_id", "label"]), 1 << 16, &["label"])?;
        let schema = reader.schema();
        let col_cid = schema
            .index_of("candidate_id")
            .map_err(|_| anyhow::anyhow!("{path}: missing column 'candidate_id'"))?;
        let col_label = schema
            .index_of("label")
            .map_err(|_| anyhow::anyhow!("{path}: missing column 'label'"))?;
        Ok(SurvivorCursor {
            path,
            reader,
            batch: None,
            row: 0,
            row_offset: 0,
            interner: StrInterner::new(),
            col_cid,
            col_label,
            prev: None,
            count: 0,
        })
    }

    fn next_row(&mut self) -> Result<StreamStep<(u32, u32)>> {
        use arrow::array::UInt32Array;
        loop {
            if let Some((ref batch, len, base_offset)) = self.batch {
                if self.row < len {
                    let k = self.row;
                    self.row += 1;
                    let c_arr = batch
                        .column(self.col_cid)
                        .as_any()
                        .downcast_ref::<UInt32Array>()
                        .ok_or_else(|| {
                            anyhow::anyhow!("{}: column 'candidate_id' is not u32", self.path)
                        })?;
                    let sb = StrBatch::of(batch.column(self.col_label)).ok_or_else(|| {
                        anyhow::anyhow!("{}: column 'label' is not utf8", self.path)
                    })?;
                    let cid = c_arr.value(k);
                    let lid = self.interner.row(&sb, k).ok_or_else(|| {
                        anyhow::anyhow!(
                            "{}: column 'label' has a NULL at row {}",
                            self.path,
                            base_offset + k
                        )
                    })?;
                    if let Some((pc, pl)) = self.prev {
                        let dict = self.interner.values();
                        let ord = pc
                            .cmp(&cid)
                            .then_with(|| dict[pl as usize].cmp(&dict[lid as usize]));
                        if ord == std::cmp::Ordering::Greater {
                            return Ok(StreamStep::Unsorted);
                        }
                    }
                    self.prev = Some((cid, lid));
                    self.count += 1;
                    return Ok(StreamStep::Item((cid, lid)));
                }
            }
            match self.reader.next() {
                Some(b) => {
                    let b = b?;
                    let len = b.num_rows();
                    let base = self.row_offset;
                    self.row_offset += len;
                    let c_arr = b
                        .column(self.col_cid)
                        .as_any()
                        .downcast_ref::<UInt32Array>()
                        .ok_or_else(|| {
                            anyhow::anyhow!("{}: column 'candidate_id' is not u32", self.path)
                        })?;
                    require_no_nulls(c_arr, "candidate_id", self.path, base)?;
                    let sb = StrBatch::of(b.column(self.col_label)).ok_or_else(|| {
                        anyhow::anyhow!("{}: column 'label' is not utf8", self.path)
                    })?;
                    self.interner.begin(&sb);
                    self.row = 0;
                    self.batch = Some((b, len, base));
                }
                None => return Ok(StreamStep::End),
            }
        }
    }

    fn label_str(&self, lid: u32) -> &str {
        self.interner.values()[lid as usize].as_str()
    }
}

struct IdCursor<'a> {
    path: &'a str,
    reader: mumdia_io::table::BatchReader,
    batch: Option<(arrow::record_batch::RecordBatch, usize)>,
    row: usize,
    row_offset: usize,
    col_cid: usize,
    prev: Option<u32>,
    distinct_count: usize,
}

impl<'a> IdCursor<'a> {
    fn open(path: &'a str) -> Result<IdCursor<'a>> {
        let f = TableFile::open(path)?;
        let reader = f.batches(Some(&["candidate_id"]), 1 << 16)?;
        let col_cid = reader
            .schema()
            .index_of("candidate_id")
            .map_err(|_| anyhow::anyhow!("{path}: missing column 'candidate_id'"))?;
        Ok(IdCursor {
            path,
            reader,
            batch: None,
            row: 0,
            row_offset: 0,
            col_cid,
            prev: None,
            distinct_count: 0,
        })
    }

    fn next_id(&mut self) -> Result<StreamStep<u32>> {
        use arrow::array::UInt32Array;
        loop {
            if let Some((ref batch, len)) = self.batch {
                if self.row < len {
                    let k = self.row;
                    self.row += 1;
                    let c_arr = batch
                        .column(self.col_cid)
                        .as_any()
                        .downcast_ref::<UInt32Array>()
                        .ok_or_else(|| {
                            anyhow::anyhow!("{}: column 'candidate_id' is not u32", self.path)
                        })?;
                    let cid = c_arr.value(k);
                    if let Some(prev) = self.prev {
                        if prev > cid {
                            return Ok(StreamStep::Unsorted);
                        }
                        if prev != cid {
                            self.distinct_count += 1;
                        }
                    } else {
                        self.distinct_count = 1;
                    }
                    self.prev = Some(cid);
                    return Ok(StreamStep::Item(cid));
                }
            }
            match self.reader.next() {
                Some(b) => {
                    let b = b?;
                    let len = b.num_rows();
                    let base = self.row_offset;
                    self.row_offset += len;
                    let c_arr = b
                        .column(self.col_cid)
                        .as_any()
                        .downcast_ref::<UInt32Array>()
                        .ok_or_else(|| {
                            anyhow::anyhow!("{}: column 'candidate_id' is not u32", self.path)
                        })?;
                    require_no_nulls(c_arr, "candidate_id", self.path, base)?;
                    self.row = 0;
                    self.batch = Some((b, len));
                }
                None => return Ok(StreamStep::End),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_intersect_report(
    out: &str,
    a_path: &str,
    b_path: &str,
    config_hash: &str,
    rows: u64,
    content_hash: String,
    n_t: usize,
    n_d: usize,
    a_count: usize,
    b_count: usize,
    elapsed_ms: u128,
) -> Result<()> {
    let mut stats: BTreeMap<String, serde_json::Value> = Default::default();
    stats.insert("survivors".into(), json!(rows));
    stats.insert("targets".into(), json!(n_t));
    stats.insert("decoys".into(), json!(n_d));
    stats.insert(
        "target_decoy_ratio".into(),
        json!(if n_d > 0 {
            n_t as f64 / n_d as f64
        } else {
            f64::NAN
        }),
    );
    stats.insert("tag_prefilter_survivors".into(), json!(a_count));
    stats.insert("score_prefilter_survivors".into(), json!(b_count));
    ArtifactReport {
        logical_name: "prescreen_survivors".to_string(),
        schema_name: artifact::PRESCAN_SURVIVORS.0.to_string(),
        schema_version: artifact::PRESCAN_SURVIVORS.1,
        stage: "prescreen".to_string(),
        rows,
        content_hash,
        params: json!({
            "tag_prefilter": a_path,
            "score_prefilter": b_path,
            "config_hash": config_hash,
        }),
        stats,
        model_identity: None,
        elapsed_ms,
    }
    .write_for(out)?;
    info!(out = %out, rows, "prescreen: tag prefilter and score prefilter intersected");
    Ok(())
}

fn check_intersect_guards(
    a_count: usize,
    b_count: usize,
    rows: usize,
    n_t: usize,
    n_d: usize,
) -> Result<()> {
    if a_count > 0 && rows == 0 {
        anyhow::bail!(
            "prescreen: no candidate passed both the tag prefilter ({a_count} survivors) and the \
             score prefilter ({b_count} survivors)"
        );
    }
    if rows > 1000 && (n_t == 0 || n_d == 0) {
        anyhow::bail!(
            "prescreen survivors are single-label (targets {n_t}, decoys {n_d}); \
             target-decoy exchangeability is destroyed and downstream FDR would be invalid"
        );
    }
    Ok(())
}

/// Unsorted-input fallback for [`intersect_survivors`]: compact sorted `Vec<(u32, u32)>` +
/// `Vec<u32>` merge written via `write_table_chunked_hashed`.
fn intersect_survivors_fallback(
    a_path: &str,
    b_path: &str,
    out: &str,
    config_hash: &str,
    t0: Instant,
) -> Result<()> {
    use arrow::array::UInt32Array;

    let mut a_rows: Vec<(u32, u32)> = Vec::new();
    let mut interner = StrInterner::new();
    {
        let fa = TableFile::open(a_path)?;
        let reader = fa.batches_dict(Some(&["candidate_id", "label"]), 1 << 16, &["label"])?;
        let schema = reader.schema();
        let ic = schema
            .index_of("candidate_id")
            .map_err(|_| anyhow::anyhow!("{a_path}: missing column 'candidate_id'"))?;
        let il = schema
            .index_of("label")
            .map_err(|_| anyhow::anyhow!("{a_path}: missing column 'label'"))?;
        let mut offset = 0usize;
        for b in reader {
            let b = b?;
            let len = b.num_rows();
            let c_arr = b
                .column(ic)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow::anyhow!("{a_path}: column 'candidate_id' is not u32"))?;
            require_no_nulls(c_arr, "candidate_id", a_path, offset)?;
            let sb = StrBatch::of(b.column(il))
                .ok_or_else(|| anyhow::anyhow!("{a_path}: column 'label' is not utf8"))?;
            interner.begin(&sb);
            a_rows.reserve(len);
            for k in 0..len {
                let lid = interner.row(&sb, k).ok_or_else(|| {
                    anyhow::anyhow!("{a_path}: column 'label' has a NULL at row {}", offset + k)
                })?;
                a_rows.push((c_arr.value(k), lid));
            }
            offset += len;
        }
    }
    let dict = interner.into_values();
    a_rows.sort_unstable_by(|x, y| {
        x.0.cmp(&y.0)
            .then_with(|| dict[x.1 as usize].cmp(&dict[y.1 as usize]))
    });

    let mut b_ids: Vec<u32> = Vec::new();
    {
        let fb = TableFile::open(b_path)?;
        let reader = fb.batches(Some(&["candidate_id"]), 1 << 16)?;
        let ic = reader
            .schema()
            .index_of("candidate_id")
            .map_err(|_| anyhow::anyhow!("{b_path}: missing column 'candidate_id'"))?;
        let mut offset = 0usize;
        for b in reader {
            let b = b?;
            let len = b.num_rows();
            let c_arr = b
                .column(ic)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow::anyhow!("{b_path}: column 'candidate_id' is not u32"))?;
            require_no_nulls(c_arr, "candidate_id", b_path, offset)?;
            b_ids.extend_from_slice(c_arr.values());
            offset += len;
        }
    }
    b_ids.sort_unstable();
    b_ids.dedup();

    let a_count = a_rows.len();
    let b_count = b_ids.len();
    let mut keep: Vec<(u32, u32)> = Vec::new();
    let mut bi = 0usize;
    for (ac, al) in a_rows {
        while bi < b_ids.len() && b_ids[bi] < ac {
            bi += 1;
        }
        if bi < b_ids.len() && b_ids[bi] == ac {
            keep.push((ac, al));
        }
    }
    drop(b_ids);
    let target_id = dict.iter().position(|s| s == "target").map(|i| i as u32);
    let n_t = keep.iter().filter(|&&(_, l)| target_id == Some(l)).count();
    let n_d = keep.len() - n_t;
    check_intersect_guards(a_count, b_count, keep.len(), n_t, n_d)?;
    let written = write_table_chunked_hashed(out, keep.len(), |r| {
        Ok(vec![
            Col::U32(
                "candidate_id".into(),
                keep[r.clone()].iter().map(|&(c, _)| c).collect(),
            ),
            Col::Str(
                "label".into(),
                keep[r]
                    .iter()
                    .map(|&(_, l)| dict[l as usize].clone())
                    .collect(),
            ),
        ])
    })?;
    drop(keep);
    write_intersect_report(
        out,
        a_path,
        b_path,
        config_hash,
        written.rows,
        written.content_hash,
        n_t,
        n_d,
        a_count,
        b_count,
        t0.elapsed().as_millis(),
    )
}

/// The candidates of both survivors tables `a` and `b`, written to `out` with its report,
/// under the guards every survivors table of this stage passes ([`run`]): the two prefilters
/// each passed them, and their intersection can still be empty or hold one label only.
/// Streams sorted inputs through a two-pointer merge (< 20 MB RAM) and falls back to a compact
/// sort-merge if either input is unsorted.
fn intersect_survivors(a_path: &str, b_path: &str, out: &str, config_hash: &str) -> Result<()> {
    let t0 = Instant::now();
    let mut a_cur = SurvivorCursor::open(a_path)?;
    let mut b_cur = IdCursor::open(b_path)?;
    let mut writer = TableWriter::new(out).with_content_hash();
    let mut buf_cid: Vec<u32> = Vec::with_capacity(WRITE_TABLE_CHUNK_ROWS);
    let mut buf_lbl: Vec<String> = Vec::with_capacity(WRITE_TABLE_CHUNK_ROWS);
    let mut rows = 0usize;
    let mut n_t = 0usize;
    let mut n_d = 0usize;

    let mut cur_a = match a_cur.next_row()? {
        StreamStep::Item(v) => Some(v),
        StreamStep::End => None,
        StreamStep::Unsorted => {
            drop(writer);
            return intersect_survivors_fallback(a_path, b_path, out, config_hash, t0);
        }
    };
    let mut cur_b = match b_cur.next_id()? {
        StreamStep::Item(v) => Some(v),
        StreamStep::End => None,
        StreamStep::Unsorted => {
            drop(writer);
            return intersect_survivors_fallback(a_path, b_path, out, config_hash, t0);
        }
    };

    while let Some((ac, al)) = cur_a {
        match cur_b {
            None => break,
            Some(bc) if bc < ac => {
                cur_b = match b_cur.next_id()? {
                    StreamStep::Item(v) => Some(v),
                    StreamStep::End => None,
                    StreamStep::Unsorted => {
                        drop(writer);
                        return intersect_survivors_fallback(a_path, b_path, out, config_hash, t0);
                    }
                };
            }
            Some(bc) if bc == ac => {
                let lbl = a_cur.label_str(al);
                if lbl == "target" {
                    n_t += 1;
                } else {
                    n_d += 1;
                }
                buf_cid.push(ac);
                buf_lbl.push(lbl.to_string());
                rows += 1;
                if buf_cid.len() == WRITE_TABLE_CHUNK_ROWS {
                    writer.write_cols(vec![
                        Col::U32("candidate_id".into(), std::mem::take(&mut buf_cid)),
                        Col::Str("label".into(), std::mem::take(&mut buf_lbl)),
                    ])?;
                    buf_cid.reserve(WRITE_TABLE_CHUNK_ROWS);
                    buf_lbl.reserve(WRITE_TABLE_CHUNK_ROWS);
                }
                // Advance only `a` so duplicate `candidate_id` rows in `a` all match `bc` once.
                cur_a = match a_cur.next_row()? {
                    StreamStep::Item(v) => Some(v),
                    StreamStep::End => None,
                    StreamStep::Unsorted => {
                        drop(writer);
                        return intersect_survivors_fallback(a_path, b_path, out, config_hash, t0);
                    }
                };
            }
            Some(_) => {
                cur_a = match a_cur.next_row()? {
                    StreamStep::Item(v) => Some(v),
                    StreamStep::End => None,
                    StreamStep::Unsorted => {
                        drop(writer);
                        return intersect_survivors_fallback(a_path, b_path, out, config_hash, t0);
                    }
                };
            }
        }
    }
    // Drain both cursors so `count`/`distinct_count` and monotonicity cover the entire files.
    while cur_a.is_some() {
        cur_a = match a_cur.next_row()? {
            StreamStep::Item(v) => Some(v),
            StreamStep::End => None,
            StreamStep::Unsorted => {
                drop(writer);
                return intersect_survivors_fallback(a_path, b_path, out, config_hash, t0);
            }
        };
    }
    while cur_b.is_some() {
        cur_b = match b_cur.next_id()? {
            StreamStep::Item(v) => Some(v),
            StreamStep::End => None,
            StreamStep::Unsorted => {
                drop(writer);
                return intersect_survivors_fallback(a_path, b_path, out, config_hash, t0);
            }
        };
    }
    // Guards fire BEFORE `close_hashed` so an abandoned AtomicPath temp file auto-cleans.
    if let Err(e) = check_intersect_guards(a_cur.count, b_cur.distinct_count, rows, n_t, n_d) {
        drop(writer);
        return Err(e);
    }
    if rows == 0 || !buf_cid.is_empty() {
        writer.write_cols(vec![
            Col::U32("candidate_id".into(), buf_cid),
            Col::Str("label".into(), buf_lbl),
        ])?;
    }
    let written = writer.close_hashed()?;
    write_intersect_report(
        out,
        a_path,
        b_path,
        config_hash,
        written.rows,
        written.content_hash,
        n_t,
        n_d,
        a_cur.count,
        b_cur.distinct_count,
        t0.elapsed().as_millis(),
    )
}

/// Copy the rows of `input` whose `id_col` is among the survivors' `candidate_id`s to `out`,
/// streaming, in input order and with the input schema. Returns the rows written.
pub fn filter_rows(input: &str, id_col: &str, survivors: &str, out: &str) -> Result<u64> {
    use arrow::array::{Array, BooleanArray, UInt32Array};
    use arrow::compute::filter_record_batch;
    use mumdia_io::table::BatchWriter;
    mumdia_io::refuse_output_over_input(out, &[("input", input), ("survivors", survivors)])?;
    let ids = TableFile::open(survivors)?.u32("candidate_id")?;
    let max = ids.iter().copied().max().unwrap_or(0) as usize;
    let mut keep = vec![false; max + 1];
    for &i in &ids {
        keep[i as usize] = true;
    }
    drop(ids);
    let t = TableFile::open(input)?;
    let reader = t.batches(None, 1 << 16)?;
    let schema = reader.schema();
    let ix = schema
        .index_of(id_col)
        .map_err(|_| anyhow::anyhow!("{input}: no column '{id_col}'"))?;
    let mut w = BatchWriter::with_row_group_rows(out, schema.clone(), 1 << 17)?;
    let mut rows = 0u64;
    for b in reader {
        let b = b?;
        let col = b
            .column(ix)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("{input}: '{id_col}' is not u32"))?;
        let mask: BooleanArray = (0..col.len())
            .map(|i| Some(keep.get(col.value(i) as usize).copied().unwrap_or(false)))
            .collect();
        let kept = filter_record_batch(&b, &mask)?;
        if kept.num_rows() > 0 {
            rows += kept.num_rows() as u64;
            w.write(&kept)?;
        }
    }
    w.close()?;
    Ok(rows)
}

enum Widened<'a> {
    F64(&'a arrow::array::Float64Array),
    F32(&'a arrow::array::Float32Array),
}

impl<'a> Widened<'a> {
    fn of(col: &'a arrow::array::ArrayRef, path: &str, name: &str) -> Result<Widened<'a>> {
        if let Some(a) = col.as_any().downcast_ref::<arrow::array::Float64Array>() {
            return Ok(Widened::F64(a));
        }
        if let Some(a) = col.as_any().downcast_ref::<arrow::array::Float32Array>() {
            return Ok(Widened::F32(a));
        }
        anyhow::bail!("{path}: column '{name}' is neither f64 nor f32")
    }

    #[inline]
    fn get(&self, k: usize) -> f64 {
        use arrow::array::Array;
        match self {
            Widened::F64(a) => {
                if a.is_null(k) {
                    f64::NAN
                } else {
                    a.value(k)
                }
            }
            Widened::F32(a) => {
                if a.is_null(k) {
                    f64::NAN
                } else {
                    f64::from(a.value(k))
                }
            }
        }
    }
}

/// Stream `run_windows` directly into pre-slacked `(rt_lo - slack, rt_hi + slack)` arrays aligned
/// with `cid` (NaN/NaN for unbounded or missing rows), using a 3-way join:
/// identity (zero secondary table), dense non-identity (`maxc <= 2 * max(n, 1024)`), or sparse
/// binary-search over sorted `(candidate_id, row_index)`.
fn load_run_windows(
    path: &str,
    cid: &[u32],
    maxc: usize,
    slack: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    use arrow::array::UInt32Array;

    let n = cid.len();
    let mut rt_lo = vec![f64::NAN; n];
    let mut rt_hi = vec![f64::NAN; n];
    let is_identity = cid.iter().enumerate().all(|(i, &c)| c as usize == i);
    let is_dense = !is_identity && maxc <= n.max(1024).saturating_mul(2);

    let mut lo_by = if is_dense {
        vec![f64::NAN; maxc + 1]
    } else {
        Vec::new()
    };
    let mut hi_by = if is_dense {
        vec![f64::NAN; maxc + 1]
    } else {
        Vec::new()
    };
    let mut cid_to_row: Vec<(u32, u32)> = if !is_identity && !is_dense {
        let mut v: Vec<(u32, u32)> = cid
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i as u32))
            .collect();
        v.sort_unstable_by_key(|&(c, _)| c);
        v
    } else {
        Vec::new()
    };

    let rw = TableFile::open(path)?;
    let reader = rw.batches(Some(&["candidate_id", "rt_lo", "rt_hi"]), 1 << 16)?;
    let schema = reader.schema();
    let ic = schema
        .index_of("candidate_id")
        .map_err(|_| anyhow::anyhow!("{path}: missing column 'candidate_id'"))?;
    let ilo = schema
        .index_of("rt_lo")
        .map_err(|_| anyhow::anyhow!("{path}: missing column 'rt_lo'"))?;
    let ihi = schema
        .index_of("rt_hi")
        .map_err(|_| anyhow::anyhow!("{path}: missing column 'rt_hi'"))?;
    let mut row_offset = 0usize;
    for batch in reader {
        let batch = batch?;
        let c_arr = batch
            .column(ic)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("{path}: column 'candidate_id' is not u32"))?;
        require_no_nulls(c_arr, "candidate_id", path, row_offset)?;
        let lo_arr = Widened::of(batch.column(ilo), path, "rt_lo")?;
        let hi_arr = Widened::of(batch.column(ihi), path, "rt_hi")?;
        for k in 0..batch.num_rows() {
            let c = c_arr.value(k);
            let l = lo_arr.get(k);
            let h = hi_arr.get(k);
            let (sl, sh) = if l.is_finite() && h.is_finite() {
                (l - slack, h + slack)
            } else {
                (f64::NAN, f64::NAN)
            };
            if is_identity {
                let cu = c as usize;
                if cu < n {
                    rt_lo[cu] = sl;
                    rt_hi[cu] = sh;
                }
            } else if is_dense {
                let cu = c as usize;
                if cu <= maxc {
                    lo_by[cu] = sl;
                    hi_by[cu] = sh;
                }
            } else {
                let mut pos = cid_to_row.partition_point(|&(x, _)| x < c);
                while pos < cid_to_row.len() && cid_to_row[pos].0 == c {
                    let row = cid_to_row[pos].1 as usize;
                    rt_lo[row] = sl;
                    rt_hi[row] = sh;
                    pos += 1;
                }
            }
        }
        row_offset += batch.num_rows();
    }
    drop(rw);
    if is_dense {
        for (i, &c) in cid.iter().enumerate() {
            rt_lo[i] = lo_by[c as usize];
            rt_hi[i] = hi_by[c as usize];
        }
        drop(lo_by);
        drop(hi_by);
    } else if !cid_to_row.is_empty() {
        cid_to_row.clear();
        drop(cid_to_row);
    }
    Ok((rt_lo, rt_hi))
}

struct LoadedInputs {
    sp: Spectra,
    cid: Vec<u32>,
    pform_off: Vec<usize>,
    pform_data: String,
    charge: Vec<i32>,
    pmz: Vec<f64>,
    label_id: Vec<u32>,
    label_dict: Vec<String>,
    cands: CandidateStore,
    scoped_mod: Vec<bool>,
    unparsed: usize,
    unbounded: usize,
    members: Vec<Vec<u32>>,
}

/// Load spectra, library columns, optional `run_windows`, and run a single fused parallel
/// peptidoform parse computing `nz`, optional `pmz` (when `precursor_mz` is absent), and optional
/// `scoped_mod` (when `cfg.scope == PrescreenScope::Modified`).
fn load_inputs(
    ms2: &str,
    library_precursors: &str,
    run_windows: Option<&str>,
    cfg: &PrescreenConfig,
    scope_mods: &[ScopeMod],
    keep_charge: bool,
    t0: Instant,
) -> Result<LoadedInputs> {
    let sp = Spectra::load(ms2)?;
    info!(
        spectra = sp.rt.len(),
        peaks = sp.mz.len(),
        windows = sp.groups.len(),
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "prescreen: loaded spectra"
    );

    let lib = TableFile::open(library_precursors)?;
    // A library carries `candidate_id` and `precursor_mz`. The peptidoform table written
    // before prediction carries neither: its row key is `id` and the precursor m/z follows
    // from the sequence and charge, so the screen can run before any predictor does.
    let id_col = if lib.has_column("candidate_id") {
        "candidate_id"
    } else {
        "id"
    };
    let cid = lib.u32(id_col)?;
    let (pform_off, pform_data) = lib.str_flat("peptidoform")?;
    let charge = lib.i32("charge")?;
    let has_pmz = lib.has_column("precursor_mz");
    let existing_pmz = if has_pmz {
        lib.f64("precursor_mz")?
    } else {
        Vec::new()
    };
    let (label_id, label_dict) = lib.str_interned("label")?;
    drop(lib);
    let n = cid.len();
    let maxc = cid.iter().copied().max().unwrap_or(0) as usize;

    // Without run windows every candidate is unbounded, so the RT arrays are not allocated.
    let rt = match run_windows {
        None => None,
        Some(path) => Some(load_run_windows(path, &cid, maxc, cfg.rt_slack_s)?),
    };

    // Single fused parallel parse pass computing `nz`, missing `pmz`, and `scoped_mod`.
    const PARSE_CHUNK: usize = 1 << 16;
    let need_pmz = !has_pmz;
    let need_scope_mod = cfg.scope == PrescreenScope::Modified;
    let n_chunks = n.div_ceil(PARSE_CHUNK);
    let mut nz = vec![0u8; n];
    let mut pmz = if has_pmz {
        existing_pmz
    } else {
        vec![f64::NAN; n]
    };
    let mut scoped_mod = if need_scope_mod {
        vec![false; n]
    } else {
        Vec::new()
    };
    let nz_chunks: Vec<&mut [u8]> = nz.chunks_mut(PARSE_CHUNK).collect();
    let pmz_chunks: Vec<Option<&mut [f64]>> = if need_pmz {
        pmz.chunks_mut(PARSE_CHUNK).map(Some).collect()
    } else {
        (0..n_chunks).map(|_| None).collect()
    };
    let scope_chunks: Vec<Option<&mut [bool]>> = if need_scope_mod {
        scoped_mod.chunks_mut(PARSE_CHUNK).map(Some).collect()
    } else {
        (0..n_chunks).map(|_| None).collect()
    };
    let max_frag = cfg.max_frag_charge;
    let scope_match = cfg.scope_match;
    nz_chunks
        .into_par_iter()
        .zip(pmz_chunks.into_par_iter())
        .zip(scope_chunks.into_par_iter())
        .enumerate()
        .for_each_init(
            ParsedPeptidoform::default,
            |parsed, (ci, ((nz_c, mut pmz_c), mut scope_c))| {
                let base = ci * PARSE_CHUNK;
                for (local, nz_slot) in nz_c.iter_mut().enumerate() {
                    let i = base + local;
                    let pf = strip_decoy_prefix(&pform_data[pform_off[i]..pform_off[i + 1]]);
                    if parse_peptidoform_into(pf, parsed).is_ok() {
                        if let Some(out_pmz) = pmz_c.as_deref_mut() {
                            out_pmz[local] = parsed.precursor_mz(charge[i]);
                        }
                        if parsed.residues.len() >= 2 {
                            *nz_slot = max_frag.min(charge[i]).clamp(1, u8::MAX as i32) as u8;
                            if let Some(out_scope) = scope_c.as_deref_mut() {
                                out_scope[local] = in_scope_parsed(parsed, scope_mods, scope_match);
                            }
                        }
                    }
                }
            },
        );
    let charge = if keep_charge {
        charge
    } else {
        drop(charge);
        Vec::new()
    };

    let cands = CandidateStore { nz, rt };
    let unparsed = cands.nz.iter().filter(|&&z| z == 0).count();
    let unbounded = match &cands.rt {
        None => n - unparsed,
        Some((lo, hi)) => (0..n)
            .filter(|&i| cands.nz[i] != 0 && !(lo[i].is_finite() && hi[i].is_finite()))
            .count(),
    };
    // Before prediction there are no windows by design; only a missing window is news.
    if unbounded > 0 && run_windows.is_some() {
        warn!(
            candidates = unbounded,
            of = n,
            "prescreen: these candidates have no bounded RT window and were scored over the \
             whole gradient"
        );
    }
    if unparsed > 0 {
        warn!(
            candidates = unparsed,
            "prescreen: peptidoforms the mass model cannot parse pass through unscored"
        );
    }

    let members = group_members_compact(&sp, &cands, &pmz);
    Ok(LoadedInputs {
        sp,
        cid,
        pform_off,
        pform_data,
        charge,
        pmz,
        label_id,
        label_dict,
        cands,
        scoped_mod,
        unparsed,
        unbounded,
        members,
    })
}

struct PrescreenWriteMeta<'a> {
    ms2: &'a str,
    library_precursors: &'a str,
    run_windows: Option<&'a str>,
    out: &'a str,
    cfg: &'a PrescreenConfig,
    config_hash: &'a str,
    target: f64,
    tags_only: bool,
    unparsed: usize,
    unbounded: usize,
    scoring_ms: u64,
    ext_ms: u64,
    ext_stats: serde_json::Map<String, serde_json::Value>,
    t0: Instant,
}

struct PrescreenBuffers<'a> {
    cid: &'a mut Vec<u32>,
    label_id: &'a mut Vec<u32>,
    label_dict: &'a [String],
    nz: &'a mut Vec<u8>,
    scoped: &'a mut Vec<bool>,
    calib: &'a mut Vec<bool>,
    base_score: Option<&'a mut Vec<f64>>,
    repeat_score: Vec<f64>,
    retrieved: Option<&'a mut Vec<bool>>,
}

/// Calibrate (when `!tags_only`), filter, guard, and stream-write a prescreen survivors table
/// (plus optional `.scores.parquet` and `.report.json`). Returns `(keep, survivors_count)`.
fn finish_and_write_prescreen(
    meta: PrescreenWriteMeta<'_>,
    mut bufs: PrescreenBuffers<'_>,
    free_inputs_before_write: bool,
) -> Result<(Vec<bool>, usize)> {
    let cfg = meta.cfg;
    let n = bufs.cid.len();
    let n_cal = bufs.calib.iter().filter(|&&c| c).count();
    let enough = n_cal >= cfg.min_calibration.max(1);

    // Repeat bonus (phase 11): `D / q95(D) + w R / q95(R)` over the calibration half, mutated
    // in place to avoid holding two `Vec<f64>` copies.
    let mut repeat_scales: Option<(f64, f64)> = None;
    if cfg.repeat_bonus > 0.0 && enough && !meta.tags_only {
        if let Some(score) = bufs.base_score.as_deref_mut() {
            let q95 = |v: &[f64]| {
                let mut c: Vec<f64> = (0..n).filter(|&i| bufs.calib[i]).map(|i| v[i]).collect();
                c.sort_by(f64::total_cmp);
                quantile_linear(&c, 0.95).max(1e-12)
            };
            let (sd, sr) = (q95(score), q95(&bufs.repeat_score));
            repeat_scales = Some((sd, sr));
            for (v, &r) in score.iter_mut().zip(&bufs.repeat_score) {
                if !v.is_nan() {
                    *v = *v / sd + cfg.repeat_bonus * r / sr;
                }
            }
        }
    }
    drop(bufs.repeat_score);

    let (cutoff, bypass) = if meta.tags_only {
        (None, None)
    } else {
        let score_ref = bufs
            .base_score
            .as_deref()
            .expect("non-tags_only prescreen carries base_score");
        let mut cal_scores: Vec<f64> = (0..n)
            .filter(|&i| bufs.calib[i])
            .map(|i| score_ref[i])
            .collect();
        cal_scores.sort_by(f64::total_cmp);
        let res = if !enough {
            (
                None,
                Some(format!(
                    "{} in-scope calibration candidates, fewer than prescreen.min_calibration {}; \
                     every candidate kept",
                    cal_scores.len(),
                    cfg.min_calibration
                )),
            )
        } else {
            (Some(quantile_higher(&cal_scores, meta.target)), None)
        };
        drop(cal_scores);
        res
    };
    if let Some(r) = &bypass {
        warn!("prescreen: bypassed: {r}");
    }
    let mut keep: Vec<bool> = if meta.tags_only {
        // Retrieved, or not judgeable by tags (an unparsed peptidoform, or no expressible
        // trimer, which retrieval already marks retrieved).
        let r = bufs
            .retrieved
            .as_deref()
            .expect("tags_only runs tag retrieval");
        (0..n).map(|i| !bufs.scoped[i] || r[i]).collect()
    } else {
        let score_ref = bufs
            .base_score
            .as_deref()
            .expect("non-tags_only prescreen carries base_score");
        (0..n)
            .map(|i| !bufs.scoped[i] || cutoff.is_none_or(|c| score_ref[i] > c))
            .collect()
    };

    let target_id = bufs
        .label_dict
        .iter()
        .position(|s| s == "target")
        .map(|i| i as u32);
    let mut surv: Vec<(u32, u32)> = (0..n)
        .filter(|&i| keep[i])
        .map(|i| (bufs.cid[i], bufs.label_id[i]))
        .collect();
    surv.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| bufs.label_dict[a.1 as usize].cmp(&bufs.label_dict[b.1 as usize]))
    });
    let n_surv = surv.len();
    let n_scoped = bufs.scoped.iter().filter(|&&s| s).count();
    let rep_n = (0..n).filter(|&i| bufs.scoped[i] && !bufs.calib[i]).count();
    let rep_dropped = (0..n)
        .filter(|&i| bufs.scoped[i] && !bufs.calib[i] && !keep[i])
        .count();
    let cal_dropped = (0..n).filter(|&i| bufs.calib[i] && !keep[i]).count();
    let dropped = n - n_surv;
    let frac = |a: usize, b: usize| if b > 0 { a as f64 / b as f64 } else { f64::NAN };
    let by_label = |want: bool| -> (usize, usize) {
        let mut tot = 0;
        let mut kept = 0;
        for (i, &k) in keep.iter().enumerate().take(n) {
            if bufs.scoped[i] && (target_id == Some(bufs.label_id[i])) == want {
                tot += 1;
                kept += k as usize;
            }
        }
        (tot, kept)
    };
    let (t_tot, t_kept) = by_label(true);
    let (d_tot, d_kept) = by_label(false);
    let n_t = surv.iter().filter(|&&(_, l)| target_id == Some(l)).count();
    let n_d = n_surv - n_t;
    let retrieved_counts = bufs.retrieved.as_deref().map(|r| {
        let n_ret = (0..n).filter(|&i| r[i]).count();
        let n_not = (0..n).filter(|&i| bufs.scoped[i] && !r[i]).count();
        (n_ret, n_not)
    });
    info!(
        screened = n,
        in_scope = n_scoped,
        survivors = n_surv,
        cutoff = cutoff.unwrap_or(f64::NAN),
        scope_reduction = frac(dropped, n_scoped),
        reporting_reduction = frac(rep_dropped, rep_n),
        target_retention = frac(t_kept, t_tot),
        decoy_retention = frac(d_kept, d_tot),
        "prescreen: filtered candidates"
    );
    if n > 0 && surv.is_empty() {
        anyhow::bail!("prescreen screened {n} candidates and none survived");
    }
    if surv.len() > 1000 && (n_t == 0 || n_d == 0) {
        anyhow::bail!(
            "prescreen survivors are single-label (targets {n_t}, decoys {n_d}); \
             target-decoy exchangeability is destroyed and downstream FDR would be invalid"
        );
    }

    if free_inputs_before_write && !cfg.write_scores {
        *bufs.cid = Vec::new();
        *bufs.label_id = Vec::new();
        *bufs.nz = Vec::new();
        *bufs.scoped = Vec::new();
        *bufs.calib = Vec::new();
        if let Some(s) = bufs.base_score.as_mut() {
            **s = Vec::new();
        }
        if let Some(r) = bufs.retrieved.as_mut() {
            **r = Vec::new();
        }
        keep = Vec::new();
    }

    let label_dict = bufs.label_dict;
    let written = write_table_chunked_hashed(meta.out, surv.len(), |r| {
        Ok(vec![
            Col::U32(
                "candidate_id".into(),
                surv[r.clone()].iter().map(|&(c, _)| c).collect(),
            ),
            Col::Str(
                "label".into(),
                surv[r]
                    .iter()
                    .map(|&(_, l)| label_dict[l as usize].clone())
                    .collect(),
            ),
        ])
    })?;
    drop(surv);

    if cfg.write_scores {
        let path = format!("{}.scores.parquet", meta.out.trim_end_matches(".parquet"));
        let n_u32 = u32::try_from(n).expect("candidate count fits in u32");
        let mut idx: Vec<u32> = (0..n_u32).collect();
        let cid_ref = &*bufs.cid;
        idx.sort_unstable_by_key(|&i| cid_ref[i as usize]);
        let label_id_ref = &*bufs.label_id;
        let nz_ref = &*bufs.nz;
        let scoped_ref = &*bufs.scoped;
        let calib_ref = &*bufs.calib;
        let score_ref = bufs.base_score.as_deref();
        let retrieved_ref = bufs.retrieved.as_deref();
        let swritten = write_table_chunked_hashed(&path, idx.len(), |r| {
            let slice = &idx[r];
            let scores_chunk: Vec<f64> = slice
                .iter()
                .map(|&i| {
                    let k = i as usize;
                    match score_ref {
                        Some(s) => s[k],
                        None => {
                            if nz_ref[k] != 0 {
                                0.0
                            } else {
                                f64::NAN
                            }
                        }
                    }
                })
                .collect();
            let mut cols = vec![
                Col::U32(
                    "candidate_id".into(),
                    slice.iter().map(|&i| cid_ref[i as usize]).collect(),
                ),
                Col::Str(
                    "label".into(),
                    slice
                        .iter()
                        .map(|&i| label_dict[label_id_ref[i as usize] as usize].clone())
                        .collect(),
                ),
                Col::F64("score".into(), scores_chunk.clone()),
                Col::Bool(
                    "in_scope".into(),
                    slice.iter().map(|&i| scoped_ref[i as usize]).collect(),
                ),
                Col::Bool(
                    "calibration".into(),
                    slice.iter().map(|&i| calib_ref[i as usize]).collect(),
                ),
                Col::Bool(
                    "kept".into(),
                    slice.iter().map(|&i| keep[i as usize]).collect(),
                ),
                // The score before any component, kept for the schema; equal to `score` since
                // the components were removed in 0.15.0.
                Col::F64("base_score".into(), scores_chunk),
            ];
            if let Some(ret) = retrieved_ref {
                cols.push(Col::Bool(
                    "retrieved".into(),
                    slice.iter().map(|&i| ret[i as usize]).collect(),
                ));
            }
            Ok(cols)
        })?;
        drop(idx);
        ArtifactReport {
            logical_name: artifact::PRESCREEN_SCORES.0.to_string(),
            schema_name: artifact::PRESCREEN_SCORES.0.to_string(),
            schema_version: artifact::PRESCREEN_SCORES.1,
            stage: "prescreen".to_string(),
            rows: swritten.rows,
            content_hash: swritten.content_hash,
            params: json!({ "survivors": meta.out, "config_hash": meta.config_hash }),
            stats: Default::default(),
            model_identity: None,
            elapsed_ms: meta.t0.elapsed().as_millis(),
        }
        .write_for(&path)?;
    }

    let elapsed = meta.t0.elapsed().as_millis();
    let mut stats: BTreeMap<String, serde_json::Value> = Default::default();
    stats.insert("screened".into(), json!(n));
    stats.insert("in_scope".into(), json!(n_scoped));
    stats.insert("survivors".into(), json!(n_surv));
    stats.insert("targets".into(), json!(n_t));
    stats.insert("decoys".into(), json!(n_d));
    stats.insert("target_decoy_ratio".into(), json!(frac(n_t, n_d)));
    stats.insert("unparsed_passed_through".into(), json!(meta.unparsed));
    stats.insert("rt_unbounded".into(), json!(meta.unbounded));
    stats.insert("calibration_n".into(), json!(n_cal));
    stats.insert("reporting_n".into(), json!(rep_n));
    stats.insert("target".into(), json!(meta.target));
    stats.insert("cutoff".into(), json!(cutoff));
    stats.insert("bypass_reason".into(), json!(bypass));
    stats.insert(
        "calibration_reduction".into(),
        json!(frac(cal_dropped, n_cal)),
    );
    stats.insert(
        "reporting_reduction".into(),
        json!(frac(rep_dropped, rep_n)),
    );
    stats.insert("scope_reduction".into(), json!(frac(dropped, n_scoped)));
    stats.insert("total_reduction".into(), json!(frac(dropped, n)));
    stats.insert("target_retention".into(), json!(frac(t_kept, t_tot)));
    stats.insert("decoy_retention".into(), json!(frac(d_kept, d_tot)));
    stats.insert("scoring_ms".into(), json!(meta.scoring_ms));
    stats.insert("extension_ms".into(), json!(meta.ext_ms));
    stats.insert("tags_only".into(), json!(meta.tags_only));
    if let Some((sd, sr)) = repeat_scales {
        stats.insert("repeat_scales_q95".into(), json!([sd, sr]));
    }
    if let Some((n_ret, n_not)) = retrieved_counts {
        stats.insert("retrieved".into(), json!(n_ret));
        stats.insert("not_retrieved".into(), json!(n_not));
    }
    stats.extend(meta.ext_stats);
    ArtifactReport {
        logical_name: "prescreen_survivors".to_string(),
        schema_name: artifact::PRESCAN_SURVIVORS.0.to_string(),
        schema_version: artifact::PRESCAN_SURVIVORS.1,
        stage: "prescreen".to_string(),
        rows: written.rows,
        content_hash: written.content_hash,
        params: json!({
            "ms2": meta.ms2,
            "library_precursors": meta.library_precursors,
            "run_windows": meta.run_windows,
            "prescreen": cfg,
            "effective_target": if meta.tags_only { None } else { Some(meta.target) },
            "config_hash": meta.config_hash,
        }),
        stats,
        model_identity: None,
        elapsed_ms: elapsed,
    }
    .write_for(meta.out)?;
    info!(
        out = meta.out,
        rows = written.rows,
        elapsed_ms = elapsed as u64,
        "prescreen: done"
    );
    Ok((keep, n_surv))
}

/// Fused single-load execution of both pre-prediction filters (`tag_prefilter` and
/// `score_before_prediction`): loads spectra, library columns,
/// fused parse, and `members` once, then writes all three identical artifacts and reports.
fn run_both_before_prediction(
    cfg: &Config,
    config_hash: &str,
    ms2: &str,
    table: &str,
    out_dir: &str,
) -> Result<Option<String>> {
    let t0 = Instant::now();
    let tag_out = format!("{out_dir}/tag_prefilter_survivors.parquet");
    let score_out = format!("{out_dir}/score_prefilter_survivors.parquet");
    let both_out = format!("{out_dir}/prediction_prefilter_survivors.parquet");
    for out in [&tag_out, &score_out, &both_out] {
        mumdia_io::refuse_output_over_input(out, &[("--lib-precursors", table), ("--ms2", ms2)])?;
    }
    let pcfg = &cfg.prescreen;
    let target = pcfg.effective_target();
    let scope_mods = resolve_scope(&pcfg.scope_mods)?;

    let LoadedInputs {
        sp,
        mut cid,
        pform_off,
        pform_data,
        charge,
        pmz,
        mut label_id,
        label_dict,
        mut cands,
        scoped_mod,
        unparsed,
        unbounded,
        members,
    } = load_inputs(ms2, table, None, pcfg, &scope_mods, true, t0)?;
    let n = cid.len();

    info!(stage = %"tag-prefilter", "run: stage start");
    let t2 = Instant::now();
    let alpha = tags::Alphabet::from_config(cfg)?;
    let view = ext::TagView::new(&pform_off, &pform_data, &charge, cfg);
    let e = ext::run(&sp, &cands, &members, &view, &alpha, cfg);
    let mut retrieved = e.retrieved;
    let ext_stats = e.stats;
    let ext_ms = t2.elapsed().as_millis() as u64;
    drop(charge);

    drop(pmz);

    info!(stage = %"score-prefilter", "run: stage start");
    let t1 = Instant::now();
    let fill_masses = |i: usize, parsed: &mut ParsedPeptidoform, out: &mut Vec<f64>| {
        let pf = strip_decoy_prefix(&pform_data[pform_off[i]..pform_off[i + 1]]);
        let _ = residue_masses_into(pf, parsed, out);
    };
    let (mut base_score, repeat_score) =
        score_all_compact(&sp, &cands, &members, pcfg, &fill_masses);
    let scoring_ms = t1.elapsed().as_millis() as u64;
    info!(
        candidates = n,
        elapsed_ms = scoring_ms,
        "prescreen: scored candidates"
    );
    drop(members);
    drop(pform_off);
    drop(pform_data);
    cands.rt = None;
    drop(sp);

    let mut scoped: Vec<bool> = match pcfg.scope {
        PrescreenScope::All => (0..n).map(|i| cands.nz[i] != 0).collect(),
        PrescreenScope::Modified => (0..n).map(|i| cands.nz[i] != 0 && scoped_mod[i]).collect(),
    };
    drop(scoped_mod);
    let mut calib: Vec<bool> = (0..n)
        .map(|i| scoped[i] && is_calibration(pcfg.seed, cid[i]))
        .collect();

    let (keep_tags, n_tag_surv) = finish_and_write_prescreen(
        PrescreenWriteMeta {
            ms2,
            library_precursors: table,
            run_windows: None,
            out: &tag_out,
            cfg: pcfg,
            config_hash,
            target,
            tags_only: true,
            unparsed,
            unbounded,
            scoring_ms: 0,
            ext_ms,
            ext_stats,
            t0,
        },
        PrescreenBuffers {
            cid: &mut cid,
            label_id: &mut label_id,
            label_dict: &label_dict,
            nz: &mut cands.nz,
            scoped: &mut scoped,
            calib: &mut calib,
            base_score: None,
            repeat_score: Vec::new(),
            retrieved: Some(&mut retrieved),
        },
        false,
    )?;
    drop(retrieved);

    let (keep_score, n_score_surv) = finish_and_write_prescreen(
        PrescreenWriteMeta {
            ms2,
            library_precursors: table,
            run_windows: None,
            out: &score_out,
            cfg: pcfg,
            config_hash,
            target,
            tags_only: false,
            unparsed,
            unbounded,
            scoring_ms,
            ext_ms: 0,
            ext_stats: Default::default(),
            t0,
        },
        PrescreenBuffers {
            cid: &mut cid,
            label_id: &mut label_id,
            label_dict: &label_dict,
            nz: &mut cands.nz,
            scoped: &mut scoped,
            calib: &mut calib,
            base_score: Some(&mut base_score),
            repeat_score,
            retrieved: None,
        },
        false,
    )?;
    drop(base_score);
    drop(scoped);
    drop(calib);
    drop(cands);

    let t_int = Instant::now();
    let mut surv: Vec<(u32, u32)> = (0..n)
        .filter(|&i| keep_tags[i] && keep_score[i])
        .map(|i| (cid[i], label_id[i]))
        .collect();
    drop(keep_tags);
    drop(keep_score);
    drop(cid);
    drop(label_id);
    surv.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| label_dict[a.1 as usize].cmp(&label_dict[b.1 as usize]))
    });
    let target_id = label_dict
        .iter()
        .position(|s| s == "target")
        .map(|i| i as u32);
    let n_t = surv.iter().filter(|&&(_, l)| target_id == Some(l)).count();
    let n_d = surv.len() - n_t;
    check_intersect_guards(n_tag_surv, n_score_surv, surv.len(), n_t, n_d)?;
    let written = write_table_chunked_hashed(&both_out, surv.len(), |r| {
        Ok(vec![
            Col::U32(
                "candidate_id".into(),
                surv[r.clone()].iter().map(|&(c, _)| c).collect(),
            ),
            Col::Str(
                "label".into(),
                surv[r]
                    .iter()
                    .map(|&(_, l)| label_dict[l as usize].clone())
                    .collect(),
            ),
        ])
    })?;
    drop(surv);
    write_intersect_report(
        &both_out,
        &tag_out,
        &score_out,
        config_hash,
        written.rows,
        written.content_hash,
        n_t,
        n_d,
        n_tag_surv,
        n_score_surv,
        t_int.elapsed().as_millis(),
    )?;
    Ok(Some(both_out))
}

pub fn run(p: PrescreenParams) -> Result<()> {
    let t0 = Instant::now();
    let mut inputs = vec![("--lib-precursors", p.library_precursors), ("--ms2", p.ms2)];
    if let Some(rw) = p.run_windows {
        inputs.push(("--run-windows", rw));
    }
    mumdia_io::refuse_output_over_input(p.out, &inputs)?;
    let config = p.config;
    let cfg = &config.prescreen;
    let target = cfg.effective_target();
    let scope_mods = resolve_scope(&cfg.scope_mods)?;

    let LoadedInputs {
        sp,
        mut cid,
        pform_off,
        pform_data,
        charge,
        pmz,
        mut label_id,
        label_dict,
        mut cands,
        scoped_mod,
        unparsed,
        unbounded,
        members,
    } = load_inputs(
        p.ms2,
        p.library_precursors,
        p.run_windows,
        cfg,
        &scope_mods,
        p.tags_only,
        t0,
    )?;
    let n = cid.len();

    drop(pmz);

    let t1 = Instant::now();
    let (mut base_score, repeat_score) = if p.tags_only {
        (None, Vec::new())
    } else {
        let fill_masses = |i: usize, parsed: &mut ParsedPeptidoform, out: &mut Vec<f64>| {
            let pf = strip_decoy_prefix(&pform_data[pform_off[i]..pform_off[i + 1]]);
            let _ = residue_masses_into(pf, parsed, out);
        };
        let res = score_all_compact(&sp, &cands, &members, cfg, &fill_masses);
        (Some(res.0), res.1)
    };
    let scoring_ms = t1.elapsed().as_millis() as u64;
    info!(
        candidates = n,
        elapsed_ms = scoring_ms,
        "prescreen: scored candidates"
    );

    // ---- tag retrieval (the tag prefilter) ----
    let t2 = Instant::now();
    let (mut retrieved, ext_stats) = if p.tags_only {
        let alpha = tags::Alphabet::from_config(config)?;
        let view = ext::TagView::new(&pform_off, &pform_data, &charge, config);
        let e = ext::run(&sp, &cands, &members, &view, &alpha, config);
        drop(charge);
        (Some(e.retrieved), e.stats)
    } else {
        drop(charge);
        (None, Default::default())
    };
    let ext_ms = t2.elapsed().as_millis() as u64;
    drop(members);
    drop(pform_off);
    drop(pform_data);
    cands.rt = None;
    drop(sp);

    // Scope: unparsed candidates are out of scope and pass through.
    let mut scoped: Vec<bool> = match cfg.scope {
        PrescreenScope::All => (0..n).map(|i| cands.nz[i] != 0).collect(),
        PrescreenScope::Modified => (0..n).map(|i| cands.nz[i] != 0 && scoped_mod[i]).collect(),
    };
    drop(scoped_mod);
    let mut calib: Vec<bool> = (0..n)
        .map(|i| scoped[i] && is_calibration(cfg.seed, cid[i]))
        .collect();

    finish_and_write_prescreen(
        PrescreenWriteMeta {
            ms2: p.ms2,
            library_precursors: p.library_precursors,
            run_windows: p.run_windows,
            out: p.out,
            cfg,
            config_hash: p.config_hash,
            target,
            tags_only: p.tags_only,
            unparsed,
            unbounded,
            scoring_ms,
            ext_ms,
            ext_stats,
            t0,
        },
        PrescreenBuffers {
            cid: &mut cid,
            label_id: &mut label_id,
            label_dict: &label_dict,
            nz: &mut cands.nz,
            scoped: &mut scoped,
            calib: &mut calib,
            base_score: base_score.as_mut(),
            repeat_score,
            retrieved: retrieved.as_mut(),
        },
        true,
    )?;
    Ok(())
}

/// numpy's default (linear) quantile on a sorted slice.
pub(crate) fn quantile_linear(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = (sorted.len() - 1) as f64 * q;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_core::mass::parse_peptidoform;
    use mumdia_io::table::write_table;

    fn scratch(name: &str) -> String {
        let dir =
            std::env::temp_dir().join(format!("mumdia_prescreen_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.to_str().unwrap().to_string()
    }

    fn cfg() -> PrescreenConfig {
        PrescreenConfig::default()
    }

    fn conf(c: PrescreenConfig) -> Config {
        Config {
            prescreen: c,
            ..Config::default()
        }
    }

    /// Fragment m/z of one orientation, as the scorer builds them.
    fn frags(pf: &str, nz: i32, reversed: bool) -> Vec<f64> {
        let m = residue_masses(pf).unwrap();
        let mut out = Vec::new();
        fragment_mz(&m, reversed, nz, &mut out);
        out
    }

    /// A one-window `Spectra` from `(rt, [(mz, intensity)])`, peaks sorted, nothing capped.
    fn one_window(spectra: Vec<(f64, Vec<(f32, f32)>)>) -> Spectra {
        let mut s = Spectra {
            rt: Vec::new(),
            offsets: vec![0],
            mz: Vec::new(),
            positive: Vec::new(),
            groups: Vec::new(),
            nbin: 0,
        };
        let mut max_mz = 0.0f64;
        for (rt, mut p) in spectra {
            p.sort_by(|a, b| a.0.total_cmp(&b.0));
            s.rt.push(rt);
            for (m, i) in p {
                s.mz.push(m);
                s.positive.push(i > 0.0);
                max_mz = max_mz.max(m as f64);
            }
            s.offsets.push(s.mz.len());
        }
        s.groups.push(WindowGroup {
            lower: 0.0,
            upper: 10_000.0,
            first: 0,
            count: s.rt.len(),
        });
        s.nbin = (max_mz * 100.0).ceil() as usize + 2;
        s
    }

    /// Score one candidate against a one-window `Spectra`, the histogram built from it.
    fn score_one(
        sp: &Spectra,
        pf: &str,
        z: i32,
        rt: Option<(f64, f64)>,
        c: &PrescreenConfig,
    ) -> f64 {
        let g = &sp.groups[0];
        let hist = Histogram::build((0..sp.rt.len()).map(|s| sp.peaks(s)), sp.nbin);
        let neglnp: Vec<f64> = sp
            .mz
            .iter()
            .map(|&m| -hist.probability(m as f64).ln())
            .collect();
        let cand = Candidate {
            nz: c.max_frag_charge.min(z).max(1),
            rt,
        };
        let m = residue_masses(pf).unwrap();
        score_in_group(
            &cand,
            &m,
            sp,
            g,
            None,
            &neglnp,
            c,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
        )
        .0
    }

    fn planted(pf: &str, nz: i32) -> Vec<(f32, f32)> {
        frags(pf, nz, false)
            .into_iter()
            .map(|m| (m as f32, 100.0))
            .collect()
    }

    /// Background spectra so that `p` is well below 1 for the planted peaks.
    fn with_background(mut s: Vec<(f64, Vec<(f32, f32)>)>) -> Spectra {
        for k in 0..20 {
            s.push((1000.0 + k as f64, vec![(1999.5 + k as f32, 1.0)]));
        }
        one_window(s)
    }

    #[test]
    fn a_mod_entry_names_exactly_one_residue_letter() {
        assert_eq!(single_residue("c"), Some(b'C'));
        assert_eq!(single_residue("M"), Some(b'M'));
        for bad in ["", "NTerm", "CM", "1", "*", "\u{e9}"] {
            assert_eq!(single_residue(bad), None, "{bad:?}");
        }
        // `:Oxidation` indexed past the end of the empty prefix, and `NTerm:Acetyl` was read
        // as N, asparagine. Both are refused by name; `n` and `c` stay the termini.
        for bad in [":Oxidation", "NTerm:Acetyl", "CM:Carbamidomethyl"] {
            let e = resolve_scope(&[bad.to_string()]).unwrap_err().to_string();
            assert!(e.contains("not one residue letter"), "{e}");
        }
        let ok = resolve_scope(&["n:Acetyl".to_string(), "m:Oxidation".to_string()]).unwrap();
        assert!(matches!(ok[0].site, ScopeSite::NTerm));
        assert!(matches!(ok[1].site, ScopeSite::Residue(b'M')));
    }

    #[test]
    fn the_bin_rounds_half_to_even_like_numpy_rint() {
        assert_eq!(bin_of(0.125), 12, "12.5 -> 12");
        assert_eq!(
            bin_of(0.135),
            14,
            "13.5 -> 14 (0.135 * 100 is 13.5000...02)"
        );
        assert_eq!(
            bin_of(1.005 * 1.0),
            (1.005f64 * 100.0).round_ties_even() as i64
        );
        assert_eq!(bin_of(2.5 / 100.0), 2);
        assert_eq!(bin_of(3.5 / 100.0), 4);
    }

    #[test]
    fn probability_sums_three_bins_with_the_prototype_smoothing() {
        let a: Vec<f32> = vec![500.00];
        let b: Vec<f32> = vec![500.01];
        let c: Vec<f32> = vec![500.02, 500.021];
        let h = Histogram::build([&a[..], &b[..], &c[..]].into_iter(), 60_000);
        assert_eq!(h.n_spectra, 3);
        assert_eq!(h.counts[50_002], 1, "a bin counts once per spectrum");
        // bins 50000..=50002 hold three spectra: (3 + 0.5) / (3 + 1), capped at 0.99999.
        assert!((h.probability(500.01) - 0.875).abs() < 1e-12);
        // Nothing near: (0 + 0.5) / 4.
        assert!((h.probability(700.0) - 0.125).abs() < 1e-12);
        let one: Vec<f32> = vec![500.0];
        let full = Histogram::build(std::iter::repeat_n(&one[..], 1_000_000), 60_000);
        assert_eq!(full.probability(500.0), 0.99999);
    }

    /// The prototype's `nearest_index`: closest within the tolerance, the first on a tie, and
    /// both edges inclusive.
    #[test]
    fn nearest_index_takes_the_closest_and_the_first_on_a_tie() {
        let mz: Vec<f32> = vec![99.0, 100.0, 100.25, 100.75, 101.0];
        assert_eq!(nearest_index(&mz, 100.5, 0.25), Some(2), "tie -> first");
        assert_eq!(nearest_index(&mz, 100.1, 0.25), Some(1));
        assert_eq!(nearest_index(&mz, 100.0, 0.0), Some(1), "inclusive edge");
        assert_eq!(nearest_index(&mz, 102.0, 0.5), None);
    }

    /// m/z is stored as f32, and every comparison is in f64 on the widened stored value. The
    /// f32 nearest to 500.005 is 500.00500488..., so it lies outside 500.0 + 0.005 in f64 and
    /// must not match, although the same test done in f32 arithmetic would accept it.
    #[test]
    fn f32_peaks_are_compared_in_f64_at_the_tolerance_boundary() {
        let edge = 500.005f32;
        assert!(edge as f64 > 500.005);
        assert!(
            edge <= 500.0f32 + 0.005f32,
            "f32 arithmetic would accept it"
        );
        assert_eq!(nearest_index(&[edge], 500.0, 0.005), None);
        let inside = 500.004f32;
        assert_eq!(nearest_index(&[inside], 500.0, 0.005), Some(0));

        // Randomised parity with an f64 reference on the widened values.
        let mut s = 0x1234_5678u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..2000 {
            let mut mz: Vec<f32> = (0..50).map(|_| (300.0 + next() * 2.0) as f32).collect();
            mz.sort_by(f32::total_cmp);
            let wide: Vec<f64> = mz.iter().map(|&m| m as f64).collect();
            let x = 300.0 + next() * 2.0;
            let reference = {
                let mut best = None;
                let mut err = 0.005 + 1.0;
                for (j, &m) in wide.iter().enumerate() {
                    if m >= x - 0.005 && m <= x + 0.005 && (m - x).abs() < err {
                        best = Some(j);
                        err = (m - x).abs();
                    }
                }
                best
            };
            assert_eq!(nearest_index(&mz, x, 0.005), reference);
            for &m in &mz {
                assert_eq!(
                    bin_of(m as f64),
                    (m as f64 * 100.0).round_ties_even() as i64
                );
            }
        }
    }

    /// b1 and y1 are included (unlike `ParsedPeptidoform::fragments`), b at `prefix/z + H+`
    /// and y at `(suffix + H2O)/z + H+`.
    #[test]
    fn fragments_include_b1_and_y1_at_every_allowed_charge() {
        let f = frags("PEPTIDEK", 2, false);
        assert_eq!(f.len(), 7 * 2 * 2);
        let p = residue_mass(b'P').unwrap();
        let k = residue_mass(b'K').unwrap();
        // The prototype's order: b z1 (7), y z1 (7), b z2 (7), y z2 (7).
        assert!((f[0] - (p + PROTON)).abs() < 1e-9, "b1 z1");
        assert!((f[7] - (k + WATER + PROTON)).abs() < 1e-9, "y1 z1");
        assert!((f[14] - (p / 2.0 + PROTON)).abs() < 1e-9, "b1 z2");
    }

    #[test]
    fn fragment_charges_follow_the_precursor_charge() {
        // Only the charge-2 fragments are present.
        let z2: Vec<(f32, f32)> = frags("PEPTIDEK", 2, false)
            .into_iter()
            .skip(14)
            .map(|m| (m as f32, 50.0))
            .collect();
        let sp = with_background(vec![(100.0, z2)]);
        let c = cfg();
        assert_eq!(
            score_one(&sp, "PEPTIDEK", 1, None, &c),
            0.0,
            "z1 precursor: z1 fragments only"
        );
        let s2 = score_one(&sp, "PEPTIDEK", 2, None, &c);
        assert!(s2 > 0.0);
        assert_eq!(
            score_one(&sp, "PEPTIDEK", 3, None, &c),
            s2,
            "capped at max_frag_charge 2"
        );
        let mut c1 = cfg();
        c1.max_frag_charge = 1;
        assert_eq!(score_one(&sp, "PEPTIDEK", 3, None, &c1), 0.0);
    }

    #[test]
    fn a_peak_hit_by_several_fragments_counts_once() {
        let mz: Vec<f32> = vec![400.0, 600.0];
        let pos = vec![true, true];
        let neg = vec![2.0, 3.0];
        let c = cfg();
        let one = spectrum_score(
            &[600.001],
            &mz,
            &pos,
            &neg,
            1.0,
            &c,
            &mut Vec::new(),
            None,
            None,
        );
        let twice = spectrum_score(
            &[600.001, 599.998, 600.0],
            &mz,
            &pos,
            &neg,
            1.0,
            &c,
            &mut Vec::new(),
            None,
            None,
        );
        assert_eq!(one, 3.0);
        assert_eq!(twice, one);
        let both = spectrum_score(
            &[600.0, 400.0],
            &mz,
            &pos,
            &neg,
            2.0,
            &c,
            &mut Vec::new(),
            None,
            None,
        );
        assert_eq!(both, 3.0 / 2.0 + 2.0 / 2.0);
    }

    #[test]
    fn low_mz_peaks_carry_the_low_mz_weight() {
        let mz: Vec<f32> = vec![250.0, 600.0];
        let pos = vec![true, true];
        let neg = vec![2.0, 3.0];
        let c = cfg();
        let s = spectrum_score(
            &[250.0, 600.0],
            &mz,
            &pos,
            &neg,
            2.0,
            &c,
            &mut Vec::new(),
            None,
            None,
        );
        assert_eq!(s, 2.0 / 2.0 * 0.5 + 3.0 / 2.0);
    }

    /// The prototype matches the nearest peak and only then requires a positive intensity, so a
    /// zero-intensity nearest peak hides a positive one further away.
    #[test]
    fn a_zero_intensity_nearest_peak_is_not_a_match() {
        let mz: Vec<f32> = vec![600.000, 600.004];
        let neg = vec![1.0, 1.0];
        let c = cfg();
        let s = spectrum_score(
            &[600.001],
            &mz,
            &[false, true],
            &neg,
            1.0,
            &c,
            &mut Vec::new(),
            None,
            None,
        );
        assert_eq!(s, 0.0);
        let s = spectrum_score(
            &[600.003],
            &mz,
            &[false, true],
            &neg,
            1.0,
            &c,
            &mut Vec::new(),
            None,
            None,
        );
        assert_eq!(s, 1.0);
    }

    #[test]
    fn the_score_is_the_maximum_over_eligible_spectra_inside_the_rt_bounds() {
        let full = planted("PEPTIDEK", 2);
        let half: Vec<(f32, f32)> = full.iter().step_by(2).copied().collect();
        let sp = with_background(vec![(100.0, half), (200.0, full)]);
        let c = cfg();
        let all = score_one(&sp, "PEPTIDEK", 2, None, &c);
        let only_half = score_one(&sp, "PEPTIDEK", 2, Some((50.0, 150.0)), &c);
        assert!(all > only_half && only_half > 0.0);
        assert_eq!(
            score_one(&sp, "PEPTIDEK", 2, Some((200.0, 200.0)), &c),
            all,
            "inclusive bounds"
        );
        assert_eq!(score_one(&sp, "PEPTIDEK", 2, Some((300.0, 400.0)), &c), 0.0);
    }

    /// With both orientations the score of a residue array equals that of its reversal, so a
    /// reversed decoy scores exactly as its target: the prototype's 100-candidate check.
    #[test]
    fn both_orientations_make_the_score_reversal_invariant() {
        let sp = with_background(vec![
            (100.0, planted("PEPTIDEK", 2)),
            (110.0, planted("LGEYGFQNALIVR", 2)),
        ]);
        let c = cfg();
        for (pf, rev) in [("PEPTIDEK", "KEDITPEP"), ("LGEYGFQNALIVR", "RVILANQFGYEGL")] {
            let a = score_one(&sp, pf, 2, None, &c);
            let b = score_one(&sp, rev, 2, None, &c);
            assert!(a > 0.0);
            assert_eq!(a, b, "{pf}");
        }
        let mut one = cfg();
        one.both_orientations = false;
        assert!(
            score_one(&sp, "KEDITPEP", 2, None, &one) < score_one(&sp, "PEPTIDEK", 2, None, &one)
        );
    }

    #[test]
    fn quantile_higher_matches_numpy() {
        let x: Vec<f64> = (1..=10).map(f64::from).collect();
        // np.quantile(range(1, 11), q, method="higher")
        assert_eq!(quantile_higher(&x, 0.54), 6.0);
        assert_eq!(quantile_higher(&x, 0.5), 6.0);
        assert_eq!(quantile_higher(&x, 0.0), 1.0);
        assert_eq!(quantile_higher(&x, 0.9), 10.0);
        assert_eq!(quantile_higher(&x[..4], 0.5), 3.0);
        assert_eq!(quantile_higher(&[7.0], 0.75), 7.0);
    }

    #[test]
    fn the_calibration_split_is_seeded_and_near_half() {
        let n = (0..100_000u32).filter(|&c| is_calibration(7, c)).count();
        assert!((49_000..51_000).contains(&n), "{n}");
        let a: Vec<bool> = (0..1000u32).map(|c| is_calibration(7, c)).collect();
        let b: Vec<bool> = (0..1000u32).map(|c| is_calibration(8, c)).collect();
        assert_ne!(a, b);
        assert_eq!(
            a,
            (0..1000u32)
                .map(|c| is_calibration(7, c))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn modification_scope_supports_any_and_all() {
        let ox = resolve_scope(&["M:Oxidation".into()]).unwrap();
        let both = resolve_scope(&["M:Oxidation".into(), "C:Carbamidomethyl".into()]).unwrap();
        let any = PrescreenScopeMatch::Any;
        let all = PrescreenScopeMatch::All;
        assert_eq!(in_scope("PEM[Oxidation]K", &ox, any), Some(true));
        assert_eq!(in_scope("PEMK", &ox, any), Some(false));
        assert_eq!(
            in_scope("PEM[+15.994915]K", &ox, any),
            Some(true),
            "numeric spelling"
        );
        assert_eq!(in_scope("PEM[Oxidation]K", &both, all), Some(false));
        assert_eq!(
            in_scope("PEM[Oxidation]C[Carbamidomethyl]K", &both, all),
            Some(true)
        );
        assert_eq!(in_scope("PEC[Carbamidomethyl]K", &both, any), Some(true));
        assert_eq!(
            in_scope("PEW[Oxidation]K", &ox, any),
            Some(false),
            "wrong residue"
        );
        assert!(resolve_scope(&["M:NotAModification".into()]).is_err());
    }

    /// A synthetic run: `n` random tryptic-like candidates in one isolation window, the first
    /// `planted` of them with their fragments in the spectrum at their own retention time.
    fn synthetic_run(
        dir: &str,
        n: usize,
        planted_n: usize,
        flip_labels: bool,
    ) -> (String, String, String) {
        let mut s = 0xC0FFEEu64;
        let mut next = |m: u64| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) % m
        };
        let aa = b"ACDEFGHLMNPQSTVWY";
        let mut pfs = Vec::new();
        for _ in 0..n {
            let len = 8 + next(7) as usize;
            let mut p: Vec<u8> = (0..len - 1)
                .map(|_| aa[next(aa.len() as u64) as usize])
                .collect();
            p.push(if next(2) == 0 { b'K' } else { b'R' });
            pfs.push(String::from_utf8(p).unwrap());
        }
        let mut spectra_mz = Vec::new();
        let mut spectra_int = Vec::new();
        let mut rts = Vec::new();
        for (i, pf) in pfs.iter().enumerate() {
            let mut mz: Vec<f32> = (0..200)
                .map(|_| (150.0 + next(1_350_000) as f64 / 1000.0) as f32)
                .collect();
            if i < planted_n {
                mz.extend(frags(pf, 2, false).into_iter().map(|m| m as f32));
            }
            mz.sort_by(f32::total_cmp);
            spectra_int.push(vec![10.0f32; mz.len()]);
            spectra_mz.push(mz);
            rts.push(10.0 * i as f64);
        }
        let ms2 = format!("{dir}/ms2.parquet");
        write_table(
            &ms2,
            vec![
                Col::F64("rt_seconds".into(), rts.clone()),
                Col::F64("window_lower".into(), vec![0.0; n]),
                Col::F64("window_upper".into(), vec![5000.0; n]),
                Col::ListF32("mz".into(), spectra_mz),
                Col::ListF32("intensity".into(), spectra_int),
            ],
        )
        .unwrap();
        let label = |i: usize| i.is_multiple_of(2) != flip_labels;
        let lib = format!("{dir}/lib.parquet");
        write_table(
            &lib,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::Str(
                    "peptidoform".into(),
                    pfs.iter()
                        .enumerate()
                        .map(|(i, p)| {
                            if label(i) {
                                p.clone()
                            } else {
                                format!("DECOY_{p}")
                            }
                        })
                        .collect(),
                ),
                Col::I32("charge".into(), vec![2; n]),
                Col::F64(
                    "precursor_mz".into(),
                    pfs.iter()
                        .map(|p| parse_peptidoform(p).unwrap().precursor_mz(2))
                        .collect(),
                ),
                Col::Str(
                    "label".into(),
                    (0..n)
                        .map(|i| if label(i) { "target" } else { "decoy" }.to_string())
                        .collect(),
                ),
            ],
        )
        .unwrap();
        let rw = format!("{dir}/run_windows.parquet");
        write_table(
            &rw,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::F64("rt_lo".into(), rts.iter().map(|r| r - 1.0).collect()),
                Col::F64("rt_hi".into(), rts.iter().map(|r| r + 1.0).collect()),
            ],
        )
        .unwrap();
        (ms2, lib, rw)
    }

    fn survivors(path: &str) -> Vec<u32> {
        TableFile::open(path).unwrap().u32("candidate_id").unwrap()
    }

    fn stats(out: &str) -> serde_json::Value {
        let rep: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out}.report.json")).unwrap();
        rep["stats"].clone()
    }

    #[test]
    fn end_to_end_keeps_the_planted_candidates_and_reports_the_cutoff() {
        let dir = scratch("e2e");
        let (ms2, lib, rw) = synthetic_run(&dir, 400, 120, false);
        let out = format!("{dir}/survivors.parquet");
        let mut c = cfg();
        c.write_scores = true;
        run(PrescreenParams {
            ms2: &ms2,
            library_precursors: &lib,
            run_windows: Some(&rw),
            out: &out,
            config: &conf(c.clone()),
            config_hash: "test",
            tags_only: false,
        })
        .unwrap();
        assert!(stats(&out)["bypass_reason"].is_null());
        assert!(stats(&out)["cutoff"].is_f64());
        let kept = survivors(&out);
        assert!(
            (0..120u32).all(|i| kept.contains(&i)),
            "every planted candidate survives"
        );
        assert!(
            kept.len() < 400 / 2,
            "most unplanted candidates are removed: {}",
            kept.len()
        );
        let report: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out}.report.json")).unwrap();
        let st = &report["stats"];
        assert_eq!(st["screened"], 400);
        assert!(st["calibration_n"].as_u64().unwrap() > 150);
        assert!(st["reporting_reduction"].as_f64().unwrap() > 0.5);
        let scores = TableFile::open(&format!("{dir}/survivors.scores.parquet")).unwrap();
        assert_eq!(scores.nrows, 400);

        // Label-blind: swapping every label leaves the survivor set unchanged.
        let dir2 = scratch("e2e_flip");
        let (ms2, lib, rw) = synthetic_run(&dir2, 400, 120, true);
        let out2 = format!("{dir2}/survivors.parquet");
        run(PrescreenParams {
            ms2: &ms2,
            library_precursors: &lib,
            run_windows: Some(&rw),
            out: &out2,
            config: &conf(cfg()),
            config_hash: "test",
            tags_only: false,
        })
        .unwrap();
        assert_eq!(survivors(&out2), kept);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[test]
    fn too_few_calibration_candidates_bypass_the_filter_with_a_reason() {
        let dir = scratch("bypass");
        let (ms2, lib, rw) = synthetic_run(&dir, 120, 10, false);
        let out = format!("{dir}/survivors.parquet");
        run(PrescreenParams {
            ms2: &ms2,
            library_precursors: &lib,
            run_windows: Some(&rw),
            out: &out,
            config: &conf(cfg()),
            config_hash: "test",
            tags_only: false,
        })
        .unwrap();
        assert!(stats(&out)["bypass_reason"]
            .as_str()
            .unwrap()
            .contains("min_calibration"));
        assert_eq!(survivors(&out).len(), 120);

        // Out-of-scope candidates pass through; a scope nothing matches bypasses as well.
        let mut c = cfg();
        c.scope = PrescreenScope::Modified;
        c.scope_mods = vec!["M:Oxidation".into()];
        c.min_calibration = 1;
        run(PrescreenParams {
            ms2: &ms2,
            library_precursors: &lib,
            run_windows: Some(&rw),
            out: &out,
            config: &conf(c.clone()),
            config_hash: "test",
            tags_only: false,
        })
        .unwrap();
        assert!(stats(&out)["bypass_reason"].is_string());
        assert_eq!(survivors(&out).len(), 120);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Before prediction: the peptidoform table (row key `id`, no `precursor_mz`) screened
    /// without RT windows keeps exactly what the library-shaped table keeps over the whole
    /// gradient.
    #[test]
    fn the_peptidoform_table_screens_without_predictions() {
        let dir = scratch("prepred");
        let (ms2, lib, _) = synthetic_run(&dir, 300, 90, false);
        let t = TableFile::open(&lib).unwrap();
        let pf = format!("{dir}/peptidoforms.parquet");
        write_table(
            &pf,
            vec![
                Col::U32("id".into(), t.u32("candidate_id").unwrap()),
                Col::Str("peptidoform".into(), {
                    let (o, d) = t.str_flat("peptidoform").unwrap();
                    (0..t.nrows)
                        .map(|i| d[o[i]..o[i + 1]].to_string())
                        .collect()
                }),
                Col::I32("charge".into(), t.i32("charge").unwrap()),
                Col::Str("label".into(), {
                    let (id, dict) = t.str_interned("label").unwrap();
                    id.iter().map(|&k| dict[k as usize].clone()).collect()
                }),
            ],
        )
        .unwrap();
        let go = |lib: &str, out: &str| {
            run(PrescreenParams {
                ms2: &ms2,
                library_precursors: lib,
                run_windows: None,
                out,
                config: &conf(cfg()),
                config_hash: "t",
                tags_only: false,
            })
            .unwrap();
            survivors(out)
        };
        let a = go(&lib, &format!("{dir}/a.parquet"));
        let b = go(&pf, &format!("{dir}/b.parquet"));
        assert_eq!(a, b);
        assert!(!a.is_empty() && a.len() < 300);
        assert!(
            (0..90u32).all(|i| a.contains(&i)),
            "planted candidates kept without RT"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The tag prefilter keeps every candidate with an observed trimer, scores nothing, and
    /// keeps the planted candidates without any retention time.
    #[test]
    fn the_tag_prefilter_keeps_tag_supported_candidates_without_rt() {
        let dir = scratch("tagpre");
        let (ms2, lib, _) = synthetic_run(&dir, 200, 60, false);
        let out = format!("{dir}/s.parquet");
        let go = |config: &Config| {
            run(PrescreenParams {
                ms2: &ms2,
                library_precursors: &lib,
                run_windows: None,
                out: &out,
                config,
                config_hash: "t",
                tags_only: true,
            })
            .unwrap();
            survivors(&out)
        };
        let kept = go(&conf(cfg()));
        let st = stats(&out);
        assert!(st["cutoff"].is_null() && st["bypass_reason"].is_null());
        assert!(
            (0..60u32).all(|i| kept.contains(&i)),
            "planted ladders carry tags"
        );
        assert!(kept.len() < 200, "{}", kept.len());
        assert_eq!(st["tags_only"], true);
        assert!(st["retrieved"].as_u64().unwrap() >= 60);
        assert!(st["tag_paths"].as_u64().unwrap() > 0);
        // A variable protein N-terminal rule is no residue state: the run goes through.
        let mut acetyl = conf(cfg());
        acetyl
            .peptidoforms
            .variable_mods
            .push(mumdia_core::config::ResidueMod {
                residue: '*',
                name: "Acetyl".into(),
                position: mumdia_core::config::ModPosition::ProteinNTerm,
            });
        assert_eq!(go(&acetyl), kept);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn both_scores(sp: &Spectra, pf: &str, c: &PrescreenConfig) -> (f64, f64) {
        let g = &sp.groups[0];
        let hist = Histogram::build((0..sp.rt.len()).map(|s| sp.peaks(s)), sp.nbin);
        let neglnp: Vec<f64> = sp
            .mz
            .iter()
            .map(|&m| -hist.probability(m as f64).ln())
            .collect();
        let cand = Candidate { nz: 2, rt: None };
        let m = residue_masses(pf).unwrap();
        score_in_group(
            &cand,
            &m,
            sp,
            g,
            None,
            &neglnp,
            c,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
        )
    }

    /// Crowding divides a spectrum's score by (peaks / window mean)^exponent, so the same matched
    /// fragments score lower in a crowded spectrum; exponent 0 leaves the score unchanged.
    #[test]
    fn crowding_lowers_scores_from_crowded_spectra() {
        let frag = planted("PEPTIDEK", 2);
        let mut crowded = frag.clone();
        crowded.extend((0..400).map(|i| (1500.0 + i as f32 * 0.37, 5.0)));
        let sparse = with_background(vec![(100.0, frag.clone()), (200.0, crowded.clone())]);
        let only_crowded = with_background(vec![(200.0, crowded)]);
        let mut c = cfg();
        let plain = both_scores(&only_crowded, "PEPTIDEK", &c).0;
        c.crowding_exponent = 0.25;
        let adjusted = both_scores(&only_crowded, "PEPTIDEK", &c).0;
        assert!(adjusted < plain, "{adjusted} {plain}");
        // With a sparse copy present, the best spectrum is the sparse one.
        assert!(both_scores(&sparse, "PEPTIDEK", &c).0 > adjusted);
    }

    /// The repeat bonus needs the same fragments in a neighbouring scan within 8 s.
    #[test]
    fn repeat_support_needs_a_neighbouring_scan() {
        let frag = planted("PEPTIDEK", 2);
        let mut c = cfg();
        c.repeat_bonus = 0.1;
        let twice = with_background(vec![(100.0, frag.clone()), (104.0, frag.clone())]);
        let once = with_background(vec![(100.0, frag.clone())]);
        let far = with_background(vec![(100.0, frag.clone()), (120.0, frag)]);
        assert!(both_scores(&twice, "PEPTIDEK", &c).1 > 0.0);
        assert_eq!(both_scores(&once, "PEPTIDEK", &c).1, 0.0);
        assert_eq!(
            both_scores(&far, "PEPTIDEK", &c).1,
            0.0,
            "20 s apart is not a repeat"
        );
        c.repeat_bonus = 0.0;
        assert_eq!(both_scores(&twice, "PEPTIDEK", &c).1, 0.0, "off by default");
    }

    /// The occupancy bitmap only skips searches that cannot match: scores with and without it
    /// are identical, including peaks placed on the tolerance and bin edges.
    #[test]
    fn the_occupancy_bitmap_never_changes_a_score() {
        let mut st = 0x5EEDu64;
        let mut next = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        let peps = [
            "PEPTIDEK",
            "LGEYGFQNALIVR",
            "GASPVTLK",
            "M[Oxidation]CNDEFK",
        ];
        for round in 0..20 {
            let mut spectra = Vec::new();
            for t in 0..12 {
                let mut p: Vec<(f32, f32)> = (0..150)
                    .map(|_| ((150.0 + next() * 1500.0) as f32, 1.0))
                    .collect();
                for pf in &peps {
                    for x in frags(pf, 2, false) {
                        let r = next();
                        // On the tolerance edge, on a bin edge, or near the fragment.
                        let m = if r < 0.2 {
                            x + 0.005 * if next() < 0.5 { 1.0 } else { -1.0 }
                        } else if r < 0.4 {
                            ((x * 100.0).floor() + 0.5) / 100.0
                        } else if r < 0.6 {
                            x + (next() - 0.5) * 0.009
                        } else {
                            continue;
                        };
                        p.push((m as f32, if next() < 0.1 { 0.0 } else { 3.0 }));
                    }
                }
                spectra.push((t as f64 * 5.0, p));
            }
            let sp = one_window(spectra);
            let g = &sp.groups[0];
            let hist = Histogram::build((0..sp.rt.len()).map(|s| sp.peaks(s)), sp.nbin);
            let occ = Occupancy::build(&sp, g, &hist);
            let neglnp: Vec<f64> = sp
                .mz
                .iter()
                .map(|&m| -hist.probability(m as f64).ln())
                .collect();
            let mut c = cfg();
            if round % 2 == 1 {
                c.frag_tol_da = 0.012;
                c.repeat_bonus = 0.1;
                c.crowding_exponent = 0.25;
            } else if round % 4 == 2 {
                // The pruned path (no repeat bonus) with low-m/z peaks weighted above 1.
                c.low_mz_weight = 2.0;
                c.crowding_exponent = 0.25;
            }
            for pf in &peps {
                let cand = Candidate { nz: 2, rt: None };
                let m = residue_masses(pf).unwrap();
                let run = |o: Option<&Occupancy>| {
                    score_in_group(
                        &cand,
                        &m,
                        &sp,
                        g,
                        o,
                        &neglnp,
                        &c,
                        &mut Vec::new(),
                        &mut Vec::new(),
                        &mut Vec::new(),
                    )
                };
                assert_eq!(run(None), run(Some(&occ)), "{pf} round {round}");
            }
        }
    }

    /// Two overlapping windows: a candidate inside both is a member of both groups and keeps the
    /// larger of its two group scores; the others belong to their own window only.
    #[test]
    fn a_candidate_in_two_windows_keeps_its_best_group_score() {
        let full = planted("PEPTIDEK", 2);
        let half: Vec<(f32, f32)> = full.iter().copied().step_by(2).collect();
        // Window 0 [400, 425) holds the whole ladder, window 1 [420, 445) half of it.
        let mut sp = one_window(vec![
            (100.0, full),
            (110.0, vec![(1999.5, 1.0)]),
            (100.0, half),
            (110.0, vec![(1998.5, 1.0)]),
        ]);
        sp.groups = vec![
            WindowGroup {
                lower: 400.0,
                upper: 425.0,
                first: 0,
                count: 2,
            },
            WindowGroup {
                lower: 420.0,
                upper: 445.0,
                first: 2,
                count: 2,
            },
        ];
        let pmz = [410.0, 422.0, 440.0];
        let cands: Vec<Option<Candidate>> = (0..3)
            .map(|_| Some(Candidate { nz: 2, rt: None }))
            .collect();
        let members = group_members(&sp, &cands, &pmz);
        assert_eq!(members, vec![vec![0, 1], vec![1, 2]]);
        let m = residue_masses("PEPTIDEK").unwrap();
        let (score, _) = score_all(&sp, &cands, &members, &cfg(), &|_| m.clone());
        assert!(score[0] > score[2] && score[2] > 0.0, "{score:?}");
        assert_eq!(score[1], score[0]);
    }

    /// Window membership equals a scan of every window, for overlapping windows of mixed widths
    /// and precursors on the window bounds.
    #[test]
    fn group_members_match_a_scan_of_every_window() {
        let mut st = 0xBEEFu64;
        let mut next = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut sp = one_window(Vec::new());
        sp.groups = (0..40)
            .map(|_| {
                let lower = 400.0 + next() * 600.0;
                WindowGroup {
                    lower,
                    upper: lower + 0.5 + next() * 50.0,
                    first: 0,
                    count: 0,
                }
            })
            .collect();
        let mut pmz: Vec<f64> = (0..2000).map(|_| 350.0 + next() * 750.0).collect();
        pmz.extend(sp.groups.iter().flat_map(|g| [g.lower, g.upper]));
        let cands: Vec<Option<Candidate>> = pmz
            .iter()
            .map(|_| Some(Candidate { nz: 2, rt: None }))
            .collect();
        let members = group_members(&sp, &cands, &pmz);
        for (g, w) in sp.groups.iter().enumerate() {
            let want: Vec<u32> = (0..pmz.len() as u32)
                .filter(|&i| w.lower <= pmz[i as usize] && pmz[i as usize] < w.upper)
                .collect();
            assert_eq!(members[g], want, "window {g}");
        }
    }

    /// One stray peak far above any fragment does not size the bins: they stop at
    /// `MAX_BINNED_MZ`, and the peak is in none.
    #[test]
    fn a_stray_peak_does_not_size_the_bins() {
        let dir = scratch("straypeak");
        let ms2 = format!("{dir}/ms2.parquet");
        write_table(
            &ms2,
            vec![
                Col::F64("rt_seconds".into(), vec![10.0]),
                Col::F64("window_lower".into(), vec![400.0]),
                Col::F64("window_upper".into(), vec![425.0]),
                Col::ListF32("mz".into(), vec![vec![200.0, 500.0, 1.0e6]]),
                Col::ListF32("intensity".into(), vec![vec![1.0; 3]]),
            ],
        )
        .unwrap();
        let sp = Spectra::load(&ms2).unwrap();
        assert_eq!(sp.nbin, (MAX_BINNED_MZ * 100.0) as usize + 2);
        assert_eq!(sp.peaks(0).len(), 3);
        let hist = Histogram::build(std::iter::once(sp.peaks(0)), sp.nbin);
        assert_eq!(hist.counts.iter().sum::<u32>(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Before prediction with both filters on, the survivors are the intersection of the tag
    /// prefilter's and the no-RT score's.
    #[test]
    fn both_prediction_prefilters_intersect() {
        let dir = scratch("bothpre");
        let (ms2, lib, _) = synthetic_run(&dir, 300, 90, false);
        let mut c = cfg();
        c.tag_prefilter = true;
        c.score_before_prediction = true;
        c.crowding_exponent = 0.25;
        let config = conf(c.clone());
        let both = run_before_prediction(&config, "t", &ms2, &lib, &dir)
            .unwrap()
            .unwrap();
        let tags = survivors(&format!("{dir}/tag_prefilter_survivors.parquet"));
        let score = survivors(&format!("{dir}/score_prefilter_survivors.parquet"));
        let want: Vec<u32> = tags.iter().copied().filter(|x| score.contains(x)).collect();
        assert_eq!(survivors(&both), want);
        assert!(
            (0..90u32).all(|i| want.contains(&i)),
            "planted candidates pass both"
        );
        // The intersection is an artifact like the two it is made of: it has a report.
        let rep: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{both}.report.json")).unwrap())
                .unwrap();
        assert_eq!(rep["rows"], want.len());
        assert_eq!(rep["stats"]["tag_prefilter_survivors"], tags.len());
        assert_eq!(rep["stats"]["score_prefilter_survivors"], score.len());
        // And it passes the guards of every survivors table: two prefilters that agree on
        // no candidate, or on one label only, are refused instead of handed to the search.
        let table = |name: &str, ids: std::ops::Range<u32>, label: &str| {
            let path = format!("{dir}/{name}.parquet");
            let n = ids.len();
            write_table(
                &path,
                vec![
                    Col::U32("candidate_id".into(), ids.collect()),
                    Col::Str("label".into(), vec![label.to_string(); n]),
                ],
            )
            .unwrap();
            path
        };
        let (lo, hi) = (table("lo", 0..10, "target"), table("hi", 10..20, "target"));
        let err = intersect_survivors(&lo, &hi, &format!("{dir}/none.parquet"), "t")
            .unwrap_err()
            .to_string();
        assert!(err.contains("passed both"), "{err}");
        let many = table("many", 0..1500, "target");
        let err = intersect_survivors(&many, &many, &format!("{dir}/one.parquet"), "t")
            .unwrap_err()
            .to_string();
        assert!(err.contains("single-label"), "{err}");
        c.tag_prefilter = false;
        c.score_before_prediction = false;
        assert!(run_before_prediction(&conf(c), "t", &ms2, &lib, &dir)
            .unwrap()
            .is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn any_bit_word_mask_matches_bit_by_bit_reference() {
        let ref_any = |row: &[u64], lo: i64, hi: i64| -> bool {
            if row.is_empty() || hi < 0 || lo > hi {
                return false;
            }
            let max_bit = (row.len() * 64 - 1) as i64;
            if lo > max_bit {
                return false;
            }
            let a = lo.max(0) as usize;
            let b = hi.min(max_bit) as usize;
            (a..=b).any(|k| (row[k / 64] >> (k % 64)) & 1 == 1)
        };

        let bounds = [
            i64::MIN,
            -65,
            -5,
            -1,
            0,
            1,
            31,
            62,
            63,
            64,
            65,
            126,
            127,
            128,
            190,
            191,
            192,
            255,
            256,
            512,
            i64::MAX,
        ];
        // Empty slice.
        for &lo in &bounds {
            for &hi in &bounds {
                assert!(!any_bit(&[], lo, hi), "empty lo={lo} hi={hi}");
            }
        }
        // Single-bit sweeps and multi-word patterns over 1, 2, 3, and 4 words.
        for nwords in 1..=4usize {
            let nbits = nwords * 64;
            let mut rows = vec![vec![0u64; nwords], vec![!0u64; nwords]];
            for bit in [0, 1, 63, 64, 127, 128, 191, 192, nbits - 1] {
                if bit < nbits {
                    let mut r = vec![0u64; nwords];
                    r[bit / 64] |= 1u64 << (bit % 64);
                    rows.push(r);
                }
            }
            for row in &rows {
                for &lo in &bounds {
                    for &hi in &bounds {
                        assert_eq!(
                            any_bit(row, lo, hi),
                            ref_any(row, lo, hi),
                            "nwords={nwords} lo={lo} hi={hi}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn score_in_group_scratch_bit_identical_with_low_mz_crowding_heap() {
        let mut st = 0xA1B2_C3D4u64;
        let mut next = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        let peps = [
            "PEPTIDEK",
            "LGEYGFQNALIVR",
            "GASPVTLK",
            "M[Oxidation]CNDEFK",
        ];

        let mut spectra = Vec::new();
        for t in 0..16 {
            let mut p: Vec<(f32, f32)> = (0..120)
                .map(|_| ((150.0 + next() * 1400.0) as f32, 1.0))
                .collect();
            for pf in &peps {
                for x in frags(pf, 2, false) {
                    let r = next();
                    let m = if r < 0.25 {
                        x + 0.005 * if next() < 0.5 { 1.0 } else { -1.0 }
                    } else if r < 0.45 {
                        // Straddle low_mz_threshold (300.0) and bin edges.
                        300.0 + (next() - 0.5) * 0.02
                    } else if r < 0.7 {
                        x + (next() - 0.5) * 0.009
                    } else {
                        continue;
                    };
                    p.push((m as f32, if next() < 0.1 { 0.0 } else { 3.0 }));
                }
            }
            spectra.push((t as f64 * 4.0, p));
        }
        let sp = one_window(spectra);
        let g = &sp.groups[0];
        let hist = Histogram::build((0..sp.rt.len()).map(|s| sp.peaks(s)), sp.nbin);
        let occ = Occupancy::build(&sp, g, &hist);
        let neglnp: Vec<f64> = sp
            .mz
            .iter()
            .map(|&m| -hist.probability(m as f64).ln())
            .collect();

        let mut scratch_pruned = ScoreScratch {
            ub: vec![0.0f64; g.count],
            ..ScoreScratch::default()
        };
        let mut scratch_ref = ScoreScratch::default();
        for &low_mz_weight in &[0.0, 0.5, 2.0] {
            for &crowding_exponent in &[0.0, 0.25] {
                for &repeat_bonus in &[0.0, 0.1] {
                    let mut c = cfg();
                    c.low_mz_threshold = 300.0;
                    c.low_mz_weight = low_mz_weight;
                    c.crowding_exponent = crowding_exponent;
                    c.repeat_bonus = repeat_bonus;
                    let cf = compute_crowd_factor(&sp, g, &c);
                    for &pf in &peps {
                        let m = residue_masses(pf).unwrap();
                        let got = score_in_group_scratch(
                            2,
                            None,
                            &m,
                            &sp,
                            g,
                            Some(&occ),
                            cf.as_deref(),
                            &neglnp,
                            &c,
                            &mut scratch_pruned,
                        );
                        assert!(scratch_pruned.touched.is_empty());
                        assert!(scratch_pruned.ub.iter().all(|&x| x == 0.0));
                        let want = score_in_group_scratch(
                            2,
                            None,
                            &m,
                            &sp,
                            g,
                            None,
                            None,
                            &neglnp,
                            &c,
                            &mut scratch_ref,
                        );
                        assert_eq!(
                            got.0.to_bits(),
                            want.0.to_bits(),
                            "pf={pf} low={low_mz_weight} crowd={crowding_exponent} rep={repeat_bonus}"
                        );
                        assert_eq!(got.1.to_bits(), want.1.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn run_both_before_prediction_is_byte_identical_to_separate_runs_and_streaming_intersect() {
        let dir_in = scratch("both_in");
        let dir_fused = scratch("both_fused");
        let dir_sep = scratch("both_sep");
        let (ms2, lib, _) = synthetic_run(&dir_in, 300, 90, false);

        let mut c = cfg();
        c.tag_prefilter = true;
        c.score_before_prediction = true;
        c.crowding_exponent = 0.25;
        let config = conf(c);

        run_before_prediction(&config, "h", &ms2, &lib, &dir_fused)
            .unwrap()
            .unwrap();

        let sep_tag = format!("{dir_sep}/tag_prefilter_survivors.parquet");
        let sep_score = format!("{dir_sep}/score_prefilter_survivors.parquet");
        let sep_both = format!("{dir_sep}/prediction_prefilter_survivors.parquet");
        run(PrescreenParams {
            ms2: &ms2,
            library_precursors: &lib,
            run_windows: None,
            out: &sep_tag,
            config: &config,
            config_hash: "h",
            tags_only: true,
        })
        .unwrap();
        run(PrescreenParams {
            ms2: &ms2,
            library_precursors: &lib,
            run_windows: None,
            out: &sep_score,
            config: &config,
            config_hash: "h",
            tags_only: false,
        })
        .unwrap();
        intersect_survivors(&sep_tag, &sep_score, &sep_both, "h").unwrap();

        for name in [
            "tag_prefilter_survivors.parquet",
            "score_prefilter_survivors.parquet",
            "prediction_prefilter_survivors.parquet",
        ] {
            let fused_p = format!("{dir_fused}/{name}");
            let sep_p = format!("{dir_sep}/{name}");
            assert_eq!(
                std::fs::read(&fused_p).unwrap(),
                std::fs::read(&sep_p).unwrap(),
                "byte mismatch for {name}"
            );
            assert_eq!(
                mumdia_io::hash::blake3_file(&fused_p).unwrap(),
                mumdia_io::hash::blake3_file(&sep_p).unwrap(),
                "hash mismatch for {name}"
            );
        }

        // Duplicate IDs (sorted streaming path).
        let a_dup = format!("{dir_sep}/a_dup.parquet");
        let b_dup = format!("{dir_sep}/b_dup.parquet");
        let out_dup = format!("{dir_sep}/out_dup.parquet");
        write_table(
            &a_dup,
            vec![
                Col::U32("candidate_id".into(), vec![5, 5, 10]),
                Col::Str(
                    "label".into(),
                    vec!["decoy".into(), "target".into(), "target".into()],
                ),
            ],
        )
        .unwrap();
        write_table(
            &b_dup,
            vec![
                Col::U32("candidate_id".into(), vec![5, 5, 20]),
                Col::Str(
                    "label".into(),
                    vec!["target".into(), "target".into(), "decoy".into()],
                ),
            ],
        )
        .unwrap();
        intersect_survivors(&a_dup, &b_dup, &out_dup, "h").unwrap();
        let tf = TableFile::open(&out_dup).unwrap();
        assert_eq!(tf.u32("candidate_id").unwrap(), vec![5, 5]);
        assert_eq!(tf.str("label").unwrap(), vec!["decoy", "target"]);
        assert_eq!(stats(&out_dup)["tag_prefilter_survivors"], 3);
        assert_eq!(stats(&out_dup)["score_prefilter_survivors"], 2);

        // Unsorted inputs + duplicate IDs (sort-merge fallback path).
        let a_uns = format!("{dir_sep}/a_uns.parquet");
        let b_uns = format!("{dir_sep}/b_uns.parquet");
        let out_uns = format!("{dir_sep}/out_uns.parquet");
        write_table(
            &a_uns,
            vec![
                Col::U32("candidate_id".into(), vec![10, 5, 5]),
                Col::Str(
                    "label".into(),
                    vec!["target".into(), "target".into(), "decoy".into()],
                ),
            ],
        )
        .unwrap();
        write_table(
            &b_uns,
            vec![
                Col::U32("candidate_id".into(), vec![10, 5, 5]),
                Col::Str(
                    "label".into(),
                    vec!["target".into(), "target".into(), "decoy".into()],
                ),
            ],
        )
        .unwrap();
        intersect_survivors(&a_uns, &b_uns, &out_uns, "h").unwrap();
        let tf = TableFile::open(&out_uns).unwrap();
        assert_eq!(tf.u32("candidate_id").unwrap(), vec![5, 5, 10]);
        assert_eq!(tf.str("label").unwrap(), vec!["decoy", "target", "target"]);
        assert_eq!(stats(&out_uns)["tag_prefilter_survivors"], 3);
        assert_eq!(stats(&out_uns)["score_prefilter_survivors"], 2);

        // Multi-chunk streaming (> WRITE_TABLE_CHUNK_ROWS).
        let m = WRITE_TABLE_CHUNK_ROWS + 37;
        let ids: Vec<u32> = (0..m as u32).collect();
        let lbls: Vec<String> = (0..m)
            .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
            .collect();
        let a_big = format!("{dir_sep}/a_big.parquet");
        let out_big = format!("{dir_sep}/out_big.parquet");
        write_table(
            &a_big,
            vec![
                Col::U32("candidate_id".into(), ids),
                Col::Str("label".into(), lbls),
            ],
        )
        .unwrap();
        intersect_survivors(&a_big, &a_big, &out_big, "h").unwrap();
        assert_eq!(
            std::fs::read(&a_big).unwrap(),
            std::fs::read(&out_big).unwrap()
        );
        let rep: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out_big}.report.json")).unwrap();
        assert_eq!(
            rep["content_hash"].as_str().unwrap(),
            mumdia_io::hash::blake3_file(&out_big).unwrap()
        );

        let _ = std::fs::remove_dir_all(&dir_in);
        let _ = std::fs::remove_dir_all(&dir_fused);
        let _ = std::fs::remove_dir_all(&dir_sep);
    }

    #[test]
    fn candidate_store_sparse_and_permuted_run_windows_and_write_scores_tags_only() {
        let dir = scratch("cstore");
        let slack = 5.0;
        let rw = format!("{dir}/rw.parquet");
        // Identity (n=100), with duplicate row where finite is overwritten by NaN.
        let id_cid: Vec<u32> = (0..100).collect();
        write_table(
            &rw,
            vec![
                Col::U32("candidate_id".into(), vec![0, 1, 1, 2]),
                Col::OptF32(
                    "rt_lo".into(),
                    vec![Some(10.0), Some(20.0), None, Some(30.0)],
                ),
                Col::OptF32(
                    "rt_hi".into(),
                    vec![Some(15.0), Some(25.0), Some(40.0), Some(35.0)],
                ),
            ],
        )
        .unwrap();
        let (lo, hi) = load_run_windows(&rw, &id_cid, 99, slack).unwrap();
        assert_eq!((lo[0], hi[0]), (5.0, 20.0));
        assert!(
            lo[1].is_nan() && hi[1].is_nan(),
            "duplicate NaN overwrites finite"
        );
        assert_eq!((lo[2], hi[2]), (25.0, 40.0));
        assert!(lo[3].is_nan() && hi[3].is_nan(), "missing row is NaN");

        // Permuted dense non-identity.
        let perm_cid: Vec<u32> = (0..100u32).rev().collect();
        let (lo, hi) = load_run_windows(&rw, &perm_cid, 99, slack).unwrap();
        assert_eq!((lo[99], hi[99]), (5.0, 20.0));
        assert!(lo[98].is_nan() && hi[98].is_nan());
        assert_eq!((lo[97], hi[97]), (25.0, 40.0));

        // Sparse (`cid = 10_000_000` with `n = 100`).
        let mut sparse_cid: Vec<u32> = (0..100).collect();
        sparse_cid[42] = 10_000_000;
        let rw_sparse = format!("{dir}/rw_sparse.parquet");
        write_table(
            &rw_sparse,
            vec![
                Col::U32(
                    "candidate_id".into(),
                    vec![10_000_000, 10_000_000, 10_000_000, 7],
                ),
                Col::F64("rt_lo".into(), vec![100.0, f64::NAN, 50.0, 10.0]),
                Col::F64("rt_hi".into(), vec![110.0, f64::NAN, 60.0, 20.0]),
            ],
        )
        .unwrap();
        let (lo, hi) = load_run_windows(&rw_sparse, &sparse_cid, 10_000_000, slack).unwrap();
        assert_eq!((lo[42], hi[42]), (45.0, 65.0));
        assert_eq!((lo[7], hi[7]), (5.0, 25.0));
        assert!(lo[0].is_nan() && hi[0].is_nan());

        // `tags_only = true` with `write_scores = true` (including an unparseable peptidoform).
        let (ms2, lib, _) = synthetic_run(&dir, 120, 40, false);
        let t = TableFile::open(&lib).unwrap();
        let mut pfs: Vec<String> = {
            let (o, d) = t.str_flat("peptidoform").unwrap();
            (0..t.nrows)
                .map(|i| d[o[i]..o[i + 1]].to_string())
                .collect()
        };
        pfs[0] = "PEPT1DEK".to_string();
        let lib_bad = format!("{dir}/lib_bad.parquet");
        write_table(
            &lib_bad,
            vec![
                Col::U32("candidate_id".into(), t.u32("candidate_id").unwrap()),
                Col::Str("peptidoform".into(), pfs),
                Col::I32("charge".into(), t.i32("charge").unwrap()),
                Col::F64("precursor_mz".into(), t.f64("precursor_mz").unwrap()),
                Col::Str("label".into(), {
                    let (id, dict) = t.str_interned("label").unwrap();
                    id.iter().map(|&k| dict[k as usize].clone()).collect()
                }),
            ],
        )
        .unwrap();
        drop(t);
        let mut c = cfg();
        c.write_scores = true;
        let out = format!("{dir}/tags_surv.parquet");
        run(PrescreenParams {
            ms2: &ms2,
            library_precursors: &lib_bad,
            run_windows: None,
            out: &out,
            config: &conf(c),
            config_hash: "h",
            tags_only: true,
        })
        .unwrap();
        let scores = TableFile::open(&format!("{dir}/tags_surv.scores.parquet")).unwrap();
        assert!(scores.has_column("retrieved"));
        let sc = scores.f64("score").unwrap();
        let bsc = scores.f64("base_score").unwrap();
        assert!(
            sc[0].is_nan() && bsc[0].is_nan(),
            "unparseable candidate -> NaN"
        );
        assert!(sc[1..].iter().all(|&v| v == 0.0));
        assert!(bsc[1..].iter().all(|&v| v == 0.0));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
