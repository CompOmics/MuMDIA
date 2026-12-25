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

use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use anyhow::Result;
use mumdia_core::config::PrescanConfig;
use mumdia_core::constants::{residue_mass, strip_decoy_prefix};
use mumdia_core::mass::unimod_mass;
use mumdia_core::schema::artifact;
use mumdia_io::report::ArtifactReport;
use mumdia_io::table::{
    require_no_nulls, write_table_chunked_hashed, Col, StrBatch, StrInterner, TableFile,
};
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
    /// O(1) lookup for unmodified uppercase ASCII residues (`u16::MAX` = absent).
    plain_lut: [u16; 256],
    /// Per uppercase ASCII residue letter (`r - b'A'`), its `(mod_name, index)` entries.
    modded_by_aa: [Vec<(String, u16)>; 26],
    /// Anchor bitmask for indices `0..64`.
    anchor_mask: u64,
    /// Anchor flags for indices `>= 64`.
    anchor_vec: Vec<bool>,
}

impl Alphabet {
    fn build(cfg: &PrescanConfig) -> Result<Self> {
        // I and L share an index: a residue-mass delta cannot distinguish them, so treating them
        // as distinct would invent tags the spectrum can never confirm or refute.
        const PLAIN: &[u8] = b"GASPVTCLNDQKEMHFRYW";
        let mut masses = Vec::new();
        let mut plain_lut = [u16::MAX; 256];
        for &aa in PLAIN {
            let m = residue_mass(aa)
                .ok_or_else(|| anyhow::anyhow!("no residue mass for '{}'", aa as char))?;
            let idx = masses.len() as u16;
            plain_lut[aa as usize] = idx;
            if aa == b'L' {
                plain_lut[b'I' as usize] = idx;
            }
            masses.push(m);
        }
        let mut modded_map: HashMap<(u8, String), u16> = HashMap::new();
        let mut modded_by_aa: [Vec<(String, u16)>; 26] = std::array::from_fn(|_| Vec::new());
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
            let key = (residue, name.clone());
            if let std::collections::hash_map::Entry::Vacant(e) = modded_map.entry(key) {
                anyhow::ensure!(
                    masses.len() < 1625,
                    "prescan alphabet exceeds 1625 states (canonical trimer code overflow)"
                );
                let idx = masses.len() as u16;
                e.insert(idx);
                modded_by_aa[(residue - b'A') as usize].push((name, idx));
                masses.push(base + delta);
            }
        }
        // Anchors are resolved after every mod has an index, so an anchor also listed in `mods`
        // reuses the same entry instead of duplicating it.
        let mut anchor_mask = 0u64;
        let mut anchor_vec = if masses.len() > 64 {
            vec![false; masses.len() - 64]
        } else {
            Vec::new()
        };
        for spec in &cfg.anchor_mods {
            let (residue, name) = parse_mod_spec(spec)?;
            if let Some(&i) = modded_map.get(&(residue, name)) {
                let iu = i as usize;
                if iu < 64 {
                    anchor_mask |= 1u64 << iu;
                } else {
                    anchor_vec[iu - 64] = true;
                }
            }
        }
        Ok(Alphabet {
            anchor_all: cfg.anchor_all,
            masses,
            plain_lut,
            modded_by_aa,
            anchor_mask,
            anchor_vec,
        })
    }

    #[inline]
    fn has_anchor(&self) -> bool {
        self.anchor_mask != 0 || self.anchor_vec.iter().any(|&b| b)
    }

    #[inline]
    fn is_anchor(&self, idx: u16) -> bool {
        let i = idx as usize;
        if i < 64 {
            (self.anchor_mask >> i) & 1 != 0
        } else {
            self.anchor_vec.get(i - 64).copied().unwrap_or(false)
        }
    }

    #[inline]
    fn canonical_code(&self, a: u16, b: u16, c: u16) -> u32 {
        let n = self.masses.len() as u32;
        let f = (a as u32 * n + b as u32) * n + c as u32;
        let r = (c as u32 * n + b as u32) * n + a as u32;
        f.min(r)
    }

    /// Tokenise a ProForma-lite peptidoform into caller-owned reusable `out` without heap
    /// allocations per modification name. Exact case-sensitivity preserved (uppercase ASCII only).
    fn tokenise_into(&self, pform: &str, out: &mut Vec<u16>) -> bool {
        let pform = match pform.strip_prefix('[') {
            Some(rest) => {
                let Some(close) = rest.find("]-") else {
                    return false;
                };
                if unimod_mass(&rest[..close]).is_none() {
                    return false;
                }
                &rest[close + 2..]
            }
            None => pform,
        };
        let b = pform.as_bytes();
        out.clear();
        out.reserve(b.len());
        let mut i = 0;
        while i < b.len() {
            let aa = b[i];
            if !aa.is_ascii_uppercase() {
                return false;
            }
            i += 1;
            if i < b.len() && b[i] == b'[' {
                let Some(rel) = pform[i..].find(']') else {
                    return false;
                };
                let end = rel + i;
                let name = &pform[i + 1..end];
                let Some(&(_, idx)) = self.modded_by_aa[(aa - b'A') as usize]
                    .iter()
                    .find(|(n, _)| n == name)
                else {
                    return false;
                };
                out.push(idx);
                i = end + 1;
            } else {
                let idx = self.plain_lut[aa as usize];
                if idx == u16::MAX {
                    return false;
                }
                out.push(idx);
            }
        }
        true
    }

    #[cfg(test)]
    fn tokenise(&self, pform: &str) -> Option<Vec<usize>> {
        let mut out = Vec::new();
        self.tokenise_into(pform, &mut out)
            .then(|| out.into_iter().map(usize::from).collect())
    }

    #[cfg(test)]
    fn plain_idx(&self, aa: u8) -> usize {
        let idx = self.plain_lut[aa as usize];
        assert!(idx != u16::MAX, "no plain index for '{}'", aa as char);
        idx as usize
    }

    #[cfg(test)]
    fn modded_idx(&self, aa: u8, name: &str) -> usize {
        self.modded_by_aa[(aa.to_ascii_uppercase() - b'A') as usize]
            .iter()
            .find(|(n, _)| n == name)
            .map(|&(_, i)| i as usize)
            .unwrap_or_else(|| panic!("no modded index for {}:{name}", aa as char))
    }

    /// O(1) check whether an anchored modification sits at `0`, `l - 2`, or `l - 1`.
    #[inline]
    fn terminal_anchor_u16(&self, idx: &[u16]) -> bool {
        let l = idx.len();
        if self.anchor_all || l == 0 {
            return false;
        }
        self.is_anchor(idx[0])
            || self.is_anchor(idx[l - 1])
            || (l >= 2 && self.is_anchor(idx[l - 2]))
    }

    #[cfg(test)]
    fn terminal_anchor(&self, idx: &[usize]) -> bool {
        let buf: Vec<u16> = idx.iter().map(|&x| x as u16).collect();
        self.terminal_anchor_u16(&buf)
    }

    /// Collect sorted, deduplicated reversal-canonical trimer codes covering an anchored
    /// position (excluding the last residue), reusing caller buffer `out`.
    fn anchored_canon_codes_into(&self, idx: &[u16], out: &mut Vec<u32>) {
        out.clear();
        let l = idx.len();
        for (p, &s) in idx.iter().enumerate() {
            if !self.anchor_all && !self.is_anchor(s) {
                continue;
            }
            for a in p.saturating_sub(2)..=p {
                if a + 3 < l {
                    out.push(self.canonical_code(idx[a], idx[a + 1], idx[a + 2]));
                }
            }
        }
        if out.len() > 1 {
            out.sort_unstable();
            out.dedup();
        }
    }

    /// Trimers covering an anchored (modified) position, in both b and y orientation, sorted
    /// and without repeats (test wrapper).
    #[cfg(test)]
    fn anchored_tris(&self, idx: &[usize]) -> Vec<Tri> {
        let mut tris = Vec::new();
        let l = idx.len();
        for (p, &s) in idx.iter().enumerate() {
            if !self.anchor_all && !self.is_anchor(s as u16) {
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
#[cfg(test)]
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
/// Dense per-window bitset memory ceiling (`<= 8 MB` per window).
const DENSE_WIN_BYTES_LIMIT: usize = 8 * 1024 * 1024;
/// Window-id threshold for O(1) direct indexing in `CompactObsIndex`.
const DENSE_WID_LIMIT: usize = 4096;

const UNBOUNDED_32: (i32, i32) = (i32::MIN, i32::MIN);
const EMPTY_32: (i32, i32) = (1, 0);
const UNBOUNDED_64: (i64, i64) = (i64::MAX, i64::MIN);
const EMPTY_64: (i64, i64) = (1, 0);

/// Keep the `top` most intense peaks (using deterministic `cmp_desc_nan_last_f32` + m/z
/// tie-break via `select_nth_unstable_by`) and emit their sorted m/z values into `mz_out`.
fn select_top_mz(
    mz_raw: &[f32],
    int_raw: &[f32],
    top: usize,
    peaks: &mut Vec<(f64, f32)>,
    mz_out: &mut Vec<f64>,
) {
    peaks.clear();
    peaks.extend(
        mz_raw
            .iter()
            .zip(int_raw.iter())
            .map(|(&m, &i)| (m as f64, i)),
    );
    if top > 0 && peaks.len() > top {
        // Tie-break by ascending m/z so equal `(intensity, mz)` pairs have identical m/z bits:
        // `select_nth_unstable_by` + `truncate` selects the exact same multiset as a full sort.
        peaks.select_nth_unstable_by(top, |a, b| {
            crate::stats::cmp_desc_nan_last_f32(a.1, b.1).then(a.0.total_cmp(&b.0))
        });
        peaks.truncate(top);
    }
    peaks.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    mz_out.clear();
    mz_out.extend(peaks.iter().map(|&(m, _)| m));
}

/// Per-thread scratch buffers for peak selection and O(|E|) meet-in-the-middle trimer discovery.
#[derive(Default)]
struct SpectrumTagScratch {
    peaks: Vec<(f64, f32)>,
    mz: Vec<f64>,
    off: Vec<usize>,
    target: Vec<u32>,
    label: Vec<u16>,
    cursors: Vec<usize>,
    in_mask: Vec<u64>,
    out_mask: Vec<u64>,
    tri_mask: Vec<u64>,
    canon_mask: Vec<u64>,
    in_mask_w: Vec<u64>,
    out_mask_w: Vec<u64>,
    tri_mask_w: Vec<u64>,
    canon_mask_w: Vec<u64>,
}

/// Chained charge-1 residue-mass deltas within one spectrum -> reversal-canonical trimer codes
/// via flat CSR edges and O(|E|) meet-in-the-middle bitmasks. Returns `true` if at least one
/// canonical trimer was emitted.
///
/// Deliberately permissive: raw peak deltas, no deisotoping and no charge deconvolution.
fn spectrum_canon_codes_into(
    mz: &[f64],
    alpha: &Alphabet,
    tol: f64,
    scratch: &mut SpectrumTagScratch,
    mut emit_canon: impl FnMut(u32),
) -> bool {
    let n = mz.len();
    let na = alpha.masses.len();
    if n < 4 || na == 0 {
        return false;
    }
    scratch.cursors.clear();
    scratch.cursors.resize(na, 0);
    scratch.off.clear();
    scratch.off.resize(n + 1, 0);
    scratch.target.clear();
    scratch.label.clear();
    for (i, &mi) in mz.iter().enumerate() {
        for (r, &rm) in alpha.masses.iter().enumerate() {
            // Preserve exact `(mz[i] + rm) +/- tol` rounding from the reference scan.
            let base = mi + rm;
            let lo = base - tol;
            let hi = base + tol;
            let mut j = scratch.cursors[r].max(i + 1);
            while j < n && mz[j] < lo {
                j += 1;
            }
            scratch.cursors[r] = j;
            while j < n && mz[j] <= hi {
                scratch.target.push(j as u32);
                scratch.label.push(r as u16);
                j += 1;
            }
        }
        scratch.off[i + 1] = scratch.target.len();
    }

    let mut any = false;
    if na <= 64 {
        scratch.in_mask.clear();
        scratch.in_mask.resize(n, 0);
        scratch.out_mask.clear();
        scratch.out_mask.resize(n, 0);
        for i in 0..n {
            let mut om = 0u64;
            for e in scratch.off[i]..scratch.off[i + 1] {
                let j = scratch.target[e] as usize;
                let bit = 1u64 << (scratch.label[e] as usize);
                scratch.in_mask[j] |= bit;
                om |= bit;
            }
            scratch.out_mask[i] = om;
        }
        scratch.tri_mask.clear();
        scratch.tri_mask.resize(na * na, 0);
        for j in 0..n {
            let im = scratch.in_mask[j];
            if im == 0 {
                continue;
            }
            for f in scratch.off[j]..scratch.off[j + 1] {
                let k = scratch.target[f] as usize;
                let om = scratch.out_mask[k];
                if om == 0 {
                    continue;
                }
                let lb = scratch.label[f] as usize;
                let mut x = im;
                while x != 0 {
                    let la = x.trailing_zeros() as usize;
                    scratch.tri_mask[la * na + lb] |= om;
                    x &= x - 1;
                }
            }
        }
        scratch.canon_mask.clear();
        scratch.canon_mask.resize(na * na, 0);
        for la in 0..na {
            for lb in 0..na {
                let mut om = scratch.tri_mask[la * na + lb];
                while om != 0 {
                    let lc = om.trailing_zeros() as usize;
                    let (a, c) = if la <= lc { (la, lc) } else { (lc, la) };
                    scratch.canon_mask[a * na + lb] |= 1u64 << c;
                    om &= om - 1;
                }
            }
        }
        for a in 0..na {
            for lb in 0..na {
                let mut cm = scratch.canon_mask[a * na + lb];
                if cm == 0 {
                    continue;
                }
                any = true;
                let prefix = (a * na + lb) * na;
                while cm != 0 {
                    let c = cm.trailing_zeros() as usize;
                    emit_canon((prefix + c) as u32);
                    cm &= cm - 1;
                }
            }
        }
    } else {
        let words = na.div_ceil(64);
        scratch.in_mask_w.clear();
        scratch.in_mask_w.resize(n * words, 0);
        scratch.out_mask_w.clear();
        scratch.out_mask_w.resize(n * words, 0);
        for i in 0..n {
            let o_base = i * words;
            for e in scratch.off[i]..scratch.off[i + 1] {
                let j = scratch.target[e] as usize;
                let lab = scratch.label[e] as usize;
                let w = lab >> 6;
                let bit = 1u64 << (lab & 63);
                scratch.in_mask_w[j * words + w] |= bit;
                scratch.out_mask_w[o_base + w] |= bit;
            }
        }
        scratch.tri_mask_w.clear();
        scratch.tri_mask_w.resize(na * na * words, 0);
        for j in 0..n {
            let im_base = j * words;
            if scratch.in_mask_w[im_base..im_base + words]
                .iter()
                .all(|&w| w == 0)
            {
                continue;
            }
            for f in scratch.off[j]..scratch.off[j + 1] {
                let k = scratch.target[f] as usize;
                let om_base = k * words;
                if scratch.out_mask_w[om_base..om_base + words]
                    .iter()
                    .all(|&w| w == 0)
                {
                    continue;
                }
                let lb = scratch.label[f] as usize;
                for wi in 0..words {
                    let mut x = scratch.in_mask_w[im_base + wi];
                    while x != 0 {
                        let la = wi * 64 + x.trailing_zeros() as usize;
                        let tri_base = (la * na + lb) * words;
                        for wj in 0..words {
                            scratch.tri_mask_w[tri_base + wj] |= scratch.out_mask_w[om_base + wj];
                        }
                        x &= x - 1;
                    }
                }
            }
        }
        scratch.canon_mask_w.clear();
        scratch.canon_mask_w.resize(na * na * words, 0);
        for la in 0..na {
            for lb in 0..na {
                let tri_base = (la * na + lb) * words;
                for wj in 0..words {
                    let mut ow = scratch.tri_mask_w[tri_base + wj];
                    while ow != 0 {
                        let lc = wj * 64 + ow.trailing_zeros() as usize;
                        let (a, c) = if la <= lc { (la, lc) } else { (lc, la) };
                        scratch.canon_mask_w[(a * na + lb) * words + (c >> 6)] |= 1u64 << (c & 63);
                        ow &= ow - 1;
                    }
                }
            }
        }
        for a in 0..na {
            for lb in 0..na {
                let c_base = (a * na + lb) * words;
                let prefix = (a * na + lb) * na;
                for wj in 0..words {
                    let mut cw = scratch.canon_mask_w[c_base + wj];
                    while cw != 0 {
                        any = true;
                        let c = wj * 64 + cw.trailing_zeros() as usize;
                        emit_canon((prefix + c) as u32);
                        cw &= cw - 1;
                    }
                }
            }
        }
    }
    any
}

#[cfg(test)]
fn spectrum_trimers(mz: &[f64], alpha: &Alphabet, tol: f64) -> std::collections::HashSet<Tri> {
    let mut scratch = SpectrumTagScratch::default();
    let mut out = std::collections::HashSet::new();
    let na = alpha.masses.len();
    if !spectrum_canon_codes_into(mz, alpha, tol, &mut scratch, |_| {}) {
        return out;
    }
    if na <= 64 {
        for la in 0..na {
            for lb in 0..na {
                let mut om = scratch.tri_mask[la * na + lb];
                while om != 0 {
                    let lc = om.trailing_zeros() as usize;
                    out.insert((la as u32, lb as u32, lc as u32));
                    om &= om - 1;
                }
            }
        }
    } else {
        let words = na.div_ceil(64);
        for la in 0..na {
            for lb in 0..na {
                let tri_base = (la * na + lb) * words;
                for wj in 0..words {
                    let mut ow = scratch.tri_mask_w[tri_base + wj];
                    while ow != 0 {
                        let lc = wj * 64 + ow.trailing_zeros() as usize;
                        out.insert((la as u32, lb as u32, lc as u32));
                        ow &= ow - 1;
                    }
                }
            }
        }
    }
    out
}

enum WindowObs {
    Dense {
        bins: Vec<i64>,
        n_words: usize,
        /// Row-major `bits[code * n_words .. (code + 1) * n_words]`.
        bits: Vec<u64>,
    },
    Sparse {
        bins: Vec<i64>,
        codes: Vec<u32>,
        off: Vec<u32>,
        bin_idx: Vec<u32>,
    },
}

impl WindowObs {
    #[inline]
    fn contains_any(&self, b0: i64, b1: i64, codes: &[u32]) -> bool {
        if b0 > b1 {
            return false;
        }
        match self {
            WindowObs::Dense {
                bins,
                n_words,
                bits,
            } => {
                let bi0 = bins.partition_point(|&b| b < b0);
                let bi1 = bi0 + bins[bi0..].partition_point(|&b| b <= b1);
                if bi0 >= bi1 {
                    return false;
                }
                let lo = bi0;
                let hi = bi1 - 1;
                let w0 = lo / 64;
                let w1 = hi / 64;
                let m0 = !0u64 << (lo & 63);
                let m1 = !0u64 >> (63 - (hi & 63));
                for &c in codes {
                    let row = &bits[c as usize * *n_words..(c as usize + 1) * *n_words];
                    let hit = if w0 == w1 {
                        (row[w0] & m0 & m1) != 0
                    } else {
                        (row[w0] & m0) != 0
                            || (row[w1] & m1) != 0
                            || ((w0 + 1)..w1).any(|w| row[w] != 0)
                    };
                    if hit {
                        return true;
                    }
                }
                false
            }
            WindowObs::Sparse {
                bins,
                codes: s_codes,
                off,
                bin_idx,
            } => {
                let bi0 = bins.partition_point(|&b| b < b0);
                let bi1 = bi0 + bins[bi0..].partition_point(|&b| b <= b1);
                if bi0 >= bi1 {
                    return false;
                }
                let lo = bi0 as u32;
                let hi = (bi1 - 1) as u32;
                for &c in codes {
                    if let Ok(idx) = s_codes.binary_search(&c) {
                        let slice = &bin_idx[off[idx] as usize..off[idx + 1] as usize];
                        let p = slice.partition_point(|&b| b < lo);
                        if p < slice.len() && slice[p] <= hi {
                            return true;
                        }
                    }
                }
                false
            }
        }
    }
}

/// Compact per-window observed canonical-trimer index built window-by-window via Rayon
/// `fold`/`reduce`.
struct CompactObsIndex {
    dense_wid: Vec<Option<WindowObs>>,
    sparse_wid: HashMap<u32, WindowObs>,
    total_cells: usize,
    bin_min: i64,
    bin_max: i64,
}

impl CompactObsIndex {
    #[allow(clippy::too_many_arguments)]
    fn build(
        win_spectra: BTreeMap<u32, Vec<usize>>,
        rts: &[f64],
        mz_off: &[usize],
        mz_val: &[f32],
        int_off: &[usize],
        int_val: &[f32],
        alpha: &Alphabet,
        top: usize,
        tol: f64,
        bin: f64,
    ) -> CompactObsIndex {
        let max_wid = win_spectra.keys().next_back().copied().unwrap_or(0) as usize;
        let use_dense_wid = max_wid < DENSE_WID_LIMIT;
        let mut dense_wid: Vec<Option<WindowObs>> = if use_dense_wid && !win_spectra.is_empty() {
            (0..=max_wid).map(|_| None).collect()
        } else {
            Vec::new()
        };
        let mut sparse_wid: HashMap<u32, WindowObs> = HashMap::new();
        let mut total_cells = 0usize;
        let mut bin_min = i64::MAX;
        let mut bin_max = i64::MIN;

        let na = alpha.masses.len();
        let n_codes = na * na * na;

        for (wid, specs) in win_spectra {
            let mut bins: Vec<i64> = specs
                .iter()
                .map(|&s| (rts[s] / bin).floor() as i64)
                .collect();
            bins.sort_unstable();
            bins.dedup();
            if bins.is_empty() {
                continue;
            }
            let n_words = bins.len().div_ceil(64);
            let use_dense = n_codes
                .checked_mul(n_words)
                .and_then(|w| w.checked_mul(8))
                .is_some_and(|bytes| bytes <= DENSE_WIN_BYTES_LIMIT);

            let (win_obs, nonempty) = if use_dense {
                let total_words = n_codes * n_words;
                let bits: Vec<u64> = specs
                    .par_iter()
                    .fold(
                        || (SpectrumTagScratch::default(), vec![0u64; total_words]),
                        |(mut scratch, mut bits), &s| {
                            let b = (rts[s] / bin).floor() as i64;
                            let bi = bins.binary_search(&b).expect("bin present");
                            let word_idx = bi >> 6;
                            let bit = 1u64 << (bi & 63);
                            let mut peaks = std::mem::take(&mut scratch.peaks);
                            let mut mz = std::mem::take(&mut scratch.mz);
                            select_top_mz(
                                &mz_val[mz_off[s]..mz_off[s + 1]],
                                &int_val[int_off[s]..int_off[s + 1]],
                                top,
                                &mut peaks,
                                &mut mz,
                            );
                            spectrum_canon_codes_into(&mz, alpha, tol, &mut scratch, |code| {
                                bits[code as usize * n_words + word_idx] |= bit;
                            });
                            scratch.peaks = peaks;
                            scratch.mz = mz;
                            (scratch, bits)
                        },
                    )
                    .map(|(_, bits)| bits)
                    .reduce(
                        || vec![0u64; total_words],
                        |mut a, b| {
                            for (x, &y) in a.iter_mut().zip(&b) {
                                *x |= y;
                            }
                            a
                        },
                    );
                let mut nonempty = vec![0u64; n_words];
                for row in bits.chunks(n_words) {
                    for (d, &x) in nonempty.iter_mut().zip(row) {
                        *d |= x;
                    }
                }
                (
                    WindowObs::Dense {
                        bins,
                        n_words,
                        bits,
                    },
                    nonempty,
                )
            } else {
                let map: HashMap<u32, Vec<u32>> = specs
                    .par_iter()
                    .fold(
                        || {
                            (
                                SpectrumTagScratch::default(),
                                HashMap::<u32, Vec<u32>>::new(),
                            )
                        },
                        |(mut scratch, mut map), &s| {
                            let b = (rts[s] / bin).floor() as i64;
                            let bi = bins.binary_search(&b).expect("bin present") as u32;
                            let mut peaks = std::mem::take(&mut scratch.peaks);
                            let mut mz = std::mem::take(&mut scratch.mz);
                            select_top_mz(
                                &mz_val[mz_off[s]..mz_off[s + 1]],
                                &int_val[int_off[s]..int_off[s + 1]],
                                top,
                                &mut peaks,
                                &mut mz,
                            );
                            spectrum_canon_codes_into(&mz, alpha, tol, &mut scratch, |code| {
                                let v = map.entry(code).or_default();
                                if v.last() != Some(&bi) {
                                    v.push(bi);
                                }
                            });
                            scratch.peaks = peaks;
                            scratch.mz = mz;
                            (scratch, map)
                        },
                    )
                    .map(|(_, map)| map)
                    .reduce(HashMap::new, |mut a, b| {
                        for (k, v) in b {
                            a.entry(k).or_default().extend(v);
                        }
                        a
                    });
                let mut entries: Vec<(u32, Vec<u32>)> = map.into_iter().collect();
                entries.sort_unstable_by_key(|&(c, _)| c);
                let mut codes = Vec::with_capacity(entries.len());
                let mut off = Vec::with_capacity(entries.len() + 1);
                off.push(0);
                let mut bin_idx = Vec::new();
                let mut nonempty = vec![0u64; n_words];
                for (code, mut bs) in entries {
                    bs.sort_unstable();
                    bs.dedup();
                    for &bi in &bs {
                        let bu = bi as usize;
                        nonempty[bu >> 6] |= 1u64 << (bu & 63);
                    }
                    codes.push(code);
                    bin_idx.extend(bs);
                    off.push(bin_idx.len() as u32);
                }
                (
                    WindowObs::Sparse {
                        bins,
                        codes,
                        off,
                        bin_idx,
                    },
                    nonempty,
                )
            };

            let win_bins = match &win_obs {
                WindowObs::Dense { bins, .. } | WindowObs::Sparse { bins, .. } => bins,
            };
            let mut win_cells = 0usize;
            for (wi, &word) in nonempty.iter().enumerate() {
                let mut x = word;
                while x != 0 {
                    let bi = wi * 64 + x.trailing_zeros() as usize;
                    let b = win_bins[bi];
                    bin_min = bin_min.min(b);
                    bin_max = bin_max.max(b);
                    win_cells += 1;
                    x &= x - 1;
                }
            }
            if win_cells > 0 {
                total_cells += win_cells;
                if use_dense_wid {
                    dense_wid[wid as usize] = Some(win_obs);
                } else {
                    sparse_wid.insert(wid, win_obs);
                }
            }
        }

        CompactObsIndex {
            dense_wid,
            sparse_wid,
            total_cells,
            bin_min,
            bin_max,
        }
    }

    #[inline]
    fn contains_any(&self, wid: u32, b0: i64, b1: i64, codes: &[u32]) -> bool {
        let win = if !self.dense_wid.is_empty() {
            self.dense_wid.get(wid as usize).and_then(Option::as_ref)
        } else {
            self.sparse_wid.get(&wid)
        };
        win.is_some_and(|w| w.contains_any(b0, b1, codes))
    }
}

enum RtRange {
    Unbounded,
    Empty,
    Bounded(i64, i64),
}

enum RtBins {
    Dense32(Vec<(i32, i32)>),
    Sparse32(HashMap<u32, (i32, i32)>),
    Dense64(Vec<(i64, i64)>),
    Sparse64(HashMap<u32, (i64, i64)>),
}

impl RtBins {
    fn new(fits_i32: bool) -> RtBins {
        if fits_i32 {
            RtBins::Dense32(Vec::new())
        } else {
            RtBins::Dense64(Vec::new())
        }
    }

    fn set(&mut self, cid: u32, lo_bin: Option<i64>, hi_bin: Option<i64>, dense_limit: usize) {
        let cu = cid as usize;
        match self {
            RtBins::Dense32(v) => {
                let val = match (lo_bin, hi_bin) {
                    (Some(l), Some(h)) if l <= h => (l as i32, h as i32),
                    (Some(_), Some(_)) => EMPTY_32,
                    _ => UNBOUNDED_32,
                };
                if cu <= dense_limit {
                    if cu >= v.len() {
                        v.resize(cu + 1, UNBOUNDED_32);
                    }
                    v[cu] = val;
                } else {
                    let mut map: HashMap<u32, (i32, i32)> = v
                        .drain(..)
                        .enumerate()
                        .filter(|&(_, x)| x != UNBOUNDED_32)
                        .map(|(i, x)| (i as u32, x))
                        .collect();
                    map.insert(cid, val);
                    *self = RtBins::Sparse32(map);
                }
            }
            RtBins::Sparse32(map) => {
                let val = match (lo_bin, hi_bin) {
                    (Some(l), Some(h)) if l <= h => (l as i32, h as i32),
                    (Some(_), Some(_)) => EMPTY_32,
                    _ => UNBOUNDED_32,
                };
                map.insert(cid, val);
            }
            RtBins::Dense64(v) => {
                let val = match (lo_bin, hi_bin) {
                    (Some(l), Some(h)) if l <= h => (l, h),
                    (Some(_), Some(_)) => EMPTY_64,
                    _ => UNBOUNDED_64,
                };
                if cu <= dense_limit {
                    if cu >= v.len() {
                        v.resize(cu + 1, UNBOUNDED_64);
                    }
                    v[cu] = val;
                } else {
                    let mut map: HashMap<u32, (i64, i64)> = v
                        .drain(..)
                        .enumerate()
                        .filter(|&(_, x)| x != UNBOUNDED_64)
                        .map(|(i, x)| (i as u32, x))
                        .collect();
                    map.insert(cid, val);
                    *self = RtBins::Sparse64(map);
                }
            }
            RtBins::Sparse64(map) => {
                let val = match (lo_bin, hi_bin) {
                    (Some(l), Some(h)) if l <= h => (l, h),
                    (Some(_), Some(_)) => EMPTY_64,
                    _ => UNBOUNDED_64,
                };
                map.insert(cid, val);
            }
        }
    }

    #[inline]
    fn get(&self, cid: u32) -> RtRange {
        match self {
            RtBins::Dense32(v) => match v.get(cid as usize).copied().unwrap_or(UNBOUNDED_32) {
                UNBOUNDED_32 => RtRange::Unbounded,
                EMPTY_32 => RtRange::Empty,
                (l, h) => RtRange::Bounded(l as i64, h as i64),
            },
            RtBins::Sparse32(map) => match map.get(&cid).copied().unwrap_or(UNBOUNDED_32) {
                UNBOUNDED_32 => RtRange::Unbounded,
                EMPTY_32 => RtRange::Empty,
                (l, h) => RtRange::Bounded(l as i64, h as i64),
            },
            RtBins::Dense64(v) => match v.get(cid as usize).copied().unwrap_or(UNBOUNDED_64) {
                UNBOUNDED_64 => RtRange::Unbounded,
                EMPTY_64 => RtRange::Empty,
                (l, h) => RtRange::Bounded(l, h),
            },
            RtBins::Sparse64(map) => match map.get(&cid).copied().unwrap_or(UNBOUNDED_64) {
                UNBOUNDED_64 => RtRange::Unbounded,
                EMPTY_64 => RtRange::Empty,
                (l, h) => RtRange::Bounded(l, h),
            },
        }
    }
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

pub fn run(p: PrescanParams) -> Result<u64> {
    use arrow::array::{Array, Float64Array, StringArray, UInt32Array};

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
    if !alpha.has_anchor() && !alpha.anchor_all {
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

    // ---- observed tag index, window-by-window Rayon fold/reduce ----
    let ms2 = TableFile::open(p.ms2)?;
    crate::spectra::refuse_thinned(&ms2)?;
    let n_spectra = ms2.nrows;
    let wid = ms2.u32("window_id")?;
    let rts = ms2.f64("rt_seconds")?;
    let (mz_off, mz_val) = ms2.list_f32_flat("mz")?;
    let (int_off, int_val) = ms2.list_f32_flat("intensity")?;
    let top = p.cfg.top_peaks;
    let tol = p.cfg.tol_da;

    let mut win_spectra: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for s in 0..n_spectra {
        // A spectrum without a retention time is in no bin (`NaN as i64` is 0).
        if !rts[s].is_finite() || mz_off[s + 1] - mz_off[s] < 4 {
            continue;
        }
        win_spectra.entry(wid[s]).or_default().push(s);
    }
    let obs = CompactObsIndex::build(
        win_spectra,
        &rts,
        &mz_off,
        &mz_val,
        &int_off,
        &int_val,
        &alpha,
        top,
        tol,
        bin,
    );
    let bin_min = obs.bin_min;
    let bin_max = obs.bin_max;
    let index_cells = obs.total_cells;
    // The spectra are read: drop every peak buffer immediately before opening the library.
    drop((ms2, wid, rts, mz_off, mz_val, int_off, int_val));
    info!(
        cells = index_cells,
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
    drop((win, w_id, w_lo, w_hi));

    // ---- library metadata + streaming `run_windows` into pre-binned RT ranges ----
    let lib = TableFile::open(p.library_precursors)?;
    let lib_nrows = lib.nrows;
    let dense_limit = lib_nrows.max(1024).saturating_mul(2);
    let fits_i32 = bin_min <= bin_max && bin_min > i32::MIN as i64 && bin_max <= i32::MAX as i64;
    let slack = p.cfg.rt_slack_s;
    let mut rt_bins = RtBins::new(fits_i32);
    {
        let rw = TableFile::open(p.run_windows)?;
        let reader = rw.batches(Some(&["candidate_id", "rt_lo", "rt_hi"]), 1 << 16)?;
        let schema = reader.schema();
        let ic = schema
            .index_of("candidate_id")
            .map_err(|_| anyhow::anyhow!("{}: missing column 'candidate_id'", p.run_windows))?;
        let ilo = schema
            .index_of("rt_lo")
            .map_err(|_| anyhow::anyhow!("{}: missing column 'rt_lo'", p.run_windows))?;
        let ihi = schema
            .index_of("rt_hi")
            .map_err(|_| anyhow::anyhow!("{}: missing column 'rt_hi'", p.run_windows))?;
        let mut row_offset = 0usize;
        for batch in reader {
            let batch = batch?;
            let c_arr = batch
                .column(ic)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| {
                    anyhow::anyhow!("{}: column 'candidate_id' is not u32", p.run_windows)
                })?;
            require_no_nulls(c_arr, "candidate_id", p.run_windows, row_offset)?;
            let lo_arr = Widened::of(batch.column(ilo), p.run_windows, "rt_lo")?;
            let hi_arr = Widened::of(batch.column(ihi), p.run_windows, "rt_hi")?;
            for k in 0..batch.num_rows() {
                let c = c_arr.value(k);
                let l = lo_arr.get(k);
                let h = hi_arr.get(k);
                if !(l.is_finite() && h.is_finite()) {
                    rt_bins.set(c, None, None, dense_limit);
                } else {
                    let b0 = ((l - slack) / bin).floor() as i64;
                    let b1 = ((h + slack) / bin).floor() as i64;
                    if bin_min > bin_max || b0 > b1 || b1 < bin_min || b0 > bin_max {
                        rt_bins.set(c, Some(1), Some(0), dense_limit);
                    } else {
                        rt_bins.set(c, Some(b0.max(bin_min)), Some(b1.min(bin_max)), dense_limit);
                    }
                }
            }
            row_offset += batch.num_rows();
        }
        drop(rw);
    }

    // ---- stream `library_precursors` in 262K-row batches ----
    let t1 = Instant::now();
    // Candidates screened over the whole gradient because their RT window is unbounded.
    let unbounded = std::sync::atomic::AtomicU64::new(0);
    // Candidates kept unscreened because an anchor sits on a terminal position.
    let terminal = std::sync::atomic::AtomicU64::new(0);
    let mut label_interner = StrInterner::new();
    let mut batch_label_ids: Vec<u32> = Vec::new();
    let mut surv: Vec<(u32, u32)> = Vec::new();
    let reader = lib.batches_dict(
        Some(&["candidate_id", "peptidoform", "precursor_mz", "label"]),
        1 << 18,
        &["label"],
    )?;
    let schema = reader.schema();
    let ic = schema
        .index_of("candidate_id")
        .map_err(|_| anyhow::anyhow!("{}: missing column 'candidate_id'", p.library_precursors))?;
    let ipf = schema
        .index_of("peptidoform")
        .map_err(|_| anyhow::anyhow!("{}: missing column 'peptidoform'", p.library_precursors))?;
    let ipmz = schema
        .index_of("precursor_mz")
        .map_err(|_| anyhow::anyhow!("{}: missing column 'precursor_mz'", p.library_precursors))?;
    let ilbl = schema
        .index_of("label")
        .map_err(|_| anyhow::anyhow!("{}: missing column 'label'", p.library_precursors))?;
    let mut row_offset = 0usize;
    for batch in reader {
        let batch = batch?;
        let batch_len = batch.num_rows();
        let c_arr = batch
            .column(ic)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| {
                anyhow::anyhow!("{}: column 'candidate_id' is not u32", p.library_precursors)
            })?;
        require_no_nulls(c_arr, "candidate_id", p.library_precursors, row_offset)?;
        let pf_arr = batch
            .column(ipf)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| {
                anyhow::anyhow!("{}: column 'peptidoform' is not utf8", p.library_precursors)
            })?;
        require_no_nulls(pf_arr, "peptidoform", p.library_precursors, row_offset)?;
        let pmz_arr = batch
            .column(ipmz)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| {
                anyhow::anyhow!("{}: column 'precursor_mz' is not f64", p.library_precursors)
            })?;
        let pmz_has_nulls = pmz_arr.null_count() > 0;
        let lbl_batch = StrBatch::of(batch.column(ilbl)).ok_or_else(|| {
            anyhow::anyhow!("{}: column 'label' is not utf8", p.library_precursors)
        })?;
        label_interner.begin(&lbl_batch);
        batch_label_ids.clear();
        batch_label_ids.reserve(batch_len);
        for k in 0..batch_len {
            let lid = label_interner.row(&lbl_batch, k).ok_or_else(|| {
                anyhow::anyhow!(
                    "{}: column 'label' has a NULL at row {}",
                    p.library_precursors,
                    row_offset + k
                )
            })?;
            batch_label_ids.push(lid);
        }

        let batch_surv: Vec<(u32, u32)> = (0..batch_len)
            .into_par_iter()
            .map_init(
                || (Vec::<u16>::new(), Vec::<u32>::new()),
                |(idx_buf, tris_buf), k| {
                    // Decoy peptidoforms carry a "DECOY_" prefix that is not part of the sequence.
                    let pf = strip_decoy_prefix(pf_arr.value(k));
                    if !alpha.tokenise_into(pf, idx_buf) {
                        return None;
                    }
                    let cid = c_arr.value(k);
                    if alpha.terminal_anchor_u16(idx_buf) {
                        terminal.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return Some((cid, batch_label_ids[k]));
                    }
                    alpha.anchored_canon_codes_into(idx_buf, tris_buf);
                    if tris_buf.is_empty() {
                        return None;
                    }
                    let (b0, b1) = match rt_bins.get(cid) {
                        RtRange::Unbounded => {
                            unbounded.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            (bin_min, bin_max)
                        }
                        RtRange::Empty => return None,
                        RtRange::Bounded(lo, hi) => (lo, hi),
                    };
                    let m = if pmz_has_nulls && pmz_arr.is_null(k) {
                        f64::NAN
                    } else {
                        pmz_arr.value(k)
                    };
                    let mut found = false;
                    windows.containing(m, |w| {
                        found = obs.contains_any(w, b0, b1, tris_buf);
                        found
                    });
                    found.then_some((cid, batch_label_ids[k]))
                },
            )
            .filter_map(std::convert::identity)
            .collect();
        surv.extend(batch_surv);
        row_offset += batch_len;
    }
    let label_dict = label_interner.into_values();
    drop(batch_label_ids);
    drop((obs, rt_bins, windows, lib));

    // Deterministic output: independent of thread count for byte-comparable reruns.
    surv.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| label_dict[a.1 as usize].cmp(&label_dict[b.1 as usize]))
    });

    let target_id = label_dict
        .iter()
        .position(|s| s == "target")
        .map(|i| i as u32);
    let n_t = surv.iter().filter(|&&(_, l)| target_id == Some(l)).count() as u64;
    let n_d = surv.len() as u64 - n_t;
    let ratio = if n_d > 0 {
        n_t as f64 / n_d as f64
    } else {
        f64::NAN
    };
    let n_unbounded = unbounded.load(std::sync::atomic::Ordering::Relaxed);
    let n_terminal = terminal.load(std::sync::atomic::Ordering::Relaxed);
    info!(
        screened = lib_nrows,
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
            of = lib_nrows,
            "prescan: these candidates have no bounded RT window (no calibration, or no \
             run_windows row) and were screened over the whole gradient, which is the \
             recall-safe reading of the sentinel but a weaker screen"
        );
    }
    if lib_nrows > 0 && surv.is_empty() {
        anyhow::bail!(
            "prescan screened {lib_nrows} candidates and none survived; a search would have no \
             candidates at all. Check that the observed tag index is not empty (spectra, \
             prescan.tol_da, prescan.top_peaks) and that prescan.anchor_mods matches the \
             modifications in this library"
        );
    }
    if surv.len() > 1000 && (n_t == 0 || n_d == 0) {
        anyhow::bail!(
            "prescan survivors are single-label (targets {n_t}, decoys {n_d}); \
             target-decoy exchangeability is destroyed and downstream FDR would be invalid"
        );
    }

    let n_surv = surv.len();
    let written = write_table_chunked_hashed(p.out, n_surv, |r| {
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

    let elapsed = t0.elapsed().as_millis();
    let mut stats: BTreeMap<String, serde_json::Value> = Default::default();
    stats.insert("screened".into(), json!(lib_nrows));
    stats.insert("survivors".into(), json!(n_surv));
    stats.insert("targets".into(), json!(n_t));
    stats.insert("decoys".into(), json!(n_d));
    stats.insert("target_decoy_ratio".into(), json!(ratio));
    stats.insert("index_cells".into(), json!(index_cells));
    stats.insert("terminal_anchor_unscreened".into(), json!(n_terminal));
    ArtifactReport {
        logical_name: artifact::PRESCAN_SURVIVORS.0.to_string(),
        schema_name: artifact::PRESCAN_SURVIVORS.0.to_string(),
        schema_version: artifact::PRESCAN_SURVIVORS.1,
        stage: "prescan".to_string(),
        rows: written.rows,
        content_hash: written.content_hash,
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
    info!(
        out = p.out,
        rows = written.rows,
        elapsed_ms = elapsed,
        "prescan: done"
    );
    Ok(written.rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_io::table::write_table;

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
        let i = a.modded_idx(b'C', "Farnesyl");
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
        let ia = a.plain_idx(b'A') as u32;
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
        let far = anchored.modded_idx(b'C', "Farnesyl");
        let plain: Vec<usize> = b"GASPVTND".iter().map(|&r| anchored.plain_idx(r)).collect();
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

    #[test]
    fn select_nth_top_peaks_matches_full_sort_with_intensity_ties() {
        let mut seed = 0x71E5_0123u64;
        let mut next = |m: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };
        let mut peaks_buf = Vec::new();
        let mut got_mz = Vec::new();
        for round in 0..20 {
            let n = 40 + (round % 5) * 30;
            let mut mz_raw: Vec<f32> = Vec::with_capacity(n);
            let mut int_raw: Vec<f32> = Vec::with_capacity(n);
            for k in 0..n {
                mz_raw.push(150.0 + next(1000) as f32 * 0.25);
                let iv = match k % 11 {
                    0 => f32::NAN,
                    1 => 0.0,
                    2 => -0.0,
                    3..=7 => 42.0, // heavy ties across the cut boundary
                    _ => next(100) as f32,
                };
                int_raw.push(iv);
            }
            for &top in &[0usize, 1, 10, 25, n / 2, n - 1, n, n + 10] {
                let mut ref_peaks: Vec<(f64, f32)> = mz_raw
                    .iter()
                    .zip(&int_raw)
                    .map(|(&m, &i)| (m as f64, i))
                    .collect();
                if top > 0 && ref_peaks.len() > top {
                    ref_peaks.sort_unstable_by(|a, b| {
                        crate::stats::cmp_desc_nan_last_f32(a.1, b.1).then(a.0.total_cmp(&b.0))
                    });
                    ref_peaks.truncate(top);
                }
                ref_peaks.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let want: Vec<u64> = ref_peaks.iter().map(|&(m, _)| m.to_bits()).collect();
                select_top_mz(&mz_raw, &int_raw, top, &mut peaks_buf, &mut got_mz);
                let got: Vec<u64> = got_mz.iter().map(|&m| m.to_bits()).collect();
                assert_eq!(got, want, "round={round} top={top}");
            }
        }
    }

    #[test]
    fn prescan_compact_index_and_streaming_match_naive_reference() {
        use std::collections::HashSet;

        let dir =
            std::env::temp_dir().join(format!("mumdia_prescan_parity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = |n: &str| dir.join(n).to_string_lossy().into_owned();

        let naive_trimers = |mz: &[f64], alpha: &Alphabet, tol: f64| -> HashSet<Tri> {
            let n = mz.len();
            let mut succ: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
            for (r, &rm) in alpha.masses.iter().enumerate() {
                let mut j0 = 0usize;
                for i in 0..n {
                    let lo = mz[i] + rm - tol;
                    let hi = mz[i] + rm + tol;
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
        };

        let mut seed = 0x5CA1_EAB1u64;
        let mut next = |m: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };

        let pcfg = PrescanConfig {
            mods: vec!["C:Carbamidomethyl".into(), "M:Oxidation".into()],
            anchor_mods: vec!["C:Farnesyl".into()],
            rt_bin_s: 20.0,
            rt_slack_s: 10.0,
            tol_da: 0.005,
            top_peaks: 150,
            ..Default::default()
        };
        let alpha = Alphabet::build(&pcfg).unwrap();

        let win_ids = vec![0u32, 1u32];
        let win_lo = vec![400.0, 580.0];
        let win_hi = vec![600.0, 800.0];
        write_table(
            &path("windows.parquet"),
            vec![
                Col::U32("window_id".into(), win_ids.clone()),
                Col::F64("lower".into(), win_lo.clone()),
                Col::F64("upper".into(), win_hi.clone()),
            ],
        )
        .unwrap();

        let planted_pfs = [
            "GAAAC[Farnesyl]AAK",
            "GAAAM[Oxidation]C[Farnesyl]GK",
            "GSDVC[Farnesyl]LPK",
        ];
        let mut s_wid = Vec::new();
        let mut s_rt = Vec::new();
        let mut s_mz = Vec::new();
        let mut s_int = Vec::new();
        // Mix negative RT, wide RT, window 0 and window 1, and > 150 peaks with ties.
        for s in 0..16usize {
            let w = (s % 2) as u32;
            let rt = match s {
                0 => -100.0,
                1 => 4000.0,
                _ => (s as f64 - 2.0) * 150.0,
            };
            let mut peaks: Vec<(f32, f32)> = (0..170)
                .map(|k| {
                    let iv = if k % 5 == 0 {
                        10.0
                    } else {
                        1.0 + next(20) as f32
                    };
                    ((180.0 + next(120_000) as f64 / 100.0) as f32, iv)
                })
                .collect();
            if s < 6 {
                let idx = alpha.tokenise(planted_pfs[s % planted_pfs.len()]).unwrap();
                let mut m = 250.0;
                for &st in &idx[1..idx.len() - 1] {
                    peaks.push((m as f32, 1000.0));
                    m += alpha.masses[st];
                }
                peaks.push((m as f32, 1000.0));
            }
            s_wid.push(w);
            s_rt.push(rt);
            s_mz.push(peaks.iter().map(|&(m, _)| m).collect());
            s_int.push(peaks.iter().map(|&(_, iv)| iv).collect());
        }
        write_table(
            &path("ms2.parquet"),
            vec![
                Col::U32("window_id".into(), s_wid.clone()),
                Col::F64("rt_seconds".into(), s_rt.clone()),
                Col::ListF32("mz".into(), s_mz.clone()),
                Col::ListF32("intensity".into(), s_int.clone()),
            ],
        )
        .unwrap();

        // Candidates cover modified, unmodified, terminal anchor, decoy, unbounded, empty overlap,
        // and sparse candidate_id (10_000_000).
        let lib_cids = vec![0u32, 1, 2, 3, 4, 5, 6, 7, 10_000_000];
        let lib_pfs = vec![
            "GAAAC[Farnesyl]AAK",
            "DECOY_GAAAC[Farnesyl]AAK",
            "GAAAM[Oxidation]C[Farnesyl]GK",
            "C[Farnesyl]GGGGK",
            "DECOY_GGGGC[Farnesyl]K",
            "GAAAC[Carbamidomethyl]AAK",
            "GGGC[Farnesyl]GGGK",
            "GSDVC[Farnesyl]LPK",
            "GAAAC[Farnesyl]AAK",
        ];
        let lib_pmz = vec![
            450.0, 450.0, 590.0, 500.0, 500.0, 500.0, 450.0, 700.0, 450.0,
        ];
        let lib_lbl = vec![
            "target", "decoy", "target", "target", "decoy", "target", "decoy", "target", "target",
        ];
        write_table(
            &path("lib.parquet"),
            vec![
                Col::U32("candidate_id".into(), lib_cids.clone()),
                Col::Str(
                    "peptidoform".into(),
                    lib_pfs.iter().map(|s| s.to_string()).collect(),
                ),
                Col::F64("precursor_mz".into(), lib_pmz.clone()),
                Col::Str(
                    "label".into(),
                    lib_lbl.iter().map(|s| s.to_string()).collect(),
                ),
            ],
        )
        .unwrap();

        write_table(
            &path("rw.parquet"),
            vec![
                Col::U32("candidate_id".into(), vec![0, 1, 2, 6, 7, 10_000_000]),
                Col::F64(
                    "rt_lo".into(),
                    vec![-105.0, f64::NEG_INFINITY, 0.0, 9000.0, 50.0, -105.0],
                ),
                Col::F64(
                    "rt_hi".into(),
                    vec![-95.0, f64::INFINITY, 200.0, 9100.0, 100.0, -95.0],
                ),
            ],
        )
        .unwrap();

        for &top_peaks in &[150usize, 0usize] {
            let cfg_run = PrescanConfig {
                top_peaks,
                ..pcfg.clone()
            };
            let out = path(&format!("surv_{top_peaks}.parquet"));
            let rows = run(PrescanParams {
                ms2: &path("ms2.parquet"),
                isolation_windows: &path("windows.parquet"),
                library_precursors: &path("lib.parquet"),
                run_windows: &path("rw.parquet"),
                out: &out,
                cfg: &cfg_run,
                config_hash: "h",
            })
            .unwrap();

            // Naive reference.
            let mut naive_obs: HashMap<(u32, i64), HashSet<Tri>> = HashMap::new();
            for s in 0..s_wid.len() {
                if !s_rt[s].is_finite() || s_mz[s].len() < 4 {
                    continue;
                }
                let mut p: Vec<(f64, f32)> = s_mz[s]
                    .iter()
                    .zip(&s_int[s])
                    .map(|(&m, &iv)| (m as f64, iv))
                    .collect();
                if top_peaks > 0 && p.len() > top_peaks {
                    p.sort_unstable_by(|a, b| {
                        crate::stats::cmp_desc_nan_last_f32(a.1, b.1).then(a.0.total_cmp(&b.0))
                    });
                    p.truncate(top_peaks);
                }
                p.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mz: Vec<f64> = p.into_iter().map(|(m, _)| m).collect();
                let tri = naive_trimers(&mz, &alpha, cfg_run.tol_da);
                if !tri.is_empty() {
                    let b = (s_rt[s] / cfg_run.rt_bin_s).floor() as i64;
                    naive_obs.entry((s_wid[s], b)).or_default().extend(tri);
                }
            }
            let (bmin, bmax) = naive_obs
                .keys()
                .fold((i64::MAX, i64::MIN), |(lo, hi), &(_, b)| {
                    (lo.min(b), hi.max(b))
                });
            let rw_map: HashMap<u32, (f64, f64)> = [
                (0, (-105.0, -95.0)),
                (1, (f64::NEG_INFINITY, f64::INFINITY)),
                (2, (0.0, 200.0)),
                (6, (9000.0, 9100.0)),
                (7, (50.0, 100.0)),
                (10_000_000, (-105.0, -95.0)),
            ]
            .into_iter()
            .collect();
            let mut want: Vec<(u32, &str)> = Vec::new();
            let mut want_term = 0u64;
            for i in 0..lib_cids.len() {
                let pf = strip_decoy_prefix(lib_pfs[i]);
                let Some(idx) = alpha.tokenise(pf) else {
                    continue;
                };
                if alpha.terminal_anchor(&idx) {
                    want_term += 1;
                    want.push((lib_cids[i], lib_lbl[i]));
                    continue;
                }
                let tris = alpha.anchored_tris(&idx);
                if tris.is_empty() {
                    continue;
                }
                let (lo, hi) = rw_map
                    .get(&lib_cids[i])
                    .copied()
                    .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
                let (b0, b1) = if lo.is_finite() && hi.is_finite() {
                    (
                        ((lo - cfg_run.rt_slack_s) / cfg_run.rt_bin_s).floor() as i64,
                        ((hi + cfg_run.rt_slack_s) / cfg_run.rt_bin_s).floor() as i64,
                    )
                } else {
                    (bmin, bmax)
                };
                let hit = (0..win_ids.len()).any(|w| {
                    win_lo[w] <= lib_pmz[i]
                        && lib_pmz[i] < win_hi[w]
                        && (b0..=b1).any(|b| {
                            naive_obs
                                .get(&(win_ids[w], b))
                                .is_some_and(|o| tris.iter().any(|t| o.contains(t)))
                        })
                });
                if hit {
                    want.push((lib_cids[i], lib_lbl[i]));
                }
            }
            want.sort_unstable();
            let tf = TableFile::open(&out).unwrap();
            let got: Vec<(u32, String)> = tf
                .u32("candidate_id")
                .unwrap()
                .into_iter()
                .zip(tf.str("label").unwrap())
                .collect();
            let want_owned: Vec<(u32, String)> =
                want.into_iter().map(|(c, l)| (c, l.to_string())).collect();
            assert_eq!(rows as usize, want_owned.len());
            assert_eq!(got, want_owned, "top_peaks={top_peaks}");
            let rep: serde_json::Value =
                mumdia_io::json::read_json(&format!("{out}.report.json")).unwrap();
            assert_eq!(rep["stats"]["index_cells"], naive_obs.len());
            assert_eq!(rep["stats"]["terminal_anchor_unscreened"], want_term);
            assert_eq!(
                rep["content_hash"].as_str().unwrap(),
                mumdia_io::hash::blake3_file(&out).unwrap()
            );
        }

        // Verify >64-state multi-word path of `spectrum_canon_codes_into`.
        let big = Alphabet {
            anchor_all: true,
            masses: (0..70).map(|i| 50.0 + i as f64 * 1.5).collect(),
            plain_lut: [u16::MAX; 256],
            modded_by_aa: std::array::from_fn(|_| Vec::new()),
            anchor_mask: 0,
            anchor_vec: Vec::new(),
        };
        let mut mz = vec![
            100.0,
            100.0 + big.masses[0],
            100.0 + big.masses[0] + big.masses[65],
            100.0 + big.masses[0] + big.masses[65] + big.masses[69],
        ];
        mz.sort_by(f64::total_cmp);
        let got_big = spectrum_trimers(&mz, &big, 0.005);
        assert_eq!(got_big, naive_trimers(&mz, &big, 0.005));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
