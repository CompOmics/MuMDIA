//! Database-free sequence tags for the tag prefilter.
//!
//! Inputs are the spectra and the residue-state alphabet only: no library sequence, FASTA
//! peptide or identification proposes, ranks or prunes a tag. A tag is a path of peaks in one
//! spectrum whose successive neutral mass differences match residue states within
//! `edge_tol_da` (0.005 Da neutral, so `0.005 / z` in m/z at fragment charge `z`). Every
//! permitted edge is allocated exactly (`Graph`, compressed sparse rows): there is no peak,
//! degree or path-count cap, and every alternative assignment of a peak pair is kept.
//!
//! A trimer is three residue differences over four peaks. Per spectrum the discovery keeps each
//! reversal-canonical trimer and fragment charge once; repeated occurrences are never counted
//! as independent evidence.

use anyhow::Result;
use mumdia_core::config::{Config, ResidueMod, UnknownModPolicy};
use mumdia_core::constants::residue_mass;
use mumdia_core::mass::{parse_peptidoform_into, unimod_mass, ParsedPeptidoform};

/// Mass agreement used to map a peptidoform's per-residue delta onto an alphabet state.
const STATE_MASS_TOL: f64 = 1e-3;

/// Residue states the tags are written in: the 20 standard residues with I and L merged, each
/// fixed modification replacing its residue's plain state, each variable modification an extra
/// state.
#[derive(Clone, Debug)]
pub struct Alphabet {
    pub masses: Vec<f64>,
    pub names: Vec<String>,
    /// O(1) lookup for unmodified residues (`|delta| < STATE_MASS_TOL`); `u16::MAX` = absent.
    plain_lut: [u16; 256],
    /// Per uppercase ASCII residue letter (`r - b'A'`), its `(delta, state)` entries.
    by_residue: [Vec<(f64, u16)>; 26],
}

impl Alphabet {
    /// From the chemistry configuration (`peptidoforms.fixed_mods` / `variable_mods`) plus
    /// `prescreen.tags.extra_mods` (`RESIDUE:Name`). Only residue rules become states, read as
    /// the digest reads them: a terminal rule (residue `*`) is no state, because `tokenise`
    /// already breaks the modified end residue, and under `unknown_modification = skip` an
    /// unknown name is dropped.
    pub fn from_config(cfg: &Config) -> Result<Alphabet> {
        let p = &cfg.peptidoforms;
        let residue_rule = |m: &&ResidueMod| {
            m.position.is_anywhere()
                && (p.unknown_modification == UnknownModPolicy::Error
                    || unimod_mass(&m.name).is_some())
        };
        let fixed: Vec<(u8, String)> = p
            .fixed_mods
            .iter()
            .filter(residue_rule)
            .map(|m| (m.residue as u8, m.name.clone()))
            .collect();
        let mut variable: Vec<(u8, String)> = p
            .variable_mods
            .iter()
            .filter(residue_rule)
            .map(|m| (m.residue as u8, m.name.clone()))
            .collect();
        for s in &cfg.prescreen.tags.extra_mods {
            let (r, n) = s.split_once(':').ok_or_else(|| {
                anyhow::anyhow!("prescreen.tags.extra_mods entry '{s}' must be RESIDUE:Name")
            })?;
            let residue = super::single_residue(r).ok_or_else(|| {
                anyhow::anyhow!(
                    "prescreen.tags.extra_mods entry '{s}': '{r}' is not one residue letter \
                     (RESIDUE:Name, e.g. C:Farnesyl)"
                )
            })?;
            variable.push((residue, n.to_string()));
        }
        Alphabet::build(&fixed, &variable)
    }

    pub fn build(fixed: &[(u8, String)], variable: &[(u8, String)]) -> Result<Alphabet> {
        const PLAIN: &[u8] = b"GASPVTCLNDQKEMHFRYW";
        let delta = |name: &str| {
            unimod_mass(name).ok_or_else(|| {
                anyhow::anyhow!("prescreen tag alphabet: unknown modification '{name}'")
            })
        };
        let mut a = Alphabet {
            masses: Vec::new(),
            names: Vec::new(),
            plain_lut: [u16::MAX; 256],
            by_residue: std::array::from_fn(|_| Vec::new()),
        };
        // `(residue, delta, state)`; used during build and indexed into `plain_lut`/`by_residue`.
        let mut states: Vec<(u8, f64, u16)> = Vec::new();
        // The plain (or fixed) state of residue `r`: its delta and its name.
        let plain_of = |r: u8| -> Result<(f64, String)> {
            Ok(
                match fixed.iter().find(|(fr, _)| fr.to_ascii_uppercase() == r) {
                    Some((_, n)) => (delta(n)?, format!("{}[{n}]", r as char)),
                    None => (0.0, (r as char).to_string()),
                },
            )
        };
        for &r in PLAIN {
            let base = residue_mass(r).expect("standard residue");
            let (d, name) = plain_of(r)?;
            let s = a.masses.len() as u16;
            a.masses.push(base + d);
            a.names.push(name);
            states.push((r, d, s));
            if r == b'L' {
                // I is L to a mass difference only while the two carry the same fixed
                // delta. A fixed modification on one of them alone separates them, and I
                // then has a state of its own (a rule on I used to be dropped, and one on L
                // alone left a plain I without any state).
                let (di, name_i) = plain_of(b'I')?;
                if (di - d).abs() < STATE_MASS_TOL {
                    states.push((b'I', d, s));
                } else {
                    let si = a.masses.len() as u16;
                    a.masses.push(base + di);
                    a.names.push(name_i);
                    states.push((b'I', di, si));
                }
            }
        }
        for (r, n) in variable {
            let r = r.to_ascii_uppercase();
            let plain = states
                .iter()
                .find(|(x, _, _)| *x == r)
                .map(|&(_, d, s)| (d, s))
                .ok_or_else(|| {
                    anyhow::anyhow!("prescreen tag alphabet: no residue '{}'", r as char)
                })?;
            let d = plain.0 + delta(n)?;
            if states
                .iter()
                .any(|&(x, y, _)| x == r && (y - d).abs() < STATE_MASS_TOL)
            {
                continue;
            }
            let s = a.masses.len() as u16;
            a.masses
                .push(residue_mass(r).expect("standard residue") + d);
            a.names.push(format!("{}[{n}]", r as char));
            states.push((r, d, s));
            // The other of I and L reads the same state while their plain states are one
            // (a rule on L always did this for I; a rule on I now does it for L).
            let twin = match r {
                b'L' => Some(b'I'),
                b'I' => Some(b'L'),
                _ => None,
            };
            if let Some(t) = twin {
                let shares_plain = states.iter().any(|&(x, _, ps)| x == t && ps == plain.1);
                let has = states
                    .iter()
                    .any(|&(x, y, _)| x == t && (y - d).abs() < STATE_MASS_TOL);
                if shares_plain && !has {
                    states.push((t, d, s));
                }
            }
        }
        for &(r, d, s) in &states {
            if d.abs() < STATE_MASS_TOL && a.plain_lut[r as usize] == u16::MAX {
                a.plain_lut[r as usize] = s;
            }
            if r.is_ascii_uppercase() {
                a.by_residue[(r - b'A') as usize].push((d, s));
            }
        }
        Ok(a)
    }

    pub fn n(&self) -> u32 {
        self.masses.len() as u32
    }

    /// The state of residue `r` carrying total delta `d`, if the alphabet has one.
    #[inline]
    pub fn state(&self, r: u8, d: f64) -> Option<u16> {
        if d == 0.0 {
            let s = self.plain_lut[r as usize];
            return (s != u16::MAX).then_some(s);
        }
        if !r.is_ascii_uppercase() {
            return None;
        }
        self.by_residue[(r - b'A') as usize]
            .iter()
            .find(|&&(y, _)| (y - d).abs() < STATE_MASS_TOL)
            .map(|&(_, s)| s)
    }

    /// Tokenise `pf` into caller-owned reusable `parsed` and `out` buffers. Returns `false`
    /// when `pf` cannot be parsed (in which case `out` must not be read).
    pub fn tokenise_into(
        &self,
        pf: &str,
        parsed: &mut ParsedPeptidoform,
        out: &mut Vec<Option<u16>>,
    ) -> bool {
        if parse_peptidoform_into(pf, parsed).is_err() {
            return false;
        }
        let l = parsed.residues.len();
        out.clear();
        out.reserve(l);
        for (&r, &d) in parsed.residues.iter().zip(&parsed.mods) {
            out.push(self.state(r, d));
        }
        if parsed.n_term_mod != 0.0 && l > 0 {
            out[0] = None;
        }
        if parsed.c_term_mod != 0.0 && l > 0 {
            out[l - 1] = None;
        }
        true
    }

    /// A peptidoform as states, `None` at a position the alphabet cannot express (an
    /// unconfigured modification, or a terminal modification on that end residue). Such
    /// positions break the trimers covering them; they never get a substitute state.
    pub fn tokenise(&self, pf: &str) -> Option<Vec<Option<u16>>> {
        let mut parsed = ParsedPeptidoform::default();
        let mut out = Vec::new();
        self.tokenise_into(pf, &mut parsed, &mut out).then_some(out)
    }

    /// Reversal-canonical trimer code `min(abc, cba)` in base `n`.
    #[inline]
    pub fn canonical(&self, a: u16, b: u16, c: u16) -> u32 {
        let n = self.n();
        let f = (a as u32 * n + b as u32) * n + c as u32;
        let r = (c as u32 * n + b as u32) * n + a as u32;
        f.min(r)
    }

    /// Full key: trimer code and fragment charge (at least 1; a charge below it is read as 1
    /// rather than wrapping the key).
    #[inline]
    pub fn key(&self, code: u32, z: i32) -> u32 {
        code + self.n() * self.n() * self.n() * (z.max(1) as u32 - 1)
    }
}

/// Reusable workspace for [`Graph::build_into`].
#[derive(Default)]
pub struct GraphScratch {
    pub off: Vec<usize>,
    pub target: Vec<u32>,
    pub label: Vec<u32>,
    steps: Vec<(f64, f64, u32)>,
    cursors: Vec<usize>,
}

impl GraphScratch {
    #[inline]
    pub fn edges(&self, i: usize) -> std::ops::Range<usize> {
        self.off[i]..self.off[i + 1]
    }
}

/// Peak graph for one fragment charge: edge `i -> j` labelled with a residue state when
/// `mz[j] - mz[i]` lies within the state's mass +/- tol over z.
pub struct Graph {
    pub off: Vec<usize>,
    pub target: Vec<u32>,
    /// The edge's residue state.
    pub label: Vec<u32>,
}

impl Graph {
    /// Build the peak graph into reusable `scratch` buffers using monotonic per-state cursors.
    /// `mz` ascending. No edge at a charge below 1, which has no m/z spacing.
    pub fn build_into(mz: &[f64], z: i32, tol: f64, alpha: &Alphabet, scratch: &mut GraphScratch) {
        let n = mz.len();
        scratch.off.clear();
        scratch.off.resize(n + 1, 0);
        scratch.target.clear();
        scratch.label.clear();
        if z < 1 {
            return;
        }
        let zf = z as f64;
        scratch.steps.clear();
        scratch.steps.reserve(alpha.masses.len());
        for (s, &m) in alpha.masses.iter().enumerate() {
            scratch
                .steps
                .push(((m - tol) / zf, (m + tol) / zf, s as u32));
        }
        scratch.cursors.clear();
        scratch.cursors.resize(scratch.steps.len(), 0);
        for (i, &mi) in mz.iter().enumerate() {
            for (si, &(dlo, dhi, lab)) in scratch.steps.iter().enumerate() {
                let lo = mi + dlo;
                let hi = mi + dhi;
                let mut j = scratch.cursors[si];
                while j < n && mz[j] < lo {
                    j += 1;
                }
                scratch.cursors[si] = j;
                while j < n && mz[j] <= hi {
                    scratch.target.push(j as u32);
                    scratch.label.push(lab);
                    j += 1;
                }
            }
            scratch.off[i + 1] = scratch.target.len();
        }
    }

    /// Exact peak graph for one fragment charge. `mz` ascending. No edge at a charge below 1,
    /// which has no m/z spacing.
    pub fn build(mz: &[f64], z: i32, tol: f64, alpha: &Alphabet) -> Graph {
        let mut s = GraphScratch::default();
        Self::build_into(mz, z, tol, alpha, &mut s);
        Graph {
            off: s.off,
            target: s.target,
            label: s.label,
        }
    }

    pub fn edges(&self, i: usize) -> std::ops::Range<usize> {
        self.off[i]..self.off[i + 1]
    }
}

/// Reusable workspace for O(|E|) meet-in-the-middle tag discovery.
#[derive(Default)]
pub struct DiscoverScratch {
    graph: GraphScratch,
    in_deg: Vec<u64>,
    out_deg: Vec<u64>,
    in_mask: Vec<u64>,
    out_mask: Vec<u64>,
    tri_mask: Vec<u64>,
    canon_mask: Vec<u64>,
    in_mask_w: Vec<u64>,
    out_mask_w: Vec<u64>,
    tri_mask_w: Vec<u64>,
    canon_mask_w: Vec<u64>,
}

/// One spectrum's tags: the keys ascending without repeats, and the number of paths walked.
pub struct SpectrumTags {
    pub keys: Vec<u32>,
    pub paths: u64,
}

/// Discover every unique reversal-canonical trimer key at fragment charge `z` using the exact
/// O(|E|) meet-in-the-middle identity over middle edges `f = (j -> k, lb)`. Calls `emit` in
/// strictly ascending key order with zero repeats, and returns the exact number of 3-edge walks.
fn discover_charge(
    mz: &[f64],
    alpha: &Alphabet,
    tol: f64,
    z: i32,
    s: &mut DiscoverScratch,
    mut emit: impl FnMut(u32),
) -> u64 {
    let na = alpha.masses.len();
    let n = mz.len();
    if na == 0 || n == 0 || z < 1 {
        return 0;
    }
    Graph::build_into(mz, z, tol, alpha, &mut s.graph);
    let g = &s.graph;
    let n3 = (na as u32) * (na as u32) * (na as u32);
    let base = n3 * (z as u32 - 1);

    s.in_deg.clear();
    s.in_deg.resize(n, 0);
    s.out_deg.clear();
    s.out_deg.resize(n, 0);

    let mut paths = 0u64;
    if na <= 64 {
        s.in_mask.clear();
        s.in_mask.resize(n, 0);
        s.out_mask.clear();
        s.out_mask.resize(n, 0);
        for i in 0..n {
            let e_range = g.edges(i);
            s.out_deg[i] = e_range.len() as u64;
            let mut om = 0u64;
            for e in e_range {
                let j = g.target[e] as usize;
                let bit = 1u64 << (g.label[e] as usize);
                s.in_deg[j] += 1;
                s.in_mask[j] |= bit;
                om |= bit;
            }
            s.out_mask[i] = om;
        }
        s.tri_mask.clear();
        s.tri_mask.resize(na * na, 0);
        for j in 0..n {
            let id = s.in_deg[j];
            if id == 0 {
                continue;
            }
            let im = s.in_mask[j];
            for f in g.edges(j) {
                let k = g.target[f] as usize;
                let od = s.out_deg[k];
                if od == 0 {
                    continue;
                }
                paths += id * od;
                let lb = g.label[f] as usize;
                let om = s.out_mask[k];
                let mut x = im;
                while x != 0 {
                    let la = x.trailing_zeros() as usize;
                    s.tri_mask[la * na + lb] |= om;
                    x &= x - 1;
                }
            }
        }
        s.canon_mask.clear();
        s.canon_mask.resize(na * na, 0);
        for la in 0..na {
            for lb in 0..na {
                let mut om = s.tri_mask[la * na + lb];
                while om != 0 {
                    let lc = om.trailing_zeros() as usize;
                    let (a, c) = if la <= lc { (la, lc) } else { (lc, la) };
                    s.canon_mask[a * na + lb] |= 1u64 << c;
                    om &= om - 1;
                }
            }
        }
        for a in 0..na {
            for lb in 0..na {
                let mut cm = s.canon_mask[a * na + lb];
                if cm == 0 {
                    continue;
                }
                let prefix = (a * na + lb) * na;
                while cm != 0 {
                    let c = cm.trailing_zeros() as usize;
                    emit(base + (prefix + c) as u32);
                    cm &= cm - 1;
                }
            }
        }
    } else {
        let words = na.div_ceil(64);
        s.in_mask_w.clear();
        s.in_mask_w.resize(n * words, 0);
        s.out_mask_w.clear();
        s.out_mask_w.resize(n * words, 0);
        for i in 0..n {
            let e_range = g.edges(i);
            s.out_deg[i] = e_range.len() as u64;
            let o_base = i * words;
            for e in e_range {
                let j = g.target[e] as usize;
                let lab = g.label[e] as usize;
                let w = lab >> 6;
                let bit = 1u64 << (lab & 63);
                s.in_deg[j] += 1;
                s.in_mask_w[j * words + w] |= bit;
                s.out_mask_w[o_base + w] |= bit;
            }
        }
        s.tri_mask_w.clear();
        s.tri_mask_w.resize(na * na * words, 0);
        for j in 0..n {
            let id = s.in_deg[j];
            if id == 0 {
                continue;
            }
            let im_base = j * words;
            for f in g.edges(j) {
                let k = g.target[f] as usize;
                let od = s.out_deg[k];
                if od == 0 {
                    continue;
                }
                paths += id * od;
                let lb = g.label[f] as usize;
                let om_base = k * words;
                for wi in 0..words {
                    let mut x = s.in_mask_w[im_base + wi];
                    while x != 0 {
                        let la = wi * 64 + x.trailing_zeros() as usize;
                        let tri_base = (la * na + lb) * words;
                        for wj in 0..words {
                            s.tri_mask_w[tri_base + wj] |= s.out_mask_w[om_base + wj];
                        }
                        x &= x - 1;
                    }
                }
            }
        }
        s.canon_mask_w.clear();
        s.canon_mask_w.resize(na * na * words, 0);
        for la in 0..na {
            for lb in 0..na {
                let tri_base = (la * na + lb) * words;
                for wj in 0..words {
                    let mut ow = s.tri_mask_w[tri_base + wj];
                    while ow != 0 {
                        let lc = wj * 64 + ow.trailing_zeros() as usize;
                        let (a, c) = if la <= lc { (la, lc) } else { (lc, la) };
                        s.canon_mask_w[(a * na + lb) * words + (c >> 6)] |= 1u64 << (c & 63);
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
                    let mut cw = s.canon_mask_w[c_base + wj];
                    while cw != 0 {
                        let c = wj * 64 + cw.trailing_zeros() as usize;
                        emit(base + (prefix + c) as u32);
                        cw &= cw - 1;
                    }
                }
            }
        }
    }
    paths
}

/// Discover every tag path of one spectrum at fragment charges `1..=max_charge`, reusing
/// `scratch` allocations.
pub fn discover_with_scratch(
    mz: &[f64],
    alpha: &Alphabet,
    tol: f64,
    max_charge: i32,
    scratch: &mut DiscoverScratch,
) -> SpectrumTags {
    let mut keys: Vec<u32> = Vec::new();
    let mut paths = 0u64;
    for z in 1..=max_charge {
        paths += discover_charge(mz, alpha, tol, z, scratch, |k| keys.push(k));
    }
    SpectrumTags { keys, paths }
}

/// Discover every tag key of one spectrum directly into `out_bits`, returning
/// `(paths, unique_key_count)` without allocating a per-spectrum key vector.
/// Caller guarantees `out_bits.len() >= (alpha.n()^3 * max_charge).div_ceil(64)`.
pub fn discover_into_bitset(
    mz: &[f64],
    alpha: &Alphabet,
    tol: f64,
    max_charge: i32,
    scratch: &mut DiscoverScratch,
    out_bits: &mut [u64],
) -> (u64, u64) {
    let mut paths = 0u64;
    let mut unique_keys = 0u64;
    for z in 1..=max_charge {
        paths += discover_charge(mz, alpha, tol, z, scratch, |k| {
            let ku = k as usize;
            out_bits[ku >> 6] |= 1u64 << (ku & 63);
            unique_keys += 1;
        });
    }
    (paths, unique_keys)
}

/// Every tag path of one spectrum at fragment charges `1..=max_charge`.
pub fn discover(mz: &[f64], alpha: &Alphabet, tol: f64, max_charge: i32) -> SpectrumTags {
    let mut scratch = DiscoverScratch::default();
    discover_with_scratch(mz, alpha, tol, max_charge, &mut scratch)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alpha() -> Alphabet {
        Alphabet::build(
            &[(b'C', "Carbamidomethyl".into())],
            &[(b'M', "Oxidation".into())],
        )
        .unwrap()
    }

    fn st(a: &Alphabet, r: u8) -> u16 {
        a.state(r, if r == b'C' { 57.021_463_735 } else { 0.0 })
            .unwrap()
    }

    #[test]
    fn the_alphabet_merges_i_and_l_and_follows_the_chemistry_config() {
        let a = alpha();
        assert_eq!(a.n(), 20, "19 plain states (I = L) + oxidised M");
        assert_eq!(a.state(b'I', 0.0), a.state(b'L', 0.0));
        assert!(a.state(b'C', 0.0).is_none(), "fixed CAM replaces plain C");
        assert!(a.state(b'M', 15.994_914_62).is_some());
        // An unconfigured modification is unexpressible, never substituted.
        let t = a.tokenise("PEPS[Phospho]TIDEK").unwrap();
        assert_eq!(t.iter().filter(|s| s.is_none()).count(), 1);
        let t = a.tokenise("[Acetyl]-PEPTIDEK").unwrap();
        assert!(
            t[0].is_none(),
            "terminal modification breaks its end residue"
        );
    }

    /// A terminal rule, and an unknown name under `unknown_modification = skip`, leave the
    /// alphabet as the residue rules make it (a terminal rule used to stop the tag prefilter).
    #[test]
    fn terminal_and_skipped_rules_leave_the_alphabet_unchanged() {
        use mumdia_core::config::ModPosition;
        let mut c = Config::default();
        let base = Alphabet::from_config(&c).unwrap().n();
        c.peptidoforms.variable_mods.push(ResidueMod {
            residue: '*',
            name: "Acetyl".into(),
            position: ModPosition::ProteinNTerm,
        });
        c.peptidoforms.unknown_modification = UnknownModPolicy::Skip;
        c.peptidoforms.variable_mods.push(ResidueMod {
            residue: 'K',
            name: "NoSuchModification".into(),
            position: ModPosition::Anywhere,
        });
        assert_eq!((base, Alphabet::from_config(&c).unwrap().n()), (20, 20));
    }

    #[test]
    fn canonical_codes_are_reversal_invariant_and_keys_keep_the_charge() {
        let a = alpha();
        let (g, s, p) = (st(&a, b'G'), st(&a, b'S'), st(&a, b'P'));
        assert_eq!(a.canonical(g, s, p), a.canonical(p, s, g));
        let code = a.canonical(g, s, p);
        assert_ne!(a.key(code, 1), a.key(code, 2));
        // A charge below 1 neither wraps the key nor builds an edge.
        assert_eq!(a.key(code, 0), a.key(code, 1));
        assert_eq!(a.key(code, -3), a.key(code, 1));
        let gr = Graph::build(&[200.0, 257.0215], 0, 0.005, &a);
        assert!(gr.target.is_empty() && gr.edges(0).is_empty() && gr.edges(1).is_empty());
    }

    /// I and L are one state while they weigh the same, and a rule on either reaches both;
    /// a fixed modification on one alone separates them into two states instead of leaving
    /// the modified one (a rule on I) or the plain one (a rule on L) without any.
    #[test]
    fn isoleucine_and_leucine_rules_are_read_alike() {
        let ox = 15.994_914_62;
        // A variable rule on I alone or on L alone gives both the state.
        for r in [b'I', b'L'] {
            let a = Alphabet::build(&[], &[(r, "Oxidation".into())]).unwrap();
            assert_eq!(a.n(), 20, "{}", r as char);
            assert!(a.state(b'I', ox).is_some(), "{}", r as char);
            assert_eq!(a.state(b'I', ox), a.state(b'L', ox), "{}", r as char);
            assert_eq!(a.state(b'I', 0.0), a.state(b'L', 0.0));
        }
        // A fixed rule on I alone: I and L differ in mass, so each has its own state.
        let a = Alphabet::build(&[(b'I', "Oxidation".into())], &[]).unwrap();
        assert_eq!(a.n(), 20);
        let (i, l) = (a.state(b'I', ox).unwrap(), a.state(b'L', 0.0).unwrap());
        assert_ne!(i, l);
        assert!(a.state(b'I', 0.0).is_none() && a.state(b'L', ox).is_none());
        assert!((a.masses[i as usize] - a.masses[l as usize] - ox).abs() < 1e-6);
        // A fixed rule on L alone leaves plain I a state.
        let a = Alphabet::build(&[(b'L', "Oxidation".into())], &[]).unwrap();
        assert_eq!(a.n(), 20);
        assert!(a.state(b'I', 0.0).is_some() && a.state(b'L', ox).is_some());
        assert_ne!(a.state(b'I', 0.0), a.state(b'L', ox));
        // The same fixed rule on both keeps them one state.
        let both = [
            (b'I', "Oxidation".to_string()),
            (b'L', "Oxidation".to_string()),
        ];
        let a = Alphabet::build(&both, &[]).unwrap();
        assert_eq!(a.n(), 19);
        assert_eq!(a.state(b'I', ox), a.state(b'L', ox));
        let t = a.tokenise("PEPTI[Oxidation]DEK").unwrap();
        assert!(t.iter().all(|s| s.is_some()), "{t:?}");
    }

    #[test]
    fn a_peak_keeps_more_than_64_alternative_edges() {
        let a = alpha();
        let g = a.masses[st(&a, b'G') as usize];
        let mut mz = vec![200.0];
        // 100 alternative second peaks, all inside the 0.005 Da edge tolerance of +G.
        for k in 0..100 {
            mz.push(200.0 + g - 0.002 + k as f64 * 0.00004);
        }
        let third = 200.0 + g + a.masses[st(&a, b'A') as usize];
        mz.push(third);
        mz.push(third + a.masses[st(&a, b'S') as usize]);
        mz.sort_by(f64::total_cmp);
        let gr = Graph::build(&mz, 1, 0.005, &a);
        let from0 = gr
            .edges(0)
            .filter(|&e| gr.label[e] == st(&a, b'G') as u32)
            .count();
        assert_eq!(from0, 100, "no degree cap");
        let t = discover(&mz, &a, 0.005, 1);
        assert!(t.paths >= 100, "every alternative path walked: {}", t.paths);
        let key = a.key(a.canonical(st(&a, b'G'), st(&a, b'A'), st(&a, b'S')), 1);
        assert_eq!(t.keys, vec![key], "one key however many paths");
    }

    /// The edge tolerance is a neutral mass: 0.005 Da at charge 1, 0.0025 m/z at charge 2.
    #[test]
    fn edge_tolerance_is_charge_aware() {
        let a = alpha();
        let g = a.masses[st(&a, b'G') as usize];
        let edge = |d: f64, z: i32| {
            let mz = vec![300.0, 300.0 + g / z as f64 + d];
            Graph::build(&mz, z, 0.005, &a).target.contains(&1)
        };
        assert!(edge(0.0049, 1));
        assert!(!edge(0.0051, 1));
        assert!(edge(0.0024, 2));
        assert!(!edge(0.0026, 2));
    }

    #[test]
    fn meet_in_the_middle_discover_matches_naive_triple_loop_and_over_64_states() {
        let naive = |mz: &[f64], alpha: &Alphabet, tol: f64, max_charge: i32| {
            let mut keys: Vec<u32> = Vec::new();
            let mut paths = 0u64;
            for z in 1..=max_charge {
                let g = Graph::build(mz, z, tol, alpha);
                for i in 0..mz.len() {
                    for e in g.edges(i) {
                        let (j, la) = (g.target[e] as usize, g.label[e] as u16);
                        for f in g.edges(j) {
                            let (k, lb) = (g.target[f] as usize, g.label[f] as u16);
                            for h in g.edges(k) {
                                paths += 1;
                                keys.push(alpha.key(alpha.canonical(la, lb, g.label[h] as u16), z));
                            }
                        }
                    }
                }
            }
            keys.sort_unstable();
            keys.dedup();
            (keys, paths)
        };

        let mut seed = 0xD15C_0BE7u64;
        let mut next = |m: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };

        // 1. Standard alphabet (20 states, <= 64 fast path), including multi-charge & dense edges.
        let a = alpha();
        let n_keys_a = (a.n() as usize).pow(3) * 2;
        let mut scratch = DiscoverScratch::default();
        for round in 0..16 {
            let mut mz: Vec<f64> = (0..60)
                .map(|_| 150.0 + next(900_000) as f64 / 1000.0)
                .collect();
            // Plant a dense cluster + valid ladder so cycles/self-loops/multi-edges are exercised.
            let base = 200.0 + round as f64 * 10.0;
            mz.push(base);
            mz.push(base + a.masses[0]);
            mz.push(base + a.masses[0] + 0.002);
            mz.push(base + a.masses[0] + a.masses[1]);
            mz.push(base + a.masses[0] + a.masses[1] + a.masses[2]);
            mz.sort_by(f64::total_cmp);
            // Wide tolerance on every 4th round exercises non-trivial branching & cycles (if tol >= m).
            let tol = if round % 4 == 3 { 0.05 } else { 0.005 };
            let (want_keys, want_paths) = naive(&mz, &a, tol, 2);
            let got = discover(&mz, &a, tol, 2);
            assert_eq!(got.paths, want_paths, "round {round}");
            assert_eq!(got.keys, want_keys, "round {round}");

            let mut bits = vec![0u64; n_keys_a.div_ceil(64)];
            let (b_paths, b_recs) = discover_into_bitset(&mz, &a, tol, 2, &mut scratch, &mut bits);
            assert_eq!(b_paths, want_paths, "bitset paths round {round}");
            assert_eq!(b_recs, want_keys.len() as u64, "bitset recs round {round}");
            let mut from_bits = Vec::new();
            for (wi, &w) in bits.iter().enumerate() {
                let mut x = w;
                while x != 0 {
                    from_bits.push((wi * 64 + x.trailing_zeros() as usize) as u32);
                    x &= x - 1;
                }
            }
            assert_eq!(from_bits, want_keys, "bitset keys round {round}");
        }

        // 2. Synthetic alphabet with 70 states (> 64 multi-word fallback).
        let big = Alphabet {
            masses: (0..70).map(|i| 50.0 + i as f64 * 1.5).collect(),
            names: (0..70).map(|i| format!("S{i}")).collect(),
            plain_lut: [u16::MAX; 256],
            by_residue: std::array::from_fn(|_| Vec::new()),
        };
        let mut mz: Vec<f64> = vec![
            100.0,
            100.0 + big.masses[0],
            100.0 + big.masses[64],
            100.0 + big.masses[64] + big.masses[69],
            100.0 + big.masses[64] + big.masses[69] + big.masses[1],
            100.0 + big.masses[0] + big.masses[65],
            100.0 + big.masses[0] + big.masses[65] + big.masses[68],
            100.0 + big.masses[0] + big.masses[65] + big.masses[68] + big.masses[64],
        ];
        mz.sort_by(f64::total_cmp);
        let (want_keys, want_paths) = naive(&mz, &big, 0.01, 2);
        assert!(want_paths > 0 && !want_keys.is_empty());
        let got = discover(&mz, &big, 0.01, 2);
        assert_eq!(got.paths, want_paths);
        assert_eq!(got.keys, want_keys);
        let n_keys_big = (big.n() as usize).pow(3) * 2;
        let mut bits = vec![0u64; n_keys_big.div_ceil(64)];
        let (b_paths, b_recs) = discover_into_bitset(&mz, &big, 0.01, 2, &mut scratch, &mut bits);
        assert_eq!((b_paths, b_recs), (want_paths, want_keys.len() as u64));
        let mut from_bits = Vec::new();
        for (wi, &w) in bits.iter().enumerate() {
            let mut x = w;
            while x != 0 {
                from_bits.push((wi * 64 + x.trailing_zeros() as usize) as u32);
                x &= x - 1;
            }
        }
        assert_eq!(from_bits, want_keys);
    }

    #[test]
    fn alphabet_lut_and_tokenise_into_match_linear_scan() {
        let fixed = vec![(b'C', "Carbamidomethyl".to_string())];
        let variable = vec![
            (b'M', "Oxidation".to_string()),
            (b'L', "Methyl".to_string()),
            (b'S', "Phospho".to_string()),
        ];
        let a = Alphabet::build(&fixed, &variable).unwrap();
        let cam = unimod_mass("Carbamidomethyl").unwrap();
        let ox = unimod_mass("Oxidation").unwrap();
        let meth = unimod_mass("Methyl").unwrap();
        let phos = unimod_mass("Phospho").unwrap();

        // Independent linear table matching `Alphabet::build`.
        let mut table: Vec<(u8, f64, u16)> = Vec::new();
        for &r in b"GASPVTCLNDQKEMHFRYW" {
            let d = if r == b'C' { cam } else { 0.0 };
            let s = a.state(r, d).unwrap();
            table.push((r, d, s));
            if r == b'L' {
                table.push((b'I', d, s));
            }
        }
        table.push((b'M', ox, a.state(b'M', ox).unwrap()));
        table.push((b'L', meth, a.state(b'L', meth).unwrap()));
        table.push((b'I', meth, a.state(b'I', meth).unwrap()));
        table.push((b'S', phos, a.state(b'S', phos).unwrap()));
        let linear = |r: u8, d: f64| {
            table
                .iter()
                .find(|&&(x, y, _)| x == r && (y - d).abs() < STATE_MASS_TOL)
                .map(|&(_, _, s)| s)
        };
        for r in 0u8..=255 {
            for d in [0.0, cam, ox, meth, phos, 12.345, f64::NAN] {
                assert_eq!(a.state(r, d), linear(r, d), "r={r} d={d}");
            }
        }

        // Verify `tokenise_into` reuses capacity without growing and matches `tokenise`.
        let mut parsed = ParsedPeptidoform::default();
        let mut buf: Vec<Option<u16>> = Vec::with_capacity(64);
        let cap_before = buf.capacity();
        for pf in [
            "PEPTIDEK",
            "PEC[Carbamidomethyl]M[Oxidation]S[Phospho]K",
            "PEPL[Methyl]I[Methyl]K",
            "PEPT[Phospho]K",
            "[Acetyl]-PEPTIDEK",
            "PEPTIDEK-[-0.984016]",
            "pept1dek",
            "PEP[NotAMod]K",
            "",
        ] {
            let ok = a.tokenise_into(pf, &mut parsed, &mut buf);
            let want = a.tokenise(pf);
            assert_eq!(ok, want.is_some(), "pf={pf:?}");
            if let Some(w) = want {
                assert_eq!(buf, w, "pf={pf:?}");
            }
        }
        assert_eq!(buf.capacity(), cap_before);
    }
}
