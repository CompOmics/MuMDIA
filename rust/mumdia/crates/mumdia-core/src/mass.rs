//! ProForma-lite peptidoform parsing and a UniMod-backed mass model
//! (docs/02_config_and_data_model.md).
//!
//! All fragment m/z derive from one shared mass model
//! (docs/14_build_test_deploy_gotchas.md). Modifications are UniMod names or
//! explicit signed mass deltas; an unknown name is a typed error, never a silent
//! drop.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::sync::OnceLock;

use crate::constants::{mass_to_mz, residue_mass, PROTON, WATER};
use crate::error::MassError;

const RESIDUE_MASS_LUT: [f64; 26] = [
    71.037_113_805,  // A
    f64::NAN,        // B
    103.009_184_505, // C
    115.026_943_065, // D
    129.042_593_135, // E
    147.068_413_945, // F
    57.021_463_735,  // G
    137.058_911_875, // H
    113.084_064_015, // I
    f64::NAN,        // J
    128.094_963_050, // K
    113.084_064_015, // L
    131.040_484_645, // M
    114.042_927_470, // N
    f64::NAN,        // O
    97.052_763_875,  // P
    128.058_577_540, // Q
    156.101_111_050, // R
    87.032_028_435,  // S
    101.047_678_505, // T
    f64::NAN,        // U
    99.068_413_945,  // V
    186.079_312_980, // W
    f64::NAN,        // X
    163.063_328_575, // Y
    f64::NAN,        // Z
];

#[inline]
fn validated_residue_mass(r: u8) -> f64 {
    let idx = r.wrapping_sub(b'A') as usize;
    if idx < 26 {
        let m = RESIDUE_MASS_LUT[idx];
        if !m.is_nan() {
            return m;
        }
    }
    // Handles lowercase residues if a caller built `ParsedPeptidoform` directly,
    // and preserves the exact panic message on unvalidated residues.
    residue_mass(r).expect("validated")
}

#[inline]
fn is_basic_residue(r: u8) -> bool {
    matches!(r, b'R' | b'H' | b'K')
}

#[inline]
fn ion_mz_fast(neutral_ion_mass: f64, z: i32) -> f64 {
    match z {
        1 => neutral_ion_mass + PROTON,
        2 => (neutral_ion_mass + 2.0 * PROTON) * 0.5,
        _ => (neutral_ion_mass + z as f64 * PROTON) / z as f64,
    }
}

#[inline]
fn clamp_frag_charge(z: i32) -> i16 {
    z.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

/// The modification catalogue, `modifications.json`: the one list both this mass table and
/// the desktop Search tab read, so a name the app offers is always a name the engine accepts.
pub const MODIFICATIONS_JSON: &str = include_str!("modifications.json");

/// One catalogue entry: a UniMod PSI-MS name, its accession, its monoisotopic delta, and the
/// residues the Search tab offers it on (the engine accepts the name on any residue), and an
/// optional plain-language label the Search tab shows and filters on.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct Modification {
    pub name: String,
    pub unimod: u32,
    pub mass: f64,
    pub residues: String,
    pub group: String,
    #[serde(default)]
    pub label: Option<String>,
}

#[derive(serde::Deserialize)]
struct Catalogue {
    modifications: Vec<Modification>,
}

/// Every modification MuMDIA knows by name, in catalogue order.
pub fn modifications() -> &'static [Modification] {
    static CATALOGUE: std::sync::OnceLock<Vec<Modification>> = std::sync::OnceLock::new();
    CATALOGUE.get_or_init(|| {
        serde_json::from_str::<Catalogue>(MODIFICATIONS_JSON)
            .expect("modifications.json is embedded at build time and checked by a unit test")
            .modifications
    })
}

/// A modification MuMDIA understands by name, from the catalogue above. Names must be
/// UniMod/PSI-MS so the sidecar adapters map them (docs/05_digest_peptidoforms.md).
pub fn unimod_mass(name: &str) -> Option<f64> {
    static BY_NAME: std::sync::OnceLock<std::collections::BTreeMap<&'static str, f64>> =
        std::sync::OnceLock::new();
    let map = BY_NAME.get_or_init(|| {
        modifications()
            .iter()
            .map(|m| (m.name.as_str(), m.mass))
            .collect()
    });
    // Legacy spelling of UniMod:351 (`Trp->Kynurenin`), kept so libraries written before the
    // PSI-MS rename still parse.
    let key = if name == "Kynurenine" {
        "Trp->Kynurenin"
    } else {
        name
    };
    map.get(key).copied()
}

/// Ion series MuMDIA scores in the MVP (b and y, docs/18_findings_and_decisions.md).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IonType {
    B,
    Y,
}

impl IonType {
    pub fn symbol(&self) -> char {
        match self {
            IonType::B => 'b',
            IonType::Y => 'y',
        }
    }

    #[inline]
    pub const fn as_str(&self) -> &'static str {
        match self {
            IonType::B => "b",
            IonType::Y => "y",
        }
    }
}

/// One theoretical fragment ion (16 bytes, `Copy`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fragment {
    pub mz: f64,
    pub ordinal: u32,
    pub charge: i16,
    pub ion_type: IonType,
}

const _: () = assert!(std::mem::size_of::<Fragment>() == 16);

impl Fragment {
    /// Stable name such as `b3` (charge 1) or `y5^2` (charge 2).
    ///
    /// Derived on demand rather than stored: it is a pure function of the three fields
    /// above, and fragment generation runs over every theoretical ion of every
    /// peptidoform in the library, of which the top-N truncation then discards the large
    /// majority. Storing it allocated one `String` per generated ion -- hundreds of
    /// millions of them on a real library -- almost all only to be dropped. Callers that
    /// need the text (the library writer) materialise it for the rows they keep.
    pub fn name(&self) -> String {
        frag_name(self.ion_type, self.ordinal, self.charge)
    }
}

/// A parsed peptidoform: residues plus per-residue and terminal mass deltas.
#[derive(Clone, Debug, Default)]
pub struct ParsedPeptidoform {
    pub residues: Vec<u8>,
    pub mods: Vec<f64>,
    pub n_term_mod: f64,
    pub c_term_mod: f64,
}

impl ParsedPeptidoform {
    /// True when this peptidoform yields at least one b/y fragment (at least `b2`,
    /// which requires 3 or more residues since b1/y1/y2 are dropped) for any non-empty
    /// fragment-charge set containing charge 1.
    #[inline]
    pub fn has_fragments(&self) -> bool {
        self.residues.len() >= 3
    }

    /// Neutral monoisotopic mass of the whole peptidoform.
    pub fn neutral_mass(&self) -> f64 {
        let mut m = WATER + self.n_term_mod + self.c_term_mod;
        for (r, md) in self.residues.iter().zip(&self.mods) {
            // residue mass validated at parse time
            m += validated_residue_mass(*r) + md;
        }
        m
    }

    /// Precursor m/z at the given charge.
    pub fn precursor_mz(&self, charge: i32) -> f64 {
        mass_to_mz(self.neutral_mass(), charge)
    }

    /// Reuse `out` to enumerate all b and y fragments at `frag_charges`, dropping the
    /// low-information b1/y1/y2 (docs/06_predict_frag_index_matchers.md).
    /// Clears `out` before writing; preserves `out`'s heap capacity across calls.
    pub fn fragments_into(&self, frag_charges: &[i32], out: &mut Vec<Fragment>) {
        out.clear();
        let n = self.residues.len();
        if n < 3 || frag_charges.is_empty() {
            return;
        }
        let n_b = n - 2;
        let n_y = n - 3;
        out.reserve((n_b + n_y) * frag_charges.len());

        // Prefix residue sums for b ions.
        let mut prefix = self.n_term_mod;
        for i in 0..n - 1 {
            prefix += validated_residue_mass(self.residues[i]) + self.mods[i];
            let ordinal = i + 1; // b1..b(n-1)
            if ordinal <= 1 {
                continue; // drop b1
            }
            let ord_u32 = u32::try_from(ordinal).expect("peptide ordinal fits in u32");
            match frag_charges {
                [1] => out.push(Fragment {
                    mz: ion_mz_fast(prefix, 1),
                    ordinal: ord_u32,
                    charge: 1,
                    ion_type: IonType::B,
                }),
                [1, 2] => {
                    out.push(Fragment {
                        mz: ion_mz_fast(prefix, 1),
                        ordinal: ord_u32,
                        charge: 1,
                        ion_type: IonType::B,
                    });
                    out.push(Fragment {
                        mz: ion_mz_fast(prefix, 2),
                        ordinal: ord_u32,
                        charge: 2,
                        ion_type: IonType::B,
                    });
                }
                _ => {
                    for &z in frag_charges {
                        out.push(Fragment {
                            mz: ion_mz_fast(prefix, z),
                            ordinal: ord_u32,
                            charge: clamp_frag_charge(z),
                            ion_type: IonType::B,
                        });
                    }
                }
            }
        }
        // Suffix residue sums for y ions.
        let mut suffix = self.c_term_mod + WATER;
        for i in (1..n).rev() {
            suffix += validated_residue_mass(self.residues[i]) + self.mods[i];
            let ordinal = n - i; // y1..y(n-1)
            if ordinal <= 2 {
                continue; // drop y1, y2
            }
            let ord_u32 = u32::try_from(ordinal).expect("peptide ordinal fits in u32");
            match frag_charges {
                [1] => out.push(Fragment {
                    mz: ion_mz_fast(suffix, 1),
                    ordinal: ord_u32,
                    charge: 1,
                    ion_type: IonType::Y,
                }),
                [1, 2] => {
                    out.push(Fragment {
                        mz: ion_mz_fast(suffix, 1),
                        ordinal: ord_u32,
                        charge: 1,
                        ion_type: IonType::Y,
                    });
                    out.push(Fragment {
                        mz: ion_mz_fast(suffix, 2),
                        ordinal: ord_u32,
                        charge: 2,
                        ion_type: IonType::Y,
                    });
                }
                _ => {
                    for &z in frag_charges {
                        out.push(Fragment {
                            mz: ion_mz_fast(suffix, z),
                            ordinal: ord_u32,
                            charge: clamp_frag_charge(z),
                            ion_type: IonType::Y,
                        });
                    }
                }
            }
        }
    }

    /// Reuse `out` to enumerate b and y fragments (dropping b1/y1/y2) at every charge
    /// `1..=min(precursor_charge, 1 + basic_sites_in_fragment)` in O(L + output) time.
    /// Tracks running prefix and suffix R/H/K counts instead of rescanning slices.
    pub fn fragments_by_basic_sites_into(&self, precursor_charge: i32, out: &mut Vec<Fragment>) {
        out.clear();
        let n = self.residues.len();
        if n < 3 {
            return;
        }
        let total_basic = self.basic_residue_count();
        let max_z = 1usize.saturating_add(total_basic).min(i32::MAX as usize) as i32;
        let max_z = max_z.min(precursor_charge).max(1);
        // Exact lower bound for capacity: charge-1 b2..b(n-1) and y3..y(n-1).
        let n_b = n - 2;
        let n_y = n - 3;
        out.reserve((n_b + n_y) * (max_z.min(2) as usize));

        let mut prefix = self.n_term_mod;
        let mut prefix_basic = 0usize;
        for i in 0..n - 1 {
            let r = self.residues[i];
            prefix += validated_residue_mass(r) + self.mods[i];
            prefix_basic += usize::from(is_basic_residue(r));
            let ordinal = i + 1;
            if ordinal <= 1 {
                continue; // drop b1 (basic residue at i=0 IS counted for b2+)
            }
            let ord_u32 = u32::try_from(ordinal).expect("peptide ordinal fits in u32");
            let ion_max_z =
                max_z.min(1usize.saturating_add(prefix_basic).min(i32::MAX as usize) as i32);
            for z in 1..=ion_max_z {
                out.push(Fragment {
                    mz: ion_mz_fast(prefix, z),
                    ordinal: ord_u32,
                    charge: clamp_frag_charge(z),
                    ion_type: IonType::B,
                });
            }
        }

        let mut suffix = self.c_term_mod + WATER;
        let mut suffix_basic = 0usize;
        for i in (1..n).rev() {
            let r = self.residues[i];
            suffix += validated_residue_mass(r) + self.mods[i];
            suffix_basic += usize::from(is_basic_residue(r));
            let ordinal = n - i;
            if ordinal <= 2 {
                continue; // drop y1, y2 (basic residues at n-1, n-2 ARE counted for y3+)
            }
            let ord_u32 = u32::try_from(ordinal).expect("peptide ordinal fits in u32");
            let ion_max_z =
                max_z.min(1usize.saturating_add(suffix_basic).min(i32::MAX as usize) as i32);
            for z in 1..=ion_max_z {
                out.push(Fragment {
                    mz: ion_mz_fast(suffix, z),
                    ordinal: ord_u32,
                    charge: clamp_frag_charge(z),
                    ion_type: IonType::Y,
                });
            }
        }
    }

    /// All b and y fragments at the requested fragment charges, dropping the
    /// low-information b1/y1/y2 (docs/06_predict_frag_index_matchers.md).
    pub fn fragments(&self, frag_charges: &[i32]) -> Vec<Fragment> {
        let mut out = Vec::new();
        self.fragments_into(frag_charges, &mut out);
        out
    }

    /// Number of proton-carrying basic residues (Arg, His, Lys) in the whole
    /// peptide. Used for the composition-based charge cap: the maximum sensible
    /// precursor charge is `1 (N-terminus) + basic_residue_count()`.
    pub fn basic_residue_count(&self) -> usize {
        self.residues
            .iter()
            .filter(|&&r| matches!(r, b'R' | b'H' | b'K'))
            .count()
    }

    /// Number of basic residues (Arg, His, Lys) contained in the sub-sequence of
    /// a b/y fragment of the given ordinal. A b-ion of ordinal `k` spans the
    /// first `k` residues; a y-ion of ordinal `k` spans the last `k`. The
    /// maximum sensible charge of that fragment is `1 (its N-terminal amine) +
    /// this count`.
    pub fn fragment_basic_sites(&self, ion: IonType, ordinal: usize) -> usize {
        let n = self.residues.len();
        let k = ordinal.min(n);
        let slice = match ion {
            IonType::B => &self.residues[0..k],
            IonType::Y => &self.residues[n - k..n],
        };
        slice
            .iter()
            .filter(|&&r| matches!(r, b'R' | b'H' | b'K'))
            .count()
    }
}

const FRAG_NAME_MAX_ORD: usize = 127;
const FRAG_NAME_MAX_CHG: usize = 8;
const FRAG_NAME_SLOTS: usize = 2 * FRAG_NAME_MAX_ORD * FRAG_NAME_MAX_CHG;

struct FragNameTable {
    bytes: String,
    offsets: [u16; FRAG_NAME_SLOTS + 1],
}

fn frag_name_table() -> &'static FragNameTable {
    static TABLE: OnceLock<FragNameTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut bytes = String::with_capacity(10_240);
        let mut offsets = [0u16; FRAG_NAME_SLOTS + 1];
        for (ion_idx, ion) in [IonType::B, IonType::Y].iter().copied().enumerate() {
            let sym = ion.symbol();
            for chg in 1..=FRAG_NAME_MAX_CHG as i16 {
                for ord in 1..=FRAG_NAME_MAX_ORD as u32 {
                    let slot = (ion_idx * FRAG_NAME_MAX_CHG + (chg - 1) as usize)
                        * FRAG_NAME_MAX_ORD
                        + (ord - 1) as usize;
                    offsets[slot] = u16::try_from(bytes.len())
                        .expect("fragment-name table exceeds u16::MAX bytes");
                    if chg == 1 {
                        let _ = write!(&mut bytes, "{sym}{ord}");
                    } else {
                        let _ = write!(&mut bytes, "{sym}{ord}^{chg}");
                    }
                }
            }
        }
        offsets[FRAG_NAME_SLOTS] =
            u16::try_from(bytes.len()).expect("fragment-name table exceeds u16::MAX bytes");
        FragNameTable { bytes, offsets }
    })
}

#[inline]
fn frag_name_slot(t: IonType, ordinal: u32, charge: i16) -> Option<usize> {
    if (1..=FRAG_NAME_MAX_ORD as u32).contains(&ordinal)
        && (1..=FRAG_NAME_MAX_CHG as i16).contains(&charge)
    {
        let ion_idx = match t {
            IonType::B => 0usize,
            IonType::Y => 1usize,
        };
        let chg_idx = (charge - 1) as usize;
        let ord_idx = (ordinal - 1) as usize;
        Some((ion_idx * FRAG_NAME_MAX_CHG + chg_idx) * FRAG_NAME_MAX_ORD + ord_idx)
    } else {
        None
    }
}

#[inline]
fn format_frag_name(t: IonType, ordinal: u32, charge: i16) -> String {
    if charge == 1 {
        format!("{}{}", t.symbol(), ordinal)
    } else {
        format!("{}{}^{}", t.symbol(), ordinal, charge)
    }
}

/// Stable fragment name such as `b3` (charge 1) or `y5^2` (charge 2), borrowed from a
/// static table for `ordinal in 1..=127` and `charge in 1..=8`, formatted only outside.
#[inline]
pub fn frag_name_cow(t: IonType, ordinal: u32, charge: i16) -> Cow<'static, str> {
    if let Some(slot) = frag_name_slot(t, ordinal, charge) {
        let table = frag_name_table();
        let start = table.offsets[slot] as usize;
        let end = table.offsets[slot + 1] as usize;
        Cow::Borrowed(&table.bytes[start..end])
    } else {
        Cow::Owned(format_frag_name(t, ordinal, charge))
    }
}

/// Stable fragment name such as `b3` (charge 1) or `y5^2` (charge 2).
pub fn frag_name(t: IonType, ordinal: u32, charge: i16) -> String {
    frag_name_cow(t, ordinal, charge).into_owned()
}

/// Fast upper bound (exact for valid ProForma-lite strings) on residue count so
/// `parse_peptidoform` allocates `residues` and `mods` once without 0->4->8->16->32 churn.
fn count_residues_hint(bytes: &[u8]) -> usize {
    if !bytes.contains(&b'[') {
        return bytes.len();
    }
    let mut n = 0usize;
    let mut in_bracket = false;
    for &b in bytes {
        match b {
            b'[' => in_bracket = true,
            b']' => in_bracket = false,
            b'-' => {}
            _ if !in_bracket => n += 1,
            _ => {}
        }
    }
    n
}

/// Parse a ProForma-lite peptidoform into a caller-owned reusable [`ParsedPeptidoform`],
/// avoiding per-row heap allocations on hot loops (`predict_frag`, `prescreen`, `localise`).
/// Always clears `out` before parsing; on `Err`, `out` may contain partial state and must
/// not be read until a subsequent `Ok` parse.
pub fn parse_peptidoform_into(s: &str, out: &mut ParsedPeptidoform) -> Result<(), MassError> {
    out.residues.clear();
    out.mods.clear();
    out.n_term_mod = 0.0;
    out.c_term_mod = 0.0;

    let bytes = s.as_bytes();
    let mut i = 0;
    let n = bytes.len();
    let hint = count_residues_hint(bytes);
    out.residues.reserve(hint);
    out.mods.reserve(hint);

    // Optional N-terminal group: `[Mod]-`
    if i < n && bytes[i] == b'[' {
        let (m, next) = parse_bracket(s, i)?;
        if next < n && bytes[next] == b'-' {
            out.n_term_mod = m;
            i = next + 1;
        }
        // else: it was a residue-attached mod before any residue -> error below
    }

    while i < n {
        let c = bytes[i];
        if c == b'-' {
            // C-terminal group: `-[Mod]` at the very end
            if i + 1 < n && bytes[i + 1] == b'[' {
                let (m, next) = parse_bracket(s, i + 1)?;
                // At the very end, and of a peptide: `PEP-[+10]TIDE` went on reading
                // residues, `-[+10]PEP` had no terminus yet, and of `PEP-[+10]-[+20]` the
                // first group was dropped without a word.
                if out.residues.is_empty() || next != n {
                    return Err(MassError::Parse(format!(
                        "the C-terminal group at position {i} must follow the last residue \
                         and end '{s}'"
                    )));
                }
                out.c_term_mod = m;
                i = next;
                continue;
            }
            return Err(MassError::Parse(format!(
                "stray '-' at position {i} in '{s}'"
            )));
        }
        if !c.is_ascii_alphabetic() {
            return Err(MassError::Parse(format!(
                "unexpected char '{}' at position {i} in '{s}'",
                c as char
            )));
        }
        if residue_mass(c).is_none() {
            return Err(MassError::AmbiguousResidue(c as char));
        }
        out.residues.push(c.to_ascii_uppercase());
        out.mods.push(0.0);
        i += 1;
        // Optional residue-attached mod
        if i < n && bytes[i] == b'[' {
            let (m, next) = parse_bracket(s, i)?;
            *out.mods.last_mut().unwrap() += m;
            i = next;
        }
    }

    if out.residues.is_empty() {
        return Err(MassError::Parse(format!("no residues in '{s}'")));
    }
    Ok(())
}

/// Parse a ProForma-lite peptidoform string.
///
/// Grammar (subset): optional `[Mod]-` N-terminal group, residues each
/// optionally followed by `[Mod]`, optional trailing `-[Mod]` C-terminal group.
/// A `[Mod]` is a UniMod name or a signed float such as `[+15.9949]`.
pub fn parse_peptidoform(s: &str) -> Result<ParsedPeptidoform, MassError> {
    let mut out = ParsedPeptidoform::default();
    parse_peptidoform_into(s, &mut out)?;
    Ok(out)
}

/// Parse a `[...]` group starting at `open` (index of `[`). Returns the mass
/// delta and the index just past the closing `]`.
fn parse_bracket(s: &str, open: usize) -> Result<(f64, usize), MassError> {
    let close = s[open..]
        .find(']')
        .map(|off| open + off)
        .ok_or_else(|| MassError::Parse(format!("unclosed '[' in '{s}'")))?;
    let inner = &s[open + 1..close];
    // A mass is a finite number with at most one sign, which is what `f64`'s parser reads
    // (`+15.9949`, `-18.0106`, `79.9663`). Trimming every leading `+` first accepted
    // `[+++15.99]` and `[+-15.99]`, and the parser also reads `NaN` and `inf`, which put a
    // non-finite mass on every precursor and fragment m/z of the peptide.
    let mass = if let Some(m) = unimod_mass(inner) {
        m
    } else if let Some(v) = inner.parse::<f64>().ok().filter(|v| v.is_finite()) {
        v
    } else {
        return Err(MassError::UnknownModification(inner.to_string()));
    };
    Ok((mass, close + 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peptide_mass_plain() {
        // PEPTIDE neutral monoisotopic mass = 799.35997 Da
        let p = parse_peptidoform("PEPTIDE").unwrap();
        assert!(
            (p.neutral_mass() - 799.359_965).abs() < 1e-3,
            "{}",
            p.neutral_mass()
        );
    }

    #[test]
    fn carbamidomethyl_by_name_and_mass_agree() {
        let a = parse_peptidoform("PEC[Carbamidomethyl]TIDE").unwrap();
        let b = parse_peptidoform("PEC[+57.021464]TIDE").unwrap();
        assert!((a.neutral_mass() - b.neutral_mass()).abs() < 1e-4);
    }

    #[test]
    fn a_mass_in_brackets_is_one_finite_signed_number() {
        let mass = |s: &str| parse_peptidoform(s).map(|p| p.neutral_mass());
        let plain = mass("PEPK").unwrap();
        // The three spellings of a mass, to the bit.
        assert_eq!(
            mass("PEPK[+15.9949]").unwrap(),
            mass("PEPK[15.9949]").unwrap()
        );
        assert!((mass("PEPK[+15.9949]").unwrap() - plain - 15.9949).abs() < 1e-9);
        assert!((mass("PEPK[-18.0106]").unwrap() - plain + 18.0106).abs() < 1e-9);
        for bad in [
            "PEPK[NaN]",
            "PEPK[nan]",
            "PEPK[inf]",
            "PEPK[+inf]",
            "PEPK[-infinity]",
            "PEPK[+++15.99]",
            "PEPK[+-15.99]",
            "PEPK[++15.99]",
            "PEPK[+]",
            "PEPK[]",
        ] {
            assert!(
                matches!(mass(bad), Err(MassError::UnknownModification(_))),
                "{bad} must be refused"
            );
        }
    }

    #[test]
    fn a_c_terminal_group_ends_the_peptidoform() {
        assert!(parse_peptidoform("PEPK-[+10]").is_ok());
        assert!(parse_peptidoform("[Acetyl]-PEPK-[+10]").is_ok());
        for bad in [
            "PEP-[+10]TIDE",
            "-[+10]PEP",
            "PEP-[+10]-[+20]",
            "[Acetyl]--[+10]",
            "-[+10]",
        ] {
            assert!(
                matches!(parse_peptidoform(bad), Err(MassError::Parse(_))),
                "{bad} must be refused"
            );
        }
    }

    #[test]
    fn nterm_and_cterm_mods() {
        let p = parse_peptidoform("[Acetyl]-PEPK").unwrap();
        let plain = parse_peptidoform("PEPK").unwrap();
        assert!((p.neutral_mass() - plain.neutral_mass() - 42.010_565).abs() < 1e-4);
    }

    #[test]
    fn fragments_drop_low_info() {
        let p = parse_peptidoform("PEPTIDE").unwrap();
        let frags = p.fragments(&[1]);
        // no b1, y1, y2
        assert!(frags.iter().all(|f| f.name() != "b1"));
        assert!(frags.iter().all(|f| f.name() != "y1"));
        assert!(frags.iter().all(|f| f.name() != "y2"));
        // y3 should exist for a 7-mer
        assert!(frags.iter().any(|f| f.name() == "y3"));
    }

    #[test]
    fn basic_residue_count_counts_rhk_only() {
        assert_eq!(
            parse_peptidoform("PEPTIDE").unwrap().basic_residue_count(),
            0
        );
        assert_eq!(
            parse_peptidoform("PEPTIDER").unwrap().basic_residue_count(),
            1
        );
        // R, H, K each count once; D/E (acidic) do not.
        assert_eq!(parse_peptidoform("HKRDE").unwrap().basic_residue_count(), 3);
    }

    #[test]
    fn fragment_basic_sites_by_slice() {
        // AAAKAAR: K at index 3, R at index 6 (n = 7).
        let p = parse_peptidoform("AAAKAAR").unwrap();
        // b-ions span the first `ordinal` residues.
        assert_eq!(p.fragment_basic_sites(IonType::B, 3), 0); // AAA
        assert_eq!(p.fragment_basic_sites(IonType::B, 4), 1); // AAAK
        assert_eq!(p.fragment_basic_sites(IonType::B, 6), 1); // AAAKAA
                                                              // y-ions span the last `ordinal` residues.
        assert_eq!(p.fragment_basic_sites(IonType::Y, 1), 1); // R
        assert_eq!(p.fragment_basic_sites(IonType::Y, 3), 1); // AAR
        assert_eq!(p.fragment_basic_sites(IonType::Y, 4), 2); // KAAR -> K + R
        assert_eq!(p.fragment_basic_sites(IonType::Y, 7), 2); // whole peptide: K + R
    }

    #[test]
    fn unknown_mod_errors() {
        assert!(matches!(
            parse_peptidoform("PEP[Nonsense]TIDE"),
            Err(MassError::UnknownModification(_))
        ));
    }

    #[test]
    fn ambiguous_residue_errors() {
        assert!(matches!(
            parse_peptidoform("PEPBIDE"),
            Err(MassError::AmbiguousResidue('B'))
        ));
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Reference values, pinned against independently published constants.
    //
    // Before this, the only external anchor in the whole repository was one test
    // pinning PEPTIDE's NEUTRAL monoisotopic mass at 1e-3 Da tolerance. Neutral, so
    // `PROTON` never entered it; and 1e-3 Da cannot distinguish the proton mass
    // (1.007276466812) from the hydrogen-ATOM mass (1.007825035), a 0.55 mDa difference
    // that is the classic error in this field and one the constants file explicitly calls
    // out. No test referenced `residue_mass`, none pinned an individual residue, none
    // asserted a fragment m/z at any charge, and `WATER` and `ISOTOPE_SPACING` were
    // unpinned. The two other mass tests are self-consistency checks that pass unchanged
    // if every residue mass is wrong by the same amount.
    //
    // This class of defect is INVISIBLE to the end-to-end smoke test by construction:
    // `ci/make_fixture_mzml.py` plants its peaks by reading the engine's own library, so
    // the fixture agrees with the mass model however wrong the model is. It is not
    // hypothetical either -- `ISOTOPE_SPACING` once shipped 485 ppm wrong and was caught
    // by a human reading code.
    //
    // Sources: CODATA 2018 for the proton; AME2020 / standard monoisotopic residue masses
    // as tabulated by the Unimod and PSI-MS references. Tolerances are absolute Da and
    // deliberately tight enough to catch a substituted constant, not merely a typo.

    use crate::constants::ISOTOPE_SPACING;

    /// Tight enough to separate the proton from the hydrogen atom (0.55 mDa apart).
    const MDA: f64 = 1e-5;

    #[test]
    fn particle_and_molecule_constants_match_published_values() {
        assert!(
            (PROTON - 1.007_276_466_812).abs() < 1e-11,
            "PROTON = {PROTON}, expected the proton mass 1.007276466812 (CODATA), NOT the \
             hydrogen-atom mass 1.007825035"
        );
        // The hydrogen atom is one electron mass heavier. Asserted explicitly so
        // substituting one for the other fails loudly. The tolerance is 1e-7, not 1e-9,
        // because the conventional H-atom figure 1.007825035 is itself rounded and sits
        // 1.2e-8 from PROTON + m_e; 1e-7 is still 4500x tighter than the 0.55 mDa gap
        // this is guarding.
        assert!(
            (1.007_825_035 - PROTON - 0.000_548_579_909).abs() < 1e-7,
            "the proton/H-atom difference is one electron mass; check PROTON"
        );
        assert!((WATER - 18.010_564_684).abs() < MDA, "WATER = {WATER}");
        // 13C - 12C = 13.003354835 - 12. Once shipped 485 ppm wrong.
        assert!(
            (ISOTOPE_SPACING - 1.003_354_835).abs() < 1e-9,
            "ISOTOPE_SPACING = {ISOTOPE_SPACING}, expected the 13C-12C difference"
        );
    }

    #[test]
    fn every_standard_residue_mass_matches_published_values() {
        // All twenty, so a single substituted or transposed value cannot hide behind a
        // self-consistency check.
        let expected: [(u8, f64); 20] = [
            (b'G', 57.021_463_735),
            (b'A', 71.037_113_805),
            (b'S', 87.032_028_435),
            (b'P', 97.052_763_875),
            (b'V', 99.068_413_945),
            (b'T', 101.047_678_505),
            (b'C', 103.009_184_505),
            (b'L', 113.084_064_015),
            (b'I', 113.084_064_015),
            (b'N', 114.042_927_470),
            (b'D', 115.026_943_065),
            (b'Q', 128.058_577_540),
            (b'K', 128.094_963_050),
            (b'E', 129.042_593_135),
            (b'M', 131.040_484_645),
            (b'H', 137.058_911_875),
            (b'F', 147.068_413_945),
            (b'R', 156.101_111_050),
            (b'Y', 163.063_328_575),
            (b'W', 186.079_312_980),
        ];
        for (aa, want) in expected {
            let got = residue_mass(aa).unwrap_or_else(|| panic!("{} has no mass", aa as char));
            assert!(
                (got - want).abs() < MDA,
                "residue {} = {got}, expected {want}",
                aa as char
            );
        }
        // The pairs that are genuinely equal, and the pair that is nearly equal: K and Q
        // differ by 36.4 mDa, which a coarse tolerance would let collapse.
        assert_eq!(residue_mass(b'L'), residue_mass(b'I'));
        let (k, q) = (residue_mass(b'K').unwrap(), residue_mass(b'Q').unwrap());
        assert!(
            (k - q - 0.036_385_51).abs() < MDA,
            "K - Q should be 36.386 mDa, got {}",
            k - q
        );
        // Ambiguous residues stay unmassed rather than silently taking a neighbour's mass.
        for aa in [b'B', b'J', b'O', b'U', b'X', b'Z'] {
            assert!(
                residue_mass(aa).is_none(),
                "{} must be ambiguous",
                aa as char
            );
        }
        assert_eq!(residue_mass(b'g'), residue_mass(b'G'), "case-insensitive");
    }

    #[test]
    fn precursor_mz_is_charge_correct_to_sub_ppm() {
        // PEPTIDE: neutral 799.359964, so [M+H]+ = 800.367241 and [M+2H]2+ = 400.687259.
        // This is where PROTON enters, and where the previous neutral-only anchor did not
        // reach: with the hydrogen-atom mass instead, the 2+ value moves 0.27 mDa, which
        // is 0.7 ppm at this m/z -- inside a 20 ppm window, so it would not break the
        // search, it would bias every mass error.
        let p = parse_peptidoform("PEPTIDE").unwrap();
        let neutral = p.neutral_mass();
        assert!(
            (neutral - 799.359_964_289).abs() < 1e-6,
            "neutral = {neutral}"
        );

        let m1 = p.precursor_mz(1);
        let m2 = p.precursor_mz(2);
        let m3 = p.precursor_mz(3);
        assert!((m1 - (neutral + PROTON)).abs() < 1e-12);
        assert!((m2 - (neutral + 2.0 * PROTON) / 2.0).abs() < 1e-12);
        // Absolute reference values, so the relation above cannot be satisfied by a
        // wrong neutral mass.
        assert!((m1 - 800.367_240_756).abs() < 1e-6, "1+ = {m1}");
        assert!((m2 - 400.687_258_611).abs() < 1e-6, "2+ = {m2}");
        assert!((m3 - 267.460_597_896).abs() < 1e-6, "3+ = {m3}");
    }

    #[test]
    fn by_fragment_mz_matches_published_values_at_charge_one_and_two() {
        // PEPTIDE singly-charged b and y series. b1/y1/y2 are dropped by `fragments` as
        // low-information, so the series starts at b2 and y3.
        //
        // The values follow from the residue masses, WATER and PROTON that the two tests
        // above pin against published tables, so this test is about the SERIES ALGEBRA:
        // which residues enter each ordinal, where the terminal water goes, and how
        // charge enters. Taken together the three tests anchor both halves -- a wrong
        // residue mass fails the table test, a wrong series definition fails this one.
        // They agree with standard published PEPTIDE b/y tables to well inside 1e-6.
        let p = parse_peptidoform("PEPTIDE").unwrap();
        let frags = p.fragments(&[1, 2]);

        let get = |ion: IonType, ordinal: usize, charge: i32| -> f64 {
            frags
                .iter()
                .find(|f| {
                    f.ion_type == ion
                        && f.ordinal as usize == ordinal
                        && i32::from(f.charge) == charge
                })
                .unwrap_or_else(|| panic!("missing {ion:?}{ordinal} at charge {charge}"))
                .mz
        };

        // b ions, charge 1: b_n = sum(residues 1..n) + PROTON.
        for (ordinal, want) in [
            (2usize, 227.102_633_477),
            (3, 324.155_397_352),
            (4, 425.203_075_857),
            (5, 538.287_139_872),
            (6, 653.314_082_937),
        ] {
            let got = get(IonType::B, ordinal, 1);
            assert!(
                (got - want).abs() < 1e-6,
                "b{ordinal} = {got}, expected {want}"
            );
        }
        // y ions, charge 1: y_n = sum(residues) + WATER + PROTON.
        for (ordinal, want) in [
            (3usize, 376.171_441_366),
            (4, 477.219_119_871),
            (5, 574.271_883_746),
            (6, 703.314_476_881),
        ] {
            let got = get(IonType::Y, ordinal, 1);
            assert!(
                (got - want).abs() < 1e-6,
                "y{ordinal} = {got}, expected {want}"
            );
        }
        // Charge 2 is the relation that pins PROTON in the DENOMINATOR as well as the
        // numerator: mz2 = (mz1 - PROTON + 2*PROTON) / 2 = (mz1 + PROTON) / 2. Getting
        // the charge algebra wrong by using the neutral mass gives a value 0.5 Da away,
        // which is why this is asserted against the 1+ value rather than only a table.
        for ordinal in [3usize, 4, 5, 6] {
            let one = get(IonType::Y, ordinal, 1);
            let two = get(IonType::Y, ordinal, 2);
            assert!(
                (two - (one + PROTON) / 2.0).abs() < 1e-9,
                "y{ordinal}^2 = {two}, inconsistent with y{ordinal} = {one}"
            );
        }
        // And one absolute 2+ value, to sub-ppm.
        let y6_2 = get(IonType::Y, 6, 2);
        assert!((y6_2 - 352.160_876_674).abs() < 1e-6, "y6^2 = {y6_2}");
    }

    #[test]
    fn a_modified_peptidoform_shifts_by_exactly_the_modification_mass() {
        // Carbamidomethyl on C is +57.021464. Pinned as an absolute delta rather than
        // against `unimod_mass` alone, so a wrong table entry cannot agree with itself.
        let plain = parse_peptidoform("PEPTIDEC").unwrap().neutral_mass();
        let modded = parse_peptidoform("PEPTIDEC[Carbamidomethyl]")
            .unwrap()
            .neutral_mass();
        assert!(
            (modded - plain - 57.021_464).abs() < MDA,
            "carbamidomethyl delta = {}",
            modded - plain
        );
        // Oxidation on M is +15.994915.
        let plain_m = parse_peptidoform("PEPTIDEM").unwrap().neutral_mass();
        let ox = parse_peptidoform("PEPTIDEM[Oxidation]")
            .unwrap()
            .neutral_mass();
        assert!(
            (ox - plain_m - 15.994_915).abs() < MDA,
            "oxidation delta = {}",
            ox - plain_m
        );
    }

    #[test]
    fn the_catalogue_keeps_the_masses_of_the_original_table() {
        // The eleven names of the table this catalogue replaced, at the values it had, so
        // moving the table into JSON changed no mass a search uses.
        for (name, mass) in [
            ("Carbamidomethyl", 57.021_463_735),
            ("Oxidation", 15.994_914_620),
            ("Acetyl", 42.010_564_684),
            ("Phospho", 79.966_331_090),
            ("Deamidated", 0.984_016_106),
            ("Methyl", 14.015_650_064),
            ("Dimethyl", 28.031_300_128),
            ("Carbamyl", 43.005_813_726),
            ("Farnesyl", 204.187_801_1),
            ("GeranylGeranyl", 272.250_401_2),
            ("Hydroxyfarnesyl", 220.182_715_7),
        ] {
            assert_eq!(unimod_mass(name), Some(mass), "{name}");
        }
        assert_eq!(unimod_mass("NotAModification"), None);
        // Legacy spelling of UniMod:351 still resolves to Trp->Kynurenin (+3.994915).
        assert_eq!(unimod_mass("Kynurenine"), unimod_mass("Trp->Kynurenin"));
    }

    #[test]
    fn homocysteinylation_shifts_lysine_and_cysteine_by_the_unimod_deltas() {
        // UniMod 1270 (HCysThiolactone, C4H7NOS) on K and 1271 (HCysteinyl, C4H7NO2S)
        // on C, pinned as absolute deltas so a wrong entry cannot agree with itself.
        let plain_k = parse_peptidoform("PEPTKIDER").unwrap().neutral_mass();
        let hcy_k = parse_peptidoform("PEPTK[HCysThiolactone]IDER")
            .unwrap()
            .neutral_mass();
        assert!(
            (hcy_k - plain_k - 117.024_835).abs() < MDA,
            "N-homocysteinylation delta = {}",
            hcy_k - plain_k
        );
        let plain_c = parse_peptidoform("PEPTCIDER").unwrap().neutral_mass();
        let hcy_c = parse_peptidoform("PEPTC[HCysteinyl]IDER")
            .unwrap()
            .neutral_mass();
        assert!(
            (hcy_c - plain_c - 133.019_749).abs() < MDA,
            "S-homocysteinylation delta = {}",
            hcy_c - plain_c
        );
        let labelled = |n: &str| {
            modifications()
                .iter()
                .find(|m| m.name == n)
                .and_then(|m| m.label.clone())
                .unwrap_or_default()
        };
        assert!(labelled("HCysThiolactone").contains("homocysteine"));
        assert!(labelled("HCysteinyl").contains("homocysteinylation"));
        assert!(labelled("Carbamidomethyl").is_empty());
    }

    #[test]
    fn every_catalogue_mass_matches_its_elemental_composition() {
        // UniMod deltas recomputed from their compositions, to 1e-5 Da,
        // so a typed mass that is off by a digit fails here rather than in a search.
        const C: f64 = 12.0;
        const H: f64 = 1.007_825_035;
        const N: f64 = 14.003_074;
        const O: f64 = 15.994_914_63;
        const S: f64 = 31.972_070_7;
        const P: f64 = 30.973_762;
        const I: f64 = 126.904_473;
        let comp = |c: f64, h: f64, n: f64, o: f64, s: f64, p: f64| {
            c * C + h * H + n * N + o * O + s * S + p * P
        };
        let expected = [
            ("Carbamidomethyl", comp(2., 3., 1., 1., 0., 0.)),
            ("Propionamide", comp(3., 5., 1., 1., 0., 0.)),
            ("Carboxymethyl", comp(2., 2., 0., 2., 0., 0.)),
            ("Nethylmaleimide", comp(6., 7., 1., 2., 0., 0.)),
            ("Methylthio", comp(1., 2., 0., 0., 1., 0.)),
            ("Oxidation", comp(0., 0., 0., 1., 0., 0.)),
            ("Dioxidation", comp(0., 0., 0., 2., 0., 0.)),
            ("Trioxidation", comp(0., 0., 0., 3., 0., 0.)),
            ("Trp->Kynurenin", comp(-1., 0., 0., 1., 0., 0.)),
            ("Deamidated", comp(0., -1., -1., 1., 0., 0.)),
            ("Ammonia-loss", comp(0., -3., -1., 0., 0., 0.)),
            ("Gln->pyro-Glu", comp(0., -3., -1., 0., 0., 0.)),
            ("Deoxy", comp(0., 0., 0., -1., 0., 0.)),
            ("Iodo", comp(0., -1., 0., 0., 0., 0.) + I),
            ("methylol", comp(1., 2., 0., 1., 0., 0.)),
            ("Carbamyl", comp(1., 1., 1., 1., 0., 0.)),
            ("Nitro", comp(0., -1., 1., 2., 0., 0.)),
            ("Cysteinyl", comp(3., 5., 1., 2., 1., 0.)),
            ("HCysteinyl", comp(4., 7., 1., 2., 1., 0.)),
            ("Glutathione", comp(10., 15., 3., 6., 1., 0.)),
            ("Phospho", comp(0., 1., 0., 3., 0., 1.)),
            ("pyrophospho", comp(0., 2., 0., 6., 0., 2.)),
            ("Sulfo", comp(0., 0., 0., 3., 1., 0.)),
            ("Acetyl", comp(2., 2., 0., 1., 0., 0.)),
            ("Formyl", comp(1., 0., 0., 1., 0., 0.)),
            ("Propionyl", comp(3., 4., 0., 1., 0., 0.)),
            ("Butyryl", comp(4., 6., 0., 1., 0., 0.)),
            ("Crotonyl", comp(4., 4., 0., 1., 0., 0.)),
            ("Malonyl", comp(3., 2., 0., 3., 0., 0.)),
            ("Succinyl", comp(4., 4., 0., 3., 0., 0.)),
            ("HCysThiolactone", comp(4., 7., 1., 1., 1., 0.)),
            ("Methyl", comp(1., 2., 0., 0., 0., 0.)),
            ("Dimethyl", comp(2., 4., 0., 0., 0., 0.)),
            ("Ethyl", comp(2., 4., 0., 0., 0., 0.)),
            ("Trimethyl", comp(3., 6., 0., 0., 0., 0.)),
            ("GlyGly", comp(4., 6., 2., 2., 0., 0.)),
            ("HexNAc", comp(8., 13., 1., 5., 0., 0.)),
            ("Hex", comp(6., 10., 0., 5., 0., 0.)),
            ("Palmitoyl", comp(16., 30., 0., 1., 0., 0.)),
            ("Farnesyl", comp(15., 24., 0., 0., 0., 0.)),
            ("GeranylGeranyl", comp(20., 32., 0., 0., 0., 0.)),
            ("Hydroxyfarnesyl", comp(15., 24., 0., 1., 0., 0.)),
            ("Biotin", comp(10., 14., 2., 2., 1., 0.)),
            ("BITC", comp(8., 7., 1., 0., 1., 0.)),
        ];
        let cat = modifications();
        assert_eq!(
            cat.len(),
            expected.len(),
            "every catalogue entry has a composition here"
        );
        for (name, mass) in expected {
            let m = unimod_mass(name).unwrap_or_else(|| panic!("{name} missing"));
            assert!(
                (m - mass).abs() < 1e-5,
                "{name}: catalogue {m}, composition {mass}"
            );
        }
        let mut names: Vec<&str> = cat.iter().map(|m| m.name.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), cat.len(), "names are unique");
        for m in cat {
            assert!(!m.residues.is_empty(), "{} offers no residue", m.name);
            for r in m.residues.bytes() {
                assert!(
                    crate::constants::residue_mass(r).is_some(),
                    "{} lists unknown residue {}",
                    m.name,
                    r as char
                );
            }
        }
    }

    #[test]
    fn fragment_size_is_16_bytes_and_copy() {
        assert_eq!(std::mem::size_of::<Fragment>(), 16);
        let f = Fragment {
            mz: 324.155_397_352,
            ordinal: 3,
            charge: 1,
            ion_type: IonType::B,
        };
        let f_copy = f;
        assert_eq!(f, f_copy);
        assert_eq!(frag_name(f.ion_type, f.ordinal, f.charge), f.name());
        let f2 = Fragment {
            mz: 352.160_876_674,
            ordinal: 6,
            charge: 2,
            ion_type: IonType::Y,
        };
        assert_eq!(frag_name(f2.ion_type, f2.ordinal, f2.charge), f2.name());
        assert_eq!(f2.name(), "y6^2");
    }

    #[test]
    fn parse_peptidoform_into_reuses_buffers_and_matches_owned() {
        let mut reusable = ParsedPeptidoform::default();
        let mut frag_buf = Vec::new();
        let samples = [
            "PEPTIDEK",
            "[Acetyl]-M[Oxidation]C[Carbamidomethyl]PEPTIDEK-[+10.5]",
            "SAMPLER",
        ];
        // Parse the longest peptide first, then verify capacity does not shrink/grow
        // for a shorter one and error recovery cleanly clears stale state.
        let longest = samples[1];
        parse_peptidoform_into(longest, &mut reusable).unwrap();
        let cap_res = reusable.residues.capacity();
        let cap_mods = reusable.mods.capacity();
        assert!(cap_res >= 10 && cap_mods >= 10);

        assert!(parse_peptidoform_into("PEP[NoSuchMod]TIDE", &mut reusable).is_err());

        for s in samples {
            parse_peptidoform_into(s, &mut reusable).unwrap();
            let owned = parse_peptidoform(s).unwrap();
            assert_eq!(reusable.residues, owned.residues, "{s}");
            assert_eq!(reusable.mods.len(), owned.mods.len(), "{s}");
            for (&a, &b) in reusable.mods.iter().zip(&owned.mods) {
                assert_eq!(a.to_bits(), b.to_bits(), "{s}");
            }
            assert_eq!(
                reusable.n_term_mod.to_bits(),
                owned.n_term_mod.to_bits(),
                "{s}"
            );
            assert_eq!(
                reusable.c_term_mod.to_bits(),
                owned.c_term_mod.to_bits(),
                "{s}"
            );
            assert_eq!(
                reusable.precursor_mz(2).to_bits(),
                owned.precursor_mz(2).to_bits(),
                "{s}"
            );
            reusable.fragments_into(&[1, 2], &mut frag_buf);
            let owned_frags = owned.fragments(&[1, 2]);
            assert_eq!(frag_buf.len(), owned_frags.len(), "{s}");
            for (a, b) in frag_buf.iter().zip(&owned_frags) {
                assert_eq!(a.mz.to_bits(), b.mz.to_bits(), "{s}");
                assert_eq!(a.ordinal, b.ordinal, "{s}");
                assert_eq!(a.charge, b.charge, "{s}");
                assert_eq!(a.ion_type, b.ion_type, "{s}");
            }
            assert_eq!(reusable.residues.capacity(), cap_res);
            assert_eq!(reusable.mods.capacity(), cap_mods);
        }

        // Empty charge list clears `frag_buf` cleanly.
        reusable.fragments_into(&[], &mut frag_buf);
        assert!(frag_buf.is_empty());
    }

    #[test]
    fn residue_mass_lut_matches_constants_for_all_bytes() {
        for b in 0u8..=255 {
            if let Some(m) = crate::constants::residue_mass(b) {
                assert_eq!(
                    validated_residue_mass(b).to_bits(),
                    m.to_bits(),
                    "byte {b} ({:?})",
                    b as char
                );
            }
        }
        for b in b'a'..=b'z' {
            if let Some(m) = crate::constants::residue_mass(b) {
                assert_eq!(validated_residue_mass(b).to_bits(), m.to_bits());
            }
        }
    }

    #[test]
    fn ion_mz_fast_is_bit_identical_to_formula() {
        let masses = [
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            0.0,
            -0.0,
            100.0,
            227.102_633_477,
            799.359_964_289,
            1500.5,
            5000.0,
            1e15,
            f64::INFINITY,
        ];
        for m in masses {
            for z in [1, 2, 3, 4, 5] {
                let want = (m + z as f64 * PROTON) / z as f64;
                assert_eq!(ion_mz_fast(m, z).to_bits(), want.to_bits(), "m={m} z={z}");
            }
        }
    }

    #[test]
    fn has_fragments_and_fragments_into_agree_at_boundary_lengths() {
        let cases = [
            ParsedPeptidoform::default(),
            parse_peptidoform("A").unwrap(),
            parse_peptidoform("AK").unwrap(),
            parse_peptidoform("AKR").unwrap(),
            parse_peptidoform("AKRG").unwrap(),
            parse_peptidoform("PEPTIDE").unwrap(),
        ];
        let mut buf = Vec::new();
        for p in &cases {
            let expected = p.residues.len() >= 3;
            assert_eq!(p.has_fragments(), expected);
            p.fragments_into(&[1], &mut buf);
            assert_eq!(buf.is_empty(), !expected);
            p.fragments_into(&[1, 2], &mut buf);
            assert_eq!(buf.is_empty(), !expected);
            p.fragments_into(&[], &mut buf);
            assert!(buf.is_empty());
        }
    }

    #[test]
    fn fragments_by_basic_sites_into_matches_filter_reference() {
        let peps = [
            "A",
            "AK",
            "AKR",
            "PEPTIDE",
            "AAAKAAR",
            "RHKRHK",
            "[Acetyl]-H[+10]KRPEK-[+5]",
        ];
        let mut fast = Vec::new();
        let mut ref_buf = Vec::new();
        let mut charges = Vec::new();
        // Start with the peptide with the most fragments ("RHKRHK" at z=6 yields 33)
        // so buffer capacity reuse is verified across every subsequent call.
        let largest = parse_peptidoform("RHKRHK").unwrap();
        largest.fragments_by_basic_sites_into(6, &mut fast);
        let cap_initial = fast.capacity();
        for pep in peps {
            let parsed = parse_peptidoform(pep).unwrap();
            for z in [0, 1, 2, 3, 4, 6] {
                parsed.fragments_by_basic_sites_into(z, &mut fast);
                let max_z = (1 + parsed.basic_residue_count() as i32).min(z).max(1);
                charges.clear();
                charges.extend(1..=max_z);
                parsed.fragments_into(&charges, &mut ref_buf);
                ref_buf.retain(|f| {
                    i32::from(f.charge)
                        <= 1 + parsed.fragment_basic_sites(f.ion_type, f.ordinal as usize) as i32
                });
                assert_eq!(fast.len(), ref_buf.len(), "pep={pep} z={z}");
                for (a, b) in fast.iter().zip(&ref_buf) {
                    assert_eq!(a.ion_type, b.ion_type, "pep={pep} z={z}");
                    assert_eq!(a.ordinal, b.ordinal, "pep={pep} z={z}");
                    assert_eq!(a.charge, b.charge, "pep={pep} z={z}");
                    assert_eq!(a.mz.to_bits(), b.mz.to_bits(), "pep={pep} z={z}");
                }
                assert_eq!(fast.capacity(), cap_initial, "capacity reused");
            }
        }
    }

    #[test]
    fn frag_name_cow_matches_format_across_cache_and_fallback() {
        assert_eq!(IonType::B.as_str(), "b");
        assert_eq!(IonType::Y.as_str(), "y");
        let ordinals = [0u32, 1, 2, 9, 10, 99, 100, 127, 128, 65_535];
        let charges = [-1i16, 0, 1, 2, 8, 9, 32_767];
        for ion in [IonType::B, IonType::Y] {
            for &ord in &ordinals {
                for &chg in &charges {
                    let cow = frag_name_cow(ion, ord, chg);
                    let want_borrowed = (1..=127).contains(&ord) && (1..=8).contains(&chg);
                    assert_eq!(
                        matches!(cow, Cow::Borrowed(_)),
                        want_borrowed,
                        "ion={ion:?} ord={ord} chg={chg}"
                    );
                    let want = format_frag_name(ion, ord, chg);
                    assert_eq!(cow.as_ref(), want);
                    assert_eq!(frag_name(ion, ord, chg), want);
                }
            }
        }
    }
}
