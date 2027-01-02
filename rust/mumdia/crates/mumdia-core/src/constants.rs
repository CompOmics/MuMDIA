//! Physical constants, defined once (docs/14_build_test_deploy_gotchas.md).
//!
//! Values are standard monoisotopic atomic/particle masses (public-domain
//! physical facts derived from CODATA / AME atomic masses). No coefficient
//! vector or table is copied from another proteomics implementation
//! (clean-room boundary, docs/14_build_test_deploy_gotchas.md).

/// Proton mass in Da. MuMDIA uses the physically correct proton mass, not
/// DIA-NN's H-atom value 1.007825035 (docs/18_findings_and_decisions.md).
pub const PROTON: f64 = 1.007_276_466_812;

/// The marker in front of a decoy's peptidoform and protein. It is not part of the sequence,
/// so every reader that parses a peptidoform strips it first ([`strip_decoy_prefix`]).
pub const DECOY_PREFIX: &str = "DECOY_";

/// `s` without a leading [`DECOY_PREFIX`]; `s` itself when it carries none.
pub fn strip_decoy_prefix(s: &str) -> &str {
    s.strip_prefix(DECOY_PREFIX).unwrap_or(s)
}

/// Oldest DeepLC the engine accepts, as (major, minor, patch). The default retention-time
/// workflow is prediction plus per-run LOESS calibration with no fine-tune, and that rests
/// on the base model being good: 4.0.0a2 memorised anchors (in-sample 15.9 s against
/// held-out 195 s residuals, docs/08 section 4b) and would silently degrade every window
/// under that default. Enforced by interpreter discovery, `doctor`, and the two DeepLC
/// worker scripts.
///
/// Raised from 4.1.1 to 4.4.0 for `rt_im_train.multihead_calibration`, which needs
/// `deeplc.calibration.MultiHeadRidgeCalibration` and the lazy head source
/// `predict_and_calibrate` uses to avoid materialising all 6,543 head columns. 4.1.1 has
/// neither: its `calibrate` picks a single best-correlating head.
///
/// Raised from 4.4.0 to 4.5.0 on 2026-09-28 for `rt_im_train.deeplc_projection_cache`, on
/// by default since then, which reads the factored prediction matrix (`deeplc._factored`)
/// that 4.5.0 added; on 4.4.x the default cache did nothing. Measured before the floor
/// moved in docs/08 section 4e.
///
/// Raised from 4.5.0 to 4.6.1 on 2026-12-29 for `deeplc.calibration.LatentIRLSCalibration`,
/// added in 4.6.0. 4.6.0 itself is refused because its retrained default model had a 3 to
/// 36 % higher median error than the one of 4.5.x on 17 datasets under the same calibration;
/// 4.6.1 has the 4.5.x model as its default again.
pub const MIN_DEEPLC_VERSION: (u32, u32, u32) = (4, 6, 1);

/// Oldest IM2Deep the engine accepts, as (major, minor, patch). 2.x provides the
/// `im2deep.predict` and `im2deep.ccs2im` calls `scripts/im2deep_worker.py` makes; 1.x had a
/// different module layout. Enforced by interpreter discovery, `doctor`, the sidecar launch
/// and the worker itself.
pub const MIN_IM2DEEP_VERSION: (u32, u32, u32) = (2, 0, 0);

/// Mason-Schamp conversion between a collisional cross section and reduced ion mobility
/// in N2, with the constants IM2Deep uses (gas mass 28.013 Da, 31.85 degC, and the summary
/// constant 18509.8632163405). The ion mass is taken as `mz * z`, as IM2Deep takes it, so a
/// CCS computed here and one computed by the worker agree to rounding.
const CCS_SUMMARY: f64 = 18_509.863_216_340_5;
const CCS_GAS_MASS_N2: f64 = 28.013;
const CCS_TEMP_K: f64 = 31.85 + 273.15;

fn ccs_factor(mz: f64, charge: i32) -> f64 {
    let m = mz * charge as f64;
    let reduced_mass = m * CCS_GAS_MASS_N2 / (m + CCS_GAS_MASS_N2);
    CCS_SUMMARY * charge as f64 / (reduced_mass * CCS_TEMP_K).sqrt()
}

/// Collisional cross section (A^2) from reduced ion mobility 1/K0 (V s cm^-2).
pub fn im_to_ccs(im: f64, mz: f64, charge: i32) -> f64 {
    ccs_factor(mz, charge) * im
}

/// Reduced ion mobility 1/K0 (V s cm^-2) from a collisional cross section (A^2).
pub fn ccs_to_im(ccs: f64, mz: f64, charge: i32) -> f64 {
    ccs / ccs_factor(mz, charge)
}

/// Parse a PEP 440-ish version string's leading numeric components. Pre-release suffixes
/// ("4.0.0a2") are dropped, so "4.1.1rc1" compares as 4.1.1; anything unparsable is None.
pub fn parse_version3(s: &str) -> Option<(u32, u32, u32)> {
    let mut parts = [0u32; 3];
    for (i, piece) in s.trim().split('.').take(3).enumerate() {
        let digits: String = piece.chars().take_while(|c| c.is_ascii_digit()).collect();
        if digits.is_empty() {
            return if i == 0 {
                None
            } else {
                Some((parts[0], parts[1], parts[2]))
            };
        }
        parts[i] = digits.parse().ok()?;
    }
    Some((parts[0], parts[1], parts[2]))
}

/// Monoisotopic mass of a neutral water molecule (H2O), Da.
pub const WATER: f64 = 18.010_564_684;

/// Mass difference between two adjacent isotope peaks of a peptide (Da): the
/// true 13C - 12C mass difference (13.003_354_835 - 12 = 1.003_354_835), used as
/// the isotope-peak spacing for MS1 envelope extraction. Public physical fact
/// (AME2020 atomic masses); not copied from any proteomics implementation.
pub const ISOTOPE_SPACING: f64 = 1.003_354_835;

/// Expected heavy isotopes per dalton of peptide neutral mass in the Poisson-averagine
/// isotope model (`lambda = AVERAGINE_LAMBDA_PER_DA * mass`): the MS1 isotope-envelope
/// features and the precursor envelope of the Q1 calibration (`stages::q1cal`).
pub const AVERAGINE_LAMBDA_PER_DA: f64 = 0.000_594;

/// The Poisson-averagine abundances of the isotopes M+0 .. M+(n-1) of a peptide of neutral
/// mass `mass` (Da), normalised to sum 1 over those `n`.
pub fn averagine_isotopes(mass: f64, n: usize) -> Vec<f64> {
    let lambda = (AVERAGINE_LAMBDA_PER_DA * mass).max(0.0);
    let mut v = Vec::with_capacity(n);
    let mut t = (-lambda).exp();
    for k in 0..n {
        if k > 0 {
            t *= lambda / k as f64;
        }
        v.push(t);
    }
    let s: f64 = v.iter().sum();
    if s > 0.0 {
        for x in &mut v {
            *x /= s;
        }
    }
    v
}

/// Monoisotopic residue mass in Da for a standard amino acid, or `None` for
/// residues MuMDIA treats as ambiguous (B, J, O, U, X, Z).
pub fn residue_mass(aa: u8) -> Option<f64> {
    let m = match aa.to_ascii_uppercase() {
        b'G' => 57.021_463_735,
        b'A' => 71.037_113_805,
        b'S' => 87.032_028_435,
        b'P' => 97.052_763_875,
        b'V' => 99.068_413_945,
        b'T' => 101.047_678_505,
        b'C' => 103.009_184_505,
        b'L' => 113.084_064_015,
        b'I' => 113.084_064_015,
        b'N' => 114.042_927_470,
        b'D' => 115.026_943_065,
        b'Q' => 128.058_577_540,
        b'K' => 128.094_963_050,
        b'E' => 129.042_593_135,
        b'M' => 131.040_484_645,
        b'H' => 137.058_911_875,
        b'F' => 147.068_413_945,
        b'R' => 156.101_111_050,
        b'Y' => 163.063_328_575,
        b'W' => 186.079_312_980,
        _ => return None,
    };
    Some(m)
}

/// True for the 20 standard amino acids MuMDIA enumerates.
pub fn is_standard_residue(aa: u8) -> bool {
    residue_mass(aa).is_some()
}

/// Convert a neutral monoisotopic mass to m/z at the given charge.
#[inline]
pub fn mass_to_mz(neutral_mass: f64, charge: i32) -> f64 {
    (neutral_mass + charge as f64 * PROTON) / charge as f64
}

/// ppm difference of `observed` relative to `theoretical`.
#[inline]
pub fn ppm_diff(observed: f64, theoretical: f64) -> f64 {
    1e6 * (observed - theoretical) / theoretical
}

/// Lower/upper m/z bounds of a `tol` ppm window around `mz`, in f64.
#[inline]
pub fn ppm_bounds(mz: f64, tol_ppm: f64) -> (f64, f64) {
    let d = mz * tol_ppm * 1e-6;
    (mz - d, mz + d)
}

/// Canonical within-tolerance predicate for the fragment index
/// (docs/06_predict_frag_index_matchers.md): multiplicative, symmetric relative to
/// the SMALLER mass. Two m/z values are within tolerance iff
/// `hi - lo <= tol_ppm*1e-6 * lo`, equivalently `hi/lo <= 1 + delta`, equivalently
/// `ln(hi) - ln(lo) <= ln(1 + delta)` (the last form is what makes log-space
/// binning exact). Computed in f64; f32-stored m/z is widened by the caller. This
/// is a min-relative form and differs at the tolerance edge from the query-relative
/// [`ppm_bounds`] and the theoretical-relative [`ppm_diff`]; it is the predicate the
/// log-bin +/-1 probe is proven exact against.
///
/// Non-finite input returns `false`. `f64::min`/`max` return the *non-NaN* operand, so
/// without the guard `within_ppm(NaN, b, tol)` collapses to `0.0 <= tol*1e-6*b`, which is
/// true for any positive `b`: one NULL m/z in a fragment table would make every peak
/// "verify" against it and fabricate matched-fragment counts. Library load now rejects
/// non-finite m/z outright, so this is the second line of defence rather than the first.
#[inline]
pub fn within_ppm(a: f64, b: f64, tol_ppm: f64) -> bool {
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    let lo = a.min(b);
    let hi = a.max(b);
    hi - lo <= tol_ppm * 1e-6 * lo
}

#[cfg(test)]
mod decoy_prefix_tests {
    use super::strip_decoy_prefix;

    #[test]
    fn only_a_leading_marker_is_stripped_and_only_once() {
        assert_eq!(strip_decoy_prefix("DECOY_PEPTIDEK"), "PEPTIDEK");
        assert_eq!(strip_decoy_prefix("PEPTIDEK"), "PEPTIDEK");
        assert_eq!(strip_decoy_prefix("DECOY_DECOY_K"), "DECOY_K");
        assert_eq!(strip_decoy_prefix("PEPDECOY_K"), "PEPDECOY_K");
        assert_eq!(strip_decoy_prefix(""), "");
    }
}

#[cfg(test)]
mod ppm_tests {
    use super::within_ppm;

    #[test]
    fn within_ppm_three_forms_agree() {
        let delta = 20.0f64 * 1e-6;
        // points chosen away from the exact 20 ppm boundary (8, 10, 50, 28.6 ppm)
        // so the three algebraic forms round identically
        let cases: [(f64, f64); 4] = [
            (500.0, 500.004),
            (1000.0, 1000.01),
            (1999.9, 2000.0),
            (700.0, 700.02),
        ];
        for &(a, b) in &cases {
            let lo = a.min(b);
            let hi = a.max(b);
            let f_sub = hi - lo <= delta * lo;
            let f_ratio = hi / lo <= 1.0 + delta;
            let f_log = hi.ln() - lo.ln() <= (1.0 + delta).ln();
            assert_eq!(f_sub, within_ppm(a, b, 20.0));
            // ratio and sub forms are algebraically identical
            assert_eq!(f_sub, f_ratio, "sub vs ratio at ({a},{b})");
            // log form agrees except within fp epsilon of the exact edge; our
            // sample points are chosen away from the exact boundary
            assert_eq!(f_sub, f_log, "sub vs log at ({a},{b})");
        }
    }

    #[test]
    fn within_ppm_edges() {
        // exactly at the edge (hi-lo == delta*lo) is inclusive
        let lo = 1000.0;
        let hi = lo + 10.0 * 1e-6 * lo; // 10 ppm above
        assert!(within_ppm(lo, hi, 10.0));
        assert!(!within_ppm(lo, hi, 9.9));
        assert!(within_ppm(hi, lo, 10.0)); // symmetric in argument order
    }

    #[test]
    fn within_ppm_rejects_non_finite() {
        // `f64::min`/`max` return the non-NaN operand, so without the guard this
        // collapsed to `0.0 <= tol*1e-6*b`, i.e. TRUE for any positive b. This is the
        // canonical predicate the whole fragment-index verify path uses, so one NULL m/z
        // in a fragment table would have made every low-m/z peak "verify" against it and
        // fabricated matched-fragment counts.
        assert!(!within_ppm(f64::NAN, 500.0, 20.0));
        assert!(!within_ppm(500.0, f64::NAN, 20.0));
        assert!(!within_ppm(f64::INFINITY, 500.0, 20.0));
        assert!(!within_ppm(f64::NEG_INFINITY, 500.0, 20.0));
        assert!(!within_ppm(f64::NAN, f64::NAN, 20.0));
        // Finite behaviour is unchanged.
        assert!(within_ppm(500.0, 500.005, 20.0));
        assert!(!within_ppm(500.0, 500.5, 20.0));
    }
}

#[cfg(test)]
mod version_tests {
    use super::*;

    #[test]
    fn parse_version3_handles_release_prerelease_and_junk() {
        assert_eq!(parse_version3("4.1.1"), Some((4, 1, 1)));
        assert_eq!(
            parse_version3(
                "4.2.0
"
            ),
            Some((4, 2, 0))
        );
        assert_eq!(parse_version3("4.0.0a2"), Some((4, 0, 0)));
        assert_eq!(parse_version3("4.1"), Some((4, 1, 0)));
        assert_eq!(parse_version3("4.1.1rc1"), Some((4, 1, 1)));
        assert_eq!(parse_version3("dev"), None);
        assert!(parse_version3("4.0.0a2").unwrap() < MIN_DEEPLC_VERSION);
        assert!(parse_version3("4.1.1").unwrap() < MIN_DEEPLC_VERSION);
        assert!(parse_version3("4.3.0").unwrap() < MIN_DEEPLC_VERSION);
        assert!(parse_version3("4.4.0").unwrap() < MIN_DEEPLC_VERSION);
        assert!(parse_version3("4.5.0").unwrap() < MIN_DEEPLC_VERSION);
        assert!(parse_version3("4.5.1").unwrap() < MIN_DEEPLC_VERSION);
        assert!(parse_version3("4.6.1").unwrap() >= MIN_DEEPLC_VERSION);
        assert!(parse_version3("4.6.1").unwrap() >= MIN_DEEPLC_VERSION);
        assert!(parse_version3("1.1.0").unwrap() < MIN_IM2DEEP_VERSION);
        assert!(parse_version3("2.0.0").unwrap() >= MIN_IM2DEEP_VERSION);
        assert!(parse_version3("2.0.2").unwrap() >= MIN_IM2DEEP_VERSION);
    }

    #[test]
    fn ccs_conversion_matches_im2deep() {
        // Reference values from `im2deep.im2ccs` 2.0.2.
        for (im, mz, z, ccs) in [
            (0.7, 500.0, 2, 284.250_225_658_435_9),
            (0.95, 812.4321, 3, 573.984_125_660_762_2),
            (1.21, 1103.55, 2, 487.671_731_593_510_5),
        ] {
            assert!((im_to_ccs(im, mz, z) - ccs).abs() < 1e-9, "{im} {mz} {z}");
            assert!((ccs_to_im(ccs, mz, z) - im).abs() < 1e-12);
        }
    }
}
