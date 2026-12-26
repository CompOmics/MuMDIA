//! SCIEX ZT Scan DIA input, recognised before a search (docs/37_ztscan.md, "Automatic for ZT
//! Scan files").
//!
//! This is the single gate of the ZT Scan analysis. An input is a ZT Scan run when the
//! isolation census `convert` refuses by (`stages::convert::IsolationCensus`, the `isolation`
//! block of `mumdia peak-census`) says that its MS2 spectra each name an isolation target and
//! no window, in the layout of a scanning quadrupole: many distinct targets, repeating cycle
//! after cycle, in steps far finer than any isolation window, or in coarser steps when the
//! spectra of its first cycles show a window that slides (`convert::Q1Profile`). A file that
//! states each position of such a sweep as a window of one step is one as well. Such a file is what `convert`
//! reads into spectra_ms2 v3, the version that records the Q1 sweep (`q1_cycle`, `q1_step`)
//! every key of the analysis reads; no other input is ever given the analysis.
//!
//! `run` and `run-experiment` probe every input once, before the configuration is hashed, and
//! resolve the automatic keys from the answer ([`Config::resolve_ztscan`]): on when every
//! input is a ZT Scan run, off otherwise, so every other search runs exactly as before.
//! `mumdia convert` probes its input for the half-width alone.

use anyhow::Result;
use mumdia_core::config::{Config, ModPosition, ZtScanInputs};
use tracing::{debug, info, warn};

use crate::stages::convert::{self, IsolationCensus};

/// Spectra read from the head of each input: the sample `convert` decides its refusal on
/// (10,000 spectra, 15 cycles of the 663-step K562 method), as the desktop application's
/// census reads it.
pub const PROBE_SPECTRA: usize = 10_000;

/// MS2 spectra that settle a file whose MS2 spectra state their windows (or isolate nothing):
/// when none of the first this many names a target alone, the file is not a ZT Scan run.
const PLAIN_MS2: usize = 64;

/// Ceiling on concurrent startup probes in [`detect`] (`ZTS-09`).
/// Bounds peak startup Q1-sampling memory to `8 * 96 MB = 768 MB` on wide runs.
const MAX_DETECT_THREADS: usize = 8;

/// What one input is, for the ZT Scan analysis.
#[derive(Clone, Debug, PartialEq)]
pub enum InputKind {
    /// A SCIEX ZT Scan DIA run (a scanning quadrupole whose spectra name their targets only).
    ZtScan(ZtLayout),
    /// MS2 spectra that name differing targets and no offsets, in a layout that is not a
    /// scanning quadrupole: `convert` refuses such a file without a half-width.
    TargetOnly,
    /// Every other input: windows with offsets, all-ion spectra, a diaPASEF `.d`, a Thermo
    /// `.raw` read natively, a file that cannot be read.
    Other,
}

/// The sweep of a ZT Scan run, as the census read it.
#[derive(Clone, Debug, PartialEq)]
pub struct ZtLayout {
    /// The half-width the census suggests (five steps wide, rounded to 0.05 m/z).
    pub half_width: f64,
    /// Distinct quadrupole positions.
    pub positions: usize,
    /// The lowest and highest position and the median step, m/z.
    pub lowest_target: f64,
    pub highest_target: f64,
    pub step: f64,
    /// The width of the transmission window measured on the file's first cycles, in steps
    /// (`convert::Q1Profile`); `None` when the head of the file had too few fragment peaks.
    pub measured_width_steps: Option<f64>,
}

/// One probed input.
pub struct Probe {
    pub path: String,
    pub kind: InputKind,
    census: Option<IsolationCensus>,
    /// The sweep of a file whose steps are too coarse for the layout to decide and whose head
    /// had too few fragment peaks to measure: [`detect`] reads it as a measured input of the
    /// same sweep.
    unmeasured: Option<ZtLayout>,
}

impl Probe {
    /// The census's refusal of a [`InputKind::TargetOnly`] file, as `convert` words it.
    fn refusal(&self) -> anyhow::Error {
        match &self.census {
            Some(c) => c.refusal(&self.path),
            None => anyhow::anyhow!("{}: not a ZT Scan run", self.path),
        }
    }
}

/// Probe one input. Only an mzML is read (its first [`PROBE_SPECTRA`] spectra, metadata only;
/// a file that states its windows is settled after its first 64 MS2 spectra, and the peaks
/// of the first cycles are read for a file whose layout is a sweep's); a diaPASEF
/// `.d` and a natively read Thermo `.raw` are never ZT Scan runs, and a vendor file reaches a
/// search only converted to mzML. A file that cannot be read is [`InputKind::Other`]: the
/// search's own checks report it.
pub fn probe(path: &str) -> Probe {
    probe_inner(path, false)
}

fn probe_inner(path: &str, keep_census: bool) -> Probe {
    let other = |census, unmeasured| Probe {
        path: path.to_string(),
        kind: InputKind::Other,
        census,
        unmeasured,
    };
    if crate::instrument::input_has_im(path)
        || crate::raw::detect(path) != crate::raw::Vendor::MzMl
        || !std::path::Path::new(path).is_file()
    {
        return other(None, None);
    }
    let census = convert::census_of_head(path, PROBE_SPECTRA, PLAIN_MS2);
    let d = census.decision();
    let unmeasured =
        d.unmeasured_sweep.map(
            |(positions, lowest_target, highest_target, step)| ZtLayout {
                half_width: 0.0,
                positions,
                lowest_target,
                highest_target,
                step,
                measured_width_steps: None,
            },
        );
    let Some(kind) = refused_kind(&d) else {
        return other(keep_census.then_some(census), unmeasured);
    };
    let census = if keep_census || kind == InputKind::TargetOnly {
        Some(census)
    } else {
        None
    };
    Probe {
        path: path.to_string(),
        kind,
        census,
        unmeasured,
    }
}

/// What a census decision makes of a file `convert` refuses (`None` for one it reads): a ZT
/// Scan run when the census suggests a half-width to read it with, and a file to refuse
/// otherwise. A suggestion of 0 is none: it is rounded to 0.05 m/z, so a sweep stepping under
/// 0.01 m/z rounds to no window at all, and spectra read with it would isolate nothing.
fn refused_kind(d: &convert::IsolationDecision) -> Option<InputKind> {
    if !d.convert_refuses && !d.offset_bins {
        return None;
    }
    Some(match d.suggested_half_width {
        Some(half_width) if half_width > 0.0 => InputKind::ZtScan(ZtLayout {
            half_width,
            positions: d.positions,
            lowest_target: d.lowest_target.unwrap_or(0.0),
            highest_target: d.highest_target.unwrap_or(0.0),
            step: d.median_step.unwrap_or(0.0),
            measured_width_steps: d.q1_profile.map(|p| p.equivalent_width),
        }),
        // A file `convert` reads that is no ZT Scan run after all (the census suggests no
        // half-width for its sweep): stepped windows, as it states.
        _ if !d.convert_refuses => return None,
        _ => InputKind::TargetOnly,
    })
}

/// What the inputs of a search are.
pub struct Detection {
    /// What [`Config::resolve_ztscan`] resolves from.
    pub inputs: ZtScanInputs,
    /// Every input, in order.
    pub probes: Vec<Probe>,
}

impl Detection {
    /// The sweeps of the ZT Scan inputs.
    pub fn layouts(&self) -> Vec<&ZtLayout> {
        self.probes
            .iter()
            .filter_map(|p| match &p.kind {
                InputKind::ZtScan(l) => Some(l),
                _ => None,
            })
            .collect()
    }
}

/// Probe every input (concurrently) and classify the search. `half_width_set`: the
/// configuration sets `convert.isolation_half_width` itself. Without it, an input whose spectra
/// name differing targets and no offsets in a layout that is not a scanning quadrupole is
/// refused here, as `convert` would refuse it, and ZT Scan inputs whose censuses suggest
/// different half-widths are refused, because one configuration reads them all.
pub fn detect(paths: &[String], half_width_set: bool) -> Result<Detection> {
    let limit = rayon::current_num_threads().clamp(1, MAX_DETECT_THREADS);
    let mut probes: Vec<Probe> = crate::sched::map_bounded(paths, limit, |p| Ok(probe(p)))?;
    adopt_measured_sweeps(&mut probes);
    if !half_width_set {
        if let Some(p) = probes.iter().find(|p| p.kind == InputKind::TargetOnly) {
            return Err(p.refusal());
        }
    }
    let zt: Vec<(&str, f64)> = probes
        .iter()
        .filter_map(|p| match &p.kind {
            InputKind::ZtScan(l) => Some((p.path.as_str(), l.half_width)),
            _ => None,
        })
        .collect();
    let inputs = match zt.first() {
        None => ZtScanInputs::None,
        Some(&(_, half_width)) => {
            if !half_width_set && zt.iter().any(|&(_, h)| h != half_width) {
                let each: Vec<String> = zt.iter().map(|(p, h)| format!("{p}: {h} m/z")).collect();
                anyhow::bail!(
                    "the SCIEX ZT Scan DIA inputs of this search suggest different Q1 \
                     half-widths ({}): their methods differ, and one configuration reads them \
                     all. Set convert.isolation_half_width to half of the Q1 window, or search \
                     the files of each method separately (docs/37_ztscan.md, section 2).",
                    each.join("; ")
                );
            }
            if zt.len() == probes.len() {
                ZtScanInputs::All { half_width }
            } else {
                ZtScanInputs::Mixed {
                    half_width,
                    zt: zt.len(),
                    total: probes.len(),
                }
            }
        }
    };
    Ok(Detection { inputs, probes })
}

/// An input whose sweep could not be measured (steps of 1.5 m/z or more, and too few fragment
/// peaks in its first cycles: a blank, or a very low load) is the kind of an input of the same
/// search with the same sweep that was measured: the same number of positions, the same step
/// within 1% and the same first target within one step. Files of one method share the sweep,
/// and one that cannot be measured must not switch the analysis off for the others.
fn adopt_measured_sweeps(probes: &mut [Probe]) {
    let measured: Vec<ZtLayout> = probes
        .iter()
        .filter_map(|p| match &p.kind {
            InputKind::ZtScan(l) => Some(l.clone()),
            _ => None,
        })
        .collect();
    for p in probes.iter_mut() {
        let Some(u) = &p.unmeasured else { continue };
        if matches!(p.kind, InputKind::ZtScan(_)) {
            continue;
        }
        let same = measured.iter().find(|l| {
            l.positions == u.positions
                && (l.step - u.step).abs() <= 0.01 * l.step
                && (l.lowest_target - u.lowest_target).abs() <= l.step
        });
        if let Some(l) = same {
            warn!(
                "{}: the first cycles have too few fragment peaks to measure the Q1 window \
                 ({} positions, {:.4} m/z apart); read as a SCIEX ZT Scan DIA run like the \
                 input of this search with the same sweep",
                p.path, u.positions, u.step
            );
            p.kind = InputKind::ZtScan(ZtLayout {
                lowest_target: u.lowest_target,
                highest_target: u.highest_target,
                step: u.step,
                measured_width_steps: None,
                ..l.clone()
            });
        }
    }
}

/// Detect what the inputs are, resolve the automatic keys of the ZT Scan analysis in `cfg`
/// ([`Config::resolve_ztscan`]) and say what was decided. `run` and `run-experiment` call it
/// once, before the configuration is hashed. `library_input`: the search reads an imported
/// library, whose search space was decided when it was built; for a library built from the
/// FASTA the settings measured on ZT Scan are recommended where the configuration differs
/// from them (never applied: [`fasta_library_advice`]).
pub fn resolve(
    cfg: &mut Config,
    paths: &[String],
    library_input: bool,
    caller: &str,
) -> Result<Detection> {
    let d = detect(paths, cfg.convert.isolation_half_width.is_some())?;
    let notes = cfg
        .resolve_ztscan(d.inputs)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    match d.inputs {
        ZtScanInputs::None => debug!("{caller}: no input is a SCIEX ZT Scan DIA run"),
        ZtScanInputs::All { .. } => {
            let l = d.layouts()[0];
            info!(
                "{caller}: SCIEX ZT Scan DIA input ({} quadrupole positions from {:.1} to {:.1} \
                 m/z, {:.4} m/z apart{}): read with the Q1 half-width {} m/z, and the ZT Scan \
                 analysis is on: {} (docs/37_ztscan.md, \"Automatic for ZT Scan files\"; set a \
                 key to false to leave it out)",
                l.positions,
                l.lowest_target,
                l.highest_target,
                l.step,
                match l.measured_width_steps {
                    Some(w) => format!("; a fragment is seen at {w:.1} neighbouring positions"),
                    None => String::new(),
                },
                cfg.convert.isolation_half_width.unwrap_or(l.half_width),
                {
                    let on = cfg.ztscan_keys_on();
                    if on.is_empty() {
                        "no key".to_string()
                    } else {
                        on.join(", ")
                    }
                }
            );
        }
        ZtScanInputs::Mixed { .. } => {}
    }
    for n in &notes {
        warn!("{caller}: {n}");
    }
    if !library_input && !matches!(d.inputs, ZtScanInputs::None) {
        if let Some(advice) = fasta_library_advice(cfg, &d.layouts()) {
            warn!("{caller}: {advice}");
        }
    }
    Ok(d)
}

/// The library settings measured on ZT Scan (docs/37_ztscan.md, section 11), against a
/// configuration that builds its library from the FASTA: one line naming each setting that
/// differs, or `None` when none does. A recommendation, not a change: the settings were
/// measured with an imported library predicted by another predictor, not with the engine's
/// own digest and predictors, and a library built from the FASTA is the search's search
/// space and its cache key, which the configuration states. Deamidation of N or Q is named
/// as well (docs/37_ztscan.md, section 13).
pub fn fasta_library_advice(cfg: &Config, layouts: &[&ZtLayout]) -> Option<String> {
    let (dg, pf) = (&cfg.digest, &cfg.peptidoforms);
    let mut differ: Vec<String> = Vec::new();
    if dg.missed_cleavages != 1 {
        differ.push(format!(
            "digest.missed_cleavages 1 (here {})",
            dg.missed_cleavages
        ));
    }
    if (dg.min_len, dg.max_len) != (6, 40) {
        differ.push(format!(
            "digest.min_len 6 and max_len 40 (here {} and {})",
            dg.min_len, dg.max_len
        ));
    }
    if pf.charge_by_basic_residues || (pf.charge_min, pf.charge_max) != (1, 4) {
        differ.push(format!(
            "peptidoforms.charge_min 1 and charge_max 4 (here {} and {}{})",
            pf.charge_min,
            pf.charge_max,
            if pf.charge_by_basic_residues {
                ", by basic residues"
            } else {
                ""
            }
        ));
    }
    let has = |name: &str, residue: char, position: ModPosition| {
        pf.variable_mods
            .iter()
            .any(|m| m.name == name && m.residue == residue && m.position == position)
    };
    if !has("Oxidation", 'M', ModPosition::Anywhere) {
        differ.push("Oxidation on M among peptidoforms.variable_mods".to_string());
    }
    if !has("Acetyl", '*', ModPosition::ProteinNTerm) {
        differ.push(
            "Acetyl at the protein N-terminus (residue \"*\", position \"protein_n_term\") among \
             peptidoforms.variable_mods"
                .to_string(),
        );
    }
    if pf.max_variable_mods != 2 {
        differ.push(format!(
            "peptidoforms.max_variable_mods 2 (here {})",
            pf.max_variable_mods
        ));
    }
    let hw = cfg.convert.isolation_half_width;
    let lo = layouts
        .iter()
        .map(|l| l.lowest_target)
        .fold(f64::INFINITY, f64::min);
    let hi = layouts
        .iter()
        .map(|l| l.highest_target)
        .fold(f64::NEG_INFINITY, f64::max);
    if let (Some(hw), true) = (hw, lo.is_finite() && hi.is_finite()) {
        let (min, max) = ((lo - hw).floor(), (hi + hw).ceil());
        if pf.precursor_mz_min != Some(min) || pf.precursor_mz_max != Some(max) {
            differ.push(format!(
                "peptidoforms.precursor_mz_min {min} and precursor_mz_max {max}, the range the \
                 quadrupole sweeps"
            ));
        }
    }
    let deamidated = pf
        .variable_mods
        .iter()
        .chain(&pf.fixed_mods)
        .any(|m| m.name == "Deamidated" && (m.residue == 'N' || m.residue == 'Q'));
    if differ.is_empty() && !deamidated {
        return None;
    }
    let mut s = String::from("SCIEX ZT Scan DIA input with a library built from the FASTA.");
    if !differ.is_empty() {
        s.push_str(&format!(
            " The library settings measured on ZT Scan (docs/37_ztscan.md, section 11: +3.5% \
             precursors with an imported library) differ from this configuration: {}. The \
             engine does not change a FASTA library's search space by itself (it was measured \
             with another predictor's library, and the configuration states the search space \
             and its library cache key); set them in the configuration, as the desktop \
             application does with the ZT Scan analysis.",
            differ.join("; ")
        ));
    }
    if deamidated {
        s.push_str(
            " Deamidation of N or Q is in the search space: on ZT Scan the Q1 window passes the \
             whole isotope envelope, so a deamidated form (+0.984 Da) is matched by the 13C \
             isotope of the unmodified peptide eluting with it, which neither the decoys nor an \
             entrapment library detects; leave it out (docs/37_ztscan.md, section 13).",
        );
    }
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A refused file is a ZT Scan run only with a half-width to read it with: a suggestion
    /// that rounded to 0 (a sweep stepping under 0.01 m/z) is refused like a file without one.
    #[test]
    fn a_suggested_half_width_of_zero_is_no_zt_scan_run() {
        let d = |refuses: bool, half: Option<f64>| convert::IsolationDecision {
            ms2_spectra: 9_000,
            target_only: 9_000,
            convert_refuses: refuses,
            offset_bins: false,
            scanning_quadrupole: true,
            suggested_half_width: half,
            positions: 663,
            lowest_target: Some(394.2558),
            highest_target: Some(898.2707),
            median_step: Some(0.7614),
            q1_profile: None,
            unmeasured_sweep: None,
        };
        assert_eq!(
            refused_kind(&d(true, Some(1.9))),
            Some(InputKind::ZtScan(layout()))
        );
        assert_eq!(
            refused_kind(&d(true, Some(0.0))),
            Some(InputKind::TargetOnly)
        );
        assert_eq!(refused_kind(&d(true, None)), Some(InputKind::TargetOnly));
        assert_eq!(refused_kind(&d(false, Some(1.9))), None);
    }

    fn layout() -> ZtLayout {
        ZtLayout {
            half_width: 1.9,
            positions: 663,
            lowest_target: 394.2558,
            highest_target: 898.2707,
            step: 0.7614,
            measured_width_steps: None,
        }
    }

    /// The library advice names every setting a FASTA configuration differs in, and nothing
    /// for one built as measured.
    #[test]
    fn the_fasta_advice_names_what_differs_from_the_measured_library() {
        let mut cfg = Config::default();
        cfg.convert.isolation_half_width = Some(1.9);
        let l = layout();
        let a = fasta_library_advice(&cfg, &[&l]).expect("the defaults differ");
        for k in [
            "digest.missed_cleavages 1 (here 2)",
            "digest.min_len 6 and max_len 40 (here 5 and 50)",
            "charge_min 1 and charge_max 4 (here 2 and 3)",
            "Acetyl at the protein N-terminus",
            "max_variable_mods 2 (here 1)",
            "precursor_mz_min 392 and precursor_mz_max 901",
        ] {
            assert!(a.contains(k), "{k}: {a}");
        }
        assert!(!a.contains("Oxidation on M"), "{a}");
        assert!(!a.contains("Deamidation"), "{a}");
        let measured = Config::from_json(
            r#"{"digest":{"missed_cleavages":1,"min_len":6,"max_len":40},
                "peptidoforms":{"charge_min":1,"charge_max":4,"max_variable_mods":2,
                    "precursor_mz_min":392,"precursor_mz_max":901,
                    "variable_mods":[{"residue":"M","name":"Oxidation"},
                        {"residue":"*","name":"Acetyl","position":"protein_n_term"}]},
                "convert":{"isolation_half_width":1.9}}"#,
        )
        .unwrap();
        assert_eq!(fasta_library_advice(&measured, &[&l]), None);
        let mut deam = measured.clone();
        deam.peptidoforms
            .variable_mods
            .push(mumdia_core::config::ResidueMod {
                residue: 'N',
                name: "Deamidated".into(),
                position: ModPosition::Anywhere,
            });
        let a = fasta_library_advice(&deam, &[&l]).unwrap();
        assert!(a.contains("Deamidation of N or Q"), "{a}");
    }

    /// A missing file, a vendor path and a diaPASEF `.d` are never ZT Scan runs, and are not
    /// read.
    #[test]
    fn only_a_readable_mzml_is_probed() {
        for p in ["/no/such/file.mzML", "run.raw", "run.d", "run.wiff"] {
            assert_eq!(probe(p).kind, InputKind::Other, "{p}");
        }
        let d = detect(&["/no/such/file.mzML".to_string()], false).unwrap();
        assert_eq!(d.inputs, ZtScanInputs::None);
    }

    /// Real-data check of what a search makes of each file:
    /// `MUMDIA_BENCH_ZT_LIST=/path/list.txt cargo test --release -p mumdia --lib -- --ignored
    /// zt_probe_real --nocapture`, one mzML path a line. Prints one tab-separated line a
    /// file: the kind, the half-width, the measured Q1 profile and the layout.
    #[test]
    #[ignore]
    fn zt_probe_real_files() {
        let Ok(list) = std::env::var("MUMDIA_BENCH_ZT_LIST") else {
            return;
        };
        for path in std::fs::read_to_string(list).unwrap().lines() {
            let path = path.trim();
            if path.is_empty() {
                continue;
            }
            let t = std::time::Instant::now();
            let p = probe_inner(path, true);
            let j = p.census.as_ref().map(IsolationCensus::to_json);
            let g = |k: &str| j.as_ref().map(|j| j[k].to_string()).unwrap_or_default();
            let (kind, half) = match &p.kind {
                InputKind::ZtScan(l) => ("ZT", l.half_width.to_string()),
                InputKind::TargetOnly => ("TARGET_ONLY", String::new()),
                InputKind::Other => ("other", String::new()),
            };
            println!(
                "ZTPROBE\t{kind}\t{half}\t{}\t{}\t{}\t{}\t{:.1}s\t{path}",
                g("q1_profile"),
                g("unmeasured_sweep"),
                g("ms2_spectra"),
                g("layout"),
                t.elapsed().as_secs_f64()
            );
        }
    }

    #[test]
    fn probe_drops_census_for_non_target_only_inputs() {
        let dir = std::env::temp_dir().join(format!(
            "mumdia_ztscan_probe_census_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let make_mzml = |name: &str, targets: &[f64], offset: Option<f64>| -> String {
            let mut s = String::from(concat!(
                r#"<?xml version="1.0" encoding="utf-8"?>"#,
                "\n",
                r#"<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0" id="t">"#,
                r#"<cvList count="2">"#,
                r#"<cv id="MS" fullName="PSI-MS" URI="https://example.invalid/psi-ms.obo"/>"#,
                r#"<cv id="UO" fullName="UO" URI="https://example.invalid/unit.obo"/>"#,
                "</cvList>",
                "<fileDescription><fileContent>",
                r#"<cvParam cvRef="MS" accession="MS:1000579" name="MS1 spectrum" value=""/>"#,
                "</fileContent></fileDescription>",
                r#"<softwareList count="1"><software id="sw" version="1">"#,
                r#"<cvParam cvRef="MS" accession="MS:1000799" name="custom unreleased software tool" value="t"/>"#,
                "</software></softwareList>",
                r#"<instrumentConfigurationList count="1"><instrumentConfiguration id="IC1">"#,
                r#"<cvParam cvRef="MS" accession="MS:1000031" name="instrument model" value="synthetic"/>"#,
                "</instrumentConfiguration></instrumentConfigurationList>",
                r#"<dataProcessingList count="1"><dataProcessing id="DP1">"#,
                r#"<processingMethod order="1" softwareRef="sw">"#,
                r#"<cvParam cvRef="MS" accession="MS:1000544" name="Conversion to mzML" value=""/>"#,
                "</processingMethod></dataProcessing></dataProcessingList>",
                r#"<run id="r" defaultInstrumentConfigurationRef="IC1">"#,
            ));
            s.push_str(&format!(
                r#"<spectrumList count="{}" defaultDataProcessingRef="DP1">"#,
                targets.len()
            ));
            for (i, &t) in targets.iter().enumerate() {
                let off_xml = match offset {
                    Some(h) => format!(
                        r#"<cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="{h:.4}"/><cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="{h:.4}"/>"#
                    ),
                    None => String::new(),
                };
                s.push_str(&format!(
                    concat!(
                        r#"<spectrum index="{i}" id="scan={scan}" defaultArrayLength="0">"#,
                        r#"<cvParam cvRef="MS" accession="MS:1000580" name="MSn spectrum" value=""/>"#,
                        r#"<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="2"/>"#,
                        r#"<cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum" value=""/>"#,
                        r#"<scanList count="1"><cvParam cvRef="MS" accession="MS:1000795" name="no combination" value=""/><scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt}" unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/></scan></scanList>"#,
                        r#"<precursorList count="1"><precursor><isolationWindow>"#,
                        r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="{t:.6}"/>"#,
                        r#"{off_xml}</isolationWindow><activation><cvParam cvRef="MS" accession="MS:1000133" name="collision-induced dissociation" value=""/></activation></precursor></precursorList>"#,
                        r#"<binaryDataArrayList count="0"></binaryDataArrayList></spectrum>"#,
                    ),
                    i = i,
                    scan = i + 1,
                    rt = 0.01 * i as f64,
                    t = t,
                    off_xml = off_xml,
                ));
            }
            s.push_str("</spectrumList></run></mzML>\n");
            let p = dir.join(name);
            std::fs::write(&p, s).unwrap();
            p.to_str().unwrap().to_string()
        };

        // 3 cycles x 60 fine steps without offsets => ZtScan (census dropped).
        let zt_targets: Vec<f64> = (0..3)
            .flat_map(|_| (0..60).map(|b| 400.0 + 0.7614 * b as f64))
            .collect();
        let zt_path = make_mzml("zt.mzML", &zt_targets, None);
        // Same sweep with wide offsets => Other (census dropped).
        let other_path = make_mzml("other.mzML", &zt_targets, Some(5.0));
        // 3 cycles x 12 wide targets without offsets => TargetOnly (census retained).
        let fixed_targets: Vec<f64> = (0..3)
            .flat_map(|_| (0..12).map(|w| 412.5 + 25.0 * w as f64))
            .collect();
        let target_only_path = make_mzml("target_only.mzML", &fixed_targets, None);

        let p_zt = probe(&zt_path);
        assert!(matches!(p_zt.kind, InputKind::ZtScan(_)));
        assert!(p_zt.census.is_none());

        let p_other = probe(&other_path);
        assert_eq!(p_other.kind, InputKind::Other);
        assert!(p_other.census.is_none());

        let p_to = probe(&target_only_path);
        assert_eq!(p_to.kind, InputKind::TargetOnly);
        assert!(p_to.census.is_some());

        // detect() with > MAX_DETECT_THREADS (10) paths preserves exact input order.
        let mut paths = Vec::new();
        for i in 0..10 {
            if i % 2 == 0 {
                paths.push(zt_path.clone());
            } else {
                paths.push(other_path.clone());
            }
        }
        let d = detect(&paths, false).unwrap();
        assert_eq!(d.probes.len(), 10);
        for (i, pr) in d.probes.iter().enumerate() {
            assert_eq!(pr.path, paths[i]);
            assert!(pr.census.is_none());
            if i % 2 == 0 {
                assert!(matches!(pr.kind, InputKind::ZtScan(_)));
            } else {
                assert_eq!(pr.kind, InputKind::Other);
            }
        }
        assert_eq!(
            d.inputs,
            ZtScanInputs::Mixed {
                half_width: 1.9,
                zt: 5,
                total: 10
            }
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
