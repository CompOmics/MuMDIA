//! Configuration keys, values and sections removed in a release, and the shim that lets an old
//! configuration that still carries one at its old default load (`Config::from_json_str`).

/// The release that removed the entries of [`RETIRED`].
pub(super) const RETIRED_IN: &str = "0.15.0";

/// Why the experimental prescreen components went (group F).
const PRESCREEN_PART_GONE: &str = "an experimental prescreen component that measured no gain over the plain fragment-rarity score (docs/34 section 5)";

/// Why `mbr.strategy = rt_transfer` (and its aliases `empirical_library` and `full`) went.
pub(super) const MBR_TRANSFER_GONE: &str = "mbr.strategy = second_pass, the default, replaces it; the transfers measured 2.3-2.7% entrapment FDP at a 1% cut (docs/12, \"Second pass\")";

/// What [`RETIRED`] removed at a path.
pub(super) enum Gone {
    /// The key, whose default was this JSON. That value is dropped; any other is refused.
    Key(&'static str),
    /// This JSON value of a key that stays: refused.
    Value(&'static str),
    /// A section whose every key is a `Key` entry listed before it: dropped once empty.
    Section,
}

/// A removed configuration key, value or section, and why it went.
pub(super) struct Retired {
    /// Dotted path of the key.
    pub(super) path: &'static str,
    pub(super) gone: Gone,
    /// Why it went, for the refusal.
    pub(super) why: &'static str,
}

/// Keys and values removed because they measured neutral or worse, or did nothing. An old
/// configuration, saved desktop setup or manifest (every manifest records every key) that sets
/// a removed key at its old default still loads: [`strip_retired`] drops the key, which then
/// changes nothing. Any other value, and every removed value of a kept key, is refused with
/// the release and the reason.
pub(super) const RETIRED: &[Retired] = &[
    // Entries are grouped by the change that removed them, one blank line between groups.
    Retired {
        path: "features.prec_tol_ppm",
        gone: Gone::Key("20.0"),
        why: "it was never read; extract.prec_tol_ppm sets the precursor tolerance",
    },
    // A: Q1 and MS1 families, hard Q1 counts, Q1 sweep, extract arms
    Retired {
        path: "extract.q1_cycles",
        gone: Gone::Key("false"),
        why: "summing the Q1 bins of a cycle lost 11-14% of precursors (docs/09_extract.md section 10)",
    },
    Retired {
        path: "extract.q1_profile",
        gone: Gone::Key("false"),
        why: "the Q1-profile evidence measured inside seed noise (docs/09_extract.md section 10)",
    },
    Retired {
        path: "extract.q1_gate_max_offset",
        gone: Gone::Key("null"),
        why: "the Q1-profile gate was not useful at any threshold measured (docs/09_extract.md section 10)",
    },
    Retired {
        path: "features.q1_features",
        gone: Gone::Key("false"),
        why: "the Q1-profile family measured inside seed noise (docs/09_extract.md section 10)",
    },
    Retired {
        path: "features.ms1_envelope",
        gone: Gone::Key("false"),
        why: "the MS1 isotope-envelope family measured inside seed noise (docs/10_features.md, ms1_envelope)",
    },
    Retired {
        path: "features.q1_separable",
        gone: Gone::Key("false"),
        why: "the separable Q1 model measured inside the seed spread (docs/37_ztscan.md section 15)",
    },
    Retired {
        path: "extract.q1_deconvolved",
        gone: Gone::Key("false"),
        why: "counting only Q1-consistent peaks lost 25.6% of precursors (docs/37_ztscan.md section 10.3)",
    },
    Retired {
        path: "search_seed.q1_deconvolved",
        gone: Gone::Key("false"),
        why: "counting only Q1-consistent peaks in the seed lost 2.5% of precursors (docs/37_ztscan.md section 10.3)",
    },
    Retired {
        path: "extract.apex_evidence_rank",
        gone: Gone::Value("false"),
        why: "the legacy signature-intensity apex fell back to the lowest-RT scan and measured 1.0% fewer peptides on HYE for 27.6% more candidates (bench/README.md)",
    },

    // B: quantification options
    Retired {
        path: "quant.peak_window_mode",
        gone: Gone::Value("\"consensus\""),
        why: "under the default fixed window it changed no quantity, and it refined only the \
              walked window, which measured worse than the fixed window (docs/12, quantification \
              phase 2)",
    },
    Retired {
        path: "quant.q1_step_weights",
        gone: Gone::Key("\"transmission\""),
        why: "uniform step weights measured the same replicate CV as the transmission, 0.120 \
              (docs/12, \"Quantification from the fragments that belong\")",
    },
    Retired {
        path: "quant.q1_integration",
        gone: Gone::Key("\"trapezoid\""),
        why: "the elution fit measured a worse replicate CV than the trapezoid, 0.133 against \
              0.120 (docs/12, \"Quantification from the fragments that belong\")",
    },

    // C: bound_from_confident, per-group calibration
    Retired {
        path: "features.bound_from_confident",
        gone: Gone::Key("false"),
        why: "one elution half-width learned from the confident anchors measured 2.20% fewer peptides than per-candidate bounds and cut 20-26% of peaks short (docs/10, elution-peak bounds)",
    },
    Retired {
        path: "features.bound_confident_pct",
        gone: Gone::Key("50.0"),
        why: "it only set the percentile of features.bound_from_confident, which was removed",
    },
    Retired {
        path: "groups.calibration",
        gone: Gone::Value("\"per_group\""),
        why: "calibrating each band on its own seed was kept only for comparison, and bands without anchors stopped the run (docs/33_window_groups.md section 4)",
    },
    Retired {
        path: "groups.rt_adaptation",
        gone: Gone::Value("\"per_band\""),
        why: "one sidecar per band measured slower than once_per_run with the same peptides (docs/33_window_groups.md section 4b)",
    },

    // D: MS1 surface, never-read keys and refused choices
    Retired {
        path: "extract.ms1_calibrate",
        gone: Gone::Value("\"surface\""),
        why: "the MS1 error surface measured inside seed noise on one acquisition \
              (docs/09_extract.md, \"MS1 mass calibration\")",
    },
    Retired {
        path: "extract.prec_tol_auto",
        gone: Gone::Key("false"),
        why: "the MS1 tolerance from the anchors' residuals measured inside seed noise on one \
              acquisition (docs/09_extract.md, \"MS1 mass calibration\")",
    },
    Retired {
        path: "mbr.rt_window_s",
        gone: Gone::Key("20.0"),
        why: "no stage read it",
    },
    Retired {
        path: "mbr.decoy_transfer",
        gone: Gone::Key("\"permuted_rt\""),
        why: "no stage read it",
    },
    Retired {
        path: "mbr.requant_all",
        gone: Gone::Key("false"),
        why: "no stage read it",
    },
    Retired {
        path: "rescore.percolator_bin",
        gone: Gone::Key("null"),
        why: "no stage launched it; rescore.classifier = mokapot or nn_torch is the external \
              classifier",
    },
    Retired {
        path: "retrace.apex_features",
        gone: Gone::Key("false"),
        why: "the apex 1/K0 agreement added peptides at about 2.7% FDP (docs/35_diapasef.md \
              section 6)",
    },
    Retired {
        path: "localise.neutral_loss",
        gone: Gone::Key("false"),
        why: "neutral-loss ions localised no more peaks at a given false localisation rate \
              (docs/36_ptm_localisation.md section 7)",
    },

    // E: rt_transfer MBR tier
    Retired {
        path: "mbr.strategy",
        gone: Gone::Value("\"rt_transfer\""),
        why: MBR_TRANSFER_GONE,
    },
    Retired {
        path: "mbr.strategy",
        gone: Gone::Value("\"empirical_library\""),
        why: MBR_TRANSFER_GONE,
    },
    Retired {
        path: "mbr.strategy",
        gone: Gone::Value("\"full\""),
        why: MBR_TRANSFER_GONE,
    },

    // F: prescreen components
    Retired {
        path: "prescreen.top_peaks",
        gone: Gone::Key("0"),
        why: "a comparison setting; the 300-peak cap kept fewer references than the uncapped default (docs/34 section 5)",
    },
    Retired {
        path: "prescreen.retrieval",
        gone: Gone::Key("\"all\""),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.rescue",
        gone: Gone::Key("true"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.delayed_modforms",
        gone: Gone::Key("false"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.tags.gap_edges",
        gone: Gone::Key("false"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.tags.rms_sigma_da",
        gone: Gone::Key("0.003"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.tags.positioned",
        gone: Gone::Key("false"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.tags.positioned_residues",
        gone: Gone::Key("3"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.complement_bonus",
        gone: Gone::Key("0.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.tag_bonus",
        gone: Gone::Key("0.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.fasta_bonus",
        gone: Gone::Key("0.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.flank_bonus",
        gone: Gone::Key("0.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses.enabled",
        gone: Gone::Key("false"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses.sample_spectra",
        gone: Gone::Key("512"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses.ms1",
        gone: Gone::Key("false"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses.ms1_rt_s",
        gone: Gone::Key("2.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses.ms1_ppm",
        gone: Gone::Key("10.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses.require_ms1",
        gone: Gone::Key("false"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses.bonus",
        gone: Gone::Key("0.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses",
        gone: Gone::Section,
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.enabled",
        gone: Gone::Key("false"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.scans",
        gone: Gone::Key("7"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.cluster_da",
        gone: Gone::Key("0.01"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.min_detections",
        gone: Gone::Key("2"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.pooling",
        gone: Gone::Key("\"merged\""),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.score",
        gone: Gone::Key("\"tag_coherence\""),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.min_quality",
        gone: Gone::Key("0.6"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.bonus",
        gone: Gone::Key("0.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace",
        gone: Gone::Section,
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.localization",
        gone: Gone::Key("\"own\""),
        why: PRESCREEN_PART_GONE,
    },
];

fn json_equal(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    use serde_json::Value as V;
    match (a, b) {
        (V::Number(x), V::Number(y)) => x.as_f64() == y.as_f64(),
        (V::Array(x), V::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| json_equal(p, q))
        }
        (V::Object(x), V::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, p)| y.get(k).is_some_and(|q| json_equal(p, q)))
        }
        _ => a == b,
    }
}

/// Apply [`RETIRED`] (`table`) to a parsed configuration before it is deserialised.
pub(super) fn strip_retired(
    v: &mut serde_json::Value,
    table: &[Retired],
) -> Result<(), crate::error::ConfigError> {
    for r in table {
        let (parent, key) = r.path.rsplit_once('.').unwrap_or(("", r.path));
        let mut obj = Some(&mut *v);
        for part in parent.split('.').filter(|p| !p.is_empty()) {
            obj = obj.and_then(|o| o.get_mut(part));
        }
        let Some(serde_json::Value::Object(map)) = obj else {
            continue;
        };
        let Some(got) = map.get(key) else { continue };
        let refused = || {
            crate::error::ConfigError::Invalid(format!(
                "{} = {got} was removed in {RETIRED_IN}: {}; delete it from the configuration",
                r.path, r.why
            ))
        };
        let parse =
            |j: &str| serde_json::from_str::<serde_json::Value>(j).expect("RETIRED holds JSON");
        match r.gone {
            Gone::Key(d) if json_equal(got, &parse(d)) => {
                map.remove(key);
            }
            Gone::Key(_) => return Err(refused()),
            Gone::Value(bad) if json_equal(got, &parse(bad)) => return Err(refused()),
            Gone::Value(_) => {}
            Gone::Section => {
                if got.as_object().is_some_and(|m| m.is_empty()) {
                    map.remove(key);
                }
            }
        }
    }
    Ok(())
}
