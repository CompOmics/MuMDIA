use super::retired::{Gone, Retired};
use super::*;

/// A retired key loads at its old default and is refused at any other value; a retired
/// value is refused; an emptied section is dropped.
#[test]
fn retired_keys_load_at_their_old_default_and_are_refused_otherwise() {
    let table = [
        Retired {
            path: "a.x",
            gone: Gone::Key("1.0"),
            why: "w",
        },
        Retired {
            path: "a",
            gone: Gone::Section,
            why: "w",
        },
        Retired {
            path: "b.m",
            gone: Gone::Value("\"old\""),
            why: "w",
        },
    ];
    let run = |j: &str| {
        let mut v: serde_json::Value = serde_json::from_str(j).unwrap();
        strip_retired(&mut v, &table).map(|()| v.to_string())
    };
    assert_eq!(
        run(r#"{"a":{"x":1},"b":{"m":"new"}}"#).unwrap(),
        r#"{"b":{"m":"new"}}"#
    );
    assert_eq!(run(r#"{"a":{"x":1.0,"y":2}}"#).unwrap(), r#"{"a":{"y":2}}"#);
    let e = run(r#"{"a":{"x":2}}"#).unwrap_err().to_string();
    assert!(e.contains("a.x = 2 was removed in 0.15.0: w"), "{e}");
    assert!(run(r#"{"b":{"m":"old"}}"#).is_err());
    // The shipped table: every old default loads, every other value is refused.
    for r in RETIRED {
        let nest = |leaf: &str| {
            r.path
                .rsplit('.')
                .fold(leaf.to_string(), |acc, k| format!("{{\"{k}\":{acc}}}"))
        };
        match r.gone {
            Gone::Key(d) => {
                Config::from_json(&nest(d)).unwrap_or_else(|e| panic!("{}: {e}", r.path));
                assert!(
                    Config::from_json(&nest("\"__other__\"")).is_err(),
                    "{}",
                    r.path
                );
            }
            Gone::Value(bad) => {
                let e = Config::from_json(&nest(bad)).unwrap_err().to_string();
                assert!(e.contains(RETIRED_IN), "{}: {e}", r.path);
            }
            Gone::Section => {}
        }
    }
}

/// `output.retain` parses, defaults to `evidence` (also in an `output` section that does
/// not name it), and is never part of the canonical configuration at any value, so a pruned
/// run keeps the configuration hash of an unpruned one and the default change moved no hash.
#[test]
fn output_retain_never_reaches_the_canonical_json() {
    let c = Config::default();
    assert_eq!(c.output.retain, Retain::Evidence);
    assert_eq!(Retain::default(), Retain::Evidence);
    let empty: Config = serde_json::from_str(r#"{"output": {}}"#).unwrap();
    assert_eq!(empty.output.retain, Retain::Evidence);
    assert_eq!(empty.canonical_json(), c.canonical_json());
    for (json, tier) in [
        (r#"{"output": {"retain": "results"}}"#, Retain::Results),
        (r#"{"output": {"retain": "viewer"}}"#, Retain::Viewer),
        (r#"{"output": {"retain": "evidence"}}"#, Retain::Evidence),
        (r#"{"output": {"retain": "all"}}"#, Retain::All),
    ] {
        let parsed: Config = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.output.retain, tier);
        assert_eq!(parsed.canonical_json(), c.canonical_json());
        assert!(!parsed.canonical_json().contains("\"output\""));
    }
    assert!(!c.canonical_json().contains("\"output\""));
    assert!(serde_json::from_str::<Config>(r#"{"output": {"retain": "some"}}"#).is_err());
    assert!(serde_json::from_str::<Config>(r#"{"output": {"keep": 1}}"#).is_err());
}

/// The library m/z limits are unset by default and stay out of the canonical
/// configuration, so the hash and the library cache key of a search without them do not
/// change; set, each one is part of it. Each must be finite and positive, and the lower
/// below the upper.
#[test]
fn library_mz_limits_stay_out_of_the_canonical_json_until_set() {
    let c = Config::default();
    assert_eq!(c.peptidoforms.precursor_mz_min, None);
    assert_eq!(c.predict_frag.fragment_mz_max, None);
    let json = c.canonical_json();
    for key in [
        "precursor_mz_min",
        "precursor_mz_max",
        "fragment_mz_min",
        "fragment_mz_max",
    ] {
        assert!(!json.contains(key), "{key} in {json}");
    }
    let set: Config = serde_json::from_str(
        r#"{"peptidoforms": {"precursor_mz_min": 380, "precursor_mz_max": 980.5},
                "predict_frag": {"fragment_mz_min": 150, "fragment_mz_max": 2000}}"#,
    )
    .unwrap();
    assert!(set.validate().is_ok());
    let json = set.canonical_json();
    assert!(json.contains(r#""precursor_mz_min":380.0"#), "{json}");
    assert!(json.contains(r#""precursor_mz_max":980.5"#), "{json}");
    assert!(json.contains(r#""fragment_mz_min":150.0"#), "{json}");
    assert!(json.contains(r#""fragment_mz_max":2000.0"#), "{json}");
    // One end alone is a valid half-open limit.
    let one: Config =
        serde_json::from_str(r#"{"peptidoforms": {"precursor_mz_max": 1200}}"#).unwrap();
    assert!(one.validate().is_ok());
    for bad in [
        r#"{"peptidoforms": {"precursor_mz_min": 900, "precursor_mz_max": 400}}"#,
        r#"{"peptidoforms": {"precursor_mz_min": 500, "precursor_mz_max": 500}}"#,
        r#"{"peptidoforms": {"precursor_mz_min": -1}}"#,
        r#"{"peptidoforms": {"precursor_mz_max": 0}}"#,
        r#"{"predict_frag": {"fragment_mz_min": 2000, "fragment_mz_max": 150}}"#,
        r#"{"predict_frag": {"fragment_mz_max": -5}}"#,
    ] {
        let c: Config = serde_json::from_str(bad).unwrap();
        assert!(c.validate().is_err(), "{bad} validated");
    }
}

/// A tag key holds fragment charges 1-2, and a `prescreen.tags.extra_mods` entry is one
/// residue letter and a modification name (an empty residue used to panic, `n` to mean N).
#[test]
fn prescreen_tag_charge_and_extra_mods_are_validated() {
    let ok: Config = serde_json::from_str(
        r#"{"prescreen": {"tags": {"max_charge": 1, "extra_mods": ["M:Oxidation"]}}}"#,
    )
    .unwrap();
    assert!(ok.validate().is_ok());
    for bad in [
        r#"{"prescreen": {"tags": {"max_charge": 3}}}"#,
        r#"{"prescreen": {"tags": {"max_charge": 0}}}"#,
        r#"{"prescreen": {"tags": {"extra_mods": [":Oxidation"]}}}"#,
        r#"{"prescreen": {"tags": {"extra_mods": ["n:Acetyl"]}}}"#,
        r#"{"prescreen": {"tags": {"extra_mods": ["Met:Oxidation"]}}}"#,
        r#"{"prescreen": {"tags": {"extra_mods": ["M:"]}}}"#,
    ] {
        let c: Config = serde_json::from_str(bad).unwrap();
        assert!(c.validate().is_err(), "{bad} validated");
    }
}

/// `experiment.run_naming` parses, defaults to `input`, and is never part of the
/// canonical configuration, so the configuration hash is the same under either naming.
#[test]
fn experiment_run_naming_never_reaches_the_canonical_json() {
    let c = Config::default();
    assert_eq!(c.experiment.run_naming, RunNaming::Input);
    for (json, naming) in [
        (
            r#"{"experiment": {"run_naming": "index"}}"#,
            RunNaming::Index,
        ),
        (
            r#"{"experiment": {"run_naming": "input"}}"#,
            RunNaming::Input,
        ),
    ] {
        let parsed: Config = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.experiment.run_naming, naming);
        assert_eq!(parsed.canonical_json(), c.canonical_json());
    }
    assert!(!c.canonical_json().contains("run_naming"));
    assert!(serde_json::from_str::<Config>(r#"{"experiment": {"run_naming": "stem"}}"#).is_err());
}

/// The decoy-corrected 1/K0 window sizing at 1.3x is the default: the seed records
/// observed 1/K0 up to `im_window_sizing_q`, and the canonical configuration carries
/// neither key. The previous behaviour, `anchors` at 1.0x, is explicit and therefore
/// part of the canonical configuration.
#[test]
fn im_window_sizing_defaults_to_seed_decoy_corrected_and_stays_out_of_the_canonical_json() {
    let rt = RtImTrainConfig::default();
    assert_eq!(rt.im_window_sizing, ImWindowSizing::SeedDecoyCorrected);
    assert_eq!(rt.im_window_multiplier, 1.3);
    assert_eq!(rt.seed_observed_im_q(), Some(0.1));
    let json = serde_json::to_string(&rt).unwrap();
    assert!(!json.contains("im_window_sizing"), "{json}");
    assert!(!json.contains("im_window_multiplier"), "{json}");
    let old: RtImTrainConfig =
        serde_json::from_str(r#"{"im_window_sizing": "anchors", "im_window_multiplier": 1.0}"#)
            .unwrap();
    assert_eq!(old.seed_observed_im_q(), None);
    let json = serde_json::to_string(&old).unwrap();
    assert!(json.contains(r#""im_window_sizing":"anchors""#), "{json}");
    assert!(json.contains(r#""im_window_multiplier":1.0"#), "{json}");
}

/// `quant.normalisation_scope` defaults to `all` and stays out of the canonical
/// configuration; `experiment.conditions` reaches it only under `condition`, so a
/// condition map changes the hash there and nowhere else. `condition` with
/// `stable_set`, and an empty or multi-line label, are refused.
#[test]
fn normalisation_scope_and_conditions_reach_the_canonical_json_only_under_condition() {
    let c = Config::default();
    assert_eq!(c.quant.normalisation_scope, NormalisationScope::All);
    let base = c.canonical_json();
    assert!(!base.contains("normalisation_scope"), "{base}");
    assert!(!base.contains("conditions"), "{base}");
    let all: Config = serde_json::from_str(
        r#"{"quant": {"normalisation_scope": "all"},
                "experiment": {"conditions": {"a": "A", "b": "B"}}}"#,
    )
    .unwrap();
    assert!(all.validate().is_ok());
    assert_eq!(
        all.canonical_json(),
        base,
        "conditions under `all` change nothing"
    );
    let none: Config =
        serde_json::from_str(r#"{"quant": {"normalisation_scope": "none"}}"#).unwrap();
    assert!(none
        .canonical_json()
        .contains(r#""normalisation_scope":"none""#));
    // The default stable-set normalisation gives way to the condition scope it does not
    // combine with ([`Config::resolve_quant_recipe`]).
    let mut cond = Config::from_json(r#"{"quant": {"normalisation_scope": "condition"}}"#).unwrap();
    assert!(cond.quant.normalisation.is_off());
    assert!(cond.validate().is_ok());
    let bare = cond.canonical_json();
    assert!(
        bare.contains(r#""normalisation_scope":"condition""#),
        "{bare}"
    );
    assert!(!bare.contains("conditions"), "{bare}");
    cond.experiment
        .conditions
        .insert("a".to_string(), "A".to_string());
    let one = cond.canonical_json();
    assert!(one.contains(r#""conditions":{"a":"A"}"#), "{one}");
    cond.experiment
        .conditions
        .insert("a".to_string(), "B".to_string());
    assert_ne!(
        cond.canonical_json(),
        one,
        "a changed label changes the hash"
    );
    for bad in [
        r#"{"quant": {"normalisation_scope": "condition", "normalisation": "stable_set"}}"#,
        r#"{"experiment": {"conditions": {"a": "  "}}}"#,
        r#"{"experiment": {"conditions": {"a": "x\ty"}}}"#,
    ] {
        let c: Config = serde_json::from_str(bad).unwrap();
        assert!(c.validate().is_err(), "{bad} validated");
    }
    assert!(serde_json::from_str::<Config>(
        r#"{"quant": {"normalisation_scope": "per_condition"}}"#
    )
    .is_err());
}

/// The cross-run normalisation is off by default and none of its keys is part of the
/// canonical configuration at its default; set, each one is, and an unknown method is
/// refused.
#[test]
fn cross_run_normalisation_defaults_stay_out_of_the_canonical_json() {
    // `stable_set` is the default since 2026-11-07 and part of the canonical
    // configuration; `off`, the previous default, is left out of it.
    let c = Config::default();
    assert_eq!(c.quant.normalisation, CrossRunNormalisation::StableSet);
    assert!(c.validate().is_ok());
    assert!(c
        .canonical_json()
        .contains(r#""normalisation":"stable_set""#));
    let off = Config::from_json(r#"{"quant": {"normalisation": "off"}}"#).unwrap();
    assert!(!off.canonical_json().contains(r#""normalisation""#));
    assert!(!off.canonical_json().contains("normalisation_"));
    let on: QuantConfig =
        serde_json::from_str(r#"{"normalisation": "stable_set", "normalisation_lfq": true}"#)
            .unwrap();
    assert_eq!(on.normalisation, CrossRunNormalisation::StableSet);
    let json = serde_json::to_string(&on).unwrap();
    assert!(json.contains(r#""normalisation":"stable_set""#), "{json}");
    assert!(json.contains(r#""normalisation_lfq":true"#), "{json}");
    for gone in [
        r#"{"normalisation": "rt_mode"}"#,
        r#"{"normalisation": "median"}"#,
    ] {
        assert!(serde_json::from_str::<QuantConfig>(gone).is_err(), "{gone}");
    }
}

/// `mbr.second_pass_prefilter_keep_decoys`, `mbr.second_pass_prefilter_min_psms`,
/// `mbr.second_pass_train_fdr`, and `mbr.second_pass_seeds` override only the second-pass
/// rescore, stay absent from the canonical configuration when unset (`null`), and are
/// validated like their `rescore.*` counterparts.
#[test]
fn second_pass_prefilter_overrides_only_the_second_pass_and_is_absent_when_unset() {
    let c = Config::default();
    assert_eq!(c.mbr.second_pass_prefilter_keep_decoys, None);
    assert_eq!(c.mbr.second_pass_prefilter_min_psms, Some(5_000_000));
    assert_eq!(c.mbr.second_pass_train_fdr, Some(0.02));
    assert_eq!(c.mbr.second_pass_seeds, None);
    let canon = c.canonical_json();
    assert!(!canon.contains("second_pass_prefilter_keep_decoys"));
    assert!(canon.contains(r#""second_pass_prefilter_min_psms":5000000"#));
    assert!(canon.contains(r#""second_pass_train_fdr":0.02"#));
    assert!(!canon.contains("second_pass_seeds"));
    let p2 = c.second_pass_rescore();
    assert_eq!(p2.prefilter_keep_decoys, c.rescore.prefilter_keep_decoys);
    assert_eq!(p2.prefilter_min_psms, 5_000_000);
    assert_eq!(p2.train_fdr, 0.02);
    assert_eq!(p2.seeds, c.rescore.seeds);
    assert_eq!(c.rescore.prefilter_keep_decoys, 0.35);
    assert_eq!(c.rescore.prefilter_min_psms, 1_000_000);
    assert_eq!(c.rescore.train_fdr, 0.01);
    assert_eq!(p2.folds, c.rescore.folds);

    // Explicit `null` opts out to inherit `rescore.*` and omits the keys from canonical JSON.
    let inherit = Config::from_json(
        r#"{"mbr":{"second_pass_prefilter_keep_decoys":null,"second_pass_prefilter_min_psms":null,"second_pass_train_fdr":null,"second_pass_seeds":null}}"#,
    )
    .unwrap();
    assert_eq!(inherit.mbr.second_pass_prefilter_keep_decoys, None);
    assert_eq!(inherit.mbr.second_pass_prefilter_min_psms, None);
    assert_eq!(inherit.mbr.second_pass_train_fdr, None);
    assert_eq!(inherit.mbr.second_pass_seeds, None);
    let ic = inherit.canonical_json();
    assert!(!ic.contains("second_pass_prefilter"));
    assert!(!ic.contains("second_pass_train_fdr"));
    assert!(!ic.contains("second_pass_seeds"));
    assert!(matches!(
        inherit.second_pass_rescore(),
        std::borrow::Cow::Borrowed(_)
    ));

    let mut same = Config::default();
    same.mbr.second_pass_prefilter_keep_decoys = Some(same.rescore.prefilter_keep_decoys);
    same.mbr.second_pass_prefilter_min_psms = Some(same.rescore.prefilter_min_psms);
    same.mbr.second_pass_train_fdr = Some(same.rescore.train_fdr);
    same.mbr.second_pass_seeds = Some(same.rescore.seeds);
    assert!(matches!(
        same.second_pass_rescore(),
        std::borrow::Cow::Borrowed(_)
    ));

    let seeded = Config::from_json(r#"{"mbr":{"second_pass_seeds":2}}"#).unwrap();
    assert_eq!(seeded.mbr.second_pass_seeds, Some(2));
    assert!(seeded.canonical_json().contains(r#""second_pass_seeds":2"#));
    assert_eq!(seeded.second_pass_rescore().seeds, 2);
    assert_eq!(seeded.rescore.seeds, 1);

    for bad in [1.0, -0.1, f64::NAN] {
        let mut c = Config::default();
        c.mbr.second_pass_prefilter_keep_decoys = Some(bad);
        assert!(c.validate().is_err(), "{bad} accepted");
    }
    for bad in [0.0, -0.05, 1.1, f64::NAN, f64::INFINITY] {
        let mut c = Config::default();
        c.mbr.second_pass_train_fdr = Some(bad);
        assert!(c.validate().is_err(), "{bad} accepted");
    }
    let mut bad_seeds = Config::default();
    bad_seeds.mbr.second_pass_seeds = Some(0);
    assert!(bad_seeds.validate().is_err());

    let parsed: MbrConfig = serde_json::from_str(
        r#"{"second_pass_prefilter_keep_decoys": 0.5, "second_pass_prefilter_min_psms": 2000000, "second_pass_train_fdr": 0.03, "second_pass_seeds": 3}"#,
    )
    .unwrap();
    assert_eq!(parsed.second_pass_prefilter_keep_decoys, Some(0.5));
    assert_eq!(parsed.second_pass_prefilter_min_psms, Some(2_000_000));
    assert_eq!(parsed.second_pass_train_fdr, Some(0.03));
    assert_eq!(parsed.second_pass_seeds, Some(3));
}

/// `mbr.second_pass_gate_support_min` unset leaves the canonical configuration and the
/// second pass's `extract` as they were; set, it replaces only the support gate of the
/// second pass, and it is validated like `extract.gate_support_min`.
#[test]
fn second_pass_gate_support_overrides_only_the_second_pass_and_is_absent_when_unset() {
    let c = Config::default();
    assert_eq!(c.mbr.second_pass_gate_support_min, None);
    assert!(!c.canonical_json().contains("second_pass_gate_support"));
    // Without 1/K0, unset leaves the second pass's support gate (and, with
    // second_pass_gate_min_score unset, extract as a whole) as it was.
    let mut base3d = c.clone();
    base3d.mbr.second_pass_gate_min_score = None;
    let mut c2 = base3d.clone();
    c2.apply_second_pass_extract(false);
    assert_eq!(c2.extract.gate_support_min, None);
    assert_eq!(c2.canonical_json(), base3d.canonical_json());
    let mut explicit = Config::default();
    explicit.extract.gate_support_min = Some(0.9);
    explicit.apply_second_pass_extract(false);
    assert_eq!(explicit.extract.gate_support_min, Some(0.9));
    // With 1/K0, unset is the diaPASEF default: no support gate in the second pass.
    let mut d2 = c.clone();
    d2.apply_second_pass_extract(true);
    assert_eq!(d2.extract.gate_support_min, Some(0.0));

    // Set, it wins on either kind of spectra.
    let mut on = Config::default();
    on.mbr.second_pass_gate_support_min = Some(0.845);
    for has_im in [false, true] {
        let mut p2 = on.clone();
        p2.apply_second_pass_extract(has_im);
        assert_eq!(p2.extract.gate_support_min, Some(0.845));
    }
    let mut off = Config::default();
    off.mbr.second_pass_gate_support_min = Some(0.0);
    assert!(off.validate().is_ok());
    assert!(off
        .canonical_json()
        .contains(r#""second_pass_gate_support_min":0.0"#));
    let mut p2 = off.clone();
    p2.apply_second_pass_extract(false);
    assert_eq!(p2.extract.gate_support_min, Some(0.0));
    assert_eq!(off.extract.gate_support_min, None);

    for bad in [-0.1, f64::NAN, f64::INFINITY] {
        let mut c = Config::default();
        c.mbr.second_pass_gate_support_min = Some(bad);
        assert!(c.validate().is_err(), "{bad} accepted");
    }
    let parsed: MbrConfig = serde_json::from_str(r#"{"second_pass_gate_support_min": 0}"#).unwrap();
    assert_eq!(parsed.second_pass_gate_support_min, Some(0.0));
}

/// `mbr.first_pass_flag` is off by default and absent from the canonical configuration
/// then, so no configuration hash moves; on, it is recorded and parses back.
#[test]
fn first_pass_flag_is_absent_from_the_canonical_configuration_when_off() {
    let c = Config::default();
    assert!(!c.mbr.first_pass_flag);
    assert!(!c.canonical_json().contains("first_pass_flag"));
    let mut on = Config::default();
    on.mbr.first_pass_flag = true;
    assert!(on.validate().is_ok());
    assert!(on.canonical_json().contains(r#""first_pass_flag":true"#));
    let parsed: MbrConfig = serde_json::from_str(r#"{"first_pass_flag": true}"#).unwrap();
    assert!(parsed.first_pass_flag);
}

#[test]
fn second_pass_extract_relaxation_and_mass_cal_reuse_default_out_and_validate() {
    let c = Config::default();
    assert_eq!(c.mbr.second_pass_gate_min_score, Some(0.0));
    assert_eq!(c.mbr.second_pass_presence_min_fragments, None);
    assert!(c.mbr.second_pass_reuse_mass_cal);
    let canon = c.canonical_json();
    assert!(canon.contains(r#""second_pass_gate_min_score":0.0"#));
    assert!(!canon.contains("second_pass_presence_min_fragments"));
    assert!(canon.contains(r#""second_pass_reuse_mass_cal":true"#));

    let opt_out = Config::from_json(
        r#"{"mbr":{"second_pass_gate_min_score":null,"second_pass_reuse_mass_cal":false}}"#,
    )
    .unwrap();
    assert_eq!(opt_out.mbr.second_pass_gate_min_score, None);
    assert!(!opt_out.mbr.second_pass_reuse_mass_cal);

    let mut relax = c.clone();
    relax.mbr.second_pass_gate_min_score = Some(0.0);
    relax.mbr.second_pass_presence_min_fragments = Some(2);
    relax.mbr.second_pass_reuse_mass_cal = true;
    assert!(relax.validate().is_ok());
    let rc = relax.canonical_json();
    assert!(rc.contains(r#""second_pass_gate_min_score":0.0"#));
    assert!(rc.contains(r#""second_pass_presence_min_fragments":2"#));
    assert!(rc.contains(r#""second_pass_reuse_mass_cal":true"#));

    let mut p2 = relax.clone();
    p2.apply_second_pass_extract(false);
    assert_eq!(p2.extract.gate_min_score, 0.0);
    assert_eq!(p2.extract.presence_min_fragments, 2);
    assert_eq!(p2.extract.presence_min_matched, 2);
    assert_eq!(p2.extract.presence_min_coelution, 2);
    assert_eq!(relax.extract.gate_min_score, 0.6);
    assert_eq!(relax.extract.presence_min_fragments, 3);

    // Lowering presence_min_fragments keeps an already lower presence_min_coelution (e.g. 1).
    let mut keep_one = relax.clone();
    keep_one.extract.presence_min_coelution = 1;
    keep_one.apply_second_pass_extract(true);
    assert_eq!(keep_one.extract.presence_min_coelution, 1);

    for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        let mut b = Config::default();
        b.mbr.second_pass_gate_min_score = Some(bad);
        assert!(b.validate().is_err(), "{bad} accepted");
    }
    let mut zero_frags = Config::default();
    zero_frags.mbr.second_pass_presence_min_fragments = Some(0);
    assert!(zero_frags.validate().is_err());
}

/// The seed's tolerance retry is on at its defaults (50 confident targets, 2x), which the
/// canonical configuration omits so that no config hash changes; a factor of 1 or below
/// is refused, and `widen_tol_below = 0` turns the retry off and is part of the canonical
/// configuration.
#[test]
fn the_seed_tolerance_retry_defaults_stay_out_of_the_canonical_json() {
    let c = Config::default();
    assert_eq!(
        (
            c.search_seed.widen_tol_below,
            c.search_seed.widen_tol_factor
        ),
        (50, 2.0)
    );
    assert!(!c.canonical_json().contains("widen_tol"));
    for bad in [1.0, 0.5, f64::NAN, f64::INFINITY] {
        let mut c = Config::default();
        c.search_seed.widen_tol_factor = bad;
        assert!(c.validate().is_err(), "{bad} accepted");
    }
    let mut off = Config::default();
    off.search_seed.widen_tol_below = 0;
    assert!(off.validate().is_ok());
    assert!(off.canonical_json().contains(r#""widen_tol_below":0"#));
}

/// `search_seed.rescore` is off and absent from the canonical configuration by default, enters
/// it when set, and is refused on a grouped run.
#[test]
fn the_seed_rescore_is_opt_in_and_out_of_the_canonical_json_by_default() {
    let c = Config::default();
    assert!(!c.search_seed.rescore);
    assert!(!c.canonical_json().contains(r#""rescore":true"#));
    let mut on = Config::from_json(r#"{"search_seed":{"rescore":true}}"#).unwrap();
    assert!(on.validate().is_ok());
    assert_ne!(on.canonical_json(), c.canonical_json());
    on.groups.window_groups = 4;
    assert!(on.validate().is_err());
}

/// `search_seed.rt_prior` and its keys stay out of the canonical configuration at their
/// defaults, enter it when set, are range-checked, and are refused on a grouped run.
#[test]
fn the_seed_rt_prior_is_auto_and_out_of_the_canonical_json_by_default() {
    let c = Config::default();
    assert_eq!(c.search_seed.rt_prior, SeedRtPrior::Auto);
    // `extract` has rt_prior keys of its own; this is the seed's section.
    let seed_keys = |c: &Config| -> Vec<String> {
        let v: serde_json::Value = serde_json::from_str(&c.canonical_json()).unwrap();
        v["search_seed"]
            .as_object()
            .unwrap()
            .keys()
            .filter(|k| k.starts_with("rt_prior"))
            .cloned()
            .collect()
    };
    assert!(seed_keys(&c).is_empty());
    let mut on = Config::default();
    on.search_seed.rt_prior = SeedRtPrior::Soft;
    assert!(on.validate().is_ok());
    assert_eq!(seed_keys(&on), ["rt_prior"]);
    assert!(on.canonical_json().contains(r#""rt_prior":"soft""#));
    let parsed: Config =
        serde_json::from_str(r#"{"search_seed": {"rt_prior": "filter", "rt_prior_k": 5}}"#)
            .unwrap();
    assert_eq!(
        (parsed.search_seed.rt_prior, parsed.search_seed.rt_prior_k),
        (SeedRtPrior::Filter, 5.0)
    );
    let bad: [fn(&mut SearchSeedConfig); 5] = [
        |s| s.rt_prior_k = 0.0,
        |s| s.rt_prior_lambda = -1.0,
        |s| s.rt_prior_c = f64::NAN,
        |s| s.rt_prior_n_start = 5,
        |s| s.rt_prior_q_fit = 0.0,
    ];
    for f in bad {
        let mut c = Config::default();
        f(&mut c.search_seed);
        assert!(c.validate().is_err());
    }
    on.groups.window_groups = 4;
    assert!(on.validate().is_err());
    // `auto` and `off` validate on a grouped run.
    let mut grouped = Config::default();
    grouped.groups.window_groups = 4;
    assert!(grouped.validate().is_ok());
    grouped.search_seed.rt_prior = SeedRtPrior::Off;
    assert!(grouped.validate().is_ok());
}

/// `run` / `run-experiment`: `auto` resolves to `soft` before hashing when every input
/// carries 1/K0 and to `off` (absent, the hash unchanged) otherwise; an explicit value is
/// kept, and a grouped run resolves to `off` rather than to a refusal.
#[test]
fn the_seed_rt_prior_resolves_to_soft_on_diapasef_only() {
    let c = Config::default();
    let mut three_d = Config::default();
    three_d.resolve_seed_rt_prior(false);
    assert_eq!(three_d.search_seed.rt_prior, SeedRtPrior::Off);
    assert_eq!(three_d.canonical_json(), c.canonical_json());
    let mut im = Config::default();
    im.predict_frag.deeplc_python = Some("py".into());
    im.resolve_seed_rt_prior(true);
    assert_eq!(im.search_seed.rt_prior, SeedRtPrior::Soft);
    assert!(im.search_seed.rt_prior_from_default);
    assert_eq!(
        im.search_seed.rt_prior_deeplc,
        Some(("py".to_string(), "scripts".to_string()))
    );
    // The interpreter is never part of the seed's canonical section.
    assert!(!im.canonical_json().contains("rt_prior_deeplc"));
    assert!(im.canonical_json().contains(r#""rt_prior":"soft""#));
    assert!(im.validate().is_ok());
    for explicit in [SeedRtPrior::Off, SeedRtPrior::Filter] {
        let mut e = Config::default();
        e.search_seed.rt_prior = explicit;
        e.resolve_seed_rt_prior(true);
        assert_eq!(e.search_seed.rt_prior, explicit);
        assert!(!e.search_seed.rt_prior_from_default);
    }
    let parsed: Config = serde_json::from_str(r#"{"search_seed": {"rt_prior": "off"}}"#).unwrap();
    let mut parsed_im = parsed.clone();
    parsed_im.resolve_seed_rt_prior(true);
    assert_eq!(parsed_im.search_seed.rt_prior, SeedRtPrior::Off);
    assert_eq!(parsed.canonical_json(), c.canonical_json());
    let mut grouped = Config::default();
    grouped.groups.window_groups = 4;
    grouped.resolve_seed_rt_prior(true);
    assert_eq!(grouped.search_seed.rt_prior, SeedRtPrior::Off);
    assert!(grouped.validate().is_ok());
}

/// `digest.cleavage_rule` belongs to `enzyme = "custom"` only, a custom rule must
/// parse, every preset resolves to its rule, and an unset rule leaves the canonical
/// configuration (and so every config hash and library cache key) as it was.
#[test]
fn cleavage_rules_validate_and_stay_out_of_the_canonical_json_when_unset() {
    let with = |enzyme: Enzyme, rule: Option<&str>| {
        let mut c = Config::default();
        c.digest.enzyme = enzyme;
        c.digest.cleavage_rule = rule.map(str::to_string);
        c.validate()
    };
    assert!(with(Enzyme::Custom, None).is_err());
    assert!(with(Enzyme::Custom, Some("K*,R*,D*,!*P")).is_ok());
    assert!(with(Enzyme::Custom, Some("KRP")).is_err());
    assert!(with(Enzyme::Trypsin, Some("K*")).is_err());
    for e in [
        Enzyme::TrypsinP,
        Enzyme::Trypsin,
        Enzyme::LysC,
        Enzyme::LysN,
        Enzyme::ArgC,
        Enzyme::AspN,
        Enzyme::GluC,
        Enzyme::Chymotrypsin,
        Enzyme::NonSpecific,
    ] {
        assert!(with(e, None).is_ok(), "{e:?}");
        let named: Enzyme = serde_json::from_value(serde_json::json!(e.name())).unwrap();
        assert_eq!(named, e);
    }
    let json = serde_json::to_string(&DigestConfig::default()).unwrap();
    assert!(!json.contains("cleavage_rule"), "{json}");
    // `semi_specific` likewise, and it is refused where every bond is already cut.
    assert!(!json.contains("semi_specific"), "{json}");
    let semi = |enzyme: Enzyme| {
        let mut c = Config::default();
        c.digest.enzyme = enzyme;
        c.digest.semi_specific = true;
        c.validate()
    };
    assert!(semi(Enzyme::TrypsinP).is_ok());
    assert!(semi(Enzyme::NonSpecific).is_err());
    let parsed: DigestConfig =
        serde_json::from_str(r#"{"enzyme": "custom", "cleavage_rule": "E*,D*"}"#).unwrap();
    assert_eq!(
        parsed.rule().unwrap(),
        crate::cleavage::CleavageRule::parse("E*,D*").unwrap()
    );
}

#[test]
fn the_default_extraction_gate_is_window_mean_at_0_6() {
    // Both the field default and the enum default: ExtractConfig::default() used to
    // set the mode explicitly, so changing only the enum's #[default] left the engine
    // on apex_pearson.
    let e = ExtractConfig::default();
    assert_eq!(e.gate_mode, GateMode::WindowMean);
    assert_eq!(e.gate_min_score, 0.6);
    assert_eq!(e.gate_rt_weight, 0.2);
    assert_eq!(GateMode::default(), GateMode::WindowMean);
    let parsed: ExtractConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(parsed.gate_mode, GateMode::WindowMean);
}

#[test]
fn the_apex_window_is_chosen_by_instrument_unless_given() {
    let c = Config::default();
    assert_eq!(c.extract.apex_count_window, APEX_COUNT_WINDOW_AUTO);
    assert_eq!(c.extract.apex_count_window_for(true), 1);
    assert_eq!(c.extract.apex_count_window_for(false), 5);
    assert!(c.search_seed.two_pass_mass_cal);
    let auto: ExtractConfig = serde_json::from_str(r#"{"apex_count_window": "auto"}"#).unwrap();
    assert_eq!(auto.apex_count_window, APEX_COUNT_WINDOW_AUTO);
    let zero: ExtractConfig = serde_json::from_str(r#"{"apex_count_window": 0}"#).unwrap();
    assert_eq!(zero.apex_count_window_for(true), 1);
    // A number is used as given, on any instrument.
    let three: ExtractConfig = serde_json::from_str(r#"{"apex_count_window": 3}"#).unwrap();
    assert_eq!(three.apex_count_window_for(true), 3);
    assert_eq!(three.apex_count_window_for(false), 3);
    let bad = serde_json::from_str::<ExtractConfig>(r#"{"apex_count_window": "wide"}"#);
    assert!(bad.unwrap_err().to_string().contains("apex_count_window"));
    // The canonical form stays numeric, so existing config hashes are unchanged.
    let json = serde_json::to_value(&auto).unwrap();
    assert_eq!(json["apex_count_window"], 0);
    Config::default().validate().unwrap();
}

#[test]
fn the_sensitivity_options_are_on_by_default() {
    // Promoted together on 2026-10-08 (PR #166): HYE Astral + QE, the QE and Astral
    // HeLa entrapment pools, the single cells and the immuno run.
    let c = Config::default();
    assert_eq!(c.extract.ms1_calibrate, Ms1Calibrate::Offset);
    assert_eq!(c.extract.prec_tol_ppm_for(false), 3.0);
    assert!(c.extract.emit_rt_window);
    assert_eq!(c.extract.fixed_scan_window, 2);
    assert_eq!(c.extract.ms1_scan_halfwidth, 1);
    assert_eq!(c.rt_im_train.local_window_anchors, 100);
    assert!(c.rt_im_train.composition_correction);
    assert_eq!(c.rescore.shadow_min_shared, 3);
    let parsed: Config = serde_json::from_str("{}").unwrap();
    assert_eq!(parsed.extract.prec_tol_ppm_for(false), 3.0);
    assert_eq!(parsed.rescore.shadow_min_shared, 3);
}

/// The diaPASEF default of `extract.prec_tol_ppm`: unset is 10 ppm on 1/K0 spectra and 3
/// without, an explicit value always wins, and unset is written as 3 so the canonical
/// configuration (and the config hash) of a 3D search is unchanged.
#[test]
fn prec_tol_ppm_resolves_on_1k0_and_keeps_the_3d_canonical_form() {
    let c = Config::default();
    assert_eq!(c.extract.prec_tol_ppm, None);
    assert_eq!(c.extract.prec_tol_ppm_for(false), PREC_TOL_PPM);
    assert_eq!(c.extract.prec_tol_ppm_for(true), PREC_TOL_PPM_IM);
    assert!(c.canonical_json().contains(r#""prec_tol_ppm":3.0"#));
    // "auto" and null are unset; a number is explicit and wins on either kind of spectra.
    for j in [
        r#"{}"#,
        r#"{"prec_tol_ppm": "auto"}"#,
        r#"{"prec_tol_ppm": null}"#,
    ] {
        let e: ExtractConfig = serde_json::from_str(j).unwrap();
        assert_eq!(e.prec_tol_ppm, None, "{j}");
    }
    for v in [3.0, 5.0, 20.0] {
        let e: ExtractConfig =
            serde_json::from_str(&format!(r#"{{"prec_tol_ppm": {v}}}"#)).unwrap();
        assert_eq!(e.prec_tol_ppm_for(false), v);
        assert_eq!(e.prec_tol_ppm_for(true), v);
    }
    assert!(serde_json::from_str::<ExtractConfig>(r#"{"prec_tol_ppm": "wide"}"#).is_err());
    // An explicit 3 and unset have one canonical form without 1/K0.
    let mut three = Config::default();
    three.extract.prec_tol_ppm = Some(3.0);
    assert_eq!(three.canonical_json(), c.canonical_json());
    // `run` / `run-experiment`: resolved to 10 before hashing only when every input
    // carries 1/K0; an explicit value is kept.
    let mut d = Config::default();
    d.resolve_prec_tol_ppm(false);
    assert_eq!(d.canonical_json(), c.canonical_json());
    d.resolve_prec_tol_ppm(true);
    assert_eq!(d.extract.prec_tol_ppm, Some(PREC_TOL_PPM_IM));
    assert!(d.canonical_json().contains(r#""prec_tol_ppm":10.0"#));
    let mut five = Config::default();
    five.extract.prec_tol_ppm = Some(5.0);
    five.resolve_prec_tol_ppm(true);
    assert_eq!(five.extract.prec_tol_ppm, Some(5.0));
    // Validated as before: unset passes, a non-positive value does not.
    assert!(c.validate().is_ok());
    let mut bad = Config::default();
    bad.extract.prec_tol_ppm = Some(0.0);
    assert!(bad.validate().is_err());
}

/// `convert.tdf_ms1_denoise` is off by default (part of the diaPASEF default) and left out
/// of the canonical configuration when off, so the config hash of a configuration that
/// does not set it is unchanged; on, it is recorded.
#[test]
fn tdf_ms1_denoise_is_off_by_default_and_absent_when_off() {
    let c = Config::default();
    assert!(!c.convert.tdf_ms1_denoise);
    assert!(!c.canonical_json().contains("tdf_ms1_denoise"));
    let on: Config = serde_json::from_str(r#"{"convert":{"tdf_ms1_denoise":true}}"#).unwrap();
    assert!(on.convert.tdf_ms1_denoise);
    assert!(on.canonical_json().contains(r#""tdf_ms1_denoise":true"#));
}

#[test]
fn quant_fixed_window_fields_round_trip_and_are_validated() {
    let c = Config::from_json(
        r#"{"quant":{"fragment_selection":"predicted","top_n_fragments":12,
                 "fixed_window_s":5.0,"fixed_scan_halfwidth":3,"baseline_subtract":true,
                 "baseline_flank_scans":8,"baseline_quantile":0.5}}"#,
    )
    .unwrap();
    assert_eq!(c.quant.fragment_selection, FragmentSelection::Predicted);
    assert_eq!(c.quant.top_n_fragments, 12);
    assert_eq!(c.quant.fixed_window_s, 5.0);
    assert_eq!(c.quant.fixed_scan_halfwidth, 3);
    assert_eq!(c.quant.baseline_subtract, BaselineSubtract::On);
    assert_eq!(c.quant.baseline_flank_scans, 8);
    assert_eq!(c.quant.baseline_quantile, 0.5);

    // Defaults: the fixed +/-3-sample window since 2026-10-04 (seconds form off), the
    // pattern fit and the background chosen from the data since 2026-11-07.
    // `fixed_scan_halfwidth: 0` restores the walked window a config written before
    // 2026-10-04 quantified with.
    let d = QuantConfig::default();
    assert_eq!(d.fragment_selection, FragmentSelection::PatternFit);
    assert_eq!(d.fixed_scan_halfwidth, 3);
    assert_eq!(d.fixed_window_s, 0.0);
    assert_eq!(d.baseline_subtract, BaselineSubtract::Auto);
    assert_eq!(
        Config::default().quant.fragment_selection,
        d.fragment_selection
    );

    assert!(Config::from_json(r#"{"quant":{"fixed_window_s":-1.0}}"#).is_err());
    assert!(Config::from_json(r#"{"quant":{"baseline_quantile":1.5}}"#).is_err());
    assert!(Config::from_json(r#"{"quant":{"baseline_quantile":-0.5}}"#).is_err());
    // Unknown enum variants must fail rather than fall back to the default ranking.
    assert!(Config::from_json(r#"{"quant":{"fragment_selection":"library"}}"#).is_err());
}

#[test]
fn shipped_configs_parse() {
    // `Config` is `deny_unknown_fields`, so a documentation key such as `_comment` in a
    // shipped config is a hard PARSE error -- the whole config is rejected before any
    // value is read. That shipped once and was only caught by running `doctor` on the
    // deployment target. The workspace suite passing while a shipped config was unusable
    // is the gap this closes: a config is an artifact the engine must accept, not merely
    // a file that happens to be valid JSON.
    //
    // Only TRACKED configs are listed. Machine- or collaborator-specific configs stay
    // untracked (see .gitignore), so they are checked by `mumdia doctor`, not here.
    // CARGO_MANIFEST_DIR is rust/mumdia/crates/mumdia-core, four levels below the
    // repository root. The root was once three levels up, which resolved to `rust/`,
    // found no config at all and passed vacuously through the `continue` below.
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../..");
    let examples_present = std::path::Path::new(&format!("{root}/configs/examples")).is_dir();
    let mut checked = 0usize;
    for name in [
        "configs/examples/native.json",
        "configs/examples/fasta-sidecars.json",
        "configs/examples/diann-library.json",
        "configs/examples/fasta-peptdeep.json",
        "configs/examples/diapasef.json",
        "configs/examples/ztscan.json",
        "configs/examples/prescreen-balanced.json",
        "configs/examples/prescreen-oxidation.json",
        "docker/config.dia.json",
        "docker/config.diann-lib.json",
    ] {
        let path = format!("{root}/{name}");
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue; // absent in some checkout layouts
        };
        let c = Config::from_json(&text)
            .unwrap_or_else(|e| panic!("shipped config {name} does not parse: {e}"));
        c.validate()
            .unwrap_or_else(|e| panic!("shipped config {name} does not validate: {e}"));
        checked += 1;
    }
    // In a full checkout every listed config must have been read.
    if examples_present {
        assert_eq!(checked, 10, "a listed shipped config was not found");
    }
}

#[test]
fn rescore_defaults_are_the_training_recipe_and_json_omission_keeps_them() {
    let d = RescoreConfig::default();
    assert_eq!(d.feature_preset, FeaturePreset::All);
    assert_eq!(d.train_neg_ratio, 2.0);
    assert_eq!(d.train_neg_select, NegSelect::Hybrid);
    assert_eq!(d.train_warm_epochs, 5);
    // A config that does not mention them gets the same values (no field-level
    // serde default shadowing the struct default), and each can be switched off.
    let c = Config::from_json(r#"{"rescore":{"classifier":"native_tda"}}"#).expect("parses");
    assert_eq!(c.rescore.feature_preset, FeaturePreset::All);
    assert_eq!(c.rescore.train_neg_ratio, 2.0);
    assert_eq!(c.rescore.train_neg_select, NegSelect::Hybrid);
    assert_eq!(c.rescore.train_warm_epochs, 5);
    let c = Config::from_json(
            r#"{"rescore":{"feature_preset":"compact","train_neg_ratio":0.0,"train_neg_select":"random","train_warm_epochs":0}}"#,
        )
        .expect("parses");
    assert_eq!(c.rescore.feature_preset, FeaturePreset::Compact);
    assert_eq!(c.rescore.train_neg_ratio, 0.0);
    assert_eq!(c.rescore.train_neg_select, NegSelect::Random);
    assert_eq!(c.rescore.train_warm_epochs, 0);
}

#[test]
fn a_collision_energy_outside_the_nce_range_is_refused() {
    // The commonest way to get this wrong is to copy the absolute energy out of the
    // method file, which the model would accept and predict nonsense from.
    for bad in ["0.0", "-5.0", "120.0"] {
        let e = Config::from_json(&format!(r#"{{"predict_frag":{{"peptdeep_nce":{bad}}}}}"#))
            .unwrap_err()
            .to_string();
        assert!(e.contains("peptdeep_nce"), "{bad}: {e}");
    }
    for ok in ["1.0", "27.5", "100.0"] {
        let c = format!(r#"{{"predict_frag":{{"peptdeep_nce":{ok}}}}}"#);
        assert!(Config::from_json(&c).is_ok(), "{ok} must be accepted");
    }
    let e = Config::from_json(r#"{"predict_frag":{"peptdeep_instrument":"  "}}"#)
        .unwrap_err()
        .to_string();
    assert!(e.contains("peptdeep_instrument"), "{e}");
    assert_eq!(Config::default().predict_frag.peptdeep_nce, 30.0);
    assert_eq!(Config::default().predict_frag.peptdeep_model, "generic");
}

#[test]
fn library_irt_resolves_per_mode_and_interpreter() {
    let mut rt = RtImTrainConfig::default();
    assert_eq!(rt.library_irt, LibraryIrt::Auto);
    // Under the shipped defaults the separate base-model pass does NOT run, because
    // multi-head calibration re-predicts the library itself against this run's
    // anchors. Turning multi-head off restores it; that is the case below.
    assert!(!rt.repredicts_library_irt(true, true));
    rt.multihead_calibration = Some(0);
    assert!(rt.repredicts_library_irt(true, true));
    assert!(
        !rt.repredicts_library_irt(true, false),
        "auto without an interpreter keeps the library iRT"
    );
    assert!(
        !rt.repredicts_library_irt(false, true),
        "FASTA mode never re-predicts"
    );
    rt.finetune_deeplc = true;
    assert!(
        !rt.repredicts_library_irt(true, true),
        "the fine-tune re-predicts by itself"
    );
    rt.finetune_deeplc = false;
    rt.multihead_calibration = Some(0);
    rt.library_irt = LibraryIrt::Library;
    assert!(!rt.repredicts_library_irt(true, true));
    rt.library_irt = LibraryIrt::Deeplc;
    assert!(
        rt.repredicts_library_irt(true, false),
        "explicit deeplc is a preflight matter, not a fallback"
    );
    let c = Config::from_json(r#"{"rt_im_train":{"library_irt":"deeplc"}}"#).expect("parses");
    assert_eq!(c.rt_im_train.library_irt, LibraryIrt::Deeplc);
    let c = Config::from_json("{}").expect("parses");
    assert_eq!(c.rt_im_train.library_irt, LibraryIrt::Auto);
}

#[test]
fn the_rt_library_scope_governs_multi_head_as_well_as_the_fine_tune() {
    // Both adaptations are the same shape of work -- one full re-prediction of the
    // library per run -- so one knob amortises both. Multi-head was per-run
    // unconditionally until 2026-09-14, which on a six-file Astral experiment meant
    // six 362 MB re-predictions of the same 9.4M-row library.
    let d = Config::default();
    assert_eq!(
        d.experiment.rt_library_scope,
        RtLibraryScope::FirstRunOnly,
        "sharing is the default, as it already was for the fine-tune"
    );
    // The old spelling keeps working; it is what the field was called when only the
    // fine-tune could be shared.
    let old = Config::from_json(r#"{"experiment":{"finetune_scope":"per_run"}}"#).unwrap();
    assert_eq!(old.experiment.rt_library_scope, RtLibraryScope::PerRun);
    let new = Config::from_json(r#"{"experiment":{"rt_library_scope":"per_run"}}"#).unwrap();
    assert_eq!(new.experiment.rt_library_scope, RtLibraryScope::PerRun);
    // And the two spellings mean the same thing.
    assert_eq!(
        old.experiment.rt_library_scope,
        new.experiment.rt_library_scope
    );
}
#[test]
fn experiment_rt_library_scope_defaults_to_first_run_only() {
    // The expensive default must be the cheap one: paying a DeepLC fine-tune per run
    // is hours-to-days on a large experiment, and each run calibrates itself anyway.
    assert_eq!(
        Config::default().experiment.rt_library_scope,
        RtLibraryScope::FirstRunOnly
    );
    let c = Config::from_json("{}").expect("empty config parses");
    assert_eq!(c.experiment.rt_library_scope, RtLibraryScope::FirstRunOnly);
    let c = Config::from_json(r#"{"experiment":{"finetune_scope":"per_run"}}"#)
        .expect("per_run parses");
    assert_eq!(c.experiment.rt_library_scope, RtLibraryScope::PerRun);
    // Old configs that predate the section keep working.
    let c = Config::from_json(r#"{"experiment":{"parallel_runs":3}}"#).expect("parses");
    assert_eq!(c.experiment.parallel_runs, 3);
    assert_eq!(c.experiment.rt_library_scope, RtLibraryScope::FirstRunOnly);
}

#[test]
fn experiment_parallel_runs_defaults_to_auto() {
    // "auto" (0) since 2026-09-27: memory-bounded on Linux and Windows, one chain at a time where
    // there is no memory reading (`sched::resolve_for_host`), byte-identical outputs
    // either way. An explicit count is kept exactly, and 1 is still the historical
    // sequential orchestrator.
    assert_eq!(Config::default().experiment.parallel_runs, 0);
    // Old configs written before the section existed must still parse.
    let c = Config::from_json("{}").expect("empty config parses");
    assert_eq!(c.experiment.parallel_runs, 0);
    let c = Config::from_json(r#"{"experiment":{"parallel_runs":4}}"#).expect("parses");
    assert_eq!(c.experiment.parallel_runs, 4);
    let c = Config::from_json(r#"{"experiment":{"parallel_runs":1}}"#).expect("parses");
    assert_eq!(c.experiment.parallel_runs, 1);
}

#[test]
fn overlap_front_threads_defaults_to_auto_and_parses_counts_and_the_word() {
    assert_eq!(Config::default().experiment.overlap_front_threads, None);
    for (text, want) in [
        (r#"{"experiment":{"overlap_front_threads":"auto"}}"#, None),
        (r#"{"experiment":{"overlap_front_threads":"Auto"}}"#, None),
        (r#"{"experiment":{"overlap_front_threads":null}}"#, None),
        (r#"{"experiment":{"overlap_front_threads":0}}"#, Some(0)),
        (r#"{"experiment":{"overlap_front_threads":32}}"#, Some(32)),
    ] {
        let c = Config::from_json(text).expect("parses");
        assert_eq!(c.experiment.overlap_front_threads, want, "{text}");
    }
    let err = Config::from_json(r#"{"experiment":{"overlap_front_threads":"lots"}}"#)
        .expect_err("an unknown word is refused");
    assert!(err.to_string().contains("overlap_front_threads"), "{err}");
    // An explicit count round-trips as the number it was.
    let c = Config::from_json(r#"{"experiment":{"overlap_front_threads":32}}"#).unwrap();
    assert!(c.canonical_json().contains(r#""overlap_front_threads":32"#));
}

#[test]
fn experiment_parallel_runs_accepts_auto_as_zero() {
    // "auto" is stored as 0, so the canonical JSON of every numeric setting, and so
    // its config hash, is what it was before the word existed.
    for text in [
        r#"{"experiment":{"parallel_runs":"auto"}}"#,
        r#"{"experiment":{"parallel_runs":"AUTO"}}"#,
        r#"{"experiment":{"parallel_runs":0}}"#,
    ] {
        let c = Config::from_json(text).expect("auto parses");
        assert_eq!(c.experiment.parallel_runs, 0, "{text}");
    }
    let err = Config::from_json(r#"{"experiment":{"parallel_runs":"many"}}"#)
        .expect_err("an unknown word is refused");
    assert!(err.to_string().contains("parallel_runs"), "{err}");
    let three = Config::from_json(r#"{"experiment":{"parallel_runs":3}}"#).unwrap();
    assert!(three.canonical_json().contains(r#""parallel_runs":3"#));
}

#[test]
fn default_roundtrips() {
    let c = Config::default();
    let j = serde_json::to_string(&c).unwrap();
    let back: Config = serde_json::from_str(&j).unwrap();
    assert_eq!(back.digest.min_len, 5);
    assert_eq!(back.features.set, FeatureSet::Minimal);
    assert_eq!(back.search_seed.top_n_peaks, 300);
    assert!(back.rescore.strict);
}

#[test]
fn default_canonical_json_is_pinned() {
    // The manifest's `config_hash` hashes this text, and a run with no 1/K0 must keep it
    // byte-identical. A new field serialized at its default, or a default changed by
    // mistake, moves the hash of every run and fails here. Update the snapshot only with
    // a default that is meant to change, and say so in the CHANGELOG.
    assert_eq!(
        Config::default().canonical_json(),
        include_str!("../default_canonical.json").trim()
    );
}

#[test]
fn unknown_key_rejected() {
    let j = r#"{"digest":{"min_len":7,"bogus":1}}"#;
    assert!(Config::from_json(j).is_err());
}

#[test]
fn partial_override_keeps_defaults() {
    let j = r#"{"digest":{"min_len":7}}"#;
    let c = Config::from_json(j).unwrap();
    assert_eq!(c.digest.min_len, 7);
    assert_eq!(c.digest.max_len, 50);
    assert_eq!(c.peptidoforms.charge_max, 3);
    assert_eq!(c.search_seed.top_n_peaks, 300);
}

#[test]
fn precursor_q_quant_filter_parses_and_serializes() {
    let c = Config::from_json(r#"{"quant":{"q_filter":"precursor_q"}}"#).unwrap();
    assert_eq!(c.quant.q_filter, QuantQColumn::PrecursorQ);
    assert_eq!(
        serde_json::to_string(&c.quant.q_filter).unwrap(),
        r#""precursor_q""#
    );
}

#[test]
fn invalid_rescore_contracts_are_rejected() {
    assert!(Config::from_json(r#"{"rescore":{"folds":1}}"#).is_err());
    assert!(Config::from_json(r#"{"rescore":{"num_iter":0}}"#).is_err());
    assert!(Config::from_json(r#"{"rescore":{"classifier":"nn_torch"}}"#).is_err());
    assert!(Config::from_json(r#"{"rescore":{"classifier":"percolator"}}"#).is_err());
    assert!(Config::from_json(r#"{"rescore":{"classifier":"entrapment"}}"#).is_err());
}

#[test]
fn the_bounds_added_for_tolerances_weights_and_mod_residues() {
    for bad in [
        // One fragment-index bin per tolerance width: 2e-5 ppm asked for hundreds of GB.
        r#"{"extract":{"frag_tol_ppm":2e-5}}"#,
        r#"{"extract":{"frag_tol_ppm":0.009}}"#,
        r#"{"search_seed":{"fragment_tol_ppm":0.001}}"#,
        r#"{"search_seed":{"frag_tol_floor_ppm":0.0}}"#,
        r#"{"search_seed":{"frag_tol_floor_ppm":-5.0}}"#,
        r#"{"extract":{"gate_rt_weight":-0.2}}"#,
        r#"{"extract":{"ms1_ppm_offset":-1e6}}"#,
        r#"{"extract":{"ms1_ppm_offset":-2e6}}"#,
        r#"{"extract":{"apex_gaussian_sigma_scans":1000.5}}"#,
        r#"{"extract":{"apex_gaussian_sigma_scans":1e18}}"#,
        r#"{"extract":{"retain_top_peaks":256}}"#,
        // An `anywhere` rule on a letter no sequence carries modifies nothing.
        r#"{"peptidoforms":{"variable_mods":[{"residue":"c","name":"Carbamidomethyl"}]}}"#,
        r#"{"peptidoforms":{"fixed_mods":[{"residue":"X","name":"Oxidation"}]}}"#,
        r#"{"peptidoforms":{"variable_mods":[{"residue":"*","name":"Acetyl"}]}}"#,
        r#"{"peptidoforms":{"variable_mods":[{"residue":"1","name":"Oxidation"}]}}"#,
    ] {
        assert!(Config::from_json(bad).is_err(), "{bad} must be rejected");
    }
    for ok in [
        r#"{"extract":{"frag_tol_ppm":0.01}}"#,
        r#"{"search_seed":{"fragment_tol_ppm":0.01}}"#,
        r#"{"search_seed":{"frag_tol_floor_ppm":0.001}}"#,
        r#"{"extract":{"gate_rt_weight":0.0}}"#,
        r#"{"extract":{"ms1_ppm_offset":-999999.0}}"#,
        r#"{"extract":{"ms1_ppm_offset":12.5}}"#,
        r#"{"extract":{"apex_gaussian_sigma_scans":1000.0}}"#,
        r#"{"extract":{"retain_top_peaks":255}}"#,
        r#"{"peptidoforms":{"variable_mods":[{"residue":"M","name":"Oxidation"}]}}"#,
        r#"{"peptidoforms":{"variable_mods":[
                {"residue":"*","name":"Acetyl","position":"protein_n_term"}]}}"#,
    ] {
        assert!(Config::from_json(ok).is_ok(), "{ok} must be accepted");
    }
    // JSON has no NaN, but a configuration built in code can hold one.
    let nan = |set: fn(&mut Config)| {
        let mut c = Config::default();
        set(&mut c);
        c.validate().is_err()
    };
    assert!(nan(|c| c.search_seed.frag_tol_floor_ppm = f64::NAN));
    assert!(nan(|c| c.extract.gate_rt_weight = f64::NAN));
    assert!(nan(|c| c.extract.ms1_ppm_offset = f64::NAN));
    assert!(nan(|c| c.extract.ms1_ppm_offset = f64::NEG_INFINITY));
}

#[test]
fn numeric_domains_are_validated_at_load() {
    // The three values docs/29 #18 reproduced as accepted: a negative q threshold
    // excluded every discovery, a negative multiplier was clamped into a one-second
    // window, and a fraction above one fed the training recipe out of its domain.
    for bad in [
        r#"{"quant":{"q_threshold":-0.1}}"#,
        r#"{"rt_im_train":{"rt_window_multiplier":-1.0}}"#,
        r#"{"rescore":{"train_margin_frac":2.0}}"#,
        r#"{"digest":{"min_len":10,"max_len":5}}"#,
        r#"{"digest":{"min_len":0}}"#,
        r#"{"peptidoforms":{"charge_min":3,"charge_max":2}}"#,
        r#"{"rt_im_train":{"window_holdout_frac":1.0}}"#,
        // The bound the stage applies, now checked at load.
        r#"{"rt_im_train":{"window_holdout_frac":0.95}}"#,
        r#"{"rt_im_train":{"window_holdout_frac":0.3,"adaptive_rt_window":true}}"#,
        r#"{"rt_im_train":{"local_window_multiplier":0.0}}"#,
        r#"{"rescore":{"features":[]}}"#,
        r#"{"rescore":{"features":["a"],"features_file":"f.txt"}}"#,
        r#"{"rt_im_train":{"p_rt":0.0}}"#,
        r#"{"search_seed":{"min_matched_peaks":0}}"#,
        r#"{"convert":{"parallel_conversions":0}}"#,
        r#"{"rescore":{"train_neg_ratio":-1.0}}"#,
        r#"{"predict_frag":{"top_n_fragments":0}}"#,
        // docs/30 R5: the five values the follow-up review found still accepted.
        r#"{"mbr":{"q_anchor":-0.1}}"#,
        r#"{"mbr":{"q_anchor":2.0,"min_anchor_runs":0}}"#,
        r#"{"mbr":{"min_anchor_runs":0}}"#,
        r#"{"extract":{"min_matched_fraction":2.0}}"#,
        r#"{"features":{"bound_peak_fraction":-1.0}}"#,
        r#"{"quant":{"reliable_q":2.0}}"#,
        r#"{"features":{"coelution_corr_threshold":1.5}}"#,
        r#"{"extract":{"frag_tol_ppm":0.0}}"#,
        r#"{"extract":{"bucket_size":1000}}"#,
        r#"{"extract":{"retain_top_peaks":1,"promote_top_peaks":3}}"#,
        r#"{"rescore":{"folds":1}}"#,
        r#"{"quant":{"top_n_peptides":0}}"#,
        r#"{"rescore":{"train_fdr":0.0}}"#,
    ] {
        assert!(Config::from_json(bad).is_err(), "{bad} must be rejected");
    }
    // Documented zero semantics survive: no negative cap, in-sample window sizing,
    // an uncapped subsample, a row-cap subsample above one. And the boundaries of
    // every new domain are accepted, not only their violations rejected.
    for ok in [
        r#"{"rescore":{"train_neg_ratio":0}}"#,
        r#"{"rt_im_train":{"window_holdout_frac":0.0}}"#,
        r#"{"rt_im_train":{"window_holdout_frac":0.9}}"#,
        r#"{"rescore":{"train_subsample":0.0}}"#,
        r#"{"rescore":{"train_subsample":2000}}"#,
        r#"{"rescore":{"max_feature_matrix_gib":0}}"#,
        r#"{"extract":{"apex_rt_prior_s":0.0}}"#,
        r#"{"mbr":{"q_anchor":1.0}}"#,
        r#"{"mbr":{"q_anchor":0.001,"min_anchor_runs":1}}"#,
        r#"{"extract":{"min_matched_fraction":0.0}}"#,
        r#"{"extract":{"min_matched_fraction":1.0}}"#,
        r#"{"features":{"bound_peak_fraction":1.0}}"#,
        r#"{"quant":{"reliable_q":0.001}}"#,
        r#"{"features":{"coelution_corr_threshold":-1.0}}"#,
        r#"{"mbr":{"consensus_corr_min":0.0}}"#,
        r#"{"compete":{"margin":0.0}}"#,
        r#"{"quant":{"fixed_window_s":0.0}}"#,
        r#"{"extract":{"bucket_size":4096}}"#,
        r#"{"extract":{"retain_top_peaks":3,"promote_top_peaks":3}}"#,
        r#"{"rescore":{"folds":2}}"#,
    ] {
        assert!(Config::from_json(ok).is_ok(), "{ok} must be accepted");
    }
    assert!(Config::default().validate().is_ok());
}

#[test]
fn chromatogram_schema_accepts_one_and_two_and_names_the_rejected_value_on_one_line() {
    for ok in [1u32, 2] {
        let json = format!(r#"{{"extract":{{"chromatogram_schema":{ok}}}}}"#);
        assert!(Config::from_json(&json).is_ok(), "{json} must be accepted");
    }
    for bad in [0u32, 3] {
        let mut cfg = Config::default();
        cfg.extract.chromatogram_schema = bad;
        let msg = cfg.validate().expect_err("must be rejected").to_string();
        assert!(
            msg.contains("extract.chromatogram_schema") && msg.contains(&format!("not {bad}")),
            "{msg}"
        );
        // A string continuation must drop the line break and the indentation: no
        // control characters and no run of spaces inside the sentence.
        assert!(
            !msg.contains('\r') && !msg.contains('\n') && !msg.contains("  "),
            "{msg:?}"
        );
    }
}

#[test]
fn mbr_defaults_to_the_second_pass_and_the_transfer_is_refused() {
    let d = Config::default();
    assert_eq!(d.mbr.strategy, MbrStrategy::SecondPass);
    for old in ["empirical_library", "full", "rt_transfer"] {
        let json = format!(r#"{{"mbr":{{"strategy":"{old}"}}}}"#);
        // Still parsed and serialised as before, so the canonical configuration holds.
        let c: Config = serde_json::from_str(&json).unwrap();
        assert_eq!(c.mbr.strategy, MbrStrategy::RtTransfer, "{old}");
        assert!(c.canonical_json().contains(r#""strategy":"rt_transfer""#));
        // Refused at load and by validate().
        let e = Config::from_json(&json).unwrap_err().to_string();
        assert!(e.contains("second_pass, the default, replaces it"), "{e}");
        assert!(c.validate().is_err(), "{old}");
    }
    let none: Config = serde_json::from_str(r#"{"mbr":{"strategy":"none"}}"#).unwrap();
    assert_eq!(none.mbr.strategy, MbrStrategy::None);
    let sp: Config = serde_json::from_str(r#"{"mbr":{"strategy":"second_pass"}}"#).unwrap();
    assert_eq!(sp.mbr.strategy, MbrStrategy::SecondPass);
    assert!(d.validate().is_ok());
}

/// The native diaPASEF reader keys are omitted from the canonical configuration at their
/// defaults, so every configuration that does not set them keeps the config hash it had
/// before they existed. A non-default value is part of the configuration's identity.
#[test]
fn tdf_reader_keys_leave_the_default_config_hash_alone() {
    let d = Config::default();
    let canon = d.canonical_json();
    assert!(!canon.contains("tdf_"), "{canon}");
    let explicit = Config::from_json(
        r#"{"convert":{"tdf_mz_ppm":10.0,"tdf_im_gap_scans":30,"tdf_min_points":1,
                "tdf_mz_valley":0.0,"tdf_mz_smooth_ppm":8.0,"tdf_im_valley":0.0,
                "tdf_im_smooth_scans":8.0}}"#,
    )
    .unwrap();
    assert_eq!(explicit.canonical_json(), canon);
    for (json, key) in [
        (r#"{"convert":{"tdf_mz_ppm":12.0}}"#, r#""tdf_mz_ppm":12.0"#),
        (
            r#"{"convert":{"tdf_im_gap_scans":20}}"#,
            r#""tdf_im_gap_scans":20"#,
        ),
        (
            r#"{"convert":{"tdf_min_points":2}}"#,
            r#""tdf_min_points":2"#,
        ),
        (
            r#"{"convert":{"tdf_mz_valley":0.7}}"#,
            r#""tdf_mz_valley":0.7"#,
        ),
        (
            r#"{"convert":{"tdf_mz_smooth_ppm":4.0}}"#,
            r#""tdf_mz_smooth_ppm":4.0"#,
        ),
        (
            r#"{"convert":{"tdf_im_valley":0.5}}"#,
            r#""tdf_im_valley":0.5"#,
        ),
        (
            r#"{"convert":{"tdf_im_smooth_scans":4.0}}"#,
            r#""tdf_im_smooth_scans":4.0"#,
        ),
    ] {
        let c = Config::from_json(json).unwrap();
        assert!(c.canonical_json().contains(key), "{json}");
    }
    for bad in [
        r#"{"convert":{"tdf_mz_valley":1.0}}"#,
        r#"{"convert":{"tdf_im_valley":-0.1}}"#,
        r#"{"convert":{"tdf_mz_smooth_ppm":-1.0}}"#,
        r#"{"convert":{"tdf_mz_ppm":0.0}}"#,
        r#"{"convert":{"tdf_min_points":"two"}}"#,
    ] {
        assert!(Config::from_json(bad).is_err(), "{bad} must be refused");
    }
    assert!(Config::from_json(r#"{"convert":{"bruker_reader":"native"}}"#).is_err());
}

/// `convert.tdf_min_points = "auto"` is the default, stored as 0 (also accepted as
/// written) and left out of the canonical configuration, as 1 is; resolved to 1 it hashes as
/// the default, resolved to 2 as an explicit 2.
#[test]
fn tdf_min_points_auto_is_stored_as_zero_and_resolves_to_a_plain_value() {
    assert_eq!(
        Config::default().convert.tdf_min_points,
        TDF_MIN_POINTS_AUTO
    );
    for json in [
        r#"{"convert":{"tdf_min_points":"auto"}}"#,
        r#"{"convert":{"tdf_min_points":" AUTO "}}"#,
        r#"{"convert":{"tdf_min_points":0}}"#,
    ] {
        let c = Config::from_json(json).unwrap();
        assert_eq!(c.convert.tdf_min_points, TDF_MIN_POINTS_AUTO, "{json}");
        assert_eq!(
            c.canonical_json(),
            Config::default().canonical_json(),
            "{json}"
        );
    }
    let mut c = Config::from_json(r#"{"convert":{"tdf_min_points":"auto"}}"#).unwrap();
    c.convert.tdf_min_points = 1;
    assert_eq!(c.canonical_json(), Config::default().canonical_json());
    c.convert.tdf_min_points = 2;
    let two = Config::from_json(r#"{"convert":{"tdf_min_points":2}}"#).unwrap();
    assert_eq!(c.canonical_json(), two.canonical_json());
}

/// `extract.ms1_calibrate` keeps `true` and `false` as they were spelled and hashed;
/// `rt_im_train.q1_calibrate` is omitted from the canonical configuration at its default.
/// The MS1 shift is exactly the one-offset expression.
#[test]
fn the_calibration_keys_keep_the_config_hash() {
    let canon = Config::default().canonical_json();
    assert!(canon.contains(r#""ms1_calibrate":true"#), "{canon}");
    assert!(!canon.contains("q1_calibrate"), "{canon}");
    let off = Config::from_json(r#"{"extract":{"ms1_calibrate":false}}"#).unwrap();
    assert_eq!(off.extract.ms1_calibrate, Ms1Calibrate::Off);
    assert!(off.canonical_json().contains(r#""ms1_calibrate":false"#));
    let on = Config::from_json(r#"{"rt_im_train":{"q1_calibrate":true}}"#).unwrap();
    assert!(on.canonical_json().contains(r#""q1_calibrate":true"#));
    for bad in [
        r#"{"extract":{"ms1_calibrate":"grid"}}"#,
        r#"{"extract":{"ms1_calibrate":"surface"}}"#,
        r#"{"rt_im_train":{"q1_calibrate":true},"groups":{"window_groups":4}}"#,
    ] {
        assert!(Config::from_json(bad).is_err(), "{bad} must be refused");
    }
    let e = ExtractConfig {
        ms1_ppm_offset: 2.7,
        ..Default::default()
    };
    assert_eq!(e.ms1_shift().to_bits(), (1.0 + 2.7 * 1e-6f64).to_bits());
}

/// Refused at the parse, or, for a key whose prerequisite is left automatic, once a
/// standalone stage resolves the automatic keys of the ZT Scan analysis (off).
fn refused_standalone(json: &str) -> bool {
    match Config::from_json(json) {
        Err(_) => true,
        Ok(mut c) => {
            c.resolve_ztscan_off();
            c.validate().is_err()
        }
    }
}

/// The default configuration names no scanning-quadrupole key, and the removed Q1 sweep
/// keys are refused with the section that recorded why.
#[test]
fn the_q1_keys_leave_the_default_config_hash_alone() {
    let canon = Config::default().canonical_json();
    assert!(!canon.contains("q1_"), "{canon}");
    for bad in [
        r#"{"extract":{"q1_cycles":true}}"#,
        r#"{"extract":{"q1_profile":true}}"#,
        r#"{"extract":{"q1_gate_max_offset":0.5}}"#,
        r#"{"features":{"q1_features":true}}"#,
    ] {
        let e = Config::from_json(bad).unwrap_err().to_string();
        assert!(e.contains("docs/09_extract.md section 10"), "{e}");
    }
}

/// The per-fragment Q1 decision keys (phase 2 of the ZT Scan plan) are omitted at their
/// defaults, part of the identity when set, and refused without what they read; the
/// runtime model and the re-pick switch extract is handed never reach the configuration.
#[test]
fn the_q1_fragment_keys_leave_the_default_config_hash_alone() {
    let d = Config::default();
    let canon = d.canonical_json();
    for key in [
        "q1_fragments",
        "q1_fragment_features",
        "q1_repick",
        "shadow_q1",
        "q1_model",
    ] {
        assert!(!canon.contains(key), "{key}: {canon}");
    }
    let on = Config::from_json(
        r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true},
                "features":{"q1_fragment_features":true},"retrace":{"q1_repick":true},
                "rescore":{"shadow_q1":true}}"#,
    )
    .unwrap();
    let c = on.canonical_json();
    for key in [
        r#""q1_fragments":true"#,
        r#""q1_fragment_features":true"#,
        r#""q1_repick":true"#,
        r#""shadow_q1":true"#,
    ] {
        assert!(c.contains(key), "{key}: {c}");
    }
    let mut with_model = on.clone();
    with_model.extract.q1_model = Some(Q1FragModel {
        step_mz: 0.76,
        ..Default::default()
    });
    with_model.extract.q1_repick = true;
    assert_eq!(with_model.canonical_json(), c);
    for bad in [
        r#"{"extract":{"q1_fragments":true}}"#,
        r#"{"features":{"q1_fragment_features":true}}"#,
        r#"{"rescore":{"shadow_q1":true}}"#,
        r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true},
                "rescore":{"shadow_q1":true,"shadow_min_shared":0}}"#,
        r#"{"retrace":{"q1_repick":true}}"#,
        r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true,
                "promote_top_peaks":2,"retain_top_peaks":2},"retrace":{"q1_repick":true}}"#,
        r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true,
                "apex_refine_intensity":true},"retrace":{"q1_repick":true}}"#,
    ] {
        assert!(refused_standalone(bad), "{bad} must be refused");
    }
}

/// The phase-5 keys of the ZT Scan plan (`features.q1_precursor`, `features.q1_multiscale`)
/// are omitted at their defaults,
/// part of the identity when set, and refused without what they read or with what they
/// cannot combine with; extract's hidden switches and the learned tolerance never reach
/// the configuration.
#[test]
fn the_q1_score_and_deconvolution_keys_leave_the_default_config_hash_alone() {
    let canon = Config::default().canonical_json();
    for key in [
        "q1_precursor",
        "q1_multiscale",
        "q1_deconvolved",
        "q1_dec_tol_steps",
    ] {
        assert!(!canon.contains(key), "{key}: {canon}");
    }
    let on = Config::from_json(
        r#"{"rt_im_train":{"q1_calibrate":true},
                "extract":{"q1_fragments":true},
                "features":{"q1_precursor":true,"q1_multiscale":true}}"#,
    )
    .unwrap();
    let c = on.canonical_json();
    for key in [r#""q1_precursor":true"#, r#""q1_multiscale":true"#] {
        assert!(c.contains(key), "{key}: {c}");
    }
    let mut hidden = on.clone();
    hidden.extract.q1_precursor = true;
    hidden.extract.q1_multiscale = true;
    hidden.extract.q1_dec_tol_steps = Some(1.25);
    assert_eq!(hidden.canonical_json(), c);
    let fd = Config::from_json(
        r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true},
                "features":{"q1_deconvolved":true}}"#,
    )
    .unwrap();
    assert!(fd.canonical_json().contains(r#""q1_deconvolved":true"#));
    for bad in [
        r#"{"features":{"q1_precursor":true}}"#,
        r#"{"features":{"q1_multiscale":true}}"#,
        r#"{"rt_im_train":{"q1_calibrate":true},"features":{"q1_deconvolved":true}}"#,
        r#"{"rt_im_train":{"q1_calibrate":true},"features":{"q1_precursor":true}}"#,
    ] {
        assert!(refused_standalone(bad), "{bad} must be refused");
    }
}

/// `features.q1_consistency` is omitted at its default, part of the identity when set,
/// and refused without the per-fragment Q1 decisions it reads.
#[test]
fn the_q1_consistency_key_leaves_the_default_config_hash_alone() {
    let canon = Config::default().canonical_json();
    assert!(!canon.contains("q1_consistency"), "{canon}");
    let on = Config::from_json(
        r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true},
                "features":{"q1_consistency":true}}"#,
    )
    .unwrap();
    assert!(on.features.q1_consistency.on());
    let c = on.canonical_json();
    assert!(c.contains(r#""q1_consistency":true"#), "{c}");
    let off = Config::from_json(
        r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true}}"#,
    )
    .unwrap();
    assert_ne!(off.canonical_json(), c);
    assert!(
        refused_standalone(r#"{"features":{"q1_consistency":true}}"#),
        "q1_consistency without extract.q1_fragments must be refused"
    );
}

/// The phase-3 keys of the ZT Scan plan (`quant.q1_*`) are omitted at their defaults,
/// part of the identity when set, and refused without what they read or with what they
/// cannot combine with.
#[test]
fn the_q1_quant_keys_leave_the_default_config_hash_alone() {
    assert_eq!(QuantConfig::default().q1_min_belonging, Q1_MIN_BELONGING);
    let canon = Config::default().canonical_json();
    assert!(!canon.contains("q1_min_belonging"), "{canon}");
    let base = r#""rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true}"#;
    let on = Config::from_json(&format!(
        r#"{{{base},"quant":{{"q1_fragments":true,"q1_min_belonging":4}}}}"#
    ))
    .unwrap();
    assert_eq!(on.quant.q1_min_belonging, 4);
    let c = on.canonical_json();
    assert!(c.contains(r#""q1_min_belonging":4"#), "{c}");
    // The quant key alone keeps the default of its companion out.
    let q = Config::from_json(&format!(r#"{{{base},"quant":{{"q1_fragments":true}}}}"#)).unwrap();
    let qc = q.canonical_json();
    assert!(!qc.contains("q1_min_belonging"));
    for bad in [
        r#"{"quant":{"q1_fragments":true}}"#.to_string(),
        format!(r#"{{{base},"quant":{{"q1_fragments":true,"fragment_selection":"cross_run"}}}}"#),
        format!(r#"{{{base},"quant":{{"q1_fragments":true,"q1_min_belonging":0}}}}"#),
        r#"{"quant":{"q1_min_belonging":4}}"#.to_string(),
        format!(r#"{{{base},"quant":{{"q1_fragments":true,"q1_step_weights":"uniform"}}}}"#),
        format!(r#"{{{base},"quant":{{"q1_fragments":true,"q1_integration":"elution_fit"}}}}"#),
    ] {
        assert!(refused_standalone(&bad), "{bad} must be refused");
    }
}

/// `convert.isolation_half_width` changes the spectra, so a set value is part of the
/// configuration's identity; unset it is omitted, so every existing configuration keeps
/// its hash. `extract.max_footprint_gib` only decides whether extract runs, so it is
/// never part of it.
#[test]
fn the_ztscan_keys_leave_the_default_config_hash_alone() {
    let d = Config::default();
    let canon = d.canonical_json();
    assert!(!canon.contains("isolation_half_width"), "{canon}");
    assert!(!canon.contains("max_footprint_gib"), "{canon}");
    let hw = Config::from_json(r#"{"convert":{"isolation_half_width":1.9}}"#).unwrap();
    assert_eq!(hw.convert.isolation_half_width, Some(1.9));
    assert!(hw
        .canonical_json()
        .contains(r#""isolation_half_width":1.9"#));
    let fp = Config::from_json(r#"{"extract":{"max_footprint_gib":64}}"#).unwrap();
    assert_eq!(fp.extract.max_footprint_gib, Some(64.0));
    assert_eq!(fp.canonical_json(), canon);
    assert!(Config::from_json(r#"{"extract":{"max_footprint_gib":0}}"#).is_ok());
    // `extract.hit_budget_gib` changes the memory and the wall clock, never a table.
    // `extract.memory_budget_gib` likewise: "auto" when unset, off when null or 0.
    assert_eq!(d.extract.memory_budget_gib, MemoryBudget::Auto);
    assert_eq!(
        Config::from_json("{}").unwrap().extract.memory_budget_gib,
        MemoryBudget::Auto
    );
    for (json, want) in [
        (
            r#"{"extract":{"memory_budget_gib":"auto"}}"#,
            MemoryBudget::Auto,
        ),
        (
            r#"{"extract":{"memory_budget_gib":48}}"#,
            MemoryBudget::Gib(48.0),
        ),
        (
            r#"{"extract":{"memory_budget_gib":1.5}}"#,
            MemoryBudget::Gib(1.5),
        ),
        (r#"{"extract":{"memory_budget_gib":0}}"#, MemoryBudget::Off),
        (
            r#"{"extract":{"memory_budget_gib":null}}"#,
            MemoryBudget::Off,
        ),
    ] {
        let c = Config::from_json(json).unwrap();
        assert_eq!(c.extract.memory_budget_gib, want, "{json}");
        assert_eq!(c.canonical_json(), canon, "{json}");
    }
    for bad in [
        r#"{"extract":{"memory_budget_gib":-1}}"#,
        r#"{"extract":{"memory_budget_gib":"half"}}"#,
    ] {
        assert!(Config::from_json(bad).is_err(), "{bad}");
    }
    let hb = Config::from_json(r#"{"extract":{"hit_budget_gib":8}}"#).unwrap();
    assert_eq!(hb.extract.hit_budget_gib, Some(8.0));
    assert_eq!(hb.canonical_json(), canon);
    assert!(Config::from_json(r#"{"extract":{"hit_budget_gib":0}}"#).is_ok());
    for bad in [
        r#"{"extract":{"hit_budget_gib":-1}}"#,
        r#"{"convert":{"isolation_half_width":0}}"#,
        r#"{"convert":{"isolation_half_width":-1.9}}"#,
        r#"{"extract":{"max_footprint_gib":-1}}"#,
    ] {
        assert!(refused_standalone(bad), "{bad} must be refused");
    }
}

/// `retrace.q1_repick_peaks` is omitted at its default (5), part of the identity when set,
/// handed to extract only with the re-pick, and refused without it.
#[test]
fn the_q1_repick_peaks_key_leaves_the_default_config_hash_alone() {
    let d = Config::default();
    assert_eq!(d.retrace.q1_repick_peaks, Q1_REPICK_PEAKS);
    assert_eq!(d.extract.q1_repick_peaks, Q1_REPICK_PEAKS);
    let canon = d.canonical_json();
    assert!(!canon.contains("q1_repick_peaks"), "{canon}");
    let base = r#""rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true}"#;
    let five = Config::from_json(&format!(
        r#"{{{base},"retrace":{{"q1_repick":true,"q1_repick_peaks":5}}}}"#
    ))
    .unwrap();
    assert!(!five.canonical_json().contains("q1_repick_peaks"));
    let none = Config::from_json(&format!(
        r#"{{{base},"retrace":{{"q1_repick":true,"q1_repick_peaks":0}}}}"#
    ))
    .unwrap();
    assert_eq!(none.retrace.q1_repick_peaks, 0);
    assert!(none.canonical_json().contains(r#""q1_repick_peaks":0"#));
    assert!(refused_standalone(r#"{"retrace":{"q1_repick_peaks":0}}"#));
}

/// `quant.q1_cycle_halfwidth` (phase 4 of the ZT Scan plan) is omitted at its default,
/// part of the identity when set, reads the sweep (`reads_q1_sweep`) without any other
/// key, and is refused without the scan form of the fixed window or with the scale that
/// also chooses a per-candidate half-width.
#[test]
fn the_q1_cycle_halfwidth_key_leaves_the_default_config_hash_alone() {
    let d = Config::default();
    assert_eq!(d.quant.q1_cycle_halfwidth, None);
    assert!(!d.quant.reads_q1_sweep());
    let canon = d.canonical_json();
    assert!(!canon.contains("q1_cycle_halfwidth"), "{canon}");
    let zero = Config::from_json(r#"{"quant":{"q1_cycle_halfwidth":0}}"#).unwrap();
    assert_eq!(zero.canonical_json(), canon);
    let on = Config::from_json(r#"{"quant":{"q1_cycle_halfwidth":3}}"#).unwrap();
    assert_eq!(on.quant.q1_cycle_halfwidth, Some(3));
    assert!(on.quant.reads_q1_sweep());
    assert!(on.canonical_json().contains(r#""q1_cycle_halfwidth":3"#));
    // With the per-fragment quantification it counts that key's cycle values.
    assert!(Config::from_json(
        r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true},
                "quant":{"q1_fragments":true,"q1_cycle_halfwidth":4}}"#
    )
    .is_ok());
    for bad in [
        r#"{"quant":{"q1_cycle_halfwidth":3,"fixed_scan_halfwidth":0,
                "fragment_selection":"predicted","window_centre":"apex"}}"#,
        r#"{"quant":{"q1_cycle_halfwidth":3,"fixed_window_s":5.0,
                "fragment_selection":"predicted","window_centre":"apex"}}"#,
        r#"{"quant":{"q1_cycle_halfwidth":3,"fixed_scan_halfwidth_scale":2.5,
                "baseline_subtract":true,"baseline_source":"experiment"}}"#,
    ] {
        assert!(refused_standalone(bad), "{bad} must be refused");
    }
}

/// The automatic ZT Scan keys and their spellings: `"auto"`, `true` or `false` (a number
/// or `"auto"` for the half-width and the cycle window); `"auto"` and off never reach the
/// canonical configuration, on does, as `true`.
#[test]
fn the_ztscan_switches_parse_auto_true_and_false() {
    let d = Config::default();
    assert!(d.rt_im_train.q1_calibrate.is_auto());
    assert!(d.extract.q1_fragments.is_auto());
    assert!(d.features.q1_consistency.is_auto());
    assert!(d.retrace.q1_repick.is_auto());
    assert!(d.rescore.shadow_q1.is_auto());
    assert_eq!(d.quant.q1_cycle_halfwidth, None);
    assert_eq!(d.convert.isolation_half_width, None);
    assert!(d.retrace.is_default());
    let canon = d.canonical_json();
    for spelled in [
        r#"{"rt_im_train":{"q1_calibrate":"auto"},"extract":{"q1_fragments":"auto"},
                "features":{"q1_precursor":"auto","q1_consistency":"auto"},
                "retrace":{"q1_repick":"auto"},"rescore":{"shadow_q1":"auto"},
                "quant":{"q1_cycle_halfwidth":"auto"},"convert":{"isolation_half_width":"auto"}}"#,
        r#"{"quant":{"q1_cycle_halfwidth":null},"convert":{"isolation_half_width":null}}"#,
        r#"{"rt_im_train":{"q1_calibrate":false},"extract":{"q1_fragments":false},
                "features":{"q1_fragment_features":false,"q1_precursor":false,
                    "q1_multiscale":false,"q1_deconvolved":false,"q1_consistency":false},
                "retrace":{"q1_repick":false},"rescore":{"shadow_q1":false},
                "quant":{"q1_cycle_halfwidth":0}}"#,
    ] {
        let c = Config::from_json(spelled).unwrap();
        assert_eq!(c.canonical_json(), canon, "{spelled}");
    }
    let off = Config::from_json(r#"{"retrace":{"q1_repick":false}}"#).unwrap();
    assert!(off.retrace.q1_repick.is_off() && off.retrace.is_default());
    for bad in [
        r#"{"rt_im_train":{"q1_calibrate":"yes"}}"#,
        r#"{"rt_im_train":{"q1_calibrate":1}}"#,
        r#"{"quant":{"q1_cycle_halfwidth":"four"}}"#,
        r#"{"convert":{"isolation_half_width":"wide"}}"#,
    ] {
        assert!(Config::from_json(bad).is_err(), "{bad} must be refused");
    }
    let s = serde_json::to_string(&ZtSwitch::Auto).unwrap();
    assert_eq!(s, r#""auto""#);
    assert_eq!(
        serde_json::from_str::<ZtSwitch>(&s).unwrap(),
        ZtSwitch::Auto
    );
    assert_eq!(
        serde_json::from_str::<ZtSwitch>("true").unwrap(),
        ZtSwitch::On
    );
    assert_eq!(
        serde_json::from_str::<ZtSwitch>("false").unwrap(),
        ZtSwitch::Off
    );
}

/// `extract.q1_traces` is opt-in (`"auto"` resolves off on every input, `true` is kept):
/// omitted from the canonical configuration unless on, and refused without the
/// per-fragment decision it reads.
#[test]
fn the_cycle_trace_key_is_automatic() {
    let d = Config::default();
    assert!(d.extract.q1_traces.is_auto());
    let canon = d.canonical_json();
    assert!(!canon.contains("q1_traces"));
    let on = Config::from_json(r#"{"extract":{"q1_traces":true}}"#).unwrap();
    let oc = on.canonical_json();
    assert!(oc.contains(r#""q1_traces":true"#));
    let mut auto = Config::default();
    auto.resolve_ztscan(ZtScanInputs::All { half_width: 1.9 })
        .unwrap();
    assert!(auto.extract.q1_traces.is_off() && auto.extract.q1_fragments.on());
    assert!(!auto.canonical_json().contains("q1_traces"));
    let mut none = Config::default();
    none.resolve_ztscan(ZtScanInputs::None).unwrap();
    assert!(none.extract.q1_traces.is_off());
    assert_eq!(none.canonical_json(), canon);
    let mut off = Config::from_json(r#"{"extract":{"q1_traces":false}}"#).unwrap();
    off.resolve_ztscan(ZtScanInputs::All { half_width: 1.9 })
        .unwrap();
    assert!(off.extract.q1_traces.is_off() && off.extract.q1_fragments.on());
    assert!(Config::from_json(r#"{"extract":{"q1_fragments":false,"q1_traces":true}}"#).is_err());
    let mut zt = Config::from_json(r#"{"extract":{"q1_traces":true}}"#).unwrap();
    zt.resolve_ztscan(ZtScanInputs::All { half_width: 1.9 })
        .unwrap();
    assert!(zt.extract.q1_traces.on() && zt.extract.q1_fragments.on());
}

/// A search without a ZT Scan input resolves every automatic key off and keeps the
/// configuration hash it had before the keys were automatic; a key that asks for the
/// analysis is refused, naming itself; an explicit off is accepted.
#[test]
fn a_search_without_ztscan_input_resolves_the_keys_off_and_keeps_its_hash() {
    let plain = r#"{"features":{"set":"extended"},"rescore":{"folds":5}}"#;
    let before = Config::from_json(plain).unwrap().canonical_json();
    let mut c = Config::from_json(plain).unwrap();
    assert!(c.resolve_ztscan(ZtScanInputs::None).unwrap().is_empty());
    assert!(c.rt_im_train.q1_calibrate.is_off());
    assert!(c.extract.q1_fragments.is_off());
    assert!(c.features.q1_consistency.is_off());
    assert!(c.retrace.q1_repick.is_off());
    assert_eq!(c.quant.q1_cycle_halfwidth, Some(0));
    assert_eq!(c.convert.isolation_half_width, None);
    assert_eq!(c.canonical_json(), before);
    for (json, key) in [
        (
            r#"{"rt_im_train":{"q1_calibrate":true}}"#,
            "rt_im_train.q1_calibrate",
        ),
        (
            r#"{"features":{"q1_consistency":true}}"#,
            "features.q1_consistency",
        ),
        (
            r#"{"quant":{"q1_cycle_halfwidth":4}}"#,
            "quant.q1_cycle_halfwidth",
        ),
        (
            r#"{"retrace":{"q1_repick_peaks":2}}"#,
            "retrace.q1_repick_peaks",
        ),
        (r#"{"extract":{"q1_traces":true}}"#, "extract.q1_traces"),
    ] {
        let mut c = Config::from_json(json).unwrap();
        let e = c
            .resolve_ztscan(ZtScanInputs::None)
            .unwrap_err()
            .to_string();
        assert!(e.contains(key) && e.contains("no input"), "{json}: {e}");
    }
    // The half-width alone is a reading key, harmless on a file that states its windows.
    let mut hw = Config::from_json(r#"{"convert":{"isolation_half_width":2.0}}"#).unwrap();
    assert!(hw.resolve_ztscan(ZtScanInputs::None).is_ok());
    let mut off = Config::from_json(
        r#"{"rt_im_train":{"q1_calibrate":false},"quant":{"q1_cycle_halfwidth":0}}"#,
    )
    .unwrap();
    assert!(off.resolve_ztscan(ZtScanInputs::None).is_ok());
}

/// Every input a ZT Scan run: the half-width is the census's suggestion and every
/// automatic key is on, so the imported-library recipe resolves to exactly the canonical
/// configuration of the shipped ZT Scan recipe (which sets the keys explicitly). An
/// explicit off is kept and takes what needs it along, with a warning.
#[test]
fn a_ztscan_search_resolves_the_imported_library_recipe_to_the_ztscan_recipe() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../..");
    let read = |name: &str| std::fs::read_to_string(format!("{root}/configs/examples/{name}"));
    let (Ok(lib), Ok(zt)) = (read("diann-library.json"), read("ztscan.json")) else {
        return; // absent in some checkout layouts; `shipped_configs_parse` insists
    };
    let all = ZtScanInputs::All { half_width: 1.9 };
    let mut plain = Config::from_json(&lib).unwrap();
    assert!(plain.resolve_ztscan(all).unwrap().is_empty());
    let mut recipe = Config::from_json(&zt).unwrap();
    assert!(recipe.resolve_ztscan(all).unwrap().is_empty());
    assert_eq!(plain.canonical_json(), recipe.canonical_json());
    assert_eq!(plain.convert.isolation_half_width, Some(1.9));
    assert_eq!(
        plain.quant.q1_cycle_halfwidth,
        Some(ZTSCAN_Q1_CYCLE_HALFWIDTH)
    );
    // The recipe asks for exactly the automatic keys (and the half-width).
    let asked = Config::from_json(&zt).unwrap().ztscan_keys_on();
    assert_eq!(
        asked,
        [
            "rt_im_train.q1_calibrate",
            "extract.q1_fragments",
            "features.q1_fragment_features",
            "features.q1_precursor",
            "features.q1_multiscale",
            "features.q1_deconvolved",
            "features.q1_consistency",
            "retrace.q1_repick",
            "rescore.shadow_q1",
            "quant.q1_cycle_halfwidth",
        ]
    );
    // A half-width given explicitly is kept.
    let mut own = Config::from_json(r#"{"convert":{"isolation_half_width":2.3}}"#).unwrap();
    own.resolve_ztscan(all).unwrap();
    assert_eq!(own.convert.isolation_half_width, Some(2.3));
    // Everything off by request: the reading of section 2 of docs/37, the half-width
    // alone, which hashes as the half-width alone always did.
    let off = r#"{"rt_im_train":{"q1_calibrate":false},"extract":{"q1_fragments":false,
            "q1_traces":false},
            "features":{"set":"extended","q1_fragment_features":false,"q1_precursor":false,
                "q1_multiscale":false,"q1_deconvolved":false,"q1_consistency":false},
            "retrace":{"q1_repick":false},"rescore":{"shadow_q1":false},
            "quant":{"q1_cycle_halfwidth":0}}"#;
    let mut c = Config::from_json(off).unwrap();
    assert!(c.resolve_ztscan(all).unwrap().is_empty());
    let base = Config::from_json(
        r#"{"features":{"set":"extended"},"convert":{"isolation_half_width":1.9}}"#,
    )
    .unwrap();
    assert_eq!(c.canonical_json(), base.canonical_json());
    // One key off by request takes what reads it along, with a warning naming them.
    let mut c = Config::from_json(
        r#"{"features":{"set":"extended"},
            "extract":{"q1_fragments":false}}"#,
    )
    .unwrap();
    let notes = c.resolve_ztscan(all).unwrap();
    assert!(c.rt_im_train.q1_calibrate.is_off() && c.features.q1_consistency.is_off());
    assert!(c.retrace.q1_repick.is_off() && c.rescore.shadow_q1.is_off());
    assert_eq!(c.quant.q1_cycle_halfwidth, Some(ZTSCAN_Q1_CYCLE_HALFWIDTH));
    assert_eq!(notes.len(), 1);
    assert!(notes[0].contains("features.q1_consistency (it needs extract.q1_fragments)"));
    // An explicit key with an automatic prerequisite works on ZT Scan input.
    let mut c =
        Config::from_json(r#"{"features":{"set":"extended","q1_consistency":true}}"#).unwrap();
    c.resolve_ztscan(all).unwrap();
    assert!(c.extract.q1_fragments.on() && c.rt_im_train.q1_calibrate.on());
}

/// On ZT Scan input a setting that rules a key out keeps that key off, with a warning,
/// and an explicit request that conflicts is refused as before.
#[test]
fn a_ztscan_search_keeps_off_what_the_configuration_rules_out() {
    let all = ZtScanInputs::All { half_width: 1.9 };
    // Window groups: the calibration needs the whole sweep, so the analysis is off.
    let mut g = Config::from_json(r#"{"groups":{"window_groups":4}}"#).unwrap();
    let notes = g.resolve_ztscan(all).unwrap();
    assert!(g.rt_im_train.q1_calibrate.is_off() && g.extract.q1_fragments.is_off());
    assert_eq!(g.quant.q1_cycle_halfwidth, Some(0));
    assert_eq!(g.convert.isolation_half_width, Some(1.9));
    assert!(notes[0].contains("groups.window_groups > 1"), "{notes:?}");
    // Not the extended set: the feature families stay off, the rest is on.
    let mut m = Config::default();
    let notes = m.resolve_ztscan(all).unwrap();
    assert!(m.extract.q1_fragments.on() && m.retrace.q1_repick.on());
    assert!(m.features.q1_fragment_features.is_off());
    assert!(notes[0].contains("features.set = extended"), "{notes:?}");
    // The re-pick's and the shadow test's exclusions.
    let mut r = Config::from_json(
        r#"{"features":{"set":"extended"},"extract":{"apex_refine_intensity":true},
                "rescore":{"shadow_min_shared":0}}"#,
    )
    .unwrap();
    r.resolve_ztscan(all).unwrap();
    assert!(r.retrace.q1_repick.is_off() && r.rescore.shadow_q1.is_off());
    assert!(r.features.q1_consistency.on());
    // A fixed window other than the scan form keeps the cycle window off.
    let mut q = Config::from_json(
        r#"{"quant":{"fixed_window_s":5.0,"fragment_selection":"predicted",
                "window_centre":"apex"}}"#,
    )
    .unwrap();
    q.resolve_ztscan(all).unwrap();
    assert_eq!(q.quant.q1_cycle_halfwidth, Some(0));
    // Explicit requests that conflict are refused.
    let mut x = Config::from_json(
        r#"{"retrace":{"q1_repick":true},"extract":{"apex_refine_intensity":true}}"#,
    );
    assert!(x.is_err() || x.as_mut().unwrap().resolve_ztscan(all).is_err());
}

/// Some inputs ZT Scan runs and some not: every automatic key off with a warning that
/// recommends separate searches, the half-width still set so the ZT Scan files can be
/// read, and an explicit request refused.
#[test]
fn a_mixed_experiment_resolves_the_analysis_off_and_reads_the_ztscan_files() {
    let mixed = ZtScanInputs::Mixed {
        half_width: 1.9,
        zt: 1,
        total: 2,
    };
    let mut c = Config::from_json(r#"{"features":{"set":"extended"}}"#).unwrap();
    let notes = c.resolve_ztscan(mixed).unwrap();
    assert!(c.rt_im_train.q1_calibrate.is_off() && c.features.q1_consistency.is_off());
    assert_eq!(c.quant.q1_cycle_halfwidth, Some(0));
    assert_eq!(c.convert.isolation_half_width, Some(1.9));
    assert_eq!(notes.len(), 1);
    assert!(notes[0].contains("1 of its 2 inputs") && notes[0].contains("separately"));
    let mut on = Config::from_json(r#"{"extract":{"q1_fragments":true}}"#).unwrap();
    let e = on.resolve_ztscan(mixed).unwrap_err().to_string();
    assert!(
        e.contains("extract.q1_fragments") && e.contains("1 of its 2"),
        "{e}"
    );
    let mut off = Config::from_json(r#"{"extract":{"q1_fragments":false}}"#).unwrap();
    assert!(off.resolve_ztscan(mixed).is_ok());
}

/// The cross-run quant keys are omitted from the canonical configuration at their
/// defaults, so the default config hash is the one it was before they existed; a
/// non-default value is part of the configuration's identity.
#[test]
fn cross_run_quant_keys_leave_the_default_config_hash_alone() {
    let d = Config::default();
    let canon = d.canonical_json();
    for key in ["baseline_source", "fixed_scan_halfwidth_scale"] {
        assert!(!canon.contains(key), "{key} in {canon}");
    }
    assert!(!QuantConfig::previous_defaults().needs_cross_run_fit());
    let explicit = Config::from_json(
        r#"{"quant":{"baseline_source":"run","fixed_scan_halfwidth_scale":0.0}}"#,
    )
    .unwrap();
    assert_eq!(explicit.canonical_json(), canon);
    let set = Config::from_json(
        r#"{"quant":{"fragment_selection":"cross_run","baseline_subtract":true,
                "baseline_source":"experiment","fixed_scan_halfwidth_scale":2.5}}"#,
    )
    .unwrap();
    let c = set.canonical_json();
    assert!(c.contains(r#""fragment_selection":"cross_run""#), "{c}");
    assert!(c.contains(r#""baseline_source":"experiment""#), "{c}");
    assert!(c.contains(r#""fixed_scan_halfwidth_scale":2.5"#), "{c}");
}

/// `quant.fragment_detail` is off by default and absent from the canonical configuration
/// there, so a configuration that does not set it keeps its hash; set, it is part of it.
#[test]
fn fragment_detail_is_off_by_default_and_out_of_the_canonical_json() {
    let d = Config::default();
    assert!(!d.quant.fragment_detail);
    let canon = d.canonical_json();
    assert!(!canon.contains("fragment_detail"), "{canon}");
    let explicit = Config::from_json(r#"{"quant":{"fragment_detail":false}}"#).unwrap();
    assert_eq!(explicit.canonical_json(), canon);
    let on = Config::from_json(r#"{"quant":{"fragment_detail":true}}"#).unwrap();
    assert!(on.quant.fragment_detail);
    assert!(on.validate().is_ok());
    let c = on.canonical_json();
    assert!(c.contains(r#""fragment_detail":true"#), "{c}");
    assert_ne!(c, canon);
}

/// `quant.pattern_source` is `predicted` by default (0.20.1) and written to the canonical
/// configuration; `extracted`, the default of 0.20.0, is absent from it, so a configuration
/// that sets it keeps the hash it had in 0.20.0.
#[test]
fn pattern_source_is_predicted_by_default_and_extracted_is_out_of_the_canonical_json() {
    let d = Config::default();
    assert_eq!(d.quant.pattern_source, PatternSource::Predicted);
    let canon = d.canonical_json();
    assert_eq!(
        canon.matches(r#""pattern_source":"predicted""#).count(),
        1,
        "{canon}"
    );
    let old = Config::from_json(r#"{"quant":{"pattern_source":"extracted"}}"#).unwrap();
    assert!(old.quant.pattern_source.is_extracted());
    let old = old.canonical_json();
    assert!(!old.contains("pattern_source"), "{old}");
    assert_eq!(
        old.len() + r#","pattern_source":"predicted""#.len(),
        canon.len()
    );
    for v in ["predicted", "blend"] {
        let on = Config::from_json(&format!(r#"{{"quant":{{"pattern_source":"{v}"}}}}"#)).unwrap();
        assert!(on.validate().is_ok());
        let c = on.canonical_json();
        assert!(c.contains(&format!(r#""pattern_source":"{v}""#)), "{c}");
    }
    assert!(Config::from_json(r#"{"quant":{"pattern_source":"empirical"}}"#).is_err());
}

/// `quant.trace_tol_scale` is `"auto"` by default (stored as 0, read as off until resolved)
/// and absent from the canonical configuration at `"auto"` and at 1, written above 1, bounded
/// to [1, 3], and refused with the keys whose traces it cannot re-read.
#[test]
fn trace_tol_scale_is_auto_and_out_of_the_canonical_json_by_default() {
    let d = Config::default();
    assert_eq!(d.quant.trace_tol_scale, TRACE_TOL_SCALE_UNRESOLVED);
    assert!(!d.quant.widens_trace_tol());
    let canon = d.canonical_json();
    assert!(!canon.contains("trace_tol_scale"), "{canon}");
    for v in ["1.0", r#""auto""#, r#""AUTO""#] {
        let c = Config::from_json(&format!(r#"{{"quant":{{"trace_tol_scale":{v}}}}}"#)).unwrap();
        assert_eq!(c.canonical_json(), canon, "{v}");
    }
    let on = Config::from_json(r#"{"quant":{"trace_tol_scale":1.4}}"#).unwrap();
    assert!(on.validate().is_ok());
    assert!(on.quant.widens_trace_tol());
    assert!(on.canonical_json().contains(r#""trace_tol_scale":1.4"#));
    for bad in ["0.9", "3.5", "-1.0", r#""wide""#] {
        let c = Config::from_json(&format!(r#"{{"quant":{{"trace_tol_scale":{bad}}}}}"#));
        assert!(c.is_err(), "{bad}");
    }
    for other in [
        r#""search_seed":{"mass_cal_loess":true}"#,
        r#""quant":{"trace_tol_scale":1.4,"q1_cycle_halfwidth":4}"#,
    ] {
        let json = if other.starts_with(r#""quant""#) {
            format!("{{{other}}}")
        } else {
            format!(r#"{{"quant":{{"trace_tol_scale":1.4}},{other}}}"#)
        };
        let err = Config::from_json(&json).unwrap_err();
        assert!(err.to_string().contains("quant.trace_tol_scale"), "{err}");
    }
}

/// `quant.trace_tol_scale = "auto"` resolves to 1.4 for a 3D experiment under the
/// signal-to-noise rule and the pattern fit, and to 1 for a single run, spectra with 1/K0,
/// grouped runs, the scanning-quadrupole analysis, `mass_cal_loess`, the rule off or another
/// fragment rule; an explicit number is left alone. The refusals then never see the default.
#[test]
fn trace_tol_scale_auto_resolves_on_the_search() {
    let resolve = |json: &str, experiment: bool, has_im: bool| {
        let mut c = Config::from_json(json).unwrap();
        c.resolve_trace_tol_scale(experiment, has_im);
        assert!(c.validate().is_ok(), "{json}");
        c.quant.trace_tol_scale
    };
    assert_eq!(resolve("{}", true, false), TRACE_TOL_SCALE_AUTO);
    assert_eq!(resolve("{}", false, false), 1.0);
    assert_eq!(resolve("{}", true, true), 1.0);
    for json in [
        r#"{"groups":{"window_groups":2}}"#,
        r#"{"search_seed":{"mass_cal_loess":true}}"#,
        r#"{"quant":{"q1_cycle_halfwidth":4}}"#,
        r#"{"quant":{"trace_tol_min_snr":0}}"#,
        r#"{"quant":{"fragment_selection":"observed_area","window_centre":"apex"}}"#,
        r#"{"experiment":{"rt_library_scope":"per_run"}}"#,
    ] {
        assert_eq!(resolve(json, true, false), 1.0, "{json}");
    }
    assert_eq!(
        resolve(r#"{"quant":{"trace_tol_scale":1.2}}"#, false, false),
        1.2
    );
    assert_eq!(
        resolve(r#"{"quant":{"trace_tol_scale":1}}"#, true, false),
        1.0
    );
    // Resolved to 1.4 it is written; resolved to 1 the canonical configuration is the default's.
    let mut on = Config::default();
    on.resolve_trace_tol_scale(true, false);
    assert!(on.canonical_json().contains(r#""trace_tol_scale":1.4"#));
    let mut off = Config::default();
    off.resolve_trace_tol_scale(false, false);
    assert_eq!(off.canonical_json(), Config::default().canonical_json());
}

/// `quant.trace_tol_min_snr` is 4 by default and written, 0 is off and absent from the canonical
/// configuration, bounded to [0, 20], refused without a pattern rule when set, and turned off
/// silently when another fragment rule is chosen and the key is not set.
#[test]
fn trace_tol_min_snr_is_four_by_default() {
    let d = Config::default();
    assert!(d.quant.snr_rule());
    assert_eq!(d.quant.trace_tol_min_snr, 4.0);
    assert!(d.canonical_json().contains(r#""trace_tol_min_snr":4.0"#));
    let zero = Config::from_json(r#"{"quant":{"trace_tol_min_snr":0.0}}"#).unwrap();
    assert!(!zero.canonical_json().contains("trace_tol_min_snr"));
    for bad in ["-1.0", "21.0"] {
        let c = Config::from_json(&format!(r#"{{"quant":{{"trace_tol_min_snr":{bad}}}}}"#));
        assert!(c.is_err(), "{bad}");
    }
    let err = Config::from_json(
        r#"{"quant":{"trace_tol_min_snr":4.0,"fragment_selection":"observed_area","window_centre":"apex"}}"#,
    )
    .unwrap_err();
    assert!(err.to_string().contains("quant.trace_tol_min_snr"), "{err}");
    let other = Config::from_json(
        r#"{"quant":{"fragment_selection":"observed_area","window_centre":"apex"}}"#,
    )
    .unwrap();
    assert!(!other.quant.snr_rule());
    assert!(other.quant.resolved.is_empty());
}

/// `quant.huber_two_sided` is on by default and written, `false` is absent from the canonical
/// configuration, refused without a pattern rule when set, and turned off silently when another
/// fragment rule is chosen and the key is not set.
#[test]
fn huber_two_sided_is_on_by_default() {
    let d = Config::default();
    assert!(d.quant.huber_two_sided);
    assert!(d.canonical_json().contains(r#""huber_two_sided":true"#));
    let off = Config::from_json(r#"{"quant":{"huber_two_sided":false}}"#).unwrap();
    assert!(!off.canonical_json().contains("huber_two_sided"));
    let err = Config::from_json(
        r#"{"quant":{"huber_two_sided":true,"fragment_selection":"observed_area","window_centre":"apex"}}"#,
    )
    .unwrap_err();
    assert!(err.to_string().contains("quant.huber_two_sided"), "{err}");
    let other = Config::from_json(
        r#"{"quant":{"fragment_selection":"observed_area","window_centre":"apex"}}"#,
    )
    .unwrap();
    assert!(!other.quant.huber_two_sided);
}

#[test]
fn profile_centre_scaled_is_on_by_default() {
    let d = Config::default();
    assert!(d.quant.profile_centre_scaled);
    assert!(d
        .canonical_json()
        .contains(r#""profile_centre_scaled":true"#));
    let off = Config::from_json(r#"{"quant":{"profile_centre_scaled":false}}"#).unwrap();
    assert!(!off.canonical_json().contains("profile_centre_scaled"));
    let err =
        Config::from_json(r#"{"quant":{"profile_centre_scaled":true,"window_centre":"apex"}}"#)
            .unwrap_err();
    assert!(
        err.to_string().contains("quant.profile_centre_scaled"),
        "{err}"
    );
    let apex = Config::from_json(r#"{"quant":{"window_centre":"apex"}}"#).unwrap();
    assert!(!apex.quant.profile_centre_scaled);
    assert!(!apex.canonical_json().contains("profile_centre_scaled"));
}

#[test]
fn pattern_coelution_weight_is_on_by_default() {
    let d = Config::default();
    assert!(d.quant.pattern_coelution_weight);
    assert!(d
        .canonical_json()
        .contains(r#""pattern_coelution_weight":true"#));
    let off = Config::from_json(r#"{"quant":{"pattern_coelution_weight":false}}"#).unwrap();
    assert!(!off.canonical_json().contains("pattern_coelution_weight"));
    let err = Config::from_json(
        r#"{"quant":{"pattern_coelution_weight":true,"fragment_selection":"observed_area","window_centre":"apex"}}"#,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("quant.pattern_coelution_weight"),
        "{err}"
    );
    let other = Config::from_json(
        r#"{"quant":{"fragment_selection":"observed_area","window_centre":"apex"}}"#,
    )
    .unwrap();
    assert!(!other.quant.pattern_coelution_weight);
}

#[test]
fn pattern_elution_kernel_defaults_to_flat_top_and_validates() {
    let d = Config::default();
    assert_eq!(
        d.quant.pattern_elution_kernel,
        PatternElutionKernel::FlatTop
    );
    assert!(d.quant.uses_elution_kernel());
    assert!(d
        .canonical_json()
        .contains(r#""pattern_elution_kernel":"flat_top""#));
    let off = Config::from_json(r#"{"quant":{"pattern_elution_kernel":"off"}}"#).unwrap();
    assert_eq!(off.quant.pattern_elution_kernel, PatternElutionKernel::Off);
    assert!(!off.canonical_json().contains("pattern_elution_kernel"));
    let err = Config::from_json(
        r#"{"quant":{"pattern_elution_kernel":"flat_top","fragment_selection":"observed_area","window_centre":"apex"}}"#,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("quant.pattern_elution_kernel"),
        "{err}"
    );
    let other = Config::from_json(
        r#"{"quant":{"fragment_selection":"observed_area","window_centre":"apex"}}"#,
    )
    .unwrap();
    assert_eq!(
        other.quant.pattern_elution_kernel,
        PatternElutionKernel::Off
    );
}

#[test]
fn pattern_edge_baseline_is_on_by_default() {
    let d = Config::default();
    assert!(d.quant.pattern_edge_baseline);
    assert!(d
        .canonical_json()
        .contains(r#""pattern_edge_baseline":true"#));
    let off = Config::from_json(r#"{"quant":{"pattern_edge_baseline":false}}"#).unwrap();
    assert!(!off.canonical_json().contains("pattern_edge_baseline"));
    let err = Config::from_json(
        r#"{"quant":{"pattern_edge_baseline":true,"fragment_selection":"observed_area","window_centre":"apex"}}"#,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("quant.pattern_edge_baseline"),
        "{err}"
    );
    let other = Config::from_json(
        r#"{"quant":{"fragment_selection":"observed_area","window_centre":"apex"}}"#,
    )
    .unwrap();
    assert!(!other.quant.pattern_edge_baseline);
}

#[test]
fn quant_confidence_is_on_by_default() {
    let d = Config::default();
    assert!(d.quant.quant_confidence);
    assert!(d.canonical_json().contains(r#""quant_confidence":true"#));
    let off = Config::from_json(r#"{"quant":{"quant_confidence":false}}"#).unwrap();
    assert!(!off.canonical_json().contains("quant_confidence"));
    let err = Config::from_json(
        r#"{"quant":{"quant_confidence":true,"fragment_selection":"observed_area","window_centre":"apex"}}"#,
    )
    .unwrap_err();
    assert!(err.to_string().contains("quant.quant_confidence"), "{err}");
    let other = Config::from_json(
        r#"{"quant":{"fragment_selection":"observed_area","window_centre":"apex"}}"#,
    )
    .unwrap();
    assert!(!other.quant.quant_confidence);
    // Turning off other elution options keeps pass-1 elution export active for quant_confidence.
    let conf_only = Config::from_json(
        r#"{"quant":{"pattern_coelution_weight":false,"pattern_elution_kernel":"off","pattern_edge_baseline":false,"quant_confidence":true}}"#,
    )
    .unwrap();
    assert!(conf_only.quant.needs_coelution_export());
    assert!(conf_only.quant.needs_elution_profile());
    assert!(conf_only.quant.needs_pass1_elution());
}

#[test]
fn pattern_frag_cal_is_on_by_default() {
    let d = Config::default();
    assert!(d.quant.pattern_frag_cal);
    assert!(d.canonical_json().contains(r#""pattern_frag_cal":true"#));
    let off = Config::from_json(r#"{"quant":{"pattern_frag_cal":false}}"#).unwrap();
    assert!(!off.canonical_json().contains("pattern_frag_cal"));
    let err = Config::from_json(
        r#"{"quant":{"pattern_frag_cal":true,"fragment_selection":"observed_area","window_centre":"apex"}}"#,
    )
    .unwrap_err();
    assert!(err.to_string().contains("quant.pattern_frag_cal"), "{err}");
    let other = Config::from_json(
        r#"{"quant":{"fragment_selection":"observed_area","window_centre":"apex"}}"#,
    )
    .unwrap();
    assert!(!other.quant.pattern_frag_cal);
}

/// The profile-centred window, the pattern rules and the stable-set normalisation parse,
/// stay out of the canonical configuration at their defaults, and are refused where their
/// window or their inputs do not exist.
#[test]
fn pattern_rules_window_centre_and_stable_set_parse_and_validate() {
    let d = Config {
        quant: QuantConfig::previous_defaults(),
        ..Config::default()
    };
    let canon = d.canonical_json();
    for key in [
        "window_centre",
        "normalisation_rank",
        "normalisation_lfq",
        "pattern",
    ] {
        assert!(!canon.contains(key), "{key} in {canon}");
    }
    assert!(!d.quant.lfq_reads_normalised() || d.quant.normalisation.is_off());
    let c = Config::from_json(
        r#"{"quant":{"fragment_selection":"pattern_fit","window_centre":"profile",
                "normalisation":"stable_set","normalisation_rank":1}}"#,
    )
    .unwrap();
    assert_eq!(c.quant.fragment_selection, FragmentSelection::PatternFit);
    assert_eq!(c.quant.window_centre, WindowCentre::Profile);
    assert_eq!(c.quant.normalisation, CrossRunNormalisation::StableSet);
    assert!(c.quant.needs_cross_run_fit());
    assert!(c.quant.fragment_selection.ranks_by_predicted());
    assert!(!c.quant.fragment_selection.uses_cross_run_weights());
    // MaxLFQ reads the stable-set quantities only when asked to.
    assert!(!c.quant.lfq_reads_normalised());
    let cj = c.canonical_json();
    for key in [
        r#""fragment_selection":"pattern_fit""#,
        r#""window_centre":"profile""#,
        r#""normalisation":"stable_set""#,
        r#""normalisation_rank":1"#,
    ] {
        assert!(cj.contains(key), "{key} missing from {cj}");
    }
    let p = Config::from_json(r#"{"quant":{"fragment_selection":"pattern_profile"}}"#).unwrap();
    assert!(p.quant.fragment_selection.uses_pattern_fit());
    assert!(p.quant.needs_cross_run_fit());
    let off: QuantConfig =
        serde_json::from_str(r#"{"normalisation":"off","normalisation_lfq":true}"#).unwrap();
    assert!(!off.lfq_reads_normalised());
    let on: QuantConfig =
        serde_json::from_str(r#"{"normalisation":"stable_set","normalisation_lfq":true}"#).unwrap();
    assert!(on.lfq_reads_normalised());
    for bad in [
        r#"{"quant":{"normalisation_rank":0}}"#,
        r#"{"quant":{"window_centre":"profile","fixed_scan_halfwidth":0}}"#,
        r#"{"quant":{"window_centre":"profile","fixed_window_s":5.0}}"#,
        r#"{"quant":{"fragment_selection":"pattern_fit","fixed_scan_halfwidth":0}}"#,
        r#"{"quant":{"fragment_selection":"pattern_fit","baseline_subtract":true}}"#,
        r#"{"quant":{"fragment_selection":"pattern_profile","interference_envelope":true}}"#,
    ] {
        assert!(Config::from_json(bad).is_err(), "{bad} accepted");
    }
    assert!(Config::from_json(r#"{"quant":{"window_centre":"apex_rt"}}"#).is_err());
}

/// Each of the three keys alone is the trigger of the cross-run step, and nothing else is.
#[test]
fn needs_cross_run_fit_is_any_of_the_three_keys() {
    let mut q = QuantConfig::default();
    // The default pattern fit is one of them.
    assert!(q.needs_cross_run_fit());
    q.fragment_selection = FragmentSelection::ObservedArea;
    assert!(!q.needs_cross_run_fit());
    q.fragment_selection = FragmentSelection::Predicted;
    q.baseline_subtract = BaselineSubtract::On;
    q.baseline_quantile = 0.6;
    assert!(!q.needs_cross_run_fit());
    q.fragment_selection = FragmentSelection::CrossRun;
    assert!(q.needs_cross_run_fit());
    let mut q = QuantConfig {
        baseline_source: BaselineSource::Experiment,
        fragment_selection: FragmentSelection::ObservedArea,
        ..QuantConfig::default()
    };
    assert!(q.needs_cross_run_fit());
    q.baseline_source = BaselineSource::Run;
    q.fixed_scan_halfwidth_scale = 2.5;
    assert!(q.needs_cross_run_fit());
}

/// The canonical quant section of the defaults before 2026-11-07, as a manifest of that
/// time records it (main 69468bb, with `q_filter` at its default).
const PREVIOUS_DEFAULT_QUANT: &str = r#""quant":{"q_threshold":0.01,"top_n_fragments":3,"top_n_peptides":3,"rollup":"top_n_sum","bound_peak":true,"peak_fraction":0.16666666666666666,"peak_grace":1,"peak_window_mode":"per_candidate","reliable_q":0.001,"q_filter":"peptide_q","interference_envelope":false,"fragment_selection":"observed_area","fixed_scan_halfwidth":3,"baseline_subtract":false,"baseline_flank_scans":12,"baseline_quantile":0.25,"fixed_window_s":0.0}"#;

/// A configuration that sets the five previous defaults explicitly quantifies with the
/// previous values and keeps the previous canonical configuration, hence the previous
/// config hash, byte for byte.
#[test]
fn the_previous_quant_defaults_are_reproduced_by_setting_them() {
    let legacy = Config::from_json(
        r#"{"quant":{"window_centre":"apex","fragment_selection":"observed_area",
                "baseline_subtract":false,"normalisation":"off","pattern_source":"extracted"}}"#,
    )
    .unwrap();
    let prev = QuantConfig::previous_defaults();
    assert_eq!(
        serde_json::to_value(&legacy.quant).unwrap(),
        serde_json::to_value(&prev).unwrap()
    );
    assert_eq!(legacy.quant.window_centre, WindowCentre::Apex);
    assert_eq!(legacy.quant.baseline_subtract, BaselineSubtract::Off);
    assert!(legacy.quant.normalisation.is_off());
    assert!(!legacy.quant.needs_cross_run_fit());
    let canon = legacy.canonical_json();
    assert!(canon.contains(PREVIOUS_DEFAULT_QUANT), "{canon}");
    let built = Config {
        quant: prev,
        ..Config::default()
    };
    assert_eq!(built.canonical_json(), canon);
    // The new defaults are part of the canonical configuration.
    let d = Config::default().canonical_json();
    for key in [
        r#""fragment_selection":"pattern_fit""#,
        r#""baseline_subtract":"auto""#,
        r#""normalisation":"stable_set""#,
        r#""window_centre":"profile""#,
    ] {
        assert!(d.contains(key), "{key} missing from {d}");
    }
    assert!(!d.contains("baseline_auto_zero_share"), "{d}");
    assert!(!d.contains("explicit"), "{d}");
    let t = Config::from_json(r#"{"quant":{"baseline_auto_zero_share":0.5}}"#).unwrap();
    assert!(t
        .canonical_json()
        .contains(r#""baseline_auto_zero_share":0.5"#));
}

/// `baseline_subtract` reads `true`, `false` and `"auto"`, writes them back, and refuses
/// anything else; the threshold of `"auto"` is a share.
#[test]
fn baseline_subtract_reads_a_bool_or_auto() {
    for (text, want) in [
        ("true", BaselineSubtract::On),
        ("false", BaselineSubtract::Off),
        (r#""auto""#, BaselineSubtract::Auto),
    ] {
        let q: QuantConfig =
            serde_json::from_str(&format!(r#"{{"baseline_subtract":{text}}}"#)).unwrap();
        assert_eq!(q.baseline_subtract, want, "{text}");
        assert_eq!(serde_json::to_string(&want).unwrap(), text);
    }
    for bad in [r#""on""#, "1", "null"] {
        assert!(
            serde_json::from_str::<QuantConfig>(&format!(r#"{{"baseline_subtract":{bad}}}"#))
                .is_err(),
            "{bad}"
        );
    }
    for bad in ["-0.1", "1.5"] {
        let j = format!(r#"{{"quant":{{"baseline_auto_zero_share":{bad}}}}}"#);
        assert!(Config::from_json(&j).is_err(), "{j}");
    }
    // The experiment background still needs an explicit true.
    assert!(Config::from_json(r#"{"quant":{"baseline_source":"experiment"}}"#).is_err());
    assert!(Config::from_json(
        r#"{"quant":{"baseline_subtract":"auto","baseline_source":"experiment"}}"#
    )
    .is_err());
}

/// A default of the recipe that the rest of the configuration rules out gives way to the
/// previous default; the same key set explicitly is refused instead.
#[test]
fn the_recipe_defaults_give_way_where_the_configuration_rules_them_out() {
    let r = |j: &str| Config::from_json(j).unwrap().quant;
    let q = r(r#"{"quant":{"fixed_window_s":5.0}}"#);
    assert_eq!(q.window_centre, WindowCentre::Apex);
    assert_eq!(q.fragment_selection, FragmentSelection::ObservedArea);
    let q = r(r#"{"quant":{"fixed_scan_halfwidth":0}}"#);
    assert_eq!(q.window_centre, WindowCentre::Apex);
    assert_eq!(q.fragment_selection, FragmentSelection::ObservedArea);
    let q = r(r#"{"quant":{"interference_envelope":true}}"#);
    assert_eq!(q.window_centre, WindowCentre::Profile);
    assert_eq!(q.fragment_selection, FragmentSelection::ObservedArea);
    let q = r(r#"{"quant":{"baseline_subtract":true}}"#);
    assert_eq!(q.fragment_selection, FragmentSelection::ObservedArea);
    // The experiment background combines with the pattern fit.
    let q = r(r#"{"quant":{"baseline_subtract":true,"baseline_source":"experiment"}}"#);
    assert_eq!(q.fragment_selection, FragmentSelection::PatternFit);
    let q = r(r#"{"groups":{"window_groups":2}}"#);
    assert_eq!(q.fragment_selection, FragmentSelection::ObservedArea);
    assert!(!q.needs_cross_run_fit());
    let q = r(r#"{"experiment":{"rt_library_scope":"per_run"}}"#);
    assert_eq!(q.fragment_selection, FragmentSelection::ObservedArea);
    let q = r(r#"{"quant":{"normalisation_scope":"condition"}}"#);
    assert!(q.normalisation.is_off());
    // An explicit rule other than a pattern rule keeps the apex window, silently: a
    // configuration that chose `observed_area` or the diaPASEF recipe's `cross_run`
    // quantifies as it did.
    for rule in ["observed_area", "predicted", "cross_run"] {
        let q = r(&format!(r#"{{"quant":{{"fragment_selection":"{rule}"}}}}"#));
        assert_eq!(q.window_centre, WindowCentre::Apex, "{rule}");
    }
    let q = r(r#"{"quant":{"fragment_selection":"predicted","window_centre":"profile"}}"#);
    assert_eq!(q.window_centre, WindowCentre::Profile);
    let q = r(r#"{"quant":{"fragment_selection":"pattern_profile"}}"#);
    assert_eq!(q.window_centre, WindowCentre::Profile);
    // Nothing to resolve in the defaults.
    let mut d = Config::default();
    assert!(d.resolve_quant_recipe().is_empty());
    // Explicit keys are left alone, and validation refuses what does not combine.
    for bad in [
        r#"{"quant":{"fragment_selection":"pattern_fit","fixed_window_s":5.0}}"#,
        r#"{"quant":{"window_centre":"profile","fixed_scan_halfwidth":0}}"#,
        r#"{"quant":{"fragment_selection":"pattern_fit","interference_envelope":true}}"#,
        r#"{"quant":{"fragment_selection":"pattern_fit","baseline_subtract":true}}"#,
        r#"{"quant":{"normalisation":"stable_set","normalisation_scope":"condition"}}"#,
    ] {
        assert!(Config::from_json(bad).is_err(), "{bad} accepted");
    }
    let g = Config::from_json(
        r#"{"quant":{"fragment_selection":"pattern_fit"},"groups":{"window_groups":2}}"#,
    )
    .unwrap();
    assert_eq!(g.quant.fragment_selection, FragmentSelection::PatternFit);
    assert!(g.quant.explicit.fragment_selection);
}

/// The recipe under each normalisation scope. `all` and `none` resolve nothing and keep
/// their canonical configuration; `condition` with the recipe keys unset turns only the
/// stable-set step off, keeps the profile window, the pattern fit and the `"auto"`
/// background, and records why; explicit keys are kept as given, and an explicit
/// `stable_set` with `condition` is refused.
#[test]
fn the_recipe_under_each_normalisation_scope() {
    let recipe = |q: &QuantConfig| {
        (
            q.window_centre,
            q.fragment_selection,
            q.baseline_subtract,
            q.normalisation,
        )
    };
    let default = recipe(&Config::default().quant);
    assert_eq!(
        default,
        (
            WindowCentre::Profile,
            FragmentSelection::PatternFit,
            BaselineSubtract::Auto,
            CrossRunNormalisation::StableSet
        )
    );
    for scope in ["all", "none"] {
        let j = format!(r#"{{"quant":{{"normalisation_scope":"{scope}"}}}}"#);
        let c = Config::from_json(&j).unwrap();
        assert_eq!(recipe(&c.quant), default, "{scope}");
        assert!(c.quant.resolved.is_empty(), "{scope}");
        // Resolution changes nothing the hash reads: the parsed configuration hashes as
        // the unresolved one does.
        let raw: Config = serde_json::from_str(&j).unwrap();
        assert_eq!(c.canonical_json(), raw.canonical_json(), "{scope}");
    }
    assert_eq!(
        Config::from_json(r#"{"quant":{"normalisation_scope":"all"}}"#)
            .unwrap()
            .canonical_json(),
        Config::default().canonical_json()
    );
    // `condition`, recipe keys unset: only the stable-set step gives way.
    let c = Config::from_json(r#"{"quant":{"normalisation_scope":"condition"}}"#).unwrap();
    assert_eq!(
        recipe(&c.quant),
        (
            WindowCentre::Profile,
            FragmentSelection::PatternFit,
            BaselineSubtract::Auto,
            CrossRunNormalisation::Off
        )
    );
    assert!(c.quant.needs_cross_run_fit());
    assert_eq!(c.quant.resolved.len(), 1, "{:?}", c.quant.resolved);
    let r = &c.quant.resolved[0];
    assert_eq!(
        (r.key.as_str(), r.value.as_str(), r.default.as_str()),
        ("normalisation", "off", "stable_set")
    );
    assert!(
        r.reason.contains("normalisation_scope = condition"),
        "{r:?}"
    );
    assert!(r.reason.contains("within each condition"), "{r:?}");
    let rec = serde_json::to_value(&c.quant.resolved).unwrap();
    assert_eq!(rec[0]["key"], "normalisation");
    assert_eq!(rec[0]["value"], "off");
    // The record is not configuration.
    assert!(!c.canonical_json().contains("resolved"));
    // A second resolution finds nothing more and keeps the record.
    let mut again = c.clone();
    assert!(again.resolve_quant_recipe().is_empty());
    assert_eq!(again.quant.resolved, c.quant.resolved);
    // `condition` with explicit recipe keys: kept as given, nothing recorded but the
    // normalisation where it is unset.
    let c = Config::from_json(
        r#"{"quant":{"normalisation_scope":"condition","normalisation":"off",
                "window_centre":"profile","fragment_selection":"pattern_fit",
                "baseline_subtract":"auto"}}"#,
    )
    .unwrap();
    assert_eq!(
        recipe(&c.quant),
        (
            WindowCentre::Profile,
            FragmentSelection::PatternFit,
            BaselineSubtract::Auto,
            CrossRunNormalisation::Off
        )
    );
    assert!(c.quant.resolved.is_empty());
    let c = Config::from_json(
        r#"{"quant":{"normalisation_scope":"condition","window_centre":"apex",
                "fragment_selection":"observed_area","baseline_subtract":false}}"#,
    )
    .unwrap();
    assert_eq!(
        recipe(&c.quant),
        (
            WindowCentre::Apex,
            FragmentSelection::ObservedArea,
            BaselineSubtract::Off,
            CrossRunNormalisation::Off
        )
    );
    assert_eq!(c.quant.resolved.len(), 1);
    assert_eq!(c.quant.resolved[0].key, "normalisation");
    // Under `all` and `none` explicit keys are kept and nothing is recorded.
    for scope in ["all", "none"] {
        let c = Config::from_json(&format!(
            r#"{{"quant":{{"normalisation_scope":"{scope}","normalisation":"stable_set",
                    "window_centre":"apex","fragment_selection":"observed_area"}}}}"#
        ))
        .unwrap();
        assert_eq!(c.quant.normalisation, CrossRunNormalisation::StableSet);
        assert_eq!(c.quant.window_centre, WindowCentre::Apex);
        assert!(c.quant.resolved.is_empty(), "{scope}");
    }
    // An explicit stable-set step under `condition` is refused, and the error says how to
    // keep the rest of the recipe.
    let e = Config::from_json(
        r#"{"quant":{"normalisation_scope":"condition","normalisation":"stable_set"}}"#,
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("Leave quant.normalisation unset"), "{e}");
    assert!(!e.contains("  "), "{e}");
    // The other replacements are recorded as well; the one a non-pattern rule makes of the
    // window is recorded without a warning.
    let mut c: Config = serde_json::from_str(r#"{"quant":{"fixed_window_s":5.0}}"#).unwrap();
    let notes = c.resolve_quant_recipe();
    assert_eq!(notes.len(), 2, "{notes:?}");
    let keys: Vec<&str> = c.quant.resolved.iter().map(|r| r.key.as_str()).collect();
    assert_eq!(keys, ["window_centre", "fragment_selection"]);
    assert!(
        notes[1].starts_with(
            "quant.fragment_selection = observed_area in place of the default pattern_fit: "
        ),
        "{}",
        notes[1]
    );
    let mut c: Config =
        serde_json::from_str(r#"{"quant":{"fragment_selection":"predicted"}}"#).unwrap();
    c.quant.explicit = quant_explicit_keys(r#"{"quant":{"fragment_selection":"predicted"}}"#);
    assert!(c.resolve_quant_recipe().is_empty());
    assert_eq!(c.quant.resolved.len(), 1);
    assert_eq!(c.quant.resolved[0].key, "window_centre");
}

/// The dependencies between the cross-run keys are refused at load, each naming the key
/// it needs.
#[test]
fn cross_run_quant_key_dependencies_are_validated() {
    for (bad, needle) in [
        (
            r#"{"quant":{"baseline_source":"experiment"}}"#,
            "baseline_subtract",
        ),
        (
            r#"{"quant":{"baseline_subtract":true,"fixed_scan_halfwidth_scale":2.5}}"#,
            "baseline_source = experiment",
        ),
        (
            r#"{"quant":{"baseline_subtract":true,"baseline_source":"experiment",
                    "fixed_scan_halfwidth_scale":2.5,"fixed_scan_halfwidth":0}}"#,
            "scan form",
        ),
        (
            r#"{"quant":{"baseline_subtract":true,"baseline_source":"experiment",
                    "fixed_scan_halfwidth_scale":2.5,"fixed_window_s":4.0}}"#,
            "scan form",
        ),
        (
            r#"{"quant":{"fixed_scan_halfwidth_scale":-1.0}}"#,
            "finite and >= 0",
        ),
    ] {
        let err = Config::from_json(bad).unwrap_err().to_string();
        assert!(err.contains(needle), "{bad}: {err}");
    }
    for good in [
        r#"{"quant":{"fragment_selection":"cross_run"}}"#,
        r#"{"quant":{"baseline_subtract":true,"baseline_source":"experiment"}}"#,
        r#"{"quant":{"baseline_subtract":true,"baseline_source":"experiment",
                "fixed_scan_halfwidth":4,"fixed_scan_halfwidth_scale":2.5}}"#,
    ] {
        assert!(Config::from_json(good).is_ok(), "{good}");
    }
}

/// The seed and calibration keys of the diaPASEF work are omitted from the canonical
/// configuration at their defaults, so a configuration that does not set them keeps the
/// config hash it had before they existed, and an explicit default changes nothing.
#[test]
fn seed_and_im_calibration_keys_leave_the_default_config_hash_alone() {
    let d = Config::default();
    let canon = d.canonical_json();
    for key in [
        "count_fragments_once",
        "im_min_anchors_per_charge",
        "p_im",
        "im_window_multiplier",
        "im_window_min",
        "im_class_offset",
    ] {
        assert!(!canon.contains(key), "{key} in {canon}");
    }
    let explicit = Config::from_json(
        r#"{"search_seed":{"count_fragments_once":false},
                "rt_im_train":{"im_min_anchors_per_charge":50,"p_im":0.95,
                "im_window_multiplier":1.3,"im_window_min":0.005,"im_class_offset":true}}"#,
    )
    .unwrap();
    // The config hash is the hash of exactly this string.
    assert_eq!(explicit.canonical_json(), canon);
    for (json, key) in [
        (
            r#"{"search_seed":{"count_fragments_once":true}}"#,
            r#""count_fragments_once":true"#,
        ),
        (
            r#"{"rt_im_train":{"im_min_anchors_per_charge":20}}"#,
            r#""im_min_anchors_per_charge":20"#,
        ),
        (r#"{"rt_im_train":{"p_im":0.9}}"#, r#""p_im":0.9"#),
        (
            r#"{"rt_im_train":{"im_window_multiplier":1.5}}"#,
            r#""im_window_multiplier":1.5"#,
        ),
        (
            r#"{"rt_im_train":{"im_class_offset":false}}"#,
            r#""im_class_offset":false"#,
        ),
        (
            r#"{"rt_im_train":{"im_window_min":0.01}}"#,
            r#""im_window_min":0.01"#,
        ),
    ] {
        let c = Config::from_json(json).unwrap();
        assert!(c.canonical_json().contains(key), "{json}");
    }
    for bad in [
        r#"{"search_seed":{"count_fragments_once":true,"matcher":"bucketed"}}"#,
        r#"{"rt_im_train":{"p_im":0.0}}"#,
        r#"{"rt_im_train":{"p_im":1.5}}"#,
        r#"{"rt_im_train":{"im_window_multiplier":0.0}}"#,
        r#"{"rt_im_train":{"im_window_min":-0.1}}"#,
    ] {
        assert!(Config::from_json(bad).is_err(), "{bad} must be refused");
    }
}

/// `rt_im_train.anchor_x_filter` is omitted from the canonical configuration at its
/// default, so the config hash of every configuration that does not set it is unchanged.
#[test]
fn the_anchor_x_filter_leaves_the_default_config_hash_alone() {
    let d = Config::default();
    assert!(d.rt_im_train.anchor_x_filter);
    let canon = d.canonical_json();
    assert!(!canon.contains("anchor_x_filter"), "{canon}");
    let explicit = Config::from_json(r#"{"rt_im_train":{"anchor_x_filter":true}}"#).unwrap();
    assert_eq!(explicit.canonical_json(), canon);
    let off = Config::from_json(r#"{"rt_im_train":{"anchor_x_filter":false}}"#).unwrap();
    assert!(off.canonical_json().contains(r#""anchor_x_filter":false"#));
}

/// The `localise` section is omitted from the canonical configuration while every key is
/// at its default; the temperatures take a number or `"auto"` (stored as 0); the new keys
/// parse and their out-of-range values are refused.
#[test]
fn localise_keys_leave_the_default_config_hash_alone() {
    let d = Config::default();
    assert!(d.localise.is_default());
    let canon = d.canonical_json();
    assert!(!canon.contains("localise"), "{canon}");
    for explicit in [r#"{"localise":{}}"#, r#"{"localise":{"enabled":false}}"#] {
        assert_eq!(
            Config::from_json(explicit).unwrap().canonical_json(),
            canon,
            "{explicit}"
        );
    }
    let auto = Config::from_json(
        r#"{"localise":{"temperature":"auto","experiment_temperature":" AUTO "}}"#,
    )
    .unwrap();
    assert_eq!(auto.localise.fixed_temperature(), None);
    assert_eq!(auto.localise.fixed_experiment_temperature(), None);
    let fixed = Config::from_json(r#"{"localise":{"temperature":1.5,"experiment_temperature":2}}"#)
        .unwrap();
    assert_eq!(fixed.localise.fixed_temperature(), Some(1.5));
    assert_eq!(fixed.localise.fixed_experiment_temperature(), Some(2.0));
    let rules = Config::from_json(
        r#"{"localise":{"peak_rule":"apex_tolerance","combine_runs":false,
                "peak_valley_ratio":0}}"#,
    )
    .unwrap();
    assert_eq!(rules.localise.peak_rule, LocalisePeakRule::ApexTolerance);
    assert!(!rules.localise.combine_runs);
    let eb = Config::from_json(r#"{"localise":{"peak_rule":"elution_bounds"}}"#).unwrap();
    assert_eq!(eb.localise.peak_rule, LocalisePeakRule::ElutionBounds);
    for bad in [
        r#"{"localise":{"temperature":"warm"}}"#,
        r#"{"localise":{"temperature":-1}}"#,
        r#"{"localise":{"experiment_temperature":-0.5}}"#,
        r#"{"localise":{"peak_valley_ratio":1.0}}"#,
        r#"{"localise":{"peak_rule":"apex"}}"#,
    ] {
        assert!(Config::from_json(bad).is_err(), "{bad} must be refused");
    }
}

/// The `retrace` section is omitted from the canonical configuration while every key is
/// at its default, so a configuration that does not set it keeps its config hash, and
/// an explicit default section changes nothing.
#[test]
fn retrace_keys_leave_the_default_config_hash_alone() {
    let d = Config::default();
    assert!(d.retrace.is_default());
    assert!(!d.retrace.enabled && !d.retrace.repick);
    assert!(d.retrace.ms1);
    assert_eq!(d.retrace.im_half_width, 0.015);
    let canon = d.canonical_json();
    assert!(!canon.contains("retrace"), "{canon}");
    for explicit in [
        r#"{"retrace":{}}"#,
        r#"{"retrace":{"enabled":false,"repick":false,"im_half_width":0.015,
                "ms1":true,"apex_features":false}}"#,
    ] {
        assert_eq!(
            Config::from_json(explicit).unwrap().canonical_json(),
            canon,
            "{explicit}"
        );
    }
    // A set key is written, alone: the other keys stay at their defaults and omitted.
    let on = Config::from_json(r#"{"retrace":{"enabled":true}}"#).unwrap();
    assert!(on
        .canonical_json()
        .contains(r#""retrace":{"enabled":true}"#));
    let narrow =
        Config::from_json(r#"{"retrace":{"enabled":true,"im_half_width":0.012}}"#).unwrap();
    assert!(narrow
        .canonical_json()
        .contains(r#""retrace":{"enabled":true,"im_half_width":0.012}"#));
    let no_ms1 = Config::from_json(r#"{"retrace":{"enabled":true,"ms1":false}}"#).unwrap();
    assert!(no_ms1.canonical_json().contains(r#""ms1":false"#));
    // The keys the IM branch had and this section does not.
    for gone in [
        r#"{"retrace":{"min_events":1}}"#,
        r#"{"retrace":{"ms1_im_half_width":0.015}}"#,
        r#"{"features":{"retrace_apex":true}}"#,
    ] {
        assert!(Config::from_json(gone).is_err(), "{gone} must be refused");
    }
}

/// The combinations `retrace` cannot run with are refused at load, with the key named.
#[test]
fn retrace_exclusions_are_refused_at_load() {
    let err = |json: &str| -> String {
        match Config::from_json(json) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("{json} must be refused"),
        }
    };
    // Keys that only act inside the stage need the stage.
    assert!(err(r#"{"retrace":{"repick":true}}"#).contains("retrace.enabled"));
    assert!(err(r#"{"retrace":{"im_half_width":0.0}}"#).contains("im_half_width"));
    assert!(err(r#"{"retrace":{"im_half_width":-0.01}}"#).contains("im_half_width"));
    // Grouped runs and scored alternative peaks.
    assert!(
        err(r#"{"retrace":{"enabled":true},"groups":{"window_groups":2}}"#)
            .contains("window_groups")
    );
    assert!(err(r#"{"retrace":{"enabled":true},
                "extract":{"retain_top_peaks":3,"promote_top_peaks":2}}"#)
    .contains("promote_top_peaks"));
    // The re-pick needs the top-K sidecar and is exclusive with the intensity refine.
    assert!(err(r#"{"retrace":{"enabled":true,"repick":true}}"#).contains("retain_top_peaks"));
    assert!(err(r#"{"retrace":{"enabled":true,"repick":true},
                "extract":{"retain_top_peaks":5,"apex_refine_intensity":true}}"#)
    .contains("apex_refine_intensity"));
    // The measured recipe passes.
    let ok = Config::from_json(
        r#"{"retrace":{"enabled":true,"repick":true},
                "extract":{"retain_top_peaks":5},"features":{"im_features":"auto"}}"#,
    )
    .unwrap();
    assert!(ok.retrace.enabled && ok.retrace.repick);
}

/// The extraction and feature keys of the diaPASEF work are omitted from the canonical
/// configuration at their defaults, so a configuration that does not set them keeps the
/// config hash it had before they existed, and an explicit default changes nothing.
#[test]
fn extraction_and_feature_im_keys_leave_the_default_config_hash_alone() {
    let d = Config::default();
    assert_eq!(d.extract.im_gate, ImGate::Off);
    assert_eq!(d.features.im_features, ImFeatures::Off);
    assert_eq!(d.search_seed.frag_tol_mad_k, 0.0);
    assert_eq!(d.rescore.shadow_im_tolerance, 0.03);
    let canon = d.canonical_json();
    for key in [
        "im_gate",
        "im_features",
        "frag_tol_mad_k",
        "shadow_im_tolerance",
    ] {
        assert!(!canon.contains(key), "{key} in {canon}");
    }
    let explicit = Config::from_json(
        r#"{"extract":{"im_gate":"off"},"features":{"im_features":"off"},
                "search_seed":{"frag_tol_mad_k":0.0},"rescore":{"shadow_im_tolerance":0.03}}"#,
    )
    .unwrap();
    assert_eq!(explicit.canonical_json(), canon);
    for (json, key) in [
        (
            r#"{"extract":{"im_gate":"fragments"}}"#,
            r#""im_gate":"fragments""#,
        ),
        (r#"{"extract":{"im_gate":"auto"}}"#, r#""im_gate":"auto""#),
        (
            r#"{"features":{"im_features":"on"}}"#,
            r#""im_features":"on""#,
        ),
        (
            r#"{"features":{"im_features":"auto"}}"#,
            r#""im_features":"auto""#,
        ),
        (
            r#"{"search_seed":{"frag_tol_mad_k":4.0}}"#,
            r#""frag_tol_mad_k":4.0"#,
        ),
        (
            r#"{"rescore":{"shadow_im_tolerance":0.0}}"#,
            r#""shadow_im_tolerance":0.0"#,
        ),
        (
            r#"{"rescore":{"shadow_im_tolerance":0.02}}"#,
            r#""shadow_im_tolerance":0.02"#,
        ),
    ] {
        let c = Config::from_json(json).unwrap();
        assert!(c.canonical_json().contains(key), "{json}");
    }
    for bad in [
        r#"{"extract":{"im_gate":"fragments_ms1"}}"#,
        r#"{"features":{"im_features":true}}"#,
        r#"{"search_seed":{"frag_tol_mad_k":-1.0}}"#,
        r#"{"rescore":{"shadow_im_tolerance":-0.01}}"#,
        r#"{"features":{"im_shape_features":true}}"#,
    ] {
        assert!(Config::from_json(bad).is_err(), "{bad} must be refused");
    }
}

/// A shadow tolerance or region that would demote nothing is refused while the test is
/// on, and accepted once `shadow_min_shared = 0` turns it off.
#[test]
fn a_shadow_test_that_cannot_demote_is_refused() {
    for bad in [
        r#""shadow_ppm":0.0"#,
        r#""shadow_ppm":-5.0"#,
        r#""shadow_rt_s":-1.0"#,
        r#""shadow_region":0"#,
    ] {
        let on = format!(r#"{{"rescore":{{{bad}}}}}"#);
        assert!(Config::from_json(&on).is_err(), "{on} must be refused");
        let off = format!(r#"{{"rescore":{{"shadow_min_shared":0,{bad}}}}}"#);
        assert!(Config::from_json(&off).is_ok(), "{off} must be accepted");
    }
}

/// `auto` resolves on the one TIMS predicate; explicit values are kept.
#[test]
fn the_im_gate_and_family_resolve_on_the_run() {
    assert!(!ImGate::Off.resolve(true, true));
    assert!(ImGate::Fragments.resolve(false, false));
    assert!(ImGate::Auto.resolve(true, true));
    assert!(!ImGate::Auto.resolve(true, false));
    assert!(!ImGate::Auto.resolve(false, true));
    for has_im in [false, true] {
        assert!(!ImFeatures::Off.on(has_im));
        assert!(ImFeatures::On.on(has_im));
        assert_eq!(ImFeatures::Auto.on(has_im), has_im);
        let mut c = Config::default();
        c.features.im_features = ImFeatures::Auto;
        c.resolve_im_features(has_im);
        let want = if has_im {
            ImFeatures::On
        } else {
            ImFeatures::Off
        };
        assert_eq!(c.features.im_features, want);
        // A resolved value is not resolved again.
        c.resolve_im_features(!has_im);
        assert_eq!(c.features.im_features, want);
    }
    let mut c = Config::default();
    c.resolve_im_features(true);
    assert_eq!(c.features.im_features, ImFeatures::Off);
}

#[test]
fn the_im_predictor_defaults_to_none_and_leaves_the_config_hash_alone() {
    let d = Config::default();
    assert_eq!(d.predict_frag.im_predictor, ImPredictorKind::None);
    assert_eq!(d.predict_frag.im2deep_python, None);
    // Omitted at the default, so a configuration that sets neither field keeps the
    // canonical form, and with it the config hash, it had before they existed.
    let canon = d.canonical_json();
    assert!(
        !canon.contains("im_predictor") && !canon.contains("im2deep_python"),
        "the defaults must not change the canonical configuration"
    );
    let explicit = Config::from_json(r#"{"predict_frag":{"im_predictor":"none"}}"#).unwrap();
    assert_eq!(explicit.canonical_json(), canon);
    // A set value is part of the configuration's identity and round-trips.
    for (json, kind) in [
        ("im2deep", ImPredictorKind::Im2deep),
        ("auto", ImPredictorKind::Auto),
    ] {
        let c = Config::from_json(&format!(
            r#"{{"predict_frag":{{"im_predictor":"{json}","im2deep_python":"/py"}}}}"#
        ))
        .unwrap();
        assert_eq!(c.predict_frag.im_predictor, kind);
        let canon = c.canonical_json();
        assert!(
            canon.contains(&format!(r#""im_predictor":"{json}""#)),
            "{canon}"
        );
        assert!(canon.contains(r#""im2deep_python":"/py""#), "{canon}");
        let again = Config::from_json(&canon).unwrap();
        assert_eq!(again.predict_frag.im_predictor, kind);
    }
    assert!(Config::from_json(r#"{"predict_frag":{"im_predictor":"ccs"}}"#).is_err());
}

#[test]
fn auto_im_prediction_resolves_on_the_run_and_the_interpreter() {
    let mut pf = PredictFragConfig::default();
    for has_im in [false, true] {
        assert_eq!(pf.im_predictor_for(has_im), ImPredictorKind::None);
    }
    pf.im_predictor = ImPredictorKind::Auto;
    assert_eq!(pf.im_predictor_for(true), ImPredictorKind::None);
    pf.im2deep_python = Some("/py".into());
    assert_eq!(pf.im_predictor_for(true), ImPredictorKind::Im2deep);
    // A run without 1/K0 predicts none under `auto`, interpreter or not.
    assert_eq!(pf.im_predictor_for(false), ImPredictorKind::None);
    // An explicit choice is never second-guessed.
    pf.im_predictor = ImPredictorKind::None;
    assert_eq!(pf.im_predictor_for(true), ImPredictorKind::None);
    pf.im_predictor = ImPredictorKind::Im2deep;
    pf.im2deep_python = None;
    for has_im in [false, true] {
        assert_eq!(pf.im_predictor_for(has_im), ImPredictorKind::Im2deep);
    }
}

#[test]
fn multihead_anchors_default_to_auto_and_leave_the_config_hash_alone() {
    let d = Config::default();
    assert_eq!(d.rt_im_train.multihead_anchors, MultiheadAnchors::Auto);
    assert_eq!(MultiheadAnchors::default(), MultiheadAnchors::Auto);
    assert_eq!(d.rt_im_train.multihead_search_below, 2500);
    // The defaults are omitted from the canonical form, so a configuration that sets
    // neither field keeps the config hash it had before they existed.
    let canon = d.canonical_json();
    assert!(
        !canon.contains("multihead_anchors") && !canon.contains("multihead_search_below"),
        "the defaults must not change the canonical configuration"
    );
    let explicit_auto = Config::from_json(
        r#"{"rt_im_train":{"multihead_anchors":"auto","multihead_search_below":2500}}"#,
    )
    .unwrap();
    assert_eq!(explicit_auto.canonical_json(), canon);
    // `seed` is no longer the default, so it is part of the configuration's identity.
    let seed = Config::from_json(r#"{"rt_im_train":{"multihead_anchors":"seed"}}"#).unwrap();
    assert_eq!(seed.rt_im_train.multihead_anchors, MultiheadAnchors::Seed);
    assert!(seed
        .canonical_json()
        .contains(r#""multihead_anchors":"seed""#));
    let below = Config::from_json(r#"{"rt_im_train":{"multihead_search_below":800}}"#).unwrap();
    assert_eq!(below.rt_im_train.multihead_search_below, 800);
    assert!(below
        .canonical_json()
        .contains(r#""multihead_search_below":800"#));
    assert_eq!(
        Config::from_json(&below.canonical_json())
            .unwrap()
            .rt_im_train
            .multihead_search_below,
        800
    );

    let search = Config::from_json(r#"{"rt_im_train":{"multihead_anchors":"search"}}"#).unwrap();
    assert_eq!(
        search.rt_im_train.multihead_anchors,
        MultiheadAnchors::Search
    );
    assert!(search
        .canonical_json()
        .contains(r#""multihead_anchors":"search""#));
    // And it round-trips through its own canonical form.
    let again = Config::from_json(&search.canonical_json()).unwrap();
    assert_eq!(
        again.rt_im_train.multihead_anchors,
        MultiheadAnchors::Search
    );
    // An explicit head count is compatible.
    let n = Config::from_json(
        r#"{"rt_im_train":{"multihead_anchors":"search","multihead_calibration":40}}"#,
    )
    .unwrap();
    assert_eq!(n.rt_im_train.multihead_heads(true, true), 40);

    let unknown = Config::from_json(r#"{"rt_im_train":{"multihead_anchors":"psms"}}"#);
    assert!(unknown.is_err(), "an unknown anchor source is refused");
}

#[test]
fn search_anchors_are_refused_where_no_single_multihead_fit_can_take_them() {
    for (json, needle) in [
        (
            r#"{"rt_im_train":{"multihead_anchors":"search","finetune_deeplc":true}}"#,
            "finetune_deeplc",
        ),
        (
            r#"{"rt_im_train":{"multihead_anchors":"search","multihead_calibration":0}}"#,
            "multihead_calibration = 0",
        ),
        (
            r#"{"rt_im_train":{"multihead_anchors":"search"},"groups":{"window_groups":2}}"#,
            "groups.window_groups",
        ),
    ] {
        let msg = Config::from_json(json)
            .expect_err("must be refused")
            .to_string();
        assert!(msg.contains("multihead_anchors"), "{json}: {msg}");
        assert!(msg.contains(needle), "{json}: {msg}");
        assert!(!msg.contains("  ") && !msg.contains('\n'), "{msg:?}");
    }
    // The auto default and an explicit seed or auto stay compatible with all three:
    // `auto` is `seed` there.
    for json in [
        r#"{"rt_im_train":{"finetune_deeplc":true}}"#,
        r#"{"rt_im_train":{"multihead_calibration":0}}"#,
        r#"{"groups":{"window_groups":2}}"#,
        r#"{"rt_im_train":{"multihead_anchors":"seed","finetune_deeplc":true}}"#,
        r#"{"rt_im_train":{"multihead_anchors":"auto","multihead_calibration":0}}"#,
        r#"{"rt_im_train":{"multihead_anchors":"auto"},"groups":{"window_groups":2}}"#,
    ] {
        assert!(Config::from_json(json).is_ok(), "{json}");
    }
}

/// A grouped run cannot fine-tune, and is told so when the configuration loads, not after
/// the library build and the conversion.
#[test]
fn a_grouped_fine_tune_is_refused_at_load() {
    let msg = Config::from_json(
        r#"{"rt_im_train":{"finetune_deeplc":true},"groups":{"window_groups":2}}"#,
    )
    .expect_err("must be refused")
    .to_string();
    assert!(
        msg.contains("finetune_deeplc") && msg.contains("groups.window_groups"),
        "{msg}"
    );
    assert!(!msg.contains("  ") && !msg.contains('\n'), "{msg:?}");
}

#[test]
fn multihead_is_on_by_default_but_never_at_the_cost_of_a_runnable_configuration() {
    let d = Config::default();
    assert_eq!(
        d.rt_im_train.multihead_calibration, None,
        "unset means automatic"
    );
    assert_eq!(
        d.rt_im_train.multihead_heads(true, true),
        DEFAULT_MULTIHEAD_HEADS,
        "with an interpreter the default calibrates"
    );
    // The whole reason the field is an Option: a native, Python-free run is a
    // supported configuration, and a default it cannot satisfy would turn that into a
    // startup error.
    assert_eq!(
        d.rt_im_train.multihead_heads(false, true),
        0,
        "without an interpreter the default does nothing rather than failing"
    );

    // An explicit 0 is off even where it could run.
    let off = Config::from_json(r#"{"rt_im_train":{"multihead_calibration":0}}"#).unwrap();
    assert_eq!(off.rt_im_train.multihead_heads(true, true), 0);

    // An explicit count is honoured.
    let n = Config::from_json(r#"{"rt_im_train":{"multihead_calibration":40}}"#).unwrap();
    assert_eq!(n.rt_im_train.multihead_heads(true, true), 40);

    // A configuration that asked for the fine-tune keeps it, rather than being
    // refused for a conflict with a default it never wrote.
    let ft = Config::from_json(r#"{"rt_im_train":{"finetune_deeplc":true}}"#).unwrap();
    assert_eq!(
        ft.rt_im_train.multihead_heads(true, true),
        0,
        "the fine-tune wins its slot"
    );
    assert!(
        !ft.rt_im_train.repredicts_library_irt(true, true),
        "and still re-predicts by itself"
    );

    // With multi-head running, the separate base-model re-prediction is skipped: it
    // would be 27 minutes of work whose only output multi-head overwrites.
    assert!(!d.rt_im_train.repredicts_library_irt(true, true));
    assert!(
        !d.rt_im_train.repredicts_library_irt(true, false),
        "no interpreter, nothing to re-predict with"
    );
    assert!(
        off.rt_im_train.repredicts_library_irt(true, true),
        "off restores it"
    );

    // Scope: the automatic default only improves a retention time DeepLC already
    // produced. A configuration that asked for the native model keeps it, rather than
    // having its RT source changed because an unrelated interpreter is present.
    assert_eq!(
        d.rt_im_train.multihead_heads(true, false),
        0,
        "a native retention-time source is left alone by the default"
    );
    assert_eq!(
        n.rt_im_train.multihead_heads(true, false),
        40,
        "an explicit count is honoured whatever the retention-time source is"
    );
    assert!(
        !d.deeplc_rt_source(false, true),
        "FASTA with the native predictor"
    );
    let dl = Config::from_json(r#"{"predict_frag":{"rt_predictor":"deeplc"}}"#).unwrap();
    assert!(
        dl.deeplc_rt_source(false, true),
        "FASTA with the DeepLC predictor"
    );
    assert!(
        d.deeplc_rt_source(true, true),
        "imported library, library_irt auto"
    );
    assert!(
        !d.deeplc_rt_source(true, false),
        "imported library, no interpreter"
    );
}

#[test]
fn deeplc_predict_shards_defaults_to_automatic_and_parses() {
    assert_eq!(Config::default().rt_im_train.deeplc_predict_shards, 0);
    let one = Config::from_json(r#"{"rt_im_train":{"deeplc_predict_shards":1}}"#).unwrap();
    assert_eq!(one.rt_im_train.deeplc_predict_shards, 1);
    let c = Config::from_json(r#"{"rt_im_train":{"deeplc_predict_shards":8}}"#).unwrap();
    assert_eq!(c.rt_im_train.deeplc_predict_shards, 8);
    let auto = Config::from_json(r#"{"rt_im_train":{"deeplc_predict_shards":0}}"#).unwrap();
    assert_eq!(auto.rt_im_train.deeplc_predict_shards, 0);
}

#[test]
fn the_library_deeplc_pass_is_deferred_only_where_the_multihead_replaces_it() {
    let on = |json: &str| Config::from_json(json).unwrap();
    let deferred =
        on(r#"{"predict_frag":{"rt_predictor":"deeplc","defer_deeplc_to_multihead":true}}"#);
    assert!(deferred.defers_library_deeplc(false, true));
    // On by default since 2026-09-27, off when asked; never for an imported library; not
    // without an interpreter (no multi-head runs); not with the multi-head calibration
    // off; not for native RT.
    let default = on(r#"{"predict_frag":{"rt_predictor":"deeplc"}}"#);
    assert!(default.defers_library_deeplc(false, true));
    let off = on(r#"{"predict_frag":{"rt_predictor":"deeplc","defer_deeplc_to_multihead":false}}"#);
    assert!(!off.defers_library_deeplc(false, true));
    assert!(!deferred.defers_library_deeplc(true, true));
    assert!(!deferred.defers_library_deeplc(false, false));
    let no_mh = on(
        r#"{"predict_frag":{"rt_predictor":"deeplc","defer_deeplc_to_multihead":true},
                          "rt_im_train":{"multihead_calibration":0}}"#,
    );
    assert!(!no_mh.defers_library_deeplc(false, true));
    let native = on(r#"{"predict_frag":{"defer_deeplc_to_multihead":true}}"#);
    assert!(!native.defers_library_deeplc(false, true));
}

#[test]
fn the_banded_rt_adaptation_defaults_to_once_per_run_and_parses() {
    assert_eq!(
        Config::default().groups.rt_adaptation,
        GroupRtAdaptation::OncePerRun
    );
    assert!(Config::from_json(r#"{"groups":{"rt_adaptation":"sometimes"}}"#).is_err());
    assert_eq!(Config::default().groups.balance, GroupBalance::Precursors);
    let c = Config::from_json(r#"{"groups":{"balance":"cost"}}"#).unwrap();
    assert_eq!(c.groups.balance, GroupBalance::Cost);
}

/// `groups.allow_unbounded_rt` is off by default and omitted from the canonical
/// configuration while off, so the config hash of every configuration that does not set
/// it is unchanged and an explicit `false` changes nothing. `true` parses and is part of
/// the configuration's identity.
#[test]
fn allow_unbounded_rt_defaults_off_and_leaves_the_default_config_hash_alone() {
    let d = Config::default();
    assert!(!d.groups.allow_unbounded_rt);
    let canon = d.canonical_json();
    assert!(!canon.contains("allow_unbounded_rt"), "{canon}");
    let explicit = Config::from_json(r#"{"groups":{"allow_unbounded_rt":false}}"#).unwrap();
    assert!(!explicit.groups.allow_unbounded_rt);
    assert_eq!(explicit.canonical_json(), canon);
    let on =
        Config::from_json(r#"{"groups":{"window_groups":4,"allow_unbounded_rt":true}}"#).unwrap();
    assert!(on.groups.allow_unbounded_rt);
    let c = on.canonical_json();
    assert!(c.contains(r#""allow_unbounded_rt":true"#), "{c}");
    // The serialized form reads back to the same setting.
    let back = Config::from_json(&c).unwrap();
    assert!(back.groups.allow_unbounded_rt);
    assert_eq!(back.canonical_json(), c);
    assert!(Config::from_json(r#"{"groups":{"allow_unbounded_rt":"yes"}}"#).is_err());
}

/// `rt_im_train.fallback_windows` and its two widths are omitted from the canonical
/// configuration at their defaults, so the config hash of every configuration that does not
/// set them is unchanged; a set value is part of the identity, and bad widths are refused.
/// The default `auto` resolves to `library` on both 3D and 4D runs.
#[test]
fn fallback_windows_default_auto_and_leave_the_default_config_hash_alone() {
    let d = Config::default();
    assert_eq!(d.rt_im_train.fallback_windows, FallbackWindows::Auto);
    assert_eq!(
        d.rt_im_train.fallback_windows.resolve(true),
        FallbackWindows::Library
    );
    assert_eq!(
        d.rt_im_train.fallback_windows.resolve(false),
        FallbackWindows::Library
    );
    for v in [
        FallbackWindows::Unbounded,
        FallbackWindows::Library,
        FallbackWindows::Refuse,
    ] {
        assert_eq!(v.resolve(true), v);
        assert_eq!(v.resolve(false), v);
    }
    let canon = d.canonical_json();
    assert!(!canon.contains("fallback_windows"), "{canon}");
    assert!(!canon.contains("fallback_rt_gradient_fraction"), "{canon}");
    assert!(!canon.contains("fallback_im_window"), "{canon}");
    let explicit = Config::from_json(
        r#"{"rt_im_train":{"fallback_windows":"auto",
                "fallback_rt_gradient_fraction":0.25,"fallback_im_window":0.07}}"#,
    )
    .unwrap();
    assert_eq!(explicit.canonical_json(), canon);
    let unbounded =
        Config::from_json(r#"{"rt_im_train":{"fallback_windows":"unbounded"}}"#).unwrap();
    let c = unbounded.canonical_json();
    assert!(c.contains(r#""fallback_windows":"unbounded""#), "{c}");
    assert_eq!(Config::from_json(&c).unwrap().canonical_json(), c);
    let on = Config::from_json(
        r#"{"rt_im_train":{"fallback_windows":"library","fallback_im_window":0.1}}"#,
    )
    .unwrap();
    assert_eq!(on.rt_im_train.fallback_windows, FallbackWindows::Library);
    let c = on.canonical_json();
    assert!(c.contains(r#""fallback_windows":"library""#), "{c}");
    assert!(c.contains(r#""fallback_im_window":0.1"#), "{c}");
    assert_eq!(Config::from_json(&c).unwrap().canonical_json(), c);
    let refuse = Config::from_json(r#"{"rt_im_train":{"fallback_windows":"refuse"}}"#).unwrap();
    assert_eq!(refuse.rt_im_train.fallback_windows, FallbackWindows::Refuse);
    for bad in [
        r#"{"rt_im_train":{"fallback_windows":"wide"}}"#,
        r#"{"rt_im_train":{"fallback_rt_gradient_fraction":0}}"#,
        r#"{"rt_im_train":{"fallback_rt_gradient_fraction":1.5}}"#,
        r#"{"rt_im_train":{"fallback_im_window":0}}"#,
        r#"{"rt_im_train":{"fallback_im_window":-0.1}}"#,
    ] {
        assert!(Config::from_json(bad).is_err(), "{bad}");
    }
}

#[test]
fn multihead_calibration_and_the_fine_tune_are_alternatives() {
    // Both adapt the same step against the same anchors, so asking for both is a
    // configuration error rather than a silent precedence rule.
    let e =
        Config::from_json(r#"{"rt_im_train":{"finetune_deeplc":true,"multihead_calibration":80}}"#)
            .unwrap_err()
            .to_string();
    assert!(e.contains("alternatives"), "{e}");
    // Either alone is fine, 0 is off, and -- the case the default created -- asking
    // for the fine-tune WITHOUT naming a head count is not a conflict.
    for ok in [
        r#"{"rt_im_train":{"multihead_calibration":80}}"#,
        r#"{"rt_im_train":{"multihead_calibration":1}}"#,
        r#"{"rt_im_train":{"multihead_calibration":0,"finetune_deeplc":true}}"#,
        r#"{"rt_im_train":{"finetune_deeplc":true}}"#,
    ] {
        assert!(Config::from_json(ok).is_ok(), "{ok} must be accepted");
    }
}

#[test]
fn multihead_calibration_suppresses_the_base_model_re_prediction() {
    // It re-predicts the library itself, from the same base model, against this run's
    // anchors. Re-predicting first would be 27 minutes producing a column it
    // overwrites, exactly as under the fine-tune.
    let c = Config::from_json(r#"{"rt_im_train":{"multihead_calibration":80}}"#).unwrap();
    assert!(!c.rt_im_train.repredicts_library_irt(true, true));
    // Since multi-head became the default, so does the shipped configuration: the
    // base-model pass survives only where multi-head is off or cannot run.
    let d = Config::default();
    assert!(!d.rt_im_train.repredicts_library_irt(true, true));
    let off = Config::from_json(r#"{"rt_im_train":{"multihead_calibration":0}}"#).unwrap();
    assert!(off.rt_im_train.repredicts_library_irt(true, true));
    assert!(
        !d.rt_im_train.repredicts_library_irt(true, false),
        "no interpreter: neither multi-head nor the re-prediction can run"
    );
}

#[test]
fn enabling_the_fine_tune_keeps_the_automatic_batch() {
    // docs/30 R1: turning the fine-tune on with its own defaults was rejected because
    // the documented automatic batch size is 0. Omitted, explicit zero and a positive
    // override are all valid; a zero epoch count is not.
    for ok in [
        r#"{"rt_im_train":{"finetune_deeplc":true}}"#,
        r#"{"rt_im_train":{"finetune_deeplc":true,"finetune_batch":0}}"#,
        r#"{"rt_im_train":{"finetune_deeplc":true,"finetune_batch":256}}"#,
    ] {
        let c = Config::from_json(ok).unwrap_or_else(|e| panic!("{ok} must be accepted: {e}"));
        assert!(c.rt_im_train.finetune_deeplc);
    }
    let e = Config::from_json(r#"{"rt_im_train":{"finetune_deeplc":true,"finetune_epochs":0}}"#)
        .unwrap_err()
        .to_string();
    assert!(e.contains("finetune_epochs"), "{e}");
}

#[test]
fn explicit_uncapped_seed_and_invalid_gate_are_distinguished() {
    let c = Config::from_json(r#"{"search_seed":{"top_n_peaks":0}}"#).unwrap();
    assert_eq!(c.search_seed.top_n_peaks, 0);

    assert!(Config::from_json(r#"{"extract":{"gate_min_score":-0.1}}"#).is_err());
    assert!(Config::from_json(r#"{"extract":{"gate_support_min":-0.1}}"#).is_err());
    assert!(Config::from_json(r#"{"extract":{"gate_support_min":1.4}}"#).is_ok());
    assert!(Config::from_json(r#"{"extract":{"gate_support_peaks":0}}"#).is_err());
    assert!(Config::from_json(r#"{"extract":{"gate_support_peaks":65}}"#).is_err());
    let k = Config::from_json(r#"{"extract":{"gate_support_peaks":5}}"#).unwrap();
    assert_eq!(k.extract.gate_support_peaks, 5);
    assert!(k.canonical_json().contains(r#""gate_support_peaks":5"#));
    assert!(!Config::default()
        .canonical_json()
        .contains("gate_support_peaks"));
    assert!(Config::from_json(r#"{"extract":{"gate_min_score":1.1}}"#).is_err());
}

#[test]
fn entrapment_ratio_must_be_positive() {
    // `(ratio * n_entrap + 1) / max(1, n_real)`: at ratio 0 this collapses to
    // 1/n_real, so above ~100 real targets every row passes at 1% with no null
    // contributing. A negative ratio makes q negative, which both
    // `count_targets_at_q` and `passes_quant_filter` accept as passing. That is the
    // failure mode of inverting the ratio, on the tool whose job is validating FDR.
    let mut cfg = Config::default();
    assert!(cfg.validate().is_ok(), "default must be valid");

    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        cfg.rescore.entrapment_ratio = bad;
        let err = cfg
            .validate()
            .expect_err(&format!("{bad} must be rejected"));
        assert!(
            format!("{err}").contains("entrapment_ratio"),
            "error should name the field: {err}"
        );
    }
    cfg.rescore.entrapment_ratio = 3.5;
    assert!(cfg.validate().is_ok());
}

#[test]
fn divisors_must_be_finite_and_positive() {
    // Each of these is divided by or used as a bin width. A zero divisor produces an
    // infinite or NaN bucket index, and `as i64` in Rust saturates rather than
    // trapping, so every row silently lands in one bucket: the stage stops
    // distinguishing anything and reports no error at all.
    let mut cfg = Config::default();
    assert!(cfg.validate().is_ok(), "default must be valid");

    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut c = Config::default();
        c.prescan.rt_bin_s = bad;
        let e = c
            .validate()
            .expect_err("prescan.rt_bin_s must reject {bad}");
        assert!(format!("{e}").contains("prescan.rt_bin_s"), "{e}");

        let mut c = Config::default();
        c.compete.apex_rt_tolerance_s = bad;
        let e = c
            .validate()
            .expect_err("compete.apex_rt_tolerance_s must reject");
        assert!(format!("{e}").contains("apex_rt_tolerance_s"), "{e}");

        let mut c = Config::default();
        c.search_seed.fragment_tol_ppm = bad;
        let e = c.validate().expect_err("fragment_tol_ppm must reject");
        assert!(format!("{e}").contains("fragment_tol_ppm"), "{e}");
    }

    // A legitimate change still passes.
    cfg.prescan.rt_bin_s = 10.0;
    cfg.compete.apex_rt_tolerance_s = 2.5;
    assert!(cfg.validate().is_ok());
}

#[test]
fn phase2_sensitivity_knobs_default_out_of_canonical_and_validate() {
    let d = Config::default();
    assert!(d.extract.emit_ms1_mass_error);
    assert!(d.features.dynamic_mass_tol);
    assert!(d.features.ms1_mass_error);
    let canon = d.canonical_json();
    assert!(canon.contains(r#""emit_ms1_mass_error":true"#), "{canon}");
    assert!(canon.contains(r#""dynamic_mass_tol":true"#), "{canon}");
    assert!(canon.contains(r#""ms1_mass_error":true"#), "{canon}");

    let err = Config::from_json(r#"{"extract":{"emit_ms1_mass_error":false}}"#)
        .expect_err("default ms1_mass_error=true requires emit_ms1_mass_error");
    assert!(format!("{err}").contains("emit_ms1_mass_error"), "{err}");

    let off = Config::from_json(
        r#"{"extract":{"emit_ms1_mass_error":false},"features":{"dynamic_mass_tol":false,"ms1_mass_error":false}}"#,
    )
    .unwrap();
    assert!(off.validate().is_ok());
    let c = off.canonical_json();
    assert!(c.contains(r#""emit_ms1_mass_error":false"#), "{c}");
    assert!(c.contains(r#""dynamic_mass_tol":false"#), "{c}");
    assert!(c.contains(r#""ms1_mass_error":false"#), "{c}");
}

#[test]
fn phase3_sensitivity_knobs_default_out_of_canonical_and_validate() {
    let d = Config::default();
    assert_eq!(
        d.mbr.second_pass_empirical_spectra,
        crate::config::EmpiricalSpectra::Off
    );
    let canon = d.canonical_json();
    assert!(
        canon.contains(r#""second_pass_empirical_spectra":"off""#),
        "second_pass_empirical_spectra missing from default canonical JSON: {canon}"
    );
    assert!(
        !canon.contains("second_pass_empirical_spectra_prior"),
        "second_pass_empirical_spectra_prior leaked into default canonical JSON: {canon}"
    );

    for bad in [
        r#"{"mbr":{"second_pass_empirical_spectra_prior":0.0}}"#,
        r#"{"mbr":{"second_pass_empirical_spectra_prior":-1.5}}"#,
    ] {
        let err = Config::from_json(bad).expect_err("prior <= 0 must be rejected");
        assert!(
            format!("{err}").contains("second_pass_empirical_spectra_prior"),
            "{err}"
        );
    }

    let shrink = Config::from_json(
        r#"{"mbr":{"second_pass_empirical_spectra":"shrink","second_pass_empirical_spectra_prior":2.5}}"#,
    )
    .unwrap();
    assert_eq!(
        shrink.mbr.second_pass_empirical_spectra,
        crate::config::EmpiricalSpectra::Shrink
    );
    let c = shrink.canonical_json();
    assert!(
        c.contains(r#""second_pass_empirical_spectra":"shrink""#),
        "{c}"
    );
    assert!(
        c.contains(r#""second_pass_empirical_spectra_prior":2.5"#),
        "{c}"
    );

    let rep = Config::from_json(r#"{"mbr":{"second_pass_empirical_spectra":"replace"}}"#).unwrap();
    assert_eq!(
        rep.mbr.second_pass_empirical_spectra,
        crate::config::EmpiricalSpectra::Replace
    );
}

#[test]
fn phase4_sensitivity_knobs_default_out_of_canonical_and_validate() {
    let d = Config::default();
    assert_eq!(d.extract.gate_min_score_peaks, 3);
    assert!(!d.extract.ms1_rescue);
    let canon = d.canonical_json();
    assert!(
        canon.contains(r#""gate_min_score_peaks":3"#),
        "gate_min_score_peaks missing from default canonical JSON: {canon}"
    );
    for bad in [
        r#"{"extract":{"gate_min_score_peaks":0}}"#,
        r#"{"extract":{"gate_min_score_peaks":65}}"#,
    ] {
        let err = Config::from_json(bad).expect_err("gate_min_score_peaks out of 1..=64 must fail");
        assert!(format!("{err}").contains("gate_min_score_peaks"), "{err}");
    }
    let ok1 = Config::from_json(r#"{"extract":{"gate_min_score_peaks":1}}"#).unwrap();
    assert_eq!(ok1.extract.gate_min_score_peaks, 1);
    assert!(
        ok1.canonical_json().contains(r#""gate_min_score_peaks":1"#),
        "{}",
        ok1.canonical_json()
    );
    let ok4 = Config::from_json(r#"{"extract":{"gate_min_score_peaks":4}}"#).unwrap();
    assert_eq!(ok4.extract.gate_min_score_peaks, 4);
    assert!(
        ok4.canonical_json().contains(r#""gate_min_score_peaks":4"#),
        "{}",
        ok4.canonical_json()
    );
}

#[test]
fn phase5_context_feature_knobs_default_on_and_round_trip() {
    let d = Config::default();
    assert!(d.rescore.context_cross_charge);
    assert!(d.rescore.context_cross_mod);
    assert!(d.rescore.context_local_crowding);
    assert!(!d.rescore.context_cross_run);
    assert!(d.rescore.any_context_features());
    let canon = d.canonical_json();
    for key in [
        r#""context_cross_charge":true"#,
        r#""context_cross_mod":true"#,
        r#""context_local_crowding":true"#,
        r#""context_cross_run":false"#,
    ] {
        assert!(
            canon.contains(key),
            "missing {key} in default canonical JSON: {canon}"
        );
    }

    let on = Config::from_json(r#"{"rescore":{"context_cross_run":true}}"#).unwrap();
    assert!(on.rescore.context_cross_run);
    assert!(on.canonical_json().contains(r#""context_cross_run":true"#));

    let off = Config::from_json(
        r#"{"rescore":{"context_cross_charge":false,"context_cross_mod":false,"context_local_crowding":false,"context_cross_run":false}}"#,
    )
    .unwrap();
    assert!(!off.rescore.any_context_features());
    let c = off.canonical_json();
    for key in [
        r#""context_cross_charge":false"#,
        r#""context_cross_mod":false"#,
        r#""context_local_crowding":false"#,
        r#""context_cross_run":false"#,
    ] {
        assert!(c.contains(key), "missing {key} in canonical JSON: {c}");
    }
}

#[test]
fn second_pass_empirical_rt_defaults_and_validation() {
    let d = Config::default();
    assert!(d.mbr.second_pass_empirical_rt);
    assert_eq!(d.mbr.second_pass_rt_window_min_s, 6.0);
    assert_eq!(d.mbr.second_pass_apex_rt_prior_sigma, 2.0);
    assert_eq!(d.mbr.second_pass_apex_count_tol, Some(3));
    let canon = d.canonical_json();
    assert!(
        canon.contains(r#""second_pass_empirical_rt":true"#),
        "second_pass_empirical_rt missing from default canonical JSON: {canon}"
    );
    for omitted in [
        "second_pass_rt_window_min_s",
        "second_pass_apex_rt_prior_sigma",
        "second_pass_apex_count_tol",
    ] {
        assert!(
            !canon.contains(omitted),
            "{omitted} leaked into default canonical JSON: {canon}"
        );
    }

    for bad in [
        r#"{"mbr":{"second_pass_rt_window_min_s":0.0}}"#,
        r#"{"mbr":{"second_pass_rt_window_min_s":-2.0}}"#,
        r#"{"mbr":{"second_pass_apex_rt_prior_sigma":-0.5}}"#,
    ] {
        assert!(
            Config::from_json(bad).is_err(),
            "invalid second_pass_empirical_rt config must fail: {bad}"
        );
    }

    let custom = Config::from_json(
        r#"{"mbr":{"second_pass_empirical_rt":false,"second_pass_rt_window_min_s":4.0,"second_pass_apex_rt_prior_sigma":0.0,"second_pass_apex_count_tol":null}}"#,
    )
    .unwrap();
    assert!(!custom.mbr.second_pass_empirical_rt);
    assert_eq!(custom.mbr.second_pass_rt_window_min_s, 4.0);
    assert_eq!(custom.mbr.second_pass_apex_rt_prior_sigma, 0.0);
    assert_eq!(custom.mbr.second_pass_apex_count_tol, None);
    let c = custom.canonical_json();
    assert!(c.contains(r#""second_pass_empirical_rt":false"#), "{c}");
    assert!(c.contains(r#""second_pass_rt_window_min_s":4.0"#), "{c}");
    assert!(
        c.contains(r#""second_pass_apex_rt_prior_sigma":0.0"#),
        "{c}"
    );
    assert!(c.contains(r#""second_pass_apex_count_tol":null"#), "{c}");
}

#[test]
fn window_groups_parses_auto_and_integers_backwards_compat() {
    let d = Config::default();
    assert_eq!(d.groups.window_groups, 1);

    for (json, want) in [
        (r#"{"groups":{"window_groups":"auto"}}"#, WINDOW_GROUPS_AUTO),
        (
            r#"{"groups":{"window_groups":" AUTO "}}"#,
            WINDOW_GROUPS_AUTO,
        ),
        (r#"{"groups":{"window_groups":0}}"#, WINDOW_GROUPS_AUTO),
        (r#"{"groups":{"window_groups":1}}"#, 1),
        (r#"{"groups":{"window_groups":4}}"#, 4),
        (r#"{"groups":{"window_groups":16}}"#, 16),
    ] {
        let c = Config::from_json(json).unwrap_or_else(|e| panic!("{json}: {e}"));
        assert_eq!(c.groups.window_groups, want, "{json}");
    }
    for bad in [
        r#"{"groups":{"window_groups":"many"}}"#,
        r#"{"groups":{"window_groups":-1}}"#,
    ] {
        assert!(Config::from_json(bad).is_err(), "{bad} must be rejected");
    }

    // auto_window_groups_count threshold and scaling.
    assert_eq!(Config::auto_window_groups_count(0, Some(16_000_000_000)), 1);
    assert_eq!(
        Config::auto_window_groups_count(30_000_000, Some(16_000_000_000)),
        1
    );
    assert_eq!(Config::auto_window_groups_count(30_000_000, None), 1);
    // 40M with 200 GB available: budget = 130 GB, unbanded = 84 GB -> 1.
    assert_eq!(
        Config::auto_window_groups_count(40_000_000, Some(200_000_000_000)),
        1
    );
    // 40M with 64 GB available: budget = 41.6 GB, unbanded = 84 GB -> ceil(80 / 37.6) = 3.
    assert_eq!(
        Config::auto_window_groups_count(40_000_000, Some(64_000_000_000)),
        3
    );
    // Without memory reading: (n / 15M).max(2).min(64).
    assert_eq!(Config::auto_window_groups_count(40_000_000, None), 2);
    assert_eq!(Config::auto_window_groups_count(60_000_000, None), 4);
    assert_eq!(Config::auto_window_groups_count(2_000_000_000, None), 64);

    // window_groups_auto_blocked_reason.
    let base = Config::default();
    assert_eq!(base.window_groups_auto_blocked_reason(false, false), None);
    assert!(base
        .window_groups_auto_blocked_reason(true, false)
        .is_some());
    assert!(base
        .window_groups_auto_blocked_reason(false, true)
        .is_some());

    let mut c = Config::default();
    c.rt_im_train.q1_calibrate = ZtSwitch::On;
    assert!(c.window_groups_auto_blocked_reason(false, false).is_some());

    let mut c = Config::default();
    c.retrace.enabled = true;
    assert!(c.window_groups_auto_blocked_reason(false, false).is_some());

    let mut c = Config::default();
    c.prescreen.enabled = true;
    assert!(c.window_groups_auto_blocked_reason(false, false).is_some());

    let mut c = Config::default();
    c.rt_im_train.finetune_deeplc = true;
    assert!(c.window_groups_auto_blocked_reason(false, false).is_some());

    let mut c = Config::default();
    c.rt_im_train.multihead_anchors = MultiheadAnchors::Search;
    assert!(c.window_groups_auto_blocked_reason(false, false).is_some());

    let mut c = Config::default();
    c.search_seed.rt_prior = SeedRtPrior::Soft;
    assert!(c.window_groups_auto_blocked_reason(false, false).is_some());

    let c = Config::from_json(r#"{"quant":{"fragment_selection":"pattern_fit"}}"#).unwrap();
    assert!(c.window_groups_auto_blocked_reason(false, false).is_some());

    let c = Config::from_json(r#"{"quant":{"fragment_selection":"cross_run"}}"#).unwrap();
    assert!(c.window_groups_auto_blocked_reason(false, false).is_some());

    let c =
        Config::from_json(r#"{"quant":{"baseline_subtract":true,"baseline_source":"experiment"}}"#)
            .unwrap();
    assert!(c.window_groups_auto_blocked_reason(false, false).is_some());

    let mut c = Config::default();
    c.quant.fixed_scan_halfwidth_scale = 1.5;
    assert!(c.window_groups_auto_blocked_reason(false, false).is_some());
}

#[test]
fn mbr_explicit_gate_min_score_and_diapasef_profile() {
    let omitted = Config::from_json("{}").unwrap();
    assert!(!omitted.mbr.explicit_gate_min_score);
    assert_eq!(omitted.mbr.second_pass_gate_min_score, Some(0.0));
    assert_eq!(omitted.mbr.second_pass_gate_support_min, None);

    let explicit = Config::from_json(r#"{"mbr":{"second_pass_gate_min_score":0.0}}"#).unwrap();
    assert!(explicit.mbr.explicit_gate_min_score);
    assert_eq!(explicit.mbr.second_pass_gate_min_score, Some(0.0));

    let mut p = Config::default();
    p.apply_profile("diapasef").unwrap();
    assert_eq!(p.features.set, FeatureSet::Extended);
    assert_eq!(p.extract.apex_count_window, 0);
    assert_eq!(p.extract.apex_rt_prior_s, 120.0);
    assert_eq!(p.extract.im_gate, ImGate::Auto);
    assert_eq!(p.features.im_features, ImFeatures::Auto);
    assert_eq!(p.predict_frag.im_predictor, ImPredictorKind::Auto);
    assert!(!p.convert.tdf_ms1_denoise);

    let err = p.apply_profile("unknown").unwrap_err().to_string();
    assert!(err.contains("dia, diapasef"), "{err}");
}
