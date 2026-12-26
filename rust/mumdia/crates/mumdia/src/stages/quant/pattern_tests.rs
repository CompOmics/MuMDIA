use super::*;
use mumdia_io::table::Table;

const N_AX: usize = 41;
const LOAD: [u32; 3] = [10, 13, 8];
const PRED: [f32; 8] = [1.0, 0.9, 0.75, 0.6, 0.5, 0.4, 0.3, 0.2];
const SHAPE: [u32; 5] = [100, 80, 45, 18, 5];
/// Candidate, scored apex (s after 100), true peak centre sample, runs.
const CANDS: [(u32, f64, usize, &[usize]); 5] = [
    (10, 40.4, 21, &[0, 1, 2]),
    (20, 42.6, 20, &[0, 1, 2]),
    (30, 37.0, 17, &[0, 1, 2]),
    (40, 4.0, 3, &[0, 1]),
    (50, 40.0, 22, &[0, 1, 2]),
];
/// Rows in the prototype's order (run, candidate) and its quantities.
const ROWS: [(usize, u32); 14] = [
    (0, 10),
    (0, 20),
    (0, 30),
    (0, 40),
    (0, 50),
    (1, 10),
    (1, 20),
    (1, 30),
    (1, 40),
    (1, 50),
    (2, 10),
    (2, 20),
    (2, 30),
    (2, 50),
];
const SHIFT: [i32; 14] = [1, -1, -1, 1, 2, 1, -1, -1, 1, 2, 1, -1, -1, 2];
const PHI: f64 = 1086.2949789094118;
const C2LF: [f64; 14] = [
    2176439.511155518,
    1918827.7322570656,
    2229985.840905741,
    2229870.2932967627,
    2207956.746202196,
    2828481.106597113,
    3061610.558979903,
    2897708.2852936042,
    2897817.035984432,
    2869173.6072411966,
    1741889.772020552,
    1784644.9652987204,
    1829281.3609975758,
    1767275.146723051,
];
const C3LF: [f64; 14] = [
    2181085.8642959613,
    1928275.2910171072,
    2234337.7293155785,
    2234189.745382729,
    2212903.047428864,
    2833284.6570830373,
    3063353.545530188,
    2902180.3557383097,
    2902331.4362048097,
    2874353.5742547913,
    1746360.528597745,
    1788882.2884330838,
    1839073.5689466763,
    1772128.7948398113,
];
const D1_PRED3: [f64; 14] = [
    1952160.0, 1952100.0, 1952300.0, 1952280.0, 1952150.0, 2537270.0, 2787320.0, 2537190.0,
    2537280.0, 2537370.0, 1562170.0, 1562220.0, 1562200.0, 1562160.0,
];
const D1_OBS3: [f64; 14] = [
    1952160.0, 1952100.0, 1952300.0, 1952280.0, 1952150.0, 2537270.0, 2787320.0, 2537190.0,
    2537280.0, 2537370.0, 1562170.0, 1562220.0, 1596240.0, 1562160.0,
];
const DEF_OBS3: [f64; 14] = [
    1846070.0, 1846300.0, 1846280.0, 1785080.0, 1528300.0, 2399600.0, 2699390.0, 2399480.0,
    2319905.0, 1985990.0, 1477280.0, 1477400.0, 1522510.0, 1223000.0,
];

fn path(name: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!("mumdia_quant_pattern_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!("{n}_{name}"))
        .to_string_lossy()
        .into_owned()
}

fn pred_of(c: u32) -> [f32; 8] {
    let mut p = PRED;
    p.rotate_right(((c / 10) % 8) as usize);
    p
}

fn observed(c: u32, r: usize, f: usize) -> bool {
    !((c == 10 && f == 7) || (c == 20 && f == 5 && r == 0) || (c == 50 && f == 0))
}

fn intensity(c: u32, r: usize, f: usize, centre: usize) -> Vec<f32> {
    let p = (pred_of(c)[f] as f64 * 100.0).round() as u32;
    (0..N_AX)
        .map(|t| {
            let d = t.abs_diff(centre);
            let h = SHAPE.get(d).copied().unwrap_or(0);
            let mut v = LOAD[r] * p * h;
            v += ((r as u32 * 7 + f as u32 * 13 + t as u32 * 3 + c) % 11) * 10;
            if c == 20 && f == 2 && r == 1 && (centre + 1..=centre + 3).contains(&t) {
                v += 50000;
            }
            if c == 30 && f == 0 && r == 2 {
                v += 20000;
            }
            v as f32
        })
        .collect()
}

/// One run's scored and chromatogram tables.
fn run_tables(r: usize) -> (String, String) {
    run_tables_floor(r, 0)
}

/// One run's scored and chromatogram tables, every sample of every trace raised by
/// `floor` (an additive background with no exact zeros left).
fn run_tables_floor(r: usize, floor: u32) -> (String, String) {
    let scored = path(&format!("scored{r}.parquet"));
    let chrom = path(&format!("chrom{r}.parquet"));
    let here: Vec<&(u32, f64, usize, &[usize])> =
        CANDS.iter().filter(|c| c.3.contains(&r)).collect();
    let n = here.len();
    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), here.iter().map(|c| c.0).collect()),
            Col::U32("base_peptide_id".into(), here.iter().map(|c| c.0).collect()),
            Col::Str(
                "peptidoform".into(),
                here.iter().map(|c| format!("P{}", c.0)).collect(),
            ),
            Col::I32("charge".into(), vec![2; n]),
            Col::Str("label".into(), vec!["target".into(); n]),
            Col::Str("protein_group".into(), vec!["PG".into(); n]),
            Col::F64("peptide_q_value".into(), vec![0.0; n]),
            Col::F64("apex_rt".into(), here.iter().map(|c| 100.0 + c.1).collect()),
        ],
    )
    .unwrap();
    let axis: Vec<f32> = (0..N_AX).map(|t| (100.0 + 2.0 * t as f64) as f32).collect();
    let (mut cid, mut name, mut rt, mut it, mut pr) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for c in &here {
        for f in 0..8 {
            cid.push(c.0);
            name.push(format!("f{f}"));
            pr.push(pred_of(c.0)[f]);
            if observed(c.0, r, f) {
                rt.push(axis.clone());
                let mut v = intensity(c.0, r, f, c.2);
                v.iter_mut().for_each(|x| *x += floor as f32);
                it.push(v);
            } else {
                rt.push(Vec::new());
                it.push(Vec::new());
            }
        }
    }
    write_table(
        &chrom,
        vec![
            Col::U32("candidate_id".into(), cid),
            Col::Str("frag_name".into(), name),
            Col::ListF32("rt".into(), rt),
            Col::ListF32("intensity".into(), it),
            Col::F32("predicted_intensity".into(), pr),
        ],
    )
    .unwrap();
    (scored, chrom)
}

/// Quantify run `r` and return its peptide table, with the fragment table when given.
fn quantify(
    r: usize,
    tables: &(String, String),
    cfg: &QuantConfig,
    fit: Option<&CrossRunFit>,
    fragment: Option<&str>,
) -> String {
    let pep = path(&format!("pep{r}.parquet"));
    let prot = path(&format!("prot{r}.parquet"));
    run(QuantParams {
        psms_scored: &tables.0,
        chromatograms: &[ChromTable::whole(&tables.1)],
        out_peptide: Some(&pep),
        out_protein: Some(&prot),
        out_fragment: fragment,
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg,
        config_hash: "test",
        cross_run: fit,
        export_cross_run: fragment.is_some(),
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();
    pep
}

fn quantities(peps: &[String]) -> BTreeMap<(usize, u32), Option<f64>> {
    let mut m = BTreeMap::new();
    for (r, p) in peps.iter().enumerate() {
        let t = Table::read(p).unwrap();
        for (c, q) in t
            .u32("candidate_id")
            .unwrap()
            .into_iter()
            .zip(t.opt_f64("quantity").unwrap())
        {
            m.insert((r, c), q);
        }
    }
    m
}

fn assert_close(got: &BTreeMap<(usize, u32), Option<f64>>, want: &[f64; 14], tol: f64) {
    for (k, &w) in ROWS.iter().zip(want) {
        let g = got[k].unwrap_or_else(|| panic!("{k:?} not quantified"));
        assert!(
            ((g - w) / w).abs() <= tol,
            "{k:?}: {g} against the prototype's {w}"
        );
    }
}

/// The experiment under the cross-run step: pass 1 with the export, the fit, pass 2.
fn cross_run_experiment(cfg: &QuantConfig) -> (CrossRunFit, Vec<String>) {
    let tables: Vec<(String, String)> = (0..3).map(run_tables).collect();
    let frags: Vec<String> = (0..3).map(|r| path(&format!("frag{r}.parquet"))).collect();
    for (r, t) in tables.iter().enumerate() {
        quantify(r, t, cfg, None, Some(&frags[r]));
    }
    let rep: serde_json::Value =
        mumdia_io::json::read_json(&format!("{}.report.json", frags[0])).unwrap();
    assert_eq!(
        rep["schema_version"], 6,
        "the pattern export is fragment_quant v6"
    );
    let fit = fit_cross_run(&frags, cfg).unwrap();
    let peps = tables
        .iter()
        .enumerate()
        .map(|(r, t)| quantify(r, t, cfg, Some(&fit), None))
        .collect();
    (fit, peps)
}

/// The decision of `baseline_subtract = "auto"`: the median of the known shares against
/// the threshold, and no background without any share.
#[test]
fn the_auto_background_decides_on_the_median_zero_share() {
    let a = BaselineAuto::decide(vec![Some(0.93), Some(0.86), None, Some(0.9)], 0.7);
    assert_eq!(a.median, Some(0.9));
    assert!(!a.applied);
    let a = BaselineAuto::decide(vec![Some(0.46), Some(0.5)], 0.7);
    assert_eq!(a.median, Some(0.48));
    assert!(a.applied);
    let a = BaselineAuto::decide(vec![None, None], 0.7);
    assert_eq!(a.median, None);
    assert!(!a.applied);
    assert_eq!(a.to_json()["run_flank_zero_shares"], json!([null, null]));
    assert_eq!(
        flank_zero_counts(&[0.0, 1.0, 5.0, 5.0, 0.0, f32::NAN], 2, 4, 2),
        (2, 3)
    );
}

/// Under the pattern rule the experiment background is subtracted from every sample the
/// rule reads, so a run whose traces carry a constant floor of exactly that level is
/// quantified as the run without it, and `"auto"` turns the background on for traces
/// without exact zeros and records the decision.
#[test]
fn the_experiment_background_is_subtracted_before_the_pattern_fit() {
    let cfg = QuantConfig {
        fragment_selection: FragmentSelection::PatternFit,
        window_centre: WindowCentre::Profile,
        ..QuantConfig::previous_defaults()
    };
    let (fit, peps) = cross_run_experiment(&cfg);
    let want = quantities(&peps);
    // The same experiment with a floor of 1,000 on every sample and that floor as the
    // experiment level of every (candidate, fragment).
    const FLOOR: u32 = 1000;
    let floored: Vec<(String, String)> = (0..3).map(|r| run_tables_floor(r, FLOOR)).collect();
    let mut bg_map: BTreeMap<u32, BTreeMap<String, f64>> = BTreeMap::new();
    for c in CANDS {
        for f in 0..8 {
            bg_map
                .entry(c.0)
                .or_default()
                .insert(format!("f{f}"), FLOOR as f64);
        }
    }
    let bg = FragmentLevels::from_nested(bg_map);
    let with_bg = CrossRunFit {
        background: Some(bg),
        pattern: fit.pattern.clone(),
        ..Default::default()
    };
    let got: Vec<String> = floored
        .iter()
        .enumerate()
        .map(|(r, t)| quantify(r, t, &cfg, Some(&with_bg), None))
        .collect();
    assert_eq!(quantities(&got), want);
    // Without the background the floor moves the quantities.
    let raw: Vec<String> = floored
        .iter()
        .enumerate()
        .map(|(r, t)| quantify(r, t, &cfg, Some(&fit), None))
        .collect();
    assert_ne!(quantities(&raw), want);

    // `"auto"`: the floored traces hold no exact zero, the plain ones some.
    let auto = QuantConfig {
        baseline_subtract: mumdia_core::config::BaselineSubtract::Auto,
        ..cfg.clone()
    };
    let export = |tables: &[(String, String)], tag: &str| -> Vec<String> {
        tables
            .iter()
            .enumerate()
            .map(|(r, t)| {
                let f = path(&format!("{tag}{r}.parquet"));
                quantify(r, t, &auto, None, Some(&f));
                f
            })
            .collect()
    };
    let plain = export(&(0..3).map(run_tables).collect::<Vec<_>>(), "zplain");
    let fl = export(&floored, "zfloor");
    assert_eq!(flank_zero_share_of(&fl[0]), Some(0.0));
    assert!(flank_zero_share_of(&plain[0]).unwrap() > 0.0);
    // A threshold no share is below keeps it off.
    let strict = QuantConfig {
        baseline_auto_zero_share: 0.0,
        ..auto.clone()
    };
    let off = fit_cross_run(&plain, &strict).unwrap();
    assert!(!off.baseline_auto.as_ref().unwrap().applied);
    assert!(off.background.is_none());
    let on = fit_cross_run(&fl, &auto).unwrap();
    assert!(on.baseline_auto.as_ref().unwrap().applied);
    assert!(on.background.is_some());
    // The previous default rule never decides.
    let prev = fit_cross_run(&fl, &QuantConfig::previous_defaults()).unwrap();
    assert!(prev.baseline_auto.is_none() && prev.background.is_none());
    // The pass that applies the decision records it with its own share.
    let pep = quantify(0, &floored[0], &auto, Some(&on), None);
    let rep: serde_json::Value = mumdia_io::json::read_json(&format!("{pep}.report.json")).unwrap();
    assert_eq!(rep["params"]["baseline_auto"]["applied"], true);
    assert_eq!(rep["params"]["flank_zero_share"], 0.0);
    assert_eq!(rep["params"]["baseline_subtract"], "auto");
}

#[test]
fn pattern_fit_with_the_profile_window_reproduces_the_prototype() {
    let cfg = QuantConfig {
        fragment_selection: FragmentSelection::PatternFit,
        window_centre: WindowCentre::Profile,
        ..QuantConfig::previous_defaults()
    };
    let (fit, peps) = cross_run_experiment(&cfg);
    let pf = fit
        .pattern
        .as_ref()
        .expect("phi is estimable on three runs");
    assert!(
        ((pf.phi - PHI) / PHI).abs() < 1e-12,
        "phi {} against {PHI}",
        pf.phi
    );
    assert_eq!(pf.dt, 2.0);
    // Candidate 10's f7 has no trace in any run; candidate 20's f5 has one in runs 1-2.
    assert!(!pf.observed.contains(10, "f7"));
    assert!(pf.observed.contains(20, "f5"));
    assert_close(&quantities(&peps), &C2LF, 1e-9);
    let rep: serde_json::Value =
        mumdia_io::json::read_json(&format!("{}.report.json", peps[0])).unwrap();
    assert_eq!(rep["params"]["window_centre"], "Profile");
    assert_eq!(rep["params"]["candidates_pattern"], 5);
    assert!(rep["params"]["fragment_selection_fallback"].is_null());
}

#[test]
fn pattern_profile_with_the_profile_window_reproduces_the_prototype() {
    let cfg = QuantConfig {
        fragment_selection: FragmentSelection::PatternProfile,
        window_centre: WindowCentre::Profile,
        ..QuantConfig::previous_defaults()
    };
    let (_, peps) = cross_run_experiment(&cfg);
    assert_close(&quantities(&peps), &C3LF, 1e-9);
}

/// The window centre alone is per run: no cross-run step, and the top-N rules on the
/// moved window are the prototype's to the last bit.
#[test]
fn the_profile_window_moves_the_top_n_rules_as_the_prototype_does() {
    let tables: Vec<(String, String)> = (0..3).map(run_tables).collect();
    for (sel, centre, want) in [
        (
            FragmentSelection::Predicted,
            WindowCentre::Profile,
            &D1_PRED3,
        ),
        (
            FragmentSelection::ObservedArea,
            WindowCentre::Profile,
            &D1_OBS3,
        ),
        (
            FragmentSelection::ObservedArea,
            WindowCentre::Apex,
            &DEF_OBS3,
        ),
    ] {
        let cfg = QuantConfig {
            fragment_selection: sel,
            window_centre: centre,
            ..QuantConfig::previous_defaults()
        };
        let peps: Vec<String> = tables
            .iter()
            .enumerate()
            .map(|(r, t)| quantify(r, t, &cfg, None, None))
            .collect();
        assert_close(&quantities(&peps), want, 0.0);
    }
    // The shift the prototype found moves the reported bounds by as many samples.
    let cfg = QuantConfig {
        window_centre: WindowCentre::Profile,
        ..QuantConfig::previous_defaults()
    };
    for (r, tr) in tables.iter().enumerate() {
        let pep = quantify(r, tr, &cfg, None, None);
        let t = Table::read(&pep).unwrap();
        let base = quantify(r, tr, &QuantConfig::previous_defaults(), None, None);
        let b = Table::read(&base).unwrap();
        let (lo, blo) = (
            t.opt_f64("integration_lo_rt").unwrap(),
            b.opt_f64("integration_lo_rt").unwrap(),
        );
        let apex = t.opt_f64("integration_apex_rt").unwrap();
        assert_eq!(apex, b.opt_f64("integration_apex_rt").unwrap());
        for (k, c) in t.u32("candidate_id").unwrap().iter().enumerate() {
            let i = ROWS.iter().position(|x| *x == (r, *c)).unwrap();
            let moved = (lo[k].unwrap() - blo[k].unwrap()) / 2.0;
            // Candidate 40 sits at the start of its trace, where the window is clipped.
            if *c != 40 {
                assert_eq!(moved, SHIFT[i] as f64, "run {r} candidate {c}");
            }
        }
    }
}

/// Without the cross-run step the pattern rules are `predicted`, and say so.
#[test]
fn the_pattern_rules_fall_back_to_predicted_without_the_fit() {
    let tables: Vec<(String, String)> = (0..3).map(run_tables).collect();
    let pred = QuantConfig {
        fragment_selection: FragmentSelection::Predicted,
        window_centre: WindowCentre::Profile,
        ..QuantConfig::previous_defaults()
    };
    let pat = QuantConfig {
        fragment_selection: FragmentSelection::PatternFit,
        ..pred.clone()
    };
    let a = quantify(0, &tables[0], &pred, None, None);
    let b = quantify(0, &tables[0], &pat, None, None);
    assert_eq!(
        Table::read(&a).unwrap().opt_f64("quantity").unwrap(),
        Table::read(&b).unwrap().opt_f64("quantity").unwrap()
    );
    let rep: serde_json::Value = mumdia_io::json::read_json(&format!("{b}.report.json")).unwrap();
    assert_eq!(rep["params"]["fragment_selection_fallback"], "Predicted");
    // Two runs cannot estimate phi: the fit has no pattern and pass 2 falls back too.
    let frags: Vec<String> = (0..2).map(|r| path(&format!("two{r}.parquet"))).collect();
    for r in 0..2 {
        quantify(r, &tables[r], &pat, None, Some(&frags[r]));
    }
    let fit = fit_cross_run(&frags, &pat).unwrap();
    assert!(fit.pattern.is_none());
    let c = quantify(0, &tables[0], &pat, Some(&fit), None);
    assert_eq!(
        Table::read(&a).unwrap().opt_f64("quantity").unwrap(),
        Table::read(&c).unwrap().opt_f64("quantity").unwrap()
    );
}

/// Under a pattern rule the account selects the fragments the fit used
/// (`n_fragments_used` of them), ranks them by library intensity and gives no weight,
/// since the quantity is a fit and not a sum of areas; the other outputs do not change.
#[test]
fn the_fragment_account_of_a_pattern_rule_names_the_fitted_fragments() {
    let cfg = QuantConfig {
        fragment_selection: FragmentSelection::PatternFit,
        window_centre: WindowCentre::Profile,
        ..QuantConfig::previous_defaults()
    };
    let (fit, peps) = cross_run_experiment(&cfg);
    let tables = run_tables(0);
    let acc = path("acc_pattern.parquet");
    let pep = path("acc_pattern_pep.parquet");
    let prot = path("acc_pattern_prot.parquet");
    run(QuantParams {
        psms_scored: &tables.0,
        chromatograms: &[ChromTable::whole(&tables.1)],
        out_peptide: Some(&pep),
        out_protein: Some(&prot),
        out_fragment: None,
        out_peak_bounds: None,
        out_quant_fragments: Some(&acc),
        cfg: &cfg,
        config_hash: "test",
        cross_run: Some(&fit),
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();
    assert_eq!(
        std::fs::read(&pep).unwrap(),
        std::fs::read(&peps[0]).unwrap()
    );
    let t = Table::read(&acc).unwrap();
    let cid = t.u32("candidate_id").unwrap();
    assert!(cid.windows(2).all(|w| w[0] <= w[1]), "sorted by candidate");
    let sel = t.bool("selected").unwrap();
    let name = t.str("fragment_name").unwrap();
    assert!(t.str("rule").unwrap().iter().all(|r| r == "pattern_fit"));
    assert!(t.f64("weight").unwrap().iter().all(|w| w.is_nan()));
    let q = Table::read(&pep).unwrap();
    for (c, used) in q
        .u32("candidate_id")
        .unwrap()
        .into_iter()
        .zip(q.i32("n_fragments_used").unwrap())
    {
        let n = (0..cid.len()).filter(|&i| cid[i] == c && sel[i]).count();
        assert_eq!(n as i32, used, "candidate {c}");
    }
    // Candidate 10's f7 was never observed, so the fit cannot use it.
    assert!(!(0..cid.len()).any(|i| cid[i] == 10 && name[i] == "f7" && sel[i]));
}

/// `quant.quant_confidence` writes `peptide_quant` v5 with values in `(0, 1]`, leaves every
/// quantity bit-identical to `quant_confidence = false`, applies the Bayesian MBR gate via
/// `confidence_first_pass_ids` without adding `first_pass_id`, and passes through
/// `quant_norm`.
#[test]
fn quant_confidence_writes_v5_leaves_quantities_identical_and_gates_mbr() {
    let cfg_on = QuantConfig {
        fragment_selection: FragmentSelection::PatternFit,
        window_centre: WindowCentre::Profile,
        pattern_source: mumdia_core::config::PatternSource::Extracted,
        quant_confidence: true,
        ..QuantConfig::default()
    };
    let cfg_off = QuantConfig {
        quant_confidence: false,
        ..cfg_on.clone()
    };
    let (fit_on, peps_on) = cross_run_experiment(&cfg_on);
    let (_fit_off, peps_off) = cross_run_experiment(&cfg_off);

    // Quantities must be bit-for-bit identical whether quant_confidence is on or off.
    assert_eq!(quantities(&peps_on), quantities(&peps_off));

    // v5 with `quant_confidence` when on; v2 without it when off.
    let rep_on: serde_json::Value =
        mumdia_io::json::read_json(&format!("{}.report.json", peps_on[0])).unwrap();
    let rep_off: serde_json::Value =
        mumdia_io::json::read_json(&format!("{}.report.json", peps_off[0])).unwrap();
    assert_eq!(rep_on["schema_version"], 5);
    assert_eq!(rep_on["params"]["quant_confidence"], true);
    assert!(rep_on["stats"]["quant_confidence_median"]
        .as_f64()
        .is_some_and(|v| v > 0.0 && v <= 1.0));
    assert_eq!(rep_off["schema_version"], 2);
    assert!(rep_off["params"]["quant_confidence"].is_null());

    let t_on = Table::read(&peps_on[0]).unwrap();
    let t_off = Table::read(&peps_off[0]).unwrap();
    assert!(t_off.opt_f64(QUANT_CONFIDENCE).is_err());
    let cids = t_on.u32("candidate_id").unwrap();
    let q_on = t_on.opt_f64("quantity").unwrap();
    let c_on = t_on.opt_f64(QUANT_CONFIDENCE).unwrap();
    for (q, c) in q_on.iter().zip(&c_on) {
        if q.is_some() {
            let v = c.expect("quantified row has confidence");
            assert!(v.is_finite() && v > 0.0 && v <= 1.0, "{v}");
        } else {
            assert!(c.is_none());
        }
    }

    // `confidence_first_pass_ids` gates non-first-pass candidates by `c^1.60` without
    // adding `first_pass_id` to `peptide_quant`.
    let tables0 = run_tables(0);
    let pep_mbr = path("conf_mbr_pep.parquet");
    let prot_mbr = path("conf_mbr_prot.parquet");
    let fp_set: std::collections::BTreeSet<u32> = [cids[0]].into_iter().collect();
    run(QuantParams {
        psms_scored: &tables0.0,
        chromatograms: &[ChromTable::whole(&tables0.1)],
        out_peptide: Some(&pep_mbr),
        out_protein: Some(&prot_mbr),
        out_fragment: None,
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg: &cfg_on,
        config_hash: "test",
        cross_run: Some(&fit_on),
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: Some(&fp_set),
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();
    let t_mbr = Table::read(&pep_mbr).unwrap();
    assert!(
        t_mbr.bool(FIRST_PASS_ID).is_err(),
        "confidence_first_pass_ids must not add first_pass_id"
    );
    let c_mbr = t_mbr.opt_f64(QUANT_CONFIDENCE).unwrap();
    for (i, &cid) in cids.iter().enumerate() {
        let base = c_on[i].unwrap();
        let got = c_mbr[i].unwrap();
        if fp_set.contains(&cid) {
            assert!(
                (got - base).abs() < 1e-12,
                "first-pass kept: {got} vs {base}"
            );
        } else {
            let want = base.powf(quant_pattern::MBR_CONFIDENCE_GAMMA);
            assert!(
                (got - want).abs() < 1e-12,
                "MBR gated: {got} vs {want} (base {base})"
            );
        }
    }

    // `quant_norm` copies `quant_confidence` verbatim to `peptide_quant_normalised` v2.
    let norm_outs: Vec<String> = (0..3)
        .map(|r| path(&format!("conf_norm_{r}.parquet")))
        .collect();
    let shifts_out = path("conf_shifts.parquet");
    let nw = crate::stages::quant_norm::run(crate::stages::quant_norm::NormaliseParams {
        inputs: &peps_on,
        outputs: &norm_outs,
        shifts_out: &shifts_out,
        cfg: &cfg_on,
        config_hash: "test",
    })
    .unwrap();
    assert_eq!(nw.schemas, vec![("peptide_quant_normalised", 2); 3]);
    let tn = Table::read(&norm_outs[0]).unwrap();
    assert_eq!(tn.opt_f64(QUANT_CONFIDENCE).unwrap(), c_on);
}

#[test]
fn pattern_fit_pass2_skip_slot_areas_matches_detail_run_bit_for_bit() {
    let cfg = QuantConfig {
        fragment_selection: FragmentSelection::PatternFit,
        window_centre: WindowCentre::Profile,
        baseline_subtract: mumdia_core::config::BaselineSubtract::Auto,
        ..QuantConfig::previous_defaults()
    };
    let tables: Vec<(String, String)> = (0..3).map(|r| run_tables_floor(r, 10)).collect();
    let frags: Vec<String> = (0..3)
        .map(|r| path(&format!("skip_exp{r}.parquet")))
        .collect();
    for (r, t) in tables.iter().enumerate() {
        quantify(r, t, &cfg, None, Some(&frags[r]));
    }
    let fit = fit_cross_run(&frags, &cfg).unwrap();
    assert!(fit.pattern.is_some());
    assert!(fit.baseline_auto.as_ref().unwrap().applied);

    // (a) skip_slot_areas = true (no fragment export, no viewer detail).
    let pep_a = path("skip_a_pep.parquet");
    let prot_a = path("skip_a_prot.parquet");
    run(QuantParams {
        psms_scored: &tables[0].0,
        chromatograms: &[ChromTable::whole(&tables[0].1)],
        out_peptide: Some(&pep_a),
        out_protein: Some(&prot_a),
        out_fragment: None,
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg: &cfg,
        config_hash: "test",
        cross_run: Some(&fit),
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();

    // (b) skip_slot_areas = false (viewer detail requested).
    let pep_b = path("skip_b_pep.parquet");
    let prot_b = path("skip_b_prot.parquet");
    let det_b = path("skip_b_det.parquet");
    run(QuantParams {
        psms_scored: &tables[0].0,
        chromatograms: &[ChromTable::whole(&tables[0].1)],
        out_peptide: Some(&pep_b),
        out_protein: Some(&prot_b),
        out_fragment: None,
        out_peak_bounds: None,
        out_quant_fragments: Some(&det_b),
        cfg: &cfg,
        config_hash: "test",
        cross_run: Some(&fit),
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();

    assert_eq!(
        std::fs::read(&pep_a).unwrap(),
        std::fs::read(&pep_b).unwrap(),
        "peptide_quant bytes must match"
    );
    assert_eq!(
        std::fs::read(&prot_a).unwrap(),
        std::fs::read(&prot_b).unwrap(),
        "protein_group_quant bytes must match"
    );
    let mut rep_a: serde_json::Value =
        mumdia_io::json::read_json(&format!("{pep_a}.report.json")).unwrap();
    let mut rep_b: serde_json::Value =
        mumdia_io::json::read_json(&format!("{pep_b}.report.json")).unwrap();
    rep_a.as_object_mut().unwrap().remove("elapsed_ms");
    rep_b.as_object_mut().unwrap().remove("elapsed_ms");
    assert_eq!(
        rep_a, rep_b,
        "peptide report.json must match excluding elapsed_ms"
    );
}

#[test]
fn export_only_pass_skips_rollup_and_writes_identical_fragment_quant() {
    let cfg = QuantConfig {
        fragment_selection: FragmentSelection::PatternFit,
        window_centre: WindowCentre::Profile,
        ..QuantConfig::previous_defaults()
    };
    let t0 = run_tables(0);
    let frag_only = path("exponly_frag.parquet");
    run(QuantParams {
        psms_scored: &t0.0,
        chromatograms: &[ChromTable::whole(&t0.1)],
        out_peptide: None,
        out_protein: None,
        out_fragment: Some(&frag_only),
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg: &cfg,
        config_hash: "test",
        cross_run: None,
        export_cross_run: true,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();

    let frag_full = path("expfull_frag.parquet");
    let pep_full = path("expfull_pep.parquet");
    let prot_full = path("expfull_prot.parquet");
    run(QuantParams {
        psms_scored: &t0.0,
        chromatograms: &[ChromTable::whole(&t0.1)],
        out_peptide: Some(&pep_full),
        out_protein: Some(&prot_full),
        out_fragment: Some(&frag_full),
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg: &cfg,
        config_hash: "test",
        cross_run: None,
        export_cross_run: true,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();

    assert_eq!(
        std::fs::read(&frag_only).unwrap(),
        std::fs::read(&frag_full).unwrap(),
        "fragment_quant bytes must match"
    );
    let rep_only: serde_json::Value =
        mumdia_io::json::read_json(&format!("{frag_only}.report.json")).unwrap();
    let rep_full: serde_json::Value =
        mumdia_io::json::read_json(&format!("{frag_full}.report.json")).unwrap();
    assert_eq!(
        rep_only["stats"]["peptide_rows"],
        rep_full["stats"]["peptide_rows"]
    );
    assert_eq!(rep_only["stats"]["quantified_peptides"], 0);
    assert_eq!(rep_only["stats"]["protein_group_rows"], 0);
    assert_eq!(rep_only["stats"]["quantified_protein_groups"], 0);
}
