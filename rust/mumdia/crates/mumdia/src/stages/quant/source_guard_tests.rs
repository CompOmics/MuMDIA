use super::*;

fn table(name: &str, cols: Vec<Col>) -> String {
    let dir = std::env::temp_dir().join(format!("mumdia_quant_source_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir
        .join(format!("{name}.parquet"))
        .to_str()
        .unwrap()
        .to_string();
    write_table(&p, cols).unwrap();
    p
}

/// A run's table that holds a candidate's block twice is read once: the run counts
/// once in the background's mean and the candidate's total is not doubled.
#[test]
fn a_repeated_candidate_block_counts_its_run_once() {
    assert_eq!(
        first_candidate_blocks(&[7, 7, 9, 7, 7, 9, 3]),
        [true, true, true, false, false, false, true]
    );
    assert!(first_candidate_blocks(&[]).is_empty());
    let run = |name: &str, repeat: bool, flank: f64| {
        let mut cid = vec![7u32, 7];
        let mut frag: Vec<String> = ["a", "b"].map(String::from).to_vec();
        let mut area = vec![300.0, 100.0];
        if repeat {
            // The same candidate again, after another one, with other values.
            cid.extend([9, 7, 7]);
            frag.extend(["a", "a", "b"].map(String::from));
            area.extend([10.0, 50.0, 950.0]);
        }
        let n = cid.len();
        table(
            name,
            vec![
                Col::U32("candidate_id".into(), cid),
                Col::Str("fragment_name".into(), frag),
                Col::F64("quantity".into(), area),
                Col::F64("apex_corr".into(), vec![0.9; n]),
                Col::F64("flank_mean".into(), vec![flank; n]),
            ],
        )
    };
    let cfg = QuantConfig {
        fragment_selection: FragmentSelection::CrossRun,
        baseline_subtract: mumdia_core::config::BaselineSubtract::On,
        baseline_source: BaselineSource::Experiment,
        ..QuantConfig::previous_defaults()
    };
    let once = [run("crw_once0", false, 2.0), run("crw_once1", false, 4.0)];
    let twice = [run("crw_twice0", true, 2.0), run("crw_twice1", false, 4.0)];
    let (a, b) = (
        fit_cross_run(&once, &cfg).unwrap(),
        fit_cross_run(&twice, &cfg).unwrap(),
    );
    // Candidate 7 is fitted as from the tables without the repeat: its background is
    // the mean over two runs, and its weights rest on the same shares.
    assert_eq!(b.background.as_ref().unwrap()[&7]["a"], 3.0);
    assert_eq!(
        a.background.as_ref().unwrap()[&7],
        b.background.as_ref().unwrap()[&7]
    );
    assert_eq!(
        a.weights.as_ref().unwrap()[&7],
        b.weights.as_ref().unwrap()[&7]
    );
}

#[test]
fn cross_run_weights_downweight_an_interfered_fragment() {
    // Candidate 7: fragments a, b, c over four runs; c's share jumps in runs 2 and 3
    // (interference in half the runs, as in a low-abundance condition) and c does not
    // co-elute there. One interfered run of three would be ignored by the medians.
    // Candidate 9: every apex_corr is negative, so every weight is 0 and the
    // equal-weight fallback applies.
    let rows: [[(f64, f64); 3]; 4] = [
        [(100.0, 0.9), (50.0, 0.8), (25.0, 0.9)],
        [(200.0, 0.9), (100.0, 0.8), (50.0, 0.9)],
        [(100.0, 0.9), (50.0, 0.8), (400.0, 0.1)],
        [(100.0, 0.9), (50.0, 0.8), (400.0, 0.1)],
    ];
    let tables: Vec<String> = rows
        .iter()
        .enumerate()
        .map(|(r, run)| {
            let mut cid = vec![7u32; 3];
            let mut name: Vec<String> = ["a", "b", "c"].map(String::from).to_vec();
            let mut area: Vec<f64> = run.iter().map(|x| x.0).collect();
            let mut corr: Vec<f64> = run.iter().map(|x| x.1).collect();
            cid.extend([9, 9]);
            name.extend(["a".to_string(), "b".to_string()]);
            area.extend([10.0, 20.0]);
            corr.extend([-0.5, -0.2]);
            table(
                &format!("crw_frag{r}"),
                vec![
                    Col::U32("candidate_id".into(), cid),
                    Col::Str("fragment_name".into(), name),
                    Col::F64("quantity".into(), area),
                    Col::F64("apex_corr".into(), corr),
                    Col::F64("flank_mean".into(), vec![r as f64; 5]),
                ],
            )
        })
        .collect();
    let cfg = QuantConfig {
        fragment_selection: FragmentSelection::CrossRun,
        baseline_subtract: mumdia_core::config::BaselineSubtract::On,
        baseline_source: BaselineSource::Experiment,
        ..QuantConfig::previous_defaults()
    };
    let fit = fit_cross_run(&tables, &cfg).unwrap();
    assert!(fit.halfwidth.is_none());
    // flank_mean is the run index, so the experiment background is the mean over runs
    assert_eq!(fit.background.as_ref().unwrap()[&7]["a"], 1.5);
    let w = fit.weights.unwrap();
    let w7 = &w[&7];
    assert!(w7["c"] < w7["a"] / 2.0, "{w7:?}");
    assert!(w7["a"] > 0.0 && w7["b"] > 0.0);
    assert_eq!(w[&9].values().copied().collect::<Vec<_>>(), vec![1.0, 1.0]);
    // Same weights in every run: the weighted quantity of a clean scaled run scales
    // with it, and a run with no positive weighted area defers to the top-N rule.
    let names = ["a", "b", "c"];
    let q0 = weighted_quantity(&[100.0, 50.0, 25.0], names.iter().copied(), w7).unwrap();
    let q1 = weighted_quantity(&[200.0, 100.0, 50.0], names.iter().copied(), w7).unwrap();
    assert!((q1.0.unwrap() / q0.0.unwrap() - 2.0).abs() < 1e-12);
    assert!(weighted_quantity(&[0.0, 0.0, 0.0], names.iter().copied(), w7).is_none());
    // Weights alone fit no background, and a key that is off reads no column of its own.
    let only = QuantConfig {
        fragment_selection: FragmentSelection::CrossRun,
        ..QuantConfig::previous_defaults()
    };
    let fit = fit_cross_run(&tables, &only).unwrap();
    assert!(fit.background.is_none() && fit.halfwidth.is_none());
    assert!(fit.weights.is_some());
}

#[test]
fn the_cross_run_fit_names_the_export_when_a_column_is_missing() {
    // A v1 fragment table carries no apex_corr: the fit says which tables it needs.
    let t = table(
        "crw_v1",
        vec![
            Col::U32("candidate_id".into(), vec![1]),
            Col::Str("fragment_name".into(), vec!["a".into()]),
            Col::F64("quantity".into(), vec![1.0]),
        ],
    );
    let cfg = QuantConfig {
        fragment_selection: FragmentSelection::CrossRun,
        ..QuantConfig::previous_defaults()
    };
    let err = format!("{:#}", fit_cross_run(&[t], &cfg).unwrap_err());
    assert!(err.contains("apex_corr") && err.contains("export"), "{err}");
}

#[test]
fn peak_hwhm_measures_scans_to_half_the_apex() {
    // Triangle 8, 6, 4, 2, 0 either side of the apex: half (4) is reached at 2 scans.
    let mut s = [0.0f64; 2 * CROSS_RUN_HALFWIDTH_MAX + 1];
    for d in 0..=4usize {
        let v = 8.0 - 2.0 * d as f64;
        s[CROSS_RUN_HALFWIDTH_MAX + d] = v;
        s[CROSS_RUN_HALFWIDTH_MAX - d] = v;
    }
    assert_eq!(peak_hwhm(&s), 2.0);
    // Interpolated: 8, 5, 2 falls below 4 between scans 1 and 2 (1 + 1/3).
    let mut t = [0.0f64; 2 * CROSS_RUN_HALFWIDTH_MAX + 1];
    t[CROSS_RUN_HALFWIDTH_MAX] = 8.0;
    for (d, v) in [(1, 5.0), (2, 2.0)] {
        t[CROSS_RUN_HALFWIDTH_MAX + d] = v;
        t[CROSS_RUN_HALFWIDTH_MAX - d] = v;
    }
    assert!((peak_hwhm(&t) - 4.0 / 3.0).abs() < 1e-12);
    // A flat trace never falls below half: the full side length.
    assert_eq!(peak_hwhm(&[1.0; 2 * CROSS_RUN_HALFWIDTH_MAX + 1]), 8.0);
}

#[test]
fn the_halfwidth_scale_takes_the_brightest_runs_hwhm_and_its_flank() {
    // Candidate 7 over two runs; run 1 is brighter, so its HWHM (2.0) sets h =
    // round(2.5 * 2.0) = 5, and the background pools flank_mean_h5. Candidate 9's HWHM
    // (10) clamps to 7. Candidate 11 is equally bright in both runs: the first run's
    // HWHM (1.2, h = 3) wins the tie over the second's (2.0, h = 5).
    let tables: Vec<String> = (0..2)
        .map(|r| {
            let rf = r as f64;
            let mut cols = vec![
                Col::U32("candidate_id".into(), vec![7, 7, 9, 11]),
                Col::Str(
                    "fragment_name".into(),
                    ["a", "b", "a", "a"].map(String::from).to_vec(),
                ),
                Col::F64("quantity".into(), vec![10.0 + 90.0 * rf, 5.0, 1.0, 3.0]),
                Col::F64("apex_corr".into(), vec![0.9; 4]),
                Col::F64("flank_mean".into(), vec![100.0; 4]),
                Col::F64(
                    "peak_hwhm".into(),
                    vec![1.0 + rf, 1.0 + rf, 10.0, 1.2 + 0.8 * rf],
                ),
            ];
            for h in CROSS_RUN_HALFWIDTH_MIN..=CROSS_RUN_HALFWIDTH_MAX {
                cols.push(Col::F64(format!("flank_mean_h{h}"), vec![h as f64 + rf; 4]));
            }
            table(&format!("crw_width{r}"), cols)
        })
        .collect();
    let cfg = QuantConfig {
        baseline_subtract: mumdia_core::config::BaselineSubtract::On,
        baseline_source: BaselineSource::Experiment,
        fixed_scan_halfwidth_scale: 2.5,
        ..QuantConfig::previous_defaults()
    };
    let fit = fit_cross_run(&tables, &cfg).unwrap();
    assert!(fit.weights.is_none());
    let half = fit.halfwidth.unwrap();
    assert_eq!((half[&7], half[&9], half[&11]), (5, 7, 3));
    let bg = fit.background.unwrap();
    // mean over the two runs of flank_mean_h5 (5 and 6), not of flank_mean (100)
    assert_eq!(bg[&7]["a"], 5.5);
    assert_eq!(bg[&9]["a"], 7.5);
    assert_eq!(bg[&11]["a"], 3.5);
    // off: no halfwidths, the flank_mean background as before
    let off = QuantConfig {
        fixed_scan_halfwidth_scale: 0.0,
        ..cfg
    };
    let fit = fit_cross_run(&tables, &off).unwrap();
    assert!(fit.halfwidth.is_none());
    assert_eq!(fit.background.unwrap()[&7]["a"], 100.0);
}

/// Where the chosen window covers the whole trace in every run, no flank beyond it was
/// measured, and the fragment gets no experiment background: the base `flank_mean` lies
/// inside that window, so subtracting it would remove peak signal.
#[test]
fn the_halfwidth_scale_takes_no_background_where_no_flank_was_measured() {
    let mut cols = vec![
        Col::U32("candidate_id".into(), vec![7]),
        Col::Str("fragment_name".into(), vec!["a".into()]),
        Col::F64("quantity".into(), vec![10.0]),
        Col::F64("apex_corr".into(), vec![0.9]),
        Col::F64("flank_mean".into(), vec![100.0]),
        Col::F64("peak_hwhm".into(), vec![2.0]),
    ];
    for h in CROSS_RUN_HALFWIDTH_MIN..=CROSS_RUN_HALFWIDTH_MAX {
        cols.push(Col::F64(format!("flank_mean_h{h}"), vec![f64::NAN]));
    }
    let cfg = QuantConfig {
        baseline_subtract: mumdia_core::config::BaselineSubtract::On,
        baseline_source: BaselineSource::Experiment,
        fixed_scan_halfwidth_scale: 2.5,
        ..QuantConfig::previous_defaults()
    };
    let fit = fit_cross_run(&[table("crw_noflank", cols)], &cfg).unwrap();
    assert_eq!(fit.halfwidth.unwrap()[&7], 5);
    assert!(!fit.background.unwrap()[&7].contains_key("a"));
}

#[test]
fn the_pooled_guard_reads_the_u32_source_rescore_writes() {
    // The exact type rescore emits (`Col::U32("source", ...)`, rescore.rs): two runs.
    let p = table(
        "u32",
        vec![
            Col::U32("candidate_id".into(), vec![0, 0]),
            Col::U32("source".into(), vec![0, 1]),
        ],
    );
    let t = TableFile::open(&p).unwrap();
    assert_eq!(pooled_source_count(&t, &p).unwrap(), Some(2));

    // The signed spelling still counts, an absent column is None, and a present
    // column of the wrong type is an error rather than "absent".
    let p = table(
        "i32",
        vec![
            Col::U32("candidate_id".into(), vec![0, 0]),
            Col::I32("source".into(), vec![3, 3]),
        ],
    );
    let t = TableFile::open(&p).unwrap();
    assert_eq!(pooled_source_count(&t, &p).unwrap(), Some(1));

    let p = table("none", vec![Col::U32("candidate_id".into(), vec![0, 1])]);
    let t = TableFile::open(&p).unwrap();
    assert_eq!(pooled_source_count(&t, &p).unwrap(), None);

    let p = table(
        "f64",
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::F64("source".into(), vec![0.0, 1.0]),
        ],
    );
    let t = TableFile::open(&p).unwrap();
    assert!(pooled_source_count(&t, &p).is_err());
}
