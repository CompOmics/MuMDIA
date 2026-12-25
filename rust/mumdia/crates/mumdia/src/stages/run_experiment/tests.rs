use super::*;
use mumdia_io::table::{write_table, Col, Table};

/// The second pass pads every run's traces for quantification, 3D or 4D: the pad
/// depends on the quant integration window and `extract.emit_rt_window` only, never
/// on the spectra (it used to be applied on runs with 1/K0 alone).
#[test]
fn the_manifest_names_a_multihead_calibration_only_where_one_wrote_a_library() {
    let root = std::env::temp_dir().join(format!("mumdia_mh_written_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let dir = |n: &str| {
        let d = root.join(n);
        std::fs::create_dir_all(&d).unwrap();
        d.to_string_lossy().into_owned()
    };
    let (a, b) = (dir("run_a"), dir("run_b"));
    // No run calibrated (no seed had the anchors): nothing was written.
    assert!(!multihead_library_written([a.as_str(), b.as_str()]));
    // One run did; the summary alone is evidence, as after `output.retain` removed the
    // library, and so is the library alone.
    let lib = format!("{b}/{}", rt_bootstrap::MULTIHEAD_LIBRARY);
    std::fs::write(format!("{lib}.summary.json"), b"{}").unwrap();
    assert!(multihead_library_written([a.as_str(), b.as_str()]));
    assert!(!multihead_library_written([a.as_str()]));
    std::fs::remove_file(format!("{lib}.summary.json")).unwrap();
    std::fs::write(&lib, b"PAR1").unwrap();
    assert!(multihead_library_written([a.as_str(), b.as_str()]));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_panic_sets_the_cancel_flag_and_a_return_does_not() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let flag = AtomicBool::new(false);
    drop(CancelOnUnwind(&flag));
    assert!(!flag.load(Ordering::SeqCst), "a normal return leaves it");
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _stop = CancelOnUnwind(&flag);
        panic!("the adaptation panicked");
    }));
    assert!(unwound.is_err());
    assert!(flag.load(Ordering::SeqCst), "an unwind sets it");
}

#[test]
fn a_failed_base_model_re_prediction_is_not_started_again() {
    let mut cfg = Config::default();
    cfg.predict_frag.deeplc_python = Some("mumdia-no-such-interpreter-for-this-test".into());
    let out = std::env::temp_dir()
        .join(format!("mumdia_base_irt_{}.parquet", std::process::id()))
        .to_string_lossy()
        .into_owned();
    let base = chain::BaseIrt::new(out);
    let first = base
        .get(&cfg, "no_such_library.parquet", 1)
        .unwrap_err()
        .to_string();
    assert!(!first.contains("failed earlier"), "{first}");
    // Every later caller gets the first failure back, without a second worker.
    for _ in 0..2 {
        let again = base
            .get(&cfg, "no_such_library.parquet", 1)
            .unwrap_err()
            .to_string();
        assert!(again.contains("failed earlier in this run"), "{again}");
    }
}

#[test]
fn the_second_pass_pads_the_traces_of_every_run() {
    let cfg = Config::default();
    assert!(
        cfg.extract.emit_rt_window,
        "the default writes the RT window"
    );
    assert_eq!(
        second_pass_trace_pad(&cfg, "a"),
        Some(extract::TracePad {
            scans: cfg.quant.fixed_scan_halfwidth,
            seconds: 0.0
        }),
        "the default configuration pads by the fixed integration half-width"
    );
    let mut off = cfg.clone();
    off.extract.emit_rt_window = false;
    assert_eq!(
        second_pass_trace_pad(&off, "a"),
        None,
        "no pad the features stage could not cut back"
    );
    let mut walked = cfg.clone();
    walked.quant.fixed_scan_halfwidth = 0;
    walked.quant.fixed_window_s = 0.0;
    walked.quant.baseline_subtract = mumdia_core::config::BaselineSubtract::Off;
    assert_eq!(
        second_pass_trace_pad(&walked, "a"),
        None,
        "the walked window needs no pad"
    );
}

/// The cross-run quant step is refused where candidate_id stability across runs has not
/// been checked, and only when one of its keys asks for it.
#[test]
fn the_cross_run_step_is_refused_where_candidate_ids_are_unchecked() {
    let on = r#""quant":{"fragment_selection":"cross_run"}"#;
    for (json, ok) in [
        ("{}".to_string(), true),
        (format!("{{{on}}}"), true),
        (r#"{"groups":{"window_groups":2}}"#.to_string(), true),
        (
            r#"{"experiment":{"rt_library_scope":"per_run"}}"#.to_string(),
            true,
        ),
        (format!(r#"{{{on},"groups":{{"window_groups":2}}}}"#), false),
        (
            format!(r#"{{{on},"experiment":{{"rt_library_scope":"per_run"}}}}"#),
            false,
        ),
    ] {
        let cfg = Config::from_json(&json).unwrap();
        assert_eq!(refuse_unchecked_cross_run_step(&cfg).is_ok(), ok, "{json}");
    }
}

/// A seed table with `n` confident target anchors (distinct base peptides at q 0.001).
fn seed_with_anchors(n: u32) -> String {
    let path = tmp("seed_psms.parquet");
    let k = n as usize;
    write_table(
        &path,
        vec![
            Col::U32("base_peptide_id".into(), (0..n).collect()),
            Col::F64("spectrum_q".into(), vec![0.001; k]),
            Col::F64("score".into(), vec![1.0; k]),
            Col::F64("observed_rt".into(), vec![100.0; k]),
            Col::Str("label".into(), vec!["target".to_string(); k]),
        ],
    )
    .unwrap();
    path
}

/// The first run whose seed has the anchors adapts the library for every run, so a short
/// first run does not make each run adapt its own.
#[test]
fn the_first_run_with_seed_anchors_adapts_the_library() {
    let cfg = Config::default();
    let need = cfg.rt_im_train.min_seed_for_calibration as u32;
    let (short, enough) = (seed_with_anchors(need - 1), seed_with_anchors(need));
    let pick =
        |heads: usize, seeds: &[&str]| adapting_run(&cfg, heads, seeds.iter().copied()).unwrap();
    assert_eq!(pick(80, &[&enough, &short]), Some(0));
    assert_eq!(pick(80, &[&short, &short, &enough]), Some(2));
    assert_eq!(pick(80, &[&short, &short]), None);
    // Without the multi-head calibration nothing is skipped: the first run adapts.
    assert_eq!(pick(0, &[&short, &enough]), Some(0));
    assert_eq!(pick(80, &[]), None);
}

fn names(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| s.to_string()).collect()
}

#[test]
fn run_names_that_differ_only_in_case_are_rejected() {
    // One directory on Windows, macOS and most network shares (docs/29 #5): the
    // check refuses it everywhere rather than probing the destination filesystem.
    let e = check_run_names_distinct(&names(&["RunA", "runa"]))
        .unwrap_err()
        .to_string();
    assert!(e.contains("differ only in case"), "{e}");
    assert!(e.contains("RunA") && e.contains("runa"), "{e}");
}

#[test]
fn run_names_that_alias_on_windows_are_rejected_everywhere() {
    // docs/30 R2: `a` and `a.` are one directory on Windows and the experiment ran
    // to completion with one run overwriting the other. The syntactic rules apply on
    // every platform so the output is portable.
    for (bad, why) in [
        ("a.", "dot or a space"),
        ("a ", "dot or a space"),
        ("NUL", "reserved"),
        ("com1.log", "reserved"),
        ("run:1", "forbids"),
        ("run?", "forbids"),
        ("a/b", "separator"),
        ("", "empty"),
        ("..", "not names"),
    ] {
        let why_got =
            portable_dir_name_problem(bad).unwrap_or_else(|| panic!("{bad:?} must be rejected"));
        assert!(why_got.contains(why), "{bad:?}: {why_got}");
    }
    for ok in ["r0", "run.1", "A-b_c", "B_01", "sample 3", "com10", "conx"] {
        assert_eq!(
            portable_dir_name_problem(ok),
            None,
            "{ok:?} must be accepted"
        );
    }
}

/// The derived names of `ci/run_name_cases.json`, the table the desktop's progress
/// ordering is tested against as well; every derived name is a valid `--run-names`.
#[test]
fn run_names_are_derived_from_the_inputs() {
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("../../../../../../../ci/run_name_cases.json")).unwrap();
    for case in cases["cases"].as_array().unwrap() {
        let s = |k: &str| -> Vec<String> {
            case[k]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect()
        };
        let (inputs, want) = (s("inputs"), s("names"));
        let got = default_run_names(&inputs, RunNaming::Input);
        assert_eq!(got, want, "{}", case["why"]);
        assert_eq!(got, default_run_names(&inputs, RunNaming::Input));
        check_run_names_distinct(&got).unwrap();
        for n in &got {
            assert_eq!(run_name_problem(n), None, "{n:?}");
            assert!(n.chars().count() <= RUN_NAME_MAX_CHARS, "{n:?}");
        }
        assert_eq!(
            default_run_names(&inputs, RunNaming::Index),
            (0..inputs.len())
                .map(|i| format!("r{i}"))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn explicit_run_names_the_root_reserves_or_with_brackets_are_refused() {
    for bad in [
        "first_pass",
        "Second_Pass",
        "sidecar_work",
        "library",
        "rt_bootstrap",
        "g01",
        "G7",
        "a[1]",
        "Données",
        "2µl",
    ] {
        assert!(run_name_problem(bad).is_some(), "{bad:?} must be refused");
    }
    for ok in ["r0", "g", "g1a", "library_run", "first_pass_1", "HYE_A01"] {
        assert_eq!(run_name_problem(ok), None, "{ok:?}");
    }
}

/// A run's condition from `--condition` / the sample sheet wins over
/// `experiment.conditions`, an empty entry falls through to it, and under
/// `normalisation_scope = condition` a run without one is an error that names it.
#[test]
fn run_conditions_resolve_by_precedence_and_are_required_under_condition() {
    use mumdia_core::config::NormalisationScope;
    let runs = names(&["a", "b", "c"]);
    let mut cfg = Config::default();
    cfg.experiment
        .conditions
        .insert("b".to_string(), "B".to_string());
    cfg.experiment
        .conditions
        .insert("c".to_string(), "C".to_string());
    let given = names(&["A", "", " X "]);
    let got = resolve_conditions(&runs, Some(&given), &cfg).unwrap();
    assert_eq!(
        got,
        vec![Some("A".into()), Some("B".into()), Some("X".into())]
    );
    assert_eq!(
        resolve_conditions(&runs, None, &cfg).unwrap(),
        vec![None, Some("B".into()), Some("C".into())]
    );
    assert_eq!(condition_groups(&got), vec![0, 1, 2]);
    assert_eq!(
        condition_groups(&[Some("B".into()), Some("A".into()), Some("B".into())]),
        vec![0, 1, 0]
    );
    let e = resolve_conditions(&runs, Some(&names(&["A"])), &cfg).unwrap_err();
    assert!(e.to_string().contains("--condition has 1 entries"), "{e}");
    let e = resolve_conditions(&runs, Some(&names(&["A\tB", "", ""])), &cfg).unwrap_err();
    assert!(e.to_string().contains("not usable"), "{e}");
    cfg.quant.normalisation_scope = NormalisationScope::Condition;
    let e = resolve_conditions(&runs, None, &cfg).unwrap_err();
    assert!(e.to_string().contains("[\"a\"]"), "{e}");
    assert!(resolve_conditions(&runs, Some(&given), &cfg).is_ok());
}

#[test]
fn repeated_run_names_are_rejected_and_distinct_ones_pass() {
    let e = check_run_names_distinct(&names(&["a", "b", "a"]))
        .unwrap_err()
        .to_string();
    assert!(e.contains("given twice"), "{e}");
    check_run_names_distinct(&names(&["a", "b", "c_1"])).unwrap();
}

fn tmp(name: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static CTR: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!("mumdia_runexp_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = CTR.fetch_add(1, Ordering::Relaxed);
    dir.join(format!("{n}_{name}"))
        .to_str()
        .unwrap()
        .to_string()
}

fn scored_with_sources(sources: Vec<u32>) -> String {
    let n = sources.len();
    let path = tmp("scored.parquet");
    write_table(
        &path,
        vec![
            Col::U32("source".into(), sources),
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::F64("q_value".into(), vec![0.001; n]),
        ],
    )
    .unwrap();
    path
}

/// A scored-like table in row groups of `rg_rows`, with a string and a float column
/// beside `source`, so a splice has more than one leaf type to carry.
fn scored_in_groups(sources: &[u32], rg_rows: usize) -> String {
    let n = sources.len();
    let path = tmp("scored_rg.parquet");
    let mut w = mumdia_io::table::TableWriter::new(&path).with_row_group_rows(rg_rows);
    w.write_cols(vec![
        Col::U32("source".into(), sources.to_vec()),
        Col::U32("candidate_id".into(), (0..n as u32).collect()),
        Col::Str(
            "peptidoform".into(),
            (0..n).map(|i| format!("PEP{i}K")).collect(),
        ),
        Col::F64("q_value".into(), (0..n).map(|i| i as f64 * 0.001).collect()),
    ])
    .unwrap();
    w.close().unwrap();
    path
}

/// Every row of `path`, as comparable tuples.
fn rows_of(path: &str) -> Vec<(u32, u32, String, u64)> {
    let t = Table::read(path).unwrap();
    let src = t.u32("source").unwrap();
    let cid = t.u32("candidate_id").unwrap();
    let pf = t.str("peptidoform").unwrap();
    let q = t.f64("q_value").unwrap();
    (0..t.nrows)
        .map(|i| (src[i], cid[i], pf[i].clone(), q[i].to_bits()))
        .collect()
}

#[test]
fn the_spliced_split_holds_the_rewritten_splits_rows() {
    // Runs of 0, 1 and 2 in row groups of 4: groups 0-1 are run 0 only, group 2 holds
    // the 0/1 boundary, group 3 is run 1 only, group 4 holds the 1/2 boundary, the rest
    // is run 2. Run 3 has no rows.
    let mut sources = vec![0u32; 10];
    sources.extend(vec![1u32; 7]);
    sources.extend(vec![2u32; 9]);
    let scored = scored_in_groups(&sources, 4);
    let spliced: Vec<String> = (0..4).map(|i| tmp(&format!("sp{i}.parquet"))).collect();
    let written = split_by_source(&scored, &spliced).unwrap();
    let t = mumdia_io::table::TableFile::open(&scored).unwrap();
    let rewritten: Vec<String> = (0..4).map(|i| tmp(&format!("rw{i}.parquet"))).collect();
    let (_, placed, _) =
        split_rewritten(&t, t.schema.index_of("source").unwrap(), &rewritten).unwrap();
    assert_eq!(placed, sources.len());
    for i in 0..4 {
        assert_eq!(rows_of(&spliced[i]), rows_of(&rewritten[i]), "run {i}");
        // The hash is the file's, computed while it was written.
        assert_eq!(
            written[i].content_hash,
            mumdia_io::hash::blake3_file(&spliced[i]).unwrap(),
            "run {i}"
        );
        assert_eq!(written[i].rows as usize, rows_of(&spliced[i]).len());
    }
    // The single-source groups were spliced, not re-encoded: run 0's table keeps the
    // input's two whole groups of 4 and then its 2 boundary rows.
    let groups = |p: &str| {
        mumdia_io::table::SpliceWriter::row_group_spans(p)
            .unwrap()
            .iter()
            .map(|s| s.1)
            .collect::<Vec<usize>>()
    };
    assert_eq!(groups(&spliced[0]), vec![4, 4, 2]);
    assert_eq!(groups(&spliced[1]), vec![2, 4, 1]);
    assert_eq!(groups(&spliced[2]), vec![3, 4, 2]);
    assert!(groups(&spliced[3]).is_empty());
    // No temporary boundary file of THIS split is left behind. The directory is shared
    // with the module's other tests, which run concurrently and write their own
    // `.split-rg` files while they split, so only names that start with one of this
    // test's outputs are this split's.
    for o in &spliced {
        let path = std::path::Path::new(o);
        let dir = path.parent().unwrap();
        let own = path.file_name().unwrap().to_string_lossy().into_owned();
        for e in std::fs::read_dir(dir).unwrap() {
            let name = e.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !(name.starts_with(&own) && name.contains(".split-rg")),
                "{name}"
            );
        }
    }
}

#[test]
fn a_split_keeps_only_the_runs_in_progress_open() {
    // Six runs of 9 rows in row groups of 4, and a seventh with no rows: every run's
    // rows are contiguous, so two tables are open at a boundary group of the splice and
    // one at a time when re-encoding, never all seven.
    let sources: Vec<u32> = (0..6u32).flat_map(|r| [r; 9]).collect();
    let scored = scored_in_groups(&sources, 4);
    let t = mumdia_io::table::TableFile::open(&scored).unwrap();
    let outs =
        |tag: &str| -> Vec<String> { (0..7).map(|i| tmp(&format!("{tag}{i}.parquet"))).collect() };
    let (sp, rw) = (outs("few_sp"), outs("few_rw"));
    let (_, placed, peak) = split_spliced(&t, &scored, &sp).unwrap().unwrap();
    assert_eq!((placed, peak), (sources.len(), 2));
    let (_, placed, peak) = split_rewritten(&t, t.schema.index_of("source").unwrap(), &rw).unwrap();
    assert_eq!((placed, peak), (sources.len(), 1));
    let all = rows_of(&scored);
    for i in 0..7 {
        let want: Vec<_> = all.iter().filter(|r| r.0 == i as u32).cloned().collect();
        assert_eq!(rows_of(&sp[i]), want, "spliced run {i}");
        assert_eq!(rows_of(&rw[i]), want, "rewritten run {i}");
    }
    // Interleaved sources keep a table open until its last row, and place every row.
    let mixed = scored_in_groups(&[0, 1, 0, 2, 1, 0, 2, 2], 3);
    let t = mumdia_io::table::TableFile::open(&mixed).unwrap();
    let (sp, rw) = (outs("mix_sp"), outs("mix_rw"));
    split_spliced(&t, &mixed, &sp[..3]).unwrap().unwrap();
    split_rewritten(&t, t.schema.index_of("source").unwrap(), &rw[..3]).unwrap();
    let all = rows_of(&mixed);
    for i in 0..3 {
        let want: Vec<_> = all.iter().filter(|r| r.0 == i as u32).cloned().collect();
        assert_eq!(rows_of(&sp[i]), want, "spliced run {i}");
        assert_eq!(rows_of(&rw[i]), want, "rewritten run {i}");
    }
}

#[test]
fn a_whole_row_group_of_an_unknown_source_is_still_an_error() {
    // A group whose statistics say one source, outside 0..n, is spliced nowhere: the
    // partition check must still report the rows it did not place.
    let mut sources = vec![0u32; 4];
    sources.extend(vec![5u32; 4]);
    let scored = scored_in_groups(&sources, 4);
    let outs: Vec<String> = (0..2).map(|i| tmp(&format!("bad{i}.parquet"))).collect();
    let err = split_by_source(&scored, &outs).unwrap_err().to_string();
    assert!(err.contains("4 of 8 rows"), "{err}");
}

#[test]
fn split_by_source_partitions_every_row() {
    let scored = scored_with_sources(vec![0, 1, 0, 2, 1, 0]);
    let outs: Vec<String> = (0..3).map(|i| tmp(&format!("run{i}.parquet"))).collect();
    split_by_source(&scored, &outs).unwrap();
    let counts: Vec<usize> = outs.iter().map(|o| Table::read(o).unwrap().nrows).collect();
    assert_eq!(counts, vec![3, 2, 1]);
    // Each output must hold only its own run, or a per-run quantity is computed
    // from another run's PSMs.
    for (i, o) in outs.iter().enumerate() {
        let t = Table::read(o).unwrap();
        let idx = t.schema.index_of("source").unwrap();
        for b in &t.batches {
            let src = b
                .column(idx)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .unwrap();
            for k in 0..src.len() {
                assert_eq!(src.value(k), i as u32);
            }
        }
    }
}

#[test]
fn a_source_index_with_no_output_table_is_an_error_not_a_silent_drop() {
    // Source 2 with only two runs: the old code wrote two tables holding five of
    // the six rows and returned Ok, so every per-run quantity and the cross-run
    // LFQ were computed from a population one row short, with nothing logged.
    let scored = scored_with_sources(vec![0, 1, 0, 2, 1, 0]);
    let outs: Vec<String> = (0..2).map(|i| tmp(&format!("run{i}.parquet"))).collect();
    let err = split_by_source(&scored, &outs).unwrap_err().to_string();
    assert!(err.contains("5 of 6 rows"), "{err}");
}

#[test]
fn first_pass_mass_cal_requires_opt_in_and_existing_file() {
    let dir = tmp("p1_mc");
    std::fs::create_dir_all(&dir).unwrap();
    let mut cfg = Config::default();
    assert!(cfg.mbr.second_pass_reuse_mass_cal);
    assert_eq!(first_pass_mass_cal(&cfg, &dir, false), None);

    let mc = format!("{dir}/seed_psms.parquet.masscal.json");
    std::fs::write(&mc, b"{}").unwrap();
    assert_eq!(first_pass_mass_cal(&cfg, &dir, false), Some(mc));

    cfg.mbr.second_pass_reuse_mass_cal = false;
    assert_eq!(first_pass_mass_cal(&cfg, &dir, false), None);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_run_that_identified_nothing_yields_an_empty_table_not_an_error() {
    // Legitimate and must stay legitimate: run 1 contributed no PSMs. The
    // downstream quant reads an empty table; it must not read run 0's rows.
    let scored = scored_with_sources(vec![0, 0]);
    let outs: Vec<String> = (0..2).map(|i| tmp(&format!("run{i}.parquet"))).collect();
    split_by_source(&scored, &outs).unwrap();
    assert_eq!(Table::read(&outs[0]).unwrap().nrows, 2);
    assert_eq!(Table::read(&outs[1]).unwrap().nrows, 0);
}

#[test]
fn first_pass_w_im_rejects_non_positive_and_non_finite() {
    let p = tmp("first_pass_w_im.json");
    std::fs::write(&p, br#"{"w_im": 0.035}"#).unwrap();
    assert_eq!(first_pass_w_im(&p), Some(0.035));
    for bad in [
        br#"{"w_im": 0.0}"#.as_slice(),
        br#"{"w_im": -0.01}"#.as_slice(),
        br#"{}"#.as_slice(),
        br#"not json"#.as_slice(),
    ] {
        std::fs::write(&p, bad).unwrap();
        assert_eq!(
            first_pass_w_im(&p),
            None,
            "{:?}",
            String::from_utf8_lossy(bad)
        );
    }
    let _ = std::fs::remove_file(&p);
}

#[test]
fn has_any_decoy_short_circuits_and_detects_absence() {
    let targets_only = tmp("targets_only.parquet");
    write_table(
        &targets_only,
        vec![Col::Str(
            "label".into(),
            vec!["target".into(), "target".into()],
        )],
    )
    .unwrap();
    assert!(!has_any_decoy(&targets_only).unwrap());

    let with_decoy = tmp("with_decoy.parquet");
    write_table(
        &with_decoy,
        vec![Col::Str(
            "label".into(),
            vec!["target".into(), "decoy".into(), "target".into()],
        )],
    )
    .unwrap();
    assert!(has_any_decoy(&with_decoy).unwrap());

    let _ = std::fs::remove_file(&targets_only);
    let _ = std::fs::remove_file(&with_decoy);
}

#[test]
fn early_pass1_cleanup_respects_retain_tiers_inputs_and_fallback_safety() {
    use mumdia_core::config::Retain;
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::Path;

    let root = tmp("early_pass1_cleanup");
    let root_path = Path::new(&root);
    let run_dir = format!("{root}/r0");
    let run_dirs = vec![run_dir.clone()];
    std::fs::create_dir_all(format!("{run_dir}/spectra")).unwrap();
    std::fs::create_dir_all(format!("{root}/first_pass")).unwrap();
    crate::retain::begin(root_path);

    let touch = |p: &str| {
        std::fs::write(p, b"data").unwrap();
    };
    for t in crate::retain::ROOT_INTERMEDIATE {
        touch(&format!("{root}/{t}"));
    }
    for t in crate::retain::ROOT_LIBRARY {
        touch(&format!("{root}/{t}"));
    }
    let first_scored = format!("{root}/first_pass/scored_combined.parquet");
    touch(&first_scored);
    for t in crate::retain::RUN_EVIDENCE {
        touch(&format!("{run_dir}/{t}"));
    }
    let run_pin = format!("{run_dir}/run.pin");
    let audit = format!("{run_dir}/candidate_audit.parquet");
    let cal = format!("{run_dir}/cal.json");
    let ms1 = format!("{run_dir}/spectra/spectra_ms1.parquet");
    touch(&run_pin);
    touch(&audit);
    touch(&cal);
    touch(&ms1);

    let inputs: BTreeSet<String> = [
        "peptides.parquet".to_string(),
        "fragment_library_precursors.parquet".to_string(),
    ]
    .into_iter()
    .collect();

    // Retain::All leaves everything intact.
    cleanup_pass1_unconditional_intermediates(Retain::All, &root, &run_dirs, &inputs);
    cleanup_pass1_superseded_evidence(Retain::All, &root, &run_dirs, false, &inputs);
    for t in crate::retain::ROOT_INTERMEDIATE {
        assert!(Path::new(&format!("{root}/{t}")).exists(), "{t}");
    }
    for t in crate::retain::ROOT_LIBRARY {
        assert!(Path::new(&format!("{root}/{t}")).exists(), "{t}");
    }
    for t in crate::retain::RUN_EVIDENCE {
        assert!(Path::new(&format!("{run_dir}/{t}")).exists(), "{t}");
    }
    assert!(Path::new(&run_pin).exists());
    assert!(Path::new(&audit).exists());
    assert!(Path::new(&first_scored).exists());
    assert!(Path::new(&cal).exists());
    assert!(Path::new(&ms1).exists());

    // Phase 1 under Retain::Evidence removes only unconditional intermediates not in inputs;
    // all RUN_EVIDENCE, ROOT_LIBRARY, first_pass/scored_combined.parquet, cal.json stay.
    cleanup_pass1_unconditional_intermediates(Retain::Evidence, &root, &run_dirs, &inputs);
    assert!(Path::new(&format!("{root}/peptides.parquet")).exists());
    assert!(!Path::new(&format!("{root}/peptidoforms.parquet")).exists());
    assert!(!Path::new(&format!(
        "{root}/fragment_library_precursors_deeplc.parquet"
    ))
    .exists());
    assert!(!Path::new(&run_pin).exists());
    assert!(!Path::new(&audit).exists());
    for t in crate::retain::ROOT_LIBRARY {
        assert!(Path::new(&format!("{root}/{t}")).exists(), "{t}");
    }
    for t in crate::retain::RUN_EVIDENCE {
        assert!(Path::new(&format!("{run_dir}/{t}")).exists(), "{t}");
    }
    assert!(Path::new(&first_scored).exists());
    assert!(Path::new(&cal).exists());
    assert!(Path::new(&ms1).exists());

    // Phase 2a under Retain::Evidence with library_input = true removes RUN_EVIDENCE while
    // preserving ROOT_LIBRARY.
    cleanup_pass1_superseded_evidence(Retain::Evidence, &root, &run_dirs, true, &inputs);
    for t in crate::retain::RUN_EVIDENCE {
        assert!(!Path::new(&format!("{run_dir}/{t}")).exists(), "{t}");
    }
    for t in crate::retain::ROOT_LIBRARY {
        assert!(Path::new(&format!("{root}/{t}")).exists(), "{t}");
    }
    assert!(Path::new(&first_scored).exists());
    assert!(Path::new(&cal).exists());

    // Phase 2b with library_input = false removes FASTA-built ROOT_LIBRARY not in inputs.
    cleanup_pass1_superseded_evidence(Retain::Evidence, &root, &run_dirs, false, &inputs);
    assert!(Path::new(&format!("{root}/fragment_library_precursors.parquet")).exists());
    assert!(!Path::new(&format!("{root}/fragment_library_fragments.parquet")).exists());
    assert!(Path::new(&format!("{root}/peptides.parquet")).exists());
    assert!(Path::new(&first_scored).exists());
    assert!(Path::new(&cal).exists());

    // Idempotent on repeat call: every removed path appears once in retain::plan.
    cleanup_pass1_superseded_evidence(Retain::Evidence, &root, &run_dirs, false, &inputs);
    let layout = crate::retain::Layout {
        experiment: true,
        runs: ["r0".to_string()].into_iter().collect(),
        second_pass: true,
        inputs,
    };
    let hashes = BTreeMap::new();
    let planned = crate::retain::plan(root_path, Retain::Evidence, &layout, &hashes)
        .unwrap()
        .unwrap();
    let paths: Vec<&str> = planned.removed.iter().map(|r| r.path.as_str()).collect();
    let unique: BTreeSet<&str> = paths.iter().copied().collect();
    assert_eq!(paths.len(), unique.len(), "duplicate entries: {paths:?}");
    assert!(unique.contains("peptidoforms.parquet"));
    assert!(unique.contains("fragment_library_precursors_deeplc.parquet"));
    assert!(unique.contains("fragment_library_fragments.parquet"));
    assert!(unique.contains("r0/run.pin"));
    assert!(unique.contains("r0/candidate_audit.parquet"));
    for t in crate::retain::RUN_EVIDENCE {
        let rel = format!("r0/{t}");
        assert!(unique.contains(rel.as_str()), "missing {rel}: {unique:?}");
    }
    assert!(!unique.contains("peptides.parquet"));
    assert!(!unique.contains("fragment_library_precursors.parquet"));
    // Early cleanup preserves `first_pass/scored_combined.parquet` on disk, while end-of-run
    // `retain::plan` under Retain::Evidence removes `first_pass/` as Class::Intermediate.
    assert!(unique.contains("first_pass/scored_combined.parquet"));
    assert!(!unique.contains("r0/cal.json"));

    crate::retain::begin(root_path);
    let _ = std::fs::remove_dir_all(root_path);
}

#[test]
fn estimate_overlap_bytes_scales_with_library_matcher_and_shards() {
    const GIB: u64 = 1 << 30;
    let base_fi = estimate_overlap_bytes_for(1_000, 10_000, true, false, 0, 32);
    assert_eq!(base_fi, 56 * 1_000 + 12 * 10_000 + 9 * GIB);

    let once_fi = estimate_overlap_bytes_for(1_000, 10_000, true, true, 0, 32);
    assert_eq!(once_fi - base_fi, 2 * 10_000);

    let bucketed = estimate_overlap_bytes_for(1_000, 10_000, false, true, 2, 64);
    assert_eq!(bucketed, 56 * 1_000 + 28 * 10_000 + 5 * GIB);

    let small_budget = estimate_overlap_bytes_for(10, 100, true, false, 0, 4);
    assert_eq!(small_budget, 56 * 10 + 12 * 100 + 3 * GIB);

    // Footer-only wrapper reads row counts without decoding payload columns.
    let prec = tmp("est_prec.parquet");
    let frag = tmp("est_frag.parquet");
    write_table(&prec, vec![Col::U32("id".into(), vec![0, 1, 2])]).unwrap();
    write_table(
        &frag,
        vec![Col::U32("id".into(), vec![0, 1, 2, 3, 4, 5, 6])],
    )
    .unwrap();
    let mut cfg = Config::default();
    cfg.search_seed.matcher = mumdia_core::config::MatcherKind::Fragindex;
    cfg.search_seed.count_fragments_once = false;
    cfg.rt_im_train.deeplc_predict_shards = 1;
    assert_eq!(
        estimate_overlap_bytes(&prec, &frag, &cfg, 16),
        56 * 3 + 12 * 7 + 3 * GIB
    );
    let _ = std::fs::remove_file(&prec);
    let _ = std::fs::remove_file(&frag);
}

#[test]
fn effective_groups_par_is_one_unless_window_groups_exceeds_one() {
    let mut cfg = Config::default();
    cfg.groups.window_groups = 1;
    cfg.groups.parallel = 8;
    assert_eq!(effective_groups_par(&cfg), 1);

    cfg.groups.window_groups = 4;
    cfg.groups.parallel = 0;
    assert_eq!(effective_groups_par(&cfg), 1);

    cfg.groups.parallel = 3;
    assert_eq!(effective_groups_par(&cfg), 3);
}

#[test]
fn incomplete_bootstrap_chain_triggers_on_retrace_or_skipped_q1_calibrate() {
    use mumdia_core::config::ZtSwitch;

    let mut cfg = Config::default();
    cfg.retrace.enabled = false;
    cfg.rt_im_train.q1_calibrate = ZtSwitch::Off;
    cfg.extract.q1_fragments = ZtSwitch::Off;
    cfg.features.q1_deconvolved = ZtSwitch::Off;
    assert!(!incomplete_bootstrap_chain(&cfg));

    cfg.retrace.enabled = true;
    assert!(incomplete_bootstrap_chain(&cfg));

    cfg.retrace.enabled = false;
    cfg.rt_im_train.q1_calibrate = ZtSwitch::On;
    assert!(incomplete_bootstrap_chain(&cfg));

    cfg.extract.q1_fragments = ZtSwitch::On;
    assert!(!incomplete_bootstrap_chain(&cfg));

    cfg.extract.q1_fragments = ZtSwitch::Off;
    cfg.features.q1_deconvolved = ZtSwitch::On;
    assert!(!incomplete_bootstrap_chain(&cfg));
}

#[test]
fn should_grow_retrace_readers_gates_on_enabled_chains_and_headroom() {
    const GIB: u64 = 1 << 30;
    assert!(!should_grow_retrace_readers(false, 4, Some(100 * GIB)));
    assert!(!should_grow_retrace_readers(true, 1, Some(100 * GIB)));
    assert!(!should_grow_retrace_readers(true, 4, None));
    assert!(!should_grow_retrace_readers(true, 4, Some(4 * GIB - 1)));
    assert!(should_grow_retrace_readers(true, 4, Some(4 * GIB)));
    assert!(grow_retrace_readers(false, 4).is_none());
    assert!(grow_retrace_readers(true, 1).is_none());
}

#[test]
fn measure_pinned_bytes_takes_max_of_logical_and_rss_delta() {
    assert_eq!(measure_pinned_bytes(Some(100), Some(150), 80), 80);
    assert_eq!(measure_pinned_bytes(Some(100), Some(250), 80), 150);
    assert_eq!(measure_pinned_bytes(Some(250), Some(100), 80), 80);
    assert_eq!(measure_pinned_bytes(None, Some(250), 80), 80);
    assert_eq!(measure_pinned_bytes(Some(100), None, 80), 80);
}

#[test]
fn second_pass_seed_slot_releases_on_last_seed_completion() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    struct Tracked(Arc<AtomicBool>);
    impl Drop for Tracked {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    let dropped = Arc::new(AtomicBool::new(false));
    let slot = CountdownSlot::new(Tracked(Arc::clone(&dropped)), 3);
    let h1 = slot.take_ref();
    let h2 = slot.take_ref();
    let h3 = slot.take_ref();
    assert!(!dropped.load(Ordering::SeqCst));
    assert!(!slot.is_empty());

    assert!(!slot.release(h1));
    assert!(!dropped.load(Ordering::SeqCst));
    assert!(!slot.is_empty());

    assert!(!slot.release(h2));
    assert!(!dropped.load(Ordering::SeqCst));
    assert!(!slot.is_empty());

    assert!(slot.release(h3));
    assert!(dropped.load(Ordering::SeqCst));
    assert!(slot.is_empty());
    assert!(slot.take_ref().is_none());
}

#[test]
fn fit_cross_run_opts_skips_discarded_pattern_fit_and_matches_full_fit() {
    const N_AX: usize = 21;
    const LOAD: [u32; 3] = [10, 13, 8];
    const PRED: [f32; 5] = [1.0, 0.85, 0.7, 0.55, 0.4];
    const SHAPE: [u32; 5] = [100, 80, 45, 18, 5];
    const CANDS: [u32; 4] = [10, 20, 30, 40];

    let mut qcfg = Config::default().quant;
    qcfg.fragment_selection = mumdia_core::config::FragmentSelection::PatternFit;
    qcfg.fixed_scan_halfwidth = 2;
    qcfg.q_filter = QuantQColumn::PsmQ;
    qcfg.baseline_subtract = mumdia_core::config::BaselineSubtract::Auto;

    let axis: Vec<f32> = (0..N_AX).map(|t| (100.0 + 2.0 * t as f64) as f32).collect();
    let mut paths: Vec<String> = Vec::with_capacity(3);
    let mut cleanup: Vec<String> = Vec::new();
    for (r, &load) in LOAD.iter().enumerate() {
        let scored = tmp(&format!("pat_scored_{r}.parquet"));
        let chrom = tmp(&format!("pat_chrom_{r}.parquet"));
        let frag = tmp(&format!("pat_frag_{r}.parquet"));
        let n = CANDS.len();
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), CANDS.to_vec()),
                Col::U32("base_peptide_id".into(), CANDS.to_vec()),
                Col::Str(
                    "peptidoform".into(),
                    CANDS.iter().map(|c| format!("P{c}")).collect(),
                ),
                Col::I32("charge".into(), vec![2; n]),
                Col::Str("label".into(), vec!["target".into(); n]),
                Col::Str("protein_group".into(), vec!["PG".into(); n]),
                Col::F64("q_value".into(), vec![0.0; n]),
                Col::F64("peptide_q_value".into(), vec![0.0; n]),
                Col::F64("apex_rt".into(), vec![120.0; n]),
            ],
        )
        .unwrap();
        let (mut cid, mut name, mut rt, mut it, mut pr) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for &c in &CANDS {
            for (f, &pred) in PRED.iter().enumerate() {
                let p = (pred as f64 * 100.0).round() as u32;
                let vals: Vec<f32> = (0..N_AX)
                    .map(|t| {
                        let d = t.abs_diff(10);
                        let h = SHAPE.get(d).copied().unwrap_or(0);
                        let mut v = load * p * h;
                        v += 10 + ((r as u32 * 7 + f as u32 * 13 + t as u32 * 3 + c) % 11) * 10;
                        v as f32
                    })
                    .collect();
                cid.push(c);
                name.push(format!("f{f}"));
                rt.push(axis.clone());
                it.push(vals);
                pr.push(pred);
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
        quant::run(quant::QuantParams {
            psms_scored: &scored,
            chromatograms: &[ChromTable::whole(&chrom)],
            out_peptide: None,
            out_protein: None,
            out_fragment: Some(&frag),
            out_peak_bounds: None,
            out_quant_fragments: None,
            cfg: &qcfg,
            config_hash: "test",
            cross_run: None,
            export_cross_run: true,
            first_pass_ids: None,
            confidence_first_pass_ids: None,
            pattern_fragments: None,
            q1: None,
        })
        .unwrap();
        cleanup.push(scored);
        cleanup.push(chrom);
        cleanup.push(format!("{frag}.report.json"));
        cleanup.push(frag.clone());
        paths.push(frag);
    }

    let full = quant::fit_cross_run(&paths, &qcfg).unwrap();
    let mut no_pat = quant::fit_cross_run_opts(&paths, &qcfg, false).unwrap();
    assert!(full.pattern.is_some());
    assert!(no_pat.pattern.is_none());
    assert_eq!(no_pat.weights, full.weights);
    assert_eq!(no_pat.background, full.background);
    assert_eq!(no_pat.halfwidth, full.halfwidth);
    assert_eq!(no_pat.baseline_auto, full.baseline_auto);

    no_pat.pattern = crate::stages::quant_pattern::fit_pattern_with_options(
        &paths,
        qcfg.snr_rule(),
        qcfg.pattern_coelution_weight,
        qcfg.uses_elution_kernel() || qcfg.pattern_edge_baseline,
        qcfg.quant_confidence,
        qcfg.pattern_frag_cal,
    )
    .unwrap();
    assert_eq!(no_pat.pattern, full.pattern);

    for p in cleanup {
        let _ = std::fs::remove_file(&p);
    }
}

#[test]
fn apply_pass2_cohort_floor_respects_run_count_and_explicit_overrides() {
    // 1) Small cohort (< 32 runs): untouched even if estimated rows > 25M.
    let cfg = Config::from_json("{}").unwrap();
    let mut cfg2 = cfg.clone();
    cfg2.apply_second_pass_extract(true);
    let (s, sup, adv) = apply_pass2_cohort_floor(&cfg, &mut cfg2, 3, 10_000_000, true);
    assert_eq!((s, sup, adv), (false, false, true));
    assert_eq!(cfg2.extract.gate_min_score, 0.0);
    assert_eq!(cfg2.extract.gate_support_min, Some(0.0));

    // 2) Small rows (<= 25M) on large cohort (>= 32 runs): untouched, no advisory.
    let mut cfg2 = cfg.clone();
    cfg2.apply_second_pass_extract(true);
    let (s, sup, adv) = apply_pass2_cohort_floor(&cfg, &mut cfg2, 50, 500_000, true);
    assert_eq!((s, sup, adv), (false, false, false));
    assert_eq!(cfg2.extract.gate_min_score, 0.0);
    assert_eq!(cfg2.extract.gate_support_min, Some(0.0));

    // 3) >= 32 runs and > 25M rows, non-explicit defaults on IM data: floors applied.
    let mut cfg2 = cfg.clone();
    cfg2.apply_second_pass_extract(true);
    let (s, sup, adv) = apply_pass2_cohort_floor(&cfg, &mut cfg2, 32, 1_000_000, true);
    assert_eq!((s, sup, adv), (true, true, false));
    assert_eq!(cfg2.extract.gate_min_score, 0.25);
    assert_eq!(cfg2.extract.gate_support_min, Some(0.50));

    // 4) >= 32 runs and > 25M rows, non-IM data: score floor applied, support floor untouched.
    let mut cfg2 = cfg.clone();
    cfg2.apply_second_pass_extract(false);
    let (s, sup, adv) = apply_pass2_cohort_floor(&cfg, &mut cfg2, 32, 1_000_000, false);
    assert_eq!((s, sup, adv), (true, false, false));
    assert_eq!(cfg2.extract.gate_min_score, 0.25);

    // 5) Explicit second_pass_gate_min_score = 0.0 and explicit support gate are preserved.
    let explicit = Config::from_json(
        r#"{"mbr":{"second_pass_gate_min_score":0.0,"second_pass_gate_support_min":0.1}}"#,
    )
    .unwrap();
    let mut cfg2 = explicit.clone();
    cfg2.apply_second_pass_extract(true);
    let (s, sup, adv) = apply_pass2_cohort_floor(&explicit, &mut cfg2, 40, 1_000_000, true);
    assert_eq!((s, sup, adv), (false, false, true));
    assert_eq!(cfg2.extract.gate_min_score, 0.0);
    assert_eq!(cfg2.extract.gate_support_min, Some(0.1));
}

#[test]
fn build_first_pass_ids_matches_quant_first_pass_ids_of_run() {
    use crate::stages::second_pass::AcceptedBySource;

    let check = |n_runs: usize, entry_of: &[u32], pairs: &[(u32, u32)]| {
        let mut sorted_pairs = pairs.to_vec();
        sorted_pairs.sort_unstable();
        sorted_pairs.dedup();
        let accepted = AcceptedBySource::from_sorted_pairs(sorted_pairs.into_iter());
        let got = build_first_pass_ids(n_runs, entry_of, &accepted);
        let expected: Vec<std::collections::BTreeSet<u32>> = (0..n_runs)
            .map(|i| quant::first_pass_ids_of_run(entry_of, accepted.of_source(i as u32)))
            .collect();
        assert_eq!(got, expected);
    };

    // Empty / n_runs == 0.
    check(0, &[], &[]);
    check(0, &[10, 20], &[(0, 10)]);
    check(3, &[], &[(0, 10), (2, 20)]);
    check(3, &[10, 20, 10], &[]);

    // Out-of-range source >= n_runs, duplicate entries (target + decoy sharing `entry`),
    // and multi-run non-contiguous hits.
    check(
        4,
        &[10, 20, 10, 30, 20, 40, 30, 50],
        &[
            (0, 10),
            (0, 30),
            (0, 999),
            (1, 20),
            (1, 50),
            (3, 10),
            (3, 20),
            (3, 30),
            (3, 40),
            (7, 10),
        ],
    );
}

#[test]
fn release_second_pass_lookup_state_clears_heavy_fields_but_preserves_manifest_metadata() {
    use crate::stages::second_pass::{AcceptedBySource, EmpiricalLibrary};

    let lib = EmpiricalLibrary {
        precursors: "lib/p.parquet".into(),
        fragments: "lib/f.parquet".into(),
        fragments_predicted: None,
        entries: 42,
        targets: 42,
        decoys: 40,
        fragment_rows: 500,
        reference_source: Some(1),
        runs_aligned: 3,
        runs_unaligned: 0,
        entries_from_winner: 2,
        entries_without_decoy: 2,
        median_observations: 2.0,
        q: 0.01,
        im: None,
        diagnostics: None,
        run_rt_summary: Default::default(),
        run_rt: Default::default(),
        run_im: Default::default(),
        dir: "lib".into(),
        entry_ids: vec![1, 2, 3],
        entry_of: vec![1, 2, 1, 3],
        first_pass_accepted: AcceptedBySource::from_sorted_pairs(
            [(0u32, 1u32), (1, 2), (2, 3)].into_iter(),
        ),
    };
    let before_json = serde_json::to_value(&lib).unwrap();
    let mut second = Some(SecondPassOut {
        competed: vec!["r0/comp.parquet".into(), "r1/comp.parquet".into()],
        chroms: vec![ChromTable::whole("r0/chrom.parquet")],
        library: lib,
        psms_extracted: vec!["r0/psms.parquet".into()],
        has_im: false,
    });

    release_second_pass_lookup_state(&mut second);
    let sp = second.as_ref().expect("second remains Some");
    assert!(sp.competed.is_empty());
    assert!(sp.chroms.is_empty());
    assert!(sp.psms_extracted.is_empty());
    assert!(sp.library.entry_ids.is_empty());
    assert!(sp.library.entry_of.is_empty());
    assert!(sp.library.first_pass_accepted.is_empty());
    assert_eq!(sp.library.precursors, "lib/p.parquet");
    assert_eq!(sp.library.fragments, "lib/f.parquet");
    assert_eq!(sp.library.targets, 42);
    assert_eq!(sp.library.entries, 42);
    assert_eq!(serde_json::to_value(&sp.library).unwrap(), before_json);
}

#[test]
fn explicit_quant_plan_bounds_concurrency_from_memory_reading() {
    const G: u64 = 1 << 30;
    // Serial or single run always returns serial `(1, None)`.
    assert_eq!(
        explicit_quant_plan(1, 4, 64, Some((G, G, 64 * G))),
        crate::sched::RunConcurrency {
            par: 1,
            pool_threads: None,
        }
    );
    assert_eq!(
        explicit_quant_plan(4, 1, 64, Some((G, G, 64 * G))),
        crate::sched::RunConcurrency {
            par: 1,
            pool_threads: None,
        }
    );
    // Unreadable memory reading falls back conservatively to serial.
    assert_eq!(
        explicit_quant_plan(4, 4, 64, None),
        crate::sched::RunConcurrency {
            par: 1,
            pool_threads: None,
        }
    );
    // Tight available headroom clamps explicit `par = 4` down to `1`.
    let tight = explicit_quant_plan(4, 4, 64, Some((8 * G, 4 * G, 6 * G)));
    assert_eq!(tight.par, 1);
    assert_eq!(tight.pool_threads, Some(64));
    // Generous headroom honours explicit `par = 4` with per-slot pool width `64 / 4 = 16`.
    let generous = explicit_quant_plan(4, 8, 64, Some((G, G, 64 * G)));
    assert_eq!(
        generous,
        crate::sched::RunConcurrency {
            par: 4,
            pool_threads: Some(16),
        }
    );
}
