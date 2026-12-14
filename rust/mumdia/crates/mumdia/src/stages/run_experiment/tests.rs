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
