//! Standalone + determinism tests (docs/14_build_test_deploy_gotchas.md).
//! Craft a tiny library and MS2 set by hand, then drive the extract -> features
//! -> compete -> rescore chain directly on files, asserting the planted target
//! is recovered and the output is reproducible.

use mumdia::spectra::Ms1Scan;
use mumdia::stages;
use mumdia_core::config::Config;
use mumdia_core::types::Ms2Scan;
use mumdia_io::table::{write_table, Col, Table, TableFile};

fn tmp(name: &str) -> String {
    // Unique per call: cargo runs tests concurrently in one process, and several
    // tests craft files with the same logical name (ms2.parquet, ...). A shared
    // path made them race (a half-written file read by another test). A
    // per-process dir + atomic counter gives every call its own file.
    use std::sync::atomic::{AtomicU64, Ordering};
    static CTR: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!("mumdia_pipeline_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = CTR.fetch_add(1, Ordering::Relaxed);
    dir.join(format!("{n}_{name}"))
        .to_str()
        .unwrap()
        .to_string()
}

/// Two candidates in the same isolation window: a target whose three fragments
/// are planted in several consecutive scans, and a decoy with no matching peaks.
fn craft_library() -> (String, String) {
    craft_library_inner(false)
}

/// `share_fragment`: give the decoy the target's `y3` m/z instead of its own, so the two
/// candidates claim the SAME observed peak. Only the peak-claim tests want this; the
/// default library keeps the two candidates disjoint, which is what "a decoy with no
/// matching peaks" above means.
fn craft_library_inner(share_fragment: bool) -> (String, String) {
    let decoy_y3 = if share_fragment { 300.2 } else { 350.8 };
    craft_library_decoy_mz([250.7, decoy_y3, 450.9], "")
}

/// [`craft_library`] with the decoy's three fragment m/z given, written under file names
/// carrying `tag` (empty: the default library's names).
fn craft_library_decoy_mz(decoy_mz: [f64; 3], tag: &str) -> (String, String) {
    let prec = tmp(&format!("lib_prec{tag}.parquet"));
    let frag = tmp(&format!("lib_frag{tag}.parquet"));
    write_table(
        &prec,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::U32("peptidoform_id".into(), vec![0, 1]),
            Col::U32("base_peptide_id".into(), vec![0, 0]),
            Col::Str(
                "peptidoform".into(),
                vec!["PEPTIDEK".into(), "EDITPEPK".into()],
            ),
            Col::I32("charge".into(), vec![2, 2]),
            Col::F64("precursor_mz".into(), vec![500.0, 500.0]),
            Col::F32("predicted_irt".into(), vec![10.0, 10.0]),
            Col::Str("label".into(), vec!["target".into(), "decoy".into()]),
            Col::Str("protein".into(), vec!["P1".into(), "DECOY_P1".into()]),
            Col::I32("n_fragments".into(), vec![3, 3]),
        ],
    )
    .unwrap();
    write_table(
        &frag,
        vec![
            Col::U32("candidate_id".into(), vec![0, 0, 0, 1, 1, 1]),
            Col::F64(
                "mz".into(),
                vec![200.1, 300.2, 400.3, decoy_mz[0], decoy_mz[1], decoy_mz[2]],
            ),
            Col::F32(
                "predicted_intensity".into(),
                vec![1.0, 0.8, 0.6, 1.0, 0.8, 0.6],
            ),
            Col::Str(
                "name".into(),
                vec![
                    "b2".into(),
                    "y3".into(),
                    "y4".into(),
                    "b2".into(),
                    "y3".into(),
                    "y4".into(),
                ],
            ),
            Col::Str(
                "ion_type".into(),
                vec![
                    "b".into(),
                    "y".into(),
                    "y".into(),
                    "b".into(),
                    "y".into(),
                    "y".into(),
                ],
            ),
            Col::I32("ordinal".into(), vec![2, 3, 4, 2, 3, 4]),
            Col::I32("frag_charge".into(), vec![1, 1, 1, 1, 1, 1]),
        ],
    )
    .unwrap();
    (prec, frag)
}

/// MS2 scans: five consecutive scans in one window carrying the target's three
/// fragments; the decoy's fragments never appear.
fn craft_ms2() -> String {
    craft_ms2_with_decoy(false)
}

/// Variant used by the full rescoring test. A valid target-decoy FDR calculation
/// requires at least one extracted example of each label.
fn craft_ms2_with_decoy(include_decoy: bool) -> String {
    let path = tmp("ms2.parquet");
    let n = 5;
    let scan_index: Vec<u32> = (0..n).collect();
    let id: Vec<String> = (0..n).map(|i| format!("scan={i}")).collect();
    let rt: Vec<f64> = (0..n).map(|i| 100.0 + 10.0 * i as f64).collect();
    let win_id = vec![0u32; n as usize];
    let target = vec![500.0; n as usize];
    let lower = vec![498.0; n as usize];
    let upper = vec![502.0; n as usize];
    let pmz: Vec<Option<f64>> = vec![Some(500.0); n as usize];
    let pz: Vec<Option<i32>> = vec![None; n as usize];
    // each scan: target's three fragments plus a couple of noise peaks
    let mz: Vec<Vec<f32>> = (0..n)
        .map(|_| {
            if include_decoy {
                vec![120.0, 200.1, 250.7, 300.2, 350.8, 400.3, 450.9, 600.0]
            } else {
                vec![120.0, 200.1, 300.2, 400.3, 600.0]
            }
        })
        .collect();
    let inten: Vec<Vec<f32>> = (0..n)
        .map(|i| {
            let a = 1000.0 + 100.0 * i as f32;
            if include_decoy {
                vec![50.0, a, a * 0.7, a * 0.8, a * 0.56, a * 0.6, a * 0.42, 40.0]
            } else {
                vec![50.0, a, a * 0.8, a * 0.6, 40.0]
            }
        })
        .collect();
    // Written in DESCENDING retention time. Every consumer reads these scans through
    // `spectra::load_ms2`, which sorts by `rt_seconds` before returning, so the decoded
    // order is the ascending one either way and no assertion in this file depends on the
    // file order. Writing them out of order is what makes that sort load-bearing: with an
    // already-ascending fixture a stage that re-sorted, filtered or reversed the scans
    // would be indistinguishable from one that did not, and the grouped search now lends
    // ONE decoded buffer to every band, so scan order is a cross-band invariant rather
    // than a per-stage detail.
    let rev = |v: Vec<Vec<f32>>| v.into_iter().rev().collect::<Vec<_>>();
    write_table(
        &path,
        vec![
            Col::U32(
                "scan_index".into(),
                scan_index.into_iter().rev().collect::<Vec<_>>(),
            ),
            Col::Str("id".into(), id.into_iter().rev().collect::<Vec<_>>()),
            Col::F64(
                "rt_seconds".into(),
                rt.into_iter().rev().collect::<Vec<_>>(),
            ),
            Col::U32("window_id".into(), win_id),
            Col::F64("window_target".into(), target),
            Col::F64("window_lower".into(), lower),
            Col::F64("window_upper".into(), upper),
            Col::OptF64("precursor_mz".into(), pmz),
            Col::OptI32("precursor_charge".into(), pz),
            Col::ListF32("mz".into(), rev(mz)),
            Col::ListF32("intensity".into(), rev(inten)),
        ],
    )
    .unwrap();
    path
}

fn craft_windows() -> String {
    let path = tmp("windows.parquet");
    write_table(
        &path,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::F64("rt_pred_cal".into(), vec![120.0, 120.0]),
            Col::F64("rt_lo".into(), vec![90.0, 90.0]),
            Col::F64("rt_hi".into(), vec![150.0, 150.0]),
            Col::OptF64("im_pred_cal".into(), vec![None, None]),
            Col::OptF64("im_lo".into(), vec![None, None]),
            Col::OptF64("im_hi".into(), vec![None, None]),
        ],
    )
    .unwrap();
    path
}

fn run_extract(prec: &str, frag: &str, ms2: &str, win: &str, tag: &str) -> (String, String) {
    run_extract_on(prec, frag, ms2, win, tag, None)
}

/// [`run_extract`], optionally on a library the caller loaded (`SharedLibrary`).
fn run_extract_on(
    prec: &str,
    frag: &str,
    ms2: &str,
    win: &str,
    tag: &str,
    library: Option<(&str, &str)>,
) -> (String, String) {
    let mut cfg = Config::default();
    // The per-scan apex these crafted runs are written against. The default `"auto"` is 5
    // for spectra without an instrument record, and a centred rolling sum over this
    // five-scan peak moves the apex to its middle.
    cfg.extract.apex_count_window = 1;
    let psms = tmp(&format!("psms_{tag}.parquet"));
    let chrom = tmp(&format!("chrom_{tag}.parquet"));
    let shared =
        library.map(|(p, f)| stages::extract::SharedLibrary::load(p, f, &cfg.extract).unwrap());
    stages::extract::run(stages::extract::ExtractParams {
        precursor_span: None,
        fragment_offset: None,
        rt_windows: None,
        retrace_skeleton: None,
        library: shared.as_ref(),
        trace_pad: None,
        chrom_im: false,
        sibling_bands: 1,
        scans: None,
        ms2,
        library_precursors: prec,
        library_fragments: frag,
        run_windows: win,
        ms1: None,
        mass_cal: None,
        out_psms: &psms,
        out_chrom: &chrom,
        restrict_candidates: None,
        cfg: &cfg.extract,
        config_hash: "test",
    })
    .unwrap();
    (psms, chrom)
}

/// A library the orchestrator loaded once (`run-experiment`'s concurrent chains) gives the
/// bytes of the extract's own load, and one loaded for other tables is not used.
#[test]
fn a_shared_library_leaves_the_extract_bytes_alone() {
    let (prec, frag) = craft_library();
    let ms2 = craft_ms2();
    let win = craft_windows();
    let h = |p: &str| mumdia_io::hash::blake3_file(p).unwrap();
    let (psms, chrom) = run_extract(&prec, &frag, &ms2, &win, "own");
    let (psms_s, chrom_s) = run_extract_on(&prec, &frag, &ms2, &win, "lent", Some((&prec, &frag)));
    assert_eq!(h(&psms), h(&psms_s));
    assert_eq!(h(&chrom), h(&chrom_s));
    // The same tables under another path: loaded for a different library, so ignored.
    let other = tmp("shared_other_prec.parquet");
    std::fs::copy(&prec, &other).unwrap();
    let (psms_o, chrom_o) =
        run_extract_on(&prec, &frag, &ms2, &win, "other", Some((&other, &frag)));
    assert_eq!(h(&psms), h(&psms_o));
    assert_eq!(h(&chrom), h(&chrom_o));
}

#[test]
fn extract_recovers_planted_target_and_is_deterministic() {
    let (prec, frag) = craft_library();
    let ms2 = craft_ms2();
    let win = craft_windows();

    let (psms1, _c1) = run_extract(&prec, &frag, &ms2, &win, "a");
    let (psms2, _c2) = run_extract(&prec, &frag, &ms2, &win, "b");

    let t1 = Table::read(&psms1).unwrap();
    let t2 = Table::read(&psms2).unwrap();
    // The target (candidate 0) is accepted; the decoy (1) is not.
    let cids1 = t1.u32("candidate_id").unwrap();
    assert!(
        cids1.contains(&0),
        "target candidate not extracted: {cids1:?}"
    );
    assert!(!cids1.contains(&1), "decoy should not be extracted");
    // Deterministic: same rows and apex across two runs.
    assert_eq!(
        t1.u32("candidate_id").unwrap(),
        t2.u32("candidate_id").unwrap()
    );
    assert_eq!(t1.f64("apex_rt").unwrap(), t2.f64("apex_rt").unwrap());
    // Apex should be the last (most intense) scan at rt 140.
    let apex = t1.f64("apex_rt").unwrap();
    assert_eq!(apex[0], 140.0);
}

/// `extract.windows_in_flight` is a memory knob only: probing the isolation windows one, two,
/// three or all at a time writes the same `psms_extracted` and chromatogram bytes. Extract
/// halves its default on library-fallback RT windows (`RtWindows::library_fallback`), which
/// rests on this. Six windows of six candidates each, every candidate's three fragments
/// planted in eight scans of its window, so every batch boundary falls between candidates
/// that hold evidence.
#[test]
fn windows_in_flight_leave_the_extract_bytes_alone() {
    let (n_win, per_win, n_scan) = (6usize, 6usize, 8usize);
    let n = n_win * per_win;
    let prec = tmp("wif_prec.parquet");
    let frag = tmp("wif_frag.parquet");
    let ms2 = tmp("wif_ms2.parquet");
    let win = tmp("wif_windows.parquet");
    let centre = |w: usize| 500.0 + 10.0 * w as f64;
    let frag_mz = |c: usize, k: usize| 200.0 + 0.37 * c as f64 + 100.3 * k as f64;
    let ratio = [1.0f32, 0.8, 0.6];
    write_table(
        &prec,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::U32("peptidoform_id".into(), (0..n as u32).collect()),
            Col::U32("base_peptide_id".into(), (0..n as u32).collect()),
            Col::Str(
                "peptidoform".into(),
                (0..n).map(|c| format!("PEP{c}K")).collect(),
            ),
            Col::I32("charge".into(), vec![2; n]),
            Col::F64(
                "precursor_mz".into(),
                (0..n)
                    .map(|c| centre(c / per_win) + 0.01 * (c % per_win) as f64)
                    .collect(),
            ),
            Col::F32("predicted_irt".into(), vec![10.0; n]),
            Col::Str(
                "label".into(),
                (0..n)
                    .map(|c| if c % 2 == 0 { "target" } else { "decoy" }.to_string())
                    .collect(),
            ),
            Col::Str("protein".into(), (0..n).map(|c| format!("P{c}")).collect()),
            Col::I32("n_fragments".into(), vec![3; n]),
        ],
    )
    .unwrap();
    write_table(
        &frag,
        vec![
            Col::U32(
                "candidate_id".into(),
                (0..n as u32).flat_map(|c| [c; 3]).collect(),
            ),
            Col::F64(
                "mz".into(),
                (0..n)
                    .flat_map(|c| (0..3).map(move |k| frag_mz(c, k)))
                    .collect(),
            ),
            Col::F32(
                "predicted_intensity".into(),
                (0..n).flat_map(|_| ratio).collect(),
            ),
            Col::Str(
                "name".into(),
                (0..n)
                    .flat_map(|_| ["b2", "y3", "y4"].map(String::from))
                    .collect(),
            ),
            Col::Str(
                "ion_type".into(),
                (0..n)
                    .flat_map(|_| ["b", "y", "y"].map(String::from))
                    .collect(),
            ),
            Col::I32("ordinal".into(), (0..n).flat_map(|_| [2, 3, 4]).collect()),
            Col::I32("frag_charge".into(), vec![1; 3 * n]),
        ],
    )
    .unwrap();
    // One scan per (cycle, window), cycles 10 s apart; a candidate's fragments rise and fall
    // over the eight cycles, scaled per candidate so the apexes differ.
    let (mut rts, mut wids, mut targets) = (Vec::new(), Vec::new(), Vec::new());
    let (mut mzs, mut ints): (Vec<Vec<f32>>, Vec<Vec<f32>>) = (Vec::new(), Vec::new());
    for k in 0..n_scan {
        for w in 0..n_win {
            rts.push(100.0 + 10.0 * k as f64 + 0.1 * w as f64);
            wids.push(w as u32);
            targets.push(centre(w));
            let shape = 1.0 + (k as f32 - 4.0).abs().mul_add(-0.2, 1.0);
            let (mut mz, mut it) = (Vec::new(), Vec::new());
            for c in w * per_win..(w + 1) * per_win {
                for (f, r) in ratio.iter().enumerate() {
                    mz.push(frag_mz(c, f) as f32);
                    it.push(1000.0 * (1 + c % per_win) as f32 * shape * r);
                }
            }
            let mut order: Vec<usize> = (0..mz.len()).collect();
            order.sort_by(|&a, &b| mz[a].total_cmp(&mz[b]));
            mzs.push(order.iter().map(|&i| mz[i]).collect());
            ints.push(order.iter().map(|&i| it[i]).collect());
        }
    }
    let ns = rts.len();
    write_table(
        &ms2,
        vec![
            Col::U32("scan_index".into(), (0..ns as u32).collect()),
            Col::Str("id".into(), (0..ns).map(|i| format!("scan={i}")).collect()),
            Col::F64("rt_seconds".into(), rts),
            Col::U32("window_id".into(), wids),
            Col::F64(
                "window_lower".into(),
                targets.iter().map(|t| t - 2.0).collect(),
            ),
            Col::F64(
                "window_upper".into(),
                targets.iter().map(|t| t + 2.0).collect(),
            ),
            Col::F64("window_target".into(), targets),
            Col::OptF64("precursor_mz".into(), vec![None; ns]),
            Col::OptI32("precursor_charge".into(), vec![None; ns]),
            Col::ListF32("mz".into(), mzs),
            Col::ListF32("intensity".into(), ints),
        ],
    )
    .unwrap();
    write_table(
        &win,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::F64("rt_pred_cal".into(), vec![140.0; n]),
            Col::F64("rt_lo".into(), vec![90.0; n]),
            Col::F64("rt_hi".into(), vec![200.0; n]),
            Col::OptF64("im_pred_cal".into(), vec![None; n]),
            Col::OptF64("im_lo".into(), vec![None; n]),
            Col::OptF64("im_hi".into(), vec![None; n]),
        ],
    )
    .unwrap();
    let extract = |in_flight: Option<usize>| -> (Vec<u8>, Vec<u8>, usize) {
        let mut cfg = Config::default();
        cfg.extract.apex_count_window = 1;
        cfg.extract.windows_in_flight = in_flight;
        let tag = in_flight.map_or("default".to_string(), |k| k.to_string());
        let psms = tmp(&format!("wif_psms_{tag}.parquet"));
        let chrom = tmp(&format!("wif_chrom_{tag}.parquet"));
        stages::extract::run(stages::extract::ExtractParams {
            precursor_span: None,
            fragment_offset: None,
            rt_windows: None,
            retrace_skeleton: None,
            library: None,
            trace_pad: None,
            chrom_im: false,
            sibling_bands: 1,
            scans: None,
            ms2: &ms2,
            library_precursors: &prec,
            library_fragments: &frag,
            run_windows: &win,
            ms1: None,
            mass_cal: None,
            out_psms: &psms,
            out_chrom: &chrom,
            restrict_candidates: None,
            cfg: &cfg.extract,
            config_hash: "test",
        })
        .unwrap();
        let rows = Table::read(&psms).unwrap().nrows;
        (
            std::fs::read(&psms).unwrap(),
            std::fs::read(&chrom).unwrap(),
            rows,
        )
    };
    let (psms, chrom, rows) = extract(Some(n_win));
    assert!(
        rows > 2 * per_win,
        "candidates of several windows must be accepted, or no batch boundary is crossed: {rows}"
    );
    for k in [Some(1), Some(2), Some(3), None] {
        let (p, c, _) = extract(k);
        assert!(
            p == psms,
            "{k:?} windows in flight moved a psms_extracted byte"
        );
        assert!(
            c == chrom,
            "{k:?} windows in flight moved a chromatogram byte"
        );
    }
}

#[test]
fn features_compete_rescore_run_on_crafted_input() {
    let (prec, frag) = craft_library();
    let ms2 = craft_ms2_with_decoy(true);
    let win = craft_windows();
    let (psms, chrom) = run_extract(&prec, &frag, &ms2, &win, "frc");

    let mut cfg = Config::default();
    // `features.emit_pin` is opt-in now: no MuMDIA stage reads the file (rescore builds
    // its own PIN) and it is a ~5.4 GB text write per run on a real library. This test
    // asserts the PIN's header format, so it asks for the artifact explicitly rather
    // than depending on a default whose point is that it costs nothing when unused.
    cfg.features.emit_pin = true;
    let feats = tmp("features.parquet");
    let pin = tmp("run.pin");
    stages::features::run(stages::features::FeaturesParams {
        psms: &psms,
        chromatograms: &chrom,
        seed: None,
        out: &feats,
        out_pin: &pin,
        cfg: &cfg.features,
        q1_tolerances: None,
    })
    .unwrap();
    // PIN header exists.
    let pin_text = std::fs::read_to_string(&pin).unwrap();
    assert!(pin_text.starts_with("SpecId\tLabel\tScanNr"));

    let competed = tmp("competed.parquet");
    stages::compete::run(stages::compete::CompeteParams {
        features: &feats,
        out: &competed,
        cfg: &cfg.compete,
        features_hash: None,
    })
    .unwrap();

    let scored = tmp("scored.parquet");
    stages::rescore::run(stages::rescore::RescoreParams {
        competed: &[competed],
        sources: None,
        out: &scored,
        work_dir: &tmp("rescore_work"),
        script_dir: "scripts",
        cfg: &cfg.rescore,
        config_hash: "test",
        shadow: None,
    })
    .unwrap();
    let t = Table::read(&scored).unwrap();
    assert!(t.nrows >= 1);
    assert!(t.column_names().contains(&"q_value".to_string()));
}

/// `w` is what an orchestrator records in the manifest for `path` without reading the
/// file again (docs/03 "Each artifact is hashed once"), so it must be the hash of the file
/// at that path and the hash and row count its report records.
fn assert_written(w: &mumdia_io::report::Written, path: &str) {
    assert_eq!(
        w.content_hash,
        mumdia_io::hash::blake3_file(path).unwrap(),
        "{path}"
    );
    let rep: mumdia_io::report::ArtifactReport =
        mumdia_io::json::read_json(&format!("{path}.report.json")).unwrap();
    assert_eq!(w.content_hash, rep.content_hash, "{path}");
    assert_eq!(w.rows, rep.rows, "{path}");
}

/// The library-build stages, digest to predict-frag with the native predictors. The
/// predict-frag pair is returned as (precursors, fragments); the two files differ, so a
/// swap in that order fails here rather than only in the smoke run.
#[test]
fn library_build_stages_return_the_hashes_of_the_files_they_wrote() {
    let fasta = tmp("tiny.fasta");
    std::fs::write(
        &fasta,
        ">sp|P1|PROT1\nMPEPTIDEKLVNELTEFAKTCVADESHAGCEKSLHTLFGDELCK\n\
         >sp|P2|PROT2\nMAGVLTDLQKRSSLLNELSASSGYRK\n",
    )
    .unwrap();
    let cfg = Config::default();
    let peptides = tmp("peptides.parquet");
    let wd = stages::digest::run_hashed(stages::digest::DigestParams {
        fasta: &fasta,
        out: &peptides,
        cfg: &cfg.digest,
        rng_seed: cfg.rng_seed,
        protein_n_term: cfg.peptidoforms.has_protein_n_term_rule(),
    })
    .unwrap();
    assert!(wd.rows > 0);
    assert_written(&wd, &peptides);

    let pforms = tmp("peptidoforms.parquet");
    let wp = stages::peptidoforms::run_hashed(stages::peptidoforms::PeptidoformsParams {
        peptides: &peptides,
        out: &pforms,
        cfg: &cfg.peptidoforms,
    })
    .unwrap();
    assert!(wp.rows > 0);
    assert_written(&wp, &pforms);

    let prec = tmp("lib_precursors_hashed.parquet");
    let frag = tmp("lib_fragments_hashed.parquet");
    let (wprec, wfrag) =
        stages::predict_frag::run_hashed(stages::predict_frag::PredictFragParams {
            rt_placeholder: false,
            peptidoforms: &pforms,
            out_precursors: &prec,
            out_fragments: &frag,
            cfg: &cfg.predict_frag,
            work_dir: &tmp("predict_frag_work"),
            run_has_im: false,
        })
        .unwrap();
    assert_written(&wprec, &prec);
    assert_written(&wfrag, &frag);
    assert_ne!(wprec.content_hash, wfrag.content_hash);
}

/// The search stages from extract to quant through their `run_hashed` entry points,
/// chained as the orchestrators chain them: compete receives the features hash, and quant
/// writes all three of its tables. Each returned value must describe its own file.
#[test]
fn search_stages_return_the_hashes_of_the_files_they_wrote() {
    let (prec, frag) = craft_library();
    let ms2 = craft_ms2_with_decoy(true);
    let win = craft_windows();
    let cfg = Config::default();

    let psms = tmp("psms_hashed.parquet");
    let chrom = tmp("chrom_hashed.parquet");
    let (wpsms, wchrom) = stages::extract::run_hashed(stages::extract::ExtractParams {
        precursor_span: None,
        fragment_offset: None,
        sibling_bands: 1,
        rt_windows: None,
        retrace_skeleton: None,
        library: None,
        trace_pad: None,
        chrom_im: false,
        scans: None,
        ms2: &ms2,
        library_precursors: &prec,
        library_fragments: &frag,
        run_windows: &win,
        ms1: None,
        mass_cal: None,
        out_psms: &psms,
        out_chrom: &chrom,
        restrict_candidates: None,
        cfg: &cfg.extract,
        config_hash: "test",
    })
    .unwrap();
    assert!(wpsms.rows >= 1);
    assert_written(&wpsms, &psms);
    assert_written(&wchrom, &chrom);
    assert_ne!(wpsms.content_hash, wchrom.content_hash);

    let feats = tmp("features_hashed.parquet");
    let wfeat = stages::features::run_hashed(stages::features::FeaturesParams {
        psms: &psms,
        chromatograms: &chrom,
        seed: None,
        out: &feats,
        out_pin: &tmp("hashed.pin"),
        cfg: &cfg.features,
        q1_tolerances: None,
    })
    .unwrap();
    assert_written(&wfeat, &feats);

    let competed = tmp("competed_hashed.parquet");
    let wcomp = stages::compete::run_hashed(stages::compete::CompeteParams {
        features: &feats,
        out: &competed,
        cfg: &cfg.compete,
        features_hash: Some(&wfeat.content_hash),
    })
    .unwrap();
    assert_written(&wcomp, &competed);

    let scored = tmp("scored_hashed.parquet");
    let wscored = stages::rescore::run_hashed(stages::rescore::RescoreParams {
        competed: &[competed],
        sources: None,
        out: &scored,
        work_dir: &tmp("rescore_work_hashed"),
        script_dir: "scripts",
        cfg: &cfg.rescore,
        config_hash: "test",
        shadow: None,
    })
    .unwrap();
    assert_written(&wscored, &scored);

    let qpep = tmp("quant_peptide_hashed.parquet");
    let qprot = tmp("quant_protein_hashed.parquet");
    let qfrag = tmp("quant_fragment_hashed.parquet");
    let wq = stages::quant::run_hashed(stages::quant::QuantParams {
        psms_scored: &scored,
        chromatograms: &[stages::quant::ChromTable::whole(&chrom)],
        out_peptide: Some(&qpep),
        out_protein: Some(&qprot),
        out_fragment: Some(&qfrag),
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg: &cfg.quant,
        config_hash: "test",
        cross_run: None,
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();
    assert_written(wq.peptide.as_ref().unwrap(), &qpep);
    assert_written(wq.protein.as_ref().unwrap(), &qprot);
    assert_written(wq.fragment.as_ref().expect("out_fragment was set"), &qfrag);
}

/// Every table downstream of extract, from one chromatogram table: features, competed,
/// scored and the three quant tables, as their bytes.
fn downstream_bytes(psms: &str, chrom: &str, cfg: &Config, tag: &str) -> Vec<Vec<u8>> {
    let feats = tmp(&format!("v2_{tag}_features.parquet"));
    stages::features::run(stages::features::FeaturesParams {
        psms,
        chromatograms: chrom,
        seed: None,
        out: &feats,
        out_pin: "",
        cfg: &cfg.features,
        q1_tolerances: None,
    })
    .unwrap();
    let competed = tmp(&format!("v2_{tag}_competed.parquet"));
    stages::compete::run(stages::compete::CompeteParams {
        features: &feats,
        out: &competed,
        cfg: &cfg.compete,
        features_hash: None,
    })
    .unwrap();
    let scored = tmp(&format!("v2_{tag}_scored.parquet"));
    stages::rescore::run(stages::rescore::RescoreParams {
        competed: std::slice::from_ref(&competed),
        sources: None,
        out: &scored,
        work_dir: &tmp(&format!("v2_{tag}_rescore_work")),
        script_dir: "scripts",
        cfg: &cfg.rescore,
        config_hash: "test",
        shadow: None,
    })
    .unwrap();
    let (qpep, qprot, qfrag) = (
        tmp(&format!("v2_{tag}_peptide.parquet")),
        tmp(&format!("v2_{tag}_protein.parquet")),
        tmp(&format!("v2_{tag}_fragment.parquet")),
    );
    stages::quant::run(stages::quant::QuantParams {
        psms_scored: &scored,
        chromatograms: &[stages::quant::ChromTable::whole(chrom)],
        out_peptide: Some(&qpep),
        out_protein: Some(&qprot),
        out_fragment: Some(&qfrag),
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg: &cfg.quant,
        config_hash: "test",
        cross_run: None,
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();
    [feats, competed, scored, qpep, qprot, qfrag]
        .iter()
        .map(|p| std::fs::read(p).unwrap())
        .collect()
}

#[test]
fn chromatograms_v2_leave_every_downstream_table_byte_identical() {
    // Extract under `extract.chromatogram_schema = 2`, the default, against 1, on the
    // crafted spectra with MS1 (so the table holds fragment rows and the three MS1 XIC rows
    // of each candidate): the PSM table is the same file, the chromatogram table is v2 and
    // smaller, and features, compete, rescore and quant write the same bytes from either.
    // Then the v1 table rewritten as v2 with a row-group seam at every row and at every
    // other size, which moves the seam through every row of every candidate: the same bytes
    // again.
    use mumdia::chromatograms::{rewrite, Layout};
    let (prec, frag) = craft_library();
    let ms2 = craft_ms2_with_decoy(true);
    let win = craft_windows();
    let ms1 = craft_ms1();
    let extract = |cfg: &Config, tag: &str| -> (String, String) {
        let psms = tmp(&format!("v2_{tag}_psms.parquet"));
        let chrom = tmp(&format!("v2_{tag}_chrom.parquet"));
        stages::extract::run(stages::extract::ExtractParams {
            precursor_span: None,
            fragment_offset: None,
            rt_windows: None,
            retrace_skeleton: None,
            library: None,
            trace_pad: None,
            chrom_im: false,
            sibling_bands: 1,
            scans: None,
            ms2: &ms2,
            library_precursors: &prec,
            library_fragments: &frag,
            run_windows: &win,
            ms1: Some(&ms1),
            mass_cal: None,
            out_psms: &psms,
            out_chrom: &chrom,
            restrict_candidates: None,
            cfg: &cfg.extract,
            config_hash: "test",
        })
        .unwrap();
        (psms, chrom)
    };
    let mut cfg = Config::default();
    cfg.extract.chromatogram_schema = 1;
    cfg.validate().unwrap();
    let cfg2 = Config::default();
    assert_eq!(cfg2.extract.chromatogram_schema, 2, "v2 is the default");
    let (psms1, chrom1) = extract(&cfg, "v1");
    let (psms2, chrom2) = extract(&cfg2, "v2");
    assert_eq!(
        std::fs::read(&psms1).unwrap(),
        std::fs::read(&psms2).unwrap(),
        "the chromatogram layout moved a psms_extracted byte"
    );
    let t1 = TableFile::open(&chrom1).unwrap();
    let t2 = TableFile::open(&chrom2).unwrap();
    assert_eq!(Layout::of(&t1).unwrap(), Layout::V1);
    assert_eq!(Layout::of(&t2).unwrap(), Layout::V2);
    assert_eq!(t1.nrows, t2.nrows);
    let names = t1.str("frag_name").unwrap();
    assert!(
        names.iter().any(|n| n.starts_with("ms1_")) && names.iter().any(|n| !n.starts_with("ms1_")),
        "the fixture must write fragment and MS1 rows: {names:?}"
    );
    // The v2 table carries each candidate's axis once and says it is schema 2. (Its size is not
    // asserted: on a table of a few rows the two extra columns' footer entries outweigh what
    // v2 saves. The saving is measured on the smoke fixture and on a real run.) Its lists
    // have names of their own, so a reader that knows only v1 stops at the missing `rt`.
    assert!(t1.has_column("rt") && t1.has_column("intensity"));
    assert!(!t2.has_column("rt") && !t2.has_column("intensity"));
    let axes = t2
        .list_f32("rt_axis")
        .unwrap()
        .iter()
        .filter(|a| !a.is_empty())
        .count();
    let cands = {
        let mut c = t2.u32("candidate_id").unwrap();
        c.dedup();
        c.len()
    };
    assert_eq!(axes, cands, "one axis per candidate in one row group");
    let rep1: mumdia_io::report::ArtifactReport =
        mumdia_io::json::read_json(&format!("{chrom1}.report.json")).unwrap();
    let rep2: mumdia_io::report::ArtifactReport =
        mumdia_io::json::read_json(&format!("{chrom2}.report.json")).unwrap();
    assert_eq!((rep1.schema_version, rep2.schema_version), (1, 2));

    let want = downstream_bytes(&psms1, &chrom1, &cfg, "ref");
    assert!(
        downstream_bytes(&psms2, &chrom2, &cfg, "extract_v2") == want,
        "a downstream table differs between extract's v1 and v2 chromatograms"
    );
    for rg in 1..=t1.nrows + 1 {
        let v2 = tmp(&format!("v2_rewrite_{rg}.parquet"));
        rewrite(&chrom1, &v2, Layout::V2, rg).unwrap();
        assert!(
            downstream_bytes(&psms1, &v2, &cfg, &format!("rg{rg}")) == want,
            "{rg} rows per row group: a downstream table differs from v1's"
        );
    }
}

/// Synthetic `psms_extracted` + `chromatograms` pair with enough candidates to span
/// several chunks: varying fragment counts, varying trace lengths, MS1 XIC rows, one
/// never-observed fragment with an empty trace, and one candidate with no chromatogram
/// rows at all.
fn craft_feature_inputs(n_cand: u32) -> (String, String) {
    let psms = tmp("psms_chunk.parquet");
    let chrom = tmp("chrom_chunk.parquet");
    let (mut cid, mut base): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
    let (mut apex_rt, mut cal, mut mz): (Vec<f64>, Vec<f64>, Vec<f64>) =
        (Vec::new(), Vec::new(), Vec::new());
    let mut apex_int: Vec<f32> = Vec::new();
    let (mut nmatch, mut corun, mut z): (Vec<i32>, Vec<i32>, Vec<i32>) =
        (Vec::new(), Vec::new(), Vec::new());
    let (mut label, mut pform, mut prot): (Vec<String>, Vec<String>, Vec<String>) =
        (Vec::new(), Vec::new(), Vec::new());
    let (mut ccid, mut cname): (Vec<u32>, Vec<String>) = (Vec::new(), Vec::new());
    let mut cfmz: Vec<f64> = Vec::new();
    let mut cpint: Vec<f32> = Vec::new();
    let (mut crt, mut cint): (Vec<Vec<f32>>, Vec<Vec<f32>>) = (Vec::new(), Vec::new());
    for c in 0..n_cand {
        let apex = 100.0 + c as f64 * 7.0;
        cid.push(c);
        base.push(c / 2); // two charges of one peptide share a base id
        apex_rt.push(apex);
        cal.push(apex - 1.5);
        mz.push(500.0 + c as f64);
        apex_int.push(1000.0 + c as f32);
        nmatch.push(3);
        corun.push(2);
        z.push(2 + (c % 2) as i32);
        label.push(if c % 3 == 0 { "decoy" } else { "target" }.to_string());
        pform.push(format!("PEPTIDEK{}", c / 2));
        prot.push(format!("P{c};Q{c}"));
        if c % 5 == 4 {
            continue; // candidate with no chromatogram rows
        }
        // Shared window grid for this candidate; length varies with the candidate.
        let npts = 5 + (c % 4) as usize;
        let grid: Vec<f32> = (0..npts).map(|k| (apex - 4.0 + k as f64) as f32).collect();
        let nfrag = 2 + (c % 3);
        for f in 0..nfrag {
            ccid.push(c);
            cname.push(format!("y{}", f + 1));
            cfmz.push(200.0 + f as f64 * 30.0);
            cpint.push(1.0 / (f + 1) as f32);
            if f == nfrag - 1 && c % 4 == 0 {
                crt.push(Vec::new()); // predicted but never observed
                cint.push(Vec::new());
            } else {
                crt.push(grid.clone());
                cint.push(
                    (0..npts)
                        .map(|k| ((k + 1) as f32) * (100.0 - f as f32 * 10.0))
                        .collect(),
                );
            }
        }
        for (iso, nm) in ["ms1_mono", "ms1_iso1", "ms1_iso2"].iter().enumerate() {
            ccid.push(c);
            cname.push(nm.to_string());
            cfmz.push(500.0 + c as f64 + iso as f64 * 0.5);
            cpint.push(0.0);
            crt.push(grid.clone());
            cint.push((0..npts).map(|k| (k as f32 + 1.0) * 50.0).collect());
        }
    }
    let n = cid.len();
    write_table(
        &psms,
        vec![
            Col::U32("candidate_id".into(), cid),
            Col::F64("apex_rt".into(), apex_rt),
            Col::F32("apex_intensity".into(), apex_int),
            Col::I32("n_matched_fragments".into(), nmatch),
            Col::I32("coelution_run".into(), corun),
            Col::F64("rt_pred_cal".into(), cal),
            Col::I32("charge".into(), z),
            Col::Str("label".into(), label),
            Col::U32("base_peptide_id".into(), base),
            Col::Str("peptidoform".into(), pform),
            Col::Str("protein".into(), prot),
            Col::F64("precursor_mz".into(), mz),
            Col::OptF64("ms1_mono".into(), vec![Some(900.0); n]),
            Col::OptF64("ms1_iso1".into(), vec![Some(450.0); n]),
            Col::OptF64("ms1_iso2".into(), vec![Some(120.0); n]),
            Col::OptF64("ms1_isom1".into(), vec![Some(30.0); n]),
        ],
    )
    .unwrap();
    write_table(
        &chrom,
        vec![
            Col::U32("candidate_id".into(), ccid),
            Col::Str("frag_name".into(), cname),
            Col::F64("frag_mz".into(), cfmz),
            Col::F32("predicted_intensity".into(), cpint),
            Col::LargeListF32("rt".into(), crt),
            Col::LargeListF32("intensity".into(), cint),
        ],
    )
    .unwrap();
    (psms, chrom)
}

/// The chunk size is a memory knob, not a semantic one: one chunk for the whole run and
/// one candidate per chunk must produce the same feature values, the same row order and
/// the same PIN bytes. Only the parquet row-group boundaries may differ, so the tables
/// are compared column by column rather than by file hash.
#[test]
fn features_chunking_is_value_preserving() {
    let (psms, chrom) = craft_feature_inputs(23);
    // The PIN is opt-in since the parquet handoff became the default; this test compares
    // both artifacts across chunk sizes, so ask for it.
    let mut cfg = Config::default();
    cfg.features.emit_pin = true;
    let run = |tag: &str, chunk_rows: usize| -> (String, String) {
        let feats = tmp(&format!("features_{tag}.parquet"));
        let pin = tmp(&format!("features_{tag}.pin"));
        stages::features::run_with_chunk_rows(
            stages::features::FeaturesParams {
                psms: &psms,
                chromatograms: &chrom,
                seed: None,
                out: &feats,
                out_pin: &pin,
                cfg: &cfg.features,
                q1_tolerances: None,
            },
            chunk_rows,
        )
        .unwrap();
        (feats, pin)
    };
    let (f_one, pin_one) = run("one", 1_000_000);
    let (f_many, pin_many) = run("many", 1);

    assert_eq!(
        std::fs::read_to_string(&pin_one).unwrap(),
        std::fs::read_to_string(&pin_many).unwrap(),
        "PIN bytes differ between chunk sizes"
    );
    let a = Table::read(&f_one).unwrap();
    let b = Table::read(&f_many).unwrap();
    assert_eq!(a.nrows, b.nrows);
    assert!(a.nrows > 1);
    assert_eq!(a.column_names(), b.column_names());
    assert_eq!(
        a.u32("candidate_id").unwrap(),
        b.u32("candidate_id").unwrap()
    );
    assert_eq!(a.str("peptidoform").unwrap(), b.str("peptidoform").unwrap());
    // Every float column bit for bit, so a feature that only differs in the last ulp
    // fails: the f64 bookkeeping and kept feature columns, and the f32 feature columns of
    // the v2 layout (`features::F64_FEATURE_COLUMNS` has the ones that stay f64).
    let (mut n64, mut n32) = (0usize, 0usize);
    for name in a.column_names() {
        if let (Ok(x), Ok(y)) = (a.f64(&name), b.f64(&name)) {
            let xb: Vec<u64> = x.iter().map(|v| v.to_bits()).collect();
            let yb: Vec<u64> = y.iter().map(|v| v.to_bits()).collect();
            assert_eq!(xb, yb, "column '{name}' differs between chunk sizes");
            n64 += 1;
        } else if let (Ok(x), Ok(y)) = (a.f32(&name), b.f32(&name)) {
            let xb: Vec<u32> = x.iter().map(|v| v.to_bits()).collect();
            let yb: Vec<u32> = y.iter().map(|v| v.to_bits()).collect();
            assert_eq!(xb, yb, "f32 column '{name}' differs between chunk sizes");
            n32 += 1;
        }
    }
    // The Minimal set: 14 features, of which `charge` and `n_matched_fragments` stay f64,
    // beside the five f64 bookkeeping columns.
    assert_eq!((n64, n32), (7, 12), "f64 and f32 columns compared");
    let schema = mumdia_io::table::TableFile::open(&f_one).unwrap().schema;
    for f in schema.fields() {
        if !stages::features::NON_FEATURE_COLUMNS.contains(&f.name().as_str()) {
            assert_eq!(
                f.data_type(),
                &stages::features::feature_storage_type(f.name()),
                "feature column '{}'",
                f.name()
            );
        }
    }
}

/// A tiny MS1 artifact: two scans bracketing the MS2 retention times, carrying the
/// precursor m/z and its first isotope so the MS1 features have something to read.
fn craft_ms1() -> String {
    let path = tmp("ms1.parquet");
    write_table(
        &path,
        vec![
            Col::U32("scan_index".into(), vec![100, 101]),
            Col::F64("rt_seconds".into(), vec![105.0, 125.0]),
            Col::ListF32(
                "mz".into(),
                vec![
                    vec![499.0, 500.0, 500.5, 501.0],
                    vec![499.0, 500.0, 500.5, 501.0],
                ],
            ),
            Col::ListF32(
                "intensity".into(),
                vec![
                    vec![10.0, 900.0, 400.0, 120.0],
                    vec![12.0, 1100.0, 480.0, 140.0],
                ],
            ),
        ],
    )
    .unwrap();
    path
}

/// A mass-calibration sidecar, as `search-seed` writes it beside its PSM table.
/// `frag_ppm_offset` is what `extract` divides each observed peak m/z by, so two of these
/// give two bands two different views of one shared scan buffer.
fn craft_masscal(ppm_offset: f64, tol_ppm: f64) -> String {
    let path = tmp("masscal.json");
    std::fs::write(
        &path,
        format!("{{\"frag_ppm_offset\": {ppm_offset}, \"frag_tol_ppm\": {tol_ppm}}}"),
    )
    .unwrap();
    path
}

/// Field-by-field equality of two scan lists, including every peak.
///
/// What this does NOT guard is the case it reads like: a stage writing through the shared
/// slice. That cannot compile. `extract` and `search_seed` take `&[Ms2Scan]`, so a stage
/// that wanted to write would have to change its own signature to `&mut`, and the borrow
/// checker rejects the change before any test runs.
///
/// What it does guard is everything the borrow checker does not. That a decode of the same
/// artifact is reproducible, which the grouped path now depends on: `run_groups` decodes
/// the MS2 once for the seeding phase and again for the extraction phase, and the two band
/// tables are joined by candidate id afterwards. That no interior mutability or `unsafe`
/// creeps into `Ms2Scan`, `Peak` or the stages. And, read together with the equality of the
/// artifacts either side of it, that a stage handed the buffer neither consumed nor
/// reordered what the next reader sees.
fn assert_scans_identical(after: &[Ms2Scan], fresh: &[Ms2Scan]) {
    assert_eq!(after.len(), fresh.len(), "scan count changed");
    for (a, b) in after.iter().zip(fresh) {
        assert_eq!(a.scan_index, b.scan_index);
        assert_eq!(a.rt_seconds.to_bits(), b.rt_seconds.to_bits());
        assert_eq!(a.window, b.window);
        assert_eq!(a.peaks, b.peaks, "peaks of scan {} changed", a.scan_index);
    }
}

fn assert_ms1_identical(after: &[Ms1Scan], fresh: &[Ms1Scan]) {
    assert_eq!(after.len(), fresh.len(), "MS1 scan count changed");
    for (a, b) in after.iter().zip(fresh) {
        assert_eq!(a.scan_index, b.scan_index);
        assert_eq!(a.rt_seconds.to_bits(), b.rt_seconds.to_bits());
        assert_eq!(a.mz, b.mz);
        assert_eq!(a.intensity, b.intensity);
    }
}

/// Extract must write the same bytes whether it decodes the spectra itself from `--ms2`
/// and `--ms1` or is handed an already-decoded buffer, and two stages sharing one buffer
/// must not see each other.
///
/// This pins the OLD behaviour: the arm with `scans: None` is exactly what every caller
/// did before the buffer could be lent, and the shared arms have to match it byte for
/// byte. It also pins the read-only premise the sharing rests on, by asserting the lent
/// buffer still equals a freshly decoded one after several extracts have run over it.
///
/// Not `Config::default()`, and not one mass calibration. The default switches off the
/// two mechanisms the read-only argument actually names, so a test run under it asserts
/// nothing about them:
///
/// - `extract.peak_claim` selects the destructive strategies, and the default is `None`.
///   `CoelutionWinner` here runs the two-pass path that rewrites matched intensities, and
///   `craft_library_inner(true)` gives the target and the decoy a fragment in common so
///   the strategy has a peak to take away from one of them. The assertion below that the
///   claim changes the output is what keeps this honest.
/// - bands that apply different `MassOffset`s to the SAME shared peaks are the case most
///   exposed to a write-back (the removed `groups.calibration = per_group` did that). Two
///   calibrations are alternated over one buffer here, and each arm has to equal the
///   arm that decoded for itself under the same calibration. Under a write-back of
///   `peak.mz / factor_at(peak.mz)` the second arm would see peaks the first had already
///   shifted, and this is the assertion that would fail.
#[test]
fn extract_from_a_shared_scan_buffer_is_byte_identical_and_read_only() {
    let (prec, frag) = craft_library_inner(true);
    let ms2 = craft_ms2_with_decoy(true);
    let ms1 = craft_ms1();
    let win = craft_windows();
    let mut cfg = Config::default();
    cfg.extract.peak_claim = mumdia_core::config::PeakClaim::CoelutionWinner;
    // Within the 20 ppm tolerance both calibrations write, so band A matches; 40 ppm out
    // of it, so band B matches nothing. Both still walk every peak and divide it by their
    // own factor, which is the operation that must not be written back.
    let cal_a = craft_masscal(-15.0, 20.0);
    let cal_b = craft_masscal(40.0, 20.0);

    let run_one = |shared: Option<stages::extract::SharedScans>,
                   cal: &str,
                   tag: &str|
     -> (String, String, u64) {
        let psms = tmp(&format!("psms_{tag}.parquet"));
        let chrom = tmp(&format!("chrom_{tag}.parquet"));
        let (npsm, _) = stages::extract::run(stages::extract::ExtractParams {
            precursor_span: None,
            fragment_offset: None,
            rt_windows: None,
            retrace_skeleton: None,
            library: None,
            trace_pad: None,
            chrom_im: false,
            sibling_bands: 1,
            scans: shared,
            ms2: &ms2,
            library_precursors: &prec,
            library_fragments: &frag,
            run_windows: &win,
            ms1: Some(&ms1),
            mass_cal: Some(cal),
            out_psms: &psms,
            out_chrom: &chrom,
            restrict_candidates: None,
            cfg: &cfg.extract,
            config_hash: "test",
        })
        .unwrap();
        (psms, chrom, npsm)
    };

    // The old path: extract opens the files itself, once per calibration.
    let (psms_own_a, chrom_own_a, rows_a) = run_one(None, &cal_a, "own_a");
    let (psms_own_b, _chrom_own_b, _) = run_one(None, &cal_b, "own_b");
    assert!(
        rows_a > 0,
        "extract found nothing under the first calibration, so every equality below \
            compares empty tables"
    );

    let h = |p: &str| mumdia_io::hash::blake3_file(p).unwrap();
    assert_ne!(
        h(&psms_own_a),
        h(&psms_own_b),
        "the two mass calibrations make no difference to the output, so alternating them \
            over one buffer tests nothing"
    );

    // One decode, lent to four extracts in a row under alternating calibrations, as a
    // grouped run lends it to its bands.
    let ms2_scans = mumdia::spectra::load_ms2(&ms2).unwrap();
    let ms1_scans = mumdia::spectra::load_ms1(&ms1).unwrap();
    let shared = stages::extract::SharedScans {
        ms2: &ms2_scans,
        ms1: Some(&ms1_scans),
    };
    let (psms_a1, chrom_a1, _) = run_one(Some(shared), &cal_a, "shared_a1");
    let (psms_b1, _chrom_b1, _) = run_one(Some(shared), &cal_b, "shared_b1");
    let (psms_a2, chrom_a2, _) = run_one(Some(shared), &cal_a, "shared_a2");
    let (psms_b2, _chrom_b2, _) = run_one(Some(shared), &cal_b, "shared_b2");

    assert_eq!(
        h(&psms_own_a),
        h(&psms_a1),
        "a lent scan buffer changed psms_extracted"
    );
    assert_eq!(
        h(&psms_own_b),
        h(&psms_b1),
        "a lent scan buffer changed psms_extracted under the second calibration"
    );
    assert_eq!(
        h(&psms_a1),
        h(&psms_a2),
        "the band after a differently calibrated band saw a used buffer"
    );
    assert_eq!(
        h(&psms_b1),
        h(&psms_b2),
        "the band after a differently calibrated band saw a used buffer"
    );
    assert_eq!(
        h(&chrom_own_a),
        h(&chrom_a1),
        "a lent scan buffer changed the chromatograms"
    );
    assert_eq!(h(&chrom_a1), h(&chrom_a2));

    assert_scans_identical(&ms2_scans, &mumdia::spectra::load_ms2(&ms2).unwrap());
    assert_ms1_identical(&ms1_scans, &mumdia::spectra::load_ms1(&ms1).unwrap());

    // Guard: the destructive peak-claim strategy has to be doing something, or the half
    // of this test that covers it is decoration. Same inputs, claiming switched off.
    let mut plain = cfg.clone();
    plain.extract.peak_claim = mumdia_core::config::PeakClaim::None;
    let psms_noclaim = tmp("psms_noclaim.parquet");
    let chrom_noclaim = tmp("chrom_noclaim.parquet");
    stages::extract::run(stages::extract::ExtractParams {
        precursor_span: None,
        fragment_offset: None,
        rt_windows: None,
        retrace_skeleton: None,
        library: None,
        trace_pad: None,
        chrom_im: false,
        sibling_bands: 1,
        scans: None,
        ms2: &ms2,
        library_precursors: &prec,
        library_fragments: &frag,
        run_windows: &win,
        ms1: Some(&ms1),
        mass_cal: Some(&cal_a),
        out_psms: &psms_noclaim,
        out_chrom: &chrom_noclaim,
        restrict_candidates: None,
        cfg: &plain.extract,
        config_hash: "test",
    })
    .unwrap();
    assert_ne!(
        h(&psms_own_a),
        h(&psms_noclaim),
        "the peak-claim strategy changes nothing on this fixture, so the destructive path \
            is untested here"
    );

    // Guard: the MS1 fixture has to reach the output, or the shared-MS1 half of this test
    // would pass over a buffer nothing reads. Same extract without the MS1 artifact.
    let psms_no_ms1 = tmp("psms_no_ms1.parquet");
    let chrom_no_ms1 = tmp("chrom_no_ms1.parquet");
    stages::extract::run(stages::extract::ExtractParams {
        precursor_span: None,
        fragment_offset: None,
        rt_windows: None,
        retrace_skeleton: None,
        library: None,
        trace_pad: None,
        chrom_im: false,
        sibling_bands: 1,
        scans: None,
        ms2: &ms2,
        library_precursors: &prec,
        library_fragments: &frag,
        run_windows: &win,
        ms1: None,
        mass_cal: Some(&cal_a),
        out_psms: &psms_no_ms1,
        out_chrom: &chrom_no_ms1,
        restrict_candidates: None,
        cfg: &cfg.extract,
        config_hash: "test",
    })
    .unwrap();
    assert_ne!(
        h(&psms_own_a),
        h(&psms_no_ms1),
        "the MS1 fixture does not reach psms_extracted, so sharing it is untested here"
    );
}

/// An EMPTY lent MS1 slice must not be read as "this run has no MS1".
///
/// `SharedScans { ms2, ms1: Some(&[]) }` with `ms1: Some(path)` is a caller bug -- a refactor
/// that builds the struct before the MS1 is decoded, or a caller that wants only the MS2
/// saving -- and before the guard it cost every MS1 feature and every `ms1_mono` /
/// `ms1_iso1` / `ms1_iso2` chromatogram row, silently, because both are written under
/// `!ms1_scans.is_empty()`. Extract now decodes the named artifact instead, so the output
/// is the one the path arm produces.
#[test]
fn extract_does_not_believe_an_empty_lent_ms1_over_a_named_one() {
    let (prec, frag) = craft_library();
    let ms2 = craft_ms2();
    let ms1 = craft_ms1();
    let win = craft_windows();
    let cfg = Config::default();

    let run_one = |shared: Option<stages::extract::SharedScans>, tag: &str| -> (String, String) {
        let psms = tmp(&format!("psms_{tag}.parquet"));
        let chrom = tmp(&format!("chrom_{tag}.parquet"));
        stages::extract::run(stages::extract::ExtractParams {
            precursor_span: None,
            fragment_offset: None,
            rt_windows: None,
            retrace_skeleton: None,
            library: None,
            trace_pad: None,
            chrom_im: false,
            sibling_bands: 1,
            scans: shared,
            ms2: &ms2,
            library_precursors: &prec,
            library_fragments: &frag,
            run_windows: &win,
            ms1: Some(&ms1),
            mass_cal: None,
            out_psms: &psms,
            out_chrom: &chrom,
            restrict_candidates: None,
            cfg: &cfg.extract,
            config_hash: "test",
        })
        .unwrap();
        (psms, chrom)
    };

    let (psms_own, chrom_own) = run_one(None, "ms1_own");
    let ms2_scans = mumdia::spectra::load_ms2(&ms2).unwrap();
    let (psms_lent, chrom_lent) = run_one(
        Some(stages::extract::SharedScans {
            ms2: &ms2_scans,
            ms1: Some(&[]),
        }),
        "ms1_lent_empty",
    );
    let h = |p: &str| mumdia_io::hash::blake3_file(p).unwrap();
    assert_eq!(
        h(&psms_own),
        h(&psms_lent),
        "an empty lent MS1 slice dropped MS1 evidence from psms_extracted"
    );
    assert_eq!(
        h(&chrom_own),
        h(&chrom_lent),
        "an empty lent MS1 slice dropped the MS1 chromatogram rows"
    );

    // The same rule for MS2: an empty lent slice means the caller had nothing to lend,
    // never that the run is empty.
    let (psms_no_ms2, chrom_no_ms2) = run_one(
        Some(stages::extract::SharedScans {
            ms2: &[],
            ms1: Some(&[]),
        }),
        "ms2_lent_empty",
    );
    assert_eq!(h(&psms_own), h(&psms_no_ms2));
    assert_eq!(h(&chrom_own), h(&chrom_no_ms2));
}

/// The same contract for the seed search, whose artifacts are the PSM table and the mass
/// calibration beside it. `<out>.report.json` is excluded on purpose: it records the
/// stage's wall clock.
///
/// `top_n_peaks` is lowered below the fixture's peak count on purpose. The default is 300
/// and these scans carry 8, so under the default `select_peaks` returns every index and
/// its capping branch -- the one that would be rewritten to truncate `scan.peaks` in
/// place, and would then hand the next band and extract capped spectra -- never runs at
/// all.
#[test]
fn search_seed_from_a_shared_scan_buffer_is_byte_identical_and_read_only() {
    let (prec, frag) = craft_library();
    let ms2 = craft_ms2_with_decoy(true);
    let mut cfg = Config::default();
    cfg.search_seed.top_n_peaks = 3;
    // The default is 4, and these candidates have three fragments each, so under the
    // default EVERY arm of this test wrote a zero-row seed table and the equality
    // assertions below compared two empty files. Two is what makes the fixture produce
    // seed rows at all, and is also what lets the capped and uncapped arms differ.
    cfg.search_seed.min_matched_peaks = 2;

    let run_one = |shared: Option<&[Ms2Scan]>, tag: &str| -> (String, u64) {
        let out = tmp(&format!("seed_{tag}.parquet"));
        let rows = stages::search_seed::run(stages::search_seed::SearchSeedParams {
            observed_im_q: None,
            anchor_ladder: None,
            precursor_span: None,
            fragment_offset: None,
            ms2_scans: shared,
            emit_calibrants: false,
            library: None,
            ms2: &ms2,
            library_precursors: &prec,
            library_fragments: &frag,
            out: &out,
            cfg: &cfg.search_seed,
            bucket_size: cfg.extract.bucket_size,
        })
        .unwrap();
        (out, rows)
    };

    let (own, own_rows) = run_one(None, "own");
    assert!(
        own_rows > 0,
        "the seed found nothing on this fixture, so every equality below compares empty \
            tables"
    );
    let scans = mumdia::spectra::load_ms2(&ms2).unwrap();
    let (a, _) = run_one(Some(&scans), "shared_a");
    let (b, _) = run_one(Some(&scans), "shared_b");

    let h = |p: &str| mumdia_io::hash::blake3_file(p).unwrap();
    assert_eq!(h(&own), h(&a), "a lent scan buffer changed seed_psms");
    assert_eq!(h(&a), h(&b), "the second band saw a used buffer");
    assert_eq!(
        std::fs::read(format!("{own}.masscal.json")).unwrap(),
        std::fs::read(format!("{a}.masscal.json")).unwrap(),
        "a lent scan buffer changed the mass calibration"
    );
    assert_eq!(
        std::fs::read(format!("{a}.masscal.json")).unwrap(),
        std::fs::read(format!("{b}.masscal.json")).unwrap()
    );

    assert_scans_identical(&scans, &mumdia::spectra::load_ms2(&ms2).unwrap());

    // Guard: the cap has to bind, or the capping branch this test exists to cover is
    // never entered. Same seed with the cap lifted.
    let mut uncapped = cfg.clone();
    uncapped.search_seed.top_n_peaks = 0;
    let out = tmp("seed_uncapped.parquet");
    stages::search_seed::run(stages::search_seed::SearchSeedParams {
        observed_im_q: None,
        anchor_ladder: None,
        precursor_span: None,
        fragment_offset: None,
        ms2_scans: None,
        emit_calibrants: false,
        library: None,
        ms2: &ms2,
        library_precursors: &prec,
        library_fragments: &frag,
        out: &out,
        cfg: &uncapped.search_seed,
        bucket_size: uncapped.extract.bucket_size,
    })
    .unwrap();
    assert_ne!(
        h(&own),
        h(&out),
        "search_seed.top_n_peaks does not bind on this fixture, so select_peaks never \
            caps and the capping branch is untested here"
    );

    // An empty lent slice is the caller having nothing to lend, not an empty run.
    let (empty, _) = run_one(Some(&[]), "lent_empty");
    assert_eq!(
        h(&own),
        h(&empty),
        "an empty lent MS2 slice was searched instead of the artifact"
    );
}

/// Five scans of one window carrying the target's three fragments (`craft_library`) and two
/// noise peaks, with per-peak 1/K0 when `with_im` (spectra v2). The fragment peaks sit at
/// 0.90, 0.92 and 1.10, so their intensity-weighted median is 0.92 in every scan.
fn craft_ms2_im(with_im: bool) -> String {
    let path = tmp(if with_im {
        "ms2_im.parquet"
    } else {
        "ms2_3d.parquet"
    });
    let n = 5usize;
    let mz: Vec<Vec<f32>> = vec![vec![120.0, 200.1, 300.2, 400.3, 600.0]; n];
    let inten: Vec<Vec<f32>> = (0..n)
        .map(|i| {
            let a = 1000.0 + 100.0 * i as f32;
            vec![50.0, a, a * 0.8, a * 0.6, 40.0]
        })
        .collect();
    let mut cols = vec![
        Col::U32("scan_index".into(), (0..n as u32).collect()),
        Col::Str("id".into(), (0..n).map(|i| format!("scan={i}")).collect()),
        Col::F64(
            "rt_seconds".into(),
            (0..n).map(|i| 100.0 + 10.0 * i as f64).collect(),
        ),
        Col::U32("window_id".into(), vec![0; n]),
        Col::F64("window_target".into(), vec![500.0; n]),
        Col::F64("window_lower".into(), vec![498.0; n]),
        Col::F64("window_upper".into(), vec![502.0; n]),
        Col::OptF64("precursor_mz".into(), vec![Some(500.0); n]),
        Col::OptI32("precursor_charge".into(), vec![None; n]),
    ];
    if with_im {
        cols.push(Col::OptF32("window_im_lower".into(), vec![Some(0.8); n]));
        cols.push(Col::OptF32("window_im_upper".into(), vec![Some(1.2); n]));
    }
    cols.push(Col::LargeListF32("mz".into(), mz));
    cols.push(Col::LargeListF32("intensity".into(), inten));
    if with_im {
        cols.push(Col::LargeListF32(
            "im".into(),
            vec![vec![0.70, 0.90, 0.92, 1.10, 1.30]; n],
        ));
    }
    write_table(&path, cols).unwrap();
    path
}

/// `observed_im_q` (set by `rt_im_train.im_window_sizing = "seed_decoy_corrected"`): the
/// seed records the observed 1/K0 of EVERY PSM up to the cut, non-confident targets and (by
/// the same label-blind pass) decoys, by the anchors' rule; without it only the confident targets carry one,
/// and every other column and the mass calibration are the same either way.
#[test]
fn the_seed_records_observed_im_for_every_psm_up_to_the_sizing_cut_only_when_asked() {
    // The decoy shares the target's b2 and y4 peaks (1/K0 0.90 and 1.10, intensities a and
    // 0.6a), so it is a seed row of its own with an intensity-weighted median 1/K0 of 0.90.
    let (prec, frag) = craft_library_decoy_mz([200.1, 400.3, 450.9], "_obsq");
    let mut cfg = Config::default();
    cfg.search_seed.min_matched_peaks = 2;
    // Nothing is confident, so the default seed records no observed 1/K0 at all.
    cfg.search_seed.fdr_seed = 0.0;
    let ms2 = craft_ms2_im(true);
    let seed = |obs_q: Option<f64>, tag: &str| {
        let out = tmp(&format!("seed_obsq_{tag}.parquet"));
        stages::search_seed::run(stages::search_seed::SearchSeedParams {
            observed_im_q: obs_q,
            anchor_ladder: None,
            precursor_span: None,
            fragment_offset: None,
            ms2_scans: None,
            emit_calibrants: false,
            library: None,
            ms2: &ms2,
            library_precursors: &prec,
            library_fragments: &frag,
            out: &out,
            cfg: &cfg.search_seed,
            bucket_size: Config::default().extract.bucket_size,
        })
        .unwrap();
        out
    };
    let (plain, all) = (seed(None, "none"), seed(Some(1.0), "all"));
    let (tp, ta) = (
        TableFile::open(&plain).unwrap(),
        TableFile::open(&all).unwrap(),
    );
    // The fixture's seed holds a non-confident target row (fdr_seed = 0) and a decoy row;
    // the pass fills both, because it has no label condition.
    let labels = ta.str("label").unwrap();
    assert!(
        labels.iter().any(|l| l == "target") && labels.iter().any(|l| l == "decoy"),
        "the fixture must give a target and a decoy seed row: {labels:?}"
    );
    assert!(tp
        .opt_f64("observed_im")
        .unwrap()
        .iter()
        .all(Option::is_none));
    let obs = ta.opt_f64("observed_im").unwrap();
    for (i, l) in labels.iter().enumerate() {
        let want = if l == "decoy" { 0.90f32 } else { 0.92f32 };
        let got = obs[i].unwrap_or_else(|| panic!("row {i} ({l}) missing observed_im"));
        assert!(
            (got - want as f64).abs() <= 2e-5,
            "row {i} ({l}): got {got}, want {want}"
        );
    }
    assert_eq!(tp.f64("score").unwrap(), ta.f64("score").unwrap());
    assert_eq!(tp.f64("spectrum_q").unwrap(), ta.f64("spectrum_q").unwrap());
    assert_eq!(
        std::fs::read_to_string(format!("{plain}.masscal.json")).unwrap(),
        std::fs::read_to_string(format!("{all}.masscal.json")).unwrap()
    );
}

/// `rt_im_train.relax_im_mass_anchors` (`SearchSeedParams::anchor_ladder`): on spectra with
/// 1/K0, a seed whose retention-time anchor cut relaxes takes its mass calibrants and the
/// anchors' observed 1/K0 at the relaxed cut, and says so in its masscal.json; on 3D spectra
/// the same configuration writes the seed byte for byte as without it.
#[test]
fn the_seed_relaxes_its_mass_calibrants_with_the_anchor_cut_on_1k0_spectra_only() {
    let (prec, frag) = craft_library_decoy_mz([200.1, 400.3, 450.9], "_relax");
    // The second candidate as a target of its own base peptide, so two target base peptides
    // can reach `min_seed_for_calibration` = 2 at a relaxed rung, and a third, a decoy whose
    // fragments match nothing, so the library has both labels.
    let t = TableFile::open(&prec).unwrap();
    let ext = |mut v: Vec<f32>| {
        v.push(v[0]);
        v
    };
    let cols = vec![
        Col::U32("candidate_id".into(), vec![0, 1, 2]),
        Col::U32("peptidoform_id".into(), vec![0, 1, 2]),
        Col::U32("base_peptide_id".into(), vec![0, 1, 2]),
        Col::Str(
            "peptidoform".into(),
            vec!["PEPTIDEK".into(), "EDITPEPK".into(), "KEDITPEP".into()],
        ),
        Col::I32("charge".into(), vec![2, 2, 2]),
        Col::F64("precursor_mz".into(), vec![500.0, 500.0, 500.0]),
        Col::F32("predicted_irt".into(), ext(t.f32("predicted_irt").unwrap())),
        Col::Str(
            "label".into(),
            vec!["target".into(), "target".into(), "decoy".into()],
        ),
        Col::Str(
            "protein".into(),
            vec!["P1".into(), "P2".into(), "DECOY_P1".into()],
        ),
        Col::I32("n_fragments".into(), vec![3, 3, 3]),
    ];
    drop(t);
    write_table(&prec, cols).unwrap();
    let f = TableFile::open(&frag).unwrap();
    let mut fcid = f.u32("candidate_id").unwrap();
    let mut fmz = f.f64("mz").unwrap();
    let mut fpi = f.f32("predicted_intensity").unwrap();
    let mut fname = f.str("name").unwrap();
    let mut fion = f.str("ion_type").unwrap();
    let mut ford = f.i32("ordinal").unwrap();
    let mut fz = f.i32("frag_charge").unwrap();
    drop(f);
    for (k, mz) in [777.7, 888.8, 999.9].into_iter().enumerate() {
        fcid.push(2);
        fmz.push(mz);
        fpi.push([1.0, 0.8, 0.6][k]);
        fname.push(["b2", "y3", "y4"][k].into());
        fion.push(["b", "y", "y"][k].into());
        ford.push([2, 3, 4][k]);
        fz.push(1);
    }
    write_table(
        &frag,
        vec![
            Col::U32("candidate_id".into(), fcid),
            Col::F64("mz".into(), fmz),
            Col::F32("predicted_intensity".into(), fpi),
            Col::Str("name".into(), fname),
            Col::Str("ion_type".into(), fion),
            Col::I32("ordinal".into(), ford),
            Col::I32("frag_charge".into(), fz),
        ],
    )
    .unwrap();
    let mut cfg = Config::default();
    cfg.search_seed.min_matched_peaks = 2;
    // Nothing is confident at the seed's own cut.
    cfg.search_seed.fdr_seed = 0.0;
    // Two target base peptides, none at q_train: the anchor cut relaxes to the one rung,
    // which lies above every q of the fixture (at most 1), and reaches 2 anchors there.
    let ladder = |need: usize| mumdia_core::config::RtImTrainConfig {
        anchor_q_ladder: vec![1.5],
        min_seed_for_calibration: need,
        ..Default::default()
    };
    let rt = ladder(2);
    let seed = |ms2: &str, rt: Option<&mumdia_core::config::RtImTrainConfig>, tag: &str| {
        let out = tmp(&format!("seed_relax_{tag}.parquet"));
        stages::search_seed::run(stages::search_seed::SearchSeedParams {
            observed_im_q: None,
            anchor_ladder: rt,
            precursor_span: None,
            fragment_offset: None,
            ms2_scans: None,
            emit_calibrants: false,
            library: None,
            ms2,
            library_precursors: &prec,
            library_fragments: &frag,
            out: &out,
            cfg: &cfg.search_seed,
            bucket_size: Config::default().extract.bucket_size,
        })
        .unwrap();
        let cal: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{out}.masscal.json")).unwrap())
                .unwrap();
        (out, cal)
    };
    let im = craft_ms2_im(true);
    let ((plain, plain_cal), (relaxed, relaxed_cal)) =
        (seed(&im, None, "im_off"), seed(&im, Some(&rt), "im_on"));
    assert_eq!(plain_cal["n_dev"], 0);
    assert!(plain_cal.get("calibrant_q_relaxed").is_none());
    assert!(relaxed_cal["n_dev"].as_u64().unwrap() > 0, "{relaxed_cal}");
    assert_eq!(relaxed_cal["calibrant_q_relaxed"], 1.5);
    let (tp, tr) = (
        TableFile::open(&plain).unwrap(),
        TableFile::open(&relaxed).unwrap(),
    );
    let cid = tr.u32("candidate_id").unwrap();
    let obs = tr.opt_f64("observed_im").unwrap();
    assert_eq!(cid.len(), 2, "both candidates are seed rows");
    for (i, c) in cid.iter().enumerate() {
        // Both targets are relaxed anchors, each with its own matched peaks' 1/K0.
        let want = if *c == 0 { 0.92f32 } else { 0.90f32 };
        let got = obs[i].unwrap_or_else(|| panic!("row {i} (candidate {c}) missing observed_im"));
        assert!(
            (got - want as f64).abs() <= 2e-5,
            "row {i} (candidate {c}): got {got}, want {want}"
        );
    }
    assert!(tp
        .opt_f64("observed_im")
        .unwrap()
        .iter()
        .all(Option::is_none));
    assert_eq!(tp.f64("spectrum_q").unwrap(), tr.f64("spectrum_q").unwrap());

    // Short even at the last rung (3 needed, 2 there): nothing relaxes, the seed is the
    // plain one.
    let (short, short_cal) = seed(&im, Some(&ladder(3)), "im_short");
    assert_eq!(short_cal, plain_cal);
    assert_eq!(
        std::fs::read(&short).unwrap(),
        std::fs::read(&plain).unwrap()
    );

    // 3D: the same configuration changes nothing.
    let flat = craft_ms2_im(false);
    let ((a, a_cal), (b, b_cal)) = (seed(&flat, None, "3d_off"), seed(&flat, Some(&rt), "3d_on"));
    assert_eq!(a_cal, b_cal);
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
}

/// The seed writes `observed_im` and `seed_psms` v2 only when the searched spectra carry
/// per-peak 1/K0, and then every other column, the mass calibration and the report fields
/// are those of the same scans without it: a 3D seed keeps v1's exact column set and
/// report. `count_fragments_once` is the plain seed when no fragment is matched twice.
#[test]
fn the_seed_writes_observed_im_only_for_spectra_with_ion_mobility() {
    let (prec, frag) = craft_library();
    let mut cfg = Config::default();
    cfg.search_seed.min_matched_peaks = 2;
    // One target: its q is only confident at a cut of 1.
    cfg.search_seed.fdr_seed = 1.0;
    let seed = |ms2: &str, cfg: &mumdia_core::config::SearchSeedConfig, tag: &str| {
        let out = tmp(&format!("seed_im_{tag}.parquet"));
        let rows = stages::search_seed::run(stages::search_seed::SearchSeedParams {
            observed_im_q: None,
            anchor_ladder: None,
            precursor_span: None,
            fragment_offset: None,
            ms2_scans: None,
            emit_calibrants: false,
            library: None,
            ms2,
            library_precursors: &prec,
            library_fragments: &frag,
            out: &out,
            cfg,
            bucket_size: Config::default().extract.bucket_size,
        })
        .unwrap();
        assert!(rows > 0, "{tag}: the fixture must give seed rows");
        let report: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{out}.report.json")).unwrap())
                .unwrap();
        (out, report)
    };
    let v1_cols = [
        "candidate_id",
        "peptidoform",
        "charge",
        "precursor_mz",
        "base_peptide_id",
        "protein",
        "label",
        "score",
        "spectrum_q",
        "observed_rt",
        "predicted_irt",
        "matched_peaks",
        "scan_index",
    ];
    let ms2_3d = craft_ms2_im(false);
    let ms2_4d = craft_ms2_im(true);
    assert!(mumdia::spectra::load_ms2(&ms2_3d)
        .unwrap()
        .iter()
        .all(|s| s.im.is_none()));
    assert!(mumdia::spectra::load_ms2(&ms2_4d).unwrap().iter().all(|s| s
        .im
        .as_ref()
        .map(Vec::len)
        == Some(s.peaks.len())));

    let (s3, r3) = seed(&ms2_3d, &cfg.search_seed, "3d");
    assert_eq!(mumdia_io::table::column_names(&s3).unwrap(), v1_cols);
    assert_eq!(r3["schema_version"], 1);
    assert!(r3["stats"].get("with_observed_im").is_none());
    assert!(r3["params"].get("count_fragments_once").is_none());
    assert_eq!(
        stages::search_seed::seed_schema(&s3).unwrap(),
        ("seed_psms", 1)
    );

    let (s4, r4) = seed(&ms2_4d, &cfg.search_seed, "4d");
    let mut v2_cols: Vec<&str> = v1_cols.to_vec();
    v2_cols.push("observed_im");
    assert_eq!(mumdia_io::table::column_names(&s4).unwrap(), v2_cols);
    assert_eq!(r4["schema_version"], 2);
    assert_eq!(r4["stats"]["with_observed_im"], 1);
    assert_eq!(
        stages::search_seed::seed_schema(&s4).unwrap(),
        ("seed_psms", 2)
    );
    let (t3, t4) = (TableFile::open(&s3).unwrap(), TableFile::open(&s4).unwrap());
    let labels = t4.str("label").unwrap();
    let obs = t4.opt_f64("observed_im").unwrap();
    for (i, l) in labels.iter().enumerate() {
        if l == "target" {
            let got = obs[i].unwrap_or_else(|| panic!("row {i} ({l}) missing observed_im"));
            assert!(
                (got - 0.92f32 as f64).abs() <= 2e-5,
                "row {i} ({l}): got {got}, want 0.92"
            );
        } else {
            assert_eq!(obs[i], None, "row {i} ({l})");
        }
    }
    // Every other column, and the mass calibration, are those of the 3D seed.
    assert_eq!(
        t3.u32("candidate_id").unwrap(),
        t4.u32("candidate_id").unwrap()
    );
    assert_eq!(t3.u32("scan_index").unwrap(), t4.u32("scan_index").unwrap());
    for c in ["score", "spectrum_q", "observed_rt"] {
        let bits =
            |t: &TableFile| -> Vec<u64> { t.f64(c).unwrap().iter().map(|v| v.to_bits()).collect() };
        assert_eq!(bits(&t3), bits(&t4), "{c}");
    }
    assert_eq!(
        std::fs::read(format!("{s3}.masscal.json")).unwrap(),
        std::fs::read(format!("{s4}.masscal.json")).unwrap()
    );
    for k in ["psms", "targets_at_q1"] {
        assert_eq!(r3["stats"][k], r4["stats"][k], "{k}");
    }

    // No fragment of this fixture is matched by two peaks, so counting each fragment once
    // gives the plain seed's table; only the report says the key was on.
    let mut once = cfg.search_seed.clone();
    once.count_fragments_once = true;
    let (s3o, r3o) = seed(&ms2_3d, &once, "3d_once");
    let h = |p: &str| mumdia_io::hash::blake3_file(p).unwrap();
    assert_eq!(h(&s3), h(&s3o));
    assert_eq!(r3o["params"]["count_fragments_once"], true);
}

/// MS1 scans at the fixture's apex RTs: around the precursor m/z 500.0, an intense peak at
/// 1/K0 1.30 and a weak one 1 ppm above at 0.93, with per-peak 1/K0 when `with_im`.
fn craft_ms1_im(with_im: bool) -> String {
    let path = tmp(if with_im {
        "ms1_im.parquet"
    } else {
        "ms1_3d.parquet"
    });
    let n = 5usize;
    let mut cols = vec![
        Col::U32("scan_index".into(), (100..100 + n as u32).collect()),
        Col::F64(
            "rt_seconds".into(),
            (0..n).map(|i| 101.0 + 10.0 * i as f64).collect(),
        ),
        Col::LargeListF32("mz".into(), vec![vec![499.0, 500.0, 500.0005, 501.0]; n]),
        Col::LargeListF32("intensity".into(), vec![vec![10.0, 900.0, 100.0, 120.0]; n]),
    ];
    if with_im {
        cols.push(Col::LargeListF32(
            "im".into(),
            vec![vec![0.80, 1.30, 0.93, 0.95]; n],
        ));
    }
    write_table(&path, cols).unwrap();
    path
}

/// `run_windows` of the two-candidate library with, when given, the target's 1/K0 window.
fn craft_windows_im(im: Option<(f64, f64, f64)>) -> String {
    let path = tmp("windows_im.parquet");
    let (cal, lo, hi) = match im {
        Some((c, l, h)) => (
            vec![Some(c), None],
            vec![Some(l), None],
            vec![Some(h), None],
        ),
        None => (vec![None, None], vec![None, None], vec![None, None]),
    };
    write_table(
        &path,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::F64("rt_pred_cal".into(), vec![120.0, 120.0]),
            Col::F64("rt_lo".into(), vec![90.0, 90.0]),
            Col::F64("rt_hi".into(), vec![150.0, 150.0]),
            Col::OptF64("im_pred_cal".into(), cal),
            Col::OptF64("im_lo".into(), lo),
            Col::OptF64("im_hi".into(), hi),
        ],
    )
    .unwrap();
    path
}

/// Extract on the 1/K0 fixtures: `(psms_extracted, chromatograms)` and their reports.
#[allow(clippy::too_many_arguments)]
fn extract_im(
    prec: &str,
    frag: &str,
    ms2: &str,
    ms1: &str,
    win: &str,
    cfg: &mumdia_core::config::ExtractConfig,
    chrom_im: bool,
    tag: &str,
) -> (String, String, serde_json::Value, serde_json::Value) {
    let psms = tmp(&format!("psms_im_{tag}.parquet"));
    let chrom = tmp(&format!("chrom_im_{tag}.parquet"));
    stages::extract::run(stages::extract::ExtractParams {
        precursor_span: None,
        fragment_offset: None,
        rt_windows: None,
        chrom_im,
        retrace_skeleton: None,
        library: None,
        trace_pad: None,
        sibling_bands: 1,
        scans: None,
        ms2,
        library_precursors: prec,
        library_fragments: frag,
        run_windows: win,
        ms1: Some(ms1),
        mass_cal: None,
        out_psms: &psms,
        out_chrom: &chrom,
        restrict_candidates: None,
        cfg,
        config_hash: "test",
    })
    .unwrap();
    let report = |p: &str| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(format!("{p}.report.json")).unwrap()).unwrap()
    };
    let (rp, rc) = (report(&psms), report(&chrom));
    (psms, chrom, rp, rc)
}

/// `extract.gate_support_peaks`: a target whose selected apex (the faint peak at its predicted
/// retention time, chosen by the RT prior) fails the support gate is rejected with K = 1 and
/// kept with K = 3, at the apex of its bright second peak, which passes; the report counts it.
#[test]
fn the_support_gate_judges_the_top_k_peaks_and_moves_the_apex_to_the_one_that_passes() {
    let (prec, frag) = craft_library();
    // Twelve scans, 100-210 s: the target's three fragments at 110-130 s (faint) and at
    // 170-190 s (bright), noise alone elsewhere, so the window grid has two count peaks.
    let ms2 = tmp("ms2_support_peaks.parquet");
    let n = 12usize;
    let scale = |i: usize| match i {
        1..=3 => Some(2.0f32),
        7..=9 => Some(1.0e6f32),
        _ => None,
    };
    write_table(
        &ms2,
        vec![
            Col::U32("scan_index".into(), (0..n as u32).collect()),
            Col::Str("id".into(), (0..n).map(|i| format!("scan={i}")).collect()),
            Col::F64(
                "rt_seconds".into(),
                (0..n).map(|i| 100.0 + 10.0 * i as f64).collect(),
            ),
            Col::U32("window_id".into(), vec![0; n]),
            Col::F64("window_target".into(), vec![500.0; n]),
            Col::F64("window_lower".into(), vec![498.0; n]),
            Col::F64("window_upper".into(), vec![502.0; n]),
            Col::OptF64("precursor_mz".into(), vec![Some(500.0); n]),
            Col::OptI32("precursor_charge".into(), vec![None; n]),
            Col::ListF32(
                "mz".into(),
                (0..n)
                    .map(|i| match scale(i) {
                        Some(_) => vec![120.0, 200.1, 300.2, 400.3, 600.0],
                        None => vec![120.0, 600.0],
                    })
                    .collect(),
            ),
            Col::ListF32(
                "intensity".into(),
                (0..n)
                    .map(|i| match scale(i) {
                        Some(a) => vec![50.0, a, a * 0.8, a * 0.6, 40.0],
                        None => vec![50.0, 40.0],
                    })
                    .collect(),
            ),
        ],
    )
    .unwrap();
    let win = tmp("windows_support_peaks.parquet");
    write_table(
        &win,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::F64("rt_pred_cal".into(), vec![120.0, 120.0]),
            Col::F64("rt_lo".into(), vec![90.0, 90.0]),
            Col::F64("rt_hi".into(), vec![220.0, 220.0]),
            Col::OptF64("im_pred_cal".into(), vec![None, None]),
            Col::OptF64("im_lo".into(), vec![None, None]),
            Col::OptF64("im_hi".into(), vec![None, None]),
        ],
    )
    .unwrap();
    let mut cfg = Config::default();
    cfg.extract.apex_count_window = 1;
    // The prior puts the selected apex on the faint peak at the predicted 120 s.
    cfg.extract.apex_rt_prior_s = 10.0;
    // Window mean about 1.0 at 120 s and 0.9 at 170 s; support 1.09 there and 1.64 here.
    cfg.extract.gate_support_min = Some(1.3);
    let run = |k: usize, tag: &str| {
        let mut c = cfg.extract.clone();
        c.gate_support_peaks = k;
        let psms = tmp(&format!("psms_sp_{tag}.parquet"));
        let chrom = tmp(&format!("chrom_sp_{tag}.parquet"));
        stages::extract::run(stages::extract::ExtractParams {
            precursor_span: None,
            fragment_offset: None,
            rt_windows: None,
            retrace_skeleton: None,
            library: None,
            trace_pad: None,
            chrom_im: false,
            sibling_bands: 1,
            scans: None,
            ms2: &ms2,
            library_precursors: &prec,
            library_fragments: &frag,
            run_windows: &win,
            ms1: None,
            mass_cal: None,
            out_psms: &psms,
            out_chrom: &chrom,
            restrict_candidates: None,
            cfg: &c,
            config_hash: "test",
        })
        .unwrap();
        let report: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{psms}.report.json")).unwrap())
                .unwrap();
        (TableFile::open(&psms).unwrap(), report)
    };
    let (t1, r1) = run(1, "k1");
    assert!(
        t1.u32("candidate_id").unwrap().is_empty(),
        "K = 1 judges the faint selected apex alone"
    );
    assert!(r1["params"].get("gate_support_peaks").is_none());
    let (t3, r3) = run(3, "k3");
    assert_eq!(t3.u32("candidate_id").unwrap(), vec![0]);
    assert_eq!(t3.f64("apex_rt").unwrap(), vec![170.0]);
    assert_eq!(r3["params"]["gate_support_peaks"]["k"], 3);
    assert_eq!(r3["params"]["gate_support_peaks"]["moved"], 1);
}

/// Extract on spectra with per-peak 1/K0 writes psms_extracted v4 with the apex 1/K0
/// evidence and, only while a consumer is on, chromatograms v3/v4 with the per-point 1/K0;
/// the 1/K0 gate drops exactly the fragment outside the target's window. On the same
/// spectra without 1/K0 (3D) every artifact is main's: psms_extracted v2 with its null
/// `apex_im`, chromatograms v1/v2, the same bytes whatever the 1/K0 settings say, and no
/// 1/K0 field in a report.
#[test]
fn extract_writes_the_1k0_evidence_only_for_spectra_with_ion_mobility() {
    use mumdia_core::config::ImGate;
    let (prec, frag) = craft_library();
    let (ms2_3d, ms2_4d) = (craft_ms2_im(false), craft_ms2_im(true));
    let (ms1_3d, ms1_4d) = (craft_ms1_im(false), craft_ms1_im(true));
    let win_3d = craft_windows_im(None);
    // The target's window holds its b2 (0.90) and y3 (0.92) peaks, not its y4 (1.10).
    let win_4d = craft_windows_im(Some((0.92, 0.85, 1.0)));
    let mut cfg = Config::default().extract;
    cfg.apex_count_window = 1;
    // Two of three fragments must still pass under the gate.
    cfg.presence_min_fragments = 2;
    cfg.presence_min_matched = 2;
    cfg.gate_min_score = 0.0;
    // The diaPASEF gate is on by default on 1/K0 spectra; this test is about the 1/K0
    // evidence, not the gate, so the synthetic target must pass whatever its support.
    cfg.gate_support_min = Some(0.0);
    let h = |p: &str| mumdia_io::hash::blake3_file(p).unwrap();

    // 3D: main's tables, whatever the 1/K0 settings and windows say.
    let (p3, c3, rp3, rc3) = extract_im(&prec, &frag, &ms2_3d, &ms1_3d, &win_3d, &cfg, false, "3d");
    assert_eq!(rp3["schema_version"], 2);
    assert_eq!(rc3["schema_version"], 2);
    for r in [&rp3, &rc3] {
        assert!(r["params"].get("reader").is_none() && r["params"].get("im_gate").is_none());
    }
    let names3 = mumdia_io::table::column_names(&p3).unwrap();
    assert!(names3.iter().any(|c| c == "apex_im"));
    for c in ["apex_im_mad", "ms1_apex_im", "im_pred_cal"] {
        assert!(!names3.iter().any(|x| x == c), "{c} on a 3D table");
    }
    assert!(TableFile::open(&p3)
        .unwrap()
        .opt_f64("apex_im")
        .unwrap()
        .iter()
        .all(Option::is_none));
    assert_eq!(
        stages::extract::psms_schema(&p3).unwrap(),
        ("psms_extracted", 2)
    );
    assert_eq!(
        mumdia::chromatograms::recorded_schema(&c3).unwrap(),
        ("chromatograms", 2)
    );
    let mut gated = cfg.clone();
    gated.im_gate = ImGate::Fragments;
    for (tag, c, w, chrom_im) in [
        ("3d_im", &cfg, &win_3d, true),
        ("3d_gate", &gated, &win_4d, true),
    ] {
        let (p, c, _, _) = extract_im(&prec, &frag, &ms2_3d, &ms1_3d, w, c, chrom_im, tag);
        assert_eq!(h(&p), h(&p3), "{tag}: psms_extracted");
        assert_eq!(h(&c), h(&c3), "{tag}: chromatograms");
    }

    // 4D, gate off, no consumer of the per-point 1/K0: psms_extracted v4, chromatograms v2.
    let (p4, c4, rp4, rc4) = extract_im(&prec, &frag, &ms2_4d, &ms1_4d, &win_4d, &cfg, false, "4d");
    assert_eq!(rp4["schema_version"], 4);
    assert_eq!(rc4["schema_version"], 2);
    assert_eq!(rp4["params"]["reader"], "timsrust");
    assert_eq!(rp4["params"]["im_gate"], false);
    assert!(
        mumdia::instrument::spectra_has_im(&c4),
        "the predicate reads the chromatograms"
    );
    assert_eq!(
        stages::extract::psms_schema(&p4).unwrap(),
        ("psms_extracted", 4)
    );
    let t4 = TableFile::open(&p4).unwrap();
    let cid = t4.u32("candidate_id").unwrap();
    let i = cid
        .iter()
        .position(|&c| c == 0)
        .expect("the target is accepted");
    let approx = |v: Option<f64>, want: f64| v.is_some_and(|x| (x - want).abs() < 2e-5);
    assert!(approx(t4.opt_f64("apex_im").unwrap()[i], 0.92));
    // (|0.90 - 0.92| x a + 0 + |1.10 - 0.92| x 0.6a) / 2.4a
    assert!(approx(
        t4.opt_f64("apex_im_mad").unwrap()[i],
        (0.02 + 0.6 * 0.18) / 2.4
    ));
    assert!(
        approx(t4.opt_f64("ms1_apex_im").unwrap()[i], 0.93),
        "the MS1 peak nearest the apex 1/K0, not the most intense"
    );
    assert_eq!(t4.opt_f64("im_pred_cal").unwrap()[i], Some(0.92));
    assert_eq!(
        mumdia::chromatograms::recorded_schema(&c4).unwrap(),
        ("chromatograms", 2)
    );
    // Every 3D column but `apex_im` holds the 3D values.
    let t3 = TableFile::open(&p3).unwrap();
    for c in ["apex_rt", "rt_pred_cal", "precursor_mz"] {
        assert_eq!(t3.f64(c).unwrap(), t4.f64(c).unwrap(), "{c}");
    }
    assert_eq!(
        t3.i32("n_matched_fragments").unwrap(),
        t4.i32("n_matched_fragments").unwrap()
    );

    // With a consumer on: the per-point 1/K0, v4 in the default layout and v3 in v1.
    let (_, c4i, _, rc4i) =
        extract_im(&prec, &frag, &ms2_4d, &ms1_4d, &win_4d, &cfg, true, "4d_im");
    assert_eq!(rc4i["schema_version"], 4);
    let mut v1 = cfg.clone();
    v1.chromatogram_schema = 1;
    let (_, c3i, _, rc3i) = extract_im(&prec, &frag, &ms2_4d, &ms1_4d, &win_4d, &v1, true, "4d_v1");
    assert_eq!(rc3i["schema_version"], 3);
    let im_of = |path: &str| -> Vec<(u32, String, Vec<f32>, Vec<f32>)> {
        let tf = TableFile::open(path).unwrap();
        let mut out = Vec::new();
        mumdia::chromatograms::for_each_row(&tf, |r| {
            out.push((
                r.cid,
                r.name.to_string(),
                r.intensity.to_vec(),
                r.im.expect("a 4D table with the list").to_vec(),
            ));
            Ok(())
        })
        .unwrap();
        out
    };
    let (rows4, rows3) = (im_of(&c4i), im_of(&c3i));
    assert_eq!(rows4, rows3, "both layouts decode to the same 1/K0");
    for (c, name, it, im) in &rows4 {
        assert_eq!(it.len(), im.len(), "{c} {name}");
        let want = match name.as_str() {
            "b2" => 0.90,
            "y3" => 0.92,
            "y4" => 1.10,
            _ => 0.0, // the MS1 rows carry no 1/K0
        };
        for (v, m) in it.iter().zip(im) {
            if *v > 0.0 {
                assert!((*m as f64 - want).abs() < 1e-4, "{c} {name}: {m}");
            } else {
                assert_eq!(*m, 0.0, "{c} {name}: a zero point has no 1/K0");
            }
        }
    }
    // The traces are those of the table without the list.
    let traces = |path: &str| -> Vec<(u32, String, Vec<f32>)> {
        let tf = TableFile::open(path).unwrap();
        let mut out = Vec::new();
        mumdia::chromatograms::for_each_row(&tf, |r| {
            out.push((r.cid, r.name.to_string(), r.intensity.to_vec()));
            Ok(())
        })
        .unwrap();
        out
    };
    assert_eq!(traces(&c4i), traces(&c4));

    // The 1/K0 gate: the target's y4 (1.10) lies outside its window and is not matched.
    let (pg, cg, rpg, _) = extract_im(
        &prec, &frag, &ms2_4d, &ms1_4d, &win_4d, &gated, true, "4d_gate",
    );
    assert_eq!(rpg["params"]["im_gate"], true);
    let tg = TableFile::open(&pg).unwrap();
    let ig = tg
        .u32("candidate_id")
        .unwrap()
        .iter()
        .position(|&c| c == 0)
        .unwrap();
    assert_eq!(tg.i32("n_matched_fragments").unwrap()[ig], 2);
    assert_eq!(t4.i32("n_matched_fragments").unwrap()[i], 3);
    // apex_im over the gated fragments: the weighted median of 0.90 (a) and 0.92 (0.8a).
    assert!(approx(tg.opt_f64("apex_im").unwrap()[ig], 0.90));
    let y4 = im_of(&cg)
        .into_iter()
        .find(|r| r.0 == 0 && r.1 == "y4")
        .unwrap();
    assert!(y4.2.is_empty(), "the gated fragment is never observed");
    // `auto` takes the gate here: the spectra and the windows carry 1/K0.
    let mut auto = cfg.clone();
    auto.im_gate = ImGate::Auto;
    let (pa, _, _, _) = extract_im(
        &prec, &frag, &ms2_4d, &ms1_4d, &win_4d, &auto, true, "4d_auto",
    );
    assert_eq!(h(&pa), h(&pg));
    // Without 1/K0 windows `auto` is off, and an explicit gate runs ungated.
    for (tag, c) in [("4d_auto_nowin", &auto), ("4d_gate_nowin", &gated)] {
        let (p, _, rp, _) = extract_im(&prec, &frag, &ms2_4d, &ms1_4d, &win_3d, c, false, tag);
        assert_eq!(rp["params"]["im_gate"], false, "{tag}");
        let t = TableFile::open(&p).unwrap();
        let j = t
            .u32("candidate_id")
            .unwrap()
            .iter()
            .position(|&c| c == 0)
            .unwrap();
        assert_eq!(t.i32("n_matched_fragments").unwrap()[j], 3, "{tag}");
        assert_eq!(t.opt_f64("im_pred_cal").unwrap()[j], None, "{tag}");
    }
}

/// Two isolation windows, one library band under each, built so that the bands' own q
/// scales disagree with the pooled one in the direction the fixed calibrant prefix got
/// wrong (docs/33 section 4a).
///
/// Band A (window 400-500) holds 5,000 clean, high-scoring targets and five decoys that
/// score below everything else in the run (a library must hold both labels). Band B
/// (window 500-600) holds 2,500 targets and 60 decoys whose scores sit among its lowest
/// 1,000 targets, so band B's own q puts those targets above 1% while the pooled q, whose
/// denominator also counts band A, accepts every target of both bands (61 / 7,500). The
/// deviations of band B are wider than band A's, so leaving out any of its pooled-accepted
/// calibrants changes the fit. Every candidate has its own scan, carrying its four
/// fragments at small, deterministic ppm deviations; consecutive fragment m/z are 60 ppm
/// apart, so no scan matches a second candidate.
///
/// `overlap`: window A is 400-501 instead of 400-500, so band B's lowest-m/z targets
/// (500.5 to 501) lie in both windows. Band A then loads them too and serves window B for
/// them, as a grouped plan does across a cut between overlapping windows, and both bands
/// hold the same best PSM for each: the case where the pool must take each accepted
/// candidate's deviations from one band only.
struct TwoBandFixture {
    prec: String,
    frag: String,
    ms2: String,
    /// `(first_row, rows)` of each band in the precursor table.
    spans: [(usize, usize); 2],
    band_b_targets: usize,
    /// Rows both bands load (0 without `overlap`).
    shared_rows: usize,
}

fn craft_two_band_fixture(overlap: bool) -> TwoBandFixture {
    let window_a_upper = if overlap { 501.0 } else { 500.0 };
    let (n_at, n_ad, n_bt, n_bd) = (5_000usize, 5usize, 2_500usize, 60usize);
    let n_a = n_at + n_ad;
    let n = n_a + n_bt + n_bd;
    // Row order is precursor m/z order; band B's decoys are interleaved with its targets.
    let mut is_decoy = vec![false; n];
    // Position on the band's own score ladder: 1 is the best, 0 the worst. Band A's
    // decoys get a negative position, which puts them below every row of the run.
    let mut ladder = vec![0.0f64; n];
    for (i, l) in ladder.iter_mut().enumerate().take(n_at) {
        *l = 1.0 - i as f64 / n_at as f64;
    }
    for i in n_at..n_a {
        is_decoy[i] = true;
        ladder[i] = -1.0 - i as f64;
    }
    // Band B: targets on an even ladder, one decoy after every 16th of the bottom 1,000
    // targets, placed just below the target before it.
    let mut k_target = 0usize;
    let mut k_decoy = 0usize;
    for i in n_a..n {
        let in_bottom = k_target >= n_bt - 1_000;
        let decoy_due = in_bottom && k_decoy < n_bd && (k_target - (n_bt - 1_000)) / 16 > k_decoy;
        if (decoy_due || k_target == n_bt) && k_decoy < n_bd {
            is_decoy[i] = true;
            ladder[i] = 1.0 - (k_target as f64 - 0.5) / n_bt as f64;
            k_decoy += 1;
        } else {
            ladder[i] = 1.0 - k_target as f64 / n_bt as f64;
            k_target += 1;
        }
    }
    assert_eq!(
        (k_target, k_decoy),
        (n_bt, n_bd),
        "the fixture places every row"
    );
    let prec_mz: Vec<f64> = (0..n)
        .map(|i| {
            if i < n_a {
                400.5 + 99.0 * i as f64 / n_a as f64
            } else {
                500.5 + 99.0 * (i - n_a) as f64 / (n - n_a) as f64
            }
        })
        .collect();
    let letters = |mut c: usize| {
        let mut s = String::new();
        loop {
            s.push(char::from(b"ACDEFGHILMNPQRSTVWYK"[c % 20]));
            c /= 20;
            if c == 0 {
                break s;
            }
        }
    };
    // Band B rows window A also selects: the first rows of band B, in m/z order.
    let shared_rows = prec_mz[n_a..]
        .iter()
        .take_while(|&&mz| mz <= window_a_upper)
        .count();
    let prec = tmp("two_band_prec.parquet");
    write_table(
        &prec,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::U32("peptidoform_id".into(), (0..n as u32).collect()),
            Col::U32("base_peptide_id".into(), (0..n as u32).collect()),
            Col::Str(
                "peptidoform".into(),
                (0..n).map(|i| format!("{}K", letters(i))).collect(),
            ),
            Col::I32("charge".into(), vec![2; n]),
            Col::F64("precursor_mz".into(), prec_mz),
            Col::F32("predicted_irt".into(), (0..n).map(|i| i as f32).collect()),
            Col::Str(
                "label".into(),
                is_decoy
                    .iter()
                    .map(|&d| if d { "decoy" } else { "target" }.to_string())
                    .collect(),
            ),
            Col::Str(
                "protein".into(),
                (0..n)
                    .map(|i| {
                        if is_decoy[i] {
                            format!("DECOY_P{i}")
                        } else {
                            format!("P{i}")
                        }
                    })
                    .collect(),
            ),
            Col::I32("n_fragments".into(), vec![4; n]),
        ],
    )
    .unwrap();
    // Geometric spacing, 60 ppm between consecutive fragments: wider than the seed's 20 ppm
    // tolerance and the calibrant collection's 50 ppm window even after a 9 ppm deviation.
    let frag_mz = |i: usize, k: usize| 200.0 * (1.0 + 60e-6f64).powi((i * 4 + k) as i32);
    let frag = tmp("two_band_frag.parquet");
    write_table(
        &frag,
        vec![
            Col::U32(
                "candidate_id".into(),
                (0..n as u32).flat_map(|i| [i; 4]).collect(),
            ),
            Col::F64(
                "mz".into(),
                (0..n)
                    .flat_map(|i| (0..4).map(move |k| frag_mz(i, k)))
                    .collect(),
            ),
            Col::F32("predicted_intensity".into(), vec![1.0; 4 * n]),
            Col::Str(
                "name".into(),
                (0..n)
                    .flat_map(|_| (2..6).map(|o| format!("y{o}")))
                    .collect(),
            ),
            Col::Str("ion_type".into(), vec!["y".to_string(); 4 * n]),
            Col::I32(
                "ordinal".into(),
                (0..n).flat_map(|_| 2..6).collect::<Vec<i32>>(),
            ),
            Col::I32("frag_charge".into(), vec![1; 4 * n]),
        ],
    )
    .unwrap();
    // One scan per candidate. Summed intensity sets the hyperscore: band A far above band
    // B, and inside each band the ladder above.
    let ms2 = tmp("two_band_ms2.parquet");
    let in_a = |i: usize| i < n_a;
    let mut mz_lists = Vec::with_capacity(n);
    let mut int_lists = Vec::with_capacity(n);
    for i in 0..n {
        let spread = if in_a(i) { 0.4 } else { 1.5 };
        let mz: Vec<f32> = (0..4)
            .map(|k| {
                let dev_ppm = (((i * 7 + k * 3) % 13) as f64 - 6.0) * spread;
                (frag_mz(i, k) * (1.0 + dev_ppm * 1e-6)) as f32
            })
            .collect();
        let total = if in_a(i) && is_decoy[i] {
            // Below band B's lowest (1e3): ln(1 + 500 / (1 + 5)) and less.
            500.0 / (1.0 - ladder[i])
        } else if in_a(i) {
            1.0e6 * (1.0 + ladder[i])
        } else {
            1.0e3 * (1.0 + 99.0 * ladder[i])
        };
        mz_lists.push(mz);
        int_lists.push(vec![(total / 4.0) as f32; 4]);
    }
    let (lo, hi): (Vec<f64>, Vec<f64>) = (0..n)
        .map(|i| {
            if in_a(i) {
                (400.0, window_a_upper)
            } else {
                (500.0, 600.0)
            }
        })
        .unzip();
    write_table(
        &ms2,
        vec![
            Col::U32("scan_index".into(), (0..n as u32).collect()),
            Col::Str("id".into(), (0..n).map(|i| format!("scan={i}")).collect()),
            Col::F64(
                "rt_seconds".into(),
                (0..n).map(|i| 10.0 + i as f64 * 0.5).collect(),
            ),
            Col::U32(
                "window_id".into(),
                (0..n).map(|i| u32::from(!in_a(i))).collect(),
            ),
            Col::F64(
                "window_target".into(),
                lo.iter().zip(&hi).map(|(a, b)| 0.5 * (a + b)).collect(),
            ),
            Col::F64("window_lower".into(), lo),
            Col::F64("window_upper".into(), hi),
            Col::OptF64("precursor_mz".into(), vec![None; n]),
            Col::OptI32("precursor_charge".into(), vec![None; n]),
            Col::ListF32("mz".into(), mz_lists),
            Col::ListF32("intensity".into(), int_lists),
        ],
    )
    .unwrap();
    TwoBandFixture {
        prec,
        frag,
        ms2,
        spans: [(0, n_a + shared_rows), (n_a, n - n_a)],
        band_b_targets: n_bt,
        shared_rows,
    }
}

/// The pooled mass calibration of a 2-band search is the unbanded fit (docs/33 section
/// 4a). Until 2026-09-25 each band offered only its 2,000 best targets beyond its own
/// confident set, which is exact at 8 bands and more and short below: here band B's own q
/// rejects its lowest targets and the pooled q accepts all 2,500, so a 2,000-target offer
/// lost the deviations of the rest and the pooled fit came out narrower than the unbanded
/// one, as it did on the HYE Astral benchmark at 2 and 4 bands.
///
/// Run twice: with adjacent windows, and with windows that overlap across the cut, where
/// both bands hold the same PSM of each shared candidate and the pool must count its
/// deviations once, as the unbanded seed does.
#[test]
fn a_two_band_pooled_mass_calibration_equals_the_unbanded_fit() {
    for overlap in [false, true] {
        pooled_mass_calibration_equals_the_unbanded_fit(overlap);
    }
}

fn pooled_mass_calibration_equals_the_unbanded_fit(overlap: bool) {
    let f = craft_two_band_fixture(overlap);
    let arm = if overlap { "overlap" } else { "adjacent" };
    let cfg = Config::default();
    let seed = |prec: &str, offset: Option<u32>, emit: bool, tag: &str| -> String {
        let out = tmp(&format!("two_band_seed_{arm}_{tag}.parquet"));
        stages::search_seed::run(stages::search_seed::SearchSeedParams {
            observed_im_q: None,
            anchor_ladder: None,
            precursor_span: None,
            fragment_offset: offset,
            ms2_scans: None,
            emit_calibrants: emit,
            library: None,
            ms2: &f.ms2,
            library_precursors: prec,
            library_fragments: &f.frag,
            out: &out,
            cfg: &cfg.search_seed,
            bucket_size: cfg.extract.bucket_size,
        })
        .unwrap();
        out
    };
    let json = |p: &str| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(format!("{p}.masscal.json")).unwrap())
            .unwrap()
    };
    let unbanded_seed = seed(&f.prec, None, false, "unbanded");
    let unbanded = json(&unbanded_seed);
    assert_eq!(
        mumdia_io::table::nrows(&unbanded_seed).unwrap(),
        7_565,
        "one seed PSM per candidate, as designed"
    );

    let mut bands = Vec::new();
    for (k, &(first, rows)) in f.spans.iter().enumerate() {
        let slice = tmp(&format!("two_band_slice_{arm}_{k}.parquet"));
        mumdia::groups::write_band_slice(&f.prec, first, rows, &slice).unwrap();
        let out = seed(&slice, Some(first as u32), true, &format!("band{k}"));
        bands.push((out, first as u32));
    }
    // The fixture does what it is for: band B's own q rejects hundreds of the targets the
    // pooled q will accept, more than a 2,000-target prefix could make up for.
    let confident = |path: &str| {
        let t = TableFile::open(path).unwrap();
        t.f64("spectrum_q")
            .unwrap()
            .iter()
            .zip(&t.str("label").unwrap())
            .filter(|(q, l)| **q <= 0.01 && *l == "target")
            .count()
    };
    let own_b = confident(&bands[1].0);
    assert!(
        own_b + 300 < f.band_b_targets && own_b < 2_000,
        "band B's own q must reject its low targets, got {own_b} of {} confident",
        f.band_b_targets
    );

    let pooled = tmp(&format!("two_band_pooled_{arm}.parquet"));
    let seeds: Vec<stages::seed_pool::BandSeed> = bands
        .iter()
        .map(|(path, offset)| stages::seed_pool::BandSeed {
            path: path.clone(),
            offset: *offset,
        })
        .collect();
    stages::seed_pool::run(stages::seed_pool::SeedPoolParams {
        seeds: &seeds,
        calibrants: &bands
            .iter()
            .map(|b| mumdia::masscal::calibrants_path(&b.0))
            .collect::<Vec<_>>(),
        cfg: &cfg.search_seed,
        out: &pooled,
    })
    .unwrap();
    let got = json(&pooled);
    assert_eq!(got["masscal_source"], "pooled_deviations", "{arm}");
    if overlap {
        // The arm does what it is for: both bands hold the shared candidates, and each
        // band's sidecar carries their deviations.
        assert!(f.shared_rows >= 10, "{} shared rows", f.shared_rows);
        let shared = f.spans[1].0 as u32..(f.spans[1].0 + f.shared_rows) as u32;
        for (path, _) in &bands {
            let c =
                mumdia::masscal::read_calibrants(&mumdia::masscal::calibrants_path(path)).unwrap();
            let n = c
                .candidate_id
                .iter()
                .filter(|cid| shared.contains(cid))
                .count();
            assert_eq!(
                n,
                4 * f.shared_rows,
                "{path}: every shared candidate's four deviations"
            );
        }
    } else {
        assert_eq!(f.shared_rows, 0);
    }
    // The pooled q accepts every target of both bands, which is what the unbanded seed
    // accepts too, so the two fits see the same deviations.
    assert_eq!(confident(&pooled), 5_000 + f.band_b_targets);
    assert_eq!(confident(&unbanded_seed), 5_000 + f.band_b_targets);
    assert_eq!(
        got["n_dev"], unbanded["n_dev"],
        "{arm}: the pooled fit saw a different calibrant set than the unbanded one"
    );
    // The sidecar stores deviations as f32, so the fitted numbers agree to f32 precision
    // rather than bit for bit (docs/33 section 4a: 8.452381550 against 8.452381790).
    for key in ["frag_ppm_offset", "frag_tol_ppm", "ppm_residual_mad"] {
        let (a, b) = (got[key].as_f64().unwrap(), unbanded[key].as_f64().unwrap());
        assert!(
            (a - b).abs() <= 1e-5 * b.abs().max(1.0),
            "{arm} {key}: pooled {a} against unbanded {b}"
        );
    }
}

/// The ungrouped `run` lends the seed's own MS2 decode to extract when no DeepLC step runs
/// between them (`search_seed::run_returning_scans`). The scans the seed hands back must be
/// exactly what `load_ms2` decodes, the seed must hand back nothing it was lent, and an
/// extract over the handed-back scans must write the bytes of an extract that decodes both
/// artifacts itself: with the run's MS1 lent beside them, and with the MS2 lent alone
/// (`ms1: None`, extract decoding the MS1), which is what `run` does.
#[test]
fn the_seed_hands_back_its_decode_and_extract_over_it_is_byte_identical() {
    let (prec, frag) = craft_library();
    let ms2 = craft_ms2_with_decoy(true);
    let ms1 = craft_ms1();
    let win = craft_windows();
    let cfg = Config::default();
    let seed_params = |out: &str, shared: Option<&[Ms2Scan]>| {
        stages::search_seed::run_returning_scans(stages::search_seed::SearchSeedParams {
            observed_im_q: None,
            anchor_ladder: None,
            precursor_span: None,
            fragment_offset: None,
            ms2_scans: shared,
            emit_calibrants: false,
            library: None,
            ms2: &ms2,
            library_precursors: &prec,
            library_fragments: &frag,
            out,
            cfg: &cfg.search_seed,
            bucket_size: cfg.extract.bucket_size,
        })
        .unwrap()
    };
    let seed = tmp("seed_handback.parquet");
    let (_, handed) = seed_params(&seed, None);
    let handed = handed.expect("the seed decoded the scans, so it hands them back");
    assert_scans_identical(&handed, &mumdia::spectra::load_ms2(&ms2).unwrap());
    let (_, again) = seed_params(&tmp("seed_handback_lent.parquet"), Some(&handed));
    assert!(again.is_none(), "a lent buffer is not handed back");

    let extract = |shared: Option<stages::extract::SharedScans>, tag: &str| {
        let psms = tmp(&format!("psms_handback_{tag}.parquet"));
        let chrom = tmp(&format!("chrom_handback_{tag}.parquet"));
        stages::extract::run(stages::extract::ExtractParams {
            precursor_span: None,
            fragment_offset: None,
            rt_windows: None,
            retrace_skeleton: None,
            library: None,
            trace_pad: None,
            chrom_im: false,
            sibling_bands: 1,
            scans: shared,
            ms2: &ms2,
            library_precursors: &prec,
            library_fragments: &frag,
            run_windows: &win,
            ms1: Some(&ms1),
            mass_cal: Some(&format!("{seed}.masscal.json")),
            out_psms: &psms,
            out_chrom: &chrom,
            restrict_candidates: None,
            cfg: &cfg.extract,
            config_hash: "test",
        })
        .unwrap();
        (psms, chrom)
    };
    let own = extract(None, "own");
    let ms1_scans = mumdia::spectra::load_ms1(&ms1).unwrap();
    let lent = extract(
        Some(stages::extract::SharedScans {
            ms2: &handed,
            ms1: Some(&ms1_scans),
        }),
        "lent",
    );
    let ms2_only = extract(
        Some(stages::extract::SharedScans {
            ms2: &handed,
            ms1: None,
        }),
        "ms2_only",
    );
    let h = |p: &str| mumdia_io::hash::blake3_file(p).unwrap();
    assert!(
        mumdia_io::table::nrows(&own.0).unwrap() > 0,
        "extract found nothing on this fixture, so the comparison is between empty tables"
    );
    assert_eq!(
        h(&own.0),
        h(&lent.0),
        "psms_extracted differs over the lent decode"
    );
    assert_eq!(
        h(&own.1),
        h(&lent.1),
        "chromatograms differ over the lent decode"
    );
    assert_eq!(
        (h(&own.0), h(&own.1)),
        (h(&ms2_only.0), h(&ms2_only.1)),
        "extract over a lent MS2 alone must decode the MS1 and write the same bytes"
    );
    // Guard: the MS1 has to reach the output, or the MS2-only arm would pass over an MS1
    // decode nothing reads. The same extract over the lent MS2 with no MS1 artifact.
    let no_ms1_psms = tmp("psms_handback_no_ms1.parquet");
    stages::extract::run(stages::extract::ExtractParams {
        precursor_span: None,
        fragment_offset: None,
        rt_windows: None,
        retrace_skeleton: None,
        library: None,
        trace_pad: None,
        chrom_im: false,
        sibling_bands: 1,
        scans: Some(stages::extract::SharedScans {
            ms2: &handed,
            ms1: None,
        }),
        ms2: &ms2,
        library_precursors: &prec,
        library_fragments: &frag,
        run_windows: &win,
        ms1: None,
        mass_cal: Some(&format!("{seed}.masscal.json")),
        out_psms: &no_ms1_psms,
        out_chrom: &tmp("chrom_handback_no_ms1.parquet"),
        restrict_candidates: None,
        cfg: &cfg.extract,
        config_hash: "test",
    })
    .unwrap();
    assert_ne!(
        h(&own.0),
        h(&no_ms1_psms),
        "the MS1 fixture does not reach psms_extracted, so the MS2-only arm is untested"
    );
}

/// `run-experiment` loads one seed library and index and lends it to every run's seed
/// (`search_seed::SeedLibrary`). A seed over the lent library must write the bytes of a
/// seed that loads its own, on both matchers, for several seeds in a row; and a library
/// built for other settings must be refused rather than searched.
#[test]
fn a_lent_seed_library_gives_the_seed_it_would_have_loaded() {
    let (prec, frag) = craft_library();
    let ms2 = craft_ms2_with_decoy(true);
    let h = |p: &str| mumdia_io::hash::blake3_file(p).unwrap();
    for matcher in [
        mumdia_core::config::MatcherKind::Fragindex,
        mumdia_core::config::MatcherKind::Bucketed,
    ] {
        let mut cfg = Config::default();
        cfg.search_seed.min_matched_peaks = 2;
        cfg.search_seed.matcher = matcher;
        let seed = |out: &str, library: Option<&stages::search_seed::SeedLibrary>| {
            stages::search_seed::run(stages::search_seed::SearchSeedParams {
                observed_im_q: None,
                anchor_ladder: None,
                precursor_span: None,
                fragment_offset: None,
                ms2_scans: None,
                emit_calibrants: false,
                library,
                ms2: &ms2,
                library_precursors: &prec,
                library_fragments: &frag,
                out,
                cfg: &cfg.search_seed,
                bucket_size: cfg.extract.bucket_size,
            })
        };
        let own = tmp(&format!("seed_lend_own_{matcher:?}.parquet"));
        assert!(
            seed(&own, None).unwrap() > 0,
            "the fixture must produce seed rows"
        );
        let lib = stages::search_seed::SeedLibrary::load(
            &prec,
            &frag,
            None,
            None,
            &cfg.search_seed,
            cfg.extract.bucket_size,
            &[],
        )
        .unwrap();
        for k in 0..3 {
            let out = tmp(&format!("seed_lend_{matcher:?}_{k}.parquet"));
            seed(&out, Some(&lib)).unwrap();
            assert_eq!(
                h(&own),
                h(&out),
                "{matcher:?} seed {k} over the lent library"
            );
            assert_eq!(
                std::fs::read(format!("{own}.masscal.json")).unwrap(),
                std::fs::read(format!("{out}.masscal.json")).unwrap()
            );
        }
        // Built at another tolerance: refused.
        let mut other = cfg.clone();
        other.search_seed.fragment_tol_ppm += 5.0;
        let wrong = stages::search_seed::SeedLibrary::load(
            &prec,
            &frag,
            None,
            None,
            &other.search_seed,
            cfg.extract.bucket_size,
            &[],
        )
        .unwrap();
        let err = seed(&tmp("seed_lend_wrong.parquet"), Some(&wrong))
            .unwrap_err()
            .to_string();
        assert!(err.contains("lent seed library"), "{err}");
    }
}

/// T1: the RT windows `rt-im-train` hands an orchestrated extract in memory give the
/// psms_extracted and chromatograms bytes of the extract that reads the run_windows file
/// the same call wrote, and extract takes them without opening that file. Windows fitted
/// on another precursor table, written to another run_windows path, or covering another
/// candidate count are refused, and the file is read instead, with the same bytes.
///
/// Whether extract opened the file is observed directly: for the length of one extract
/// the file holds bytes that are not parquet, so an extract that reads it fails.
#[test]
fn extract_takes_the_handed_rt_windows_only_when_they_are_its_own() {
    use stages::rt_im_train::{run_in_memory, RtImTrainParams, RtWindows};

    /// Run `f` while `path` holds bytes that are not parquet, then put the file back.
    fn without_file<T>(path: &str, f: impl FnOnce() -> T) -> T {
        let bytes = std::fs::read(path).unwrap();
        std::fs::write(path, b"not a parquet file").unwrap();
        let out = f();
        std::fs::write(path, &bytes).unwrap();
        out
    }

    // The planted target (0) and its decoy (1) of `craft_library`, plus a second target (2)
    // on its own base peptide and iRT, whose fragments the spectra do not carry. Two target
    // anchors with distinct iRTs give a calibrated, BOUNDED window, so the arrays handed
    // over are not the unbounded sentinel of a run without anchors.
    let prec = tmp("t1_prec.parquet");
    let frag = tmp("t1_frag.parquet");
    let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    write_table(
        &prec,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1, 2]),
            Col::U32("peptidoform_id".into(), vec![0, 1, 2]),
            Col::U32("base_peptide_id".into(), vec![0, 0, 1]),
            Col::Str(
                "peptidoform".into(),
                names(&["PEPTIDEK", "EDITPEPK", "ANQTHERK"]),
            ),
            Col::I32("charge".into(), vec![2, 2, 2]),
            Col::F64("precursor_mz".into(), vec![500.0, 500.0, 501.0]),
            Col::F32("predicted_irt".into(), vec![10.0, 10.0, 20.0]),
            Col::Str("label".into(), names(&["target", "decoy", "target"])),
            Col::Str("protein".into(), names(&["P1", "DECOY_P1", "P2"])),
            Col::I32("n_fragments".into(), vec![3, 3, 3]),
        ],
    )
    .unwrap();
    write_table(
        &frag,
        vec![
            Col::U32("candidate_id".into(), vec![0, 0, 0, 1, 1, 1, 2, 2, 2]),
            Col::F64(
                "mz".into(),
                vec![
                    200.1, 300.2, 400.3, 250.7, 350.8, 450.9, 700.1, 710.2, 720.3,
                ],
            ),
            Col::F32(
                "predicted_intensity".into(),
                vec![1.0, 0.8, 0.6, 1.0, 0.8, 0.6, 1.0, 0.8, 0.6],
            ),
            Col::Str(
                "name".into(),
                names(&["b2", "y3", "y4", "b2", "y3", "y4", "b2", "y3", "y4"]),
            ),
            Col::Str(
                "ion_type".into(),
                names(&["b", "y", "y", "b", "y", "y", "b", "y", "y"]),
            ),
            Col::I32("ordinal".into(), vec![2, 3, 4, 2, 3, 4, 2, 3, 4]),
            Col::I32("frag_charge".into(), vec![1; 9]),
        ],
    )
    .unwrap();
    let ms2 = craft_ms2_with_decoy(true);
    let seed = tmp("t1_seed.parquet");
    write_table(
        &seed,
        vec![
            Col::U32("candidate_id".into(), vec![0, 2]),
            Col::U32("base_peptide_id".into(), vec![0, 1]),
            Col::F64("spectrum_q".into(), vec![0.001, 0.001]),
            Col::F64("score".into(), vec![5.0, 4.0]),
            Col::F64("observed_rt".into(), vec![140.0, 240.0]),
            Col::Str("label".into(), names(&["target", "target"])),
        ],
    )
    .unwrap();

    let cfg = Config::default();
    let fit = |library: &str, windows: &str| -> RtWindows {
        let (_, kept) = run_in_memory(RtImTrainParams {
            precursor_span: None,
            seed_psms: &seed,
            library_precursors: library,
            out_windows: windows,
            out_cal: &format!("{windows}.cal.json"),
            cfg: &cfg.rt_im_train,
            config_hash: "test",
            im_window_floor: None,
            im_anchor_q: None,
            im_psms: None,
            anchor_irt_from_seed: false,
        })
        .unwrap();
        kept.expect("no NaN bound, so the windows are handed over")
    };
    let extract = |rt_windows: Option<RtWindows>,
                   run_windows: &str,
                   tag: &str|
     -> anyhow::Result<(String, String)> {
        let psms = tmp(&format!("t1_psms_{tag}.parquet"));
        let chrom = tmp(&format!("t1_chrom_{tag}.parquet"));
        stages::extract::run(stages::extract::ExtractParams {
            precursor_span: None,
            fragment_offset: None,
            rt_windows,
            retrace_skeleton: None,
            library: None,
            trace_pad: None,
            chrom_im: false,
            sibling_bands: 1,
            scans: None,
            ms2: &ms2,
            library_precursors: &prec,
            library_fragments: &frag,
            run_windows,
            ms1: None,
            mass_cal: None,
            out_psms: &psms,
            out_chrom: &chrom,
            restrict_candidates: None,
            cfg: &cfg.extract,
            config_hash: "test",
        })?;
        Ok((psms, chrom))
    };
    let bytes = |(psms, chrom): &(String, String)| {
        (std::fs::read(psms).unwrap(), std::fs::read(chrom).unwrap())
    };

    let windows = tmp("t1_run_windows.parquet");
    let handed = fit(&prec, &windows);
    let t = Table::read(&windows).unwrap();
    assert!(
        t.f64("rt_lo").unwrap()[0].is_finite() && t.f64("rt_hi").unwrap()[0].is_finite(),
        "the fixture has to fit a bounded window, or the arrays handed over are the sentinel"
    );
    let from_file = extract(None, &windows, "file").unwrap();
    assert!(
        Table::read(&from_file.0)
            .unwrap()
            .u32("candidate_id")
            .unwrap()
            .contains(&0),
        "the planted target must be extracted, or the comparison is of empty tables"
    );
    let from_file = bytes(&from_file);

    // Handed over and taken: the same bytes, and the file was not opened.
    let from_memory = without_file(&windows, || extract(Some(handed), &windows, "memory"))
        .expect("the handed windows are used, so the unreadable file is never opened");
    let from_memory = bytes(&from_memory);
    assert_eq!(
        from_memory.0, from_file.0,
        "psms_extracted, in memory vs file"
    );
    assert_eq!(
        from_memory.1, from_file.1,
        "chromatograms, in memory vs file"
    );

    // Each refusal, built twice: once to show the file is read (it fails while the file is
    // unreadable), once to show that reading it gives the bytes above.
    let prec_copy = tmp("t1_prec_copy.parquet");
    std::fs::copy(&prec, &prec_copy).unwrap();
    let windows_copy = tmp("t1_run_windows_copy.parquet");
    let refusals: [(&str, &dyn Fn() -> RtWindows); 3] = [
        // Fitted on another precursor table holding the same candidates.
        ("library", &|| fit(&prec_copy, &windows)),
        // Written to another run_windows path.
        ("path", &|| fit(&prec, &windows_copy)),
        // Fitted for this library path and this file, over a different candidate count:
        // the table at the path changed after the fit.
        ("count", &|| {
            let (p, w) = (
                std::fs::read(&prec).unwrap(),
                std::fs::read(&windows).unwrap(),
            );
            write_table(
                &prec,
                vec![
                    Col::U32("candidate_id".into(), vec![0, 1]),
                    Col::F32("predicted_irt".into(), vec![10.0, 10.0]),
                ],
            )
            .unwrap();
            let fitted = fit(&prec, &windows);
            std::fs::write(&prec, p).unwrap();
            std::fs::write(&windows, w).unwrap();
            assert_eq!(fitted.len(), 2);
            fitted
        }),
    ];
    for (tag, refused) in refusals {
        let w = refused();
        assert!(
            without_file(&windows, || extract(Some(w), &windows, &format!("{tag}_x"))).is_err(),
            "{tag}: windows that are not this extract's were used instead of the file"
        );
        let got = bytes(&extract(Some(refused()), &windows, tag).unwrap());
        assert_eq!(
            got.0, from_file.0,
            "{tag}: psms_extracted after the refusal"
        );
        assert_eq!(got.1, from_file.1, "{tag}: chromatograms after the refusal");
    }
}

/// The extract-to-compete core with retrace off writes the bytes it wrote before retrace
/// existed, whether the pass allows retrace or not (`ChainParams::retrace`) and whatever the
/// disabled `retrace` section holds; and `retrace.enabled` on a run read from mzML (3D, no
/// raw events) is refused with the reason, not run.
#[test]
fn the_chain_without_retrace_is_byte_identical_and_refuses_retrace_on_3d_input() {
    let (prec, frag) = craft_library();
    let ms2 = craft_ms2_with_decoy(true);
    let ms1 = craft_ms1();
    let base = Config::default();
    let seed = tmp("chain_seed.parquet");
    stages::search_seed::run(stages::search_seed::SearchSeedParams {
        observed_im_q: None,
        anchor_ladder: None,
        precursor_span: None,
        fragment_offset: None,
        ms2_scans: None,
        emit_calibrants: false,
        library: None,
        ms2: &ms2,
        library_precursors: &prec,
        library_fragments: &frag,
        out: &seed,
        cfg: &base.search_seed,
        bucket_size: base.extract.bucket_size,
    })
    .unwrap();
    let co = stages::convert::ConvertOutputs {
        ms1: ms1.clone(),
        ms2: ms2.clone(),
        isolation_windows: String::new(),
        ms2_to_ms1: String::new(),
        hashes: stages::convert::ConvertHashes {
            ms1: String::new(),
            ms2: String::new(),
            isolation_windows: String::new(),
            ms2_to_ms1: String::new(),
        },
        schemas: stages::convert::ConvertSchemas::for_source(false),
    };
    let chain = |cfg: &Config, allow: bool, tag: &str| {
        let dir = tmp(&format!("chain_{tag}"));
        std::fs::create_dir_all(&dir).unwrap();
        let out = stages::chain::extract_to_compete(stages::chain::ChainParams {
            cfg,
            config_hash: "test",
            lib_p: &prec,
            lib_f: &frag,
            converted: &co,
            seed: &seed,
            out_dir: &dir,
            lent_ms2: None,
            library: None,
            manifest: None,
            retrace: allow,
            extras: Default::default(),
        });
        (dir, out)
    };
    let bytes = |dir: &str| -> Vec<(String, Vec<u8>)> {
        let mut v: Vec<(String, Vec<u8>)> = [
            "run_windows.parquet",
            "cal.json",
            "psms_extracted.parquet",
            "chromatograms.parquet",
            "features.parquet",
            "psms_competed.parquet",
        ]
        .iter()
        .map(|n| (n.to_string(), std::fs::read(format!("{dir}/{n}")).unwrap()))
        .collect();
        v.sort();
        v
    };
    let (d0, o0) = chain(&base, false, "off");
    // The mass calibration extract matched with, which localise reads: the seed's on a run
    // without a bootstrap recalibration.
    assert_eq!(o0.unwrap().mass_cal, format!("{seed}.masscal.json"));
    assert!(
        mumdia_io::table::nrows(&format!("{d0}/psms_extracted.parquet")).unwrap() > 0,
        "the chain extracted nothing, so the comparison is between empty tables"
    );
    let want = bytes(&d0);
    let (d1, o1) = chain(&base, true, "allowed");
    o1.unwrap();
    assert_eq!(bytes(&d1), want, "allowing retrace changed a 3D chain");
    let disabled = Config::from_json(r#"{"retrace":{"im_half_width":0.02,"ms1":false}}"#).unwrap();
    let (d2, o2) = chain(&disabled, true, "disabled");
    o2.unwrap();
    assert_eq!(
        bytes(&d2),
        want,
        "a disabled retrace section changed a 3D chain"
    );
    assert!(!std::path::Path::new(&format!("{d2}/{}", stages::retrace::CENTROID_NAME)).exists());
    // Enabled: a pass that may retrace refuses the mzML-read run; the bootstrap pass, which
    // never retraces, runs it as before.
    let on = Config::from_json(r#"{"retrace":{"enabled":true}}"#).unwrap();
    let (_, refused) = chain(&on, true, "refused");
    let err = format!(
        "{:#}",
        refused.err().expect("retrace on 3D input must fail")
    );
    assert!(
        err.contains("retrace.enabled") && err.contains("native"),
        "{err}"
    );
    let (d3, o3) = chain(&on, false, "bootstrap");
    o3.unwrap();
    assert_eq!(bytes(&d3), want, "the bootstrap pass retraced");
}

#[test]
fn second_pass_extract_relaxation_and_mass_cal_override_propagate_to_report() {
    let (prec, frag) = craft_library();
    let ms2 = craft_ms2_with_decoy(true);
    let ms1 = craft_ms1();
    let mut cfg = Config::default();
    cfg.mbr.second_pass_gate_min_score = Some(0.0);
    cfg.mbr.second_pass_presence_min_fragments = Some(2);
    cfg.mbr.second_pass_reuse_mass_cal = true;
    cfg.apply_second_pass_extract(false);

    let seed = tmp("p2_relax_seed.parquet");
    stages::search_seed::run(stages::search_seed::SearchSeedParams {
        observed_im_q: None,
        anchor_ladder: None,
        precursor_span: None,
        fragment_offset: None,
        ms2_scans: None,
        emit_calibrants: false,
        library: None,
        ms2: &ms2,
        library_precursors: &prec,
        library_fragments: &frag,
        out: &seed,
        cfg: &cfg.search_seed,
        bucket_size: cfg.extract.bucket_size,
    })
    .unwrap();

    let custom_mc = tmp("first_pass.masscal.json");
    let mc = mumdia::masscal::MassCal {
        frag_ppm_offset: -1.5,
        frag_tol_ppm: 7.5,
        n_dev: 50,
        cal_passes: 2,
        ppm_residual_median: 0.0,
        ppm_residual_mad: 1.0,
        mz_cal_grid_mz: Vec::new(),
        mz_cal_grid_ppm: Vec::new(),
    };
    mumdia_io::json::write_json(&custom_mc, &mc.to_json()).unwrap();

    let co = stages::convert::ConvertOutputs {
        ms1,
        ms2,
        isolation_windows: String::new(),
        ms2_to_ms1: String::new(),
        hashes: stages::convert::ConvertHashes {
            ms1: String::new(),
            ms2: String::new(),
            isolation_windows: String::new(),
            ms2_to_ms1: String::new(),
        },
        schemas: stages::convert::ConvertSchemas::for_source(false),
    };
    let dir = tmp("p2_relax_chain");
    std::fs::create_dir_all(&dir).unwrap();
    let out = stages::chain::extract_to_compete(stages::chain::ChainParams {
        cfg: &cfg,
        config_hash: "test",
        lib_p: &prec,
        lib_f: &frag,
        converted: &co,
        seed: &seed,
        out_dir: &dir,
        lent_ms2: None,
        library: None,
        manifest: None,
        retrace: false,
        extras: stages::chain::PassExtras {
            mass_cal: Some(&custom_mc),
            ..Default::default()
        },
    })
    .unwrap();
    assert_eq!(out.mass_cal, custom_mc);

    let report: serde_json::Value =
        mumdia_io::json::read_json(&format!("{}/report.json", out.psms_extracted)).unwrap_or_else(
            |_| mumdia_io::json::read_json(&format!("{}.report.json", out.psms_extracted)).unwrap(),
        );
    let params = &report["params"];
    assert_eq!(params["gate_min_score"], 0.0);
    assert_eq!(params["presence_min_fragments"], 2);
    assert_eq!(params["effective_frag_tol_ppm"], 7.5);
    assert_eq!(params["frag_ppm_offset"], -1.5);
}

/// Under a trace pad (`extract::TracePad`, the second pass's quantification coverage, here
/// on 3D spectra) extract records each candidate's traces beyond its RT window, and nothing else
/// moves: `psms_extracted` (apex, gate, evidence) is the same file, and the features read
/// from the padded chromatograms are the features of the unpadded ones, because the stage
/// cuts every trace back to the window it finds in the table's report and the rows' rt_lo /
/// rt_hi. Only the traces reach further, which is what quantification reads.
#[test]
fn a_trace_pad_widens_the_traces_and_nothing_the_scores_read() {
    let (prec, frag) = craft_library();
    let ms2 = craft_ms2();
    // The window holds the scans at 110, 120 and 130 s of the 100-140 s run.
    let win = tmp("windows_pad.parquet");
    write_table(
        &win,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::F64("rt_pred_cal".into(), vec![120.0, 120.0]),
            Col::F64("rt_lo".into(), vec![105.0, 105.0]),
            Col::F64("rt_hi".into(), vec![135.0, 135.0]),
            Col::OptF64("im_pred_cal".into(), vec![None, None]),
            Col::OptF64("im_lo".into(), vec![None, None]),
            Col::OptF64("im_hi".into(), vec![None, None]),
        ],
    )
    .unwrap();
    let mut cfg = Config::default();
    cfg.extract.apex_count_window = 1;
    cfg.extract.presence_min_coelution = 1;
    cfg.extract.min_coelution_run = 1;
    let extract = |tag: &str, pad: Option<stages::extract::TracePad>| {
        let psms = tmp(&format!("psms_pad_{tag}.parquet"));
        let chrom = tmp(&format!("chrom_pad_{tag}.parquet"));
        stages::extract::run(stages::extract::ExtractParams {
            precursor_span: None,
            fragment_offset: None,
            rt_windows: None,
            retrace_skeleton: None,
            library: None,
            trace_pad: pad,
            chrom_im: false,
            sibling_bands: 1,
            scans: None,
            ms2: &ms2,
            library_precursors: &prec,
            library_fragments: &frag,
            run_windows: &win,
            ms1: None,
            mass_cal: None,
            out_psms: &psms,
            out_chrom: &chrom,
            restrict_candidates: None,
            cfg: &cfg.extract,
            config_hash: "test",
        })
        .unwrap();
        (psms, chrom)
    };
    let (psms0, chrom0) = extract("off", None);
    let (psms1, chrom1) = extract(
        "on",
        Some(stages::extract::TracePad {
            scans: 1,
            seconds: 0.0,
        }),
    );
    assert!(
        Table::read(&psms0).unwrap().nrows >= 1,
        "the target is extracted"
    );
    assert_eq!(
        std::fs::read(&psms0).unwrap(),
        std::fs::read(&psms1).unwrap(),
        "psms_extracted must not move under a trace pad"
    );
    // One scan at the 10 s cycle on each side: the traces reach 100 and 140 s.
    let axis = |chrom: &str| -> Vec<f32> {
        let mut v: Vec<f32> = Vec::new();
        mumdia::chromatograms::for_each_row(&TableFile::open(chrom).unwrap(), |r| {
            if !r.intensity.is_empty() && v.is_empty() {
                v = r.rt.to_vec();
            }
            Ok(())
        })
        .unwrap();
        v
    };
    assert_eq!(axis(&chrom0), vec![110.0, 120.0, 130.0]);
    assert_eq!(axis(&chrom1), vec![100.0, 110.0, 120.0, 130.0, 140.0]);
    let report = |p: &str| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(format!("{p}.report.json")).unwrap()).unwrap()
    };
    assert_eq!(report(&chrom1)["params"]["trace_pad_s"], 10.0);
    assert!(report(&chrom0)["params"].get("trace_pad_s").is_none());
    // The features are the unpadded ones, value for value and byte for byte.
    let features = |psms: &str, chrom: &str, tag: &str| {
        let out = tmp(&format!("features_pad_{tag}.parquet"));
        stages::features::run(stages::features::FeaturesParams {
            psms,
            chromatograms: chrom,
            seed: None,
            out: &out,
            out_pin: "",
            cfg: &cfg.features,
            q1_tolerances: None,
        })
        .unwrap();
        std::fs::read(&out).unwrap()
    };
    assert_eq!(
        features(&psms0, &chrom0, "off"),
        features(&psms1, &chrom1, "on"),
        "the features read padded traces cut back to the window"
    );
    // The cut is load-bearing: the same padded table without its report is read whole, and
    // its features differ.
    let bare = tmp("chrom_pad_bare.parquet");
    std::fs::copy(&chrom1, &bare).unwrap();
    assert_ne!(
        features(&psms0, &chrom0, "off2"),
        features(&psms1, &bare, "bare")
    );
    // A pad without the window columns is refused rather than read unclipped.
    let mut no_window = cfg.clone();
    no_window.extract.emit_rt_window = false;
    let err = stages::extract::run(stages::extract::ExtractParams {
        precursor_span: None,
        fragment_offset: None,
        rt_windows: None,
        retrace_skeleton: None,
        library: None,
        trace_pad: Some(stages::extract::TracePad {
            scans: 1,
            seconds: 0.0,
        }),
        chrom_im: false,
        sibling_bands: 1,
        scans: None,
        ms2: &ms2,
        library_precursors: &prec,
        library_fragments: &frag,
        run_windows: &win,
        ms1: None,
        mass_cal: None,
        out_psms: &tmp("psms_pad_nowin.parquet"),
        out_chrom: &tmp("chrom_pad_nowin.parquet"),
        restrict_candidates: None,
        cfg: &no_window.extract,
        config_hash: "test",
    })
    .unwrap_err()
    .to_string();
    assert!(err.contains("emit_rt_window"), "{err}");
}

/// The pad quantification needs: the fixed integration half-width (seconds when set, else
/// scans) plus the baseline flanks when baseline subtraction is on; nothing for the walked
/// window.
#[test]
fn the_trace_pad_follows_the_quant_integration_window() {
    use stages::extract::TracePad;
    let mut q = mumdia_core::config::QuantConfig::default();
    assert_eq!(
        TracePad::for_quant(&q),
        Some(TracePad {
            scans: 3,
            seconds: 0.0
        })
    );
    q.baseline_subtract = mumdia_core::config::BaselineSubtract::On;
    assert_eq!(
        TracePad::for_quant(&q).unwrap().scans,
        3 + q.baseline_flank_scans
    );
    q.fixed_window_s = 4.0;
    assert_eq!(
        TracePad::for_quant(&q),
        Some(TracePad {
            scans: q.baseline_flank_scans,
            seconds: 4.0
        })
    );
    q.fixed_window_s = 0.0;
    q.fixed_scan_halfwidth = 0;
    q.baseline_subtract = mumdia_core::config::BaselineSubtract::Off;
    assert_eq!(TracePad::for_quant(&q), None);
}
