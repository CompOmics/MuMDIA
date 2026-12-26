use super::*;
use mumdia_io::table::Table;

/// A store built from plain per-row traces, all rows belonging to one candidate, so
/// the axes deduplicate exactly as extract's window grid makes them.
fn store_of(rt: &[Vec<f32>], inten: &[Vec<f32>]) -> ChromStore {
    let mut s = ChromStore::new();
    for (i, (r, it)) in rt.iter().zip(inten).enumerate() {
        s.push(0, &format!("y{i}"), 0.0, r, it).unwrap();
    }
    s
}

/// The same rows, forced through [`peak_window`]'s MERGED union construction.
///
/// Distinct candidate ids alone do not force it. They stop the axis dedup, so each row
/// gets its own axis id, but the uniformity scan then finds exactly ONE axis id
/// whenever `rows.len() == 1` and takes the shared-axis fast path anyway -- which made
/// every single-row `peak_window_both` case compare the shared path against itself.
/// Clearing `axis_strict` withdraws the fast path's permission without touching a
/// stored value, so the merge runs over exactly the same samples for any row count.
fn store_of_unshared(rt: &[Vec<f32>], inten: &[Vec<f32>]) -> ChromStore {
    let mut s = ChromStore::new();
    for (i, (r, it)) in rt.iter().zip(inten).enumerate() {
        s.push(i as u32, &format!("y{i}"), 0.0, r, it).unwrap();
    }
    for strict in s.axis_strict.iter_mut() {
        *strict = false;
    }
    s
}

/// [`peak_window`] through BOTH union constructions, asserting they are bit-identical.
/// The shared-axis path is an accumulation into one profile array; the merged path is
/// the sort over every sample that replaced the two BTreeMaps. Every `peak_window`
/// test below goes through this, so each is also an equality test between the paths.
///
/// The routing is asserted rather than assumed: see [`store_of_unshared`] for why
/// distinct candidate ids were not enough on their own.
fn peak_window_both(
    rows: &[usize],
    rt: &[Vec<f32>],
    inten: &[Vec<f32>],
    frac: f64,
    grace: usize,
    hint: Option<f64>,
) -> (f64, f64, f64) {
    let merged_store = store_of_unshared(rt, inten);
    assert!(
        merged_store.axis_strict.iter().all(|&s| !s),
        "the merged fixture must refuse `peak_window`'s shared-axis fast path"
    );
    let shared = peak_window(rows, &store_of(rt, inten), frac, grace, hint);
    let merged = peak_window(rows, &merged_store, frac, grace, hint);
    let bits = |w: (f64, f64, f64)| (w.0.to_bits(), w.1.to_bits(), w.2.to_bits());
    assert_eq!(
        bits(shared),
        bits(merged),
        "shared-axis and merged-sample unions disagree: {shared:?} vs {merged:?}"
    );
    shared
}

/// [`fixed_window_indices`] through both nearest-sample searches, asserting they
/// agree: `false` forces the linear first-minimum scan the binary search replaced.
fn fixed_window_indices_both(
    rt: &[f32],
    apex: f64,
    half: usize,
    half_s: f64,
) -> Option<(usize, usize)> {
    let scanned = fixed_window_indices(rt, apex, half, half_s, false);
    let searched = fixed_window_indices(rt, apex, half, half_s, rt_is_sorted(rt));
    assert_eq!(
        scanned, searched,
        "scan and binary search disagree on {rt:?} at apex {apex}"
    );
    scanned
}

/// One candidate's fragment areas as the two parallel slices `select_fragment_areas`
/// reads (it used to take a `Vec<(f64, f32)>`).
fn split_areas(pairs: &[(f64, f32)]) -> (Vec<f64>, Vec<f32>) {
    (
        pairs.iter().map(|p| p.0).collect(),
        pairs.iter().map(|p| p.1).collect(),
    )
}

fn quant_test_path(name: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!("mumdia_quant_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!("{n}_{name}"))
        .to_string_lossy()
        .into_owned()
}

#[test]
fn trapezoid_area() {
    // triangle: rt 0,1,2 ; int 0,2,0 -> area = 2
    assert!((trapezoid(&[0.0, 1.0, 2.0], &[0.0, 2.0, 0.0]) - 2.0).abs() < 1e-9);
    // single point -> raw intensity
    assert_eq!(trapezoid(&[5.0], &[7.0]), 7.0);
}

#[test]
fn trapezoid_window_clips_to_range() {
    let rt = [0.0f32, 1.0, 2.0, 3.0, 4.0];
    let it = [0.0f32, 5.0, 10.0, 5.0, 0.0];
    // Whole trace: symmetric triangle, area = 20.
    assert!((trapezoid(&rt, &it) - 20.0).abs() < 1e-9);
    // Restricted to [1,3]: samples (1,5),(2,10),(3,5) -> 7.5 + 7.5 = 15.
    assert!((trapezoid_window(&rt, &it, 1.0, 3.0, false, true) - 15.0).abs() < 1e-9);
    // Window with a single in-range sample returns that raw intensity.
    assert_eq!(trapezoid_window(&rt, &it, 2.0, 2.0, false, true), 10.0);
    // Empty window integrates to 0.
    assert_eq!(trapezoid_window(&rt, &it, 10.0, 20.0, false, true), 0.0);
}

#[test]
fn center_envelope_clips_wing_interference() {
    // A clean rise-then-fall peak is left unchanged.
    let clean = [1.0f32, 3.0, 6.0, 3.0, 1.0];
    let mut env = clean;
    center_envelope_1d(&mut env);
    assert_eq!(env, clean);
    // Interference bump in the right wing (idx4 rises back to 5.0 after the
    // trough at idx3=2.0): apex idx2, the outward running-min caps it to 2.0.
    let interf = [1.0f32, 4.0, 10.0, 2.0, 5.0, 1.0];
    let mut env = interf;
    center_envelope_1d(&mut env);
    assert_eq!(env, [1.0, 4.0, 10.0, 2.0, 2.0, 1.0]);
    // Enabling the envelope removes the bump, so the integrated area shrinks.
    let rt = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0];
    let off = trapezoid_window(&rt, &interf, 0.0, 5.0, false, true);
    let on = trapezoid_window(&rt, &interf, 0.0, 5.0, true, true);
    assert!(
        on < off,
        "envelope should not increase the area (on={on}, off={off})"
    );
}

#[test]
fn the_sorted_window_search_integrates_the_bits_of_the_scan() {
    // Repeated retention times, windows on and between samples, empty, reversed,
    // outside the trace and NaN bounds: the binary search must select exactly the
    // samples the scan selects.
    let rt = [0.0f32, 0.5, 0.5, 1.0, 2.0, 2.0, 2.0, 3.5, 4.0, 6.0];
    let it = [1.0f32, 3.0, 2.0, 7.0, 9.0, 4.0, 8.0, 2.0, 5.0, 1.0];
    let b = [-1.0, 0.0, 0.25, 0.5, 1.0, 2.0, 2.5, 4.0, 6.0, 7.0, f64::NAN];
    for &lo in &b {
        for &hi in &b {
            for env in [false, true] {
                let scan = trapezoid_window(&rt, &it, lo, hi, env, false);
                let search = trapezoid_window(&rt, &it, lo, hi, env, true);
                assert_eq!(scan.to_bits(), search.to_bits(), "[{lo}, {hi}] env {env}");
            }
        }
    }
}

#[test]
fn the_flank_quantile_by_selection_is_the_sorted_one() {
    let it = [
        3.0f32, -0.0, 0.0, 9.0, 1.0, 1.0, 7.0, 2.0, 5.0, 4.0, 0.5, 8.0,
    ];
    let sorted_pick = |lo: usize, hi: usize, flank: usize, q: f64| -> f32 {
        let mut v: Vec<f32> = it[lo.saturating_sub(flank)..lo].to_vec();
        v.extend_from_slice(&it[hi..(hi + flank).min(it.len())]);
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        v[(((v.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize).min(v.len() - 1)]
    };
    for lo in 0..it.len() {
        for hi in lo..=it.len() {
            for flank in [0, 1, 3, 6] {
                for q in [0.0, 0.2, 0.5, 0.75, 1.0] {
                    assert_eq!(
                        flank_baseline(&it, lo, hi, flank, q).to_bits(),
                        sorted_pick(lo, hi, flank, q).to_bits()
                    );
                }
            }
        }
    }
}

#[test]
fn peak_window_bounds_summed_xic_and_rejects_lone_interferent() {
    // Two fragments share an RT grid. Fragment 0 is the real co-eluting peptide
    // peaking at rt=6; fragment 1 is a lone interferent spiking at rt=1, well
    // separated (>= 2 zero scans) so the grace walk cannot bridge to it. The
    // SUMMED XIC apex lands on rt=6 and the window brackets the real peak only,
    // even though the interferent is tall.
    let grid: Vec<f32> = (0..12).map(|k| k as f32).collect();
    let real = vec![
        0.0f32, 0.0, 0.0, 0.0, 2.0, 6.0, 10.0, 6.0, 2.0, 0.0, 0.0, 0.0,
    ];
    let interf = vec![
        0.0f32, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let ch_rt = vec![grid.clone(), grid.clone()];
    let ch_int = vec![real, interf];
    let (lo, hi, _) = peak_window_both(&[0, 1], &ch_rt, &ch_int, 1.0 / 6.0, 1, None);
    // Apex rt=6 (sum=10); 1/6 threshold ~1.67. Left: idx4(2)>=thr, idx3/idx2=0
    // -> 2 consecutive misses stop at rt=4. Right: symmetric stop at rt=8.
    assert_eq!(lo, 4.0);
    assert_eq!(hi, 8.0);
    // The interferent spike at rt=1 is outside [lo,hi], so its windowed area is 0.
    assert_eq!(
        trapezoid_window(&ch_rt[1], &ch_int[1], lo, hi, false, true),
        0.0
    );
}

#[test]
fn peak_window_grace_bridges_single_dip() {
    // Summed profile with a single-scan dip below threshold on the right shoulder,
    // then recovery. grace=1 must bridge the dip; grace=0 must stop at it.
    // apex=10 at idx4; threshold at 1/3 -> 3.33. Right side: 5,1(dip),5,0.
    let grid: Vec<f32> = (0..9).map(|k| k as f32).collect();
    let prof = vec![0.0f32, 0.0, 1.0, 5.0, 10.0, 5.0, 1.0, 5.0, 0.0];
    let ch_rt = vec![grid.clone()];
    let ch_int = vec![prof];
    let (_, hi1, _) = peak_window_both(&[0], &ch_rt, &ch_int, 1.0 / 3.0, 1, None);
    let (_, hi0, _) = peak_window_both(&[0], &ch_rt, &ch_int, 1.0 / 3.0, 0, None);
    // grace=1 bridges the idx6 dip (1.0 < 3.33) and includes idx7 (5.0) -> rt 7.
    assert_eq!(hi1, 7.0);
    // grace=0 stops at the first sub-threshold scan -> last above-threshold rt 5.
    assert_eq!(hi0, 5.0);
}

#[test]
fn peak_window_apex_prefers_coelution_over_lone_interferent() {
    // Four real fragments co-elute at idx5 (each modest); one interferent fragment
    // has a lone tall spike at idx1. A plain summed-intensity argmax picks the
    // interferent (20 > 12); the co-elution rule ("-1 for robustness" on fragment
    // count) must pick idx5 (rt=5) where 4 fragments co-elute. This is the B-apex-
    // on-noise failure (candidate 7064964).
    let grid: Vec<f32> = (0..9).map(|k| k as f32).collect();
    let real = vec![0.0f32, 0.0, 0.0, 0.0, 2.0, 3.0, 2.0, 0.0, 0.0];
    let interf = vec![0.0f32, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let ch_rt = vec![
        grid.clone(),
        grid.clone(),
        grid.clone(),
        grid.clone(),
        grid.clone(),
    ];
    let ch_int = vec![
        real.clone(),
        real.clone(),
        real.clone(),
        real.clone(),
        interf,
    ];
    let (_, _, apex) = peak_window_both(&[0, 1, 2, 3, 4], &ch_rt, &ch_int, 1.0 / 6.0, 1, None);
    assert_eq!(
        apex, 5.0,
        "apex must be the 4-fragment co-elution scan, not the lone interferent spike"
    );
}

#[test]
fn identified_apex_anchors_window_against_brighter_off_apex_peak() {
    // All fragments share a bright interference peak at rt=1, so even the
    // legacy co-elution detector selects it. The identification apex at rt=5
    // must instead anchor the descent walk around the identified peak.
    let grid: Vec<f32> = (0..10).map(|k| k as f32).collect();
    let trace = vec![0.0f32, 50.0, 0.0, 0.0, 5.0, 10.0, 5.0, 0.0, 0.0, 0.0];
    let ch_rt = vec![grid.clone(), grid.clone(), grid.clone()];
    let ch_int = vec![trace.clone(), trace.clone(), trace];

    let (_, _, legacy_apex) = peak_window_both(&[0, 1, 2], &ch_rt, &ch_int, 1.0 / 6.0, 1, None);
    assert_eq!(legacy_apex, 1.0);

    let (lo, hi, anchored_apex) =
        peak_window_both(&[0, 1, 2], &ch_rt, &ch_int, 1.0 / 6.0, 1, Some(5.1));
    assert_eq!(anchored_apex, 5.0);
    assert!(lo > 1.0 && hi >= 5.0, "anchored window was [{lo}, {hi}]");

    let (_, _, nonfinite_fallback) =
        peak_window_both(&[0, 1, 2], &ch_rt, &ch_int, 1.0 / 6.0, 1, Some(f64::NAN));
    assert_eq!(nonfinite_fallback, legacy_apex);
}

#[test]
fn fragment_summary_distinguishes_missing_zero_and_positive_traces() {
    assert_eq!(
        summarize_fragment_areas(None, 3),
        (None, 0, "no_fragment_traces")
    );
    assert_eq!(
        summarize_fragment_areas(Some(&[0.0, -1.0, f64::NAN]), 3),
        (None, 0, "no_positive_fragment_area")
    );
    assert_eq!(
        summarize_fragment_areas(Some(&[0.0, 2.0, 5.0, f64::INFINITY]), 3),
        (Some(7.0), 2, "quantified")
    );
}

#[test]
fn protein_rollup_uses_one_maximum_per_base_peptide() {
    let mut groups = ProteinBaseQuant::new();
    add_protein_base_quantity(&mut groups, "PG", 10, Some(12.0));
    add_protein_base_quantity(&mut groups, "PG", 10, Some(20.0));
    add_protein_base_quantity(&mut groups, "PG", 11, Some(5.0));
    add_protein_base_quantity(&mut groups, "PG", 12, None);

    let bases = &groups["PG"];
    assert_eq!(bases.len(), 2, "only quantifiable unique bases count");
    assert_eq!(
        rollup_protein_bases(bases, RollupMethod::Sum, 3),
        (Some(25.0), 2, "quantified")
    );
    assert_eq!(
        rollup_protein_bases(bases, RollupMethod::TopNSum, 1),
        (Some(20.0), 2, "quantified")
    );

    add_protein_base_quantity(&mut groups, "NO_QUANT", 99, None);
    assert_eq!(
        rollup_protein_bases(&groups["NO_QUANT"], RollupMethod::Sum, 3),
        (None, 0, "no_quantifiable_peptide")
    );
}

/// A second-pass candidate is flagged in a run exactly when its entry (the first-pass id
/// of its precursor, or of its paired target for a decoy) was accepted in that run.
#[test]
fn first_pass_ids_of_run_maps_second_pass_ids_through_their_entries() {
    // New ids 0..5: targets 0 (entry 7), 1 (entry 9), 3 (entry 12); decoys 2 (pair of 9)
    // and 4 (pair of 12).
    let entry_of = vec![7u32, 9, 9, 12, 12];
    let accepted_0 = [7u32, 12];
    let accepted_1 = [9u32];
    let accepted_2 = [99u32];
    assert_eq!(
        first_pass_ids_of_run(&entry_of, &accepted_0),
        [0u32, 3, 4].into()
    );
    assert_eq!(
        first_pass_ids_of_run(&entry_of, &accepted_1),
        [1u32, 2].into()
    );
    assert!(first_pass_ids_of_run(&entry_of, &accepted_2).is_empty());
    assert!(first_pass_ids_of_run(&entry_of, &[]).is_empty());
    assert!(first_pass_ids_of_run(&[], &accepted_0).is_empty());
}

/// `first_pass_ids` adds the column `first_pass_id` (last) and moves the table to
/// peptide_quant v3; every other column, the quantities and the protein table are those
/// of the run without it, and without it there is no such column and the table is v2.
#[test]
fn first_pass_flag_adds_one_column_and_changes_nothing_else() {
    let scored = quant_test_path("fp_scored.parquet");
    let chrom = quant_test_path("fp_chrom.parquet");
    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), vec![1, 2, 3]),
            Col::U32("base_peptide_id".into(), vec![10, 11, 12]),
            Col::Str(
                "peptidoform".into(),
                vec!["PEP1".into(), "PEP2".into(), "PEP3".into()],
            ),
            Col::I32("charge".into(), vec![2, 2, 3]),
            Col::Str("label".into(), vec!["target".into(); 3]),
            Col::Str("protein_group".into(), vec!["PG".into(); 3]),
            Col::F64("peptide_q_value".into(), vec![0.0; 3]),
            Col::F64("apex_rt".into(), vec![5.0; 3]),
            Col::F64("elution_lo".into(), vec![4.0; 3]),
            Col::F64("elution_hi".into(), vec![6.0; 3]),
        ],
    )
    .unwrap();
    let grid: Vec<f32> = (0..10).map(|rt| rt as f32).collect();
    let peak = vec![0.0f32, 0.0, 0.0, 0.0, 5.0, 10.0, 5.0, 0.0, 0.0, 0.0];
    write_table(
        &chrom,
        vec![
            Col::U32("candidate_id".into(), vec![1, 2, 3]),
            Col::Str(
                "frag_name".into(),
                vec!["b2".into(), "y3".into(), "y4".into()],
            ),
            Col::ListF32("rt".into(), vec![grid.clone(), grid.clone(), grid]),
            Col::ListF32("intensity".into(), vec![peak.clone(), peak.clone(), peak]),
        ],
    )
    .unwrap();
    let cfg = QuantConfig::previous_defaults();
    let quant_once = |ids: Option<&BTreeSet<u32>>| -> (String, String) {
        let pep = quant_test_path("fp_peptide.parquet");
        let prot = quant_test_path("fp_protein.parquet");
        run(QuantParams {
            psms_scored: &scored,
            chromatograms: &[ChromTable::whole(&chrom)],
            out_peptide: Some(&pep),
            out_protein: Some(&prot),
            out_fragment: None,
            out_peak_bounds: None,
            out_quant_fragments: None,
            cfg: &cfg,
            config_hash: "test",
            cross_run: None,
            export_cross_run: false,
            first_pass_ids: ids,
            confidence_first_pass_ids: None,
            pattern_fragments: None,
            q1: None,
        })
        .unwrap();
        (pep, prot)
    };
    let report_of = |path: &str| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(format!("{path}.report.json")).unwrap())
            .unwrap()
    };
    let (pep0, prot0) = quant_once(None);
    // Candidate 2 had no first-pass identification in this run; 99 is not in the table.
    let ids: BTreeSet<u32> = [1u32, 3, 99].into();
    let (pep1, prot1) = quant_once(Some(&ids));

    let t0 = Table::read(&pep0).unwrap();
    let t1 = Table::read(&pep1).unwrap();
    let cols0 = mumdia_io::table::column_names(&pep0).unwrap();
    let cols1 = mumdia_io::table::column_names(&pep1).unwrap();
    assert!(!cols0.iter().any(|c| c == FIRST_PASS_ID));
    assert_eq!(cols1.last().map(String::as_str), Some(FIRST_PASS_ID));
    assert_eq!(&cols1[..cols1.len() - 1], &cols0[..]);
    assert_eq!(t1.bool(FIRST_PASS_ID).unwrap(), vec![true, false, true]);
    assert_eq!(
        t0.u32("candidate_id").unwrap(),
        t1.u32("candidate_id").unwrap()
    );
    assert_eq!(
        t0.opt_f64("quantity").unwrap(),
        t1.opt_f64("quantity").unwrap()
    );
    assert_eq!(
        t0.str("quant_status").unwrap(),
        t1.str("quant_status").unwrap()
    );
    assert_eq!(
        std::fs::read(&prot0).unwrap(),
        std::fs::read(&prot1).unwrap(),
        "the protein table does not depend on the flag"
    );

    let r0 = report_of(&pep0);
    let r1 = report_of(&pep1);
    assert_eq!(r0["schema_version"], 2);
    assert!(r0["stats"].get("first_pass_id_rows").is_none());
    assert_eq!(r1["schema_version"], 3);
    assert_eq!(r1["stats"]["first_pass_id_rows"], 2);
    let p0 = report_of(&prot0);
    let p1 = report_of(&prot1);
    assert_eq!(p0["schema_version"], p1["schema_version"]);
    assert_eq!(p0["stats"], p1["stats"]);
}

// Also the legacy-artifact regression: this chromatogram table carries no
// `predicted_intensity` column, as every artifact written before that column existed
// does. Quant must still read it and quantify from it unchanged.
#[test]
fn quant_run_preserves_unquantifiable_ids_and_applied_window_contract() {
    let scored = quant_test_path("scored.parquet");
    let chrom = quant_test_path("chrom.parquet");
    let peptide = quant_test_path("peptide_quant.parquet");
    let protein = quant_test_path("protein_quant.parquet");
    let fragment = quant_test_path("fragment_quant.parquet");
    let bounds = quant_test_path("peak_bounds.parquet");

    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), vec![1, 2, 3, 4]),
            Col::U32("base_peptide_id".into(), vec![10, 10, 11, 12]),
            Col::Str(
                "peptidoform".into(),
                vec!["PEP1".into(), "PEP2".into(), "PEP3".into(), "PEP4".into()],
            ),
            Col::I32("charge".into(), vec![2, 3, 2, 2]),
            Col::Str("label".into(), vec!["target".into(); 4]),
            Col::Str(
                "protein_group".into(),
                vec!["PG".into(), "PG".into(), "EMPTY".into(), "ZERO".into()],
            ),
            Col::F64("peptide_q_value".into(), vec![0.0; 4]),
            Col::F64("apex_rt".into(), vec![5.0; 4]),
            Col::F64("elution_lo".into(), vec![4.0; 4]),
            Col::F64("elution_hi".into(), vec![6.0; 4]),
        ],
    )
    .unwrap();

    let grid: Vec<f32> = (0..10).map(|rt| rt as f32).collect();
    let c1a = vec![0.0f32, 50.0, 0.0, 0.0, 5.0, 10.0, 5.0, 0.0, 0.0, 0.0];
    let c1b = vec![0.0f32, 25.0, 0.0, 0.0, 2.5, 5.0, 2.5, 0.0, 0.0, 0.0];
    let c2 = vec![0.0f32, 0.0, 0.0, 0.0, 10.0, 20.0, 10.0, 0.0, 0.0, 0.0];
    let zero = vec![0.0f32; 10];
    write_table(
        &chrom,
        vec![
            Col::U32("candidate_id".into(), vec![1, 1, 2, 4]),
            Col::Str(
                "frag_name".into(),
                vec!["b2".into(), "y3".into(), "b4".into(), "y5".into()],
            ),
            Col::ListF32(
                "rt".into(),
                vec![grid.clone(), grid.clone(), grid.clone(), grid],
            ),
            Col::ListF32("intensity".into(), vec![c1a, c1b, c2, zero]),
        ],
    )
    .unwrap();

    // The walked-window contract: pin the window off, which is no longer the default.
    let cfg = QuantConfig {
        fixed_scan_halfwidth: 0,
        ..QuantConfig::previous_defaults()
    };
    let rows = run(QuantParams {
        psms_scored: &scored,
        chromatograms: &[ChromTable::whole(&chrom)],
        out_peptide: Some(&peptide),
        out_protein: Some(&protein),
        out_fragment: Some(&fragment),
        out_peak_bounds: Some(&bounds),
        out_quant_fragments: None,
        cfg: &cfg,
        config_hash: "test",
        cross_run: None,
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();
    assert_eq!(rows, (4, 3));

    let pq = Table::read(&peptide).unwrap();
    assert_eq!(pq.u32("base_peptide_id").unwrap(), vec![10, 10, 11, 12]);
    assert_eq!(
        pq.str("quant_status").unwrap(),
        vec![
            "quantified",
            "quantified",
            "no_fragment_traces",
            "no_positive_fragment_area"
        ]
    );
    assert_eq!(pq.i32("n_fragments_used").unwrap(), vec![2, 1, 0, 0]);
    let quantities = pq.opt_f64("quantity").unwrap();
    assert_eq!(quantities[0], Some(22.5));
    assert_eq!(quantities[1], Some(30.0));
    assert_eq!(quantities[2], None);
    assert_eq!(quantities[3], None);
    assert_eq!(
        pq.opt_f64("integration_apex_rt").unwrap(),
        vec![Some(5.0), Some(5.0), None, Some(5.0)]
    );
    assert_eq!(pq.opt_f64("integration_lo_rt").unwrap()[0], Some(4.0));
    assert_eq!(pq.opt_f64("integration_hi_rt").unwrap()[0], Some(6.0));

    let gq = Table::read(&protein).unwrap();
    let names = gq.str("protein_group").unwrap();
    let values = gq.opt_f64("quantity").unwrap();
    let statuses = gq.str("quant_status").unwrap();
    let counts = gq.i32("n_peptides").unwrap();
    let by_group: HashMap<_, _> = names
        .into_iter()
        .enumerate()
        .map(|(i, name)| (name, (values[i], statuses[i].clone(), counts[i])))
        .collect();
    assert_eq!(by_group["PG"], (Some(30.0), "quantified".to_string(), 1));
    assert_eq!(
        by_group["EMPTY"],
        (None, "no_quantifiable_peptide".to_string(), 0)
    );
    assert_eq!(
        by_group["ZERO"],
        (None, "no_quantifiable_peptide".to_string(), 0)
    );

    let fq = Table::read(&fragment).unwrap();
    assert_eq!(fq.nrows, 3, "the all-zero ion must not be exported");
    assert!(fq.f64("quantity").unwrap().iter().all(|area| *area > 0.0));

    // The profile centre places the window on the top predicted fragments, so it is
    // refused on this table too, even under a rule that ranks by observed area: every
    // prediction would read 0, and the window would follow table order.
    let profile = QuantConfig {
        window_centre: WindowCentre::Profile,
        ..QuantConfig::previous_defaults()
    };
    let err = run(QuantParams {
        psms_scored: &scored,
        chromatograms: &[ChromTable::whole(&chrom)],
        out_peptide: Some(&peptide),
        out_protein: Some(&protein),
        out_fragment: None,
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg: &profile,
        config_hash: "test",
        cross_run: None,
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap_err()
    .to_string();
    assert!(err.contains("quant.window_centre = Profile"), "{err}");
}

#[test]
fn peak_window_never_collapses_to_single_sample() {
    // A sharp ~1-scan summed XIC (both apex shoulders below the 1/6 threshold)
    // would collapse the peak_bounds window to lo==hi; trapezoid_window would then
    // return the raw apex HEIGHT (10) rather than a time-integrated area. Grid step
    // is 2 s so the true triangle area (20) differs from the height (10), proving
    // the widening yields intensity*seconds units consistent with broad peaks.
    let grid = vec![0.0f32, 2.0, 4.0, 6.0, 8.0];
    let spike = vec![0.0f32, 0.0, 10.0, 0.0, 0.0];
    let ch_rt = vec![grid.clone()];
    let ch_int = vec![spike];
    let (lo, hi, apex) = peak_window_both(&[0], &ch_rt, &ch_int, 1.0 / 6.0, 1, None);
    assert_eq!(apex, 4.0, "apex should be the summed-XIC max rt");
    assert!(hi > lo, "window must have nonzero width: lo={lo} hi={hi}");
    let a = trapezoid_window(&ch_rt[0], &ch_int[0], lo, hi, false, true);
    assert!(
        (a - 20.0).abs() < 1e-9,
        "expected triangle area 20, not height 10, got {a}"
    );
}

#[test]
fn fixed_window_scan_and_second_forms_select_the_apex_subwindow() {
    // 1 s grid, triangle apex at 5 s.
    let rt: Vec<f32> = (0..11).map(|i| i as f32).collect();
    let it = vec![0.0f32, 0.0, 0.0, 0.0, 5.0, 10.0, 5.0, 0.0, 0.0, 0.0, 0.0];
    // +/-1 scan around the apex sample: (4,5),(5,10),(6,5) -> 7.5 + 7.5 = 15.
    assert!((trapezoid_fixed_opts(&rt, &it, 5.0, 1, 0.0, false, None) - 15.0).abs() < 1e-9);
    // +/-1 s is the same three samples on this grid.
    assert!((trapezoid_fixed_opts(&rt, &it, 5.0, 0, 1.0, false, None) - 15.0).abs() < 1e-9);
    // The seconds form overrides the scan count, as its doc comment claims.
    assert!((trapezoid_fixed_opts(&rt, &it, 5.0, 5, 1.0, false, None) - 15.0).abs() < 1e-9);
    // A degenerate window (both half-widths 0) is widened to two samples rather
    // than returning the apex HEIGHT as if it were an area: (5,10),(6,5) -> 7.5.
    // Reporting an intensity where every other candidate reports intensity x seconds
    // mixes units within one run and corrupts relative and LFQ quantities, which is
    // the same reason `peak_window` widens its own collapsed window. Unreachable from
    // a config -- both zero means no fixed window at all -- but the helper is called
    // directly here and the units must hold at the boundary.
    assert_eq!(
        trapezoid_fixed_opts(&rt, &it, 5.0, 0, 0.0, false, None),
        7.5
    );
    assert_eq!(fixed_window_indices_both(&rt, 5.0, 0, 0.0), Some((5, 7)));
    // A window wider than the trace integrates the whole trace (area 20).
    assert!((trapezoid_fixed_opts(&rt, &it, 5.0, 0, 100.0, false, None) - 20.0).abs() < 1e-9);
    // An apex off the sampled range still integrates around the nearest sample.
    assert_eq!(
        trapezoid_fixed_opts(&rt, &it, -50.0, 0, 0.0, false, None),
        0.0
    );
    // Empty trace integrates to 0 rather than panicking on the index math.
    assert_eq!(
        trapezoid_fixed_opts(&[], &[], 5.0, 3, 0.0, false, None),
        0.0
    );
    assert_eq!(fixed_window_indices_both(&[], 5.0, 3, 0.0), None);
    assert_eq!(fixed_window_indices_both(&rt, 5.0, 1, 0.0), Some((4, 7)));
    assert_eq!(fixed_window_indices_both(&rt, 5.0, 0, 1.0), Some((4, 7)));

    // Distance guard on the seconds form: an apex far outside the sampled range has
    // NO sample inside +/- half_s, so the window is empty and the area is 0. Before
    // the guard the nearest sample was included however far away it was, so a weak
    // fragment sampled 45 s from the apex contributed its off-peak intensity as this
    // candidate's area -- while `trapezoid_window`, given the same RT bounds,
    // correctly returns 0.
    assert_eq!(fixed_window_indices_both(&rt, -50.0, 0, 5.0), None);
    assert_eq!(
        trapezoid_fixed_opts(&rt, &it, -50.0, 0, 5.0, false, None),
        0.0
    );
    // Just inside the guard, the sample is kept (and widened to two).
    assert_eq!(fixed_window_indices_both(&rt, -4.0, 0, 5.0), Some((0, 2)));
    // A single-sample trace cannot be widened, and must not panic.
    assert_eq!(
        fixed_window_indices_both(&rt[0..1], 0.0, 0, 1.0),
        Some((0, 1))
    );
}

/// A flank sample that is not a number is no background: the quantile is taken over the
/// finite ones, and flanks without one give 0.
#[test]
fn flank_baseline_reads_finite_samples_only() {
    let it = [1.0f32, f32::NAN, 9.0, 9.0, 9.0, 5.0, f32::NAN];
    // Flanks 1, NaN | 5, NaN: the finite ones are 1 and 5.
    assert_eq!(flank_baseline(&it, 2, 5, 2, 1.0), 5.0);
    assert_eq!(flank_baseline(&it, 2, 5, 2, 0.0), 1.0);
    assert_eq!(
        flank_baseline(&[f32::NAN, 9.0, f32::NAN], 1, 2, 1, 0.5),
        0.0
    );
    // Finite flanks are read as they were.
    let fin = [1.0f32, 3.0, 9.0, 9.0, 9.0, 5.0, 7.0];
    assert_eq!(flank_baseline(&fin, 2, 5, 2, 0.5), 5.0);
}

/// The seconds window holds the samples within `half_s` of the apex. On a trace that is
/// not sorted a sample far beyond the apex has a negative signed difference, which the
/// test used to pass.
#[test]
fn the_fixed_seconds_window_reads_a_distance_on_an_unsorted_trace() {
    // The apex samples (10, 10.5) between one far above and one far below them.
    let rt = [50.0f32, 10.0, 10.5, -30.0];
    assert_eq!(fixed_window_indices(&rt, 10.0, 0, 1.0, false), Some((1, 3)));
    let rt = [9.5f32, 50.0, 10.0, 10.4, 90.0];
    assert_eq!(fixed_window_indices(&rt, 10.0, 0, 1.0, false), Some((2, 4)));
    // A sorted trace keeps its window.
    let sorted = [8.0f32, 9.5, 10.0, 10.4, 12.0];
    assert_eq!(
        fixed_window_indices_both(&sorted, 10.0, 0, 1.0),
        Some((1, 4))
    );
}

/// Under `quant.q1_fragments` the pattern set is chosen first and the masked fragments
/// then left out of the fit: the account marks the set less the masked ones, not the
/// next fragment that a set chosen without them would take.
#[test]
fn the_pattern_account_masks_after_choosing_the_set() {
    let n = quant_pattern::PATTERN_FRAGMENTS + 2;
    // Library intensity falling with the slot, every fragment observed.
    let preds: Vec<f32> = (0..n).map(|k| 1.0 - 0.05 * k as f32).collect();
    let areas = vec![10.0f64; n];
    let names: Vec<String> = (0..n).map(|k| format!("f{k}")).collect();
    let name_refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    let eligible = vec![true; n];
    let account = |masked: &[bool]| {
        fragment_account(
            &FragmentAccountInput {
                areas: &areas,
                preds: &preds,
                names: &name_refs,
                weights: None,
                eligible: &eligible,
                masked,
            },
            DetailRule::Pattern,
            0,
            FragmentSelection::PatternFit,
        )
    };
    let set = quant_pattern::PATTERN_FRAGMENTS;
    let plain = account(&[]);
    assert_eq!(plain.selected.iter().filter(|&&b| b).count(), set);
    assert!(plain.selected[..set].iter().all(|&b| b) && !plain.selected[set]);
    // Slot 2 masked: it keeps its rank in the set and is not selected, and the slot
    // after the set is not taken in its place.
    let mut mask = vec![false; n];
    mask[2] = true;
    let masked = account(&mask);
    assert_eq!(masked.rank, plain.rank);
    assert_eq!(masked.rank[2], 3);
    assert!(!masked.selected[2] && !masked.selected[set]);
    assert_eq!(masked.selected.iter().filter(|&&b| b).count(), set - 1);
}

/// docs/31 F2 for quant: a transfer flag that is present must be readable. An absent
/// one is a table that never saw `mumdia mbr`; one of another type used to read as no
/// transfers at exit 0.
#[test]
fn a_malformed_transfer_flag_is_an_error_not_a_run_without_transfers() {
    let (_, chrom) = selection_fixture(true);
    // One target above the q threshold: quantified only as a transfer.
    let scored_with = |name: &str, flag: Option<Col>| -> String {
        let path = quant_test_path(name);
        let mut cols = vec![
            Col::U32("candidate_id".into(), vec![1]),
            Col::U32("base_peptide_id".into(), vec![10]),
            Col::Str("peptidoform".into(), vec!["PEP1".into()]),
            Col::I32("charge".into(), vec![2]),
            Col::Str("label".into(), vec!["target".into()]),
            Col::Str("protein_group".into(), vec!["PG".into()]),
            Col::F64("peptide_q_value".into(), vec![0.5]),
            Col::F64("apex_rt".into(), vec![5.0]),
            Col::F64("elution_lo".into(), vec![0.0]),
            Col::F64("elution_hi".into(), vec![10.0]),
        ];
        cols.extend(flag);
        write_table(&path, cols).unwrap();
        path
    };
    let cfg = QuantConfig::previous_defaults();
    let quantify = |scored: &str| {
        let peptide = quant_test_path("xfer_peptide.parquet");
        let protein = quant_test_path("xfer_protein.parquet");
        run(QuantParams {
            psms_scored: scored,
            chromatograms: &[ChromTable::whole(&chrom)],
            out_peptide: Some(&peptide),
            out_protein: Some(&protein),
            out_fragment: None,
            out_peak_bounds: None,
            out_quant_fragments: None,
            cfg: &cfg,
            config_hash: "test",
            cross_run: None,
            export_cross_run: false,
            first_pass_ids: None,
            confidence_first_pass_ids: None,
            pattern_fragments: None,
            q1: None,
        })
    };
    let flag = |v: bool| Some(Col::Bool("is_transferred".into(), vec![v]));
    assert_eq!(
        quantify(&scored_with("xfer_yes.parquet", flag(true)))
            .unwrap()
            .0,
        1
    );
    assert_eq!(
        quantify(&scored_with("xfer_no.parquet", flag(false)))
            .unwrap()
            .0,
        0
    );
    assert_eq!(
        quantify(&scored_with("xfer_absent.parquet", None))
            .unwrap()
            .0,
        0
    );
    let as_int = Some(Col::I32("is_transferred".into(), vec![1]));
    let err = quantify(&scored_with("xfer_int.parquet", as_int)).unwrap_err();
    assert!(format!("{err:#}").contains("is_transferred"), "{err:#}");
}

#[test]
fn flank_baseline_uses_the_flank_quantile() {
    let it = vec![1.0f32, 3.0, 100.0, 100.0, 100.0, 5.0, 7.0];
    // Window [2,5) with 2-sample flanks -> flank pool [1,3,5,7].
    // Median: position round(3 * 0.5) = 2 -> 5.
    assert_eq!(flank_baseline(&it, 2, 5, 2, 0.5), 5.0);
    // Lower quartile: position round(3 * 0.25) = 1 -> 3.
    assert_eq!(flank_baseline(&it, 2, 5, 2, 0.25), 3.0);
    // No flank sample exists (the window covers the trace) -> no background.
    assert_eq!(flank_baseline(&it, 0, 7, 3, 0.5), 0.0);

    // End to end: subtracting the median flank level lowers the area by
    // baseline * width and clips at zero.
    let rt: Vec<f32> = (0..7).map(|i| i as f32).collect();
    let plain = trapezoid_fixed_opts(&rt, &it, 3.0, 1, 0.0, false, None);
    let debased = trapezoid_fixed_opts(&rt, &it, 3.0, 1, 0.0, false, Some((2, 0.5)));
    assert!((plain - 200.0).abs() < 1e-9, "got {plain}");
    assert!((debased - 190.0).abs() < 1e-9, "got {debased}");
}

#[test]
fn select_fragment_areas_ranks_by_predicted_intensity() {
    // Fragment 0 has the largest observed area but the smallest library intensity:
    // the interference case `fragment_selection = predicted` exists to avoid.
    let pairs = [(100.0f64, 0.1f32), (40.0, 1.0), (30.0, 0.8)];
    let (a, pr) = split_areas(&pairs);
    let areas = Some((a.as_slice(), pr.as_slice()));
    assert_eq!(
        select_fragment_areas(areas, 2, FragmentSelection::ObservedArea),
        (Some(140.0), 2, "quantified")
    );
    assert_eq!(
        select_fragment_areas(areas, 2, FragmentSelection::Predicted),
        (Some(70.0), 2, "quantified")
    );
    // `observed_area` must stay byte-identical to the legacy summariser.
    assert_eq!(
        select_fragment_areas(areas, 2, FragmentSelection::ObservedArea),
        summarize_fragment_areas(Some(&a), 2)
    );
    // Both rankings report the same statuses on the degenerate inputs.
    let (zero_a, zero_p) = split_areas(&[(0.0, 1.0)]);
    let (nan_a, nan_p) = split_areas(&[(f64::NAN, 1.0), (10.0, 0.5)]);
    for sel in [
        FragmentSelection::ObservedArea,
        FragmentSelection::Predicted,
    ] {
        assert_eq!(
            select_fragment_areas(None, 3, sel),
            (None, 0, "no_fragment_traces")
        );
        assert_eq!(
            select_fragment_areas(Some((&zero_a, &zero_p)), 3, sel),
            (None, 0, "no_positive_fragment_area")
        );
        assert_eq!(
            select_fragment_areas(areas, 0, sel),
            (None, 0, "no_fragments_selected")
        );
        // Non-finite areas are dropped, not summed into a NaN quantity.
        assert_eq!(
            select_fragment_areas(Some((&nan_a, &nan_p)), 3, sel),
            (Some(10.0), 1, "quantified")
        );
    }
}

/// Scored + chromatogram pair for the fragment-selection tests: one candidate, three
/// fragments on a 1 s grid with a 5 s apex and a wide 0-10 s elution hint. The
/// brightest fragment by observed area (`b2`, which also carries a late interferent)
/// is the dimmest by library intensity.
fn selection_fixture(with_predicted: bool) -> (String, String) {
    let scored = quant_test_path("sel_scored.parquet");
    let chrom = quant_test_path("sel_chrom.parquet");
    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), vec![1]),
            Col::U32("base_peptide_id".into(), vec![10]),
            Col::Str("peptidoform".into(), vec!["PEP1".into()]),
            Col::I32("charge".into(), vec![2]),
            Col::Str("label".into(), vec!["target".into()]),
            Col::Str("protein_group".into(), vec!["PG".into()]),
            Col::F64("peptide_q_value".into(), vec![0.0]),
            Col::F64("apex_rt".into(), vec![5.0]),
            Col::F64("elution_lo".into(), vec![0.0]),
            Col::F64("elution_hi".into(), vec![10.0]),
        ],
    )
    .unwrap();
    let grid: Vec<f32> = (0..11).map(|rt| rt as f32).collect();
    let b2 = vec![
        0.0f32, 0.0, 0.0, 0.0, 50.0, 100.0, 50.0, 0.0, 300.0, 600.0, 300.0,
    ];
    let y3 = vec![0.0f32, 0.0, 0.0, 0.0, 20.0, 40.0, 20.0, 0.0, 0.0, 0.0, 0.0];
    let y5 = vec![0.0f32, 0.0, 0.0, 0.0, 15.0, 30.0, 15.0, 0.0, 0.0, 0.0, 0.0];
    let mut cols = vec![
        Col::U32("candidate_id".into(), vec![1, 1, 1]),
        Col::Str(
            "frag_name".into(),
            vec!["b2".into(), "y3".into(), "y5".into()],
        ),
        Col::ListF32("rt".into(), vec![grid.clone(), grid.clone(), grid]),
        Col::ListF32("intensity".into(), vec![b2, y3, y5]),
    ];
    if with_predicted {
        cols.push(Col::F32("predicted_intensity".into(), vec![0.1, 1.0, 0.8]));
    }
    write_table(&chrom, cols).unwrap();
    (scored, chrom)
}

#[test]
fn fixed_window_and_predicted_selection_use_the_library_fragments_at_the_apex() {
    let (scored, chrom) = selection_fixture(true);
    let peptide = quant_test_path("sel_peptide.parquet");
    let protein = quant_test_path("sel_protein.parquet");
    let cfg = QuantConfig {
        top_n_fragments: 2,
        fragment_selection: FragmentSelection::Predicted,
        fixed_window_s: 1.0,
        ..QuantConfig::previous_defaults()
    };
    let rows = run(QuantParams {
        psms_scored: &scored,
        chromatograms: &[ChromTable::whole(&chrom)],
        out_peptide: Some(&peptide),
        out_protein: Some(&protein),
        out_fragment: None,
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg: &cfg,
        config_hash: "test",
        cross_run: None,
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();
    assert_eq!(rows, (1, 1));

    // +/-1 s of the 5 s apex integrates y3 to 60 and y5 to 45; b2 integrates to 150
    // there but ranks last by library intensity, so `predicted` must exclude it.
    let pq = Table::read(&peptide).unwrap();
    assert_eq!(pq.opt_f64("quantity").unwrap(), vec![Some(105.0)]);
    assert_eq!(pq.i32("n_fragments_used").unwrap(), vec![2]);
    // The reported window must be the one that was integrated, not the 0-10 s hint.
    assert_eq!(pq.opt_f64("integration_apex_rt").unwrap(), vec![Some(5.0)]);
    assert_eq!(pq.opt_f64("integration_lo_rt").unwrap(), vec![Some(4.0)]);
    assert_eq!(pq.opt_f64("integration_hi_rt").unwrap(), vec![Some(6.0)]);
}

#[test]
fn adding_predicted_intensity_does_not_move_a_default_quantity() {
    // Compatibility contract: the column's presence must not change a legacy result,
    // and its absence must not stop one. Same traces, same default config, both ways.
    let cfg = QuantConfig::previous_defaults();
    let mut out = Vec::new();
    for with_predicted in [false, true] {
        let (scored, chrom) = selection_fixture(with_predicted);
        let peptide = quant_test_path("cmp_peptide.parquet");
        let protein = quant_test_path("cmp_protein.parquet");
        let rows = run(QuantParams {
            psms_scored: &scored,
            chromatograms: &[ChromTable::whole(&chrom)],
            out_peptide: Some(&peptide),
            out_protein: Some(&protein),
            out_fragment: None,
            out_peak_bounds: None,
            out_quant_fragments: None,
            cfg: &cfg,
            config_hash: "test",
            cross_run: None,
            export_cross_run: false,
            first_pass_ids: None,
            confidence_first_pass_ids: None,
            pattern_fragments: None,
            q1: None,
        })
        .unwrap();
        let pq = Table::read(&peptide).unwrap();
        out.push((
            rows,
            pq.opt_f64("quantity").unwrap(),
            pq.str("quant_status").unwrap(),
            pq.i32("n_fragments_used").unwrap(),
            pq.opt_f64("integration_lo_rt").unwrap(),
            pq.opt_f64("integration_hi_rt").unwrap(),
        ));
    }
    assert_eq!(out[0], out[1]);
    assert!(out[0].1[0].is_some(), "the fixture must be quantifiable");
}

/// A library fragments table for the `quant.pattern_source` tests.
fn pattern_table(name: &str, rows: &[(u32, &str, f32)]) -> String {
    let path = quant_test_path(name);
    write_table(
        &path,
        vec![
            Col::U32("candidate_id".into(), rows.iter().map(|r| r.0).collect()),
            Col::Str(
                "name".into(),
                rows.iter().map(|r| r.1.to_string()).collect(),
            ),
            Col::F32(
                "predicted_intensity".into(),
                rows.iter().map(|r| r.2).collect(),
            ),
        ],
    )
    .unwrap();
    path
}

/// `quant.pattern_source`: `predicted` replaces and `blend` takes the geometric mean, on
/// the rows the table has a value for; every other row keeps its own.
#[test]
fn the_pattern_source_replaces_or_blends_the_matched_rows_only() {
    let table = pattern_table(
        "pattern_lib.parquet",
        &[
            (1, "b2", 0.9),
            (1, "y3", 0.25),
            (1, "y9", 0.5),
            // Another candidate's `y5`, and a value that is no intensity.
            (2, "y5", 0.7),
            (1, "y7", f32::NAN),
        ],
    );
    let store = || {
        let mut s = ChromStore::new();
        for (name, pred) in [
            ("b2", 0.1f32),
            ("y3", 1.0),
            ("y5", 0.8),
            ("y9", 0.0),
            ("y7", 0.3),
        ] {
            s.push(1, name, pred, &[1.0, 2.0], &[3.0, 4.0]).unwrap();
        }
        s
    };
    let mut s = store();
    let matched = apply_pattern_source(&mut s, &table, PatternSource::Predicted).unwrap();
    assert_eq!(matched, 3);
    assert_eq!(s.pred, vec![0.9, 0.25, 0.8, 0.5, 0.3]);
    let mut s = store();
    apply_pattern_source(&mut s, &table, PatternSource::Blend).unwrap();
    // sqrt(0.1 * 0.9) and sqrt(1.0 * 0.25); `y9` has no extracted intensity to blend.
    assert_eq!(s.pred, vec![0.09f64.sqrt() as f32, 0.5, 0.8, 0.0, 0.3]);
}

/// Through the stage: the table's intensities rank the fragments, as a chromatogram table
/// carrying them would; the table is refused under `extracted`, and without it the key
/// reads the chromatogram table.
#[test]
fn the_pattern_source_ranks_by_the_pattern_fragments_table() {
    let (scored, chrom) = selection_fixture(true);
    // The fixture ranks y3, y5, b2; this table ranks b2, y3, y5.
    let table = pattern_table(
        "pattern_rank.parquet",
        &[(1, "b2", 1.0), (1, "y3", 0.9), (1, "y5", 0.1)],
    );
    let quantity = |source: PatternSource, table: Option<&str>| -> Result<Vec<Option<f64>>> {
        let peptide = quant_test_path("pattern_peptide.parquet");
        let protein = quant_test_path("pattern_protein.parquet");
        let cfg = QuantConfig {
            top_n_fragments: 2,
            fragment_selection: FragmentSelection::Predicted,
            fixed_window_s: 1.0,
            pattern_source: source,
            ..QuantConfig::previous_defaults()
        };
        run(QuantParams {
            psms_scored: &scored,
            chromatograms: &[ChromTable::whole(&chrom)],
            out_peptide: Some(&peptide),
            out_protein: Some(&protein),
            out_fragment: None,
            out_peak_bounds: None,
            out_quant_fragments: None,
            cfg: &cfg,
            config_hash: "test",
            cross_run: None,
            export_cross_run: false,
            first_pass_ids: None,
            confidence_first_pass_ids: None,
            pattern_fragments: table,
            q1: None,
        })?;
        Table::read(&peptide)?.opt_f64("quantity")
    };
    // b2 (150) + y3 (60) under the table; y3 (60) + y5 (45) under the chromatograms.
    assert_eq!(
        quantity(PatternSource::Predicted, Some(&table)).unwrap(),
        vec![Some(210.0)]
    );
    assert_eq!(
        quantity(PatternSource::Predicted, None).unwrap(),
        vec![Some(105.0)]
    );
    assert_eq!(
        quantity(PatternSource::Extracted, None).unwrap(),
        vec![Some(105.0)]
    );
    let err = quantity(PatternSource::Extracted, Some(&table)).unwrap_err();
    assert!(
        format!("{err:#}").contains("--pattern-fragments"),
        "{err:#}"
    );
}

/// One run of the cross-run fixture: candidate 1 with apex 20 s on a 1 s grid of 41
/// samples, three fragments of one peak shape at relative heights 1, 0.5 and 0.25,
/// multiplied by `scale`, a fourth fragment (`y7`) that is zero everywhere, and zero
/// flanks.
fn cross_run_fixture(tag: &str, scale: f32) -> (String, String) {
    let scored = quant_test_path(&format!("crx_{tag}_scored.parquet"));
    let chrom = quant_test_path(&format!("crx_{tag}_chrom.parquet"));
    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), vec![1]),
            Col::U32("base_peptide_id".into(), vec![10]),
            Col::Str("peptidoform".into(), vec!["PEPTIDE".into()]),
            Col::I32("charge".into(), vec![2]),
            Col::Str("label".into(), vec!["target".into()]),
            Col::Str("protein_group".into(), vec!["PG".into()]),
            Col::F64("peptide_q_value".into(), vec![0.0]),
            Col::F64("apex_rt".into(), vec![20.0]),
        ],
    )
    .unwrap();
    let grid: Vec<f32> = (0..41).map(|rt| rt as f32).collect();
    let shape = |h: f32| -> Vec<f32> {
        let mut v = vec![0.0f32; 41];
        for (d, x) in [(0usize, 100.0f32), (1, 80.0), (2, 40.0), (3, 10.0)] {
            v[20 + d] = x * h * scale;
            v[20 - d] = x * h * scale;
        }
        v
    };
    write_table(
        &chrom,
        vec![
            Col::U32("candidate_id".into(), vec![1, 1, 1, 1]),
            Col::Str(
                "frag_name".into(),
                ["y3", "y4", "b2", "y7"].map(String::from).to_vec(),
            ),
            Col::ListF32("rt".into(), vec![grid.clone(); 4]),
            Col::ListF32(
                "intensity".into(),
                vec![shape(1.0), shape(0.5), shape(0.25), vec![0.0; 41]],
            ),
            Col::F32("predicted_intensity".into(), vec![1.0, 0.8, 0.5, 0.3]),
        ],
    )
    .unwrap();
    (scored, chrom)
}

/// The configuration that switches on all three cross-run keys.
fn cross_run_cfg() -> QuantConfig {
    QuantConfig {
        fragment_selection: FragmentSelection::CrossRun,
        baseline_subtract: mumdia_core::config::BaselineSubtract::On,
        baseline_source: BaselineSource::Experiment,
        fixed_scan_halfwidth_scale: 2.5,
        ..QuantConfig::previous_defaults()
    }
}

/// (peptide, protein, fragment) outputs of one quant of `(scored, chrom)`.
fn cross_run_quant(
    tag: &str,
    input: &(String, String),
    cfg: &QuantConfig,
    fit: Option<&CrossRunFit>,
    export: bool,
) -> [String; 3] {
    let out = [
        quant_test_path(&format!("crx_{tag}_pep.parquet")),
        quant_test_path(&format!("crx_{tag}_prot.parquet")),
        quant_test_path(&format!("crx_{tag}_frag.parquet")),
    ];
    run(QuantParams {
        psms_scored: &input.0,
        chromatograms: &[ChromTable::whole(&input.1)],
        out_peptide: Some(&out[0]),
        out_protein: Some(&out[1]),
        out_fragment: Some(&out[2]),
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg,
        config_hash: "test",
        cross_run: fit,
        export_cross_run: export,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();
    out
}

fn report_of(path: &str) -> serde_json::Value {
    mumdia_io::json::read_json(&format!("{path}.report.json")).unwrap()
}

/// Without the export flag the fragment table is v1, column for column and byte for
/// byte, whatever the cross-run keys say; with it, v5 adds the zero-area row and the
/// fit's columns, and the v1 columns keep their values.
#[test]
fn the_fragment_table_is_v1_without_the_export_flag_and_v5_with_it() {
    let input = cross_run_fixture("v1v5", 1.0);
    let plain = QuantConfig {
        fragment_selection: FragmentSelection::Predicted,
        ..QuantConfig::previous_defaults()
    };
    let base = cross_run_quant("plain", &input, &plain, None, false);
    let keyed = cross_run_quant("keyed", &input, &cross_run_cfg(), None, false);
    let v1 = std::fs::read(&base[2]).unwrap();
    assert_eq!(v1, std::fs::read(&keyed[2]).unwrap());
    let t = Table::read(&base[2]).unwrap();
    assert_eq!(
        column_names(&base[2]).unwrap(),
        [
            "candidate_id",
            "peptidoform",
            "charge",
            "protein_group",
            "fragment_name",
            "quantity"
        ]
    );
    assert_eq!(t.str("fragment_name").unwrap(), ["y3", "y4", "b2"]);
    let rep = report_of(&base[2]);
    assert_eq!(rep["schema_version"], 1);
    let params = rep["params"].as_object().unwrap();
    for key in [
        "cross_run_fit",
        "cross_run_export",
        "candidates_weighted",
        "fragment_selection_fallback",
        "baseline_source",
        "fixed_scan_halfwidth_scale",
        "recipe_resolved",
    ] {
        assert!(!params.contains_key(key), "{key} in a plain report");
    }
    // The cross-run keys without the step: the fallback is recorded.
    let kp = report_of(&keyed[0]);
    assert_eq!(kp["params"]["fragment_selection_fallback"], "Predicted");
    assert!(kp["params"]["cross_run_fit"].is_null());
    assert_eq!(report_of(&keyed[2])["schema_version"], 1);
    // A recipe default the configuration ruled out is recorded in every report, and the
    // tables keep their bytes.
    let mut resolved =
        mumdia_core::config::Config::from_json(r#"{"quant":{"normalisation_scope":"condition"}}"#)
            .unwrap()
            .quant;
    assert_eq!(resolved.resolved.len(), 1);
    resolved = QuantConfig {
        resolved: resolved.resolved,
        ..plain.clone()
    };
    let rec = cross_run_quant("resolved", &input, &resolved, None, false);
    for (a, b) in base.iter().zip(&rec) {
        assert_eq!(std::fs::read(a).unwrap(), std::fs::read(b).unwrap(), "{b}");
    }
    let rp = report_of(&rec[0]);
    assert_eq!(rp["params"]["recipe_resolved"][0]["key"], "normalisation");
    assert_eq!(rp["params"]["recipe_resolved"][0]["value"], "off");
    assert_eq!(rp["params"]["recipe_resolved"][0]["default"], "stable_set");

    let ex = cross_run_quant("export", &input, &cross_run_cfg(), None, true);
    let rep = report_of(&ex[2]);
    assert_eq!(rep["schema_version"], 5);
    assert_eq!(rep["params"]["cross_run_export"], true);
    let mut want: Vec<String> = [
        "candidate_id",
        "peptidoform",
        "charge",
        "protein_group",
        "fragment_name",
        "quantity",
        "apex_corr",
        "flank_mean",
    ]
    .map(String::from)
    .to_vec();
    want.extend((3..=7).map(|h| format!("flank_mean_h{h}")));
    want.push("peak_hwhm".into());
    assert_eq!(column_names(&ex[2]).unwrap(), want);
    let e = Table::read(&ex[2]).unwrap();
    assert_eq!(e.str("fragment_name").unwrap(), ["y3", "y4", "b2", "y7"]);
    let q = e.f64("quantity").unwrap();
    assert_eq!(&q[..3], &t.f64("quantity").unwrap()[..]);
    assert_eq!(q[3], 0.0);
    let corr = e.f64("apex_corr").unwrap();
    // Proportional fragments correlate 1 with the sum of the others; the flat one 0.
    for c in &corr[..3] {
        assert!((c - 1.0).abs() < 1e-12, "{corr:?}");
    }
    assert_eq!(corr[3], 0.0);
    assert_eq!(e.f64("flank_mean").unwrap(), vec![0.0; 4]);
    // Summed trace 100, 80, 40, 10 (x 1.75) either side: half (50) is crossed between
    // scans 1 and 2 at 1 + (80 - 50) / (80 - 40).
    assert_eq!(e.f64("peak_hwhm").unwrap(), vec![1.75; 4]);
    // directLFQ reads the export as it reads v1: the zero-area row is not a feature.
    let lfq = quant_test_path("crx_lfq.parquet");
    crate::quant_lfq::run_lfq_combine_grouped(
        &[ex[2].clone()],
        true,
        mumdia_core::config::NormalizeMethod::None,
        None,
        "quantity",
        &lfq,
    )
    .unwrap();
    assert_eq!(
        Table::read(&lfq).unwrap().i32("n_features").unwrap(),
        vec![3]
    );
    // The export passes of run-experiment ask for the export alone: no peptide or
    // protein table is written or reported, and the export is the same.
    let alone = quant_test_path("crx_alone_frag.parquet");
    let w = run_hashed(QuantParams {
        psms_scored: &input.0,
        chromatograms: &[ChromTable::whole(&input.1)],
        out_peptide: None,
        out_protein: None,
        out_fragment: Some(&alone),
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg: &cross_run_cfg(),
        config_hash: "test",
        cross_run: None,
        export_cross_run: true,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();
    assert!(w.peptide.is_none() && w.protein.is_none());
    assert_eq!(
        std::fs::read(&alone).unwrap(),
        std::fs::read(&ex[2]).unwrap()
    );
}

/// The whole cross-run step on two runs, one twice the other: the pass-1 exports fit
/// equal weights, a zero background and h = round(2.5 x 1.75) = 4; pass 2 integrates
/// +/-4 scans with the same weights in both runs, so the ratio is exactly 2. Without the
/// fit the same configuration falls back to the predicted top-N at the configured window.
#[test]
fn the_cross_run_step_applies_one_fit_to_every_run() {
    let cfg = cross_run_cfg();
    let runs = [cross_run_fixture("r0", 1.0), cross_run_fixture("r1", 2.0)];
    let pass1: Vec<String> = runs
        .iter()
        .enumerate()
        .map(|(i, r)| cross_run_quant(&format!("p1_{i}"), r, &cfg, None, true)[2].clone())
        .collect();
    let fit = fit_cross_run(&pass1, &cfg).unwrap();
    assert_eq!(fit.halfwidth.as_ref().unwrap().get(1), Some(4));
    let w = fit.weights.as_ref().unwrap().candidate_map(1).unwrap();
    assert_eq!(w.keys().copied().collect::<Vec<_>>(), ["b2", "y3", "y4"]);
    assert!(w.values().all(|&x| (x - 10.0).abs() < 1e-9), "{w:?}");
    let bg = fit.background.as_ref().unwrap().candidate_map(1).unwrap();
    assert_eq!(bg.len(), 4, "the zero-area fragment has a background too");
    assert!(bg.values().all(|&b| b == 0.0));
    // Deterministic: the same tables give the same fit.
    assert_eq!(
        format!("{fit:?}"),
        format!("{:?}", fit_cross_run(&pass1, &cfg).unwrap())
    );

    let q: Vec<f64> = runs
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let out = cross_run_quant(&format!("p2_{i}"), r, &cfg, Some(&fit), false);
            let rep = report_of(&out[0]);
            assert_eq!(rep["params"]["candidates_weighted"], 1);
            assert!(rep["params"]["cross_run_fit"].is_object());
            assert!(!rep["params"]
                .as_object()
                .unwrap()
                .contains_key("fragment_selection_fallback"));
            // Pass 2 writes the plain v1 fragment table.
            assert_eq!(report_of(&out[2])["schema_version"], 1);
            let pq = Table::read(&out[0]).unwrap();
            assert_eq!(pq.opt_f64("integration_lo_rt").unwrap(), vec![Some(16.0)]);
            assert_eq!(pq.opt_f64("integration_hi_rt").unwrap(), vec![Some(24.0)]);
            assert_eq!(pq.i32("n_fragments_used").unwrap(), vec![3]);
            pq.opt_f64("quantity").unwrap()[0].unwrap()
        })
        .collect();
    assert_eq!(q[1] / q[0], 2.0);
    // Areas at +/-4 scans: 360, 180, 90, each weighted 1 / (0 + 0.1).
    assert!((q[0] - 6300.0).abs() < 1e-6, "{q:?}");

    let fallback = cross_run_quant("fb", &runs[0], &cfg, None, false);
    let pq = Table::read(&fallback[0]).unwrap();
    // +/-3 scans, predicted top 3: 350 + 175 + 87.5.
    assert_eq!(pq.opt_f64("quantity").unwrap(), vec![Some(612.5)]);
}

/// One row of a fragment account: (candidate, fragment, area, selected, weight, rank,
/// background, rule).
type AccountRow = (u32, String, f64, bool, f64, i32, f64, String);

/// The rows of the fragment account at `path`, checking its columns.
fn account_rows(path: &str) -> Vec<AccountRow> {
    assert_eq!(
        column_names(path).unwrap(),
        [
            "candidate_id",
            "fragment_name",
            "area",
            "selected",
            "weight",
            "rank",
            "background",
            "rule",
            "apex_intensity"
        ]
    );
    let t = Table::read(path).unwrap();
    let cid = t.u32("candidate_id").unwrap();
    let name = t.str("fragment_name").unwrap();
    let area = t.f64("area").unwrap();
    let sel = t.bool("selected").unwrap();
    let w = t.f64("weight").unwrap();
    let rank = t.i32("rank").unwrap();
    let bg = t.f64("background").unwrap();
    let rule = t.str("rule").unwrap();
    (0..cid.len())
        .map(|i| {
            (
                cid[i],
                name[i].clone(),
                area[i],
                sel[i],
                w[i],
                rank[i],
                bg[i],
                rule[i].clone(),
            )
        })
        .collect()
}

/// The quantity the account of candidate `c` describes: the selected areas times their
/// weights, summed in rank order (the order the top-N sum adds them in).
fn account_quantity(rows: &[AccountRow], c: u32) -> f64 {
    let mut sel: Vec<_> = rows.iter().filter(|r| r.0 == c && r.3).collect();
    sel.sort_by_key(|r| r.5);
    sel.iter().map(|r| r.4 * r.2).sum()
}

/// Every file a quant wrote, with each report's wall clock removed, for comparing two
/// quants of the same input.
fn quant_outputs(paths: &[&str]) -> Vec<(Vec<u8>, serde_json::Value)> {
    paths
        .iter()
        .map(|p| {
            let mut rep = report_of(p);
            rep.as_object_mut().unwrap().remove("elapsed_ms");
            (std::fs::read(p).unwrap(), rep)
        })
        .collect()
}

/// One quant of `(scored, chrom)` with and without the fragment account. Returns the
/// account's path; asserts that every other output is the same, byte for byte, and
/// that the account reports `quant_fragments` v2.
fn quant_with_account(
    tag: &str,
    input: &(String, String),
    cfg: &QuantConfig,
    fit: Option<&CrossRunFit>,
) -> (String, String) {
    let mut outs: Vec<Vec<(Vec<u8>, serde_json::Value)>> = Vec::new();
    let mut account = String::new();
    let mut peptide = String::new();
    for with in [false, true] {
        let out = [
            quant_test_path(&format!("acc_{tag}_{with}_pep.parquet")),
            quant_test_path(&format!("acc_{tag}_{with}_prot.parquet")),
            quant_test_path(&format!("acc_{tag}_{with}_frag.parquet")),
        ];
        let acc = quant_test_path(&format!("acc_{tag}_{with}_qf.parquet"));
        let w = run_hashed(QuantParams {
            psms_scored: &input.0,
            chromatograms: &[ChromTable::whole(&input.1)],
            out_peptide: Some(&out[0]),
            out_protein: Some(&out[1]),
            out_fragment: Some(&out[2]),
            out_peak_bounds: None,
            out_quant_fragments: with.then_some(acc.as_str()),
            cfg,
            config_hash: "test",
            cross_run: fit,
            export_cross_run: false,
            first_pass_ids: None,
            confidence_first_pass_ids: None,
            pattern_fragments: None,
            q1: None,
        })
        .unwrap();
        assert_eq!(w.quant_fragments.is_some(), with);
        assert_eq!(std::path::Path::new(&acc).exists(), with);
        outs.push(quant_outputs(&[&out[0], &out[1], &out[2]]));
        if with {
            let rep = report_of(&acc);
            assert_eq!(rep["schema_name"], "quant_fragments");
            assert_eq!(rep["schema_version"], 2);
            assert_eq!(
                w.quant_fragments.unwrap().content_hash,
                rep["content_hash"].as_str().unwrap()
            );
            account = acc;
            peptide = out[0].clone();
        }
    }
    assert!(
        outs[0] == outs[1],
        "the fragment account changed another output of quant"
    );
    (account, peptide)
}

/// The account reproduces the reported quantity under each top-N rule, bit for bit, and
/// names the selected fragments: `observed_area` takes the largest areas, `predicted`
/// the library's strongest fragments whatever their areas.
#[test]
fn the_fragment_account_reproduces_the_top_n_quantities() {
    let input = selection_fixture(true);
    for (tag, cfg, want_sel, rule) in [
        (
            "observed",
            QuantConfig {
                top_n_fragments: 2,
                fixed_window_s: 1.0,
                ..QuantConfig::previous_defaults()
            },
            ["b2", "y3"],
            "observed_area",
        ),
        (
            "predicted",
            QuantConfig {
                top_n_fragments: 2,
                fragment_selection: FragmentSelection::Predicted,
                fixed_window_s: 1.0,
                ..QuantConfig::previous_defaults()
            },
            ["y3", "y5"],
            "predicted",
        ),
    ] {
        let (acc, pep) = quant_with_account(tag, &input, &cfg, None);
        let rows = account_rows(&acc);
        assert_eq!(rows.len(), 3, "{tag}: one row per fragment");
        assert_eq!(
            Table::read(&acc)
                .unwrap()
                .opt_f64("apex_intensity")
                .unwrap(),
            [Some(100.0), Some(40.0), Some(30.0)]
        );
        assert!(rows.iter().all(|r| r.0 == 1 && r.7 == rule && r.4 == 1.0));
        let sel: Vec<&str> = rows.iter().filter(|r| r.3).map(|r| r.1.as_str()).collect();
        let mut want = want_sel.to_vec();
        want.sort();
        let mut got = sel.clone();
        got.sort();
        assert_eq!(got, want, "{tag}");
        // Ranks are 1..=3 over the three positive fragments, the selected ones first.
        let mut ranks: Vec<i32> = rows.iter().map(|r| r.5).collect();
        ranks.sort();
        assert_eq!(ranks, [1, 2, 3]);
        assert!(rows.iter().all(|r| r.3 == (r.5 <= 2)));
        // No baseline subtraction: no background.
        assert!(rows.iter().all(|r| r.6.is_nan()));
        let q = Table::read(&pep).unwrap().opt_f64("quantity").unwrap()[0].unwrap();
        assert_eq!(account_quantity(&rows, 1).to_bits(), q.to_bits(), "{tag}");
    }
}

/// Under `cross_run` the account carries the fitted weights and reproduces `sum(weight x
/// area)`; the zero-area fragment stays in the table, unselected; the experiment
/// background is the background column. Without the fit the same configuration falls
/// back to `predicted`, and the account says so.
#[test]
fn the_fragment_account_reproduces_the_cross_run_quantity_and_its_fallback() {
    let cfg = cross_run_cfg();
    let runs = [
        cross_run_fixture("acc0", 1.0),
        cross_run_fixture("acc1", 2.0),
    ];
    let pass1: Vec<String> = runs
        .iter()
        .enumerate()
        .map(|(i, r)| cross_run_quant(&format!("accp1_{i}"), r, &cfg, None, true)[2].clone())
        .collect();
    let fit = fit_cross_run(&pass1, &cfg).unwrap();
    for (i, r) in runs.iter().enumerate() {
        let (acc, pep) = quant_with_account(&format!("crx{i}"), r, &cfg, Some(&fit));
        let rows = account_rows(&acc);
        let names: Vec<&str> = rows.iter().map(|r| r.1.as_str()).collect();
        assert_eq!(names, ["y3", "y4", "b2", "y7"]);
        assert!(rows.iter().all(|r| r.7 == "cross_run"));
        // y7 has no positive area in the first pass, so no weight.
        assert_eq!(
            rows.iter().map(|r| r.3).collect::<Vec<_>>(),
            [true, true, true, false]
        );
        assert!(rows[..3].iter().all(|r| (r.4 - 10.0).abs() < 1e-9));
        assert!(rows[3].4.is_nan());
        assert_eq!(rows[3].2, 0.0);
        assert_eq!(rows[3].5, 0);
        assert_eq!(
            rows.iter().map(|r| r.5).collect::<Vec<_>>(),
            [1, 2, 3, 0],
            "ranked by weight x area"
        );
        assert!(rows.iter().all(|r| r.6 == 0.0), "the experiment background");
        let q = Table::read(&pep).unwrap().opt_f64("quantity").unwrap()[0].unwrap();
        // `weighted_quantity` adds in chromatogram order.
        let in_order: f64 = rows.iter().filter(|r| r.3).map(|r| r.4 * r.2).sum();
        assert_eq!(in_order.to_bits(), q.to_bits());
        assert!((account_quantity(&rows, 1) - q).abs() <= 1e-12 * q);
    }
    // The fallback: no fit, so `predicted` top 3 at +/-3 scans, and the per-run
    // quantile background (zero flanks here).
    let (acc, pep) = quant_with_account("crxfb", &runs[0], &cfg, None);
    let rows = account_rows(&acc);
    assert!(rows.iter().all(|r| r.7 == "predicted" && r.4 == 1.0));
    assert_eq!(
        rows.iter().map(|r| r.3).collect::<Vec<_>>(),
        [true, true, true, false]
    );
    assert!(rows.iter().all(|r| r.6 == 0.0));
    let q = Table::read(&pep).unwrap().opt_f64("quantity").unwrap()[0].unwrap();
    assert_eq!(q, 612.5);
    assert_eq!(account_quantity(&rows, 1).to_bits(), q.to_bits());
}

/// [`ranked_fragment_slots`] takes the fragments [`select_fragment_areas`] sums, in its
/// order, for every top-N ranking, so the account reproduces the quantity bit for bit,
/// ties and non-finite values included; and [`fragment_account`] under `Weighted`
/// selects exactly what [`weighted_quantity`] sums.
#[test]
fn the_account_selects_what_the_quantity_sums_on_arbitrary_fragments() {
    // A small deterministic generator, so the cases are the same on every machine.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let pool_a = [
        0.0,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        3.5,
        3.5,
        1e-300,
        7.25,
        100.0,
        0.1,
    ];
    let pool_p = [0.0f32, f32::NAN, 1.0, 1.0, 0.5, 0.25, 2.0];
    for case in 0..2000 {
        let n = (next() % 9) as usize;
        let areas: Vec<f64> = (0..n)
            .map(|_| pool_a[(next() % pool_a.len() as u64) as usize] * (1.0 + (next() % 3) as f64))
            .collect();
        let preds: Vec<f32> = (0..n)
            .map(|_| pool_p[(next() % pool_p.len() as u64) as usize])
            .collect();
        let names: Vec<String> = (0..n).map(|k| format!("f{k}")).collect();
        let name_refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
        for top_n in 0..5 {
            for sel in [
                FragmentSelection::ObservedArea,
                FragmentSelection::Predicted,
            ] {
                let (q, used, _) = select_fragment_areas(Some((&areas, &preds)), top_n, sel);
                let acc = fragment_account(
                    &FragmentAccountInput {
                        areas: &areas,
                        preds: &preds,
                        names: &name_refs,
                        weights: None,
                        eligible: &[],
                        masked: &[],
                    },
                    DetailRule::Ranked,
                    used,
                    sel,
                );
                assert_eq!(acc.selected.iter().filter(|&&b| b).count(), used);
                let mut chosen: Vec<usize> = (0..n).filter(|&k| acc.selected[k]).collect();
                chosen.sort_by_key(|&k| acc.rank[k]);
                let sum: f64 = chosen.iter().map(|&k| acc.weight[k] * areas[k]).sum();
                if let Some(q) = q {
                    assert_eq!(
                        sum.to_bits(),
                        q.to_bits(),
                        "case {case} {sel:?} top {top_n}"
                    );
                }
            }
        }
        let mut weights: BTreeMap<String, f64> = BTreeMap::new();
        for nm in &names {
            if next() % 4 != 0 {
                weights.insert(nm.clone(), [0.0, 0.5, 2.0, -1.0][(next() % 4) as usize]);
            }
        }
        if let Some((q, used, _)) = weighted_quantity(&areas, name_refs.iter().copied(), &weights) {
            let fl = FragmentLevels::from_nested(BTreeMap::from([(1u32, weights)]));
            let acc = fragment_account(
                &FragmentAccountInput {
                    areas: &areas,
                    preds: &preds,
                    names: &name_refs,
                    weights: Some((&fl, 1)),
                    eligible: &[],
                    masked: &[],
                },
                DetailRule::Weighted,
                used,
                FragmentSelection::CrossRun,
            );
            assert_eq!(acc.selected.iter().filter(|&&b| b).count(), used);
            let sum: f64 = (0..n)
                .filter(|&k| acc.selected[k])
                .map(|k| acc.weight[k] * areas[k])
                .sum();
            assert_eq!(sum.to_bits(), q.unwrap().to_bits(), "case {case} weighted");
        }
    }
}

/// With a per-run baseline the background column is the flank quantile subtracted from
/// each fragment's window, and the area is what remains.
#[test]
fn the_fragment_account_records_the_per_run_background() {
    let mut input = cross_run_fixture("accbg", 1.0);
    // The same candidate on a floor of 5 under every sample of y3 and 2 under y4.
    let chrom = quant_test_path("accbg_floor_chrom.parquet");
    let grid: Vec<f32> = (0..41).map(|rt| rt as f32).collect();
    let peak = |h: f32, floor: f32| -> Vec<f32> {
        let mut v = vec![floor; 41];
        for (d, x) in [(0usize, 100.0f32), (1, 80.0), (2, 40.0), (3, 10.0)] {
            v[20 + d] = x * h + floor;
            v[20 - d] = x * h + floor;
        }
        v
    };
    write_table(
        &chrom,
        vec![
            Col::U32("candidate_id".into(), vec![1, 1]),
            Col::Str("frag_name".into(), vec!["y3".into(), "y4".into()]),
            Col::ListF32("rt".into(), vec![grid.clone(); 2]),
            Col::ListF32("intensity".into(), vec![peak(1.0, 5.0), peak(0.5, 2.0)]),
            Col::F32("predicted_intensity".into(), vec![1.0, 0.8]),
        ],
    )
    .unwrap();
    input.1 = chrom;
    let cfg = QuantConfig {
        baseline_subtract: mumdia_core::config::BaselineSubtract::On,
        baseline_flank_scans: 3,
        baseline_quantile: 0.5,
        ..QuantConfig::previous_defaults()
    };
    let (acc, pep) = quant_with_account("bg", &input, &cfg, None);
    let rows = account_rows(&acc);
    assert_eq!(rows.iter().map(|r| r.6).collect::<Vec<_>>(), [5.0, 2.0]);
    // +/-3 scans less the floor: 10, 40, 80, 100, 80, 40, 10 (x 0.5 for y4).
    assert_eq!(rows[0].2, 350.0);
    assert_eq!(rows[1].2, 175.0);
    let q = Table::read(&pep).unwrap().opt_f64("quantity").unwrap()[0].unwrap();
    assert_eq!(account_quantity(&rows, 1).to_bits(), q.to_bits());
}

#[test]
fn an_empty_chromatogram_table_preserves_every_identification() {
    // Extraction can accept a candidate and still write no chromatogram for
    // it, and a run can legitimately produce an empty chromatogram table. The
    // identification must survive with an explicit unquantifiable status: an
    // accepted PSM silently vanishing from the peptide table would be a
    // reported identification lost to a quantification detail, which is the
    // opposite of the contract that identification and quantifiability are
    // separate.
    let scored = quant_test_path("empty_scored.parquet");
    let chrom = quant_test_path("empty_chrom.parquet");
    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), vec![1, 2]),
            Col::U32("base_peptide_id".into(), vec![10, 11]),
            Col::Str("peptidoform".into(), vec!["PEP1".into(), "PEP2".into()]),
            Col::I32("charge".into(), vec![2, 2]),
            Col::Str("label".into(), vec!["target".into(); 2]),
            Col::Str("protein_group".into(), vec!["PG".into(), "PG".into()]),
            Col::F64("peptide_q_value".into(), vec![0.0, 0.0]),
            Col::F64("apex_rt".into(), vec![5.0, 5.0]),
            Col::F64("elution_lo".into(), vec![4.0, 4.0]),
            Col::F64("elution_hi".into(), vec![6.0, 6.0]),
        ],
    )
    .unwrap();
    write_table(
        &chrom,
        vec![
            Col::U32("candidate_id".into(), Vec::new()),
            Col::Str("frag_name".into(), Vec::new()),
            Col::ListF32("rt".into(), Vec::new()),
            Col::ListF32("intensity".into(), Vec::new()),
        ],
    )
    .unwrap();

    let peptide = quant_test_path("empty_peptide.parquet");
    let protein = quant_test_path("empty_protein.parquet");
    let cfg = QuantConfig::previous_defaults();
    let rows = run(QuantParams {
        psms_scored: &scored,
        chromatograms: &[ChromTable::whole(&chrom)],
        out_peptide: Some(&peptide),
        out_protein: Some(&protein),
        out_fragment: None,
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg: &cfg,
        config_hash: "test",
        cross_run: None,
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();
    assert_eq!(rows.0, 2, "both identifications must be reported");

    let pq = Table::read(&peptide).unwrap();
    assert_eq!(
        pq.str("quant_status").unwrap(),
        vec!["no_fragment_traces"; 2]
    );
    assert_eq!(pq.opt_f64("quantity").unwrap(), vec![None, None]);
    assert_eq!(pq.i32("n_fragments_used").unwrap(), vec![0, 0]);
    // The protein group has no quantifiable peptide, and must say so rather
    // than reporting a quantity of zero.
    let gq = Table::read(&protein).unwrap();
    assert_eq!(
        gq.str("quant_status").unwrap(),
        vec!["no_quantifiable_peptide"]
    );
    assert_eq!(gq.opt_f64("quantity").unwrap(), vec![None]);
}

#[test]
fn predicted_selection_without_the_column_is_a_clear_error() {
    let (scored, chrom) = selection_fixture(false);
    let cfg = QuantConfig {
        fragment_selection: FragmentSelection::Predicted,
        ..QuantConfig::previous_defaults()
    };
    let err = run(QuantParams {
        psms_scored: &scored,
        chromatograms: &[ChromTable::whole(&chrom)],
        out_peptide: Some(&quant_test_path("err_peptide.parquet")),
        out_protein: Some(&quant_test_path("err_protein.parquet")),
        out_fragment: None,
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg: &cfg,
        config_hash: "test",
        cross_run: None,
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap_err()
    .to_string();
    // The message must name the missing column and the way out, because the artifact
    // is silently older rather than malformed.
    assert!(err.contains("predicted_intensity"), "{err}");
    assert!(err.contains("observed_area"), "{err}");
}

#[test]
fn quant_filter_admits_an_mbr_transfer_but_never_a_decoy() {
    // MBR lowers only the three PSM-level q columns, while `q_filter` defaults to
    // `peptide_q` and the report writers filter on the grouped columns, so a
    // transferred row failed every default filter and `mumdia mbr` followed by a
    // manual quant reported MBR as having done nothing.
    // `TARGET` / `DECOY` stand for the label column's two spellings; the filter now
    // takes the decoy bit `TableFile::str_eq` produces rather than the string.
    const TARGET: bool = false;
    const DECOY: bool = true;
    assert!(passes_quant_filter(TARGET, 0.5, 0.01, true));
    assert!(!passes_quant_filter(TARGET, 0.5, 0.01, false));
    // Acceptance is not a licence to quantify a decoy.
    assert!(!passes_quant_filter(DECOY, 0.001, 0.01, true));
    // A non-finite q is still not a pass on its own.
    assert!(!passes_quant_filter(TARGET, f64::NAN, 0.01, false));
    assert!(passes_quant_filter(TARGET, f64::NAN, 0.01, true));
    // Ordinary acceptance is unchanged.
    assert!(passes_quant_filter(TARGET, 0.005, 0.01, false));
}

#[test]
fn predicted_selection_does_not_rank_a_nan_intensity_first() {
    // `total_cmp` orders NaN above every real value, so in the descending sort a NaN
    // predicted intensity reached the front of the ranking and was preferentially
    // summed into the top N.
    let pairs: [(f64, f32); 3] = [(10.0, f32::NAN), (20.0, 0.9), (30.0, 0.8)];
    let (a, pr) = split_areas(&pairs);
    let (q, used, status) = select_fragment_areas(Some((&a, &pr)), 1, FragmentSelection::Predicted);
    assert_eq!(status, "quantified");
    assert_eq!(used, 1);
    // The 0.9-intensity fragment wins, not the NaN one.
    assert_eq!(q, Some(20.0));
}

#[test]
fn nearest_index_binary_search_matches_the_scan() {
    // The search replaces a forward linear scan whose strict `<` kept the FIRST
    // minimum, so ties, runs of identical RTs and targets off either end all have to
    // land on the same index.
    let traces: [&[f32]; 7] = [
        &[],
        &[5.0],
        &[1.0, 1.0, 5.0],
        &[1.0, 3.0, 3.0, 10.0],
        &[0.0, 1.0, 2.0, 3.0, 4.0],
        &[2.0, 2.0, 2.0],
        &[0.0, 0.0, 1.0, 1.0, 1.0, 9.0],
    ];
    for rt in traces {
        for &t in &[-10.0f64, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.5, 9.0, 100.0] {
            assert_eq!(
                nearest_index(rt, t, false),
                nearest_index(rt, t, true),
                "rt={rt:?} target={t}"
            );
        }
    }
}

#[test]
fn nearest_index_returns_the_scans_answer_for_a_non_finite_target() {
    // The comment that used to stand in for a guard claimed any non-finite target
    // "makes every predicate false and lands on 0". That holds for NaN and for -inf
    // and is FALSE for +inf: `r < inf` is true at every sample, so `partition_point`
    // returned `rt.len()` and the search handed back the LAST index where the scan
    // hands back 0 (its `d` is `inf` everywhere and `inf < inf` never fires, so `k` is
    // never assigned). Both call sites filter the apex hint on `is_finite` today, so
    // no artifact moved; the precondition is now enforced rather than asserted.
    let traces: [&[f32]; 5] = [
        &[],
        &[5.0],
        &[1.0, 2.0],
        &[0.0, 1.0, 2.0, 3.0, 4.0],
        &[2.0, 2.0, 2.0],
    ];
    for rt in traces {
        for t in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(
                nearest_index(rt, t, true),
                nearest_index(rt, t, false),
                "rt={rt:?} target={t}"
            );
            assert_eq!(
                nearest_index(rt, t, true),
                0,
                "the scan leaves `k` at 0 for every non-finite target: rt={rt:?} target={t}"
            );
        }
    }
}

#[test]
fn an_axis_differing_only_in_the_sign_of_a_zero_is_a_distinct_axis() {
    // Interning made every consumer read `store.rt(row)` instead of the row's own
    // values, and `-0.0 == 0.0` under f32's `PartialEq`, so a slice comparison handed
    // the second row the FIRST row's axis. `peak_window`'s merge keys the union on
    // `to_bits`, where `-0.0` and `0.0` are two points, so the substitution folded the
    // union: profile [4.0, 6.0] over axis [0.0, 1.0] instead of [1.0, 6.0, 3.0] over
    // [0.0, 1.0, -0.0]. Extract writes positive mzML scan times, but
    // `mumdia quant --chromatograms` takes a table written by anything.
    let mut s = ChromStore::new();
    s.push(0, "y1", 0.0, &[0.0, 1.0], &[1.0, 2.0]).unwrap();
    s.push(0, "y2", 0.0, &[-0.0, 1.0], &[3.0, 4.0]).unwrap();
    assert_ne!(s.axis_id[0], s.axis_id[1]);
    assert_eq!(
        s.rt(1)[0].to_bits(),
        (-0.0f32).to_bits(),
        "the row must read back the bits the table carried"
    );
    // An axis that really is identical still interns to one copy, which is what the
    // store exists for.
    s.push(0, "y3", 0.0, &[0.0, 1.0], &[5.0, 6.0]).unwrap();
    assert_eq!(s.axis_id[0], s.axis_id[2]);

    // And the fold moved the apex, not just the profile: with the `-0.0` sample the
    // brightest, the substitution summed it onto the `+0.0` point and put the apex on
    // the wrong sample.
    let mut moved = ChromStore::new();
    moved.push(0, "y1", 0.0, &[0.0, 1.0], &[1.0, 2.0]).unwrap();
    moved.push(0, "y2", 0.0, &[-0.0, 1.0], &[9.0, 0.0]).unwrap();
    let (_, _, apex) = peak_window(&[0, 1], &moved, 0.5, 0, None);
    assert_eq!(
        apex.to_bits(),
        (-0.0f64).to_bits(),
        "apex must land on the -0.0 sample (interning gave +0.0), got {apex}"
    );
}

#[test]
fn a_merged_axis_ending_in_negative_zero_is_not_binary_searched() {
    // The merged union is ordered by BIT PATTERN, and `-0.0`'s bits sort after every
    // positive f32, so an axis that ends in `-0.0` descends at its last step. The old
    // guard asked only whether the last sample was `>= 0.0`, which `-0.0` satisfies,
    // so the axis was declared sorted and `nearest_index` binary-searched a descending
    // trace. `ai` is the apex index that anchors `peak_bounds` and the returned
    // window, so the disagreement is a different quantity.
    let rt = [vec![1.0f32, 2.0], vec![-0.0f32, 3.0]];
    let inten = [vec![1.0f32, 1.0], vec![1.0f32, 1.0]];
    let store = store_of(&rt, &inten);
    // Union axis, in bit order: [1.0, 2.0, 3.0, -0.0].
    assert_ne!(store.axis_id[0], store.axis_id[1]);

    // Below every sample the scan picks `-0.0` at index 3; the binary search returned
    // index 0 because `partition_point` found nothing smaller than the target.
    let (_, _, apex_low) = peak_window(&[0, 1], &store, 0.5, 0, Some(-1.0));
    assert_eq!(
        apex_low.to_bits(),
        (-0.0f64).to_bits(),
        "expected the -0.0 sample, got {apex_low}"
    );
    // Above every sample the scan picks 3.0 at index 2; the binary search ran off the
    // end and returned index 3, which is the `-0.0`.
    let (_, _, apex_high) = peak_window(&[0, 1], &store, 0.5, 0, Some(100.0));
    assert_eq!(apex_high, 3.0, "expected the 3.0 sample, got {apex_high}");
}

#[test]
fn the_merged_fixture_refuses_the_shared_axis_fast_path_even_for_one_row() {
    // `peak_window` takes the shared-axis fast path whenever the rows resolve to ONE
    // axis id that is marked strictly increasing, and a single-row call always does,
    // whatever candidate id the row was pushed under. Distinct candidate ids therefore
    // did NOT make the merged fixture merge, and the three single-row
    // `peak_window_both` cases were comparing the shared path against itself.
    let rt = [vec![0.0f32, 1.0, 2.0]];
    let inten = [vec![1.0f32, 5.0, 1.0]];
    let plain = store_of(&rt, &inten);
    assert!(
        plain.axis_strict[plain.axis_id[0] as usize],
        "the fixture's axis is strictly increasing, so the fast path is available"
    );
    let merged = store_of_unshared(&rt, &inten);
    assert!(
        merged.axis_strict.iter().all(|&s| !s),
        "clearing `axis_strict` is what actually withdraws the fast path"
    );
    // Which is the equality `peak_window_both` claims to be testing.
    let bits = |w: (f64, f64, f64)| (w.0.to_bits(), w.1.to_bits(), w.2.to_bits());
    assert_eq!(
        bits(peak_window(&[0], &plain, 0.5, 0, None)),
        bits(peak_window(&[0], &merged, 0.5, 0, None))
    );
}

#[test]
fn the_chromatogram_store_returns_the_rows_it_was_given() {
    let grid: Vec<f32> = (0..5).map(|k| k as f32).collect();
    let offset: Vec<f32> = (0..5).map(|k| k as f32 + 0.5).collect();
    let mut s = ChromStore::new();
    s.push(7, "y1", 0.25, &grid, &[1.0, 2.0, 3.0, 2.0, 1.0])
        .unwrap();
    s.push(7, "y2", 0.75, &grid, &[0.0, 1.0, 2.0, 1.0, 0.0])
        .unwrap();
    s.push(7, "b3", 0.5, &offset, &[9.0; 5]).unwrap();
    s.push(7, "b4", 0.1, &[], &[]).unwrap();
    s.push(8, "y1", 0.6, &grid, &[4.0; 5]).unwrap();
    assert_eq!(s.nrows(), 5);
    assert_eq!(s.rt(0), grid.as_slice());
    assert_eq!(s.trace(1).to_dense(), &[0.0, 1.0, 2.0, 1.0, 0.0]);
    assert_eq!(s.name(2), "b3");
    assert_eq!(s.pred[4], 0.6);
    assert_eq!(s.rt(3), &[] as &[f32]);
    assert_eq!(s.trace(3).to_dense(), &[] as &[f32]);
    // One stored axis per distinct grid within a candidate, and the interned name
    // table holds one string per distinct name.
    assert_eq!(s.axis_id[0], s.axis_id[1]);
    assert_ne!(s.axis_id[0], s.axis_id[2]);
    assert_eq!(s.axis_id[3], NO_AXIS);
    assert_eq!(s.names.names.len(), 4);
    // A new candidate starts a new axis even for identical values: that costs a copy,
    // never a value.
    assert_ne!(s.axis_id[0], s.axis_id[4]);
    assert_eq!(s.rt(4), grid.as_slice());
    assert!(s.rt_sorted);
    assert!(s.axis_strict[s.axis_id[0] as usize]);
    assert_eq!(
        s.first_misaligned_row(),
        None,
        "a store built by push is aligned"
    );
}

#[test]
fn a_row_paired_with_an_axis_of_another_length_is_found_before_integration() {
    // A release binary once panicked inside `trapezoid` with an index message naming
    // no candidate. Every row is length-checked when it is read, so only the store's
    // own axis bookkeeping could get there; the load now looks for it and names it.
    let mut s = ChromStore::new();
    s.push(3, "y1", 0.0, &[0.0, 1.0, 2.0], &[1.0, 2.0, 1.0])
        .unwrap();
    s.push(3, "y2", 0.0, &[0.0, 1.0], &[4.0, 5.0]).unwrap();
    s.push(3, "b2", 0.0, &[], &[]).unwrap();
    assert_eq!(s.first_misaligned_row(), None);
    // Row 1 handed row 0's three-point axis: the shape a wrong seam remap would give.
    let good = s.axis_id[1];
    s.axis_id[1] = s.axis_id[0];
    assert_eq!(s.first_misaligned_row(), Some(1));
    // An id past the stored axes is found too, rather than indexed.
    s.axis_id[1] = 99;
    assert_eq!(s.axis_len(99), None);
    assert_eq!(s.first_misaligned_row(), Some(1));
    // And an empty-trace row given a real axis.
    s.axis_id[1] = good;
    s.axis_id[2] = s.axis_id[0];
    assert_eq!(s.first_misaligned_row(), Some(2));
}

#[test]
fn an_unsorted_or_duplicated_axis_refuses_the_fast_paths() {
    let mut descending = ChromStore::new();
    descending
        .push(1, "y1", 0.0, &[3.0, 1.0, 2.0], &[1.0, 2.0, 3.0])
        .unwrap();
    assert!(
        !descending.rt_sorted,
        "a descending step must send every nearest-sample search back to the scan"
    );
    assert!(!descending.axis_strict[0]);

    let mut duplicated = ChromStore::new();
    duplicated
        .push(1, "y1", 0.0, &[1.0, 1.0, 2.0], &[1.0, 2.0, 3.0])
        .unwrap();
    assert!(
        duplicated.rt_sorted,
        "non-decreasing is all the nearest-sample search needs"
    );
    assert!(
        !duplicated.axis_strict[0],
        "a repeated RT must merge into one profile point, so the axis cannot be \
             used as the union axis"
    );

    let mut negative = ChromStore::new();
    negative
        .push(1, "y1", 0.0, &[-1.0, 2.0], &[1.0, 2.0])
        .unwrap();
    assert!(
        !negative.rt_sorted,
        "bit order is value order only above zero"
    );
}

#[test]
fn a_repeated_rt_sample_merges_into_one_profile_point() {
    // The union used to be a BTreeMap keyed on the RT bit pattern, so two samples at
    // the same RT became ONE profile point carrying their sum. Expressed as two rows
    // the same two samples must give exactly the same window.
    let duplicated = peak_window(
        &[0],
        &store_of(
            &[vec![0.0f32, 1.0, 1.0, 2.0, 3.0]],
            &[vec![0.0f32, 4.0, 6.0, 0.0, 0.0]],
        ),
        1.0 / 6.0,
        1,
        None,
    );
    let split = peak_window(
        &[0, 1],
        &store_of(
            &[vec![0.0f32, 1.0, 2.0, 3.0], vec![1.0f32]],
            &[vec![0.0f32, 4.0, 0.0, 0.0], vec![6.0f32]],
        ),
        1.0 / 6.0,
        1,
        None,
    );
    assert_eq!(duplicated, split);
    assert_eq!(duplicated.2, 1.0, "the merged point is the apex");
}

#[test]
fn the_candidate_index_groups_exactly_as_the_map_it_replaces() {
    for cids in [
        vec![3u32, 3, 3, 1, 1, 9], // grouped by candidate, as extract writes it
        vec![3u32, 1, 3, 9, 1, 3], // interleaved: the run cache cannot shortcut this
        vec![5u32],
    ] {
        let mut s = ChromStore::new();
        for (r, &c) in cids.iter().enumerate() {
            s.push(c, &format!("y{r}"), r as f32, &[r as f32], &[1.0])
                .unwrap();
        }
        let index = CandIndex::build(&s);
        let mut want: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (r, &c) in cids.iter().enumerate() {
            want.entry(c).or_default().push(r);
        }
        let got: BTreeMap<u32, Vec<usize>> = (0..index.len())
            .map(|ci| (index.cids[ci], index.rows_of(ci).to_vec()))
            .collect();
        assert_eq!(got, want, "grouping of {cids:?}");
        for ci in 0..index.len() {
            assert_eq!(index.find(index.cids[ci]), Some(ci));
            for slot in index.slots(ci) {
                assert_eq!(index.slot_pred[slot], s.pred[index.rows[slot]]);
            }
        }
        assert_eq!(index.find(u32::MAX), None);
    }
}

#[test]
fn several_scored_rows_of_one_candidate_agree_and_ms1_traces_stay_out() {
    // The top-N selection is memoised per candidate, so two scored rows on candidate 1
    // must carry exactly what the per-row computation produced. The `ms1_*` traces are
    // precursor channels, not fragment ions: here they are ten times brighter than any
    // fragment, so including one would move both the window and the sum. Candidate 3
    // has no scored row at all and reaches only the peak-bounds diagnostic, which is
    // the export that keeps every candidate's chromatogram rows.
    let scored = quant_test_path("memo_scored.parquet");
    let chrom = quant_test_path("memo_chrom.parquet");
    let peptide = quant_test_path("memo_peptide.parquet");
    let protein = quant_test_path("memo_protein.parquet");
    let fragment = quant_test_path("memo_fragment.parquet");
    let bounds = quant_test_path("memo_bounds.parquet");

    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), vec![1, 1, 2]),
            Col::U32("base_peptide_id".into(), vec![10, 11, 12]),
            Col::Str(
                "peptidoform".into(),
                vec!["PEPA".into(), "PEPB".into(), "PEPC".into()],
            ),
            Col::I32("charge".into(), vec![2, 3, 2]),
            Col::Str("label".into(), vec!["target".into(); 3]),
            Col::Str(
                "protein_group".into(),
                vec!["PG".into(), "PG".into(), "PG2".into()],
            ),
            Col::F64("peptide_q_value".into(), vec![0.0; 3]),
            Col::F64("apex_rt".into(), vec![5.0; 3]),
        ],
    )
    .unwrap();

    let grid: Vec<f32> = (0..10).map(|rt| rt as f32).collect();
    let c1a = vec![0.0f32, 50.0, 0.0, 0.0, 5.0, 10.0, 5.0, 0.0, 0.0, 0.0];
    let c1b = vec![0.0f32, 25.0, 0.0, 0.0, 2.5, 5.0, 2.5, 0.0, 0.0, 0.0];
    let c2 = vec![0.0f32, 0.0, 0.0, 0.0, 10.0, 20.0, 10.0, 0.0, 0.0, 0.0];
    let ms1 = vec![100.0f32; 10];
    write_table(
        &chrom,
        vec![
            Col::U32("candidate_id".into(), vec![1, 1, 1, 2, 3]),
            Col::Str(
                "frag_name".into(),
                vec![
                    "b2".into(),
                    "ms1_mono".into(),
                    "y3".into(),
                    "b4".into(),
                    "y5".into(),
                ],
            ),
            Col::ListF32(
                "rt".into(),
                vec![
                    grid.clone(),
                    grid.clone(),
                    grid.clone(),
                    grid.clone(),
                    grid.clone(),
                ],
            ),
            Col::ListF32("intensity".into(), vec![c1a, ms1, c1b, c2.clone(), c2]),
        ],
    )
    .unwrap();

    // The walked-window contract: pin the window off, which is no longer the default.
    let cfg = QuantConfig {
        fixed_scan_halfwidth: 0,
        ..QuantConfig::previous_defaults()
    };
    let rows = run(QuantParams {
        psms_scored: &scored,
        chromatograms: &[ChromTable::whole(&chrom)],
        out_peptide: Some(&peptide),
        out_protein: Some(&protein),
        out_fragment: Some(&fragment),
        out_peak_bounds: Some(&bounds),
        out_quant_fragments: None,
        cfg: &cfg,
        config_hash: "test",
        cross_run: None,
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();
    assert_eq!(rows, (3, 2));

    let pq = Table::read(&peptide).unwrap();
    let quantities = pq.opt_f64("quantity").unwrap();
    // b2 + y3 over the walked window [4, 6]: (5+10)/2 + (10+5)/2 = 15, and half that.
    assert_eq!(quantities[0], Some(22.5));
    assert_eq!(
        quantities[0], quantities[1],
        "the two rows of candidate 1 must quantify identically"
    );
    assert_eq!(quantities[2], Some(30.0));
    assert_eq!(pq.i32("n_fragments_used").unwrap(), vec![2, 2, 1]);
    assert_eq!(
        pq.opt_f64("integration_lo_rt").unwrap(),
        vec![Some(4.0); 3],
        "the ms1 channel must not widen the window"
    );

    let fq = Table::read(&fragment).unwrap();
    let names = fq.str("fragment_name").unwrap();
    assert_eq!(names.len(), 5, "two fragments x two rows, plus candidate 2");
    assert!(
        !names.iter().any(|n| n.starts_with("ms1_")),
        "ms1 pseudo-traces are not fragment quantities: {names:?}"
    );

    let bq = Table::read(&bounds).unwrap();
    assert_eq!(
        bq.u32("candidate_id").unwrap(),
        vec![1, 2, 3],
        "the diagnostic keeps candidates no scored row selected"
    );
}

#[test]
fn the_apex_of_an_accepted_candidate_may_come_from_a_row_the_filter_drops() {
    // Quant reads the identity columns at the accepted rows only and keeps the apex of
    // the loaded candidates only. Neither may change what a row gets: the apex of a
    // candidate is its FIRST finite `apex_rt` in row order over the whole table, which
    // for candidate 3 below is row 1 (4.0, q 0.5, filtered out) and not its accepted row
    // 5 (9.0); candidate 5's first row carries NaN, so row 2's 6.0 is its apex. The
    // report still counts every candidate of the table with a finite apex (3, 5, 7, 9),
    // the decoy's and the filtered ones included.
    let scored = quant_test_path("narrow_scored.parquet");
    let chrom = quant_test_path("narrow_chrom.parquet");
    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), vec![5, 3, 5, 7, 9, 3, 11]),
            Col::U32("base_peptide_id".into(), vec![50, 30, 50, 70, 90, 30, 110]),
            Col::Str(
                "peptidoform".into(),
                ["P5", "P3", "P5b", "P7", "P9", "P3b", "P11"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
            ),
            Col::I32("charge".into(), vec![2, 3, 3, 2, 2, 2, 2]),
            Col::Str(
                "label".into(),
                [
                    "target", "target", "target", "decoy", "target", "target", "target",
                ]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            ),
            Col::Str(
                "protein_group".into(),
                ["A", "B", "A", "C", "D", "B", "E"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
            ),
            Col::F64(
                "peptide_q_value".into(),
                vec![0.001, 0.5, 0.001, 0.0, 0.001, 0.001, 0.9],
            ),
            Col::F64(
                "apex_rt".into(),
                vec![f64::NAN, 4.0, 6.0, 4.0, 5.0, 9.0, f64::NAN],
            ),
        ],
    )
    .unwrap();
    let grid: Vec<f32> = (0..12).map(|rt| rt as f32).collect();
    let trace: Vec<f32> = (0..12).map(|k| 1.0 + (k as f32 - 5.0).abs()).collect();
    let cids = [3u32, 5, 7, 9];
    write_table(
        &chrom,
        vec![
            Col::U32("candidate_id".into(), cids.to_vec()),
            Col::Str("frag_name".into(), vec!["y2".into(); cids.len()]),
            Col::ListF32("rt".into(), vec![grid.clone(); cids.len()]),
            Col::ListF32("intensity".into(), vec![trace.clone(); cids.len()]),
        ],
    )
    .unwrap();
    let fixed = QuantConfig {
        bound_peak: false,
        fixed_window_s: 2.0,
        ..QuantConfig::previous_defaults()
    };
    // `bound_peak` with the diagnostic export is the `keep_all` read, which keeps every
    // candidate's apex, so both paths through the apex map are held to the same rows.
    for (tag, cfg, bounds) in [
        ("fixed", fixed, None),
        (
            "keep_all",
            QuantConfig::previous_defaults(),
            Some("narrow_bounds.parquet"),
        ),
    ] {
        let peptide = quant_test_path(&format!("narrow_{tag}_peptide.parquet"));
        let protein = quant_test_path(&format!("narrow_{tag}_protein.parquet"));
        let bounds = bounds.map(quant_test_path);
        run(QuantParams {
            psms_scored: &scored,
            chromatograms: &[ChromTable::whole(&chrom)],
            out_peptide: Some(&peptide),
            out_protein: Some(&protein),
            out_fragment: None,
            out_peak_bounds: bounds.as_deref(),
            out_quant_fragments: None,
            cfg: &cfg,
            config_hash: "test",
            cross_run: None,
            export_cross_run: false,
            first_pass_ids: None,
            confidence_first_pass_ids: None,
            pattern_fragments: None,
            q1: None,
        })
        .unwrap();
        let pq = Table::read(&peptide).unwrap();
        assert_eq!(pq.u32("candidate_id").unwrap(), vec![5, 5, 9, 3], "{tag}");
        assert_eq!(
            pq.str("peptidoform").unwrap(),
            vec!["P5", "P5b", "P9", "P3b"],
            "{tag}"
        );
        assert_eq!(pq.i32("charge").unwrap(), vec![2, 3, 2, 2], "{tag}");
        assert_eq!(pq.u32("base_peptide_id").unwrap(), vec![50, 50, 90, 30]);
        assert_eq!(
            pq.opt_f64("integration_apex_rt").unwrap(),
            vec![Some(6.0), Some(6.0), Some(5.0), Some(4.0)],
            "{tag}: candidate 3's apex is the one on its filtered row"
        );
        let report: serde_json::Value =
            mumdia_io::json::read_json(&format!("{peptide}.report.json")).unwrap();
        assert_eq!(report["params"]["candidates_with_scored_apex"], json!(4));
        assert_eq!(report["params"]["apex_rt_column_present"], json!(true));
        let pg = Table::read(&protein).unwrap();
        assert_eq!(pg.str("protein_group").unwrap(), vec!["A", "B", "D"]);
    }
}
// ---- chromatogram load: accepted-candidate bitset, row-group spans ----

/// Every row of a store as the values its consumers read:
/// `(candidate_id, fragment name, predicted intensity, rt trace, intensity trace)`,
/// floats as bit patterns so the comparison is exact.
type StoredRow = (u32, String, u32, Vec<u32>, Vec<u32>);

fn store_rows(s: &ChromStore) -> Vec<StoredRow> {
    (0..s.nrows())
        .map(|r| {
            (
                s.cid[r],
                s.name(r).to_string(),
                s.pred[r].to_bits(),
                s.rt(r).iter().map(|v| v.to_bits()).collect(),
                s.trace(r).to_dense().iter().map(|v| v.to_bits()).collect(),
            )
        })
        .collect()
}

/// Every field of a store, the axis TABLE and the axis IDS included, so a store built
/// by the row-group plan can be held to BEING the single pass's store instead of merely
/// agreeing with it row by row. The ids are the part that matters: [`peak_window`]
/// routes on how many distinct axis ids a candidate's rows carry, and the shared-axis
/// and merged-sample unions do not agree for every axis the table may hold (an axis
/// beginning with `-0.0` is the counterexample [`ChromStore::append`] documents).
#[derive(Debug, PartialEq)]
struct StoreSnapshot {
    rows: Vec<StoredRow>,
    axis_id: Vec<u32>,
    axis_off: Vec<usize>,
    axis_vals: Vec<u32>,
    axis_strict: Vec<bool>,
    int_off: Vec<usize>,
    trace_off: Vec<u32>,
    trace_len: Vec<u32>,
    names: Vec<String>,
    name_id: Vec<u16>,
    rt_sorted: bool,
    open_cid: Option<u32>,
    open_axis_lo: usize,
}

fn snapshot(s: &ChromStore) -> StoreSnapshot {
    StoreSnapshot {
        rows: store_rows(s),
        axis_id: s.axis_id.clone(),
        axis_off: s.axis_off.clone(),
        axis_vals: s.axis_vals.iter().map(|v| v.to_bits()).collect(),
        axis_strict: s.axis_strict.clone(),
        int_off: s.int_off.clone(),
        trace_off: s.trace_off.clone(),
        trace_len: s.trace_len.clone(),
        names: s.names.names.clone(),
        name_id: s.name_id.clone(),
        rt_sorted: s.rt_sorted,
        open_cid: s.open_cid,
        open_axis_lo: s.open_axis_lo,
    }
}

/// A chromatogram table of `n_cand` candidates x `per_cand` fragments on a shared
/// 8-point grid, written with `row_group_rows` rows per parquet row group.
fn chrom_fixture(name: &str, n_cand: u32, per_cand: usize, row_group_rows: usize) -> String {
    use mumdia_io::table::TableWriter;
    let path = quant_test_path(name);
    let grid: Vec<f32> = (0..8).map(|k| k as f32).collect();
    let (mut cid, mut nm, mut rt, mut it, mut pred) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for c in 0..n_cand {
        for f in 0..per_cand {
            cid.push(c);
            nm.push(format!("y{f}"));
            rt.push(grid.clone());
            it.push(
                (0..8)
                    .map(|k| (c as f32 + 1.0) * (f as f32 + 1.0) * k as f32)
                    .collect::<Vec<f32>>(),
            );
            pred.push(f as f32);
        }
    }
    let mut w = TableWriter::new(&path).with_row_group_rows(row_group_rows);
    w.write_cols(vec![
        Col::U32("candidate_id".into(), cid),
        Col::Str("frag_name".into(), nm),
        Col::F32("predicted_intensity".into(), pred),
        Col::ListF32("rt".into(), rt),
        Col::ListF32("intensity".into(), it),
    ])
    .unwrap();
    w.close().unwrap();
    path
}

/// What `load_chromatograms` passes: the trace columns come from the table's layout
/// ([`ChromRead::projection`]).
const CHROM_COLS: [&str; 3] = ["candidate_id", "frag_name", "predicted_intensity"];

/// The reference read: one pass over every row of `tf`, keeping `wanted`'s rows, with
/// no row-group plan and no row selection.
fn one_pass(tf: &TableFile, wanted: &CidSet, path: &str) -> ChromStore {
    let read = ChromRead {
        cols: &CHROM_COLS,
        has_pred: true,
        has_mz: false,
        has_frag_mz: false,
        keep_all: false,
        wanted,
        drop: &CidSet::empty(),
        path,
    };
    let (layout, cols) = read.projection(tf).unwrap();
    read.read_rows(tf, layout, &cols, None).unwrap()
}

#[test]
fn the_accepted_candidate_bitset_answers_exactly_what_the_hash_set_did() {
    // A banded search offsets candidate ids by the band's `lib.global_offset`, so the
    // base is not 0 and the probe must say `false` BELOW it as well as above.
    let ids: Vec<u32> = vec![1_000_000, 1_000_001, 1_000_063, 1_000_064, 1_002_500];
    let reference: std::collections::HashSet<u32> = ids.iter().copied().collect();
    let set = CidSet::from_ids(&ids);
    assert!(matches!(set, CidSet::Bits { .. }));
    assert_eq!(set.range(), Some((1_000_000, 1_002_500)));
    for c in [
        0u32,
        1,
        999_999,
        1_000_000,
        1_000_001,
        1_000_002,
        1_000_062,
        1_000_063,
        1_000_064,
        1_000_065,
        1_002_499,
        1_002_500,
        1_002_501,
        u32::MAX,
    ] {
        assert_eq!(
            set.contains(c),
            reference.contains(&c),
            "bitset and hash set disagree on {c}"
        );
    }
    // The empty set admits nothing, which is what `keep_all` relies on when the
    // caller short-circuits it away.
    let empty = CidSet::empty();
    assert!(!empty.contains(0));
    assert!(!empty.contains(u32::MAX));
    assert_eq!(empty.range(), None);
    // An id range too wide to be worth a bit each falls back to hashing rather than
    // sizing an allocation off the id (see `CID_BITSET_MAX_BYTES`).
    let wide = CidSet::from_ids(&[0, u32::MAX]);
    assert!(matches!(wide, CidSet::Hashed(_)));
    assert!(wide.contains(0) && wide.contains(u32::MAX) && !wide.contains(1));
    assert_eq!(wide.range(), Some((0, u32::MAX)));
}

#[test]
fn the_flat_string_columns_read_what_the_string_per_row_read() {
    // The scored table's three string columns are no longer materialised as
    // `Vec<String>`. Pin the substitution against the read it replaces, including an
    // empty value, a repeated value and a label spelling that is neither "target" nor
    // "decoy" (which the filter has always treated as a target).
    let p = quant_test_path("flat.parquet");
    let pforms = vec![
        "PEPTIDEK/2".to_string(),
        String::new(),
        "PEPTIDEK/2".to_string(),
        "AC[Carbamidomethyl]DEK/3".to_string(),
    ];
    let labels = vec![
        "target".to_string(),
        "decoy".to_string(),
        "target".to_string(),
        "entrapment".to_string(),
    ];
    write_table(
        &p,
        vec![
            Col::Str("peptidoform".into(), pforms.clone()),
            Col::Str("label".into(), labels.clone()),
        ],
    )
    .unwrap();
    let t = TableFile::open(&p).unwrap();
    let flat = FlatStr::read_rows(&t, "peptidoform", &[0, 1, 2, 3]).unwrap();
    let by_row = t.str("peptidoform").unwrap();
    assert_eq!(by_row, pforms);
    for (i, want) in by_row.iter().enumerate() {
        assert_eq!(flat.get(i), want);
    }
    // At the accepted rows only, value `j` is row `rows[j]`, the empty value included.
    let some = FlatStr::read_rows(&t, "peptidoform", &[1, 3]).unwrap();
    assert_eq!((some.get(0), some.get(1)), ("", by_row[3].as_str()));
    let is_decoy = t.str_eq("label", "decoy").unwrap();
    let is_target = t.str_eq("label", "target").unwrap();
    for (i, l) in labels.iter().enumerate() {
        assert_eq!(is_decoy[i], l == "decoy");
        assert_eq!(is_target[i], l == "target");
        // An unrecognised label is a target to the filter, as it was to `label ==
        // "decoy"`.
        assert_eq!(
            passes_quant_filter(is_decoy[i], 0.0, 0.01, false),
            l != "decoy"
        );
    }
    assert_eq!(is_target, vec![true, false, true, false]);
}

#[test]
fn reading_row_group_by_row_group_reproduces_the_single_pass() {
    // 6 candidates x 3 fragments = 18 rows in row groups of 4, so candidates straddle
    // seams. Only some candidates are accepted, so the filter runs inside each span.
    let path = chrom_fixture("spans.parquet", 6, 3, 4);
    let ch = TableFile::open(&path).unwrap();
    let wanted = CidSet::from_ids(&[1, 2, 4, 5]);

    let single = one_pass(&ch, &wanted, &path);

    // Per-span stores concatenated in file order, built explicitly so the assertion
    // does not depend on how many threads this machine has.
    let stats = ch.row_group_stats("candidate_id").unwrap();
    assert!(stats.len() > 1, "the fixture must have several row groups");
    let mut by_span = ChromStore::new();
    let mut first = 0usize;
    for s in &stats {
        let span = ch.span(first, s.rows).unwrap();
        by_span.append(one_pass(&span, &wanted, &path)).unwrap();
        first += s.rows;
    }
    assert_eq!(snapshot(&by_span), snapshot(&single));
    // And the planner's own result, whichever path it chose on this machine.
    let planned = load_chromatograms(
        &ch,
        true,
        false,
        false,
        false,
        &wanted,
        &CidSet::empty(),
        &path,
        4,
    )
    .unwrap();
    assert_eq!(snapshot(&planned), snapshot(&single));

    // The comparison only proves something if a candidate really does straddle a seam,
    // which is the case `append` has to reconstruct. Candidate 1 owns file rows 3..6
    // and the groups hold 4 rows, so row 3 is in the first group and rows 4 and 5 in
    // the second.
    assert_eq!(
        stats[0].rows, 4,
        "the fixture's row groups must hold 4 rows"
    );
    let rows_of_1: Vec<usize> = (0..single.nrows())
        .filter(|&r| single.cid[r] == 1)
        .collect();
    assert_eq!(rows_of_1.len(), 3);
    // One axis id for it in BOTH stores: `append` deduped its second part against the
    // window the first part left open, exactly as the single pass would have.
    assert_eq!(
        rows_of_1
            .iter()
            .map(|&r| by_span.axis_id[r])
            .collect::<std::collections::HashSet<u32>>()
            .len(),
        1,
        "the seam must not mint a second axis for a straddling candidate"
    );
}

#[test]
fn a_seam_inside_an_axis_beginning_with_negative_zero_does_not_move_the_window() {
    // Why `append` has to dedup across the seam rather than leave two identical axes.
    // `rt_is_sorted` accepts a leading `-0.0` (it compares `>= 0.0`) and the axis is
    // strictly increasing after it, so ONE axis id takes `peak_window`'s shared path
    // and walks the profile in value order. TWO ids take the merged union, which keys
    // on `to_bits`, where `-0.0` sorts after every positive f32: the axis becomes
    // `[1.0, 2.0, 3.0, -0.0]`, `axis_sorted` flips to false and the profile is
    // permuted. Same rows, same file, different quantity -- decided by nothing but the
    // writer's row-group size. Extract writes positive scan times; `mumdia quant
    // --chromatograms` takes a table written by anything.
    let grid = [-0.0f32, 1.0, 2.0, 3.0];
    let traces = [
        vec![9.0f32, 1.0, 0.0, 0.0],
        vec![7.0f32, 2.0, 0.0, 0.0],
        vec![5.0f32, 0.0, 1.0, 0.0],
    ];
    let mut whole = ChromStore::new();
    for (f, t) in traces.iter().enumerate() {
        whole.push(7, &format!("y{f}"), 0.0, &grid, t).unwrap();
    }
    assert!(
        whole.axis_strict[0],
        "a leading -0.0 is accepted as strictly increasing, which is the trap"
    );
    // The same rows, cut at every position a row-group boundary could fall at.
    for cut in 1..traces.len() {
        let mut split = ChromStore::new();
        for (lo, hi) in [(0, cut), (cut, traces.len())] {
            let mut part = ChromStore::new();
            for (f, t) in traces.iter().enumerate().take(hi).skip(lo) {
                part.push(7, &format!("y{f}"), 0.0, &grid, t).unwrap();
            }
            split.append(part).unwrap();
        }
        assert_eq!(snapshot(&split), snapshot(&whole), "cut at {cut}");
        let rows = [0usize, 1, 2];
        let bits = |w: (f64, f64, f64)| (w.0.to_bits(), w.1.to_bits(), w.2.to_bits());
        for hint in [None, Some(0.0), Some(-1.0), Some(2.5), Some(f64::NAN)] {
            assert_eq!(
                bits(peak_window(&rows, &whole, 0.5, 0, hint)),
                bits(peak_window(&rows, &split, 0.5, 0, hint)),
                "cut at {cut}, hint {hint:?}"
            );
        }
    }
}

#[test]
fn the_row_group_plan_builds_the_single_passes_store_exactly() {
    // Concatenation has to reproduce the single pass FIELD BY FIELD, not just row by
    // row, because `peak_window` routes on the axis ids. Cut the same rows at every
    // position, including cuts inside a candidate, cuts on a candidate boundary and
    // three-way cuts that leave a whole candidate alone in the middle part.
    let grid = [0.0f32, 1.0, 2.0];
    let offset = [0.5f32, 1.5, 2.5];
    // (candidate, name, rt) -- candidate 2 appears twice, once either side of 3, and
    // candidate 4's trace is empty (NO_AXIS), which is the other thing `append` remaps.
    let rows: Vec<(u32, &str, &[f32])> = vec![
        (1, "y1", &grid),
        (1, "y2", &grid),
        (1, "b3", &offset),
        (1, "b4", &grid),
        (2, "y1", &offset),
        (3, "y1", &grid),
        (2, "y1", &offset),
        (4, "y1", &[]),
        (4, "y2", &grid),
    ];
    let build = |cuts: &[usize]| -> ChromStore {
        let mut out = ChromStore::new();
        let mut lo = 0usize;
        for &hi in cuts.iter().chain(std::iter::once(&rows.len())) {
            let mut part = ChromStore::new();
            for &(c, n, rt) in &rows[lo..hi] {
                let inten: Vec<f32> = rt.iter().map(|v| v + 1.0).collect();
                part.push(c, n, c as f32, rt, &inten).unwrap();
            }
            out.append(part).unwrap();
            lo = hi;
        }
        out
    };
    let whole = build(&[]);
    for cut in 1..rows.len() {
        assert_eq!(snapshot(&build(&[cut])), snapshot(&whole), "cut at {cut}");
    }
    for a in 1..rows.len() {
        for b in a + 1..rows.len() {
            assert_eq!(
                snapshot(&build(&[a, b])),
                snapshot(&whole),
                "cuts at {a} and {b}"
            );
        }
    }
    // A span that kept no row -- every row filtered out, or an empty row group -- must
    // not close the open candidate either.
    let mut with_empty = ChromStore::new();
    let mut head = ChromStore::new();
    for &(c, n, rt) in &rows[..2] {
        let inten: Vec<f32> = rt.iter().map(|v| v + 1.0).collect();
        head.push(c, n, c as f32, rt, &inten).unwrap();
    }
    with_empty.append(head).unwrap();
    with_empty.append(ChromStore::new()).unwrap();
    let mut tail = ChromStore::new();
    for &(c, n, rt) in &rows[2..] {
        let inten: Vec<f32> = rt.iter().map(|v| v + 1.0).collect();
        tail.push(c, n, c as f32, rt, &inten).unwrap();
    }
    with_empty.append(tail).unwrap();
    assert_eq!(snapshot(&with_empty), snapshot(&whole));
    // And a `push` after an append continues the open candidate's window.
    let mut pushed = build(&[4]);
    let mut direct = build(&[]);
    for s in [&mut pushed, &mut direct] {
        s.push(4, "y3", 4.0, &grid, &[1.0, 2.0, 3.0]).unwrap();
    }
    assert_eq!(snapshot(&pushed), snapshot(&direct));

    // The same property through a FILE split into row groups, with candidates that
    // straddle the group seams.
    let path = multi_page_chrom_fixture("plan_pages.parquet");
    let plain = TableFile::open(&path).unwrap();
    let groups = plain.row_group_parts().unwrap();
    assert!(
        groups.len() >= 4,
        "the fixture must have several row groups"
    );
    let n_cand = 30u32;
    for (label, ids) in [
        (
            "every third candidate",
            (0..n_cand).step_by(3).collect::<Vec<u32>>(),
        ),
        (
            "the candidates either side of each seam",
            vec![6, 12, 19, 25],
        ),
        ("one candidate", vec![17]),
        ("every candidate", (0..n_cand).collect()),
        ("none in the file", vec![1_000]),
    ] {
        let wanted = CidSet::from_ids(&ids);
        let reference = one_pass(&plain, &wanted, &path);
        let none = CidSet::empty();
        let read = ChromRead {
            cols: &CHROM_COLS,
            has_pred: true,
            has_mz: false,
            has_frag_mz: false,
            keep_all: false,
            wanted: &wanted,
            drop: &none,
            path: &path,
        };
        let mut by_group = ChromStore::new();
        for g in &groups {
            by_group.append(read.one_pass(g).unwrap()).unwrap();
        }
        assert_eq!(
            snapshot(&by_group),
            snapshot(&reference),
            "{label}: by group"
        );
        for threads in [1, 4] {
            let planned = load_chromatograms(
                &plain,
                true,
                false,
                false,
                false,
                &wanted,
                &CidSet::empty(),
                &path,
                threads,
            )
            .unwrap();
            assert_eq!(
                snapshot(&planned),
                snapshot(&reference),
                "{label}: the plan at {threads} threads"
            );
        }
    }
}

/// A chromatogram table whose `rt` and `intensity` leaves are cut into small pages (a
/// few rows each) inside 32-row groups: 30 candidates of 5 rows, so candidates straddle
/// row-group seams. Candidate 4 has an `ms1_mono` pseudo-trace, candidate 9 an empty
/// trace, and every third candidate samples a grid of its own for one fragment, so the
/// axis dedup has something to do at every seam.
fn multi_page_chrom_fixture(name: &str) -> String {
    use arrow::array::{Float32Builder, LargeListBuilder, StringBuilder, UInt32Builder};
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;
    let path = quant_test_path(name);
    let (mut cid, mut nm, mut pred) = (
        UInt32Builder::new(),
        StringBuilder::new(),
        Float32Builder::new(),
    );
    let mut rt = LargeListBuilder::new(Float32Builder::new());
    let mut it = LargeListBuilder::new(Float32Builder::new());
    for c in 0..30u32 {
        for f in 0..5usize {
            cid.append_value(c);
            let name = if c == 4 && f == 2 {
                "ms1_mono".to_string()
            } else {
                format!("y{f}")
            };
            nm.append_value(name);
            pred.append_value(f as f32 * 0.5);
            let n = if c == 9 && f == 1 { 0 } else { 24 };
            let shift = if c % 3 == 0 && f == 3 { 0.5 } else { 0.0 };
            for k in 0..n {
                rt.values().append_value(k as f32 * 2.0 + shift);
                it.values()
                    .append_value(((c as usize + 1) * (f + 1) * (k + 1)) as f32);
            }
            rt.append(true);
            it.append(true);
        }
    }
    let item = || Arc::new(Field::new("item", DataType::Float32, true));
    let schema = Arc::new(Schema::new(vec![
        Field::new("candidate_id", DataType::UInt32, false),
        Field::new("frag_name", DataType::Utf8, false),
        Field::new("predicted_intensity", DataType::Float32, false),
        Field::new("rt", DataType::LargeList(item()), true),
        Field::new("intensity", DataType::LargeList(item()), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(cid.finish()),
            Arc::new(nm.finish()),
            Arc::new(pred.finish()),
            Arc::new(rt.finish()),
            Arc::new(it.finish()),
        ],
    )
    .unwrap();
    let props = parquet::file::properties::WriterProperties::builder()
        .set_max_row_group_row_count(Some(32))
        .set_data_page_size_limit(256)
        .set_write_batch_size(3)
        .build();
    let f = std::fs::File::create(&path).unwrap();
    let mut w = parquet::arrow::ArrowWriter::try_new(f, schema, Some(props)).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
    path
}

/// One chromatogram row: `(candidate_id, fragment name, rt trace, intensity trace)`.
type ChromRow = (u32, String, Vec<f32>, Vec<f32>);

/// Write `rows` as a chromatogram table in the engine's layout, `row_group_rows` rows
/// per row group, with the predicted intensity derived from the row.
fn write_chrom_rows(path: &str, rows: &[ChromRow], row_group_rows: usize) {
    let mut w = mumdia_io::table::TableWriter::new(path).with_row_group_rows(row_group_rows);
    w.write_cols(vec![
        Col::U32("candidate_id".into(), rows.iter().map(|r| r.0).collect()),
        Col::Str(
            "frag_name".into(),
            rows.iter().map(|r| r.1.clone()).collect(),
        ),
        Col::F32(
            "predicted_intensity".into(),
            rows.iter()
                .map(|r| r.3.iter().sum::<f32>() * 0.01)
                .collect(),
        ),
        Col::LargeListF32("rt".into(), rows.iter().map(|r| r.2.clone()).collect()),
        Col::LargeListF32(
            "intensity".into(),
            rows.iter().map(|r| r.3.clone()).collect(),
        ),
    ])
    .unwrap();
    w.close().unwrap();
}

/// `per` fragment rows of candidate `c` on a 12-point grid with a peak at `apex`,
/// scaled by `scale` so two bands' copies of one candidate quantify differently.
fn candidate_rows(c: u32, per: usize, apex: f32, scale: f32) -> Vec<ChromRow> {
    let grid: Vec<f32> = (0..12).map(|k| k as f32).collect();
    (0..per)
        .map(|f| {
            let it = grid
                .iter()
                .map(|&t| scale * (f as f32 + 1.0) * (10.0 - (t - apex).abs()).max(0.0))
                .collect();
            (c, format!("y{f}"), grid.clone(), it)
        })
        .collect()
}

#[test]
fn band_tables_read_in_order_rebuild_the_pooled_tables_store() {
    // The file seam of `ChromStore::append`: band tables read one after another, each
    // without its overlap losers, must give the store one pass over the pooled table
    // gives -- the pooled table being those rows, losers dropped, in band order. Band 0
    // ends inside candidate 6, whose last row opens band 1, so the candidate straddles
    // two FILES and its axis must still dedup to one id. Band 1 also holds candidate 4
    // again (an overlap candidate band 0 won), and band 3 holds candidate 9 again (won
    // by band 1). Band 2 holds only candidates no scored row accepts, so every one of
    // its row groups is pruned and it contributes nothing: it must not close the open
    // candidate either.
    let mut bands: Vec<Vec<ChromRow>> = vec![Vec::new(); 4];
    for c in 0..6u32 {
        bands[0].extend(candidate_rows(c, 3, 5.0, 1.0));
    }
    let six = candidate_rows(6, 3, 6.0, 1.0);
    bands[0].extend(six[..2].iter().cloned());
    bands[1].extend(six[2..].iter().cloned());
    bands[1].extend(candidate_rows(4, 3, 4.0, 7.0));
    for c in 7..10u32 {
        bands[1].extend(candidate_rows(c, 3, 5.0, 2.0));
    }
    for c in 20..24u32 {
        bands[2].extend(candidate_rows(c, 3, 5.0, 3.0));
    }
    bands[3].extend(candidate_rows(9, 3, 3.0, 9.0));
    for c in 10..13u32 {
        bands[3].extend(candidate_rows(c, 3, 5.0, 4.0));
    }
    let losers: Vec<Vec<u32>> = vec![vec![], vec![4], vec![], vec![9]];
    let tables: Vec<ChromTable> = bands
        .iter()
        .zip(&losers)
        .enumerate()
        .map(|(b, (rows, drop))| {
            let path = quant_test_path(&format!("seam_band{b}.parquet"));
            write_chrom_rows(&path, rows, 4);
            ChromTable {
                path,
                drop: drop.clone(),
            }
        })
        .collect();
    let pooled_rows: Vec<ChromRow> = bands
        .iter()
        .zip(&losers)
        .flat_map(|(rows, drop)| rows.iter().filter(|r| !drop.contains(&r.0)).cloned())
        .collect();
    let pooled = quant_test_path("seam_pooled.parquet");
    write_chrom_rows(&pooled, &pooled_rows, 5);

    // Band 2's groups hold no accepted id, so the plan prunes all of them.
    let wanted = CidSet::from_ids(&[1, 4, 5, 6, 7, 9, 11, 12]);
    {
        let b2 = TableFile::open(&tables[2].path).unwrap();
        let (spans, _) = chrom_spans(&b2, false, &wanted, 4, &tables[2].path).unwrap();
        assert_eq!(
            spans.len(),
            1,
            "every group pruned leaves the one probe group"
        );
    }
    for keep_all in [false, true] {
        let reference = ChromRead {
            cols: &CHROM_COLS,
            has_pred: true,
            has_mz: false,
            has_frag_mz: false,
            keep_all,
            wanted: &wanted,
            drop: &CidSet::empty(),
            path: &pooled,
        }
        .one_pass(&TableFile::open(&pooled).unwrap())
        .unwrap();
        for threads in [1, 4] {
            let (store, ends) =
                load_chrom_tables(&tables, true, false, false, keep_all, &wanted, threads).unwrap();
            assert_eq!(
                snapshot(&store),
                snapshot(&reference),
                "keep_all {keep_all}, {threads} threads"
            );
            assert_eq!(ends.len(), 4);
            // `keep_all` (the peak-bounds export) keeps every candidate, band 2's too.
            assert_eq!(ends[1] == ends[2], !keep_all, "band 2 contributes a row");
        }
    }
    // The straddling candidate keeps ONE axis across the file seam.
    let (store, _) = load_chrom_tables(&tables, true, false, false, false, &wanted, 1).unwrap();
    let axes: std::collections::HashSet<u32> = (0..store.nrows())
        .filter(|&r| store.cid[r] == 6)
        .map(|r| store.axis_id[r])
        .collect();
    assert_eq!(
        axes.len(),
        1,
        "the file seam minted a second axis for candidate 6"
    );
    // Without the losers, the overlap candidates' second copies come back (quant then
    // refuses the run: `quant_from_the_band_tables_writes_the_pooled_runs_bytes`).
    let no_drop: Vec<ChromTable> = tables.iter().map(|t| ChromTable::whole(&t.path)).collect();
    let (all, _) = load_chrom_tables(&no_drop, true, false, false, false, &wanted, 1).unwrap();
    assert_eq!(
        all.nrows(),
        store.nrows() + 6,
        "three rows each of candidates 4 and 9"
    );

    // What the store rebuilds across a file seam is not what quant accepts. A real band
    // table holds all of a candidate's rows (extract writes them together), so rows that
    // continue from one table into the next are indistinguishable from an overlap
    // duplicate given without its losers, and quant refuses candidate 6 here: a straddle
    // is not a supported input, only a property of `ChromStore::append`.
    let scored = scored_fixture("seam_scored.parquet", &[1, 4, 5, 6, 7, 9, 11, 12]);
    let e = quant_tables(&scored, &tables, "seam")
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("candidate_id 6") && e.contains("seam_band0") && e.contains("seam_band1"),
        "{e}"
    );
    // A candidate in the first and the third table, with every row group of the middle
    // one pruned (it holds no accepted id): the empty table in between does not hide
    // that the candidate has rows in two tables.
    let gap_rows: [Vec<ChromRow>; 3] = [
        [
            candidate_rows(1, 3, 5.0, 1.0),
            candidate_rows(2, 3, 5.0, 1.0),
        ]
        .concat(),
        (20..24u32)
            .flat_map(|c| candidate_rows(c, 3, 5.0, 3.0))
            .collect(),
        [
            candidate_rows(1, 3, 4.0, 7.0),
            candidate_rows(3, 3, 5.0, 1.0),
        ]
        .concat(),
    ];
    let gap: Vec<ChromTable> = gap_rows
        .iter()
        .enumerate()
        .map(|(b, rows)| {
            let path = quant_test_path(&format!("gap_t{b}.parquet"));
            write_chrom_rows(&path, rows, 4);
            ChromTable::whole(&path)
        })
        .collect();
    let scored = scored_fixture("gap_scored.parquet", &[1, 2, 3]);
    let e = quant_tables(&scored, &gap, "gap").unwrap_err().to_string();
    assert!(
        e.contains("candidate_id 1") && e.contains("gap_t0") && e.contains("gap_t2"),
        "{e}"
    );
    // With candidate 1 dropped from the third table, the same tables quantify.
    let mut dropped = gap.clone();
    dropped[2].drop = vec![1];
    quant_tables(&scored, &dropped, "gap_dropped").unwrap();
}

/// A scored table that accepts `ids`: one target row each, peptide q 0.001, apex at 5.
fn scored_fixture(name: &str, ids: &[u32]) -> String {
    let path = quant_test_path(name);
    let n = ids.len();
    write_table(
        &path,
        vec![
            Col::U32("candidate_id".into(), ids.to_vec()),
            Col::U32("base_peptide_id".into(), ids.to_vec()),
            Col::Str(
                "peptidoform".into(),
                ids.iter().map(|c| format!("PEP{c}")).collect(),
            ),
            Col::I32("charge".into(), vec![2; n]),
            Col::Str("label".into(), vec!["target".to_string(); n]),
            Col::Str(
                "protein_group".into(),
                ids.iter().map(|c| format!("PG{c}")).collect(),
            ),
            Col::F64("peptide_q_value".into(), vec![0.001; n]),
            Col::F64("apex_rt".into(), vec![5.0; n]),
        ],
    )
    .unwrap();
    path
}

/// Quantify `scored` from `tables` with the default configuration.
fn quant_tables(scored: &str, tables: &[ChromTable], tag: &str) -> Result<(u64, u64)> {
    let out = |n: &str| quant_test_path(&format!("{tag}_{n}.parquet"));
    let (pep, prot) = (out("peptide"), out("protein"));
    run(QuantParams {
        psms_scored: scored,
        chromatograms: tables,
        out_peptide: Some(&pep),
        out_protein: Some(&prot),
        out_fragment: None,
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg: &QuantConfig::previous_defaults(),
        config_hash: "test",
        cross_run: None,
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
}

#[test]
fn quant_from_the_band_tables_writes_the_pooled_runs_bytes() {
    // A grouped run with `groups.pool_chromatograms = false`: quant reads the bands'
    // chromatogram tables with the pool's loser sets instead of the pooled table. Two
    // bands' chromatogram tables overlap on candidates 4 to 7, and their copies are
    // scaled differently, so reading a loser's rows would move a quantity. Both bands
    // kept 5 and 6 through compete (band 1 wins 5, band 0 wins 6); compete deleted 7 in
    // band 0 and 4 in band 1, as a sibling that only that band holds can make it under
    // `compete.group_by = base_peptide`, so each of those is in ONE competed table but
    // in two chromatogram tables, and must still be quantified from one band only. A
    // third band is disjoint from both.
    use crate::stages::pool;
    let chrom_band = |b: usize, rows: Vec<ChromRow>| {
        let path = quant_test_path(&format!("qb_band{b}_chrom.parquet"));
        write_chrom_rows(&path, &rows, 7);
        path
    };
    let competed = |b: usize, ids: &[u32], scores: &[f64]| {
        let path = quant_test_path(&format!("qb_band{b}_comp.parquet"));
        write_table(
            &path,
            vec![
                Col::U32("candidate_id".into(), ids.to_vec()),
                Col::F64("prelim_score".into(), scores.to_vec()),
            ],
        )
        .unwrap();
        path
    };
    let rows_of = |ids: &[u32], scale: f32| -> Vec<ChromRow> {
        ids.iter()
            .flat_map(|&c| candidate_rows(c, 4, 4.0 + (c % 3) as f32, scale))
            .collect()
    };
    let b0_ids: Vec<u32> = (0..7).collect();
    let b1_ids: Vec<u32> = (5..12).collect();
    let b2_ids: Vec<u32> = (12..16).collect();
    let b0_chrom: Vec<u32> = (0..8).collect();
    let b1_chrom: Vec<u32> = (4..12).collect();
    let score = |ids: &[u32], win: &[(u32, f64)]| -> Vec<f64> {
        ids.iter()
            .map(|c| win.iter().find(|w| w.0 == *c).map_or(1.0, |w| w.1))
            .collect()
    };
    let bands = [
        pool::BandArtifacts {
            psms: String::new(),
            chromatograms: chrom_band(0, rows_of(&b0_chrom, 1.0)),
            competed: competed(0, &b0_ids, &score(&b0_ids, &[(5, 1.0), (6, 9.0)])),
        },
        pool::BandArtifacts {
            psms: String::new(),
            chromatograms: chrom_band(1, rows_of(&b1_chrom, 5.0)),
            competed: competed(1, &b1_ids, &score(&b1_ids, &[(5, 9.0), (6, 1.0)])),
        },
        pool::BandArtifacts {
            psms: String::new(),
            chromatograms: chrom_band(2, rows_of(&b2_ids, 2.0)),
            competed: competed(2, &b2_ids, &score(&b2_ids, &[])),
        },
    ];
    let pooled_chrom = quant_test_path("qb_pooled_chrom.parquet");
    let losers_path = quant_test_path("qb_overlap_losers.parquet");
    let pooled_comp = quant_test_path("qb_pooled_comp.parquet");
    let stats = pool::run(pool::PoolParams {
        bands: &bands,
        out_psms: None,
        out_chromatograms: Some(&pooled_chrom),
        out_losers: Some(&losers_path),
        out_competed: Some(&pooled_comp),
        bands_disjoint: false,
    })
    .unwrap();
    assert_eq!(stats.duplicates, 2);
    assert_eq!(stats.chromatogram_only_duplicates, 2);
    assert_eq!(stats.losers, vec![vec![5, 7], vec![4, 6], vec![]]);
    assert_eq!(stats.losers_written.as_ref().map(|w| w.rows), Some(4));
    // The pooled table holds every candidate once, from the band that won it.
    {
        let t = TableFile::open(&pooled_chrom).unwrap();
        let cid = t.u32("candidate_id").unwrap();
        let mut per: BTreeMap<u32, usize> = BTreeMap::new();
        for c in &cid {
            *per.entry(*c).or_default() += 1;
        }
        assert_eq!(per.len(), 16);
        assert!(per.values().all(|&n| n == 4), "{per:?}");
    }
    let band_paths: Vec<String> = bands.iter().map(|b| b.chromatograms.clone()).collect();
    assert_eq!(
        pool::read_losers(&losers_path, &band_paths).unwrap(),
        stats.losers
    );
    // The file names its band tables, so a list that is not those tables, in that order,
    // is refused: one left out, two swapped, or a different table in a position.
    let refused = |tables: &[String]| {
        pool::read_losers(&losers_path, tables)
            .unwrap_err()
            .to_string()
    };
    let e = refused(&band_paths[..2]);
    assert!(e.contains("but 2 were given"), "{e}");
    let e = refused(&[
        band_paths[1].clone(),
        band_paths[0].clone(),
        band_paths[2].clone(),
    ]);
    assert!(
        e.contains("band 0 is") && e.contains("qb_band0_chrom"),
        "{e}"
    );
    let e = refused(&[
        band_paths[0].clone(),
        band_paths[1].clone(),
        pooled_chrom.clone(),
    ]);
    assert!(e.contains("band 2 is"), "{e}");
    // A loser table that does not name its band tables is refused as well.
    let bare = quant_test_path("qb_bare_losers.parquet");
    write_table(
        &bare,
        vec![
            Col::U32("band".into(), vec![0]),
            Col::U32("candidate_id".into(), vec![5]),
        ],
    )
    .unwrap();
    let e = pool::read_losers(&bare, &band_paths)
        .unwrap_err()
        .to_string();
    assert!(e.contains(pool::LOSERS_BAND_TABLES_KEY), "{e}");

    let scored = quant_test_path("qb_scored.parquet");
    let n = 16usize;
    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::U32(
                "base_peptide_id".into(),
                (0..n as u32).map(|c| c / 2).collect(),
            ),
            Col::Str(
                "peptidoform".into(),
                (0..n).map(|c| format!("PEP{c}")).collect(),
            ),
            Col::I32("charge".into(), vec![2; n]),
            Col::Str(
                "label".into(),
                (0..n)
                    .map(|c| if c == 3 { "decoy" } else { "target" }.to_string())
                    .collect(),
            ),
            Col::Str(
                "protein_group".into(),
                (0..n).map(|c| format!("PG{}", c % 4)).collect(),
            ),
            Col::F64(
                "peptide_q_value".into(),
                (0..n).map(|c| if c == 13 { 0.5 } else { 0.001 }).collect(),
            ),
            Col::F64(
                "apex_rt".into(),
                (0..n).map(|c| 4.0 + (c % 3) as f64).collect(),
            ),
        ],
    )
    .unwrap();
    let band_tables = |drops: &[Vec<u32>]| -> Vec<ChromTable> {
        bands
            .iter()
            .zip(drops)
            .map(|(b, d)| ChromTable {
                path: b.chromatograms.clone(),
                drop: d.clone(),
            })
            .collect()
    };
    let quantify = |tag: &str,
                    tables: &[ChromTable],
                    bounds: bool|
     -> Result<(Vec<Vec<u8>>, serde_json::Value)> {
        let out = |n: &str| quant_test_path(&format!("qb_{tag}_{n}.parquet"));
        let (pep, prot, frag, pb) = (
            out("peptide"),
            out("protein"),
            out("fragment"),
            out("bounds"),
        );
        let cfg = QuantConfig::previous_defaults();
        run(QuantParams {
            psms_scored: &scored,
            chromatograms: tables,
            out_peptide: Some(&pep),
            out_protein: Some(&prot),
            out_fragment: Some(&frag),
            out_peak_bounds: bounds.then_some(pb.as_str()),
            out_quant_fragments: None,
            cfg: &cfg,
            config_hash: "test",
            cross_run: None,
            export_cross_run: false,
            first_pass_ids: None,
            confidence_first_pass_ids: None,
            pattern_fragments: None,
            q1: None,
        })?;
        let mut report: serde_json::Value =
            mumdia_io::json::read_json(&format!("{pep}.report.json")).unwrap();
        // The paths are this test's own; everything else must agree.
        report["params"]["chromatograms"] = json!(null);
        report["elapsed_ms"] = json!(null);
        let mut files = vec![pep, prot, frag];
        if bounds {
            files.push(pb);
        }
        let bytes = files.iter().map(|p| std::fs::read(p).unwrap()).collect();
        Ok((bytes, report))
    };
    for bounds in [false, true] {
        let (whole, whole_rep) =
            quantify("pooled", &[ChromTable::whole(&pooled_chrom)], bounds).unwrap();
        let (by_band, mut band_rep) =
            quantify("bands", &band_tables(&stats.losers), bounds).unwrap();
        assert!(
            whole == by_band,
            "the band tables changed a quant byte (bounds {bounds})"
        );
        let read_back = pool::read_losers(&losers_path, &band_paths).unwrap();
        let (from_file, _) = quantify("file", &band_tables(&read_back), bounds).unwrap();
        assert!(
            whole == from_file,
            "the persisted losers changed a quant byte"
        );
        // The report adds what each band did not contribute, and is otherwise the same.
        assert_eq!(
            band_rep["params"]["chromatogram_dropped_candidates"],
            json!([2, 2, 0])
        );
        band_rep["params"]
            .as_object_mut()
            .unwrap()
            .remove("chromatogram_dropped_candidates");
        assert_eq!(band_rep, whole_rep);
    }
    // Without the loser sets, candidates 4 to 7 have rows in two tables: refused.
    let e = quantify("nolosers", &band_tables(&[vec![], vec![], vec![]]), false)
        .unwrap_err()
        .to_string();
    assert!(e.contains("overlap_losers"), "{e}");
}

/// Chromatogram rows of candidates `ids` that reach every branch of the v2 encoder: zero
/// margins, an absent fragment, an all-zero trace, a row on a shifted axis part-way
/// through a candidate (so the axis changes and changes back), and MS1 rows on the grid.
/// `scale` makes two bands' copies of a candidate quantify differently.
fn v2_candidate_rows(ids: &[u32], scale: f32) -> Vec<ChromRow> {
    let grid: Vec<f32> = (0..16).map(|k| k as f32 * 1.5).collect();
    let mut rows = Vec::new();
    for &c in ids {
        let apex = 4.0 + (c % 4) as f32 * 1.5;
        let peak = |f: usize, axis: &[f32]| -> Vec<f32> {
            axis.iter()
                .map(|&t| scale * (f as f32 + 1.0) * (4.5 - (t - apex).abs()).max(0.0))
                .collect()
        };
        for f in 0..5usize {
            let name = format!("y{f}");
            if f == 4 && c % 3 == 0 {
                rows.push((c, name, Vec::new(), Vec::new()));
            } else if f == 2 && c % 5 == 2 {
                rows.push((c, name, grid.clone(), vec![0.0; grid.len()]));
            } else if f == 3 && c % 4 == 1 {
                let shifted: Vec<f32> = grid.iter().map(|&t| t + 0.5).collect();
                let it = peak(f, &shifted);
                rows.push((c, name, shifted, it));
            } else {
                rows.push((c, name, grid.clone(), peak(f, &grid)));
            }
        }
        for (i, nm) in ["ms1_mono", "ms1_iso1"].iter().enumerate() {
            let it = grid.iter().map(|&t| (i as f32 + 1.0) * (t + 1.0)).collect();
            rows.push((c, nm.to_string(), grid.clone(), it));
        }
    }
    rows
}

/// `v1` rewritten as a v2 table of `rg` rows per row group, next to it.
fn as_v2(v1: &str, rg: usize) -> String {
    let out = format!("{}.v2_{rg}.parquet", v1.trim_end_matches(".parquet"));
    crate::chromatograms::rewrite(v1, &out, crate::chromatograms::Layout::V2, rg).unwrap();
    out
}

/// Row-group sizes the v2 quant tests rewrite at: a seam at every row, sizes that cut
/// candidates at every offset, and one group for the whole table.
const V2_GROUP_SIZES: [usize; 8] = [1, 2, 3, 5, 7, 11, 64, 1 << 16];

#[test]
fn a_v2_chromatogram_table_builds_the_v1_store_and_quantities_at_every_group_size() {
    // One table of 24 candidates, 7 rows each, accepted in part so that the row-group
    // plan prunes. At every row-group size in
    // `V2_GROUP_SIZES` the v2 rewrite must build the SAME store as the v1 table, axis
    // ids included (`StoreSnapshot`), under the single pass, the row-group plan at one
    // and four readers and `keep_all`, and must write the same
    // quant tables byte for byte, peak bounds included.
    let ids: Vec<u32> = (0..24).collect();
    let v1 = quant_test_path("v2q_v1.parquet");
    write_chrom_rows(&v1, &v2_candidate_rows(&ids, 1.0), 1 << 16);
    let accepted: Vec<u32> = ids.iter().copied().filter(|c| c % 3 != 1).collect();
    let scored = scored_fixture("v2q_scored.parquet", &accepted);
    let quantify = |chrom: &str, tag: &str| -> Vec<Vec<u8>> {
        let out = |n: &str| quant_test_path(&format!("v2q_{tag}_{n}.parquet"));
        let (pep, prot, frag, pb) = (
            out("peptide"),
            out("protein"),
            out("fragment"),
            out("bounds"),
        );
        run(QuantParams {
            psms_scored: &scored,
            chromatograms: &[ChromTable::whole(chrom)],
            out_peptide: Some(&pep),
            out_protein: Some(&prot),
            out_fragment: Some(&frag),
            out_peak_bounds: Some(&pb),
            out_quant_fragments: None,
            cfg: &QuantConfig::previous_defaults(),
            config_hash: "test",
            cross_run: None,
            export_cross_run: false,
            first_pass_ids: None,
            confidence_first_pass_ids: None,
            pattern_fragments: None,
            q1: None,
        })
        .unwrap();
        [pep, prot, frag, pb]
            .iter()
            .map(|p| std::fs::read(p).unwrap())
            .collect()
    };
    let want_files = quantify(&v1, "v1");
    let wanted = CidSet::from_ids(&accepted);
    let stores = |path: &str| -> Vec<StoreSnapshot> {
        let mut out = Vec::new();
        for keep_all in [false, true] {
            for threads in [1, 4] {
                let ch = TableFile::open(path).unwrap();
                let store = load_chromatograms(
                    &ch,
                    true,
                    false,
                    false,
                    keep_all,
                    &wanted,
                    &CidSet::empty(),
                    path,
                    threads,
                )
                .unwrap();
                out.push(snapshot(&store));
            }
        }
        out
    };
    let want_stores = stores(&v1);
    assert!(want_stores[0].rows.len() > 50);
    for rg in V2_GROUP_SIZES {
        let v2 = as_v2(&v1, rg);
        assert_eq!(
            stores(&v2),
            want_stores,
            "{rg} rows per group: the v2 store differs from the v1 store"
        );
        assert!(
            quantify(&v2, &format!("v2_{rg}")) == want_files,
            "{rg} rows per group: a quant table differs from the v1 run's"
        );
    }
}

#[test]
fn the_row_selection_reads_the_kept_rows_of_both_layouts_across_pages_and_groups() {
    // 900 candidates x 5 fragments of 512-point traces in row groups of 2,998 rows, so
    // every list column holds several data pages per group and candidates straddle
    // group seams. Every 7th candidate is accepted, so the selection skips whole pages
    // and the rows between kept candidates. In v2 the second and later rows of a
    // candidate in a group carry no axis, so a kept candidate whose rows continue into
    // the next group must find its axis there, after skipped rows. Every intensity is
    // distinct, so the writer cannot dictionary-encode a chunk into one page.
    let grid: Vec<f32> = (0..512).map(|k| k as f32 * 0.25).collect();
    let mut rows: Vec<ChromRow> = Vec::new();
    for c in 0..900u32 {
        for f in 0..5usize {
            let row = (c as usize * 5 + f) * 512;
            let it = (0..512).map(|k| (row + k + 1) as f32).collect();
            rows.push((c, format!("y{f}"), grid.clone(), it));
        }
    }
    let v1 = quant_test_path("rowsel_v1.parquet");
    write_chrom_rows(&v1, &rows, 2998);
    let v2 = as_v2(&v1, 2998);
    let accepted: Vec<u32> = (0..900).filter(|c| c % 7 == 4).collect();
    let wanted = CidSet::from_ids(&accepted);
    let mut stores = Vec::new();
    for path in [&v1, &v2] {
        let plain = TableFile::open(path).unwrap();
        let ch = plain.with_offset_index().unwrap();
        let meta = parquet::arrow::arrow_reader::ArrowReaderMetadata::load(
            &std::fs::File::open(path).unwrap(),
            parquet::arrow::arrow_reader::ArrowReaderOptions::new()
                .with_offset_index_policy(parquet::file::metadata::PageIndexPolicy::Optional),
        )
        .unwrap();
        let pages = mumdia_io::table::offset_index_table(meta.metadata()).unwrap();
        // The v1 traces are whole, so their chunks split into pages; v2 trims them.
        assert!(
            path != &v1
                || pages
                    .iter()
                    .any(|g| g.iter().any(|c| c.page_locations().len() > 2)),
            "the fixture must put several pages in a column chunk"
        );
        let read = ChromRead {
            cols: &CHROM_COLS,
            has_pred: true,
            has_mz: false,
            has_frag_mz: false,
            keep_all: false,
            wanted: &wanted,
            drop: &CidSet::empty(),
            path,
        };
        let runs = read.kept_runs(&ch).unwrap().expect("rows are skipped");
        assert!(runs.iter().filter(|r| !r.1).count() > 10);
        // Whole file, and group by group: the selected read is the full read.
        let reference = one_pass(&plain, &wanted, path);
        assert_eq!(snapshot(&read.one_pass(&ch).unwrap()), snapshot(&reference));
        assert_eq!(
            snapshot(&read.one_pass(&plain).unwrap()),
            snapshot(&reference)
        );
        let mut by_group = ChromStore::new();
        for g in ch.row_group_parts().unwrap() {
            by_group.append(read.one_pass(&g).unwrap()).unwrap();
        }
        assert_eq!(snapshot(&by_group), snapshot(&reference));
        for threads in [1, 4] {
            let planned = load_chromatograms(
                &plain,
                true,
                false,
                false,
                false,
                &wanted,
                &CidSet::empty(),
                path,
                threads,
            )
            .unwrap();
            assert_eq!(snapshot(&planned), snapshot(&reference));
        }
        // A kept candidate does straddle a seam: candidate 599 owns rows 2995..3000.
        assert!(accepted.contains(&599));
        stores.push(snapshot(&reference));
        assert_eq!(reference.nrows(), accepted.len() * 5);
    }
    assert_eq!(stores[0], stores[1], "v2 must read as v1");
}

#[test]
fn v2_band_tables_pool_and_quantify_to_the_v1_bytes() {
    // A grouped run under v2. Three bands, two of them overlapping on candidates 4 to 7
    // with differently scaled copies, as in `quant_from_the_band_tables_writes_the_pooled
    // _runs_bytes`. The pool splices the clean row groups and decodes, filters and
    // re-encodes the ones that hold a loser; quant then reads the pooled table, and the
    // band tables with the losers. At every row-group size, every output must be the v1
    // bands' output byte for byte, and the pooled table must read back as the v1 pooled
    // table's rows.
    use crate::stages::pool;
    let b_chrom: [Vec<u32>; 3] = [(0..8).collect(), (4..12).collect(), (12..16).collect()];
    let scales = [1.0f32, 5.0, 2.0];
    let b_ids: [Vec<u32>; 3] = [(0..7).collect(), (5..12).collect(), (12..16).collect()];
    let wins: [Vec<(u32, f64)>; 3] = [vec![(5, 1.0), (6, 9.0)], vec![(5, 9.0), (6, 1.0)], vec![]];
    let competed: Vec<String> = (0..3)
        .map(|b| {
            let path = quant_test_path(&format!("v2qb_band{b}_comp.parquet"));
            let score: Vec<f64> = b_ids[b]
                .iter()
                .map(|c| wins[b].iter().find(|w| w.0 == *c).map_or(1.0, |w| w.1))
                .collect();
            write_table(
                &path,
                vec![
                    Col::U32("candidate_id".into(), b_ids[b].clone()),
                    Col::F64("prelim_score".into(), score),
                ],
            )
            .unwrap();
            path
        })
        .collect();
    let v1_bands: Vec<String> = (0..3)
        .map(|b| {
            let path = quant_test_path(&format!("v2qb_band{b}_chrom.parquet"));
            write_chrom_rows(&path, &v2_candidate_rows(&b_chrom[b], scales[b]), 7);
            path
        })
        .collect();
    let scored = scored_fixture("v2qb_scored.parquet", &(0..16).collect::<Vec<u32>>());
    let run_arm = |tag: &str, chrom: &[String]| -> (Vec<Vec<u8>>, String) {
        let bands: Vec<pool::BandArtifacts> = (0..3)
            .map(|b| pool::BandArtifacts {
                psms: String::new(),
                chromatograms: chrom[b].clone(),
                competed: competed[b].clone(),
            })
            .collect();
        let pooled = quant_test_path(&format!("v2qb_{tag}_pooled_chrom.parquet"));
        let losers = quant_test_path(&format!("v2qb_{tag}_losers.parquet"));
        let comp = quant_test_path(&format!("v2qb_{tag}_pooled_comp.parquet"));
        let stats = pool::run(pool::PoolParams {
            bands: &bands,
            out_psms: None,
            out_chromatograms: Some(&pooled),
            out_losers: Some(&losers),
            out_competed: Some(&comp),
            bands_disjoint: false,
        })
        .unwrap();
        assert_eq!(stats.losers, vec![vec![5, 7], vec![4, 6], vec![]]);
        let mut files = Vec::new();
        let tables: Vec<ChromTable> = chrom
            .iter()
            .zip(&stats.losers)
            .map(|(p, d)| ChromTable {
                path: p.clone(),
                drop: d.clone(),
            })
            .collect();
        for (arm, t) in [
            ("pooled", vec![ChromTable::whole(&pooled)]),
            ("bands", tables),
        ] {
            let out = |n: &str| quant_test_path(&format!("v2qb_{tag}_{arm}_{n}.parquet"));
            let (pep, prot, frag) = (out("peptide"), out("protein"), out("fragment"));
            run(QuantParams {
                psms_scored: &scored,
                chromatograms: &t,
                out_peptide: Some(&pep),
                out_protein: Some(&prot),
                out_fragment: Some(&frag),
                out_peak_bounds: None,
                out_quant_fragments: None,
                cfg: &QuantConfig::previous_defaults(),
                config_hash: "test",
                cross_run: None,
                export_cross_run: false,
                first_pass_ids: None,
                confidence_first_pass_ids: None,
                pattern_fragments: None,
                q1: None,
            })
            .unwrap();
            files.extend([pep, prot, frag].iter().map(|p| std::fs::read(p).unwrap()));
        }
        (files, pooled)
    };
    let (want, v1_pooled) = run_arm("v1", &v1_bands);
    let dense = |path: &str| -> Vec<(u32, String, Vec<u32>, Vec<u32>)> {
        let mut out = Vec::new();
        let tf = TableFile::open(path).unwrap();
        crate::chromatograms::for_each_row(&tf, |r| {
            out.push((
                r.cid,
                r.name.to_string(),
                r.rt.iter().map(|v| v.to_bits()).collect(),
                r.intensity.iter().map(|v| v.to_bits()).collect(),
            ));
            Ok(())
        })
        .unwrap();
        out
    };
    let want_pooled = dense(&v1_pooled);
    for rg in V2_GROUP_SIZES {
        let v2_bands: Vec<String> = v1_bands.iter().map(|p| as_v2(p, rg)).collect();
        let (got, v2_pooled) = run_arm(&format!("v2_{rg}"), &v2_bands);
        assert!(
            got == want,
            "{rg} rows per group: a quant table differs from v1's"
        );
        let t = TableFile::open(&v2_pooled).unwrap();
        assert_eq!(
            crate::chromatograms::Layout::of(&t).unwrap(),
            crate::chromatograms::Layout::V2
        );
        // Every row group of the pooled table decodes on its own, the re-encoded ones
        // included, and together they are the v1 pooled rows.
        let mut first = 0usize;
        let mut rows = Vec::new();
        for n in t.row_group_rows() {
            crate::chromatograms::for_each_row(&t.span(first, n).unwrap(), |r| {
                rows.push((
                    r.cid,
                    r.name.to_string(),
                    r.rt.iter().map(|v| v.to_bits()).collect(),
                    r.intensity.iter().map(|v| v.to_bits()).collect(),
                ));
                Ok(())
            })
            .unwrap();
            first += n;
        }
        assert_eq!(rows, want_pooled, "{rg} rows per group: the pooled rows");
    }
    // A v1 band cannot be spliced into a v2 pool.
    let mixed = [
        as_v2(&v1_bands[0], 7),
        v1_bands[1].clone(),
        v1_bands[2].clone(),
    ];
    let bands: Vec<pool::BandArtifacts> = (0..3)
        .map(|b| pool::BandArtifacts {
            psms: String::new(),
            chromatograms: mixed[b].clone(),
            competed: competed[b].clone(),
        })
        .collect();
    let e = pool::run(pool::PoolParams {
        bands: &bands,
        out_psms: None,
        out_chromatograms: Some(&quant_test_path("v2qb_mixed_pooled.parquet")),
        out_losers: None,
        out_competed: Some(&quant_test_path("v2qb_mixed_comp.parquet")),
        bands_disjoint: false,
    })
    .unwrap_err();
    assert!(format!("{e:#}").contains("chromatogram_schema"), "{e:#}");
}

#[test]
fn a_row_group_outside_the_accepted_ids_is_never_opened() {
    // 8 candidates x 2 fragments in row groups of 4, so each group holds exactly two
    // candidates. Accepting only candidate 0 leaves one group to read.
    let path = chrom_fixture("prune.parquet", 8, 2, 4);
    let ch = TableFile::open(&path).unwrap();
    let stats = ch.row_group_stats("candidate_id").unwrap();
    assert_eq!(stats.len(), 4);

    let wanted = CidSet::from_ids(&[0]);
    let (spans, _) = chrom_spans(&ch, false, &wanted, 4, &path).expect("pruning must plan spans");
    assert_eq!(spans.len(), 1, "only the first group can hold candidate 0");

    // Pruning is a read plan, not a filter: the store is what the full read would
    // have produced.
    let pruned = load_chromatograms(
        &ch,
        true,
        false,
        false,
        false,
        &wanted,
        &CidSet::empty(),
        &path,
        4,
    )
    .unwrap();
    let full = one_pass(&ch, &wanted, &path);
    assert_eq!(snapshot(&pruned), snapshot(&full));
    assert_eq!(pruned.nrows(), 2);

    // `keep_all` (`--out-peak-bounds`) wants every candidate, so nothing is skipped.
    // The thread count is passed in rather than read from the rayon pool, so this says
    // the same thing on a 64-core host and on a 1-vCPU runner.
    let (all_spans, _) = chrom_spans(&ch, true, &wanted, 4, &path)
        .expect("a multi-group file plans spans for 4 threads");
    assert_eq!(all_spans.len(), 4);
    // One thread and nothing pruned is the single pass plus a copy per span, so the
    // plan declines rather than paying for it.
    assert!(chrom_spans(&ch, true, &wanted, 1, &path).is_none());

    // An accepted set disjoint from the file prunes every group. That must not turn
    // into a full read of an 802 MB table to produce an empty store: one group is read,
    // which is what validates the projection and the column types, and the per-row
    // rt/intensity guard runs only on kept rows, so it was never going to fire here.
    let none = CidSet::from_ids(&[10_000]);
    let (probe, _) = chrom_spans(&ch, false, &none, 4, &path)
        .expect("an empty accepted set still validates the table");
    assert_eq!(
        probe.len(),
        1,
        "one group, not four, and not the whole file"
    );
    assert_eq!(probe[0].nrows, 4);
    let empty = load_chromatograms(
        &ch,
        true,
        false,
        false,
        false,
        &none,
        &CidSet::empty(),
        &path,
        4,
    )
    .unwrap();
    assert_eq!(snapshot(&empty), snapshot(&one_pass(&ch, &none, &path)));
    assert_eq!(empty.nrows(), 0);
    // And the projection is still checked: a multi-group table missing `rt` fails even
    // though every one of its groups is pruned.
    let bad = quant_test_path("prune_noshape.parquet");
    let mut w = mumdia_io::table::TableWriter::new(&bad).with_row_group_rows(4);
    w.write_cols(vec![
        Col::U32("candidate_id".into(), (0..8u32).collect::<Vec<u32>>()),
        Col::Str("frag_name".into(), vec!["y1".to_string(); 8]),
    ])
    .unwrap();
    w.close().unwrap();
    let bt = TableFile::open(&bad).unwrap();
    assert_eq!(bt.row_group_stats("candidate_id").unwrap().len(), 2);
    assert!(load_chromatograms(
        &bt,
        false,
        false,
        false,
        false,
        &none,
        &CidSet::empty(),
        &bad,
        4
    )
    .is_err());
}

#[test]
fn a_candidate_split_across_row_groups_quantifies_identically() {
    // The same scored table against two chromatogram artifacts that differ only in
    // parquet row-group size, one of which puts every fragment of a candidate in its
    // own row group. The artifacts carry 8 candidates and the scored table accepts 6,
    // so the split artifact's last groups are PRUNED: the row-group plan is then taken
    // whatever the rayon pool width is, and this says the same thing on a 1-vCPU runner
    // as on a 64-core host. The comparison is of the written FILES, byte for byte.
    let scored = quant_test_path("split_scored.parquet");
    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1, 2, 3, 4, 5]),
            Col::U32("base_peptide_id".into(), (0..6).collect::<Vec<u32>>()),
            Col::Str(
                "peptidoform".into(),
                (0..6).map(|i| format!("PEP{i}")).collect::<Vec<String>>(),
            ),
            Col::I32("charge".into(), vec![2; 6]),
            Col::Str("label".into(), vec!["target".into(); 6]),
            Col::Str("protein_group".into(), vec!["PG".into(); 6]),
            Col::F64("peptide_q_value".into(), vec![0.0; 6]),
            Col::F64("apex_rt".into(), vec![4.0; 6]),
        ],
    )
    .unwrap();

    let quantify = |chrom: &str, tag: &str| -> Vec<Vec<u8>> {
        let peptide = quant_test_path(&format!("{tag}_peptide.parquet"));
        let protein = quant_test_path(&format!("{tag}_protein.parquet"));
        let fragment = quant_test_path(&format!("{tag}_fragment.parquet"));
        let cfg = QuantConfig::previous_defaults();
        run(QuantParams {
            psms_scored: &scored,
            chromatograms: &[ChromTable::whole(chrom)],
            out_peptide: Some(&peptide),
            out_protein: Some(&protein),
            out_fragment: Some(&fragment),
            out_peak_bounds: None,
            out_quant_fragments: None,
            cfg: &cfg,
            config_hash: "test",
            cross_run: None,
            export_cross_run: false,
            first_pass_ids: None,
            confidence_first_pass_ids: None,
            pattern_fragments: None,
            q1: None,
        })
        .unwrap();
        // The quantities as well, so a failure says which column moved rather than
        // only that two files differ.
        let pq = Table::read(&peptide).unwrap();
        assert_eq!(pq.opt_f64("quantity").unwrap().len(), 6);
        [&peptide, &protein, &fragment]
            .iter()
            .map(|p| std::fs::read(p).unwrap())
            .collect()
    };

    let one_group = chrom_fixture("one_group.parquet", 8, 4, 1_000);
    let per_row = chrom_fixture("per_row.parquet", 8, 4, 1);
    assert_eq!(
        TableFile::open(&per_row)
            .unwrap()
            .row_group_stats("candidate_id")
            .unwrap()
            .len(),
        32,
        "every row its own group, so every candidate straddles three seams"
    );
    assert_eq!(
        TableFile::open(&one_group)
            .unwrap()
            .row_group_stats("candidate_id")
            .unwrap()
            .len(),
        1,
        "and the reference artifact is the single pass"
    );
    assert_eq!(quantify(&one_group, "whole"), quantify(&per_row, "split"));
}

/// Single pass against the row-group plan, IN THE SHIPPED REGIME.
///
/// The row-group size is the benchmark's main parameter and the earlier fixture had it
/// wrong: 8,192-row groups plan `524288/8192 = 64` readers, clamped to the pool, so
/// every span landed in ONE `spans.chunks(readers)` chunk with no merge barrier at all.
/// Extract writes 65,536-row groups (`CHROM_ROW_GROUP_ROWS`), which plan 8 readers and
/// therefore one serial `append` barrier per 8 groups. This fixture uses the shipped
/// size and enough groups for several chunks.
///
/// Both arms read the same file and build their own store, and the arms run twice in
/// each order, because the first read warms the page cache for whichever runs second.
/// A second pair keeps only 5.6% of the rows, the fraction a real run keeps, since the
/// accepted-candidate filter decides how much of each decoded group is copied into the
/// span store. Run with
/// `cargo test -p mumdia --release -- --ignored --nocapture chromatogram_read_arms`.
///
/// Still 8-point traces on a page-cached file, against 55.5 values per row and 802 MB
/// of snappy on the artifact: take the ratio, not the milliseconds.
#[test]
#[ignore = "microbenchmark"]
fn chromatogram_read_arms() {
    // 16 groups of 65,536 rows: 2 chunks at the 8 readers this plans.
    let path = chrom_fixture("bench.parquet", 262_144, 4, 1 << 16);
    let ch = TableFile::open(&path).unwrap();
    let threads = rayon::current_num_threads();
    let groups = ch.row_group_stats("candidate_id").unwrap().len();
    let all = CidSet::from_ids(&(0..262_144u32).collect::<Vec<u32>>());
    // Every 18th candidate, which is the 5.6% a real run keeps.
    let some = CidSet::from_ids(&(0..262_144u32).step_by(18).collect::<Vec<u32>>());

    for (label, wanted) in [("all rows", &all), ("5.6% of rows", &some)] {
        let mut serial_ms = Vec::new();
        let mut planned_ms = Vec::new();
        let mut rows = 0usize;
        for round in 0..2 {
            // Swapped, so neither arm is always the one that finds the file cold.
            let mut run_serial = || {
                let t = Instant::now();
                let s = one_pass(&ch, wanted, &path);
                serial_ms.push(t.elapsed().as_secs_f64() * 1e3);
                s
            };
            let mut run_planned = || {
                let t = Instant::now();
                let s = load_chromatograms(
                    &ch,
                    true,
                    false,
                    false,
                    false,
                    wanted,
                    &CidSet::empty(),
                    &path,
                    threads,
                )
                .unwrap();
                planned_ms.push(t.elapsed().as_secs_f64() * 1e3);
                s
            };
            let (a, b) = if round == 0 {
                let a = run_serial();
                let b = run_planned();
                (a, b)
            } else {
                let b = run_planned();
                let a = run_serial();
                (a, b)
            };
            assert_eq!(snapshot(&a), snapshot(&b));
            rows = a.nrows();
        }
        println!(
            "{label}: stored {rows} of {} rows, {groups} groups of 65536, {threads} threads \
                 | one pass {serial_ms:?} ms | row-group plan {planned_ms:?} ms",
            ch.nrows,
        );
    }
}

/// The accepted-candidate probe, at the shape it runs at on the six-run HYE artifact:
/// 53,863 accepted ids out of a 10.9M-precursor library, probed once per chromatogram
/// row, 14,306,517 times.
///
/// Each arm builds its own set inside its own timer, because the build is part of what
/// the stage pays: the bitset is 1.4 MB of zeroing that the hash set does not do, and
/// the comparison is only honest if it carries that. Run with
/// `cargo test -p mumdia --release -- --ignored --nocapture accepted_candidate_probe_arms`.
///
/// Measured on an i9-13900KS: HashSet 160.0-160.6 ms, bitset 10.5-10.9 ms. The probe
/// order below is scattered over the library, which is the bitset's WORST case (one
/// cache line per probe over 1.4 MB); the real table is grouped by candidate and
/// ascending, so the stage sees at least this much.
#[test]
#[ignore = "microbenchmark"]
fn accepted_candidate_probe_arms() {
    let n_lib = 10_900_000u32;
    let ids: Vec<u32> = (0..53_863u32)
        .map(|i| i.wrapping_mul(202) % n_lib)
        .collect();
    // Scattered over the library rather than grouped by candidate, so neither arm gets
    // the run locality the real table has, and the misses dominate as they do in the
    // stage (94% of rows belong to a candidate quant does not keep).
    let probes: Vec<u32> = (0..14_306_517u64)
        .map(|k| ((k * 1_000_003) % u64::from(n_lib)) as u32)
        .collect();

    let t = Instant::now();
    let hashed: std::collections::HashSet<u32> = ids.iter().copied().collect();
    let mut hits_hashed = 0usize;
    for &c in &probes {
        hits_hashed += usize::from(hashed.contains(&c));
    }
    let hash_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let bits = CidSet::from_ids(&ids);
    let mut hits_bits = 0usize;
    for &c in &probes {
        hits_bits += usize::from(bits.contains(c));
    }
    let bits_ms = t.elapsed().as_secs_f64() * 1e3;

    assert_eq!(
        hits_hashed, hits_bits,
        "the two sets must agree on every probe"
    );
    println!(
        "{} probes, {} accepted of {n_lib} | HashSet {hash_ms:.1} ms | bitset {bits_ms:.1} ms \
             | {hits_bits} hits",
        probes.len(),
        ids.len(),
    );
}

#[test]
fn trimmed_chrom_store_matches_dense_across_margins_negative_zero_and_nan() {
    use crate::chromatograms::{Encoder, Layout, Optional, Rows};

    let rt: Vec<f32> = (0..10).map(|i| i as f32).collect();
    let cases: Vec<Vec<f32>> = vec![
        vec![0.0; 10],
        vec![0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![-0.0, 0.0, 3.0, 7.0, 0.0, -0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, f32::NAN, 0.0, 4.0, 2.0, f32::NAN, 0.0, 0.0, 0.0, 0.0],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    ];
    let dense_zero_counts = |it: &[f32], lo: usize, hi: usize, flank: usize| -> (u16, u16) {
        let left = &it[lo.saturating_sub(flank)..lo];
        let right = &it[hi..(hi + flank).min(it.len())];
        let (mut z, mut n) = (0u16, 0u16);
        for &x in left.iter().chain(right) {
            if x.is_finite() {
                n = n.saturating_add(1);
                if x == 0.0 {
                    z = z.saturating_add(1);
                }
            }
        }
        (z, n)
    };
    let dense_flank_mean = |it: &[f32], lo: usize, hi: usize, flank: usize| -> f64 {
        let left = &it[lo.saturating_sub(flank)..lo];
        let right = &it[hi..(hi + flank).min(it.len())];
        let n = left.len() + right.len();
        if n == 0 {
            f64::NAN
        } else {
            left.iter().chain(right).map(|&x| x as f64).sum::<f64>() / n as f64
        }
    };
    let dense_flank_base = |it: &[f32], lo: usize, hi: usize, flank: usize, q: f64| -> f32 {
        let mut v: Vec<f32> = Vec::new();
        v.extend_from_slice(&it[lo.saturating_sub(flank)..lo]);
        let fh = (hi + flank).min(it.len());
        if hi < fh {
            v.extend_from_slice(&it[hi..fh]);
        }
        v.retain(|x| x.is_finite());
        if v.is_empty() {
            return 0.0;
        }
        let last = v.len() - 1;
        let pos = (last as f64 * q.clamp(0.0, 1.0)).round() as usize;
        *v.select_nth_unstable_by(pos.min(last), |a, b| a.total_cmp(b))
            .1
    };
    let dense_trap = |r: &[f32], it: &[f32], lo: f64, hi: f64, env: bool| -> f64 {
        let a = r.partition_point(|&x| (x as f64) < lo);
        let b = a + r[a..].partition_point(|&x| (x as f64) <= hi);
        if a == b {
            return 0.0;
        }
        if !env {
            return trapezoid(&r[a..b], &it[a..b]);
        }
        let mut wi = it[a..b].to_vec();
        center_envelope_1d(&mut wi);
        trapezoid(&r[a..b], &wi)
    };

    for dense in &cases {
        let tr = TrimmedTrace::from_dense(dense);
        assert_eq!(
            tr.to_dense()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            dense.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        for (i, &val) in dense.iter().enumerate() {
            assert_eq!(tr.at(i).to_bits(), val.to_bits());
            assert_eq!(tr.get(i).unwrap().to_bits(), val.to_bits());
        }
        assert_eq!(tr.get(dense.len()), None);
        for lo in 0..dense.len() {
            for hi in lo..=dense.len() {
                let mut w_got = Vec::new();
                tr.copy_range_into(lo, hi, &mut w_got);
                assert_eq!(
                    w_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    dense[lo..hi]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                let sub = tr.slice(lo, hi);
                assert_eq!(
                    sub.to_dense()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    dense[lo..hi]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    trapezoid_trimmed(&rt[lo..hi], sub).to_bits(),
                    trapezoid(&rt[lo..hi], &dense[lo..hi]).to_bits()
                );
                for flank in [0usize, 2, 5] {
                    assert_eq!(
                        flank_zero_counts_trimmed(tr, lo, hi, flank),
                        dense_zero_counts(dense, lo, hi, flank)
                    );
                    assert_eq!(
                        flank_mean(tr, lo, hi, flank).to_bits(),
                        dense_flank_mean(dense, lo, hi, flank).to_bits()
                    );
                    for q in [0.0, 0.25, 0.5, 1.0] {
                        assert_eq!(
                            flank_baseline_trimmed(tr, lo, hi, flank, q).to_bits(),
                            dense_flank_base(dense, lo, hi, flank, q).to_bits()
                        );
                    }
                    let mut bw = Vec::new();
                    baseline_window(&mut bw, tr, lo, hi, Some((flank, 0.5)));
                    let b_ref = dense_flank_base(dense, lo, hi, flank, 0.5);
                    let w_ref: Vec<f32> = dense[lo..hi]
                        .iter()
                        .map(|&x| (x - b_ref).max(0.0))
                        .collect();
                    assert_eq!(
                        bw.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        w_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );
                }
            }
        }
        for &(lo, hi) in &[(0.0, 9.0), (2.0, 5.0), (6.0, 9.0), (15.0, 20.0)] {
            for env in [false, true] {
                assert_eq!(
                    trapezoid_window_trimmed(&rt, tr, lo, hi, env, true).to_bits(),
                    dense_trap(&rt, dense, lo, hi, env).to_bits()
                );
            }
        }
    }

    // peak_window bit-identical between shared-axis and merged-sample paths on trimmed traces.
    let rts = vec![rt.clone(); cases.len()];
    let row_idx: Vec<usize> = (0..cases.len()).collect();
    peak_window_both(&row_idx, &rts, &cases, 0.1, 1, Some(3.0));

    // v2 table where `ms1_0` carries the first `rt_axis` of candidate 7 matches v1 snapshot.
    let v1_path = quant_test_path("ms1_axis_v1.parquet");
    let v2_path = quant_test_path("ms1_axis_v2.parquet");
    let mut r1 = Rows::default();
    let mut r2 = Rows::default();
    let mut enc = Encoder::new(64);
    let frags: [(&str, Vec<f32>); 4] = [
        (
            "ms1_0",
            vec![0.0, 10.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        ("y1", cases[2].clone()),
        ("y2", cases[0].clone()),
        ("y3", cases[3].clone()),
    ];
    for (nm, it) in frags {
        let er = enc.encode(7, rt.clone(), it.clone()).unwrap();
        r1.cid.push(7);
        r1.name.push(nm.to_string());
        r1.frag_mz.push(400.0);
        r1.frag_obs_mz.push(400.0);
        r1.predicted_intensity.push(1.0);
        r1.rt.push(rt.clone());
        r1.intensity.push(it);

        r2.cid.push(7);
        r2.name.push(nm.to_string());
        r2.frag_mz.push(400.0);
        r2.frag_obs_mz.push(400.0);
        r2.predicted_intensity.push(1.0);
        r2.rt.push(er.rt);
        r2.intensity.push(er.intensity);
        r2.trace_offset.push(er.trace_offset);
        r2.trace_len.push(er.trace_len);
    }
    write_table(&v1_path, r1.into_cols(Layout::V1, Optional::ALL)).unwrap();
    write_table(&v2_path, r2.into_cols(Layout::V2, Optional::ALL)).unwrap();
    let wanted = CidSet::from_ids(&[7]);
    let s1 = load_chromatograms(
        &TableFile::open(&v1_path).unwrap(),
        true,
        false,
        false,
        false,
        &wanted,
        &CidSet::empty(),
        &v1_path,
        1,
    )
    .unwrap();
    let s2 = load_chromatograms(
        &TableFile::open(&v2_path).unwrap(),
        true,
        false,
        false,
        false,
        &wanted,
        &CidSet::empty(),
        &v2_path,
        1,
    )
    .unwrap();
    assert_eq!(snapshot(&s1), snapshot(&s2));
    assert_eq!(s2.nrows(), 3);
}

#[test]
fn chunked_quant_outputs_are_byte_identical_across_chunk_boundaries() {
    let n_cands = 5_600u32; // 5,600 * 12 = 67,200 rows (> WRITE_TABLE_CHUNK_ROWS = 65,536)
    let mut scored_ids: Vec<u32> = (0..n_cands).collect();
    // Add 10 scored candidates with no chromatogram rows (empty-slot edge case).
    scored_ids.extend(n_cands..n_cands + 10);
    let scored = scored_fixture("chunked_scored.parquet", &scored_ids);
    let chrom = quant_test_path("chunked_chrom.parquet");

    let n_rows = n_cands as usize * 12;
    let mut c_cid = Vec::with_capacity(n_rows);
    let mut c_name = Vec::with_capacity(n_rows);
    let mut c_rt = Vec::with_capacity(n_rows);
    let mut c_int = Vec::with_capacity(n_rows);
    let mut c_pred = Vec::with_capacity(n_rows);
    let axis = vec![4.0f32, 5.0, 6.0];
    for c in 0..n_cands {
        let zero_cand = c % 100 == 0;
        for f in 0..12usize {
            c_cid.push(c);
            c_name.push(format!("y{f}"));
            c_rt.push(axis.clone());
            let v = if zero_cand {
                0.0
            } else {
                (f + 1) as f32 * (1.0 + (c % 5) as f32)
            };
            c_int.push(vec![0.0, v, 0.0]);
            c_pred.push(1.0 / (f + 1) as f32);
        }
    }
    write_table(
        &chrom,
        vec![
            Col::U32("candidate_id".into(), c_cid),
            Col::Str("frag_name".into(), c_name),
            Col::ListF32("rt".into(), c_rt),
            Col::ListF32("intensity".into(), c_int),
            Col::F32("predicted_intensity".into(), c_pred),
        ],
    )
    .unwrap();

    for (tag, export) in [("v1", false), ("v5", true)] {
        let pep = quant_test_path(&format!("chunked_{tag}_pep.parquet"));
        let prot = quant_test_path(&format!("chunked_{tag}_prot.parquet"));
        let frag = quant_test_path(&format!("chunked_{tag}_frag.parquet"));
        let detail = quant_test_path(&format!("chunked_{tag}_detail.parquet"));
        let written = run_hashed(QuantParams {
            psms_scored: &scored,
            chromatograms: &[ChromTable::whole(&chrom)],
            out_peptide: Some(&pep),
            out_protein: Some(&prot),
            out_fragment: Some(&frag),
            out_peak_bounds: None,
            out_quant_fragments: Some(&detail),
            cfg: &QuantConfig::previous_defaults(),
            config_hash: "test",
            cross_run: None,
            export_cross_run: export,
            first_pass_ids: None,
            confidence_first_pass_ids: None,
            pattern_fragments: None,
            q1: None,
        })
        .unwrap();
        let w_pep = written.peptide.unwrap();
        let w_prot = written.protein.unwrap();
        let w_frag = written.fragment.unwrap();
        let w_det = written.quant_fragments.unwrap();
        assert_eq!(w_pep.rows, scored_ids.len() as u64);
        let expected_frag_rows = if export {
            n_cands as u64 * 12
        } else {
            (n_cands - n_cands.div_ceil(100)) as u64 * 12
        };
        assert_eq!(w_frag.rows, expected_frag_rows);
        assert!(w_frag.rows > mumdia_io::table::WRITE_TABLE_CHUNK_ROWS as u64);
        assert_eq!(w_det.rows, n_cands as u64 * 12);

        for (path, w) in [
            (&pep, &w_pep),
            (&prot, &w_prot),
            (&frag, &w_frag),
            (&detail, &w_det),
        ] {
            let disk_hash = mumdia_io::hash::blake3_file(path).unwrap();
            assert_eq!(w.content_hash, disk_hash, "{path}");
            let rep = report_of(path);
            assert_eq!(rep["content_hash"].as_str().unwrap(), disk_hash, "{path}");
        }

        // Verify exact byte identity against single-call `write_table`.
        let tf = TableFile::open(&frag).unwrap();
        let mut ref_cols = vec![
            Col::U32("candidate_id".into(), tf.u32("candidate_id").unwrap()),
            Col::Str("peptidoform".into(), tf.str("peptidoform").unwrap()),
            Col::I32("charge".into(), tf.i32("charge").unwrap()),
            Col::Str("protein_group".into(), tf.str("protein_group").unwrap()),
            Col::Str("fragment_name".into(), tf.str("fragment_name").unwrap()),
            Col::F64("quantity".into(), tf.f64("quantity").unwrap()),
        ];
        if export {
            ref_cols.push(Col::F64("apex_corr".into(), tf.f64("apex_corr").unwrap()));
            ref_cols.push(Col::F64("flank_mean".into(), tf.f64("flank_mean").unwrap()));
            for h in CROSS_RUN_HALFWIDTH_MIN..=CROSS_RUN_HALFWIDTH_MAX {
                let cn = format!("flank_mean_h{h}");
                ref_cols.push(Col::F64(cn.clone(), tf.f64(&cn).unwrap()));
            }
            ref_cols.push(Col::F64("peak_hwhm".into(), tf.f64("peak_hwhm").unwrap()));
        }
        let frag_ref = quant_test_path(&format!("chunked_{tag}_frag_ref.parquet"));
        write_table(&frag_ref, ref_cols).unwrap();
        assert_eq!(
            std::fs::read(&frag).unwrap(),
            std::fs::read(&frag_ref).unwrap(),
            "fragment_quant byte mismatch ({tag})"
        );

        let dt = TableFile::open(&detail).unwrap();
        let det_ref = quant_test_path(&format!("chunked_{tag}_det_ref.parquet"));
        write_table(
            &det_ref,
            vec![
                Col::U32("candidate_id".into(), dt.u32("candidate_id").unwrap()),
                Col::Str("fragment_name".into(), dt.str("fragment_name").unwrap()),
                Col::F64("area".into(), dt.f64("area").unwrap()),
                Col::Bool("selected".into(), dt.bool("selected").unwrap()),
                Col::F64("weight".into(), dt.f64("weight").unwrap()),
                Col::I32("rank".into(), dt.i32("rank").unwrap()),
                Col::F64("background".into(), dt.f64("background").unwrap()),
                Col::Str("rule".into(), dt.str("rule").unwrap()),
                Col::OptF64(
                    "apex_intensity".into(),
                    dt.opt_f64("apex_intensity").unwrap(),
                ),
            ],
        )
        .unwrap();
        assert_eq!(
            std::fs::read(&detail).unwrap(),
            std::fs::read(&det_ref).unwrap(),
            "quant_fragments byte mismatch ({tag})"
        );
    }
}

#[test]
fn chrom_byte_readers_ignores_unprojected_4d_im_and_scales_by_chains_in_flight() {
    use mumdia_io::table::TableWriter;

    let n_rows = 200usize;
    let rg_rows = 100usize;
    let small_path = quant_test_path("q5_small_v2.parquet");
    let big_im_path = quant_test_path("q5_big_im_v2.parquet");
    let rt_axis: Vec<f32> = (0..10).map(|k| 10.0 + k as f32).collect();
    let it_vals: Vec<f32> = (0..10).map(|k| k as f32 + 1.0).collect();
    let big_im: Vec<f32> = (0..2000).map(|k| 0.8 + k as f32 * 1e-4).collect();

    let mut w1 = TableWriter::new(&small_path).with_row_group_rows(rg_rows);
    w1.write_cols(vec![
        Col::U32("candidate_id".into(), (0..n_rows as u32).collect()),
        Col::Str("frag_name".into(), vec!["y1".to_string(); n_rows]),
        Col::F32("predicted_intensity".into(), vec![1.0; n_rows]),
        Col::ListF32("rt_axis".into(), vec![rt_axis.clone(); n_rows]),
        Col::ListF32("intensity_trimmed".into(), vec![it_vals.clone(); n_rows]),
        Col::U32("trace_offset".into(), vec![0; n_rows]),
        Col::U32("trace_len".into(), vec![10; n_rows]),
    ])
    .unwrap();
    w1.close().unwrap();

    let mut w2 = TableWriter::new(&big_im_path).with_row_group_rows(rg_rows);
    w2.write_cols(vec![
        Col::U32("candidate_id".into(), (0..n_rows as u32).collect()),
        Col::Str("frag_name".into(), vec!["y1".to_string(); n_rows]),
        Col::F32("predicted_intensity".into(), vec![1.0; n_rows]),
        Col::ListF32("rt_axis".into(), vec![rt_axis; n_rows]),
        Col::ListF32("intensity_trimmed".into(), vec![it_vals; n_rows]),
        Col::U32("trace_offset".into(), vec![0; n_rows]),
        Col::U32("trace_len".into(), vec![10; n_rows]),
        Col::ListF32("im_trimmed".into(), vec![big_im; n_rows]),
    ])
    .unwrap();
    w2.close().unwrap();

    let t1 = TableFile::open(&small_path).unwrap();
    let t2 = TableFile::open(&big_im_path).unwrap();
    assert_eq!(
        chrom_byte_readers(&t1, Layout::V2, rg_rows, 1),
        chrom_byte_readers(&t2, Layout::V2, rg_rows, 1),
        "unprojected 4D im_trimmed must not affect projected byte estimate"
    );

    // Large projected traces so the budget gives distinct reader counts for chains = 1, 4, 8.
    let wide_path = quant_test_path("q5_wide_v2.parquet");
    let wide_rt: Vec<f32> = (0..10_000).map(|k| k as f32).collect();
    let wide_it: Vec<f32> = (0..10_000).map(|k| k as f32).collect();
    let mut ww = TableWriter::new(&wide_path).with_row_group_rows(200);
    ww.write_cols(vec![
        Col::U32("candidate_id".into(), (0..400u32).collect()),
        Col::Str("frag_name".into(), vec!["y1".to_string(); 400]),
        Col::F32("predicted_intensity".into(), vec![1.0; 400]),
        Col::ListF32("rt_axis".into(), vec![wide_rt; 400]),
        Col::ListF32("intensity_trimmed".into(), vec![wide_it; 400]),
        Col::U32("trace_offset".into(), vec![0; 400]),
        Col::U32("trace_len".into(), vec![10_000; 400]),
    ])
    .unwrap();
    ww.close().unwrap();
    let tw = TableFile::open(&wide_path).unwrap();
    let r1 = chrom_byte_readers(&tw, Layout::V2, 200, 1);
    let r4 = chrom_byte_readers(&tw, Layout::V2, 200, 4);
    let r8 = chrom_byte_readers(&tw, Layout::V2, 200, 8);
    assert!(r1 > r4 && r4 >= r8 && r8 >= 1, "r1={r1}, r4={r4}, r8={r8}");
    // Pure chrom_spans_for respects `chains` without touching global atomic state.
    let wanted = CidSet::from_ids(&[0]);
    let (_, p1) = chrom_spans_for(&tw, true, &wanted, 64, 1).unwrap();
    let (_, p8) = chrom_spans_for(&tw, true, &wanted, 64, 8).unwrap();
    assert!(p1 > p8, "p1={p1}, p8={p8}");
}

#[test]
fn load_chromatograms_dense_kept_ratio_and_zero_kept_match_sparse_selection() {
    use mumdia_io::table::TableWriter;

    let n_cand = 40u32;
    let per_cand = 3usize;
    let rg_rows = 12usize;
    let axis: Vec<f32> = (0..8).map(|k| 10.0 + k as f32).collect();
    let (mut cid, mut nm, mut pr, mut rt, mut it, mut off, mut len) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    for c in 0..n_cand {
        for f in 0..per_cand {
            cid.push(c * 2);
            nm.push(format!("y{}", f + 1));
            pr.push(1.0 / (f as f32 + 1.0));
            rt.push(if f == 0 { axis.clone() } else { Vec::new() });
            it.push((0..8).map(|k| (c + k) as f32 + f as f32).collect());
            off.push(0);
            len.push(8);
        }
    }
    let v1_path = quant_test_path("q5_ratio_v1.parquet");
    let v2_path = quant_test_path("q5_ratio_v2.parquet");
    let v1_rt: Vec<Vec<f32>> = vec![axis; n_cand as usize * per_cand];
    let mut w1 = TableWriter::new(&v1_path).with_row_group_rows(rg_rows);
    w1.write_cols(vec![
        Col::U32("candidate_id".into(), cid.clone()),
        Col::Str("frag_name".into(), nm.clone()),
        Col::F32("predicted_intensity".into(), pr.clone()),
        Col::ListF32("rt".into(), v1_rt),
        Col::ListF32("intensity".into(), it.clone()),
    ])
    .unwrap();
    w1.close().unwrap();

    let mut w2 = TableWriter::new(&v2_path).with_row_group_rows(rg_rows);
    w2.write_cols(vec![
        Col::U32("candidate_id".into(), cid),
        Col::Str("frag_name".into(), nm),
        Col::F32("predicted_intensity".into(), pr),
        Col::ListF32("rt_axis".into(), rt),
        Col::ListF32("intensity_trimmed".into(), it),
        Col::U32("trace_offset".into(), off),
        Col::U32("trace_len".into(), len),
    ])
    .unwrap();
    w2.close().unwrap();

    // 0% kept (odd id 1 lies inside RG0's [0, 6] so RG0 is NOT pruned), 10%, 40%, 100%.
    let sets: [(&str, Vec<u32>); 4] = [
        ("zero", vec![1]),
        ("sparse_10pct", vec![2, 24, 46, 68]),
        (
            "dense_40pct",
            (0..n_cand).filter(|c| c % 5 < 2).map(|c| c * 2).collect(),
        ),
        ("all_100pct", (0..n_cand).map(|c| c * 2).collect()),
    ];
    for path in [&v1_path, &v2_path] {
        let ch = TableFile::open(path).unwrap();
        for (label, ids) in &sets {
            let wanted = CidSet::from_ids(ids);
            let ref_store = one_pass(&ch, &wanted, path);
            for threads in [1, 4] {
                let got = load_chromatograms(
                    &ch,
                    true,
                    false,
                    false,
                    false,
                    &wanted,
                    &CidSet::empty(),
                    path,
                    threads,
                )
                .unwrap();
                assert_eq!(
                    snapshot(&got),
                    snapshot(&ref_store),
                    "{path} {label} threads={threads}"
                );
            }
        }
    }
}

#[test]
fn chrom_store_append_bulk_axis_copy_matches_single_pass_across_seams() {
    let ax_a = [1.0f32, 2.0, 3.0];
    let ax_b = [1.0f32, 2.5, 4.0];
    let ax_c = [5.0f32, 6.0, 7.0];
    #[allow(clippy::type_complexity)]
    let rows: Vec<(u32, &str, f32, &[f32], [f32; 3], f64)> = vec![
        (1, "y1", 1.0, &ax_a, [0.0, 2.0, 0.0], 500.1),
        (1, "y2", 0.8, &ax_b, [1.0, 3.0, 1.0], 600.2),
        // Seam between row 1 and row 2: prefix_axes > 0 (candidate 1 continues with ax_a & ax_c).
        (1, "y3", 0.7, &ax_a, [2.0, 4.0, 2.0], 700.3),
        (1, "y4", 0.6, &ax_c, [0.0, 5.0, 0.0], 800.4),
        (2, "y1", 0.9, &ax_a, [1.0, 1.0, 1.0], 510.1),
        // Seam between row 4 and row 5: prefix_axes == 0 (candidate 3 starts fresh).
        (3, "y1", 0.5, &ax_b, [3.0, 2.0, 1.0], 520.2),
        (3, "y2", 0.4, &ax_c, [0.0, 0.0, 9.0], 620.3),
    ];
    let mut single = ChromStore::new();
    for &(c, nm, pr, rt, it, mz) in &rows {
        single
            .push_with_mz(c, nm, pr, None, Some(mz), rt, &it)
            .unwrap();
    }
    let mut s1 = ChromStore::new();
    for &(c, nm, pr, rt, it, mz) in &rows[..2] {
        s1.push_with_mz(c, nm, pr, None, Some(mz), rt, &it).unwrap();
    }
    let mut s2 = ChromStore::new();
    for &(c, nm, pr, rt, it, mz) in &rows[2..5] {
        s2.push_with_mz(c, nm, pr, None, Some(mz), rt, &it).unwrap();
    }
    let mut s3 = ChromStore::new();
    for &(c, nm, pr, rt, it, mz) in &rows[5..] {
        s3.push_with_mz(c, nm, pr, None, Some(mz), rt, &it).unwrap();
    }
    s1.append(s2).unwrap();
    s1.append(s3).unwrap();
    assert_eq!(snapshot(&s1), snapshot(&single));
    assert_eq!(
        s1.frag_mz.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        single
            .frag_mz
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
fn fast_fixed_apex_and_no_cnt_peak_window_are_bit_identical_to_full_peak_window() {
    #[allow(clippy::type_complexity)]
    let cases: Vec<(&str, Vec<Vec<f32>>, Vec<Vec<f32>>, Option<f64>)> = vec![
        (
            "uniform_strict_finite",
            vec![vec![1.0, 2.0, 3.0, 4.0, 5.0]; 2],
            vec![vec![0.0, 1.0, 5.0, 1.0, 0.0], vec![0.0, 2.0, 4.0, 2.0, 0.0]],
            Some(3.2),
        ),
        (
            "single_sample",
            vec![vec![7.5]],
            vec![vec![12.0]],
            Some(7.0),
        ),
        (
            "all_no_axis",
            vec![vec![], vec![]],
            vec![vec![], vec![]],
            Some(5.0),
        ),
        (
            "trailing_pos_inf",
            vec![vec![1.0, 2.0, f32::INFINITY]],
            vec![vec![1.0, 3.0, 0.0]],
            Some(2.0),
        ),
        (
            "leading_neg_zero",
            vec![vec![-0.0, 1.0, 2.0, 3.0]],
            vec![vec![1.0, 5.0, 2.0, 0.0]],
            Some(1.1),
        ),
        (
            "multi_axis",
            vec![vec![1.0, 2.0, 3.0], vec![1.5, 2.5, 3.5]],
            vec![vec![1.0, 4.0, 1.0], vec![2.0, 5.0, 2.0]],
            Some(2.0),
        ),
        (
            "nan_apex_hint",
            vec![vec![1.0, 2.0, 3.0, 4.0]],
            vec![vec![0.0, 3.0, 8.0, 1.0]],
            Some(f64::NAN),
        ),
        (
            "missing_apex_hint",
            vec![vec![1.0, 2.0, 3.0, 4.0]],
            vec![vec![0.0, 3.0, 8.0, 1.0]],
            None,
        ),
    ];
    let bits = |w: (f64, f64, f64)| (w.0.to_bits(), w.1.to_bits(), w.2.to_bits());
    let mut sc = PeakWindowScratch::default();
    for (label, rts, its, hint) in &cases {
        let mut store = ChromStore::new();
        let mut row_ids = Vec::new();
        for (k, (rt, it)) in rts.iter().zip(its).enumerate() {
            store.push(1, &format!("y{k}"), 1.0, rt, it).unwrap();
            row_ids.push(k);
        }
        let full = peak_window(&row_ids, &store, 1.0 / 6.0, 1, *hint);
        let with_sc = peak_window_with_scratch(&row_ids, &store, 1.0 / 6.0, 1, *hint, &mut sc);
        assert_eq!(bits(with_sc), bits(full), "{label}: scratch mismatch");
        if let Some((_, _, fast_apex, fh)) = fast_fixed_apex(&row_ids, &store, *hint) {
            assert_eq!(
                fast_apex.to_bits(),
                full.2.to_bits(),
                "{label}: fast_fixed_apex mismatch"
            );
            if let Some((a, ai)) = fh {
                assert_eq!(store.axis(a)[ai] as f64, fast_apex, "{label}: hint index");
            }
        }
    }

    // End-to-end fixed_scan_only with `out_peak_bounds = Some(...)` vs `fixed_window_s > 0`.
    let scored = quant_test_path("q6_e2e_scored.parquet");
    let chrom = quant_test_path("q6_e2e_chrom.parquet");
    let ax: Vec<f32> = (0..11).map(|k| 10.0 + k as f32).collect();
    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), vec![1, 2]),
            Col::U32("base_peptide_id".into(), vec![1, 2]),
            Col::Str("peptidoform".into(), vec!["P1".into(), "P2".into()]),
            Col::I32("charge".into(), vec![2, 2]),
            Col::Str("label".into(), vec!["target".into(); 2]),
            Col::Str("protein_group".into(), vec!["PG".into(); 2]),
            Col::F64("peptide_q_value".into(), vec![0.0, 0.0]),
            Col::F64("apex_rt".into(), vec![15.2, f64::NAN]),
        ],
    )
    .unwrap();
    write_table(
        &chrom,
        vec![
            Col::U32("candidate_id".into(), vec![1, 1, 2, 2]),
            Col::Str(
                "frag_name".into(),
                vec!["y1".into(), "y2".into(), "y1".into(), "y2".into()],
            ),
            Col::F32("predicted_intensity".into(), vec![1.0, 0.5, 1.0, 0.5]),
            Col::ListF32("rt".into(), vec![ax; 4]),
            Col::ListF32(
                "intensity".into(),
                vec![
                    vec![0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 8.0, 4.0, 2.0, 1.0, 0.0],
                    vec![0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.0],
                    vec![0.0, 0.0, 1.0, 5.0, 12.0, 6.0, 2.0, 0.0, 0.0, 0.0, 0.0],
                    vec![0.0, 0.0, 2.0, 4.0, 10.0, 5.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                ],
            ),
        ],
    )
    .unwrap();
    let cfg_scan = QuantConfig {
        bound_peak: true,
        fixed_scan_halfwidth: 2,
        fixed_window_s: 0.0,
        ..QuantConfig::previous_defaults()
    };
    let cfg_wide_s = QuantConfig {
        bound_peak: true,
        fixed_scan_halfwidth: 2,
        fixed_window_s: 2.0,
        ..QuantConfig::previous_defaults()
    };
    let p_a = quant_test_path("q6_scan_pep.parquet");
    let b_a = quant_test_path("q6_scan_bounds.parquet");
    let p_b = quant_test_path("q6_wides_pep.parquet");
    let b_b = quant_test_path("q6_wides_bounds.parquet");
    run(QuantParams {
        psms_scored: &scored,
        chromatograms: &[ChromTable::whole(&chrom)],
        out_peptide: Some(&p_a),
        out_protein: Some(&quant_test_path("q6_scan_prot.parquet")),
        out_fragment: None,
        out_peak_bounds: Some(&b_a),
        out_quant_fragments: None,
        cfg: &cfg_scan,
        config_hash: "test",
        cross_run: None,
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();
    run(QuantParams {
        psms_scored: &scored,
        chromatograms: &[ChromTable::whole(&chrom)],
        out_peptide: Some(&p_b),
        out_protein: Some(&quant_test_path("q6_wides_prot.parquet")),
        out_fragment: None,
        out_peak_bounds: Some(&b_b),
        out_quant_fragments: None,
        cfg: &cfg_wide_s,
        config_hash: "test",
        cross_run: None,
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap();
    assert_eq!(std::fs::read(&p_a).unwrap(), std::fs::read(&p_b).unwrap());
    assert_eq!(std::fs::read(&b_a).unwrap(), std::fs::read(&b_b).unwrap());
}

#[test]
fn window_correlations_scratch_and_peak_hwhm_match_reference_bit_for_bit() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut sc = CorrScratch::default();
    for case in 0..256usize {
        let nf = (next_u64() as usize % 8) + 1;
        let mut windows: Vec<Option<Vec<f32>>> = Vec::with_capacity(nf);
        sc.clear();
        for f in 0..nf {
            let mode = next_u64() % 10;
            if mode == 0 {
                windows.push(None);
                sc.push_none();
            } else {
                let len = (next_u64() as usize % 9) + 1;
                let w: Vec<f32> = if mode == 1 {
                    vec![3.5; len]
                } else if mode == 2 && f == 0 {
                    vec![f32::NAN; len]
                } else {
                    (0..len)
                        .map(|_| (next_u64() % 1000) as f32 * 0.25)
                        .collect()
                };
                sc.push_some(&w);
                windows.push(Some(w));
            }
        }
        let ref_corr = window_correlations(&windows);
        let mut got_corr = vec![0.0f64; nf];
        window_correlations_into(&mut sc, &mut got_corr);
        assert_eq!(
            got_corr.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_corr.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "case {case}"
        );

        let mut s = [0.0f64; 2 * CROSS_RUN_HALFWIDTH_MAX + 1];
        for v in &mut s {
            *v = (next_u64() % 500) as f64;
        }
        s[CROSS_RUN_HALFWIDTH_MAX] = (next_u64() % 500 + 1) as f64;
        let got_h = peak_hwhm(&s);
        let half = s[CROSS_RUN_HALFWIDTH_MAX] / 2.0;
        let side = |m: &[f64]| -> f64 {
            match m.iter().position(|&v| v < half) {
                None => m.len() as f64,
                Some(k) => {
                    let kk = k.clamp(1, m.len() - 1);
                    let (y0, y1) = (m[kk - 1], m[kk]);
                    let frac = if y0 > y1 {
                        (y0 - half) / (y0 - y1).max(1e-12)
                    } else {
                        0.0
                    };
                    k as f64 - 1.0 + frac
                }
            }
        };
        let right_ref: Vec<f64> = s[CROSS_RUN_HALFWIDTH_MAX..].to_vec();
        let left_ref: Vec<f64> = s[..=CROSS_RUN_HALFWIDTH_MAX]
            .iter()
            .rev()
            .copied()
            .collect();
        let ref_h = (side(&right_ref) + side(&left_ref)) / 2.0;
        assert_eq!(got_h.to_bits(), ref_h.to_bits(), "hwhm case {case}");
    }
}

#[test]
fn psms_scored_streamed_filter_and_selected_identity_preserve_nulls_and_rejected_apex() {
    use mumdia_io::table::TableWriter;

    let n = 40usize;
    let scored_sparse = quant_test_path("q8_sparse_scored.parquet");
    let scored_dense = quant_test_path("q8_dense_scored.parquet");
    let scored_zero = quant_test_path("q8_zero_scored.parquet");
    let chrom = quant_test_path("q8_chrom.parquet");
    let ax: Vec<f32> = (0..6).map(|k| k as f32).collect();

    let make_scored = |p: &str, keep_pred: fn(usize) -> bool| {
        let mut w = TableWriter::new(p).with_row_group_rows(10);
        w.write_cols(vec![
            Col::U32(
                "candidate_id".into(),
                (0..n as u32).map(|i| i % 20).collect(),
            ),
            Col::U32(
                "base_peptide_id".into(),
                (0..n as u32).map(|i| 100 + i).collect(),
            ),
            Col::Str(
                "peptidoform".into(),
                (0..n).map(|i| format!("PF{i}")).collect(),
            ),
            Col::I32(
                "charge".into(),
                (0..n).map(|i| 2 + (i % 2) as i32).collect(),
            ),
            Col::Str("label".into(), vec!["target".to_string(); n]),
            Col::Str(
                "protein_group".into(),
                (0..n).map(|i| format!("PG{}", i % 3)).collect(),
            ),
            Col::F64(
                "peptide_q_value".into(),
                (0..n)
                    .map(|i| if keep_pred(i) { 0.0 } else { 0.5 })
                    .collect(),
            ),
            // First row for cid=1 (index 1) has finite apex 3.0 even when rejected; row 21 has 5.0.
            Col::F64(
                "apex_rt".into(),
                (0..n).map(|i| if i == 1 { 3.0 } else { 5.0 }).collect(),
            ),
        ])
        .unwrap();
        w.close().unwrap();
    };
    // Sparse: 1 row out of 40 (2.5% < 25%, hits batches_selected).
    make_scored(&scored_sparse, |i| i == 21);
    // Dense: 24 rows out of 40 (60% >= 25%, hits dense batches bypass).
    make_scored(&scored_dense, |i| i >= 16);
    // Zero accepted.
    make_scored(&scored_zero, |_| false);

    let mut wc = TableWriter::new(&chrom).with_row_group_rows(10);
    wc.write_cols(vec![
        Col::U32("candidate_id".into(), (0..20u32).collect()),
        Col::Str("frag_name".into(), vec!["y1".to_string(); 20]),
        Col::F32("predicted_intensity".into(), vec![1.0; 20]),
        Col::ListF32("rt".into(), vec![ax; 20]),
        Col::ListF32(
            "intensity".into(),
            vec![vec![0.0, 1.0, 3.0, 8.0, 3.0, 1.0]; 20],
        ),
    ])
    .unwrap();
    wc.close().unwrap();

    let cfg = QuantConfig::previous_defaults();
    for (tag, sp, want_rows) in [
        ("sparse", &scored_sparse, 1u64),
        ("dense", &scored_dense, 24u64),
        ("zero", &scored_zero, 0u64),
    ] {
        let pep = quant_test_path(&format!("q8_{tag}_pep.parquet"));
        let prot = quant_test_path(&format!("q8_{tag}_prot.parquet"));
        let got = run(QuantParams {
            psms_scored: sp,
            chromatograms: &[ChromTable::whole(&chrom)],
            out_peptide: Some(&pep),
            out_protein: Some(&prot),
            out_fragment: None,
            out_peak_bounds: None,
            out_quant_fragments: None,
            cfg: &cfg,
            config_hash: "test",
            cross_run: None,
            export_cross_run: false,
            first_pass_ids: None,
            confidence_first_pass_ids: None,
            pattern_fragments: None,
            q1: None,
        })
        .unwrap();
        assert_eq!(got.0, want_rows, "{tag}");
        if tag == "sparse" {
            let t = Table::read(&pep).unwrap();
            assert_eq!(t.u32("candidate_id").unwrap(), vec![1]);
            assert_eq!(t.opt_f64("integration_apex_rt").unwrap(), vec![Some(3.0)]);
            let rep = report_of(&pep);
            assert_eq!(rep["params"]["candidates_with_scored_apex"], 20);
        }
    }

    // Streaming apex helper (>512k code path) matches inline apex bit-for-bit.
    let ps = TableFile::open(&scored_sparse).unwrap();
    let wanted = CidSet::from_ids(&[1]);
    let (stream_map, stream_total) =
        load_scored_apex_streaming(&ps, 0, 19, false, &wanted).unwrap();
    assert_eq!(stream_total, 20);
    assert_eq!(stream_map.len(), 1);
    assert_eq!(stream_map.get(&1).copied(), Some(3.0));

    // Nullable psms_scored with NULL in a REJECTED row of peptidoform/charge MUST still error.
    let null_pf = quant_test_path("q8_null_pf_scored.parquet");
    write_table(
        &null_pf,
        vec![
            Col::U32("candidate_id".into(), vec![1, 2]),
            Col::U32("base_peptide_id".into(), vec![10, 11]),
            Col::OptStr("peptidoform".into(), vec![Some("OK".into()), None]),
            Col::I32("charge".into(), vec![2, 2]),
            Col::Str("label".into(), vec!["target".into(); 2]),
            Col::Str("protein_group".into(), vec!["PG".into(); 2]),
            Col::F64("peptide_q_value".into(), vec![0.0, 0.9]),
            Col::F64("apex_rt".into(), vec![3.0, 3.0]),
        ],
    )
    .unwrap();
    let err = run(QuantParams {
        psms_scored: &null_pf,
        chromatograms: &[ChromTable::whole(&chrom)],
        out_peptide: Some(&quant_test_path("q8_null_pf_pep.parquet")),
        out_protein: Some(&quant_test_path("q8_null_pf_prot.parquet")),
        out_fragment: None,
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg: &cfg,
        config_hash: "test",
        cross_run: None,
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap_err();
    assert!(format!("{err:#}").contains("peptidoform"), "{err:#}");

    let null_z = quant_test_path("q8_null_z_scored.parquet");
    write_table(
        &null_z,
        vec![
            Col::U32("candidate_id".into(), vec![1, 2]),
            Col::U32("base_peptide_id".into(), vec![10, 11]),
            Col::Str("peptidoform".into(), vec!["OK".into(), "REJ".into()]),
            Col::OptI32("charge".into(), vec![Some(2), None]),
            Col::Str("label".into(), vec!["target".into(); 2]),
            Col::Str("protein_group".into(), vec!["PG".into(); 2]),
            Col::F64("peptide_q_value".into(), vec![0.0, 0.9]),
            Col::F64("apex_rt".into(), vec![3.0, 3.0]),
        ],
    )
    .unwrap();
    let err = run(QuantParams {
        psms_scored: &null_z,
        chromatograms: &[ChromTable::whole(&chrom)],
        out_peptide: Some(&quant_test_path("q8_null_z_pep.parquet")),
        out_protein: Some(&quant_test_path("q8_null_z_prot.parquet")),
        out_fragment: None,
        out_peak_bounds: None,
        out_quant_fragments: None,
        cfg: &cfg,
        config_hash: "test",
        cross_run: None,
        export_cross_run: false,
        first_pass_ids: None,
        confidence_first_pass_ids: None,
        pattern_fragments: None,
        q1: None,
    })
    .unwrap_err();
    assert!(format!("{err:#}").contains("charge"), "{err:#}");
}
