use super::*;
use mumdia_core::types::{IsolationWindow, Peak};

const STEP: f64 = 0.7614;
const HW: f64 = 1.9;

fn target(b: usize) -> f64 {
    394.256 + STEP * b as f64
}

/// `cycles` sweeps of `bins` ZT Scan bins (targets `STEP` apart, +-`HW`), 1 s a cycle,
/// the bins 1.3 ms apart, in acquisition order.
fn sweep(cycles: usize, bins: usize) -> Vec<Ms2Scan> {
    let mut out = Vec::new();
    for c in 0..cycles {
        for b in 0..bins {
            let t = target(b);
            out.push(Ms2Scan {
                scan_index: out.len() as u32,
                rt_seconds: c as f64 + 0.0013 * b as f64,
                window: IsolationWindow {
                    target_mz: t,
                    lower_mz: t - HW,
                    upper_mz: t + HW,
                    im_lower: None,
                    im_upper: None,
                },
                peaks: vec![Peak {
                    mz: 500.0,
                    intensity: 1.0,
                }],
                im: None,
            });
        }
    }
    out
}

/// The re-pick's lookups: the scan at an exact retention time whose window covers the
/// precursor (the first at that time otherwise, none off the axis), and the scan group at
/// an exact retention time.
#[test]
fn the_repick_finds_its_scan_and_group_by_exact_rt() {
    let mut scans = sweep(2, 60);
    // A second scan at the RT of scan 70 whose window does not cover 420.
    let mut twin = scans[70].clone();
    twin.window.lower_mz = 300.0;
    twin.window.upper_mz = 301.0;
    scans.insert(70, twin);
    let rt = scans[71].rt_seconds;
    let pm = scans[71].window.target_mz;
    assert_eq!(Ms2View::Scans(&scans).scan_at_rt(rt, pm), Some(71));
    assert_eq!(Ms2View::Scans(&scans).scan_at_rt(rt, 1.0), Some(70));
    assert_eq!(Ms2View::Scans(&scans).scan_at_rt(rt + 1e-7, pm), None);
    let g = ScanGroups::empty_on(&[1.0, 2.0, 3.5], 4);
    assert_eq!(group_at(&g, 2.0), Some(1));
    assert_eq!(group_at(&g, 3.5), Some(2));
    assert_eq!(group_at(&g, 2.5), None);
    assert_eq!(group_at(&g, 9.0), None);
}

/// `extract.q1_traces`: a candidate's groups on the covering steps of every cycle become one
/// group per cycle, at the retention time of the step nearest the expected Q1 centre, each
/// fragment the least-squares amplitude of its steps under its expected profile (exact for a
/// trace that is the profile times a height) and present when any step had it.
#[test]
fn the_steps_of_a_cycle_collapse_to_one_group_at_its_central_step() {
    let scans = sweep(3, 60);
    let sweep_cols = crate::spectra::Q1SweepCols {
        scan_index: (0..scans.len() as u32).collect(),
        cycle: (0..scans.len()).map(|i| (i / 60) as u32).collect(),
        step: (0..scans.len()).map(|i| (i % 60) as u32).collect(),
    };
    let grid = q1frag::Q1Grid::build(&scans, &sweep_cols).unwrap();
    let model = mumdia_core::config::Q1FragModel {
        step_mz: STEP,
        half_width_mz: 2.57,
        edge_width_mz: 4.0,
        offset_terms: Vec::new(),
        tolerances: Default::default(),
    };
    let pm = target(20) + 0.1;
    let cand = q1frag::CandQ1::new(
        &model,
        pm,
        2,
        1.0,
        &[300.0, 450.0],
        &[1, 1],
        &[1.0, 0.5],
        &|_| 1.0,
    );
    // The covering steps 18..=22 of each cycle, as extract's grid holds them.
    let s = |c: usize, b: usize| c * 60 + b;
    let rts: Vec<f64> = (0..3)
        .flat_map(|c| (18..=22).map(move |b| (c, b)))
        .map(|(c, b)| scans[s(c, b)].rt_seconds)
        .collect();
    let mut g = ScanGroups::empty_on(&rts, 2);
    // Fragment 0 in every step of cycle 1 at ten times its profile; fragment 1 in step 20 of
    // cycle 2 alone.
    for (k, b) in (18..=22).enumerate() {
        let w = cand.expected(&model, 0, target(b), 0.0, 1.0);
        g.insert(5 + k, 0, (10.0 * w) as f32);
    }
    g.insert(12, 1, 4.0);
    let cg = cycle_groups(&g, &scans, &grid, pm, &cand, &model).expect("cycles");
    assert_eq!(cg.cycle, vec![0, 1, 2]);
    assert_eq!(cg.groups.len(), 3);
    // The representative step is the one nearest the expected centre.
    let rep = grid.nearest_step(cand.centre) as usize;
    assert_eq!(cg.rt[1], scans[s(1, rep)].rt_seconds);
    assert!(cg.groups.get(0, 0).is_none() && cg.groups.get(0, 1).is_none());
    let v = cg.groups.get(1, 0).expect("present in cycle 1");
    assert!((v - 10.0).abs() < 1e-4, "{v}");
    assert!(cg.groups.get(1, 1).is_none());
    // One step of five: present, at the least-squares amplitude of a lone sample.
    let w: Vec<f64> = (18..=22)
        .map(|b| cand.expected(&model, 1, target(b), 0.0, 1.0))
        .collect();
    let want = 4.0 * w[2] / w.iter().map(|x| x * x).sum::<f64>();
    let v = cg.groups.get(2, 1).expect("present in cycle 2");
    assert!((v as f64 - want).abs() < 1e-5, "{v} {want}");
    // A group that is not a scan of the sweep: no cycles.
    let off = ScanGroups::empty_on(&[0.123456], 2);
    assert!(cycle_groups(&off, &scans, &grid, pm, &cand, &model).is_none());
}

#[test]
fn loaded_bytes_counts_q1_dec_and_grid_and_is_zero_when_absent() {
    let scans = sweep(3, 12);
    let sweep_cols = crate::spectra::Q1SweepCols {
        scan_index: (0..scans.len() as u32).collect(),
        cycle: (0..scans.len()).map(|i| (i / 12) as u32).collect(),
        step: (0..scans.len()).map(|i| (i % 12) as u32).collect(),
    };
    let grid = q1frag::Q1Grid::build(&scans, &sweep_cols).unwrap();
    let dec = crate::stages::q1dec::Q1Dec::build(&scans, &grid, 20.0);
    let lib = Library::from_candidates(Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let win = RtWindows::from_d3(Vec::new(), Vec::new());
    assert!(grid.bytes() > 0);
    assert!(dec.resident_bytes() >= dec.bytes());
    let base = loaded_bytes(&lib, &scans, &[], &win, None, None, None);
    let with_grid = loaded_bytes(&lib, &scans, &[], &win, None, None, Some(&grid));
    let with_both = loaded_bytes(&lib, &scans, &[], &win, None, Some(&dec), Some(&grid));
    assert_eq!(with_grid - base, grid.bytes() as f64);
    assert_eq!(with_both - with_grid, dec.resident_bytes() as f64);
}

#[derive(Clone)]
struct SynthCand {
    pm: f64,
    z: i32,
    frags: Vec<(f64, f32, &'static str)>,
}

fn q1_test_el(c: usize, mu: f64) -> f64 {
    (-0.5 * ((c as f64 - mu) / 1.2).powi(2)).exp()
}

fn build_synth_zt_run() -> (
    Vec<Ms2Scan>,
    crate::spectra::Q1SweepCols,
    Vec<Ms1Scan>,
    Vec<SynthCand>,
    mumdia_core::config::Q1FragModel,
) {
    let model = mumdia_core::config::Q1FragModel {
        step_mz: STEP,
        half_width_mz: 2.57,
        edge_width_mz: 4.0,
        offset_terms: Vec::new(),
        tolerances: mumdia_core::config::Q1FragTolerances {
            offset_steps: 2.0,
            centre_steps: 3.0,
            corr2d_min: 0.2,
        },
    };
    let cands = vec![
        // Cand 0: same-cycle q1_repick move from step 5 (HW=1.9) to step 6 (HW=3.2).
        SynthCand {
            pm: target(5),
            z: 2,
            frags: vec![
                (500.0, 1.0, "y2"),
                (510.0, 0.9, "y3^2"),
                (520.0, 0.8, "b4"),
                (530.0, 0.7, "y5"),
                (540.0, 0.001, "y6"),
            ],
        },
        // Cand 1: cross-cycle q1_repick move from cycle 2 (count=5, weak) to cycle 8 (count=4, strong).
        SynthCand {
            pm: target(8),
            z: 2,
            frags: vec![
                (550.0, 1.0, "y2"),
                (560.0, 0.9, "y3^2"),
                (570.0, 0.8, "b4"),
                (580.0, 0.7, "y5"),
                (590.0, 0.001, "y6"),
            ],
        },
        // Cand 2: alt peak at cycle 8 beats own at cycle 2 on repick_score, but belong=2 < 3.
        SynthCand {
            pm: target(11),
            z: 2,
            frags: vec![
                (600.0, 1.0, "y2"),
                (610.0, 1.0, "y3"),
                (620.0, 1.0, "b4"),
                (630.0, 0.01, "y5"),
                (640.0, 0.01, "y6"),
            ],
        },
        // Cand 3 & Cand 4: identical (s0, ns, nf) with distinct fragments in the same batch.
        SynthCand {
            pm: target(13),
            z: 2,
            frags: vec![
                (660.0, 1.0, "y2"),
                (670.0, 0.8, "y3^2"),
                (680.0, 0.6, "b4"),
                (690.0, 0.4, "y5"),
            ],
        },
        SynthCand {
            pm: target(13),
            z: 2,
            frags: vec![
                (720.0, 1.0, "y2"),
                (730.0, 0.8, "y3^2"),
                (740.0, 0.6, "b4"),
                (750.0, 0.4, "y5"),
            ],
        },
    ];
    let make_cand = |sc: &SynthCand| {
        let mzs: Vec<f64> = sc.frags.iter().map(|f| f.0).collect();
        let preds: Vec<f64> = sc.frags.iter().map(|f| f.1 as f64).collect();
        let zs: Vec<i32> = sc
            .frags
            .iter()
            .map(|f| q1frag::frag_charge_of(f.2))
            .collect();
        q1frag::CandQ1::new(&model, sc.pm, sc.z, 4.0, &mzs, &zs, &preds, &|_| 1.0)
    };
    let q1_cands: Vec<q1frag::CandQ1> = cands.iter().map(make_cand).collect();
    let cycles = 12usize;
    let bins = 16usize;
    let mut scans = Vec::with_capacity(cycles * bins);
    let mut sweep_cycle = Vec::with_capacity(cycles * bins);
    let mut sweep_step = Vec::with_capacity(cycles * bins);
    for c in 0..cycles {
        for b in 0..bins {
            let t = target(b);
            // Variable isolation width on step 6 so reusing chosen_si vs new_si matters.
            let hw = if b == 6 { 3.2 } else { HW };
            let mut peaks: Vec<Peak> = Vec::new();
            let push_pk = |peaks: &mut Vec<Peak>, mz: f64, inten: f64| {
                if inten > 0.0 {
                    peaks.push(Peak {
                        mz: mz as f32,
                        intensity: inten as f32,
                    });
                }
            };
            // Precursor isotopes for q1_precursor scoring.
            for (ci, sc) in cands.iter().enumerate() {
                let sp = ISOTOPE_SPACING / sc.z as f64;
                let mu = match ci {
                    0 => 4.0,
                    1 => 8.0,
                    2 => 2.0,
                    3 => 5.0,
                    _ => 7.0,
                };
                let el = q1_test_el(c, mu);
                if (t - sc.pm).abs() <= 3.0 * STEP {
                    for k in 0..crate::stages::q1score::PREC_ISOTOPES {
                        let iso_mz = sc.pm + k as f64 * sp;
                        let w = (-0.5 * ((t - iso_mz) / 1.5).powi(2)).exp();
                        push_pk(&mut peaks, iso_mz, 50.0 * el * w / (k + 1) as f64);
                    }
                }
            }
            // Cand 0: shifted +1 step toward step 6 across c=2..=6; weak y6 only at s(4,5).
            if (2..=6).contains(&c) {
                let el = q1_test_el(c, 4.0);
                for f in 0..4 {
                    let w = q1_cands[0].expected(&model, f, t, 1.0, 1.0);
                    if w > 1e-3 {
                        push_pk(&mut peaks, cands[0].frags[f].0, 1000.0 * el * w);
                    }
                }
                if c == 4 && b == 5 {
                    push_pk(&mut peaks, cands[0].frags[4].0, 5.0);
                }
            }
            // Cand 1: weak noisy peak at cycle 2 (count=5 at s(2,8)), strong clean peak at cycle 8.
            if (1..=3).contains(&c) && (7..=9).contains(&b) {
                for f in 0..4 {
                    push_pk(&mut peaks, cands[1].frags[f].0, 5.0);
                }
                if c == 2 && b == 8 {
                    push_pk(&mut peaks, cands[1].frags[4].0, 5.0);
                }
            }
            if (6..=10).contains(&c) {
                let el = q1_test_el(c, 8.0);
                for f in 0..4 {
                    let w = q1_cands[1].expected(&model, f, t, 0.0, 1.0);
                    if w > 1e-3 {
                        push_pk(&mut peaks, cands[1].frags[f].0, 5000.0 * el * w);
                    }
                }
            }
            // Cand 2: own at cycle 2 (3 clean weak + 2 lone at s(2,11) -> count=5, belong=3);
            // alt at cycle 8 (2 clean huge -> count=2, higher repick_score, belong=2 < 3).
            if (1..=3).contains(&c) {
                let el = q1_test_el(c, 2.0);
                for f in 0..3 {
                    let w = q1_cands[2].expected(&model, f, t, 0.0, 1.0);
                    if w > 1e-3 {
                        push_pk(&mut peaks, cands[2].frags[f].0, 2.0 * el * w);
                    }
                }
                if c == 2 && b == 11 {
                    push_pk(&mut peaks, cands[2].frags[3].0, 2.0);
                    push_pk(&mut peaks, cands[2].frags[4].0, 2.0);
                }
            }
            if (6..=10).contains(&c) {
                let el = q1_test_el(c, 8.0);
                for f in 0..2 {
                    let w = q1_cands[2].expected(&model, f, t, 0.0, 1.0);
                    if w > 1e-3 {
                        push_pk(&mut peaks, cands[2].frags[f].0, 100_000.0 * el * w);
                    }
                }
            }
            // Cand 3: strong at cycle 5.
            if (3..=7).contains(&c) {
                let el = q1_test_el(c, 5.0);
                for f in 0..4 {
                    let w = q1_cands[3].expected(&model, f, t, 0.0, 1.0);
                    if w > 1e-3 {
                        push_pk(&mut peaks, cands[3].frags[f].0, 800.0 * el * w);
                    }
                }
            }
            // Cand 4: strong at cycle 7 with an off-centre interferer on fragment 0.
            if (5..=9).contains(&c) {
                let el = q1_test_el(c, 7.0);
                for f in 0..4 {
                    let w = q1_cands[4].expected(&model, f, t, 0.0, 1.0);
                    let extra = if f == 0 {
                        1500.0 * el * q1_cands[4].expected(&model, f, t, 2.0, 1.0)
                    } else {
                        0.0
                    };
                    let v = 2000.0 * el * w + extra;
                    if v > 1e-3 {
                        push_pk(&mut peaks, cands[4].frags[f].0, v);
                    }
                }
            }
            peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
            scans.push(Ms2Scan {
                scan_index: scans.len() as u32,
                rt_seconds: c as f64 + 0.0013 * b as f64,
                window: IsolationWindow {
                    target_mz: t,
                    lower_mz: t - hw,
                    upper_mz: t + hw,
                    im_lower: None,
                    im_upper: None,
                },
                peaks,
                im: None,
            });
            sweep_cycle.push(c as u32);
            sweep_step.push(b as u32);
        }
    }
    let sweep_cols = crate::spectra::Q1SweepCols {
        scan_index: (0..scans.len() as u32).collect(),
        cycle: sweep_cycle,
        step: sweep_step,
    };
    let ms1: Vec<Ms1Scan> = (0..cycles)
        .map(|c| {
            let mut pks: Vec<Peak> = cands
                .iter()
                .map(|sc| Peak {
                    mz: sc.pm as f32,
                    intensity: 100.0 + c as f32,
                })
                .collect();
            pks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
            Ms1Scan {
                scan_index: c as u32,
                rt_seconds: c as f64,
                mz: pks.iter().map(|p| p.mz).collect(),
                intensity: pks.iter().map(|p| p.intensity).collect(),
                im: None,
            }
        })
        .collect();
    (scans, sweep_cols, ms1, cands, model)
}

fn write_synth_zt_artifacts(
    dir: &std::path::Path,
    scans: &[Ms2Scan],
    sweep: &crate::spectra::Q1SweepCols,
    ms1: &[Ms1Scan],
    cands: &[SynthCand],
) -> (String, String, String, String, String) {
    use mumdia_io::table::write_table;
    let p_str = |name: &str| dir.join(name).to_string_lossy().into_owned();
    let prec_path = p_str("lib_prec.parquet");
    let frag_path = p_str("lib_frag.parquet");
    let win_path = p_str("run_windows.parquet");
    let ms1_path = p_str("ms1.parquet");
    let ms2_path = p_str("ms2.parquet");
    let n = cands.len();
    write_table(
        &prec_path,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::U32("peptidoform_id".into(), (0..n as u32).collect()),
            Col::U32("base_peptide_id".into(), (0..n as u32).collect()),
            Col::Str(
                "peptidoform".into(),
                (0..n).map(|i| format!("ZTPEP{i}K")).collect(),
            ),
            Col::I32("charge".into(), cands.iter().map(|c| c.z).collect()),
            Col::F64("precursor_mz".into(), cands.iter().map(|c| c.pm).collect()),
            Col::F32("predicted_irt".into(), vec![10.0; n]),
            Col::Str(
                "label".into(),
                (0..n)
                    .map(|i| if i + 1 == n { "decoy" } else { "target" }.into())
                    .collect(),
            ),
            Col::Str(
                "protein".into(),
                (0..n)
                    .map(|i| if i + 1 == n { "DECOY_P1" } else { "P1" }.into())
                    .collect(),
            ),
            Col::I32(
                "n_fragments".into(),
                cands.iter().map(|c| c.frags.len() as i32).collect(),
            ),
        ],
    )
    .unwrap();
    let mut f_cid = Vec::new();
    let mut f_mz = Vec::new();
    let mut f_int = Vec::new();
    let mut f_nm = Vec::new();
    let mut f_it = Vec::new();
    let mut f_ord = Vec::new();
    let mut f_z = Vec::new();
    for (ci, sc) in cands.iter().enumerate() {
        for (k, &(mz, inten, nm)) in sc.frags.iter().enumerate() {
            f_cid.push(ci as u32);
            f_mz.push(mz);
            f_int.push(inten);
            f_nm.push(nm.to_string());
            f_it.push(nm.chars().next().unwrap_or('y').to_string());
            f_ord.push((k + 2) as i32);
            f_z.push(q1frag::frag_charge_of(nm));
        }
    }
    write_table(
        &frag_path,
        vec![
            Col::U32("candidate_id".into(), f_cid),
            Col::F64("mz".into(), f_mz),
            Col::F32("predicted_intensity".into(), f_int),
            Col::Str("name".into(), f_nm),
            Col::Str("ion_type".into(), f_it),
            Col::I32("ordinal".into(), f_ord),
            Col::I32("frag_charge".into(), f_z),
        ],
    )
    .unwrap();
    write_table(
        &win_path,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::F64("rt_pred_cal".into(), vec![4.0; n]),
            Col::F64("rt_lo".into(), vec![0.0; n]),
            Col::F64("rt_hi".into(), vec![15.0; n]),
            Col::OptF64("im_pred_cal".into(), vec![None; n]),
            Col::OptF64("im_lo".into(), vec![None; n]),
            Col::OptF64("im_hi".into(), vec![None; n]),
        ],
    )
    .unwrap();
    write_table(
        &ms1_path,
        vec![
            Col::U32(
                "scan_index".into(),
                ms1.iter().map(|s| s.scan_index).collect(),
            ),
            Col::F64(
                "rt_seconds".into(),
                ms1.iter().map(|s| s.rt_seconds).collect(),
            ),
            Col::LargeListF32("mz".into(), ms1.iter().map(|s| s.mz.clone()).collect()),
            Col::LargeListF32(
                "intensity".into(),
                ms1.iter().map(|s| s.intensity.clone()).collect(),
            ),
        ],
    )
    .unwrap();
    write_table(
        &ms2_path,
        vec![
            Col::U32(
                "scan_index".into(),
                scans.iter().map(|s| s.scan_index).collect(),
            ),
            Col::Str(
                "id".into(),
                scans
                    .iter()
                    .map(|s| format!("scan={}", s.scan_index))
                    .collect(),
            ),
            Col::F64(
                "rt_seconds".into(),
                scans.iter().map(|s| s.rt_seconds).collect(),
            ),
            Col::F64(
                "window_lower".into(),
                scans.iter().map(|s| s.window.lower_mz).collect(),
            ),
            Col::F64(
                "window_upper".into(),
                scans.iter().map(|s| s.window.upper_mz).collect(),
            ),
            Col::F64(
                "window_target".into(),
                scans.iter().map(|s| s.window.target_mz).collect(),
            ),
            Col::LargeListF32(
                "mz".into(),
                scans
                    .iter()
                    .map(|s| s.peaks.iter().map(|p| p.mz).collect())
                    .collect(),
            ),
            Col::LargeListF32(
                "intensity".into(),
                scans
                    .iter()
                    .map(|s| s.peaks.iter().map(|p| p.intensity).collect())
                    .collect(),
            ),
            Col::U32("q1_cycle".into(), sweep.cycle.clone()),
            Col::U32("q1_step".into(), sweep.step.clone()),
        ],
    )
    .unwrap();
    (prec_path, frag_path, win_path, ms1_path, ms2_path)
}

#[allow(clippy::too_many_arguments)]
fn assert_zt_psms_match_legacy(
    psms_path: &str,
    scans: &[Ms2Scan],
    grid: &q1frag::Q1Grid,
    dec: &crate::stages::q1dec::Q1Dec,
    model: &mumdia_core::config::Q1FragModel,
    cands: &[SynthCand],
    tol_mz: f64,
    tol_ppm: f64,
) {
    use crate::stages::{q1dec, q1score};
    let t = TableFile::open(psms_path).unwrap();
    let cids = t.u32("candidate_id").unwrap();
    let peak_ranks = t.i32("peak_rank").unwrap();
    let apex_rts = t.f64("apex_rt").unwrap();
    let moved_s = t.f64("q1f_apex_moved_s").unwrap();
    let n_present = t.f64("q1f_n_present").unwrap();
    let n_belong = t.f64("q1f_n_belong").unwrap();
    let n_interfered = t.f64("q1f_n_interfered").unwrap();
    let belong_share = t.f64("q1f_belong_share").unwrap();
    let interfered_share = t.f64("q1f_interfered_share").unwrap();
    let offset_median = t.f64("q1f_offset_median").unwrap();
    let offset_mad = t.f64("q1f_offset_mad").unwrap();
    let corr2d = t.f64("q1f_corr2d").unwrap();
    let fit_resid = t.f64("q1f_fit_resid").unwrap();
    let centre = t.f64("q1f_centre").unwrap();
    let width = t.f64("q1f_width").unwrap();
    let apex_shift = t.f64("q1f_apex_shift_cycles").unwrap();
    let f_class = t.list_f32("q1f_frag_class").unwrap();
    let f_offset = t.list_f32("q1f_frag_offset").unwrap();
    let f_resid = t.list_f32("q1f_frag_resid").unwrap();
    let f_corr2d = t.list_f32("q1f_frag_corr2d").unwrap();
    let q1p_cols: Vec<Vec<f64>> = q1score::Q1P_COLUMNS
        .iter()
        .map(|name| t.f64(name).unwrap())
        .collect();
    let q1m_names = q1score::q1m_columns(true);
    let q1m_cols: Vec<Vec<f64>> = q1m_names.iter().map(|name| t.f64(name).unwrap()).collect();
    let q1d_cols: Vec<Vec<f64>> = q1dec::Q1D_COLUMNS
        .iter()
        .map(|name| t.f64(name).unwrap())
        .collect();
    let decide_at = q1frag::DecideAt::new(grid, model, scans, tol_ppm);
    assert!(!cids.is_empty(), "expected extracted ZT Scan rows");
    for row in 0..cids.len() {
        let cid = cids[row] as usize;
        let sc = &cands[cid];
        let pre_repick_rt = apex_rts[row] - moved_s[row];
        let fm32: Vec<f32> = sc.frags.iter().map(|f| f.0 as f32).collect();
        let mzs: Vec<f64> = sc.frags.iter().map(|f| f.0).collect();
        let preds: Vec<f64> = sc.frags.iter().map(|f| f.1 as f64).collect();
        let zs: Vec<i32> = sc
            .frags
            .iter()
            .map(|f| q1frag::frag_charge_of(f.2))
            .collect();
        let q1f_cand = q1frag::CandQ1::new(
            model,
            sc.pm,
            sc.z,
            pre_repick_rt,
            &mzs,
            &zs,
            &preds,
            &|_| 1.0,
        );
        let q1p_cand = q1frag::CandQ1::precursor(
            model,
            sc.pm,
            sc.z,
            pre_repick_rt,
            q1score::PREC_ISOTOPES,
            &|_| 1.0,
        );
        let si = Ms2View::Scans(scans)
            .scan_at_rt(apex_rts[row], sc.pm)
            .expect("apex scan");
        let (pt, d) = decide_at.at(&q1f_cand, si, 0.0, 15.0).expect("decision");
        let mut want = q1frag::Q1fRow::of(&d, &q1f_cand, &pt, grid.scan_cycle[si]);
        want.moved_s = moved_s[row];
        let pp = q1frag::read_patch(
            grid,
            scans,
            &q1p_cand,
            pt.cycles.clone(),
            pt.s0,
            pt.ns(),
            tol_ppm,
        );
        let (q1p, env) = q1score::precursor_scores(&pt, &d, &pp, &q1p_cand, model);
        want.q1p = q1p;
        want.q1m = q1score::multiscale(&pt, &q1f_cand, &d, model, Some(&env));
        let targets: Vec<f64> = q1f_cand.frags.iter().map(|f| f.target_mz).collect();
        let centres = q1dec::candidate_fragment_centres(
            model,
            &q1f_cand,
            sc.pm,
            sc.z,
            4.0,
            &fm32,
            dec.step_mz,
        );
        let qpreds: Vec<f64> = q1f_cand.frags.iter().map(|f| f.pred).collect();
        let want_q1d = q1dec::row_evidence(
            dec, tol_mz, grid, scans, si, sc.pm, &targets, &centres, &qpreds, tol_ppm,
        );
        let ctx = format!("cid={cid} rank={}", peak_ranks[row]);
        assert_eq!(
            n_present[row].to_bits(),
            want.summary.n_present.to_bits(),
            "{ctx} n_present"
        );
        assert_eq!(
            n_belong[row].to_bits(),
            want.summary.n_belong.to_bits(),
            "{ctx} n_belong"
        );
        assert_eq!(
            n_interfered[row].to_bits(),
            want.summary.n_interfered.to_bits(),
            "{ctx} n_interfered"
        );
        assert_eq!(
            belong_share[row].to_bits(),
            want.summary.belong_share.to_bits(),
            "{ctx} belong_share"
        );
        assert_eq!(
            interfered_share[row].to_bits(),
            want.summary.interfered_share.to_bits(),
            "{ctx} interfered_share"
        );
        assert_eq!(
            offset_median[row].to_bits(),
            want.summary.offset_median.to_bits(),
            "{ctx} offset_median"
        );
        assert_eq!(
            offset_mad[row].to_bits(),
            want.summary.offset_mad.to_bits(),
            "{ctx} offset_mad"
        );
        assert_eq!(
            corr2d[row].to_bits(),
            want.summary.corr2d.to_bits(),
            "{ctx} corr2d"
        );
        assert_eq!(
            fit_resid[row].to_bits(),
            want.summary.fit_resid.to_bits(),
            "{ctx} fit_resid"
        );
        assert_eq!(
            centre[row].to_bits(),
            want.summary.centre.to_bits(),
            "{ctx} centre"
        );
        assert_eq!(
            width[row].to_bits(),
            want.summary.width.to_bits(),
            "{ctx} width"
        );
        assert_eq!(
            apex_shift[row].to_bits(),
            want.apex_shift_cycles.to_bits(),
            "{ctx} apex_shift_cycles"
        );
        assert_eq!(
            f_class[row].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.class.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{ctx} q1f_frag_class"
        );
        assert_eq!(
            f_offset[row]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            want.offset.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{ctx} q1f_frag_offset"
        );
        assert_eq!(
            f_resid[row].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.resid.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{ctx} q1f_frag_resid"
        );
        assert_eq!(
            f_corr2d[row]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            want.corr2d.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{ctx} q1f_frag_corr2d"
        );
        for (k, name) in q1score::Q1P_COLUMNS.iter().enumerate() {
            assert_eq!(
                q1p_cols[k][row].to_bits(),
                want.q1p[k].to_bits(),
                "{ctx} {name}"
            );
        }
        for (k, name) in q1m_names.iter().enumerate() {
            assert_eq!(
                q1m_cols[k][row].to_bits(),
                want.q1m[k].to_bits(),
                "{ctx} {name}"
            );
        }
        for (k, name) in q1dec::Q1D_COLUMNS.iter().enumerate() {
            assert_eq!(
                q1d_cols[k][row].to_bits(),
                want_q1d[k].to_bits(),
                "{ctx} {name}"
            );
        }
    }
}

#[test]
fn zts_end_to_end_scan_major_and_on_demand_match_legacy_bit_for_bit() {
    use crate::stages::{q1dec, q1score};
    use mumdia_core::config::ZtSwitch;

    let dir = std::env::temp_dir().join(format!("mumdia_zts_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (scans, sweep, ms1, cands, model) = build_synth_zt_run();
    let (prec_path, frag_path, win_path, ms1_path, ms2_path) =
        write_synth_zt_artifacts(&dir, &scans, &sweep, &ms1, &cands);
    let grid = q1frag::Q1Grid::build(&scans, &sweep).unwrap();
    let tol_ppm = 20.0;
    let tol_steps = 1.5;
    let dec = q1dec::Q1Dec::build(&scans, &grid, tol_ppm);
    let tol_mz = tol_steps * dec.step_mz;
    let ms2_run = load_ms2_run(&ms2_path).unwrap();
    let ms1_run = load_ms1_run(&ms1_path).unwrap();

    // Verify loaded_bytes_full counts q1f_grid and 0 B for Q1Dec when q1_dec is None.
    let lib = Library::load_for_stage(&prec_path, &frag_path, None, None, 100, false).unwrap();
    let win = read_run_windows(&win_path, cands.len()).unwrap();
    let base_bytes = loaded_bytes_full(LoadedBytesCtx {
        lib: &lib,
        shared_library: false,
        ms2_capacity_bytes: Ms2View::Run(&ms2_run).capacity_bytes(),
        ms2_lent: false,
        ms2_extra_bytes: 0,
        ms2_scan_count: ms2_run.len(),
        ms1: &ms1_run,
        ms1_lent: false,
        sibling_bands: 1,
        win: &win,
        restrict: None,
        q1_dec: None,
        q1f_grid: None,
        fidx: None,
        grid_windows_bytes: 0,
        has_rt_scan: false,
        writer_flight_bytes: 0,
        local_index_slots_bytes: 0,
    });
    let grid_bytes = loaded_bytes_full(LoadedBytesCtx {
        lib: &lib,
        shared_library: false,
        ms2_capacity_bytes: Ms2View::Run(&ms2_run).capacity_bytes(),
        ms2_lent: false,
        ms2_extra_bytes: 0,
        ms2_scan_count: ms2_run.len(),
        ms1: &ms1_run,
        ms1_lent: false,
        sibling_bands: 1,
        win: &win,
        restrict: None,
        q1_dec: None,
        q1f_grid: Some(&grid),
        fidx: None,
        grid_windows_bytes: 0,
        has_rt_scan: false,
        writer_flight_bytes: 0,
        local_index_slots_bytes: 0,
    });
    assert_eq!(grid_bytes - base_bytes, grid.bytes() as f64);

    // Pre-verify cand 2 genuinely triggers best > own with belong < Q1_REPICK_MIN_BELONG.
    {
        let sc = &cands[2];
        let mzs: Vec<f64> = sc.frags.iter().map(|f| f.0).collect();
        let preds: Vec<f64> = sc.frags.iter().map(|f| f.1 as f64).collect();
        let zs: Vec<i32> = sc
            .frags
            .iter()
            .map(|f| q1frag::frag_charge_of(f.2))
            .collect();
        let q1c = q1frag::CandQ1::new(
            &model,
            sc.pm,
            sc.z,
            scans[2 * 16 + 11].rt_seconds,
            &mzs,
            &zs,
            &preds,
            &|_| 1.0,
        );
        let da = q1frag::DecideAt::new(&grid, &model, &scans, tol_ppm);
        let (op, od) = da.at(&q1c, 2 * 16 + 11, 0.0, 15.0).unwrap();
        let (ap, ad) = da.at(&q1c, 8 * 16 + 11, 0.0, 15.0).unwrap();
        let own_sc = q1frag::repick_score(&op, &od, &q1c);
        let alt_sc = q1frag::repick_score(&ap, &ad, &q1c);
        let alt_belong = ad.class.iter().filter(|&&k| k == q1frag::BELONGS).count();
        assert!(
            alt_sc > own_sc,
            "cand 2 alt must beat own: {alt_sc} vs {own_sc}"
        );
        assert!(
            alt_belong < Q1_REPICK_MIN_BELONG,
            "cand 2 alt must have belong < {Q1_REPICK_MIN_BELONG}, got {alt_belong}"
        );
    }

    let make_cfg = |promote_top_peaks: usize| ExtractConfig {
        frag_tol_ppm: tol_ppm,
        presence_min_matched: 2,
        presence_min_fragments: 2,
        presence_min_coelution: 2,
        fixed_scan_window: 1,
        apex_count_window: 1,
        apex_gaussian_sigma_scans: 0.0,
        emit_window_grid: true,
        q1_fragments: ZtSwitch::On,
        q1_traces: ZtSwitch::On,
        q1_model: Some(model.clone()),
        q1_repick: true,
        q1_repick_peaks: 4,
        q1_dec_tol_steps: Some(tol_steps),
        q1_precursor: true,
        q1_multiscale: true,
        q1_dec_features: true,
        promote_top_peaks,
        alt_peak_min_separation_s: 1.0,
        alt_peak_min_area_frac: 0.05,
        ..ExtractConfig::default()
    };

    for promote in [1usize, 2usize] {
        let cfg = make_cfg(promote);
        let p_str = |name: &str| dir.join(name).to_string_lossy().into_owned();
        let psms_unlent = p_str(&format!("psms_unlent_p{promote}.parquet"));
        let chrom_unlent = p_str(&format!("chrom_unlent_p{promote}.parquet"));
        let psms_lent = p_str(&format!("psms_lent_p{promote}.parquet"));
        let chrom_lent = p_str(&format!("chrom_lent_p{promote}.parquet"));

        let (wpu, wcu) = run_hashed(ExtractParams {
            ms2: &ms2_path,
            library_precursors: &prec_path,
            library_fragments: &frag_path,
            run_windows: &win_path,
            ms1: Some(&ms1_path),
            mass_cal: None,
            out_psms: &psms_unlent,
            out_chrom: &chrom_unlent,
            restrict_candidates: None,
            cfg: &cfg,
            config_hash: "zts_test",
            fragment_offset: None,
            precursor_span: None,
            sibling_bands: 1,
            scans: None,
            rt_windows: None,
            chrom_im: false,
            trace_pad: None,
            retrace_skeleton: None,
            library: None,
        })
        .unwrap();
        let (wpl, wcl) = run_hashed_with_runs(
            ExtractParams {
                ms2: &ms2_path,
                library_precursors: &prec_path,
                library_fragments: &frag_path,
                run_windows: &win_path,
                ms1: Some(&ms1_path),
                mass_cal: None,
                out_psms: &psms_lent,
                out_chrom: &chrom_lent,
                restrict_candidates: None,
                cfg: &cfg,
                config_hash: "zts_test",
                fragment_offset: None,
                precursor_span: None,
                sibling_bands: 1,
                scans: None,
                rt_windows: None,
                chrom_im: false,
                trace_pad: None,
                retrace_skeleton: None,
                library: None,
            },
            SharedRuns {
                ms2: Some(&ms2_run),
                ms1: Some(&ms1_run),
            },
        )
        .unwrap();
        assert_eq!(
            wpu.content_hash, wpl.content_hash,
            "promote={promote} psms hash"
        );
        assert_eq!(
            wcu.content_hash, wcl.content_hash,
            "promote={promote} chrom hash"
        );

        // Compare unlent vs lent chromatograms_q1.parquet column-by-column.
        let q1t_u = q1_trace_path(&chrom_unlent);
        let q1t_l = q1_trace_path(&chrom_lent);
        let tu = TableFile::open(&q1t_u).unwrap();
        let tl = TableFile::open(&q1t_l).unwrap();
        assert_eq!(
            tu.u32("candidate_id").unwrap(),
            tl.u32("candidate_id").unwrap()
        );
        assert_eq!(tu.str("frag_name").unwrap(), tl.str("frag_name").unwrap());
        assert_eq!(
            tu.f32(crate::chromatograms::Q1_CLASS)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            tl.f32(crate::chromatograms::Q1_CLASS)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "promote={promote} q1_class"
        );
        assert_eq!(
            tu.list_f32("rt_axis")
                .unwrap()
                .into_iter()
                .flatten()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            tl.list_f32("rt_axis")
                .unwrap()
                .into_iter()
                .flatten()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "promote={promote} q1t rt_axis"
        );
        assert_eq!(
            tu.list_f32("intensity_trimmed")
                .unwrap()
                .into_iter()
                .flatten()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            tl.list_f32("intensity_trimmed")
                .unwrap()
                .into_iter()
                .flatten()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "promote={promote} q1t intensity_trimmed"
        );

        // Verify .report.json q1_deconvolved metadata matches legacy format and unlent == lent.
        let rep_u: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(format!("{psms_unlent}.report.json")).unwrap(),
        )
        .unwrap();
        let rep_l: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(format!("{psms_lent}.report.json")).unwrap(),
        )
        .unwrap();
        let q1d_rep_u = &rep_u["params"]["q1_deconvolved"];
        assert_eq!(q1d_rep_u, &rep_l["params"]["q1_deconvolved"]);
        assert_eq!(q1d_rep_u["gate"], serde_json::json!(false));
        assert_eq!(q1d_rep_u["features"], serde_json::json!(true));
        assert_eq!(
            q1d_rep_u["step_mz"].as_f64().unwrap().to_bits(),
            dec.step_mz.to_bits()
        );
        assert_eq!(
            q1d_rep_u["tol_mz"].as_f64().unwrap().to_bits(),
            tol_mz.to_bits()
        );
        assert_eq!(q1d_rep_u["valley"], serde_json::json!(q1dec::VALLEY));
        assert_eq!(
            q1d_rep_u["evidence_cycles"],
            serde_json::json!(2 * q1dec::EVIDENCE_CYCLES + 1)
        );
        assert_eq!(
            rep_u["params"]["q1_scores"]["deconvolved_evidence"],
            serde_json::json!(true)
        );
        let _ = q1score::Q1P_COLUMNS;

        // Verify exact bit-identity of all Q1 columns vs legacy Q1Dec::build + DecideAt::at + row_evidence.
        assert_zt_psms_match_legacy(
            &psms_unlent,
            &scans,
            &grid,
            &dec,
            &model,
            &cands,
            tol_mz,
            tol_ppm,
        );

        let tp = TableFile::open(&psms_unlent).unwrap();
        let rcids = tp.u32("candidate_id").unwrap();
        let rranks = tp.i32("peak_rank").unwrap();
        let rmoved = tp.f64("q1f_apex_moved_s").unwrap();
        let r0 = |cid: u32| -> usize {
            (0..rcids.len())
                .find(|&i| rcids[i] == cid && rranks[i] == 0)
                .unwrap_or_else(|| panic!("missing cand {cid} rank 0 (promote={promote})"))
        };
        let i0 = r0(0);
        let i1 = r0(1);
        let i2 = r0(2);
        let _ = r0(3);
        let _ = r0(4);
        assert!(
            rmoved[i0] > 0.0 && rmoved[i0] < 0.1,
            "cand 0 must move within same cycle to wider step 6, got {}",
            rmoved[i0]
        );
        assert!(
            rmoved[i1] > 1.0,
            "cand 1 must move across cycles, got {}",
            rmoved[i1]
        );
        assert_eq!(
            rmoved[i2].to_bits(),
            0.0f64.to_bits(),
            "cand 2 must stay unmoved when belong < 3"
        );
        if promote == 2 {
            assert!(
                rranks.contains(&1),
                "promote_top_peaks=2 must emit at least one peak_rank=1 row"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
