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
    assert_eq!(scan_at_rt(&scans, rt, pm), Some(71));
    assert_eq!(scan_at_rt(&scans, rt, 1.0), Some(70));
    assert_eq!(scan_at_rt(&scans, rt + 1e-7, pm), None);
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
