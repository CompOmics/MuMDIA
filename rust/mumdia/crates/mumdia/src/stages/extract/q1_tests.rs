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

/// TIMS-09 (1): a candidate's three fragments co-elute at 1/K0 0.900; an interferent
/// with the m/z of fragment 0 co-elutes 0.025 higher, ten times as intense. Merged over
/// the window it replaces fragment 0; the band keeps the candidate's own peak.
#[test]
fn the_subband_separates_a_co_eluting_interferent_of_the_same_mz() {
    let mut pk: Vec<(f64, u16, u16, f32)> = Vec::new();
    for s in 0..5 {
        let rt = 100.0 + s as f64;
        for f in 0..3u16 {
            pk.push((rt, 9000 + f, f, 100.0));
        }
        pk.push((rt, 9250, 0, 1000.0));
    }
    let (a, b) = best_subband(&pk).unwrap();
    assert!(a <= 9000 && (9002..9250).contains(&b), "band {a}..{b}");
    // Centred on the ions, not ending on them.
    assert!((8850..=8950).contains(&a), "band {a}..{b}");
    // One fragment, even alone in its scans and brighter, does not take the band from
    // three that agree.
    let mut far = pk.clone();
    far.extend((0..5).map(|s| (200.0 + s as f64, 9600, 1, 5000.0)));
    assert_eq!(best_subband(&far), Some((a, b)));
    // Peaks within one band, or without 1/K0: nothing to choose.
    assert_eq!(best_subband(&pk[..3]), None);
    assert_eq!(best_subband(&[(1.0, 0, 0, 1.0), (2.0, 0, 1, 1.0)]), None);
}

/// The band filter keeps the hits of the band, in order, and every hit without 1/K0.
#[test]
fn keep_subband_filters_hits_in_place() {
    let scan = |rt: f64| Ms2Scan {
        scan_index: 0,
        rt_seconds: rt,
        window: IsolationWindow {
            target_mz: 400.0,
            lower_mz: 399.9,
            upper_mz: 400.1,
            im_lower: None,
            im_upper: None,
        },
        peaks: Vec::new(),
        im: None,
    };
    let scans: Vec<Ms2Scan> = (0..5).map(|s| scan(100.0 + s as f64)).collect();
    let hit = |s: u32, frag: u16, im: u16, inten: f32| Hit {
        scan: s,
        frag,
        inten,
        obs_mz: 500.0,
        im,
    };
    let mut hits: Vec<Hit> = Vec::new();
    for s in 0..5u32 {
        for f in 0..3u16 {
            hits.push(hit(s, f, 9000, 100.0));
        }
        hits.push(hit(s, 0, 9250, 1000.0));
    }
    hits.push(hit(4, 2, 0, 7.0));
    let k = keep_subband(&scans, &mut hits, 0.0, 1e9);
    assert_eq!(k, 16);
    assert!(hits[..k].iter().all(|h| h.im == 9000 || h.im == 0));
    assert_eq!(hits[k - 1].inten, 7.0);
    // Outside the RT window nothing votes, so nothing is dropped.
    let mut again = hits[..k].to_vec();
    again.push(hit(0, 0, 9250, 1000.0));
    assert_eq!(keep_subband(&scans, &mut again, 500.0, 600.0), 17);
}

/// TIMS-09 (3): the MS1 read keeps to the candidate's 1/K0 window on a scan that carries
/// 1/K0, and reads every peak without a window or without 1/K0.
#[test]
fn ms1_near_im_reads_the_peaks_of_the_mobility_window() {
    let scan = |im: Option<Vec<f32>>| Ms1Scan {
        scan_index: 0,
        rt_seconds: 1.0,
        mz: vec![600.0, 600.001, 700.0],
        intensity: vec![100.0, 900.0, 5.0],
        im,
    };
    let four = [scan(Some(vec![0.90, 1.20, 0.90]))];
    assert_eq!(ms1_near_im(&four, 0, 0, 600.0, 5.0, None), 1000.0);
    assert_eq!(
        ms1_near_im(&four, 0, 0, 600.0, 5.0, Some((0.85, 0.95))),
        100.0
    );
    assert_eq!(ms1_near_im(&four, 0, 0, 600.0, 5.0, Some((1.0, 1.1))), 0.0);
    assert_eq!(
        ms1_xic_im(&four, &[0, 0], 0, 600.0, 5.0, Some((0.85, 0.95))),
        vec![100.0, 100.0]
    );
    let three = [scan(None)];
    assert_eq!(
        ms1_near_im(&three, 0, 0, 600.0, 5.0, Some((0.85, 0.95))),
        1000.0
    );
    assert_eq!(
        ms1_xic_im(&three, &[0], 0, 600.0, 5.0, Some((0.85, 0.95))),
        vec![1000.0]
    );
}
