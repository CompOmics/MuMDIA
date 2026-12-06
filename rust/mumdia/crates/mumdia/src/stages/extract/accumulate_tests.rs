use super::*;
use crate::index::{Candidate, Library};
use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};

/// `n` candidates in one isolation window, each with two fragments, m/z ascending.
fn lib(n: usize) -> Library {
    let mut frag_mz = Vec::with_capacity(2 * n);
    let mut frag_int = Vec::with_capacity(2 * n);
    let mut frag_name_id = Vec::with_capacity(2 * n);
    let mut cands = Vec::with_capacity(n);
    for i in 0..n {
        let start = frag_mz.len();
        // Fragments are shared across candidates on purpose (300.0 + i % 97 * 1.37),
        // so a peak has many claimants and the sub-ranges all see work.
        for k in 0..2 {
            frag_mz.push((300.0 + ((i + 13 * k) % 97) as f64 * 1.37) as f32);
            frag_int.push(0.5 + 0.1 * k as f32);
            frag_name_id.push(k as u16);
        }
        let pmz = 400.0 + i as f64 * 1e-3;
        cands.push(Candidate {
            candidate_id: i as u32,
            base_peptide_id: i as u32,
            peptidoform: String::new(),
            charge: 2,
            precursor_mz: pmz,
            predicted_irt: 0.0,
            is_decoy: false,
            protein: String::new(),
            frag_start: start,
            n_frag: 2,
        });
    }
    Library::from_candidates(
        cands,
        frag_mz,
        frag_int,
        frag_name_id,
        vec!["b".to_string(), "y".to_string()],
    )
}

/// RT-only windows over `n` candidates: what a 3D `run_windows` reads back as.
fn rt_windows(rt_lo: Vec<f64>, rt_hi: Vec<f64>) -> RtWindows {
    RtWindows {
        rt_cal: vec![f64::NAN; rt_lo.len()],
        rt_lo,
        rt_hi,
        im_lo: None,
        im_hi: None,
        im_cal: None,
        fitted_for: None,
        library_fallback: false,
    }
}

fn scans(n_scans: usize, window: IsolationWindow, base: usize) -> Vec<Ms2Scan> {
    (0..n_scans)
        .map(|si| Ms2Scan {
            scan_index: (base + si) as u32,
            rt_seconds: 100.0 + (base + si) as f64,
            window,
            peaks: (0..97)
                .map(|k| Peak {
                    mz: 300.0 + k as f32 * 1.37,
                    intensity: 10.0 + (si + k) as f32,
                })
                .collect(),
            im: None,
        })
        .collect()
}

/// The 1/K0 gate removes exactly the hits whose peak 1/K0 lies outside the candidate's
/// window, leaves every other candidate's hits untouched, and is inert on 3D scans and
/// with the gate off, on the task-local index the streamed path probes and on the global
/// reference alike. The hits carry their peak's 1/K0 (0 on 3D scans).
#[test]
fn the_im_gate_drops_out_of_window_peaks_only() {
    let n = 50;
    let lib = lib(n);
    let idx = FragIndex::build(&lib, 20.0);
    let bins = FragIndex::geometry(&lib, 20.0);
    let stats = LocalIndexStats::default();
    let local = TaskProbe::Local {
        lib: &lib,
        bins: &bins,
        tol_ppm: 20.0,
        stats: &stats,
    };
    let global = TaskProbe::Global(&idx);
    let w = IsolationWindow {
        target_mz: 400.0,
        lower_mz: 400.0 - 1e-9,
        upper_mz: 400.0 + (n - 1) as f64 * 1e-3 + 1e-9,
        im_lower: None,
        im_upper: None,
    };
    let plain = scans(3, w, 0);
    let mut mob = plain.clone();
    for s in &mut mob {
        s.im = Some(vec![1.0; s.peaks.len()]);
    }
    let (lo, hi) = idx.candidate_range(w.lower_mz, w.upper_mz);
    let groups = vec![WinGroup {
        lo_cid: lo,
        hi_cid: hi,
        scans: vec![0, 1, 2],
    }];
    // Candidate 0's 1/K0 window excludes every peak; every other candidate has none.
    let mut win = rt_windows(vec![0.0; n], vec![1e9; n]);
    let mut im_lo = vec![f32::NEG_INFINITY; n];
    let mut im_hi = vec![f32::INFINITY; n];
    (im_lo[0], im_hi[0]) = (0.5, 0.9);
    win.im_lo = Some(im_lo);
    win.im_hi = Some(im_hi);
    win.im_cal = Some(vec![None; n]);
    let mass_off = MassOffset {
        scalar_ppm: 0.0,
        grid_mz: Vec::new(),
        grid_ppm: Vec::new(),
    };
    let cfg = ExtractConfig::default();
    let run = |probe: TaskProbe<'_>, sc: &[Ms2Scan], im_gate: bool| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let mut acc = HitAcc::default();
        let mut chunk = HitStore::default();
        let guard = Guard {
            win: &win,
            im_gate,
            pad: 0.0,
        };
        pool.install(|| {
            // `bound = 0` flushes nothing, so the comparison is over the accumulator.
            let mut sink = |_: Vec<(u32, &mut [Hit])>| -> bool { true };
            accumulate_groups(
                probe, 1, &groups, sc, guard, &mass_off, &cfg, None, 0, None, &mut acc, &mut chunk,
                &mut sink,
            );
        });
        materialize(acc)
    };
    for (probe, what) in [(local, "local"), (global, "global")] {
        let ungated = run(probe, &mob, false);
        assert!(
            ungated.contains_key(&0),
            "{what}: candidate 0 must match ungated"
        );
        assert!(
            ungated.values().flatten().all(|h| h.im == 10_000),
            "{what}: a hit carries its peak's 1/K0 x 1e4"
        );
        let gated = run(probe, &mob, true);
        assert!(
            !gated.contains_key(&0),
            "{what}: candidate 0's window excludes every peak"
        );
        let mut rest = ungated.clone();
        rest.remove(&0);
        assert_eq!(gated, rest, "{what}: other candidates keep their hits");
        let flat = run(probe, &plain, false);
        assert!(
            flat.values().flatten().all(|h| h.im == 0),
            "{what}: 3D hits carry no 1/K0"
        );
        assert_eq!(
            run(probe, &plain, true),
            flat,
            "{what}: 3D scans are not gated"
        );
    }
}

/// The peak's 1/K0 rides in the padding: `Hit` stays 16 bytes, since the hit
/// accumulator is extract's largest transient buffer.
#[test]
fn a_hit_carries_its_mobility_at_no_size_cost() {
    assert_eq!(std::mem::size_of::<Hit>(), 16);
    let im = [0.91234f32, 7.0];
    assert_eq!(peak_hit_im(Some(&im), 0), 9123);
    assert_eq!(
        peak_hit_im(Some(&im), 1),
        u16::MAX,
        "saturates, never wraps"
    );
    assert_eq!(peak_hit_im(None, 0), 0);
}

/// Four isolation windows of `3 * MIN_CANDIDATES_PER_TASK` candidates, three scans each:
/// a two-thread pool probes each window whole, a sixteen-thread pool cuts each into three
/// candidate sub-ranges.
fn four_windows() -> (Library, Vec<Ms2Scan>, Vec<WinGroup>) {
    let per_window = 3 * MIN_CANDIDATES_PER_TASK;
    let lib = lib(4 * per_window);
    let windows: Vec<IsolationWindow> = (0..4)
        .map(|w| {
            let lo = 400.0 + (w * per_window) as f64 * 1e-3;
            IsolationWindow {
                target_mz: lo,
                lower_mz: lo - 1e-9,
                upper_mz: lo + (per_window - 1) as f64 * 1e-3 + 1e-9,
                im_lower: None,
                im_upper: None,
            }
        })
        .collect();
    let mut sc: Vec<Ms2Scan> = Vec::new();
    for w in &windows {
        sc.extend(scans(3, *w, sc.len()));
    }
    let groups: Vec<WinGroup> = windows
        .iter()
        .enumerate()
        .map(|(wi, w)| {
            let (lo, hi) = lib.candidate_range(w.lower_mz, w.upper_mz);
            assert_eq!(
                (hi - lo) as usize,
                per_window,
                "window {wi} must select its own candidates only"
            );
            WinGroup {
                lo_cid: lo,
                hi_cid: hi,
                scans: (wi * 3..wi * 3 + 3).collect(),
            }
        })
        .collect();
    (lib, sc, groups)
}

/// A per-peak claim weighs every claimant of a peak, whatever the pool size: under
/// `winner_predicted_intensity` and `proportional` the streamed path probes each window
/// whole, so sixteen threads hand back what two threads and the global index do, each
/// peak goes to one candidate under the winner, and its shares add up to it under
/// `proportional`. Cut into sub-ranges, each sub-range took a winner and a full set of
/// shares of its own.
#[test]
fn a_per_peak_claim_does_not_depend_on_the_thread_count() {
    let (lib, sc, groups) = four_windows();
    let n = lib.n_candidates();
    let idx = FragIndex::build(&lib, 20.0);
    let bins = FragIndex::geometry(&lib, 20.0);
    let stats = LocalIndexStats::default();
    let local = TaskProbe::Local {
        lib: &lib,
        bins: &bins,
        tol_ppm: 20.0,
        stats: &stats,
    };
    let win = rt_windows(vec![0.0; n], vec![1e9; n]);
    let guard = Guard {
        win: &win,
        im_gate: false,
        pad: 0.0,
    };
    let mass_off = MassOffset {
        scalar_ppm: 0.0,
        grid_mz: Vec::new(),
        grid_ppm: Vec::new(),
    };
    // Each peak's intensity, keyed as a hit records its peak.
    let peak_inten: BTreeMap<(u32, u32), f32> = sc
        .iter()
        .enumerate()
        .flat_map(|(si, s)| {
            s.peaks
                .iter()
                .map(move |pk| ((si as u32, pk.mz.to_bits()), pk.intensity))
        })
        .collect();
    for claim in [PeakClaim::WinnerPredictedIntensity, PeakClaim::Proportional] {
        let cfg = ExtractConfig {
            peak_claim: claim,
            ..ExtractConfig::default()
        };
        let run = |probe: TaskProbe<'_>, threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("thread pool");
            let mut acc = HitAcc::default();
            let mut chunk = HitStore::default();
            pool.install(|| {
                let mut sink = |_: Vec<(u32, &mut [Hit])>| -> bool { true };
                accumulate_groups(
                    probe, 1, &groups, &sc, guard, &mass_off, &cfg, None, 0, None, &mut acc,
                    &mut chunk, &mut sink,
                );
            });
            materialize(acc)
        };
        let whole = run(TaskProbe::Global(&idx), 2);
        let mut per_peak: BTreeMap<(u32, u32), (usize, f32)> = BTreeMap::new();
        for h in whole.values().flatten() {
            let e = per_peak.entry((h.scan, h.obs_mz.to_bits())).or_default();
            e.0 += 1;
            e.1 += h.inten;
        }
        assert!(
            per_peak.len() > 100,
            "{claim:?}: the fixture must claim peaks"
        );
        for (pk, &(hits, sum)) in &per_peak {
            if claim == PeakClaim::WinnerPredictedIntensity {
                assert_eq!(hits, 1, "{claim:?}: peak {pk:?} has one winner");
            } else {
                let i = peak_inten[pk];
                assert!(
                    (sum - i).abs() <= 1e-3 * i,
                    "{claim:?}: peak {pk:?} shares {sum} of {i}"
                );
            }
        }
        for threads in [2, 16] {
            assert_eq!(run(local, threads), whole, "{claim:?}, {threads} threads");
        }
    }
}

/// The destructive `coelution_demix` solves over at most `demix_max_candidates`
/// candidates, as the features' solve does. With a cap of one, the first claimant of the
/// shared peak takes all of it in every scan; without the cap the solve gave every
/// claimant an abundance, and the two twins no peak tells apart split it.
#[test]
fn the_destructive_demix_keeps_to_its_candidate_cap() {
    // Candidates 0 and 1 carry the same two fragments; 2 shares the first one.
    let frag_mz: Vec<f32> = vec![300.0, 310.0, 300.0, 310.0, 300.0, 320.0];
    let cands: Vec<Candidate> = (0..3u32)
        .map(|i| Candidate {
            candidate_id: i,
            base_peptide_id: i,
            peptidoform: String::new(),
            charge: 2,
            precursor_mz: 400.0 + i as f64 * 1e-3,
            predicted_irt: 0.0,
            is_decoy: false,
            protein: String::new(),
            frag_start: 2 * i as usize,
            n_frag: 2,
        })
        .collect();
    let lib = Library::from_candidates(
        cands,
        frag_mz,
        vec![1.0, 0.5, 1.0, 0.5, 1.0, 0.5],
        vec![0, 1, 0, 1, 0, 1],
        vec!["b".to_string(), "y".to_string()],
    );
    let w = IsolationWindow {
        target_mz: 400.0,
        lower_mz: 399.9,
        upper_mz: 400.1,
        im_lower: None,
        im_upper: None,
    };
    let sc: Vec<Ms2Scan> = (0..3)
        .map(|si| Ms2Scan {
            scan_index: si,
            rt_seconds: 100.0 + si as f64,
            window: w,
            peaks: [300.0f32, 310.0, 320.0]
                .iter()
                .map(|&mz| Peak {
                    mz,
                    intensity: 100.0,
                })
                .collect(),
            im: None,
        })
        .collect();
    let idx = FragIndex::build(&lib, 20.0);
    let win = rt_windows(vec![0.0; 3], vec![1e9; 3]);
    let guard = Guard {
        win: &win,
        im_gate: false,
        pad: 0.0,
    };
    let mass_off = MassOffset {
        scalar_ppm: 0.0,
        grid_mz: Vec::new(),
        grid_ppm: Vec::new(),
    };
    let cfg = ExtractConfig {
        peak_claim: PeakClaim::CoelutionDemix,
        demix_max_candidates: 1,
        ..ExtractConfig::default()
    };
    let (acc, _) = extract_twopass_windows(
        Some(&idx),
        &lib,
        &sc,
        &window_groups(&lib, &sc),
        guard,
        &[f64::NAN; 3],
        &[],
        &[],
        &mass_off,
        20.0,
        &cfg,
        None,
        true,
        2.0,
    );
    for si in 0..3u32 {
        let shares: Vec<f32> = acc
            .values()
            .flatten()
            .filter(|h| h.scan == si && h.obs_mz == 300.0)
            .map(|h| h.inten)
            .collect();
        assert_eq!(shares.len(), 3, "scan {si}: three claimants");
        assert_eq!(
            shares.iter().filter(|&&v| v > 0.0).collect::<Vec<_>>(),
            vec![&100.0],
            "scan {si}: one column takes the whole peak, {shares:?}"
        );
    }
}

/// The contested features take the two-pass path, which applies the co-elution claims
/// only, so a per-peak claim beside them is refused instead of dropped.
#[test]
fn a_per_peak_claim_with_the_contested_features_is_refused() {
    use mumdia_core::config::Config;
    let cfg = |claim: &str, contested: bool| {
        Config::from_json(&format!(
            r#"{{"extract": {{"peak_claim": "{claim}", "emit_contested_features": {contested}}}}}"#
        ))
    };
    for claim in ["winner_predicted_intensity", "proportional"] {
        let err = cfg(claim, true).unwrap_err().to_string();
        assert!(err.contains("emit_contested_features"), "{claim}: {err}");
        assert!(cfg(claim, false).is_ok(), "{claim} alone");
    }
    assert!(cfg("none", true).is_ok());
    assert!(cfg("coelution_winner", true).is_ok());
}

/// The candidate-range split inside a window is a partition, so the accumulator it
/// produces must not depend on how many sub-ranges ran: same candidates, same hits, and
/// the same order within each candidate, which is what keeps every downstream float
/// reduction identical.
///
/// The number of sub-ranges per window is `2 * threads / windows`, capped by the band's
/// candidate count, so four windows on a two-thread pool probe each window whole (the
/// pre-change behaviour) and on a sixteen-thread pool split each into three. Note the
/// pool must have at least two threads here: `accumulate_groups` spawns its producer
/// into the pool and consumes on the calling thread, and under `install` that calling
/// thread is one of the pool's own. The engine calls it from the main thread, which is
/// never a pool worker (`build_global`), so a one-thread engine is unaffected.
#[test]
fn candidate_range_split_reproduces_the_unsplit_accumulation() {
    let (lib, sc, groups) = four_windows();
    let n = lib.n_candidates();
    let idx = FragIndex::build(&lib, 20.0);
    let win = rt_windows(vec![0.0; n], vec![1e9; n]);
    let guard = Guard {
        win: &win,
        im_gate: false,
        pad: 0.0,
    };
    let mass_off = MassOffset {
        scalar_ppm: 0.0,
        grid_mz: Vec::new(),
        grid_ppm: Vec::new(),
    };
    let cfg = ExtractConfig::default();
    let bins = FragIndex::geometry(&lib, 20.0);
    let stats = LocalIndexStats::default();
    let local = TaskProbe::Local {
        lib: &lib,
        bins: &bins,
        tol_ppm: 20.0,
        stats: &stats,
    };
    let global = TaskProbe::Global(&idx);

    // Callback for callback: every task shape this fixture produces (each window whole,
    // and cut into 2, 3 and 7 sub-ranges, which covers the grids of the pool sizes
    // below), every scan of the window, every peak. The task-local index must hand the
    // probe exactly the postings the narrowed global index handed it, in the same order,
    // with the same m/z, intensity and ordinal bits.
    let mut n_callbacks = 0usize;
    for g in &groups {
        for pieces in [1u32, 2, 3, 7] {
            let span = g.hi_cid - g.lo_cid;
            for k in 0..pieces {
                let lo = g.lo_cid + span * k / pieces;
                let hi = g.lo_cid + span * (k + 1) / pieces;
                let li = LocalIndex::build(&lib, &bins, 20.0, lo, hi, true);
                let mut np = NarrowedProbe {
                    idx: &idx,
                    nw: idx.window_narrow(lo, hi),
                };
                for &si in &g.scans {
                    for peak in &sc[si].peaks {
                        let mz = peak.mz as f64;
                        let q = mz / mass_off.factor_at(mz);
                        let bin = bins.bin(q) as u32;
                        assert_eq!(bin, idx.bin_of(q), "one geometry");
                        let (mut a, mut b) = (Vec::new(), Vec::new());
                        (&li).probe_binned(q, bin, |c, m, it, f| {
                            a.push((c, m.to_bits(), it.to_bits(), f))
                        });
                        np.probe_binned(q, bin, |c, m, it, f| {
                            b.push((c, m.to_bits(), it.to_bits(), f))
                        });
                        assert_eq!(a, b, "sub-range {lo}..{hi} scan {si} peak m/z {q}");
                        n_callbacks += a.len();
                    }
                }
            }
        }
    }
    assert!(n_callbacks > 10_000, "the comparison must see real traffic");

    // `bound = 0` flushes nothing, so the whole batch stays in the accumulator and the
    // comparison is over the accumulation itself. `flush_all` below runs the same
    // fixture with the flush live.
    let run =
        |probe: TaskProbe<'_>, threads: usize, bound: u32| -> (HitAcc, Vec<(u32, Vec<Hit>)>) {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("thread pool");
            let mut acc = HitAcc::default();
            let mut chunk = HitStore::default();
            let mut flushed: Vec<(u32, Vec<Hit>)> = Vec::new();
            pool.install(|| {
                let mut sink = |c: Vec<(u32, &mut [Hit])>| -> bool {
                    for (cid, hits) in c {
                        flushed.push((cid, hits.to_vec()));
                    }
                    true
                };
                let (_, backlog) = accumulate_groups(
                    // One band in this test, so the probing fan-out is the whole pool.
                    probe, 1, &groups, &sc, guard, &mass_off, &cfg, None, bound, None, &mut acc,
                    &mut chunk, &mut sink,
                );
                // Every store waits at least from its send to its merge.
                assert!(backlog.largest_store_bytes > 0, "{backlog:?}");
                assert!(
                    backlog.high_water_bytes >= backlog.largest_store_bytes,
                    "{backlog:?}"
                );
            });
            (acc, flushed)
        };
    // Two threads: 2 * 2 / 4 windows = one sub-range per window, the unsplit path, over
    // the global index: the reference both probes are held to.
    let (acc, empty) = run(global, 2, 0);
    assert!(empty.is_empty(), "bound 0 must flush nothing");
    let unsplit = materialize(acc);
    assert!(!unsplit.is_empty(), "the fixture must produce hits");
    assert!(
        unsplit.values().any(|v| v.len() > 1),
        "candidates must collect several hits, or hit order proves nothing"
    );
    for (probe, what) in [(global, "global"), (local, "local")] {
        // Up to 2 x threads sub-ranges against a release window of `threads`, so every
        // count but 2 starts most tasks only after earlier sub-ranges merged.
        for threads in [1, 2, 3, 8, 16] {
            let split = materialize(run(probe, threads, 0).0);
            assert_eq!(
                split.len(),
                unsplit.len(),
                "{what}, {threads} threads: candidate count"
            );
            for (cid, hits) in &unsplit {
                assert_eq!(
                    split.get(cid),
                    Some(hits),
                    "{what}, {threads} threads: candidate {cid} hits differ"
                );
            }
        }
    }
    // Flushing per candidate sub-range instead of per batch must deliver exactly the
    // same candidates, ascending, with the same hits in the same order: the sub-range
    // grid is where a candidate becomes final, not where its evidence changes.
    for (probe, threads) in [
        (global, 2),
        (global, 16),
        (local, 2),
        (local, 8),
        (local, 16),
    ] {
        let (acc, flushed) = run(probe, threads, u32::MAX);
        assert_eq!(acc.n_hits(), 0, "{threads} threads: nothing may stay open");
        assert!(
            flushed.windows(2).all(|w| w[0].0 < w[1].0),
            "{threads} threads: flushed candidates must be strictly ascending"
        );
        assert_eq!(
            flushed.len(),
            unsplit.len(),
            "{threads} threads: flushed candidate count"
        );
        for (cid, hits) in &flushed {
            assert_eq!(
                unsplit.get(cid),
                Some(hits),
                "{threads} threads: flushed candidate {cid} hits differ"
            );
        }
    }
}

/// The hit budget (`extract.hit_budget_gib`) moves the schedule and never a flush: at
/// every budget, from one that cuts each sub-range into single candidates probed one task
/// a wave to one past the batch, the flush calls are the unbudgeted ones, call for call,
/// candidate for candidate and hit for hit, and so are the candidates left for a later
/// batch. The flush calls are what the chromatogram chunks, and so the file's bytes,
/// follow.
#[test]
fn the_hit_budget_flushes_the_unbudgeted_batches() {
    let (lib, sc, groups) = four_windows();
    let n = lib.n_candidates();
    let win = rt_windows(vec![0.0; n], vec![1e9; n]);
    let guard = Guard {
        win: &win,
        im_gate: false,
        pad: 0.0,
    };
    let mass_off = MassOffset {
        scalar_ppm: 0.0,
        grid_mz: Vec::new(),
        grid_ppm: Vec::new(),
    };
    let cfg = ExtractConfig::default();
    let bins = FragIndex::geometry(&lib, 20.0);
    let stats = LocalIndexStats::default();
    let probe = TaskProbe::Local {
        lib: &lib,
        bins: &bins,
        tol_ppm: 20.0,
        stats: &stats,
    };
    // One estimated match per candidate: the batch is 4 * 12,288 = 49,152.
    let loads: Vec<f64> = groups
        .iter()
        .map(|g| (g.hi_cid - g.lo_cid) as f64)
        .collect();
    let batch: f64 = loads.iter().sum();
    type Batches = Vec<Vec<(u32, Vec<Hit>)>>;
    let run = |threads: usize, bound: u32, budget: Option<f64>| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool");
        let mut acc = HitAcc::default();
        let mut chunk = HitStore::default();
        let mut batches: Batches = Vec::new();
        pool.install(|| {
            let mut sink = |c: Vec<(u32, &mut [Hit])>| -> bool {
                batches.push(c.into_iter().map(|(cid, h)| (cid, h.to_vec())).collect());
                true
            };
            accumulate_groups(
                probe,
                1,
                &groups,
                &sc,
                guard,
                &mass_off,
                &cfg,
                None,
                bound,
                budget.map(|hits| HitBudget {
                    loads: &loads,
                    hits,
                }),
                &mut acc,
                &mut chunk,
                &mut sink,
            );
        });
        (batches, materialize(acc))
    };
    // Everything final, and a bound inside the last window that keeps 5,000 of its
    // candidates for a later batch.
    let mid = groups[3].lo_cid + 7_000;
    for threads in [2, 16] {
        for bound in [u32::MAX, mid] {
            let (want, left) = run(threads, bound, None);
            let sizes: Vec<usize> = want.iter().map(|b| b.len()).collect();
            assert!(want.len() >= 4, "{threads} threads: chunks {sizes:?}");
            // Two threads probe each window whole: a full batch and a short tail each.
            assert!(
                threads != 2
                    || (want.iter().any(|b| b.len() == CAND_CHUNK)
                        && want.iter().any(|b| b.len() < CAND_CHUNK)),
                "{threads} threads: full batches and short tails, {sizes:?}"
            );
            assert_eq!(left.is_empty(), bound == u32::MAX);
            // A budget of one match cuts every sub-range into single candidates, one
            // task a wave (49,152 of them): run it once, it is the slow one.
            let single = (threads == 2 && bound == mid).then_some(1.0);
            for budget in single
                .into_iter()
                .chain([777.0, 5_000.0, batch - 1.0, batch, 1e12])
            {
                let (got, got_left) = run(threads, bound, Some(budget));
                assert!(
                    got == want,
                    "{threads} threads, bound {bound}, budget {budget}: the flush calls differ"
                );
                assert!(
                    got_left == left,
                    "{threads} threads, bound {bound}, budget {budget}: the open candidates differ"
                );
            }
        }
    }
}

/// Footprint under the hit budget: a batch within it holds what it estimates, a batch
/// past it the budget plus the tail of `CAND_CHUNK` candidates a piece may leave, or a
/// whole window under a per-peak claim when that is wider; the auto budget is off below
/// the floor and a set one is split among the bands in flight.
#[test]
fn the_footprint_holds_the_hit_budget() {
    let load = |hits: f64| WindowLoad {
        lower_mz: 400.0,
        upper_mz: 410.0,
        scans: 100,
        candidates: 100_000,
        hits,
    };
    let loads = || vec![load(4e8), load(2e8), load(1e8), load(1e8)];
    let fp = |budget: Option<f64>, per_peak: bool| {
        Footprint::of(loads(), true, 2, 400, budget, per_peak, 0.0, None)
    };
    assert_eq!(
        fp(None, false).resident_hits,
        6e8,
        "the largest batch of two"
    );
    assert_eq!(fp(Some(1e9), false).resident_hits, 6e8, "within the budget");
    let tail = CAND_CHUNK as f64 * 4e8 / 1e5;
    assert_eq!(
        fp(Some(1e8), false).resident_hits,
        1e8 + tail,
        "the budget plus a tail"
    );
    assert_eq!(
        fp(Some(1e8), true).resident_hits,
        4e8 + tail,
        "a window is not cut"
    );
    let unbudgeted = Footprint::of(loads(), false, 2, 400, Some(1e8), false, 0.0, None);
    assert_eq!(
        unbudgeted.resident_hits, 8e8,
        "the whole run off the streamed path"
    );
    // The corrected estimate reads every window `FOOTPRINT_UNDERREAD` times higher, and
    // the budget, in collected matches, then binds on the corrected batch.
    let u = FOOTPRINT_UNDERREAD;
    assert_eq!(fp(None, false).corrected_hits, u * 6e8);
    assert_eq!(fp(Some(1e10), false).corrected_hits, u * 6e8);
    assert_eq!(fp(Some(5e8), false).corrected_hits, 5e8 + u * tail);
    let with_loaded = Footprint::of(loads(), true, 2, 400, None, false, 3.0 * GIB, None);
    assert_eq!(
        with_loaded.corrected_bytes(),
        3.0 * GIB + u * 6e8 * FOOTPRINT_HIT_BYTES
    );

    let cfg = |gib: Option<f64>| ExtractConfig {
        hit_budget_gib: gib,
        ..ExtractConfig::default()
    };
    assert_eq!(hit_budget(&cfg(None), 1, None, 0.0), None, "off by default");
    assert_eq!(hit_budget(&cfg(Some(0.0)), 1, None, 0.0), None, "0 is off");
    assert_eq!(
        hit_budget(&cfg(Some(10.0)), 4, None, 0.0),
        Some(10.0 * GIB / 4.0 / FOOTPRINT_HIT_BYTES),
        "a band's share"
    );
    // A memory budget leaves the hit store what the loaded bytes do not take.
    assert_eq!(
        hit_budget(&cfg(None), 1, Some(40.0 * GIB), 15.0 * GIB),
        Some(25.0 * GIB / FOOTPRINT_HIT_BYTES)
    );
    assert_eq!(
        hit_budget(&cfg(Some(8.0)), 1, Some(40.0 * GIB), 15.0 * GIB),
        Some(8.0 * GIB / FOOTPRINT_HIT_BYTES),
        "the smaller of the two"
    );
    assert_eq!(
        hit_budget(&cfg(None), 1, Some(10.0 * GIB), 15.0 * GIB),
        Some(MEMORY_BUDGET_MIN_HITS_GIB * GIB / FOOTPRINT_HIT_BYTES),
        "never below the floor"
    );
}

/// `extract.memory_budget_gib`: off unless set; a number is this extraction's, split
/// among the bands in flight; `"auto"` a share of the memory the process can count on,
/// split among the chains in flight as well.
#[test]
fn the_memory_budget_is_a_share() {
    let gib = |n: u64| Some(n << 30);
    assert_eq!(memory_budget_of(MemoryBudget::Off, 1, 1, || gib(100)), None);
    assert_eq!(
        memory_budget_of(MemoryBudget::Gib(48.0), 4, 3, || gib(100)),
        Some((4.0 * GIB, false)),
        "a number is split among the bands and the chains"
    );
    assert_eq!(
        memory_budget_of(MemoryBudget::Auto, 2, 3, || gib(600)),
        Some((600.0 * GIB * MEMORY_BUDGET_AUTO_SHARE / 6.0, true))
    );
    assert_eq!(memory_budget_of(MemoryBudget::Auto, 1, 1, || None), None);

    // The guard: past an explicit budget a refusal, past `auto` a warning.
    let load = WindowLoad {
        lower_mz: 400.0,
        upper_mz: 410.0,
        scans: 100,
        candidates: 100_000,
        hits: 1e6,
    };
    let fp = |memory| {
        Footprint::of(
            vec![load.clone()],
            true,
            1,
            100,
            None,
            false,
            4.0 * GIB,
            memory,
        )
    };
    // The machine-memory ceiling of `max_footprint_gib` off, so a small CI runner does not
    // refuse the 36 GiB hit store below.
    let c = ExtractConfig {
        max_footprint_gib: Some(0.0),
        ..ExtractConfig::default()
    };
    assert!(check_footprint(&fp(Some((8.0 * GIB, false))), &c, 1, false).is_ok());
    // A hit budget derived from the budget beside the loaded bytes and the tail fits it.
    let big = WindowLoad {
        hits: 4e9,
        ..load.clone()
    };
    let tail = FOOTPRINT_UNDERREAD * CAND_CHUNK as f64 * 4e9 / 1e5 * FOOTPRINT_HIT_BYTES;
    let budget = 40.0 * GIB;
    let h = hit_budget(&c, 1, Some(budget), 4.0 * GIB + tail);
    let fit = Footprint::of(
        vec![big],
        true,
        1,
        100,
        h,
        false,
        4.0 * GIB,
        Some((budget, false)),
    );
    assert!(fit.corrected_bytes() <= budget * (1.0 + 1e-9));
    assert!(check_footprint(&fit, &c, 1, false).is_ok());
    let err = check_footprint(&fp(Some((2.0 * GIB, false))), &c, 1, false).unwrap_err();
    assert!(
        err.to_string().contains("extract.memory_budget_gib"),
        "{err}"
    );
    assert!(check_footprint(&fp(Some((2.0 * GIB, true))), &c, 1, false).is_ok());
}

/// Every footprint refusal names isolation-window groups on spectra without 1/K0, with
/// the wording it always had, and never on spectra that carry 1/K0, where grouped runs are
/// refused (issue #350).
#[test]
fn footprint_refusals_name_bands_only_without_im() {
    let load = WindowLoad {
        lower_mz: 400.0,
        upper_mz: 410.0,
        scans: 100,
        candidates: 100_000,
        hits: 1e9,
    };
    let fp = |streamed, memory| {
        Footprint::of(
            vec![load.clone()],
            streamed,
            4,
            1000,
            None,
            false,
            4.0 * GIB,
            memory,
        )
    };
    const BANDS: &str = "search the run in isolation-window groups (groups.window_groups), \
                             each of which holds a band of the library";
    let err = |fp: &Footprint, c: &ExtractConfig, has_im| {
        check_footprint(fp, c, 1, has_im).unwrap_err().to_string()
    };
    // Past an explicit memory budget.
    let off = ExtractConfig {
        max_footprint_gib: Some(0.0),
        ..ExtractConfig::default()
    };
    let budget = fp(true, Some((2.0 * GIB, false)));
    assert!(err(&budget, &off, false).contains(&format!(
        "Raise the budget, {BANDS}, or set extract.memory_budget_gib to \"auto\""
    )));
    let e = err(&budget, &off, true);
    assert!(!e.contains("window_groups"), "{e}");
    assert!(
        e.contains("Raise the budget, or set extract.memory_budget_gib to \"auto\""),
        "{e}"
    );
    // Past the ceiling on the streamed path.
    let ceiling = ExtractConfig {
        max_footprint_gib: Some(1.0),
        ..ExtractConfig::default()
    };
    assert!(err(&fp(true, None), &ceiling, false).contains(&format!(
        "Lower extract.hit_budget_gib or extract.windows_in_flight (now 4), or {BANDS}."
    )));
    let e = err(&fp(true, None), &ceiling, true);
    assert!(!e.contains("window_groups"), "{e}");
    assert!(e.contains("or set extract.memory_budget_gib"), "{e}");
    // Past the ceiling on a path that holds the whole run.
    let whole = ExtractConfig {
        emit_contested_features: true,
        ..ceiling
    };
    assert!(err(&fp(false, None), &whole, false)
        .contains(&format!("does not bound: leave that off, or {BANDS}.")));
    let e = err(&fp(false, None), &whole, true);
    assert!(!e.contains("window_groups"), "{e}");
    assert!(e.contains("does not bound: leave that off."), "{e}");
}

/// diaPASEF slots share an m/z range, so several windows cover one candidate range and
/// their tasks share one index. The hits must be those of the global reference, which
/// narrows per task, at every pool size, and fewer indexes are built than tasks run.
#[test]
fn windows_over_one_candidate_range_share_an_index() {
    let (lib, sc, four) = four_windows();
    // Each window split into two slots of the same m/z range, scans 1 and 2 apart.
    let groups: Vec<WinGroup> = four
        .iter()
        .flat_map(|g| {
            [
                WinGroup {
                    lo_cid: g.lo_cid,
                    hi_cid: g.hi_cid,
                    scans: vec![g.scans[0]],
                },
                WinGroup {
                    lo_cid: g.lo_cid,
                    hi_cid: g.hi_cid,
                    scans: g.scans[1..].to_vec(),
                },
            ]
        })
        .collect();
    let n = lib.n_candidates();
    let idx = FragIndex::build(&lib, 20.0);
    let bins = FragIndex::geometry(&lib, 20.0);
    let win = rt_windows(vec![0.0; n], vec![1e9; n]);
    let guard = Guard {
        win: &win,
        im_gate: false,
        pad: 0.0,
    };
    let mass_off = MassOffset {
        scalar_ppm: 0.0,
        grid_mz: Vec::new(),
        grid_ppm: Vec::new(),
    };
    let cfg = ExtractConfig::default();
    // One estimated match per candidate, so a budget below the batch cuts it into waves.
    let loads: Vec<f64> = groups
        .iter()
        .map(|g| (g.hi_cid - g.lo_cid) as f64)
        .collect();
    let run = |probe: TaskProbe<'_>, threads: usize, budget: Option<f64>| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool");
        let mut acc = HitAcc::default();
        let mut chunk = HitStore::default();
        pool.install(|| {
            let mut sink = |_: Vec<(u32, &mut [Hit])>| -> bool { true };
            accumulate_groups(
                probe,
                1,
                &groups,
                &sc,
                guard,
                &mass_off,
                &cfg,
                None,
                0,
                budget.map(|hits| HitBudget {
                    loads: &loads,
                    hits,
                }),
                &mut acc,
                &mut chunk,
                &mut sink,
            );
        });
        materialize(acc)
    };
    let want = run(TaskProbe::Global(&idx), 2, None);
    assert!(want.values().any(|v| v.len() > 1));
    // Unbudgeted, and under a hit budget that cuts the batch into pieces and waves: a
    // slot's tasks can then straddle two waves.
    for budget in [None, Some(777.0), Some(5_000.0)] {
        for threads in [2, 8, 16] {
            let stats = LocalIndexStats::default();
            let local = TaskProbe::Local {
                lib: &lib,
                bins: &bins,
                tol_ppm: 20.0,
                stats: &stats,
            };
            assert_eq!(
                run(local, threads, budget),
                want,
                "{threads} threads, budget {budget:?}"
            );
            use std::sync::atomic::Ordering::Relaxed;
            let (tasks, builds) = (stats.tasks.load(Relaxed), stats.builds.load(Relaxed));
            assert_eq!(
                tasks,
                2 * builds,
                "{threads} threads, budget {budget:?}: two slots per index"
            );
        }
    }
}

/// Without a per-peak claim a task pushes each match as the probe reports it instead of
/// collecting a peak's claimants and trace-pad matches first. The candidates' hits, and
/// their order within each candidate, are the same, with a trace pad that puts some
/// candidates' matches in the pad and others' in the window at the same peak.
#[test]
fn pushing_matches_directly_groups_to_the_same_hits() {
    let n = 50;
    let lib = lib(n);
    let bins = FragIndex::geometry(&lib, 20.0);
    let w = IsolationWindow {
        target_mz: 400.0,
        lower_mz: 400.0 - 1e-9,
        upper_mz: 400.0 + (n - 1) as f64 * 1e-3 + 1e-9,
        im_lower: None,
        im_upper: None,
    };
    let sc = scans(4, w, 0);
    // Even candidates admit scan 1 only (RT 101), odd ones every scan, so with a 1.5 s pad
    // the even candidates take scans 0 and 2 from the pad.
    let rt_lo: Vec<f64> = (0..n)
        .map(|c| if c % 2 == 0 { 100.5 } else { 0.0 })
        .collect();
    let rt_hi: Vec<f64> = (0..n)
        .map(|c| if c % 2 == 0 { 101.5 } else { 1e9 })
        .collect();
    let win = rt_windows(rt_lo, rt_hi);
    let guard = Guard {
        win: &win,
        im_gate: false,
        pad: 1.5,
    };
    let mass_off = MassOffset {
        scalar_ppm: 0.0,
        grid_mz: Vec::new(),
        grid_ppm: Vec::new(),
    };
    let cfg = ExtractConfig::default();
    let mut restrict = CandMask::new(n);
    for c in (0..n as u32).filter(|c| c % 5 != 3) {
        restrict.insert(c);
    }
    let ids: Vec<usize> = (0..sc.len()).collect();
    for allow in [None, Some(&restrict)] {
        let ix = LocalIndex::build(&lib, &bins, 20.0, 0, n as u32, true);
        let task = |per_peak: bool| ProbeTask {
            ids: &ids,
            scans: &sc,
            guard,
            mass_off: &mass_off,
            cfg: &cfg,
            restrict: allow,
            bins: &bins,
            lo: 0,
            hi: n as u32,
            per_peak,
        };
        let buffered = task(true).run(&mut &ix);
        let direct = task(false).run(&mut &ix);
        assert_eq!(direct.cids, buffered.cids);
        assert_eq!(direct.offs, buffered.offs);
        assert_eq!(direct.hits, buffered.hits);
        assert!(buffered.cids.len() > 10 && buffered.hits.len() > 100);
        // The pad is in play: an even candidate holds hits of scans its window excludes.
        assert!(buffered
            .cids
            .iter()
            .enumerate()
            .any(|(i, &c)| c % 2 == 0 && buffered.slice(i).iter().any(|h| h.scan != 1)));
    }
}

/// Flush the whole accumulator through the chunked gather the driver uses, and read the
/// CSR back as the `HashMap<u32, Vec<Hit>>` the accumulator used to be. This is the
/// assertion that the flat layout hands the per-candidate pass the same sequences: the
/// gather, the CSR spine and `slices_mut` all sit between `accumulate_groups` and
/// `per_candidate` in production.
fn materialize(mut acc: HitAcc) -> BTreeMap<u32, Vec<Hit>> {
    let mut out: BTreeMap<u32, Vec<Hit>> = BTreeMap::new();
    let mut chunk = HitStore::default();
    let mut last: Option<u32> = None;
    loop {
        // A small chunk on purpose, so several gathers run and their boundaries are
        // exercised against a fixture with far more candidates than that.
        gather_chunk(&mut acc.runs, u32::MAX, 512, &mut chunk);
        if chunk.is_empty() {
            break;
        }
        assert_eq!(
            chunk.offs.len(),
            chunk.cids.len() + 1,
            "the CSR spine must have one offset per candidate plus the terminator"
        );
        assert_eq!(
            *chunk.offs.last().expect("offs is never empty"),
            chunk.hits.len(),
            "the last offset must be the hit count"
        );
        for (cid, hits) in chunk.slices_mut() {
            assert!(
                last.map(|l| l < cid).unwrap_or(true),
                "candidates must be gathered strictly ascending"
            );
            last = Some(cid);
            assert!(!hits.is_empty(), "an empty segment must not be emitted");
            out.insert(cid, hits.to_vec());
        }
        acc.compact();
    }
    out
}

/// The counting sort is the step that replaces "push onto this candidate's Vec", so it
/// must reproduce that exactly: same candidates, and each candidate's hits in arrival
/// order. Built here against the naive per-candidate accumulation it replaced.
#[test]
fn grouping_reproduces_per_candidate_push_order() {
    let (lo, hi) = (10u32, 23u32);
    let mut cid: Vec<u32> = Vec::new();
    let mut hits: Vec<Hit> = Vec::new();
    let mut reference: BTreeMap<u32, Vec<Hit>> = BTreeMap::new();
    // Interleaved candidates, several repeats, and some candidates of the span never
    // touched (11, 12 and 22 stay empty), which is what the occupancy scan must skip.
    for i in 0..200u32 {
        let c = lo + ((i * 7) % 11) + if i % 5 == 0 { 2 } else { 0 };
        let c = c.min(hi - 1);
        let h = Hit {
            scan: i,
            frag: (i % 6) as u16,
            inten: 1.0 + i as f32,
            obs_mz: 300.0 + i as f32 * 0.01,
            im: 0,
        };
        cid.push(c);
        hits.push(h);
        reference.entry(c).or_default().push(h);
    }
    let (cids, offs) = group_hits_by_candidate(lo, hi, &mut cid, &mut hits);
    let store = HitStore { cids, offs, hits };
    assert_eq!(
        store.len(),
        reference.len(),
        "every candidate with a hit must own a segment, and no other"
    );
    for (i, (&rc, rhits)) in reference.iter().enumerate() {
        assert_eq!(store.cids[i], rc, "segment {i} candidate");
        assert_eq!(store.slice(i), rhits.as_slice(), "candidate {rc} hit order");
    }
}

/// A candidate seen in several windows keeps window order: the windows' runs are
/// appended to the accumulator in window order, and the gather concatenates a
/// candidate's segments run by run.
#[test]
fn gather_concatenates_a_candidate_across_runs_in_window_order() {
    let h = |scan: u32| Hit {
        scan,
        frag: 0,
        inten: 1.0,
        obs_mz: 300.0,
        im: 0,
    };
    let mut a = HitStore::default();
    a.push_segment(4, &[h(1), h(2)]);
    a.push_segment(9, &[h(3)]);
    let mut b = HitStore::default();
    b.push_segment(4, &[h(4)]);
    b.push_segment(7, &[h(5)]);
    let mut acc = HitAcc {
        runs: vec![HitRun::new(vec![a]), HitRun::new(vec![b])],
    };
    let mut out = HitStore::default();
    gather_chunk(&mut acc.runs, u32::MAX, usize::MAX, &mut out);
    assert_eq!(out.cids, vec![4, 7, 9]);
    assert_eq!(
        out.slice(0).iter().map(|x| x.scan).collect::<Vec<_>>(),
        vec![1, 2, 4],
        "the earlier window's hits must come first"
    );
    assert_eq!(out.slice(1).iter().map(|x| x.scan).collect::<Vec<_>>(), [5]);
    assert_eq!(out.slice(2).iter().map(|x| x.scan).collect::<Vec<_>>(), [3]);
}

/// `bound` is the only thing holding a candidate back, and what it holds back must
/// still be there, in order, for the next flush.
#[test]
fn gather_stops_at_the_bound_and_keeps_the_rest() {
    let h = |scan: u32| Hit {
        scan,
        frag: 0,
        inten: 1.0,
        obs_mz: 300.0,
        im: 0,
    };
    let mut a = HitStore::default();
    for c in [2u32, 5, 8, 11] {
        a.push_segment(c, &[h(c)]);
    }
    let mut acc = HitAcc {
        runs: vec![HitRun::new(vec![a])],
    };
    let mut out = HitStore::default();
    gather_chunk(&mut acc.runs, 8, usize::MAX, &mut out);
    assert_eq!(out.cids, vec![2, 5]);
    assert_eq!(acc.n_hits(), 2, "8 and 11 stay open");
    acc.compact();
    gather_chunk(&mut acc.runs, u32::MAX, usize::MAX, &mut out);
    assert_eq!(out.cids, vec![8, 11]);
    assert_eq!(acc.n_hits(), 0);
}

/// The zero-copy flush hands over exactly the batches the gathering flush builds: the
/// same candidates in the same calls, the same hits in the same order, and it leaves the
/// runs holding the same remainder. Randomised over runs with disjoint and overlapping
/// candidates, several parts, empty stores, bounds inside and past the runs and small
/// chunk caps, so every branch of `single_run_span` is taken.
#[test]
fn the_zero_copy_flush_hands_over_the_batches_the_gather_builds() {
    let mut state = 0x2e40_u64;
    let mut next = move |m: u64| -> u64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % m.max(1)
    };
    let mut n_zero_copy_batches = 0usize;
    for case in 0..400 {
        // One recipe, built twice: `HitStore` is not `Clone`, on purpose.
        let n_runs = 1 + next(4) as usize;
        let mut recipe: Vec<Vec<Vec<(u32, u32)>>> = Vec::new(); // run -> part -> (cid, n)
        for _ in 0..n_runs {
            let n_parts = 1 + next(3) as usize;
            let mut c = next(20) as u32;
            let mut parts = Vec::new();
            for _ in 0..n_parts {
                let mut part = Vec::new();
                for _ in 0..next(12) {
                    part.push((c, 1 + next(3) as u32));
                    c += 1 + next(3) as u32;
                }
                parts.push(part);
            }
            recipe.push(parts);
        }
        let build = || -> Vec<HitRun> {
            let mut scan = 0u32;
            recipe
                .iter()
                .map(|parts| {
                    let stores = parts
                        .iter()
                        .map(|part| {
                            let mut st = HitStore::default();
                            for &(cid, n) in part {
                                let hits: Vec<Hit> = (0..n)
                                    .map(|_| {
                                        scan += 1;
                                        Hit {
                                            scan,
                                            frag: (scan % 7) as u16,
                                            inten: scan as f32,
                                            obs_mz: 300.0,
                                            im: 0,
                                        }
                                    })
                                    .collect();
                                st.push_segment(cid, &hits);
                            }
                            st
                        })
                        .collect();
                    HitRun::new(stores)
                })
                .collect()
        };
        let bound = [u32::MAX, next(60) as u32, 0][case % 3];
        let cap = 1 + next(6) as usize;
        let outcome = |zero_copy: bool| {
            let mut runs = build();
            let mut chunk = HitStore::default();
            let mut batches: Vec<Vec<(u32, Vec<Hit>)>> = Vec::new();
            let mut sink = |c: Vec<(u32, &mut [Hit])>| -> bool {
                batches.push(c.into_iter().map(|(cid, h)| (cid, h.to_vec())).collect());
                true
            };
            let stopped = flush_below(
                &mut runs, bound, cap, false, zero_copy, &mut chunk, &mut sink,
            );
            assert!(!stopped);
            let mut rest = HitStore::default();
            gather_chunk(&mut runs, u32::MAX, usize::MAX, &mut rest);
            let rest: Vec<(u32, Vec<Hit>)> = rest
                .slices_mut()
                .into_iter()
                .map(|(c, h)| (c, h.to_vec()))
                .collect();
            (batches, rest)
        };
        let reference = outcome(false);
        let candidate = outcome(true);
        assert_eq!(
            candidate, reference,
            "case {case}: bound {bound}, cap {cap}"
        );
        // Whether the first batch of this case is one the zero-copy path takes.
        if single_run_span(&build(), bound, cap).is_some() {
            n_zero_copy_batches += 1;
        }
    }
    assert!(
        n_zero_copy_batches > 50,
        "the zero-copy branch must be exercised ({n_zero_copy_batches} cases)"
    );
}

/// Compaction chains runs that share no candidate and merges the rest in window order:
/// either way the accumulator reads as before, candidate for candidate and hit for hit.
#[test]
fn compaction_keeps_every_candidates_hit_order() {
    let h = |scan: u32| Hit {
        scan,
        frag: 0,
        inten: 1.0,
        obs_mz: 300.0,
        im: 0,
    };
    let store = |cids: &[u32], base: u32| {
        let mut s = HitStore::default();
        for &c in cids {
            s.push_segment(c, &[h(base + c), h(base + c + 1000)]);
        }
        s
    };
    // Disjoint: a partly gathered tail, then a later window's runs out of order.
    // Overlapping: candidate 5 in both windows, whose order must hold.
    for (a, b, chained) in [
        (vec![1u32, 2, 3, 5], vec![7u32, 9], true),
        (vec![7, 9], vec![1, 2, 3, 5], true),
        (vec![1, 2, 3, 5], vec![5, 9], false),
    ] {
        let build = || {
            let mut acc = HitAcc {
                runs: vec![
                    HitRun::new(vec![store(&a, 0)]),
                    HitRun::new(vec![store(&b, 100)]),
                ],
            };
            let mut first = HitStore::default();
            gather_chunk(&mut acc.runs, 2, usize::MAX, &mut first);
            acc
        };
        let want = materialize(build());
        let mut acc = build();
        acc.compact();
        assert_eq!(acc.runs.len(), 1, "{a:?} {b:?}");
        assert_eq!(acc.runs[0].parts.len() > 1, chained, "{a:?} {b:?}");
        assert_eq!(materialize(acc), want, "{a:?} {b:?}");
    }
}

/// The chunk cap is a flush-size limit, not a filter: chunking must not lose or
/// reorder a candidate.
#[test]
fn gather_chunking_partitions_the_accumulator() {
    let h = |scan: u32| Hit {
        scan,
        frag: 0,
        inten: 1.0,
        obs_mz: 300.0,
        im: 0,
    };
    let mut a = HitStore::default();
    for c in 0..50u32 {
        a.push_segment(c, &[h(2 * c), h(2 * c + 1)]);
    }
    let mut acc = HitAcc {
        runs: vec![HitRun::new(vec![a])],
    };
    let mut seen: Vec<u32> = Vec::new();
    let mut out = HitStore::default();
    loop {
        gather_chunk(&mut acc.runs, u32::MAX, 7, &mut out);
        if out.is_empty() {
            break;
        }
        assert!(out.len() <= 7, "the chunk cap must bind");
        seen.extend_from_slice(&out.cids);
        acc.compact();
    }
    assert_eq!(seen, (0..50u32).collect::<Vec<_>>());
}
