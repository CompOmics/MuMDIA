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
    let n = rt_lo.len();
    RtWindows::from_vecs(vec![f64::NAN; n], rt_lo, rt_hi, None, None, None)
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
    let mut im_lo = vec![f32::NEG_INFINITY; n];
    let mut im_hi = vec![f32::INFINITY; n];
    (im_lo[0], im_hi[0]) = (0.5, 0.9);
    let win = RtWindows::from_vecs(
        vec![f64::NAN; n],
        vec![0.0; n],
        vec![1e9; n],
        Some(im_lo),
        Some(im_hi),
        Some(vec![None; n]),
    );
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
    assert_eq!(peak_hit_im(Some(crate::spectra::ScanIm::F32(&im)), 0), 9123);
    assert_eq!(
        peak_hit_im(Some(crate::spectra::ScanIm::F32(&im)), 1),
        u16::MAX,
        "saturates, never wraps"
    );
    assert_eq!(peak_hit_im(None, 0), 0);
}

/// Four isolation windows of `3 * MIN_CANDIDATES_PER_TASK` candidates, three scans each:
/// a two-thread pool probes each window whole, a sixteen-thread pool cuts each into three
/// candidate sub-ranges.
fn four_windows() -> (Library, Vec<Ms2Scan>, Vec<WinGroup>) {
    four_windows_of(3 * MIN_CANDIDATES_PER_TASK)
}

fn four_windows_of(per_window: usize) -> (Library, Vec<Ms2Scan>, Vec<WinGroup>) {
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
        &[][..] as &[Ms1Scan],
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
/// every budget, from one that cuts each sub-range into single candidates probed one at a
/// time to one past the batch, the flush calls are the unbudgeted ones, call for call,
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
                    scale: 1.0,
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
            // task each (49,152 of them): run it once, it is the slow one.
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
    let load = |idx: u32, hits: f64| WindowLoad {
        lower_mz: 400.0,
        upper_mz: 410.0,
        scans: 100,
        candidates: 100_000,
        lo_cid: idx * 100_000,
        hi_cid: (idx + 1) * 100_000,
        hits,
    };
    let loads = || vec![load(0, 4e8), load(1, 2e8), load(2, 1e8), load(3, 1e8)];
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
    assert_eq!(
        hit_budget(&cfg(None), 1, 1, None, 0.0),
        None,
        "off by default"
    );
    assert_eq!(
        hit_budget(&cfg(Some(0.0)), 1, 1, None, 0.0),
        None,
        "0 is off"
    );
    assert_eq!(
        hit_budget(&cfg(Some(10.0)), 4, 1, None, 0.0),
        Some(10.0 * GIB / 4.0 / FOOTPRINT_HIT_BYTES),
        "a band's share"
    );
    // A memory budget leaves the hit store what the loaded bytes do not take.
    assert_eq!(
        hit_budget(&cfg(None), 1, 1, Some((40.0 * GIB, false)), 15.0 * GIB),
        Some(25.0 * GIB / FOOTPRINT_HIT_BYTES)
    );
    assert_eq!(
        hit_budget(&cfg(Some(8.0)), 1, 1, Some((40.0 * GIB, false)), 15.0 * GIB),
        Some(8.0 * GIB / FOOTPRINT_HIT_BYTES),
        "the smaller of the two"
    );
    assert_eq!(
        hit_budget(&cfg(None), 1, 1, Some((10.0 * GIB, false)), 15.0 * GIB),
        Some(MEMORY_BUDGET_MIN_HITS_GIB * GIB / FOOTPRINT_HIT_BYTES),
        "never below the floor"
    );
    // An `"auto"` budget is capped for the process, whatever the host holds, and split among
    // its bands and chains; a number of the user's in either key is not.
    let auto = |gib: Option<f64>, bands, chains| {
        hit_budget(
            &cfg(gib),
            bands,
            chains,
            Some((1400.0 * GIB, true)),
            65.0 * GIB,
        )
        .map(|h| h * FOOTPRINT_HIT_BYTES / GIB)
    };
    assert_eq!(auto(None, 1, 1), Some(AUTO_HIT_CAP_GIB));
    assert_eq!(auto(Some(0.0), 2, 4), Some(AUTO_HIT_CAP_GIB / 8.0));
    assert_eq!(auto(None, 24, 8), Some(MEMORY_BUDGET_MIN_HITS_GIB));
    assert_eq!(auto(Some(100.0), 1, 1), Some(100.0));
    assert_eq!(
        hit_budget(&cfg(None), 1, 1, Some((1400.0 * GIB, false)), 0.0),
        Some(1400.0 * GIB / FOOTPRINT_HIT_BYTES)
    );
    assert_eq!(
        hit_budget(&cfg(None), 1, 1, Some((12.0 * GIB, true)), 4.0 * GIB),
        Some(8.0 * GIB / FOOTPRINT_HIT_BYTES),
        "a small host's own limit stays below the cap"
    );
}

/// An estimate ten times too low plans a batch as if it fitted its budget. The stores that
/// come back show the ratio, so the finished matches waiting for a slow flush stay near the
/// budget, and the flush calls are those of the unbudgeted batch.
#[test]
fn a_low_estimate_keeps_the_backlog_near_the_budget() {
    let (lib, sc, groups) = four_windows_of(16 * MIN_CANDIDATES_PER_TASK);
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
    let run = |threads: usize, budget: Option<HitBudget<'_>>| {
        let stats = LocalIndexStats::default();
        let probe = TaskProbe::Local {
            lib: &lib,
            bins: &bins,
            tol_ppm: 20.0,
            stats: &stats,
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool");
        let mut batches: Vec<Vec<(u32, Vec<Hit>)>> = Vec::new();
        let (stopped, backlog) = pool.install(|| {
            let mut sink = |c: Vec<(u32, &mut [Hit])>| -> bool {
                batches.push(c.into_iter().map(|(cid, h)| (cid, h.to_vec())).collect());
                std::thread::sleep(std::time::Duration::from_millis(10));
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
                u32::MAX,
                budget,
                &mut HitAcc::default(),
                &mut HitStore::default(),
                &mut sink,
            )
        });
        assert!(!stopped);
        (batches, backlog)
    };
    let hits_in = |b: &[Vec<(u32, Vec<Hit>)>], g: &WinGroup| -> f64 {
        b.iter()
            .flatten()
            .filter(|(c, _)| (g.lo_cid..g.hi_cid).contains(c))
            .map(|(_, h)| h.len() as f64)
            .sum()
    };
    for threads in [1, 4, 16] {
        let (want, _) = run(threads, None);
        let loads: Vec<f64> = groups.iter().map(|g| hits_in(&want, g) / 10.0).collect();
        let collected = 10.0 * loads.iter().sum::<f64>();
        assert!(collected > 1e5, "the fixture must produce hits");
        // Just above the estimate (not cut), and a quarter of it (cut).
        for hits in [collected / 9.0, collected / 40.0] {
            let budget = HitBudget {
                loads: &loads,
                hits,
                scale: 1.0,
            };
            let (got, backlog) = run(threads, Some(budget));
            assert!(got == want, "{threads} threads, budget {hits}: flush calls");
            // The start commits a quarter of the budget at a tenth of its size; the next
            // unit's tasks run whatever the budget (a window's edge gives it two).
            let bound = 1.5 * hits * FOOTPRINT_HIT_BYTES + 2.0 * backlog.largest_store_bytes as f64;
            assert!(
                (backlog.high_water_bytes as f64) <= bound,
                "{threads} threads, budget {hits}: {backlog:?} over {bound}"
            );
        }
    }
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
        lo_cid: 0,
        hi_cid: 100_000,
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
    let h = hit_budget(&c, 1, 1, Some((budget, false)), 4.0 * GIB + tail);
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
        lo_cid: 0,
        hi_cid: 100_000,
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
    // One estimated match per candidate, so a budget below the batch cuts it.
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
                    scale: 1.0,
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
    // Unbudgeted, and under a hit budget that cuts the batch into pieces.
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

fn hit_bits(store: &HitStore) -> Vec<(u32, u32, u16, u32, u32, u16)> {
    let mut out = Vec::with_capacity(store.hits.len());
    for i in 0..store.cids.len() {
        let cid = store.cids[i];
        let a = store.offs[i];
        let b = store.offs[i + 1];
        for h in &store.hits[a..b] {
            out.push((
                cid,
                h.scan,
                h.frag,
                h.inten.to_bits(),
                h.obs_mz.to_bits(),
                h.im,
            ));
        }
    }
    out
}

fn collect_all_hits<S: Ms2Source + ?Sized>(
    probe: TaskProbe<'_>,
    groups: &[WinGroup],
    sc: &S,
    guard: Guard<'_>,
    mass_off: &MassOffset,
    cfg: &ExtractConfig,
    restrict: Option<&CandMask>,
) -> Vec<(u32, u32, u16, u32, u32, u16)> {
    let mut acc = HitAcc::default();
    let mut chunk = HitStore::default();
    let mut out = Vec::new();
    let mut flush = |c: Vec<(u32, &mut [Hit])>| -> bool {
        for (cid, hits) in c {
            for h in hits.iter() {
                out.push((
                    cid,
                    h.scan,
                    h.frag,
                    h.inten.to_bits(),
                    h.obs_mz.to_bits(),
                    h.im,
                ));
            }
        }
        true
    };
    let (stopped, _) = accumulate_groups(
        probe,
        1,
        groups,
        sc,
        guard,
        mass_off,
        cfg,
        restrict,
        u32::MAX,
        None,
        &mut acc,
        &mut chunk,
        &mut flush,
    );
    assert!(!stopped);
    assert!(!flush_below(
        &mut acc.runs,
        u32::MAX,
        CAND_CHUNK,
        false,
        true,
        &mut chunk,
        &mut flush
    ));
    acc.compact();
    out
}

fn write_test_ms2_table(
    path: &str,
    rts: &[f64],
    windows: &[IsolationWindow],
    mz: Vec<Vec<f32>>,
    intensity: Vec<Vec<f32>>,
    im: Option<Vec<Vec<f32>>>,
    row_group: usize,
) {
    let n = rts.len();
    let wlo: Vec<f64> = windows.iter().map(|w| w.lower_mz).collect();
    let whi: Vec<f64> = windows.iter().map(|w| w.upper_mz).collect();
    let wtgt: Vec<f64> = windows.iter().map(|w| w.target_mz).collect();
    let any_wim = im.is_some()
        || windows
            .iter()
            .any(|w| w.im_lower.is_some() || w.im_upper.is_some());
    let mut cols = vec![
        Col::U32("scan_index".into(), (0..n as u32).collect()),
        Col::F64("rt_seconds".into(), rts.to_vec()),
        Col::F64("window_lower".into(), wlo),
        Col::F64("window_upper".into(), whi),
        Col::F64("window_target".into(), wtgt),
        Col::LargeListF32("mz".into(), mz),
        Col::LargeListF32("intensity".into(), intensity),
    ];
    if any_wim {
        cols.push(Col::OptF32(
            "window_im_lower".into(),
            windows.iter().map(|w| w.im_lower).collect(),
        ));
        cols.push(Col::OptF32(
            "window_im_upper".into(),
            windows.iter().map(|w| w.im_upper).collect(),
        ));
    }
    if let Some(im_v) = im {
        cols.push(Col::LargeListF32("im".into(), im_v));
    }
    let mut w = TableWriter::new(path).with_row_group_rows(row_group.max(1));
    w.write_cols(cols).unwrap();
    w.close().unwrap();
}

#[test]
fn zts01_ei02_catalog_stream_matches_full_ms2_run_bit_for_bit() {
    use mumdia_io::table::write_table;
    let dir = std::env::temp_dir().join(format!("mumdia_zts01_ei02_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p_str = |name: &str| dir.join(name).to_string_lossy().into_owned();

    // Library of 60 candidates spaced by 0.5 m/z from 400.0 to 429.5.
    let n = 60usize;
    let prec_path = p_str("lib_prec.parquet");
    let frag_path = p_str("lib_frag.parquet");
    let win_3d_path = p_str("run_windows_3d.parquet");
    let ms1_path = p_str("ms1.parquet");
    let ms2_3d_path = p_str("ms2_3d.parquet");
    let ms2_4d_path = p_str("ms2_4d.parquet");

    write_table(
        &prec_path,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::U32("peptidoform_id".into(), (0..n as u32).collect()),
            Col::U32("base_peptide_id".into(), (0..n as u32).collect()),
            Col::Str(
                "peptidoform".into(),
                (0..n).map(|i| format!("PEP{i}K")).collect(),
            ),
            Col::I32("charge".into(), vec![2; n]),
            Col::F64(
                "precursor_mz".into(),
                (0..n).map(|i| 400.0 + i as f64 * 0.5).collect(),
            ),
            Col::F32("predicted_irt".into(), vec![10.0; n]),
            Col::Str(
                "label".into(),
                (0..n)
                    .map(|i| if i < n / 2 { "target" } else { "decoy" }.into())
                    .collect(),
            ),
            Col::Str(
                "protein".into(),
                (0..n)
                    .map(|i| if i < n / 2 { "P1" } else { "DECOY_P1" }.into())
                    .collect(),
            ),
            Col::I32("n_fragments".into(), vec![2; n]),
        ],
    )
    .unwrap();
    let mut f_cid = Vec::with_capacity(2 * n);
    let mut f_mz = Vec::with_capacity(2 * n);
    let mut f_int = Vec::with_capacity(2 * n);
    let mut f_nm = Vec::with_capacity(2 * n);
    let mut f_it = Vec::with_capacity(2 * n);
    let mut f_ord = Vec::with_capacity(2 * n);
    let mut f_z = Vec::with_capacity(2 * n);
    for i in 0..n {
        for k in 0..2 {
            f_cid.push(i as u32);
            f_mz.push(250.0 + ((i + 5 * k) % 12) as f64 * 1.25);
            f_int.push(1.0 - 0.2 * k as f32);
            f_nm.push(if k == 0 { "b2" } else { "y3" }.into());
            f_it.push(if k == 0 { "b" } else { "y" }.into());
            f_ord.push(2 + k as i32);
            f_z.push(1);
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
        &win_3d_path,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::F64("rt_pred_cal".into(), vec![102.0; n]),
            Col::F64("rt_lo".into(), vec![99.0; n]),
            Col::F64("rt_hi".into(), vec![105.0; n]),
            Col::OptF64("im_pred_cal".into(), vec![None; n]),
            Col::OptF64("im_lo".into(), vec![None; n]),
            Col::OptF64("im_hi".into(), vec![None; n]),
        ],
    )
    .unwrap();
    write_table(
        &ms1_path,
        vec![
            Col::U32("scan_index".into(), vec![0, 1, 2, 3]),
            Col::F64("rt_seconds".into(), vec![100.0, 101.0, 102.0, 103.0]),
            Col::LargeListF32(
                "mz".into(),
                (0..4).map(|_| vec![400.0, 410.0, 420.0]).collect(),
            ),
            Col::LargeListF32(
                "intensity".into(),
                (0..4).map(|i| vec![100.0 + i as f32; 3]).collect(),
            ),
        ],
    )
    .unwrap();

    // Three windows: w0 overlaps w1, w2 is disjoint past w0/w1 so 4D eviction is exercised.
    let w0 = IsolationWindow {
        target_mz: 405.0,
        lower_mz: 399.0,
        upper_mz: 410.0,
        im_lower: None,
        im_upper: None,
    };
    let w1 = IsolationWindow {
        target_mz: 412.5,
        lower_mz: 405.0,
        upper_mz: 420.0,
        im_lower: None,
        im_upper: None,
    };
    let w2 = IsolationWindow {
        target_mz: 427.5,
        lower_mz: 425.0,
        upper_mz: 435.0,
        im_lower: None,
        im_upper: None,
    };
    let mut rts = Vec::new();
    let mut wins = Vec::new();
    let mut mzs = Vec::new();
    let mut ints = Vec::new();
    let mut ims = Vec::new();
    let base_mz: Vec<f32> = (0..12).map(|k| 250.0 + k as f32 * 1.25).collect();
    for cyc in 0..4 {
        for (wi, &w) in [w0, w1, w2].iter().enumerate() {
            rts.push(100.0 + cyc as f64 + wi as f64 * 0.1);
            wins.push(w);
            mzs.push(base_mz.clone());
            ints.push(
                (0..12)
                    .map(|k| 50.0 + (cyc * 10 + wi * 3 + k) as f32)
                    .collect(),
            );
            ims.push((0..12).map(|k| 0.8 + k as f32 * 0.02).collect());
        }
    }
    write_test_ms2_table(
        &ms2_3d_path,
        &rts,
        &wins,
        mzs.clone(),
        ints.clone(),
        None,
        2,
    );
    write_test_ms2_table(&ms2_4d_path, &rts, &wins, mzs, ints, Some(ims), 2);

    let lib = Library::load_for_stage(&prec_path, &frag_path, None, None, 100, false).unwrap();
    let bins = FragIndex::geometry(&lib, 20.0);
    let mass_off = MassOffset {
        scalar_ppm: 0.0,
        grid_mz: Vec::new(),
        grid_ppm: Vec::new(),
    };
    let cfg = ExtractConfig {
        presence_min_fragments: 2,
        presence_min_coelution: 2,
        fixed_scan_window: 1,
        emit_window_grid: true,
        ..ExtractConfig::default()
    };

    // Part A: CatalogStream matches full Ms2Run bit-for-bit on both 3D and 4D, and 4D keeps
    // carryover chunk resident until max_hi_cid <= prev_bound.
    for (ms2_path, has_im) in [(&ms2_3d_path, false), (&ms2_4d_path, true)] {
        let win = if has_im {
            RtWindows::from_vecs(
                vec![102.0; n],
                vec![99.0; n],
                vec![105.0; n],
                Some(vec![0.7f32; n]),
                Some(vec![1.2f32; n]),
                Some(vec![Some(0.9); n]),
            )
        } else {
            rt_windows(vec![99.0; n], vec![105.0; n])
        };
        let guard = Guard {
            win: &win,
            im_gate: has_im,
            pad: 0.0,
        };
        let full_run = load_ms2_run(ms2_path).unwrap();
        let cat = Ms2Catalog::open(ms2_path).unwrap();
        let full_groups = window_groups(&lib, &full_run);
        let cat_groups = window_groups_catalog(&lib, &cat);
        assert_eq!(full_groups.len(), cat_groups.len());
        let (cat_loads, est_full_bytes) =
            window_loads_catalog(&cat_groups, &cat, &lib, guard, None, 20.0).unwrap();
        let full_loads = window_loads(&full_groups, &full_run, &lib, guard, None, 20.0);
        assert_eq!(cat_loads.len(), full_loads.len());
        assert!(est_full_bytes > 0.0);

        let stats_ref = LocalIndexStats::default();
        let ref_hits = collect_all_hits(
            TaskProbe::Local {
                lib: &lib,
                bins: &bins,
                tol_ppm: 20.0,
                stats: &stats_ref,
            },
            &full_groups,
            &full_run,
            guard,
            &mass_off,
            &cfg,
            None,
        );

        let wid_hi_cid: Vec<u32> = cat
            .windows()
            .iter()
            .map(|w| lib.candidate_range(w.lower_mz, w.upper_mz).1)
            .collect();
        let mut loaded = LoadedBatch::new(cat.len(), cat.windows().len());
        let wid0 = cat.window_id(cat_groups[0].scans[0]) as usize;
        let mut acc = HitAcc::default();
        let mut chunk = HitStore::default();
        let mut cat_hits = Vec::new();
        let stats_cat = LocalIndexStats::default();
        let mut prev_bound = 0u32;
        for gi in 0..cat_groups.len() {
            let bound = cat_groups.get(gi + 1).map(|g| g.lo_cid).unwrap_or(u32::MAX);
            let mut want_wids: Vec<u32> = cat_groups[gi]
                .scans
                .iter()
                .map(|&si| cat.window_id(si))
                .collect();
            want_wids.sort_unstable();
            want_wids.dedup();
            let evict_le = if has_im { prev_bound } else { u32::MAX };
            loaded
                .prepare_batch(&cat, &want_wids, &wid_hi_cid, evict_le)
                .unwrap();
            if has_im && gi == 1 {
                assert!(
                    loaded.wid_chunk[wid0].is_some(),
                    "4D carryover chunk w0 must stay resident while max_hi_cid > prev_bound"
                );
            }
            if has_im && gi == 2 {
                assert!(
                    loaded.wid_chunk[wid0].is_none(),
                    "4D chunk w0 must be evicted once max_hi_cid <= prev_bound"
                );
            }
            let src = CatalogMs2Source {
                catalog: &cat,
                loaded: &loaded,
            };
            let mut flush = |c: Vec<(u32, &mut [Hit])>| -> bool {
                for (cid, hits) in c {
                    for h in hits.iter() {
                        cat_hits.push((
                            cid,
                            h.scan,
                            h.frag,
                            h.inten.to_bits(),
                            h.obs_mz.to_bits(),
                            h.im,
                        ));
                    }
                }
                true
            };
            let (stopped, _) = accumulate_groups(
                TaskProbe::Local {
                    lib: &lib,
                    bins: &bins,
                    tol_ppm: 20.0,
                    stats: &stats_cat,
                },
                1,
                &cat_groups[gi..gi + 1],
                &src,
                guard,
                &mass_off,
                &cfg,
                None,
                bound,
                None,
                &mut acc,
                &mut chunk,
                &mut flush,
            );
            assert!(!stopped);
            assert!(!flush_below(
                &mut acc.runs,
                bound,
                CAND_CHUNK,
                false,
                true,
                &mut chunk,
                &mut flush
            ));
            acc.compact();
            prev_bound = bound;
        }
        assert_eq!(
            cat_hits, ref_hits,
            "has_im={has_im}: CatalogStream hits must match full Ms2Run bit-for-bit"
        );
    }

    // Part B: SharedRuns independence, empty-lent fallback, and conflict refusal.
    let ms2_run = load_ms2_run(&ms2_3d_path).unwrap();
    let ms1_run = load_ms1_run(&ms1_path).unwrap();
    let empty_ms2 = Ms2Run::empty();
    let empty_ms1 = Ms1Run::empty();
    let make_params = |tag: &str| {
        let out_psms = p_str(&format!("psms_{tag}.parquet"));
        let out_chrom = p_str(&format!("chrom_{tag}.parquet"));
        (out_psms, out_chrom)
    };
    let mut ref_pair: Option<(Vec<u8>, Vec<u8>, String, String)> = None;
    for (tag, runs) in [
        ("unlent", SharedRuns::default()),
        (
            "ms1_only",
            SharedRuns {
                ms2: None,
                ms1: Some(&ms1_run),
            },
        ),
        (
            "both_lent",
            SharedRuns {
                ms2: Some(&ms2_run),
                ms1: Some(&ms1_run),
            },
        ),
        (
            "empty_fallback",
            SharedRuns {
                ms2: Some(&empty_ms2),
                ms1: Some(&empty_ms1),
            },
        ),
    ] {
        let (out_psms, out_chrom) = make_params(tag);
        let (wp, wc) = run_hashed_with_runs(
            ExtractParams {
                ms2: &ms2_3d_path,
                library_precursors: &prec_path,
                library_fragments: &frag_path,
                run_windows: &win_3d_path,
                ms1: Some(&ms1_path),
                mass_cal: None,
                out_psms: &out_psms,
                out_chrom: &out_chrom,
                restrict_candidates: None,
                cfg: &cfg,
                config_hash: "test",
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
            runs,
        )
        .unwrap();
        let pb = std::fs::read(&out_psms).unwrap();
        let cb = std::fs::read(&out_chrom).unwrap();
        match &ref_pair {
            None => ref_pair = Some((pb, cb, wp.content_hash, wc.content_hash)),
            Some((rpb, rcb, rph, rch)) => {
                assert_eq!(&wp.content_hash, rph, "{tag} psms hash");
                assert_eq!(&wc.content_hash, rch, "{tag} chrom hash");
                assert_eq!(&pb, rpb, "{tag} psms bytes");
                assert_eq!(&cb, rcb, "{tag} chrom bytes");
            }
        }
    }

    // A library past the resident limit writes the same two tables, streamed, two-pass and demix.
    let cfg = ExtractConfig {
        gate_min_score: 0.0,
        presence_min_coelution: 1,
        presence_min_matched: 1,
        min_matched_fraction: 0.0,
        ..cfg
    };
    for (tag, cfg) in [
        ("streamed", cfg.clone()),
        (
            "two_pass",
            ExtractConfig {
                peak_claim: PeakClaim::CoelutionWinner,
                ..cfg.clone()
            },
        ),
        (
            "demix",
            ExtractConfig {
                emit_demix_features: true,
                ..cfg.clone()
            },
        ),
    ] {
        let load = || SharedLibrary::load(&prec_path, &frag_path, &cfg).unwrap();
        let (kept, dropped) = (load(), crate::index::drop_writer_cols(load));
        assert!(dropped.lib.writer_cursor().unwrap().is_some());
        let run = |library: &SharedLibrary, arm: &str| {
            let (out_psms, out_chrom) = make_params(&format!("{tag}_{arm}"));
            let (wp, _) = run_hashed_with_runs(
                ExtractParams {
                    ms2: &ms2_3d_path,
                    library_precursors: &prec_path,
                    library_fragments: &frag_path,
                    run_windows: &win_3d_path,
                    ms1: Some(&ms1_path),
                    mass_cal: None,
                    out_psms: &out_psms,
                    out_chrom: &out_chrom,
                    restrict_candidates: None,
                    cfg: &cfg,
                    config_hash: "test",
                    fragment_offset: None,
                    precursor_span: None,
                    sibling_bands: 1,
                    scans: None,
                    rt_windows: None,
                    chrom_im: false,
                    trace_pad: None,
                    retrace_skeleton: None,
                    library: Some(library),
                },
                SharedRuns::default(),
            )
            .unwrap();
            assert!(wp.rows > 0, "{tag}");
            [out_psms, out_chrom].map(|p| std::fs::read(p).unwrap())
        };
        assert!(run(&kept, "kept") == run(&dropped, "dropped"), "{tag}");
    }

    // Passing both ExtractParams::scans and SharedRuns must be refused.
    let (cp, cc) = make_params("conflict");
    let err = run_hashed_with_runs(
        ExtractParams {
            ms2: &ms2_3d_path,
            library_precursors: &prec_path,
            library_fragments: &frag_path,
            run_windows: &win_3d_path,
            ms1: Some(&ms1_path),
            mass_cal: None,
            out_psms: &cp,
            out_chrom: &cc,
            restrict_candidates: None,
            cfg: &cfg,
            config_hash: "test",
            fragment_offset: None,
            precursor_span: None,
            sibling_bands: 1,
            scans: Some(SharedScans {
                ms2: &[],
                ms1: None,
            }),
            rt_windows: None,
            chrom_im: false,
            trace_pad: None,
            retrace_skeleton: None,
            library: None,
        },
        SharedRuns {
            ms2: None,
            ms1: Some(&ms1_run),
        },
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("ExtractParams::scans") && err.to_string().contains("SharedRuns"),
        "unexpected error: {err}"
    );
}

#[test]
fn ei06_slot_coalescing_matches_uncoalesced_and_restores_zero_copy() {
    let lib = lib(60);
    let bins = FragIndex::geometry(&lib, 20.0);
    let mass_off = MassOffset {
        scalar_ppm: 0.0,
        grid_mz: Vec::new(),
        grid_ppm: Vec::new(),
    };
    let win = rt_windows(vec![90.0; 60], vec![120.0; 60]);
    let guard = Guard {
        win: &win,
        im_gate: false,
        pad: 0.0,
    };
    let cfg = ExtractConfig::default();

    // Two consecutive slots share identical (lower_mz, upper_mz) with different nominal IM
    // bounds and interleaved/tied RTs; a third slot has a distinct m/z band.
    let slot_a = IsolationWindow {
        target_mz: 400.02,
        lower_mz: 400.0,
        upper_mz: 400.03,
        im_lower: Some(0.7),
        im_upper: Some(0.9),
    };
    let slot_b = IsolationWindow {
        target_mz: 400.02,
        lower_mz: 400.0,
        upper_mz: 400.03,
        im_lower: Some(0.95),
        im_upper: Some(1.15),
    };
    let slot_c = IsolationWindow {
        target_mz: 400.04,
        lower_mz: 400.035,
        upper_mz: 400.06,
        im_lower: None,
        im_upper: None,
    };
    let mut sc = Vec::new();
    for (si, (rt, w)) in [
        (100.0, slot_a),
        (100.0, slot_b),
        (101.0, slot_b),
        (101.0, slot_a),
        (102.0, slot_c),
    ]
    .into_iter()
    .enumerate()
    {
        sc.push(Ms2Scan {
            scan_index: si as u32,
            rt_seconds: rt,
            window: w,
            peaks: (0..20)
                .map(|k| Peak {
                    mz: 300.0 + k as f32 * 1.37,
                    intensity: 10.0 + (si * 7 + k) as f32,
                })
                .collect(),
            im: None,
        });
    }
    let raw_groups = window_groups(&lib, &sc);
    assert_eq!(
        raw_groups.len(),
        3,
        "two IM slots plus one distinct m/z slot"
    );
    let raw_loads = window_loads(&raw_groups, &sc, &lib, guard, None, 20.0);
    let (coal_groups, coal_loads) = coalesce_slot_groups_with_loads(
        raw_groups.clone(),
        raw_loads.clone(),
        |i| sc[i].rt_seconds,
        |i| &sc[i].window,
    );
    assert_eq!(coal_groups.len(), 2, "identical m/z slots must coalesce");
    assert_eq!(coal_loads.len(), 2);
    assert_eq!(coal_loads[0].scans, raw_loads[0].scans + raw_loads[1].scans);
    assert_eq!(coal_loads[0].hits, raw_loads[0].hits + raw_loads[1].hits);
    assert_eq!(coal_groups[0].scans, vec![0, 1, 3, 2]);

    // Compare coalesced vs uncoalesced hits (sorted by scan order within candidate for
    // bit-exact set/intensity comparison).
    let stats_raw = LocalIndexStats::default();
    let stats_coal = LocalIndexStats::default();
    let mut raw_hits = collect_all_hits(
        TaskProbe::Local {
            lib: &lib,
            bins: &bins,
            tol_ppm: 20.0,
            stats: &stats_raw,
        },
        &raw_groups,
        &sc,
        guard,
        &mass_off,
        &cfg,
        None,
    );
    let mut coal_hits = collect_all_hits(
        TaskProbe::Local {
            lib: &lib,
            bins: &bins,
            tol_ppm: 20.0,
            stats: &stats_coal,
        },
        &coal_groups,
        &sc,
        guard,
        &mass_off,
        &cfg,
        None,
    );
    raw_hits.sort();
    coal_hits.sort();
    assert_eq!(coal_hits, raw_hits);

    // Zero-copy restoration: probing a single coalesced slot leaves one run so
    // `single_run_span` triggers directly without copying into `chunk`.
    let mut acc = HitAcc::default();
    let mut chunk = HitStore::default();
    let mut flush = |_: Vec<(u32, &mut [Hit])>| -> bool { true };
    let (stopped, _) = accumulate_groups(
        TaskProbe::Local {
            lib: &lib,
            bins: &bins,
            tol_ppm: 20.0,
            stats: &LocalIndexStats::default(),
        },
        1,
        &coal_groups[..1],
        &sc,
        guard,
        &mass_off,
        &cfg,
        None,
        0,
        None,
        &mut acc,
        &mut chunk,
        &mut flush,
    );
    assert!(!stopped);
    assert_eq!(acc.runs.len(), 1);
    assert!(single_run_span(&acc.runs, u32::MAX, CAND_CHUNK).is_some());
}

#[test]
fn ei08_rt_slabbed_and_im_filtered_local_index_matches_global_reference() {
    let n = 64usize;
    let lib = lib(n);
    let idx = FragIndex::build(&lib, 20.0);
    let bins = FragIndex::geometry(&lib, 20.0);
    let mass_off = MassOffset {
        scalar_ppm: 0.0,
        grid_mz: Vec::new(),
        grid_ppm: Vec::new(),
    };
    let cfg = ExtractConfig::default();

    // Nominal window bounds are deliberately tighter than observed peak IMs.
    let w = IsolationWindow {
        target_mz: 400.03,
        lower_mz: 399.9,
        upper_mz: 400.2,
        im_lower: Some(0.92),
        im_upper: Some(0.98),
    };
    let mk_scans = |include_nan: bool, missing_im: bool| -> Vec<Ms2Scan> {
        (0..40usize)
            .map(|si| Ms2Scan {
                scan_index: si as u32,
                rt_seconds: 100.0 + si as f64,
                window: w,
                peaks: (0..12)
                    .map(|k| Peak {
                        mz: 300.0 + k as f32 * 1.37,
                        intensity: 20.0 + (si + k) as f32,
                    })
                    .collect(),
                im: if missing_im && si == 10 {
                    None
                } else {
                    Some(
                        (0..12)
                            .map(|k| {
                                if include_nan && si == 5 && k == 3 {
                                    f32::NAN
                                } else {
                                    0.75 + k as f32 * 0.04
                                }
                            })
                            .collect(),
                    )
                },
            })
            .collect()
    };

    let ids: Vec<usize> = (0..40).collect();
    let sc_ok = mk_scans(false, false);
    let sc_nan = mk_scans(true, false);
    let sc_miss = mk_scans(false, true);
    assert_eq!(observed_slot_im(&sc_ok, &[]), None);
    assert_eq!(observed_slot_im(&sc_nan, &ids), None);
    assert_eq!(observed_slot_im(&sc_miss, &ids), None);
    assert_eq!(
        observed_slot_im(&sc_ok, &ids),
        Some((0.75f32 as f64, (0.75f32 + 11.0 * 0.04) as f64)),
        "observed_slot_im must cover actual peak IMs and ignore tighter nominal bounds"
    );

    // Narrow RT windows (only 4/64 candidates overlap scan RTs -> f_rt < 0.35 -> B >= 4).
    let mut rt_lo = vec![500.0; n];
    let mut rt_hi = vec![510.0; n];
    for c in [4usize, 18, 35, 52] {
        rt_lo[c] = 105.0;
        rt_hi[c] = 112.0;
    }
    let narrow_win = RtWindows::from_vecs(
        vec![108.0; n],
        rt_lo,
        rt_hi,
        Some(vec![0.70f32; n]),
        Some(vec![1.25f32; n]),
        None,
    );
    let wide_win = RtWindows::from_vecs(
        vec![120.0; n],
        vec![90.0; n],
        vec![150.0; n],
        Some(vec![0.70f32; n]),
        Some(vec![1.25f32; n]),
        None,
    );
    let narrow_filter = LocalWindowFilter {
        windows: &narrow_win,
        im_gate: true,
        pad: 0.0,
        slot_im: observed_slot_im(&sc_ok, &ids),
    };
    let wide_filter = LocalWindowFilter {
        windows: &wide_win,
        im_gate: true,
        pad: 0.0,
        slot_im: observed_slot_im(&sc_ok, &ids),
    };
    assert!(plan_rt_slabs(&ids, &sc_ok, 0, n as u32, &narrow_filter, None).len() >= 4);
    assert!(plan_rt_slabs(&ids, &sc_ok, 0, n as u32, &wide_filter, None).is_empty());

    let mut mask = CandMask::new(n);
    for c in (0..n as u32).step_by(2) {
        mask.insert(c);
    }

    for (label, sc, win_ref, pad, restrict_opt) in [
        ("slabbed_im", &sc_ok, &narrow_win, 0.0, None),
        (
            "slabbed_im_restrict_pad",
            &sc_ok,
            &narrow_win,
            2.0,
            Some(&mask),
        ),
        ("slabbed_nan_im", &sc_nan, &narrow_win, 0.0, None),
        ("wide_im", &sc_ok, &wide_win, 0.0, None),
    ] {
        let guard = Guard {
            win: win_ref,
            im_gate: true,
            pad,
        };
        let groups = window_groups(&lib, sc);
        let local_stats = LocalIndexStats::default();
        let local = collect_all_hits(
            TaskProbe::Local {
                lib: &lib,
                bins: &bins,
                tol_ppm: 20.0,
                stats: &local_stats,
            },
            &groups,
            sc,
            guard,
            &mass_off,
            &cfg,
            restrict_opt,
        );
        let global = collect_all_hits(
            TaskProbe::Global(&idx),
            &groups,
            sc,
            guard,
            &mass_off,
            &cfg,
            restrict_opt,
        );
        assert_eq!(
            local, global,
            "{label}: local index must match global reference bit-for-bit"
        );
    }
}

#[test]
fn ei04_compact_connected_components_is_zero_copy_on_disjoint_carryover() {
    let mk_hit = |scan: u32, frag: u16, inten: f32| Hit {
        scan,
        frag,
        inten,
        obs_mz: 300.0 + frag as f32,
        im: 0,
    };
    let mut s_disjoint = HitStore::with_capacity(20, 40);
    for c in 0..20u32 {
        s_disjoint.push_segment(c, &[mk_hit(1, 0, c as f32), mk_hit(2, 1, c as f32)]);
    }
    let mut r0 = HitRun::new(vec![s_disjoint]);
    r0.ci = 5;
    assert_eq!(r0.cands_left(), 15);
    assert_eq!(r0.last_cid(), Some(19));
    let ptr_before = r0.parts[0].hits.as_ptr();

    let mut s_ov1 = HitStore::default();
    for c in 100..150u32 {
        s_ov1.push_segment(c, &[mk_hit(10, 0, c as f32)]);
    }
    let mut s_ov2 = HitStore::default();
    for c in 120..180u32 {
        s_ov2.push_segment(c, &[mk_hit(20, 1, c as f32)]);
    }
    let mut acc = HitAcc {
        runs: vec![r0, HitRun::new(vec![s_ov1]), HitRun::new(vec![s_ov2])],
    };
    acc.compact();
    assert_eq!(acc.runs.len(), 1);
    assert_eq!(acc.runs[0].parts.len(), 2);
    assert_eq!(
        acc.runs[0].parts[0].hits.as_ptr(),
        ptr_before,
        "disjoint carryover part must stay zero-copy"
    );
    assert_eq!(acc.runs[0].ci, 5);
    assert_eq!(acc.runs[0].cands_left(), 15 + 80);
    assert_eq!(acc.runs[0].last_cid(), Some(179));

    // Merged component preserves exact original window order (r1 hit before r2 hit for 120..150).
    let mut drained = HitStore::default();
    gather_chunk_releasing(&mut acc.runs, u32::MAX, usize::MAX, &mut drained);
    let bits = hit_bits(&drained);
    for c in 120..150u32 {
        let scans: Vec<u32> = bits.iter().filter(|b| b.0 == c).map(|b| b.1).collect();
        assert_eq!(scans, vec![10, 20], "cid {c} window hit order");
    }

    // `trim_prefix` releases dead prefix memory cleanly.
    let mut t = HitStore::default();
    for c in 0..10u32 {
        t.push_segment(c, &[mk_hit(c, 0, 1.0)]);
    }
    t.trim_prefix(4);
    assert_eq!(t.cids, (4..10u32).collect::<Vec<_>>());
    assert_eq!(t.offs.len(), 7);
    assert_eq!(t.hits.len(), 6);

    // `gather_chunk_releasing` min-heap path (> 2 runs) matches `gather_chunk`.
    let mk_runs = || {
        let mut a = HitStore::default();
        let mut b = HitStore::default();
        let mut d = HitStore::default();
        for c in (0..30u32).step_by(2) {
            a.push_segment(c, &[mk_hit(1, 0, 1.0)]);
        }
        for c in (0..30u32).step_by(3) {
            b.push_segment(c, &[mk_hit(2, 0, 2.0)]);
        }
        for c in (1..30u32).step_by(2) {
            d.push_segment(c, &[mk_hit(3, 0, 3.0)]);
        }
        vec![
            HitRun::new(vec![a]),
            HitRun::new(vec![b]),
            HitRun::new(vec![d]),
        ]
    };
    let (mut ra, mut rb) = (mk_runs(), mk_runs());
    let (mut oa, mut ob) = (HitStore::default(), HitStore::default());
    gather_chunk(&mut ra, u32::MAX, 100, &mut oa);
    gather_chunk_releasing(&mut rb, u32::MAX, 100, &mut ob);
    assert_eq!(hit_bits(&oa), hit_bits(&ob));
}

#[test]
fn ei05_footprint_carryover_shared_lib_stepdown_and_ewma_scale() {
    assert_eq!(FOOTPRINT_HIT_BYTES, 28.0);

    // Sweep-line `max_overlapping_hits_per_cand`: touching [0,100) and [100,200) do not overlap;
    // [50,150) overlaps both.
    let mk_load = |lo: u32, hi: u32, hits: f64| WindowLoad {
        lower_mz: 400.0,
        upper_mz: 410.0,
        scans: 10,
        candidates: hi.saturating_sub(lo).max(1),
        lo_cid: lo,
        hi_cid: hi,
        hits,
    };
    let ov_loads = vec![
        mk_load(0, 100, 100.0),
        mk_load(50, 150, 200.0),
        mk_load(100, 200, 300.0),
    ];
    assert_eq!(max_overlapping_hits_per_cand(&ov_loads, 1.0), 5.0);
    assert_eq!(max_overlapping_hits_per_cand(&ov_loads, 2.0), 10.0);
    assert_eq!(
        max_overlapping_hits_per_cand(&[mk_load(10, 10, 77.0)], 1.0),
        77.0
    );

    // Carryover-aware `resident_hits_of`: batch 1 ([50, 150)) carries half of batch 0 ([0, 100)).
    let carry_loads = vec![mk_load(0, 100, 1000.0), mk_load(50, 150, 2000.0)];
    assert_eq!(
        resident_hits_of(&carry_loads, true, 1, None, false, 1.0),
        2500.0
    );

    // `loaded_bytes_full` divides shared library bytes by `chains_in_flight()` and lent spectra
    // by `sibling_bands`, while adding non-zero runtime overhead terms.
    let lib = lib(32);
    let win = rt_windows(vec![0.0; 32], vec![10.0; 32]);
    let ms1 = vec![Ms1Scan {
        scan_index: 0,
        rt_seconds: 1.0,
        mz: vec![400.0],
        intensity: vec![10.0],
        im: None,
    }];
    let chains = crate::sched::chains_in_flight();
    let lb_unshared = loaded_bytes_full(LoadedBytesCtx {
        lib: &lib,
        shared_library: false,
        ms2_capacity_bytes: 4096,
        ms2_lent: false,
        ms2_extra_bytes: 100,
        ms2_scan_count: 10,
        ms1: &ms1,
        ms1_lent: false,
        sibling_bands: 2,
        win: &win,
        restrict: None,
        q1_dec: None,
        q1f_grid: None,
        fidx: None,
        grid_windows_bytes: 64,
        has_rt_scan: true,
        writer_flight_bytes: 1024,
        local_index_slots_bytes: 512,
    });
    let lb_shared = loaded_bytes_full(LoadedBytesCtx {
        lib: &lib,
        shared_library: true,
        ms2_capacity_bytes: 4096,
        ms2_lent: true,
        ms2_extra_bytes: 100,
        ms2_scan_count: 10,
        ms1: &ms1,
        ms1_lent: true,
        sibling_bands: 2,
        win: &win,
        restrict: None,
        q1_dec: None,
        q1f_grid: None,
        fidx: None,
        grid_windows_bytes: 64,
        has_rt_scan: true,
        writer_flight_bytes: 1024,
        local_index_slots_bytes: 512,
    });
    let expected_diff = (lib.resident_bytes() - lib.resident_bytes() / chains)
        + (4096 - 4096 / 2)
        + (ms1.capacity_bytes() - ms1.capacity_bytes() / 2);
    assert_eq!((lb_unshared - lb_shared) as usize, expected_diff);

    // `footprint_ceiling` divides total memory by `chains_in_flight()` under auto mode.
    if let Some(total) = crate::memlog::total_memory() {
        let cfg = ExtractConfig::default();
        let (ceil, _) = footprint_ceiling(&cfg, (FOOTPRINT_AUTO_FLOOR_GIB + 1.0) * GIB).unwrap();
        assert_eq!(ceil, total as f64 / chains as f64);
    }

    // `effective_windows_in_flight`: steps down under tight budget when unset, honors explicit.
    let tight_loads: Vec<WindowLoad> = (0..16)
        .map(|i| mk_load(i * 1000, (i + 1) * 1000, 1e6))
        .collect();
    let cfg_auto = ExtractConfig::default();
    let stepped = effective_windows_in_flight(
        &cfg_auto,
        16,
        &tight_loads,
        1.0 * GIB,
        Some(1.1 * GIB),
        false,
    );
    assert!(
        (1..16).contains(&stepped),
        "expected step-down, got {stepped}"
    );
    let cfg_fixed = ExtractConfig {
        windows_in_flight: Some(16),
        ..ExtractConfig::default()
    };
    assert_eq!(
        effective_windows_in_flight(
            &cfg_fixed,
            16,
            &tight_loads,
            1.0 * GIB,
            Some(1.1 * GIB),
            false,
        ),
        16
    );

    // `ScaleTracker`: min-hits threshold, [1, 8] clamp, asymmetric EWMA (0.50 up, 0.25 down).
    let mut st = ScaleTracker::new(2.0);
    assert_eq!(st.current(), 2.0);
    st.observe(SEEN_SCALE_MIN_EST_HITS - 1.0, 1_000_000);
    assert_eq!(st.current(), 2.0, "below min est hits must be ignored");
    st.observe(100_000.0, 400_000);
    assert_eq!(st.current(), 4.0);
    st.observe(100_000.0, 2_000_000); // clamped to 8.0, alpha_up = 0.50 -> 6.0
    assert_eq!(st.current(), 6.0);
    st.observe(100_000.0, 50_000); // clamped to 1.0, alpha_down = 0.25 -> 4.75
    assert_eq!(st.current(), 4.75);
}

#[test]
fn ei14_budgeted_shared_slots_build_once_and_a_stop_ends_cleanly() {
    use std::sync::atomic::Ordering::Relaxed;
    let (lib, sc, four) = four_windows();
    // 8 windows with 2x shared slots per candidate range (diaPASEF / ZT Scan style).
    let groups_2x: Vec<WinGroup> = four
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
    // 5x overlapping ZT-Scan-like windows over the first candidate range.
    let g0 = &four[0];
    let groups_5x: Vec<WinGroup> = (0..5)
        .map(|k| WinGroup {
            lo_cid: g0.lo_cid,
            hi_cid: g0.hi_cid,
            scans: vec![g0.scans[k % g0.scans.len()]],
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

    for (tag, groups, share_mult) in [("2x_shared", &groups_2x, 2u64), ("5x_zt", &groups_5x, 5u64)]
    {
        let loads: Vec<f64> = groups
            .iter()
            .map(|g| (g.hi_cid - g.lo_cid) as f64)
            .collect();
        let run = |probe: TaskProbe<'_>,
                   threads: usize,
                   budget: Option<f64>,
                   stop_after: Option<usize>| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("thread pool");
            let mut acc = HitAcc::default();
            let mut chunk = HitStore::default();
            let mut batches: Vec<Vec<(u32, Vec<Hit>)>> = Vec::new();
            let (stopped, _backlog) = pool.install(|| {
                let mut sink = |c: Vec<(u32, &mut [Hit])>| -> bool {
                    batches.push(c.into_iter().map(|(cid, h)| (cid, h.to_vec())).collect());
                    stop_after.is_none_or(|lim| batches.len() < lim)
                };
                accumulate_groups(
                    probe,
                    1,
                    groups,
                    &sc,
                    guard,
                    &mass_off,
                    &cfg,
                    None,
                    u32::MAX,
                    budget.map(|hits| HitBudget {
                        loads: &loads,
                        hits,
                        scale: 1.0,
                    }),
                    &mut acc,
                    &mut chunk,
                    &mut sink,
                )
            });
            (stopped, batches)
        };
        let flat = |bs: Vec<Vec<(u32, Vec<Hit>)>>| -> Vec<(u32, Vec<Hit>)> {
            bs.into_iter().flatten().collect()
        };
        let (_s0, want_batches) = run(TaskProbe::Global(&idx), 2, None, None);
        assert!(!want_batches.is_empty(), "{tag}: must emit batches");
        let want_flat = flat(want_batches);
        for budget in [None, Some(1.0), Some(777.0), Some(5_000.0)] {
            for threads in [1, 2, 4, 8] {
                // One task per candidate, quadratic in the open tail: once is enough.
                if budget == Some(1.0) && threads != 2 {
                    continue;
                }
                let stats = LocalIndexStats::default();
                let local = TaskProbe::Local {
                    lib: &lib,
                    bins: &bins,
                    tol_ppm: 20.0,
                    stats: &stats,
                };
                let (stopped, got) = run(local, threads, budget, None);
                assert!(!stopped);
                assert_eq!(
                    flat(got),
                    want_flat,
                    "{tag} threads={threads} budget={budget:?}"
                );
                let (tasks, builds) = (stats.tasks.load(Relaxed), stats.builds.load(Relaxed));
                assert_eq!(
                    tasks,
                    share_mult * builds,
                    "{tag} threads={threads} budget={budget:?}: shared-slot build count"
                );
            }
        }
        // A stop ends the call at once, with tasks still running and stores unmerged.
        let stats = LocalIndexStats::default();
        let local = TaskProbe::Local {
            lib: &lib,
            bins: &bins,
            tol_ppm: 20.0,
            stats: &stats,
        };
        let (stopped, got) = run(local, 2, Some(777.0), Some(1));
        assert!(stopped);
        assert_eq!(got.len(), 1);
    }
}

#[test]
fn ei19_bucketed_hits_matches_flat_grouping_and_has_zero_slack() {
    let cases: &[(u32, u32, &[u32])] = &[
        // Tiny span = 1
        (10, 11, &[10, 10, 10, 10]),
        // Sparse (n * 4 < span)
        (0, 10_000, &[9999, 5, 5000, 5, 0, 9999, 123, 5000]),
        // Dense
        (
            100,
            120,
            &[
                105, 100, 119, 105, 101, 100, 119, 102, 105, 100, 101, 102, 103, 104, 105, 106,
                107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 105, 100,
            ],
        ),
        // Multi-bucket (span = 200_000)
        (
            1_000,
            201_000,
            &[
                1_000, 100_000, 200_999, 4_095, 4_096, 100_000, 1_000, 65_535, 65_536,
            ],
        ),
        // Huge span (> 256 * 65_536, exercises shift clamping at 16 so local cid always fits u16)
        (
            50,
            50 + 256 * 65_536 + 1_000,
            &[
                50,
                50 + 65_535,
                50 + 65_536,
                50 + 256 * 65_536 - 1,
                50 + 256 * 65_536 + 999,
                50 + 65_535,
                50,
            ],
        ),
    ];
    for (ci, &(lo, hi, cids_in)) in cases.iter().enumerate() {
        let mut buckets = BucketedHits::new(lo, hi);
        let mut reference: BTreeMap<u32, Vec<Hit>> = BTreeMap::new();
        for (i, &c) in cids_in.iter().enumerate() {
            let h = Hit {
                scan: i as u32,
                frag: (i % 7) as u16,
                inten: 1.0 + i as f32,
                obs_mz: 300.0 + i as f32 * 0.1,
                im: (i * 13) as u16,
            };
            buckets.push(c, h);
            reference.entry(c).or_default().push(h);
        }
        let parts = buckets.into_stores();
        for (pi, part) in parts.iter().enumerate() {
            assert_eq!(
                part.hits.capacity(),
                part.hits.len(),
                "case {ci} part {pi}: hits slack"
            );
            assert_eq!(
                part.cids.capacity(),
                part.cids.len(),
                "case {ci} part {pi}: cids slack"
            );
            assert_eq!(
                part.offs.capacity(),
                part.offs.len(),
                "case {ci} part {pi}: offs slack"
            );
        }
        let mut acc = HitAcc::default();
        acc.runs.push(HitRun::new(parts));
        let got = materialize(acc);
        assert_eq!(got, reference, "case {ci}");
    }
}

#[test]
fn ei19_lazy_peak_hit_im_and_monotonic_mass_cursor_bit_identical() {
    let mass_off = MassOffset {
        scalar_ppm: 1.5,
        grid_mz: vec![-0.0, 100.0, 250.0, 400.0, 600.0, 1000.0],
        grid_ppm: vec![-2.0, 0.5, -0.0, 3.25, -1.5, 4.0],
    };
    let queries: &[f64] = &[
        -10.0,
        -0.0,
        0.0,
        50.0,
        100.0,
        150.0,
        250.0,
        250.0,
        200.0, // out-of-order rewind
        250.0,
        399.9999,
        400.0,
        500.0,
        600.0,
        1000.0,
        1500.0,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NAN,
        420.0,
    ];
    let mut idx = 0usize;
    for &mz in queries {
        let got = factor_at_cursor(&mass_off, mz, &mut idx);
        let want = mass_off.factor_at(mz);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "mz={mz:?} got={got:?} want={want:?}"
        );
    }

    // Verify lazy `peak_hit_im` through `ProbeTask::run_into` including `im >= 6.5535 -> u16::MAX`.
    let n = 4usize;
    let lib = lib(n);
    let bins = FragIndex::geometry(&lib, 20.0);
    let w = IsolationWindow {
        target_mz: 400.0,
        lower_mz: 399.0,
        upper_mz: 401.0,
        im_lower: None,
        im_upper: None,
    };
    let mut sc = scans(1, w, 0);
    let im_vals: Vec<f32> = (0..sc[0].peaks.len())
        .map(|k| {
            if k % 3 == 0 {
                7.5
            } else {
                0.8 + k as f32 * 0.005
            }
        })
        .collect();
    sc[0].im = Some(im_vals.clone());
    let win = RtWindows::from_vecs(
        vec![f64::NAN; n],
        vec![0.0; n],
        vec![1e9; n],
        Some(vec![0.5f32; n]),
        Some(vec![8.0f32; n]),
        None,
    );
    let guard = Guard {
        win: &win,
        im_gate: true,
        pad: 0.0,
    };
    let mo = MassOffset {
        scalar_ppm: 0.0,
        grid_mz: Vec::new(),
        grid_ppm: Vec::new(),
    };
    let ix = LocalIndex::build_for_windows(
        LocalIndexSpec {
            lib: &lib,
            bins: &bins,
            tol_ppm: 20.0,
            cand_lo: 0,
            cand_hi: n as u32,
            with_intensity: true,
        },
        &LocalWindowFilter {
            windows: &win,
            im_gate: true,
            pad: 0.0,
            slot_im: None,
        },
        None,
        |_| true,
    );
    let cfg = ExtractConfig::default();
    for per_peak in [false, true] {
        let task = ProbeTask {
            ids: &[0],
            scans: &sc,
            guard,
            mass_off: &mo,
            cfg: &cfg,
            restrict: None,
            bins: &bins,
            lo: 0,
            hi: n as u32,
            per_peak,
        };
        let store = task.run(&mut &ix);
        assert!(!store.hits.is_empty());
        assert!(store.hits.iter().any(|h| h.im == u16::MAX));
        for h in &store.hits {
            let pk_idx = sc[0]
                .peaks
                .iter()
                .position(|p| p.mz.to_bits() == h.obs_mz.to_bits())
                .unwrap();
            assert_eq!(h.im, hit_im(im_vals[pk_idx]), "per_peak={per_peak}");
        }
    }
}

#[test]
fn ei25_twopass_all_modes_bit_identical_and_batched() {
    let cands = vec![
        Candidate {
            candidate_id: 0,
            base_peptide_id: 0,
            peptidoform: "PEPTIDEK".into(),
            charge: 2,
            precursor_mz: 400.0,
            predicted_irt: 0.0,
            is_decoy: false,
            protein: "P1".into(),
            frag_start: 0,
            n_frag: 3,
        },
        Candidate {
            candidate_id: 1,
            base_peptide_id: 1,
            peptidoform: "ALPTIDEK".into(),
            charge: 2,
            precursor_mz: 400.5,
            predicted_irt: 0.0,
            is_decoy: false,
            protein: "P2".into(),
            frag_start: 3,
            n_frag: 3,
        },
        Candidate {
            candidate_id: 2,
            base_peptide_id: 2,
            peptidoform: "GLPTIDEK".into(),
            charge: 2,
            precursor_mz: 401.0,
            predicted_irt: 0.0,
            is_decoy: false,
            protein: "P3".into(),
            frag_start: 6,
            n_frag: 2,
        },
    ];
    // Shared peak at 300.0 across all 3 candidates, unique peaks at 310/320/330,
    // duplicate candidate-fragment hit on cand 0 at 300.0.
    let lib = Library::from_candidates(
        cands,
        vec![300.0, 300.0005, 310.0, 300.0, 320.0, 325.0, 300.0, 330.0],
        vec![1.0, 0.4, 0.8, 0.6, 0.9, 0.3, 0.5, 0.7],
        vec![0, 1, 2, 0, 1, 2, 0, 1],
        vec!["y1".into(), "y2".into(), "y3".into()],
    );
    let w0 = IsolationWindow {
        target_mz: 400.25,
        lower_mz: 399.5,
        upper_mz: 400.75,
        im_lower: None,
        im_upper: None,
    };
    let w1 = IsolationWindow {
        target_mz: 401.0,
        lower_mz: 400.75,
        upper_mz: 401.5,
        im_lower: None,
        im_upper: None,
    };
    let sc = vec![
        Ms2Scan {
            scan_index: 0,
            rt_seconds: 100.0,
            window: w0,
            peaks: vec![
                Peak {
                    mz: 300.0,
                    intensity: 100.0,
                },
                Peak {
                    mz: 310.0,
                    intensity: 80.0,
                },
                Peak {
                    mz: 320.0,
                    intensity: 40.0,
                },
            ],
            im: None,
        },
        Ms2Scan {
            scan_index: 1,
            rt_seconds: 101.0,
            window: w0,
            peaks: vec![
                Peak {
                    mz: 300.0,
                    intensity: 120.0,
                },
                Peak {
                    mz: 310.0,
                    intensity: 30.0,
                },
                Peak {
                    mz: 320.0,
                    intensity: 90.0,
                },
                Peak {
                    mz: 325.0,
                    intensity: 20.0,
                },
            ],
            im: None,
        },
        Ms2Scan {
            scan_index: 2,
            rt_seconds: 100.0,
            window: w1,
            peaks: vec![
                Peak {
                    mz: 300.0,
                    intensity: 50.0,
                },
                Peak {
                    mz: 330.0,
                    intensity: 60.0,
                },
            ],
            im: None,
        },
    ];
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
    let groups = window_groups(&lib, &sc);
    assert_eq!(groups.len(), 2);

    let hit_bits = |h: &Hit| (h.scan, h.frag, h.inten.to_bits(), h.obs_mz.to_bits(), h.im);
    let contested_bits = |c: &Contested| {
        (
            c.won.to_bits(),
            c.lost.to_bits(),
            c.n_won,
            c.n_lost,
            c.apportioned.to_bits(),
        )
    };
    let modes: &[(PeakClaim, bool, u32)] = &[
        (PeakClaim::CoelutionWinner, true, 0),
        (PeakClaim::CoelutionProportional, true, 0),
        (PeakClaim::CoelutionWinnerMargin, true, 0),
        (PeakClaim::CoelutionMultiCue, true, 2),
        (PeakClaim::CoelutionMultiCue, false, 2),
        (PeakClaim::CoelutionDemix, true, 0),
        (PeakClaim::CoelutionShadow, true, 0),
    ];
    for &(claim, reassign, em_iters) in modes {
        let mut cfg = ExtractConfig {
            peak_claim: claim,
            peak_claim_margin: 1.5,
            demix_scan_stride: 1,
            ..ExtractConfig::default()
        };
        cfg.claim_cues.apportion_em_iters = em_iters;
        let (acc_all, con_all) = extract_twopass_windows(
            Some(&idx),
            &lib,
            &sc,
            &groups,
            guard,
            &[100.0, 100.5, 100.0],
            &[][..] as &[Ms1Scan],
            &[],
            &mass_off,
            20.0,
            &cfg,
            None,
            reassign,
            1.5,
        );
        // Batched (in_flight = 1) must match unbatched (in_flight = all) bit-for-bit.
        let mut acc_b: HashMap<u32, Vec<Hit>> = HashMap::new();
        let mut con_b: HashMap<u32, Contested> = HashMap::new();
        for g in &groups {
            let (a, c) = extract_twopass_windows(
                Some(&idx),
                &lib,
                &sc,
                std::slice::from_ref(g),
                guard,
                &[100.0, 100.5, 100.0],
                &[][..] as &[Ms1Scan],
                &[],
                &mass_off,
                20.0,
                &cfg,
                None,
                reassign,
                1.5,
            );
            for (cid, hits) in a {
                acc_b.entry(cid).or_default().extend(hits);
            }
            for (cid, s) in c {
                let e = con_b.entry(cid).or_default();
                e.won += s.won;
                e.lost += s.lost;
                e.n_won += s.n_won;
                e.n_lost += s.n_lost;
                e.apportioned += s.apportioned;
            }
        }
        assert_eq!(acc_all.len(), acc_b.len(), "{claim:?} reassign={reassign}");
        for (&cid, want_hits) in &acc_all {
            let got_hits = &acc_b[&cid];
            let wb: Vec<_> = want_hits.iter().map(hit_bits).collect();
            let gb: Vec<_> = got_hits.iter().map(hit_bits).collect();
            assert_eq!(gb, wb, "{claim:?} reassign={reassign} cid={cid}");
        }
        assert_eq!(con_all.len(), con_b.len(), "{claim:?} reassign={reassign}");
        for (&cid, want_c) in &con_all {
            assert_eq!(
                contested_bits(&con_b[&cid]),
                contested_bits(want_c),
                "{claim:?} reassign={reassign} cid={cid}"
            );
        }
    }
}

#[test]
fn ei25_sparse_demix_features_bit_identical_to_dense() {
    let cands = vec![
        Candidate {
            candidate_id: 0,
            base_peptide_id: 0,
            peptidoform: "AAA".into(),
            charge: 2,
            precursor_mz: 400.0,
            predicted_irt: 0.0,
            is_decoy: false,
            protein: "P1".into(),
            frag_start: 0,
            n_frag: 3,
        },
        Candidate {
            candidate_id: 1,
            base_peptide_id: 1,
            peptidoform: "BBB".into(),
            charge: 2,
            precursor_mz: 400.2,
            predicted_irt: 0.0,
            is_decoy: false,
            protein: "P2".into(),
            frag_start: 3,
            n_frag: 3,
        },
        Candidate {
            candidate_id: 2,
            base_peptide_id: 2,
            peptidoform: "CCC".into(),
            charge: 2,
            precursor_mz: 400.4,
            predicted_irt: 0.0,
            is_decoy: false,
            protein: "P3".into(),
            frag_start: 6,
            n_frag: 2,
        },
        Candidate {
            candidate_id: 3,
            base_peptide_id: 3,
            peptidoform: "DDD".into(),
            charge: 2,
            precursor_mz: 400.6,
            predicted_irt: 0.0,
            is_decoy: false,
            protein: "P4".into(),
            frag_start: 8,
            n_frag: 1,
        },
    ];
    // Cand 0 & 1 share 300.0 + have unique peaks; cand 2 is collinear with cand 0 on 300.0 & 310.0;
    // cand 3 matches nothing (absent column).
    let lib = Library::from_candidates(
        cands,
        vec![
            300.0, 310.0, 320.0, 300.0, 330.0, 340.0, 300.0, 310.0, 999.0,
        ],
        vec![1.0, 0.7, 0.4, 0.8, 0.9, 0.5, 1.0, 0.7, 0.6],
        vec![0, 1, 2, 0, 1, 2, 0, 1, 0],
        vec!["y1".into(), "y2".into(), "y3".into()],
    );
    let sc = vec![Ms2Scan {
        scan_index: 0,
        rt_seconds: 100.0,
        window: IsolationWindow {
            target_mz: 400.3,
            lower_mz: 399.5,
            upper_mz: 401.0,
            im_lower: None,
            im_upper: None,
        },
        peaks: vec![
            Peak {
                mz: 300.0,
                intensity: 120.0,
            },
            Peak {
                mz: 310.0,
                intensity: 70.0,
            },
            Peak {
                mz: 320.0,
                intensity: 35.0,
            },
            Peak {
                mz: 330.0,
                intensity: 95.0,
            },
            Peak {
                mz: 340.0,
                intensity: 40.0,
            },
        ],
        im: None,
    }];
    let idx = FragIndex::build(&lib, 20.0);
    let win = rt_windows(vec![0.0; 4], vec![1e9; 4]);
    let guard = Guard {
        win: &win,
        im_gate: false,
        pad: 0.0,
    };
    let mo = MassOffset {
        scalar_ppm: 0.0,
        grid_mz: Vec::new(),
        grid_ppm: Vec::new(),
    };
    let cfg = ExtractConfig::default();
    let mut scratch = DemixScratch::default();
    let d = demix_solve_scan_with(
        Some(&idx),
        &lib,
        &sc,
        0,
        &mo,
        20.0,
        100.0,
        guard,
        &cfg,
        &mut scratch,
    )
    .expect("solved");

    // Reconstruct dense matrix A directly from CSR for bit-exact reference comparison.
    let (m, n) = (d.m, d.n);
    let mut a = vec![0.0f64; m * n];
    for r in 0..m {
        for k in d.row_range(r) {
            a[r * n + d.row_cols[k] as usize] = d.row_vals[k];
        }
    }
    let dense_features = |cid: u32| -> DemixFeatures {
        let Some(&c_col) = d.col_of.get(&cid) else {
            return (0.0, 0.0, 0.0, 0.0, 0.0);
        };
        let coef = d.beta[c_col].max(0.0);
        let share = if d.sum_beta > 0.0 {
            coef / d.sum_beta
        } else {
            0.0
        };
        let active = if coef > 1e-6 { 1.0 } else { 0.0 };
        let (mut kept, mut total) = (0.0f64, 0.0f64);
        for r in 0..m {
            if a[r * n + c_col] <= 0.0 {
                continue;
            }
            total += d.y[r];
            let mut sub = 0.0;
            for j in 0..n {
                if j != c_col && d.a_p[j].is_finite() {
                    sub += d.a_p[j] * a[r * n + j];
                }
            }
            kept += (d.y[r] - sub).max(0.0);
        }
        let shadow_kept = if total > 0.0 {
            (kept / total).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let norm_c = (0..m)
            .map(|r| a[r * n + c_col] * a[r * n + c_col])
            .sum::<f64>()
            .sqrt();
        let mut max_collin = 0.0f64;
        if norm_c > 0.0 {
            for j in 0..n {
                if j == c_col {
                    continue;
                }
                let (mut dot, mut nj) = (0.0f64, 0.0f64);
                for r in 0..m {
                    let vc = a[r * n + c_col];
                    let vj = a[r * n + j];
                    dot += vc * vj;
                    nj += vj * vj;
                }
                let nj = nj.sqrt();
                if nj > 0.0 {
                    max_collin = max_collin.max(dot / (norm_c * nj));
                }
            }
        }
        (
            d.explained,
            active,
            share,
            max_collin.clamp(0.0, 1.0),
            shadow_kept,
        )
    };
    let bits5 = |t: DemixFeatures| {
        (
            t.0.to_bits(),
            t.1.to_bits(),
            t.2.to_bits(),
            t.3.to_bits(),
            t.4.to_bits(),
        )
    };
    for cid in 0..4u32 {
        let got = demix_features_for_with(&d, cid, &mut scratch.dot_acc, &mut scratch.touched);
        let got_standalone = demix_features_for(&d, cid);
        let want = dense_features(cid);
        assert_eq!(bits5(got), bits5(want), "cid={cid} sparse != dense");
        assert_eq!(
            bits5(got_standalone),
            bits5(want),
            "cid={cid} standalone != dense"
        );
    }
    // Collinearity sanity check: cand 0 vs cand 2 share [1.0, 0.7]; cand 0 adds 0.4.
    let (p0, p1, p2) = (1.0f32 as f64, 0.7f32 as f64, 0.4f32 as f64);
    let want_c0_c2 = ((p0 * p0 + p1 * p1) / (p0 * p0 + p1 * p1 + p2 * p2)).sqrt();
    assert!((demix_features_for(&d, 0).3 - want_c0_c2).abs() < 1e-12);
    assert_eq!(demix_features_for(&d, 3), (0.0, 0.0, 0.0, 0.0, 0.0));
}

/// The first window is far slower than the others, so the finished matches of the others
/// wait for it: only the measured bytes hold the backlog down.
#[test]
fn finished_matches_waiting_for_a_slow_window_are_bounded() {
    const WINDOWS: usize = 8;
    const PER_WINDOW: usize = 20_000;
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut mz = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (200.0 * 9.0f64.powf((x >> 11) as f64 / (1u64 << 53) as f64)) as f32
    };
    let n = WINDOWS * PER_WINDOW;
    let n_frag = 12;
    let cands = (0..n)
        .map(|i| Candidate {
            candidate_id: i as u32,
            base_peptide_id: i as u32,
            peptidoform: String::new(),
            charge: 2,
            precursor_mz: 400.0 + i as f64 * 1e-4,
            predicted_irt: 0.0,
            is_decoy: false,
            protein: String::new(),
            frag_start: i * n_frag,
            n_frag,
        })
        .collect();
    let lib = Library::from_candidates(
        cands,
        (0..n * n_frag).map(|_| mz()).collect(),
        vec![1.0; n * n_frag],
        vec![0; n * n_frag],
        vec!["b".into()],
    );
    let mut sc: Vec<Ms2Scan> = Vec::new();
    let mut groups = Vec::new();
    for w in 0..WINDOWS {
        let lower = 400.0 + (w * PER_WINDOW) as f64 * 1e-4;
        let window = IsolationWindow {
            target_mz: lower,
            lower_mz: lower - 1e-9,
            upper_mz: lower + (PER_WINDOW - 1) as f64 * 1e-4 + 1e-9,
            im_lower: None,
            im_upper: None,
        };
        let first = sc.len();
        // Window 0 also walks scans whose peaks lie below every fragment.
        let slow = if w == 0 { 3000 } else { 0 };
        for s in 0..10 + slow {
            let mut mzs: Vec<f32> = if s < 10 {
                (0..1000).map(|_| mz()).collect()
            } else {
                (0..1000).map(|k| 100.0 + 1e-3 * k as f32).collect()
            };
            mzs.sort_by(f32::total_cmp);
            sc.push(Ms2Scan {
                scan_index: sc.len() as u32,
                rt_seconds: 100.0 + sc.len() as f64,
                window,
                peaks: mzs
                    .into_iter()
                    .map(|mz| Peak { mz, intensity: 1.0 })
                    .collect(),
                im: None,
            });
        }
        groups.push(WinGroup {
            lo_cid: (w * PER_WINDOW) as u32,
            hi_cid: ((w + 1) * PER_WINDOW) as u32,
            scans: (first..sc.len()).collect(),
        });
    }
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
    let bins = FragIndex::geometry(&lib, 20.0);
    let cfg = ExtractConfig::default();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .expect("thread pool");
    let run = |budget: Option<HitBudget<'_>>| {
        let stats = LocalIndexStats::default();
        let probe = TaskProbe::Local {
            lib: &lib,
            bins: &bins,
            tol_ppm: 20.0,
            stats: &stats,
        };
        let mut per_window = vec![0.0; WINDOWS];
        let (_, backlog) = pool.install(|| {
            let mut sink = |c: Vec<(u32, &mut [Hit])>| -> bool {
                for (cid, hits) in &c {
                    per_window[*cid as usize / PER_WINDOW] += hits.len() as f64;
                }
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
                u32::MAX,
                budget,
                &mut HitAcc::default(),
                &mut HitStore::default(),
                &mut sink,
            )
        });
        (per_window, backlog)
    };
    let (loads, _) = run(None);
    let hits = loads.iter().sum::<f64>() / 12.0;
    // Read ten times low, so a piece holds ten times its share. The slow window, read as next
    // to nothing, stays in one piece and holds one thread.
    let mut estimated: Vec<f64> = loads.iter().map(|l| l / 10.0).collect();
    estimated[0] = 1.0;
    let (got, backlog) = run(Some(HitBudget {
        loads: &estimated,
        hits,
        scale: 1.0,
    }));
    assert_eq!(got, loads);
    let budget = hits * FOOTPRINT_HIT_BYTES;
    // The first tasks start on the low estimate and hold 2.8 budgets; without the measured
    // bytes in the gate 5 budgets wait.
    assert!(
        (backlog.high_water_bytes as f64) < 4.0 * budget,
        "{backlog:?} against a budget of {budget:.0} bytes"
    );
}
