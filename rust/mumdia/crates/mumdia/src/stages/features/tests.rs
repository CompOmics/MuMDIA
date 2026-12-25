use super::*;
use mumdia_core::config::ZtSwitch;

/// The active list of a features configuration alone, 1/K0 resolved by `has_im`.
fn active_features_for(cfg: &FeaturesConfig, has_im: bool) -> Vec<String> {
    active_features_fam(cfg.set, cfg.im_features.on(has_im), Q1Families::of(cfg))
}

#[test]
fn plan_chunks_cuts_only_at_candidate_boundaries() {
    // Three PSM rows for candidate 1 (top-K), one each for 2 and 3; candidate 2 has
    // no chromatogram rows at all.
    let psm = [1, 1, 1, 2, 3];
    let chrom = [1, 1, 1, 1, 3, 3];
    // One row per chunk requested: the planner must still keep a candidate whole.
    let cs = plan_chunks(&psm, &chrom, "c.parquet", 1, usize::MAX).unwrap();
    assert_eq!(
        cs.len(),
        2,
        "one chunk per candidate that has chromatogram rows"
    );
    assert_eq!((cs[0].psm_lo, cs[0].psm_hi, cs[0].chrom_rows), (0, 3, 4));
    assert_eq!((cs[1].psm_lo, cs[1].psm_hi, cs[1].chrom_rows), (3, 5, 2));
    // Every PSM row lands in exactly one chunk, in order.
    assert_eq!(cs[0].psm_lo, 0);
    assert_eq!(cs.last().unwrap().psm_hi, psm.len());
    // A chunk larger than the table is one chunk over everything.
    let one = plan_chunks(&psm, &chrom, "c.parquet", 1 << 20, usize::MAX).unwrap();
    assert_eq!(one.len(), 1);
    assert_eq!((one[0].psm_lo, one[0].psm_hi, one[0].chrom_rows), (0, 5, 6));
}

#[test]
fn plan_chunks_bounds_psm_rows_as_well_as_chromatogram_rows() {
    // Four top-K PSM rows per candidate, one chromatogram row each: the ratio the
    // chromatogram limit cannot see. With only `chunk_rows` the whole run is one
    // chunk, and the value buffers (sized in PSM rows) grow with `retain_top_peaks`
    // without any constant bounding them.
    let psm: Vec<u32> = (0..6u32).flat_map(|c| [c; 4]).collect();
    let chrom: Vec<u32> = (0..6u32).collect();
    let unbounded = plan_chunks(&psm, &chrom, "c.parquet", 1 << 20, usize::MAX).unwrap();
    assert_eq!(unbounded.len(), 1);
    assert_eq!(unbounded[0].psm_hi - unbounded[0].psm_lo, 24);

    // The PSM limit closes the chunk instead, at the end of the candidate that
    // reached it -- never inside one, so the chunk can exceed the limit by at most
    // the last candidate's PSM rows.
    let cs = plan_chunks(&psm, &chrom, "c.parquet", 1 << 20, 6).unwrap();
    assert_eq!(cs.len(), 3);
    for c in &cs {
        assert_eq!(c.psm_hi - c.psm_lo, 8, "two whole candidates per chunk");
        assert_eq!(c.chrom_rows, 2);
    }
    // Every PSM row lands in exactly one chunk, in order, whichever limit binds.
    assert_eq!(cs[0].psm_lo, 0);
    assert!(cs.windows(2).all(|w| w[0].psm_hi == w[1].psm_lo));
    assert_eq!(cs.last().unwrap().psm_hi, psm.len());
    // A limit below one candidate's PSM rows gives one candidate per chunk, not a
    // split candidate.
    let cs = plan_chunks(&psm, &chrom, "c.parquet", 1 << 20, 1).unwrap();
    assert_eq!(cs.len(), 6);
    assert!(cs.iter().all(|c| c.psm_hi - c.psm_lo == 4));
}

#[test]
fn plan_chunks_rejects_artifacts_it_cannot_join() {
    // A chromatogram candidate the PSM table does not have.
    let e = plan_chunks(&[1, 2], &[1, 9], "c.parquet", 1 << 20, usize::MAX).unwrap_err();
    assert!(format!("{e}").contains("candidate 9"), "{e}");
    // A candidate whose rows are not contiguous.
    let e = plan_chunks(&[1, 2, 1], &[1], "c.parquet", 1 << 20, usize::MAX).unwrap_err();
    assert!(format!("{e}").contains("more than one run"), "{e}");
}

#[test]
fn peptide_length_ignores_mods() {
    assert_eq!(peptide_length("PEPC[Carbamidomethyl]M[Oxidation]IDE"), 8);
    assert_eq!(peptide_length("PEPTIDE"), 7);
    // DECOY_ marker letters must not count as residues (label-leak guard).
    assert_eq!(peptide_length("DECOY_PEPTIDE"), 7);
    assert_eq!(peptide_length("DECOY_PEPC[Carbamidomethyl]IDE"), 7);
}

#[test]
fn feature_sets_sized() {
    assert_eq!(active_features(FeatureSet::Minimal, false).len(), 14);
    assert_eq!(active_features(FeatureSet::Rich, false).len(), 14 + 30);
    // Extended = minimal + rich + the family battery, and its names are unique.
    let ext = active_features(FeatureSet::Extended, false);
    // +6 psms-derived extras: 3 co-elution peak-contest metrics
    // (peak_contested_frac + peak_contested_count_frac + peak_apportioned_frac)
    // + 3 charge-corroboration features.
    assert_eq!(ext.len(), 14 + 30 + extended_names(false).len() + 6);
    let uniq: std::collections::HashSet<&String> = ext.iter().collect();
    assert_eq!(
        uniq.len(),
        ext.len(),
        "duplicate feature name in Extended set"
    );
}

/// The ion-mobility family is an `extended` family, appended after the env-gated ones
/// and before the psms-derived extras, only when the resolved switch is on; the smaller
/// sets never carry it. With it off every set, and so every schema id, is unchanged.
#[test]
fn the_ion_mobility_family_is_an_appended_extended_family() {
    for set in [FeatureSet::Minimal, FeatureSet::Rich] {
        assert_eq!(active_features(set, true), active_features(set, false));
    }
    let off = active_features(FeatureSet::Extended, false);
    let on = active_features(FeatureSet::Extended, true);
    assert_eq!(on.len(), off.len() + im::NAMES.len());
    let n_fam = 14 + 30 + extended_names(false).len();
    assert_eq!(
        on[..n_fam],
        off[..n_fam],
        "the families before it are unchanged"
    );
    assert_eq!(
        on[n_fam..n_fam + im::NAMES.len()],
        im::NAMES.iter().map(|s| s.to_string()).collect::<Vec<_>>()[..],
        "the family follows the env-gated families"
    );
    assert_eq!(
        on[n_fam + im::NAMES.len()..],
        off[n_fam..],
        "then the extras"
    );
    let uniq: std::collections::HashSet<&String> = on.iter().collect();
    assert_eq!(uniq.len(), on.len(), "an ion-mobility name shadows another");
    assert_ne!(feature_schema_id(&on), feature_schema_id(&off));
    // The value plan follows the names: one value per name, in order.
    assert_eq!(
        extended_value_plan(true)
            .iter()
            .map(Vec::len)
            .sum::<usize>(),
        extended_names(true).len()
    );
    // Resolution: off and on are kept, auto follows the run.
    let mut cfg = FeaturesConfig {
        set: FeatureSet::Extended,
        ..FeaturesConfig::default()
    };
    assert_eq!(active_features_for(&cfg, true), off);
    cfg.im_features = ImFeatures::On;
    assert_eq!(active_features_for(&cfg, false), on);
    cfg.im_features = ImFeatures::Auto;
    assert_eq!(active_features_for(&cfg, false), off);
    assert_eq!(active_features_for(&cfg, true), on);
    // The compact preset has none of the family.
    let compact = include_str!("../feature_presets/compact.txt");
    for n in im::NAMES {
        assert!(
            !compact.lines().any(|l| l.trim() == *n),
            "{n} in the compact preset"
        );
    }
}

/// The family reads the per-point 1/K0 the Evidence carries on its elution axis, and the
/// scalars the caller fills from psms_extracted; `extended_values` hands them on last.
#[test]
fn the_ion_mobility_family_reads_the_evidence() {
    let axis: Vec<f32> = (0..7).map(|k| 100.0 + k as f32).collect();
    let traces: Vec<Vec<f32>> = vec![
        vec![1.0, 3.0, 9.0, 20.0, 8.0, 2.0, 0.5],
        vec![0.5, 2.0, 7.0, 15.0, 6.0, 1.0, 0.25],
        vec![0.0, 1.0, 2.0, 4.0, 2.0, 0.5, 0.0],
    ];
    let mobility: Vec<Vec<f32>> = vec![
        vec![0.90, 0.91, 0.90, 0.92, 0.91, 0.90, 0.90],
        vec![0.95, 0.94, 0.96, 0.95, 0.94, 0.95, 0.95],
        vec![0.0, 0.93, 0.93, 0.94, 0.93, 0.92, 0.0],
    ];
    let rows = |with_im: bool| -> Vec<ChromRow> {
        (0..3)
            .map(|i| ChromRow {
                frag_name: ["y3", "y4", "b2"][i],
                frag_mz: 300.0 + i as f64,
                frag_obs_mz: 300.0 + i as f64,
                pred_int: [0.8f32, 0.6, 0.5][i],
                rt: &axis,
                inten: &traces[i],
                im: if with_im { &mobility[i] } else { &[] },
            })
            .collect()
    };
    let (with, without) = (rows(true), rows(false));
    let mut e = build_evidence(&with, align_traces(&with), &[], 103.0, 0.5, 1);
    let plain = build_evidence(&without, align_traces(&without), &[], 103.0, 0.5, 1);
    assert!(plain.im_traces.is_empty());
    assert_eq!(e.im_traces.len(), 3);
    assert_eq!(e.im_traces[0].len(), e.axis.len());
    // The traces are those of the 1/K0-free build: reading 1/K0 moves nothing else.
    assert_eq!(e.traces, plain.traces);
    e.apex_im = Some(0.92);
    e.im_pred_cal = Some(0.93);
    e.ms1_apex_im = Some(0.925);
    e.apex_im_mad = Some(0.01);
    let fam = im::values(&e);
    assert_eq!(fam.len(), im::NAMES.len());
    assert!((fam[0] + 0.01).abs() < 1e-12, "{fam:?}");
    assert!(fam[7] > 0.0 && fam[8] > 0.0, "{fam:?}");
    let all = extended_values(&e, true);
    assert_eq!(all.len(), extended_names(true).len());
    assert_eq!(all[all.len() - im::NAMES.len()..], fam[..]);
    assert_eq!(
        all[..all.len() - im::NAMES.len()],
        extended_values(&e, false)[..],
        "the other families are unchanged"
    );
}

#[test]
fn unavailable_rt_calibration_contributes_zero_error() {
    assert_eq!(calibrated_rt_error(600.0, f64::NAN), 0.0);
    assert_eq!(calibrated_rt_error(600.0, f64::INFINITY), 0.0);
    assert_eq!(calibrated_rt_error(600.0, 580.0), 20.0);
}

#[test]
fn xcorr_aligned_traces() {
    let a = vec![0.0, 1.0, 2.0, 1.0, 0.0];
    let (lag, shape) = best_xcorr(&a, &a, 3);
    assert_eq!(lag, 0);
    assert!(shape > 0.99);
}

// --- trace alignment (the fast path must reproduce the union-and-map build) ---

fn row<'a>(name: &'a str, pred: f32, rt: &'a [f32], inten: &'a [f32]) -> ChromRow<'a> {
    ChromRow {
        frag_name: name,
        frag_mz: 100.0,
        frag_obs_mz: 100.0,
        pred_int: pred,
        rt,
        inten,
        im: &[],
    }
}

fn same(a: &TraceAlign, b: &TraceAlign) {
    assert_eq!(
        a.axis_full.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        b.axis_full.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "axis differs"
    );
    assert_eq!(a.traces_full.len(), b.traces_full.len(), "fragment count");
    for (i, (x, y)) in a.traces_full.iter().zip(&b.traces_full).enumerate() {
        assert_eq!(
            x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "fragment {i} trace differs"
        );
    }
}

/// The MS1 XIC resampling exactly as it stood before the identity fast path: one map
/// per isotope keyed on the RT bit pattern, a full-window vector, then the peak slice.
/// A transcription of the replaced code, kept as the reference.
fn old_ms1_xic(axis_full: &[f32], ms1_rows: &[ChromRow], lo: usize, hi: usize) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    for name in ["ms1_mono", "ms1_iso1", "ms1_iso2"] {
        if let Some(r) = ms1_rows.iter().find(|r| r.frag_name == name) {
            let map: HashMap<u32, f32> =
                r.rt.iter()
                    .zip(r.inten.iter())
                    .map(|(&t, &v)| (t.to_bits(), v))
                    .collect();
            let full: Vec<f64> = axis_full
                .iter()
                .map(|t| *map.get(&t.to_bits()).unwrap_or(&0.0) as f64)
                .collect();
            out.push(full[lo..=hi].to_vec());
        }
    }
    if out.len() == 3 {
        out
    } else {
        Vec::new()
    }
}

#[test]
fn rows_without_a_single_point_give_the_default_features_instead_of_a_panic() {
    // Every trace empty, as after `clip_rows` on a window that holds no scan: the
    // union axis is empty, its peak window `0..=0` is past its end.
    let rows = vec![row("y3", 0.9, &[], &[]), row("b4", 0.4, &[], &[])];
    let clipped = clip_rows(&[row("y3", 0.9, &[10.0, 11.0], &[5.0, 6.0])], 500.0, 600.0);
    assert!(clipped[0].rt.is_empty());
    for rows in [rows, clipped] {
        let al = align_traces(&rows);
        assert!(al.axis_full.is_empty());
        let obs = apex_intensities(&rows, 10.0);
        let pred: Vec<f64> = rows.iter().map(|r| r.pred_int as f64).collect();
        let win = peak_window(&al.axis_full, &al.traces_full, &pred, 10.0, 1.0 / 3.0, 0);
        let peak = PeakTraces::new(&al, &pred, win);
        assert!(peak.traces.iter().all(|t| t.is_empty()));
        for bound in [false, true] {
            let ff = fragment_features(&rows, &al, &obs, None, 10.0, 0.9, bound, 1.0 / 3.0, 0);
            assert_eq!(ff.n_observations, 0.0);
            assert_eq!(ff.frag_corr, 0.0);
        }
    }
}

#[test]
fn the_union_axis_keeps_both_signed_zeros_and_one_of_each_nan() {
    // Two rows on different axes (so the union build runs): one samples -0.0, the other
    // +0.0. `dedup()` kept -0.0 alone and the second row's point at +0.0 was lost.
    let nan = f32::NAN;
    let (rt_a, rt_b) = ([-0.0f32, 1.0, nan], [0.0f32, 2.0, nan]);
    let a = row("y3", 0.9, &rt_a, &[3.0, 4.0, 1.0]);
    let b = row("b4", 0.4, &rt_b, &[7.0, 8.0, 2.0]);
    let al = align_union(&[a, b]);
    let bits: Vec<u32> = al.axis_full.iter().map(|t| t.to_bits()).collect();
    assert_eq!(
        bits,
        [-0.0f32, 0.0, 1.0, 2.0, nan]
            .iter()
            .map(|t| t.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(al.traces_full[0], vec![3.0, 0.0, 4.0, 0.0, 1.0]);
    assert_eq!(al.traces_full[1], vec![0.0, 7.0, 0.0, 8.0, 2.0]);
    // An intensity list shorter than its axis ends the apex search, it does not index
    // past the list.
    let short = row("y5", 0.2, &[1.0, 2.0, 3.0], &[9.0]);
    assert_eq!(apex_intensities(&[short], 3.0), vec![9.0]);
}

#[test]
fn ms1_rows_on_the_fragment_axis_skip_the_map_bit_for_bit() {
    // The fast path applies when the MS1 row samples the fragments' own axis, which is
    // what extract writes; every other shape must still reach the map. Both must equal
    // the map build it replaced, bit for bit, including signed zeros and subnormals.
    let grid: Vec<f32> = (0..12).map(|k| 100.0 + k as f32 * 1.5).collect();
    let shifted: Vec<f32> = grid.iter().map(|t| t + 0.25).collect();
    let every_other: Vec<f32> = grid.iter().step_by(2).copied().collect();
    let tr_a: Vec<f32> = (0..12)
        .map(|k| ((k as f32 - 6.0).abs() * -3.0 + 20.0).max(0.0))
        .collect();
    let tr_b: Vec<f32> = (0..12).map(|k| (k * 7 % 5) as f32).collect();
    let iso = |k: usize| -> Vec<f32> {
        let mut v: Vec<f32> = (0..12).map(|i| (i * (k + 3) % 11) as f32 * 10.0).collect();
        v[1] = -0.0;
        v[2] = f32::MIN_POSITIVE / 4.0; // subnormal
        v
    };
    let (i0, i1, i2) = (iso(0), iso(1), iso(2));
    let long: Vec<f32> = i1.iter().chain([5.0f32, 6.0].iter()).copied().collect();
    let short_vals: Vec<f32> = i2.iter().step_by(2).copied().collect();
    let frags = vec![row("y1", 1.0, &grid, &tr_a), row("b2", 0.5, &grid, &tr_b)];
    let cases: Vec<(&str, Vec<ChromRow>)> = vec![
        (
            "on axis",
            vec![
                row("ms1_mono", 0.0, &grid, &i0),
                row("ms1_iso1", 0.0, &grid, &i1),
                row("ms1_iso2", 0.0, &grid, &i2),
            ],
        ),
        (
            "shifted grid",
            vec![
                row("ms1_mono", 0.0, &shifted, &i0),
                row("ms1_iso1", 0.0, &grid, &i1),
                row("ms1_iso2", 0.0, &grid, &i2),
            ],
        ),
        (
            "sub-grid",
            vec![
                row("ms1_mono", 0.0, &grid, &i0),
                row("ms1_iso1", 0.0, &grid, &i1),
                row("ms1_iso2", 0.0, &every_other, &short_vals),
            ],
        ),
        (
            "longer intensity",
            vec![
                row("ms1_mono", 0.0, &grid, &i0),
                row("ms1_iso1", 0.0, &grid, &long),
                row("ms1_iso2", 0.0, &grid, &i2),
            ],
        ),
        (
            "empty trace",
            vec![
                row("ms1_mono", 0.0, &grid, &i0),
                row("ms1_iso1", 0.0, &[], &[]),
                row("ms1_iso2", 0.0, &grid, &i2),
            ],
        ),
        (
            "two isotopes",
            vec![
                row("ms1_mono", 0.0, &grid, &i0),
                row("ms1_iso1", 0.0, &grid, &i1),
            ],
        ),
    ];
    for (tag, ms1) in &cases {
        for apex in [109.0, 104.5, 90.0] {
            let al = align_traces(&frags);
            let axis_full = al.axis_full.clone();
            let ev = build_evidence(&frags, al, ms1, apex, 1.0 / 3.0, 0);
            // The peak window as positions on the full axis.
            let lo = axis_full
                .iter()
                .position(|&t| t as f64 == ev.axis[0])
                .unwrap();
            let hi = lo + ev.axis.len() - 1;
            let want = old_ms1_xic(&axis_full, ms1, lo, hi);
            let bits = |v: &Vec<Vec<f64>>| -> Vec<Vec<u64>> {
                v.iter()
                    .map(|t| t.iter().map(|x| x.to_bits()).collect())
                    .collect()
            };
            assert_eq!(bits(&ev.ms1_xic), bits(&want), "{tag}, apex {apex}");
        }
    }
}

/// `best_xcorr` exactly as it stood before the lag-parallel kernel: one serial pass
/// per lag, norms recomputed per call. A transcription kept as the reference.
fn old_best_xcorr(a: &[f64], b: &[f64], maxlag: i32) -> (i32, f64) {
    let n = a.len();
    if n < 2 {
        return (0, 0.0);
    }
    let na = (a.iter().map(|x| x * x).sum::<f64>()).sqrt();
    let nb = (b.iter().map(|x| x * x).sum::<f64>()).sqrt();
    if na <= 0.0 || nb <= 0.0 {
        return (0, 0.0);
    }
    let (mut best_lag, mut best_val) = (0i32, f64::MIN);
    for lag in -maxlag..=maxlag {
        let mut dot = 0.0;
        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            let j = i as i32 + lag;
            if j >= 0 && (j as usize) < n {
                dot += a[i] * b[j as usize];
            }
        }
        let v = dot / (na * nb);
        if v > best_val {
            best_val = v;
            best_lag = lag;
        }
    }
    (best_lag, best_val.max(0.0))
}

#[test]
fn lag_parallel_xcorr_matches_the_per_lag_loop_bit_for_bit() {
    // Random, sparse, constant, all-zero, single-spike, signed and tied traces at
    // every length through the 11-lag window and past it, including the lengths below
    // 2 * maxlag + 1 where no position has every lag valid, and a `b` longer than `a`
    // (the old loop read only its first `n` values but normed all of it).
    let mut rng = Lcg(0xc0ff_ee00_1234_5678);
    let mut checked = 0usize;
    for n in 0..48usize {
        for shape in 0..8u32 {
            let gen = |rng: &mut Lcg, len: usize| -> Vec<f64> {
                (0..len)
                    .map(|i| match shape {
                        0 => rng.unit() * 1e4,
                        1 => {
                            if rng.below(3) == 0 {
                                rng.unit() * 50.0
                            } else {
                                0.0
                            }
                        }
                        2 => 7.0,
                        3 => 0.0,
                        4 => {
                            if i == len / 2 {
                                3.5
                            } else {
                                0.0
                            }
                        }
                        5 => rng.unit() - 0.5,
                        6 => (rng.below(4) as f64) * 0.25,
                        _ => {
                            if i % 2 == 0 {
                                -0.0
                            } else {
                                f64::MIN_POSITIVE * rng.unit()
                            }
                        }
                    })
                    .collect()
            };
            let a = gen(&mut rng, n);
            for extra in [0usize, 3] {
                let b = gen(&mut rng, n + extra);
                for maxlag in [5i32, 3] {
                    let want = old_best_xcorr(&a, &b, maxlag);
                    let got = best_xcorr(&a, &b, maxlag);
                    assert_eq!(
                        (got.0, got.1.to_bits()),
                        (want.0, want.1.to_bits()),
                        "n {n}, shape {shape}, extra {extra}, maxlag {maxlag}"
                    );
                    let normed = best_xcorr_normed(&a, &b, maxlag, xcorr_norm(&a), xcorr_norm(&b));
                    assert_eq!((normed.0, normed.1.to_bits()), (want.0, want.1.to_bits()));
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 48 * 8 * 2 * 2);
}

#[test]
fn order_statistics_by_selection_equal_the_sorted_copy_bit_for_bit() {
    // The sort-based median and quantiles exactly as the families wrote them, against
    // selection, on vectors with ties, zeros of both signs, subnormals, infinities and
    // NaN (which `total_cmp` orders like any other value).
    fn old_median(v: &[f64]) -> f64 {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let n = s.len();
        if n % 2 == 1 {
            s[n / 2]
        } else {
            0.5 * (s[n / 2 - 1] + s[n / 2])
        }
    }
    fn old_quantile(v: &[f64], q: f64) -> f64 {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let n = s.len();
        if n == 0 {
            return 0.0;
        }
        if n == 1 {
            return s[0];
        }
        let pos = q * (n - 1) as f64;
        let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
        if lo == hi {
            s[lo]
        } else {
            let frac = pos - lo as f64;
            s[lo] * (1.0 - frac) + s[hi] * frac
        }
    }
    let mut rng = Lcg(0x0bad_cafe_d00d_f00d);
    for n in 1..70usize {
        for kind in 0..4u32 {
            let v: Vec<f64> = (0..n)
                .map(|_| match (kind, rng.below(12)) {
                    (0, _) => rng.unit() * 100.0,
                    (1, r) => (r % 4) as f64, // heavy ties
                    (2, 0) => -0.0,
                    (2, 1) => 0.0,
                    (2, 2) => f64::MIN_POSITIVE / 8.0,
                    (2, 3) => f64::INFINITY,
                    (2, _) => rng.unit() - 0.5,
                    (_, 0) => f64::NAN,
                    (_, _) => rng.unit(),
                })
                .collect();
            let bits = |x: f64| x.to_bits();
            assert_eq!(
                bits(median_select(&mut v.clone())),
                bits(old_median(&v)),
                "median, n {n}, kind {kind}"
            );
            let mut buf = v.clone();
            for q in [0.75, 0.25, 0.0, 1.0, 0.5, 1.0 / 3.0] {
                assert_eq!(
                    bits(quantile_select(&mut buf, q)),
                    bits(old_quantile(&v, q)),
                    "quantile {q}, n {n}, kind {kind}"
                );
            }
            let mut sorted = v.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            for k in [0, n / 2, n - 1] {
                assert_eq!(bits(order_stat(&mut v.clone(), k)), bits(sorted[k]));
            }
        }
    }
    assert_eq!(quantile_select(&mut [], 0.5), 0.0);
}

/// Every field of a `FragFeatures` as bit patterns, for exact comparison.
fn ff_bits(f: &FragFeatures) -> Vec<u64> {
    [
        f.frag_corr,
        f.frag_cosine,
        f.spectral_angle,
        f.coelution_mean,
        f.coelution_best,
        f.n_coelution_above,
        f.norm_manhattan,
        f.rmsd,
        f.xcorr_coelution,
        f.xcorr_shape,
        f.sum_b,
        f.sum_y,
        f.n_b,
        f.n_y,
        f.weighted_mass_error,
        f.mean_mass_error,
        f.log_sn,
        f.n_observations,
        f.base_width_rt,
        f.profile_cos,
        f.ref_corr,
        f.best_ref_corr,
        f.low_frag_coel,
        f.evidence,
        f.contrast_min,
        f.resid_corr,
        f.coel_clean,
        f.shadow_frac,
        f.elution_lo,
        f.elution_hi,
    ]
    .iter()
    .map(|v| v.to_bits())
    .collect()
}

#[test]
fn shared_pair_statistics_equal_the_per_reader_computations_bit_for_bit() {
    // Per PSM, the shared path against each reader's own computation on the SAME
    // evidence: `fragment_features` with and without the shared peak window, and the
    // Extended families with the `PairStats` cache and with it removed (every reader
    // then takes its fallback). Random traces with dropouts and ties, 1-12 fragments,
    // 3-60 points, an empty trace now and then.
    let mut rng = Lcg(0x5a5a_1234_0f0f_9876);
    let mut checked = 0usize;
    for case in 0..400u32 {
        let k = 1 + rng.below(12) as usize;
        let npts = 3 + rng.below(58) as usize;
        let grid: Vec<f32> = (0..npts).map(|i| 300.0 + i as f32 * 1.25).collect();
        let centre = rng.below(npts as u32) as f64;
        let traces: Vec<Vec<f32>> = (0..k)
            .map(|f| {
                if f > 0 && rng.below(15) == 0 {
                    return Vec::new();
                }
                let h = 10f64.powf(1.0 + 3.0 * rng.unit());
                let w = 1.0 + 4.0 * rng.unit();
                (0..npts)
                    .map(|i| {
                        if rng.below(4) == 0 {
                            return 0.0;
                        }
                        let x = (i as f64 - centre - (f % 3) as f64) / w;
                        let v = h * (-0.5 * x * x).exp() + h * 0.05 * rng.unit();
                        if case % 5 == 0 {
                            ((v / 50.0).round() * 50.0) as f32
                        } else {
                            v as f32
                        }
                    })
                    .collect()
            })
            .collect();
        let names: Vec<String> = (0..k)
            .map(|_| {
                let s = if rng.below(2) == 0 { 'b' } else { 'y' };
                let z = if rng.below(4) == 0 { "^2" } else { "" };
                format!("{s}{}{z}", 1 + rng.below(14))
            })
            .collect();
        let preds: Vec<f32> = (0..k).map(|_| rng.unit() as f32).collect();
        let rows: Vec<ChromRow> = (0..k)
            .map(|f| {
                let rt: &[f32] = if traces[f].is_empty() { &[] } else { &grid };
                ChromRow {
                    frag_name: &names[f],
                    frag_mz: 200.0 + f as f64 * 50.0,
                    frag_obs_mz: 200.0 + f as f64 * 50.0 + 0.001,
                    pred_int: preds[f],
                    rt,
                    inten: &traces[f],
                    im: &[],
                }
            })
            .collect();
        let apex = grid[centre as usize] as f64 + 0.3;
        let (frac, grace) = (1.0 / 3.0, (case % 3 == 0) as usize);

        let al = align_traces(&rows);
        let obs = apex_intensities(&rows, apex);
        let pred: Vec<f64> = rows.iter().map(|r| r.pred_int as f64).collect();
        let win = peak_window(&al.axis_full, &al.traces_full, &pred, apex, frac, grace);
        let peak = PeakTraces::new(&al, &pred, win);
        let shared = fragment_features(&rows, &al, &obs, Some(&peak), apex, 0.9, true, frac, grace);
        let own = fragment_features(&rows, &al, &obs, None, apex, 0.9, true, frac, grace);
        assert_eq!(
            ff_bits(&shared),
            ff_bits(&own),
            "fragment_features, case {case}"
        );

        let mut ev = evidence_from(&rows, al, obs, pred, peak, &[], apex);
        ev.n_matched = k as i32;
        ev.n_predicted = k as i32;
        let with_cache = extended_values(&ev, false);
        ev.pair_stats = None;
        let without = extended_values(&ev, false);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&with_cache), bits(&without), "families, case {case}");
        checked += 1;
    }
    assert_eq!(checked, 400);
}

/// The interference family's remove_ifs prune as it stood before its two means were
/// taken from the rounds' own leave-one-out values: the loop, then `mean_loo` of the
/// kept set and of `matched`, each recomputed from scratch. A transcription kept as the
/// reference.
fn old_ifs_prune(e: &Evidence, matched: &[usize], tp: usize) -> (Vec<usize>, Vec<usize>, f64) {
    let loo = |set: &[usize], f: usize| {
        crate::stats::loo_ref_corr(
            &e.traces,
            &e.pred,
            f,
            crate::stats::LooRef::SumOthers { set, len: tp },
        )
    };
    let mean_loo = |set: &[usize]| -> f64 {
        if set.len() < 2 {
            return 0.0;
        }
        let (mut s, mut c) = (0.0, 0usize);
        for &f in set {
            if f >= e.traces.len() {
                continue;
            }
            s += loo(set, f);
            c += 1;
        }
        if c > 0 {
            s / c as f64
        } else {
            0.0
        }
    };
    let mut s_set = matched.to_vec();
    let mut removed = Vec::new();
    while s_set.len() > 3 {
        let (mut min_corr, mut min_f) = (f64::INFINITY, usize::MAX);
        for &f in &s_set {
            let c = loo(&s_set, f);
            if c < min_corr {
                min_corr = c;
                min_f = f;
            }
        }
        if min_f != usize::MAX && min_corr < 0.6 {
            s_set.retain(|&x| x != min_f);
            removed.push(min_f);
        } else {
            break;
        }
    }
    let gain = mean_loo(&s_set) - mean_loo(matched);
    (s_set, removed, gain)
}

#[test]
fn the_remove_ifs_prune_reuses_its_rounds_bit_for_bit() {
    // Random PSMs, 1-16 fragments with dropouts, so that some prunes stop at once, some
    // remove a few members and stop on the threshold, and some run down to three.
    let mut rng = Lcg(0x0bad_cafe_1357_2468);
    let (mut removing, mut to_three, mut none_scored) = (0usize, 0usize, 0usize);
    for case in 0..600u32 {
        let k = 1 + rng.below(16) as usize;
        let npts = 3 + rng.below(40) as usize;
        let grid: Vec<f32> = (0..npts).map(|i| 300.0 + i as f32 * 1.25).collect();
        let centre = rng.below(npts as u32) as f64;
        let traces: Vec<Vec<f32>> = (0..k)
            .map(|f| {
                let noisy = rng.below(3) == 0;
                let h = 10f64.powf(1.0 + 3.0 * rng.unit());
                (0..npts)
                    .map(|i| {
                        if rng.below(5) == 0 {
                            return 0.0;
                        }
                        let x = (i as f64 - centre - (f % 4) as f64) / 2.5;
                        let v = if noisy {
                            h * rng.unit()
                        } else {
                            h * (-0.5 * x * x).exp() + h * 0.05 * rng.unit()
                        };
                        v as f32
                    })
                    .collect()
            })
            .collect();
        let names: Vec<String> = (0..k).map(|f| format!("y{}", f + 1)).collect();
        let preds: Vec<f32> = (0..k).map(|_| rng.unit() as f32).collect();
        let rows: Vec<ChromRow> = (0..k)
            .map(|f| ChromRow {
                frag_name: &names[f],
                frag_mz: 200.0 + f as f64 * 50.0,
                frag_obs_mz: 200.0 + f as f64 * 50.0,
                pred_int: preds[f],
                rt: &grid,
                inten: &traces[f],
                im: &[],
            })
            .collect();
        let apex = grid[centre as usize] as f64;
        let e = build_evidence(
            &rows,
            align_traces(&rows),
            &[],
            apex,
            1.0 / 3.0,
            case as usize % 2,
        );
        let tp = e.ref_profile.len();
        let matched: Vec<usize> = (0..e.pred.len())
            .filter(|&f| f < e.obs_apex.len() && e.obs_apex[f] > 0.0 && f < e.traces.len())
            .collect();
        let new = interference::ifs_prune(&e, &matched, tp);
        let old = old_ifs_prune(&e, &matched, tp);
        assert_eq!((&new.0, &new.1), (&old.0, &old.1), "sets, case {case}");
        assert_eq!(new.2.to_bits(), old.2.to_bits(), "gain, case {case}");
        if matched.len() <= 3 {
            none_scored += 1;
        } else if new.0.len() == 3 && !new.1.is_empty() {
            to_three += 1;
        } else if !new.1.is_empty() {
            removing += 1;
        }
    }
    assert!(
        removing > 0 && to_three > 0 && none_scored > 0,
        "{removing} {to_three} {none_scored}"
    );
}

#[test]
fn shared_axis_alignment_reproduces_the_union_build() {
    // The normal case: every fragment of a candidate samples ONE stored axis, so the
    // fast path applies and must be bit-identical to the map build it skips.
    let grid = [10.0f32, 11.0, 12.0, 13.0];
    let a = [0.0f32, 4.0, 9.0, 2.0];
    let b = [1.0f32, 5.0, 8.0, 0.0];
    let rows = vec![row("y1", 1.0, &grid, &a), row("y2", 0.5, &grid, &b)];
    assert!(
        align_shared_axis(&rows).is_some(),
        "rows sharing one stored axis must take the fast path"
    );
    same(&align_traces(&rows), &align_union(&rows));

    // A predicted-but-unobserved fragment carries no axis at all; it is zero-filled
    // by both builds and must not disable the fast path for the others.
    let rows = vec![
        row("y1", 1.0, &grid, &a),
        row("y2", 0.5, &[], &[]),
        row("y3", 0.2, &grid, &b),
    ];
    assert!(align_shared_axis(&rows).is_some());
    let al = align_traces(&rows);
    same(&al, &align_union(&rows));
    assert_eq!(
        al.traces_full[1],
        vec![0.0; 4],
        "empty trace is zero-filled"
    );
}

#[test]
fn alignment_falls_back_when_the_axes_are_not_one_shared_grid() {
    let g1 = [10.0f32, 11.0, 12.0];
    let g2 = [10.5f32, 11.0, 12.5];
    let v1 = [1.0f32, 2.0, 3.0];
    let v2 = [4.0f32, 5.0, 6.0];
    // Two different grids: the union has five points and each row is zero elsewhere.
    let rows = vec![row("y1", 1.0, &g1, &v1), row("y2", 1.0, &g2, &v2)];
    assert!(align_shared_axis(&rows).is_none(), "distinct axes");
    let al = align_traces(&rows);
    assert_eq!(al.axis_full, vec![10.0, 10.5, 11.0, 12.0, 12.5]);
    assert_eq!(al.traces_full[0], vec![1.0, 0.0, 2.0, 3.0, 0.0]);
    assert_eq!(al.traces_full[1], vec![0.0, 4.0, 5.0, 0.0, 6.0]);

    // Equal VALUES stored separately ARE the same axis. This used to be rejected,
    // because the precondition was `ptr::eq` and the fast path's correctness rested on
    // the chunk store's provenance rather than on the values; the answer was the same
    // then and is the same now, which is what `same` checks.
    let copy = g1;
    let rows = vec![row("y1", 1.0, &g1, &v1), row("y2", 1.0, &copy, &v2)];
    assert!(align_shared_axis(&rows).is_some());
    same(&align_traces(&rows), &align_union(&rows));

    // A non-ascending axis would be reordered by the sort, and a repeated RT value
    // would be collapsed by the dedup; both must refuse the fast path.
    let unsorted = [12.0f32, 10.0, 11.0];
    let rows = vec![row("y1", 1.0, &unsorted, &v1)];
    assert!(align_shared_axis(&rows).is_none(), "unsorted axis");
    same(&align_traces(&rows), &align_union(&rows));
    let dup = [10.0f32, 10.0, 11.0];
    let rows = vec![row("y1", 1.0, &dup, &v1)];
    assert!(align_shared_axis(&rows).is_none(), "repeated RT");
    same(&align_traces(&rows), &align_union(&rows));
}

// --- cross-charge corroboration (dense ids must reproduce the set build) ---

#[test]
fn charge_state_bitmask_matches_the_set_build() {
    // Five rows over three peptidoforms, charges repeated within a peptidoform.
    let pf = [0u32, 0, 1, 1, 2, 0];
    let z = [2i32, 3, 2, 2, 4, 2];
    let by_mask = charge_states_by_mask(&pf, 3, &z).expect("charges are in 0..32");
    assert_eq!(by_mask, charge_states_by_set(&pf, 3, &z));
    assert_eq!(by_mask, vec![2.0, 2.0, 1.0, 1.0, 1.0, 2.0]);
    assert_eq!(charge_states_per_row(&pf, 3, &z), by_mask);

    // Charge 0 and charge 31 are inside the mask; 32 and a negative are not, and the
    // fallback then carries the count.
    let edge = [0i32, 31, 0, 31, 0, 0];
    assert_eq!(
        charge_states_by_mask(&pf, 3, &edge).expect("0 and 31 fit"),
        charge_states_by_set(&pf, 3, &edge)
    );
    let out = [32i32, 3, 2, 2, 4, 2];
    assert!(charge_states_by_mask(&pf, 3, &out).is_none());
    assert_eq!(
        charge_states_per_row(&pf, 3, &out),
        charge_states_by_set(&pf, 3, &out)
    );
    let neg = [-1i32, 3, 2, 2, 4, 2];
    assert!(charge_states_by_mask(&pf, 3, &neg).is_none());
    assert_eq!(
        charge_states_per_row(&pf, 3, &neg),
        charge_states_by_set(&pf, 3, &neg)
    );
}

#[test]
#[should_panic(expected = "does not cover every PSM row")]
fn a_short_charge_column_is_an_error_not_a_partial_reduction() {
    // Both builds zip the peptidoform ids with the charges, and a zip truncates where
    // the `charge[i]` indexing it replaced panicked. A charge column that does not cover
    // every PSM row is an artifact-shape error, so it must stay loud rather than
    // silently reducing over a prefix.
    let pf = [0u32, 0, 1, 1];
    charge_states_per_row(&pf, 2, &[2i32, 3]);
}

// --- the feature -> column permutation ---

/// The per-fragment Q1 decision family is appended last under the extended set only, every column is written, and the
/// schema id changes only with it on.
#[test]
fn the_q1f_family_is_appended_last_and_only_when_asked() {
    let off = active_features(FeatureSet::Extended, false);
    let on = active_features_fam(
        FeatureSet::Extended,
        false,
        Q1Families {
            q1f: true,
            ..Default::default()
        },
    );
    assert_eq!(on.len(), off.len() + Q1F_FEATURES.len());
    assert_eq!(&on[..off.len()], &off[..]);
    assert_eq!(&on[off.len()..], Q1F_FEATURES);
    assert_eq!(
        active_features_fam(FeatureSet::Extended, false, Q1Families::default()),
        off
    );
    for set in [FeatureSet::Minimal, FeatureSet::Rich] {
        assert_eq!(
            active_features_fam(
                set,
                false,
                Q1Families {
                    q1f: true,
                    ..Default::default()
                }
            ),
            active_features(set, false)
        );
    }
    {
        let cols = &on;
        let ix = ColIx::new(cols, &extended_name_refs(false));
        let mut seen: Vec<usize> = ix
            .named()
            .into_iter()
            .chain(ix.ext.iter().copied())
            .flatten()
            .collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..cols.len()).collect::<Vec<_>>());
        for (name, i) in ix.named_pairs() {
            if let Some(i) = i {
                assert_eq!(cols[i], name);
            }
        }
    }
    let mut cfg = FeaturesConfig {
        set: FeatureSet::Extended,
        ..FeaturesConfig::default()
    };
    assert_eq!(active_features_for(&cfg, false), off);
    cfg.q1_fragment_features = ZtSwitch::On;
    assert_eq!(active_features_for(&cfg, false), on);
    assert_ne!(feature_schema_id(&on), feature_schema_id(&off));
}

/// The unfragmented-precursor and multi-scale Q1 families are appended last under the
/// extended set only, the precursor one first and the precursor-referenced multi-scale
/// columns only with both on; the schema id changes only with them.
#[test]
fn the_q1p_and_q1m_families_are_appended_last_and_only_when_asked() {
    let q1f = active_features_fam(
        FeatureSet::Extended,
        false,
        Q1Families {
            q1f: true,
            ..Default::default()
        },
    );
    let p = active_features_fam(
        FeatureSet::Extended,
        false,
        Q1Families {
            q1f: true,
            q1p: true,
            q1m: false,
            q1d: false,
            q1c: false,
        },
    );
    let m = active_features_fam(
        FeatureSet::Extended,
        false,
        Q1Families {
            q1f: true,
            q1p: false,
            q1m: true,
            q1d: false,
            q1c: false,
        },
    );
    let pm = active_features_fam(
        FeatureSet::Extended,
        false,
        Q1Families {
            q1f: true,
            q1p: true,
            q1m: true,
            q1d: false,
            q1c: false,
        },
    );
    assert_eq!(&p[..q1f.len()], &q1f[..]);
    assert_eq!(&p[q1f.len()..], Q1P_FEATURES);
    assert_eq!(&m[q1f.len()..], &q1m_features(false)[..]);
    assert_eq!(&pm[q1f.len()..q1f.len() + Q1P_FEATURES.len()], Q1P_FEATURES);
    assert_eq!(
        &pm[q1f.len() + Q1P_FEATURES.len()..],
        &q1m_features(true)[..]
    );
    assert_eq!(
        active_features_fam(
            FeatureSet::Extended,
            false,
            Q1Families {
                q1f: true,
                q1p: false,
                q1m: false,
                q1d: false,
                q1c: false,
            }
        ),
        q1f
    );
    for set in [FeatureSet::Minimal, FeatureSet::Rich] {
        assert_eq!(
            active_features_fam(
                set,
                false,
                Q1Families {
                    q1f: true,
                    q1p: true,
                    q1m: true,
                    q1d: false,
                    q1c: false,
                }
            ),
            active_features(set, false)
        );
    }
    let mut cfg = FeaturesConfig {
        set: FeatureSet::Extended,
        q1_fragment_features: ZtSwitch::On,
        ..FeaturesConfig::default()
    };
    assert!(q1s_feature_names(&cfg).is_empty());
    cfg.q1_precursor = ZtSwitch::On;
    cfg.q1_multiscale = ZtSwitch::On;
    assert_eq!(active_features_for(&cfg, false), pm);
    assert_eq!(q1s_feature_names(&cfg), &pm[q1f.len()..]);
    assert_ne!(feature_schema_id(&pm), feature_schema_id(&q1f));
    // The deconvolved-evidence family comes last.
    cfg.q1_deconvolved = ZtSwitch::On;
    let pmd = active_features_for(&cfg, false);
    assert_eq!(&pmd[..pm.len()], &pm[..]);
    assert_eq!(&pmd[pm.len()..], Q1D_FEATURES);
    assert_eq!(q1s_feature_names(&cfg), &pmd[q1f.len()..]);
}

/// The Q1-consistency family is appended last under the extended set only (after every
/// other optional family when they are on), each of its fields resolves to the column of
/// its own name in `Q1C_FEATURES` order, every column is written, and the schema id
/// changes only with it on.
#[test]
fn the_q1c_family_is_appended_last_and_only_when_asked() {
    let off = active_features(FeatureSet::Extended, false);
    let on = active_features_fam(
        FeatureSet::Extended,
        false,
        Q1Families {
            q1c: true,
            ..Default::default()
        },
    );
    assert_eq!(on.len(), off.len() + Q1C_FEATURES.len());
    assert_eq!(&on[..off.len()], &off[..]);
    assert_eq!(&on[off.len()..], Q1C_FEATURES);
    let all = active_features_fam(
        FeatureSet::Extended,
        false,
        Q1Families {
            q1f: true,
            q1c: true,
            ..Default::default()
        },
    );
    let rest = active_features_fam(
        FeatureSet::Extended,
        false,
        Q1Families {
            q1f: true,
            ..Default::default()
        },
    );
    assert_eq!(&all[..rest.len()], &rest[..]);
    assert_eq!(&all[rest.len()..], Q1C_FEATURES);
    for set in [FeatureSet::Minimal, FeatureSet::Rich] {
        assert_eq!(
            active_features_fam(
                set,
                false,
                Q1Families {
                    q1f: true,
                    q1c: true,
                    ..Default::default()
                }
            ),
            active_features(set, false)
        );
    }
    for cols in [&on, &all] {
        let ix = ColIx::new(cols, &extended_name_refs(false));
        let mut seen: Vec<usize> = ix
            .named()
            .into_iter()
            .chain(ix.ext.iter().copied())
            .flatten()
            .collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..cols.len()).collect::<Vec<_>>());
        // The assembly writes the family's values in NAMES order through these columns.
        for (k, name) in Q1C_FEATURES.iter().enumerate() {
            let want = Some(cols.len() - Q1C_FEATURES.len() + k);
            assert_eq!(ix.q1c[k], want, "{name}");
        }
    }
    let mut cfg = FeaturesConfig {
        set: FeatureSet::Extended,
        ..FeaturesConfig::default()
    };
    assert_eq!(active_features_for(&cfg, false), off);
    cfg.q1_consistency = ZtSwitch::On;
    assert_eq!(active_features_for(&cfg, false), on);
    assert_ne!(feature_schema_id(&on), feature_schema_id(&off));
}

#[test]
fn colix_covers_every_active_column() {
    for set in [FeatureSet::Minimal, FeatureSet::Rich, FeatureSet::Extended] {
        let cols = active_features(set, false);
        let ext = extended_name_refs(false);
        let ix = ColIx::new(&cols, &ext);
        // Every column the assembly resolves must agree with the name lookup it
        // replaced, and together they must account for each active column exactly
        // once: a mistyped field would resolve to None and leave a column unwritten.
        let mut seen: Vec<usize> = ix
            .named()
            .into_iter()
            .chain(ix.ext.iter().copied())
            .flatten()
            .collect();
        seen.sort_unstable();
        assert_eq!(
            seen,
            (0..cols.len()).collect::<Vec<_>>(),
            "{set:?}: the assembly does not write each active column exactly once"
        );
        // The extended names resolve only under the Extended set.
        if !matches!(set, FeatureSet::Extended) {
            assert!(ix.ext.iter().all(|c| c.is_none()), "{set:?}");
        }
    }
}

#[test]
fn colix_resolves_each_field_to_the_column_its_own_name_denotes() {
    // Coverage alone only proves the permutation is TOTAL. It cannot see a field
    // resolving to the wrong column, because a permutation stays a permutation under a
    // swap. This pins each field to the index of the column spelled like it, which is
    // what the string literal it replaced did, taking the names from the field list via
    // `stringify!` rather than repeating them.
    for set in [FeatureSet::Minimal, FeatureSet::Rich, FeatureSet::Extended] {
        let cols = active_features(set, false);
        let ext = extended_name_refs(false);
        let ix = ColIx::new(&cols, &ext);
        for (name, got) in ix.named_pairs() {
            let want = cols.iter().position(|c| c == name);
            assert_eq!(got, want, "{set:?}: field '{name}' resolved to {got:?}");
        }
        for (name, got) in ext.iter().zip(&ix.ext) {
            let want = cols.iter().position(|c| c == name);
            assert_eq!(*got, want, "{set:?}: extended '{name}' resolved to {got:?}");
        }
    }
    // This still cannot catch a transposition in the ASSEMBLY itself -- writing
    // `ff.frag_corr` into the `frag_cosine` column and vice versa resolves both fields
    // correctly and covers every column once. No structural check can: a swap leaves a
    // permutation a permutation. `extended_features_match_the_pre_permutation_build`
    // is the test that sees it, by comparing the values against a digest captured from
    // the name-keyed assembly.
}

#[test]
fn value_matrix_hands_its_columns_over_by_move() {
    let mut m = ValueMatrix::new(3, 2);
    m.set(Some(1), 0, 7.5);
    m.set(Some(1), 1, -1.0);
    m.set(None, 0, 99.0); // a feature outside the active set is dropped
    assert_eq!(m.column(1), &[7.5, -1.0]);
    // A taken column leaves nothing behind: the write moves the values out rather than
    // copying them, which is what stopped the matrix existing twice at the write.
    let before = m.payload_bytes();
    assert_eq!(m.take_column(1), vec![7.5, -1.0]);
    assert_eq!(m.column(0), &[0.0, 0.0]);
    assert_eq!(
        m.payload_bytes(),
        before - 2 * std::mem::size_of::<f64>(),
        "payload_bytes must measure what is still held, not the original shape"
    );
}

#[test]
fn value_matrix_columns_are_one_block_each() {
    // The per-column layout is what lets the writer take the columns by move, and it is
    // also the one place this change adds heap blocks rather than removing them. The
    // arithmetic that makes it acceptable: one block per column, at most two matrices in
    // flight, against the 1,048,576 mappings a process gets.
    let cols = active_features(FeatureSet::Extended, false).len();
    let m = ValueMatrix::new(cols, 4096);
    assert_eq!(m.cols.len(), cols);
    assert!(
        2 * cols < 1_048_576 / 1000,
        "two matrices in flight must stay far under the mapping limit: {cols} columns"
    );
    assert_eq!(m.payload_bytes(), cols * 4096 * std::mem::size_of::<f64>());
}

#[test]
fn the_in_flight_peak_is_not_two_matrices() {
    // What the report used to assert (`2 * largest_chunk`) was the in-line write's peak:
    // one matrix plus the copy of it. With the writer thread there is no copy, but the
    // previous chunk's columns are still held while this chunk's matrix AND its extended
    // buffer are live, so the overlap is wider than 2x. The report measures the three;
    // this pins the arithmetic that makes the old constant wrong.
    let (rows, n_cols) = (
        4096usize,
        active_features(FeatureSet::Extended, false).len(),
    );
    let n_ext = extended_name_refs(false).len();
    let matrix = n_cols * rows * std::mem::size_of::<f64>();
    let ext = n_ext * rows * std::mem::size_of::<f64>();
    let in_flight = matrix + ext + matrix;
    assert!(
        in_flight > 2 * matrix,
        "the overlap must be reported as more than two matrices: {in_flight} vs {}",
        2 * matrix
    );
    assert!(
        n_ext * 100 / n_cols >= 80,
        "the extended buffer is ~0.87x a matrix"
    );
}

/// `coelution::weighted_reference` exactly as it stood before the fold: EVERY trace,
/// weight `pred.get(i).unwrap_or(0.0)`, `n = t.min(tr.len())`. A transcription of
/// deleted code, kept so the equality claim is pinned against the old build rather
/// than against a second description of the new one -- do not tidy it into the new
/// shape.
#[allow(clippy::needless_range_loop)]
fn old_coelution_weighted_reference(traces: &[Vec<f64>], pred: &[f64], t: usize) -> Vec<f64> {
    let mut r = vec![0.0f64; t];
    for (i, tr) in traces.iter().enumerate() {
        let w = pred.get(i).cloned().unwrap_or(0.0);
        let n = t.min(tr.len());
        for j in 0..n {
            r[j] += w * tr[j];
        }
    }
    r
}

/// `interference`'s inline `rfull` exactly as it stood before the fold: `for f in 0..k`
/// under an `f < traces_full.len()` guard, `n = x.len().min(t)`. Same rule as above:
/// a transcription, not a rewrite.
#[allow(clippy::needless_range_loop)]
fn old_interference_rfull(traces_full: &[Vec<f64>], pred: &[f64], t: usize) -> Vec<f64> {
    let mut rfull = vec![0.0f64; t];
    for f in 0..pred.len() {
        if f < traces_full.len() {
            let x = &traces_full[f];
            let w = pred[f];
            let n = x.len().min(t);
            for j in 0..n {
                rfull[j] += w * x[j];
            }
        }
    }
    rfull
}

#[test]
fn the_cached_full_window_reference_is_the_profile_both_families_built() {
    // Pins the OLD builds, which live in `old_coelution_weighted_reference` and
    // `old_interference_rfull` above rather than inline here. One negative predicted
    // intensity, because that is exactly where the third build
    // (`chromatographic::weighted_profile`, which clamps at zero) parts company and
    // why it is not folded in.
    let axis: Vec<f32> = (0..7).map(|k| 100.0 + k as f32).collect();
    let traces: Vec<Vec<f32>> = vec![
        vec![1.0, 3.0, 9.0, 20.0, 8.0, 2.0, 0.5],
        vec![0.5, 2.0, 7.0, 15.0, 6.0, 1.0, 0.25],
        vec![0.0, 1.0, 2.0, 4.0, 2.0, 0.5, 0.0],
    ];
    let preds = [0.8f32, -0.3, 0.5];
    let rows: Vec<ChromRow> = (0..3)
        .map(|i| ChromRow {
            frag_name: ["y3", "y4", "b2"][i],
            frag_mz: 300.0 + i as f64,
            frag_obs_mz: 300.0 + i as f64,
            pred_int: preds[i],
            rt: &axis,
            inten: &traces[i],
            im: &[],
        })
        .collect();
    let al = align_traces(&rows);
    let e = build_evidence(&rows, al, &[], 103.0, 0.5, 1);

    let tf = e.axis_full.len();
    let old_coelution = old_coelution_weighted_reference(&e.traces_full, &e.pred, tf);
    let old_interference = old_interference_rfull(&e.traces_full, &e.pred, tf);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
    assert_eq!(bits(&e.ref_profile_full), bits(&old_coelution));
    assert_eq!(bits(&e.ref_profile_full), bits(&old_interference));
    assert_eq!(e.ref_profile_full.len(), e.axis_full.len());
    // The negative weight is really in play, so the equality above is not the trivial
    // one, and the clamped third build really does differ.
    assert!(e.pred.iter().any(|&w| w < 0.0));
    let clamped: Vec<f64> = (0..tf)
        .map(|t| {
            e.traces_full
                .iter()
                .enumerate()
                .map(|(f, x)| e.pred[f].max(0.0) * x[t])
                .sum()
        })
        .collect();
    assert_ne!(
        bits(&e.ref_profile_full),
        bits(&clamped),
        "a clamped profile must not be substitutable for the raw-weighted one"
    );

    // The Evidence above has `traces_full.len() == pred.len()` and uniform trace
    // lengths, which is all `build_evidence` can produce, so on its own it never
    // exercises the two conditions under which the three builds could differ at all.
    // Call the function directly on them: traces both SHORTER and LONGER than the
    // window, and a trace with no predicted intensity behind it.
    let ragged: Vec<Vec<f64>> = vec![
        vec![1.0, 2.0, 3.0],                // shorter than the window
        vec![0.5, 1.5, 2.5, 3.5, 4.5, 5.5], // longer than the window
        vec![9.0, 9.0, 9.0, 9.0, 9.0],      // beyond `pred`: weighted 0.0, or skipped
    ];
    let rp = [0.8f64, -0.3];
    let t = 5usize;
    let new = weighted_reference_full(&ragged, &rp, t);
    assert_eq!(new.len(), t);
    assert_eq!(bits(&new), bits(&old_interference_rfull(&ragged, &rp, t)));
    assert_eq!(
        bits(&new),
        bits(&old_coelution_weighted_reference(&ragged, &rp, t))
    );
    assert!(new.iter().any(|&v| v != 0.0), "not the trivial equality");

    // Where the new build and the OLD COELUTION build are not identical, and why it
    // cannot be reached. The old build multiplied every trace past `pred` by a literal
    // 0.0, and `0.0 * NaN` is NaN, where `.take(pred.len())` skips it. coelution reads
    // the profile only under `has_full`, which requires
    // `traces_full.len() == pred.len()`, so a trace without a predicted intensity never
    // reaches it; interference's loop was already `min(k, traces_full.len())` and so
    // agrees with the new build even here.
    let mut poisoned = ragged.clone();
    poisoned[2][0] = f64::NAN;
    let new_p = weighted_reference_full(&poisoned, &rp, t);
    assert!(
        new_p[0].is_finite(),
        "the extra trace is skipped, not weighted"
    );
    assert!(
        old_coelution_weighted_reference(&poisoned, &rp, t)[0].is_nan(),
        "0.0 * NaN is the divergence the `has_full` guard makes unreachable"
    );
    assert_eq!(
        bits(&new_p),
        bits(&old_interference_rfull(&poisoned, &rp, t))
    );
}

#[test]
fn a_wrong_length_full_window_reference_is_rebuilt_rather_than_read_short() {
    // `Evidence` is `pub` with `pub` fields and three test fixtures already fill
    // `ref_profile_full` with `vec![]`. Under a `debug_assert` a wrong length degraded
    // SILENTLY in release -- `sum_full_profile` 0, `peak_bounds` and the second-peak
    // scan skipped, `pearson` over the shorter overlap. Both readers now check the
    // length and rebuild, so every one of these must reproduce the values the correctly
    // built Evidence gives.
    let axis: Vec<f32> = (0..9).map(|k| 100.0 + k as f32).collect();
    let traces: Vec<Vec<f32>> = vec![
        vec![1.0, 3.0, 9.0, 20.0, 30.0, 18.0, 6.0, 2.0, 0.5],
        vec![0.5, 2.0, 7.0, 15.0, 24.0, 13.0, 4.0, 1.0, 0.25],
        vec![0.2, 1.0, 2.0, 4.0, 7.0, 3.0, 1.0, 0.5, 0.1],
    ];
    let preds = [0.8f32, 0.5, 0.3];
    let build = || {
        let rows: Vec<ChromRow> = (0..3)
            .map(|i| ChromRow {
                frag_name: ["y3", "y4", "b2"][i],
                frag_mz: 300.0 + i as f64,
                frag_obs_mz: 300.0 + i as f64,
                pred_int: preds[i],
                rt: &axis,
                inten: &traces[i],
                im: &[],
            })
            .collect();
        let al = align_traces(&rows);
        build_evidence(&rows, al, &[], 104.0, 0.5, 1)
    };
    let good = build();
    let tf = good.axis_full.len();
    assert!(tf >= 3 && good.traces_full.len() == good.pred.len());
    assert_eq!(good.ref_profile_full.len(), tf);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
    let want_coel = bits(&coelution::values(&good));
    let want_intf = bits(&interference::values(&good));
    // A field that is empty, one short, and one long: none of them may change a value.
    for bad in [vec![], vec![0.0; tf - 1], vec![1.0e9; tf + 3]] {
        let mut broken = build();
        broken.ref_profile_full = bad;
        assert_eq!(bits(&coelution::values(&broken)), want_coel);
        assert_eq!(bits(&interference::values(&broken)), want_intf);
    }
    // And the check really is a check: a wrong profile of the RIGHT length is read as
    // given, so the guard is a length contract and nothing more.
    let mut wrong = build();
    wrong.ref_profile_full = vec![1.0e9; tf];
    assert_ne!(bits(&interference::values(&wrong)), want_intf);
}

#[test]
fn moving_a_chunk_boundary_moves_parquet_bytes_above_one_row_group() {
    // `CHUNK_PSM_ROWS` moves production chunk boundaries (39 chunks rather than 38 at
    // the docs/27 shape), and a chunk is one `TableWriter::write_cols` call. Whether
    // that moves the FILE was asserted rather than shown, and the smoke cannot show it
    // either way because it runs one chunk. So measure the writer directly, at the two
    // scales that matter.
    //
    // The answer is that it does, and the claim of a byte-identical features.parquet
    // under a binding PSM cap is therefore wrong: parquet splits a column chunk into
    // data pages on accumulated bytes, and the page-boundary check happens at the end
    // of each `write_batch_size` slice of each write CALL, so a different call pattern
    // lands the checks in different places. Only the feature VALUES are invariant, and
    // those are what `extended_features_are_chunk_invariant` pins. Nothing downstream
    // of features reads parquet bytes; the artifact hash in the manifest is provenance.
    //
    // The column is 75% distinct, so the writer's encoding plan (mumdia-io
    // `EncodingPlan`) keeps its dictionary and the dictionary limit falls back to PLAIN
    // part-way through each row group, at a page check. A near-unique column is the
    // opposite case since the plan: it is written PLAIN, its pages are cut only at the
    // 1 MB page size, and a 65,536-row f64 chunk is one page, so no call pattern moves it
    // (the last assertion).
    let dir = std::env::temp_dir().join("mumdia_features_writecalls");
    std::fs::create_dir_all(&dir).unwrap();
    let write_values = |tag: &str, n: usize, step: usize, value: fn(usize) -> f64| {
        let p = dir
            .join(format!("wcb_{tag}.parquet"))
            .to_string_lossy()
            .to_string();
        let mut w = TableWriter::new(&p).with_row_group_rows(FEATURE_ROW_GROUP_ROWS);
        let mut lo = 0usize;
        while lo < n {
            let hi = (lo + step).min(n);
            let vals: Vec<f64> = (lo..hi).map(value).collect();
            w.write_cols(vec![Col::F64("v".into(), vals)]).unwrap();
            lo = hi;
        }
        w.close().unwrap();
        p
    };
    let write = |tag: &str, n: usize, step: usize| -> String {
        write_values(tag, n, step, |i| ((i * 3 / 4) as f64) * 1.000_001)
    };
    let hash = |p: &str| mumdia_io::hash::blake3_file(p).unwrap();

    // Below one row group the whole table is encoded in a single flush, so the call
    // pattern cannot reach the page boundaries: byte-identical, which is why the 61-row
    // `extended_features_are_chunk_invariant` fixture is byte-identical in all three of
    // its arms and why that tells us nothing about a production table.
    let small = 4_000usize;
    assert_eq!(
        hash(&write("small_one", small, small)),
        hash(&write("small_many", small, 37)),
        "one row group: the call pattern cannot move a page"
    );

    // Above it, it can and does. 68,523 is the docs/27 PSM rows per chunk, i.e. exactly
    // the boundary this constant moves.
    let big = 300_000usize;
    let one = hash(&write("big_one", big, big));
    for step in [1_000usize, 40_000, 68_523] {
        assert_ne!(
            one,
            hash(&write(&format!("big_{step}"), big, step)),
            "step {step}: a moved write-call boundary is expected to move the bytes"
        );
    }
    // Not every pattern differs: a step equal to the row group size reproduces the
    // single-call file, which is why this has to be measured rather than reasoned.
    assert_eq!(
        one,
        hash(&write("big_rg", big, FEATURE_ROW_GROUP_ROWS)),
        "a step equal to the row group size lands every page check where one call did"
    );
    let unique =
        |tag: &str, step: usize| hash(&write_values(tag, big, step, |i| (i as f64) * 1.000_001));
    let one_unique = unique("uniq_one", big);
    for step in [1_000usize, 40_000, 68_523] {
        assert_eq!(
            one_unique,
            unique(&format!("uniq_{step}"), step),
            "step {step}: a near-unique column is one PLAIN page per row group"
        );
    }
}

// --- the whole chunked pass, end to end ---

/// Crafted psms_extracted + chromatograms for the Extended feature set: shared window
/// grids, a predicted-but-unobserved fragment, candidates with no chromatogram rows at
/// all, MS1 isotope XICs, b/y and multiply-charged fragment names, and several charge
/// states per peptidoform.
fn craft_extended_inputs(dir: &std::path::Path, n_cand: u32) -> (String, String) {
    craft_extended_inputs_q1(dir, n_cand, false)
}

/// [`craft_extended_inputs`], with the per-fragment Q1 decision lists of psms_extracted
/// v6 (`q1f_frag_class`, `q1f_frag_offset`, `q1f_frag_corr2d`) when `q1_lists`: one entry
/// per chromatogram fragment row in their order, and three for a candidate without
/// chromatogram rows (a length the family must read as no decision).
fn craft_extended_inputs_q1(
    dir: &std::path::Path,
    n_cand: u32,
    q1_lists: bool,
) -> (String, String) {
    let psms = dir.join("psms_ext.parquet").to_string_lossy().to_string();
    let chrom = dir.join("chrom_ext.parquet").to_string_lossy().to_string();
    let (mut cid, mut base): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
    let (mut rt_lo, mut rt_hi): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let (mut apex_rt, mut cal, mut mz): (Vec<f64>, Vec<f64>, Vec<f64>) =
        (Vec::new(), Vec::new(), Vec::new());
    let mut apex_int: Vec<f32> = Vec::new();
    let (mut nmatch, mut corun, mut z): (Vec<i32>, Vec<i32>, Vec<i32>) =
        (Vec::new(), Vec::new(), Vec::new());
    let (mut label, mut pform, mut prot): (Vec<String>, Vec<String>, Vec<String>) =
        (Vec::new(), Vec::new(), Vec::new());
    let (mut ccid, mut cname): (Vec<u32>, Vec<String>) = (Vec::new(), Vec::new());
    let (mut cfmz, mut cobsmz): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut cpint: Vec<f32> = Vec::new();
    let (mut crt, mut cint): (Vec<Vec<f32>>, Vec<Vec<f32>>) = (Vec::new(), Vec::new());
    let mut qcls: Vec<Vec<f32>> = Vec::new();
    let mut qoff: Vec<Vec<f32>> = Vec::new();
    let mut qc2d: Vec<Vec<f32>> = Vec::new();
    for c in 0..n_cand {
        let apex = 100.0 + c as f64 * 7.0;
        let nq = if c % 7 == 6 { 3 } else { 2 + (c % 4) as usize };
        let sign = if c % 2 == 0 { 1.0f32 } else { -1.0 };
        let cls: Vec<f32> = (0..nq)
            .map(|f| [1.0, 2.0, 0.0, 1.0][(f + c as usize) % 4])
            .collect();
        qoff.push(
            (0..nq)
                .map(|f| {
                    if cls[f] == 0.0 {
                        f32::NAN
                    } else {
                        sign * (f as f32 * 0.7 - 0.5)
                    }
                })
                .collect(),
        );
        qc2d.push(
            (0..nq)
                .map(|f| {
                    if cls[f] == 0.0 {
                        f32::NAN
                    } else {
                        0.3 + 0.2 * f as f32
                    }
                })
                .collect(),
        );
        qcls.push(cls);
        cid.push(c);
        base.push(c / 3);
        apex_rt.push(apex);
        cal.push(apex - 1.5);
        let (left, right) = rt_window_sides(c);
        rt_lo.push(apex - 1.5 - left);
        rt_hi.push(apex - 1.5 + right);
        mz.push(500.0 + c as f64);
        apex_int.push(1000.0 + c as f32);
        nmatch.push(3);
        corun.push(2);
        z.push(2 + (c % 3) as i32);
        label.push(if c % 3 == 0 { "decoy" } else { "target" }.to_string());
        // Three charge states share a peptidoform, so the cross-charge reduction has
        // something to group.
        pform.push(format!("PEPTIDEK{}", c / 3));
        prot.push(format!("P{c};Q{c}"));
        if c % 7 == 6 {
            continue; // a PSM row with no chromatogram rows
        }
        let npts = 5 + (c % 6) as usize;
        let grid: Vec<f32> = (0..npts).map(|k| (apex - 4.0 + k as f64) as f32).collect();
        let nfrag = 2 + (c % 4);
        for f in 0..nfrag {
            ccid.push(c);
            cname.push(if f % 2 == 0 {
                format!("y{}", f + 1)
            } else {
                format!("b{}^2", f + 1)
            });
            cfmz.push(200.0 + f as f64 * 30.0);
            cobsmz.push(200.0 + f as f64 * 30.0 + 0.0001 * (c % 5) as f64);
            cpint.push(1.0 / (f + 1) as f32);
            if f == nfrag - 1 && c % 4 == 0 {
                crt.push(Vec::new()); // predicted but never observed
                cint.push(Vec::new());
            } else {
                crt.push(grid.clone());
                cint.push(
                    (0..npts)
                        .map(|k| {
                            let x = k as f32 - (npts as f32) / 2.0;
                            ((-x * x / 3.0).exp() * (100.0 - f as f32 * 9.0)).max(0.0)
                        })
                        .collect(),
                );
            }
        }
        for (iso, nm) in ["ms1_mono", "ms1_iso1", "ms1_iso2"].iter().enumerate() {
            ccid.push(c);
            cname.push(nm.to_string());
            cfmz.push(500.0 + c as f64 + iso as f64 * 0.5);
            cobsmz.push(500.0 + c as f64 + iso as f64 * 0.5);
            cpint.push(0.0);
            crt.push(grid.clone());
            cint.push((0..npts).map(|k| (k as f32 + 1.0) * 50.0).collect());
        }
    }
    let n = cid.len();
    mumdia_io::table::write_table(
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
            Col::F64("rt_lo".into(), rt_lo),
            Col::F64("rt_hi".into(), rt_hi),
        ]
        .into_iter()
        .chain(
            q1_lists
                .then(|| {
                    [
                        Col::ListF32("q1f_frag_class".into(), qcls),
                        Col::ListF32("q1f_frag_offset".into(), qoff),
                        Col::ListF32("q1f_frag_corr2d".into(), qc2d),
                    ]
                })
                .into_iter()
                .flatten(),
        )
        .collect(),
    )
    .unwrap();
    mumdia_io::table::write_table(
        &chrom,
        vec![
            Col::U32("candidate_id".into(), ccid),
            Col::Str("frag_name".into(), cname),
            Col::F64("frag_mz".into(), cfmz),
            Col::F64("frag_obs_mz".into(), cobsmz),
            Col::F32("predicted_intensity".into(), cpint),
            Col::ListF32("rt".into(), crt),
            Col::ListF32("intensity".into(), cint),
        ],
    )
    .unwrap();
    (psms, chrom)
}

/// The fixture's RT window around candidate `c`'s prediction, left and right: the
/// global 8 s, the right side widened for 5, both sides for 10, and none for 3.
fn rt_window_sides(c: u32) -> (f64, f64) {
    match c {
        3 => (f64::NAN, f64::NAN),
        5 => (8.0, 24.0),
        10 => (12.0, 20.0),
        _ => (8.0, 8.0),
    }
}

/// The default-on RT-window family through the stage: each row is scaled by its own
/// window and by the run's narrowest half-width (8 s, the widened rows ignored), and a
/// row without a window reads 0.
#[test]
fn the_rt_window_family_reads_each_rows_window_and_the_narrowest_half_width() {
    let dir = std::env::temp_dir().join("mumdia_features_rtw");
    std::fs::create_dir_all(&dir).unwrap();
    let (psms, chrom) = craft_extended_inputs(&dir, 13);
    let out = dir.join("features.parquet").to_string_lossy().to_string();
    let cfg = FeaturesConfig {
        set: FeatureSet::Extended,
        ..Default::default()
    };
    run(FeaturesParams {
        psms: &psms,
        chromatograms: &chrom,
        seed: None,
        out: &out,
        out_pin: "",
        cfg: &cfg,
        q1_tolerances: None,
    })
    .unwrap();
    let t = mumdia_io::table::Table::read(&out).unwrap();
    let cols: Vec<Vec<f32>> = rt_window::NAMES.iter().map(|n| t.f32(n).unwrap()).collect();
    for (r, c) in t.u32("candidate_id").unwrap().into_iter().enumerate() {
        let (left, right) = rt_window_sides(c);
        let w = 8.0;
        // Every apex is 1.5 s after its prediction, so the right side scales it; a row
        // without chromatogram rows (c % 7 == 6) has no extended values at all.
        let want = if left.is_nan() || c % 7 == 6 {
            [0.0; 5]
        } else {
            [
                1.5 / right,
                1.5 / right,
                1.5 / w,
                0.0,
                (left + right) / (2.0 * w),
            ]
        };
        let got: Vec<f32> = cols.iter().map(|v| v[r]).collect();
        assert_eq!(got, want.map(|x| x as f32), "candidate {c}");
    }
}

fn fnv(h: &mut u64, b: &[u8]) {
    for &x in b {
        *h ^= x as u64;
        *h = h.wrapping_mul(0x1000_0000_01b3);
    }
}

/// Order-sensitive digest of a features table: every column name in file order and
/// then its values as raw bit patterns. Writing a value into a different column than
/// before changes it, which is the property
/// `extended_features_match_the_pre_permutation_build` needs.
///
/// An f64 column hashes its 8-byte patterns under the tag `f64` and an f32 column its
/// 4-byte patterns under `f32`, so a table with no f32 column (the v1 layout both
/// goldens were captured on) digests exactly as it did before f32 columns existed.
fn features_digest(path: &str) -> (usize, usize, u64) {
    digest_as(path, false)
}

/// [`features_digest`] of a v1-layout table (every feature Float64) as the v2 writer
/// stores it: a feature column that v2 stores as Float32 is hashed as its values
/// narrowed by `as f32`, under the tag an f32 column gets. It equals `features_digest`
/// of the v2 table exactly when every f32 column holds the v1 values narrowed and every
/// other column is bit-identical.
fn features_digest_as_v2(v1_path: &str) -> (usize, usize, u64) {
    digest_as(v1_path, true)
}

/// BLAKE3 of a PIN with the window and RT-window family columns removed: the golden PIN
/// hashes describe builds without those default-on families.
fn pin_hash_without_appended(path: &str) -> String {
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.split('\n');
    let header: Vec<&str> = lines.next().unwrap().split('\t').collect();
    let keep: Vec<bool> = header
        .iter()
        .map(|n| !window::NAMES.contains(n) && !rt_window::NAMES.contains(n))
        .collect();
    let strip = |line: &str| -> String {
        line.split('\t')
            .zip(&keep)
            .filter(|(_, k)| **k)
            .map(|(f, _)| f)
            .collect::<Vec<_>>()
            .join("\t")
    };
    let mut out = vec![strip(&header.join("\t"))];
    out.extend(lines.map(strip));
    let stripped = out.join("\n");
    if stripped == text {
        return mumdia_io::hash::blake3_file(path).unwrap();
    }
    mumdia_io::hash::blake3_str(&stripped)
}

fn digest_as(path: &str, narrow_to_v2: bool) -> (usize, usize, u64) {
    let t = mumdia_io::table::Table::read(path).unwrap();
    // The window and RT-window families (default-on since 2026-10-08) are appended
    // after the registry and are not part of the builds the golden digests describe.
    let names: Vec<String> = t
        .column_names()
        .into_iter()
        .filter(|n| !window::NAMES.contains(&n.as_str()) && !rt_window::NAMES.contains(&n.as_str()))
        .collect();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for name in &names {
        fnv(&mut h, name.as_bytes());
        let v2_f32 = narrow_to_v2
            && !NON_FEATURE_COLUMNS.contains(&name.as_str())
            && !feature_stored_as_f64(name);
        if let Ok(v) = t.f64(name) {
            if v2_f32 {
                fnv(&mut h, b"f32");
                for x in &v {
                    fnv(&mut h, &(*x as f32).to_bits().to_le_bytes());
                }
            } else {
                fnv(&mut h, b"f64");
                for x in &v {
                    fnv(&mut h, &x.to_bits().to_le_bytes());
                }
            }
        } else if let Ok(v) = t.f32(name) {
            fnv(&mut h, b"f32");
            for x in &v {
                fnv(&mut h, &x.to_bits().to_le_bytes());
            }
        } else if let Ok(v) = t.u32(name) {
            fnv(&mut h, b"u32");
            for x in &v {
                fnv(&mut h, &x.to_le_bytes());
            }
        } else if let Ok(v) = t.i32(name) {
            fnv(&mut h, b"i32");
            for x in &v {
                fnv(&mut h, &x.to_le_bytes());
            }
        } else if let Ok(v) = t.str(name) {
            fnv(&mut h, b"str");
            for s in &v {
                fnv(&mut h, s.as_bytes());
            }
        }
    }
    (t.nrows, names.len(), h)
}

/// Run `f` with the writer storing every feature column as Float64 (the v1 layout),
/// and restore the shipped layout afterwards, on a panic as well.
fn with_v1_layout<T>(f: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            V1_LAYOUT.with(|v| v.set(false));
        }
    }
    V1_LAYOUT.with(|v| v.set(true));
    let _reset = Reset;
    f()
}

/// The column types of a v2 features table: the bookkeeping columns as the writer
/// declares them, every feature column as [`feature_storage_type`] says, and at least
/// one feature column in each width. Returns the number of Float32 columns.
fn assert_v2_layout(path: &str) -> usize {
    let t = TableFile::open(path).unwrap();
    let (mut n32, mut n64) = (0usize, 0usize);
    for f in t.schema.fields() {
        if NON_FEATURE_COLUMNS.contains(&f.name().as_str()) {
            continue;
        }
        assert_eq!(
            f.data_type(),
            &feature_storage_type(f.name()),
            "feature column '{}' is stored in the wrong width",
            f.name()
        );
        match f.data_type() {
            arrow::datatypes::DataType::Float32 => n32 += 1,
            _ => n64 += 1,
        }
    }
    assert!(
        n32 > 0 && n64 > 0,
        "{n32} f32 and {n64} f64 feature columns"
    );
    n32
}

/// `features.q1_consistency` end to end: every row's `q1c_*` columns are
/// `q1consist::values` of that row's decision lists, its chromatogram rows' predictions
/// and each fragment's intensity summed over the elution peak the stage wrote, in
/// `Q1C_FEATURES` order; the rows whose lists do not match their chromatogram rows read
/// as no decision (0, the two offsets at their cap) and the rows without chromatogram
/// rows read 0 like every other extended column; the stage without tolerances is an error;
/// and the columns before the family are the ones the run without it writes.
#[test]
fn the_q1c_columns_are_the_family_of_each_rows_own_inputs() {
    let dir = std::env::temp_dir().join(format!("mumdia_features_q1c_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (psms, chrom) = craft_extended_inputs_q1(&dir, 23, true);
    let tol = Q1FragTolerances {
        offset_steps: 1.0,
        centre_steps: 0.7,
        corr2d_min: 0.45,
    };
    let run_with = |q1c: bool, tolerances: Option<Q1FragTolerances>, tag: &str| {
        let out = dir
            .join(format!("feat_{tag}.parquet"))
            .to_string_lossy()
            .to_string();
        let pin = dir
            .join(format!("feat_{tag}.pin"))
            .to_string_lossy()
            .to_string();
        let cfg = FeaturesConfig {
            set: FeatureSet::Extended,
            q1_consistency: q1c.into(),
            ..Default::default()
        };
        run(FeaturesParams {
            psms: &psms,
            chromatograms: &chrom,
            seed: None,
            out: &out,
            out_pin: &pin,
            cfg: &cfg,
            q1_tolerances: tolerances,
        })
        .map(|_| out)
    };
    assert!(run_with(true, None, "none").is_err());
    let on = run_with(true, Some(tol), "on").unwrap();
    let off = run_with(false, None, "off").unwrap();

    let fo = TableFile::open(&on).unwrap();
    let ff = TableFile::open(&off).unwrap();
    let names_on: Vec<String> = fo
        .schema
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    let names_off: Vec<String> = ff
        .schema
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    assert_eq!(&names_on[..names_off.len()], &names_off[..]);
    assert_eq!(&names_on[names_off.len()..], Q1C_FEATURES);
    for c in &names_off {
        if NON_FEATURE_COLUMNS.contains(&c.as_str()) && c != "prelim_score" {
            continue;
        }
        if fo.schema.field_with_name(c).unwrap().data_type() == &arrow::datatypes::DataType::Float32
        {
            assert_eq!(fo.f32(c).unwrap(), ff.f32(c).unwrap(), "{c}");
        } else {
            let (a, b) = (fo.f64(c).unwrap(), ff.f64(c).unwrap());
            assert!(
                a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "{c}"
            );
        }
    }

    // The expected values from the inputs themselves.
    let ps = TableFile::open(&psms).unwrap();
    let lists: Vec<Vec<Vec<f32>>> = super::super::q1consist::LISTS
        .iter()
        .map(|c| ps.list_f32(c).unwrap())
        .collect();
    let pcid = ps.u32("candidate_id").unwrap();
    let ch = TableFile::open(&chrom).unwrap();
    let (ccid, cname) = (
        ch.u32("candidate_id").unwrap(),
        ch.str("frag_name").unwrap(),
    );
    let cpred = ch.f32("predicted_intensity").unwrap();
    let (crt, cint) = (
        ch.list_f32("rt").unwrap(),
        ch.list_f32("intensity").unwrap(),
    );
    let ocid = fo.u32("candidate_id").unwrap();
    let (elo, ehi) = (fo.f64("elution_lo").unwrap(), fo.f64("elution_hi").unwrap());
    let got: Vec<Vec<f32>> = Q1C_FEATURES.iter().map(|c| fo.f32(c).unwrap()).collect();
    let mut zero_rows = 0;
    for r in 0..ocid.len() {
        let c = ocid[r];
        let i = pcid.iter().position(|&x| x == c).unwrap();
        let frag: Vec<usize> = (0..ccid.len())
            .filter(|&k| ccid[k] == c && !cname[k].starts_with("ms1_"))
            .collect();
        let pred: Vec<f64> = frag.iter().map(|&k| cpred[k] as f64).collect();
        let obs: Vec<f64> = frag
            .iter()
            .map(|&k| {
                crt[k]
                    .iter()
                    .zip(&cint[k])
                    .filter(|(t, _)| (**t as f64) >= elo[r] && (**t as f64) <= ehi[r])
                    .map(|(_, v)| *v as f64)
                    .sum()
            })
            .collect();
        let input = super::super::q1consist::Input {
            class: &lists[0][i],
            offset: &lists[1][i],
            corr2d: &lists[2][i],
            pred: &pred,
            obs: &obs,
        };
        let want = if frag.is_empty() {
            vec![0.0; Q1C_FEATURES.len()]
        } else {
            super::super::q1consist::values(&input, &tol)
        };
        if want.iter().all(|x| *x == 0.0) {
            zero_rows += 1;
        }
        for (k, name) in Q1C_FEATURES.iter().enumerate() {
            let (g, w) = (got[k][r] as f64, want[k] as f32 as f64);
            assert!(
                (g - w).abs() <= 1e-6 * w.abs().max(1.0),
                "row {r} {name}: {g} vs {w}"
            );
        }
    }
    // the three candidates without chromatogram rows read 0, and others do not
    assert!(zero_rows >= 3 && zero_rows < ocid.len(), "{zero_rows}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn extended_features_match_the_pre_permutation_build() {
    // A GOLDEN, captured by running THIS fixture against commit 1ac1b44^ -- the last
    // commit whose serial assembly still keyed each value by a feature-name string
    // literal (`m.set("frag_corr", r, ff.frag_corr)`), before `ColIx` replaced the
    // names with a precomputed column permutation.
    //
    // This is the only test that can see a transposed pair. `colix_covers_every_active
    // _column` proves the permutation is total and
    // `colix_resolves_each_field_to_the_column_its_own_name_denotes` proves each field
    // resolves to its own name, but neither can see `m.set(ix.frag_cosine, r,
    // ff.frag_corr)` written alongside `m.set(ix.frag_corr, r, ff.frag_cosine)`: the
    // swap is still a permutation and each field still resolves correctly. It also
    // catches what chunk invariance cannot -- a regression that shifts every row
    // identically -- and the equality evidence the change was promoted on was a
    // temporary capture module the commit deleted, so nothing in the repository
    // reproduced it until now.
    //
    // REGENERATING: these two constants are a claim about the values of ANOTHER commit.
    // If a deliberate change to the feature arithmetic breaks them, re-derive them by
    // running this fixture at 1ac1b44^ (or at the last commit whose values are trusted)
    // and changing them in one commit that says which values moved and why. Taking the
    // new numbers from the current build makes the test pin nothing.
    //
    // THE DIGEST IS PER PLATFORM, and that is a finding rather than a nuisance: the
    // same fixture gives 0x4e43..a1cc on Windows and 0x6137..c42a on Linux, stably on
    // both (two runs each). The extended battery reaches `ln`, `exp` and `powf`, which
    // are the platform's libm and agree only to within the last bit, so the engine's
    // f64 feature VALUES are not bit-identical across operating systems. The PIN is: it
    // formats to fixed decimals, which is why the same PIN hash holds on both. A
    // platform with no entry here checks the shape and the PIN and says it has no
    // digest, rather than failing on a constant captured somewhere else.
    //
    // THE DIGEST IS OF THE v1 LAYOUT, every feature stored as f64, because that is
    // what 1ac1b44^ wrote and the constant is a claim about those values. The shipped
    // v2 layout stores most features as `v as f32`; it is checked against the v1 run
    // of the same build instead: its digest must equal the v1 table's with those
    // columns narrowed (`features_digest_as_v2`), and its PIN is the same golden PIN,
    // because the PIN is written from the f64 values before they are narrowed.
    const GOLDEN_DIGEST: Option<u64> = if cfg!(target_os = "windows") {
        Some(0x4e43_7960_2b2a_a1cc)
    } else if cfg!(target_os = "linux") {
        Some(0x6137_b855_a2da_c42a)
    } else {
        None
    };
    const GOLDEN_PIN: &str = "806a126473eafce7a1567ac71b5253e8605af0062864a02f2ab5f0b77e851817";

    let dir = std::env::temp_dir().join("mumdia_features_golden");
    std::fs::create_dir_all(&dir).unwrap();
    let (psms, chrom) = craft_extended_inputs(&dir, 61);
    // Both chunk sizes, because the golden was captured at both and they agreed: the
    // pin therefore covers the chunked path as well as the single-chunk one.
    for (tag, chunk) in [("one", 1usize << 20), ("many", 1usize)] {
        let path = |layout: &str, ext: &str| {
            dir.join(format!("golden_{tag}_{layout}.{ext}"))
                .to_string_lossy()
                .to_string()
        };
        let cfg = FeaturesConfig {
            set: FeatureSet::Extended,
            emit_pin: true,
            ms1_precursor_features: true,
            dynamic_mass_tol: false,
            ms1_mass_error: false,
            ..Default::default()
        };
        let run = |out: &str, pin: &str| {
            run_with_chunk_rows(
                FeaturesParams {
                    psms: &psms,
                    chromatograms: &chrom,
                    seed: None,
                    out,
                    out_pin: pin,
                    cfg: &cfg,
                    q1_tolerances: None,
                },
                chunk,
            )
            .unwrap()
        };
        let (out1, pin1) = (path("v1", "parquet"), path("v1", "pin"));
        with_v1_layout(|| run(&out1, &pin1));
        let (rows, ncols, digest) = features_digest(&out1);
        assert_eq!((rows, ncols), (61, 398), "chunk {tag}: table shape moved");
        match GOLDEN_DIGEST {
            Some(golden) => assert_eq!(
                digest, golden,
                "chunk {tag}: a feature value or its column differs from the name-keyed \
                     assembly at 1ac1b44^ (this platform computes 0x{digest:016x})"
            ),
            None => eprintln!(
                "no feature digest is recorded for this platform; chunk {tag} computes \
                     0x{digest:016x}. Add it above once it has been checked against a \
                     platform that has one."
            ),
        }
        assert_eq!(
            pin_hash_without_appended(&pin1),
            GOLDEN_PIN,
            "chunk {tag}: the PIN bytes differ from the name-keyed assembly"
        );

        // The shipped layout: the same values, the f32 columns narrowed.
        let (out2, pin2) = (path("v2", "parquet"), path("v2", "pin"));
        run(&out2, &pin2);
        assert!(
            assert_v2_layout(&out2) > 300,
            "chunk {tag}: too few f32 columns"
        );
        assert_eq!(
            features_digest(&out2),
            features_digest_as_v2(&out1),
            "chunk {tag}: the v2 table is not the v1 table with its f32 columns narrowed"
        );
        assert_eq!(
            pin_hash_without_appended(&pin2),
            GOLDEN_PIN,
            "chunk {tag}: the v2 layout moved the PIN bytes"
        );
    }
}

/// Deterministic pseudo-random stream for the production-shaped fixture below. A
/// 64-bit LCG (Knuth's MMIX constants), high bits only: no dependency, and the same
/// sequence on every platform, which a golden digest needs.
struct Lcg(u64);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        self.next_u32() as f64 / (1u64 << 31) as f64
    }

    /// Uniform in `0..n`.
    fn below(&mut self, n: u32) -> u32 {
        self.next_u32() % n.max(1)
    }
}

/// Extract's chromatogram row-group size (`extract.rs` `CHROM_ROW_GROUP_ROWS`).
const EXTRACT_CHROM_GROUP_ROWS: usize = 1 << 16;

/// A PRODUCTION-SHAPED Extended fixture for the per-PSM kernels: mostly 12 fragments
/// on ~150-240-point shared grids (the HYE shape), with every degenerate case the
/// kernels branch on mixed in: 0 to 11 fragments, 1- to 12-point grids, predicted but
/// unobserved fragments, all-zero traces, quantised intensities (ties), zero and
/// negative predicted intensities, rows on a shifted grid (the union alignment), a row
/// whose intensity vector is longer than its axis, MS1 isotope XICs on the fragment
/// grid, on a different grid, incomplete and absent, and apexes off the axis.
///
/// `craft_extended_inputs` has at most five fragments and ten points, so it never
/// reaches the body of an 11-lag cross-correlation nor a pair matrix of the size the
/// kernels are tuned for; this one does, which is what the kernel golden below needs.
///
/// `chrom_group_rows` is the chromatogram table's row-group size: extract's 65,536 for
/// the golden and the benchmark, a small one where a test needs chunk spans that start
/// inside a row group, cover several and share a boundary group with the next chunk.
fn craft_kernel_inputs(
    dir: &std::path::Path,
    n_cand: u32,
    chrom_group_rows: usize,
) -> (String, String) {
    craft_kernel_inputs_with(dir, n_cand, chrom_group_rows, false)
}

/// [`craft_kernel_inputs`]. `paired_only` gives the rows that would carry more
/// intensity values than axis points (which the feature code tolerates and extract never
/// writes) a trace of the axis length instead, so the table can be rewritten as v2,
/// whose rows have one trace length.
fn craft_kernel_inputs_with(
    dir: &std::path::Path,
    n_cand: u32,
    chrom_group_rows: usize,
    paired_only: bool,
) -> (String, String) {
    let psms = dir
        .join("psms_kernel.parquet")
        .to_string_lossy()
        .to_string();
    let chrom = dir
        .join("chrom_kernel.parquet")
        .to_string_lossy()
        .to_string();
    let mut rng = Lcg(0x5eed_1234_abcd_0001);
    let (mut cid, mut base): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
    let (mut apex_rt, mut cal, mut mz): (Vec<f64>, Vec<f64>, Vec<f64>) =
        (Vec::new(), Vec::new(), Vec::new());
    let mut apex_int: Vec<f32> = Vec::new();
    let (mut nmatch, mut npred, mut corun, mut z): (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut label, mut pform, mut prot): (Vec<String>, Vec<String>, Vec<String>) =
        (Vec::new(), Vec::new(), Vec::new());
    let mut ms1: [Vec<Option<f64>>; 4] = Default::default();
    let (mut ccid, mut cname): (Vec<u32>, Vec<String>) = (Vec::new(), Vec::new());
    let (mut cfmz, mut cobsmz): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut cpint: Vec<f32> = Vec::new();
    let (mut crt, mut cint): (Vec<Vec<f32>>, Vec<Vec<f32>>) = (Vec::new(), Vec::new());
    // One Gaussian elution peak on `n` points, centred at `centre`, with dropouts,
    // noise, an optional interferent and optional quantisation.
    let peak = |rng: &mut Lcg, n: usize, centre: f64| -> Vec<f32> {
        let height = 10f64.powf(1.0 + 3.0 * rng.unit());
        let width = 1.5 + 4.0 * rng.unit();
        let interferent = if rng.below(5) == 0 {
            Some((
                rng.below(n.max(1) as u32) as f64,
                height * 2.0 * rng.unit(),
                1.0 + 3.0 * rng.unit(),
            ))
        } else {
            None
        };
        let quantise = rng.below(10) == 0;
        (0..n)
            .map(|i| {
                let x = (i as f64 - centre) / width;
                let mut v = height * (-0.5 * x * x).exp();
                if let Some((c2, h2, w2)) = interferent {
                    let x2 = (i as f64 - c2) / w2;
                    v += h2 * (-0.5 * x2 * x2).exp();
                }
                if rng.below(4) == 0 {
                    return 0.0;
                }
                v += height * 0.05 * rng.unit();
                if quantise {
                    let q = height / 8.0;
                    v = (v / q).round() * q;
                }
                v as f32
            })
            .collect()
    };
    for c in 0..n_cand {
        let roll = rng.unit();
        let k: u32 = if roll < 0.55 {
            12
        } else if roll < 0.6 {
            0
        } else {
            1 + rng.below(11)
        };
        let npts: usize = if rng.below(10) == 0 {
            1 + rng.below(12) as usize
        } else {
            150 + rng.below(91) as usize
        };
        let dt = 0.5 + 2.5 * rng.unit();
        let start = 200.0 + c as f64 * 3.0;
        let grid: Vec<f32> = (0..npts).map(|i| (start + i as f64 * dt) as f32).collect();
        let centre = (npts / 2) as f64 + rng.below(9) as f64 - 4.0;
        let centre_i = (centre.max(0.0) as usize).min(npts - 1);
        let apex = if rng.below(20) == 0 {
            grid[0] as f64 - 10.0 // apex off the left end of the axis
        } else {
            grid[centre_i] as f64 + (rng.unit() - 0.5) * 0.6 * dt
        };
        cid.push(c);
        base.push(c / 3);
        apex_rt.push(apex);
        cal.push(apex + (rng.unit() - 0.5) * 20.0);
        mz.push(400.0 + 600.0 * rng.unit());
        apex_int.push((10f64.powf(2.0 + 3.0 * rng.unit())) as f32);
        npred.push(k as i32);
        nmatch.push(rng.below(k + 1) as i32);
        corun.push(rng.below(k + 1) as i32);
        z.push(2 + (c % 3) as i32);
        label.push(if c % 3 == 0 { "decoy" } else { "target" }.to_string());
        pform.push(format!("PEPTIDEK{}", c / 3));
        prot.push(format!("P{c};Q{}", c / 2));
        for (slot, v) in ms1.iter_mut().enumerate() {
            v.push(if rng.below(8) == 0 {
                None
            } else {
                Some(10f64.powf(2.0 + 2.0 * rng.unit()) / (slot + 1) as f64)
            });
        }
        for f in 0..k {
            let series = if rng.below(2) == 0 { 'y' } else { 'b' };
            let ordinal = 1 + rng.below(14);
            let name = if rng.below(5) == 0 {
                format!("{series}{ordinal}^2")
            } else {
                format!("{series}{ordinal}")
            };
            let fmz = 150.0 + 1200.0 * rng.unit();
            ccid.push(c);
            cname.push(name);
            cfmz.push(fmz);
            cobsmz.push(fmz * (1.0 + (rng.unit() - 0.5) * 20e-6));
            cpint.push(match rng.below(20) {
                0 => 0.0,
                1 => -0.05,
                2 => 0.5,
                _ => rng.unit() as f32,
            });
            let jitter = rng.below(5) as f64 - 2.0;
            // The first fragment always carries a trace: a candidate whose every row is
            // empty has an empty union axis, which extract never emits and which the
            // peak-window slice in `fragment_features` does not accept.
            let mut case = rng.below(20);
            if f == 0 && case == 0 {
                case = 4;
            }
            match case {
                0 => {
                    crt.push(Vec::new()); // predicted but never observed
                    cint.push(Vec::new());
                }
                1 => {
                    crt.push(grid.clone());
                    cint.push(vec![0.0; npts]);
                }
                2 => {
                    // A row on a shifted grid: no shared axis, so the union build runs.
                    crt.push(grid.iter().map(|&t| t + (0.25 * dt) as f32).collect());
                    cint.push(peak(&mut rng, npts, centre + jitter));
                }
                3 if !paired_only => {
                    // More values than axis points: the union build truncates.
                    crt.push(grid.clone());
                    cint.push(peak(&mut rng, npts + 2, centre + jitter));
                }
                _ => {
                    crt.push(grid.clone());
                    cint.push(peak(&mut rng, npts, centre + jitter));
                }
            }
        }
        if k == 0 {
            continue; // a PSM row with no chromatogram rows at all
        }
        let ms1_case = rng.below(10);
        let isotopes: &[&str] = match ms1_case {
            8 => &["ms1_mono", "ms1_iso1"],
            9 => &[],
            _ => &["ms1_mono", "ms1_iso1", "ms1_iso2"],
        };
        for (iso, nm) in isotopes.iter().enumerate() {
            ccid.push(c);
            cname.push(nm.to_string());
            cfmz.push(500.0 + iso as f64 * 0.5);
            cobsmz.push(500.0 + iso as f64 * 0.5);
            cpint.push(0.0);
            if ms1_case == 7 {
                // Every second fragment scan: an MS1 grid that is not the fragments'.
                let sub: Vec<f32> = grid.iter().step_by(2).copied().collect();
                let n = sub.len();
                crt.push(sub);
                cint.push(peak(&mut rng, n, centre / 2.0));
            } else {
                crt.push(grid.clone());
                cint.push(peak(&mut rng, npts, centre));
            }
        }
    }
    let [m_mono, m_i1, m_i2, m_m1] = ms1;
    mumdia_io::table::write_table(
        &psms,
        vec![
            Col::U32("candidate_id".into(), cid),
            Col::F64("apex_rt".into(), apex_rt),
            Col::F32("apex_intensity".into(), apex_int),
            Col::I32("n_matched_fragments".into(), nmatch),
            Col::I32("n_predicted_fragments".into(), npred),
            Col::I32("coelution_run".into(), corun),
            Col::F64("rt_pred_cal".into(), cal),
            Col::I32("charge".into(), z),
            Col::Str("label".into(), label),
            Col::U32("base_peptide_id".into(), base),
            Col::Str("peptidoform".into(), pform),
            Col::Str("protein".into(), prot),
            Col::F64("precursor_mz".into(), mz),
            Col::OptF64("ms1_mono".into(), m_mono),
            Col::OptF64("ms1_iso1".into(), m_i1),
            Col::OptF64("ms1_iso2".into(), m_i2),
            Col::OptF64("ms1_isom1".into(), m_m1),
        ],
    )
    .unwrap();
    let mut w = TableWriter::new(&chrom).with_row_group_rows(chrom_group_rows);
    w.write_cols(vec![
        Col::U32("candidate_id".into(), ccid),
        Col::Str("frag_name".into(), cname),
        Col::F64("frag_mz".into(), cfmz),
        Col::F64("frag_obs_mz".into(), cobsmz),
        Col::F32("predicted_intensity".into(), cpint),
        Col::ListF32("rt".into(), crt),
        Col::ListF32("intensity".into(), cint),
    ])
    .unwrap();
    w.close().unwrap();
    (psms, chrom)
}

#[test]
#[ignore = "benchmark fixture: set MUMDIA_BENCH_OUT (and MUMDIA_BENCH_CANDS); writes GBs"]
fn write_kernel_bench_fixture() {
    // Writes a large instance of `craft_kernel_inputs` for an A/B of two `mumdia
    // features` binaries on HYE-shaped traces (mostly 12 fragments on 150-240-point
    // grids), which the local real runs (a 15-minute Astral gradient, ~8 points per
    // trace) do not have. Run with `--ignored --nocapture`, then point `mumdia
    // features --psms-extracted <out>/psms_kernel.parquet --chromatograms
    // <out>/chrom_kernel.parquet` at it with the Extended set.
    let Ok(out) = std::env::var("MUMDIA_BENCH_OUT") else {
        eprintln!("MUMDIA_BENCH_OUT is not set; nothing written");
        return;
    };
    let n: u32 = std::env::var("MUMDIA_BENCH_CANDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40_000);
    let dir = std::path::PathBuf::from(out);
    std::fs::create_dir_all(&dir).unwrap();
    // Extract's row-group size, so a benchmark on a large instance of this fixture
    // decodes the row groups a production table has.
    let (psms, chrom) = craft_kernel_inputs(&dir, n, EXTRACT_CHROM_GROUP_ROWS);
    eprintln!("wrote {psms} and {chrom} ({n} candidates)");
}

#[test]
fn production_shaped_features_match_the_pre_kernel_build() {
    // A GOLDEN over the production-shaped fixture above, captured at main 6887c41
    // BEFORE the per-PSM kernel work (the shared pair statistics, the MS1 identity
    // path, the lag-parallel cross-correlation, the centred Pearson, the order
    // statistics by selection, the power iteration and the cached Spearman ranks).
    // Every one of those changes claims bit-identical feature values; this is the test
    // that holds them to it on inputs large enough to reach the code they changed.
    //
    // Two configurations, because the kernels branch on them: per-candidate peak
    // bounds and `bound_features = false` (where `fragment_features` scores the whole
    // window and must not share the Extended path's peak statistics). Each runs in
    // small chunks, so the multi-chunk loader is on the path too.
    //
    // PER PLATFORM for the reason `extended_features_match_the_pre_permutation_build`
    // gives (the platform libm). Both values were first captured at b346ca5, which is
    // main 6887c41 plus this test and nothing else: Windows with the MSVC toolchain, Linux on
    // Ubuntu 24.04 (glibc 2.39, the ubuntu-latest CI image), where the older golden's
    // Linux digest reproduced in the same run. A platform with no entry prints its
    // digest and passes. REGENERATING: re-derive at the last commit whose values are
    // trusted, never from the build under test.
    //
    // The digest is of the v1 layout (every feature f64), which is what 6887c41 wrote;
    // each arm's shipped v2 table is checked against its v1 run narrowed, as in
    // `extended_features_match_the_pre_permutation_build`.
    //
    // 0.15.0 removed the third arm (the global half-widths of
    // `features.bound_from_confident`). The Linux value is the two remaining arms'
    // digests as the previous commit computed them (percand 0x9dd560192c914f86,
    // unbounded 0x22ae4985fbed81de), combined; the Windows value still has to be
    // captured the same way, so Windows prints its digest until then.
    const GOLDEN_DIGEST: Option<u64> = if cfg!(target_os = "linux") {
        Some(0x5b47_bab3_698b_23fb)
    } else {
        None
    };
    let dir = std::env::temp_dir().join("mumdia_features_kernel_golden");
    std::fs::create_dir_all(&dir).unwrap();
    let (psms, chrom) = craft_kernel_inputs(&dir, 400, EXTRACT_CHROM_GROUP_ROWS);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let arms: [(&str, bool); 2] = [("percand", true), ("unbounded", false)];
    for (tag, bound_features) in arms {
        let path = |layout: &str| {
            dir.join(format!("kernel_{tag}_{layout}.parquet"))
                .to_string_lossy()
                .to_string()
        };
        let cfg = FeaturesConfig {
            set: FeatureSet::Extended,
            emit_pin: false,
            bound_features,
            ms1_precursor_features: true,
            dynamic_mass_tol: false,
            ms1_mass_error: false,
            ..Default::default()
        };
        let run = |out: &str| {
            run_chunked(
                FeaturesParams {
                    psms: &psms,
                    chromatograms: &chrom,
                    seed: None,
                    out,
                    out_pin: "",
                    cfg: &cfg,
                    q1_tolerances: None,
                },
                300,
                usize::MAX,
                PinFinish::Normal,
                LoaderSource::Leased,
            )
            .unwrap()
        };
        let out1 = path("v1");
        with_v1_layout(|| run(&out1));
        let (rows, ncols, digest) = features_digest(&out1);
        assert_eq!((rows, ncols), (400, 398), "arm {tag}: table shape moved");
        eprintln!("arm {tag}: 0x{digest:016x}");
        fnv(&mut h, &digest.to_le_bytes());

        let out2 = path("v2");
        run(&out2);
        assert!(
            assert_v2_layout(&out2) > 300,
            "arm {tag}: too few f32 columns"
        );
        assert_eq!(
            features_digest(&out2),
            features_digest_as_v2(&out1),
            "arm {tag}: the v2 table is not the v1 table with its f32 columns narrowed"
        );
    }
    match GOLDEN_DIGEST {
        Some(golden) => assert_eq!(
            h, golden,
            "a feature value differs from the pre-kernel build (this platform computes \
                 0x{h:016x})"
        ),
        None => {
            eprintln!("no kernel digest is recorded for this platform; it computes 0x{h:016x}")
        }
    }
}

#[test]
fn both_feature_layouts_compete_and_score_identically() {
    // The v2 layout stores most features as `v as f32`, the conversion every classifier
    // applies when it reads a value, so nothing after the features table may move. The
    // same features run in both layouts here, through compete and the default
    // (`native_tda`) rescore, and the scored tables are compared byte for byte:
    //
    // - each features table rescored directly as a competed table, which is what
    //   compete published for it when every row survived. The v1 table is then a v3
    //   competed table, so this is the old-version reader against the new one;
    // - each through compete under the shipped grouping: the v1 table cannot be reused
    //   byte for byte and is rewritten into the v4 layout, narrowed on the way;
    // - each through compete under `base_peptide` + `unique_evidence`, the one mode
    //   that reads feature values, from the columns that stay f64.
    let dir = std::env::temp_dir().join(format!("mumdia_features_layouts_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = |name: &str| dir.join(name).to_string_lossy().to_string();
    let (psms, chrom) = craft_kernel_inputs(&dir, 400, EXTRACT_CHROM_GROUP_ROWS);
    let mut cfg = FeaturesConfig {
        set: FeatureSet::Extended,
        emit_pin: false,
        ..Default::default()
    };
    cfg.ms1_precursor_features = true;
    let features = |out: &str| {
        run(FeaturesParams {
            psms: &psms,
            chromatograms: &chrom,
            seed: None,
            out,
            out_pin: "",
            cfg: &cfg,
            q1_tolerances: None,
        })
        .unwrap()
    };
    let (f1, f2) = (p("features_v1.parquet"), p("features_v2.parquet"));
    with_v1_layout(|| features(&f1));
    features(&f2);
    assert_v2_layout(&f2);
    assert_eq!(features_digest(&f2), features_digest_as_v2(&f1));

    let compete = |features: &str, out: &str, c: &mumdia_core::config::CompeteConfig| {
        crate::stages::compete::run(crate::stages::compete::CompeteParams {
            features,
            out,
            cfg: c,
            features_hash: None,
        })
        .unwrap();
        let rep: ArtifactReport =
            mumdia_io::json::read_json(&format!("{out}.report.json")).unwrap();
        assert_eq!(rep.schema_version, artifact::PSMS_COMPETED.1);
        rep.stats["publish"].as_str().unwrap().to_string()
    };
    let rcfg = mumdia_core::config::RescoreConfig::default();
    let rescore_pool = |competed: &[&str], out: &str| -> Vec<u8> {
        let competed: Vec<String> = competed.iter().map(|c| c.to_string()).collect();
        crate::stages::rescore::run(crate::stages::rescore::RescoreParams {
            competed: &competed,
            sources: None,
            out,
            work_dir: &p("work"),
            script_dir: "scripts",
            cfg: &rcfg,
            config_hash: "test",
            shadow: None,
        })
        .unwrap();
        std::fs::read(out).unwrap()
    };
    let rescore = |competed: &str, out: &str| rescore_pool(&[competed], out);

    let direct1 = rescore(&f1, &p("scored_direct_v1.parquet"));
    let direct2 = rescore(&f2, &p("scored_direct_v2.parquet"));
    assert!(!direct1.is_empty());
    assert!(
        direct1 == direct2,
        "a v3 and a v4 competed table score differently"
    );

    let shipped = mumdia_core::config::CompeteConfig::default();
    let (c1, c2) = (p("competed_v1.parquet"), p("competed_v2.parquet"));
    assert_eq!(compete(&f1, &c1, &shipped), "rewritten");
    let published = compete(&f2, &c2, &shipped);
    assert_ne!(published, "rewritten", "the v2 table was not reused");
    assert_v2_layout(&c1);
    assert_eq!(features_digest(&c1), features_digest(&c2));
    assert!(
        rescore(&c1, &p("scored_v1.parquet")) == rescore(&c2, &p("scored_v2.parquet")),
        "compete of the two layouts scores differently"
    );

    let unique = mumdia_core::config::CompeteConfig {
        group_by: mumdia_core::config::CompeteGroupBy::BasePeptide,
        mode: mumdia_core::config::CompetitionMode::UniqueEvidence,
        unique_evidence_min_fragments: 4,
        ..Default::default()
    };
    let (u1, u2) = (p("unique_v1.parquet"), p("unique_v2.parquet"));
    compete(&f1, &u1, &unique);
    compete(&f2, &u2, &unique);
    let kept = |t: &str| TableFile::open(t).unwrap().u32("candidate_id").unwrap();
    let (k1, k2) = (kept(&u1), kept(&u2));
    assert!(
        k1.len() < 400,
        "unique_evidence removed nothing: {}",
        k1.len()
    );
    assert_eq!(k1, k2, "unique_evidence kept different candidates");
    assert_eq!(features_digest(&u1), features_digest(&u2));
    assert!(
        rescore(&u1, &p("scored_u1.parquet")) == rescore(&u2, &p("scored_u2.parquet")),
        "unique_evidence compete of the two layouts scores differently"
    );

    // A pool that mixes the versions, `rescore --competed old_v3 new_v4`: the stream
    // changes width between inputs, and the pooled q columns are computed over both.
    // It must score as the pool of v4 tables does, with the old table first and last.
    assert!(
        rescore_pool(&[&f1, &f2], &p("scored_pool_v3_v4.parquet"))
            == rescore_pool(&[&f2, &f2], &p("scored_pool_v4_v4.parquet")),
        "a v3 + v4 pool scores differently from a v4 + v4 pool"
    );
    assert!(
        rescore_pool(&[&u2, &f1], &p("scored_pool_v4u_v3.parquet"))
            == rescore_pool(&[&u2, &f2], &p("scored_pool_v4u_v4.parquet")),
        "a v4 + v3 pool scores differently from a v4 + v4 pool"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn extended_features_are_chunk_invariant() {
    // The `features_chunking_is_value_preserving` integration test runs the DEFAULT
    // (Minimal) set with no seed, so it never reaches the extended battery, the
    // per-PSM extended buffer, the extended half of the column permutation, or the
    // trace alignment's fast path. This one does, over the full chunked pass:
    // loader thread, parallel per-PSM map, serial assembly, writer thread.
    let dir = std::env::temp_dir().join("mumdia_features_extended");
    std::fs::create_dir_all(&dir).unwrap();
    let (psms, chrom) = craft_extended_inputs(&dir, 61);
    let run = |tag: &str, chunk_rows: usize, max_psm_rows: usize| -> String {
        let out = dir
            .join(format!("features_{tag}.parquet"))
            .to_string_lossy()
            .to_string();
        let pin = dir
            .join(format!("features_{tag}.pin"))
            .to_string_lossy()
            .to_string();
        let cfg = FeaturesConfig {
            set: FeatureSet::Extended,
            emit_pin: true,
            ms1_precursor_features: true,
            dynamic_mass_tol: false,
            ms1_mass_error: false,
            ..Default::default()
        };
        run_with_chunk_limits(
            FeaturesParams {
                psms: &psms,
                chromatograms: &chrom,
                seed: None,
                out: &out,
                out_pin: &pin,
                cfg: &cfg,
                q1_tolerances: None,
            },
            chunk_rows,
            max_psm_rows,
        )
        .unwrap();
        out
    };
    // The v1 layout (every feature f64), so a value that moves in its last f64 ulp
    // is seen even where narrowing it to f32 would hide the difference. The shipped
    // f32 layout is compared across the same boundaries below.
    let one = with_v1_layout(|| run("one", 1 << 20, usize::MAX));
    let many = with_v1_layout(|| run("many", 1, usize::MAX));
    // And chunks closed by the PSM-row limit rather than the chromatogram one: a
    // different set of boundaries again, over the same candidates.
    let psm_capped = with_v1_layout(|| run("psmcap", 1 << 20, 3));

    // Values only, and deliberately so: 61 rows is one row group, so these three files
    // happen to be byte-identical as well, but that is an artefact of the fixture's
    // size. `moving_a_chunk_boundary_moves_parquet_bytes_above_one_row_group` measures
    // what happens at a production size.
    let a = mumdia_io::table::Table::read(&one).unwrap();
    let b = mumdia_io::table::Table::read(&many).unwrap();
    let c = mumdia_io::table::Table::read(&psm_capped).unwrap();
    assert_eq!(a.nrows, 61);
    assert_eq!(a.nrows, c.nrows);
    assert_eq!(a.nrows, b.nrows);
    assert_eq!(a.column_names(), b.column_names());
    assert_eq!(
        a.column_names().len(),
        active_features(FeatureSet::Extended, false).len() + NON_FEATURE_COLUMNS.len() - 3,
        "metadata columns plus every active feature"
    );
    // Every f64 column bit for bit, so a feature that differs in the last ulp fails.
    let mut checked = 0usize;
    for name in a.column_names() {
        if let (Ok(x), Ok(y), Ok(z)) = (a.f64(&name), b.f64(&name), c.f64(&name)) {
            let bits = |v: &[f64]| v.iter().map(|q| q.to_bits()).collect::<Vec<u64>>();
            assert_eq!(
                bits(&x),
                bits(&y),
                "column '{name}' differs between chunk sizes"
            );
            assert_eq!(
                bits(&x),
                bits(&z),
                "column '{name}' differs under the PSM cap"
            );
            checked += 1;
        }
    }
    assert!(checked > 300, "only {checked} f64 columns compared");

    // The shipped layout over the same three chunkings: every f32 and every f64 column
    // bit for bit.
    let v2: Vec<mumdia_io::table::Table> = [
        run("one_v2", 1 << 20, usize::MAX),
        run("many_v2", 1, usize::MAX),
        run("psmcap_v2", 1 << 20, 3),
    ]
    .iter()
    .map(|p| {
        assert_v2_layout(p);
        mumdia_io::table::Table::read(p).unwrap()
    })
    .collect();
    assert_eq!(v2[0].column_names(), a.column_names());
    let (mut n32, mut n64) = (0usize, 0usize);
    for name in v2[0].column_names() {
        if let Ok(x) = v2[0].f32(&name) {
            let bits = |v: &[f32]| v.iter().map(|q| q.to_bits()).collect::<Vec<u32>>();
            for (t, what) in [(&v2[1], "chunk sizes"), (&v2[2], "the PSM cap")] {
                assert_eq!(
                    bits(&x),
                    bits(&t.f32(&name).unwrap()),
                    "f32 column '{name}' differs under {what}"
                );
            }
            n32 += 1;
        } else if let Ok(x) = v2[0].f64(&name) {
            let bits = |v: &[f64]| v.iter().map(|q| q.to_bits()).collect::<Vec<u64>>();
            for (t, what) in [(&v2[1], "chunk sizes"), (&v2[2], "the PSM cap")] {
                assert_eq!(
                    bits(&x),
                    bits(&t.f64(&name).unwrap()),
                    "f64 column '{name}' differs under {what}"
                );
            }
            n64 += 1;
        }
    }
    assert!(
        n32 > 300 && n64 >= 5,
        "only {n32} f32 and {n64} f64 columns compared"
    );

    // The cross-charge reduction is a whole-run quantity: three charge states per
    // peptidoform, so it must read 3 for the peptidoforms that have all three. Read
    // from both layouts: an f32 count is the same small integer.
    for t in [&a, &v2[0]] {
        let n_charge = t.f64_widening("n_charge_states").unwrap();
        assert!(
            n_charge.contains(&3.0),
            "the charge-state count never reached 3"
        );
        assert!(n_charge.iter().all(|&v| (1.0..=3.0).contains(&v)));
    }
}

/// The kernel fixture's chunk plan: `(first chromatogram row, rows)` per chunk.
fn kernel_chunk_plan(
    psms: &str,
    chrom: &str,
    chunk_rows: usize,
    max_psm_rows: usize,
) -> (Vec<usize>, Vec<usize>) {
    let cid = TableFile::open(psms).unwrap().u32("candidate_id").unwrap();
    let ch_cid = TableFile::open(chrom).unwrap().u32("candidate_id").unwrap();
    let chunks = plan_chunks(&cid, &ch_cid, chrom, chunk_rows, max_psm_rows).unwrap();
    let rows: Vec<usize> = chunks.iter().map(|c| c.chrom_rows).collect();
    let first: Vec<usize> = rows
        .iter()
        .scan(0usize, |acc, &n| {
            let f = *acc;
            *acc += n;
            Some(f)
        })
        .collect();
    (first, rows)
}

#[test]
fn main_loaders_follow_the_thread_budget_and_the_chunk_count() {
    // (chrom_loaders, chunks, threads) -> loaders requested before the pool lease.
    for (cfg, chunks, threads, want) in [
        (3, 10, 32, 3),
        (3, 10, 1, 1), // `--threads 1` decodes on one loader, as before F1
        (3, 10, 2, 2),
        (3, 2, 32, 2),  // never more loaders than chunks
        (3, 0, 32, 1),  // an empty plan still gets its one loader
        (0, 10, 32, 1), // 0 is read as 1
        (7, 10, 0, 1),
        (1, 10, 32, 1),
    ] {
        assert_eq!(
            main_loaders_wanted(cfg, chunks, threads),
            want,
            "chrom_loaders {cfg}, {chunks} chunks, {threads} threads"
        );
    }
}

#[test]
fn the_loader_count_moves_no_byte_of_the_features_table() {
    // `features.chrom_loaders` decodes chunks on several threads from their own row
    // spans. The claim is stronger than equal values: the chunk boundaries are fixed by
    // the plan and the computation takes the chunks in table order, so every
    // `write_cols` call receives the same columns and the file is byte-identical. Two
    // chunkings: chromatogram-row chunks, and one PSM per chunk, which makes the
    // zero-row chunks of the PSMs that have no chromatogram rows (`load_chunk` returns
    // an empty chunk for those without opening a span).
    //
    // The loader counts are EXACT here (`LoaderSource::Exact`). The production path
    // leases every loader beyond the first from a process-wide pool that another test
    // in this process may be holding, and an arm that quietly ran one loader would
    // compare one loader against one. The production path is the last arm. The
    // chromatogram table has 64-row groups, so the ~150-row chunk spans start inside a
    // row group, cover several, and share their boundary group with the next chunk,
    // which two loaders then decode at the same time.
    const GROUP: usize = 64;
    let dir = std::env::temp_dir().join("mumdia_features_loaders");
    std::fs::create_dir_all(&dir).unwrap();
    let (psms, chrom) = craft_kernel_inputs(&dir, 120, GROUP);
    for (tag, chunk_rows, max_psm_rows) in [("rows", 150usize, usize::MAX), ("psm", 1 << 20, 1)] {
        let (first, rows) = kernel_chunk_plan(&psms, &chrom, chunk_rows, max_psm_rows);
        assert!(
            rows.len() >= 7,
            "chunking {tag}: {} chunks cannot keep seven loaders busy",
            rows.len()
        );
        if tag == "rows" {
            let inside = (0..rows.len())
                .filter(|&j| first[j] >= GROUP && first[j] % GROUP != 0)
                .count();
            let multi = rows.iter().filter(|&&n| n > 2 * GROUP).count();
            assert!(
                inside > 0 && multi > 0,
                "the plan must reach the span decode's hard cases: {inside} spans start \
                     inside a later row group (and so share it with the chunk before), \
                     {multi} cover several groups"
            );
        }
        let exact = |loaders: usize| LoaderSource::Exact {
            loaders,
            fault: None,
        };
        let arms = [
            ("1", exact(1)),
            ("2", exact(2)),
            ("3", exact(3)),
            ("7", exact(7)),
            ("leased", LoaderSource::Leased),
        ];
        let mut hashes: Vec<(&str, String)> = Vec::new();
        for (arm, loaders) in arms {
            let out = dir
                .join(format!("features_{tag}_{arm}.parquet"))
                .to_string_lossy()
                .to_string();
            let cfg = FeaturesConfig {
                set: FeatureSet::Extended,
                ..Default::default()
            };
            run_chunked(
                FeaturesParams {
                    psms: &psms,
                    chromatograms: &chrom,
                    seed: None,
                    out: &out,
                    out_pin: "",
                    cfg: &cfg,
                    q1_tolerances: None,
                },
                chunk_rows,
                max_psm_rows,
                PinFinish::Normal,
                loaders,
            )
            .unwrap();
            hashes.push((arm, mumdia_io::hash::blake3_file(&out).unwrap()));
        }
        for (arm, h) in &hashes[1..] {
            assert_eq!(
                h, &hashes[0].1,
                "chunking {tag}: loaders '{arm}' wrote different bytes than one"
            );
        }
    }
}

/// Row-group sizes a chromatogram v2 test rewrites its fixture at: one row per group (a
/// seam at every row, so every observed row carries its axis), sizes that cut
/// candidates at every offset, the fixture's own, and one group for the whole table.
const V2_GROUP_SIZES: [usize; 11] = [1, 2, 3, 4, 5, 7, 11, 12, 64, 1000, 1 << 16];

#[test]
fn a_v2_chromatogram_table_gives_the_features_table_v1_gives_byte_for_byte() {
    // The kernel fixture: shared grids, a row on a shifted grid, an MS1 grid of its
    // own, absent rows, all-zero traces and dropouts, which reach every branch of the
    // v2 encoder. Rewritten as v2 at every size in `V2_GROUP_SIZES`, each table must
    // give the features table the v1 table gives, byte for byte, over two chunkings
    // and two loader counts: the main pass's chunks start at candidate boundaries that
    // fall anywhere inside a row group.
    let dir = std::env::temp_dir().join("mumdia_features_chrom_v2");
    std::fs::create_dir_all(&dir).unwrap();
    let (psms, chrom) = craft_kernel_inputs_with(&dir, 120, 64, true);
    let run = |chrom: &str, tag: &str, chunk_rows: usize, max_psm: usize, loaders: usize| {
        let out = dir
            .join(format!("features_{tag}.parquet"))
            .to_string_lossy()
            .to_string();
        let cfg = FeaturesConfig {
            set: FeatureSet::Extended,
            ms1_precursor_features: true,
            ..Default::default()
        };
        run_chunked(
            FeaturesParams {
                psms: &psms,
                chromatograms: chrom,
                seed: None,
                out: &out,
                out_pin: "",
                cfg: &cfg,
                q1_tolerances: None,
            },
            chunk_rows,
            max_psm,
            PinFinish::Normal,
            LoaderSource::Exact {
                loaders,
                fault: None,
            },
        )
        .unwrap();
        mumdia_io::hash::blake3_file(&out).unwrap()
    };
    let plans = [(150usize, usize::MAX), (1 << 20, 1)];
    let want: Vec<String> = plans
        .iter()
        .map(|&(c, m)| run(&chrom, &format!("v1_{c}_{m}"), c, m, 1))
        .collect();
    for rg in V2_GROUP_SIZES {
        let v2 = dir
            .join(format!("chrom_v2_{rg}.parquet"))
            .to_string_lossy()
            .to_string();
        crate::chromatograms::rewrite(&chrom, &v2, crate::chromatograms::Layout::V2, rg).unwrap();
        for (i, &(c, m)) in plans.iter().enumerate() {
            for loaders in [1usize, 3] {
                let got = run(&v2, &format!("v2_{rg}_{c}_{m}_{loaders}"), c, m, loaders);
                assert_eq!(
                    got, want[i],
                    "v2 at {rg} rows per group, chunks ({c}, {m}), {loaders} loaders"
                );
            }
        }
    }
}

/// What [`ChunkLoader::take`] handed over for one chunk.
#[derive(Debug, PartialEq)]
enum Took {
    /// Decoded: the chunk's candidate ids, fragment and MS1 row counts, payload bytes
    /// and axis values (as bits).
    Chunk(Vec<u32>, usize, usize, (usize, usize), Vec<u32>),
    Err,
    /// No loader was left to park it.
    Gone,
}

impl Took {
    fn of(c: &ChromChunk) -> Took {
        Took::Chunk(
            c.cids.clone(),
            c.frag.nrows(),
            c.ms1.nrows(),
            c.payload_bytes(),
            c.axis_vals.iter().map(|v| v.to_bits()).collect(),
        )
    }
}

/// The kernel fixture's failure setup: 60 candidates, 64-row groups, ~100-row chunks.
fn fault_fixture(tag: &str) -> (std::path::PathBuf, String, String) {
    let dir = std::env::temp_dir().join(format!("mumdia_features_loader_fault_{tag}"));
    std::fs::create_dir_all(&dir).unwrap();
    let (psms, chrom) = craft_kernel_inputs(&dir, 60, 64);
    (dir, psms, chrom)
}

/// The chunk a fault test fails; three loaders, so chunk `FAULT_AT - 1` can still be
/// decoding when it fails.
const FAULT_AT: usize = 3;

/// Every value a chunk holds, with its fragment names resolved, as bits.
fn chunk_content(c: &ChromChunk, names: &NameTab) -> Vec<String> {
    let frag = |s: &RowSet| {
        format!(
            "{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{}",
            s.name_id
                .iter()
                .map(|&i| names.get(i).to_string())
                .collect::<Vec<_>>(),
            s.frag_mz.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s.frag_obs_mz
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            s.pred_int.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s.axis_id,
            s.int_off,
            s.int_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s.im_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s.trace_offset,
            s.trace_len,
            s.cand_off,
            s.has_im,
        )
    };
    let ms1 = |s: &Ms1RowSet| {
        format!(
            "{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}",
            s.name_id
                .iter()
                .map(|&i| names.get(i).to_string())
                .collect::<Vec<_>>(),
            s.axis_id,
            s.int_off,
            s.int_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s.trace_offset,
            s.trace_len,
            s.cand_off,
        )
    };
    vec![
        format!("{:?}", c.cids),
        frag(&c.frag),
        ms1(&c.ms1),
        format!("{:?}", c.axis_off),
        format!(
            "{:?}",
            c.axis_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        ),
    ]
}

#[test]
fn a_chunk_decoded_ahead_is_the_chunk_decoded_in_line() {
    // `Batches::prefetch` only moves when each batch is decoded: every chunk of the plan
    // must hold the same rows, names and value bits either way, with 1/K0 and without.
    let (_dir, psms, chrom) = fault_fixture("prefetch");
    let (first, rows) = kernel_chunk_plan(&psms, &chrom, 100, usize::MAX);
    assert!(rows.len() > 2, "{} chunks", rows.len());
    let ch = TableFile::open(&chrom).unwrap();
    for want_im in [false, true] {
        for j in 0..rows.len() {
            let (a, na) = load_chunk_with(&ch, first[j], rows[j], want_im, false).unwrap();
            let (b, nb) = load_chunk_with(&ch, first[j], rows[j], want_im, true).unwrap();
            assert!(!a.cids.is_empty(), "chunk {j} is empty");
            assert_eq!(
                chunk_content(&a, &na),
                chunk_content(&b, &nb),
                "chunk {j}, im {want_im}"
            );
        }
    }
}

#[test]
fn a_loader_failure_reaches_the_computation_in_chunk_order_and_never_hangs() {
    // The in-order hand-over under a failure that lands OUT of order: chunk 3 fails (an
    // error, or a loader panic) while chunk 2 is still being decoded on another loader
    // (`LoadFault::hold_prev` keeps it there until the failure has stopped the pass).
    // The computation must still receive chunks 0, 1 and 2 intact and in order, each
    // exactly as a lone sequential decode of it gives, then the failure at chunk 3: the
    // error itself, or, after a panic, the report that no loader is left. Never a hang.
    // Driven on `ChunkLoader` directly, with exactly three loaders.
    let (_dir, psms, chrom) = fault_fixture("order");
    let (first, rows) = kernel_chunk_plan(&psms, &chrom, 100, usize::MAX);
    assert!(rows.len() > FAULT_AT + 1, "{} chunks", rows.len());
    let ch = TableFile::open(&chrom).unwrap();
    let seq: Vec<Took> = (0..FAULT_AT)
        .map(|j| Took::of(&load_chunk(&ch, first[j], rows[j], false).unwrap().0))
        .collect();
    for panic in [false, true] {
        let (tx, rx) = std::sync::mpsc::channel();
        let (chrom, first, rows) = (chrom.clone(), first.clone(), rows.clone());
        std::thread::spawn(move || {
            let ch = TableFile::open(&chrom).unwrap();
            let fault = LoadFault {
                at: FAULT_AT,
                panic,
                hold_prev: true,
            };
            let loader = ChunkLoader::new(&ch, &first, &rows, 3, false).with_fault(Some(fault));
            let timers = PassTimers::default();
            let got = std::thread::scope(|sc| {
                let release = loader.release_on_drop();
                let handles: Vec<_> = (0..3)
                    .map(|_| {
                        let (loader, timers) = (&loader, &timers);
                        sc.spawn(move || loader.run(timers))
                    })
                    .collect();
                let mut took = Vec::new();
                for j in 0..rows.len() {
                    let t = match loader.take(j) {
                        Some(Ok((c, _))) => Took::of(&c),
                        Some(Err(_)) => Took::Err,
                        None => Took::Gone,
                    };
                    let stop = !matches!(t, Took::Chunk(..));
                    took.push(t);
                    if stop {
                        break;
                    }
                }
                drop(release);
                // Joined here, so a panicked loader is counted instead of re-raised by
                // the scope.
                let panicked = handles.into_iter().filter_map(|h| h.join().err()).count();
                (took, panicked)
            });
            let _ = tx.send(got);
        });
        let (took, panicked) = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .unwrap_or_else(|e| panic!("panic={panic}: the hand-over hung ({e})"));
        assert_eq!(took.len(), FAULT_AT + 1, "panic={panic}: {took:?}");
        assert_eq!(
            &took[..FAULT_AT],
            &seq[..],
            "panic={panic}: the chunks before the failure"
        );
        let want = if panic { Took::Gone } else { Took::Err };
        assert_eq!(took[FAULT_AT], want, "panic={panic}: the failed chunk");
        assert_eq!(panicked, usize::from(panic), "loaders that panicked");
    }
}

#[test]
fn a_loader_failure_mid_pass_publishes_nothing() {
    // The same out-of-order failure through the whole pass, three loaders: the stage
    // must come back (an error for a decode error; for a loader panic the scope
    // re-raises it after joining, as the single loader's panic was re-raised before
    // the loaders were parallel), and the previous features table must stay exactly as
    // it was, with no temp file left behind.
    let (dir, psms, chrom) = fault_fixture("pass");
    let (_, rows) = kernel_chunk_plan(&psms, &chrom, 100, usize::MAX);
    assert!(rows.len() > FAULT_AT + 1, "{} chunks", rows.len());
    let out = dir
        .join("features_fault.parquet")
        .to_string_lossy()
        .to_string();
    let go = |psms: &str, chrom: &str, out: &str, fault: Option<LoadFault>| {
        let cfg = FeaturesConfig {
            set: FeatureSet::Extended,
            ..Default::default()
        };
        run_chunked(
            FeaturesParams {
                psms,
                chromatograms: chrom,
                seed: None,
                out,
                out_pin: "",
                cfg: &cfg,
                q1_tolerances: None,
            },
            100,
            usize::MAX,
            PinFinish::Normal,
            LoaderSource::Exact { loaders: 3, fault },
        )
    };
    go(&psms, &chrom, &out, None).expect("the good run must succeed");
    let good = mumdia_io::hash::blake3_file(&out).unwrap();
    for panic in [false, true] {
        let (tx, rx) = std::sync::mpsc::channel();
        let (p2, c2, o2) = (psms.clone(), chrom.clone(), out.clone());
        std::thread::spawn(move || {
            let fault = LoadFault {
                at: FAULT_AT,
                panic,
                hold_prev: true,
            };
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                go(&p2, &c2, &o2, Some(fault))
            }));
            let _ = tx.send(match r {
                Ok(Ok(_)) => "ok",
                Ok(Err(_)) => "error",
                Err(_) => "panic",
            });
        });
        let got = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .unwrap_or_else(|e| panic!("panic={panic}: the stage hung ({e})"));
        if panic {
            assert_ne!(got, "ok", "a loader panic must fail the stage");
        } else {
            assert_eq!(got, "error", "a decode error must be the stage's error");
        }
        assert_eq!(
            mumdia_io::hash::blake3_file(&out).unwrap(),
            good,
            "panic={panic}: a failed pass must leave the previous table as it was"
        );
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.contains("features_fault.parquet.tmp-"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "panic={panic}: temp files left behind: {leftovers:?}"
        );
    }
}

#[test]
fn a_failed_chunk_pass_neither_hangs_nor_publishes_a_partial_table() {
    // Both halves of this are about the stage's write and load having moved onto
    // their own threads: an error must still come back (the loader must not be left
    // blocked on a rendezvous send that nobody will receive), and the writer must not
    // publish what it has over the previous good artifact.
    let dir = std::env::temp_dir().join("mumdia_features_failure");
    std::fs::create_dir_all(&dir).unwrap();
    let (psms, chrom) = craft_extended_inputs(&dir, 13);
    let out = dir
        .join("features_fail.parquet")
        .to_string_lossy()
        .to_string();
    let pin = dir.join("features_fail.pin").to_string_lossy().to_string();
    let cfg = FeaturesConfig {
        set: FeatureSet::Rich,
        ..Default::default()
    };
    let go = |chrom_path: &str| {
        run_with_chunk_rows(
            FeaturesParams {
                psms: &psms,
                chromatograms: chrom_path,
                seed: None,
                out: &out,
                out_pin: &pin,
                cfg: &cfg,
                q1_tolerances: None,
            },
            4,
        )
    };
    go(&chrom).expect("the good run must succeed");
    let good = mumdia_io::hash::blake3_file(&out).unwrap();

    // The same candidates, but the chromatogram table is missing a column the stream
    // requires, so the loader thread fails after the plan has been made.
    let broken = dir
        .join("chrom_broken.parquet")
        .to_string_lossy()
        .to_string();
    let src = mumdia_io::table::Table::read(&chrom).unwrap();
    mumdia_io::table::write_table(
        &broken,
        vec![
            Col::U32("candidate_id".into(), src.u32("candidate_id").unwrap()),
            Col::Str("frag_name".into(), src.str("frag_name").unwrap()),
            Col::F64("frag_mz".into(), src.f64("frag_mz").unwrap()),
            Col::ListF32("rt".into(), src.list_f32("rt").unwrap()),
            Col::ListF32("intensity".into(), src.list_f32("intensity").unwrap()),
        ],
    )
    .unwrap();

    // On a worker thread with a deadline, so a regression that reintroduces the hang
    // fails this test instead of wedging the suite.
    let (tx, rx) = std::sync::mpsc::channel();
    let (b, p2, o2, pin2) = (broken.clone(), psms.clone(), out.clone(), pin.clone());
    std::thread::spawn(move || {
        let cfg = FeaturesConfig {
            set: FeatureSet::Rich,
            ..Default::default()
        };
        let r = run_with_chunk_rows(
            FeaturesParams {
                psms: &p2,
                chromatograms: &b,
                seed: None,
                out: &o2,
                out_pin: &pin2,
                cfg: &cfg,
                q1_tolerances: None,
            },
            4,
        );
        let _ = tx.send(r.is_err());
    });
    let failed = rx
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("the stage must return, not hang, when the loader fails");
    assert!(
        failed,
        "a chromatogram table without predicted_intensity must be an error"
    );
    assert_eq!(
        mumdia_io::hash::blake3_file(&out).unwrap(),
        good,
        "a failed run must leave the previous features table exactly as it was"
    );
    // And no temp file left behind.
    let leftovers: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.contains("features_fail.parquet.tmp-"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "temp files left behind: {leftovers:?}"
    );
}

#[test]
fn a_failed_pin_finish_does_not_publish_the_features_table() {
    // The in-line write ran `pin.finish()` and THEN `writer.close()`, so a PIN that
    // failed at the flush left the previous features table exactly as it was. Moving
    // `close` onto the writer thread reversed the order silently: the table was
    // published and the stage then errored, leaving a published features table with no
    // matching PIN. This pins the OLD ordering.
    let dir = std::env::temp_dir().join("mumdia_features_pin_order");
    std::fs::create_dir_all(&dir).unwrap();
    let (psms, chrom) = craft_extended_inputs(&dir, 11);
    let out = dir
        .join("features_pin.parquet")
        .to_string_lossy()
        .to_string();
    let pin = dir.join("features_pin.pin").to_string_lossy().to_string();
    let cfg = FeaturesConfig {
        set: FeatureSet::Rich,
        emit_pin: true,
        ..Default::default()
    };
    let params = || FeaturesParams {
        psms: &psms,
        chromatograms: &chrom,
        seed: None,
        out: &out,
        out_pin: &pin,
        cfg: &cfg,
        q1_tolerances: None,
    };

    run_chunked(
        params(),
        4,
        CHUNK_PSM_ROWS,
        PinFinish::Normal,
        LoaderSource::Leased,
    )
    .expect("the good run must succeed");
    let good = mumdia_io::hash::blake3_file(&out).unwrap();

    let err = run_chunked(
        params(),
        4,
        CHUNK_PSM_ROWS,
        PinFinish::Fail,
        LoaderSource::Leased,
    )
    .expect_err("a PIN that cannot be flushed must fail the stage");
    assert!(
        err.to_string().contains("PIN"),
        "the PIN failure must be the reported error, not the writer's: {err}"
    );
    assert_eq!(
        mumdia_io::hash::blake3_file(&out).unwrap(),
        good,
        "a PIN failure must not publish the features table over the previous one"
    );
    let leftovers: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.contains("features_pin.parquet.tmp-"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "temp files left behind: {leftovers:?}"
    );
}

#[test]
fn the_chrom_stream_reads_its_optional_column_from_the_handle_it_is_given() {
    // `ChromStream::open` used to answer "does this table carry frag_obs_mz?" by
    // opening the file a second time and parsing its whole footer
    // (`mumdia_io::table::column_names(path)`), once per stream -- and the
    // confident-bounds pass (removed in 0.15.0) opened one stream per span. It reads the
    // handle's schema now, including on a `TableFile::span`, which carries the WHOLE file's schema.
    // Same answer either way, which is what this pins: the observed m/z must still
    // come from `frag_obs_mz` where the column exists and fall back to `frag_mz` where
    // it does not.
    let dir = std::env::temp_dir().join("mumdia_features_stream_schema");
    std::fs::create_dir_all(&dir).unwrap();
    let with = dir.join("with_obs.parquet").to_string_lossy().to_string();
    let without = dir.join("no_obs.parquet").to_string_lossy().to_string();
    let (cid, name): (Vec<u32>, Vec<String>) = (
        (0..8u32).flat_map(|c| [c, c]).collect(),
        (0..16).map(|i| format!("y{}", i % 2 + 1)).collect(),
    );
    let fmz: Vec<f64> = (0..16).map(|i| 200.0 + i as f64).collect();
    let obs: Vec<f64> = fmz.iter().map(|v| v + 0.25).collect();
    let pint: Vec<f32> = vec![1.0; 16];
    let rt: Vec<Vec<f32>> = vec![vec![1.0, 2.0, 3.0]; 16];
    let inten: Vec<Vec<f32>> = vec![vec![4.0, 5.0, 6.0]; 16];
    let base = |extra: bool| {
        let mut cols = vec![
            Col::U32("candidate_id".into(), cid.clone()),
            Col::Str("frag_name".into(), name.clone()),
            Col::F64("frag_mz".into(), fmz.clone()),
            Col::F32("predicted_intensity".into(), pint.clone()),
            Col::ListF32("rt".into(), rt.clone()),
            Col::ListF32("intensity".into(), inten.clone()),
        ];
        if extra {
            cols.push(Col::F64("frag_obs_mz".into(), obs.clone()));
        }
        cols
    };
    let mut w = TableWriter::new(&with).with_row_group_rows(4);
    w.write_cols(base(true)).unwrap();
    w.close().unwrap();
    let mut w = TableWriter::new(&without).with_row_group_rows(4);
    w.write_cols(base(false)).unwrap();
    w.close().unwrap();

    // Every combination of "has the column" x "whole file / span of it".
    for (path, offset) in [(&with, 0usize), (&with, 8), (&without, 0), (&without, 8)] {
        let ch = TableFile::open(path).unwrap();
        let handle = if offset == 0 {
            ch.span(0, 16).unwrap()
        } else {
            ch.span(offset, 8).unwrap()
        };
        let mut stream = ChromStream::open(&handle, false).unwrap();
        let mut names = NameTab::default();
        let chunk = stream.read_chunk(handle.nrows, &mut names).unwrap();
        assert_eq!(chunk.cids.len(), handle.nrows / 2);
        let mut buf = TraceExpandBuf::default();
        let rows = chunk.frag_rows(0, &names, &mut buf);
        let (m, o) = (rows[0].frag_mz, rows[0].frag_obs_mz);
        if path == &with {
            assert_eq!(o, m + 0.25, "frag_obs_mz must be read where it exists");
        } else {
            assert_eq!(
                o, m,
                "frag_obs_mz must fall back to frag_mz where it does not"
            );
        }
    }
}

#[test]
fn the_chrom_stream_reads_the_mobility_list_of_either_layout() {
    // The ion-mobility family reads each row's per-point 1/K0 beside its trace: `im` in a
    // v1 table, and `im_trimmed` in a v2 one, which the decoder rebuilds with the
    // trace's `+0.0` margins. Both layouts must hand the chunk the same 1/K0, bit for
    // bit, and a stream opened without it reads none and the same traces.
    use crate::chromatograms::{rewrite, writer, Optional, Rows};
    let dir =
        std::env::temp_dir().join(format!("mumdia_features_stream_im_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let v1 = dir
        .join("chrom_im_v1.parquet")
        .to_string_lossy()
        .to_string();
    let v2 = dir
        .join("chrom_im_v2.parquet")
        .to_string_lossy()
        .to_string();
    // An absent fragment, zero margins on both sides, a run with no left margin, an MS1
    // row and a second candidate. Every 1/K0 is `+0.0` where its trace is, outside the
    // trace's nonzero run, as extract writes it.
    let keys = [
        (1u32, "y3"),
        (1, "y4"),
        (1, "b2"),
        (1, "ms1_mono"),
        (2, "y5"),
    ];
    let inten: [&[f32]; 5] = [
        &[0.0, 2.0, 5.0, 1.0, 0.0],
        &[],
        &[1.0, 0.0, 3.0, 0.0, 0.0],
        &[0.0, 0.0, 9.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0, 4.0, 4.0],
    ];
    let mob: [&[f32]; 5] = [
        &[0.0, 0.91, 0.92, 0.93, 0.0],
        &[],
        &[0.9, 0.0, 0.94, 0.0, 0.0],
        &[0.0, 0.0, 0.95, 0.0, 0.0],
        &[0.0, 0.0, 0.0, 1.01, 1.02],
    ];
    let grid: [f32; 5] = [10.0, 11.0, 12.0, 13.0, 14.0];
    let mut r = Rows::default();
    for (k, &(c, name)) in keys.iter().enumerate() {
        r.cid.push(c);
        r.name.push(name.to_string());
        r.frag_mz.push(500.0 + k as f64);
        r.frag_obs_mz.push(500.0 + k as f64);
        r.predicted_intensity.push(1.0);
        // The grid for an observed row, no axis for the absent one.
        r.rt.push(grid[..inten[k].len()].to_vec());
        r.intensity.push(inten[k].to_vec());
        r.im.push(mob[k].to_vec());
    }
    let opt = Optional {
        im: true,
        ..Optional::ALL
    };
    // Two rows per row group, so the v2 table has a seam inside candidate 1.
    let mut w = writer(&v1, 2, Layout::V1);
    w.write_cols(r.into_cols(Layout::V1, opt)).unwrap();
    w.close().unwrap();
    rewrite(&v1, &v2, Layout::V2, 2).unwrap();
    let t2 = TableFile::open(&v2).unwrap();
    assert_eq!(Layout::of(&t2).unwrap(), Layout::V2);
    assert!(t2.has_column(Layout::V2.im_column()));
    assert_eq!(
        crate::chromatograms::recorded_schema(&v1).unwrap(),
        ("chromatograms", 3)
    );
    assert_eq!(
        crate::chromatograms::recorded_schema(&v2).unwrap(),
        ("chromatograms", 4)
    );

    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    // Every row of the chunk as (candidate, fragment, rt, intensity, 1/K0), a
    // candidate's fragment rows before its MS1 rows.
    type Seen = Vec<(u32, String, Vec<u32>, Vec<u32>, Vec<u32>)>;
    let read = |path: &str, want_im: bool| -> Seen {
        let tf = TableFile::open(path).unwrap();
        let mut names = NameTab::default();
        let chunk = ChromStream::open(&tf, want_im)
            .unwrap()
            .read_chunk(tf.nrows, &mut names)
            .unwrap();
        let mut out = Vec::new();
        let mut frag_buf = TraceExpandBuf::default();
        let mut ms1_buf = TraceExpandBuf::default();
        for (ci, &c) in chunk.cids.iter().enumerate() {
            for row in chunk.frag_rows(ci, &names, &mut frag_buf) {
                out.push((
                    c,
                    row.frag_name.to_string(),
                    bits(row.rt),
                    bits(row.inten),
                    bits(row.im),
                ));
            }
            for row in chunk.ms1_rows(ci, &names, &mut ms1_buf) {
                out.push((
                    c,
                    row.frag_name.to_string(),
                    bits(row.rt),
                    bits(row.inten),
                    bits(row.im),
                ));
            }
        }
        out
    };
    let one = read(&v1, true);
    assert_eq!(one.len(), keys.len());
    assert_eq!(
        read(&v2, true),
        one,
        "v2 must give the rows v1 gives, 1/K0 included"
    );
    for (c, name, _, it, m) in &one {
        let k = keys
            .iter()
            .position(|&(kc, kn)| kc == *c && kn == name.as_str())
            .unwrap();
        assert_eq!(it, &bits(inten[k]), "{c} {name}: the trace as written");
        if name.starts_with("ms1_") {
            assert!(m.is_empty(), "{c} {name}: MS1 rows must not store 1/K0");
        } else {
            assert_eq!(m, &bits(mob[k]), "{c} {name}: the 1/K0 as written");
        }
    }
    // Without `want_im` no 1/K0 is read, and the traces are the same.
    let traces = |s: &Seen| -> Vec<(u32, Vec<u32>, Vec<u32>)> {
        s.iter().map(|r| (r.0, r.2.clone(), r.3.clone())).collect()
    };
    for path in [&v1, &v2] {
        let without = read(path, false);
        assert!(without.iter().all(|r| r.4.is_empty()), "{path} read a 1/K0");
        assert_eq!(traces(&without), traces(&one), "{path}: the traces moved");
    }
}

#[test]
fn the_shared_axis_fast_path_does_not_depend_on_where_the_axis_came_from() {
    // The precondition used to be `ptr::eq` plus a length check, so the fast path was
    // correct only because of an invariant of the chunk store that nothing here could
    // see. It compares bit patterns now, so two rows carrying equal-valued axes from
    // different buffers take the same path -- and, as always, must agree with the union
    // build. A `-0.0` against a `+0.0` stays on the union path, because the two builds
    // do not agree there.
    let axis_a: Vec<f32> = vec![1.0, 2.0, 3.0];
    let axis_b: Vec<f32> = vec![1.0, 2.0, 3.0]; // equal values, different allocation
    let (ia, ib) = (vec![10.0f32, 20.0, 30.0], vec![1.0f32, 2.0, 3.0]);
    let rows = vec![row("y1", 1.0, &axis_a, &ia), row("y2", 0.5, &axis_b, &ib)];
    let fast = align_shared_axis(&rows).expect("equal axes must take the fast path");
    same(&fast, &align_union(&rows));

    let signed_zero: Vec<f32> = vec![-0.0, 2.0, 3.0];
    let plus_zero: Vec<f32> = vec![0.0, 2.0, 3.0];
    let rows = vec![
        row("y1", 1.0, &signed_zero, &ia),
        row("y2", 0.5, &plus_zero, &ib),
    ];
    assert!(
        align_shared_axis(&rows).is_none(),
        "-0.0 and +0.0 are not the same axis for the union build, so not for this one"
    );
    same(&align_traces(&rows), &align_union(&rows));
}

#[test]
fn ms1_mass_error_features_toggle_only_under_flag() {
    let mut off_cfg = mumdia_core::config::Config::default();
    off_cfg.features.set = FeatureSet::Extended;
    off_cfg.extract.emit_ms1_mass_error = false;
    off_cfg.features.ms1_mass_error = false;
    let off = active_features_of(&off_cfg, false);
    assert!(!off.iter().any(|c| c == "ms1_mass_evidence_gauss"));

    let mut on_cfg = mumdia_core::config::Config::default();
    on_cfg.features.set = FeatureSet::Extended;
    assert!(on_cfg.extract.emit_ms1_mass_error);
    assert!(on_cfg.features.ms1_mass_error);
    let on = active_features_of(&on_cfg, false);
    assert_eq!(on.len(), off.len() + 3);
    assert!(on.ends_with(&[
        "precursor_mass_error_ppm_abs".to_string(),
        "precursor_mass_error_ppm_signed".to_string(),
        "ms1_mass_evidence_gauss".to_string(),
    ]));
}

#[test]
fn read_extract_mass_tols_gates_effective_frag_tol_on_dynamic_mass_tol() {
    let dir = std::env::temp_dir().join(format!("mumdia_feat_tols_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let psms = dir.join("psms_extracted.parquet");
    let report = dir.join("psms_extracted.parquet.report.json");
    std::fs::write(
        &report,
        r#"{"params":{"effective_frag_tol_ppm":6.2,"prec_tol_ppm":8.5}}"#,
    )
    .unwrap();
    let psms_s = psms.to_string_lossy().into_owned();
    assert_eq!(read_extract_mass_tols(&psms_s, false), (20.0, 8.5));
    assert_eq!(read_extract_mass_tols(&psms_s, true), (6.2, 8.5));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v2_trimmed_chunk_stays_compact_and_matches_v1_bit_for_bit() {
    use crate::chromatograms::{rewrite, writer, Optional, Rows};
    let dir =
        std::env::temp_dir().join(format!("mumdia_features_v2_compact_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let psms = dir.join("psms.parquet").to_string_lossy().to_string();
    let v1 = dir.join("chrom_v1.parquet").to_string_lossy().to_string();
    let v2 = dir.join("chrom_v2.parquet").to_string_lossy().to_string();
    let n_cand = 12u32;
    let npts = 200usize;
    let grid: Vec<f32> = (0..npts).map(|k| 100.0 + k as f32).collect();

    let mut cid = Vec::new();
    let mut base = Vec::new();
    let mut apex_rt = Vec::new();
    let mut rt_pred_cal = Vec::new();
    let mut rt_lo = Vec::new();
    let mut rt_hi = Vec::new();
    let mut mz = Vec::new();
    let mut apex_int = Vec::new();
    let mut nmatch = Vec::new();
    let mut corun = Vec::new();
    let mut charge = Vec::new();
    let mut label = Vec::new();
    let mut pform = Vec::new();
    let mut prot = Vec::new();
    let mut apex_im = Vec::new();
    let mut apex_im_mad = Vec::new();
    let mut ms1_apex_im = Vec::new();
    let mut im_cal = Vec::new();
    let mut r = Rows::default();

    for c in 0..n_cand {
        let apex = 200.0;
        cid.push(c);
        base.push(c / 2);
        apex_rt.push(apex);
        rt_pred_cal.push(apex - 1.0);
        rt_lo.push(100.0);
        rt_hi.push(299.0);
        mz.push(500.0 + c as f64);
        apex_int.push(1000.0 + c as f32 * 10.0);
        nmatch.push(3);
        corun.push(2);
        charge.push(2 + (c % 2) as i32);
        label.push(if c % 3 == 0 { "decoy" } else { "target" }.to_string());
        pform.push(format!("PEPTIDEK{}", c / 2));
        prot.push(format!("P{c}"));
        apex_im.push(Some(0.92 + c as f64 * 0.002));
        apex_im_mad.push(Some(0.01));
        ms1_apex_im.push(Some(0.922 + c as f64 * 0.002));
        im_cal.push(Some(0.925 + c as f64 * 0.002));

        let make_trace = |start: usize, scale: f32, im_base: f32| -> (Vec<f32>, Vec<f32>) {
            let mut it = vec![0.0f32; npts];
            let mut im = vec![0.0f32; npts];
            for k in 0..10 {
                let idx = start + k;
                let x = k as f32 - 4.5;
                it[idx] = scale * (-x * x / 8.0).exp();
                im[idx] = im_base + 0.002 * k as f32;
            }
            (it, im)
        };
        let push_chrom = |r: &mut Rows,
                          name: &str,
                          fmz: f64,
                          pint: f32,
                          rt: Vec<f32>,
                          it: Vec<f32>,
                          im: Vec<f32>| {
            r.cid.push(c);
            r.name.push(name.to_string());
            r.frag_mz.push(fmz);
            r.frag_obs_mz.push(fmz + 0.0005);
            r.predicted_intensity.push(pint);
            r.rt.push(rt);
            r.intensity.push(it);
            r.im.push(im);
        };

        let (it0, im0) = make_trace(95, 100.0 + c as f32, 0.90);
        let (it1, im1) = make_trace(98, 70.0 + c as f32, 0.93);
        push_chrom(&mut r, "y3", 300.0, 0.9, grid.clone(), it0, im0);
        push_chrom(&mut r, "b4", 400.0, 0.6, grid.clone(), it1, im1);
        // All-zero trace and completely absent trace.
        push_chrom(
            &mut r,
            "y5",
            500.0,
            0.3,
            grid.clone(),
            vec![0.0; npts],
            vec![0.0; npts],
        );
        push_chrom(&mut r, "y6", 600.0, 0.2, Vec::new(), Vec::new(), Vec::new());

        for (iso, nm) in ["ms1_mono", "ms1_iso1", "ms1_iso2"].iter().enumerate() {
            let (it_m, im_m) = make_trace(95, 500.0 / (iso + 1) as f32, 0.91);
            push_chrom(
                &mut r,
                nm,
                500.0 + iso as f64 * 0.5,
                0.0,
                grid.clone(),
                it_m,
                im_m,
            );
        }
    }

    let n = cid.len();
    mumdia_io::table::write_table(
        &psms,
        vec![
            Col::U32("candidate_id".into(), cid),
            Col::F64("apex_rt".into(), apex_rt),
            Col::F32("apex_intensity".into(), apex_int),
            Col::I32("n_matched_fragments".into(), nmatch),
            Col::I32("coelution_run".into(), corun),
            Col::F64("rt_pred_cal".into(), rt_pred_cal),
            Col::I32("charge".into(), charge),
            Col::Str("label".into(), label),
            Col::U32("base_peptide_id".into(), base),
            Col::Str("peptidoform".into(), pform),
            Col::Str("protein".into(), prot),
            Col::F64("precursor_mz".into(), mz),
            Col::OptF64("ms1_mono".into(), vec![Some(900.0); n]),
            Col::OptF64("ms1_iso1".into(), vec![Some(450.0); n]),
            Col::OptF64("ms1_iso2".into(), vec![Some(120.0); n]),
            Col::OptF64("ms1_isom1".into(), vec![Some(30.0); n]),
            Col::F64("rt_lo".into(), rt_lo),
            Col::F64("rt_hi".into(), rt_hi),
            Col::OptF64("apex_im".into(), apex_im),
            Col::OptF64("apex_im_mad".into(), apex_im_mad),
            Col::OptF64("ms1_apex_im".into(), ms1_apex_im),
            Col::OptF64("im_pred_cal".into(), im_cal),
        ],
    )
    .unwrap();

    let opt = Optional {
        im: true,
        ..Optional::ALL
    };
    let mut w = writer(&v1, 7, Layout::V1);
    w.write_cols(r.into_cols(Layout::V1, opt)).unwrap();
    w.close().unwrap();
    rewrite(&v1, &v2, Layout::V2, 7).unwrap();

    let tf1 = TableFile::open(&v1).unwrap();
    let tf2 = TableFile::open(&v2).unwrap();
    let mut n1 = NameTab::default();
    let mut n2 = NameTab::default();
    let c1 = ChromStream::open(&tf1, true)
        .unwrap()
        .read_chunk(tf1.nrows, &mut n1)
        .unwrap();
    let c2 = ChromStream::open(&tf2, true)
        .unwrap()
        .read_chunk(tf2.nrows, &mut n2)
        .unwrap();

    assert!(
        c2.frag.int_vals.len() * 5 < c1.frag.int_vals.len(),
        "v2 frag int_vals ({}) must be <20% of v1 ({})",
        c2.frag.int_vals.len(),
        c1.frag.int_vals.len()
    );
    assert!(
        c2.frag.im_vals.len() * 5 < c1.frag.im_vals.len(),
        "v2 frag im_vals ({}) must be <20% of v1 ({})",
        c2.frag.im_vals.len(),
        c1.frag.im_vals.len()
    );
    assert!(
        c2.ms1.int_vals.len() * 5 < c1.ms1.int_vals.len(),
        "v2 ms1 int_vals ({}) must be <20% of v1 ({})",
        c2.ms1.int_vals.len(),
        c1.ms1.int_vals.len()
    );
    assert_eq!(c2.frag.int_vals.capacity(), c2.frag.int_vals.len());
    assert_eq!(c2.frag.im_vals.capacity(), c2.frag.im_vals.len());
    assert_eq!(c2.ms1.int_vals.capacity(), c2.ms1.int_vals.len());
    assert_eq!(c2.cids.capacity(), c2.cids.len());

    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let (mut f1b, mut f2b) = (TraceExpandBuf::default(), TraceExpandBuf::default());
    let (mut m1b, mut m2b) = (TraceExpandBuf::default(), TraceExpandBuf::default());
    assert_eq!(c1.cids, c2.cids);
    for ci in 0..c1.cids.len() {
        let r1 = c1.frag_rows(ci, &n1, &mut f1b);
        let r2 = c2.frag_rows(ci, &n2, &mut f2b);
        assert_eq!(r1.len(), r2.len());
        for (a, b) in r1.iter().zip(&r2) {
            assert_eq!(a.frag_name, b.frag_name);
            assert_eq!(bits(a.rt), bits(b.rt));
            assert_eq!(bits(a.inten), bits(b.inten));
            assert_eq!(bits(a.im), bits(b.im));
        }
        let s1 = c1.ms1_rows(ci, &n1, &mut m1b);
        let s2 = c2.ms1_rows(ci, &n2, &mut m2b);
        assert_eq!(s1.len(), s2.len());
        for (a, b) in s1.iter().zip(&s2) {
            assert_eq!(a.frag_name, b.frag_name);
            assert_eq!(bits(a.rt), bits(b.rt));
            assert_eq!(bits(a.inten), bits(b.inten));
            assert!(a.im.is_empty() && b.im.is_empty());
        }
    }

    let cfg = FeaturesConfig {
        set: FeatureSet::Extended,
        im_features: ImFeatures::On,
        ms1_precursor_features: true,
        emit_pin: true,
        ..Default::default()
    };
    let out1 = dir
        .join("features_v1.parquet")
        .to_string_lossy()
        .to_string();
    let pin1 = dir.join("features_v1.pin").to_string_lossy().to_string();
    let out2 = dir
        .join("features_v2.parquet")
        .to_string_lossy()
        .to_string();
    let pin2 = dir.join("features_v2.pin").to_string_lossy().to_string();
    run_hashed(FeaturesParams {
        psms: &psms,
        chromatograms: &v1,
        seed: None,
        out: &out1,
        out_pin: &pin1,
        cfg: &cfg,
        q1_tolerances: None,
    })
    .unwrap();
    run_hashed(FeaturesParams {
        psms: &psms,
        chromatograms: &v2,
        seed: None,
        out: &out2,
        out_pin: &pin2,
        cfg: &cfg,
        q1_tolerances: None,
    })
    .unwrap();
    assert_eq!(std::fs::read(&out1).unwrap(), std::fs::read(&out2).unwrap());
    assert_eq!(std::fs::read(&pin1).unwrap(), std::fs::read(&pin2).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn byte_budgeted_chunk_planning_caps_wide_traces_and_preserves_values() {
    use crate::chromatograms::{writer, Optional, Rows};
    let dir = std::env::temp_dir().join(format!(
        "mumdia_features_byte_budget_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Footer byte estimator scales with trace length and `want_im`.
    let write_v1 = |name: &str, trace_len: usize| -> String {
        let p = dir.join(name).to_string_lossy().to_string();
        let mut r = Rows::default();
        for c in 0..4u32 {
            r.cid.push(c);
            r.name.push("y3".to_string());
            r.frag_mz.push(400.0);
            r.frag_obs_mz.push(400.0);
            r.predicted_intensity.push(1.0);
            r.rt.push((0..trace_len).map(|i| 100.0 + i as f32).collect());
            r.intensity.push(vec![10.0; trace_len]);
            r.im.push(vec![0.9; trace_len]);
        }
        let mut w = writer(&p, 2, Layout::V1);
        w.write_cols(r.into_cols(
            Layout::V1,
            Optional {
                im: true,
                ..Optional::ALL
            },
        ))
        .unwrap();
        w.close().unwrap();
        p
    };
    let short_p = write_v1("short.parquet", 20);
    let wide_p = write_v1("wide.parquet", 200);
    let rg_short = chrom_row_group_bytes(&short_p, Layout::V1, false).unwrap();
    let rg_wide = chrom_row_group_bytes(&wide_p, Layout::V1, false).unwrap();
    let rg_wide_im = chrom_row_group_bytes(&wide_p, Layout::V1, true).unwrap();
    assert_eq!(rg_short.len(), 2);
    assert!(rg_wide[0].bytes_per_row > rg_short[0].bytes_per_row * 5);
    assert!(rg_wide_im[0].bytes_per_row > rg_wide[0].bytes_per_row);

    // 2. `plan_chunks_budgeted` splits on byte cap across row-group seams without cutting candidates.
    let rg = [
        RowGroupBytes {
            row_start: 0,
            rows: 3,
            bytes_per_row: 1000,
        },
        RowGroupBytes {
            row_start: 3,
            rows: 3,
            bytes_per_row: 2000,
        },
    ];
    let psm = [10u32, 20, 30];
    let chrom = [10u32, 10, 20, 20, 30, 30];
    let cs =
        plan_chunks_budgeted(&psm, &chrom, "c.parquet", usize::MAX, usize::MAX, 2500, &rg).unwrap();
    assert_eq!(cs.len(), 2);
    assert_eq!(
        (
            cs[0].psm_lo,
            cs[0].psm_hi,
            cs[0].chrom_rows,
            cs[0].est_bytes
        ),
        (0, 2, 4, 5000)
    );
    assert_eq!(
        (
            cs[1].psm_lo,
            cs[1].psm_hi,
            cs[1].chrom_rows,
            cs[1].est_bytes
        ),
        (2, 3, 2, 4000)
    );

    // 3. `run_with_chunk_budget` preserves every feature value bit-for-bit.
    let (psms, chrom_ext) = craft_extended_inputs(&dir, 20);
    let cfg = FeaturesConfig {
        set: FeatureSet::Extended,
        emit_pin: false,
        ..Default::default()
    };
    let out_unb = dir.join("unbounded.parquet").to_string_lossy().to_string();
    let out_cap = dir.join("capped.parquet").to_string_lossy().to_string();
    run_with_chunk_budget(
        FeaturesParams {
            psms: &psms,
            chromatograms: &chrom_ext,
            seed: None,
            out: &out_unb,
            out_pin: "",
            cfg: &cfg,
            q1_tolerances: None,
        },
        CHUNK_CHROM_ROWS,
        CHUNK_PSM_ROWS,
        usize::MAX,
    )
    .unwrap();
    run_with_chunk_budget(
        FeaturesParams {
            psms: &psms,
            chromatograms: &chrom_ext,
            seed: None,
            out: &out_cap,
            out_pin: "",
            cfg: &cfg,
            q1_tolerances: None,
        },
        CHUNK_CHROM_ROWS,
        CHUNK_PSM_ROWS,
        1,
    )
    .unwrap();
    let t_unb = mumdia_io::table::Table::read(&out_unb).unwrap();
    let t_cap = mumdia_io::table::Table::read(&out_cap).unwrap();
    assert_eq!(t_unb.column_names(), t_cap.column_names());
    for name in t_unb.column_names() {
        if let (Ok(a), Ok(b)) = (t_unb.f64(&name), t_cap.f64(&name)) {
            assert_eq!(
                a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "f64 column {name} moved under byte budget"
            );
        } else if let (Ok(a), Ok(b)) = (t_unb.f32(&name), t_cap.f32(&name)) {
            assert_eq!(
                a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "f32 column {name} moved under byte budget"
            );
        }
    }

    // 4. Pure budgeting helpers across ample RAM, tight cgroup RAM, multi-chain, and None.
    let gib = 1u64 << 30;
    let mib = 1usize << 20;
    assert_eq!(chunk_byte_budget_for(1, 2, Some(64 * gib)), 512 * mib);
    assert_eq!(chunk_byte_budget_for(4, 2, Some(64 * gib)), 128 * mib);
    assert_eq!(chunk_byte_budget_for(8, 2, Some(64 * gib)), 64 * mib);
    assert_eq!(
        chunk_byte_budget_for(1, 3, Some(512 * mib as u64)),
        32 * mib
    );
    assert_eq!(chunk_byte_budget_for(1, 2, None), 512 * mib);
    assert_eq!(chunk_byte_budget_for(4, 2, None), 128 * mib);

    assert_eq!(grow_loaders_addition(3, 2, Some(64 * gib)), 0);
    assert_eq!(grow_loaders_addition(5, 4, None), 0);
    assert_eq!(grow_loaders_addition(5, 4, Some(64 * gib)), 12);
    assert_eq!(grow_loaders_addition(5, 4, Some(6 * gib)), 0);

    assert_eq!(loaders_capped_by_memory(4, 1, 100 * mib, Some(gib)), 1);
    assert_eq!(loaders_capped_by_memory(4, 1, 100 * mib, Some(2 * gib)), 4);
    assert_eq!(loaders_capped_by_memory(4, 1, 100 * mib, None), 4);
    assert_eq!(loaders_capped_by_memory(4, 1, 0, Some(mib as u64)), 4);

    let _ = std::fs::remove_dir_all(&dir);
}

fn write_u32_table(path: &str, col: &str, vals: Vec<u32>) {
    let mut w = TableWriter::new(path);
    w.write_cols(vec![Col::U32(col.into(), vals)]).unwrap();
    w.close().unwrap();
}

#[test]
fn plan_chunks_streaming_matches_budgeted_and_handles_order_edge_cases() {
    let dir = std::env::temp_dir().join(format!(
        "mumdia_features_plan_stream_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = |name: &str| dir.join(name).to_string_lossy().to_string();

    // 1. Ascending IDs with zero-chrom candidate and byte cap.
    let psm_asc = [1u32, 1, 2, 3, 4, 4];
    let ch_asc = [1u32, 1, 1, 3, 4, 4];
    let ch_asc_p = path("ch_asc.parquet");
    write_u32_table(&ch_asc_p, "candidate_id", ch_asc.to_vec());
    let rg = [
        RowGroupBytes {
            row_start: 0,
            rows: 3,
            bytes_per_row: 1000,
        },
        RowGroupBytes {
            row_start: 3,
            rows: 3,
            bytes_per_row: 2000,
        },
    ];
    let tf = TableFile::open(&ch_asc_p)
        .unwrap()
        .with_offset_index()
        .unwrap();
    let (got, total) = plan_chunks_streaming(&psm_asc, &tf, &ch_asc_p, 10, 10, 2500, &rg).unwrap();
    let exp = plan_chunks_budgeted(&psm_asc, &ch_asc, &ch_asc_p, 10, 10, 2500, &rg).unwrap();
    assert_eq!(total, ch_asc.len());
    assert_eq!(got.len(), exp.len());
    for (a, b) in got.iter().zip(&exp) {
        assert_eq!(
            (a.psm_lo, a.psm_hi, a.chrom_rows, a.est_bytes),
            (b.psm_lo, b.psm_hi, b.chrom_rows, b.est_bytes)
        );
    }

    // 2. Candidate run straddling a 65,536-row batch boundary.
    let mut ch_straddle = vec![1u32; 65_530];
    ch_straddle.extend(std::iter::repeat_n(2u32, 12)); // 65,530..65,542 across 65,536 seam
    ch_straddle.extend(std::iter::repeat_n(3u32, 5));
    let psm_straddle = [1u32, 2, 3];
    let ch_str_p = path("ch_straddle.parquet");
    write_u32_table(&ch_str_p, "candidate_id", ch_straddle.clone());
    let tf_str = TableFile::open(&ch_str_p).unwrap();
    let (cs_str, tot_str) = plan_chunks_streaming(
        &psm_straddle,
        &tf_str,
        &ch_str_p,
        1,
        usize::MAX,
        usize::MAX,
        &[],
    )
    .unwrap();
    assert_eq!(tot_str, 65_547);
    assert_eq!(cs_str.len(), 3);
    assert_eq!(cs_str[0].chrom_rows, 65_530);
    assert_eq!(cs_str[1].chrom_rows, 12);
    assert_eq!(cs_str[2].chrom_rows, 5);

    // 3. Empty PSM and empty chrom tables.
    let ch_empty_p = path("ch_empty.parquet");
    write_u32_table(&ch_empty_p, "candidate_id", Vec::new());
    let tf_empty = TableFile::open(&ch_empty_p).unwrap();
    let (cs_e, tot_e) =
        plan_chunks_streaming(&[], &tf_empty, &ch_empty_p, 10, 10, usize::MAX, &[]).unwrap();
    assert_eq!(tot_e, 0);
    assert_eq!(cs_e.len(), 1);
    assert_eq!(
        (cs_e[0].psm_lo, cs_e[0].psm_hi, cs_e[0].chrom_rows),
        (0, 0, 0)
    );

    // 4. Valid descending contiguous order exercising seen-set backfill.
    let psm_desc = [5u32, 3, 1];
    let ch_desc = [5u32, 5, 3, 1, 1, 1];
    let ch_desc_p = path("ch_desc.parquet");
    write_u32_table(&ch_desc_p, "candidate_id", ch_desc.to_vec());
    let tf_desc = TableFile::open(&ch_desc_p).unwrap();
    let (cs_d, tot_d) =
        plan_chunks_streaming(&psm_desc, &tf_desc, &ch_desc_p, 10, 10, usize::MAX, &[]).unwrap();
    assert_eq!(tot_d, 6);
    assert_eq!(cs_d.len(), 1);
    assert_eq!(cs_d[0].chrom_rows, 6);

    // 5. Error messages match verbatim.
    let err_psm =
        plan_chunks_streaming(&[1, 2, 1], &tf_empty, &ch_empty_p, 10, 10, usize::MAX, &[])
            .unwrap_err();
    assert!(
        err_psm
            .to_string()
            .contains("psms_extracted.parquet: candidate 1 appears in more than one run"),
        "{err_psm}"
    );
    let ch_dup_p = path("ch_dup.parquet");
    write_u32_table(&ch_dup_p, "candidate_id", vec![1, 2, 1]);
    let tf_dup = TableFile::open(&ch_dup_p).unwrap();
    let err_ch =
        plan_chunks_streaming(&[1, 2], &tf_dup, &ch_dup_p, 10, 10, usize::MAX, &[]).unwrap_err();
    assert!(
        err_ch
            .to_string()
            .contains("candidate 1 appears in more than one run"),
        "{err_ch}"
    );
    let ch_sub_p = path("ch_sub.parquet");
    write_u32_table(&ch_sub_p, "candidate_id", vec![1, 9]);
    let tf_sub = TableFile::open(&ch_sub_p).unwrap();
    let err_sub =
        plan_chunks_streaming(&[1, 2], &tf_sub, &ch_sub_p, 10, 10, usize::MAX, &[]).unwrap_err();
    assert!(
        err_sub
            .to_string()
            .contains("not in psms_extracted.parquet in table order"),
        "{err_sub}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn streaming_prepass_matches_whole_run_for_gradient_wglobal_and_charge_corroboration() {
    let dir = std::env::temp_dir().join(format!("mumdia_features_prepass_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let write_psms =
        |name: &str, apex_rt_opt: bool, with_rt_win: bool, charges: Vec<i32>| -> String {
            let p = dir.join(name).to_string_lossy().to_string();
            let n = charges.len();
            let mut cols = vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::Str(
                    "peptidoform".into(),
                    (0..n)
                        .map(|i| ["AAA", "BBB", "AAA", "CCC"][i % 4].to_string())
                        .collect(),
                ),
                Col::I32("charge".into(), charges),
                Col::F32(
                    "apex_intensity".into(),
                    (0..n).map(|i| (i as f32 + 1.0) * 10.0).collect(),
                ),
            ];
            if apex_rt_opt {
                // RG 0 all-null forces `stats_ok == false` fallback scan in `run_prepass`.
                cols.push(Col::OptF64(
                    "apex_rt".into(),
                    (0..n)
                        .map(|i| if i < 2 { None } else { Some(42.5 + i as f64) })
                        .collect(),
                ));
            } else {
                cols.push(Col::F64(
                    "apex_rt".into(),
                    (0..n).map(|i| 10.0 + i as f64 * 5.0).collect(),
                ));
            }
            if with_rt_win {
                cols.push(Col::F64("rt_pred_cal".into(), vec![10.0; n]));
                cols.push(Col::F64(
                    "rt_lo".into(),
                    (0..n).map(|i| [f64::NAN, 12.0, 7.0, 5.0][i % 4]).collect(),
                ));
                cols.push(Col::F64(
                    "rt_hi".into(),
                    (0..n).map(|i| [15.0, 15.0, 14.0, 12.0][i % 4]).collect(),
                ));
            }
            let mut w = TableWriter::new(&p).with_row_group_rows(2);
            w.write_cols(cols).unwrap();
            w.close().unwrap();
            p
        };

    // Fast path: RG stats present, charges in 0..32, RT windows present.
    let z_fast = vec![2, 3, 2, 31];
    let p_fast = write_psms("fast.parquet", false, true, z_fast.clone());
    let tf_fast = TableFile::open(&p_fast).unwrap();
    let pre_fast = run_prepass(&tf_fast, &p_fast, true, true).unwrap();
    assert_eq!(pre_fast.gradient.to_bits(), 25.0f64.to_bits());
    assert_eq!(pre_fast.w_global.to_bits(), 2.0f64.to_bits());
    let exp_fast = charge_states_by_set(&pre_fast.pform_id, 3, &z_fast);
    for (r, &pf) in pre_fast.pform_id.iter().enumerate() {
        assert_eq!(
            pre_fast.pf_charge_count.get(pf as usize) as f64,
            exp_fast[r]
        );
    }
    assert!(matches!(pre_fast.pf_charge_count, PfChargeCount::U16(_)));

    // Minimal/Rich skips cross-charge pre-pass.
    let pre_min = run_prepass(&tf_fast, &p_fast, false, false).unwrap();
    assert!(pre_min.pform_id.is_empty());
    assert!(pre_min.pf_int.is_empty());
    assert!(matches!(pre_min.pf_charge_count, PfChargeCount::Empty));
    assert!(pre_min.w_global.is_nan());

    // Fallback path: RG 0 all-null apex_rt + charges outside 0..32 (-1 and 35).
    let z_fb = vec![2, 35, -1, 4];
    let p_fb = write_psms("fb.parquet", true, false, z_fb.clone());
    let tf_fb = TableFile::open(&p_fb).unwrap();
    let pre_fb = run_prepass(&tf_fb, &p_fb, false, true).unwrap();
    assert_eq!(pre_fb.gradient.to_bits(), 45.5f64.to_bits());
    assert!(pre_fb.w_global.is_nan());
    assert!(matches!(pre_fb.pf_charge_count, PfChargeCount::U32(_)));
    let exp_fb = charge_states_by_set(&pre_fb.pform_id, 3, &z_fb);
    for (r, &pf) in pre_fb.pform_id.iter().enumerate() {
        assert_eq!(pre_fb.pf_charge_count.get(pf as usize) as f64, exp_fb[r]);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nan_sentinel_preserves_ms1_and_im_nullable_features() {
    let dir = std::env::temp_dir().join(format!(
        "mumdia_features_nan_sentinel_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let full_p = dir.join("full.parquet").to_string_lossy().to_string();
    let min_p = dir.join("min.parquet").to_string_lossy().to_string();
    let n = 3usize;
    let base_cols = |n: usize| -> Vec<Col> {
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::F64("apex_rt".into(), vec![10.0; n]),
            Col::F32("apex_intensity".into(), vec![100.0; n]),
            Col::I32("n_matched_fragments".into(), vec![4; n]),
            Col::I32("coelution_run".into(), vec![2; n]),
            Col::F64("rt_pred_cal".into(), vec![9.5; n]),
            Col::I32("charge".into(), vec![2; n]),
            Col::U32("base_peptide_id".into(), vec![0; n]),
            Col::F64("precursor_mz".into(), vec![500.0; n]),
            Col::Str("label".into(), vec!["target".into(); n]),
            Col::Str("peptidoform".into(), vec!["PEPTIDE".into(); n]),
            Col::Str("protein".into(), vec!["P1;P2".into(); n]),
        ]
    };

    let mut cols_full = base_cols(n);
    for (idx, name) in [
        "ms1_isom1",
        "ms1_mono",
        "ms1_iso1",
        "ms1_iso2",
        "ms1_mono_ppm",
        "apex_im",
        "apex_im_mad",
        "ms1_apex_im",
        "im_pred_cal",
    ]
    .iter()
    .enumerate()
    {
        cols_full.push(Col::OptF64(
            (*name).into(),
            vec![None, Some(0.0), Some(1.5 + idx as f64)],
        ));
    }
    let mut w = TableWriter::new(&full_p);
    w.write_cols(cols_full).unwrap();
    w.close().unwrap();

    let mut w = TableWriter::new(&min_p);
    w.write_cols(base_cols(n)).unwrap();
    w.close().unwrap();

    let cfg = FeaturesConfig {
        set: FeatureSet::Extended,
        ms1_mass_error: true,
        im_features: ImFeatures::On,
        ..Default::default()
    };
    let tf_full = TableFile::open(&full_p).unwrap();
    let sc_full = PsmSchema::inspect(&tf_full, &full_p, &cfg, true, true, None).unwrap();
    let cp_full = read_chunk_psms(&tf_full, &full_p, &sc_full, 0, n).unwrap();
    for (idx, col) in [
        &cp_full.ms1_m1,
        &cp_full.ms1_mono,
        &cp_full.ms1_i1,
        &cp_full.ms1_i2,
        &cp_full.ms1_mono_ppm,
        &cp_full.apex_im,
        &cp_full.apex_im_mad,
        &cp_full.ms1_apex_im,
        &cp_full.im_cal,
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(opt_nan_at(col, 0), None);
        assert_eq!(opt_nan_at(col, 1), Some(0.0));
        assert_eq!(opt_nan_at(col, 2), Some(1.5 + idx as f64));
    }

    let tf_min = TableFile::open(&min_p).unwrap();
    let sc_min = PsmSchema::inspect(&tf_min, &min_p, &cfg, true, true, None).unwrap();
    let cp_min = read_chunk_psms(&tf_min, &min_p, &sc_min, 0, n).unwrap();
    assert!(cp_min.peak_rank.is_none());
    assert!(cp_min.deconv_expl.is_none());
    assert!(cp_min.contested.is_none());
    assert!(cp_min.n_pred.is_none());
    assert!(cp_min.win_lo.is_none());
    assert!(cp_min.ms1_mono.is_none());
    assert!(cp_min.ms1_mono_ppm.is_none());
    assert!(cp_min.apex_im.is_none());
    assert_eq!(opt_i32_or(&cp_min.peak_rank, 0, 0), 0);
    assert_eq!(opt_i32_or(&cp_min.n_pred, 0, 6), 6);
    assert_eq!(opt_f64_or(&cp_min.contested, 0, 0.0), 0.0);
    assert!(opt_f64_or(&cp_min.win_lo, 0, f64::NAN).is_nan());
    assert_eq!(opt_nan_at(&cp_min.ms1_mono, 0), None);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn value_matrix_typed_and_fused_assembly_byte_identity() {
    let cols = active_features(FeatureSet::Extended, false);
    let wide: Vec<bool> = cols.iter().map(|n| writes_as_f64(n)).collect();
    let m = ValueMatrix::new_typed(&wide, 16);
    let mut exp_bytes = 0usize;
    for (c, name) in cols.iter().enumerate() {
        let is_f64 = feature_stored_as_f64(name);
        match &m.cols[c] {
            ValueCol::F64(_) => {
                assert!(is_f64, "{name} unexpectedly F64");
                exp_bytes += 16 * std::mem::size_of::<f64>();
            }
            ValueCol::F32(_) => {
                assert!(!is_f64, "{name} unexpectedly F32");
                exp_bytes += 16 * std::mem::size_of::<f32>();
            }
        }
    }
    assert_eq!(m.payload_bytes(), exp_bytes);

    let dir = std::env::temp_dir().join(format!("mumdia_features_fused_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for rows in [1u32, 63, 64, 65] {
        let (psms, chrom) = craft_extended_inputs(&dir, rows);
        for set in [FeatureSet::Minimal, FeatureSet::Rich, FeatureSet::Extended] {
            let tag = format!("{set:?}_{rows}");
            let out_v1 = dir
                .join(format!("{tag}_v1.parquet"))
                .to_string_lossy()
                .to_string();
            let pin_v1 = dir
                .join(format!("{tag}_v1.pin"))
                .to_string_lossy()
                .to_string();
            let out_v2 = dir
                .join(format!("{tag}_v2.parquet"))
                .to_string_lossy()
                .to_string();
            let cfg_v1 = FeaturesConfig {
                set,
                emit_pin: true,
                ..Default::default()
            };
            let cfg_v2 = FeaturesConfig {
                set,
                emit_pin: false,
                ..Default::default()
            };
            with_v1_layout(|| {
                run_with_chunk_rows(
                    FeaturesParams {
                        psms: &psms,
                        chromatograms: &chrom,
                        seed: None,
                        out: &out_v1,
                        out_pin: &pin_v1,
                        cfg: &cfg_v1,
                        q1_tolerances: None,
                    },
                    CHUNK_CHROM_ROWS,
                )
                .unwrap();
            });
            run_with_chunk_rows(
                FeaturesParams {
                    psms: &psms,
                    chromatograms: &chrom,
                    seed: None,
                    out: &out_v2,
                    out_pin: "",
                    cfg: &cfg_v2,
                    q1_tolerances: None,
                },
                CHUNK_CHROM_ROWS,
            )
            .unwrap();
            assert_eq!(
                features_digest(&out_v2),
                features_digest_as_v2(&out_v1),
                "fused typed mismatch for {tag}"
            );
        }
    }

    // Zero-row input exercises empty chunk / empty ValueMatrix cleanly.
    let psms0 = dir.join("psms0.parquet").to_string_lossy().to_string();
    let chrom0 = dir.join("chrom0.parquet").to_string_lossy().to_string();
    let out0 = dir.join("out0.parquet").to_string_lossy().to_string();
    let mut wp = TableWriter::new(&psms0);
    wp.write_cols(vec![
        Col::U32("candidate_id".into(), Vec::new()),
        Col::F64("apex_rt".into(), Vec::new()),
        Col::F32("apex_intensity".into(), Vec::new()),
        Col::I32("n_matched_fragments".into(), Vec::new()),
        Col::I32("coelution_run".into(), Vec::new()),
        Col::F64("rt_pred_cal".into(), Vec::new()),
        Col::I32("charge".into(), Vec::new()),
        Col::U32("base_peptide_id".into(), Vec::new()),
        Col::F64("precursor_mz".into(), Vec::new()),
        Col::Str("label".into(), Vec::new()),
        Col::Str("peptidoform".into(), Vec::new()),
        Col::Str("protein".into(), Vec::new()),
    ])
    .unwrap();
    wp.close().unwrap();
    let mut wc = crate::chromatograms::writer(&chrom0, 16, Layout::V1);
    wc.write_cols(
        crate::chromatograms::Rows::default()
            .into_cols(Layout::V1, crate::chromatograms::Optional::ALL),
    )
    .unwrap();
    wc.close().unwrap();
    let rows0 = run_with_chunk_rows(
        FeaturesParams {
            psms: &psms0,
            chromatograms: &chrom0,
            seed: None,
            out: &out0,
            out_pin: "",
            cfg: &FeaturesConfig {
                set: FeatureSet::Extended,
                emit_pin: false,
                ..Default::default()
            },
            q1_tolerances: None,
        },
        CHUNK_CHROM_ROWS,
    )
    .unwrap();
    assert_eq!(rows0, 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pair_stats_upper_triangular_xcorr_and_im_peak_without_im_full() {
    for k in 0..=30usize {
        let total = k * k.saturating_sub(1) / 2;
        let mut seen = vec![false; total];
        for a in 0..k {
            for b in (a + 1)..k {
                let idx = tri_idx(a, b, k);
                assert!(idx < total, "k={k} a={a} b={b} idx={idx} >= {total}");
                assert!(!seen[idx], "duplicate idx={idx} for k={k}");
                seen[idx] = true;
            }
        }
        assert!(seen.into_iter().all(|x| x), "missing slot for k={k}");
    }

    // Reference `im_full` transcription for both shared and non-shared axes.
    let ref_im_peak =
        |rows: &[ChromRow], axis_full: &[f32], lo: usize, hi: usize| -> Vec<Vec<f64>> {
            rows.iter()
                .map(|r| {
                    let map: HashMap<u32, f32> = if r.im.len() == r.rt.len() {
                        r.rt.iter()
                            .zip(r.im.iter())
                            .map(|(&t, &v)| (t.to_bits(), v))
                            .collect()
                    } else {
                        HashMap::new()
                    };
                    axis_full[lo..=hi]
                        .iter()
                        .map(|t| *map.get(&t.to_bits()).unwrap_or(&0.0) as f64)
                        .collect()
                })
                .collect()
        };
    let check_case = |rows: &[ChromRow], want_shared: bool| {
        let al = align_traces(rows);
        assert_eq!(al.shared_axis, want_shared);
        let (lo, hi) = (1usize, al.axis_full.len() - 2);
        let mut ev = empty_evidence();
        let mut pool = Vec::new();
        let mut amap = HashMap::new();
        let mut mmap = HashMap::new();
        fill_evidence_derived(
            &mut ev,
            rows,
            &al.axis_full,
            al.shared_axis,
            lo,
            hi,
            &[],
            al.axis_full[lo] as f64,
            &mut pool,
            &mut amap,
            &mut mmap,
        );
        let exp = ref_im_peak(rows, &al.axis_full, lo, hi);
        assert_eq!(ev.im_traces.len(), exp.len());
        for (i, (a, b)) in ev.im_traces.iter().zip(&exp).enumerate() {
            assert_eq!(
                a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "im trace {i} mismatch (shared={want_shared})"
            );
        }
    };

    let ax_s = [100.0f32, 101.0, 102.0, 103.0, 104.0];
    let i0 = [1.0f32, 2.0, 5.0, 2.0, 1.0];
    let m0 = [0.90f32, 0.91, 0.92, 0.91, 0.90];
    let m_bad = [0.80f32, 0.81];
    check_case(
        &[
            ChromRow {
                frag_name: "y3",
                frag_mz: 300.0,
                frag_obs_mz: 300.0,
                pred_int: 1.0,
                rt: &ax_s,
                inten: &i0,
                im: &m0,
            },
            ChromRow {
                frag_name: "b2",
                frag_mz: 200.0,
                frag_obs_mz: 200.0,
                pred_int: 0.5,
                rt: &ax_s,
                inten: &i0,
                im: &m_bad, // mismatched len -> zeros
            },
        ],
        true,
    );

    let ax_u0 = [102.0f32, 100.0, 102.0, 104.0];
    let i_u0 = [1.0f32, 2.0, 3.0, 4.0];
    let m_u0 = [0.91f32, 0.92, 0.93, 0.94]; // repeated RT keeps last (0.93)
    let ax_u1 = [101.0f32, 103.0];
    let i_u1 = [5.0f32, 6.0];
    check_case(
        &[
            ChromRow {
                frag_name: "y3",
                frag_mz: 300.0,
                frag_obs_mz: 300.0,
                pred_int: 1.0,
                rt: &ax_u0,
                inten: &i_u0,
                im: &m_u0,
            },
            ChromRow {
                frag_name: "y4",
                frag_mz: 400.0,
                frag_obs_mz: 400.0,
                pred_int: 0.5,
                rt: &ax_u1,
                inten: &i_u1,
                im: &m_bad[..1], // mismatched len -> zeros
            },
        ],
        false,
    );
}

#[test]
fn chrom_stream_persistent_and_prefetch_join_and_decode_cap() {
    let (dir, psms, chrom) = fault_fixture("persist_prefetch");
    let out1 = dir.join("l1.parquet").to_string_lossy().to_string();
    let pin1 = dir.join("l1.pin").to_string_lossy().to_string();
    let out2 = dir.join("l2.parquet").to_string_lossy().to_string();
    let pin2 = dir.join("l2.pin").to_string_lossy().to_string();
    let cfg = FeaturesConfig {
        set: FeatureSet::Extended,
        emit_pin: true,
        ..Default::default()
    };
    for (loaders, out, pin) in [(1usize, &out1, &pin1), (2usize, &out2, &pin2)] {
        run_chunked(
            FeaturesParams {
                psms: &psms,
                chromatograms: &chrom,
                seed: None,
                out,
                out_pin: pin,
                cfg: &cfg,
                q1_tolerances: None,
            },
            100,
            usize::MAX,
            PinFinish::Normal,
            LoaderSource::Exact {
                loaders,
                fault: None,
            },
        )
        .unwrap();
    }
    assert_eq!(features_digest(&out1), features_digest(&out2));
    assert_eq!(std::fs::read(&pin1).unwrap(), std::fs::read(&pin2).unwrap());

    // Early drop of `Batches::Prefetch` after 1 batch joins cleanly without hanging.
    let ch = TableFile::open(&chrom)
        .unwrap()
        .with_offset_index()
        .unwrap();
    let mut stream = ChromStream::open_opts(&ch, false, true, Some(1)).unwrap();
    let first = stream.next_batch().unwrap();
    assert!(first.is_some());
    drop(stream);

    // Zero-row chunk between non-empty chunks on persistent single loader.
    let (first_rows, rows_plan) = kernel_chunk_plan(&psms, &chrom, 100, usize::MAX);
    let mut first_with_gap = vec![first_rows[0]];
    let mut rows_with_gap = vec![rows_plan[0]];
    first_with_gap.push(first_rows[1]);
    rows_with_gap.push(0);
    first_with_gap.extend_from_slice(&first_rows[1..]);
    rows_with_gap.extend_from_slice(&rows_plan[1..]);
    let loader = ChunkLoader::new(&ch, &first_with_gap, &rows_with_gap, 1, false)
        .with_prefetch(true)
        .with_decode_threads(Some(1));
    let timers = PassTimers::default();
    let got_gap = std::thread::scope(|sc| {
        let _rel = loader.release_on_drop();
        sc.spawn(|| loader.run(&timers));
        let mut out = Vec::new();
        for j in 0..rows_with_gap.len() {
            out.push(loader.take(j).unwrap().unwrap());
        }
        out
    });
    assert!(got_gap[1].0.cids.is_empty());
    let (ref_c, ref_n) = load_chunk(&ch, first_rows[1], rows_plan[1], false).unwrap();
    assert_eq!(
        chunk_content(&got_gap[2].0, &got_gap[2].1),
        chunk_content(&ref_c, &ref_n)
    );
}

#[test]
fn extended_values_into_matches_wrapper_and_truncates_cleanly() {
    let axis: Vec<f32> = (0..7).map(|k| 100.0 + k as f32).collect();
    let traces: Vec<Vec<f32>> = vec![
        vec![1.0, 3.0, 9.0, 20.0, 8.0, 2.0, 0.5],
        vec![0.5, 2.0, 7.0, 15.0, 6.0, 1.0, 0.25],
        vec![0.0, 1.0, 2.0, 4.0, 2.0, 0.5, 0.0],
    ];
    let rows: Vec<ChromRow> = (0..3)
        .map(|i| ChromRow {
            frag_name: ["y3", "y4", "b2"][i],
            frag_mz: 300.0 + i as f64,
            frag_obs_mz: 300.0 + i as f64,
            pred_int: [0.8f32, 0.6, 0.5][i],
            rt: &axis,
            inten: &traces[i],
            im: &[],
        })
        .collect();
    let rich = build_evidence(&rows, align_traces(&rows), &[], 103.0, 0.5, 1);
    let empty = empty_evidence();
    let exp_rich = extended_values(&rich, false);
    let exp_empty = extended_values(&empty, false);
    let mut fam = FamilyScratch::default();
    let mut fam_out = vec![0.0; max_family_len(false)];
    let mut buf = vec![0.0; exp_rich.len()];

    // Rich -> empty -> rich on the same scratch proves zero stale leakage.
    extended_values_into(&rich, false, &mut fam, &mut fam_out, &mut buf);
    assert_eq!(
        buf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        exp_rich.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    extended_values_into(&empty, false, &mut fam, &mut fam_out, &mut buf);
    assert_eq!(
        buf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        exp_empty.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    extended_values_into(&rich, false, &mut fam, &mut fam_out, &mut buf);
    assert_eq!(
        buf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        exp_rich.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Truncating destination stops cleanly at `short.len()`.
    let mut short = vec![0.0; 17];
    extended_values_into(&rich, false, &mut fam, &mut fam_out, &mut short);
    assert_eq!(
        short.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        exp_rich[..17]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );

    // `angle_from_cos(cosine(a, b))` is bit-identical to `stats::spectral_angle(a, b)`.
    for (a, b) in [
        (vec![0.0, 0.0], vec![1.0, 2.0]),
        (vec![1.0, 0.0], vec![0.0, 1.0]),
        (vec![1.0, 2.0, 3.0], vec![1.0, 2.0, 3.0]),
        (vec![1e-12, 1.0, 3.0], vec![1e-12, 1.0, 3.0]),
    ] {
        assert_eq!(
            angle_from_cos(cosine(&a, &b)).to_bits(),
            crate::stats::spectral_angle(&a, &b).to_bits()
        );
    }
    assert_eq!(
        angle_from_cos(1.0 + 1e-15).to_bits(),
        angle_from_cos(1.0).to_bits()
    );
    assert_eq!(
        angle_from_cos(-1.0 - 1e-15).to_bits(),
        angle_from_cos(-1.0).to_bits()
    );
}
