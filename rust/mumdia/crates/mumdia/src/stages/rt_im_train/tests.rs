use super::*;
use mumdia_io::table::write_table;

/// Anchors on a known per-charge CCS map with a +/-0.004 1/K0 jitter.
fn im_anchors(n: u32) -> Vec<ImAnchor> {
    use mumdia_core::constants::{ccs_to_im, im_to_ccs};
    (0..n)
        .map(|i| {
            let z = if i % 3 == 0 { 3 } else { 2 };
            let mz = 400.0 + (i as f64) * 0.9;
            let pred = 0.7 + (i as f64) * 0.0008;
            let (a, b) = if z == 2 { (10.0, 1.02) } else { (-5.0, 0.98) };
            let jitter = if i % 2 == 0 { 0.004 } else { -0.004 };
            ImAnchor {
                cid: i,
                base_peptide_id: i,
                charge: z,
                mz,
                pred_im: pred,
                obs_im: ccs_to_im(a + b * im_to_ccs(pred, mz, z), mz, z) + jitter,
            }
        })
        .collect()
}

/// True residuals uniform on [0, 0.05) mixed with false targets and an equal number of
/// decoys uniform on [0, 0.3): the decoy-corrected 95th percentile is the true one
/// (0.0475), where the targets' plain percentile is far wider; too few true hits is None.
#[test]
fn the_decoy_corrected_quantile_is_the_true_hits_quantile() {
    let true_hits: Vec<f64> = (0..2000)
        .map(|i| 0.05 * (i as f64 + 0.5) / 2000.0)
        .collect();
    let false_hits: Vec<f64> = (0..1000).map(|i| 0.3 * (i as f64 + 0.5) / 1000.0).collect();
    let mut t: Vec<f64> = true_hits.iter().chain(&false_hits).copied().collect();
    let mut d = false_hits.clone();
    let est = decoy_corrected_quantile(&mut t, &mut d, 0.95, 100).unwrap();
    assert!((est - 0.0475).abs() < 0.001, "{est}");
    let mut plain = true_hits
        .iter()
        .chain(&false_hits)
        .copied()
        .collect::<Vec<_>>();
    plain.sort_by(f64::total_cmp);
    assert!(plain[(0.95 * plain.len() as f64) as usize] > 0.2);
    let (mut t2, mut d2) = (vec![0.01; 150], vec![0.2; 100]);
    assert!(decoy_corrected_quantile(&mut t2, &mut d2, 0.95, 100).is_none());
}

/// The second pass's 1/K0 half-window: the fitted alignment width and the fragment
/// half-width in quadrature, never above the first pass's width unless the fit is, and
/// never below the fit.
#[test]
fn the_second_pass_window_adds_the_fragment_width_in_quadrature() {
    let f = FRAG_IM_HALF_WIDTH;
    // A consensus alignment of 0.009 under a first pass of 0.034: about 0.023.
    let w = fragment_width_w_im(0.009, 0.034);
    assert_eq!(w, 0.009f64.hypot(f));
    assert!(w > f && w < 0.034, "{w}");
    // A perfect alignment still leaves the fragments their half-width.
    assert_eq!(fragment_width_w_im(0.0, 0.034), f);
    // The first pass caps it: a wide first-pass window no longer sets the second.
    assert_eq!(fragment_width_w_im(0.009, 0.07), w);
    assert_eq!(fragment_width_w_im(0.009, 0.015), 0.015);
    // A fit wider than the first pass is kept: the rule never narrows a fitted width.
    assert_eq!(fragment_width_w_im(0.05, 0.034), 0.05);
    assert_eq!(fragment_width_w_im(0.03, 0.034), 0.034);
}

/// The 1/K0 map is fitted robustly: false anchors, as a relaxed anchor cut admits them,
/// do not tilt it, and clean or scarce anchors give the least-squares line.
#[test]
fn the_robust_line_ignores_false_anchors_and_is_least_squares_without_them() {
    // y = 3 + 2x with a +/-0.05 jitter; one point in twenty (5%, the relaxed q cut) is a
    // false match far above the line, all at high x, so they tilt a least-squares fit.
    let n = 400;
    let x: Vec<f64> = (0..n).map(|i| 300.0 + i as f64).collect();
    let clean: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, x)| 3.0 + 2.0 * x + if i % 2 == 0 { 0.05 } else { -0.05 })
        .collect();
    let mut dirty = clean.clone();
    for i in (n / 2..n).filter(|i| i % 10 == 3) {
        dirty[i] += 150.0;
    }
    let (b_ols, _) = linear_fit(&x, &dirty);
    let (b, a) = robust_line(&x, &dirty);
    assert!(
        (b_ols - 2.0).abs() > 0.02,
        "least squares is tilted: {b_ols}"
    );
    assert!((b - 2.0).abs() < 1e-3 && (a - 3.0).abs() < 0.5, "{a} {b}");
    // The same line as on the clean points, which is the least-squares one there.
    let (b_clean, a_clean) = robust_line(&x, &clean);
    let (b_ls, a_ls) = linear_fit(&x, &clean);
    assert!((b_clean - b_ls).abs() < 1e-6 && (a_clean - a_ls).abs() < 1e-3);
    assert!((b - b_clean).abs() < 1e-4, "{b} {b_clean}");
    // Deterministic, bit for bit.
    assert_eq!(robust_line(&x, &dirty), (b, a));
    // Below the minimum it is least squares exactly; with every point on the line it is
    // that line.
    let few = ROBUST_LINE_MIN_POINTS - 1;
    assert_eq!(
        robust_line(&x[..few], &dirty[..few]),
        linear_fit(&x[..few], &dirty[..few])
    );
    let exact: Vec<f64> = x.iter().map(|x| 3.0 + 2.0 * x).collect();
    let (b_exact, a_exact) = robust_line(&x, &exact);
    assert!((b_exact - 2.0).abs() < 1e-9 && (a_exact - 3.0).abs() < 1e-6);
    // Degenerate inputs fall back as least squares does.
    assert_eq!(robust_line(&[], &[]), linear_fit(&[], &[]));
    let flat = vec![5.0; 30];
    assert_eq!(
        robust_line(&flat, &clean[..30]),
        linear_fit(&flat, &clean[..30])
    );
}

#[test]
fn im_calibration_recovers_a_per_charge_ccs_map_and_sizes_w_im_held_out() {
    let anchors = im_anchors(600);
    let cfg = RtImTrainConfig::default();
    let cal = fit_im(&anchors, &cfg).expect("600 anchors calibrate");
    assert_eq!(cal.sizing, "holdout");
    assert_eq!(cal.n_holdout, 300, "ids 0..300 satisfy id % 1000 < 300");
    assert_eq!(cal.n_train, 600);
    let (a2, b2, n2) = cal.coefs.1[&2];
    assert!(
        (b2 - 1.02).abs() < 0.01 && (a2 - 10.0).abs() < 5.0,
        "{a2} {b2}"
    );
    assert_eq!(n2, 400);
    let (_, b3, _) = cal.coefs.1[&3];
    assert!((b3 - 0.98).abs() < 0.01, "{b3}");
    // The residuals are the jitter, so the held-out p95 is about 0.004.
    let p = cal.holdout_p_im.unwrap();
    assert!((p - 0.004).abs() < 0.001, "{p}");
    assert_eq!(
        cal.w_im,
        (p * cfg.im_window_multiplier).max(cfg.im_window_min)
    );
    // A charge below `im_min_anchors_per_charge` takes the global fit.
    let sparse = RtImTrainConfig {
        im_min_anchors_per_charge: 300,
        ..RtImTrainConfig::default()
    };
    let cal3 = fit_im(&anchors, &sparse).unwrap();
    assert!(cal3.coefs.1.contains_key(&2) && !cal3.coefs.1.contains_key(&3));
    // Every anchor on the training side of the split: sized in-sample, and said so.
    let mut none_held = anchors.clone();
    for a in none_held.iter_mut() {
        a.base_peptide_id += 300;
    }
    let fb = fit_im(&none_held[..600], &cfg).unwrap();
    assert_eq!(fb.sizing, "holdout_fallback_in_sample");
    assert_eq!((fb.n_holdout, fb.holdout_p_im), (0, None));
    // Too few anchors: no calibration rather than a window from a handful of points.
    assert!(fit_im(&anchors[..10], &cfg).is_none());
}

/// A library with `predicted_im` and a seed with `observed_im`: the streamed windows carry
/// the fit's IM calibration applied to every row (null where the row has no 1/K0), and
/// `cal.json` records it. The same inputs without ion mobility write null IM columns and a
/// `cal.json` without IM keys. A seed with 1/K0 against a library without it records that
/// there is no calibration. The IM anchors follow the anchor cut the RT anchors use.
#[test]
fn im_windows_are_the_calibration_applied_to_every_row() {
    use mumdia_core::constants::{ccs_to_im, im_to_ccs};
    let n = 600usize;
    let z: Vec<i32> = (0..n).map(|i| if i % 3 == 0 { 3 } else { 2 }).collect();
    let mz: Vec<f64> = (0..n).map(|i| 400.0 + i as f64 * 0.9).collect();
    let pred: Vec<Option<f64>> = (0..n)
        .map(|i| (i % 50 != 7).then_some(0.7 + i as f64 * 0.0008))
        .collect();
    let obs: Vec<Option<f64>> = (0..n)
        .map(|i| {
            let p = pred[i]?;
            let (a, b) = if z[i] == 2 {
                (10.0, 1.02)
            } else {
                (-5.0, 0.98)
            };
            let jitter = if i % 2 == 0 { 0.004 } else { -0.004 };
            Some(ccs_to_im(a + b * im_to_ccs(p, mz[i], z[i]), mz[i], z[i]) + jitter)
        })
        .collect();
    // Every tenth row is confident only at the relaxed cut.
    let q: Vec<f64> = (0..n)
        .map(|i| if i % 10 == 1 { 0.03 } else { 0.001 })
        .collect();
    let irt: Vec<f32> = (0..n).map(|i| i as f32 * 0.1).collect();
    let cfg = RtImTrainConfig::default();
    let stage_with = |tag: &str,
                      lib_im: bool,
                      seed_im: bool,
                      cfg: &RtImTrainConfig,
                      floor: Option<ImWindowFloor>| {
        let prec = scratch(&format!("im_prec_{tag}.parquet"));
        let seed = scratch(&format!("im_seed_{tag}.parquet"));
        let mut lib_cols = vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::F32("predicted_irt".into(), irt.clone()),
            Col::F64("precursor_mz".into(), mz.clone()),
            Col::I32("charge".into(), z.clone()),
        ];
        let mut seed_cols = vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::U32("base_peptide_id".into(), (0..n as u32).collect()),
            Col::F64("spectrum_q".into(), q.clone()),
            Col::F64("score".into(), (0..n).map(|i| 1.0 + i as f64).collect()),
            Col::F64(
                "observed_rt".into(),
                irt.iter().map(|&x| 60.0 + 30.0 * x as f64).collect(),
            ),
            Col::Str("label".into(), vec!["target".to_string(); n]),
            Col::F64("precursor_mz".into(), mz.clone()),
            Col::I32("charge".into(), z.clone()),
        ];
        if lib_im {
            lib_cols.push(Col::OptF64("predicted_im".into(), pred.clone()));
        }
        if seed_im {
            seed_cols.push(Col::OptF64("observed_im".into(), obs.clone()));
        }
        write_table(&prec, lib_cols).unwrap();
        write_table(&seed, seed_cols).unwrap();
        let windows = scratch(&format!("im_windows_{tag}.parquet"));
        let cal = scratch(&format!("im_cal_{tag}.json"));
        let (written, kept) = run_in_memory(RtImTrainParams {
            precursor_span: None,
            seed_psms: &seed,
            library_precursors: &prec,
            out_windows: &windows,
            out_cal: &cal,
            cfg,
            config_hash: "test",
            im_window_floor: floor,
            im_anchor_q: None,
            im_psms: None,
            anchor_irt_from_seed: false,
        })
        .unwrap();
        assert_eq!(written.rows, n as u64);
        let kept = kept.expect("the RT windows are handed over");
        // The 4D arm of the in-memory/file equivalence: the 1/K0 windows handed to
        // extract are the ones it reads back from the file just written.
        let from_file = crate::stages::extract::read_run_windows(&windows, n).unwrap();
        assert_eq!(bits(&kept), bits(&from_file), "{tag}");
        assert_eq!(im_bits(&kept), im_bits(&from_file), "{tag}");
        assert_eq!(kept.has_im(), lib_im && seed_im, "{tag}");
        let cal_json: serde_json::Value = mumdia_io::json::read_json(&cal).unwrap();
        let w = TableFile::open(&windows).unwrap();
        let cols = (
            w.opt_f64("im_pred_cal").unwrap(),
            w.opt_f64("im_lo").unwrap(),
            w.opt_f64("im_hi").unwrap(),
        );
        (cal_json, cols)
    };
    let stage = |tag: &str, lib_im: bool, seed_im: bool, cfg: &RtImTrainConfig| {
        stage_with(tag, lib_im, seed_im, cfg, None)
    };
    type ImCols = (Vec<Option<f64>>, Vec<Option<f64>>, Vec<Option<f64>>);
    let all_null = |c: &ImCols| c.0.iter().chain(&c.1).chain(&c.2).all(|v| v.is_none());

    // 3D: no IM keys anywhere, null columns, and the library's 1/K0 is never read.
    for (tag, lib_im) in [("3d", false), ("3d_lib_im", true)] {
        let (cal_json, cols) = stage(tag, lib_im, false, &cfg);
        let keys: Vec<&String> = cal_json.as_object().unwrap().keys().collect();
        assert!(
            keys.iter()
                .all(|k| !k.starts_with("im_") && *k != "w_im" && *k != "p_im"),
            "{tag}: a 3D cal.json has no IM keys: {keys:?}"
        );
        assert!(all_null(&cols), "{tag}");
    }
    // A seed with 1/K0 against a library without it: the block says why there is none.
    let (cal_json, cols) = stage("no_lib_im", false, true, &cfg);
    assert_eq!(cal_json["im_method"], "unavailable");
    assert!(cal_json["w_im"].is_null() && cal_json["w_im_sizing"].is_null());
    assert!(all_null(&cols));

    // 4D: the calibration applied to every row.
    let (cal_json, (im_c, im_lo, im_hi)) = stage("im", true, true, &cfg);
    assert_eq!(cal_json["im_method"], "per_charge_linear_ccs");
    assert_eq!(cal_json["w_im_sizing"], "holdout");
    assert_eq!(cal_json["im_holdout_frac"], IM_HOLDOUT_FRAC);
    // The anchors `im_from_seed` builds here: the confident rows with a 1/K0 on both
    // sides, in candidate order.
    let anchors_at = |q_train: f64| -> Vec<ImAnchor> {
        (0..n)
            .filter(|&i| q[i] < q_train && pred[i].is_some())
            .map(|i| ImAnchor {
                cid: i as u32,
                base_peptide_id: i as u32,
                charge: z[i],
                mz: mz[i],
                pred_im: pred[i].unwrap(),
                obs_im: obs[i].unwrap(),
            })
            .collect()
    };
    let anchors = anchors_at(cfg.q_train);
    let want = fit_im(&anchors, &cfg).expect("anchors calibrate");
    assert_eq!(cal_json["im_n_train"], anchors.len());
    // A number read back from `cal.json` can be one ulp off (serde_json's default float
    // parser), so it is compared to 1e-12; the windows themselves are compared bit for bit.
    let close = |v: &serde_json::Value, want: f64| {
        v.as_f64()
            .is_some_and(|x| (x - want).abs() <= 1e-12 * want.abs())
    };
    assert!(close(&cal_json["w_im"], want.w_im), "{}", cal_json["w_im"]);
    for i in 0..n {
        let Some(p) = pred[i] else {
            assert!(im_c[i].is_none() && im_lo[i].is_none() && im_hi[i].is_none());
            continue;
        };
        let c = want.predict(p, mz[i], z[i], false);
        assert_eq!(im_c[i].map(f64::to_bits), Some(c.to_bits()), "row {i}");
        assert_eq!(
            im_lo[i].map(f64::to_bits),
            Some((c - want.w_im).to_bits()),
            "row {i}"
        );
        assert_eq!(
            im_hi[i].map(f64::to_bits),
            Some((c + want.w_im).to_bits()),
            "row {i}"
        );
    }
    assert!(cal_json.get("im_window_floor").is_none());
    // The second pass's floor: `im_window_min` raised above the fitted width, and where it
    // came from recorded beside it.
    let floored = RtImTrainConfig {
        im_window_min: 4.0 * want.w_im,
        ..cfg.clone()
    };
    let floor = ImWindowFloor {
        configured: cfg.im_window_min,
        first_pass_w_im: 4.0 * want.w_im,
        source: "first/cal.json",
        fragment_width: false,
    };
    let (cal_floor, (_, f_lo, f_hi)) = stage_with("im_floor", true, true, &floored, Some(floor));
    assert!(
        close(&cal_floor["w_im"], 4.0 * want.w_im),
        "{}",
        cal_floor["w_im"]
    );
    assert_eq!(cal_floor["im_window_floor"]["source"], "first/cal.json");
    assert!(close(
        &cal_floor["im_window_floor"]["floor"],
        4.0 * want.w_im
    ));
    assert_eq!(
        cal_floor["im_window_floor"]["configured"].as_f64(),
        Some(cfg.im_window_min)
    );
    let i = (0..n).find(|&i| pred[i].is_some()).unwrap();
    assert!((f_hi[i].unwrap() - f_lo[i].unwrap() - 8.0 * want.w_im).abs() < 1e-12);
    assert!(cal_floor["im_window_floor"].get("rule").is_none());
    // The second pass's rule: `im_window_min` stays the configured one, and the fitted
    // width is widened by the fragment half-width, up to the first pass's width.
    for (tag, first) in [("im_frag", 0.05), ("im_frag_capped", 0.015)] {
        let floor = ImWindowFloor {
            configured: cfg.im_window_min,
            first_pass_w_im: first,
            source: "first/cal.json",
            fragment_width: true,
        };
        let (cal_frag, (_, lo, hi)) = stage_with(tag, true, true, &cfg, Some(floor));
        let w = fragment_width_w_im(want.w_im, first);
        assert!(w > want.w_im && w <= first, "{tag}: {w}");
        assert!(close(&cal_frag["w_im"], w), "{tag}: {}", cal_frag["w_im"]);
        assert!(
            close(&cal_frag["im_window_min"], cfg.im_window_min),
            "{tag}"
        );
        let rec = &cal_frag["im_window_floor"];
        assert_eq!(rec["rule"], "fragment_width", "{tag}");
        assert!(
            close(&rec["frag_im_half_width"], FRAG_IM_HALF_WIDTH),
            "{tag}"
        );
        assert!(close(&rec["fitted_w_im"], want.w_im), "{tag}");
        assert!(close(&rec["floor"], w), "{tag}");
        assert!(close(&rec["first_pass_w_im"], first), "{tag}");
        assert!(
            (hi[i].unwrap() - lo[i].unwrap() - 2.0 * w).abs() < 1e-12,
            "{tag}"
        );
    }
    // Under a relaxed anchor cut (`with_anchor_cut`) the IM anchors are the relaxed set.
    let relaxed = with_anchor_cut(
        &cfg,
        &AnchorPlan {
            q_train: 0.05,
            n_anchors: n,
            sufficient: true,
        },
    );
    let (cal_relaxed, _) = stage("im_relaxed", true, true, &relaxed);
    let more = anchors_at(0.05);
    assert!(more.len() > anchors.len());
    assert_eq!(cal_relaxed["im_n_train"], more.len());
}

#[test]
fn c_terminal_basic_reads_the_last_residue_outside_a_bracket() {
    for (p, want) in [
        ("PEPTIDEK", true),
        ("PEPTIDER", true),
        ("KRPEPTIDEL", false),
        ("PEPTIDEK[Acetyl]", true),
        ("PEPTM[Oxidation]", false),
        ("PEPTIDEK(UniMod:1)", true),
        ("DECOY_KEDITPEL", false),
        ("DECOY_LEDITPEK", true),
        ("", false),
    ] {
        assert_eq!(c_terminal_basic(p), want, "{p}");
    }
}

/// `im_class_offset`: singly charged seed hits with a C-terminal K sit 0.08 above the
/// per-charge line and none is a confident anchor. With the key on the class takes its
/// decoy-corrected seed residual, its rows move by it, the window is sized on the
/// residuals after the offsets, and `cal.json` records them; with the key off none of
/// this is written and every row keeps the line.
#[test]
fn im_class_offset_moves_a_class_by_its_seed_residual() {
    use mumdia_core::constants::{ccs_to_im, im_to_ccs};
    // 400 confident anchors without a C-terminal K/R, charge 1 and 2 alternating, 0.004
    // off the line. At q 0.05, charge 1: 60 targets with a C-terminal K 0.08 above the
    // line, 60 other targets 0.01 off it, and 30 decoys spread over +-0.1, half of them
    // with a C-terminal K. And charge 3, which has no anchor: 50 targets 0.05 above the
    // global line and 30 decoys, so more than half as many decoys as targets.
    let (n_anchor, n_class, n_other, n_decoy) = (400usize, 60usize, 60usize, 30usize);
    let (n_z3, n_z3_decoy) = (50usize, 30usize);
    let n_main = n_anchor + n_class + n_other + n_decoy;
    let n = n_main + n_z3 + n_z3_decoy;
    let is_class = |i: usize| (n_anchor..n_anchor + n_class).contains(&i);
    let is_decoy = |i: usize| (n_main - n_decoy..n_main).contains(&i) || i >= n - n_z3_decoy;
    let z: Vec<i32> = (0..n)
        .map(|i| {
            if i >= n_main {
                3
            } else if i < n_anchor && i % 2 == 1 {
                2
            } else {
                1
            }
        })
        .collect();
    let mz: Vec<f64> = (0..n).map(|i| 500.0 + i as f64 * 0.7).collect();
    let pred: Vec<f64> = (0..n).map(|i| 0.9 + i as f64 * 0.0006).collect();
    let basic = |i: usize| is_class(i) || (i < n_main && is_decoy(i) && i.is_multiple_of(2));
    let pform: Vec<String> = (0..n)
        .map(|i| if basic(i) { "PEPTIDEK" } else { "PEPTIDEL" }.to_string())
        .collect();
    let line = |i: usize| {
        let (a, b) = if z[i] == 1 {
            (10.0, 1.02)
        } else {
            (-5.0, 0.98)
        };
        ccs_to_im(a + b * im_to_ccs(pred[i], mz[i], z[i]), mz[i], z[i])
    };
    let off = |i: usize| -> f64 {
        let sign = if i % 4 < 2 { 1.0 } else { -1.0 };
        if i < n_anchor {
            sign * 0.004
        } else if is_class(i) {
            0.08 + sign * 0.004
        } else if is_decoy(i) {
            ((i * 37) % 201) as f64 / 1000.0 - 0.1
        } else if i >= n_main {
            0.05 + sign * 0.004
        } else {
            sign * 0.01
        }
    };
    let irt: Vec<f32> = (0..n).map(|i| i as f32 * 0.1).collect();
    let prec = scratch("imclass_prec.parquet");
    let seed = scratch("imclass_seed.parquet");
    write_table(
        &prec,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::F32("predicted_irt".into(), irt.clone()),
            Col::F64("precursor_mz".into(), mz.clone()),
            Col::I32("charge".into(), z.clone()),
            Col::Str("peptidoform".into(), pform.clone()),
            Col::OptF64(
                "predicted_im".into(),
                pred.iter().map(|&p| Some(p)).collect(),
            ),
        ],
    )
    .unwrap();
    write_table(
        &seed,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::U32("base_peptide_id".into(), (0..n as u32).collect()),
            Col::F64(
                "spectrum_q".into(),
                (0..n)
                    .map(|i| if i < n_anchor { 0.001 } else { 0.05 })
                    .collect(),
            ),
            Col::F64("score".into(), (0..n).map(|i| 1.0 + i as f64).collect()),
            Col::F64(
                "observed_rt".into(),
                irt.iter().map(|&x| 60.0 + 30.0 * x as f64).collect(),
            ),
            Col::Str(
                "label".into(),
                (0..n)
                    .map(|i| if is_decoy(i) { "decoy" } else { "target" }.to_string())
                    .collect(),
            ),
            Col::Str("peptidoform".into(), pform),
            Col::F64("precursor_mz".into(), mz.clone()),
            Col::I32("charge".into(), z.clone()),
            Col::OptF64(
                "observed_im".into(),
                (0..n).map(|i| Some(line(i) + off(i))).collect(),
            ),
        ],
    )
    .unwrap();
    let run = |tag: &str, cfg: &RtImTrainConfig| {
        let cal = scratch(&format!("imclass_cal_{tag}.json"));
        let windows = scratch(&format!("imclass_windows_{tag}.parquet"));
        run_in_memory(RtImTrainParams {
            precursor_span: None,
            seed_psms: &seed,
            library_precursors: &prec,
            out_windows: &windows,
            out_cal: &cal,
            cfg,
            config_hash: "test",
            im_window_floor: None,
            im_anchor_q: Some(0.01),
            im_psms: None,
            anchor_irt_from_seed: false,
        })
        .unwrap();
        let v: serde_json::Value = mumdia_io::json::read_json(&cal).unwrap();
        let w = TableFile::open(&windows).unwrap();
        (
            v,
            w.opt_f64("im_pred_cal").unwrap(),
            w.opt_f64("im_lo").unwrap(),
        )
    };
    let on_cfg = RtImTrainConfig::default();
    assert!(on_cfg.im_class_offset, "the default since 0.18.0");
    let off_cfg = RtImTrainConfig {
        im_class_offset: false,
        ..on_cfg.clone()
    };
    let (plain, plain_im, _) = run("off", &off_cfg);
    let (fixed, fixed_im, fixed_lo) = run("on", &on_cfg);
    assert!(plain.get("im_class_offset").is_none(), "{plain}");
    assert_eq!(plain["im_n_train"], n_anchor);
    assert_eq!(fixed["im_n_train"], n_anchor);
    // The line itself is the anchors' either way.
    assert_eq!(plain["im_per_charge"], fixed["im_per_charge"]);
    let block = &fixed["im_class_offset"];
    assert_eq!(block["min_true"], IM_CLASS_MIN_TRUE);
    let class = |z: i64, c: &str| {
        block["classes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["charge"] == z && e["c_terminal"] == c)
            .cloned()
    };
    // Charge 1 with a C-terminal K/R: 60 targets and 15 decoys, no anchor, the offset the
    // true hits'.
    let kr = class(1, "K/R").expect("the class has 45 true hits");
    assert_eq!(
        (
            kr["seed_targets"].as_u64(),
            kr["seed_decoys"].as_u64(),
            kr["anchors"].as_u64()
        ),
        (Some(60), Some(15), Some(0))
    );
    let o = kr["offset"].as_f64().unwrap();
    assert!((o - 0.08).abs() < 0.006, "{o}");
    // The classes the line rests on (200 anchors each) take none, charge 2 has no row
    // with a C-terminal K/R, and charge 3's seed hits are mostly false.
    assert_eq!(block["classes"].as_array().unwrap().len(), 1, "{block}");
    // Every row of the class moves by its offset and no other row moves; the window
    // follows the centre.
    let w_on = fixed["w_im"].as_f64().unwrap();
    for i in 0..n {
        let (a, b) = (plain_im[i].unwrap(), fixed_im[i].unwrap());
        if basic(i) {
            assert!((b - a - o).abs() < 1e-12, "row {i}: {a} {b}");
        } else {
            assert_eq!(a.to_bits(), b.to_bits(), "row {i}");
        }
        assert!((b - fixed_lo[i].unwrap() - w_on).abs() < 1e-12, "row {i}");
    }
    // With the anchor bar above the 200 anchors of the charge-1 "other" class, that class
    // is no longer covered and takes its own small offset.
    let bar = RtImTrainConfig {
        im_min_anchors_per_charge: 300,
        ..on_cfg.clone()
    };
    let (uncovered, _, _) = run("bar", &bar);
    let e = uncovered["im_class_offset"]["classes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["charge"] == 1 && e["c_terminal"] == "other")
        .cloned()
        .expect("200 anchors are below a bar of 300");
    assert_eq!(e["anchors"], 200);
    assert!(e["offset"].as_f64().unwrap().abs() <= 0.0105, "{e}");
    // Sized on the residuals after the offsets: the class no longer sets the window.
    assert_eq!(fixed["w_im_sizing"], "seed_decoy_corrected");
    assert!(w_on < plain["w_im"].as_f64().unwrap(), "{w_on} {plain}");

    // A seed without the peptidoform column: the key changes nothing but the empty block.
    let t = TableFile::open(&seed).unwrap();
    let bare_seed = scratch("imclass_seed_bare.parquet");
    write_table(
        &bare_seed,
        vec![
            Col::U32("candidate_id".into(), t.u32("candidate_id").unwrap()),
            Col::U32("base_peptide_id".into(), t.u32("base_peptide_id").unwrap()),
            Col::F64("spectrum_q".into(), t.f64("spectrum_q").unwrap()),
            Col::F64("score".into(), t.f64("score").unwrap()),
            Col::F64("observed_rt".into(), t.f64("observed_rt").unwrap()),
            Col::Str("label".into(), t.str("label").unwrap()),
            Col::F64("precursor_mz".into(), t.f64("precursor_mz").unwrap()),
            Col::I32("charge".into(), t.i32("charge").unwrap()),
            Col::OptF64("observed_im".into(), t.opt_f64("observed_im").unwrap()),
        ],
    )
    .unwrap();
    let cal = scratch("imclass_cal_bare.json");
    let windows = scratch("imclass_windows_bare.parquet");
    run_in_memory(RtImTrainParams {
        precursor_span: None,
        seed_psms: &bare_seed,
        library_precursors: &prec,
        out_windows: &windows,
        out_cal: &cal,
        cfg: &on_cfg,
        config_hash: "test",
        im_window_floor: None,
        im_anchor_q: Some(0.01),
        im_psms: None,
        anchor_irt_from_seed: false,
    })
    .unwrap();
    let v: serde_json::Value = mumdia_io::json::read_json(&cal).unwrap();
    assert_eq!(
        v["im_class_offset"]["classes"].as_array().map(Vec::len),
        Some(0)
    );
    assert_eq!(v["w_im"], plain["w_im"]);
    let bare_im = TableFile::open(&windows)
        .unwrap()
        .opt_f64("im_pred_cal")
        .unwrap();
    assert_eq!(bare_im, plain_im);
}

/// `seed_decoy_corrected` sizing on a seed whose weaker rows (targets and decoys up to
/// `im_window_sizing_q`) carry `observed_im`: `w_im` is the decoy-corrected `p_im`
/// residual of the true hits times the multiplier, wider than the anchors' window, and
/// `cal.json` says so, while `anchors` keeps the anchors' window. With the seed's own cut
/// (`im_anchor_q`) a relaxed anchor cut adds no IM anchors from those rows.
#[test]
fn seed_decoy_corrected_sizing_widens_w_im_from_the_true_hits() {
    use mumdia_core::config::ImWindowSizing;
    use mumdia_core::constants::{ccs_to_im, im_to_ccs};
    // 600 confident anchors 0.004 off their calibrated 1/K0; at q 0.05, 300 true targets
    // 0.02 off, and 100 false targets spread as the 100 decoys are.
    let (n_anchor, n_wide, n_decoy) = (600usize, 300usize, 100usize);
    let n = n_anchor + n_wide + 100 + n_decoy;
    let z: Vec<i32> = (0..n).map(|i| if i % 3 == 0 { 3 } else { 2 }).collect();
    let mz: Vec<f64> = (0..n).map(|i| 400.0 + i as f64 * 0.5).collect();
    let pred: Vec<f64> = (0..n).map(|i| 0.7 + i as f64 * 0.0005).collect();
    let offset = |i: usize| -> f64 {
        let sign = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        if i < n_anchor {
            sign * 0.004
        } else if i < n_anchor + n_wide {
            sign * 0.02
        } else {
            ((i * 37) % 201) as f64 / 1000.0 - 0.1
        }
    };
    let obs: Vec<Option<f64>> = (0..n)
        .map(|i| {
            let (a, b) = if z[i] == 2 {
                (10.0, 1.02)
            } else {
                (-5.0, 0.98)
            };
            let truth = ccs_to_im(a + b * im_to_ccs(pred[i], mz[i], z[i]), mz[i], z[i]);
            Some(truth + offset(i))
        })
        .collect();
    let q: Vec<f64> = (0..n)
        .map(|i| if i < n_anchor { 0.001 } else { 0.05 })
        .collect();
    let label: Vec<String> = (0..n)
        .map(|i| if i >= n - n_decoy { "decoy" } else { "target" }.to_string())
        .collect();
    let irt: Vec<f32> = (0..n).map(|i| i as f32 * 0.1).collect();
    let prec = scratch("sdc_prec.parquet");
    let seed = scratch("sdc_seed.parquet");
    write_table(
        &prec,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::F32("predicted_irt".into(), irt.clone()),
            Col::F64("precursor_mz".into(), mz.clone()),
            Col::I32("charge".into(), z.clone()),
            Col::OptF64(
                "predicted_im".into(),
                pred.iter().map(|&p| Some(p)).collect(),
            ),
        ],
    )
    .unwrap();
    write_table(
        &seed,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::U32("base_peptide_id".into(), (0..n as u32).collect()),
            Col::F64("spectrum_q".into(), q),
            Col::F64("score".into(), (0..n).map(|i| 1.0 + i as f64).collect()),
            Col::F64(
                "observed_rt".into(),
                irt.iter().map(|&x| 60.0 + 30.0 * x as f64).collect(),
            ),
            Col::Str("label".into(), label),
            Col::F64("precursor_mz".into(), mz),
            Col::I32("charge".into(), z),
            Col::OptF64("observed_im".into(), obs),
        ],
    )
    .unwrap();
    let run = |tag: &str, cfg: &RtImTrainConfig, im_anchor_q: Option<f64>| {
        let cal = scratch(&format!("sdc_cal_{tag}.json"));
        run_in_memory(RtImTrainParams {
            precursor_span: None,
            seed_psms: &seed,
            library_precursors: &prec,
            out_windows: &scratch(&format!("sdc_windows_{tag}.parquet")),
            out_cal: &cal,
            cfg,
            config_hash: "test",
            im_window_floor: None,
            im_anchor_q,
            im_psms: None,
            anchor_irt_from_seed: false,
        })
        .unwrap();
        let v: serde_json::Value = mumdia_io::json::read_json(&cal).unwrap();
        v
    };
    let cfg = RtImTrainConfig::default();
    let anchors_cfg = RtImTrainConfig {
        im_window_sizing: ImWindowSizing::Anchors,
        ..cfg.clone()
    };
    let sized = run("seed", &cfg, Some(0.01));
    let plain = run("anchors", &anchors_cfg, Some(0.01));
    assert_eq!(plain["w_im_sizing"], "holdout");
    assert!(plain.get("im_window_sizing").is_none(), "{plain}");
    assert_eq!(sized["w_im_sizing"], "seed_decoy_corrected");
    let block = &sized["im_window_sizing"];
    assert_eq!(block["applied"], true);
    assert_eq!(block["seed_targets"], n - n_decoy);
    assert_eq!(block["seed_decoys"], n_decoy);
    // The true hits' p95 lies in the 0.02 group; the plain p95 of every target, false
    // ones included, would lie among the false targets' spread (about 0.05).
    let est = block["decoy_corrected_p_im"].as_f64().unwrap();
    assert!((0.015..0.025).contains(&est), "{est}");
    let w = sized["w_im"].as_f64().unwrap();
    assert!(
        (w - est * cfg.im_window_multiplier).abs() <= 1e-9 * w,
        "{w} {est}"
    );
    assert!(w > plain["w_im"].as_f64().unwrap());
    // The anchors are the 600 confident targets either way, and a relaxed cut adds the
    // weaker targets only without the seed's own cut.
    assert_eq!(sized["im_n_train"], n_anchor);
    assert_eq!(plain["im_n_train"], n_anchor);
    let relaxed = with_anchor_cut(
        &cfg,
        &AnchorPlan {
            q_train: 0.1,
            n_anchors: n,
            sufficient: true,
        },
    );
    assert_eq!(run("pinned", &relaxed, Some(0.01))["im_n_train"], n_anchor);
    assert_eq!(run("free", &relaxed, None)["im_n_train"], n - n_decoy);
    assert!(sized.get("im_anchor_source").is_none(), "{sized}");

    // `im_psms` (the bootstrap search's PSMs, `bootstrap_im_mass_anchors`): the IM
    // anchors come from that table at the same cuts, the RT anchors from the seed, and
    // cal.json records the source.
    let t = TableFile::open(&seed).unwrap();
    let boot = scratch("sdc_boot.parquet");
    write_table(
        &boot,
        vec![
            Col::U32("candidate_id".into(), t.u32("candidate_id").unwrap()),
            Col::U32("base_peptide_id".into(), t.u32("base_peptide_id").unwrap()),
            Col::F64(
                "spectrum_q".into(),
                (0..n).map(|i| if i < 200 { 0.001 } else { 0.5 }).collect(),
            ),
            Col::Str("label".into(), t.str("label").unwrap()),
            Col::F64("precursor_mz".into(), t.f64("precursor_mz").unwrap()),
            Col::I32("charge".into(), t.i32("charge").unwrap()),
            Col::OptF64("observed_im".into(), t.opt_f64("observed_im").unwrap()),
        ],
    )
    .unwrap();
    let cal = scratch("sdc_cal_boot.json");
    run_in_memory(RtImTrainParams {
        precursor_span: None,
        seed_psms: &seed,
        library_precursors: &prec,
        out_windows: &scratch("sdc_windows_boot.parquet"),
        out_cal: &cal,
        cfg: &cfg,
        config_hash: "test",
        im_window_floor: None,
        im_anchor_q: Some(0.01),
        im_psms: Some(&boot),
        anchor_irt_from_seed: false,
    })
    .unwrap();
    let v: serde_json::Value = mumdia_io::json::read_json(&cal).unwrap();
    assert_eq!(v["im_n_train"], 200);
    assert_eq!(v["n_train"], sized["n_train"]);
    assert_eq!(v["im_anchor_source"]["source"], "bootstrap_search");
    assert_eq!(v["im_anchor_source"]["table"], boot.as_str());
}

#[test]
fn anchor_vectors_are_sorted_by_base_peptide_id() {
    let mut first = HashMap::new();
    first.insert(30, (9.0, 3.0, 300.0));
    first.insert(10, (7.0, 1.0, 100.0));
    first.insert(20, (8.0, 2.0, 200.0));

    let mut shuffled = HashMap::new();
    shuffled.insert(20, (8.0, 2.0, 200.0));
    shuffled.insert(30, (9.0, 3.0, 300.0));
    shuffled.insert(10, (7.0, 1.0, 100.0));

    let expected = (
        vec![10, 20, 30],
        vec![1.0, 2.0, 3.0],
        vec![100.0, 200.0, 300.0],
    );
    assert_eq!(sorted_anchor_vectors(first), expected);
    assert_eq!(sorted_anchor_vectors(shuffled), expected);
}

/// The direct index must answer exactly what the hash join answered, for every id a
/// seed table can carry, including ids past the library; and a layout that is not the
/// row-aligned range must still get the hash join, with its last-row-wins meaning. The
/// 1/K0 is read through the same row, so it joins as the iRT does.
#[test]
fn the_irt_join_answers_what_the_hash_join_answered() {
    let reference = |cid: &[u32], irt: &[f32]| -> HashMap<u32, f64> {
        let mut m = HashMap::new();
        for (&c, &v) in cid.iter().zip(irt) {
            m.insert(c, v as f64);
        }
        m
    };
    let irt: Vec<f32> = vec![1.5, f32::NAN, -3.25, 1e-40, 7.0];
    let cases: Vec<Vec<u32>> = vec![
        vec![0, 1, 2, 3, 4],      // row-aligned: the direct index
        vec![0, 1, 2, 2, 4],      // a duplicate: the hash join, last row wins
        vec![4, 3, 2, 1, 0],      // permuted
        vec![10, 11, 12, 13, 14], // offset ids
    ];
    let im: Vec<f64> = vec![0.9, f64::NAN, 1.1, 0.7, 1.3];
    for cid in &cases {
        let join = CidJoin::new(cid);
        let aligned = cid.iter().enumerate().all(|(i, &c)| c as usize == i);
        assert_eq!(matches!(join, CidJoin::Dense(_)), aligned, "{cid:?}");
        let want = reference(cid, &irt);
        let want_im = reference(cid, &im.iter().map(|&v| v as f32).collect::<Vec<_>>());
        for c in 0..20u32 {
            let got = join.irt(c, &irt).map(f64::to_bits);
            assert_eq!(got, want.get(&c).map(|v| v.to_bits()), "{cid:?} id {c}");
            let got_im = join.row(c).map(|r| (im[r] as f32).to_bits());
            assert_eq!(
                got_im,
                want_im.get(&c).map(|v| (*v as f32).to_bits()),
                "{cid:?} id {c}"
            );
        }
    }
    assert_eq!(CidJoin::Unused.irt(0, &irt), None);
    // An empty library joins nothing.
    assert_eq!(CidJoin::new(&[]).irt(0, &[]), None);
}

/// A per-process scratch path; tests in this module run concurrently.
fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("mumdia_rt_im_train_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name).to_str().unwrap().to_string()
}

/// Bit patterns of a window set, for exact comparison (NaN included).
fn bits(w: &RtWindows) -> Vec<(u64, u64, u64)> {
    (0..w.len())
        .map(|c| {
            (
                w.rt_cal[c].to_bits(),
                w.rt_lo[c].to_bits(),
                w.rt_hi[c].to_bits(),
            )
        })
        .collect()
}

/// Bit patterns of a window set's 1/K0 fields; `None` when it has none.
#[allow(clippy::type_complexity)]
fn im_bits(w: &RtWindows) -> Option<Vec<(u32, u32, Option<u64>)>> {
    let (lo, hi, cal) = (w.im_lo.as_ref()?, w.im_hi.as_ref()?, w.im_cal.as_ref()?);
    Some(
        (0..w.len())
            .map(|c| (lo[c].to_bits(), hi[c].to_bits(), cal[c].map(f64::to_bits)))
            .collect(),
    )
}

/// The windows handed to extract in memory are the arrays extract builds from the file
/// the same call wrote, bit for bit, under each window plan: calibrated LOESS, adaptive
/// per-bin widths, and the unbounded plan of a run without anchors. The library has
/// candidates with a non-finite iRT, which take the unbounded sentinel.
#[test]
fn the_windows_kept_in_memory_are_the_windows_extract_reads_back() {
    let n = 3_000usize;
    let prec = scratch("inmem_prec.parquet");
    let irt: Vec<f32> = (0..n)
        .map(|i| {
            if i % 97 == 5 {
                f32::NAN
            } else {
                i as f32 * 0.05
            }
        })
        .collect();
    write_table(
        &prec,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::F32("predicted_irt".into(), irt.clone()),
        ],
    )
    .unwrap();
    // One confident target anchor per base peptide on a curved gradient, plus decoys and
    // unconfident rows that must not anchor.
    let seed_rows: Vec<usize> = (0..n).step_by(7).filter(|i| irt[*i].is_finite()).collect();
    let seed_table = |path: &str, rows: &[usize]| {
        let m = rows.len();
        write_table(
            path,
            vec![
                Col::U32(
                    "candidate_id".into(),
                    rows.iter().map(|&i| i as u32).collect(),
                ),
                Col::U32(
                    "base_peptide_id".into(),
                    rows.iter().map(|&i| i as u32).collect(),
                ),
                Col::F64(
                    "spectrum_q".into(),
                    rows.iter()
                        .map(|&i| if i % 5 == 0 { 0.5 } else { 0.001 })
                        .collect(),
                ),
                Col::F64("score".into(), (0..m).map(|k| 1.0 + k as f64).collect()),
                Col::F64(
                    "observed_rt".into(),
                    rows.iter()
                        .map(|&i| {
                            let x = irt[i] as f64;
                            60.0 + 30.0 * x + 0.4 * x * x + ((i * 37) % 11) as f64
                        })
                        .collect(),
                ),
                Col::Str(
                    "label".into(),
                    rows.iter()
                        .map(|&i| if i % 3 == 0 { "decoy" } else { "target" }.to_string())
                        .collect(),
                ),
            ],
        )
        .unwrap();
    };
    let seed = scratch("inmem_seed.parquet");
    seed_table(&seed, &seed_rows);
    let empty_seed = scratch("inmem_seed_empty.parquet");
    seed_table(&empty_seed, &[]);

    let adaptive = RtImTrainConfig {
        adaptive_rt_window: true,
        ..RtImTrainConfig::default()
    };
    for (tag, cfg, seed_path, want_status) in [
        ("loess", RtImTrainConfig::default(), &seed, "loess"),
        ("adaptive", adaptive, &seed, "loess"),
        (
            "unbounded",
            RtImTrainConfig::default(),
            &empty_seed,
            INSUFFICIENT_ANCHORS_STATUS,
        ),
    ] {
        let windows = scratch(&format!("inmem_windows_{tag}.parquet"));
        let cal = scratch(&format!("inmem_cal_{tag}.json"));
        let params = || RtImTrainParams {
            precursor_span: None,
            seed_psms: seed_path,
            library_precursors: &prec,
            out_windows: &windows,
            out_cal: &cal,
            cfg: &cfg,
            config_hash: "test",
            im_window_floor: None,
            im_anchor_q: None,
            im_psms: None,
            anchor_irt_from_seed: false,
        };
        let (written, kept) = run_in_memory(params()).unwrap();
        assert_eq!(written.rows, n as u64);
        let kept = kept.expect("no NaN bound, so the windows are kept");
        let status: serde_json::Value = mumdia_io::json::read_json(&cal).unwrap();
        assert_eq!(status["calibration_status"], want_status, "{tag}");
        let from_file = crate::stages::extract::read_run_windows(&windows, n).unwrap();
        assert_eq!(
            bits(&kept),
            bits(&from_file),
            "{tag}: in memory != read back"
        );
        // A 3D run holds no 1/K0 window either way.
        assert_eq!(im_bits(&kept), None, "{tag}");
        assert_eq!(im_bits(&from_file), None, "{tag}");
        // Handed over only to the extract of the library and the file they were
        // fitted for; a table of the same size elsewhere, another run_windows path or
        // another candidate count reads the file instead.
        assert_eq!(kept.mismatch(&prec, &windows, n), None, "{tag}");
        assert!(kept.mismatch("other_prec.parquet", &windows, n).is_some());
        assert!(kept.mismatch(&prec, "other_windows.parquet", n).is_some());
        assert!(kept.mismatch(&prec, &windows, n + 1).is_some());
        assert!(from_file.mismatch(&prec, &windows, n).is_some());
        // `run` writes the same file as `run_in_memory`.
        let bytes = std::fs::read(&windows).unwrap();
        assert_eq!(run(params()).unwrap(), n as u64);
        assert_eq!(
            std::fs::read(&windows).unwrap(),
            bytes,
            "{tag}: run vs run_in_memory"
        );
    }
}

/// The builder is the scatter extract applies: last row wins for a repeated id, ids past
/// the library are ignored, and a NaN bound withholds the in-memory form so extract
/// reads the file and names the row.
#[test]
fn the_windows_builder_is_the_scatter_extract_applies() {
    let rows: Vec<(u32, f64, f64, f64)> = vec![
        (2, 10.0, 5.0, 15.0),
        (0, f64::NAN, f64::NEG_INFINITY, f64::INFINITY),
        (2, 11.0, 6.0, 16.0), // repeated: this one wins
        (9, 1.0, 0.0, 2.0),   // past the library
    ];
    let path = scratch("builder_windows.parquet");
    let write = |path: &str, rows: &[(u32, f64, f64, f64)]| {
        write_table(
            path,
            vec![
                Col::U32("candidate_id".into(), rows.iter().map(|r| r.0).collect()),
                Col::F64("rt_pred_cal".into(), rows.iter().map(|r| r.1).collect()),
                Col::F64("rt_lo".into(), rows.iter().map(|r| r.2).collect()),
                Col::F64("rt_hi".into(), rows.iter().map(|r| r.3).collect()),
            ],
        )
        .unwrap();
    };
    write(&path, &rows);
    let mut b = RtWindowsBuilder::new(4, false);
    for &(c, cal, lo, hi) in &rows {
        b.row(c, cal, lo, hi);
    }
    let kept = b.finish("lib", "rw").expect("no NaN bound");
    let read = crate::stages::extract::read_run_windows(&path, 4).unwrap();
    assert_eq!(bits(&kept), bits(&read));
    assert_eq!(kept.rt_cal[2], 11.0);
    assert!(kept.rt_cal[1].is_nan() && kept.rt_lo[3] == f64::NEG_INFINITY);

    write(&path, &[(1u32, 3.0, f64::NAN, 4.0)]);
    let mut b = RtWindowsBuilder::new(4, false);
    b.row(1, 3.0, f64::NAN, 4.0);
    assert!(
        b.finish("lib", "rw").is_none(),
        "a NaN bound must not be handed over"
    );
    let err = crate::stages::extract::read_run_windows(&path, 4)
        .err()
        .unwrap();
    assert!(err.to_string().contains("NaN RT bound"), "{err}");
    // A NaN bound on a row past the library is not checked by extract either.
    let mut b = RtWindowsBuilder::new(1, false);
    b.row(1, 3.0, f64::NAN, 4.0);
    assert!(b.finish("lib", "rw").is_some());
}

/// The 1/K0 half of the scatter: a null window stays unbounded, a repeated id takes the
/// last row, a NaN 1/K0 bound withholds the in-memory form and is refused from the file
/// with the row named, and a table whose 1/K0 columns are all null holds no 1/K0 window,
/// in memory or read back.
#[test]
fn the_windows_builder_scatters_the_im_columns_as_extract_reads_them() {
    type Row = (u32, Option<f64>, Option<f64>, Option<f64>);
    let write = |path: &str, rows: &[Row]| {
        write_table(
            path,
            vec![
                Col::U32("candidate_id".into(), rows.iter().map(|r| r.0).collect()),
                Col::F64("rt_pred_cal".into(), vec![10.0; rows.len()]),
                Col::F64("rt_lo".into(), vec![5.0; rows.len()]),
                Col::F64("rt_hi".into(), vec![15.0; rows.len()]),
                Col::OptF64("im_pred_cal".into(), rows.iter().map(|r| r.1).collect()),
                Col::OptF64("im_lo".into(), rows.iter().map(|r| r.2).collect()),
                Col::OptF64("im_hi".into(), rows.iter().map(|r| r.3).collect()),
            ],
        )
        .unwrap();
    };
    let build = |rows: &[Row]| {
        let mut b = RtWindowsBuilder::new(4, true);
        for &(c, cal, lo, hi) in rows {
            b.row(c, 10.0, 5.0, 15.0);
            b.im_row(c, cal, lo, hi);
        }
        b.finish("lib", "rw")
    };
    let rows: Vec<Row> = vec![
        (0, Some(0.9), Some(0.88), Some(0.92)),
        (2, None, None, None),
        (3, Some(1.0), Some(0.97), Some(1.03)),
        (3, Some(1.1), Some(1.07), Some(1.13)), // repeated: this one wins
        (8, Some(1.2), Some(1.1), Some(1.3)),   // past the library
    ];
    let path = scratch("builder_im_windows.parquet");
    write(&path, &rows);
    let kept = build(&rows).expect("no NaN bound");
    let read = crate::stages::extract::read_run_windows(&path, 4).unwrap();
    assert_eq!(bits(&kept), bits(&read));
    assert_eq!(im_bits(&kept), im_bits(&read));
    let lo = kept.im_lo.as_ref().unwrap();
    assert_eq!(lo[3], 1.07f32);
    assert_eq!(lo[1], f32::NEG_INFINITY, "a candidate without a row");
    assert_eq!(lo[2], f32::NEG_INFINITY, "a row without a 1/K0 window");
    assert!(kept.has_im());
    // The gate: inside the window, outside it, and a candidate without one.
    assert!(kept.admits(0, 10.0, Some(0.9)));
    assert!(!kept.admits(0, 10.0, Some(0.95)));
    assert!(kept.admits(0, 10.0, None), "no 1/K0 test asked for");
    assert!(
        !kept.admits(0, 20.0, Some(0.9)),
        "the RT test still applies"
    );
    assert!(kept.admits(2, 10.0, Some(5.0)), "unbounded in 1/K0");

    // All null: no 1/K0 window in memory or read back.
    let nulls: Vec<Row> = vec![(0, None, None, None), (1, None, None, None)];
    write(&path, &nulls);
    let kept = build(&nulls).expect("no NaN bound");
    let read = crate::stages::extract::read_run_windows(&path, 4).unwrap();
    assert_eq!(im_bits(&kept), None);
    assert_eq!(im_bits(&read), None);
    assert!(!read.has_im());
    assert!(read.admits(0, 10.0, Some(9.0)), "no window, no gate");

    // A NaN bound.
    let bad: Vec<Row> = vec![(1, Some(1.0), Some(f64::NAN), Some(1.1))];
    write(&path, &bad);
    assert!(build(&bad).is_none(), "a NaN bound must not be handed over");
    let err = crate::stages::extract::read_run_windows(&path, 4)
        .err()
        .unwrap();
    assert!(err.to_string().contains("NaN 1/K0 bound"), "{err}");
}

#[test]
fn holdout_split_is_deterministic_and_fraction_shaped() {
    // frac 0.0 holds out nothing; frac 0.9 (the cap) holds out ids 0..899 mod 1000.
    assert!(!is_holdout(0, 0.0));
    assert!(!is_holdout(999, 0.0));
    // The documented rule, verbatim: base_peptide_id % 1000 < round(frac*1000).
    // deeplc_finetune.py pins these same six cases; keep them in sync.
    assert!(is_holdout(299, 0.3));
    assert!(!is_holdout(300, 0.3));
    assert!(is_holdout(1_000_299, 0.3));
    assert!(!is_holdout(1_000_300, 0.3));
    // 0.0125 * 1000 is exactly 12.5, which rounds away from zero, where Python's
    // round() would give 12.
    assert!(is_holdout(12, 0.0125));
    assert!(!is_holdout(13, 0.0125));
    // Empirical fraction over a contiguous id range is exactly frac.
    let n_held = (0u32..1_000_000).filter(|id| is_holdout(*id, 0.3)).count();
    assert_eq!(n_held, 300_000);
}

#[test]
fn sparse_anchor_policy_is_unbounded_only_below_two() {
    assert_eq!(window_plan(0, 50, 120.0), WindowPlan::Unbounded);
    assert_eq!(window_plan(1, 50, 120.0), WindowPlan::Unbounded);
    assert_eq!(window_plan(2, 50, 120.0), WindowPlan::Fixed(120.0));
    assert_eq!(window_plan(49, 50, 120.0), WindowPlan::Fixed(120.0));
    assert_eq!(window_plan(50, 50, 120.0), WindowPlan::Calibrated);
    assert_eq!(
        INSUFFICIENT_ANCHORS_STATUS,
        "insufficient_anchors_unbounded"
    );
}

/// `windows_unbounded` is the rule `window_plan` applies, for every anchor count and
/// every `min_anchors`, so the grouped run's refusal (`run_groups`) refuses exactly the
/// fits that `rt-im-train` would give unbounded windows.
#[test]
fn windows_unbounded_is_the_window_plan_rule() {
    assert!(windows_unbounded(0));
    assert!(windows_unbounded(1));
    assert!(!windows_unbounded(2));
    assert!(!windows_unbounded(10_000));
    for min_anchors in [2usize, 3, 20, 50] {
        for n_train in 0..=60 {
            assert_eq!(
                windows_unbounded(n_train),
                window_plan(n_train, min_anchors, 120.0) == WindowPlan::Unbounded,
                "n_train {n_train}, min_anchors {min_anchors}"
            );
        }
    }
}

/// The library-range map: the iRT 1st-99th percentile onto the RT 1st-99th percentile,
/// increasing, ignoring non-finite values and outliers, and `None` without a spread.
#[test]
fn library_range_map_is_monotone_bounded_and_ignores_nan() {
    // iRT 0..=100 with an absurd outlier and NaN/inf; RT 600..=1800 s.
    let mut irt: Vec<f32> = (0..=100).map(|i| i as f32).collect();
    irt.extend([f32::NAN, f32::INFINITY, -5000.0]);
    let mut rt: Vec<f64> = (0..=1200).map(|i| 600.0 + i as f64).collect();
    rt.push(f64::NAN);
    let m = library_range_map(&irt, &rt, 0.25).unwrap();
    // The percentile rank rule on the finite values (102 iRT with the outlier, 1201 RT).
    assert_eq!(m.irt, (0.0, 99.0));
    assert_eq!(m.rt, (612.0, 1788.0));
    assert!(m.slope > 0.0);
    let f = |x: f64| m.slope * x + m.intercept;
    assert!((f(0.0) - 612.0).abs() < 1e-9 && (f(99.0) - 1788.0).abs() < 1e-9);
    assert!((m.half_width - 0.25 * 1176.0).abs() < 1e-9);
    // Monotone over the whole iRT range, outliers included.
    let xs = [-5000.0, -1.0, 0.0, 50.0, 100.0, 1e4];
    assert!(xs.windows(2).all(|w| f(w[0]) < f(w[1])));
    // No spread on either side, or nothing finite: no map.
    assert!(library_range_map(&[5.0; 10], &rt, 0.25).is_none());
    assert!(library_range_map(&irt, &[900.0; 10], 0.25).is_none());
    assert!(library_range_map(&[f32::NAN; 4], &rt, 0.25).is_none());
    assert!(library_range_map(&irt, &[], 0.25).is_none());
}

/// A 4D run whose seed has no confident target: under `fallback_windows = unbounded` the
/// windows stay unbounded in RT and absent in 1/K0, byte for byte as before the key; under
/// `library`, and under the default `auto` on a run with 1/K0, the RT window is the
/// library-range map with its half-width and the 1/K0 window the library's 1/K0 plus or
/// minus `fallback_im_window` (null where the library has none), recorded in `cal.json`;
/// under `refuse` the stage fails. On a 3D run `auto` is `unbounded`, and on a calibrated
/// 3D run the key changes nothing.
#[test]
fn fallback_windows_bound_a_run_without_anchors() {
    let n = 400usize;
    let irt: Vec<f32> = (0..n)
        .map(|i| {
            if i % 97 == 5 {
                f32::NAN
            } else {
                i as f32 * 0.25
            }
        })
        .collect();
    let pred: Vec<Option<f64>> = (0..n)
        .map(|i| (i % 50 != 7).then_some(0.7 + i as f64 * 0.001))
        .collect();
    let mz: Vec<f64> = (0..n).map(|i| 400.0 + i as f64).collect();
    let z: Vec<i32> = (0..n).map(|i| 2 + (i % 2) as i32).collect();
    let prec = scratch("fb_prec.parquet");
    write_table(
        &prec,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::F32("predicted_irt".into(), irt.clone()),
            Col::F64("precursor_mz".into(), mz.clone()),
            Col::I32("charge".into(), z.clone()),
            Col::OptF64("predicted_im".into(), pred.clone()),
        ],
    )
    .unwrap();
    // `confident`: every row a confident target on a line (a calibrated run); otherwise
    // nothing under the 1% cut (a run without anchors).
    let seed = |tag: &str, confident: bool, with_im: bool| {
        let path = scratch(&format!("fb_seed_{tag}.parquet"));
        let mut cols = vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::U32("base_peptide_id".into(), (0..n as u32).collect()),
            Col::F64(
                "spectrum_q".into(),
                vec![if confident { 0.001 } else { 0.4 }; n],
            ),
            Col::F64("score".into(), (0..n).map(|i| i as f64).collect()),
            Col::F64(
                "observed_rt".into(),
                (0..n).map(|i| 300.0 + 3.0 * i as f64).collect(),
            ),
            Col::Str("label".into(), vec!["target".to_string(); n]),
            Col::F64("precursor_mz".into(), mz.clone()),
            Col::I32("charge".into(), z.clone()),
        ];
        if with_im {
            cols.push(Col::OptF64("observed_im".into(), vec![Some(0.9); n]));
        }
        write_table(&path, cols).unwrap();
        path
    };
    let run_with = |tag: &str, seed_path: &str, cfg: &RtImTrainConfig| {
        let windows = scratch(&format!("fb_windows_{tag}.parquet"));
        let cal = scratch(&format!("fb_cal_{tag}.json"));
        let out = run_in_memory(RtImTrainParams {
            precursor_span: None,
            seed_psms: seed_path,
            library_precursors: &prec,
            out_windows: &windows,
            out_cal: &cal,
            cfg,
            config_hash: "test",
            im_window_floor: None,
            im_anchor_q: None,
            im_psms: None,
            anchor_irt_from_seed: false,
        });
        out.map(|(_, kept)| {
            let cal_json: serde_json::Value = mumdia_io::json::read_json(&cal).unwrap();
            (
                kept.expect("no NaN bound"),
                cal_json,
                std::fs::read(&windows).unwrap(),
            )
        })
    };
    let default = RtImTrainConfig::default();
    let unbounded = RtImTrainConfig {
        fallback_windows: FallbackWindows::Unbounded,
        ..RtImTrainConfig::default()
    };
    let library = RtImTrainConfig {
        fallback_windows: FallbackWindows::Library,
        ..RtImTrainConfig::default()
    };
    let empty_4d = seed("empty_4d", false, true);

    // Unbounded: unbounded RT, no 1/K0 window, no fallback keys.
    let (kept, cal, _) = run_with("unbounded", &empty_4d, &unbounded).unwrap();
    assert_eq!(cal["calibration_status"], INSUFFICIENT_ANCHORS_STATUS);
    assert_eq!(cal["method"], "unavailable");
    assert_eq!(cal["im_method"], "unavailable");
    assert!(cal.get("rt_fallback").is_none());
    assert!(kept.rt_lo.iter().all(|v| *v == f64::NEG_INFINITY));
    assert!(!kept.has_im());
    assert!(!kept.library_fallback);

    // Library: bounded RT around the map, the library's 1/K0 +/- the fallback width, and
    // the windows handed to extract say so (it halves its default windows in flight).
    let (kept, cal, _) = run_with("library", &empty_4d, &library).unwrap();
    assert!(kept.library_fallback);
    assert_eq!(cal["calibration_status"], FALLBACK_LIBRARY_STATUS);
    assert_eq!(cal["method"], "library_range");
    assert_eq!(cal["rt_fallback"]["mode"], "library");
    assert_eq!(cal["rt_fallback"]["fallback_windows"], "library");
    let seed_rt: Vec<f64> = (0..n).map(|i| 300.0 + 3.0 * i as f64).collect();
    let m = library_range_map(&irt, &seed_rt, library.fallback_rt_gradient_fraction).unwrap();
    assert_eq!(cal["w_rt"].as_f64(), Some(m.half_width));
    let mut last = f64::NEG_INFINITY;
    for (i, &x) in irt.iter().enumerate() {
        if !x.is_finite() {
            // A row without an iRT keeps the documented whole-gradient sentinel.
            assert!(kept.rt_cal[i].is_nan() && kept.rt_lo[i] == f64::NEG_INFINITY);
            continue;
        }
        let c = kept.rt_cal[i];
        assert!(c > last, "row {i}: the map keeps the iRT order");
        last = c;
        assert_eq!(c, m.slope * x as f64 + m.intercept);
        assert_eq!(
            (kept.rt_lo[i], kept.rt_hi[i]),
            (c - m.half_width, c + m.half_width)
        );
    }
    assert_eq!(cal["im_method"], "library_uncalibrated");
    assert_eq!(cal["w_im_sizing"], IM_FALLBACK_SIZING);
    assert_eq!(cal["w_im"].as_f64(), Some(library.fallback_im_window));
    let (lo, hi) = (kept.im_lo.as_ref().unwrap(), kept.im_hi.as_ref().unwrap());
    for (i, p) in pred.iter().enumerate() {
        match *p {
            None => assert!(lo[i] == f32::NEG_INFINITY && hi[i] == f32::INFINITY),
            Some(p) => {
                assert!((lo[i] as f64 - (p - 0.07)).abs() < 1e-6, "row {i}");
                assert!((hi[i] as f64 - (p + 0.07)).abs() < 1e-6, "row {i}");
            }
        }
    }

    // Default `auto` on a run with 1/K0: the library windows, byte for byte, with the
    // setting that resolved to them recorded.
    let (_, cal_lib, bytes_lib) = run_with("library_again", &empty_4d, &library).unwrap();
    let (_, mut cal_auto, bytes_auto) = run_with("auto_4d", &empty_4d, &default).unwrap();
    assert_eq!(bytes_auto, bytes_lib);
    assert_eq!(cal_auto["rt_fallback"]["fallback_windows"], "auto");
    cal_auto["rt_fallback"]["fallback_windows"] = "library".into();
    assert_eq!(cal_auto, cal_lib);

    // Default `auto` on a run without 1/K0: unbounded, byte for byte.
    let empty_3d = seed("empty_3d", false, false);
    let (kept, cal_auto, bytes_auto) = run_with("auto_3d", &empty_3d, &default).unwrap();
    let (_, cal_unb, bytes_unb) = run_with("unbounded_3d", &empty_3d, &unbounded).unwrap();
    assert_eq!(cal_auto["calibration_status"], INSUFFICIENT_ANCHORS_STATUS);
    assert!(cal_auto.get("rt_fallback").is_none());
    assert!(kept.rt_lo.iter().all(|v| *v == f64::NEG_INFINITY));
    assert_eq!((bytes_auto, cal_auto), (bytes_unb, cal_unb));

    // Refuse: the stage fails and names the key.
    let refuse = RtImTrainConfig {
        fallback_windows: FallbackWindows::Refuse,
        ..RtImTrainConfig::default()
    };
    let err = run_with("refuse", &empty_4d, &refuse).err().unwrap();
    assert!(
        err.to_string().contains("fallback_windows = refuse"),
        "{err}"
    );

    // A calibrated 3D run: the key changes nothing, byte for byte.
    let calibrated_3d = seed("calibrated_3d", true, false);
    let (_, cal_d, bytes_d) = run_with("cal_default", &calibrated_3d, &default).unwrap();
    let (kept_l, cal_l, bytes_l) = run_with("cal_library", &calibrated_3d, &library).unwrap();
    assert!(
        !kept_l.library_fallback,
        "a calibrated run is not a fallback"
    );
    assert_eq!(bytes_d, bytes_l);
    assert_eq!(cal_d, cal_l);
    assert_ne!(cal_d["calibration_status"], FALLBACK_LIBRARY_STATUS);
}

#[test]
fn unavailable_calibration_emits_unbounded_window_and_nan_prediction() {
    let (cal, lo, hi) = candidate_window(None, None);
    assert!(cal.is_nan());
    assert_eq!(lo, f64::NEG_INFINITY);
    assert_eq!(hi, f64::INFINITY);

    assert_eq!(
        candidate_window(Some(300.0), Some(120.0)),
        (300.0, 180.0, 420.0)
    );
}

/// A seed of `n` confident target anchors (plus a decoy and an unconfident row, which
/// the fit must skip) and a library of `n + 5` rows, both with iRT columns and with the
/// peptidoform and charge the composition correction reads: odd rows are charge 3 and
/// elute 30 s later, and every residue past ten adds 5 s. The library's last row is a
/// 1,000-residue peptidoform, whose shift only the correction's clamp bounds.
fn anchors_and_library(dir: &std::path::Path, n: usize) -> (String, String) {
    let seed = dir.join("seed.parquet").to_str().unwrap().to_string();
    let lib = dir.join("lib.parquet").to_str().unwrap().to_string();
    let m = n + 2;
    let charge = |i: usize| if i % 2 == 1 { 3 } else { 2 };
    let len = |i: usize| 8 + i % 5;
    let pform = |len: usize| format!("{}K", "A".repeat(len - 1));
    let irt: Vec<f32> = (0..m).map(|i| (i as f32) * 0.7 + 3.0).collect();
    let rt: Vec<f64> = (0..m)
        .map(|i| {
            100.0
                + 12.0 * (i as f64 * 0.7 + 3.0)
                + ((i * 37 % 11) as f64 - 5.0) * 4.0
                + if charge(i) == 3 { 30.0 } else { 0.0 }
                + 5.0 * (len(i) as f64 - 10.0)
        })
        .collect();
    let mut label = vec!["target".to_string(); m];
    label[n] = "decoy".to_string();
    let mut q = vec![0.001; m];
    q[n + 1] = 0.5;
    write_table(
        &seed,
        vec![
            Col::U32("candidate_id".into(), (0..m as u32).collect()),
            Col::U32("base_peptide_id".into(), (0..m as u32).collect()),
            Col::F64("spectrum_q".into(), q),
            Col::F64("score".into(), (0..m).map(|i| 10.0 + i as f64).collect()),
            Col::F64("observed_rt".into(), rt),
            Col::Str("label".into(), label),
            Col::F32("predicted_irt".into(), irt),
            Col::Str(
                "peptidoform".into(),
                (0..m).map(|i| pform(len(i))).collect(),
            ),
            Col::I32("charge".into(), (0..m).map(charge).collect()),
        ],
    )
    .unwrap();
    write_table(
        &lib,
        vec![
            Col::U32("candidate_id".into(), (0..(n + 5) as u32).collect()),
            Col::F32(
                "predicted_irt".into(),
                (0..n + 5)
                    .map(|i| if i == 3 { f32::NAN } else { i as f32 * 0.9 })
                    .collect(),
            ),
            Col::Str(
                "peptidoform".into(),
                (0..n + 5)
                    .map(|i| pform(if i == n + 4 { 1000 } else { len(i) }))
                    .collect(),
            ),
            Col::I32("charge".into(), (0..n + 5).map(charge).collect()),
        ],
    )
    .unwrap();
    (seed, lib)
}

#[test]
fn composition_features_and_huber_fit() {
    let f = composition_features("AAGLATM[Oxidation]ISTHKR", 3);
    assert_eq!(f, [1.0, 1.0, 0.0, 13.0, 1.0, 1.0, 1.0]);
    let g = composition_features("C(UniMod:4)PEPTIDEK", 4);
    assert_eq!(g, [1.0, 0.0, 1.0, 9.0, 0.0, 0.0, 0.0]);
    // An imported library's decoy has its target's features: the marker's letters are
    // not residues (D, E, C, O, Y used to add five to the length).
    assert_eq!(
        composition_features("DECOY_RKHTSIM[Oxidation]TALGAA", 3),
        composition_features("RKHTSIM[Oxidation]TALGAA", 3)
    );
    assert_eq!(composition_features("DECOY_KEDITPEP", 2)[3], 8.0);
    // Met-ox is the whole bracket text: Kynurenine (UniMod:351) and Nitro (UniMod:354)
    // are not UniMod:35, and Dioxidation is not Oxidation.
    assert_eq!(composition_features("PEPW(UniMod:351)K", 2)[6], 0.0);
    assert_eq!(composition_features("PEPY(UniMod:354)K", 2)[6], 0.0);
    assert_eq!(composition_features("PEPM[Dioxidation]K", 2)[6], 0.0);
    assert_eq!(
        composition_features("M(UniMod:35)PEPM(UniMod:35)K", 2)[6],
        2.0
    );
    // a terminal group is no residue; the C-terminal K/R is not internal, an earlier one is
    assert_eq!(
        composition_features("[Acetyl]-KPEPHR", 2),
        [1.0, 0.0, 0.0, 6.0, 1.0, 1.0, 0.0]
    );
    assert_eq!(composition_features("", 2)[3..], [0.0; 4]);
    // y = -3 * charge3 - 6 * charge4 + 0.2 * length, with two gross outliers
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..90usize {
        let z = 2 + (i % 3) as i32;
        let len = 7 + (i % 13);
        let row = [
            1.0,
            f64::from(u8::from(z == 3)),
            f64::from(u8::from(z >= 4)),
            len as f64,
            (i % 2) as f64,
            ((i / 2) % 2) as f64,
            ((i / 4) % 2) as f64,
        ];
        let mut v = -3.0 * row[1] - 6.0 * row[2] + 0.2 * row[3];
        if i == 10 || i == 50 {
            v += 60.0;
        }
        x.push(row);
        y.push(v);
    }
    let b = huber_fit(&x, &y).unwrap();
    // a column carried by too few anchors is not fitted
    let mut xs = x.clone();
    for (i, r) in xs.iter_mut().enumerate() {
        r[2] = f64::from(u8::from(i < 3)); // only 3 "charge 4" anchors
    }
    let bs = huber_fit(&drop_sparse_columns(xs, MIN_ANCHORS_PER_TERM), &y).unwrap();
    assert!(bs[2].abs() < 1e-3, "{bs:?}");
    assert!(
        (b[1] + 3.0).abs() < 0.1 && (b[2] + 6.0).abs() < 0.1 && (b[3] - 0.2).abs() < 0.02,
        "{b:?}"
    );
}

#[test]
fn the_local_window_widens_only_the_side_and_region_whose_anchors_need_it() {
    // 400 anchors over calibrated RT 0..400 with symmetric +-3 s residuals, except the
    // last 50 (RT > 350), which elute 10-30 s late: the order-losing gradient end.
    let n = 400;
    let cal: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let resid: Vec<f64> = (0..n)
        .map(|i| {
            if i >= 350 {
                10.0 + ((i * 7) % 21) as f64
            } else {
                ((i * 13) % 7) as f64 - 3.0
            }
        })
        .collect();
    let w_rt = 4.5;
    let lw = LocalWindow::fit(&cal, &resid, 40, 0.9, 1.0, w_rt, 120.0).unwrap();
    // mid-gradient: both sides stay the global width (widen-only floor)
    let (l, r) = lw.at(150.0);
    assert_eq!((l, r), (w_rt, w_rt));
    // gradient end: the late side widens to the anchors' upper quantile, the early side not
    let (l, r) = lw.at(399.0);
    assert_eq!(l, w_rt);
    assert!(r > 20.0, "late side {r}");
    // beyond the grid the end values are held
    assert_eq!(lw.at(1e6), lw.at(399.0));
    // the cap binds
    let capped = LocalWindow::fit(&cal, &resid, 40, 0.9, 1.0, w_rt, 12.0).unwrap();
    assert_eq!(capped.at(399.0).1, 12.0);
}

#[test]
fn a_seed_short_of_anchors_relaxes_the_cut_and_then_reports_short() {
    // 60 target base peptides: 10 at q 0.005, 25 more at 0.015, 25 more at 0.04, plus
    // decoys at every cut, which never count. Duplicate rows of one peptide count once.
    let seed = scratch("plan_anchors_seed.parquet");
    let mut base = Vec::new();
    let mut q = Vec::new();
    let mut label = Vec::new();
    for i in 0..60u32 {
        let qi = if i < 10 {
            0.005
        } else if i < 35 {
            0.015
        } else {
            0.04
        };
        for (l, b) in [("target", i), ("target", i), ("decoy", 1000 + i)] {
            base.push(b);
            q.push(qi);
            label.push(l.to_string());
        }
    }
    let n = base.len();
    write_table(
        &seed,
        vec![
            Col::U32("base_peptide_id".into(), base),
            Col::F64("spectrum_q".into(), q),
            Col::F64("score".into(), vec![1.0; n]),
            Col::F64("observed_rt".into(), vec![100.0; n]),
            Col::Str("label".into(), label),
        ],
    )
    .unwrap();
    let plan = |need: usize, ladder: Vec<f64>| {
        let cfg = RtImTrainConfig {
            min_seed_for_calibration: need,
            anchor_q_ladder: ladder,
            ..Default::default()
        };
        plan_anchors(&seed, &cfg).unwrap()
    };
    let p = plan(10, vec![0.02, 0.05]);
    assert_eq!((p.q_train, p.n_anchors, p.sufficient), (0.01, 10, true));
    let p = plan(30, vec![0.02, 0.05]);
    assert_eq!((p.q_train, p.n_anchors, p.sufficient), (0.02, 35, true));
    let p = plan(50, vec![0.02, 0.05]);
    assert_eq!((p.q_train, p.n_anchors, p.sufficient), (0.05, 60, true));
    let p = plan(61, vec![0.02, 0.05]);
    assert_eq!((p.q_train, p.n_anchors, p.sufficient), (0.05, 60, false));
    // An empty ladder keeps the strict cut; a rung below q_train is ignored.
    let p = plan(30, vec![]);
    assert_eq!((p.q_train, p.n_anchors, p.sufficient), (0.01, 10, false));
    let p = plan(30, vec![0.005, 0.02]);
    assert_eq!((p.q_train, p.n_anchors, p.sufficient), (0.02, 35, true));
}

/// `relax_im_mass_anchors`: the 1/K0 anchors and the mass calibrants follow the anchor
/// cut only when the retention-time cut relaxed, and only with the key on; the seed's
/// in-memory rule (`plan_from_best_q`) is `plan_anchors`' on the same rows.
#[test]
fn the_im_and_mass_anchors_relax_only_when_the_rt_cut_relaxes() {
    // 10 target base peptides at q 0.005, 25 at 0.015.
    let best_q: HashMap<u32, f64> = (0..35u32)
        .map(|b| (b, if b < 10 { 0.005 } else { 0.015 }))
        .collect();
    let cfg = |need: usize, on: bool| RtImTrainConfig {
        min_seed_for_calibration: need,
        relax_im_mass_anchors: on,
        ..Default::default()
    };
    // Enough anchors at q_train: nothing relaxes, the IM anchors keep the seed's cut.
    let reached = plan_from_best_q(&best_q, &cfg(10, true));
    assert_eq!((reached.q_train, reached.sufficient), (0.01, true));
    assert_eq!(relaxed_cut(&cfg(10, true), &reached), None);
    assert_eq!(im_anchor_q(&cfg(10, true), &reached, 0.01), Some(0.01));
    // Short at q_train, enough at 0.02: the RT cut relaxes and the others follow.
    let relaxed = plan_from_best_q(&best_q, &cfg(30, true));
    assert_eq!((relaxed.q_train, relaxed.n_anchors), (0.02, 35));
    assert_eq!(relaxed_cut(&cfg(30, true), &relaxed), Some(0.02));
    assert_eq!(im_anchor_q(&cfg(30, true), &relaxed, 0.01), None);
    // Short even at the last rung: the anchored RT calibration is skipped, and the
    // others keep the seed's cut rather than widen to that rung.
    let short = plan_from_best_q(&best_q, &cfg(100, true));
    assert_eq!((short.q_train, short.sufficient), (0.05, false));
    assert_eq!(relaxed_cut(&cfg(100, true), &short), None);
    assert_eq!(im_anchor_q(&cfg(100, true), &short, 0.01), Some(0.01));
    // The key off restores the seed's own cut.
    assert_eq!(relaxed_cut(&cfg(30, false), &relaxed), None);
    assert_eq!(im_anchor_q(&cfg(30, false), &relaxed, 0.01), Some(0.01));
}

#[test]
fn one_fit_applied_writes_what_the_whole_stage_writes() {
    // The grouped path fits once per run and applies the fit to every band; each band
    // used to run the whole stage. Same windows bytes and the same cal.json, under the
    // default, the held-out sizing, the adaptive window and a linear fit, and for too
    // few anchors.
    let dir = std::env::temp_dir().join(format!("mumdia_rt_fit_apply_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let holdout = RtImTrainConfig {
        window_holdout_frac: 0.3,
        ..Default::default()
    };
    let adaptive = RtImTrainConfig {
        adaptive_rt_window: true,
        ..Default::default()
    };
    let linear = RtImTrainConfig {
        calibration_method: CalibrationMethod::Linear,
        ..Default::default()
    };
    let local = RtImTrainConfig {
        local_window_anchors: 60,
        ..Default::default()
    };
    let x_filter = RtImTrainConfig {
        anchor_x_filter: true,
        ..Default::default()
    };
    for (tag, cfg, n) in [
        ("default", RtImTrainConfig::default(), 400usize),
        ("holdout", holdout, 400),
        ("adaptive", adaptive, 400),
        ("local", local, 400),
        ("linear", linear, 400),
        ("x_filter", x_filter, 400),
        ("few", RtImTrainConfig::default(), 20),
        ("one", RtImTrainConfig::default(), 1),
    ] {
        let sub = dir.join(tag);
        std::fs::create_dir_all(&sub).unwrap();
        let (seed, lib) = anchors_and_library(&sub, n);
        let out = |name: &str| sub.join(name).to_str().unwrap().to_string();
        run(RtImTrainParams {
            precursor_span: None,
            seed_psms: &seed,
            library_precursors: &lib,
            out_windows: &out("w_run.parquet"),
            out_cal: &out("cal_run.json"),
            cfg: &cfg,
            config_hash: "h",
            im_window_floor: None,
            im_anchor_q: None,
            im_psms: None,
            anchor_irt_from_seed: true,
        })
        .unwrap();
        let fit = fit_from_seed(&seed, &cfg).unwrap();
        apply_in_memory(
            &fit,
            &ApplyParams {
                precursor_span: None,
                library_precursors: &lib,
                out_windows: &out("w_apply.parquet"),
                out_cal: &out("cal_apply.json"),
                cfg: &cfg,
                config_hash: "h",
                im_window_floor: None,
                im_psms: None,
            },
        )
        .unwrap();
        assert_eq!(
            std::fs::read(out("w_run.parquet")).unwrap(),
            std::fs::read(out("w_apply.parquet")).unwrap(),
            "{tag}: the windows differ"
        );
        assert_eq!(
            std::fs::read(out("cal_run.json")).unwrap(),
            std::fs::read(out("cal_apply.json")).unwrap(),
            "{tag}: cal.json differs"
        );
        assert_eq!(
            fit.n_train(),
            n,
            "{tag}: the decoy and the unconfident row are not anchors"
        );
        // The composition correction, on by default from 50 anchors: every row's centre
        // is the curve plus that row's own shift, clamped at three half-widths.
        let Some(beta) = fit.composition.as_ref() else {
            assert!(n < 50, "{tag}: no composition correction on {n} anchors");
            continue;
        };
        assert!(
            (beta[1] - 30.0).abs() < 5.0,
            "{tag}: charge-3 term {}",
            beta[1]
        );
        let t = TableFile::open(&lib).unwrap();
        let (irt, charge) = (t.f32("predicted_irt").unwrap(), t.i32("charge").unwrap());
        let pform = t.str("peptidoform").unwrap();
        let shift = |i: usize| -> f64 {
            let f = composition_features(&pform[i], charge[i]);
            (0..7).map(|c| f[c] * beta[c]).sum()
        };
        let cap = 3.0 * fit.w_rt.unwrap_or(f64::INFINITY);
        assert!(
            shift(n + 4).abs() > cap,
            "{tag}: the clamp is not exercised"
        );
        let cal = TableFile::open(&out("w_run.parquet"))
            .unwrap()
            .f64("rt_pred_cal")
            .unwrap();
        for (i, got) in cal.iter().enumerate() {
            if irt[i].is_nan() {
                assert!(got.is_nan(), "{tag}: row {i} has no iRT to calibrate");
                continue;
            }
            let want = fit.predict(irt[i] as f64) + shift(i).clamp(-cap, cap);
            assert_eq!(got.to_bits(), want.to_bits(), "{tag}: row {i}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `seed_anchor_bound` counts what `plan_anchors` counts at `q_train`, and the fit never
/// keeps more: it also drops anchors without a finite iRT. The grouped run's early
/// refusal of unbounded windows rests on this bound, so it can never refuse a seed whose
/// fit would have bounded windows.
#[test]
fn the_seed_anchor_bound_counts_what_plan_anchors_counts_and_bounds_the_fit() {
    let dir = std::env::temp_dir().join(format!("mumdia_rt_bound_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // Six target anchors at q 0.001; the decoy and the row at q 0.5 do not count.
    let (seed, lib) = anchors_and_library(&dir, 6);
    let cfg = RtImTrainConfig {
        anchor_q_ladder: Vec::new(),
        ..RtImTrainConfig::default()
    };
    let bound = seed_anchor_bound(&seed, cfg.q_train).unwrap();
    assert_eq!(bound, 6);
    assert_eq!(bound, plan_anchors(&seed, &cfg).unwrap().n_anchors);
    // A cut at or below every anchor's q leaves none: the comparison is strict, as in
    // `fit_anchors`.
    assert_eq!(seed_anchor_bound(&seed, 0.001).unwrap(), 0);
    assert_eq!(seed_anchor_bound(&seed, 1.0).unwrap(), 7);
    // The seed's own iRT is finite for every anchor: the shared fit keeps all six.
    assert_eq!(fit_from_seed(&seed, &cfg).unwrap().n_train(), 6);

    let out = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let fit_on = |lib: &str, tag: &str| -> usize {
        let (w, c) = (
            out(&format!("w_{tag}.parquet")),
            out(&format!("c_{tag}.json")),
        );
        run_in_memory(RtImTrainParams {
            precursor_span: None,
            seed_psms: &seed,
            library_precursors: lib,
            out_windows: &w,
            out_cal: &c,
            cfg: &cfg,
            config_hash: "h",
            im_window_floor: None,
            im_anchor_q: None,
            im_psms: None,
            anchor_irt_from_seed: false,
        })
        .unwrap();
        let cal: serde_json::Value = mumdia_io::json::read_json(&c).unwrap();
        cal["n_train"].as_u64().unwrap() as usize
    };
    // The helper's library has no finite iRT for candidate 3: the fit keeps five.
    assert_eq!(fit_on(&lib, "lib"), 5);
    // A library with a finite iRT for one anchor only: the bound is six, the fit has one,
    // which is the case the grouped run's second, exact check exists for.
    let sparse = out("lib_sparse.parquet");
    write_table(
        &sparse,
        vec![
            Col::U32("candidate_id".into(), (0..11u32).collect()),
            Col::F32(
                "predicted_irt".into(),
                (0..11)
                    .map(|i| if i == 0 { 1.0 } else { f32::NAN })
                    .collect(),
            ),
        ],
    )
    .unwrap();
    let n_sparse = fit_on(&sparse, "sparse");
    assert_eq!(n_sparse, 1);
    assert!(windows_unbounded(n_sparse) && !windows_unbounded(bound));
    let _ = std::fs::remove_dir_all(&dir);
}

/// `anchor_x_filter` drops the anchors with an absurd predicted iRT before the fit, the
/// window sizing and the residuals use them, so the windows are those of the clean
/// anchors alone and cal.json records how many it dropped. Off, every anchor is fitted
/// and cal.json has no such key. A grouped run's shared fit is filtered the same way.
#[test]
fn the_anchor_x_filter_fits_the_clean_anchors_and_records_the_count() {
    let dir = std::env::temp_dir().join(format!("mumdia_rt_xfilter_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    // A curved 2000-3500 s gradient (a straight line survives any grid) plus three
    // anchors whose predicted iRT is absurd, as a multi-head refit produced on HYE.
    let n = 400usize;
    let f = |x: f64| 2000.0 + (x - 2000.0).powi(2) / 1500.0;
    let mut irt: Vec<f32> = (0..n).map(|i| 2000.0 + 3.75 * i as f32).collect();
    let mut rt: Vec<f64> = irt
        .iter()
        .enumerate()
        .map(|(i, x)| f(*x as f64) + ((i * 7919) % 11) as f64 - 5.0)
        .collect();
    irt.extend([-170_000.0, 375_000.0, 90_000.0]);
    rt.extend([2500.0, 3400.0, 3000.0]);
    let seed = |name: &str, m: usize| {
        let p = path(name);
        write_table(
            &p,
            vec![
                Col::U32("candidate_id".into(), (0..m as u32).collect()),
                Col::U32("base_peptide_id".into(), (0..m as u32).collect()),
                Col::F64("spectrum_q".into(), vec![0.001; m]),
                Col::F64("score".into(), (0..m).map(|i| 10.0 + i as f64).collect()),
                Col::F64("observed_rt".into(), rt[..m].to_vec()),
                Col::Str("label".into(), vec!["target".to_string(); m]),
                Col::F32("predicted_irt".into(), irt[..m].to_vec()),
            ],
        )
        .unwrap();
        p
    };
    let dirty = seed("dirty.parquet", n + 3);
    let clean = seed("clean.parquet", n);
    let lib = path("lib.parquet");
    write_table(
        &lib,
        vec![
            Col::U32("candidate_id".into(), (0..600u32).collect()),
            Col::F32(
                "predicted_irt".into(),
                (0..600).map(|i| 1900.0 + 3.0 * i as f32).collect(),
            ),
        ],
    )
    .unwrap();
    let unfiltered = RtImTrainConfig {
        anchor_x_filter: false,
        ..Default::default()
    };
    let filtered = RtImTrainConfig::default();
    assert!(filtered.anchor_x_filter);
    let stage = |seed: &str, cfg: &RtImTrainConfig, tag: &str| {
        let (windows, cal) = (
            path(&format!("w_{tag}.parquet")),
            path(&format!("cal_{tag}.json")),
        );
        run(RtImTrainParams {
            precursor_span: None,
            seed_psms: seed,
            library_precursors: &lib,
            out_windows: &windows,
            out_cal: &cal,
            cfg,
            config_hash: "h",
            im_window_floor: None,
            im_anchor_q: None,
            im_psms: None,
            anchor_irt_from_seed: true,
        })
        .unwrap();
        let cal: serde_json::Value = mumdia_io::json::read_json(&cal).unwrap();
        (std::fs::read(&windows).unwrap(), cal)
    };
    let (w_clean, cal_clean) = stage(&clean, &unfiltered, "clean");
    let (w_plain, cal_plain) = stage(&dirty, &unfiltered, "plain");
    let (w_filtered, cal_filtered) = stage(&dirty, &filtered, "filtered");
    let (w_clean_on, cal_clean_on) = stage(&clean, &filtered, "clean_on");
    assert_eq!(cal_plain["n_train"], n + 3);
    assert!(cal_plain.get("n_rt_outliers_removed").is_none());
    assert!(cal_clean.get("n_rt_outliers_removed").is_none());
    assert_ne!(w_plain, w_clean, "the absurd anchors distort the plain fit");
    assert_eq!(cal_filtered["n_rt_outliers_removed"], 3);
    assert_eq!(cal_filtered["n_train"], n);
    assert_eq!(cal_filtered["w_rt"], cal_clean["w_rt"]);
    assert_eq!(
        w_filtered, w_clean,
        "the filtered fit is the fit on the clean anchors"
    );
    // On clean anchors the filter removes nothing and changes nothing, cal.json included.
    assert_eq!(w_clean_on, w_clean);
    assert_eq!(cal_clean_on, cal_clean);
    let fit = fit_from_seed(&dirty, &filtered).unwrap();
    assert_eq!(fit.n_train(), n);
    assert_eq!(fit.n_rt_outliers_removed, 3);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn library_irt_widens_v3_f32_predicted_im_with_nulls() {
    let dir = std::env::temp_dir().join(format!("mumdia_rt_im_f32_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p_v2 = dir.join("prec_v2.parquet").to_string_lossy().into_owned();
    let p_v3 = dir.join("prec_v3.parquet").to_string_lossy().into_owned();
    let im_f32 = vec![Some(0.8125f32), None, Some(1.1875f32)];
    let im_f64: Vec<Option<f64>> = im_f32.iter().map(|o| o.map(f64::from)).collect();
    write_table(
        &p_v2,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1, 2]),
            Col::F32("predicted_irt".into(), vec![10.0, 20.0, 30.0]),
            Col::OptF64("predicted_im".into(), im_f64),
        ],
    )
    .unwrap();
    write_table(
        &p_v3,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1, 2]),
            Col::F32("predicted_irt".into(), vec![10.0, 20.0, 30.0]),
            Col::OptF32("predicted_im".into(), im_f32),
        ],
    )
    .unwrap();
    let a = library_irt(&p_v2, None, true).unwrap().im.unwrap();
    let b = library_irt(&p_v3, None, true).unwrap().im.unwrap();
    assert_eq!(a.len(), b.len());
    assert_eq!(a[0].to_bits(), b[0].to_bits());
    assert!(a[1].is_nan() && b[1].is_nan());
    assert_eq!(a[2].to_bits(), b[2].to_bits());
    let _ = std::fs::remove_dir_all(&dir);
}
