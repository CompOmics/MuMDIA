//! The `localise` stage over the runs of an experiment (docs/36_ptm_localisation.md
//! section 5).
//!
//! Every run is analysed up to its log-likelihoods first, so that one temperature serves all
//! of them (fitted on the pooled runs under `"auto"`), and the per-run tables are then written
//! as [`super::run`] writes them. With `localise.combine_runs` the runs are then combined:
//!
//! 1. every run's confident target apexes are aligned onto a reference run by the
//!    binned-median curves of the second pass (`second_pass::alignment`);
//! 2. the peaks of one precursor (localised modification, the peptidoform without it, its
//!    count, label and charge) are clustered across runs on the aligned scale: in order of
//!    descending representative score, a peak joins the first consensus peak without a peak
//!    of its run whose anchor's apex lies inside its aligned elution bounds or whose bounds
//!    hold its apex (and, where both apex 1/K0 are known, lies within
//!    `localise.im_half_width` of it), and otherwise starts one; a run where the precursor is
//!    absent, or observed only at another retention time, contributes nothing to that
//!    consensus peak;
//! 3. the log-likelihoods of the runs whose peak joined are summed hypothesis by hypothesis
//!    (runs in source order; a run whose hypothesis list differs is left out), and the
//!    posterior is their softmax at the peak's own temperature: the experiment temperature
//!    times the square root of the number of runs summed into that peak (the geometric mean
//!    of independent runs, a factor of 1, and of runs that repeat each other's evidence, the
//!    number of runs). The experiment temperature is fitted on the consensus peaks as the run
//!    temperature is on the run peaks, each at its own factor, with its prior centred on the
//!    run temperature, so a peak one run observed is called as that run called it. A number
//!    in `localise.experiment_temperature` is the temperature of every consensus peak, as
//!    given;
//! 4. `localisation_experiment.parquet` holds one row per consensus peak, with the false
//!    localisation rates over the consensus peaks.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Instant;

use anyhow::{bail, Result};
use arrow::array::{Array, Float64Array, UInt32Array};
use mumdia_core::config::LocaliseConfig;
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{
    require_no_nulls, write_table_chunked_hashed, Col, StrBatch, TableFile, WRITE_TABLE_CHUNK_ROWS,
};
use serde_json::json;
use tracing::info;

use super::{
    analyse, calibrate, call_status, finish, flr_of, hypotheses, hypothesis_text_flat, im_apart,
    model, placement_ratio, rates_at, share, site_string_u16, status, str_batch_value, write,
    write_deferred, CombineRun, DeferredRun, LocaliseParams, LocaliseSummary, Temperature,
};

/// Inputs of [`run_experiment`].
pub struct ExperimentLocaliseParams<'a> {
    /// One entry per run, each with its own `source`, spectra and output table. Every entry
    /// carries the same configuration.
    pub runs: Vec<LocaliseParams<'a>>,
    /// Where the experiment-level table goes; `None` writes none.
    pub out: Option<&'a str>,
    pub config_hash: &'a str,
}

/// What [`run_experiment`] found.
pub struct ExperimentLocaliseSummary {
    pub runs: Vec<LocaliseSummary>,
    /// The run temperature, shared by every run.
    pub temperature: f64,
    pub combined: Option<CombineSummary>,
}

/// What the combination wrote.
pub struct CombineSummary {
    pub written: Written,
    pub consensus_peaks: u64,
    /// Target consensus peaks with a real choice of site, and of them localised.
    pub with_a_choice: u64,
    pub localised: u64,
    /// The experiment temperature: under `"auto"` a consensus peak's own is this times the
    /// square root of the runs summed into it.
    pub temperature: f64,
}

/// The factor on the experiment temperature for a consensus peak that sums `runs` runs: the
/// square root of their number under `"auto"`, 1 for a temperature given as a number, which
/// is every consensus peak's as given.
fn temperature_factor(runs: usize, fixed: bool) -> f64 {
    if fixed {
        1.0
    } else {
        (runs.max(1) as f64).sqrt()
    }
}

/// Run the stage on every run of an experiment and combine them. See the module
/// documentation.
pub fn run_experiment(p: ExperimentLocaliseParams) -> Result<ExperimentLocaliseSummary> {
    let t0 = Instant::now();
    let Some(first) = p.runs.first() else {
        bail!("localise: an experiment needs at least one run");
    };
    let cfg = first.cfg;
    let need_combine = p.out.is_some() && cfg.combine_runs && p.runs.len() > 1;

    // Fast Path A1: single run (never re-reads scored.parquet, never combines).
    if p.runs.len() == 1 {
        let mut a = analyse(&p.runs[0], &std::sync::Mutex::new(None))?;
        let temp = match cfg.fixed_temperature() {
            Some(t) => Temperature::fixed(t),
            None => calibrate::fit_runs(&[&a], 1.0),
        };
        finish(&mut a, cfg, temp.value);
        let ms = a.analyse_ms;
        let summary = write(&a, &p.runs[0], &temp, ms)?;
        return Ok(ExperimentLocaliseSummary {
            runs: vec![summary],
            temperature: temp.value,
            combined: None,
        });
    }

    let threads = rayon::current_num_threads().max(1);
    let base_plan = crate::sched::resolve_for_host(0, p.runs.len(), threads);

    let (temp, runs, combine_runs) = if let Some(t) = cfg.fixed_temperature() {
        // Fast Path A2: fixed temperature (stream runs bounded by measured peak, never re-reads
        // scored.parquet). Note: if run 0 is RT-sorted and a later run is unsorted (rare
        // fallback to `load_ms2`), `run_first_alone` could underestimate that run's peak.
        let temp = Temperature::fixed(t);
        let proteins = std::sync::Mutex::new(None);
        let run_one = |r: &LocaliseParams| -> Result<(LocaliseSummary, Option<CombineRun>)> {
            info!(scored = r.scored, "localise: reading the evidence of a run");
            let mut a = analyse(r, &proteins)?;
            finish(&mut a, cfg, temp.value);
            let ms = a.analyse_ms;
            let summary = write(&a, r, &temp, ms)?;
            let comb = need_combine.then(|| a.into_combine_run());
            Ok((summary, comb))
        };
        let pairs = crate::sched::run_first_alone(
            base_plan,
            threads,
            "localise",
            "localise",
            &p.runs,
            run_one,
            |plan, rest| plan.map_pooled(rest, run_one),
        )?;
        drop(proteins);
        let mut runs = Vec::with_capacity(pairs.len());
        let mut combine_runs = if need_combine {
            Vec::with_capacity(pairs.len())
        } else {
            Vec::new()
        };
        for (summary, comb) in pairs {
            runs.push(summary);
            if let Some(c) = comb {
                combine_runs.push(c);
            }
        }
        (temp, runs, combine_runs)
    } else {
        // Streaming Auto-Temperature Path B: compact per-run sidecars during calibration, then
        // re-stream each run's scored.parquet once to write localisation.parquet.
        let proteins = std::sync::Mutex::new(None);
        let multi_mod = cfg.mods.len() > 1;
        let analyse_one = |r: &LocaliseParams| -> Result<DeferredRun> {
            info!(scored = r.scored, "localise: reading the evidence of a run");
            let a = analyse(r, &proteins)?;
            a.into_deferred(multi_mod)
        };
        let mut loop1_plan = base_plan;
        let deferred = crate::sched::run_first_alone(
            base_plan,
            threads,
            "localise",
            "localise",
            &p.runs,
            analyse_one,
            |plan, rest| {
                loop1_plan = plan;
                plan.map_pooled(rest, analyse_one)
            },
        )?;
        drop(proteins);

        // Pooled run temperature calibration matching `calibrate::fit_runs`, directly over
        // flat `hyp_sites` with zero `Vec<Vec<usize>>` inflation.
        let mut elig: Vec<(usize, usize, f64)> = Vec::new();
        for (ri, def) in deferred.iter().enumerate() {
            for (pi, pk) in def.combine.peaks.iter().enumerate() {
                if !pk.decoy && def.calls[pi].status == status::SCORED && pk.n_real >= 2 {
                    let sdi_share = f64::from(pk.n_sdi_observed) / f64::from(pk.n_sdi.max(1));
                    elig.push((ri, pi, sdi_share));
                }
            }
        }
        let mut shares: Vec<f64> = elig.iter().map(|&(_, _, s)| s).collect();
        let cut = if shares.is_empty() {
            0.0
        } else {
            let k = ((shares.len() as f64 * calibrate::SUBSET_SHARE).ceil() as usize)
                .clamp(1, shares.len());
            let (_, &mut val, _) = shares
                .select_nth_unstable_by(k - 1, |a, b| crate::stats::cmp_desc_nan_last_f64(*a, *b));
            val
        };
        drop(shares);
        let cal: Vec<calibrate::CalPeak> = elig
            .iter()
            .map(|&(ri, pi, sdi_share)| {
                let pk = &deferred[ri].combine.peaks[pi];
                let (wrong_real, wrong_decoy) = pk.error_shares();
                let max_ll = if sdi_share >= cut {
                    calibrate::max_ll_of(&pk.ll)
                } else {
                    f64::NEG_INFINITY
                };
                calibrate::CalPeak {
                    ll: &pk.ll,
                    max_ll,
                    hyps_flat: &pk.hyp_sites,
                    k: pk.n_sites,
                    on_decoy: &pk.on_decoy,
                    n_slots: pk.split.n_slots(),
                    wrong_real,
                    wrong_decoy,
                    sdi_share,
                    scale: 1.0,
                }
            })
            .collect();
        let f = calibrate::fit(&cal, 1.0);
        drop(cal);
        drop(elig);
        let temp = Temperature {
            value: f.temperature,
            fit: Some(f),
        };

        let slots: Vec<std::sync::Mutex<Option<DeferredRun>>> = deferred
            .into_iter()
            .map(|d| std::sync::Mutex::new(Some(d)))
            .collect();
        let indices: Vec<usize> = (0..p.runs.len()).collect();
        let finish_one = |&i: &usize| -> Result<(LocaliseSummary, Option<CombineRun>)> {
            let mut def = slots[i]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .expect("each run index processed once");
            def.finish(cfg, temp.value);
            let summary = write_deferred(&def, &p.runs[i], &temp)?;
            let comb = need_combine.then(|| def.into_combine_run());
            Ok((summary, comb))
        };
        let pairs = loop1_plan.map_pooled(&indices, finish_one)?;
        drop(slots);
        let mut runs = Vec::with_capacity(pairs.len());
        let mut combine_runs = if need_combine {
            Vec::with_capacity(pairs.len())
        } else {
            Vec::new()
        };
        for (summary, comb) in pairs {
            runs.push(summary);
            if let Some(c) = comb {
                combine_runs.push(c);
            }
        }
        (temp, runs, combine_runs)
    };

    let combined = match p.out {
        Some(out) if need_combine => Some(combine(
            &combine_runs,
            &p.runs,
            out,
            cfg,
            &temp,
            p.config_hash,
            t0,
        )?),
        _ => None,
    };
    Ok(ExperimentLocaliseSummary {
        runs,
        temperature: temp.value,
        combined,
    })
}

/// One run's peak, placed on the reference run's retention-time scale.
struct Observation {
    run: usize,
    peak: usize,
    apex: f64,
    lo: f64,
    hi: f64,
    score: f64,
    /// The peak's apex 1/K0, where known.
    im: Option<f64>,
}

/// One consensus peak.
struct Consensus {
    /// The anchor: the highest-scoring observation, `(run, peak)`.
    anchor: (usize, usize),
    /// Every observation, `(run, peak)`, in run order.
    members: Vec<(usize, usize)>,
    /// The runs whose log-likelihoods were summed, in run order.
    summed: Vec<usize>,
    /// Their site-determining ions, and how many were present.
    sdi: (u32, u32),
    /// The anchor's apex on the reference scale.
    rt: f64,
    ll: Vec<f64>,
    /// Index of the member whose hypotheses `ll` is over (the anchor when it was scored).
    hyps_of: Option<(usize, usize)>,
    best: Option<usize>,
    min_site_prob: Option<f64>,
    post: Vec<f64>,
    site_prob: Vec<f64>,
    status: &'static str,
    delta_loglik: Option<f64>,
    flr_model: Option<f64>,
    flr_decoy: Option<f64>,
}

/// The confident target apexes `(source, candidate_id, apex_rt)` of a run's scored table.
fn confident_apexes(p: &LocaliseParams, source: u32) -> Result<Vec<(u32, u32, f64)>> {
    let t = TableFile::open(p.scored)?;
    let q_col = if t.has_column("run_psm_q") {
        "run_psm_q"
    } else {
        "q_value"
    };
    let has_source = t.has_column("source");
    let mut cols = vec!["candidate_id", "label", "apex_rt", q_col];
    if has_source {
        cols.push("source");
    }
    let reader = t.batches_dict(Some(&cols), WRITE_TABLE_CHUNK_ROWS, &["label"])?;
    let schema = reader.schema();
    let cid_i = schema.index_of("candidate_id")?;
    let label_i = schema.index_of("label")?;
    let apex_i = schema.index_of("apex_rt")?;
    let q_i = schema.index_of(q_col)?;
    let src_i = has_source.then(|| schema.index_of("source")).transpose()?;
    let mut out = Vec::new();
    let mut row_offset = 0usize;
    for batch in reader {
        let batch = batch?;
        let cid_col = batch.column(cid_i);
        let label_col = batch.column(label_i);
        let apex_col = batch.column(apex_i);
        let q_col_arr = batch.column(q_i);
        require_no_nulls(cid_col.as_ref(), "candidate_id", p.scored, row_offset)?;
        require_no_nulls(label_col.as_ref(), "label", p.scored, row_offset)?;
        let cid_arr = cid_col
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'candidate_id' is not u32 in {}", p.scored))?;
        let label_view = StrBatch::of(label_col)
            .ok_or_else(|| anyhow::anyhow!("column 'label' is not utf8 in {}", p.scored))?;
        let apex_arr = apex_col
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'apex_rt' is not f64 in {}", p.scored))?;
        let q_arr = q_col_arr
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow::anyhow!("column '{q_col}' is not f64 in {}", p.scored))?;
        let src_arr =
            match src_i {
                Some(i) => {
                    let col = batch.column(i);
                    require_no_nulls(col.as_ref(), "source", p.scored, row_offset)?;
                    Some(col.as_any().downcast_ref::<UInt32Array>().ok_or_else(|| {
                        anyhow::anyhow!("column 'source' is not u32 in {}", p.scored)
                    })?)
                }
                None => None,
            };
        for k in 0..batch.num_rows() {
            let row_src = src_arr.map_or(source, |a| a.value(k));
            if row_src != source {
                continue;
            }
            let lbl = str_batch_value(&label_view, k, "label", p.scored, row_offset)?;
            if lbl != "target" {
                continue;
            }
            let q = if q_arr.is_null(k) {
                f64::NAN
            } else {
                q_arr.value(k)
            };
            let rt = if apex_arr.is_null(k) {
                f64::NAN
            } else {
                apex_arr.value(k)
            };
            if q <= 0.01 && rt.is_finite() {
                out.push((source, cid_arr.value(k), rt));
            }
        }
        row_offset += batch.num_rows();
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn combine(
    runs: &[CombineRun],
    params: &[LocaliseParams],
    out: &str,
    cfg: &LocaliseConfig,
    temp: &Temperature,
    config_hash: &str,
    t0: Instant,
) -> Result<CombineSummary> {
    // --- every run on the reference run's retention-time scale ---
    let mut obs: Vec<(u32, u32, f64)> = Vec::new();
    for (run, p) in runs.iter().zip(params) {
        obs.extend(confident_apexes(p, run.source)?);
    }
    let (reference, curves) = crate::stages::second_pass::alignment(&obs);
    let to_ref = |source: u32, x: f64| curves.get(&source).map_or(x, |c| c.map(x));

    // --- the peaks of each precursor, across runs ---
    type Key = (usize, String, usize, bool, i32);
    let mut by_key: BTreeMap<Key, Vec<Observation>> = BTreeMap::new();
    for (ri, run) in runs.iter().enumerate() {
        for (pi, pk) in run.peaks.iter().enumerate() {
            let key = (pk.modi, pk.base.clone(), pk.n_sites, pk.decoy, pk.charge);
            let apex = to_ref(run.source, pk.apex_rt);
            let (lo, hi) = match pk.bounds {
                Some((l, h)) => (to_ref(run.source, l), to_ref(run.source, h)),
                None => (apex - cfg.peak_rt_tol_s, apex + cfg.peak_rt_tol_s),
            };
            by_key.entry(key).or_default().push(Observation {
                run: ri,
                peak: pi,
                apex,
                lo: lo.min(apex),
                hi: hi.max(apex),
                score: pk.score,
                im: pk.im,
            });
        }
    }
    let mut cons: Vec<Consensus> = Vec::new();
    for (_, mut o) in by_key {
        o.sort_by(|a, b| {
            crate::stats::cmp_desc_nan_last_f64(a.score, b.score)
                .then(a.run.cmp(&b.run))
                .then(a.peak.cmp(&b.peak))
        });
        let mut clusters: Vec<Vec<usize>> = Vec::new();
        for (oi, x) in o.iter().enumerate() {
            let join = clusters.iter().position(|c| {
                let an = &o[c[0]];
                !c.iter().any(|&m| o[m].run == x.run)
                    && ((an.lo <= x.apex && x.apex <= an.hi)
                        || (x.lo <= an.apex && an.apex <= x.hi))
                    // co-eluting isomers separated in ion mobility are two consensus peaks
                    && !im_apart(an.im, x.im, cfg.im_half_width)
            });
            match join {
                Some(ci) => clusters[ci].push(oi),
                None => clusters.push(vec![oi]),
            }
        }
        for c in clusters {
            let an = &o[c[0]];
            let mut members: Vec<(usize, usize)> =
                c.iter().map(|&m| (o[m].run, o[m].peak)).collect();
            members.sort_unstable();
            let anchor = (an.run, an.peak);
            // the hypotheses the sum is over: the anchor's, else the first scored member's
            let scored = |&(r, p): &(usize, usize)| !runs[r].peaks[p].ll.is_empty();
            let hyps_of = if scored(&anchor) {
                Some(anchor)
            } else {
                members.iter().copied().find(|m| scored(m))
            };
            let mut ll: Vec<f64> = Vec::new();
            let mut summed: Vec<usize> = Vec::new();
            let mut sdi = (0u32, 0u32);
            if let Some((hr, hp)) = hyps_of {
                let ref_pk = &runs[hr].peaks[hp];
                ll = vec![0.0; ref_pk.n_hyps()];
                for &(r, p) in &members {
                    let pk = &runs[r].peaks[p];
                    if pk.ll.is_empty()
                        || pk.n_sites != ref_pk.n_sites
                        || pk.hyp_sites != ref_pk.hyp_sites
                    {
                        continue;
                    }
                    for (v, x) in ll.iter_mut().zip(&pk.ll) {
                        *v += x;
                    }
                    summed.push(r);
                    sdi.0 += pk.n_sdi;
                    sdi.1 += pk.n_sdi_observed;
                }
            }
            cons.push(Consensus {
                anchor,
                members,
                summed,
                sdi,
                rt: an.apex,
                ll,
                hyps_of,
                best: None,
                min_site_prob: None,
                post: Vec::new(),
                site_prob: Vec::new(),
                status: "",
                delta_loglik: None,
                flr_model: None,
                flr_decoy: None,
            });
        }
    }
    let peak_of = |c: &Consensus| {
        let (r, p) = c.hyps_of.unwrap_or(c.anchor);
        &runs[r].peaks[p]
    };

    // --- the experiment temperature ---
    // A consensus peak's temperature is the experiment temperature times the square root of
    // the runs summed into it: the run temperature if the runs' evidence were independent,
    // that times the number of runs if every run repeated the same evidence, and the
    // geometric mean of the two. The factor is the peak's own. One temperature at the mean
    // number of runs flattened the peaks one run observed (they lost calls their run had
    // made) and left the peaks every run observed overconfident.
    let fixed = cfg.fixed_experiment_temperature();
    let factor = |c: &Consensus| temperature_factor(c.summed.len(), fixed.is_some());
    let xtemp = match fixed {
        Some(t) => Temperature::fixed(t),
        None => {
            let elig: Vec<&Consensus> = cons
                .iter()
                .filter(|c| {
                    let pk = peak_of(c);
                    !c.ll.is_empty() && !pk.decoy && pk.n_real >= 2
                })
                .collect();
            let cal: Vec<calibrate::CalPeak> = elig
                .iter()
                .map(|c| {
                    let pk = peak_of(c);
                    let (wrong_real, wrong_decoy) = pk.error_shares();
                    calibrate::CalPeak {
                        ll: &c.ll,
                        max_ll: calibrate::max_ll_of(&c.ll),
                        hyps_flat: &pk.hyp_sites,
                        k: pk.n_sites,
                        on_decoy: &pk.on_decoy,
                        n_slots: pk.split.n_slots(),
                        wrong_real,
                        wrong_decoy,
                        sdi_share: f64::from(c.sdi.1) / f64::from(c.sdi.0.max(1)),
                        scale: factor(c),
                    }
                })
                .collect();
            let f = calibrate::fit(&cal, temp.value);
            drop(cal);
            Temperature {
                value: f.temperature,
                fit: Some(f),
            }
        }
    };

    // --- the calls ---
    let factors: Vec<f64> = cons.iter().map(factor).collect();
    for (c, factor) in cons.iter_mut().zip(factors) {
        let (r, p) = c.hyps_of.unwrap_or(c.anchor);
        let pk = &runs[r].peaks[p];
        if c.ll.is_empty() {
            // nothing scored: the anchor's own outcome (fixed by the sequence, too many
            // placements, or no spectra)
            if let Some(a) = &runs[c.anchor.0].peaks[c.anchor.1].unscored {
                c.status = a.status;
                c.best = a.best;
                c.min_site_prob = a.min_site_prob;
                c.post = a.post.clone();
                c.site_prob = a.site_prob.clone();
            }
            continue;
        }
        let call = model::call_flat(
            &c.ll,
            &pk.hyp_sites,
            pk.n_sites,
            pk.split.n_slots(),
            xtemp.value * factor,
        );
        c.delta_loglik = Some(model::delta_loglik(&c.ll, call.best));
        c.status = call_status(pk.on_decoy[call.best], call.min_site_prob, cfg.threshold);
        c.best = Some(call.best);
        c.min_site_prob = Some(call.min_site_prob);
        c.post = call.post;
        c.site_prob = call.site_prob;
    }
    // --- false localisation rates over the target consensus peaks with a real choice ---
    let flr_idx: Vec<usize> = (0..cons.len())
        .filter(|&i| {
            let c = &cons[i];
            let pk = peak_of(c);
            !c.ll.is_empty() && !pk.decoy && pk.n_real >= 2
        })
        .collect();
    let ratio = placement_ratio(flr_idx.iter().map(|&i| peak_of(&cons[i]).error_shares()));
    let flr = flr_of(
        flr_idx.iter().map(|&i| {
            let c = &cons[i];
            let joint = c.best.and_then(|b| c.post.get(b).copied());
            (c.min_site_prob, joint, c.status)
        }),
        ratio,
    );
    for (k, &i) in flr_idx.iter().enumerate() {
        cons[i].flr_model = Some(flr[k].0);
        cons[i].flr_decoy = flr[k].1;
    }

    // --- the table (chunked) ---
    let n = cons.len();
    let mut best_sites_buf: Vec<usize> = Vec::new();
    let written = write_table_chunked_hashed(out, n, |range| {
        let cap = range.len();
        let mut c_mod = Vec::with_capacity(cap);
        let mut c_pf = Vec::with_capacity(cap);
        let mut c_charge = Vec::with_capacity(cap);
        let mut c_label = Vec::with_capacity(cap);
        let mut c_protein = Vec::with_capacity(cap);
        let mut c_rt = Vec::with_capacity(cap);
        let mut c_nruns = Vec::with_capacity(cap);
        let mut c_nobs = Vec::with_capacity(cap);
        let mut c_runs = Vec::with_capacity(cap);
        let mut c_nhyp = Vec::with_capacity(cap);
        let mut c_best = Vec::with_capacity(cap);
        let mut c_sites = Vec::with_capacity(cap);
        let mut c_min = Vec::with_capacity(cap);
        let mut c_loc = Vec::with_capacity(cap);
        let mut c_ondecoy = Vec::with_capacity(cap);
        let mut c_dll = Vec::with_capacity(cap);
        let mut c_flrm = Vec::with_capacity(cap);
        let mut c_flrd = Vec::with_capacity(cap);
        let mut c_status = Vec::with_capacity(cap);
        let mut c_hyps = Vec::with_capacity(cap);
        let mut c_ll = Vec::with_capacity(cap);
        let start = range.start;
        let end = range.end;
        for c in &cons[start..end] {
            let (ar, ap) = c.anchor;
            let anchor_pk = &runs[ar].peaks[ap];
            let pk = peak_of(c);
            let name = &cfg.mods[pk.modi];
            c_mod.push(name.clone());
            c_pf.push(anchor_pk.pform.clone());
            c_charge.push(anchor_pk.charge);
            c_label.push(if anchor_pk.decoy { "decoy" } else { "target" }.to_string());
            c_protein.push(anchor_pk.protein.clone());
            c_rt.push(c.rt);
            c_nruns.push(c.summed.len() as u32);
            c_nobs.push(c.members.len() as u32);
            let mut runs_str = String::with_capacity(c.members.len() * 8);
            for (k, &(r, p)) in c.members.iter().enumerate() {
                if k > 0 {
                    runs_str.push(';');
                }
                let _ = write!(runs_str, "{}:{p}", runs[r].source);
            }
            c_runs.push(runs_str);
            c_nhyp.push(pk.n_hyps() as u32);
            c_min.push(c.min_site_prob);
            c_dll.push(c.delta_loglik);
            c_flrm.push(c.flr_model);
            c_flrd.push(c.flr_decoy);
            c_status.push(c.status.to_string());
            match c.best {
                Some(b) if !c.post.is_empty() => {
                    best_sites_buf.clear();
                    best_sites_buf.extend(pk.hyp_slice(b).iter().map(|&s| s as usize));
                    c_best.push(Some(hypotheses::render(
                        &pk.pform,
                        &pk.split,
                        name,
                        &best_sites_buf,
                    )));
                    c_sites.push(Some(site_string_u16(
                        &pk.split,
                        &pk.positions,
                        &c.site_prob,
                    )));
                    c_loc.push(matches!(c.status, status::LOCALISED | status::UNAMBIGUOUS));
                    c_ondecoy.push(pk.on_decoy[b]);
                }
                _ => {
                    c_best.push(None);
                    c_sites.push(None);
                    c_loc.push(false);
                    c_ondecoy.push(false);
                }
            }
            if c.ll.is_empty() {
                c_hyps.push(None);
                c_ll.push(Vec::new());
            } else {
                c_hyps.push(Some(hypothesis_text_flat(
                    &pk.split,
                    &pk.hyp_sites,
                    pk.n_sites,
                )));
                c_ll.push(c.ll.clone());
            }
        }
        Ok(vec![
            Col::U32(
                "consensus_peak_id".into(),
                (start as u32..end as u32).collect(),
            ),
            Col::Str("localised_mod".into(), c_mod),
            Col::Str("peptidoform".into(), c_pf),
            Col::I32("charge".into(), c_charge),
            Col::Str("label".into(), c_label),
            Col::Str("protein".into(), c_protein),
            Col::F64("consensus_rt".into(), c_rt),
            Col::U32("n_runs".into(), c_nruns),
            Col::U32("n_runs_observed".into(), c_nobs),
            Col::Str("runs".into(), c_runs),
            Col::U32("n_hypotheses".into(), c_nhyp),
            Col::OptStr("best_site_peptidoform".into(), c_best),
            Col::OptStr("site_probabilities".into(), c_sites),
            Col::OptF64("min_site_prob".into(), c_min),
            Col::Bool("localised".into(), c_loc),
            Col::Bool("on_decoy_residue".into(), c_ondecoy),
            Col::OptF64("delta_loglik".into(), c_dll),
            Col::OptF64("site_flr_model".into(), c_flrm),
            Col::OptF64("site_flr_decoy".into(), c_flrd),
            Col::Str("status".into(), c_status),
            Col::OptStr("hypothesis_sites".into(), c_hyps),
            Col::ListF64("hypothesis_loglik".into(), c_ll),
        ])
    })?;
    let with_a_choice = flr_idx.len() as u64;
    let localised = flr_idx
        .iter()
        .filter(|&&i| cons[i].status == status::LOCALISED)
        .count() as u64;
    let at_threshold = rates_at(
        cfg.threshold,
        flr_idx.iter().map(|&i| {
            let c = &cons[i];
            (c.min_site_prob, c.flr_model, c.flr_decoy)
        }),
    );
    let runs_summed = |k: usize| {
        flr_idx
            .iter()
            .filter(|&&i| cons[i].summed.len() == k)
            .count()
    };
    let mut by_runs = BTreeMap::new();
    for k in 1..=runs.len() {
        let v = runs_summed(k);
        if v > 0 {
            by_runs.insert(k.to_string(), v);
        }
    }
    let mut stats = BTreeMap::new();
    stats.insert("consensus_peaks".into(), json!(n));
    stats.insert(
        "target_consensus_peaks".into(),
        json!(cons.iter().filter(|c| !peak_of(c).decoy).count()),
    );
    stats.insert("with_a_choice".into(), json!(with_a_choice));
    stats.insert("localised".into(), json!(localised));
    stats.insert(
        "localisation_rate".into(),
        json!(share(localised, with_a_choice)),
    );
    stats.insert(
        "site_flr_model_at_threshold".into(),
        json!(at_threshold.map(|f| f.0)),
    );
    stats.insert(
        "site_flr_decoy_at_threshold".into(),
        json!(at_threshold.and_then(|f| f.1)),
    );
    stats.insert("candidate_to_decoy_residue_ratio".into(), json!(ratio));
    stats.insert("with_a_choice_by_runs_summed".into(), json!(by_runs));
    stats.insert("reference_source".into(), json!(reference));
    stats.insert(
        "aligned_sources".into(),
        json!(curves.keys().collect::<Vec<_>>()),
    );
    stats.insert("run_temperature".into(), temp.report());
    let mut xreport = xtemp.report();
    if fixed.is_none() {
        // a consensus peak's temperature is `value` times the square root of its `n_runs`
        xreport["per_peak"] = json!("value * sqrt(n_runs)");
    }
    stats.insert("experiment_temperature".into(), xreport);
    let elapsed = t0.elapsed().as_millis();
    ArtifactReport {
        logical_name: artifact::LOCALISATION_EXPERIMENT.0.to_string(),
        schema_name: artifact::LOCALISATION_EXPERIMENT.0.to_string(),
        schema_version: artifact::LOCALISATION_EXPERIMENT.1,
        stage: "localise".to_string(),
        rows: written.rows,
        content_hash: written.content_hash.clone(),
        params: json!({
            "config_hash": config_hash,
            "runs": params.iter().map(|p| p.out).collect::<Vec<_>>(),
            "mods": cfg.mods,
            "threshold": cfg.threshold,
            "experiment_temperature": cfg
                .fixed_experiment_temperature()
                .map_or(json!("auto"), |t| json!(t)),
        }),
        stats,
        // v2: each consensus peak at the experiment temperature times the square root of its
        // own number of runs.
        model_identity: Some("localise-combined-loglik-v2".to_string()),
        elapsed_ms: elapsed,
    }
    .write_for(out)?;
    info!(
        out,
        consensus_peaks = n,
        with_a_choice,
        localised,
        temperature = xtemp.value,
        "localise: experiment-level done"
    );
    Ok(CombineSummary {
        written,
        consensus_peaks: n as u64,
        with_a_choice,
        localised,
        temperature: xtemp.value,
    })
}
