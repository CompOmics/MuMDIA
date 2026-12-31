//! Two-pass streaming prefilter for Stage F `mumdia rescore` (`RS-01`).
//!
//! Eliminates the unfiltered `N x (32..40)` `FeatureMatrix` allocation and eager
//! `log_seed_hyperscore` scan while staying bit-identical to `rescoring::prefilter_scores`.

use std::time::Instant;

use anyhow::Result;
use mumdia_io::table::TableFile;
use rayon::prelude::*;
use tracing::{info, warn};

use crate::rescoring::{
    desc_nan_last_key, fit_prefilter_fold_by, fold_assignment, prefilter_confident_targets,
    prefilter_decoy_cut_threshold, prefilter_decoys_kept, FeatureMatrix, FoldModel, LbfgsConfig,
    LbfgsWorkspace,
};

use super::meta::{KeepMask, MaskRef};
use super::{
    for_each_feature_batch_open, prefilter_columns, refuse_row_disagreement, RescoreParams,
    PREFILTER_MIN_DECOYS, PREFILTER_SEED_COLUMN,
};

const PREFILTER_MAX_TRAIN_ROWS: usize = 400_000;
const PREFILTER_NUM_ITER: usize = 3;
const SCORE_CHUNK: usize = 2048;

/// Outcome of [`stream_prefilter_scores`].
pub(super) enum StreamPrefilter {
    Scores(Vec<f64>),
    Skip(&'static str),
}

enum FoldAssign {
    U8(Vec<u8>),
    U32(Vec<u32>),
}

impl FoldAssign {
    #[inline]
    fn get(&self, i: usize) -> usize {
        match self {
            FoldAssign::U8(v) => usize::from(v[i]),
            FoldAssign::U32(v) => v[i] as usize,
        }
    }
}

/// The rows `rescore.prefilter_keep_decoys` keeps, packed into a [`KeepMask`], or `None`
/// when the prefilter cannot run; the rescore then keeps every PSM and logs why.
#[cfg(test)]
pub(super) fn prefilter_mask(
    p: &RescoreParams,
    available: &[String],
    is_decoy: &[bool],
    base: &[u32],
    prelim: &[f64],
    total_rows: usize,
) -> Result<Option<KeepMask>> {
    let tables: Vec<TableFile> = p
        .competed
        .iter()
        .map(|path| TableFile::open(path))
        .collect::<Result<_>>()?;
    prefilter_mask_open(
        &tables, p, available, is_decoy, base, prelim, total_rows, None,
    )
}

/// [`prefilter_mask`] reusing already-open [`TableFile`] handles.
#[allow(clippy::too_many_arguments)]
pub(super) fn prefilter_mask_open(
    tables: &[TableFile],
    p: &RescoreParams,
    available: &[String],
    is_decoy: &[bool],
    base: &[u32],
    prelim: &[f64],
    total_rows: usize,
    base_keep: Option<MaskRef<'_>>,
) -> Result<Option<KeepMask>> {
    if total_rows < p.cfg.prefilter_min_psms {
        info!(
            psms = total_rows,
            prefilter_min_psms = p.cfg.prefilter_min_psms,
            "rescore: prefilter not applied to a pool below rescore.prefilter_min_psms"
        );
        return Ok(None);
    }
    let wanted = prefilter_columns(p.cfg, available);
    let cols: Vec<String> = wanted
        .iter()
        .filter(|n| available.contains(n))
        .cloned()
        .collect();
    if cols.len() < wanted.len() {
        warn!(
            missing = wanted.len() - cols.len(),
            used = cols.len(),
            "rescore: prefilter columns the competed table does not carry are skipped"
        );
    }
    let skip = |why: &str| {
        warn!("rescore: prefilter not applied ({why}); every PSM goes to the classifier");
        Ok(None)
    };
    let n_dec = is_decoy.iter().filter(|&&d| d).count();
    if prefilter_decoys_kept(n_dec, p.cfg.prefilter_keep_decoys)
        < p.cfg.min_train_decoys.max(PREFILTER_MIN_DECOYS)
    {
        return skip(
            "the cut would keep fewer decoys than rescore.min_train_decoys, and 100 at least",
        );
    }
    if cols.is_empty() {
        return skip("none of its feature columns is in the competed table");
    }
    if prelim.iter().any(|v| !v.is_finite()) {
        return skip("a non-finite prelim_score");
    }
    let t = Instant::now();
    let has_seed = available.iter().any(|a| a == PREFILTER_SEED_COLUMN);
    let scores = match stream_prefilter_scores_open(
        tables,
        &cols,
        has_seed,
        is_decoy,
        base,
        prelim,
        p.cfg.folds,
        PREFILTER_MAX_TRAIN_ROWS,
        PREFILTER_NUM_ITER,
        p.cfg.train_fdr,
        base_keep,
    )? {
        StreamPrefilter::Scores(s) => s,
        StreamPrefilter::Skip(why) => return skip(why),
    };
    if scores.len() != is_decoy.len() || scores.iter().any(|s| !s.is_finite()) {
        return skip("the prefilter model gave a score that is not a finite number");
    }
    let cut = prefilter_decoy_cut_threshold(&scores, is_decoy, p.cfg.prefilter_keep_decoys);
    let mask = match cut {
        Some((cut_key, cut_idx)) => KeepMask::from_predicate_par(scores.len(), |i| {
            (desc_nan_last_key(scores[i]), i as u32) <= (cut_key, cut_idx)
        }),
        None => KeepMask::from_predicate_par(scores.len(), |_| false),
    };
    drop(scores);
    info!(
        features = cols.len(),
        elapsed_ms = t.elapsed().as_millis() as u64,
        "rescore: prefilter model fitted out of fold"
    );
    Ok(Some(mask))
}

/// 2-pass streaming out-of-fold prefilter scoring, bit-identical to
/// `crate::rescoring::prefilter_scores`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn stream_prefilter_scores(
    competed: &[String],
    cols: &[String],
    has_seed: bool,
    is_decoy: &[bool],
    fold_key: &[u32],
    init_score: &[f64],
    folds: usize,
    max_train_rows: usize,
    num_iter: usize,
    train_fdr: f64,
) -> Result<StreamPrefilter> {
    let tables: Vec<TableFile> = competed
        .iter()
        .map(|path| TableFile::open(path))
        .collect::<Result<_>>()?;
    stream_prefilter_scores_open(
        &tables,
        cols,
        has_seed,
        is_decoy,
        fold_key,
        init_score,
        folds,
        max_train_rows,
        num_iter,
        train_fdr,
        None,
    )
}

/// [`stream_prefilter_scores`] reusing already-open [`TableFile`] handles.
#[allow(clippy::too_many_arguments)]
pub(super) fn stream_prefilter_scores_open(
    tables: &[TableFile],
    cols: &[String],
    has_seed: bool,
    is_decoy: &[bool],
    fold_key: &[u32],
    init_score: &[f64],
    folds: usize,
    max_train_rows: usize,
    num_iter: usize,
    train_fdr: f64,
    base_keep: Option<MaskRef<'_>>,
) -> Result<StreamPrefilter> {
    let total_rows = is_decoy.len();
    if total_rows == 0 {
        return Ok(StreamPrefilter::Scores(Vec::new()));
    }
    assert!(
        total_rows <= u32::MAX as usize,
        "prefilter_scores: {total_rows} rows exceeds the u32 row index"
    );
    assert_eq!(fold_key.len(), total_rows, "prefilter_scores: fold keys");
    assert_eq!(
        init_score.len(),
        total_rows,
        "prefilter_scores: initial scores"
    );

    let folds = folds.max(2);
    let fold_of: Vec<u32> = fold_assignment(fold_key, folds);
    let mut fold_counts = vec![0usize; folds];
    for &f in &fold_of {
        fold_counts[f as usize] += 1;
    }
    let outside_len: Vec<usize> = fold_counts.iter().map(|&c| total_rows - c).collect();
    let any_outside_empty = outside_len.contains(&0);
    let strides: Vec<usize> = outside_len
        .iter()
        .map(|&len| len.div_ceil(max_train_rows.max(1)).max(1))
        .collect();

    // Build deduplicated ascending `sample_rows` and per-fold local training indices in one
    // linear pass over `fold_of` (zero `outside: Vec<u32>` allocation).
    let mut sample_rows: Vec<u32> = Vec::new();
    let mut fold_train_local: Vec<Vec<u32>> = vec![Vec::new(); folds];
    if !any_outside_empty {
        let mut outside_pos = vec![0usize; folds];
        for (i, &fi_u32) in fold_of.iter().enumerate() {
            let fi = fi_u32 as usize;
            let mut lid: Option<u32> = None;
            for (f, (&stride, out_pos)) in strides.iter().zip(outside_pos.iter_mut()).enumerate() {
                if f == fi {
                    continue;
                }
                let pos = *out_pos;
                *out_pos = pos + 1;
                if pos.is_multiple_of(stride) {
                    let id = match lid {
                        Some(existing) => existing,
                        None => {
                            let new_id = sample_rows.len() as u32;
                            sample_rows.push(i as u32);
                            lid = Some(new_id);
                            new_id
                        }
                    };
                    fold_train_local[f].push(id);
                }
            }
        }
    }

    // Pass A: gather only `sample_rows` while validating total row count and finiteness.
    let nf = cols.len();
    let mut sample_mat = FeatureMatrix::with_capacity(sample_rows.len(), nf);
    let mut row_buf = vec![0.0f32; nf];
    let mut next_sample = 0usize;
    let mut rows_seen = 0usize;
    let mut has_non_finite = false;
    for_each_feature_batch_open(tables, cols, base_keep, |b| {
        rows_seen += b.rows;
        if !has_non_finite && b.first_non_finite().is_some() {
            has_non_finite = true;
        }
        if !has_non_finite {
            let batch_end = b.first_row + b.rows;
            while next_sample < sample_rows.len() && (sample_rows[next_sample] as usize) < batch_end
            {
                let g = sample_rows[next_sample] as usize;
                b.row_into(g - b.first_row, &mut row_buf);
                sample_mat.push_row(&row_buf);
                next_sample += 1;
            }
        }
        Ok(())
    })?;
    refuse_row_disagreement("the prefilter matrix", rows_seen, total_rows)?;
    if has_non_finite {
        return Ok(StreamPrefilter::Skip(
            "a non-finite value in its feature columns",
        ));
    }
    if any_outside_empty {
        return Ok(StreamPrefilter::Skip(
            "too few confident targets in a fold to fit on",
        ));
    }
    let sample_mat = sample_mat.finish()?;
    debug_assert_eq!(sample_mat.rows(), sample_rows.len());

    // Fit each fold's linear model on the compact sample matrix.
    let mut ws = LbfgsWorkspace::new(nf);
    let mut models: Vec<Option<FoldModel>> = (0..folds).map(|_| None).collect();
    let mut failed_folds: Vec<usize> = Vec::new();
    for (f, train_local) in fold_train_local.iter().enumerate() {
        let row_at = |k: usize| sample_mat.row(train_local[k] as usize);
        let fit = fit_prefilter_fold_by(
            nf,
            train_local.len(),
            &row_at,
            |k| is_decoy[sample_rows[train_local[k] as usize] as usize],
            |k| init_score[sample_rows[train_local[k] as usize] as usize],
            train_fdr,
            num_iter,
            &LbfgsConfig::PREFILTER,
            &mut ws,
        );
        match fit {
            Some(m) => models[f] = Some(m),
            None => failed_folds.push(f),
        }
    }

    // Lazy single-cell fallback: read `log_seed_hyperscore` only when a fold fails to fit.
    if !failed_folds.is_empty() {
        let seed: Option<Vec<f64>> = if has_seed {
            let mut buf = Vec::with_capacity(total_rows);
            let mut bad = false;
            for_each_feature_batch_open(
                tables,
                &[PREFILTER_SEED_COLUMN.to_string()],
                base_keep,
                |b| {
                    if !bad {
                        if b.first_non_finite().is_some() {
                            bad = true;
                        } else {
                            for k in 0..b.rows {
                                buf.push(b.value(0, k) as f64);
                            }
                        }
                    }
                    Ok(())
                },
            )?;
            (buf.len() == total_rows && !bad).then_some(buf)
        } else {
            None
        };

        let mut enriched_per_fold: Vec<(usize, &'static str, Vec<u32>)> =
            Vec::with_capacity(failed_folds.len());
        let mut extra_rows: Vec<u32> = Vec::new();
        for &f in &failed_folds {
            let train_idx: Vec<u32> = fold_train_local[f]
                .iter()
                .map(|&lid| sample_rows[lid as usize])
                .collect();
            let Some((start, enriched)) = prefilter_confident_targets(
                init_score,
                seed.as_deref(),
                is_decoy,
                &fold_of,
                f as u32,
                outside_len[f],
                train_idx,
                strides[f],
            ) else {
                drop(seed);
                return Ok(StreamPrefilter::Skip(
                    "too few confident targets in a fold to fit on",
                ));
            };
            for &g in &enriched {
                if sample_rows.binary_search(&g).is_err() {
                    extra_rows.push(g);
                }
            }
            enriched_per_fold.push((f, start, enriched));
        }

        extra_rows.sort_unstable();
        extra_rows.dedup();
        let mut extra_mat = FeatureMatrix::with_capacity(extra_rows.len(), nf);
        if !extra_rows.is_empty() {
            let mut next_extra = 0usize;
            for_each_feature_batch_open(tables, cols, base_keep, |b| {
                let batch_end = b.first_row + b.rows;
                while next_extra < extra_rows.len() && (extra_rows[next_extra] as usize) < batch_end
                {
                    let g = extra_rows[next_extra] as usize;
                    b.row_into(g - b.first_row, &mut row_buf);
                    extra_mat.push_row(&row_buf);
                    next_extra += 1;
                }
                Ok(())
            })?;
        }
        let extra_mat = extra_mat.finish()?;

        enum RowLoc {
            Sample(u32),
            Extra(u32),
        }
        for (f, start, enriched) in enriched_per_fold {
            let mut locs: Vec<RowLoc> = Vec::with_capacity(enriched.len());
            let (mut si, mut ei) = (0usize, 0usize);
            for &g in &enriched {
                while si < sample_rows.len() && sample_rows[si] < g {
                    si += 1;
                }
                if si < sample_rows.len() && sample_rows[si] == g {
                    locs.push(RowLoc::Sample(si as u32));
                } else {
                    while ei < extra_rows.len() && extra_rows[ei] < g {
                        ei += 1;
                    }
                    debug_assert_eq!(extra_rows[ei], g);
                    locs.push(RowLoc::Extra(ei as u32));
                }
            }
            let init: &[f64] = if start == PREFILTER_SEED_COLUMN {
                seed.as_deref().expect("seed was selected")
            } else {
                init_score
            };
            let row_at = |k: usize| match locs[k] {
                RowLoc::Sample(lid) => sample_mat.row(lid as usize),
                RowLoc::Extra(eid) => extra_mat.row(eid as usize),
            };
            let fit = fit_prefilter_fold_by(
                nf,
                enriched.len(),
                &row_at,
                |k| is_decoy[enriched[k] as usize],
                |k| init[enriched[k] as usize],
                train_fdr,
                num_iter,
                &LbfgsConfig::PREFILTER,
                &mut ws,
            );
            let Some(m) = fit else {
                drop(seed);
                drop(extra_mat);
                drop(extra_rows);
                return Ok(StreamPrefilter::Skip(
                    "too few confident targets in a fold to fit on",
                ));
            };
            models[f] = Some(m);
        }
        drop(seed);
        drop(extra_mat);
        drop(extra_rows);
    }

    drop(ws);
    drop(sample_mat);
    drop(sample_rows);
    drop(fold_train_local);
    let models: Vec<FoldModel> = models
        .into_iter()
        .map(|m| m.expect("every fold has a fitted model"))
        .collect();

    // Compact fold assignment before allocating `scores` (1 B/row when folds <= 256).
    let fold_assign = if folds <= usize::from(u8::MAX) + 1 {
        let compact = fold_of.iter().map(|&f| f as u8).collect();
        drop(fold_of);
        FoldAssign::U8(compact)
    } else {
        FoldAssign::U32(fold_of)
    };

    // Pass B: score every row out of fold in streaming batches.
    let mut scores = vec![f64::NEG_INFINITY; total_rows];
    let mut rows_seen_b = 0usize;
    for_each_feature_batch_open(tables, cols, base_keep, |b| {
        let first = b.first_row;
        let k = b.rows;
        if first + k > scores.len() {
            rows_seen_b += k;
            return Ok(());
        }
        scores[first..first + k]
            .par_chunks_mut(SCORE_CHUNK)
            .enumerate()
            .for_each(|(c, chunk)| {
                let r0 = c * SCORE_CHUNK;
                let mut row_buf = vec![0.0f32; nf];
                for (dr, slot) in chunk.iter_mut().enumerate() {
                    let r = r0 + dr;
                    let f = fold_assign.get(first + r);
                    b.row_into(r, &mut row_buf);
                    *slot = models[f].score_row(&row_buf);
                }
            });
        rows_seen_b += k;
        Ok(())
    })?;
    refuse_row_disagreement("the prefilter scoring pass", rows_seen_b, total_rows)?;
    drop(fold_assign);
    drop(models);
    Ok(StreamPrefilter::Scores(scores))
}
