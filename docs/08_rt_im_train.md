# rt-im-train (Stage B): RT calibration + DeepLC fine-tune

> Part of the MuMDIA developer documentation (see docs/README.md).

## Purpose

Stage B (`mumdia rt-im-train`) turns the run-independent predicted iRT carried on
each library candidate into a per-run predicted retention time in seconds, and
derives a per-candidate RT acceptance window that the extractor uses to bound its
scan search. It is the bridge between the library (built once, run-independent)
and this run's chromatography.

The stage does two things:

1. Fit a calibration map `predicted_irt -> observed_rt` from the confident seed
   PSMs of this run (a linear least-squares fit whenever at least two anchors
   exist; a LOESS local-linear smoother when configured and enough anchors are
   present). With fewer than two target anchors no trustworthy mapping exists,
   so the calibrated RT is marked unavailable and the windows are left unbounded.
2. Set an RT half-window from the residual distribution of that fit
   (residual percentile times a multiplier), and emit `rt_lo`/`rt_hi` around the
   calibrated RT of every library candidate.

An optional pre-step, wired into the `run` orchestrator rather than into this
stage, fine-tunes the DeepLC multitask model on the same confident seed PSMs and
writes a new precursor-library table with updated `predicted_irt` before Stage B
reads it. The input library is unchanged. The fine-tune is a Python sidecar and
is nondeterministic. It is default-off.

Ion mobility (IM) is calibrated only on a run whose spectra carry 1/K0 (diaPASEF). When the
seed carries `observed_im` and the library `predicted_im`, the same confident targets fit a
per-charge linear map of the library 1/K0 onto this run and a held-out IM half-window
(section 7). On every other run the IM columns are written null and `cal.json` has no IM
block, as before.

## Files

| path | role |
|---|---|
| `rust/mumdia/crates/mumdia/src/stages/rt_im_train.rs` | The stage. Joins iRT to seed PSMs, fits calibration, computes windows, writes `run_windows.parquet` + `cal.json`. |
| `rust/mumdia/crates/mumdia/src/calibrate.rs` | Calibration math: `linear_fit`, the `Loess` local-linear smoother, and `percentile`. Shared, no external deps. |
| `rust/mumdia/crates/mumdia/src/stages/run.rs` | Orchestrator. Runs the optional DeepLC fine-tune between `search-seed` and this stage, then calls `rt_im_train::run` (see `run.rs:265-314`). |
| `rust/mumdia/crates/mumdia/src/stages/rt_bootstrap.rs` | `rt_im_train.multihead_anchors` (section 4f): the `auto` decision on the seed anchor count, the bootstrap search of the adapting run, the search-anchor table writer, and the refit of the multi-head calibration with its fallback. |
| `rust/mumdia/crates/mumdia/src/stages/q1cal.rs` | `rt_im_train.q1_calibrate` (section 4h): the Q1 sweep, the seed fragments' Q1 profiles, the isotope-envelope transmission model, its fit and the `q1_calibration` block of `cal.json`. |
| `rust/mumdia/crates/mumdia/src/sidecar.rs` | `run_deeplc_finetune` (sidecar.rs:110-155): the file-contract client that invokes the fine-tune worker. |
| `scripts/deeplc_finetune.py` | The DeepLC calibration / fine-tune worker (DeepLC 4.6.1 or newer; older versions are refused): calibrates the base model with `LatentIRLSCalibration` (default) or transfer-learns on the seed and writes a new library parquet with replaced `predicted_irt`. |
| `rust/mumdia/crates/mumdia-core/src/config.rs` | `RtImTrainConfig` (config.rs:447-512), `CalibrationMethod` enum (config.rs:56-61), and the load-time validation that rejects `calibration_method=none` (config.rs:1336-1342). |
| `rust/mumdia/crates/mumdia-core/src/schema.rs` | `artifact::RUN_WINDOWS = ("run_windows", 1)` (schema.rs:16). |

## Inputs and outputs

### Consumed

**`fragment_library_precursors.parquet`** (the run-independent library; in
library-input mode this is the imported speclib, and when `finetune_deeplc` is
set it is the `_ft` rewrite). Columns read (rt_im_train.rs:78-79):

| column | type | use |
|---|---|---|
| `candidate_id` | u32 | join key; also the output row identity |
| `predicted_irt` | f32 | the value calibrated to observed RT |

The library is the single source of truth for iRT (rt_im_train.rs:75-83): both the
training anchors and the applied calibration read `predicted_irt` from this same
table, so a patched or fine-tuned library iRT is used consistently for fit and
apply.

**`seed_psms.parquet`** (from `search-seed`). Columns read (rt_im_train.rs:88-93):

| column | type | use |
|---|---|---|
| `candidate_id` | u32 | join to library `predicted_irt` |
| `base_peptide_id` | u32 | best-per-peptide grouping key |
| `spectrum_q` | f64 | confidence gate (`< q_train`) |
| `score` | f64 | picks the best PSM within a `base_peptide_id` |
| `observed_rt` | f64 | the calibration target (seconds) |
| `label` | str | only rows equal to `"target"` anchor the fit |

### Produced

**`run_windows.parquet`** (`artifact::RUN_WINDOWS`, version 1). One row per
library candidate. Columns (rt_im_train.rs:266-277):

| column | type | meaning |
|---|---|---|
| `candidate_id` | u32 | library candidate identity |
| `rt_pred_cal` | f64 | calibrated predicted RT (seconds); `NaN` when calibration is unavailable (fewer than two anchors) |
| `rt_lo` | f64 | `rt_pred_cal - width` (window lower bound, seconds); negative infinity when calibration is unavailable |
| `rt_hi` | f64 | `rt_pred_cal + width` (window upper bound, seconds); positive infinity when calibration is unavailable |
| `im_pred_cal` | f64, nullable | calibrated 1/K0 (section 7); `None` on a 3D run, without an IM calibration, and for a row without a finite, positive `predicted_im` |
| `im_lo` | f64, nullable | `im_pred_cal - w_im`, `None` where `im_pred_cal` is |
| `im_hi` | f64, nullable | `im_pred_cal + w_im`, `None` where `im_pred_cal` is |

The unbounded row `(NaN, -inf, +inf)` is materialized by `candidate_window`
(rt_im_train.rs:65-70) whenever no calibrated RT or window width is available; the
infinite bounds make the downstream extractor scan the full isolation-window RT
range (recall-safe) rather than a numeric window.

**The in-memory handoff to extract.** The orchestrators (`run`, `run-experiment`
and the band loop of a grouped run) call `rt_im_train::run_in_memory`, which writes
the same file and also returns `RtWindows`: the three dense per-candidate arrays
(`rt_cal`, `rt_lo`, `rt_hi`, 24 bytes per candidate) that `extract` builds from
`run_windows.parquet`, filled from the rows as they are written. The arrays carry
the precursor-table path they were fitted on and the `run_windows` path they were
written to. `extract` takes them only when both are the paths it was itself given
and its library has the same candidate count (`RtWindows::mismatch`), logs
`extract: RT windows handed over in memory; run_windows is not re-read`, and
otherwise warns with the reason and reads the file. A count alone would accept
windows fitted on another library of the same size, such as a re-predicted or
fine-tuned precursor table or another band, which the file-based contract cannot do.
The arrays are the ones the file would produce, bit for bit
(`the_windows_kept_in_memory_are_the_windows_extract_reads_back`), and extract's
outputs are the same bytes whether it takes them or reads the file
(`extract_takes_the_handed_rt_windows_only_when_they_are_its_own` in
`tests/pipeline.rs`, which also shows that extract does not open the file when it
takes them and does open it for each refusal), so the handoff changes no output; it saves the decode of the table just written, 1-2 s per run on
HYE and an estimated 20-60 s on an unbanded immunopeptidomics library. A table
with a NaN bound is never handed over, so `extract` reads it and rejects it with the
row named, as before. The file stays the artifact and the contract of the
standalone stages: `mumdia extract` always reads it. One memory consequence: the
24-byte-per-candidate arrays now exist from the end of `rt-im-train` through
extract's library load, where extract used to allocate them (and a 28-byte decode
beside them) only after the load. On a run with an ion-mobility calibration the in-memory
form also carries the 1/K0 windows and the calibrated 1/K0, filled as the rows are written,
which extract reads for its 1/K0 gate (docs/09 section 8, docs/35 section 5); on every other
run those fields are empty and cost nothing.

**`cal.json`** (side artifact, written with `mumdia_io::json::write_json`,
rt_im_train.rs:309-325). Fields:

| field | meaning |
|---|---|
| `method` | `"loess"` if the LOESS path was used, `"linear"` if the linear map was used, or `"unavailable"` when fewer than two anchors exist (rt_im_train.rs:279-285) |
| `slope`, `intercept` | the linear fit coefficients, computed only when at least two anchors exist and therefore serialized as `null` when calibration is unavailable (rt_im_train.rs:286-287) |
| `w_rt` | the global RT half-window (seconds), `null` when the windows are unbounded |
| `p_rt` | the residual percentile used |
| `multiplier` | `rt_window_multiplier` |
| `n_train` | number of calibration anchors |
| `calibration_status` | `"loess"`, `"linear"`, `"fallback_fixed"`, or `"insufficient_anchors_unbounded"` |
| `rt_residual_median_s` | signed median residual `observed_rt - predict(irt)` over the training anchors (residual bias, seconds); computed as `NaN` when calibration is unavailable (rt_im_train.rs:293-306), which serde_json writes to the file as `null` |
| `rt_residual_abs_median_s` | median absolute residual over the same anchors (seconds) |
| `rt_residual_mad_s` | median absolute deviation of the signed residuals about their median (seconds) |

On a run whose seed carries `observed_im`, and only there, `cal.json` also holds the IM block
of section 7 (`im_method`, `im_n_train`, `im_global`, `im_per_charge`, `w_im`, `w_im_sizing`,
`p_im`, `im_window_multiplier`, `im_window_min`, `im_holdout_frac`, `im_n_holdout`,
`im_holdout_resid_abs_median`, `im_holdout_resid_p_im`, `im_in_sample_resid_abs_median`;
docs/15 has the table; under `im_window_sizing = seed_decoy_corrected`, the default, also the
`im_window_sizing` block of section 7), and the report's stats gain `im_n_train` and `w_im`.
A 3D `cal.json` is unchanged. Under `rt_im_train.q1_calibrate` (scanning-quadrupole spectra,
automatic for ZT Scan files) the chain adds a `q1_calibration` block after the stage has written the file
(section 4h).

Every "median" among the three is the nearest-rank `percentile(.., 0.5)`
(calibrate.rs:156-164), not an interpolated median.

The three residual fields are in-sample. They are evaluated with `predict` over
exactly the `train_irt`/`train_rt` anchors that trained the fit
(rt_im_train.rs:293-306), and under LOESS those are the same points the smoother
was fit through (rt_im_train.rs:137). They are a fit diagnostic, not an error
estimate. Measured on one run, a reported `rt_residual_abs_median_s` of 6.14 s
corresponded to p50 17.6 s and p90 146.3 s when the same calibrated RTs were
scored against DIA-NN retention times for that run, roughly three times worse at
the median. Size any external RT tolerance from held-out numbers, not from this
field.

**`<run_windows>.report.json`** (`ArtifactReport`, rt_im_train.rs:332-344) records
`logical_name`/`schema_name`/`schema_version` (all from `artifact::RUN_WINDOWS`),
`stage = "rt-im-train"`, rows, the blake3 content hash of `run_windows.parquet`,
params (`q_train`, `p_rt`, `method` as the `Debug` form of `calibration_method`),
stats (`n_train`, `w_rt`, `calibration_status`), and `elapsed_ms`. `model_identity`
is `None` (this stage applies no serialized model, rt_im_train.rs:341). Params
`stats` is a `BTreeMap`, so its key order is stable.

## How it works

The stage entry point is `run(p: RtImTrainParams)` (rt_im_train.rs:72). Standalone
it is invoked as `mumdia rt-im-train --seed-psms <p> --lib-precursors <p>
--out-windows <p> --out-cal <p> [--config <p>]` (the `RtImTrain` subcommand,
main.rs:94-105, dispatched at main.rs:517-534); the `run` orchestrator calls the
same `run` function directly (run.rs:307-314). Both relax `q_train` through
`anchor_q_ladder` on a seed short of anchors (`plan_anchors`, `with_anchor_cut`) before
the call. Both call sites build the config hash and pass it as `config_hash`, but the
stage never reads it (see gotchas).

### 1. Join iRT to candidates

Read the library precursors' `candidate_id` and `predicted_irt` columns. This is
the only source of iRT; both training and application use it. On a run whose seed carries
`observed_im`, the same open also reads `predicted_im` (section 7). The
`candidate_id -> library row` join the anchors are read through (`CidJoin`, for the iRT and
the 1/K0 alike) is built only when it is used: under `anchor_irt_from_seed` (a pooled seed of a grouped
run) the seed table carries the iRT and nothing is joined. When it is used and the
library carries `candidate_id` as the row-aligned range `0..n`, which is the layout
the engine writes and `Library::load_for_stage` requires, the join is the id itself, a direct index
into the columns. Any other layout gets a hash table from id to row, in which the last row
with a given id wins, as in the historical `HashMap<u32, f64>` of the iRT. The hash table was built unconditionally before
2026-09-25 and was about 4.5 GB of transient on an unbanded 203M-row library; the
anchors it returns are the same either way
(`the_irt_join_answers_what_the_hash_join_answered`).

### 2. Select calibration anchors

Read the seed PSMs and build `best_per_pep: HashMap<u32, (score, irt, rt)>`,
keyed by `base_peptide_id` (rt_im_train.rs:95-120). A seed row enters the pool only
if:

- `spectrum_q`, `score`, and `observed_rt` are all finite and
  `spectrum_q < q_train` (rt_im_train.rs:97-103); a non-finite field or a row at
  or above the threshold is skipped, and
- `label == "target"` (rt_im_train.rs:106); a decoy anchor would inject a random
  iRT/RT pair into the fit, and
- its `candidate_id` resolves to a finite library `predicted_irt`
  (rt_im_train.rs:109-113); a missing or non-finite library iRT is skipped.

Within a `base_peptide_id`, the highest-`score` PSM wins (rt_im_train.rs:117-118),
so each confident peptide contributes exactly one `(predicted_irt, observed_rt)`
anchor. `sorted_anchor_vectors` (rt_im_train.rs:54-60) then sorts the anchors by
`base_peptide_id` and splits them into the parallel vectors `train_irt`/`train_rt`
(rt_im_train.rs:121), with `n_train = train_irt.len()` (rt_im_train.rs:122). Sorting
before any float reduction makes the fit order-stable (see the determinism note in
the gotchas).

Under `rt_im_train.anchor_x_filter` (default on since 0.17.0) the anchors whose predicted iRT lies outside
`[Q1 - 3 IQR, Q3 + 3 IQR]` of the anchors' predicted iRT are dropped right here
(`calibrate::x_domain_inliers`), before the first fit, so every later consumer sees the
filtered set and `n_train` counts it. Section 4g gives the reason.

### 3. Fit the calibration map

Calibration is attempted only when `calibration_available = n_train >= 2`
(rt_im_train.rs:127): zero or one point cannot define a useful mapping across the
gradient. When available, the linear fit is computed: `let (slope, intercept) =
linear_fit(&train_irt, &train_rt)` (rt_im_train.rs:128-132); otherwise `slope` and
`intercept` are both `NaN`. LOESS is used only when calibration is available, the
method is `CalibrationMethod::Loess`, and there are at least
`min_seed_for_calibration` anchors (rt_im_train.rs:133-135); it is fit with
`Loess::fit(&train_irt, &train_rt, loess_span, 200)` (200 grid points,
rt_im_train.rs:136-140).

`predict` is a closure (rt_im_train.rs:142-150): it returns `NaN` when calibration
is unavailable, otherwise `loess.predict(irt)` when a LOESS model exists, else
`slope * irt + intercept`. The linear coefficients are the primary map under the
Linear method and, under LOESS, only the degenerate fallback (fewer than four anchors,
or a local window without spread). Outside its training range LOESS continues the
local fit at the nearest boundary, not the global line (see below).

The math:

- **`linear_fit`** (calibrate.rs:6-28) is ordinary least squares. With
  `n = xs.len()`: `slope = (n*Sxy - Sx*Sy) / (n*Sxx - Sx*Sx)` and
  `intercept = (Sy - slope*Sx) / n`. Degenerate guards: fewer than 2 points
  returns `(0, mean(ys))` (a constant map, calibrate.rs:8-16); a near-zero
  denominator (all `x` equal) returns `(0, Sy/n)` (calibrate.rs:22-24).
- **`Loess::fit`** (calibrate.rs:42-83) first computes the global linear fit as
  the degenerate fallback (calibrate.rs:43), sorts the points by `x`
  (calibrate.rs:45-48), and if fewer than 4 points are present just fills the grid
  from the linear line (calibrate.rs:50-66). Otherwise the local window size is
  `k = clamp(ceil(span * n), 3, n)` (calibrate.rs:67) and it evaluates a
  local-linear regression on a uniform grid of `grid_n` points spanning
  `[min(x), max(x)]` (calibrate.rs:69-76).
- **`local_linear_w`** (calibrate.rs:107-153) selects the `k` nearest anchors by
  walking outward from the insertion point (calibrate.rs:110-127), assigns each a
  tricubic weight `w = (1 - d^3)^3` with `d = |x_i - x0| / dmax` (calibrate.rs:
  133-139), and solves a weighted least-squares line, returning the fitted value
  at `x0`. `dmax` is the larger of the two window-edge distances, floored at
  `1e-12` to avoid a zero divide (calibrate.rs:128-130), and the weight is exactly 0
  when `d >= 1.0` (calibrate.rs:134-139), so anchors past the window edge do not
  contribute. If the weighted system is degenerate, meaning `sw < 1e-12` (all
  weights vanished) or `sw*swxx - swx^2` near zero (calibrate.rs:146-149), it
  falls back to the global line.
- **`Loess::predict`** (calibrate.rs:87-102) returns NaN for a non-finite `x` (a null
  library iRT reads as NaN, and interpolating it used to index before the start of the
  grid; docs/31 F4), extrapolates from the nearer grid end for `x` outside the range,
  uses the linear fallback when the grid has fewer than 2 nodes
  (calibrate.rs:89-94), and otherwise linearly interpolates between the two
  bracketing grid nodes found by `partition_point` (calibrate.rs:95-101). When the
  two bracketing nodes are within `1e-12` in `x` it returns the lower node's `y`
  rather than interpolating, guarding against a zero divide (calibrate.rs:98-99).
  Interpolating a precomputed grid makes bulk application over the whole library
  cheap.

### 4. Derive the RT window

`min_anchors = min_seed_for_calibration.max(2)` (rt_im_train.rs:157). The half-window
is then chosen by `window_plan(n_train, min_anchors, fallback_rt_window_s)`
(rt_im_train.rs:42-50, called at 158-159), which returns one of three `WindowPlan`
variants (rt_im_train.rs:30-40):

- **`Unbounded`** (`n_train < 2`): no trustworthy iRT to RT mapping exists. The
  stage warns, sets `w_rt = None`, and uses status
  `"insufficient_anchors_unbounded"` (rt_im_train.rs:160-167). Every candidate then
  gets the unbounded window `(NaN, -inf, +inf)` so extraction scans the full
  isolation-window RT range. Under `fallback_windows = library`, which the default
  `auto` is on every run since 0.23.0, the run gets the library-range window of section 4i
  instead (status `"fallback_library"`), and under `fallback_windows = refuse` the stage
  fails.
- **`Fixed(fallback_rt_window_s)`** (`2 <= n_train < min_anchors`): a linear map
  exists but there are too few anchors to estimate its residual distribution. The
  stage warns and retains the configured broad fixed half-window with status
  `"fallback_fixed"` (rt_im_train.rs:168-175).
- **`Calibrated`** (`n_train >= min_anchors`): the absolute residuals
  `|observed_rt - predict(irt)|` are formed (rt_im_train.rs:177-181), and the global
  half-window is `w_rt = percentile(resid, p_rt) * rt_window_multiplier`, floored at
  1.0 second (rt_im_train.rs:182). The status is `"loess"` or `"linear"`
  (rt_im_train.rs:183).

The anchor-count gate exists for a concrete failure mode documented in the code
(rt_im_train.rs:152-156): with only a handful of anchors a linear fit passes almost
exactly through them, so residuals are near zero, the percentile window collapses
to the 1-second floor, and that floor then discards nearly every true co-elution
downstream. The fixed fallback avoids that collapse; the unbounded case below two
anchors avoids fitting a mapping from a single point at all.

The same in-sample property holds at full anchor counts, less severely. The
residuals are formed on the anchors the fit consumed, and under LOESS on the
points the smoother interpolated, so `w_rt` is systematically narrower than the
RT error on library candidates that were not anchors. `p_rt = 0.95` and
`rt_window_multiplier` absorb part of that gap. Do not read `w_rt` as a measured
95th percentile of prediction error over the whole library.

`rt_window_multiplier` is acquisition-specific. The Orbitrap and Astral examples set 1.5. On
diaPASEF, with retrace on, 1.5 lost 1.8% and 2.0 lost 2.9% of peptides against 1.0 (three
seeds, IM branch): the wider window returned about 100 precursors and lost 373 more to a
wrong peak inside it. The diaPASEF recipe keeps the default 1.0 (docs/35 sections 9 and 12).
`window_holdout_frac` (next subsection) replaces this in-sample estimate with a
measured one.

### 4b. Held-out window sizing (`window_holdout_frac`, default off)

In-sample sizing has a second defect beyond optimism: it inverts under model
capacity. A high-capacity RT model that memorizes its anchors gets small
in-sample residuals and therefore a narrow window, exactly when its error on
unseen library peptides is largest. Measured on the AIF benchmark with two
DeepLC versions, in-sample residuals ranked them backwards relative to held-out
residuals (in-sample abs-median 15.9 s vs 24.9 s; held-out median 195.1 s vs
46.4 s for the same two models).

`window_holdout_frac = f` (0 < f <= 0.9) sizes the window out-of-sample:

- anchor peptides with `base_peptide_id % 1000 < round(f*1000)` are held out
  (`is_holdout`, rt_im_train.rs). Keying on the base peptide keeps all
  charge/modform rows of one peptide on the same side; the modulo rule is
  deterministic and duplicated verbatim in `deeplc_finetune.py` so the
  orchestrated fine-tune excludes exactly the same peptides from its reference
  (`--window-holdout-frac`, passed by `run`/`run-experiment`). Without that
  exclusion, adapter memorization leaks into the "held-out" residuals.
- the sizing fit (same method selection as the main fit) is trained on the
  non-held-out anchors only, and `w_rt = percentile(|holdout residuals|, p_rt)
  * rt_window_multiplier`.
- the calibration curve applied to the library still uses every anchor; only
  the width is sized held-out, which is marginally conservative.
- guards: fewer than 20 held-out anchors (`MIN_HOLDOUT_ANCHORS`) or fewer than
  `min_anchors` sizing-train anchors falls back to in-sample sizing with a
  warning; `cal.json.w_rt_sizing` records `"holdout"`,
  `"holdout_fallback_in_sample"`, or `"in_sample"`, with `n_sizing_train`,
  `n_holdout`, `holdout_resid_p_rt_s` (pre-multiplier), and
  `holdout_resid_abs_median_s` alongside.
- mutually exclusive with `adaptive_rt_window` (hard error): the adaptive
  per-bin percentiles are in-sample and would silently undo the held-out
  sizing.
- standalone `rt-im-train` warns when the flag is set without
  `finetune_deeplc`: the holdout is honest against this stage's fit, but a
  library iRT produced by a fine-tune that saw these anchors still leaks.

Measured (AIF benchmark, `LFQ_Orbitrap_AIF_Ecoli_01`, frac 0.3): with DeepLC
4.1.0 the window moved 141.5 -> 204.9 s (held-out p95 136.6 s x 1.5) and
peptides at 1% moved 10,703 -> 10,822 (+1.1%) at an unchanged 0.98% decoy
fraction; with the overfitting 4.0.0a2 model the honest window is ~950 s and
costs 1.5% of peptides, so the option only pays with a generalizing RT model.
It stays benchmark-gated and off by default (see CLAUDE.md).

### 4c. Library iRT source: DeepLC 4.1.1 base predictions against the imported iRT and the fine-tune (2026-09-05)

`rt_im_train.library_irt` (default `auto`) decides what the calibration in sections 1-4
calibrates in library-input mode. Three sources were run on the AIF benchmark
(`LFQ_Orbitrap_AIF_Ecoli_01`, imported DIA-NN library, calibration only, `native_tda` so the
arms differ in RT alone, one seed each):

| library iRT | peptides at 1% | `w_rt` | in-sample residual median | PSMs extracted | run wall |
|---|---|---|---|---|---|
| DIA-NN library (raw) | 10,015 | 632 s | 117.9 s | 104,025 | 2:11 |
| per-run DeepLC fine-tune (`finetune_deeplc`) | 10,181 | 472 s | 61.4 s | 89,531 | - |
| **DeepLC 4.1.1 base model (`library_irt = deeplc`)** | **10,416** | **343 s** | 65.5 s | 72,453 | 1:19 |

The base-model prediction beats the fine-tune by 2.3% and the imported iRT by 4.0%, with the
narrowest window and the fewest candidates to extract. The in-sample residual median does not
rank the arms (61.4 s for the fine-tune against 65.5 s for the base model): the fine-tune
adapts to its own anchors, which the in-sample number rewards and the held-out window does
not (section 4b). The DIA-NN iRT is the worst source, so "calibration only" on a raw imported
library is not the default this option describes: `auto` re-predicts whenever a DeepLC
interpreter is configured, and warns when it keeps the imported values because none is.

The prediction is run-independent, so `run-experiment` computes it once for the whole
experiment (`fragment_library_precursors_deeplc.parquet` in the experiment directory) and
`run` once per invocation. Cost: 845k target peptidoforms in about 8 minutes on 32 CPU threads
(DeepLC 4.1.1, torch CPU). A re-predicted table is a plain precursor table; pass it as
`--lib-precursors` with `library_irt = library` to skip the step on later invocations. The
worker is `deeplc_finetune.py --no-finetune` (docs/13), so every row is predicted on its
`DECOY_`-stripped sequence (a shift decoy therefore shares its target's value, a reversed
decoy gets its own) and rows with non-standard residues keep the imported value, exactly as
under a fine-tune. Both label populations must move to the new scale together: a table whose
targets carry DeepLC values and whose decoys keep the imported iRT is not exchangeable and
its decoy-based q is invalid. This is the reason the engine has a DeepLC floor (4.6.1 today): the default path calibrates
base-model predictions and 4.0.0a2's base model memorised anchors.

HYE B01 (`LFQ_Orbitrap_AIF_Condition_B_Sample_Alpha_01`, 10.9M-row imported library, fast
rescore recipe with `nn_torch`, `window_holdout_frac 0.3`) with the same three sources; the
base-model arm ran through the engine's own `library_irt = auto` path. The chain up to
compete is deterministic, so the rescore was repeated under NN seeds 1-3 on each arm's
competed table (`MUMDIA_NN_SEED`); peptides are the seed 1-3 mean with the range, and the
seed-0 value of the original single run is in brackets:

| library iRT | peptides at 1%, seeds 1-3 (seed 0) | `w_rt` | in-sample residual median | held-out p95 | candidates extracted | run wall | peak |
|---|---|---|---|---|---|---|---|
| DIA-NN library (raw) | 56,556, 56,455-56,686 (55,090) | 691 s | 130.0 s | 461 s | 2,744,896 | 30:28 | 24.6 GB |
| **library fine-tuned once on A_01, reused** | **60,278, 60,211-60,360** (59,124) | 345 s | 35.8 s | 230 s | 2,603,894 | 17:52 | 16.5 GiB |
| DeepLC 4.1.1 base model (`auto`) | 58,842, 58,805-58,906 (58,813) | 414 s | 78.3 s | 276 s | 2,497,844 | 46:36 (27 min is the one-off prediction) | 18.1 GB |

Seed 0 depressed the raw and fine-tuned arms by 1,100-1,400 peptides and the base-model arm
by none, so the single-seed comparison (base model 0.5% under the fine-tune) was wrong by
two points: on this acquisition the base model is **+4.0% over the imported iRT and 2.4%
under the once-fine-tuned library**, both well outside the within-arm seed range of about
150. On AIF the base model was 2.3% over a per-run fine-tune. The two acquisitions differ in
how much the fine-tune has to learn from: 5,552 calibration anchors on the E. coli AIF run
against 18,619 (plus 5,603 held out) on HYE. That is consistent with a fine-tune generalising
when the reference is large and overfitting when it is small (section 4b), but it is two data
points, not a rule; check it on your own data before relying on either sign. The held-out p95
(230 against 276 s) ranks the HYE arms the way the peptides do while the in-sample median
(35.8 against 78.3 s) exaggerates the gap, as in section 4b.

What follows for the defaults: `auto` is the right default for a library with no fine-tune,
because it beats the imported iRT by 4.0-4.7% on both acquisitions, is deterministic, and
costs one prediction pass; the once-per-library fine-tune (`finetune_deeplc`, then reuse the
`_ft` table with `library_irt = library`; make the fine-tuning run with `--retain all`,
because the default retention tier removes the `_ft` table when the run ends) remains the
recommended extra step on a large
reference, worth +2.4% on HYE. The wide raw windows also cost compute: extract ran 10.6
minutes at 24.6 GB against 5.9 minutes at 18.1 GB. The one-off prediction of the HYE library
(4,910,158 unique stripped sequences, targets and reversed decoys) took 27 minutes on 64 CPU
threads; under `run-experiment` that is paid once for the six runs, and a saved re-predicted
table with `library_irt = library` skips it entirely.

The first HYE attempt at this arm was made with a scratch script that paired decoys as
`DECOY_` + target sequence. The HYE library's decoys are reversed sequences, so all 5.44M
of them kept the imported iRT while the targets moved to DeepLC's scale, and the arm gave
57,501 under an invalid, non-exchangeable decoy population. The engine path predicts every
stripped sequence and does not have this failure mode; the AIF library's decoys are shift
decoys (99.96% paired), so its arm was unaffected.


### 4d. The head the LOESS is given: `multihead_calibration` (2026-09-09)

`deeplc.predict` returns ONE of the base model's 6,543 LC-setup heads, the one its
`DEFAULT_TASK_NAME` names (`PXD005573_mcp`, index 938), on that setup's own gradient. The
per-run LOESS then maps that column onto observed retention time. A smooth increasing
curve can stretch, compress and bend the axis, so it repairs gradient length, dead time
and curvature, but it cannot reorder two peptides: whatever elution order that one setup
produces survives into the calibrated result. Different chromatography reorders peptides,
which is precisely what a multitask model exists to represent.

Measured on HYE B01's own confident seed anchors, 18,930 of them, split in half at random
(fit on one half, scored on the other), median absolute error against observed RT:

| path | median abs. error |
|---|---|
| default head, monotone fit on the training half (what the engine gets) | 79.5 s |
| default head, monotone fit on the TEST half (the oracle: the floor for ANY monotone map) | 79.5 s |
| `MultiHeadRidgeCalibration`, 80 heads | 28.6 s |

The oracle equals the honest fit to the decimal, so on this run the LOESS is already doing
everything a monotone map can do and **the entire 50.9 s gap is ordering**, none of it fit
quality. That is the argument for the feature in one line: `calibrate.rs` is not the weak
part, its input is. The best-correlating head for this run is 1229, not the default 938.

The Spearman correlations look like nothing and are not: 0.9876 for the default head
against 0.9896 for the combination. Near a correlation of one the residual is what remains
after almost everything is explained, so a small move there is most of a 2.8x change in
error. Reading those two numbers as "the head already orders correctly" is the mistake that
makes the single-head design look sound.

Fitting cost is negligible (2.5 s for 80 heads over 9,465 anchors) and prediction runs at
the usual rate, because `predict_and_calibrate` pulls only the head columns the ridge reads
rather than materialising all 6,543. `MultiHeadRidgeCalibration` never fits more head
weights than half the reference, so a small anchor set degrades to fewer heads instead of
overfitting.

One run and one acquisition, so this section alone was not yet a sensitivity result by the
standard CLAUDE.md sets. What it does establish is that the ordering loss is real, large
and not repairable by any improvement to the curve. The second acquisition is below.

#### Both acquisitions, four pooled experiments (2026-09-09)

One binary, four six-file `run-experiment` runs, configurations differing only in
`rt_im_train.multihead_calibration`, so the RT source is the only variable. Imported
DIA-NN library, strict `nn_torch`, no match-between-runs, 24 threads each.

| | AIF baseline | AIF multi-head | Astral baseline | Astral multi-head |
|---|---|---|---|---|
| stripped peptides at `peptide_q_value` 1% | 80,842 | **84,725** (+4.8%) | 102,942 | **117,652** (+14.3%) |
| precursors at 1% | 100,753 | 105,603 (+4.8%) | 113,961 | 131,646 (+15.5%) |
| protein groups at `pg_q_value` 1% | 10,707 | 10,963 (+2.4%) | 11,458 | 12,276 (+7.1%) |
| empirical decoy fraction at pooled q 1% | 0.0100 | 0.0100 | 0.0100 | 0.0100 |
| PSMs entering the pooled rescore | 11,897,730 | 11,271,816 | 7,167,118 | 3,510,539 |
| in-sample RT residual, median | 67-78 s | 19-26 s | 15.8-16.0 s | 2.0-2.2 s |
| `w_rt` | 349-399 s | 171-273 s | 84 s | 17-21 s |
| wall clock | 110 min | 152 min | 63 min | 107 min |

The decoy fraction is identical in all four arms, so none of the gain is a loosened
threshold. The mechanism shows up in the PSM count: on Astral the window narrows from 84 s
to about 20 s, half as many candidates reach rescore, and more of them are real. Fewer
candidates and more identifications at one FDR is interference removed, not traded.

The gain is three times larger on Astral than on AIF, which is what the mechanism predicts:
a 15-minute gradient sits further from the default head's setup than a 150-minute one, so
there is more ordering error to remove. Head selection agrees: every AIF run picked head
1229, while the Astral runs picked 2503, 1176 and others. None picked the default 938.

For scale, DIA-NN 2.2.0 library-free with `--reanalyse` on the same six Astral files gives
126,457 union precursors at run and global 1%. The baseline reaches 81% of that and
multi-head 93%, though the two counts are not the same unit (ours is experiment-wide,
DIA-NN's is a union of per-run identifications).

#### The entrapment arm (2026-09-11)

The empirical null CLAUDE.md requires before a sensitivity default moves. The E. coli AIF
file (`LFQ_Orbitrap_AIF_Ecoli_01`) searched against an E. coli + 1:1 human entrapment
library: the human peptides cannot be in the vial, so any that pass at 1% are false by
construction. One binary, two runs, configurations differing only in
`rt_im_train.multihead_calibration`.

| | baseline | multi-head |
|---|---|---|
| real peptides at 1% | 7,879 | **8,216** (+4.28%) |
| spike-in peptides accepted | 138 | 144 |
| **empirical FDP** | **0.995%** | **0.995%** |
| target PSMs at 1% | 8,832 | 9,166 |
| wall clock | 10:19 | 10:55 |

FDP is `(ratio * entrapment + 1) / real` with `entrapment_ratio = 0.560632`, the engine's
own estimator (`fdr.rs::entrapment_q`), and it is identical to three decimal places. The
gain is therefore real discoveries, not a loosened threshold: 4.28% more peptides at the
same measured false-discovery proportion.

This measurement is about five times more sensitive than the entrapment arms in
`docs/28_feature_selection_analysis.md`, which rest on 22-30 accepted spike-in peptides
and cannot resolve FDP differences below roughly 0.1 percentage points. With 138 and 144
it resolves considerably finer, and still sees no difference.

Two things to read carefully rather than over-read:

- decoys accepted at the entrapment threshold moved 91 to 113 (1.03% to 1.23% of targets).
  Under `classifier = entrapment` the q column is the entrapment FDP, not target-decoy, so
  this is a side diagnostic and not the threshold in use. It is worth watching if the
  number grows, but the spike-in FDP is the empirical null and it did not move.
- the 1.06x wall clock here is NOT the cost of the default. This is a single run against a
  library whose baseline arm already pays a DeepLC re-prediction of its own, so multi-head
  displaces work rather than adding it. The 1.4x to 1.7x figures above, from six-run
  pooled experiments, are the ones to plan around.

**Library.** The archived entrapment library could not be used: its report reads
`native-rt-v1; native-frag-v1`, and a run against it returns 333 confident seeds and 6,401
candidates surviving extract, which is the degenerate regime the `HCDch2` finding in
`docs/13_sidecars.md` describes and in which nothing can be measured. It was rebuilt over
the same 5,828,348 peptidoforms with MS2PIP 4.2.0 `HCDch2` and DeepLC 4.4.0
(`deeplc-4.4.0-base; ms2pip-4.2.0-HCDch2`, 69,564,520 fragments), which is what the two
arms above ran against. If this benchmark is repeated, check the library's
`model_identity` first.

**Default since 2026-09-11.** Leaving `multihead_calibration` unset now means 80 heads
wherever the run's retention times come from DeepLC and an interpreter is available. The
default is deliberately scoped rather than unconditional: a native, Python-free run is a
supported configuration and must not become a startup error, and a configuration that
asked for `rt_predictor = native` must not have its RT source changed because an unrelated
interpreter was discoverable. `0` turns it off; an explicit count is a hard requirement.
`config.rs::multihead_heads` is the single place that resolves this, so the two
orchestrators and the `library_irt` predicate cannot disagree about whether it ran, and
`model_identities.rt_predictor` records what actually happened (`multihead-80` against
`deeplc-4.4.0-base`).

#### Which calibration: latent without a bootstrap search, ridge with one (2026-12-30)

The worker has two calibrations of the same base model (`--calibration`):
`LatentIRLSCalibration`, fitted under an absolute-error loss, and
`MultiHeadRidgeCalibration` over the best 80 heads. The engine uses the first on a run
calibrated on its seed anchors alone and the second on a run with a bootstrap search
(section 4f), because the two anchor sets differ in how many misidentifications they hold. Held-out error in seconds,
median / 95th percentile, on the same anchors and the DeepLC 4.5 weights, the ridge run in
DeepLC 4.5.0 and the latent calibration in 4.6.0 (six datasets fitted on both kinds of anchors):

| dataset | seed anchors, ridge | seed anchors, latent | search anchors, ridge | search anchors, latent |
|---|---|---|---|---|
| Astral single-cell HeLa | 1.64 / 5.34 | **0.95 / 3.40** | **0.73 / 2.74** | 0.87 / 3.20 |
| Astral 250 pg yeast, 5 min | 1.68 / 5.58 | **1.31 / 4.52** | **1.17 / 3.96** | 1.17 / 4.16 |
| Astral 250 pg HeLa | 3.31 / 16.95 | **2.37 / 13.97** | **1.57 / 7.09** | 1.96 / 9.61 |
| Astral 50 ng, 15 min | 2.48 / 17.70 | **1.75 / 13.64** | 1.75 / **8.20** | **1.65** / 11.44 |
| Astral phosphopeptides, 2 Th | 4.17 / 15.38 | **2.70 / 10.57** | **2.40 / 9.02** | 2.58 / 10.33 |
| Astral 50 ng, 5 min | 1.20 / 12.67 | **0.89 / 10.28** | 0.89 / **3.97** | **0.83** / 7.95 |

Seed anchors are scored on a second run's peptides that the fit did not see, since some of
the run's own anchors are wrong; search anchors by 5-fold cross-validation split on the
stripped sequence. Over all datasets tried, the latent calibration had the lower median and
95th percentile on seed anchors in 12 of 12, and the ridge the lower 95th percentile, which
is what the RT window is sized from, on search anchors in 10 of 11. This measures
retention-time error of one fit per dataset, not identifications.

A run with a bootstrap search uses the ridge for its first fit too, the one on seed anchors
that the bootstrap search runs on, although the table favours the latent calibration there.
On four low-input and single-cell searches with 65 to 83 seed anchors, the bootstrap search
on the latent calibration found no peptide at 1%, so the run kept that first calibration and
lost 2.8 to 9.5% of its precursors per run against v0.24.0 (one seed each), where the search
on the ridge of DeepLC 4.5.0 found 233 to 3,177 peptides. The ridge alone does not guarantee
the refit: on one of the four, the search on the ridge of DeepLC 4.6.1, whose splines place
their knots at quantiles, found none either. The rescorer needs a feature that separates
targets from decoys at 1% in every fold, and on so few identifications a small change of the
retention times decides whether one does.

#### Sharing the adapted library across an experiment (2026-09-14)

`experiment.rt_library_scope` governs multi-head as well as the fine-tune since
2026-09-14. Measured on the six-file Astral experiment, one binary, configurations
differing only in that field:

| | per run | first run only |
|---|---|---|
| precursors at 1% | 128,006 | 126,762 (**-0.97%**) |
| stripped peptides at 1% | 115,924 | 114,704 (**-1.05%**) |
| protein groups at 1% | 12,201 | 12,287 (+0.70%) |
| target PSMs at pooled 1% | 536,462 | 531,107 (-1.00%) |
| empirical decoy fraction | 0.0100 | 0.0100 |
| `w_rt`, the run that owns the fit | 22.1 s | 22.1 s |
| `w_rt`, the five reusing runs | 20.8-23.2 s | **34.9-37.9 s** |
| per-file chain, the reusing runs | full re-prediction each | **1.9-3.4 min** |

Read it as a deliberate trade rather than a free win. Sharing costs about 1% of
precursors and peptides and gives back 55% of the window narrowing multi-head's gain came
from: the five reusing runs go from a mean `w_rt` of 22.0 s to 34.1 s. What it buys is
the re-prediction itself -- five full passes over a 9.4M-row library removed, the reusing
files finishing their chain in minutes instead of the better part of an hour.

The empirical decoy fraction is 0.0100 in both arms, so the 1% is lost identifications
rather than a moved threshold. Protein groups go the other way by 0.7%, which is within
the noise this comparison can resolve on a single pair of runs.

`first_run_only` stays the default on that basis, and it is the same default the
fine-tune has always had on a considerably worse trade (+47% median RT residual across
the reusing runs). Set `per_run` when the last percent matters more than the hours, when
the runs do not share an elution order, or on a long batch where drift accumulates.

**Cost, and how to amortise it.** The calibration re-predicts the whole library against a
run's own anchors, which on a 9.4M-row library is the most expensive step in the
experiment: 1.4x wall clock on AIF and 1.7x on Astral when every run pays it.

Since 2026-09-14 it does not have to. `experiment.rt_library_scope` (default
`first_run_only`, formerly `finetune_scope`) governs multi-head exactly as it already
governed the fine-tune: the first run adapts the library, the rest reuse it and fit their
own LOESS on top. When the first run's seed is short of the anchors the multi-head
calibration needs (a blank, a failed injection), the first run whose seed has them adapts
for every run instead, the first included. What a shared library fixes is elution ORDER, which replicate injections
on one method share; a batch that genuinely reorders -- different gradients or columns, a
method change part-way -- wants `per_run`, and so does a long batch where drift
accumulates. The fine-tune's measured cost of sharing is the guide until the multi-head
equivalent is measured: +47% median RT residual across five reusing runs, monotonic in
acquisition order.

While the first run adapts the library, the others have nothing to wait for until
rt-im-train: they convert their spectra and seed on the base library, and the seed is
iRT-independent. `experiment.overlap_front_threads = N` (default `"auto"` since 2026-09-27,
previously `0`, off) runs those
fronts, convert and seed of runs 2..N, on a pool of `N` threads while the first run's DeepLC
worker gets the remaining `threads - N`, and every run's rest follows once the first has
finished (`run_experiment::convert_run`, `seed_run`, `adapt_rt_library`, `finish_run`). The
fronts keep the phase order of the experiment without the overlap: every conversion first,
then one seed library and fragment index for all of their seeds; the first run seeds on its
own load before the overlap starts. On the six-file HYE Astral experiment a front is convert 1.9-2.5 min plus seed 0.4 min, against
a first-run multi-head step of 11.7 min. Ungrouped runs only: a grouped run seeds per band
inside its band loop. The fronts are byte-identical; the first run's DeepLC predicts on
`threads - N` torch threads, which moves the adapted library in the last bits unless the
DeepLC thread cap binds both counts to one number. Measured on the fixture (three runs,
multi-head 80, DeepLC 4.5.0 on CPU, 4 threads): with the cap at 2 on both sides every artifact
of the overlapped experiment equals the sequential one byte for byte; without the cap the
first run's library moved in the last bits and the scored tables with it. `"auto"` is
the count that keeps the bits: the threads beyond the physical cores the process may run
on (`sched::auto_overlap_threads`, Linux only; `0` elsewhere, when the budget does not
exceed the cores, or when `MUMDIA_DEEPLC_THREAD_CAP` sets the cap), so the first run's
DeepLC asks for exactly the physical cores and gets the count the cap gave it before. With
`parallel_runs = "auto"` and `extract.chromatogram_schema = 2` it left every final output
of a six-run Astral and a five-run Orbitrap AIF experiment byte-identical to the
sequential run's, at 32:49 -> 26:00 and 44:37 -> 29:47. Before the default changed: not
measured at scale.

The fine-tune has the same shape, which is what `experiment.finetune_scope`
exists to amortise, and multi-head cannot share by construction. Since every AIF run chose
the same head, a shared-selection variant is worth measuring before that cost is made
default.

**What is still missing for a default.** Entrapment. CLAUDE.md requires an empirical null
as well as two acquisitions, and an unchanged decoy fraction is not the same test: it says
the target-decoy ratio held, not that the FDR estimate is honest under a known-false
population. The option therefore stays off by default until an entrapment arm runs.

### 4e. DeepLC 4.5.0 as the floor (2026-09-28)

`MIN_DEEPLC_VERSION` moved from 4.4.0 to 4.5.0 so that the projection cache
(`rt_im_train.deeplc_projection_cache`, on by default since the same day) works on every
supported DeepLC: it reads the factored prediction matrix 4.5.0 added, and on 4.4.x the
default cache did nothing. A DeepLC version change changes predictions, so it was measured
before the floor moved: one binary (the cache-root branch), one host (server A, 128 threads),
two environments identical but for DeepLC (same Python 3.12.7, torch 2.14.0+cpu, numpy
2.5.3, pyarrow 25.0.1), imported libraries with the default multi-head calibration, and 10
NN seeds per arm (standalone `mumdia rescore` of each arm's competed table).

| arm | ENT: Orbitrap AIF entrapment run | AST: Astral REP1, HYE library (10.9M precursors) |
|---|---|---|
| DeepLC 4.4.0, no cache | 10,161.1 peptides (sd 29.8), FDP 0.984% | 81,055.9 (sd 170.0) |
| DeepLC 4.5.0, no cache | 10,154.8 (sd 21.9), FDP 0.994%: -0.062%, Welch t -0.54 | 81,136.3 (sd 221.9): +0.099%, t +0.91 |
| DeepLC 4.5.0, projection cache | 10,131.5 (sd 47.9), FDP 0.984%: -0.291% against 4.4.0, t -1.66 | 81,154.0 (sd 172.7): +0.121%, t +1.28 |

Peptides at 1% (`peptide_q_value`); the entrapment FDP is `(0.560632 * spike + 1) / real`,
and 4.4.0 -> 4.5.0 moved it by +0.009 pp against two standard errors of 0.025. Both versions
selected the same 80 heads on both runs. The predictions themselves moved: the calibrated
library iRT of 4.5.0 against 4.4.0 differs by a median of 6.6 s (99th percentile 302 s) on
the entrapment library and 0.14 s (17 s) on the HYE library, and neither moved the
identifications outside the seed spread. The cache arm here used the one-process miss;
docs/13, "Projection cache", has why the miss is now sharded and what that costs.

### 4f. Search anchors for the multi-head calibration: `multihead_anchors` (default `auto` since 2026-10-12)

The multi-head calibration of section 4d is fitted on the run's confident seed PSMs
(`spectrum_q <= q_train`): from about 100 on a single cell to over 13,000 on a bulk Astral
run, from a broad, RT-free search. `rt_im_train.multihead_anchors = "search"` refits it on the
confident identifications of a full search of the same run instead. `"seed"` never does.

`"auto"`, the default, decides per adapting run once its seed search is done
(`rt_bootstrap::decide`): `search` when the seed found fewer than
`rt_im_train.multihead_search_below` anchors (default 2,500; distinct target base peptides at
`q_train`, the count `rt_im_train::plan_anchors` makes), or reached `min_seed_for_calibration`
only after relaxing `q_train` through `anchor_q_ladder`; on a run whose spectra carry 1/K0 (diaPASEF) whatever the count (the 1/K0
rule, below); otherwise `seed`. The gain of the
bootstrap falls steeply with the seed anchor count (below), so `auto` spends the extra pass
where it buys several percent and not where it buys half of one. Wherever no multi-head
calibration runs, and on a grouped run, `auto` is `seed`.

**Mechanism** (`stages/rt_bootstrap.rs`). On the run that adapts the library (a single
`run`; under `run-experiment` the first run when `experiment.rt_library_scope =
first_run_only`, every run under `per_run`):

1. convert, search-seed, the seed-anchored multi-head calibration and its library
   re-prediction run as before, except that the seed-anchored library is written to
   `<run>/rt_bootstrap/fragment_library_precursors_multihead.parquet`;
2. a bootstrap pass searches the run on that library: rt-im-train, extract, features,
   compete and a single-run rescore, all inside `<run>/rt_bootstrap/`
   (`run_experiment::finish_run` plus `rescore::run_hashed`, the same calls as the final
   pass);
3. the targets at `precursor_q <= q_train` of the bootstrap's scored table, one row per
   candidate (the best-scoring when several), with observed RT = `apex_rt`, are written to
   `<run>/rt_bootstrap/search_anchors.parquet` in the seed's column shape (`candidate_id`,
   `peptidoform`, `charge`, `base_peptide_id`, `label`, `score`, `spectrum_q` = the
   `precursor_q`, `observed_rt`), sorted by `candidate_id`. `deeplc_finetune.py` reads it as
   it reads `seed_psms.parquet`, so `build_reference` and the held-out rule of
   `window_holdout_frac` (`base_peptide_id % 1000`) apply unchanged;
4. the multi-head calibration is refitted on that table, with the same worker, head count,
   holdout fraction and shard plan, and re-predicts the base library into
   `<run>/fragment_library_precursors_multihead.parquet`, the usual name;
5. the run continues exactly as without the option: rt-im-train (its LOESS still fits on
   the seed anchors, now against the refitted iRT), extract, features and compete, then
   the single-run rescore of `run` or the pooled rescore of `run-experiment`. Convert and
   search-seed outputs are reused, not recomputed. Under `first_run_only` every later run
   reuses the refitted library.

The final pass writes every artifact under its usual name. The bootstrap pass keeps its
`run_windows.parquet`, `cal.json`, `psms_scored.parquet` and the anchor table in
`rt_bootstrap/`, and deletes its extracted, chromatogram, feature and competed tables once
the rescore has read them.

**Fallback.** If the bootstrap pass fails anywhere (extract, rescore, the refit's DeepLC
worker) or yields fewer distinct target base peptides than `min_seed_for_calibration` (the
minimum the seed anchors must reach for the calibration to run, `rt_im_train::plan_anchors`),
the run warns and keeps the seed-anchored library, moved to the usual name. The run never
fails for it.

**Provenance.** `<run>/fragment_library_precursors_multihead.parquet.summary.json` gains
`anchor_source` (`search` or `seed`) and either `search_anchors` (table, rows, distinct base
peptides, `q_train`, the seed anchor count, the seed-anchored library) or
`search_anchors_fallback` (the reason). Under `auto` it also gains `anchors_auto` (the seed
anchor count, the anchor cut reached, `multihead_search_below`, and `chose`), and the run logs
one INFO line with the choice: `rt-bootstrap: multihead_anchors = auto chose search anchors`
or `... kept the seed anchors`. A single `run` records the anchor table in
`manifest.json` as `rt_bootstrap_anchors` (schema v1) and names the RT model
`deeplc-<version>-multihead-<N>-search-anchors` when the refit happened. The experiment
manifest names the model the same way under `search`, and under `auto` when the first run's
library records `anchor_source = search` (`first_run_only`); under `auto` with `per_run`, where
runs may choose differently, it names `...-multihead-<N>-auto-anchors`. Whether each adapting
run refitted or fell back is in its summary. One INFO line per refit gives the anchor counts:
`rt-bootstrap: refitting the multi-head calibration on N search anchors ... instead of M seed
anchors`.

**Interplay.** An explicit `search` is refused at load with `finetune_deeplc`, with
`multihead_calibration = 0` and with `groups.window_groups > 1` (a grouped run calibrates per
band and has no single-run search to take anchors from); `auto` is `seed` in all three and is
never refused. Where no multi-head calibration runs under the automatic head count (no DeepLC
interpreter, or a native retention-time source), an explicit `search` is inert and the run
warns; `auto` is silently `seed`. Under `run-experiment` an explicit `search` turns off
`experiment.overlap_front_threads` for the first run, because the first run's adaptation is
then a whole search rather than one DeepLC worker. `auto` cannot know before run 1's seed, so
it keeps the overlap; when it chooses the bootstrap, the pass runs in a pool of the
adaptation's thread share beside the fronts (`rt_bootstrap::refit`), and the smoke test checks
that the overlapped experiment scores byte-identically to the sequential one. It chooses the
bootstrap on runs short of seed anchors, which are the small ones. The default, `auto`, and
the default threshold are omitted from the canonical configuration, so a configuration that
sets neither keeps its config hash; `seed` is now written when set.

**Measured** (24 single-cell Astral runs, 2026-10, outside the engine with the same worker).
Refitting the first run's calibration on its full-search identifications (targets at
`precursor_q <= 0.01`, about 7,000 anchors) instead of its seeds cut the out-of-sample RT
error p95 from 5.35 s to 3.5 s in 24 of 24 runs, with no memorisation on held-out peptides,
and the gain transferred to the runs that reuse the library. A search with that library gave
+7.3% and +4.0% precursors at an unchanged decoy fraction, with a narrower RT window. Adding
noisier seed anchors (q 5-10%) made the fit worse, so the point is clean anchors, not more of
them. A second iteration (refitting on the bootstrapped search's own IDs) added at most 1%,
inside rerun noise, and anchors pooled from six runs (14,269, mapped onto one RT scale) gave
less (+5.6% / +3.3%), so one bootstrap of one run is the design.

Entrapment, three NN seeds per arm, bootstrap emulated outside the engine with the same worker
(2026-10-12):

| Set | Baseline | `search` | FDP baseline -> `search` |
|---|---|---|---|
| ProteoBench Astral entrapment, 3 runs pooled | 91,501 precursors | 92,028 (+0.6%) | paired 0.88% -> 0.88% |
| Orbitrap AIF E. coli entrapment (lib2) | 12,050 real at FDP 1% | 12,154 (+0.9%) | 1.00-1.03% -> 0.99-1.03% at q 1% |
| Single-cell plate HeLa QC on a human/yeast/E. coli library | 15,847 real at FDP 1% | 16,847 (+6.3%) | 0.89-1.06% -> 0.74-0.82% at q 1% |

The gain is largest where the seed search finds few anchors (single cells, about 100-250) and
small where it already finds thousands. On a 22-run single-cell HYE mixture under
`run-experiment` the bootstrapped library quantified 7.2% more proteins (4,366 against 4,073 at
two runs per condition) at an unchanged ratio error (median |epsilon| 0.238 against 0.243) and
a median CV 0.01 higher. The engine path itself, `search` on six single-cell runs as single
`run`s, reproduced the emulation: +3.6% against +4.0% emulated on the same runs, decoy fraction
0.0098 in both, a narrower `w_rt` in all six, 6,672-8,964 search anchors against 97-264 seed
anchors. On the whole single-cell plate (216 cells, each searched alone on the library one
cell had bootstrapped, as `first_run_only` hands it on), precursors at `run_psm_q <= 0.01` rose
from 470,482 to 506,950 (+7.8%, 98 of 104 cells up) for one cell type and from 531,915 to
561,017 (+5.5%, 98 of 108) for the other, at a decoy fraction of 0.0097 in both arms; the four
cells that failed in both arms are empty wells.

**Cost.** One extra extract-to-rescore pass and one extra whole-library DeepLC prediction on
each adapting run: once per experiment under `first_run_only`, once per run under `per_run`.
With the projection cache on (`deeplc_projection_cache`, the default) the second prediction
reads the projection the first one wrote, because both re-predict the same base library.
Measured on one single-cell run (6.4M-row library, 4.17M unique peptidoforms, 32 threads):
254 s with `seed` against 317 s with `search` (+63 s: bootstrap search 28 s, refit 27 s of
which 16 s evaluates the cached projection). With the cache off (`MUMDIA_CACHE_DIR=off`) the
refit predicts the library again, and the adapting run took about 21 min against about 10.5
(six runs sharing one host). On a bulk experiment (ProteoBench Astral, three runs, a
17M-row library, one host to itself, default threads, cache on): 10:01 with `seed` against
15:08 with `search` (+51%): bootstrap pass 2:00, refit 2:13 (72 s evaluating the cached
projection of 7.5M peptidoforms, then the library rewrite), and the lost overlap of an
explicit `search` only about 20 s. That bulk cost buys +0.46% (below), which is why `auto`
does not spend it there.

**Measured through the engine** (2026-10-12, merged `search` path, three NN seeds per arm,
32 threads, projection cache on, one host):

| Set | Seed anchors | `seed` | `search` | Entrapment FDP `seed` -> `search` |
|---|---|---|---|---|
| Single-cell HeLa on a human/yeast/E. coli library | 1,249 | 15,729 real at FDP 1% | 16,526 (+5.1%) | at q 1%: 0.84-1.04% -> 0.73-0.74% |
| Orbitrap AIF E. coli entrapment (lib2) | 5,025 | 12,050 | 12,155 (+0.9%) | 1.00-1.03% -> 1.00-1.03% |
| ProteoBench Astral entrapment, 3 runs pooled | 13,786 | 91,501 precursors | 91,920 (+0.46%) | paired 0.84-0.91% -> 0.85-0.88% |

With the single-cell plate (100-250 seed anchors per cell, +5.5% to +7.8%), the gain is
monotonic in the seed anchor count: several percent below about 1,500, under 1% above 5,000.
`multihead_search_below = 2500` sits between the two measured points that bound the change.
`search` gained on every seed of every set, and the FDP held or fell. One caveat: the
refitted library depends on which targets the bootstrap search accepts, and that depends on
the arithmetic of DeepLC and the NN, so it is draw-sensitive like a fine-tune. A bulk run at a
different thread count (64) doubled one run's `w_rt` (49 to 98 s) and lost 0.35%; at 32
threads all nine `search` jobs kept `w_rt` within a few seconds of `seed`.

**diaPASEF: the 1/K0 rule** (2026-10-14). On timsTOF diaPASEF the gain does not fall with the
seed anchor count, so `auto` also chooses `search` on every adapting run whose spectra carry
1/K0 (`instrument::spectra_has_im`, the converted spectra's recorded reader), whatever its
seed count. Measured with the diaPASEF recipe (docs/35), `nn_torch`, peptdeep / DeepLC /
IM2Deep library, multi-head calibration on, one host:

| Set | Seed anchors | Search anchors | `seed` | `search` | FDR |
|---|---|---|---|---|---|
| ProteoBench HYE diaPASEF, six 60 min runs, seed 0 | 11,144 | 60,502 | 93,061 peptides, 84,841 ions (k = 3) | 98,373 (+5.7%), 90,363 ions (+6.5%) | decoy fraction unchanged |
| E. coli 15 min, three seeds | 4,639 | 14,938 | 13,962 (mean) | 14,044 (+0.6%, every seed up) | entrapment FDP 0.42-0.51% -> 0.39-0.46% |

On the HYE runs `w_rt` fell from 40-45 s to 24-27 s, the level of the IM branch's per-run RT
refit (27.6 s). The ProteoBench scores (median |epsilon| global / species-equalised / CV) were
0.127 / 0.168 / 0.083 with seed anchors and 0.130 / 0.175 / 0.085 with search anchors, on 6.5%
more ions, most of them weaker ones. The bootstrap pass added about 6 min,
the whole six-run experiment 1:03 against 0:48 at 120 threads. One HYE seed only: the size of
the gain, not its sign, is what further seeds would refine. The `anchors_auto` record carries
`ion_mobility`, and the INFO line names the reason.

**Status.** `auto` is the default since 2026-10-12: entrapment through the engine on three
datasets and two acquisition types (Orbitrap Astral, Orbitrap AIF), with seeds, plus the
single-cell plate and the HYE mixture above. `seed` restores the previous behaviour exactly;
`search` forces the bootstrap. The Rust unit tests and the stub arms of `ci/smoke.sh` (section
5c: `boot*`, `auto`, `auto_overlap`, `auto_seed`) exercise the orchestration, the decision and
the anchor table; the real DeepLC refit is exercised only by the runs above.

### 4g. Guards against absurd predicted iRT (2026-10-13)

A large multi-head refit can return a few calibrated iRTs far outside the gradient. On the IM
branch's diaPASEF work, a refit on 29k anchors and more (`n/500 + 5` spline knots) left 1.95%
of target and 1.97% of decoy library rows at absurd values, up to 3.8e5 s, and the ridge alpha
it chose moved erratically with the anchor count (2,000 anchors: 1e5; 5,000: 1e2; 11,357:
1e-3; 20,000: 1e3). Two guards act on the two places such values do harm.

**Anchor x-domain filter** (`rt_im_train.anchor_x_filter`, default on since 0.17.0). The LOESS grid spans
the smallest to the largest anchor iRT (section 3), so a handful of anchors at |iRT| ~1e5
stretch it until the whole gradient sits in one or two grid cells, and the curve inside the
gradient becomes the straight line between them. On one HYE diaPASEF run 11 of 58k anchors
moved the curve by 51 s; without the filter the global slope came out at 0.03-0.13, with it
about 1.00 and in-sample residuals of 3.7-4.0 s. The filter drops anchors outside
`[Q1 - 3 IQR, Q3 + 3 IQR]` of predicted iRT before `linear_fit` (section 2). It is independent
of `loess_robust_iters`: bisquare reweighting acts on residuals and leaves the grid's x range
where it is (`calibrate.rs` test `bisquare_weights_do_not_stop_the_grid_stretch`). The
quartile fences break down only at a quarter of the anchors on one side; fixed p0.5 / p99.5
fences, which the IM branch used, break down at 0.5% per side. `cal.json` records
`n_rt_outliers_removed` only when it removed anchors, so a run without removals writes the
`cal.json` it always wrote. The y-outlier cut of the IM branch (anchors beyond six robust SD of
a first fit) is not ported: it removed 0.6-0.8% of clean anchors, and `loess_robust_iters`
covers y outliers for the curve (it does not reweight the `w_rt` sizing or the reported
residuals). The filter stays off until it is shown to remove 0 anchors on the 3D benchmarks
(AIF, HYE, Astral, single cell, immunopeptidomics); then it can be always on.

**Multi-head output-range guard** (`deeplc_finetune.py`, multi-head path only, no key). Values
in the library misplace windows directly, and no anchor guard touches them. After every
prediction path (one process, the projection cache and the shards; the recipe
`mh_shard_predict.py predict` per shard), every finite calibrated iRT outside
`[min anchor RT - m, max anchor RT + m]`, `m` the anchors' RT span, is clamped to that range
before the library or its bands are written. Clamped rather than set non-finite: the library
loader refuses a non-finite `predicted_irt` (`index.rs`), and the rewrite keeps the imported
value for a non-finite prediction, on another scale. When nothing is out of range the
predictions are passed on untouched and the library is byte-identical; a value a whole anchor
span beyond the anchors is not a peptide eluting early or late, so on normal data the guard
does nothing. `<lib_out>.summary.json` records it under `multihead.output_range` (`bounds`,
`n_out_of_range`, `fraction` of the predicted sequences, `predicted`, `action`) beside
`multihead.ridge_alpha`; the recipe's `merge` sums the shards' records into `output_range`.

No anchor cap is added: `--max-ref` takes the first N reference rows in table order (for
search anchors, precursor m/z), the engine never passes it, and the alpha was erratic across
subset sizes without a cap preventing the failure.

### 4h. Q1 calibration of scanning-quadrupole spectra (`q1_calibrate`, automatic for ZT Scan files)

`rt_im_train.q1_calibrate` (`stages::q1cal`, called by `chain::extract_to_compete` right
after the RT fit; the RT bootstrap pass skips it unless its extract decides per fragment)
calibrates the Q1 dimension of a SCIEX ZT Scan DIA run read with
`convert.isolation_half_width` (docs/04_convert.md, "SCIEX ZT Scan DIA"): where the
quadrupole's window really sits relative to the target the file records for each step, how
wide it is and how soft its edges are. It writes a `q1_calibration` block into `cal.json`.
Extract reads it for the per-fragment decision (`extract.q1_fragments`) and the
Q1-deconvolved evidence (docs/09_extract.md, sections 12 and 14), and the features stage reads the
decision tolerances it learns; with neither on, every other artifact of a run with the key is
the one without it.
The block carries its own `version` (1); a `cal.json` without the key is unchanged. The
standalone `mumdia rt-im-train` reads no spectra and warns that it skips the key. It is
refused on a layout that is not a scanning quadrupole (the thresholds of extract's
`Q1Layout`), on spectra with 1/K0 and with `groups.window_groups > 1`.

**What it measures.** The sweep comes from spectra_ms2 v3 (`q1_cycle`, docs/04) or, on a v1
table, from the targets by convert's rule. For every anchor (a target seed PSM under the
anchor cut, one per candidate, at most 50,000 by score) and its six strongest library
fragments, the matched intensity (nearest peak within the seed's fragment tolerance of the
offset-corrected fragment m/z) is read in every step whose target lies within two
half-widths of the precursor m/z, in the seed scan's cycle and two cycles either side, and
summed per step over those five cycles: the fragment's Q1 profile. Its intensity-weighted
centroid over the step targets is the fragment's observed Q1 centre.

**The expected centre.** A window of half-width `h` centred at `target + delta`, whole
within `h - e/2` of its centre and falling linearly to nothing at `h + e/2` (a box of `2h`
convolved with a box of `e`; the nominal `e` is one step, the window swept during one
step), summed over the precursor's isotopes M+0..M+5. Each isotope is weighted by its
Poisson-averagine abundance (`constants::averagine_isotopes`, the lambda the MS1 isotope
features use) times `(1 - f)^i`, `f` the fragment's share of the precursor mass: the chance
that the heavy atoms of isotope `i` all fall in the complementary fragment, so that the
fragment is still matched at its monoisotopic m/z. Without that factor every fragment
looks 0.35 steps early, because its heavier precursor isotopes mostly give heavier
fragments that are not matched (on REP01 below, over a +-5 m/z range of steps: a median
residual of -0.345 steps with the envelope alone, -0.069 with the fragment-conditional
envelope). The residual of a
profile is observed minus expected centroid, in steps.

**The fit** (`q1cal::fit`). A window centred `delta` above its target shows a precursor
`delta` early in the sweep, so the offset is fitted to `delta - residual`: an additive
model of robust LOESS terms (span 0.3, two bisquare iterations; backfitting, two rounds of
two passes; each LOESS on at most 20,000 profiles), always of the precursor m/z, and of the
fragment m/z and of the retention time, each kept when it narrows the profiles' residual
spread (robust SD) by at least 2%. The half-width and edge width minimise the squared
difference of the normalised profiles from the model with a per-profile scale and floor
(the floor absorbs the random matches a 20 ppm tolerance finds in every step), on a grid of
`h` from half to twice the half-width as read and `e` from 0 to six steps, refined around
the best. The offset is fitted under the nominal shape, the shape under that offset and the
offset again under the fitted shape. The nominal shape also scores three readings of the
target: the window's centre (`delta = 0`), its lower edge (`delta = +h`, the window
`[target, target + 2h]`) and its upper edge (`delta = -h`); `target_marks` names the one of
least squares.

**The fragment decision tolerances** (`fragment_decision`, only under
`extract.q1_fragments`, which reads them). With the window just fitted
(`q1frag::model_from_calibration` of this block), every anchor's RT x step patch of every
library fragment is read from the spectra (at most 20,000 anchors, every k-th): the seven
cycles around the seed scan's cycle, the steps within the window's reach plus two either
side of the precursor's expected Q1 centre, the nearest peak of each cell within the
fragment tolerance. `q1frag::learn` decides on them as extract does (docs/09_extract.md,
section 12) and sets the tolerances from what the confident anchors' fragments look like:
the offset tolerance is the median plus three robust SD (1.4826 MAD) of the fragments'
own Q1 centres minus their candidate's shared centre, the centre tolerance the same of the
shared centres against the expected one, and the 2D-correlation floor the 5th percentile
of the correlation of the fragments within the offset tolerance, with guards for a
degenerate anchor set (tolerances at least half a step, the floor at most 0.8). They are
learned once without tolerances (one round over every present fragment), then again from
the two-round decisions under the first. The block records the tolerances, the first
tolerances, and for each of the three passes the shares of present, belonging and
interfered fragments and the distributions of the offsets, the shared centres and the 2D
correlation; the log line `q1-calibrate: per-fragment decision tolerances learned from the
seed` carries the tolerances. The bootstrap pass, which skips the calibration otherwise,
runs it when extract decides per fragment there too. On REP01 (12,653 anchors, every second
one, 151,567 fragments, 4 s): the fragments' offsets from their shared centre have a robust
SD of 0.44 steps in the learning pass and 0.38 under the tolerances, the shared centres 0.27
and 0.22 steps around +0.01; the tolerances are 1.15 steps (offset), 0.69 steps (centre) and
a 2D-correlation floor of 0.556 (first pass 1.31, 0.82 and 0.519), under which 79.1% of the
anchors' fragments belong, 20.8% are interfered and 0.1% are absent. The entrapment-library
run learns 1.10, 0.68 and 0.578.

**The deconvolution tolerance** (`deconvolution`, only under `features.q1_deconvolved`, which
reads it; docs/09_extract.md, section 14). For at most 3,000
anchors and 3,000 decoy seed PSMs (each one per candidate at its best scan, every k-th), the
full peak lists of the seed scan's cycle in the steps within the window's reach plus six
either side of the expected centre are read, every peak is given its trace's Q1 centroid
(`q1dec::annotate_run`, the rule extract applies to the whole run), and for every library
fragment the nearest peak within the fragment tolerance in each step whose window covers the
precursor contributes its centroid minus the fragment's calibrated expected centre
(`q1dec::fragment_centre`), in steps. The tolerance is the point of a 1/8-step grid from 0.5 to
4 steps where the share of the anchors' peaks within it most exceeds the decoys' (the smaller
on a tie, at least 0.5; without decoys the median plus three robust SD of the anchors'). The
block records both counts, the rule, the anchors' offset distribution, the kept shares of both
at every grid point and at the tolerance; the log line `q1-calibrate: Q1-deconvolution
tolerance learned from the seed` carries them. On REP01 (2,812 anchors, 161,412 peaks; 2,993
decoys, 87,771 peaks; the calibration took 78 s against 64 s without it on a shared host): 1.0
step, at which 77.4% of the anchors' peaks and 26.0% of the
decoys' are kept (0.5 steps 56.7% / 13.3%, 2 steps 90.8% / 48.6%, 4 steps 97.1% / 78.8%); the
anchors' offsets have a median of +0.09 steps and a robust SD of 0.60.

**`cal.json` `q1_calibration`.** `status` (`fitted`; `nominal` under 200 profiles, a blank
or failed injection: the nominal window, centred on each target with the half-width as read
and one step of edge, the decision tolerances at their guards of 0.5 steps with no
correlation floor and the seed's deconvolution tolerance of 2 steps, so the run is searched
and writes every column a calibrated run writes; an older `cal.json` may hold
`too_few_profiles`, which extract refuses), `anchors`, `profiles`, `sweep` (`recorded`, `cycles`, `step_mz`, `half_width_as_read_mz`),
`isotope_model`, `target_marks`, `hypotheses` (sum of squares and median residual of each
reading), `offset` (`median_mz`, `median_steps`, `terms` with a 20-point grid and offset per
term, `selection` with the residual spread after each candidate term), `half_width_mz`,
`edge_width_mz`, `plateau_half_mz`, `support_half_mz`, and `residual_steps`: the
distribution (n, median, MAD, robust SD, quartiles, p05, p95) under the nominal and the
calibrated model, and the nominal residual by octile of precursor m/z, fragment m/z and
retention time. The same numbers are logged (`q1-calibrate:`).

**Measured** on ZenoTOF 8600 K562 REP01 (100 ng, 15 min, `isolation_half_width = 1.9`,
spectra v3; 63 s inside the run on 64 threads):

| | nominal model | calibrated |
|---|---|---|
| profiles (25,305 anchors) | 151,789 | 151,789 |
| residual median, steps | -0.108 | +0.003 |
| residual MAD, steps | 0.188 | 0.158 |
| residual robust SD, steps | 0.279 | 0.234 |
| p05 / p95, steps | -0.82 / +0.49 | -0.68 / +0.56 |

- **The target is the window's centre.** Sum of squares 162 for the centre against 745 for
  the lower edge and 765 for the upper edge, whose median residuals are +2.34 and -2.42
  steps, the 2.5 steps a 1.9 m/z shift is. The fitted offset is +0.016 m/z (0.02 steps) at
  the median profile.
- **The offset depends on precursor m/z**: +0.24 m/z at 395 m/z, falling to -0.06 m/z at
  900 m/z (nominal residual by precursor octile from -0.24 to -0.04 steps). Fragment m/z
  (nominal residuals from -0.21 steps for fragments under 400 m/z to +0.03 above 1,044) and
  retention time (-0.17 to -0.08) each narrowed the residuals by under 1% once the
  precursor term was in (0.2336 -> 0.2325 and 0.2329 steps), so neither is kept; what is
  left by fragment m/z after the calibration is -0.04 to +0.05 steps.
- **The window is wider and softer than its nominal 3.8 m/z**: `h` 2.57 m/z and `e` 4.00
  m/z, whole within 0.57 m/z of its centre and nothing beyond 4.56 m/z (sum of squares 117
  against 162 for the nominal shape). The pooled profile of the strongest quarter of the
  profiles, in 0.25 m/z bins of target minus envelope centre, peaks at 0.141 of a profile's
  intensity per step and halves at about +-2.6 m/z, so a precursor shows in about seven
  steps of a cycle rather than five. Where the softness comes from (the quadrupole's
  edges, or the time ions take from the quadrupole to the TOF pulse while the sweep moves on)
  is not separated here.

The phase gate of the ZT Scan plan was that the seed fragments' Q1 centres fit the envelope
model: they do, to a median of 0.003 steps and a MAD of 0.16 steps after the calibration,
and 0.11 steps early before it. Nothing applies the calibration yet; the per-fragment Q1
decisions it is for are a later change.

### 4i. Runs without anchors: `fallback_windows` (`library` by default: diaPASEF 2026-11-26, every run since 0.23.0)

A run whose seed search leaves fewer than two target anchors, even at the last rung of
`anchor_q_ladder`, has no iRT to RT mapping, and under `fallback_windows = unbounded` every
candidate is extracted over the whole gradient. On a run with 1/K0 the ion-mobility calibration needs
`min_seed_for_calibration` anchors at the seed's own cut, so a run short of anchors also has
no 1/K0 window, whether its RT window is unbounded, the fixed fallback or even calibrated on
relaxed anchors. Both together are what made extract estimate 290 to 875 GiB of hits on
single-cell diaPASEF runs of the v0.15.0 benchmark sweep (52-run, 71-run and 67-run
experiments of one HeLa single-cell dataset), until the memory watchdog or the footprint
guard stopped them.

Why those seeds had no anchors. The seed's q is `(decoys + 1) / targets`, so a confident
target at 1% needs at least 100 targets ranked above the first decoy. The cells of those
plates carry about half the peptides of the plates that worked (a reference search with the
same library: about 4,500 precursors per run against 9,800), and their seed search ranks a
few hundred real peptides at best. The anchor counts at 1% are bimodal accordingly: 0, or
100 to 450, and never between (minimum non-zero 105 and 100 on the 71-run and 67-run plates).
On the 52-run plate 50 runs had 0 at 1%; of the 15 that reached `rt-im-train` before the
experiment was stopped, the relaxed ladder gave 11 of them 2 to 49 anchors (the fixed 120 s
window) and 3 a LOESS, one stayed unbounded, and none of the 15 had an ion-mobility
calibration. The runs are not blank; the seed's FDR floor at that depth is the cause.

`fallback_windows = library` bounds both windows from the library:

- **RT**: on a run with fewer than two anchors, the library's `predicted_irt` between its
  1st and 99th percentile is mapped linearly onto the seed's observed retention times
  between their 1st and 99th percentile (every seed row, targets and decoys, which spans
  the part of the gradient where spectra match anything), and the half-width is
  `fallback_rt_gradient_fraction` (0.25) of that span. The map is increasing, so it keeps
  the predicted elution order; non-finite iRT and RT are ignored, a library row without a
  finite iRT keeps the whole-gradient sentinel, and a side without spread leaves the
  windows unbounded with a warning. `calibration_status` is `fallback_library`, `method`
  is `library_range`, and `cal.json` records the two ranges, the fraction and the
  half-width under `rt_fallback`. `rt_health` counts it as an uncalibrated run.
- **1/K0**: on a run whose seed carries 1/K0 and whose library has `predicted_im`, when the
  ion-mobility calibration is unavailable, the window is the library's `predicted_im` plus
  or minus `fallback_im_window` (0.07), uncalibrated (`im_method` `library_uncalibrated`,
  `w_im_sizing` `fallback_library`). This applies whatever the RT window is.

The widths come from 18 calibrated single-cell diaPASEF runs of the same dataset (11 and 7
runs of two plates, base DeepLC iRT of the imported library, the seed's confident anchors,
99 to 730 per run): the anchors' absolute residual to the library-range map had a median of
44 to 142 s, a 95th percentile of 166 to 261 s and a 99th percentile of 175 to 438 s, 0.10
to 0.26 of the span (1,424 to 1,809 s); their uncalibrated 1/K0 residual (observed minus
library) had a median of -0.004 to -0.023, a 95th percentile of 0.033 to 0.049 and a 99th
percentile of 0.054 to 0.081 (0.120 to 0.145 on the three runs with 99 to 196 anchors). In an experiment that adapts the
library on its first run (`rt_library_scope = first_run_only`) the map is applied to the
adapted iRT, which is already on that run's gradient.

Measured (2026-11-26, one NN seed, 32 threads, `run-experiment` with the second pass) on
three cells of the 52-cell plate, G1_30 (218 seed anchors, adapts the library), G1_29 (0
anchors at any rung: the unbounded case) and G1_24 (0 at 1%, 34 at a relaxed rung: the fixed
120 s window), with the sweep's diaPASEF configuration at the 0.15.1 reader defaults
(`tdf_min_points` 2, support gate 0.845) and `fallback_windows = library`:

| | G1_30 | G1_29 | G1_24 |
|---|---|---|---|
| status | loess | fallback_library, 320 s | fallback_fixed + 1/K0 fallback |
| extract estimate, at once / run (GiB) | 3.4 / 7.4 | 10.6 / 22.4 | 5.1 / 10.8 |
| precursors at `run_psm_q` 1%, first pass | 3,306 | 145 | 220 |
| same, second pass (reported) | 3,079 | 169 | 1,437 |

Decoy fraction at `run_psm_q` 1% 0.0-0.97% per run; 26:33 wall, 30.4 GB peak RSS. Before, the
sweep's engine estimated 163 GiB over the run for a fixed-window cell without 1/K0 and
290-875 GiB for unbounded ones. With the 0.15.0 reader settings (`tdf_min_points` 1, no
support gate) the same cells estimated 57 / 146 GiB (G1_29, 420 s half-width) and 26 / 65 GiB
(G1_24), and the experiment finished (2:27:36, 124 GB peak RSS) with no identification at all:
the pooled rescore of 14.7M PSMs had no training signal, and so had the adapting cell's own
bootstrap rescore, so the fallback bounds the memory there but cannot rescue the search. `tdf_min_points` 2 did not give these cells anchors: 218 / 0 / 0 at 1% against
219 / 0 / 0 with 1. `fallback_windows = refuse` stopped G1_29 at `rt-im-train` after 2:19.

On a run whose RT windows are this fallback, extract probes half its default
`windows_in_flight` at a time (2 instead of 4 on diaPASEF): it holds a whole batch's
fragment-peak matches at once, and a window of half the gradient collects many of them. On
four cells of the 52-cell plate (`tdf_min_points` 1, 48 threads) the two fallback cells
matched 15.6-15.8 billion peaks against 5.8-5.9 billion for the two on the fixed 120 s
window, and the experiment's peak RSS, which sat in those two extracts (their largest batch,
6.6-6.7 billion matches at 20 bytes), fell from 126.0 to 74.4 GiB at 2 in flight, with the
same extract wall and every output byte the same (docs/09_extract.md, "The footprint guard").

`fallback_windows = refuse` fails a run with fewer than two RT anchors at `rt-im-train`
instead, before extract; under `run-experiment` that ends the experiment. Neither applies to
a grouped run (`groups.window_groups > 1`), whose anchors are read from the seed with no
library row: its unbounded windows are governed by `groups.allow_unbounded_rt`.

The default is `auto`: `library` on every run since 0.23.0 (before, only on a run whose
spectra carry per-peak 1/K0, and `unbounded` otherwise). The key and its widths are omitted
from the canonical configuration at their defaults. The explicit `unbounded`, `library` and `refuse` behave as
they did when the key was opt-in. `cal.json` `rt_fallback.fallback_windows` records the
setting (`auto` or `library`) that resolved to the library window. `library` only changes runs
that have no RT calibration or no 1/K0 calibration.

The diaPASEF default rests on whole plates of single-cell HeLa diaPASEF runs (2026-11-26, the
0.15.1 defaults otherwise, one NN seed, precursors per run at `run_psm_q` 1%, process-tree
peak):

| plate | `unbounded` | `library` |
|---|---|---|
| 52 cells | 1,282 / 193 GB / 203 min | 1,352 / 48 GB / 74 min |
| 71 cells | 1,454 / 182 GB / 234 min | 1,453 / 44 GB / 88 min |
| 13 cells | 3,194 / 10 GB | 3,219 / 10 GB |

It holds the identifications and takes the memory of the plates whose cells had no anchors
to a quarter. Open: one seed, and no low-input entrapment set exists, so the FDP of the
library-window cells is not measured.

### 4j. 1/K0 anchors and mass calibrants follow a relaxed cut: `relax_im_mass_anchors` (default on, 0.16.0)

The seed's q is `(decoys + 1) / targets`, so on a hard run one high-scoring decoy moves the q
of every target below it. On run 2 of a two-run HLA-I diaPASEF experiment (timsTOF Ultra,
non-specific digest, 379 M library precursors) the seed tables of an older engine and of
0.16.0 are almost the same, but 0.16.0's holds one more high-scoring decoy; the q floor moved
from 0.0099 to 0.0139, and the targets at seed q 1% fell from 203 to 0, with 204 at 2%. That
is a cliff for every calibration that keeps the seed's own cut:

- the retention time survived it, because `plan_anchors` relaxes the anchor cut through
  `anchor_q_ladder` (200 anchors at 0.02);
- the ion-mobility anchors did not: `im_from_seed` also required the seed's cut
  (`search_seed.fdr_seed`), so the run had 0 IM anchors, no 1/K0 calibration and no
  calibrated 1/K0 window; extract accepted 18.0 M candidates against 10.9 M on run 1, and its
  hit store was estimated at 157 against 105 GiB;
- the fragment mass calibration did not either: the seed collects calibrants from targets at
  `q <= fdr_seed`, and `MassCal::fit_from` keeps offset 0 and the 20 ppm search tolerance
  without calibrants (`cal_passes` 0), where the older engine had learned -5.75 ppm and a
  9.4 ppm tolerance on the same run.

Under `relax_im_mass_anchors` (on spectra with 1/K0 only) both follow the relaxed cut, by
the same rule and to the same rung, when that rung reaches `min_seed_for_calibration`
anchors. A seed still short at the last rung, whose anchored RT calibration is skipped,
keeps the seed's cut for both:

- rt-im-train's IM anchors are the targets below the relaxed `q_train`, as the RT anchors
  are (`rt_im_train::im_anchor_q` gives no extra cut when the plan relaxed);
- the seed applies `plan_anchors`' rule to its own rows before it fits the mass calibration
  (`rt_im_train::plan_from_best_q`, on the rows `plan_anchors` reads back from the written
  table), and when the cut relaxes, every target below it is a mass calibrant and gets its
  observed 1/K0 by the anchors' rule. `masscal.json` then records `calibrant_q_relaxed`.

The trigger is the anchor count (`min_seed_for_calibration` distinct target base peptides at
`q_train`), not `masscal::MIN_CALIBRANTS`. MIN_CALIBRANTS counts deviations, two or three
PSMs' worth, and stays the estimator's own floor; the anchor count gives the three
calibrations of a run one confident set and one decision. The weaker rows already carried an
observed 1/K0 under `im_window_sizing = seed_decoy_corrected` (every PSM up to
`im_window_sizing_q`), so for the IM anchors the change is the cut alone.

A seed that reaches the cut writes the same tables as before, and so does every run without
1/K0. A band of a grouped run, which writes calibrants for `seed-pool`, keeps its cut;
diaPASEF refuses grouped runs anyway. `relax_im_mass_anchors = false` restores the previous
behaviour exactly. Measurement pending: the arms are both keys on, this key alone, and
neither.

### 4k. The final pass's 1/K0 and mass calibration from the bootstrap search: `bootstrap_im_mass_anchors` (opt-in, 0.16.0)

The bootstrap pass of section 4f (`multihead_anchors = auto` takes it on every run with 1/K0
that adapts the library) finds far more confident targets than the seed: 1,364 accepted at
1% on run 1 of the HLA-I experiment above, against 179 seed anchors. It refitted only the
multi-head RT library, though: the final pass still took its IM anchors and 1/K0 window from
the seed PSMs, and extract its mass calibration from the seed's `masscal.json`.

Under `bootstrap_im_mass_anchors` (on spectra with 1/K0 only), right after the bootstrap
rescore and while its extracted table still exists, `rt_bootstrap::recal::write` writes:

- `rt_bootstrap/recal_psms.parquet`: the bootstrap search's PSMs in the seed's column shape
  (`seed_psms` v2), one row per candidate (its best-scoring scored row), every target and
  decoy at `q_value <= max(q_train, im_window_sizing_q)`. `spectrum_q` is the single-run PSM
  `q_value`, `observed_rt` the `apex_rt`, `observed_im` the extraction's `apex_im` at the
  selected peak (the seed's `observed_im` rule at the extraction apex); `precursor_mz`,
  `predicted_irt` and `matched_peaks` come from the extracted row, and `scan_index` is the
  apex scan: of the scans whose isolation window covers the precursor (and whose 1/K0 range
  holds the apex 1/K0), the one nearest `apex_rt`. The decoys carry 1/K0 as well, which the
  decoy-corrected window sizing needs.
- `rt_bootstrap/recal_psms.parquet.masscal.json`: `MassCal::fit_from` on the fragment
  deviations of the targets at `q_value <= q_train`, recomputed at each one's apex scan by the
  seed's rule (the nearest peak to every library fragment, `spectra::nearest_peak`, within
  50 ppm, or within the seed's offset plus tolerance when that is wider, because the bootstrap
  extraction matched there; the offset is the largest one of an m/z-dependent calibration, not
  its scalar level alone). Only the row groups of the fragment table that can hold those
  targets, and the MS2 parts that hold their apex scans, are decoded. Fewer than
  `MIN_CALIBRANTS` deviations write none, and extract keeps the seed's.
- `rt_bootstrap/recal.json`, last: the seed's content hash, the counts and the fit.

The final pass (`chain::extract_to_compete`, through `rt_bootstrap::recalibration`) then fits
its ion-mobility calibration and `seed_decoy_corrected` window on `recal_psms` at `q_train`
(`RtImTrainParams::im_psms`; `cal.json` records `im_anchor_source`), and extract and retrace
read the bootstrap `masscal.json`. Its 1/K0 window is floored at the bootstrap pass's own
calibrated `w_im` (`cal.json` `im_window_floor`, with `source` the bootstrap `cal.json`), as
the second pass floors at the first pass's: under `extract.im_gate` that window bounded the
1/K0 the bootstrap search could observe, so the new residuals are truncated by it. A
bootstrap window that was the library fallback (`library_uncalibrated`) is no floor.

The per-run RT LOESS keeps the seed anchors. The refitted library was fitted on the search
anchors themselves, so their residuals against it are in-sample (section 4), and they were
found inside the bootstrap's RT windows; a `w_rt` sized on them would narrow for reasons
other than accuracy. It is also not the same plumbing: the IM anchors read a table of their
own, while the RT anchors stay the seed's.

Only the bootstrap pass of the same invocation counts: `recal::write` registers the run in
the process, `rt_bootstrap::recal::bootstrapped_here` hands that decision to
`recalibration`, and a run that adapts the library without a bootstrap pass clears the
recalibration files an earlier invocation left. `recalibration` reads the table's columns
and parses the mass calibration before it hands them over. Fewer than
`min_seed_for_calibration` target base peptides (the unit `plan_anchors` counts, not
precursors) at `q_train` with an observed 1/K0 (a PSM without an apex
1/K0 has no apex scan on 1/K0 spectra, so it is neither a row nor a calibrant), a failed
bootstrap search, any error in the write and an unreadable table or mass calibration keep the
seed's calibrations, with a warning; a `recal.json` written for another seed is ignored with
a warning.
A failed multi-head refit does not stop the recalibration, which needs only the search. Runs
that reuse an adapted library under `rt_library_scope = first_run_only` take no bootstrap
pass and keep the seed's calibrations; for them section 4j is what applies. The MBR second
pass floors its 1/K0 window at the first pass's `w_im`, so it inherits the bootstrap-derived
window. `localise` reads the mass calibration extract matched with, under `run` and under
`run-experiment` without the second pass; after a second pass it keeps the first-pass seed's,
as before, and `mumdia mobilogram` reads the seed's.
`bootstrap_im_mass_anchors = false`, the default, is the previous behaviour exactly; without
1/K0 nothing is written or read.

Measured with `relax_im_mass_anchors` on in both arms (gate campaign, process-tree peaks): the
two-run HLA-I experiment 1,622 -> 1,687.5 precursors per run at `run_psm_q` 1% (one seed), but
the E. coli entrapment run 16,317 real precursors (one seed) -> 15,912 (mean of three seeds),
ProteoBench diaPASEF HYE 95,204 -> 94,678 precursors per run, and the 52-cell single-cell
plate was stopped by the memory watchdog in rescore at 380 GB. The bootstrap pass runs on every
run with 1/K0 that adapts the library, whatever its seed anchor count, so the key also
recalibrates bulk runs that already had thousands of seed anchors (4,295 on the entrapment
run). It is therefore opt-in; a variant limited to runs whose seed is short of anchors is not
implemented.

### 5. Optional adaptive per-region window (default off)

When `adaptive_rt_window` is set (and `n_train >= min_anchors`, which guarantees the
`Calibrated` plan and therefore a non-null `w_rt`), the global `w_rt` is replaced by
a per-bin half-width (rt_im_train.rs:192-229). Anchors are binned into
`nb = adaptive_rt_bins.max(1)` equal-width bins over the calibrated-RT range
(rt_im_train.rs:202), with the bin index computed from
`frac = ((cal - rt_min)/span).clamp(0.0, 0.999_999)` so the maximum RT lands in
the last bin rather than out of range (rt_im_train.rs:207). Each bin's
half-width is its local residual percentile times the multiplier, clamped to
`[lo_clamp, hi_clamp]` where `lo_clamp = rt_window_min_s.max(0.0)` and
`hi_clamp = fallback_rt_window_s.max(lo_clamp)` (rt_im_train.rs:210-211). Empty
bins fall back to the global `w_rt` (rt_im_train.rs:215-216). Each candidate then
takes the width of the bin its calibrated RT lands in (rt_im_train.rs:248-253).
Degenerate case: when all calibrated anchor RTs are equal (`rt_max <= rt_min`) the
adaptive block yields `None` and the stage silently uses the global `w_rt`
(rt_im_train.rs:203, 224-226). The rationale (config.rs:478-487): a single fixed
window is simultaneously too wide for well-calibrated regions and too narrow for
poorly-calibrated ones. This knob is part of the sensitivity program and has not
passed the entrapment gate, so it stays default-off.

### 6. Apply to every candidate and write

For each library candidate (rt_im_train.rs:246-264): `calibrated_rt =
calibration_available.then(|| predict(irt))` (rt_im_train.rs:247), the width is
either the adaptive per-bin value or the global `w_rt` (rt_im_train.rs:248-255), and
`candidate_window(calibrated_rt, width)` (rt_im_train.rs:256) produces the row
`(cal, cal - width, cal + width)`, or the unbounded `(NaN, -inf, +inf)` when either
value is absent. The three IM columns are the IM calibration applied to the row's
`predicted_im` (section 7), or `None`.
The table is written as it is computed: `write_table_chunked_hashed` asks for one
65,536-row chunk at a time, the rows of that chunk are computed and encoded, and the
next chunk follows. The chunk sequence is the one `write_table` uses, so
`run_windows.parquet` is byte-identical to writing the seven whole columns at once,
and those columns (76 bytes per candidate, 15 GB at 203M rows) are never resident.
The file is hashed as it is written, so the report's content hash needs no read-back.
Then `cal.json` is written and the artifact report is emitted.

### 7. Ion-mobility calibration (spectra with 1/K0 only)

A run whose spectra carry per-peak 1/K0 has a seed with `observed_im` (`seed_psms` v2,
docs/07 step 6): the intensity-weighted median 1/K0 of each confident target's matched
fragment peaks at its best scan, and under the default `im_window_sizing =
seed_decoy_corrected` of every other PSM up to `im_window_sizing_q` as well (below). The stage notices the column in the seed's footer and only
then decodes the library's `predicted_im`, in the same span-aware open that reads
`candidate_id` and `predicted_irt` (`library_irt`), with NaN for a null. The anchors join it
through the same candidate-id-to-row join as the iRT (`CidJoin`), so a library row gives both
values. A 3D run reads no 1/K0 at all.

Anchors are the confident targets of the seed (`spectrum_q < q_train`, `label = target`)
with a finite, positive observed and predicted 1/K0, one per candidate rather than one per
base peptide, because 1/K0 depends on charge where retention time does not. They are sorted
by candidate id before any fit. The cut is the `q_train` the stage is given and, from the
orchestrators and the standalone stage, also the seed's own confident cut
(`search_seed.fdr_seed`, `RtImTrainParams::im_anchor_q`). On a seed short of anchors the
relaxed cut (`anchor_q_ladder` through `plan_anchors` and `with_anchor_cut`) therefore adds RT
anchors but no IM anchors. This was already the effect before the decoy-corrected sizing,
because only the confident targets carried `observed_im`; the sizing gives weaker rows one,
and the seed cut keeps them out of the calibration.

The fit is linear in collision cross section, where the dependence on m/z and charge is
removed: each 1/K0 is converted to CCS at the precursor m/z and charge
(`mumdia_core::constants::im_to_ccs`, IM2Deep's Mason-Schamp constants), and
`obs_ccs = a + b * pred_ccs` is fitted globally and per charge by iteratively reweighted
least squares with Tukey's bisquare weights on a MAD scale (`robust_line`, tuning constant
4.685, started from the least-squares line), so an anchor more than 4.685 robust standard
deviations off the line has no weight. The anchors are seed PSMs at a q cut, which
`relax_im_mass_anchors` takes up to 0.05; a false anchor's observed 1/K0 is another ion's,
and least squares gave each of them full weight. With fewer than 20 anchors, and when more
than half lie exactly on the line, the fit is plain least squares. Not yet measured against
the least-squares fit on a run. A charge
with fewer than `im_min_anchors_per_charge` anchors (default 50) uses the global fit. The
calibrated 1/K0 of a library row is the fit applied to its CCS, converted back at its m/z
and charge (`ccs_to_im`).

The anchors' `w_im` is always sized out of sample. The anchors are split by base peptide with the RT
holdout rule (`base_peptide_id % 1000 < 300`, `IM_HOLDOUT_FRAC = 0.3`, a constant: the
`window_holdout_frac` key also drives the DeepLC fine-tune and multi-head exclusion and is
exclusive with `adaptive_rt_window`), the fit is repeated on the training side, and `w_im` is
the `p_im` percentile (default 0.95) of the held-out absolute residuals times
`im_window_multiplier` (default 1.3 since 2026-10-22, 1.0 before), floored at `im_window_min`
(default 0.005 V s cm^-2). The default `im_window_sizing = seed_decoy_corrected` can then
widen it (below).
The calibration applied to the library still uses every anchor. With fewer than 20 held-out
anchors or fewer than `min_seed_for_calibration` training anchors the width is sized
in-sample, with a warning, and `w_im_sizing` says `holdout_fallback_in_sample`. With fewer than
`min_seed_for_calibration` anchors in all there is no IM calibration: the IM columns stay
null, which means "do not gate", and `cal.json` records `im_method = unavailable`. A seed
with 1/K0 against a library without `predicted_im` records the same.

Measured on the E. coli diaPASEF run (IM2Deep 2.0.2, main with the valley splits and the
count-once seed): 4,024 training and 1,166 held-out anchors, held-out median |residual| 0.0097
V s cm^-2, `w_im` 0.033. The IM branch, on its native-reader base, had 4,313 anchors, a
held-out median of 0.0105 and p95 of 0.0398 (in-sample 0.0103, so the linear fit does not
memorise), `w_im` 0.040 and a window recall of 97.6% (docs/35 section 11).

There is no refit of the IM calibration on identifications and no robust anchor filter; both
are outside this stage (docs/35 section 7). Whether an OLS per charge or a robust fit under a relaxed
anchor cut is better is unmeasured. A grouped run is refused on diaPASEF input, and its shared
fit (`fit_from_seed`) joins no library rows, so it fits no IM calibration.

#### The 1/K0 window from the whole seed, decoy-corrected (default since 2026-10-22)

The anchors are the confident seed targets. The working hypothesis is that on a run with few
of them, or a peptide class the 1/K0 predictor handles less well, they are the peptides it
predicts best, so the percentile of their residuals is too narrow for the rest of the
identifiable population, and the 1/K0 gate then removes true fragment peaks. It rests on one
synthetic HLA-I pool (below). `rt_im_train.im_window_sizing = "seed_decoy_corrected"` (the
default; `anchors` restores the previous sizing) sizes the window from every seed PSM instead.
The seed search matches fragment peaks without a 1/K0 window, so its residuals are not
truncated by one. The window acts only where it is read: through the 1/K0 gate
(`extract.im_gate`, off by default, `fragments` in the diaPASEF recipe) and retrace (also a
recipe setting). The calibration itself, `im_pred_cal`, which the support gate and the IM
features read, does not change.

- search-seed records `observed_im` for every PSM, target or decoy, with `spectrum_q` at most
  `im_window_sizing_q` (default 0.1), by the anchors' rule (the intensity-weighted median 1/K0
  of the nearest peak to each library fragment within the search tolerance). It does so in a
  separate pass after the calibrant loop, so the mass calibration does not change.
- Stage B applies the anchor calibration to each of those PSMs and takes the `p_im` percentile
  of the true hits' residuals: at a residual `r`, the targets minus the decoys with a residual
  of at most `r`, over all targets minus all decoys, because a false target is distributed as
  a decoy (`decoy_corrected_quantile`).
- That estimate times `im_window_multiplier`, floored at `im_window_min`, replaces the anchors'
  `w_im` (which carries the same multiplier) only when it is wider. It is not used when the
  targets minus the decoys are fewer than 100 (`SEED_SIZING_MIN_TRUE`), or when no decoy
  carries an observed 1/K0, which means the seed was written without the extra pass (an older
  engine, or `search-seed` under `anchors`); both cases log a warning.
- The anchors, and so the calibration, are those of `anchors` sizing: the extra rows enter
  only the estimate (the seed's confident cut above).
- `cal.json` gains an `im_window_sizing` block (`mode`, `q_max`, `seed_targets`, `seed_decoys`,
  `decoy_corrected_p_im`, `applied`), and `w_im_sizing` says `seed_decoy_corrected` when the
  estimate was applied.

A run without 1/K0 has no IM calibration and is not affected: the seed records nothing extra,
and every 3D artifact, report and config hash is byte-identical. The estimate had settled at
q 0.1 on every run measured (0.05 to 0.3 checked).

Measured 2026-10-21 and 2026-10-22 with the diaPASEF recipe (`configs/examples/diapasef.json`,
1/K0 gate on), NN seeds as stated, one host per data set:

- single runs: stripped peptides at peptide q 1%;
- six-run experiments: the mean per-run count on `run_psm_q`, then the experiment-wide
  `peptides.tsv` rows;
- entrapment FDP: `(r * E + 1) / R` at peptide q 1%, with `r` = 0.5746.

| data | `anchors` x1.0 (before) | `seed_decoy_corrected` x1.0 | `seed_decoy_corrected` x1.3 (default) |
|---|---|---|---|
| E. coli diaPASEF 15 min, 3 seeds: peptides | 13,940 | 13,952 | 14,025 |
| the same run on an E. coli + human entrapment library: real peptides, FDP | 13,043, 0.34-0.39% | 13,176, 0.34-0.42% | 13,430, 0.39-0.43% |
| HYE diaPASEF 5 min, 6 runs, 2 seeds: per run, experiment-wide | 33,346, 38,500 | 33,493, 38,680 | 33,262, 38,563 |
| HYE diaPASEF 60 min (ProteoBench), 6 runs, 1 seed: per run, experiment-wide | 84,751, 95,871 | 84,635, 96,145 | 83,897, 96,082 |
| the same: ProteoBench ions at `min_obs` 3, median absolute epsilon global / species-equalised | 99,113, 0.136 / 0.205 | 99,209, 0.136 / 0.203 | 98,642, 0.135 / 0.202 |
| synthetic HLA-I pool of 1,000 peptides, 2 runs, non-specific 8-12-mer library of 379M precursors, 1 seed, per-run RT bootstrap, no second pass: exact pool sequences (per run); sequences of the other pools | 499 (385, 481); 1 | 663 (611, 630); 5 | 708 (673, 669); 5 |
| `w_im`, V s cm^-2: E. coli; HYE 5 min; ProteoBench; HLA pool | not recorded; not recorded; 0.040; not recorded | 0.039; 0.035; 0.041; 0.053 and 0.057 | 0.051; 0.046; 0.053; 0.069 and 0.074 |

Against the previous default (`anchors` x1.0), x1.3:

- E. coli: +0.6% peptides, with every seed above every seed of both other arms.
- E. coli entrapment library: +3.0% real peptides, at an FDP of 0.39-0.43% against 0.34-0.39%.
- HYE 5 min: -0.25% per run (lower than `seed_decoy_corrected` x1.0 on both seeds, -0.7%),
  +0.2% experiment-wide.
- ProteoBench: -1.0% per run, +0.2% experiment-wide, -0.5% ions, with epsilon equal or
  slightly lower. This is one seed per arm, so it is not a measurement in the sense of
  CLAUDE.md.

On the bulk data, x1.3 therefore trades up to about 1% of the per-run counts on HYE for the
E. coli and entrapment gains. The HLA pool is where the window matters. Its seed had 1,104 and
1,045 targets at q 0.1, against 109 decoys on the first run. At x1.0 the decoy-corrected
estimate set `w_im` to 0.053 and 0.057, and x1.3 to 0.069 and 0.074, which found 708 pool
sequences against 663, with the hits from other pools (false by construction) unchanged at 5.
The anchors' `w_im` on this pool was not recorded. On the same pool, the anchors' window
widened 2.5x found 722 pool sequences (6 from other pools), and the 1/K0 gate switched off
found 709. Fixed floors of 0.041 and 0.05 on the anchors' window found 604 and 646. x1.3 was
chosen for this pool class. The x1.0 and x1.3 runs ran on different hosts (4:55 against 3:26
wall), so their times are not compared.

### 7b. Class offsets on the calibrated 1/K0: `im_class_offset` (default on since 0.18.0)

The per-charge CCS line is fitted on the confident anchors, and its window decides which
precursors the search can find. A class of precursors that sits off the line by more than the
window is then nearly absent from the anchors, so the line never moves towards it: the
calibration cannot see what the window hides. The case the key was written for is a singly
charged peptide with a C-terminal K or R. Its proton sits on that side chain rather than on the
N-terminus, and in a non-specific (immunopeptidomics) search, where most singly charged
precursors have no C-terminal K or R, such precursors can lie above the line of their charge
by more than the half-window. A tryptic search does not show this: there nearly every precursor
ends in K or R and the line is fitted on them.

The seed does see these precursors, because the seed search applies no 1/K0 window. With
`rt_im_train.im_class_offset = true` (`im_from_seed`):

1. The per-charge line is fitted on the anchors as before; the key does not change it.
2. Every seed PSM up to `im_window_sizing_q` with an observed and a predicted 1/K0, target or
   decoy (the rows the `seed_decoy_corrected` sizing reads), is put in a class by its charge
   and by whether its C-terminal residue is K or R (`c_terminal_basic`: the last residue letter
   outside a modification bracket).
3. A class takes as offset the decoy-corrected median of observed minus calibrated 1/K0 of its
   rows (`decoy_corrected_quantile` at 0.5 on the signed residuals, so false targets are
   counted out as the decoys of the class are distributed). The offset is a quantile of
   observed residuals, so it stays within what the class's own seed hits show. Three kinds of
   class take none and keep the line:
   - a class the line already rests on, with `im_min_anchors_per_charge` anchors or more: a
     second estimate of what the fit already saw would only add its noise. This is what makes
     the key do nothing for the classes that carry a tryptic search;
   - a class with fewer than 20 true hits, targets minus decoys (`IM_CLASS_MIN_TRUE`);
   - a class whose seed hits are mostly false, with more than half as many decoys as targets.
4. The `seed_decoy_corrected` sizing reads the residuals after the offsets, so a class that
   was off the line no longer widens `w_im` for every precursor. The anchors' own `w_im`,
   which the sizing never goes below, is still the one fitted without offsets.
5. Every library row's calibrated 1/K0 (`im_pred_cal`, and `im_lo`/`im_hi` around it) is the
   line plus the offset of its class. The rows' peptidoforms are decoded once for this and for
   the composition shift.

`cal.json` gains an `im_class_offset` block (`q_max`, `min_true` and, per class with an
offset, `charge`, `c_terminal`, `offset`, `seed_targets`, `seed_decoys`, `anchors`); every
class is also logged with its counts, including the classes that took none. Under `im_window_sizing = anchors`
only the confident targets carry an observed 1/K0 in the seed, so only they are read. A seed
without a `peptidoform` column, a run without an ion-mobility calibration and every run
without 1/K0 are unchanged; with the key off, no output differs from a search before the key
existed.

Measured on two tryptic diaPASEF sets with three NN seeds, key off against on, where it should
do nothing: on a ProteoBench HYE run no class takes an offset and `run_windows.parquet` is
byte-identical; over the six runs 97,100 against 96,957 precursors per run at `run_psm_q` 1%;
on the E. coli entrapment run 17,134 against 17,068 real precursors at an entrapment FDP of
0.50% against 0.43%. On by default since 0.18.0 by the maintainer's decision. Still owed: a
public non-specific search with entrapment, the case the key is for; until then no sensitivity
result is claimed for it.

### DeepLC multitask fine-tune (orchestrator pre-step, default off)

This is not part of `rt_im_train::run`; it runs in the `run` orchestrator between
`search-seed` and Stage B, guarded by `cfg.rt_im_train.finetune_deeplc`
(run.rs:265-303). The same hook, when the fine-tune is off, runs the base-model
re-prediction of section 4c (`sidecar::run_deeplc_repredict`, `library_irt = auto|deeplc`);
`run-experiment` hoists that re-prediction above its per-run fan-out because it does not
depend on the run. Preflight (`run.rs:62-67`) rejects `finetune_deeplc` unless
`predict_frag.deeplc_python` is set; it only checks that the field is present, not
that the interpreter can import DeepLC. The import probe lives in `mumdia doctor`,
which checks `deeplc,numpy,pandas,pyarrow,torch,psm_utils` on that interpreter
(main.rs:368-371) because `deeplc_finetune.py` imports pyarrow, torch and
`psm_utils` as well as `deeplc`. The seed PSMs are searched once on the base
library before the fine-tune and are reused as-is (the search-seed hyperscore does
not depend on iRT), so the fine-tune and Stage B both consume that same seed table;
only the library's `predicted_irt` changes in the newly written `_ft` table between
them.

When enabled, the orchestrator resolves `deeplc_finetune.py`
(`sidecar::resolve_script`, run.rs:271-274), writes a fine-tuned library
`fragment_library_precursors_ft.parquet` (run.rs:275), and rebinds `lib_p` to that
file so both Stage B and `extract` read the fine-tuned iRT (run.rs:265-303). The
manifest entry for `fragment_library_precursors` is replaced by the `_ft` table
(run.rs:291-299), so provenance points at the artifact actually consumed
downstream. The fine-tune is driven through `run_deeplc_finetune` (sidecar.rs:110-155), whose
positional CLI contract is `deeplc_finetune.py <lib_in> <seed> <lib_out> --epochs E
--patience P --q-train Q --batch B`. The worker runs with both `PYTHONUTF8=1` and
`PYTHONIOENCODING=utf-8` set (the `utf8` flag on `run_worker`, sidecar.rs:217-225)
because DeepLC/Keras crash on the Windows cp1252 console. `run_worker` spawns
`python script arg...` and returns an error if the process exits non-zero
(sidecar.rs:226-232); there is no JSON request file, only argv plus the parquet
column contract.

Inside the worker (`scripts/deeplc_finetune.py`): the reference set is the
confident target seed PSMs (`label == "target"`, `spectrum_q <= q_train`, standard
residues only via `is_std`, deeplc_finetune.py:117-121). Note the gate is `<=`
q_train here, whereas the Rust anchor selection uses strict `<` q_train
(rt_im_train.rs:100), so the two reference sets can differ by the boundary rows.
The worker keys the reference dict by `peptidoform` string (`ref[pf] = observed_rt`,
deeplc_finetune.py:117-121), so it joins seed to library by peptidoform, not by
`candidate_id` as the Rust stage does, and it keeps one RT per peptidoform by
last-write-wins in iteration order rather than best-score. The batch size
auto-scales when `--batch 0`: `min(512, max(16, n_ref // 30))`, so each epoch runs
at least about 30 gradient steps; a fixed large batch underfits small references
(deeplc_finetune.py:132-135). `deeplc.finetune(ref_psms, train_kwargs=...)`
transfer-learns the model; predictions come from `deeplc.predict(batch,
model=ft_model)` over the unique standard peptidoforms in chunks of 100_000
(`PREDICT_CHUNK`). DeepLC's multitask models return a 2D array (one column per task
head); `agg` reduces it to one iRT by averaging across heads (`a.mean(axis=1)`).
Prediction is on the DECOY_-stripped underlying sequence (a prefix strip, as
`base_pf`) so decoys land on the same iRT scale as targets. The unique set is built in
Arrow (`library_bases`, `unique_standard_bases`: first-occurrence order, standard
residues only), the seed reference reads only the five columns it uses, the base model
is loaded once and passed to every call, and the rewrite is one Arrow `index_in` lookup
(`rewrite_irt`); all four measured byte-identical to the per-row Python version on
library and multi-head fixtures. The rewritten column overwrites `predicted_irt` in the
output parquet; peptidoforms with no finite prediction, including non-standard ones,
keep their original iRT and are counted in `<lib_out>.summary.json`.

The worker also carries a documented OpenMP crash fix: numpy's OpenBLAS (GNU
OpenMP) and torch's Intel OpenMP coexist only under `KMP_DUPLICATE_LIB_OK=TRUE`,
and each spawns a full thread pool that oversubscribes the CPU during the
sustained backward pass and crashes the machine, so the worker sets the OMP/BLAS
thread caps to 1 before importing numpy and torch (deeplc_finetune.py:6-13, 22-28)
and bounds torch's own training pool to `DEEPLC_FT_THREADS` (default 8) after
import. `deeplc` is imported before numpy for OpenMP load order. The engine passes
`--predict-threads` with its rayon thread count, so the whole-library prediction after
the fine-tune, which is forward-only, no longer runs on the 8 training threads. That
changes the fine-tune path's output on every host with more than 8 physical cores,
whether or not the thread cap binds: the prediction runs on another thread count, which
is float-equivalent but not bit-identical to the previous 8-thread prediction (on a
6,600-row fixture, 24 threads against 8 moved 36 rows in the last bit, at most 6.1e-5;
docs/13, "DeepLC thread cap"), far inside the fine-tune's own draw variance.
`DEEPLC_FT_THREADS` now bounds the training pool only; `--threads` or
`MUMDIA_DEEPLC_THREAD_CAP` bounds the prediction. Both
pools are capped at the physical cores available to the process
(`MUMDIA_DEEPLC_THREAD_CAP`, 0 = no cap; docs/13, "DeepLC thread cap"), and the
resolved numbers are recorded under `torch_threads` in `<lib_out>.summary.json`. The
worker also accepts standalone-only flags the engine never sets, so they take their
defaults: `--device {cpu,cuda}` (the fine-tune's training device; cuda sidesteps the CPU
OpenMP crash entirely. The prediction and the multi-head fit run on the GPU whenever torch
sees one, whatever it says; docs/13), `--threads` and `--max-ref`.

The fine-tune is seeded from `rng_seed` (`--seed`), but not bit-for-bit
reproducible because of kernel nondeterminism, so it can differ across runs. Its main use is library-input mode, where the base iRT is
the imported library value rather than a native or DeepLC prediction and is often
too coarse for a tight RT window.

The fine-tune does not have to run per file. Measured on one run: a library whose
`predicted_irt` was fine-tuned once and predicted over every peptidoform, then
calibrated by this stage's per-run LOESS with `finetune_deeplc = false`, gave
median |RT residual| 6.06 s, MAD 6.11 s, slope 0.9907, intercept 16.4 s, against
6.14 s and 6.18 s for the same run with the per-file fine-tune enabled. Equal or
marginally better. The per-file fine-tune cost 2,166 s of a 5,127 s single-file
run (transfer learning plus whole-library iRT prediction over roughly 5M
peptidoforms), so moving it once per library removed about 42% of that run's wall
clock. Note the scope of the measurement: it compared RT residuals, both of them
in-sample per the caveat above, on a single run. It did not compare identification
counts, and it is not a general result across instruments or gradients. The likely
split of work is that the fine-tune places the library on a sane iRT scale while
the per-run LOESS (rt_im_train.rs:136-140) absorbs this run's chromatography.
Leave `finetune_deeplc = false` when the library iRT was already fine-tuned, and
never pass an already fine-tuned `_ft` library while also enabling the fine-tune,
which would fine-tune a fine-tuned model. Note that CLAUDE.md's validated
sensitivity workflow still specifies per-run fine-tuning, and that benchmark has
not been rerun against a once-fine-tuned library. Until it is, treat the choice as
open: per-run fine-tuning is the benchmarked default, once-per-library is the
cheaper option with equal RT residuals on the one run measured here.

#### Sharded whole-library prediction (`deeplc_predict_shards`, default 0, automatic)

The whole-library prediction after the fit (the fine-tune, the multi-head calibration or
none) can be split across processes with `rt_im_train.deeplc_predict_shards`. The premise
is docs/32's: it attributes the per-process rate (about 6,000 sequences per second) to
featurisation, which is single-threaded Python, so that past some thread count only more
processes would make the prediction faster. The measurement below does not bear that out
on the one CPU measured: there the forward pass dominated and scaled with threads.
Sharding is expected to pay only where one process stops scaling with threads, which is
unmeasured. The parent process fits once and writes the fitted calibration (pickled) or
the fine-tuned model (`torch.save` of the module) into a scratch directory beside
`<lib_out>`; each child
(`deeplc_finetune.py --shard-worker <spec>`) reads it, loads the model once, predicts
its contiguous slice of the unique sequences in the same 100,000-sequence calls one
process would make, and saves its float64 predictions; the parent joins them in slice
order and runs the one rewrite. No shard refits, because a refit from last-bit
differences in the reference predictions could select another head at rank 80. `K` and
the threads per child are a function of the thread budget and the library size only
(`shard_plan`), a child that exits non-zero stops the others and fails the stage, and
the scratch directory is removed either way (docs/13, "Sharded prediction", for a
stopped run and a killed parent). `<lib_out>.summary.json` records the plan
under `shards` (requested, used, threads per shard, and per shard its rows, threads,
model load and prediction time). With the default of one process nothing changes.

Measured on one desktop (i9-13900KS, 24 physical cores, other jobs running; DeepLC 4.5.0
on the CPU; base-model prediction of 322,908 unique sequences from an 800,628-row
synthetic library, calls of 25,000):

| processes x threads | prediction | featurisation | forward pass |
|---|---|---|---|
| 1 x 8 | 53.5 s | 11.5 s | 40.3 s |
| 4 x 2 | 52.7 s | 19.0 s (summed) | 136.2 s (summed) |
| 7 x 1 | 101.4 s | 33.4 s (summed) | 567.2 s (summed) |
| 1 x 2 | 310.0 s | 22.5 s | 283.7 s |
| 1 x 1 | 587.7 s | 22.2 s | 561.8 s |

4 x 2 and 7 x 1 wrote a `predicted_irt` column bit-identical to 1 x 2 and 1 x 1 over all
800,628 rows; 4 x 2 against 1 x 8 differed on 6,507 rows by at most 4.6e-5. On this CPU
the forward pass, not featurisation, dominates at eight threads or fewer and it scales
with threads inside one process, so sharding a budget of 8 gained nothing (four processes
of two threads are 5.9x faster than one process of two, which is the scaling the shards
offer). The case sharding is meant for is the one server A measured: one process got slower
past the host's 64 physical cores (10:41 at 96 threads, 18:09 at 128). The hypothesis is
that featurisation, 11.5 s of 53.5 here, becomes the bound once the forward pass is spread
over many cores; it has not been measured. Whether sharding pays there is the server A A/B
that remains; the survey's arithmetic is 10:41 to 2.5-4.5 min at 8-12 shards.

**Default since 2026-09-27: `0`, automatic.** Measured on the fleet before the default
changed (EPYC 9354, 128 threads, so a budget of 64 capped threads and 8 processes of 8),
against one process, three pools with 10 NN seeds each:

| pool | wall, one process -> automatic | rows of the adapted library moved (max) | peptides at 1% |
|---|---|---|---|
| Astral, 6 runs | 26:00 -> 18:02 | 413 of 10,881,402 (0.05 s) | -0.09% |
| Orbitrap AIF, 5 runs | 29:47 -> 21:04 | 414 of 10,881,402 (0.42 s) | -0.04% |
| entrapment, 1 run | 6:27 -> 3:32 | 298 of 5,828,348 (1.8 s) | -0.05%, FDP 0.988 -> 0.984% |

The same 80 heads were selected every time, and every peptide difference lies inside the
seed spread. On the desktop measured above, one process per 8 threads of a budget of 8 is
one process, so the default leaves it as it was.

## Key types and functions

| name | file:line | what it does |
|---|---|---|
| `RtImTrainParams` | rt_im_train.rs:19-26 | Input struct: seed PSMs path, library precursors path, output windows + cal paths, config, config hash. `config_hash` is a field but `run` never reads it (dead param; see gotchas). |
| `WindowPlan` | rt_im_train.rs:30-40 | Enum `{ Unbounded, Fixed(f64), Calibrated }`: the three window regimes by anchor count. |
| `window_plan` | rt_im_train.rs:42-50 | Maps `(n_train, min_anchors, fallback_width)` to a `WindowPlan`. |
| `sorted_anchor_vectors` | rt_im_train.rs:54-60 | Sorts the best-per-peptide map by `base_peptide_id` into `(train_irt, train_rt)` so the fit is order-stable. |
| `candidate_window` | rt_im_train.rs:65-70 | Builds `(cal, lo, hi)`; returns `(NaN, -inf, +inf)` when calibrated RT or width is absent. |
| `rt_im_train::run` | rt_im_train.rs:72-354 | The stage: join iRT, select anchors, fit, window, apply, write. |
| `linear_fit` | calibrate.rs:6-28 | OLS `y = slope*x + intercept` with degenerate-case guards. |
| `Loess` | calibrate.rs:31-37 | Grid-based local-linear smoother; carries the two boundary extrapolation slopes and the global line as the degenerate fallback. |
| `Loess::fit` | calibrate.rs:42-83 | Sorts anchors, builds a `grid_n`-point local-linear grid, `k = clamp(ceil(span*n),3,n)`. |
| `Loess::predict` | calibrate.rs:87-102 | NaN for a non-finite query (docs/31 F4). Grid interpolation inside range; outside it, the boundary grid value continued with the boundary extrapolation slope, so the map is continuous at both ends. Until docs/29 #10 it switched to the global line there, which on `y = 200 + 10x^2` (span 0.3) jumped from 193.4 to 38.3 at `x = 0` and from 1173.5 to 1018.4 at the top: about 155 s discontinuities for gradient-edge peptides. The extrapolation slope is the
secant of the fitted curve over its end decile, clamped non-negative and to at most four
times the global slope: the pointwise local slope it first used comes from the sparsest,
most one-sided window in the fit, and on noisy anchors it was free to be negative (which
inverts the iRT-to-RT map) or several times the global slope, multiplying a distance that
is unbounded by construction (docs/31 F7). Measured on HYE B01 with the imported iRT and `native_tda`: 45,946 stripped peptides at 1% before, 45,957 after, decoy fraction unchanged; 1.9% of candidates got a different window, almost all with iRT above the anchor range, which the global line had placed past the end of the run. With the DeepLC 4.1.1 re-predicted precursors (`w_rt` 414 s): 48,533 in both arms, 0.2% of windows moved. |
| `local_linear_w` | calibrate.rs:107-153 | Tricubic-weighted local least squares at one point, times the robustness weights of `Loess::fit_robust` when it iterates. |
| `percentile` | calibrate.rs:156-164 | Nearest-rank percentile: sorts a copy, `rank = round(p.clamp(0,1)*(len-1))`. Not interpolated. Empty input returns 0.0. |
| `CalibrationMethod` | config.rs:56-61 | Enum `{ Loess, Linear, None }`; default `Loess`. `None` is rejected at load. |
| `RtImTrainConfig` | config.rs:447-512 | All Stage B config fields (below). |
| `run_deeplc_finetune` | sidecar.rs:110-155 | Sidecar client: `deeplc_finetune.py <lib_in> <seed> <lib_out> [flags]`. |

## Configuration

All fields live under `rt_im_train` in the config (`RtImTrainConfig`,
config.rs:447-512). The struct is `#[serde(default, deny_unknown_fields)]`, so any
unknown key is a hard load error and every field has the default below. The config
surface was pruned, and `CalibrationMethod::None` is a foot-gun rejected at load (config.rs:1336-1342) even
though the enum variant still exists.

| field | default | effect |
|---|---|---|
| `calibration_method` | `loess` | `loess`, `linear`, or `none`. `loess` uses the smoother when anchors suffice, else falls back to linear. `none` is rejected by `Config::validate` (config.rs:1336-1342) because the code path silently degrades to linear. |
| `q_train` | `0.01` | Max `spectrum_q` for a seed PSM to become a calibration anchor (rt_im_train.rs:100) and to enter the DeepLC fine-tune reference (`--q-train`). |
| `p_rt` | `0.95` | Residual percentile for the RT half-window (rt_im_train.rs:182). 0.95 keeps ~95% of anchor residuals inside the window. |
| `rt_window_multiplier` | `1.0` | Scales the residual-percentile window (rt_im_train.rs:182). Larger widens the window: higher recall, more interference. |
| `min_seed_for_calibration` | `50` | Minimum anchors to (a) use LOESS instead of linear (rt_im_train.rs:135) and (b) trust the residual window instead of the fixed fallback (via `min_anchors = max(this, 2)`, rt_im_train.rs:157). |
| `loess_span` | `0.3` | LOESS local-fit fraction; passed as `span` to `Loess::fit` (rt_im_train.rs:137). Fraction of anchors in each local window. |
| `fallback_rt_window_s` | `120.0` | Fixed half-window (seconds) when anchors are too few (`WindowPlan::Fixed`, rt_im_train.rs:168-175); also the upper clamp for adaptive bin widths (rt_im_train.rs:211). |
| `fallback_windows` | `auto` | What a run without a calibration gets (section 4i). `auto`: `library` (since 0.23.0 on every run; before, `unbounded` without 1/K0). `unbounded`: fewer than two RT anchors search the whole gradient and a 4D run without an IM calibration has no 1/K0 window, as before. `library`: the library-range RT window (`calibration_status` `fallback_library`) and the library's 1/K0 plus or minus `fallback_im_window`. `refuse`: fewer than two RT anchors fail the run at `rt-im-train`. Not applied to grouped runs. Omitted from the canonical configuration at the default. |
| `fallback_rt_gradient_fraction` | `0.25` | Under `fallback_windows = library`: the RT half-width as a fraction of the seed's observed RT span (1st to 99th percentile). In (0, 1]. Omitted from the canonical configuration at the default. |
| `fallback_im_window` | `0.07` | Under `fallback_windows = library`: the 1/K0 half-width around the library's `predicted_im`, V s cm^-2. Omitted from the canonical configuration at the default. |
| `finetune_deeplc` | `false` | Enable the DeepLC multitask fine-tune pre-step in `run` (run.rs:265). Requires `predict_frag.deeplc_python` (preflight, run.rs:62-67). On one measured run it was not needed per file once the library iRT had been fine-tuned once: the per-run LOESS reached the same residuals for much less wall clock (see the fine-tune section for the scope of that measurement). |
| `multihead_anchors` | `auto` | Anchors of the multi-head calibration on the run that adapts the library. `search` refits it on the confident targets (`precursor_q <= q_train`, observed RT = `apex_rt`) of a bootstrap search of that run in `<run>/rt_bootstrap/`, and falls back to the seed-anchored library with a warning when that is not possible; refused with `finetune_deeplc`, `multihead_calibration = 0` and `groups.window_groups > 1`. `seed` never does. `auto` is `search` on a run whose seed found fewer than `multihead_search_below` anchors (or only at a relaxed q), else `seed` (section 4f). |
| `multihead_search_below` | `2500` | `auto`'s threshold on the seed anchor count (distinct target base peptides at `q_train`). |
| `q1_calibrate` | `"auto"` | On for a ZT Scan search, off for every other (docs/37_ztscan.md, "Automatic for ZT Scan files"). Scanning-quadrupole spectra only: calibrate the Q1 window (centre offset, half-width, edge width) on the seed fragments and write `q1_calibration` to `cal.json`; changes no other artifact (section 4h). |
| `finetune_epochs` | `25` | Fine-tune epoch cap (`--epochs`); early stopping usually halts sooner. Used only when `finetune_deeplc`. |
| `finetune_patience` | `10` | Early-stopping patience (`--patience`): epochs without val-loss improvement before stopping. |
| `finetune_batch` | `0` | Fine-tune batch size (`--batch`). `0` auto-scales to the seed size so each epoch has ~30+ steps (`RtImTrainConfig`); a fixed large batch underfits small seeds. |
| `multihead_calibration` | `None` (auto) | Number of DeepLC ensemble heads (`80` when auto-resolved; `0` disables multi-head calibration). |
| `anchor_x_filter` | `true` | Drop IQR outlier seed anchors in iRT before fitting the RT curve and window width. |
| `anchor_q_ladder` | `[0.01, 0.05, 0.25]` | Progressive seed q-value cutoffs tried when strict `q_train` yields too few anchors. |
| `relax_im_mass_anchors` | `false` | Opt-in relaxation of anchor thresholds for 1/K0 and mass calibration on sparse runs. |
| `run_windows_f32` | `false` | Store `run_windows` RT/IM bounds in `f32` (`run_windows` schema v2) instead of `f64`. |
| `deeplc_projection_cache` | `"auto"` | Cache root (`"auto"` -> `deeplc_projections/`, path, or `"off"`) for DeepLC base projections (`>= 4.5.0`). |
| `adaptive_rt_window` | `false` | Per-region window instead of one global width (rt_im_train.rs:192-229). Sensitivity-program knob, not yet default-on. |
| `adaptive_rt_bins` | `12` | Number of equal-width calibrated-RT bins for the adaptive window (rt_im_train.rs:202). |
| `rt_window_min_s` | `1.0` | Lower clamp (seconds) for any RT half-window: the global `w_rt`, held-out or in-sample, and every adaptive per-bin width. |
| `library_irt` | `auto` | Library-input mode only. `auto` re-predicts the imported `predicted_irt` with the DeepLC base model when `predict_frag.deeplc_python` is set and keeps it, with a warning, when not; `deeplc` requires the interpreter (preflight); `library` keeps the imported values. Ignored under `finetune_deeplc` and in FASTA mode. Section 4c has the measurement. |
| `deeplc_predict_shards` | `0` | Worker processes for the whole-library DeepLC prediction (multi-head calibration, base-model re-prediction, the prediction after a fine-tune; `deeplc_finetune.py --shards`). The fit happens once, in the parent process, and is handed to every child; each child predicts a slice of the unique sequences cut at a multiple of the 100,000-sequence call, and the slices are joined in order. `K` processes share the thread budget, `budget / K` threads each; `0` is one process per 8 threads, and a GPU always gets one. Bit-identical to one process at equal threads per process, float-equivalent at the same engine thread count. Automatic by default since 2026-09-27 (one process per 8 threads, so one on a desktop budget of 8): 26:00 -> 18:02 and 29:47 -> 21:04 on two six- and five-run experiments with the peptides at 1% inside the seed spread (section "Sharded whole-library prediction"). |
| `im_min_anchors_per_charge` | `50` | IM calibration (section 7): a charge with fewer anchors uses the global CCS fit. Omitted from the canonical configuration at the default. |
| `p_im` | `0.95` | Held-out residual percentile that sizes `w_im` (section 7). Omitted from the canonical configuration at the default. |
| `im_window_multiplier` | `1.3` | Multiplier on that percentile and on the decoy-corrected seed estimate (section 7). 1.0 before 2026-10-22. Omitted from the canonical configuration at the default. |
| `im_window_sizing` | `seed_decoy_corrected` | How `w_im` is sized: from every seed PSM up to `im_window_sizing_q`, decoy-corrected, never below the anchors' value (section 7); `anchors` is the sizing before 2026-10-22. Does nothing without 1/K0. Omitted from the canonical configuration at the default. |
| `im_window_sizing_q` | `0.1` | Highest seed `spectrum_q` that enters the decoy-corrected sizing. Omitted from the canonical configuration at the default. |
| `im_class_offset` | `true` (since 0.18.0) | Per charge and C-terminal residue class (K/R or other), add the decoy-corrected median seed residual to the calibrated 1/K0 (section 7b). Does nothing without 1/K0. Omitted from the canonical configuration at the default. |
| `im_window_min` | `0.005` | Lower clamp of `w_im`, in V s cm^-2. Omitted from the canonical configuration at the default. |
| `window_holdout_frac` | `0.0` | Size `w_rt` from held-out anchor residuals instead of in-sample ones (section 4b). `base_peptide_id % 1000 < round(frac*1000)` selects the holdout; the same rule excludes those peptides from the orchestrated DeepLC fine-tune. Range `[0.0, 0.9]`, `0.0` = off; mutually exclusive with `adaptive_rt_window`. Benchmark-gated. |

## Invariants, determinism, gotchas

- **IM only with 1/K0 on both sides.** `im_pred_cal`, `im_lo`, `im_hi` are filled only
  when the seed carries `observed_im` and the library `predicted_im` (section 7). A 3D run
  never decodes `predicted_im`, writes null IM columns and a `cal.json` without IM keys.
  `predicted_im` is not routed through the finite-iRT checks: a null is NaN, and a row
  without a finite, positive value gets a null IM window.
- **Only targets anchor the fit.** Decoy seed PSMs are excluded
  (rt_im_train.rs:106); admitting them would inject random iRT/RT pairs. Keep this
  filter if you refactor anchor selection.
- **Library is the single iRT source.** Training and application both read
  `predicted_irt` from the same library table (rt_im_train.rs:75-83, 232-233). When
  the fine-tune writes its new table, the orchestrator rebinds `lib_p` to the
  `_ft` file so both this stage and `extract` see the updated iRT. Do not
  reintroduce a second iRT source or imply that the original file was mutated.
- **An imported library may give every modform the same iRT.** The stage trusts
  `predicted_irt` per `candidate_id` (rt_im_train.rs:80-83) and has no way to tell
  an iRT that was modelled for a modified form from one inherited unchanged from
  its unmodified sibling. Measured on one modification-expanded imported library,
  79.7% of stripped-peptide groups carried an identical raw `predicted_irt`
  across all of their modforms, meaning the modification was never modelled;
  Spearman correlation against a proper per-modform prediction was 0.9876 for
  unmodified peptides but only 0.4980 for modified ones. The failure is expected
  to be quiet rather than loud: the unmodified majority dominates the anchors, so
  the fit still converges and the in-sample residuals still look healthy, while a
  modified candidate is centred on its unmodified sibling's RT and is mispositioned
  by however much the modification actually shifts elution. Check the
  within-`base_peptide_id` variance of `predicted_irt` before trusting RT windows
  in a PTM search, and re-predict the expanded peptidoform set with DeepLC if the
  variance is zero. An ungrouped run that reads an imported library's retention times
  as they are (no base-model re-prediction, multi-head calibration or fine-tune) makes
  that check and warns when more than half of the stripped peptides with two or more
  target modforms, at least 20 of them, carry one `predicted_irt` on every modform
  (`rt_health::warn_collapsed_modform_irt`, once per library). It only warns: the
  search goes on with the windows it has.
- **The reported RT residuals are in-sample.** `rt_residual_median_s`,
  `rt_residual_abs_median_s`, and `rt_residual_mad_s` (rt_im_train.rs:293-306) are
  evaluated with `predict` on the anchors that trained the fit, and under LOESS on
  the very points the smoother was fit through (rt_im_train.rs:137). On one
  measured run a reported 6.14 s absolute median was p50 17.6 s and p90 146.3 s
  against DIA-NN retention times for the same run. Quote the field as a fit
  diagnostic, never as the run's RT accuracy, and do not size an external
  tolerance from it.
- **Fewer than two anchors leaves the windows unbounded.** With `n_train < 2` no
  linear map is fit (`slope`/`intercept` are `NaN`), `w_rt` is `None`, and every
  candidate gets `(rt_pred_cal = NaN, rt_lo = -inf, rt_hi = +inf)` with status
  `"insufficient_anchors_unbounded"` (rt_im_train.rs:42-50, 160-167). Downstream this
  is recall-safe: the extractor scans the full isolation-window RT range rather than
  a numeric window. Do not treat `NaN`/infinite rows as a bug. The feature stage
  neutralizes the `NaN` `rt_pred_cal` sentinel explicitly: `calibrated_rt_error`
  (features.rs:337-344) returns a 0 RT error when either `apex_rt` or `rt_pred_cal`
  is non-finite, so the sentinel never contaminates the feature matrix or the
  preliminary competition score.
- **The 1-second floor.** The `Calibrated` global window is floored at 1.0s
  (rt_im_train.rs:182). With too few anchors the fit is near-exact, residuals
  collapse, and this floor would discard true co-elutions, which is exactly why the
  `Fixed` fallback exists for `2 <= n_train < min_anchors` (rt_im_train.rs:152-186).
  Do not remove the fallback branch.
- **`percentile` is nearest-rank, not interpolated** (calibrate.rs:156-164). It
  sorts a copy each call, so it is order-independent, but repeated calls on the
  same data re-sort. This is fine at Stage B sizes.
- **Calibration is order-deterministic (fixed).** `best_per_pep` is still a
  `HashMap`, but `sorted_anchor_vectors` (rt_im_train.rs:54-60, called at 121) sorts
  the anchors by `base_peptide_id` before building `train_irt`/`train_rt`, so
  `linear_fit`'s summation order (calibrate.rs:17-20) is fixed across processes and
  `slope`/`intercept`/`w_rt`/the calibrated RTs are reproducible. `Loess::fit`
  additionally re-sorts by `x` internally (calibrate.rs:45-48). This satisfies
  CLAUDE.md's determinism rule (ordered iteration where floats are summed); do not
  reintroduce a `.values()`-order reduction. The test
  `anchor_vectors_are_sorted_by_base_peptide_id` (rt_im_train.rs:360-375) guards it.
- **The fine-tune is not reproducible.** `deeplc_finetune.py` is seeded from
  `rng_seed` (`--seed`), but not bit-for-bit reproducible because of kernel
  nondeterminism, so `finetune_deeplc = true` makes `predicted_irt`, and therefore
  the whole run, non-reproducible. Treat it as an accuracy lever, not
  a deterministic default.
- **`slope`/`intercept` are emitted in `cal.json` whenever calibration is available,
  including under LOESS** (rt_im_train.rs:128, 286-287, 313-314). Under LOESS they
  are the degenerate fallback (fewer than four anchors, or a local window without
  spread), not the extrapolation model: since docs/29 #10 the map continues the fitted
  curve outside the anchor range. Do not read them as the calibration when
  `method == "loess"`. They are serialized as `null` only when calibration is
  unavailable (`n_train < 2`), since the fit is not computed in that case.
- **`CalibrationMethod::None` still exists but is rejected** at config load
  (config.rs:1336-1342). The stage would otherwise fall through to the linear path
  because `use_loess` matches only `Loess` (rt_im_train.rs:133-135). This fallthrough
  is a known correctness wart (see CLAUDE.md "Correctness").
- **Report schema version is 1** (`artifact::RUN_WINDOWS`, schema.rs:16). Bump it if
  the column set changes.
- **`config_hash` is a dead param in this stage.** Both call sites build the blake3
  config hash and pass it as `RtImTrainParams.config_hash` (run.rs:313,
  main.rs:532), but `run` never reads it (unlike stages that stamp it into their
  report). Do not rely on the report to carry the config hash for Stage B.
- **Anchor gate is `<`, fine-tune gate is `<=`.** The Rust anchor selection keeps
  seed rows with `spectrum_q < q_train` (rt_im_train.rs:100), while the DeepLC
  fine-tune worker keeps `spectrum_q <= q_train` (deeplc_finetune.py:120). The two
  confident-seed reference sets can therefore differ by the boundary rows. Keep this
  in mind when reasoning about why the fine-tune reference count and the calibration
  anchor count are not identical.
- **Fine-tune joins by peptidoform, Stage B joins by `candidate_id`.** The stage
  maps seed to library iRT through `candidate_id` (rt_im_train.rs:109-113); the worker
  maps seed observed RT to library peptidoforms through the `peptidoform` string
  (deeplc_finetune.py:117-121, 189). A library whose peptidoform strings do not match
  the seed's would silently fine-tune on nothing.
- **Test coverage.** `calibrate.rs` has three unit tests: `linear_recovers_line`
  (calibrate.rs:170-176), `loess_tracks_nonlinear` (calibrate.rs:178-185), and
  `percentile_basic` (calibrate.rs:187-191). The stage `rt_im_train.rs` now has three
  unit tests covering the helper functions: `anchor_vectors_are_sorted_by_base_peptide_id`
  (rt_im_train.rs:360-375), `sparse_anchor_policy_is_unbounded_only_below_two`
  (rt_im_train.rs:377-388), and `unavailable_calibration_emits_unbounded_window_and_nan_prediction`
  (rt_im_train.rs:390-401). The full `run` body (anchor selection over a real seed
  table, the LOESS fit path, and the adaptive window) is still exercised only in full
  runs.

## How to extend / modify

- **Change the IM (4D) calibration.** It is section 7: a per-charge linear map in CCS
  space that fills `im_pred_cal`/`im_lo`/`im_hi` only on a run whose seed carries
  `observed_im`; `extract` reads the window for its 1/K0 gate and the IM feature
  family reads `im_pred_cal`. A change there is measured on diaPASEF with the arms of
  docs/35 section 14, and a 3D run must keep its exact `run_windows` and `cal.json`.
- **Change the calibration model.** Extend `CalibrationMethod` (config.rs:56-61) and
  branch in the `predict` closure setup (rt_im_train.rs:133-150). Keep `linear_fit` as
  the universal fallback so a degenerate anchor set never panics. New models belong
  in `calibrate.rs` next to `Loess`, with unit tests like `loess_tracks_nonlinear`
  (calibrate.rs:178-185).
- **Tune the window policy.** The window-derivation logic is localized at
  rt_im_train.rs:152-229 (the `window_plan` match plus the optional adaptive block).
  New window strategies (for example a symmetric-vs-asymmetric window, or a learned
  per-charge width) should be config-gated and default-off, then validated against the
  entrapment holdout before becoming a default, per the sensitivity program
  (`docs/20_sensitivity_and_quantification_playbook.md`).
- **Swap the fine-tune worker.** The contract is purely the CLI and the parquet
  columns (`sidecar.rs:107-155`, `scripts/deeplc_finetune.py`). A replacement worker
  need only accept `<lib_in> <seed> <lib_out>` plus the four flags and rewrite the
  `predicted_irt` column. Preserve the DECOY_-stripping behavior
  (deeplc_finetune.py:45, 153-161, 189) so decoys stay on the target iRT scale, and set a
  seed if you want the fine-tune to be reproducible. The worker also runs
  standalone, which is how a library is fine-tuned once and then reused across
  files with `finetune_deeplc = false`; the engine needs only the rewritten
  precursor parquet.
