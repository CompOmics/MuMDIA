# Troubleshooting index: symptom -> cause -> fix
> Part of the MuMDIA developer documentation (see docs/README.md).

## Purpose

A single lookup for the failure modes that are easy to hit but hard to diagnose,
gathered from docs 01-14, `CLAUDE.md`, and measured runs. Many of these fail
quietly (a silent fallback, a nondeterministic wobble, a void result on a
truncated file, a count that is wrong in the right units) rather than with a
clean error, so the table maps the observed symptom to the underlying cause and
the concrete fix. Code behaviour is cited to `file:line`; the referenced source
is the source of truth if it has moved.

## Lookup table

| Symptom | Cause | Fix |
|---|---|---|
| `cargo build`/`cargo test` crashes intermittently with `STATUS_ACCESS_VIOLATION` or `STATUS_ILLEGAL_INSTRUCTION`, not a clean error | Build target dir sits under the OneDrive-synced tree; sync churn locks and corrupts incremental artifacts | Redirect `build.target-dir` off OneDrive (or set `CARGO_TARGET_DIR`); see `rust/mumdia/.cargo/config.toml.example` |
| rustc crashes with `STATUS_ILLEGAL_INSTRUCTION` while compiling `arrow-ipc` at release opt-level 3 | `arrow-ipc`'s generated FlatBuffer code crashes rustc codegen at opt-level 3 on the Windows toolchain | Keep the `opt-level = 1` pin for `arrow-ipc` (`Cargo.toml:34-35`); do not remove it |
| Sidecar run fails with "worker not found" / a spawn error naming a script path | `predict_frag.sidecar_script_dir` does not resolve to an existing dir from any of the three candidates | Run from the project root, or set `sidecar_script_dir` to a native absolute path (`c:/...`, not a git-bash `/c/...` path) |
| `rescore.classifier = nn_torch` (or `mokapot`) produces `native_tda` scores | A compatibility config explicitly set `rescore.strict = false`, then worker resolution/execution failed and fallback ran | Keep the default `strict = true`; inspect `psms_scored.parquet.report.json` for the classifier actually used |
| `run` aborts with "MS2PIP returned no predictions" | MS2PIP returned an empty map; `predict-frag` has no whole-run native fallback | Fix the MS2PIP env (`mumdia doctor`), or switch to AlphaPeptDeep. `predict_frag.predictor = native` also needs `predict_frag.allow_native_predictors = true` and finds far fewer peptides |
| `run` aborts during the DeepLC predict / fine-tune / MBR step | `predict-frag`, the fine-tune, and MBR propagate worker errors with `?`; only `rescore` falls back | Fix the sidecar env, or disable that path (`finetune_deeplc = false`, `mbr.strategy = none`; `rt_predictor = native` in a FASTA search also needs `predict_frag.allow_native_predictors = true`) |
| `run: refusing to build the library of this FASTA search with native fragment intensities (predict_frag.predictor = native) and native retention times ...` (or `run-experiment:`, `build-library:`, `predict-frag:`) before the digest | A FASTA search whose fragment intensities, or retention times with no fine-tune or explicit multi-head calibration to replace them, come from the native fallback models; both are the engine defaults, so a FASTA search without `--config` gets it too (`rt_health.rs`, `refuse_native_predictors`) | Predict the library with MS2PIP or AlphaPeptDeep and DeepLC (`configs/examples/fasta-sidecars.json`, `fasta-peptdeep.json`, `diapasef.json`; check with `mumdia doctor --config`), or search a DIA-NN-predicted library imported with `scripts/import_diann_lib.py`. `predict_frag.allow_native_predictors = true` runs the native models anyway (`configs/examples/native.json`). See "Seed: no confident targets" below |
| `convert: ...: MS2 spectra name an isolation window target m/z but no lower or upper offset ...` | The converter wrote each MS2 spectrum's target and no window offsets; the SCIEX MS Data Converter writes every Q1 bin of a ZT Scan DIA run that way. Read as before, every spectrum would share one all-ion window and extract would grow until the machine runs out of memory | Set `convert.isolation_half_width` to half the method's Q1 window (1.9 for a 3.8 m/z window). See "Scanning-quadrupole spectra (SCIEX ZT Scan DIA)" below |
| `extract: the fragment-peak matches this extraction holds at once are estimated at ... GiB ..., more than ...` before any probing | The footprint guard: one isolation window holds the run (an all-ion layout), or the windows in flight with this library and these RT windows cannot fit the machine | For an all-ion layout from a scanning-quadrupole run, convert again with `convert.isolation_half_width`; otherwise set `extract.memory_budget_gib` (or `extract.hit_budget_gib`), which bounds what extract holds with byte-identical tables, or lower `extract.windows_in_flight`; on input without 1/K0, also search in isolation-window groups (grouped runs are refused on diaPASEF input, so the message does not name them there). `extract.max_footprint_gib` sets the ceiling, `0` skips the check. See "Scanning-quadrupole spectra (SCIEX ZT Scan DIA)" below |
| The log names the instrument `MS1 spectrum (MS:1000579)` | An engine before 2026-11-10 took the first parameter of the header's parameter group list, which on a SCIEX MS Data Converter file is a spectrum group | Harmless for the search (only `extract.apex_count_window = auto` reads it, and only for an Astral); fixed: the instrument configuration and the groups it names are read |
| A short `--max-spectra` run finds almost nothing | The flag reads the file head and the early gradient is void | Use the full file or externally prepare a mid-gradient mzML slice; `--max-spectra` has no offset |
| A stage on a finished directory stops with `... was thinned by output.retain = evidence`, or a table of a finished run is missing (`spectra/spectra_ms1.parquet`, `first_pass/scored_combined.parquet`, `peptides.parquet`, `peptidoforms.parquet`, a `fragment_library_precursors_*` copy, the first pass's per-run tables of an experiment) | The default retention tier, `evidence`, keeps the results and the evidence tables: it removes the intermediates and the MS1 peak table and keeps MS2 peaks only for the apex scans of the scored rows. The manifest's `retention` block lists every removed and thinned file | For the peak tables, run `mumdia convert` on the input again, into the run's `spectra/` directory, with the run's conversion settings; for anything else, run the search again with `--retain all` (docs/01, "Output retention") |
| A reused `--out-dir` contains contradictory or stale sidecars | `run` recomputes named outputs but does not clear the directory; optional files can remain and a failed rerun can leave an old manifest | Use a fresh output directory for every `run`; reuse artifacts only through explicit standalone stage commands |
| Config load fails with an unknown-field parse error | `#[serde(deny_unknown_fields)]` rejects any unknown or misspelled key (including a removed knob) | Fix or remove the key; check it against the current `config.rs`, not an old config |
| Two runs of the same command give slightly different identification counts | A nondeterministic opt-in path is on: DeepLC fine-tune (seeded from `rng_seed`, but not bit-for-bit reproducible because of kernel nondeterminism) or the PyTorch NN rescorer (approximately reproducible) | Accept the trade for the ID gain, or leave those paths off; set `rescore.seeds > 1` to average out NN variance |
| predict-frag warns that candidates without a prediction were dropped with their pairs | A predictor returned nothing for some peptidoforms; predict-frag drops them with their pairs, counts them in the library report, and stops above a ceiling | Check the predictor env and the dropped count in the library report; a large share points at unsupported modifications or a broken worker |
| Peptide count is a fraction of expectation while the empirical decoy fraction still sits at the target | `--top-peaks-ms2` truncated the MS2 peaks at convert time and baked the truncation into the spectra artifact (`convert.rs:76-79`) | Reconvert uncapped or with a much larger cap; the right cap is acquisition-specific, not a universal preset |
| `mumdia audit` attributes most missed peptides to `DID_NOT_SURVIVE_EXTRACTION` at `candidate_generated` | Any extract loss: the label is a catch-all for "did not survive extract" (presence, matched fraction and every gate rejection; docs/09) | Check the conversion cap first (docs/04), then the gate; do not lower `presence_min_fragments` to compensate |
| Every modified form of a peptide is missing from the output; `precursor_q` reports exactly 1.000 precursors per peptide | `compete.group_by = base_peptide` keys the stripped sequence, not the precursor (`compete.rs:88`), and deletes all but the top-scoring sibling before rescore (`compete.rs:319-340`) | Set `compete.group_by = peptidoform_charge` (`compete.rs:93-98`); required for any PTM search |
| A phospho (PTM) search reports several site variants of one peptide, all accepted, at the same retention time | Positional isomers are separate candidates that do not compete (`compete.group_by = peptidoform_charge`), and shadow demotion exempts the own base peptide; the peptidoform-level q says nothing about the site | Count modified peptides on `isomer_group_q` and read the sites from `localisation.parquet` / `sites.tsv` (`localise.enabled`, docs/36_ptm_localisation.md); treat a peptidoform's site as unlocalised unless the stage localised it |
| `localisation.parquet` calls many peaks `decoy_residue` | The best placement put the modification on the decoy residue (A by default), which is never searched: the site-determining ions do not support any real placement | Expected at a low rate; it feeds `site_flr_decoy`. A high rate means weak fragment evidence at the apex (check `n_sdi_observed`) rather than a fault |
| `cal.json` reports a small `rt_residual_abs_median_s` but RT windows still miss peptides | The residual is measured on the same anchors the calibration was fitted to (`rt_im_train.rs:137`, `rt_im_train.rs:177-185`), so it is in-sample | Treat it as a fit diagnostic; size external RT tolerances from an out-of-sample comparison |
| RT windows in a PTM search behave as if the modification were absent | The imported library gave every modform of a stripped peptide the same `predicted_irt` | Check per-stripped-peptide variance of `predicted_irt` in the library; re-predict iRT per peptidoform |
| A grouped run (`groups.window_groups > 1`) stops with `groups: the retention-time windows would be unbounded` | The seed has fewer than two confident target anchors, or the fit kept fewer than two of them, so every band would extract every candidate over the whole gradient, usually at the configured fragment tolerance, and the memory has no bound (`run_groups.rs:828-880`, `run_groups.rs:438-469`, `rt_im_train.rs:80`) | Check the seed (library, decoys, `search_seed.fragment_tol_ppm`, input file), or the library's `predicted_irt` when the fit lost the anchors; search the run ungrouped; or set `groups.allow_unbounded_rt = true` deliberately. See "Grouped search: unbounded retention-time windows" below |
| `search-seed: too few confident targets at the configured fragment tolerance; the search at the wider tolerance found more and is used` (warning), or `search-seed: done ... confident=0` followed by `rt-im-train: ... using unbounded RT windows` and an extraction that runs out of memory | The run's fragment m/z are off by about `search_seed.fragment_tol_ppm` or more, so the seed at that tolerance finds no confident target and nothing calibrates the offset (+19.6 ppm on the timsTOF Pro runs of PXD028735; `search_seed.rs`, `search_with_widening`) | The warning needs no action: the retry at `fragment_tol_ppm * widen_tol_factor` found the targets and the mass calibration in `<seed>.masscal.json` gives the offset. If the seed still finds nothing, the offset is beyond the retry: raise `search_seed.fragment_tol_ppm` or `widen_tol_factor`, and check the library and its decoys. See "Seed: no confident targets" below |
| `SEARCH DEGRADED: N of M run(s) ... had no retention-time calibration` at the end of a run, `RETENTION-TIME CALIBRATION FAILED for <run>` after `rt-im-train`, or `predict-frag: this FASTA search predicts its library with native fragment intensities` at the start | The seed of those runs left fewer target anchors than `rt_im_train.min_seed_for_calibration`, so their windows were unbounded or the broad fixed fallback; in a FASTA search the usual cause is the native fragment predictor | Predict the library with MS2PIP or AlphaPeptDeep and DeepLC (IM2Deep as well for diaPASEF), or search an imported library; the manifest lists the runs under `rt_calibration_missing`. See "Seed: no confident targets" below |
| A single-file run spends over half an hour before extract starts | `rt_im_train.finetune_deeplc = true` fine-tunes and then re-predicts iRT over the whole library on every file | Fine-tune once into the library's `predicted_irt`, then run with `finetune_deeplc = false` and the per-run LOESS |
| `OSError: [WinError 1114] ... Error loading "...\torch\lib\c10.dll"` (or `[WinError 126]` on a file under `torch\lib`, or `DLL load failed while importing _C`), and the traceback's first frame is `import deeplc` or `import torch` | The Microsoft Visual C++ 2015-2022 x64 runtime is missing or outdated, or an older `msvcp140.dll`/`vcruntime140.dll` earlier on `PATH` is loaded instead of it; torch cannot initialise its DLLs on this machine | Install the latest runtime (https://aka.ms/vs/17/release/vc_redist.x64.exe), reboot, then re-check (`mumdia doctor --config <config>`, or Re-check in the desktop application, whose MSI carries the runtime and whose Components screen offers **Install Visual C++ runtime** for this failure); `where msvcp140.dll` lists every copy Windows finds. See "The torch DLL crash: two causes" below |
| The same `WinError 1114` from a DeepLC worker, and the traceback shows numpy or pyarrow imported before torch | numpy/pyarrow were imported before `deeplc`; DeepLC 4.x is torch-backed and the wrong order aborts torch DLL init | Keep `import deeplc` first (`scripts/deeplc_worker.py:26`); the ordering is load-bearing, do not sort those imports |
| `mumdia doctor` is green, then the run crashes at the DeepLC fine-tune on a missing import | doctor probed only part of what `deeplc_finetune.py` imports, or ran with `--no-import-check` | Current doctor probes `deeplc,numpy,pandas,pyarrow,torch,psm_utils` and imports them for real by default; re-run it after any env change |
| `Parquet error: Disabled feature at compile time: <codec>` | A parquet written outside `mumdia-io` used gzip, brotli or lz4; the parquet crate is built with snappy and zstd only | Write SNAPPY or ZSTD |
| `column '<name>' is not utf8` (for example `column 'peptidoform' is not utf8`) | The string column is arrow `large_utf8`, the polars default | Cast string columns to arrow `utf8` before writing (`table.rs:511`) |
| `library precursor row N has candidate_id M but candidate_id must be the contiguous range 0..ncand` | An externally built library has non-row-aligned candidate ids | Reindex so `candidate_id` is `0..ncand` in precursor row order (`index.rs:112-125`) |
| `library precursors must be ascending by precursor_mz` | The library was not sorted by `precursor_mz`, which the fragment index's candidate-window search assumes | Sort precursors by m/z before assigning `candidate_id` (`index.rs:215-231`); fragments need valid ids but no sorted order |
| An `nn_torch` rescore takes far longer than its measured per-PSM rate predicts | The feature matrix marginally exceeded `MUMDIA_NN_STREAM_GB` (default 4) and fell to the disk-backed streaming memmap | Compute `n_psms x n_features x 4 bytes` up front and raise `MUMDIA_NN_STREAM_GB` if RAM allows (`nn_rescore_worker.py:299`) |
| An `nn_torch` rescore on a desktop is many times slower than the same pool on a server, and the single-run case is not | The worker ran one OpenMP thread per logical CPU. On a hybrid CPU (Intel P + E cores) every parallel op waits for its slowest thread, and the penalty grows with the pool: an i9-13900KS took 118 min at 30 threads for the six-run Astral pool, 74 min at 8, and 11.4 min once subnormals are flushed as well | Since 2026-09-16 the worker caps torch threads at the performance-core count (Windows) or 16; check the `torch cpu threads=` line in the log, and set `MUMDIA_NN_THREAD_CAP` where detection is unavailable (Linux desktops) |
| `peptides.tsv` / `precursors.tsv` / `proteins.tsv` only at the root of a `run-experiment` output tree, none per run | The experiment-wide report is the only valid TSV unit under a pooled rescore: the grouped q columns are assigned to each group's experiment-wide winner | Read the root files (`precursors.tsv` carries `quantity_<run>` plus `normalised_<run>` and `recipe_<run>` when normalisation is active; optional `sites.tsv` appears when `localise` runs); for per-run counts use the split `scored.parquet` on `run_psm_q`; `mumdia report --experiment-dir` rewrites them at another threshold |
| Per-run counts on `peptide_q_value` / `precursor_q` / `pg_q_value` are roughly `1/n_runs` of expectation after an experiment-wide rescore | Those grouped q columns are assigned only to each group's single winning row (`grouped_q`) and the grouping spans the whole experiment | Use `run_psm_q` as the per-file unit after an experiment-wide rescore |
| Per-run quant gated on a different column than `quant.q_filter` names | `run-experiment` overrides `q_filter` and gates on the pooled `q_value` (`run_experiment.rs:490-498`) | Expected; the override is now logged as a warning. Run `quant` standalone to choose the column |
| Pooling more runs into one rescore did not tighten q | `q = (decoys + 1) / max(1, targets)` (`fdr.rs`) has a `+1` pseudocount and `1/T` floor, so pooling does not lower q | Do not attribute per-run count changes to pool size; sub-batch to fit RAM instead |
| `run` / `run-experiment` stop at once with `the output directory is not writable: cannot write a file in ...` (or `cannot create the directory ...`, `cannot rename a file there`) | The results folder takes no write, or takes a write but refuses the rename the engine's artifacts and caches publish with (a cloud-synced folder, a network share, a folder of another account); since 2026-10-31 this is checked before any stage instead of failing minutes in | Choose an `--out-dir` you can write to on a local disk; `mumdia doctor --out-dir DIR` checks one without creating it (docs/14, "Where MuMDIA writes") |
| `storage: the cache root from <source> is not writable ..., so the default caches are OFF for this run` | The cache root (`--cache-dir`, `MUMDIA_CACHE_DIR`, or the per-user cache directory) cannot be written: a read-only shared directory, a profile that may not be written, a roaming or synced profile folder | Nothing is lost but the reuse; point `--cache-dir` or `MUMDIA_CACHE_DIR` at a writable local folder, or set `MUMDIA_CACHE_DIR=off` to silence it. In the desktop application, choose a Storage folder on the Setup screen |
| `the temporary directory from MUMDIA_TEMP_DIR is not usable` (or `from --temp-dir`) at startup | The temporary directory that was asked for cannot be created, written or renamed in | Point it at a writable folder, or unset it to use the system's; `mumdia doctor` reports it instead of stopping |
| A Python worker fails writing into `~/.ms2pip`, `~/peptdeep`, `%TEMP%` or a matplotlib cache, on an account whose home or profile may not be written | MS2PIP and AlphaPeptDeep download their models into the home directory, and the workers write temporary files under the system's temporary directory | Set `MUMDIA_MODEL_DIR` (models in `<dir>/ms2pip`, `<dir>/peptdeep`) and `--temp-dir` / `MUMDIA_TEMP_DIR` (`TMP`, `TEMP`, `TMPDIR` and `MPLCONFIGDIR` of every worker); the desktop application sets both from its Storage folder |

## Build failures

**rustc access violation / illegal instruction under OneDrive.** Building inside
the OneDrive-synced project tree causes the sync client to lock and corrupt
incremental build artifacts mid-compile, which surfaces as intermittent
`STATUS_ACCESS_VIOLATION` or `STATUS_ILLEGAL_INSTRUCTION` compiler crashes rather
than a clean error. The fix is to keep the build target dir off any cloud-synced
tree. On this machine `rust/mumdia/.cargo/config.toml` sets `build.target-dir` to
`C:/Users/<user>/mumdia_build`; that file is machine-specific and gitignored, and
the committed `rust/mumdia/.cargo/config.toml.example` documents the same fix plus
the `CARGO_TARGET_DIR` env-var alternative. A fresh clone with no local
`config.toml` builds into `./target` and works anywhere off a synced folder. Do
not "fix" the redirect back.

**arrow-ipc opt-level pin.** The release profile is `opt-level = 3` with one
exception: `arrow-ipc` is pinned to `opt-level = 1` (`Cargo.toml:34-35`). Its
generated FlatBuffer code reliably crashes rustc codegen at opt-level 3 on the
Windows toolchain (`STATUS_ILLEGAL_INSTRUCTION`). MuMDIA never uses Arrow IPC, so
lowering just that one crate's optimization avoids the crash at no runtime cost.
Do not raise it. Related: keep the pure-Rust dep features (`parquet` no-default +
`snap`, `mzdata` `miniz_oxide`, `Cargo.toml:23-26`); a C-backed codec reintroduces
a cmake/C toolchain requirement.

## Sidecar resolution and silent fallback

**"Worker not found" and the git-bash path trap.** An absolute
`sidecar_script_dir` is used as given; a relative one is tried against the config
file's directory, then next to the executable, and the working directory last
(configs/README.md, "Where the worker scripts have to be"). The specific trap: if
`predict_frag.sidecar_script_dir` is a git-bash-style POSIX path such as
`/c/Users/...`, `std::path::Path::exists` on Windows cannot stat it and returns
false, so resolution falls through to the non-existent path and the worker spawn
fails. Use a native Windows path (`c:/Users/...`) or a plain relative dir run from
the project root, or an absolute in-container path such as `/opt/mumdia/scripts`
in the Docker configs.

**A broken rescorer masked by an explicitly enabled native fallback.** `rescore`
is the only stage that can fall back to `native_tda` when its sidecar fails. With
`rescore.strict = false` (not the default), a failed or misconfigured
mokapot/nn_torch sidecar is logged
as a warning and the run continues on native scores (`strict_or_warn` in
`rescore::run_hashed`). This means a worker that never
resolved (see the path trap above) or crashed produces a completed run whose
scores are silently native, not the classifier the config named. Set
`rescore.strict = true` so any sidecar failure is a hard error
(`strict_or_warn`); this is the production default. Confirm
`params.classifier` and `model_identity` in
`psms_scored.parquet.report.json` match what was intended.

**The torch DLL crash: two causes.** On Windows a torch-backed worker can stop with

```text
OSError: [WinError 1114] A dynamic link library (DLL) initialization routine failed.
Error loading "...\torch\lib\c10.dll" or one of its dependencies.
```

(or `[WinError 126] The specified module could not be found` on a file under
`torch\lib`). Two different faults produce it, and the traceback tells them apart by
what ran before `import torch`.

*Missing or outdated Visual C++ runtime.* The traceback starts at `import deeplc` (or
`import torch`) as the worker's first import, goes through `deeplc/core.py` to
`import torch`, and ends in `torch/__init__.py`'s `_load_dll_libraries`. Nothing was
imported before torch, so the order is not the cause: torch cannot initialise its DLLs
on this machine. The PyTorch wheels the shipped environments pin (`torch==2.14.0+cpu`
in `env/console-requirements.txt`) need the Microsoft Visual C++ 2015-2022 x64 runtime.
Install the latest one from https://aka.ms/vs/17/release/vc_redist.x64.exe, reboot,
then check again. If it is installed already, an older `msvcp140.dll` or
`vcruntime140.dll` in a directory earlier on `PATH` (some vendor software installs its
own copy) can be loaded in its place; `where msvcp140.dll` lists every copy Windows
finds, in the order it tries them, and the first one wins.

This case used to pass every check: `mumdia doctor` and the desktop application's
component screen asked `importlib.util.find_spec`, which locates a package without
executing it and so never loads a DLL. `doctor` now imports each role's modules for
real (`deeplc` first, then one torch operation; `--no-import-check` skips it), and the
desktop application does the same when an installation finishes and the first time a
session finds an installed environment, with a Re-check button for after the fix. A
torch-backed worker that fails during a run is followed by the same real import, and its
error then carries the runtime hint when the import reproduces the DLL failure
(`sidecar::failure_diagnosis`).

The desktop application also removes the cause where it can. Its MSI merges Microsoft's
Visual C++ x64 runtime merge module, so installing MuMDIA installs the runtime (offline,
and never over a newer one). On a machine where that did not happen, the Components
screen shows **Install Visual C++ runtime** beside Re-check whenever the import failed
this way: on that click only, it downloads the redistributable from the link above,
refuses it unless Windows reports a valid Authenticode signature from Microsoft
Corporation, runs it elevated (`/install /passive /norestart`, after Windows' permission
prompt), reads its exit code (1638, already installed, points at the `PATH` case above;
3010 asks for a restart) and then tests the packages again. `desktop/README.md`, "The
Visual C++ runtime", has the details.

*Import order.* The traceback shows numpy or pyarrow imported before torch, in the
worker's own module. `scripts/deeplc_worker.py` must `import deeplc` before numpy and
pyarrow (`scripts/deeplc_worker.py:26`). DeepLC 4.x is torch-backed, and on Windows
importing numpy (and the pyarrow that follows it) first aborts torch's DLL
initialisation outright. `deeplc_finetune.py` already ordered its imports this way;
the prediction worker deferred `import deeplc` into `main()`, which put it after the
module-level numpy and pyarrow and reproduced the crash. The ordering is load-bearing,
not stylistic, so do not sort those imports. The bug stayed latent for a long time
because imported-library mode skips `predict-frag` entirely: only a FASTA-mode library
build reaches the native RT-prediction path. Both shipped workers are ordered
correctly, so a traceback whose first import is `import deeplc` is the runtime case
above.

**A green doctor that still crashes at fine-tune.** `mumdia doctor` probes the
DeepLC interpreter for `deeplc,numpy,pandas,pyarrow,torch,psm_utils`
(`main.rs:370`), because `deeplc_finetune.py` imports pyarrow, torch and
psm_utils on top of deeplc itself. A narrower probe let a green doctor precede a
crash at the fine-tune step, which on an experiment-wide batch is discovered long
after the run was launched. In practice DeepLC 4.x pulls torch and psm-utils
itself, so the extra names usually catch a missing pyarrow; the check asserts
what the scripts import rather than what the dependency tree implies. Re-run
doctor after any environment change instead of trusting an earlier green result.
Since the real-import check, a green doctor also means each of those modules loaded in
a fresh interpreter, not only that it was found; that costs a few seconds per role,
bounded at 120 s, and `--no-import-check` (or `MUMDIA_DOCTOR_IMPORT_CHECK=0`) restores
the location-only check.

## Sidecar interpreter not found, or the wrong one used

**Symptom.** `... is required by this configuration but no usable interpreter was
found`, or a run that reaches rescore and fails on a missing module.

**Cause and fix.** The role's field is absent or `"auto"` and nothing on the
machine could import what the worker imports. The message lists every place that
was searched and every module that was required. In order of directness: name the
interpreter in the config; export the role's variable
(`MUMDIA_PYTHON_RESCORE`, `MUMDIA_PYTHON_DEEPLC`, `MUMDIA_PYTHON_MS2PIP`,
`MUMDIA_PYTHON_PEPTDEEP`, `MUMDIA_PYTHON_IM2DEEP`); or activate an environment so `CONDA_PREFIX` or
`VIRTUAL_ENV` points at it. `env/mumdia-rescore.yml` and `env/mumdia-deeplc.yml`
build suitable environments.

**Symptom.** Discovery picks an interpreter you did not expect.

**Cause and fix.** An activated environment (`CONDA_PREFIX`) outranks `PATH`, and
a role-specific variable outranks both. Run
`mumdia doctor --config <your config>`: it reports the resolved path, the
provenance (which rule matched), and the versions found. Pin the path in the
config when the machine has several candidate environments.

**Symptom.** `doctor` is green but a DeepLC run's retention-time windows look
wrong.

**Cause and fix.** Check the DeepLC version `doctor` prints. Below 4.6.1 it fails,
because the 4.0.0a2 multitask preview overfits per-run fine-tuning badly enough to
invert RT-model rankings (see the retention-time section below), 4.4.x lacks what
the default projection cache reads, 4.5.x lacks `LatentIRLSCalibration`, and 4.6.0's
default model predicts retention times less accurately than the one 4.6.1 restored. That is a different result, not a slower one.

## No fallback outside rescore

Only `rescore` has a native fallback. The predictor and fine-tune stages propagate
worker errors with `?` and abort the whole run:

- **MS2PIP** hard-bails with `bail!("MS2PIP returned no predictions")` when the
  worker returns an empty map (`predict_frag.rs`); any other MS2PIP error
  propagates through `?`. There is no whole-run native fallback.
- **DeepLC predict** propagates worker errors through `?` (`predict_frag.rs`).
- For both predictors, a candidate the worker returned nothing for is dropped
  from the library with its pair, warned about and counted in the library report;
  predict-frag stops when the dropped share exceeds a ceiling (docs/13).
- **DeepLC fine-tune** propagates errors (`rt_im_train.rs`), so a fine-tune
  failure aborts `run` with no fallback.

If any of these fails, fix the sidecar env (`mumdia doctor` probes the configured
interpreters) or switch that path back to native (`predict_frag.predictor =
native`, `predict_frag.rt_predictor = native`, `rt_im_train.finetune_deeplc =
false`).

## Scanning-quadrupole spectra (SCIEX ZT Scan DIA)

Symptom, before 2026-11-10: `convert` reports one isolation window for a ZT Scan DIA run, the
seed runs normally (half an hour on a 42 GB run), and extract then grows past several
hundred GB within minutes and is killed, with nothing written. Since then convert refuses
the file instead, with a message naming the layout:

```text
convert: ...: MS2 spectra name an isolation window target m/z but no lower or upper offset
(10000 such spectra in the part of the file read; ...) ... The targets are those of a
scanning-quadrupole acquisition (SCIEX ZT Scan DIA, or Scanning SWATH): 663 distinct targets
from 394.256 to 898.271 m/z in steps of 0.7614 m/z ...
```

Cause: the SCIEX MS Data Converter writes every Q1 bin of the sweep as an MS2 spectrum
carrying its target and no offsets, and the engine read a window without offsets as
all-ion, the whole m/z range, so the run had one window that every candidate shared.

Fix: since 0.12.0 a scanning quadrupole that names its targets alone (SCIEX ZT Scan DIA) is
read with the half-width its isolation census suggests (five steps of the sweep) and searched
with the ZT Scan analysis without any key (docs/37_ztscan.md, "Automatic for ZT Scan files"),
so the message above now means a file of another layout, which needs its half-width set; a ZT
Scan method whose window is not five steps wide needs it set too:

```json
{"convert": {"isolation_half_width": 1.9}}
```

Search with a library restricted to the precursor range the method scanned. Each bin
is then a window of its own; docs/04_convert.md, "SCIEX ZT Scan DIA", has the measurements,
and docs/37_ztscan.md the guide and the recipe (`configs/examples/ztscan.json`). To know
before a run, `mumdia peak-census --mzml <run> --max-spectra 10000` prints an `isolation`
block (`convert_refuses`, `scanning_quadrupole`, a `suggested_half_width`); the desktop
application asks it of every selected mzML and fills the half-width in. Since v0.18.1,
when ProteoWizard `msconvert` writes a ZT Scan sweep with one-step windows
(`offset_bins` <= 0.6 * `isolation_half_width`), MuMDIA recognises that as ZT Scan too
and widens those windows in `convert` (older `msconvert` outputs with no isolation target
or precursor metadata at all remain blocked by the footprint guard and should still be
converted with SCIEX MS Data Converter).

## Truncated-run void

`--max-spectra N` on `convert` or `run` reads only the first N spectra across all
MS levels (`convert.rs:121`; the flag is documented at `docs/04_convert.md:245`).
The early chromatographic gradient is void, so a few thousand leading spectra
carry almost no identifiable peptides and a short cap will look like a broken
engine. For meaningful identifications use the full file, or externally create a
mid-gradient mzML slice and run that file. `--max-spectra` itself cannot seek to
an offset. This is expected behaviour, not a bug.

## Peak truncation: `--top-peaks-ms2`

`peaks_of` (`convert.rs:76-79`) keeps the `top_n` most intense peaks of each MS2
spectrum and writes the truncated spectrum into the spectra artifact, so the
truncation is permanent for every downstream stage. `extract` applies no cap of
its own and consumes whatever `convert` wrote. `search_seed.top_n_peaks`
(`config.rs:410-415`) is a separate, non-destructive limit that only bounds seed
index-probing cost. The two are distinct mechanisms but not fully independent:
the seed selects its peaks from whatever `convert` already wrote, so a conversion
cap below `top_n_peaks` also shrinks the seed's input. Above it they do not
interact, which is why moving the conversion cap from 300 to uncapped left seed
output identical (80,474 PSMs, 14,877 confident) while the end-to-end result
changed substantially. Both `convert` and `run` default `--top-peaks-ms2` to `0`
(uncapped).

The right cap is acquisition-specific, and `300` is aggressive on anything but
the chimeric AIF benchmark run it was originally tuned on. On one 50-window
Orbitrap DIA run, `--top-peaks-ms2 300` discarded 78.6% of all MS2 peaks and
truncated 85.5% of spectra, because even the 25th-percentile spectrum holds 572
peaks. On the AIF run only 4.7% of spectra exceed the same cap.

End-to-end on that 50-window file, with only this flag changed:

| Arm | `peptides.tsv` rows @ `peptide_q_value` <= 0.01 | Protein groups | Empirical decoy fraction |
|---|---|---|---|
| `--top-peaks-ms2 300` | 25,425 | 4,554 | 0.99% |
| uncapped | 63,237 | 7,336 | 0.99% |

The decoy fraction is identical in both arms, so this is a sensitivity
difference, not a loosened threshold.

The mechanism is peak-group formation, not scoring. With most peaks gone,
`extract.presence_min_fragments` (default 3) cannot be met and the candidate
returns no peak group (`extract.rs:1926-1931`). That reading rests on the cap
dose-response, not on the audit label: `DID_NOT_SURVIVE_EXTRACTION` is a
catch-all for any extract loss (docs/09). `mumdia audit` on the capped arm,
restricted to peptides the reference search confirms are present, put
49,105 of 78,782 (62.3%) at `candidate_generated` with `DID_NOT_SURVIVE_EXTRACTION`; only
5,380 were lost to FDR and 355 to competition. A counterfactual replay against
the uncapped artifact recovered 41,948 of those 49,105 (85.4%). Do not lower
`presence_min_fragments` to compensate: that trades a real fragment requirement
for a truncation artifact.

Fix: reconvert without the cap, or with a cap taken from this run's own peak
census. Recovery is graded rather than binary, so a peak-volume budget can still
be spent deliberately; `docs/04_convert.md` ("Choosing `--top-peaks-ms2`") holds
the peak census, the cap dose-response, and the extraction cost of uncapping, and
`docs/20_sensitivity_and_quantification_playbook.md` holds the pre-flight
saturation check to run before trusting any cap.

## Competition deletes modforms before rescore

**`compete.group_by = base_peptide` is a misnomer.** The enum variant is named
`Precursor`, but the group key built at `compete.rs:88` is
`(base_peptide_id, label_code, 0, peak_rank)`, and `base_peptide_id` is the
stripped-sequence identity (`import_diann_lib.py:137` factorises
`Stripped.Sequence`). `resolve_competition` then keeps only the highest
`prelim_score` member of each group and deletes the rest (`compete.rs:319-340`),
before rescore and before any FDR estimate. Every charge and every modification
variant of one stripped peptide therefore collapses to a single surviving row.

On a modification-rich imported library this deleted 880,464 of 1,890,239
extracted candidates (46.6%). With `compete.group_by = peptidoform_charge`, which
keys `(peptidoform_id, label, charge, peak_rank)` (`compete.rs:93-98`), compete
removed zero rows and precursors per peptide moved from 1.000 to 1.174, against
about 1.126 reported by DIA-NN on comparable data. The peptide count was
unchanged, so the precursor-level key costs nothing at the peptide level.

The observable symptom in a PTM search is that the modified form is simply absent
from the output whenever its unmodified or alkylated sibling scored higher, which
is the usual case. For modification work treat `peptidoform_charge` as required
rather than as a benchmark-gated option. Note also that a `precursor_q` produced
under the default key is a base-peptide count, not a precursor count.

## Retention time: in-sample residuals, fine-tune scope, modform iRT

**`cal.json` residuals are in-sample and optimistic.** `rt-im-train` fits the
LOESS on the seed anchors (`rt_im_train.rs:137`) and then derives the RT window
half-width from a percentile of the residuals of those same anchors
(`rt_im_train.rs:177-185`). The reported `rt_residual_abs_median_s` is therefore
a fit diagnostic, not a prediction-error estimate. Measured on one run, a
reported 6.14 s became p50 17.6 s and p90 146.3 s when the same calibration was
scored out-of-sample against an external search's retention times, roughly 3x
worse at the median and much worse in the tail. Size any externally imposed RT
tolerance from out-of-sample numbers, and do not read a small `cal.json` residual
as evidence that the windows are wide enough.

**Per-file DeepLC fine-tuning is not required.** `rt_im_train.finetune_deeplc =
true` fine-tunes on the run's own seeds and then re-predicts iRT across the whole
library, which on a large library cost 2,166 s of a 5,127 s single-file run
(about 36 minutes). A library whose `predicted_irt` was fine-tuned once and
predicted over every peptidoform, combined with the per-run LOESS calibration
only (`finetune_deeplc = false`), gave median absolute RT residual 6.06 s, MAD
6.11 s, slope 0.9907, intercept 16.4 s, against 6.14 s and 6.18 s with per-file
fine-tuning. Equal or marginally better, at no per-file cost. Fine-tuning is
still the right call when a library's iRT has never been calibrated for the
instrument or gradient at all; it is the repeated re-fitting on every file that
is wasted.

**An imported library may give every modform the same iRT.** Measured on a
modification-expanded imported library, 79.7% of stripped-peptide groups had an
identical raw `predicted_irt` across all their modforms: the modified forms
inherited the unmodified form's retention time and the modification was never
modelled. Spearman correlation between the raw iRT and a properly predicted iRT
was 0.9876 for unmodified peptides but 0.4980 for modified ones. Before trusting
RT windows in a PTM search, check the per-stripped-peptide variance of
`predicted_irt` in the library; if it is zero for most groups, re-predict iRT per
peptidoform.

## Seed: no confident targets

**Symptom.** `search-seed: done ... confident=0` (or a handful), then `rt-im-train: too few
seed anchors ... n_anchors=0`, `fewer than two target anchors; using unbounded RT windows`
and `too few ion-mobility anchors; ... the IM windows are null`, then an extraction over every
candidate of the library whose memory grows until the host or a watchdog stops it. Since the
tolerance retry the seed may instead warn `too few confident targets at the configured
fragment tolerance; the search at the wider tolerance found more and is used`.

**Cause.** The seed scores fragments at one tolerance, `search_seed.fragment_tol_ppm` (20
ppm), and the mass calibration measures the offset only from the confident targets that
search finds. Fragment m/z that are off by about the tolerance match almost nothing. On the
timsTOF Pro HYE runs of PXD028735 the seed found 0 confident targets at 20 ppm and 3,937 at
40 ppm, where the calibration measured +19.6 ppm (MAD 10.3); the jobs of that dataset reached
332-404 GB in extraction. A seed can also find nothing for other reasons: a library without
valid decoys, a run with almost no signal, or a library that does not match the sample.

**Fix.** `search_seed.widen_tol_below` (50 by default) retries the seed once at
`fragment_tol_ppm * widen_tol_factor` (2x) when fewer targets pass `fdr_seed`, and keeps the
wider search when it finds more (`docs/07_search_seed.md`, "Tolerance retry"); the warning
above says it did, and the seed report's `widen_tol` block records both counts. When even the
retry finds nothing, raise `search_seed.fragment_tol_ppm` (or the factor) for that
acquisition, or check the library and its decoys. The bands of a grouped run do not retry; a
grouped run stops instead (next section).

**Cause: native fragment intensities.** A FASTA search whose library was predicted with the
native heuristic (`predict_frag.predictor = native`, the engine default) often finds no
confident target in the seed at any tolerance, because the predicted intensities rank the
wrong fragments: the search space is right and the scores are not. The same mechanism is
recorded for heuristic charge-2 fragments under MS2PIP's single-charge models (CLAUDE.md,
`HCDch2`). It needs no instrument offset to happen. A desktop user searched twelve diaPASEF
runs this way, with native retention times and no 1/K0 predictor as well: every run had
`n_anchors=0`, every run was extracted with unbounded windows, and the search took about ten
hours and reported a small fraction of the identifications the data hold. The tolerance
retry cannot help here. Predict the library with MS2PIP or AlphaPeptDeep and DeepLC (with
IM2Deep for diaPASEF; `configs/examples/fasta-sidecars.json`,
`configs/examples/diapasef.json`), or search an imported library. Such a FASTA search is
now refused before the digest unless `predict_frag.allow_native_predictors` is set
(docs/06, "The native predictor models"). Another desktop FASTA search on the native
fragment and retention-time models found 33.6k precursors where a DIA-NN-predicted library
gave 129k with the same engine.

**How it is reported.** A FASTA search on native fragment intensities, or on native
retention times that nothing replaces, is refused before the digest (`run: refusing to build
the library of this FASTA search with ...`) unless `predict_frag.allow_native_predictors` is
set; with it, the search logs `predict-frag: this FASTA search predicts its library with
native fragment intensities ...` before its first stage. A run that ends `rt-im-train`
without a calibration logs `RETENTION-TIME CALIBRATION FAILED for <run> (<n> target
anchors, status ...)`, with the likely causes; the native predictors are named first when the library's own report
(`fragment_library_fragments.parquet.report.json`, `params.fragment_predictor`) says they
predicted it. `run` and `run-experiment` end with `SEARCH DEGRADED: N of M run(s) in the
first pass had no retention-time calibration ...` and record each such run, with its pass,
status and anchor count, under `rt_calibration_missing` in `manifest.json` (or in the
`experiment` block of `experiment_manifest.json`). The field exists only when a run had no
calibration (`stages/rt_health.rs`), and the desktop application shows it at the top of the
results screen.

**Why the search is not stopped.** An ungrouped search with unbounded windows is slow, not
fatal, and some runs have no anchors legitimately: a blank well of a single-cell plate, or a
run the second pass of `run-experiment` searches again on the consensus retention times of
the others. A stop would end those experiments. A grouped search, where unbounded windows
multiply the memory by the number of bands, stops (next section).

**Cause: a seed at the edge of its FDR floor (low-input diaPASEF).** The seed's q is
`(decoys + 1) / targets`, so a confident target at 1% needs 100 targets ranked above the
first decoy. A single cell whose seed ranks only a few hundred real peptides lands on one
side or the other of that line: on three single-cell diaPASEF plates of the v0.15.0 sweep the
anchor counts at 1% were 0 on most runs and 100 to 450 on the rest, never between, and a
reference search of the same runs found about half the precursors per cell of the plates
that worked. The relaxed `anchor_q_ladder` then gives a few runs 2 to 49 anchors (the fixed
120 s window), but the ion-mobility calibration needs `min_seed_for_calibration` anchors at
the seed's own cut, so on diaPASEF such a run has no 1/K0 window either, and extract
estimated 160 to 875 GiB of hits for single runs, past the memory watchdog and the footprint
guard (`extract.max_footprint_gib`).

**Fix for that case.** `rt_im_train.fallback_windows = "library"` (docs/08 section 4i), which
the default `auto` is on every run since 0.23.0, bounds both windows from the library: the library iRT range mapped onto the run's
gradient with a half-width of `fallback_rt_gradient_fraction` (0.25) of it, status
`fallback_library`, and on a run with 1/K0 and no ion-mobility calibration the library's
1/K0 plus or minus `fallback_im_window` (0.07). `fallback_windows = "refuse"` fails a run
without anchors at `rt-im-train` instead of extracting it over the whole gradient. A run whose
`cal.json` has `calibration_status` `fallback_library` was searched in that window. Before
0.23.0, `auto` left the windows of a run without 1/K0 unbounded.

## Grouped search: unbounded retention-time windows

**Symptom.** A grouped run (`groups.window_groups > 1`) stops with an error that begins
`groups: the retention-time windows would be unbounded`. The message names the run's output directory and
gives the number of target anchors, the number of bands and the fragment tolerance extract
would have used. Usually it comes right after `seed-pool`, before any DeepLC step.

**Cause.** The seed has fewer than two confident target anchors (`spectrum_q` below
`rt_im_train.q_train`), or, more rarely, the retention-time fit kept fewer than two of them
because their re-predicted iRT is not finite or `rt_im_train.anchor_x_filter` removed them;
the message says which. `rt-im-train` then has no mapping from iRT to retention time and
falls back to unbounded windows, and a seed without anchors usually leaves the fragment
tolerance at the configured `search_seed.fragment_tol_ppm` as well. Every band would
extract every candidate over the whole gradient. On one 63-band Astral immunopeptidomics
run with a 203M-precursor 8-12-mer library, a 150 GB watchdog stopped the extraction at
153 GB on v0.8.0 and at 156 GB on the earlier engine 6333855, and a sweep job reached
507.6 GB before the host stopped it; on a file whose seed gave anchors the same
configuration peaked at 34-35 GB on v0.8.0 and 49 GB on 6333855. Since 2026-10-23 the grouped run refuses such a
seed or fit before a band extracts with it (`docs/33_window_groups.md` section 4c). The
ungrouped path is unchanged and still falls back to unbounded windows.

**Fix.**

- Check the seed first. A seed without confident targets points to the library and its
  decoys (decoys that score like targets), the seed's fragment tolerance
  (`search_seed.fragment_tol_ppm`), or the input file (empty, truncated or blank). The
  pooled `seed_psms.parquet` and its `masscal.json` are written before the check. A grouped
  run takes its anchors at `rt_im_train.q_train` and does not relax that cut through
  `rt_im_train.anchor_q_ladder` as an ungrouped run does.
- When the message says the fit kept fewer anchors than the seed had, check the library's
  `predicted_irt` and the DeepLC step that rewrote it in this run.
- Search the run ungrouped (`groups.window_groups = 1`) if the library fits in memory
  without bands.
- To extract with unbounded windows deliberately, set `groups.allow_unbounded_rt = true`.
  The run then behaves as before and logs a warning that names the key.

## External Parquet and library preconditions

Anything written outside `mumdia-io` and then read by the engine has to match the
reader exactly. Two defaults of common Python writers break it:

- **Compression.** `mumdia-io` writes SNAPPY (`MUMDIA_PARQUET_COMPRESSION=zstd` writes
  ZSTD) and reads SNAPPY, ZSTD and uncompressed: the parquet crate is built with no
  default features plus `snap` and `zstd` (`rust/mumdia/Cargo.toml`). Any other codec
  fails with `Parquet error: Disabled feature at compile time: <codec>`. Polars'
  default zstd reads.
- **String type.** String columns must be arrow `utf8`. A `large_utf8` column
  fails with `column '<name>' is not utf8` (`table.rs:511`). Polars produces
  `large_utf8` by default; cast before writing.

Two structural preconditions on a library are checked explicitly and fail loudly
rather than corrupting results:

- `candidate_id` must be the contiguous, row-aligned range `0..ncand` in the
  precursor table's row order (`index.rs:112-125`). Violating it would misgroup
  fragments.
- Precursors must be ascending by `precursor_mz` (`index.rs:215-231`), because
  the fragment index's `partition_point` candidate-window search assumes it. An
  unsorted import would otherwise silently return wrong candidate windows.

Fragments are grouped by a counting sort over `candidate_id`, so they need valid
ids but not a sorted order. The decoy-builder scripts satisfy both preconditions;
a target-only import fed straight to the engine must satisfy them itself, which
is why `import_diann_lib.py` sorts by `Precursor.Mz` before assigning ids.

## Rescore scale and backend selection

**`nn_torch` silently taking the slow path.** The NN worker picks its backend
from the size of the feature matrix: in memory at or below
`MUMDIA_NN_STREAM_GB` (default 4), a disk-backed streaming memmap above it
(`nn_rescore_worker.py:299`). The threshold is a cliff, not a taper. A 4.31 GB
matrix against the 4.00 GB default fell to the streaming backend and ran much
slower for an 8% overshoot. The matrix is `n_psms x n_features x 4 bytes`, so
compute it before launching and either raise `MUMDIA_NN_STREAM_GB` if RAM allows
or choose the streaming path deliberately.

**Sub-batching a pooled rescore is statistically free.** The streaming backend
measured 0.834 ms/PSM and scales linearly, so a pooled rescore is bounded by RAM
and storage rather than by statistics. `rescore --competed` accepts several
competed tables, stamps `source` with the index of the input table each PSM came
from (the input merge of `rescore::run_hashed`), and computes a per-source
`run_psm_q` alongside the pooled `q_value` (`per_source_q`). Pooling
therefore never costs per-run FDR, and splitting a large experiment into batches
that fit memory does not change what any single run's q means. Batch to fit RAM,
not to chase a q target.

## run-experiment: reporting and q units

**Experiment report outputs.** `run-experiment` runs `report::run_experiment` at the
experiment root and writes `peptides.tsv`, `precursors.tsv`, `proteins.tsv` (plus
`sites.tsv` when `localise` runs) across all runs; there are no separate per-run TSVs
in the sub-run directories. Per-run counts come from the split `scored.parquet` tables
on `run_psm_q`, or from running `mumdia report` directly on an output directory.

**Grouped q columns are per-winner and experiment-wide.** `peptide_q_value`,
`precursor_q` and `pg_q_value` are assigned only to each group's single winning
row; every losing sibling keeps 1.0 (`grouped_q`). That is correct for
an experiment-wide count, but the grouping spans the whole experiment, so
counting one run's rows on those columns yields roughly `1/n_runs` of the
expected number and is meaningless as a per-file figure. The correct per-file
unit after an experiment-wide rescore is `run_psm_q`.

**Per-run quant ignores `quant.q_filter`.** `run-experiment` overrides the
configured filter and gates each run's quant on the pooled `q_value`
(`run_experiment.rs`). This is deliberate, and changing `q_filter` does
not select a source in any case, but it was previously silent; it now logs a
warning naming both the configured and the used column. To gate on a different
column, run `quant` standalone against the split scored table.

**Pooling more runs does not tighten q.** `q = (decoys + 1) / max(1, targets)`
(`fdr.rs`) has a `+1` pseudocount that makes a larger pool slightly looser on
matched ratios, and a `1/T` floor that moves with pool size (unlike pure
scale-invariance; see `docs/20_sensitivity_and_quantification_playbook.md`). Per-run
count differences between a small and a large pool come from the model the
rescorer learned on the pooled data rather than pool size inflating significance.

## Config load errors

Every config struct in `config.rs` carries `#[serde(deny_unknown_fields)]`, and `Config::from_json` parses with unknown-key rejection before
validating. An unknown or misspelled key is therefore a hard load error, not a
silently-ignored no-op; keys retired in `0.15.0+` are rejected when set to non-default
values with the release and reason (`config/retired.rs`), while retired keys still set
to their old default keep loading cleanly. Check any offending key against
`docs/24_config_reference.md`. Separately, `Config::validate` rejects a few footgun
combinations that would otherwise produce invalid results, for example
`digest.decoy.strategy = diann_shift` (zero decoys and an invalid FDR) and
`rt_im_train.calibration_method = none` (silently falls through to the linear fit);
the committed defaults always pass.

## Run-to-run nondeterminism

The native engine is byte-reproducible; two opt-in paths are not, and neither is
on the default path:

- **DeepLC multitask fine-tune** (`scripts/deeplc_finetune.py`, invoked by
  `sidecar::run_deeplc_finetune` at `sidecar.rs:111`) is seeded from `rng_seed`
  (`--seed`), but not bit-for-bit reproducible because of kernel nondeterminism,
  so the rewritten iRT and every downstream artifact vary run to run.
- **PyTorch NN rescorer** (`scripts/nn_rescore_worker.py`) seeds torch and numpy
  per seed and uses a content-hash fold split, but training is only approximately
  reproducible; its own header says so (`nn_rescore_worker.py:29-30`). The
  `adam` solver plus BLAS threading drifts the scores slightly.

Enabling either breaks byte-reproducibility; that is a known and accepted trade
for the identification gain. To damp the NN variance, set `rescore.seeds > 1` to
ensemble seeds and average the out-of-fold scores
(`nn_rescore_worker.py:29-30`). If bit-exact reproducibility is required, leave
`finetune_deeplc = false` and use `native_tda` or the near-bit-exact mokapot
`logreg` path.
