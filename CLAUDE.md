# CLAUDE.md

Repository guide for coding agents and maintainers. Read this first, then use
`docs/README.md` to route to the code-grounded subsystem reference. `plan.md` is
the long algorithmic design history, untracked and local-only; when it disagrees
with executable code, tests and the tracked `docs/` guide describe current
behavior.

## Project and scientific objective

MuMDIA is a clean-room Rust DIA proteomics search engine. It converts mzML,
builds or imports a spectral library, performs a broad calibration search,
calibrates retention time, extracts chromatographic evidence, computes a
versioned feature vector, competes candidates, rescores against decoys, and
reports identifications and label-free quantities.

Optimization has three separate objectives:

1. identification sensitivity: more true discoveries at a stated q threshold;
2. FDR validity: the q threshold must remain calibrated under entrapment and
   exchangeable paired decoys;
3. quantification accuracy: low bias/CV/missingness on known-ratio data.

Do not use a higher identification count as evidence that the other two
improved. `docs/20_sensitivity_and_quantification_playbook.md` is the operational
policy for tuning and validation.

## Repository map

- `rust/mumdia/`: Cargo workspace.
  - `mumdia-core`: typed config, schemas, manifest, masses/constants.
  - `mumdia-io`: Arrow/Parquet table layer, hashes, JSON, artifact reports.
  - `mumdia`: CLI/library, fragment index, FDR/rescoring, and stages.
- `scripts/`: sixteen scripts, four shared modules, and `pyproject.toml`. Eight workers are
  launched by the engine (`ms2pip_worker.py`, `peptdeep_worker.py`, `deeplc_worker.py`,
  `deeplc_finetune.py`, `im2deep_worker.py`, `mokapot_worker.py`, `nn_rescore_worker.py`,
  `entrapment_worker.py`; `mbr_worker.py` was removed in 0.15.0); four are imported-library
  helpers (`import_diann_lib.py`, `make_reverse_decoys.py`, `predict_decoys.py`, and
  `remap_library.py`, which maps a library's peptides to the proteins of another FASTA);
  three are library-scale recipes (`sort_fragments.py`, `mz_range_survivors.py`,
  `mh_shard_predict.py`); one is a post-run tool (`prune_outputs.py`, which reduces a
  finished output directory to a retention tier, docs/01 "Output retention"). The shared
  modules are `_deeplc_common.py`, `_lib_io.py` (the writer and peptidoform/fragment-table
  rules the helpers share), `_torch_threads.py` (torch CPU thread policy), and `_unimod.py`
  (modification catalogue). Sidecars use positional file contracts (`docs/13_sidecars.md`).
- `desktop/`: Tauri desktop wrapper (`desktop/README.md`).
- `configs/`: example run configs (`configs/README.md`) and generated `config-schema.json`.
- `bench/`: quantitative ProteoBench, entrapment, memory, apex, prescreen, and timsTOF
  benchmark scripts and recorded runs (`bench/README.md`).
- `docs/`: tracked developer guide (`01` through `37`); start at
  `docs/README.md`.
- `env/`, `docker/`, `Dockerfile`: sidecar environments and deployable configs.
- `lib/`, `fasta/`, `mzml_files/`: large local inputs, intentionally untracked.
- Root comparison/design notes other than this file and `README.md` remain local
  under the root-Markdown ignore rule.

Preserve the untracked `lib/` data. Do not treat a dirty worktree as disposable.

## Build and validation

The workspace target directory is redirected off OneDrive on the development
machine. Do not move it back into the synced tree.

```text
cd rust/mumdia
cargo fmt --check
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo build --release --locked
```

Python changes must at least pass `python -m compileall -q scripts`; JSON
configs must parse. Real DeepLC, mokapot, NN, and MBR behavior is not exercised
by the Rust unit suite, so do not present a passing CI run as sidecar validation.

## Actual workflow

Library construction/import and mzML conversion are independent branches:

```text
FASTA -> digest -> peptidoforms -> predict-frag --+
                                                   +-> search-seed
imported library ---------------------------------+       |
mzML or vendor file -> convert -------------------+       v
        (optional: prescan, per-run tag pruning    |
         of modform hypotheses for a PTM search)   |
                                    library iRT re-prediction (DeepLC >= 4.6.1
                                    base model, default; 4.6.1 in env spec) or optional fine-tune
                                                           |
                                                           v
                                      rt-im-train -> extract -> features
                                      -> compete -> rescore -> quant -> report
```

Key semantics:

- `run` is a single-run orchestrator when given one `--mzml`; given several it
  dispatches to `run-experiment`, because files provided together are rescored
  together by default (one pooled FDR, per-run quant, cross-run LFQ). Searching
  files separately is the opt-in: one `run` per file. `run` always recomputes and
  overwrites its named outputs; the manifest is provenance, not a cache or resume
  database. Use a fresh output directory. The one opt-in exception is
  `predict_frag.library_cache`: a FASTA-mode run then reuses a library an earlier run
  stored under a key of the FASTA hash, the build settings, the predictor versions and
  the engine binary, and skips digest, peptidoforms and predict-frag
  (`library_cache.rs`). Without it, a FASTA run logs the `--lib-*` command, with the
  `rt_im_train.library_irt` value that keeps its retention-time handling, that would
  reuse the library it just built; when the run's retention tier removes that library
  (`results`; `viewer` and `evidence` in `run-experiment` when the second pass applies) the
  line points at the cache and says to add `--retain all`. `mumdia build-library` builds (or restores) that library
  without spectra through the same `stages/library_build.rs` as `run` and
  `run-experiment`, so a later FASTA search with the same settings hits the cache.
- A FASTA search on the native predictors is refused before the digest (`run`,
  `run-experiment`, `build-library`, `predict-frag`; `rt_health::refuse_native_predictors`):
  native fragment intensities, or native retention times that no DeepLC fine-tune or
  explicit `multihead_calibration` head count replaces. Both predictor keys default to
  `native`, so a FASTA search without `--config` is refused too. The native models leave
  the seed without confident anchors and find a fraction of the peptides (one desktop
  search: 33.6k precursors against 129k on a DIA-NN-predicted library, same engine).
  `predict_frag.allow_native_predictors = true` is the opt-in (`configs/examples/native.json`,
  the CI smoke, the Python-free tests); it is
  skipped from `canonical_json`, so hashes and artifacts do not move. The desktop blocks such a
  search and never passes the opt-in. Imported-library searches are unaffected.
- Standalone stages can be reused manually because inputs are path-addressable. A finished
  `run` / `run-experiment` directory holds every stage's output only under `--retain all`.
  Since 2026-12-13, by the user's decision, `output.retain` defaults to `evidence`
  (docs/01, "Output retention"): it keeps the results, the evidence tables (the second
  pass's when one applied) and `spectra_ms2.parquet` thinned to the apex scans of the scored
  rows at `run_psm_q` of 5% or better (footer key `mumdia.thinned`; the engine's readers of
  the peaks refuse such a table and name `mumdia convert`), and removes `spectra_ms1.parquet`,
  `first_pass/`, the first pass's per-run evidence under an applied second pass, the library
  copies with recalibrated retention times (`_deeplc`, `_multihead`, `_ft`), `rt_bootstrap/`
  tables, `peptides.parquet`, `peptidoforms.parquet`, `run.pin`, `candidate_audit.parquet`
  and, under an applied second pass, the FASTA-built library at the experiment root. The key
  is never in the canonical configuration, a run's own inputs are never removed, and every
  kept artifact is byte-identical except the thinned table and its report. Measured on one
  18-run scanning-quadrupole experiment: `all` 1,080 GB, `viewer` 182 GB, `evidence` about
  28 GB, `results` 1.3 GB; a single run saves far less (about 21 GB against 31 GB), because
  without a second pass the first pass's tables are the evidence. Benchmarks and anything
  that reads intermediates, first-pass tables or full spectra pass `--retain all`.
- Both `convert` and `run` default `--top-peaks-ms2` to `0` (uncapped). The cap
  is destructive: `convert.rs:76-79` keeps only the top N peaks per MS2 spectrum
  and bakes the truncation into the spectra artifact, and extract applies no cap
  of its own. `search_seed.top_n_peaks` (`config.rs:410-415`, default 300) is a
  separate, non-destructive limit that only bounds seed index-probing cost. The
  seed selects from what convert wrote, so a conversion cap below `top_n_peaks`
  also shrinks the seed's input; above it the two do not interact, and seed
  output was identical with and without a 300-peak conversion cap.
- `--max-spectra N` reads the head of the mzML. It does not select a
  mid-gradient slice. On a natively read diaPASEF `.d` it counts frames, not
  spectra (an MS2 frame yields one spectrum per slot).
- A vendor path given as `--mzml` is converted to mzML first by
  `raw::ensure_mzml` (`convert`, `run`, `run-experiment`, `peak-census`): Thermo
  `.raw` by ThermoRawFileParser, Bruker/Agilent `.d`, SCIEX `.wiff` and Waters
  `.raw` by ProteoWizard `msconvert`, both located (`convert.thermo_raw_parser`,
  `convert.msconvert`, `auto` by default) and never shipped. The mzML lands
  beside the input and is reused when newer than it (`convert.reuse_converted`).
  `mumdia doctor` reports both converters and never fails for their absence.
  Only Thermo is exercised end to end; `docs/04_convert.md` "Vendor formats" has
  the table, the ion-mobility caveat for Bruker, and the extension collisions.
  The exception is a timsTOF `.d` with diaPASEF frames (`raw::Vendor::BrukerTdf`,
  decided by a read-only probe of `analysis.tdf`): `convert` reads it natively and
  keeps the 1/K0 (`docs/35_diapasef.md`); every other Bruker `.d` goes to
  msconvert.
- SCIEX ZT Scan DIA (scanning quadrupole) as the SCIEX MS Data Converter writes
  it carries each Q1 bin's target and no window offsets. `convert` refuses an MS2
  target without offsets once the file names more than one (it used to read them
  as one all-ion window, and extract then grew past 521 GB) and names the
  scanning-quadrupole layout; `convert.isolation_half_width` (half the Q1 window,
  1.9 for 3.8 m/z) reads each bin as `[target - h, target + h]`, byte-identical to a
  rewrite that adds the offsets. Unset (the default) it is the census's suggestion
  for a scanning quadrupole and stays unset for any other file, which is still
  refused (see "The ZT Scan analysis is automatic for ZT Scan files" below).
  msconvert 3.0.25036 writes such a `.wiff2` with no precursor at all, which only
  extract's footprint guard (`extract.max_footprint_gib`, auto = the machine's
  memory) stops. `docs/04_convert.md` "SCIEX ZT Scan DIA" has the measurements and
  docs/37 the guide.
- An imported library row with an empty `protein` is grouped as `UNASSIGNED` at
  load, with a warning that counts the rows (DIA-NN writes the iRT-kit standards
  without a protein); `scripts/import_diann_lib.py` writes the same group at
  import time. An empty `peptidoform` is still a hard error.
- The native digest emits N-terminal Met-excised forms by default
  (`digest.n_term_met_excision = true`, matching DIA-NN `--met-excision`).
  Excision keys on protein position 0 with a leading `M`, not any interior `M`.
  Without it the search database structurally misses those peptides; old configs
  still parse because the field defaults on.
- Terminal modifications are opt-in: a rule with `position = "protein_n_term"` (or
  `peptide_n_term`), residue `*`, makes the digest write `protein_n_term` (peptides v2,
  Met-retained and Met-excised starts, OR over proteins, decoys inherit) and adds the
  `[Name]-` site, counted in `max_variable_mods`; without one every artifact, hash and cache
  key is unchanged (docs/05, "Terminal modifications").
- The engine keeps two caches by default (`mumdia::cache`, docs/14 "The engine's
  caches"): FASTA-built libraries (`predict_frag.library_cache`, byte-identical on a hit)
  and DeepLC's trunk projection (`rt_im_train.deeplc_projection_cache`, DeepLC >= 4.5.0,
  float-equivalent). Both default to `"auto"`, a sub-directory of `MUMDIA_CACHE_DIR` or the
  per-user cache directory (`~/.cache/mumdia`, `~/Library/Caches/mumdia`,
  `%LOCALAPPDATA%\mumdia\cache`), and together they are bounded by `MUMDIA_CACHE_MAX_GB`
  (default 100 GiB, least recently used first, nothing used within the hour).
  `MUMDIA_CACHE_DIR=off` turns them off; benchmarks that time the library build or the
  multi-head step, or compare arms, should set it, or a fresh `MUMDIA_CACHE_DIR` per arm,
  so that no arm reuses another's work.
- Every place a run writes can be moved without a config key (docs/14 "Where MuMDIA
  writes"): `--cache-dir`/`MUMDIA_CACHE_DIR`, `--temp-dir`/`MUMDIA_TEMP_DIR` (becomes
  `TMP`/`TEMP`/`TMPDIR` of every worker), `MUMDIA_MODEL_DIR` (MS2PIP and AlphaPeptDeep
  downloads), `MUMDIA_SIDECAR_DIR`. `run`/`run-experiment` refuse an unwritable output or
  explicit sidecar directory before any stage; an unwritable cache root only switches the
  default caches off with a warning. `storage::free_space` is the one free-space function.
- Imported-library mode skips digest, peptidoform expansion, and initial
  prediction. Under the default `rt_im_train.library_irt = auto` the imported
  iRT is re-predicted with the DeepLC base model when a DeepLC interpreter is
  configured (a new precursor table; once per experiment under `run-experiment`),
  because the imported DIA-NN iRT is the worst RT source measured: AIF 10,015
  peptides raw, 10,181 per-run fine-tuned, 10,416 re-predicted with DeepLC 4.1.1;
  HYE B01 (NN seeds 1-3) 56,556 raw, 60,278 with a once-fine-tuned library, 58,842
  re-predicted (`docs/08_rt_im_train.md` section 4c). The re-prediction is
  deterministic and costs about 27 minutes once for the 10.9M-row HYE library on
  64 threads. The once-per-library fine-tune is still +2.4% on HYE (18.6k anchors)
  and -2.3% on AIF (5.6k anchors), so it stays the recommended extra step on a
  large reference rather than the default. Optional DeepLC fine-tuning still runs
  after seed search and writes a new precursor table rather than modifying the
  input.
- Stage-level candidate competition is within label, so it does not directly
  eliminate a target against its decoy. Peptide-level q estimation subsequently
  performs picked target-decoy competition through the shared
  `base_peptide_id`; keep that pairing intact.
- Two keys, two jobs. `extract.retain_top_peaks = K > 1` (default 1) only enumerates up
  to K peak hypotheses per candidate into the unscored diagnostic sidecar
  `<psms>.peaks.parquet`; the primary table keeps the selected apex alone.
  `extract.promote_top_peaks = K > 1` (default 1, `<= retain_top_peaks`) writes the
  alternatives as additional `psms_extracted` rows with `peak_rank >= 1`;
  `features` carries `peak_rank`, `compete` keys on it, and `rescore` keeps one row
  per candidate and records `selected_peak_rank`. The plumbing exists; what the
  default still lacks is entrapment validation on two acquisitions.

## Validated sensitivity workflow

The strongest measured workflow on the chimeric AIF benchmark run
`LFQ_Orbitrap_AIF_Ecoli_01.mzML` uses the imported DIA-NN library, DeepLC
fine-tuning, Extended features, the loose `apex_pearson` extraction gate, and
`nn_torch` rescoring:

```text
mumdia doctor --config configs/examples/diann-library.json

mumdia run \
  --lib-precursors lib/lib_precursors.parquet \
  --lib-fragments  lib/lib_fragments.parquet \
  --mzml mzml_files/LFQ_Orbitrap_AIF_Ecoli_01.mzML \
  --out-dir out_aif_nn \
  --config configs/examples/diann-library.json \
  --top-peaks-ms2 300
```

Use the original imported precursor library here. Do not pass
`lib_precursors_ft.parquet` while also enabling fine-tuning. The
`--top-peaks-ms2 300` in that command reproduces this one benchmark. Do not
carry it to another acquisition; see the next subsection.

`configs/examples/diann-library.json` sets both interpreters to `"auto"`, so it
runs unchanged only where an environment with torch and DeepLC is discoverable
(an activated conda env, or `MUMDIA_PYTHON_RESCORE` / `MUMDIA_PYTHON_DEEPLC`).
Run `mumdia doctor --config ...` first: it prints the interpreter it resolved and
the versions, or names exactly what is missing. On a machine with several
candidate environments, copy the example and write the two paths in, which is
what the untracked `config.local-*.json` files are for.

The historical result is about 10.3k confident precursor-shaped report rows,
selected by stripped-peptide q at 1%, versus roughly 9.3-9.5k with linear/native
or mokapot rescoring. It is a benchmark target, not a CI assertion or a universal
instrument preset. Measured 2026-08-24 against DIA-NN 2.2.0 library-free with
`--reanalyse` on the same file (11,817 stripped peptides at 1%), this workflow
reached 90.4-91.6% depending on the DeepLC version and window sizing.

`scripts/augment_library.py`, which added the Met-excised peptides an imported library
lacked, was retired on 2026-11-19 because its decoys copied their targets' intensities; a
library predicted with `--met-excision` (the desktop's build passes it) closes that gap at
the source.

One caveat for single-run comparisons: DeepLC
per-run fine-tuning is not deterministic, and under held-out window sizing a poor
fine-tune draw widens `w_rt` (held-out p95 varied 150-211 s across two draws of
one arm) and can cost about 2% of peptides; judge any single-run comparison of
window sizing or library variants against that draw variance before concluding.

### The peak cap is acquisition-specific, and 300 is not a default

`--top-peaks-ms2 300` belongs to that chimeric AIF run, where only 4.7% of MS2
spectra exceed the cap (4.68% of 465,806 spectra; p25 15, p50 44, p75 135 peaks;
`mumdia peak-census`, 2026-12-06; an earlier 47.8% figure was not reproducible).
Elsewhere it is actively harmful. On a 50-window
Orbitrap DIA run the same cap discarded 78.6% of all MS2 peaks and cost 60% of
the peptides (25,425 capped versus 63,237 uncapped) at an unchanged 0.99%
empirical decoy fraction, so the loss is sensitivity, not a loosened threshold.
The mechanism is peak-group formation rather than scoring: with most peaks gone,
`presence_min_fragments` cannot be met and real peptides never assemble a peak
group.

That reading comes from the cap dose-response, not from the audit ladder's own
label. `DID_NOT_SURVIVE_EXTRACTION` cannot be used as evidence for it: `audit.rs` reads a
per-candidate audit table that `extract` does not write (`emit_candidate_audit`
is unwired), so the reason map is always empty and the `_ => DidNotSurviveExtraction`
catch-all absorbs presence failures, matched-fraction failures AND every
extraction-gate rejection alike. Treat the label as "did not survive extract",
and do not decompose it further until the audit table is actually produced.

Rules that follow from this:

- prefer uncapped, which is the shipped default at both conversion entry points;
- never carry a cap across acquisition schemes;
- before setting any cap, compute the peaks-per-MS2-spectrum percentiles for the
  run. If p25 already exceeds the intended cap, the cap is deleting fragment
  evidence from most spectra and must be raised or removed;
- when peak volume must be bounded, take the cap from an end-to-end sweep on that
  acquisition, not from another run.

`docs/04_convert.md` ("Choosing `--top-peaks-ms2`") is the canonical treatment:
peak census, end-to-end effect, audit ladder, cap dose-response, and the
extraction cost of uncapping. `docs/20_sensitivity_and_quantification_playbook.md`
has the pre-flight saturation check as runnable code and the promotion policy;
`docs/09_extract.md` has the extraction-side rejection path; `docs/18` finding A3
is the decision record.

### Extraction gate and retention time

**Since 2026-10-08 the default gate is `extract.gate_mode = window_mean` at
`gate_min_score = 0.6`.** It scores the spectrum summed over the apex +-2 scans of the
isolation window's acquisition grid: the mean of the sqrt entropy similarity, the
observed share of predicted intensity and the sqrt cosine, minus
`extract.gate_rt_weight` (0.2) times the apex RT error over the window half-width on
its side. At near-single-ion intensities a fragment is present in one scan and absent
in the next, so any single-scan score is noise; summed over five scans it is not.
Measured with the other PR #166 options on (single seed), against the previous
`apex_pearson` 0.2 gate and the ungated (gate 0) search:

| search | `apex_pearson` 0.2 | gate 0 | `window_mean` 0.6 |
|---|---|---|---|
| Astral HYE, 6 runs: peptides / wall / peak | 124,623 / 20:41 / 18.0 GB | 127,861 / 33:25 / 50.0 GB | 127,849 / 14:41 / 15.5 GB |
| Q Exactive AIF HYE, 6 runs | 87,559 / 24:34 / 22.8 GB | 88,524 / 49:23 / 64.9 GB | 88,526 / 16:16 / 18.4 GB |
| Q Exactive AIF entrapment, real precursors at measured FDP 1% | 11,629 | 12,010 | 12,056 (FDP at q 1%: 1.00%) |

It keeps every identification of the ungated search with a fifth to an eighth of its
candidates (so the pooled rescore matrix stays small), and the reported 1% is calibrated
on the entrapment pool. 0.65 is equal on HYE and -1.8% on entrapment. Still owed before
anyone claims more: seeds, and an Astral entrapment. The 0.6 here is a window-mean score
and has nothing to do with the apex-Pearson 0.6 rejected below.

The history of the previous default, kept because its lesson holds: under
`gate_mode = apex_pearson`, `gate_min_score` thresholds observed-versus-predicted
fragment intensities at one apex; it is not a chromatographic co-elution correlation.
Loose was better for both rescorers. Measured 2026-08-28 on the AIF file, at an
unchanged empirical decoy fraction of 0.0097-0.0098:

| gate | `native_tda` | `nn_torch` |
|---|---|---|
| 0.2 | 10,847 | 10,914 |
| 0.6 | 10,369 | 10,399 |

0.6 costs 4.4% of peptides for `native_tda` and 4.7% for `nn_torch`, and halves
what extract accepts (45,338 against 21,979).

This corrects an earlier reading. The `docs/18` gate sweep, taken on the RAW
imported library before the augmented tables, before `apex_evidence_rank` became
the default and before the CV fold was paired, showed `native_tda` peaking at 0.6
(9,503) and `nn_torch` at the loose end. On that basis the default was briefly
changed to 0.6 to match the default classifier. `native_tda` has since risen to
10,847 and its optimum has moved to the loose end, so the sweep no longer
describes this configuration and the default is back to 0.2. Re-derive the optimum
rather than inheriting it if you change the library, the apex mode or the folds.

On diaPASEF (spectra that carry 1/K0) a second gate is on by default since 2026-10-18:
`extract.gate_support_min` unset is 0.845, the window-mean score plus intensity, MS1 and three
1/K0 terms, fitted on targets only. The window-mean gate at 0.6 passes 33% of the library
there (about 5% on Astral and Orbitrap), and the second gate keeps 41% of that: -1.6% peptides
for -36% wall on six 60-min HYE runs, -1.75% for -48% on six 5-min runs, the E. coli
entrapment FDP unchanged (0.32-0.35% against 0.30-0.38%). It is a speed default that costs
identifications; 0 restores the previous behaviour. It stays off without 1/K0 (docs/35
section 16). It was off in 0.15.0 (+26% precursors at 200 pg and +19% at 1 ng with it off) and
is restored for memory in the first pass, now with `convert.tdf_min_points = "auto"`; the second pass
runs without it on diaPASEF. See "The diaPASEF default" under "diaPASEF (timsTOF)".

DeepLC 4.6.1 or newer is required wherever DeepLC runs (`predict-frag` in FASTA mode, the
optional fine-tune, the per-run calibration; 4.6.1 since 2026-12-29, for
`LatentIRLSCalibration` and the 4.5.x default model that 4.6.1 restored): `mumdia doctor` fails on an
older one, `sidecar::require_deeplc_version` refuses to launch either worker, and both
worker scripts repeat the check (`mumdia_core::constants::MIN_DEEPLC_VERSION` is the single
Rust constant). The default retention-time workflow is prediction plus per-run LOESS
calibration with `finetune_deeplc = false`, and that default is only sound on a base model
that does not memorise its anchors (4.0.0a2 did).

`rt_im_train.multihead_calibration` (default: automatic) is the fourth RT lever, the
reason the floor reached 4.4.0 (now 4.6.1), and since 2026-09-11 the default. `deeplc.predict` returns ONE of the base model's 6,543
LC-setup heads, the one its `DEFAULT_TASK_NAME` names, on that setup's own gradient. The
per-run LOESS then maps that column onto observed RT, and a smooth increasing curve can
stretch and bend the axis but cannot reorder two peptides, so that setup's elution order
survives into the result. Different chromatography reorders peptides, which is what the
multitask model exists to represent. When enabled, the worker fits DeepLC 4.6.0's
`LatentIRLSCalibration` over the shared 64-dimensional trunk projection against this run's
confident seed PSMs instead of fine-tuning, adapting the ordering directly in latent space,
or `MultiHeadRidgeCalibration` over 80 heads when the anchors come from a bootstrap search.

Left unset it is AUTOMATIC, and the scope matters: 80 heads when a DeepLC interpreter is
available and the run's retention times are DeepLC's already (imported library under
`library_irt = auto`/`deeplc`, or FASTA with `rt_predictor = deeplc`), and nothing
otherwise. It never turns a native, Python-free run into a startup error, and it never
replaces a native retention time because an unrelated interpreter happened to be
discoverable. `0` disables it; any other number is an explicit request and then a hard
requirement. `finetune_deeplc` keeps its own slot rather than colliding with the default;
asking for both explicitly is still refused.

Measured (`docs/08_rt_im_train.md` section 4d), two acquisitions, six pooled runs each, at
an unchanged empirical decoy fraction of 0.0100 in all four arms: AIF 80,842 -> 84,725
peptides (+4.8%), Astral 102,942 -> 117,652 (+14.3%), protein groups +2.4% and +7.1%. The
entrapment arm closes the other half of the gate: +4.28% real peptides at an empirical FDP
of 0.995% against the baseline's 0.995%, on 138 and 144 accepted spike-ins.
Fewer candidates reach rescore and more of them are real, which is interference removed
rather than a threshold traded. It costs 1.4x to 1.7x wall clock, because the calibration
is fitted against each run's own anchors. Since 2026-09-14 `experiment.rt_library_scope`
(default `first_run_only`, formerly `finetune_scope`) amortises it exactly as it already
amortised the fine-tune: the first run adapts the library, the rest reuse it and fit their
own LOESS on top. Use `per_run` where the runs do not share an elution order.

`rt_im_train.multihead_anchors` (default `auto` since 2026-10-12) chooses what that
calibration is fitted on. The adapting run's seed PSMs are a few hundred anchors on a single
cell and over 13,000 on a bulk Astral run. On a run whose seed found fewer than
`multihead_search_below` (2,500) anchors, or enough only at a relaxed q, `auto` searches the
run once on the seed-anchored library (`<run>/rt_bootstrap/`) and refits the calibration on
that search's targets at 1% (observed RT = `apex_rt`); otherwise it keeps the seed anchors.
Measured through the engine with three NN seeds per arm (`docs/08_rt_im_train.md` section 4f):
single-cell HeLa (1,249 seed anchors) +5.1% real precursors with entrapment FDP 0.84-1.04% ->
0.73-0.74%, a 216-cell single-cell plate +5.5% / +7.8%, Orbitrap AIF entrapment (5,025) +0.9%
at an unchanged FDP, ProteoBench Astral entrapment (13,786) +0.46% at a paired FDP of
0.84-0.91% -> 0.85-0.88%. The bootstrap costs +63 s on a single-cell run and +5 min (+51%) on
a three-run bulk experiment with a 17M-row library, which is what the threshold avoids. `seed`
restores the previous behaviour; `search` forces the bootstrap and is refused with
`finetune_deeplc`, `multihead_calibration = 0` and window groups, where `auto` is `seed`.

Three RT rules, each measured in `docs/08_rt_im_train.md` and restated from the
failure side in `docs/17_troubleshooting.md`:

- DeepLC fine-tuning of library iRT is the largest RT lever (historically
  reducing residuals from about 110 s to 13-27 s) after the base-model
  re-prediction that `library_irt = auto` now does by default, and it need not
  happen per file. A library fine-tuned once and predicted over every
  peptidoform, combined with the per-run LOESS calibration and
  `rt_im_train.finetune_deeplc = false`, measured equal or marginally better
  residuals than per-file fine-tuning while removing about 36 minutes per file.
  Make the fine-tuning run with `--retain all`: the default tier removes
  `fragment_library_precursors_ft.parquet` when the run ends.
  This does not license reusing a stale per-run `_ft` table built on a different
  file, which has previously underperformed a fresh fit.
- The `cal.json` RT residuals are in-sample and optimistic. The loess is fit and
  `w_rt` derived from a residual percentile on the same anchor points (see
  `docs/08_rt_im_train.md` section 4), so the reported
  `rt_residual_abs_median_s` was roughly 3x better than the same calibration
  scored out-of-sample. Worse than optimism: in-sample residuals can rank two RT
  models backwards, because a higher-capacity model memorizes anchors (measured
  2026-08-24: in-sample 15.9 s vs 24.9 s, held-out 195.1 s vs 46.4 s, for the
  same model pair). Treat them as fit diagnostics, never as error estimates or
  model rankings; size any external RT tolerance from out-of-sample numbers.
  `rt_im_train.window_holdout_frac` (benchmark-gated, default off) sizes `w_rt`
  itself from held-out anchors; `cal.json.w_rt_sizing` records which sizing ran.
- Check modform iRT variance before trusting RT windows in a PTM search. On one
  modification-expanded imported library most stripped-peptide groups shared an
  identical raw `predicted_irt` across all their modforms: the modified forms had
  inherited the unmodified retention time and the modification was never
  modelled. If that variance is zero for most groups, re-predict iRT per
  peptidoform.

NnTorch seeds NumPy and PyTorch, but training kernels are not guaranteed
bit-for-bit deterministic; `MUMDIA_NN_SEEDS > 1` is an explicit ensemble. DeepLC
fine-tuning also is not guaranteed deterministic.

## diaPASEF (timsTOF)

`docs/35_diapasef.md` is the guide; these are the rules.

- A Bruker `.d` with diaPASEF frames is read natively (timsrust, 1/K0 per peak); every
  other `.d` goes to msconvert as a 3D run. The one 4D predicate is "the spectra carry
  per-peak 1/K0" (`instrument`, `params.reader = "timsrust"`), never the instrument name.
- Every TIMS key is off by default: `convert.tdf_ms1_denoise` (the native MS1 noise filter; on
  from 0.7.0 to 0.15.1), `convert.tdf_mz_valley`/`tdf_im_valley`, `predict_frag.im_predictor`,
  `search_seed.count_fragments_once`, `frag_tol_mad_k`, `extract.im_gate`,
  `extract.gate_support_peaks`, `extract.grid_slots` (`all`; 1/K0-matched slots for the window
  grid, for methods that acquire one m/z range in two 1/K0 slots), `features.im_features`, `retrace.*`, and the cross-run quant
  selectors (`rt_im_train.anchor_x_filter = true` and `rescore.shadow_im_tolerance = 0.03`
  became defaults in 0.17.0; 3D runs keep the m/z-and-RT shadow test).
  `rt_im_train.im_class_offset = true` is the default since 0.18.0 by the maintainer's decision:
  a precursor class the per-charge 1/K0 line does not rest on (singly charged K/R-terminal
  peptides of a non-specific search) takes the offset it shows in the seed. A class with
  `im_min_anchors_per_charge` anchors keeps the line, so tryptic searches are left alone
  (three seeds: ProteoBench HYE 97,100 -> 96,957 precursors per run, E. coli entrapment 17,134
  -> 17,068 real precursors at FDP 0.50% -> 0.43%). It did NOT pass the gate this file sets:
  no public non-specific search with entrapment has measured it. Promote remaining keys
  only in their own change, with entrapment and a second acquisition (docs/35 section 14).
- The diaPASEF default (since 0.16.0; docs/35 section 11, "The diaPASEF default"), six settings
  that act only on spectra with per-peak 1/K0: `convert.tdf_min_points = "auto"` (1, keep
  single-ion centroids, when the runs' median share of MS2 intensity in single ion events is at
  least 0.5; 2 below it and for a library of more than 100 M precursors or a non-specific digest,
  i.e. immunopeptidomics; resolved before hashing, and a search that resolves to 1 keeps the
  hash of 1; 2 in 0.14.0 and 0.15.1) with the support gate kept in the first pass;
  `rt_im_train.fallback_windows = auto` (`library`, on every instrument since 0.23.0), with half the
  default windows in flight on such a run; `mbr.second_pass_gate_support_min` unset = 0 (no
  support gate in the second pass); `convert.tdf_ms1_denoise` false; `extract.prec_tol_ppm`
  unset = 10 ppm (3 without 1/K0; resolved before hashing when every input is a diaPASEF `.d`,
  written as 3 unset so 3D hashes stay); `search_seed.rt_prior` unset = `soft` (resolved before
  hashing when every input is a diaPASEF `.d` and the runs are not grouped; `off` and absent from
  the canonical config otherwise, so 3D hashes stay). The prior fits a label-free robust LOESS of
  observed RT on predicted iRT over the top seed rows, penalises PSMs by their residual and refits
  on the confident targets; on a FASTA library whose iRT is the deferred placeholder the seed
  predicts DeepLC base-model iRT for its own rows only (`irt_source` in the seed report; 70k
  peptidoforms about 8 s). On top of the other five, precursors per run at `run_psm_q` 1%, off ->
  soft: 200 pg +7.1%, 250 pg Ultra +3.9%, 1 ng +3.2% (three seeds each), ProteoBench HYE +2.1%
  (two seeds), decoy fraction unchanged, 0 IDs in blanks; one Astral 3D run neutral (-0.1%, one
  seed), hence diaPASEF-only. E. coli entrapment (FASTA library, three NN seeds, DeepLC base-model iRT in place of the deferred placeholder): 16,335 -> 16,936 real precursors (+3.7%) at an FDP of 0.37-0.40% -> 0.41-0.49% at a reported 1%, decoy fraction 0.99% in both; about 2.5% of the added precursors are false by that estimate.
  For the first five settings: fleet, three NN seeds, precursors per run at
  `run_psm_q` 1%, 0.15.1 -> default: 200 pg HeLa 1,847 -> 8,680, 1 ng 7,154 -> 23,512, 250 pg
  Ultra 4,775 -> 10,744, ProteoBench HYE 90,702 -> 98,306; E. coli entrapment 16,139 real
  precursors at FDP 0.41% -> 16,415 at 0.41%; 0 IDs in blanks; decoy fraction 0.98-0.99%.
  Those counts are with 1 on every run. `"auto"` against 1, three seeds: the low-input and
  single-cell sets resolve to 1 and are the same search; ProteoBench HYE resolves to 2, 98,462
  -> 95,167 (-3.3%) at a process-tree peak of 78 -> 52 GB; 50 ng 5-min Ultra 2 45,597 -> 44,936
  (-1.4%), 238 -> 187 GB; E. coli entrapment 16,303 -> 16,335 real precursors at FDP
  0.39-0.41% -> 0.37-0.40%. Costs: bulk largest process 35 -> 85 GB on ProteoBench (mostly `tdf_min_points` 1), wall
  about x1.35 against #388's arm, and the added low-abundance identifications quantify worse
  (own-ID species-weighted |eps| 0.196 -> 0.208 on ProteoBench, 250 pg E. coli log2 A/B -1.19
  -> -0.85 against -2; shared precursors unchanged). Open: the entrapment set is one run and
  cannot test the second pass; no second bulk entrapment; single-cell plates with zero-anchor
  cells stay slow and heavy (one seed: 52 cells 8.4 h at a 158 GB process-tree peak, 71 cells
  9.3 h at 294 GB, both bounded by the rescore prefilter's seed-score start).
  `extract.gate_support_min` 0 in the first pass as well is the 0.15.0 low-input setting that
  failed 10 of 52 sweep jobs on memory; keep `gate_min_score` 0.6: at 0.3 the pool grew up to
  14x for the same counts.
- The 1/K0 window sizing is one of the exceptions (with the support gate above), on by
  default since 2026-10-22 and inert without 1/K0: `rt_im_train.im_window_sizing =
  seed_decoy_corrected` widens the anchors' `w_im` to 1.3x the decoy-corrected p95 of every
  seed PSM up to seed q 0.1, and `im_window_multiplier` is 1.3 (was 1.0) for both windows.
  The IM anchors stay at the seed's confident cut, so the calibration is unchanged, and the
  window acts only through the 1/K0 gate and retrace (recipe settings). Chosen for a
  synthetic HLA-I pool (499 -> 663 exact pool sequences at 1.0x, 708 at 1.3x, one seed).
  Against the old window, x1.3 measured E. coli +0.6% peptides and +3.0% real entrapment
  peptides at an FDP of 0.39-0.43% (against 0.34-0.39%), HYE 5 min -0.25% per run,
  ProteoBench HYE -1.0% per run on one seed (docs/08 section 7). `anchors` with 1.0 restores
  the old window.
- `configs/examples/diapasef.json` is the recipe. Start a diaPASEF search from it and run
  `mumdia doctor --config` on it first (AlphaPeptDeep, DeepLC, IM2Deep, `nn_torch`).
- Never carry the Orbitrap `rt_window_multiplier` 1.5 to diaPASEF: 1.5 lost 1.8% and 2.0
  lost 2.9% of peptides there. The recipe keeps 1.0.
- 3D byte identity is a hard rule: with no 1/K0 in the spectra every artifact, report,
  manifest entry and the config hash stay byte-identical. New keys are skipped in
  `canonical_json` at their defaults; a 4D column or version is written only through an
  `artifact::X(has_im)` selector; `ci/check_smoke.py`'s 3D expectations do not change.
- Measured on main (E. coli diaPASEF, one seed, decoy fraction 0.98%): native reader
  8,735 peptides; + valley splits, count-once, IM2Deep and calibration 10,544; + gate and
  features 11,072; + retrace 11,688; + re-pick 12,624 (docs/35 section 11).
- Refused on diaPASEF input: grouped runs (`groups.window_groups > 1`), the prescreen,
  retrace on spectra not read natively from a `.d`; in any configuration, retrace with
  `promote_top_peaks > 1` or grouped runs, and `retrace.repick` without
  `retain_top_peaks >= 2` or with `apex_refine_intensity`.
- Reader scope: `MsMsType` 9 only (no synchro-, midia- or slice-PASEF), the first
  `TimsCalibration` row, `intensity_correction_factor` ignored.
- The real-file reader test is `MUMDIA_BENCH_TDF=<run.d> cargo test -p mumdia --
  --ignored tdf_real`; there is no `.d` fixture in CI (docs/14).

## FDR and sidecar rules

- A search library must contain valid `target` and `decoy` labels. Native digest
  decoys are collision-checked; imported-library helpers must preserve paired
  populations.
- Decoy spectra must be predicted, not copied (since 2026-10-09). FASTA-built libraries
  always predicted them; an imported DIA-NN library now runs `make_reverse_decoys.py`
  and then `predict_decoys.py`, which has DIA-NN predict the decoy sequences (the desktop
  build does both). On the ProteoBench Astral entrapment module the copied-intensity
  decoys gave a paired entrapment FDP of 1.68% at a reported precursor q of 1%
  (95,087 precursors, "inconclusive"); predicted decoys gave 0.85% (89,334, "valid" at
  every q cut) and more precursors at a matched FDP (about 87,400 copied). Every
  imported-library count measured before that date rests on copied decoys, so its
  reported 1% is optimistic; compare such counts at a measured FDP.
- Production and benchmark configs use `rescore.strict = true`. An explicitly
  requested external classifier must not silently become `native_tda`. Two data
  conditions are not classifier failures and rank by `prelim_score` instead, loudly and
  recorded in the report: too few decoys (`prelim_score_few_decoys`,
  `rescore.min_train_decoys`) and no training signal (`prelim_score_no_training_signal`,
  the NN worker's exit code 3).
- The source of truth for the classifier actually used is
  `psms_scored.parquet.report.json`, not the configured enum or an old stdout
  line. The orchestrated manifest is expected to carry that actual identity.
- Sidecar output must cover every flat input row exactly once with finite scores.
  Mokapot must provide complete out-of-fold confidence scores; in-sample
  fold-model averaging is not an acceptable fallback.
- Q-value columns have different units:
  - `q_value` / `experiment_psm_q`: pooled PSM;
  - `run_psm_q`: within-run PSM;
  - `precursor_q`: peptidoform plus charge under the default
    `compete.group_by = peptidoform_charge`. Under `base_peptide` the sibling rows
    were already deleted, so it then counts base peptides (measured 1.000
    precursors per peptide, against 1.174 with `peptidoform_charge`);
  - `peptide_q_value`: base/stripped peptide;
  - `pg_q_value`: protein-accession-set group.
- The grouped q columns (`peptide_q_value`, `precursor_q`, `pg_q_value`) are
  written only to each group's single winning row (`grouped_q` in `rescore.rs`); losers
  get 1.0. Under an experiment-wide rescore the grouping is experiment-wide, so
  a per-run count on those columns is diluted by roughly 1/n_runs and is
  meaningless. The correct per-file unit there is `run_psm_q`.
- Pooling more runs does not tighten q. `fdr.rs` computes
  `q = (decoys + 1) / max(1, targets)`, whose only pool-size term is the `+1`
  pseudocount, and that makes a larger pool marginally LOOSER, never tighter.
  Do not attribute per-run count changes to pool size.

  "Scale-invariant" overstates it, though, and the overstatement matters at the
  top of the list: the floor is exactly `1/T`, so it scales with the pool.
  Measured on the real kernel, replicating a five-row population once moved q
  from `[0.5, 0.5, 0.667, 0.667, 1.0]` to `[0.25, 0.25, 0.5, 0.5, 0.833]`. The
  per-source `run_psm_q` is exactly per-run and genuinely unaffected; the pooled
  `q_value` -- which is what `run-experiment` gates quant on -- is not.
- Reported benchmark counts must name their row and q-value unit. `peptides.tsv`
  contains `(peptidoform, charge)` rows but is selected with
  `peptide_q_value`; it is not a precursor-q report. `precursors.tsv` is: every target
  `(peptidoform, charge)` at `precursor_q`, with the peptide and protein-group q read
  from each group's winning row.
- Validate new sensitivity defaults with entrapment or another empirical null,
  plus at least two datasets/acquisition contexts. Count gains alone are
  insufficient.

### Experiment-wide rescore

- `run-experiment` writes one experiment-wide `peptides.tsv`, `precursors.tsv` and
  `proteins.tsv` at the experiment root (`report::run_experiment`): rows selected on the
  experiment-wide `peptide_q_value` / `precursor_q` / `pg_q_value`, an `n_runs` column counting
  per-run acceptances on `run_psm_q`, and one quantity column per run
  (`quantity_<run>` from each run's quant, `lfq_<run>` from the cross-run MaxLFQ
  matrix). It writes no per-run TSVs, because the grouped q columns are written
  to each group's experiment-wide winner only. Per-run counts come from the
  split scored tables on `run_psm_q`; `mumdia report --experiment-dir` rewrites
  the experiment-wide set at another threshold.
- A run's name (its folder, its manifest keys, the `<run>` of `quantity_<run>`) is the
  input file's name without its extensions, sanitised (`experiment.run_naming = input`,
  the default since 0.10; `index` gives the old `r0..rN-1`, byte-identical), unless
  `--run-names` sets it; `experiment.run_inputs` maps each derived name to its input.
  Never build `r<i>` paths: read `experiment.runs` (docs/12, "Run names").
- `run-experiment` overrides the configured `quant.q_filter` and gates per-run
  quant on the pooled `q_value`. It warns rather than doing so silently.
- `run-experiment` matches between runs by default (`mbr.strategy = second_pass`, since
  2026-10-13): the pooled first pass goes to `first_pass/` (kept in the finished directory under
  `--retain all` only), its experiment-wide accepted
  targets and their paired decoys form an empirical library at cross-run consensus
  retention times, every run is searched again on it, and that pooled second pass is the
  experiment's `scored_combined.parquet`. Per run +8% (ProteoBench entrapment, FDP 0.95%
  -> 0.70%), +17% (22 HeLa runs, species FDP 1.42% -> 0.80%), +54-57% (216 single cells,
  decoy fraction unchanged, 0 IDs in 24 blank wells). The known gap is ratio compression:
  quantities of precursors the second pass adds in runs where they are weak (HYE mixture
  E. coli log2 A/B -1.71 -> -1.48). `none` keeps the first pass; the rescuable-tier
  transfer (`rt_transfer`) stays opt-in because its transfers measured 2.3-2.7%
  entrapment FDP. docs/12, "Second pass".
- `rescore --competed` accepts many tables, stamps `source` with the index of
  the input table each PSM came from (the input merge of `rescore::run_hashed`), and
  computes a per-source `run_psm_q` alongside the pooled `q_value`
  (`per_source_q`). Pooling therefore never costs per-run FDR, and
  sub-batching is free in `run_psm_q` terms. It is not free in pooled-`q_value`
  terms, because the `1/T` floor moves with the pool, so a batched run and a
  single pooled run do not produce identical `q_value` columns. Batch to fit RAM,
  and compare per-run counts on `run_psm_q`.
- Pooled rescore scales linearly, measured 0.834 ms/PSM on the streaming
  backend. Two feature matrices, one width: the Python worker's is
  `n_psms x n_features x 4` bytes (f32), and the Rust `FeatureMatrix` that
  `rescore` builds (`rescoring.rs`) is flat f32 as well, so the same
  `n_psms x n_features x 4`. `native_tda` fits its folds on the feature matrix
  without a standardised training copy, so its peak is the matrix itself whatever
  the folds (since 0.23.0; 1.67x at 3 folds before). `rescore.max_feature_matrix_gib` and
  `extract.memory_budget_gib` both default to `"auto"` since 0.16.0 (`0` or
  `null` disables): rescore's ceiling is checked against that layout from the
  parquet footers and the selected feature count before allocation (docs/29 #11),
  refusing a matrix larger than the memory the process can count on rather than
  taking an OS kill hours in (and serialising as `0.0` in the canonical config
  so hashes do not move); extract's `"auto"` budgets 0.7 of countable memory,
  of which the matches get at most 16 GiB per process since 0.24.0
  (warning only; an explicit number refuses). Without a readable host memory
  figure, `"auto"` is off.
- `experiment.parallel_runs = "auto"` is memory-sized on Linux and (since
  0.16.0) on Windows via `sched::host_memory_reading` (PowerShell query of
  `PeakWorkingSet64`, `WorkingSet64` and `FreePhysicalMemory`; Windows cannot
  reset the lifetime peak, so the plan errs toward fewer chains). macOS has no
  reading and runs one chain at a time under `"auto"`.

### Rescore cost: handoff, feature selection, training-set reduction

Measured 2026-09-05 on the HYE competed table (2,603,894 PSMs x 387 features), docs/28
sections 10-16:

- `rescore.handoff` defaults to `raw` since 2026-09-28 (`parquet` from 2026-09-05). The TSV
  path made the worker parse every column into a float64 pandas frame before building its
  float32 matrix; parquet took the rescore peak from 29.96 to 8.95 GB and the wall from 8:35
  to 6:33 at identical identifications. `raw` hands the worker a row-major f32 `.npy`
  matrix with no parquet encode or decode and scores byte-identically to `parquet` (checked
  at scale on the six-run Astral and five-run AIF pools); it is 4 bytes a value on disk, so
  the sidecar space check refuses a work directory that cannot hold that, where `parquet`
  only warned. mokapot still receives the tab-separated PIN (`mokapot.read_pin` cannot
  read parquet), automatically and with a warning; the entrapment sidecar always receives
  its own parquet table.
- The rescore process tree is about half as tall since 2026-09-16, at identical
  identifications. Under `rescore.strict` (the production setting) with a sidecar classifier
  the engine releases its own `FeatureMatrix` as soon as the handoff parquet is written,
  because strict has no native fallback that could still read it; the handoff is written in
  131,072-row groups; and the worker loads it row group by row group, holding at most two
  decoded groups (one filling, one read ahead on a reader thread since 2026-09-25), since
  pyarrow's `iter_batches` reads ahead without bound and its buffered batches were a second
  copy of the matrix (the worker climbed to 11.2 GB while filling a 4.85 GB matrix, then
  fell to 6.3). Measured on
  the fleet (EPYC 9354, 32 threads, process-tree peaks): the six-run Astral pool
  (3,133,636 x 387) 17.9 GB -> 9.3 GB in 19.4 against 19.4 min, HYE B01
  (1,838,344 x 387) 12.0 GB -> 5.05 GB in 5.2 against 5.0 min, 63,270 peptides in both HYE
  arms. The disk-backed memmap remains the last resort it was made in #88.
- The worker caps its torch CPU threads at 16, or at the performance-core count on a
  hybrid CPU (Windows, `GetLogicalProcessorInformationEx`; `MUMDIA_NN_THREAD_CAP` overrides,
  `0` = none), and treats the engine's `--threads` as an upper bound rather than a target.
  Measured: the MLP is flat from 16 to 64 threads on an EPYC 7H12 (one Astral run: 253 s at
  16, 254 at 32, 281 at 64) and from 8 on an EPYC 9354, while on an i9-13900KS (8 P + 16 E
  cores) every OpenMP-parallel op waits for its slowest thread: one run 200 s at 30 threads
  against 152 s at 4, and the six-run Astral pool 118 min at 30 threads against
  74 min at 8 on the same machine, and 11.4 min with the thread cap, flush-to-zero and the
  memory diet together (116,258 peptides, inside the seed spread; 4.6 min on its RTX 4090).
  A desktop rescore that is many times slower than a server's on the same pool is this, not
  the pool.
- The worker flushes subnormal float32 to zero (`torch.set_flush_denormal`,
  `MUMDIA_NN_FLUSH_DENORMAL`, default on) since 2026-09-16. Intel cores handle subnormals
  through microcode assists: measured on the i9-13900KS, one 16384 x 387 `Linear` takes
  4.2 ms with normal inputs, 475 ms with subnormal inputs, 150 ms with subnormal weights and
  3.5 ms again with flush-to-zero, while an EPYC 9354 pays nothing (12.1 against 11.4 ms).
  The competed features carry none (0 subnormal cells in the 3.1M x 387 table, raw or
  standardised); they are the first-layer weights of the constant features. A constant
  column standardises to exactly 0, so its 128 weights receive no data gradient, only the
  L2 term, and Adam walks them under 1.2e-38: the census reads 1 subnormal parameter after
  the cold round and about 1,180 (10 features x 128 units) after the first warm-started
  rounds, with 0 subnormal buffers or activations. Every FMA on those 10 columns then took
  the assist, which is why the desktop's iterations slowed as the run went on and why
  py-spy found 97% of the worker's samples inside `Linear.forward`. A
  value below 1.2e-38 contributes nothing to a score; `MUMDIA_NN_DEBUG_DENORMALS=1` prints a
  per-round census of parameters, buffers and activations. Desktop A/B on a two-run pool at 8
  threads: flush off 7.64 min, flush on 5.07 min, 96,137 peptides in both. This, not the
  thread count alone, is why the same pool took 118 min on the desktop and 19 on the fleet.
  The worker also drops the constant columns before training (`MUMDIA_NN_DROP_CONSTANT`,
  from the parquet footer's per-column min/max, 11 of 387 on the Astral pool), which removes
  that subnormal source but not the others: dead hidden units and their BatchNorm variances
  decay the same way (census on the six-run pool: up to ~6,400 parameters, 11 buffers,
  ~3,000 activations in a round), and the desktop still took 61.8 min without flushing.
  Since 2026-09-17 the worker removes that source as well: once per epoch every parameter,
  floating buffer and Adam moment with |value| < 1e-20 is set to exactly 0
  (`MUMDIA_NN_CLAMP_TINY`). A value that small adds nothing to any float32 sum here, a weight
  of exactly 0 stays 0 under Adam, and 0 times anything is 0, so no subnormal can form in a
  weight, a buffer, an activation or the optimizer state on any CPU, flush-to-zero or not.
  The moments matter: for a zero-gradient parameter Adam's first moment decays as 0.9^k and
  its second as 0.999^k, and every step touches them elementwise; with parameters and
  buffers clamped but the moments not, the six-run desktop pool still took 18.8 min with
  flush off (train 939 s), with the moments clamped 11.9 min (train 527 s, the flushed run's
  513), census 0 everywhere, 116,873 peptides. Two-run pool: 4.31 min against 7.64 without
  the clamp. Flush-to-zero stays on as the second layer; clamping training logits was tried
  and changed nothing (no row saturates).
- Single-seed counts are not a measurement. Any change to the arithmetic reshuffles one
  seed's peptide count by up to ~0.4% on the Astral pool and ~1% on HYE B01: seed 0 gave
  116,405 at 32 threads, 116,192 at 8 threads, 116,025 with the 11 constant columns dropped
  (a mathematically identical model) and 115,937 with flush-to-zero, while the means over
  three seeds sit within 0.1% of each other (flushed: -0.24 / -0.04 / +0.03%). Paired on the
  same host with the constant columns dropped, flush-to-zero is bit-identical on HYE B01 for
  three seeds and -0.04% on Astral seed 1. Same seed on the same CPU model reproduces
  exactly; a different CPU generation does not (EPYC 7H12 against 9354), so pair A/B arms on
  one host. Judge a change on the mean over seeds on two pools,
  which is what CLAUDE.md already asks, and treat a 0.3% single-seed delta as nothing.
- Training is 85% of the rescore wall (fleet baseline: worker 1,106 s of a 19.4 min stage,
  944 s of it `train`; engine load 11 s, handoff write 26 s, post-processing 5 s), so the
  only cheaper recipes are ones that train less. Measured 2026-09-16 with seeds on two pools
  (Astral six-run pool, HYE B01): `folds: 2` is -45% wall (10.6 against 19.4 min) at -0.06%
  peptides on Astral (3 seeds, 116,236 against 116,309) but -1.1% on HYE B01 (62,297 against
  63,004), the smaller pool with the smaller training folds; `train_subsample: 0.5` -33% wall
  at -0.3% / -0.9%; `MUMDIA_NN_EARLY_STOP_TOL=0.03` -17% wall at -1.9%; `MUMDIA_NN_BATCH=16384`
  with `MUMDIA_NN_LR=2e-3` -10% to -24% wall at +0.07% on Astral and -0.6% on HYE B01 (3 seeds
  each; the notebook's 2.3x was measured on a GPU, where per-step overhead dominates);
  `MUMDIA_NN_INIT_TOPK=20000` -6% wall at -0.16% / identical, within seed spread; the three
  combined (`folds 2` + batch 16384 + init_topk) -55% wall at -0.34% on Astral and -2.0% on
  HYE B01 (3 seeds); progressive subsampling (30% of the training rows for the first seven
  rounds, all of them for the last three; experiment knob, not shipped) -47% wall at -0.14%
  on Astral and -0.85% on HYE B01 (3 seeds); `folds: 5` +0.09% at 2.0x the wall. None is a
  default; `folds: 2` is the fast option for a large pool. The one lever that gained on every
  pool is `train_neg_ratio: 2` (default 3): Astral +0.35% (116,711 against 116,309, 3 seeds),
  HYE B01 +0.15% (63,096 against 63,004, 3 seeds), entrapment +0.56% real peptides at an FDP
  of 1.025% against 1.044%, at -16% wall; it is the default since 2026-09-16 (this is the
  measurement the promotion rests on). `folds: 1` (in-sample scoring) is refuted
  by entrapment on the AIF spike-in library: +2.8% real peptides at an empirical FDP of 1.42%
  against 1.00% for folds 3, with the decoy fraction unchanged at 0.98%, so the decoys do not
  see the overfit and the count is not a gain.
- `rescore.features` / `features_file` project the classifier's input columns. 43 of the 387
  Extended features are dead by construction (10 constant under the default configuration, 20
  bit-identical, 13 affine duplicates), and about 114 chosen multivariately reproduce all 387
  within seed noise on both DIA-NN-library benchmarks. The shipped list is
  `bench/feature_selection/fs_union75_dedup.txt`. It was selected on a DIA-NN-library search
  and costs 2.1% on a FASTA-built entrapment library, so re-derive it per library type.
- `rescore.train_neg_ratio` / `train_neg_select` / `train_subsample` / `train_warm_epochs`
  thin what the sidecar trains on. The worker refits 30 times over the targets at 1% plus
  every decoy in the fold, which is 12-18 decoys per positive on HYE and 3:1 on AIF, and the
  gain from thinning is proportional to that imbalance. A cap is self-limiting and a quota is
  not: `train_neg_ratio: 5` never binds on a balanced pool and is 2.2x on an imbalanced one.
- Feature selection buys memory, not time: MLP training time per row is flat in the feature
  count from 387 down to 25. Training-set reduction buys time.
- The training recipe (`train_neg_ratio: 2` since 2026-09-16, previously 3; `train_neg_select:
  hybrid, train_warm_epochs: 5`) is the shipped default since 2026-09-05: measured with seeds
  against the previous defaults
  (every decoy, cold refits) on four pools, HYE A01 +1.0%, HYE B01 +2.2%, AIF -0.1%,
  entrapment +3.3% with the spike-in FDP unchanged, at 9-19x less training time (docs/28
  section 21; B01's baseline training took 50 minutes per seed against 2.6). `train_neg_ratio:
  0, train_neg_select: random, train_warm_epochs: 0` restore the previous behaviour exactly.
- `rescore.feature_preset = compact` (the embedded 114-feature list) stays opt-in. It is a
  memory lever, not a sensitivity one: the rescore matrix shrinks 3.4x (full-scale HYE
  rescore 5.49 GB / 3:19 against 13.5 GB / 6:20 with every feature, process-tree peaks; both
  sit under extract's 16.5 GiB), but under the
  default training it measured +0.2% / -1.2% / -0.1% / +1.5% on A01 / B01 / AIF / entrapment,
  and B01 is the pool the list was never fitted on. Use it for pooled rescoring on machines
  where the matrix would not fit (six HYE runs: 15.9 GB with it), not by default.

  It is CLASSIFIER-specific as well as library-specific, which is the stronger reason it
  cannot be a default. Every number above was measured with `nn_torch`. Under
  `native_tda` -- the shipped default classifier -- the same list produced ZERO
  identifications on the smoke fixture: 0 of 152 planted peptides, 0 peptides at 1%, and
  empty quant tables, against SMOKE_OK from the same binary with `feature_preset: all`
  (measured 2026-09-16 while trying to promote it to the default). Pair it with the
  classifier it was selected for, and re-derive the list for any other combination.
- The "sensitivity" recipe adds `folds: 5, train_margin_frac: 0.75, seeds: 3`: +0.4 / +0.4 /
  +0.6 pp over the fast recipe on HYE A01 / AIF / entrapment with the FDP unchanged, for 5.3x
  the rescore wall through the engine (18:38 against 3:31 on HYE B01, +0.2% peptides there);
  it is the option for a final pass, not a default.
- Do not set `train_neg_select: margin` with `train_neg_ratio: 1`. It is the fastest recipe
  and +1.27% on HYE, and it loses 10.35% on the entrapment pool.
- Judge any of these on at least two pools and with seeds. Seed 0 of the HYE baseline scored
  59,046 against 59,611 and 59,619 for seeds 1 and 2, which inflated every seed-0 comparison
  by about a percent.
- The rescorer's own hyperparameters (hidden 128-64, lr 1e-3, 25 epochs, dropout 0.3, batch
  4096, 10 iterations, train FDR 0.01, weight decay 1e-4) were swept with seeds on three
  pools (docs/28 section 17): every one is at or within noise of the optimum of its column,
  and every departure that helps one pool costs another. Do not retune them from a single
  benchmark. The only knob positive on every pool is `MUMDIA_NN_SEEDS=3` (+0.1 to +0.3 pp at
  3x training).
- The extraction and RT defaults (then `gate_min_score` 0.2 under `apex_pearson`, since
  2026-10-08 `window_mean` 0.6; `rt_window_multiplier` 1.5, `apex_count_window` 5, which
  since 2026-10-11 is `"auto"`: 1 on an Orbitrap Astral and 5 elsewhere, from the instrument
  `convert` reads in the mzML header) were likewise a measured local optimum on HYE end to end (docs/28 section 18); `window_holdout_frac` is neutral there with a pre-fine-tuned library.
- Reference point, 2026-09-16: the six Astral files end to end (`mumdia run` with six
  `--mzml`, imported HYE library, multi-head calibration on the first run and reuse, pooled
  `nn_torch` rescore) take 52.5 min at a 13.25 GB process-tree peak on an EPYC 9354 with 32
  threads: per file convert 1.9-2.5 min, extract 1.6-2.0, features 0.5-0.8, search-seed 0.4,
  compete 0.2, quant 0.3 (about 5 min per file, 30 of the 52), then the pooled rescore 21.9
  min, and the multi-head calibration of the first run 11.7 min, which is also where the 13.2 GB
  peak sits (`extract.windows_in_flight: 8` left the peak at 13.5 GB: it is not extract's on this
  data). 113,160 peptides, 126,224 precursors, 12,132 protein groups at 1%. The rescore is 42%
  of the whole, the multi-head calibration 22% and the per-file chains the rest, so after this PR
  the next levers are the calibration's library re-prediction and convert + extract, not the
  classifier.
- Reference point, 2026-09-05: a complete HYE single run is 17:52 at 16.5 GiB on 32 threads
  (extract 16.5 GiB is the tallest stage, `extract.windows_in_flight: 8` takes it to 12.3),
  and the six-run pooled rescore is 18 minutes at 15.9 GB for 72,344 peptides.
- `rescore.prefilter_keep_decoys` (default 0.35 since 2026-10-17) drops the weakest competed
  PSMs before the classifier: an out-of-fold logistic regression on 32 feature columns, cut
  at the score where 35% of the decoys remain, targets and decoys alike, so the share of rows
  kept follows the pool (36% diaPASEF, 49% Astral). Measured within 0.11% of the peptides on
  diaPASEF, Astral and Orbitrap pools (seeds), with the HeLa species-entrapment FDP (1.81%
  against 1.79%) and the single-cell carbamidomethyl null (379 against 374) unchanged, for
  41-45% of the rescore wall and 54-60% of its peak. A cut by a fixed share of rows was
  refuted (-0.75% on Astral at 35%): the loss follows the share of decoys kept. It stands
  aside with a warning when a fold has too few confident targets (3 of 24 single-cell
  files), the pool has fewer than 100 decoys, or it has fewer than
  `rescore.prefilter_min_psms` (default 1,000,000) PSMs: on the 27k-PSM AIF entrapment run the
  cut cost 1.3% of the real precursors for 2 s, so small single runs are scored whole. Under `native_tda` it is a sensitivity gain
  as well (Astral +8.8%; HeLa +28.7% human precursors per run at a species-entrapment FDP of
  2.01% against 2.08%). docs/35 section 16.

### Sidecar and IO contracts

- `scripts/deeplc_worker.py` must `import deeplc` before numpy/pyarrow. DeepLC
  4.x is torch-backed, and on Windows the wrong order aborts torch DLL init with
  `OSError: [WinError 1114] ... Error loading torch\lib\c10.dll`.
  `deeplc_finetune.py` already orders its imports this way; keep both that way.
  The failure is latent because imported-library mode skips predict-frag, so
  only a FASTA-mode library build reaches it.
- `mumdia doctor` probes `deeplc,numpy,pandas,pyarrow,torch,psm_utils` for the
  DeepLC interpreter, because `deeplc_finetune.py` imports the last three too.
- Every DeepLC call site asks for the engine's thread count (the fine-tune's training
  pool keeps its own bound of 8), and both DeepLC workers cap what they give torch at the
  physical cores available to the process: the distinct sysfs `core_cpus_list` sets
  under `sched_getaffinity` on Linux, every physical core on Windows.
  `MUMDIA_DEEPLC_THREAD_CAP=N` overrides it and `0` disables it; the resolved numbers are
  under `torch_threads` in `<lib_out>.summary.json`. Measured on server A (64 cores, 128
  CPUs): the multi-head step took 10:41 at 96 threads and 18:09 at 128. The cap is a
  ceiling, and a request at or below it is taken as given, but the engine asks for every
  logical CPU unless `--threads` says otherwise, so on an SMT host the cap binds by
  default (128 to 64 on server A). Where it binds, the output changes as between any two
  `--threads` values: most rows in the last bits, and under the multi-head calibration a
  few sequences at the edge of the reference range by up to about two minutes (63 of
  12,002 fixture rows above 1 s, at most 129 s, same heads). Separately from the cap,
  the prediction after a fine-tune now runs on the engine thread count instead of the 8
  training threads, which moves the `finetune_deeplc` output in the last bits on every
  host with more than 8 cores (`DEEPLC_FT_THREADS` bounds training only). The default
  still owes the survey's server A sweep (32-128 threads on HYE and AIF, head set, peptides at
  1% on `run_psm_q` over three NN seeds; docs/13, "DeepLC thread cap").
- `rt_im_train.deeplc_predict_shards` (default 0 since 0.5.0: automatic, one process per 8
  threads of the prediction budget; 1 is one process) splits that whole-library prediction
  across processes of `budget / K` threads, with the calibration or fine-tuned model
  fitted once in the parent and no refit per shard. Bit-identical to one process at
  equal threads per process, float-equivalent at the same `--threads`. Measured with 8
  processes of 8 threads against one on an EPYC 9354: six-run Astral 26:00 -> 18:02,
  five-run AIF 29:47 -> 21:04, peptides at 1% inside the seed spread (CHANGELOG 0.5.0).
  On a desktop the forward pass scaled with threads, so 4 x 2 threads equalled 1 x 8
  (docs/08, "Sharded whole-library prediction").
- Any parquet written outside `mumdia-io` and read by the engine should prefer
  arrow `utf8` string columns, though since 0.16.0 `mumdia-io` narrows top-level
  `large_utf8` columns (e.g. Polars defaults) to `utf8` at footer load
  (`table::load_meta`); single write chunks over 2 GiB of text are refused with
  an error naming the column, and nested `List<LargeUtf8>` is not rewritten.
  Snappy, zstd and uncompressed files all read:
  the workspace builds `parquet` with the `zstd` feature. The helpers still write
  snappy `utf8`, which is what the engine's own artifacts use.
- A library must carry `candidate_id` as the contiguous row-aligned range
  `0..ncand` (`index.rs:215-245`) and precursors ascending by `precursor_mz`
  (`index.rs:1288-1299`). Both are hard errors. Fragments are grouped by a
  counting sort, so they need valid ids but not a sorted order; a table whose
  ids ascend (what every library writer produces) takes the parallel fill.
- The `nn_torch` worker selects its backend at `MUMDIA_NN_STREAM_GB`
  (default 4). A feature matrix marginally over the threshold silently falls to
  the much slower disk-backed streaming memmap; a 4.31 GB matrix against the
  4.00 GB default took the slow path.
- `chromatograms.parquet` has two layouts. v2 (the default since 2026-09-27,
  `extract.chromatogram_schema = 2`, schema 2, `CHROMATOGRAMS_V2`) stores the lists as
  `rt_axis` and `intensity_trimmed`, plus `trace_offset` and `trace_len`: each
  candidate's axis once per parquet row group (an empty `rt_axis` means the last axis that
  candidate wrote in the same row group) and each trace trimmed to its first-to-last run of
  values that are not `+0.0`. A v2 row group decodes on its own, so a reader must start at
  a row group or at a candidate's first row. v1 (`extract.chromatogram_schema = 1`, schema 1) stores every row's whole `rt`
  axis and `intensity` trace. `mumdia::chromatograms::Decoder` is the reference reader;
  `mumdia::chromatograms::rewrite` converts either way but is a Rust function with no CLI
  command, so a user who hands the table to a tool outside the engine sets
  `extract.chromatogram_schema = 1` for that run. The lists are renamed so that such a
  tool, or an engine binary from before v2, stops at the missing `rt` instead of
  misreading v2.

## Quantification rules

Identification and quantifiability are distinct. Keep an accepted ID even when
its signal cannot support a quantity.

Current correctness contract:

- the identification apex and feature bounds are carried into the scored row;
  quantification recomputes its configured integration bounds around that same
  apex, with compatibility fallback for older scored artifacts;
- absent/all-zero fragment evidence is unquantifiable (nullable quantity and
  status), not a valid abundance of zero;
- protein Top-N operates on unique `base_peptide_id` values rather than counting
  charge/modification rows as separate peptides;
- `precursor_q` is available for a single-run precursor output and is a genuine
  precursor unit under the default `compete.group_by = peptidoform_charge` (see
  the competition key below);
- for an experiment-wide rescore, split the scored table by `source` before
  invoking quant with each run's chromatograms. Changing `q_filter` does not
  select a source.

The default competition key is `peptidoform_charge` since 2026-09-06 (keys
`(pform_id, label, charge, peak_rank)`): sibling charge states and modforms of
one peptide are separate precursors that compete only against their own
alternative peaks, which is the unit DIA-NN reports at and the key every
docs/28 benchmark ran under (entrapment FDP flat at 0.48-0.64%, HYE, AIF). The
previous default `base_peptide` (renamed from `precursor`, which it was not)
keys the group on `(base_peptide_id, label_code, 0, peak_rank)`, and
`base_peptide_id` comes from the stripped sequence, so `compete.rs` deleted
every charge and every modification variant of one peptide but the highest
`prelim_score` before rescore: 23% of the extracted candidates on HYE B01, 46.6%
on a modification-rich library, at an unchanged peptide count. It remains
available as an explicit peptide-level population; never use it for a PTM
search.

PTM counting rule: count modified peptides at the positional-isomer-group level
(`isomer_group_q` of `localisation.parquet`, one per group), not per peptidoform. Under
`peptidoform_charge` every accepted placement of a modified peptide is its own precursor; on
the Arabidopsis phospho set 52% of accepted phospho rows were a second or later placement,
82% of those on the best one's peak. Site probabilities (`localise`, docs/36, experimental and
opt-in) are reporting only: nothing upstream reads them, and identifications and q-values are
the same with the stage on or off. A site is localised at `localise.threshold` (0.75: 10.0% of calls wrong on
synthetic phosphopeptides with known sites, 6.7% by the decoy residue on Arabidopsis; 0.9:
5.8% and 2.6%). Read `site_flr_decoy`, which tracked the true rate on the synthetic set;
`site_flr_model` was 1.5-3x optimistic there. A peptidoform's site is unvalidated unless the
stage localised it.

Default quantification recipe (since 2026-11-07; docs/12, "Default quantification recipe"):
`quant.window_centre = profile`, `fragment_selection = pattern_fit`, `normalisation =
stable_set`, `baseline_subtract = "auto"`. `"auto"` subtracts the experiment background before
the pattern fit when the experiment's median share of exactly-zero flank samples is below
`baseline_auto_zero_share` (0.7): on for diaPASEF (0.47), off for centroided Orbitrap and Astral
traces (0.87-0.96) and for a 250 pg timsTOF Ultra set (1.00). One decision per experiment,
recorded in every final quant report and in `experiment.cross_run_quant.baseline_auto` of the
manifest. The recipe's value is `quantity_normalised` (`peptide_quant_normalised.parquet`), and
since 0.18.0 the `recipe_<run>` columns of an experiment's `precursors.tsv`;
`peptide_quant.quantity`, the `quantity_<run>` TSV columns and MaxLFQ (`normalised_<run>`,
`lfq_<run>`) read the unnormalised pattern fit.
A single `run` has no cross-run step: profile window plus `predicted` top-N. Identifications
are untouched (scored, competed and feature tables byte-identical on eight sets). Measured
against the previous quantification: species-weighted |eps| ProteoBench Astral 0.340 -> 0.250
(three seeds), AIF 0.324 -> 0.205, Low Input 0.604 -> 0.476, Generation Beta 50 ng 0.351 ->
0.256 and 250 pg 0.516 -> 0.379, Astral 5 min 0.499 -> 0.342, ProteoBench diaPASEF against its
previous recipe 0.204 -> 0.182. Known costs: the AIF human SD rises 0.84 -> 1.03 (heavier tail,
tighter bulk), and the 250 pg diaPASEF set is 0.476 -> 0.499 species-weighted against the
recipe. `{"window_centre": "apex", "fragment_selection": "observed_area", "baseline_subtract":
false, "normalisation": "off"}` restores the previous quantification and config hash byte for
byte; an explicitly chosen non-pattern rule keeps the apex window by itself.

Since 2026-12-18 the recipe also carries the signal-to-noise rule and two-sided Huber (docs/12,
"The signal-to-noise rule", "Two-sided Huber"): `quant.trace_tol_min_snr = 4` (per precursor,
the median over the runs of `log2(quantity / phi)`; below it the precursor keeps the learned
fragment tolerance and a quarter of the fit's constant noise term), `quant.trace_tol_scale =
"auto"` (1.4 in a `run-experiment` on 3D spectra under the rule: quant re-reads zero trace samples
in the spectra at 1.4 times the learned tolerance for the strong precursors; 1 for a single
`run`, diaPASEF, ZT Scan, grouped runs and `mass_cal_loess`, resolved before hashing) and
`quant.huber_two_sided = true` (the pattern fit down-weights samples and areas below the model as
well as above). Identifications and the number of quantified precursors are unchanged. Quant-only
rerun, one seed, species-weighted |eps| 0.20.1 -> default: ProteoBench Astral 0.277 -> 0.269, AIF
0.275 -> 0.267, Astral low input 0.287 -> 0.279, diaPASEF 0.217 -> 0.218. The wider tolerance
alone is worse on both Astral sets (it compresses weak precursors), and the two-sided Huber costs
about 1% on AIF and diaPASEF against the rule alone; both stay in by the maintainer's decision.
`{"trace_tol_min_snr": 0, "trace_tol_scale": 1, "huber_two_sided": false}` restores 0.20.1's
quantities and hash.

Since 2026-12-19 four further defaults refine the profile-centred window and pass-2 pattern fit
(docs/12, "Scale-invariant profile window centering", "Cross-run co-elution fragment weights",
"Flat-top cross-run elution kernel", "Two-sided edge-baseline subtraction"):
`quant.profile_centre_scaled = true` (scores shift candidates with `sqrt(pred) * inten^0.25`),
`quant.pattern_coelution_weight = true` (fixed cross-run `sqrt(area)`-pooled co-elution weights
`0.35 + 0.65 * clamp(pc_bar, 0, 1)` in Level 2), `quant.pattern_elution_kernel = "flat_top"`
(symmetrised cross-run elution kernel with a flat 3-sample core `mid-1..=mid+1 = 1.0` and
`(g_ft + 0.05)^0.50` flanks), and `quant.pattern_edge_baseline = true` (damped two-sided
`g_sym[0]`-adjusted edge-baseline subtraction, `lambda = 0.30`). Identifications and quantified
precursor counts are unchanged. Quant-only rerun against PR #468 (one seed, species-weighted
|eps|): ProteoBench Astral 0.2686 -> 0.2616 (-2.6%), AIF 0.2671 -> 0.2602 (-2.6%), Astral low
input 0.2785 -> 0.2713 (-2.6%), diaPASEF 0.2181 -> 0.2032 (-6.8%). Setting all four keys off
restores PR #468 byte for byte.

Use Parquet quantities for analysis; TSV values are rounded for presentation.
Cross-run consensus ions, interference-aware ion selection, minimum clean-ion
rules, connected-component LFQ diagnostics, and the ratio compression of the
second pass's weak identifications (docs/12, "Second pass") remain open high-priority
work.

## Sensitivity options default since 2026-10-08

PR #166 made eight settings and two feature families the default together, after they
were measured as one set ("all options") with the `window_mean` 0.6 gate:

- `extract.ms1_calibrate = true` (MS1 offset learned from the seed, `stages::ms1cal`;
  in the banded path once from the pooled seed), `extract.prec_tol_ppm = 3.0` (was 20),
  `extract.ms1_scan_halfwidth = 1`, `extract.emit_rt_window = true`,
  `extract.fixed_scan_window = 2` (was 3);
- `rt_im_train.local_window_anchors = 100` (widen-only local window; an explicit
  `adaptive_rt_window` takes precedence) and `rt_im_train.composition_correction = true`;
- `rescore.shadow_min_shared = 3` (shadow demotion; a standalone `rescore` without
  `--lib-fragments` / `--isolation-windows` skips it with a warning);
- the fixed-window (`wf*`) and window-scaled RT error (`rtw_*`) feature families, appended
  after the registry: 39 more columns. `MUMDIA_WINDOW_FEATURES=0` /
  `MUMDIA_RTW_FEATURES=0` leave them out.

Measured single seed, against the previous defaults with the same gate where available:

| search | before | all options |
|---|---|---|
| Astral HYE, 6 runs, peptides | 116,683 | 127,849 |
| Q Exactive AIF HYE, 6 runs, peptides | 85,090 | 88,526 |
| QE AIF entrapment, real precursors at measured FDP 1% | 11,282 | 12,056 |
| Astral HeLa entrapment (single-cell study), human precursors at measured FDP 1% | 14,392 (5 seeds) | 15,975 (DIA-NN 2.7: 15,440) |
| single cells Cell_A / Cell_B, precursors | 5,655 / 4,862 (5 seeds) | 6,439 / 5,254 |
| immuno AT10273AUH (63 bands), peptides | 10,336 | 12,664 |

Open: seeds; the measured FDP at a reported q of 1% is still 1.25-1.39% on the Astral
HeLa entrapment pool (DIA-NN 0.48%), so compare at a measured FDP; the immuno gain has
no entrapment check; on timsTOF the MS1 tolerance is 10 ppm by default since the diaPASEF
default (docs/35 section 11).

## The ZT Scan analysis is automatic for ZT Scan files (2026-11-11)

By the user's decision for 0.12.0, a search of SCIEX ZT Scan DIA files runs the ZT Scan
analysis by default, and no other search does (docs/37_ztscan.md, "Automatic for ZT Scan
files). One gate, `mumdia::ztscan`: `run` and `run-experiment` read the head of every input
before the configuration is hashed, and an input is a ZT Scan run when the isolation census
`convert` flags it as a scanning quadrupole (either targets without window offsets, or
ProteoWizard `msconvert` `offset_bins` narrower than `0.6 * isolation_half_width`, since
v0.18.1).
The keys (`rt_im_train.q1_calibrate`, `extract.q1_fragments`, the five `features.q1_*`
families, `retrace.q1_repick`, `rescore.shadow_q1`, `quant.q1_cycle_halfwidth` 4, and
`convert.isolation_half_width` the census's suggestion) are `"auto"`, resolved by
`Config::resolve_ztscan`: on only when every input is a ZT Scan run; off, and left out of the
canonical configuration, otherwise, so every other search is byte-identical to v0.11.1 (seven
sets, every table). An explicit `true` without ZT Scan input, or in an experiment that mixes ZT
Scan and other runs, is refused; a mixed experiment resolves the keys off with a warning.
Standalone stages read `"auto"` as off; `configs/examples/ztscan.json` writes the keys out.
`extract.q1_traces` (the 7.7 GB/run `chromatograms_q1.parquet` cycle table, read by no engine
stage) is opt-in since 0.16.0: `"auto"` resolves off for every search including ZT Scan, and
only an explicit `true` writes it (for visDIA cycle plots).

Measured on one acquisition with entrapment (ZenoTOF 8600 K562, docs/37 section 12):
105,788 precursors on the human library (four NN seeds) and 103,327 human precursors at a
combined entrapment FDP of 1.22% on the entrapment library, measured FDP at a reported 1% of
1.15-1.18%; the imported-library recipe resolved on those runs writes the recipe's tables byte
for byte. This default did NOT pass the gate this file sets for one: a second acquisition and
known ratios are still owed (docs/37 section 14). Do not extend it to other scanning-quadrupole
methods, or promote the opt-in sweep keys, without them. The engine does not change a FASTA
library's search space for ZT Scan input; it warns with the library settings of docs/37
section 11.

## Defaults promoted on correctness grounds, not on a count

Four defaults changed because the previous value was wrong on its own terms, not
because a benchmark improved. None was promoted from a sensitivity measurement,
and each still needs entrapment plus a second acquisition before anyone claims a
sensitivity result for it.

- `extract.apex_evidence_rank` is now `true`. The legacy signature-intensity
  apex scores a scan group by the summed observed intensity of only the top-K
  *predicted* fragments, so when none of those K is observed at any qualifying
  scan the score is `0.0` everywhere, the strict `>` never replaces the first
  candidate, and the apex silently becomes the *lowest-RT qualifying scan*: up to
  a full RT window away, or anywhere in the gradient for a candidate with no
  window row. The RT prior cannot rescue it, because the combination is
  multiplicative and a zero annihilates the prior in exactly the case the prior
  exists for. Evidence rank scores `(n_distinct_fragments + tie) * prior`, which
  is always positive, so the fallback is unreachable. The wrong apex propagated
  into `prelim_score`, which decides the pre-FDR competition winner, and into
  quant's integration centre.

  The quantification question this left open is now measured (`bench/README.md`,
  HYE 3+3, 2026-08-29): quantification does not distinguish the two settings, every
  accuracy difference being under 0.013 in median |epsilon| and 0.002 in median CV,
  which is inside the DeepLC fine-tune draw variance the two arms carry. Extraction
  does distinguish them, in the promoted default's favour: the legacy apex pushes
  27.6% MORE candidates through extract (14.29 M against 11.20 M over six runs) and
  returns 1.0% FEWER peptides from them, costing an hour of pooled rescore. That is
  the fallback showing up as measured cost. Still one acquisition and no entrapment,
  so the promotion stays a correctness result rather than a sensitivity one.
- `extract.gate_min_score` stayed `0.2` under `apex_pearson` until the window-mean gate
  replaced it (2026-10-08, see "Extraction gate and retention time"; that change rests on
  a measurement, not on this history). It was briefly changed to an apex-Pearson `0.6`,
  the documented optimum for the default `native_tda` rescorer, and then measured: 0.6
  costs 4.4% of peptides for `native_tda` and 4.7% for `nn_torch` at an unchanged
  decoy fraction, because the gate sweep in `docs/18` was taken on the raw library
  before the current defaults and its optimum has since moved to the loose end for
  both rescorers. A default changed from a documentation claim, reverted by
  measurement.
- `features.emit_pin` is now `false`. No MuMDIA stage reads the file, because
  rescore builds its own PIN, and it is a ~5.4 GB text write per run on a real
  library.
- `predict_frag.ms2pip_model` is now `HCDch2` (2026-09-07). MS2PIP's single-charge
  models predict the singly charged b/y series only; the engine filled charge-2
  fragments with its native heuristic and max-normalised each charge group to its
  own peak, so the heuristics tied at 1.0 and crowded the predictions out of the
  top-N. On the HYE FASTA library (9.8M peptidoforms, one missed cleavage, 7-30,
  charges 2-3) built that way, 78.6% of the kept fragments were heuristics and the
  seed search found 0 confident PSMs at 1% on a real run (41.6% decoys among the
  top 1,000 seed scores; the DIA-NN library on the same spectra: 21,856 confident,
  0%), so `rt-im-train` had no anchors and the run continued with an unbounded RT
  window. `HCDch2` predicts the doubly charged series too; the worker returns it as
  `frag_charge` 2, `predict_frag::ms2pip_values` puts every fragment on the model's
  scale, and the same library gave 19,308 confident seeds (`HCD2021` with 12
  fragments and charge-2 only from charge 3: 14,412). The FASTA + sidecar example
  configurations set `top_n_fragments: 12`, the count the DIA-NN library ships;
  the engine default stays 6 because the native predictor was not re-measured.
  Precursor and fragment m/z of the FASTA library agree with the DIA-NN library to
  0.1 ppm on 3.66M shared keys, so this was intensity ranking, not mass. Library
  build for those 9.8M peptidoforms: DeepLC 19 min, MS2PIP 4.2.0 35-39 min at 32
  processes (docs/13). `MUMDIA_PREDICT_FRAG_CONCURRENT=1` (opt-in) runs the two
  workers at the same time, which leaves the library byte-identical; it is off because
  each worker sizes itself from the whole thread count and neither the wall time nor the
  peak of the pair was measured at that scale. `predict_frag.defer_deeplc_to_multihead`
  (default true) skips the DeepLC pass when the multi-head calibration re-predicts every row
  anyway (docs/06).

## Changes that remain benchmark-gated

Do not enable these by default from a single AIF count:

- model-visible top-K peaks (`extract.promote_top_peaks > 1`; implemented through
  features, compete and rescore, default 1). On a diaPASEF E. coli run it cost
  peptides as implemented: -5.7% at K = 2 and -5.9% at K = 3 (one seed);
- adaptive RT windows;
- held-out RT window sizing (`rt_im_train.window_holdout_frac`). Implemented and
  measured on the AIF benchmark: +1.1% peptides with DeepLC 4.1.0 at unchanged
  0.98% decoy, but -1.5% with the overfitting 4.0.0a2 model, so it interacts
  with RT-model quality and must not ship as default without the model switch
  plus entrapment and a second acquisition. `docs/08_rt_im_train.md` section 4b
  has the mechanism and numbers;
- alternative hard/soft extraction gates or peak apportionment;
- margin competition or unique-evidence competition;
- the rescuable-tier MBR transfer (`mbr.strategy = rt_transfer`), measured at
  2.3-2.7% entrapment FDP on its transfers (docs/12); the default second pass is not
  gated;
- acquisition-specific fragment/peak caps. The shipped default stays uncapped;
  see the peak-cap subsection above;
- the opt-in keys of the scanning-quadrupole (ZT Scan DIA) model, outside the
  automatic analysis: `extract.q1_profile` with `features.q1_features` measured +0.4%
  precursors on one ZenoTOF 8600 run (four NN seeds) and +0.1% human precursors on its
  entrapment library at an unchanged measured FDP; `extract.q1_cycles`, which sums a
  candidate's bins of a cycle into one point, lost 12-14% and should stay off; the
  counts of Q1-consistent peaks lose identifications at every tolerance; no second ZT
  Scan acquisition has been converted with its isolation targets (docs/09_extract.md,
  section 10; docs/37 sections 10 and 14).

`compete.group_by = peptidoform_charge` is the default (2026-09-06) and is
required, not optional, for a PTM or modification search. Under `base_peptide`
the modified form is deleted whenever an unmodified or alkylated sibling scores
higher, which is usually. Measured on a modification-rich library, `base_peptide`
deleted 880,464 of 1,890,239 extracted candidates (46.6%); `peptidoform_charge`
removed 0 rows and moved precursors per peptide from 1.000 to 1.174 (DIA-NN
reports about 1.126 on comparable data), with an unchanged peptide count. The
gate for making it the default was the one CLAUDE.md sets for a changed training
and FDR population: the entrapment pool, HYE and AIF of docs/28 all ran under it.

The selected apex was historically correct/strongest only about 48-52% of the
time while the correct peak appeared in the top five about 86-88%. Promoting
top-K alternatives through features/rescore is therefore the best plausible
sensitivity project. The `candidate_id + peak_rank` contract exists (`peak_rank`
on every extracted row, `selected_peak_rank` on the scored row); what default
activation still needs is the entrapment validation.

## Coding conventions

- Preserve deterministic ordering wherever floats are reduced. Use ordered maps
  or sort explicit keys; never depend on `HashMap` iteration for fits/sums.
- Keep target/decoy labels and grouping keys out of predictive features.
- Reuse the shared mass/constants and stats kernels; do not duplicate physical
  constants or correlation implementations.
- Config is serde-typed with `deny_unknown_fields`, but validation is targeted,
  not proof that every parameter combination is meaningful.
- Schema-changing columns require artifact version bumps and compatibility
  behavior where old artifacts are reasonably supportable.
- Use paired/collision-free decoys and retain target/decoy exchangeability.
- Maintain the clean-room boundary. Do not copy proprietary constants, maps, or
  code from DIA-NN or other closed implementations.

## Deployment

The Docker image contains:

- `/opt/mumdia/config.dia.json`: FASTA + MS2PIP/DeepLC + strict mokapot;
- `/opt/mumdia/config.diann-lib.json`: imported library + multi-head calibration of the
  library's retention times against each run, then the per-run LOESS (no fine-tune;
  `rt_im_train.finetune_deeplc` is available for a once-per-library fine-tune instead) +
  strict `nn_torch`. The multi-head step is the default rather than something this config
  sets, and it needs the image's DeepLC interpreter; without one the run still works and
  says in the log that it is not calibrating.

The Dockerfile copies both configs. MuMDIA consumes but does not ship or invoke a
DIA-NN binary; users create imported libraries under their own DIA-NN license.
