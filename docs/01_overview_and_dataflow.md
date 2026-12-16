# Overview and end-to-end dataflow

> Part of the MuMDIA developer documentation (see docs/README.md).

## Purpose

MuMDIA is a clean-room Rust reimplementation of a data-independent-acquisition
(DIA) proteomics search engine. It takes an mzML run plus a spectral library
source and produces peptide and protein-group identifications at target-decoy
FDR, with optional quantification. This document describes the pipeline as a
graph: every stage, the artifacts each stage reads and writes, the two library
sources (FASTA digest versus imported DIA-NN library) and how the orchestrator
branches between them, the single-run `run` orchestration and its
`manifest.json`, and the current best-performing workflow.

The design principle is that every computational stage is an independent command
over path-addressable inputs and outputs on disk (the interstage contract,
docs/18 B1). No stage shares in-memory state with another. `run` threads those
file paths, invokes the optional DeepLC fine-tune between stages, writes the
human-readable report, and records provenance. Most stage commands can therefore
be run standalone on prior outputs, on a different configuration, or on
hand-crafted minimal files. The output directory of a finished `run` or
`run-experiment` holds every stage's output only under `--retain all`: the default
tier, `evidence`, keeps the results and the evidence tables, removes the
intermediates and thins the MS2 peak table ("Output retention" below).

`run` recomputes every stage on every invocation. There is no skip-if-exists and
no resume: `run` calls each stage unconditionally and overwrites its outputs even
when identical artifacts already exist in `--out-dir` (no existence check
precedes any stage call, and creating the output directory does not clear or
skip it). The two exceptions are the engine caches, both on by default: a
FASTA-mode run reuses a library an earlier run built with the same inputs and
settings (`predict_frag.library_cache`) and skips digest, peptidoforms and
predict-frag, and DeepLC reuses its trunk projection
(`rt_im_train.deeplc_projection_cache`). `MUMDIA_CACHE_DIR=off` turns both off
(docs/14, "The engine's caches"). To reuse a
prior artifact, invoke the downstream stage command standalone on it instead of
rerunning `run`; when the artifact is to come from a finished directory, make that
run with `--retain all` (or with the tier that keeps the artifact). Use a fresh
output directory for each orchestrated run. Reusing
one can leave a stale optional sidecar from an earlier configuration, and a
failed rerun can leave an old manifest beside partially replaced outputs.

The validated findings and the interstage, determinism, and sidecar contracts
cited throughout this document are consolidated, self-contained, in
`docs/18_findings_and_decisions.md` (sections A1-A7 for findings, B1-B3 for
contracts); the citations below point there.

## Files

| Path | Role |
|---|---|
| `rust/mumdia/crates/mumdia/src/main.rs` | CLI: one `clap` subcommand per stage (`Cmd` enum, `main.rs:20`); each arm loads config, hashes it, and calls the stage `run`. |
| `rust/mumdia/crates/mumdia/src/stages/run.rs` | `run` orchestrator: preflight, library-source branch, per-run chain, manifest assembly (`run.rs:85`). |
| `rust/mumdia/crates/mumdia/src/stages/mod.rs` | Re-exports every stage module. |
| `rust/mumdia/crates/mumdia/src/stages/*.rs` | Stage implementations and helpers (`audit`, `chain`, `compete`, `convert`, `digest`, `extract`, `features`, `library_build`, `mobilogram`, `ms1cal`, `peptidoforms`, `pool`, `predict_frag`, `prescan`, `q1*`, `quant`, `quant_norm`, `quant_pattern`, `quant_stable`, `report`, `rescore`, `retrace`, `rt_bootstrap`, `rt_health`, `rt_im_train`, `run`, `run_experiment`, `run_groups`, `search_seed`, `second_pass`, `seed_pool`, `shadow`, `sub_library`; localisation lives in `localise/`). |
| `rust/mumdia/crates/mumdia/src/stages/run_experiment.rs` | `run-experiment` orchestrator: N per-run chains, one combined rescore, optional MBR, per-run quant, cross-run LFQ, `experiment_manifest.json` (`run_experiment.rs:267`). |
| `rust/mumdia/crates/mumdia/src/lib.rs` | Crate lib root (bin+lib split, `lib.rs:5-16`): re-exports the pipeline modules so integration tests can drive stages directly. Public modules: `stages`, `matchers` (fragment matchers, doc 06), `index` (`Library` + inverted index, doc 06), `predict` (predictor traits + native fallbacks, doc 06), `rescoring` (`percolator_lite` + native NN, doc 11), `calibrate` (LOESS/linear/percentile, doc 08), `peaks` (peak enumeration, doc 09), `spectra` (in-memory spectrum model + loaders), `sidecar` (Python worker dispatch, doc 13), `stats` (pearson/cosine/spectral_angle kernel), `fdr` (target-decoy + entrapment q, doc 11). |
| `rust/mumdia/crates/mumdia-core/src/schema.rs` | Frozen `(logical name, schema version)` for every artifact (`artifact` module, `schema.rs:6`). |
| `rust/mumdia/crates/mumdia-core/src/manifest.rs` | `Manifest` and `ArtifactRecord` (`manifest.rs:10`, `manifest.rs:22`). |
| `rust/mumdia/crates/mumdia-core/src/config.rs` | The single typed serde `Config` (`config.rs:973`) with per-stage sections and `apply_profile` (`config.rs:1107`). |
| `rust/mumdia/crates/mumdia-io/src/table.rs` | The `Col`/`Table` typed Parquet layer every stage writes through (`table.rs:23`). |
| `rust/mumdia/crates/mumdia-io/src/lib.rs` | `record_artifact`, `inspect`, `init_logging_level`, blake3 hashing. |

### Crate responsibilities and predictor plumbing

Three engine crates, one direction of dependency (`mumdia` -> `mumdia-io` ->
`mumdia-core`):

```
mumdia-core   types, mass model, Config (per-stage sections + strategy enums),
              schema (frozen artifact names/versions), manifest, errors
mumdia-io     Col/Table over arrow+parquet (SNAPPY), blake3 hashing, JSON,
              inspect, per-artifact report.json
mumdia        bin + lib: fragment index, stages/, native predictors, rescorers,
              sidecar dispatch; main.rs is a thin CLI over the lib
```

The workspace also contains [mumdia-prozor](../rust/mumdia/crates/mumdia-prozor/src/lib.rs), a standalone library for inferring protein groups from observed peptide–protein pairs. The engine does not call it. See the [DIA-NN comparison](../bench/prozor/README.md) for the algorithm and reproduction steps. A second standalone inference, the protein grouping of Pout2Prot with and without Occam's razor, is the module [`mumdia::pout2prot`](../rust/mumdia/crates/mumdia/src/pout2prot.rs) of the `mumdia` crate; the engine does not call it either.

The two ML predictors each have a deterministic native function and optional Python
sidecars, selected by config (`predict.rs`, `stages/predict_frag.rs`). Neither they nor
the rescorer are traits: the rescorer is a free function plus the `RescorerKind` enum.

```
retention time      predict_frag.rt_predictor
   |-- native_irt   (predict.rs, additive RT-coefficient model, deterministic)
   \-- DeepLC       (Python sidecar; predict_frag.rt_predictor = deeplc)

fragment intensity  predict_frag.predictor
   |-- native_intensities (predict.rs, heuristic b/y intensities, deterministic)
   \-- MS2PIP / AlphaPeptDeep (Python sidecars; predictor = ms2pip / peptdeep)

Rescorer           (free fn + RescorerKind enum, no trait)
   native_tda (percolator_lite) | nn_torch | mokapot | entrapment
   (the last three are Python sidecars via rescore.python)
```

## Inputs and outputs

The pipeline consumes an mzML file plus one of two library sources, and produces
a fixed set of Parquet artifacts plus JSON sidecars. Most primary stage Parquets
receive a small `<artifact>.report.json` with row counts, parameters, hashes, and
timing. Coverage is deliberately partial: report TSVs, schema/PIN files, some
diagnostic/optional Parquets, and several Python-written outputs do not have one.
See docs/03 and docs/12 rather than assuming a report always exists.

External inputs:
- `--mzml <file>` (mzML; Bruker diaPASEF `.d` is read natively via `convert/tdf.rs`, Thermo `.raw` is auto-converted via ThermoRawFileParser or optional native reader, and other vendor formats go through `msconvert` via `raw::ensure_mzml`).
- FASTA mode: `--fasta <file>` (digested into the library).
- Library-input mode: `--lib-precursors <parquet>` + `--lib-fragments <parquet>`
  (a prebuilt library, for example an imported DIA-NN speclib).

Inputs on disk: a pre-built E. coli test library is already present under `lib/`:
`lib_precursors.parquet` + `lib_fragments.parquet` (an imported DIA-NN speclib
with fragment intensities and iRT) plus `lib_precursors_ft.parquet` (the DeepLC
fine-tuned iRT variant, the recommended `--lib-precursors` per docs/18 A4), and a
cached `seed_psms.parquet` (+ `.masscal.json`). See `docs/19_getting_started.md`
for the local sidecar environments and two copy-pasteable end-to-end runs (a
zero-dependency native FASTA run and the best-sensitivity library run).

Parquet artifacts and their column schemas as written in the code:

`spectra_ms1.parquet` (`convert.rs:180`): `scan_index` u32, `rt_seconds` f64,
`mz` list<f32>, `intensity` list<f32>.

`spectra_ms2.parquet` (`convert.rs:207`): `scan_index` u32, `id` str,
`rt_seconds` f64, `window_id` u32, `window_target` f64, `window_lower` f64,
`window_upper` f64, `precursor_mz` opt<f64>, `precursor_charge` opt<i32>,
`mz` list<f32>, `intensity` list<f32>.

`isolation_windows.parquet` (`convert.rs:224`): `window_id` u32, `target` f64,
`lower` f64, `upper` f64.

`ms2_to_ms1.parquet` (`convert.rs:234`): `ms2_scan_index` u32,
`ms1_scan_index` i32 (the preceding MS1 scan; -1 if none).

`peptides.parquet` (digest; FASTA mode only): stripped peptides of the configured cleavage rule (tryptic by default)
plus their paired decoys.

`peptidoforms.parquet` (peptidoforms; FASTA mode only): concrete peptidoforms
with fixed/variable mods and charges as ProForma-lite strings.

`fragment_library_precursors.parquet` (`predict_frag.rs:189`): `candidate_id`
u32, `peptidoform_id` u32, `base_peptide_id` u32, `peptidoform` str, `charge`
i32, `precursor_mz` f64, `predicted_irt` f32, `label` str
(`target`/`decoy`), `protein` str, `n_fragments` i32. `candidate_id` is a
contiguous 0-based index sorted by precursor m/z (the fragment-index build
precondition).

`fragment_library_fragments.parquet` (`predict_frag.rs:204`): `candidate_id`
u32, `mz` f64, `predicted_intensity` f32, `name` str, `ion_type` str, `ordinal`
i32, `frag_charge` i32.

`seed_psms.parquet` (`search_seed.rs:220`): `candidate_id` u32, `peptidoform`
str, `charge` i32, `precursor_mz` f64, `base_peptide_id` u32, `protein` str,
`label` str, `score` f64 (hyperscore), `spectrum_q` f64 (per-spectrum
target-decoy q), `observed_rt` f64, `predicted_irt` f32, `matched_peaks` i32,
`scan_index` u32. Sidecar `seed_psms.parquet.masscal.json` carries the per-run
mass recalibration consumed by extract.

`run_windows.parquet` (`rt_im_train.rs:185`): `candidate_id` u32, `rt_pred_cal`
f64, `rt_lo` f64, `rt_hi` f64, `im_pred_cal`/`im_lo`/`im_hi` opt<f64> (IM columns
null in 3D). Sidecar `cal.json` records the fitted RT calibration.

`psms_extracted.parquet` (`extract.rs:1359`): `candidate_id` u32, `apex_rt` f64,
`apex_im` opt<f64>, `apex_intensity` f32, `n_matched_fragments` i32,
`n_predicted_fragments` i32, `coelution_run` i32, `rt_pred_cal` f64,
`precursor_mz` f64, `charge` i32, `label` str, `base_peptide_id` u32,
`peptidoform` str, `protein` str, `predicted_irt` f32, `contested_frac` f64,
`ms1_isom1`/`ms1_mono`/`ms1_iso1`/`ms1_iso2` opt<f64>. Optional columns:
`contested_count_frac`, `apportioned_frac` when `emit_contested_features`
(`extract.rs:1383`); `gate_apex`, `gate_peak_spectral`, `gate_coelution`,
`gate_spectral_entropy` when `emit_gate_diagnostics` (`extract.rs:1389`).

`chromatograms.parquet` (`extract.rs:1399`): `candidate_id` u32, `frag_name`
str, `frag_mz` f64, `frag_obs_mz` f64, `predicted_intensity` f32, `rt`
largelist<f32>, `intensity` largelist<f32>. `LargeList` (64-bit offsets) is
required because total list-value count can exceed the 32-bit `ListArray` limit
when extraction accepts a very large candidate set.

`<psms>.peaks.parquet` (`extract.rs:1419`, written only when
`extract.retain_top_peaks > 1`): `candidate_id` u32, `peak_rank` i32, `apex_rt`
f64, `start_rt` f64, `end_rt` f64, `evidence_count` f64, `area` f64. This is a
diagnostic sidecar not yet scored downstream (see docs/18 A6, and Gotchas below).

`features.parquet` (`features.rs:828`): bookkeeping columns `candidate_id`,
`label`, `base_peptide_id`, `peptidoform`, `protein`, `apex_rt`, `elution_lo`,
`elution_hi`, `precursor_mz`, `prelim_score`, followed by one column per
active feature name (`features.rs:839`), stored as Float32 except the five
`F64_FEATURE_COLUMNS` (schema v2; docs/15_data_dictionary.md). Sidecar `features.parquet.schema.json`
records the ordered feature-column list and its hashed `schema_id`; `run.pin` is
the Percolator input written deterministically alongside.

`psms_competed.parquet` (`compete.rs:118`): the same bookkeeping columns plus
every feature column carried through unchanged (`compete.rs:128`), for surviving
rows only. Sidecar `psms_competed.parquet.schema.json` carries the schema
forward for rescore.

`psms_scored.parquet` (schema version 4): `candidate_id` u32,
`peptidoform` str, `charge` i32, `label` str, `protein` str, `base_peptide_id`
u32, carried `apex_rt`/`elution_lo`/`elution_hi`, `selected_peak_rank` u32, `score` f64, `q_value` f64,
`peptide_q_value` f64, `protein_group` str,
`pg_q_value` f64, `global_q_value` f64, `prelim_score` f64, `source` u32,
`run_psm_q` f64, `experiment_psm_q` f64, `precursor_q` f64. The q-value columns
are independent per level, not a rollup (see Gotchas).

`peptide_quant.parquet` (schema version 2, or 3 with `first_pass_id`, or 4 with Q1 diagnostics): `candidate_id`, `base_peptide_id`,
`peptidoform`, `charge`, `protein_group`, nullable `quantity`, `quant_status`,
`n_fragments_used`, and nullable applied integration apex/bounds.
`peptide_quant_normalised.parquet` (v1/v2, written by `quant-normalise` under the default
`quant.normalisation = "stable_set"`) adds calibrated `quantity_normalised`, with
per-run RT shift curves in `quant_normalisation.parquet`.
`protein_group_quant.parquet` (schema version 2): `protein_group`, nullable
`quantity`, `quant_status`, and `n_peptides` (unique positive base peptides).
Optional `fragment_quant.parquet` (v1 / v5 / v6), `peak_bounds` diagnostics, and
`localisation.parquet` (v2; plus experiment-level `localisation_experiment.parquet`
and `sites.tsv` when `localise` runs). `quant-lfq` emits `lfq_maxlfq.parquet`:
`protein_group`, `run` i32, `quantity`, `n_features` i32.

`candidate_audit.parquet` (`audit.rs:180`, written when
`extract.emit_candidate_audit` or via `mumdia audit`): `run_id` str,
`precursor_id` u32, `modified_sequence` str, `charge` i32,
`target_decoy_label` str, `entrapment_label` bool, then the boolean stage-flags
`candidate_generated`, `traces_extracted`, `peak_generated`, `peak_selected`,
`variant_selected`, `target_decoy_winner`, `passed_precursor_fdr`,
`passed_peptide_fdr`, `reported`, and `rejection_reason` str (earliest loss
reason).

Human-readable outputs: `peptides.tsv`, `precursors.tsv`, `proteins.tsv` (report),
and `manifest.json` (orchestrator). The experiment-wide orchestrator
`run-experiment` writes `experiment_manifest.json` and one experiment-wide set of the
three TSVs at the experiment root (see the CLI notes below).

Both orchestrators hash their input files for the manifest on a background thread
(`prestage::InputHashes`), started before the first stage and joined when the manifest
is written, so the hash is no longer a serial read on the critical path and the
manifest records the same roles, paths, sizes and hashes as before. Each also writes one
`pre-stage time` log line when its first stage starts (`prestage::PreStageTimer`): the
milliseconds of interpreter discovery, preflight, provenance and the remaining setup,
the total since the orchestrator's entry, and the time since process start, which also
covers the configuration load and any vendor conversion in `main`.

### Output retention

A run writes far more than anyone reads afterwards. On a six-run Astral experiment the output
directory is about 19.5 GB (plus 20.6 GB of mzML converted beside the vendor files) and on a
twelve-run diaPASEF experiment about 50 GB, while the results are a quarter of a gigabyte. Most
of the rest are the first pass's per-run tables, which the second pass of `run-experiment`
supersedes, and the converted spectra. Four retention tiers name what to keep, and
`evidence` is the default of `run` and `run-experiment`:

| tier | keeps | who reads it |
|---|---|---|
| `results` | the manifest and configuration, `scored_combined.parquet`, each run's `scored.parquet`, `peptide_quant`, `protein_group_quant`, `fragment_quant`, `quant_fragments`, `localisation`, the `lfq_maxlfq*` matrices, `quant_normalisation`, `peptides.tsv`, `proteins.tsv`, `sites.tsv`, `second_pass/library/`, and every `.json` and `.tsv` file (`cal.json`, `*.masscal.json` and the `.report.json` / `.schema.json` / `.summary.json` of every table, removed tables included) | users, `mumdia report --experiment-dir` |
| `evidence` | `results`, the evidence tables (`run_windows`, `chromatograms`, `features`, `psms_competed`, `psms_extracted` and its `.peaks.parquet`, `seed_psms`), the two small tables of `<run>/spectra/` (`isolation_windows`, `ms2_to_ms1`) and `spectra_ms2.parquet` thinned to the apex scans: every scan row, with peaks only where a scored row at `run_psm_q` of 5% or better has its apex | a viewer's chromatograms, scores and features and the spectrum of each identification's apex scan (every other scan is drawn empty); a `quant` re-run, that of a scanning-quadrupole run included (it reads the Q1 sweep from scalar columns of `spectra_ms2`); `mumdia mobilogram` (which also needs the `.d`) |
| `viewer` | `evidence` with the full converted peak tables (`<run>/spectra/spectra_ms1.parquet` and `spectra_ms2.parquet`) | a viewer's spectrum of any scan, `localise --experiment-dir`, a standalone search stage on the run's spectra |
| `all` | everything the engine writes (the default before `evidence` was) | debugging, stage re-runs from intermediates, the first pass's tables of an experiment, a library copy with recalibrated retention times to search other files with |

`evidence` exists because the peak tables are most of `viewer` and can be written again:
`mumdia convert` on the input, with the run's conversion settings, writes them. On an 18-run scanning-quadrupole experiment
(33 min runs, 557,260 MS2 spectra a run) `viewer` kept 182.1 GB, of which 174.7 GB were the
peak tables, 6.1 GB the second pass's evidence and 1.3 GB the results (hard links counted once);
`evidence` keeps about 28 GB: 7.4 GB without the MS2 peak tables, and one run's table, thinned
with the script, went from 10.43 GB to 1.13 GB (39,227 of 557,260 scans keep their peaks, 9.7% of
the peaks). The 28 GB is that one table's size taken for all 18 runs, not a measurement of each.
The tier saves much less without a second pass, because the first pass's tables are then the
evidence and stay: a single run of the same acquisition through the engine held 28.5 GB under
`evidence` with the MS2 table thinned on every scored row (8.66 GB), and the same table thinned at
the cut is 0.91 GB, so about 21 GB against 31 GB for `all`, most of it `features.parquet`
(10.8 GB) and `chromatograms.parquet` (7.9 GB). The engine thinned that 10.43 GB table in about
2.4 min. The engine thins up to eight tables at a time
at the end of the run, and each needs room for its thinned copy until the rename.

`evidence` removes `spectra_ms1.parquet` and thins `spectra_ms2.parquet` in place
(`mumdia::spectra::thin_ms2`). The thinned table has the same name, schema and schema version,
and every row and every scalar column (`scan_index`, `id`, `rt_seconds`, the window columns,
`q1_cycle` and `q1_step` when present) in the same order. Only the peak lists change (`mz`,
`intensity`, and the per-peak `im` of a diaPASEF table): a scan keeps them when its `rt_seconds`
is, bit for bit, the `apex_rt` of at least one row of the run's final scored table
(`<run>/scored.parquet` in an experiment, `psms_scored.parquet` in a single run) at `run_psm_q`
of 5% or better, targets and decoys, and every other scan gets empty lists. A viewer therefore
still draws the spectrum at the apex of each such row and draws an empty spectrum anywhere else,
the apex of a row past the cut included. The cut is what keeps the table small without a second
pass: the scored table of a single run holds every first-pass candidate, and on one run its 3.04 M
rows put an apex on 57.0% of the MS2 scans (71.8% of the peaks), against 5.5% (7.6%) for the rows
at the cut. The table is rewritten one batch of scans at a time into a temporary file beside
it and renamed over it, so the run needs room for the thinned copy but never holds the table in
memory. A run whose scored table is missing or has no `apex_rt` or no q column is not thinned: its MS2 table is
removed with a warning.

A thinned table would read as a run with almost no signal, so it is marked and refused. Its
parquet footer carries the key `mumdia.thinned` with the value `apex_scans`, and its
`.report.json` gains `thinned`, `thinned_scans`, `thinned_scans_kept`, `thinned_peaks_before`
and `thinned_peaks_after` under `stats` while keeping the content hash of the full table. Every
engine reader of the peak lists (the seed search, extract, the prescan and prescreen, the Q1
calibration, `localise` and so `localise --experiment-dir`) stops at the marker with an error
that names `output.retain = evidence` and says that `mumdia convert` on the input writes the
full table again. Readers of the scalar columns are unaffected, which is why a `quant` re-run
of a scanning-quadrupole run still works. A tool outside the engine that reads the table must
check the footer key itself.

Which evidence tables `viewer` and `evidence` keep depends on the manifest. When `experiment.second_pass` is
not null, the second pass wrote each run's evidence again under `second_pass/<run>/`, every
reader (the engine's `quant`, `localise --experiment-dir`, `mobilogram` and the viewer) reads
those, and the first pass's copies in `<run>/` are removed. Without a second pass (a single
run, or an experiment where it did not apply) the first-pass tables are the evidence and are
kept. In no tier are the library copies with recalibrated retention times
(`fragment_library_precursors_multihead.parquet`, `_ft`, `_deeplc`), `rt_bootstrap/`,
`first_pass/` and `sidecar_work/` kept below `all`; a FASTA-built library in the output
directory is kept under `viewer` and `evidence` only when there is no second pass.

The engine applies a tier itself with `output.retain = "all" | "viewer" | "evidence" | "results"` (default
`evidence`; `all` removes nothing and writes no `retention` block, so the directory and the
manifest are what they were before the key existed) or `--retain` on `run` and
`run-experiment`. After a successful
run it writes the manifest with a `retention` block that lists every file the tier removes
(relative path, class, size and the content hash the manifest recorded for it, plus
`bytes_removed`, `bytes_freed` and whether the second pass applied), then removes them and the
directories they leave empty (`mumdia::retain`). Under `evidence` the MS2 peak tables are
thinned before the manifest is written, and the block lists them under `thinned` instead of
`removed` (path, `bytes_before`, `bytes_after`, `scans`, `scans_kept` and the content hash the
manifest recorded for the full table); `bytes_freed` includes what thinning released, and a
table that cannot be thinned fails the run. A failed run removes nothing. The key is never
part of the canonical configuration: it decides which files stay, not what any of them
contains, so the configuration hash and the bytes of every kept artifact are the same under
every tier, and only the manifest gains the `retention` block. The one exception is the MS2
peak table `evidence` thins, with its report.

What the default therefore leaves out of a finished directory, and what needs `--retain all`
(or `"output": {"retain": "all"}`) on the run that is to provide it:

- a standalone search stage on the run's spectra (`search-seed`, `extract`, `prescan`,
  `prescreen`, `localise`, and so `localise --experiment-dir`): the MS2 peak table is thinned
  and the readers refuse it. `--retain viewer` keeps the full peak tables as well, and
  `mumdia convert` on the input writes them again;
- the spectrum of a scan that is not the apex of a scored row at `run_psm_q` of 5% or better,
  and any MS1 spectrum, in a viewer;
- the first pass of an experiment: `first_pass/scored_combined.parquet` and, when the second
  pass applied, the first pass's per-run evidence tables;
- the library copies with recalibrated retention times (`_deeplc`, `_multihead` and the
  fine-tuned `_ft`, which a once-per-library fine-tune hands to later runs), `rt_bootstrap/`
  tables, `peptides.parquet` and `peptidoforms.parquet`, and, when a second pass applied, the
  FASTA-built library at the experiment root. The library cache is not in the output
  directory and is unaffected, so a later FASTA search with the same settings still finds
  the library; a FASTA run without a cache logs the `--lib-*` reuse line with `--retain all`
  when its tier would remove the library it names;
- the two opt-in exports that the tiers below `all` remove from a run's directory: `run.pin` (`features.emit_pin`) and
  `candidate_audit.parquet` (`extract.emit_candidate_audit`). A run that asks for either
  below `all` warns at its start.

A file the run was given as input is never removed, whatever its name: a library built into
the directory by an earlier run and searched from it stays. `mumdia report
--experiment-dir`, a `quant` re-run and `mumdia mobilogram` read only what `evidence` keeps.
Thinning is work at the end of every run under the default (one pass over each run's MS2
peak table, up to eight tables at a time); a benchmark that times whole runs should name its
tier and compare arms on the same one.

Below `all` the engine also removes, during the run, the files it would remove at the end
and that nothing later in the run reads, which lowers the peak disk as well as the end state.
Under `results` each pass's `run_windows.parquet` goes once extract (and retrace) have read
it, and under a second pass the first pass's features, competed rows, seeds and peak
sidecars go after the first rescore. Under either tier the library copies with recalibrated
retention times go once every run's chain is done, `rt_bootstrap/` keeps only its anchor
table and JSON records after its refit, and when the second pass applied the first pass's
remaining evidence (chromatograms and extracted rows, which the second pass reads to build
its library and quant reads should it not apply) goes before the second rescore. These
removals are listed in the same `retention` block.

Measured through the engine on both experiments (server B, 2026-11-04; end state and the
peak of the output directory sampled every 15 s; the arms ran partly concurrently, so wall
times are not compared). Every arm's identifications and quantities equal the `all` run's:
all 23 (Astral) and 53 (diaPASEF) artifacts the manifest records are byte-identical, and the
Astral `all` run is byte-identical to main of 2026-11-03.

| arm | Astral, 6 runs: end / peak | diaPASEF, 12 runs: end / peak |
|---|---|---|
| `all` | 19.53 / 22.38 GB, plus 20.62 GB mzML | 49.80 / 51.88 GB |
| `viewer` | 10.91 / 21.94 GB | 7.05 / 46.69 GB |
| `results` | 0.25 / 20.02 GB | 0.13 / 24.85 GB |
| `results` + `convert.keep_converted_mzml = false` | 0.25 GB; peak with the mzML 21.74 GB (43.00 under `all`) | (no mzML) |
| `all` + `rt_im_train.run_windows_f32` | 18.79 / 21.65 GB | 38.77 / 40.85 GB |

On the Astral experiment the peak is set before the first rescore (the spectra, the first
pass's features and the rescore's handoff matrix), which no tier can remove, so the tiers
mostly change the end state there; on diaPASEF the per-run `run_windows` of a 37.7M-row
library dominate, and `results` halves the peak.

`scripts/prune_outputs.py <out_dir> --tier results|evidence|viewer` applies the same rules to a finished
directory, for runs made with `all` or by an older engine. It is a dry run unless given `--apply`, prints the size of every tier, refuses a
directory without its manifest (written last, so its absence means the run did not finish),
never removes a file the rules do not know (it lists them), counts hard links once
(`psms_competed.parquet` is a hard link to `features.parquet`), and records every removed
path, its size and the content hash the manifest gave it, with the SHA-256 of the manifest,
in `<out_dir>/pruned.json`. `--tier evidence --apply` thins each run's `spectra_ms2.parquet` by
the engine's rule and with the engine's marker, which gives a table of equal content (the
bytes can differ), records it under `thinned` in `pruned.json` and leaves alone a table that
already carries the marker. Thinning needs pyarrow; the other tiers need only the standard
library. The dry run lists the tables it would thin at their current size and counts them in
no tier's total, because the size after thinning is not known without reading them.
`--converted-mzml` also deletes the mzML converted from each vendor
input, which lives beside the input rather than in the output directory; it is removed only
when the manifest records it as an input whose command line named a vendor file of the same
stem, so an mzML the user supplied is never touched.

Measured on the two experiments above (sizes count hard links once):

| tier | Astral, 6 runs | diaPASEF, 12 runs |
|---|---|---|
| `all` | 19.53 GB (+ 20.62 GB converted mzML) | 49.98 GB |
| `viewer` | 10.91 GB | 7.04 GB |
| `results` | 0.25 GB | 0.13 GB |

## CLI subcommands

`main.rs` is a thin `clap` layer: the `Cmd` enum (`main.rs:20`) defines one
subcommand per stage plus the single-run `run` orchestrator, the experiment-wide
`run-experiment` orchestrator (`main.rs:238`), and
the utilities `inspect`/`report`/`doctor`. Each stage arm
loads the config, hashes its canonical JSON into a `config_hash`, and calls the
stage `run`; every stage command is runnable standalone on prior outputs (those of
a finished orchestrated run are all there under `--retain all`; "Output retention").
Flags
are `--kebab-case`; a `num_args = 1..` flag accepts several values.

Which subcommands read `--config` (verified against `main.rs`):

| Takes `--config` | No `--config` |
|---|---|
| `convert`, `digest`, `peptidoforms`, `predict-frag`, `build-library`, `prescan`, `prescreen`, `sub-library`, `search-seed`, `rt-im-train`, `extract`, `retrace`, `features`, `compete`, `rescore`, `pool`, `localise`, `quant`, `quant-normalise`, `run`, `run-experiment`, `doctor` (optional), `report` (optional), `mobilogram` | `quant-lfq`, `inspect`, `audit`, `peak-census`, `cache` |

`quant-lfq` takes typed string flags instead; `inspect`, `audit`, `peak-census`, and
`cache` load no config. The table below covers the core pipeline commands (plus
`prescan`, `prescreen`, `sub-library`, `retrace`, `localise`, `mobilogram`, `pool`,
`quant-normalise`, `peak-census`, `cache`). The complete subcommand set, with every flag,
is `docs/23_cli_reference.md`, which is generated from the binary.

| `mumdia <cmd>` | Inputs (flags) | Outputs (flags / artifacts) |
|---|---|---|
| `convert` (`main.rs:23`) | `--mzml`, `--out-dir`; caps `--max-spectra`, `--top-peaks-ms2`, `--top-peaks-ms1` (each `0` = uncapped) | `spectra_ms1`, `spectra_ms2`, `isolation_windows`, `ms2_to_ms1` in `--out-dir` |
| `digest` (`main.rs:43`) | `--fasta`, `--config` | `--out` = `peptides.parquet` |
| `peptidoforms` (`main.rs:52`) | `--peptides`, `--config` | `--out` = `peptidoforms.parquet` |
| `predict-frag` (`main.rs:61`) | `--peptidoforms`, `--work-dir` (default `sidecar_work`), `--config` | `--out-precursors`, `--out-fragments` (the library pair) |
| `build-library` | `--fasta`, `--out-dir`, `--config`, `--profile`, `--ion-mobility off\|on` | the library pair of a FASTA search, built or restored from the library cache, with `manifest.json` and `library.json` (docs/06, "Building a library without spectra") |
| `search-seed` (`main.rs:75`) | `--ms2`, `--lib-precursors`, `--lib-fragments`, `--config` | `--out` = `seed_psms.parquet` (+ `<out>.masscal.json`) |
| `rt-im-train` (`main.rs:88`) | `--seed-psms`, `--lib-precursors`, `--config` | `--out-windows` = `run_windows.parquet`, `--out-cal` = `cal.json` |
| `extract` (`main.rs:101`) | `--ms2`, `--lib-precursors`, `--lib-fragments`, `--run-windows`, `--ms1` (opt), `--mass-cal` (opt), `--restrict-candidates` (opt allowlist), `--config` | `--out-psms` = `psms_extracted.parquet`, `--out-chromatograms` = `chromatograms.parquet` (+ `<psms>.peaks.parquet` when `retain_top_peaks>1`) |
| `features` (`main.rs:130`) | `--psms-extracted`, `--chromatograms`, `--seed-psms` (opt), `--config` | `--out` = `features.parquet` (+ `.schema.json`), `--out-pin` = PIN |
| `compete` (`main.rs:146`) | `--features`, `--config` | `--out` = `psms_competed.parquet` (+ `.schema.json`) |
| `rescore` (`main.rs:155`) | `--competed` (1+ competed tables), `--config` | `--out` = `psms_scored.parquet` |
| `quant` (`main.rs:165`) | `--psms-scored`, `--chromatograms`, `--config` | `--out-peptide`, `--out-protein`, `--out-fragment` (opt), `--out-peak-bounds` (opt) |
| `quant-lfq` (`main.rs:184`) | `--inputs` (1+ per-run tables), `--method` (`maxlfq` default / `directlfq`), `--normalize` (`median_ratio` default / `median` / `none`) | `--out` = protein-by-run matrix; no `--config` |
| `run` (`main.rs:199`) | `--mzml`, `--out-dir`; `--fasta` xor (`--lib-precursors` + `--lib-fragments`); `--config`, `--profile`, `--max-spectra`, `--top-peaks-ms2` | the full chain + `manifest.json` |
| `run-experiment` (`main.rs`) | `--mzml` once per run (>=2), `--run-names` (opt, default the input file names, `experiment.run_naming`; docs/12 "Run names"), `--condition` once per run and `--sample-sheet` (opt; docs/12 "Normalisation scope"), `--out-dir`; `--fasta` xor (`--lib-precursors` + `--lib-fragments`); `--config`, `--profile`, `--max-spectra`, `--top-peaks-ms2` | per-run chains under `<out-dir>/<run>/`, `scored_combined.parquet`, `second_pass/` (default MBR), per-run `scored`/quant splits, `peptide_quant_normalised.parquet` + `quant_normalisation.parquet`, `lfq_maxlfq.parquet`, `lfq_size_factors.tsv`, `experiment_manifest.json`, experiment-wide `peptides.tsv`, `precursors.tsv`, `proteins.tsv`, and optional `sites.tsv` |
| `inspect` (`main.rs:261`) | positional `artifact` (any parquet) | schema + head + row count to stdout; no `--config` |
| `audit` (`main.rs:265`) | `--lib-precursors`, `--psms-extracted`, `--competed`, `--psms-scored`, `--q` (0.01), `--run-id` (`run`), `--entrapment-substr` (`""`) | `--out` = `candidate_audit.parquet`; no `--config` |
| `report` (`main.rs:292`) | `--psms-scored`, `--peptide-quant` (opt), `--protein-quant` (opt), `--q` (0.01), `--config` (opt) | `peptides.tsv` + `precursors.tsv` + `proteins.tsv` in `--out-dir` |
| `doctor` (`main.rs:305`) | `--config` (opt) | probes the configured sidecar interpreters; nonzero exit if any FAIL |

Per-subcommand specifics that are easy to miss:

- `convert` reads the `convert.*` keys from `--config`. Because the three caps
  are flags and not part of the config, `convert` folds them into the artifact
  `config_hash` (`stages::convert::provenance_hash`,
  docs/18_findings_and_decisions.md) so two different caps do not collide on an
  identical hash.
  `top_peaks_ms2` is an irreversible conversion-time cap that also affects
  extraction/features/quant; `search_seed.top_n_peaks` is the seed-only
  alternative.
- `quant-lfq` validates its two string flags: `--method` must be `maxlfq` or
  `directlfq` (`main.rs:649`) and `--normalize` is parsed by
  `NormalizeMethod::from_token` (`config.rs:754`), erroring on anything but
  `median_ratio`/`median`/`none` (`main.rs:652`).
- `search-seed` reads `extract.bucket_size` from the config (not a `search_seed`
  field) for its fragment-index bucketing (`main.rs:473`, `run.rs:225`).
- `rescore` standalone accepts several `--competed` tables for experiment-wide
  scoring and puts its sidecar files in `--work-dir` (default `sidecar_work` in the
  current directory); inside `run` it is passed exactly one table and a per-out-dir
  work directory. `MUMDIA_SIDECAR_DIR` overrides both (docs/13).
- `run-experiment` (`main.rs:660`, `run_experiment.rs:267`) runs the per-file
  chain over N runs. An ungrouped experiment runs it in three phases: every run is
  converted, then ONE seed library and fragment index (`search_seed::SeedLibrary`,
  the m/z-only library at the seed tolerance) is loaded and every run is seeded
  against it, then the library is dropped and each run continues from its seed
  (RT adaptation, rt-im-train, extract, features, compete, under the same
  `experiment.rt_library_scope` and `parallel_runs` rules as before). Every run's
  seed searched the same base library at the same tolerance, so each used to load
  and index the same arrays again; the outputs are unchanged, only the order in
  which stages of different runs execute. One consequence of that order: a run whose
  conversion fails stops the experiment before any run is seeded, so the earlier
  runs' directories hold only `spectra/`. The smoke test checks both this and that
  `parallel_runs = 2` and `parallel_runs = "auto"` (per-run thread pools sized from
  the thread budget, `sched::RunConcurrency`) write the same parquet and TSV bytes as
  the sequential experiment. A grouped run keeps its own chain. It
  then rescores all competed tables in one pass
  (`run_experiment.rs:428`), then splits the scored table by `source` for per-run
  quant (`run_experiment.rs:474-477`), cross-run LFQ, and then the
  experiment-wide report (`report::run_experiment`): one `peptides.tsv`, one
  `precursors.tsv` and one `proteins.tsv` at the experiment root, selected on the
  experiment-wide q columns with one quantity column per run. It writes no per-run TSVs; take
  per-run counts from the per-run split `scored.parquet` on `run_psm_q`.
  `mumdia report --experiment-dir` rewrites the three from the experiment
  manifest.
- `doctor` (`main.rs:313`) probes three interpreters and prints `[ ok ]` /
  `[FAIL]` / `[skip]` per line, exiting nonzero if any fail: `rescore.python`
  (packages depend on the classifier: `torch,numpy,pandas,pyarrow` for `nn_torch`,
  else `mokapot,sklearn,numpy,pandas,pyarrow`), `predict_frag.deeplc_python`
  (`deeplc,numpy,pandas`), and `predict_frag.ms2pip_python`
  (`ms2pip,numpy,pandas`).

## How it works

### The pipeline as a graph

```
                          FASTA mode                          library-input mode
                       (--fasta present)                 (--lib-precursors + --lib-fragments)
                              |                                        |
                  digest  peptides.parquet                            |
                              |                                        |
             peptidoforms  peptidoforms.parquet                       |
                              |                                        |
        predict-frag  fragment_library_precursors.parquet   (supplied directly, digest/
                      fragment_library_fragments.parquet      peptidoforms/predict-frag skipped)
                              \________________________________________/
                                               |
                                       lib_p (precursors)
                                       lib_f (fragments)
                                               |
   --mzml ---> convert ---> spectra_ms1.parquet, spectra_ms2.parquet,
                            isolation_windows.parquet, ms2_to_ms1.parquet
                                               |
        spectra_ms2 + lib_p + lib_f --> search-seed --> seed_psms.parquet
                                                        seed_psms.parquet.masscal.json
                                               |
        [optional] lib_p + seed --> deeplc_finetune --> fragment_library_precursors_ft.parquet
                                    (new table with updated predicted_irt; lib_p := *_ft)
                                               |
        seed + lib_p --> rt-im-train --> run_windows.parquet, cal.json
                                               |
   spectra_ms2 + lib_p + lib_f + run_windows + spectra_ms1 + masscal
                        --> extract --> psms_extracted.parquet, chromatograms.parquet
                                        [<psms>.peaks.parquet if retain_top_peaks>1]
                                               |
        psms_extracted + chromatograms + seed --> features --> features.parquet,
                                                               features.parquet.schema.json, run.pin
                                               |
        features --> compete --> psms_competed.parquet (+ .schema.json)
                                               |
        psms_competed --> rescore --> psms_scored.parquet
                                               |
        [optional] psms_scored + spectra_ms2 + masscal + psms_extracted
                        --> localise --> localisation.parquet   (localise.enabled;
                                         docs/36, reporting only)
                                               |
        [optional] lib_p + psms_extracted + competed + scored --> audit --> candidate_audit.parquet
                                               |
        psms_scored + chromatograms --> quant --> peptide_quant.parquet,
                                                  protein_group_quant.parquet, fragment_quant.parquet
                                               |
        psms_scored + quant --> report --> peptides.tsv, precursors.tsv, proteins.tsv
                                           [+ sites.tsv and three peptides.tsv columns
                                            when localise ran]
                                               |
                              selected primary Parquets recorded --> manifest.json
```

### The two library sources and how run.rs branches

The spectral library is the experiment-level, run-independent artifact pair
`(lib_p, lib_f)`. The orchestrator produces it in one of two ways, decided by a
`match` on `(p.lib_precursors, p.lib_fragments)` at `run.rs:98`:

- Library-input mode (`(Some(lp), Some(lf))`, `run.rs:99`): the supplied library
  is consumed directly. `digest`, `peptidoforms`, and `predict-frag` are skipped
  and the FASTA is never read. The orchestrator only reads the two Parquet files
  to record their row counts in the manifest, then uses their paths downstream
  (`run.rs:107-125`). This is the highest-sensitivity path, used with an imported
  DIA-NN speclib that already carries fragment intensities and iRT.

- FASTA-digest mode (the `_ =>` arm, `run.rs:127`): the library is built from the
  FASTA. `digest::run` writes `peptides.parquet` (`run.rs:132`),
  `peptidoforms::run` writes `peptidoforms.parquet` (`run.rs:149`), and
  `predict_frag::run` writes both library Parquet files (`run.rs:166`). The
  returned `(lib_p, lib_f)` paths feed the rest of the chain. This path has zero
  external runtime dependencies (native predictors). The branch is
  `stages::library_build::build`, shared with `run-experiment` and `build-library`, which
  also restores the library from `predict_frag.library_cache` (docs/06).

`preflight` (`run.rs:38`) validates the mode before any compute: exactly one of
the two source configurations must be present, and every required input path must
exist (`run.rs:42-61`). It also checks sidecar prerequisites: `finetune_deeplc`
requires `predict_frag.deeplc_python`; Mokapot and NnTorch require
`rescore.python`; entrapment requires `rescore.entrapment_marker`. `Config::validate`
rejects the same rescorer omissions at load time. `mumdia doctor` additionally
checks that the configured interpreters can import the required packages.

### The per-run chain

After the library is resolved, the orchestrator runs the per-run stages in order,
recording each output in the manifest with `record_artifact` (`run.rs:85-509`):

1. `convert::run` (`run.rs:196`) reads the mzML through mzdata, centroids profile
   spectra, caps peaks, synthesizes a full-range window for AIF/all-ion scans,
   and writes the four spectra artifacts. It returns a `ConvertOutputs` struct of
   paths (`convert.rs:96`). `run` forwards its `max_spectra` and `top_peaks_ms2`
   but forces `top_peaks_ms1 = 0` (`run.rs:201`), so `run` never caps MS1 peaks;
   only the standalone `convert` command can (`--top-peaks-ms1`).

2. `search_seed::run` (`run.rs:219`) runs a native Sage-lite broad DIA search over
   `spectra_ms2` against the fragment index for calibration (not final ID). It
   writes `seed_psms.parquet` and the mass recalibration `masscal.json`. The seed
   is iRT-independent, so it is computed once here on the base library and reused.
   It borrows `extract.bucket_size` for the fragment-index bucketing
   (`run.rs:225`), not a `search_seed` field.

3. Optional DeepLC multitask fine-tune (`run.rs:242`, gated on
   `rt_im_train.finetune_deeplc`): `sidecar::run_deeplc_finetune` adapts the RT
   model to this run's confident seed PSMs and writes a new
   `fragment_library_precursors_ft.parquet` whose `predicted_irt` values are
   updated; the input library is not modified. It is driven by the `rt_im_train`
   fields `finetune_epochs`, `finetune_patience`, `q_train` (the confident-seed
   cutoff), and `finetune_batch` (`run.rs:259-262`; `finetune_batch = 0`
   auto-scales the batch to the seed size). The `lib_p` binding is then rebound to
   the fine-tuned file so rt-im-train and extract read it. `lib_f` is unchanged
   (fine-tune touches iRT only). This step is nondeterministic (no fixed
   torch/numpy seed).

4. `rt_im_train::run` (`run.rs:284`) maps the run-independent iRT onto this run's
   observed RT (LOESS or linear) and sets per-candidate RT windows from the
   residual percentile, writing `run_windows.parquet` and `cal.json`.

5. `extract::run` (`run.rs:303`) is the core stage: a peak-major cascade over the
   inverted fragment index. It reads `spectra_ms2`, both library files,
   `run_windows`, `spectra_ms1` (for MS1 isotope XICs), and the `masscal.json`; it
   writes `psms_extracted.parquet` and `chromatograms.parquet`. `run` passes
   `restrict_candidates: None` (no allowlist).

6. `features::run` (`run.rs:335`) computes the config-selected feature vector plus
   `prelim_score` per PSM and emits `features.parquet`, its schema sidecar, and
   `run.pin`. It also reads `seed` for search-engine corroboration features.

7. `compete::run` (`run.rs:354`) keeps the best candidate per competition group
   before FDR counting, writing `psms_competed.parquet` and carrying the feature
   schema forward.

8. `rescore::run` (`run.rs:370`) does semi-supervised rescoring and native
   target-decoy q-values at multiple contexts, writing `psms_scored.parquet`. In
   `run` it is passed a single competed table (`std::slice::from_ref(&competed)`), so this is
   single-run rescoring; the standalone `rescore` command accepts several tables
   for experiment-wide scoring.

9. Optional `audit::run` (`run.rs:405`, gated on `extract.emit_candidate_audit`)
   reconstructs the per-candidate identification-loss ladder into
   `candidate_audit.parquet`. It is a cheap join over the artifact chain and runs
   no extraction. Inside `run` it gates on the report's `quant.q_threshold`, with
   `run_id = out_dir` and an empty `entrapment_substr`; the standalone `audit` command
   exposes all three as flags.

10. `quant::run` (`run.rs:422`) integrates fragment chromatograms and rolls up to
    protein groups, writing `peptide_quant`, `protein_group_quant`, and
    `fragment_quant`.

11. `report::run` writes `peptides.tsv`, `precursors.tsv` and `proteins.tsv` from the scored table
    plus quant, thresholded at `quant.q_threshold`. `run` reads the rescore
    artifact report and uses its actual classifier in stdout and the manifest;
    `psms_scored.parquet.report.json` remains the authoritative record.

### The manifest

`Manifest` (`manifest.rs:53`) has 13 fields: `mumdia_version`, `git_sha`, `commit_date`,
`cli_args`, `config_json` (the fully-resolved canonical config), `config_hash` (its
blake3 hash), `inputs` (path, size, hash of each input file), `model_identities` (a
`BTreeMap<String, String>`), `artifacts` (a `BTreeMap<String, ArtifactRecord>`),
`retention` (output tier policy), `rt_calibration_missing`, `protein_annotations_missing`,
and `tdf_min_points_auto`. Selected primary
with the canonical config JSON and hash (`run.rs:89,93`). Selected primary
Parquet outputs are recorded by `record_artifact` (`mumdia-io`), which builds an
`ArtifactRecord`
(`manifest.rs:10`) with nine fields: `logical_name`, `path`, `format`,
`schema_name`, `schema_version`, `rows`, `content_hash`, `producing_stage`, and
`config_hash`. `Manifest::record` (`manifest.rs:44`) keys artifacts by
`logical_name`, so re-recording the same logical name overwrites and the map is
sorted, not insertion-ordered. The `producing_stage` is the stage name
(`digest`, `convert`, ...); in library-input mode the two library records carry
the synthetic stage `"library-input"` (`run.rs:114,122`). Four `model_identities`
keys are recorded: `rt_predictor`, `fragment_predictor`, `rescorer`, and
`feature_schema_id`. The rescorer identity comes from the rescore report, and the
fine-tuned precursor table is recorded when it is the table actually consumed
downstream. Calibration JSON, PIN/schema companions, report TSVs, and some
optional diagnostic sidecars are not manifest artifacts. The manifest is written last to
`<out_dir>/manifest.json` (`run.rs:501`) with `mumdia_io::json::write_json`. A run
without a retention-time calibration (`calibration_status` `insufficient_anchors_unbounded` or
`fallback_fixed` in its `cal.json`) adds `rt_calibration_missing`, a list of
`RtCalibrationGap` records (`run`, `pass`, `calibration_status`, `n_train`, `cal_json`); the
field is skipped when empty, so a calibrated run's manifest is unchanged
(`stages/rt_health.rs`). `run-experiment` writes the same list, per pass, in the `experiment`
block of `experiment_manifest.json`. The
manifest is provenance recorded, not required: because inputs are
path-addressable, no stage depends on it to run (docs/18 B1).

### Current best workflow

The recommended library workflow is `configs/examples/diann-library.json`. Its
contents and the history behind it are in docs/18, "Current best workflow"; the
command and acceptance gates are in docs/20.

## Key types and functions

| Name | file:line | What it does |
|---|---|---|
| `Cmd` (enum) | `main.rs:20` | One clap subcommand per stage; `Run` at `main.rs:199`. |
| `main` | `main.rs:386` | Parses the CLI, loads config, dispatches to the stage `run`. |
| `load_config` | `main.rs:376` | Reads a config JSON or returns `Config::default()`. |
| `doctor` | `main.rs:313` | Probes configured sidecar interpreters for required packages. |
| `RunParams` | `run.rs:18` | The orchestrator's inputs (config, fasta, mzml, out_dir, lib paths, caps). |
| `preflight` | `run.rs:38` | Validates mode, input existence, and sidecar prerequisites before compute. |
| `stages::run::run` | `run.rs:85` | The orchestrator: library branch, per-run chain, manifest write. |
| `Manifest` / `ArtifactRecord` | `manifest.rs:22` / `manifest.rs:10` | Provenance record for a chained run. |
| `artifact` module | `schema.rs:6` | Frozen `(logical name, schema version)` constants. |
| `Config::apply_profile` | `config.rs` | Applies the `dia` preset (Extended features, `apex_count_window = 0` `"auto"`, RT prior 120 s). |
| `Config::canonical_json` | `config.rs:1116` | Canonical JSON for hashing into the manifest. |
| `NormalizeMethod::from_token` | `config.rs:754` | Parses `--normalize` for `quant-lfq` (`median_ratio`/`median`/`none`). |
| `Manifest::record` | `manifest.rs:44` | Inserts an `ArtifactRecord` keyed by `logical_name` (overwrites, sorted map). |
| `Col` (enum) | `table.rs:23` | Typed column for writing Parquet; `LargeListF32` for chromatograms. |
| `Table::read` + typed getters | `table.rs:204` | Reads a Parquet artifact and extracts typed columns. |

## Configuration

The orchestrator reads a single typed `Config` (`config.rs:973`) with per-stage
sections. Every field has `#[serde(default)]` and the struct uses
`deny_unknown_fields`, so a partial JSON overrides only named fields and an
unknown key is a hard error. `--profile dia` is applied on top of the loaded
config (`main.rs:607`) before `run`. The fields this overview area touches:

| Field | Default | Effect |
|---|---|---|
| `rng_seed` | `0` | Seeds decoy generation and rescorer folds (determinism). |
| `digest.decoy.strategy` | `reverse` | Decoy scheme; `diann_shift` and `none` are rejected/no-op. |
| `peptidoforms.charge_min` / `charge_max` | `2` / `3` | Precursor charge range enumerated in FASTA mode. |
| `predict_frag.rt_predictor` | `native` | `native` or `deeplc` iRT source (recorded in manifest). |
| `predict_frag.predictor` | `native` | `native`, `ms2pip`, or `peptdeep` fragment intensities. |
| `predict_frag.deeplc_python` | `None` | Interpreter for DeepLC; required if `finetune_deeplc`; probed by `doctor`. |
| `predict_frag.ms2pip_python` | `None` | Interpreter for MS2PIP; probed by `doctor` (`main.rs:332`). |
| `predict_frag.sidecar_script_dir` | `"scripts"` | Where sidecar workers are resolved from. |
| `search_seed.top_n_peaks` | `300` | Seed-only, non-destructive peak cap; keep the default. Not the conversion cap `--top-peaks-ms2` (docs/04). |
| `extract.bucket_size` | (see `ExtractConfig`) | Fragment-index bucket width; `search-seed` reads it too (`main.rs:473`). |
| `rt_im_train.calibration_method` | `loess` | RT calibration; `none` is rejected by validation. |
| `rt_im_train.q_train` | (see `RtImTrainConfig`) | Confident-seed q cutoff for the DeepLC fine-tune. |
| `rt_im_train.finetune_deeplc` | `false` | Enables the per-run DeepLC fine-tune of iRT. |
| `rt_im_train.finetune_epochs` / `finetune_patience` | (see config) | DeepLC fine-tune schedule (`run.rs:259-260`). |
| `rt_im_train.finetune_batch` | `0` | `0` auto-scales the fine-tune batch to seed size. |
| `extract.gate_min_score` | `0.6` | Gate threshold of `extract.gate_mode`, default `window_mean` since 2026-10-08 (apex +-2 summed agreement minus an RT term). Under the previous `apex_pearson` gate the default was 0.2 (docs/18, "the gate optimum moved"). |
| `extract.gate_mode` | `window_mean` | Which spectral score the gate thresholds (`GateMode`). |
| `extract.retain_top_peaks` | `1` | `>1` writes the `<psms>.peaks.parquet` sidecar (not yet scored). |
| `extract.emit_candidate_audit` | `false` | Emits `candidate_audit.parquet` in `run`. |
| `extract.emit_gate_diagnostics` | `false` | Adds the four `gate_*` columns to `psms_extracted`. |
| `features.set` | `minimal` | `minimal` (14) / `rich` (44) / `extended` (426 with the default window families; derivation in docs/10 and the `feature_sets_sized` test); `dia` profile sets extended. |
| `compete.mode` | `winner_take_all` | Within-group competition resolution (`CompetitionMode`). |
| `rescore.classifier` | `native_tda` | Rescorer; `nn_torch` is the best lever, needs `rescore.python`. |
| `rescore.python` | `None` | Interpreter for mokapot / nn_torch / entrapment sidecars. |
| `mbr.strategy` | `second_pass` | Match-between-runs under `run-experiment`: `second_pass` or `none` (`rt_transfer` was removed in 0.15.0). |
| `quant.q_threshold` | `0.01` (`QuantConfig`) | q-value threshold for the human-readable report. |

The config surface was recently pruned of dead or unwired fields (see
`docs/02_config_and_data_model.md`): `threads`, `extract.{k_select, max_fragment_charge,
scan_scale, scan_window_mode}` + `ScanWindowMode`, `digest.decoy.{ratio, source}`
+ `DecoySource`, `search_seed.precursor_tol_ppm`, `rt_im_train.tolerance_regime`
+ `ToleranceRegime`, `FeatureSet::Custom`, `MatcherKind::Naive`, and
`CompetitionMode::from_token` were removed. Do not reintroduce them. Kept
deliberately as documented hooks: `DecoyStrategy::DiannShift` (deferred,
license-checked; rejected by validation), `CalibrationMethod::None` (rejected by
validation with a clear message), and the `mbr` section, which `run-experiment`
reads for its second pass and which is not part of the single-run chain.

## Invariants, determinism, gotchas

- Determinism is required (docs/18 B2, the determinism contract): seed the RNG,
  keep numeric summation order fixed. A HashMap f32 sum shifting the apex once broke
  reproducibility; use ordered maps or sorted iteration where floats are summed.
  The DeepLC fine-tune is the one deliberate exception (nondeterministic; no fixed
  torch seed), so a `run` with `finetune_deeplc = true` is not bit-reproducible.
- The library carries two separate row-order preconditions and the fragment
  index build checks both, hard-erroring on either: `candidate_id` must be the
  contiguous, row-aligned range `0..ncand` (`index.rs:112-125`), and precursor
  rows must be ascending by `precursor_mz` (`index.rs:215-231`). An imported
  library must be re-indexed by the decoy-builder scripts (for example
  `make_reverse_decoys.py`) to satisfy them. Fragment rows need valid
  `candidate_id`s but no particular order. docs/03 lists the remaining
  constraints on Parquet written outside `mumdia-io`, including the SNAPPY and
  arrow `utf8` requirements.
- q-value columns in `psms_scored` are independent per level, not a rollup
  (docs/18 A5): `q_value` (== `experiment_psm_q`), `run_psm_q` (per source),
  `precursor_q` (peptidoform+charge), `peptide_q_value` (stripped sequence),
  `pg_q_value`. Coarser grouping pools evidence, so peptide counts can exceed
  precursor counts. Report at the correct context: `precursor_q` for a precursor
  matrix, `run_psm_q` for cross-run library-mode quant. Do not threshold PSM q
  then deduplicate.
- Every default-off knob keeps the production chain byte-identical when unset;
  `retain_top_peaks=1`, `emit_candidate_audit=false`, `emit_gate_diagnostics=false`,
  and the other sensitivity-program toggles all default to the legacy path.
- The extraction gate is a training-pool and null-curation lever, not feature
  work (docs/18 A2). Loosening it floods the pool with decoy-enriched junk that
  corrupts a linear rescorer; a nonlinear rescorer absorbs it. The gate optimum
  therefore inverts by rescorer.
- The selected apex is the strongest peak only ~48-52% of the time (docs/18 A6);
  `extract.promote_top_peaks > 1` promotes top-K alternative peaks through
  features, compete, and rescore (`peak_rank` / `selected_peak_rank`), while
  `retain_top_peaks > 1` still writes an unscored `<psms>.peaks.parquet` sidecar
  when needed (default 1 keeps legacy behaviour byte-identical).

## How to extend / modify

- To add a stage: implement it as `stages/<name>.rs` with a `run(Params)` that
  reads path-addressable inputs and writes Parquet through the `Col`/`Table`
  layer plus an `<artifact>.report.json`; add a `(logical name, version)` to
  `schema.rs`; add a `Cmd` arm in `main.rs`; and thread it into `run.rs` with a
  `record_artifact` call. Keep the stage runnable standalone.
- To add an artifact column: add the `Col::` in the writing stage, update the
  reading stage's typed getter, and bump the schema version in `schema.rs` if the
  change is not backward-compatible (`PSMS_SCORED` is already at version 4).
- To add a tuning profile: extend the `match` in `Config::apply_profile`
  (`config.rs:1107`); it should only set existing typed config fields, never add
  plumbing.
- To add a library source: extend the `match` on `(lib_precursors,
  lib_fragments)` in `run.rs:98` and the corresponding `preflight` branch
  (`run.rs:43`). The rest of the chain consumes `(lib_p, lib_f)` unchanged.
- To wire a new sidecar: follow the positional-CLI file contract
  (`sidecar::resolve_script` + a worker in `scripts/`), gate it behind a config
  field, and check its prerequisites in `preflight` and `doctor`.
- For ion mobility / 4D (diaPASEF) see docs/35_diapasef.md (IM columns are null on 3D
  runs).
