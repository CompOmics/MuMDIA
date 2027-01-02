# quant, quant-lfq, align, mbr, report, audit

> Part of the MuMDIA developer documentation (see docs/README.md).

## Purpose

This document covers the five live "tail" subcommands of the pipeline (`quant`,
`quant-lfq`, `quant-normalise`, `report`, and `audit`, plus the removed `align` and
`mbr` notes) that run after `rescore` has produced `psms_scored.parquet`.

- **quant** (Stage G, `mumdia quant`): integrate per-fragment chromatograms over the
  elution peak, sum the top-N fragments into a per-peptidoform quantity, and roll up
  to protein groups. Single-run.
- **quant-lfq** (Stage G, `mumdia quant-lfq`): combine several per-run quant tables
  into a protein-by-run abundance matrix by MaxLFQ (peptide-level) or directLFQ
  (ion/fragment-level), with optional cross-run median-ratio normalization.
- **quant-normalise** (`mumdia quant-normalise`, and `run-experiment` under
  `quant.normalisation = "stable_set"`, the default since 2026-11-07): cross-run normalisation of the per-run
  precursor quantities by retention-time-binned medians of a stable set of ions, written
  to separate tables.
- **align** (Stage D2, `mumdia align`): removed in 0.15.0. It wrote a cross-run RT map
  (`alignment.parquet`) that no stage read; the second pass builds its own map.
- **mbr** (Stage D3, `mumdia mbr`): removed in 0.15.0. It ran the rescuable-tier
  transfer worker; the second pass of `run-experiment` replaces it (see "Second pass").
- **report** (`mumdia report`): emit human-readable `peptides.tsv`, `precursors.tsv`
  and `proteins.tsv` from the scored PSM table, joined to quant. Invoked by the
  single-run `run` chain, by `run-experiment` (one experiment-wide set at the
  experiment root) and by the CLI subcommand.
- **audit** (`mumdia audit`): reconstruct, per candidate, the pipeline stage flags and
  the earliest rejection reason across the artifact chain, without re-running compute.

## Files

| path | role |
|---|---|
| `rust/mumdia/crates/mumdia/src/stages/quant.rs` | `quant` stage, its chromatogram reader and the cross-run fit (`fit_cross_run`) |
| `rust/mumdia/crates/mumdia/src/stages/quant_norm.rs` | cross-run normalisation (`quant-normalise`, `quant.normalisation`, default `stable_set`) |
| `rust/mumdia/crates/mumdia/src/quant_lfq.rs` | MaxLFQ/directLFQ ratio-alignment core (`lfq_profile`) and the `quant-lfq` combine with its size factors (`run_lfq_combine_grouped`) |
| `rust/mumdia/crates/mumdia/src/stages/report.rs` | `peptides.tsv` + `precursors.tsv` + `proteins.tsv` writer |
| `rust/mumdia/crates/mumdia/src/stages/audit.rs` | candidate identification-loss ladder |
| `rust/mumdia/crates/mumdia-core/src/rejection.rs` | `RejectionReason` enum + ladder ordering |
| `rust/mumdia/crates/mumdia-core/src/config.rs` | `QuantConfig`, `MbrConfig`, `RtImTrainConfig`, and the strategy enums |
| `rust/mumdia/crates/mumdia/src/main.rs` | CLI definitions + handlers for `quant`, `quant-lfq`, `quant-normalise`, `report`, and `audit` |

## Inputs and outputs

### quant
Consumes `psms_scored.parquet` (from `rescore`) and `chromatograms.parquet` (from
`extract`). Produces two mandatory artifacts and two optional ones.

`peptide_quant.parquet` (schema `PEPTIDE_QUANT` v2):

| column | type | meaning |
|---|---|---|
| `candidate_id` | u32 | library candidate id |
| `base_peptide_id` | u32 | stripped/base-peptide key used to deduplicate protein rollup |
| `peptidoform` | str | ProForma peptidoform |
| `charge` | i32 | precursor charge |
| `protein_group` | str | protein-group key |
| `quantity` | nullable f64 | sum of the top-N positive finite fragment areas; null when not quantifiable |
| `quant_status` | str | `quantified` or the explicit reason quantity is missing |
| `n_fragments_used` | i32 | number of positive finite fragments actually summed |
| `integration_apex_rt` | nullable f64 | apex actually used for integration |
| `integration_lo_rt` / `integration_hi_rt` | nullable f64 | integration bounds actually applied |
| `first_pass_id` | bool | v3 only (`PEPTIDE_QUANT_V3`): the row's precursor had a first-pass identification in this run (`run-experiment`, second pass, `mbr.first_pass_flag`) |
| `q1_quant` | str | v4 only (`PEPTIDE_QUANT_V4`, `quant.q1_fragments`): `belonging`, `fallback`, `uncollapsed` or `no_traces` (see [Quantification from the fragments that belong](#quantification-from-the-fragments-that-belong-quantq1_fragments-zt-scan-dia)) |

Without `mbr.first_pass_flag`, or without a second pass, the table is v2 and has no
`first_pass_id`, byte for byte. Under `quant.q1_fragments` it is v4 (v2 or v3 plus
`q1_quant`).

`protein_group_quant.parquet` (schema `PROTEIN_GROUP_QUANT` v2):
`protein_group` (str), nullable `quantity` (f64), `quant_status` (str), and
`n_peptides` (i32, number of unique positive base peptides before Top-N
truncation). Charge/modification siblings contribute only their maximum
single-run quantity to the base-peptide representative.

`fragment_quant.parquet` (optional, `--out-fragment`; `quant.rs:558`): one row per
fragment area, `candidate_id`, `peptidoform`, `charge`, `protein_group`,
`fragment_name` (str), `quantity` (f64). Only positive finite fragment areas are
emitted. This is the input for ion-level directLFQ. Under the cross-run export
(`--export-cross-run`, or the first pass of the cross-run step) the table is v5: the
zero-area fragments are kept and eight Float64 columns follow (`apex_corr`,
`flank_mean`, `flank_mean_h3` to `flank_mean_h7`, `peak_hwhm`; see
[Cross-run fragment selection and background](#cross-run-fragment-selection-and-background)
and docs/15_data_dictionary.md). Under a pattern rule (`fragment_selection =
pattern_fit` or `pattern_profile`) the export is v6, v5 plus `pattern_area`, `observed` and
`window_rt` (see [Profile-centred window and pattern fit](#profile-centred-window-and-pattern-fit)).
Every other quant writes v1.

`quant_fragments.parquet` (optional, `quant.fragment_detail` under `run` and
`run-experiment`, or `--out-quant-fragments`; schema `QUANT_FRAGMENTS` v2): which fragments
made each quantity. One row per fragment of every candidate the quant reached:
`candidate_id`, `fragment_name`, `area` (after any baseline and envelope, 0 kept),
`apex_intensity` (v2, nullable), `selected`, `weight`, `rank`, `background` and `rule`;
docs/15_data_dictionary.md has the
column contract. The selected areas times their weights add up to `quantity` under the top-N
rules (in `rank` order, bit for bit) and under `cross_run` (in table order); under the pattern
rules `selected` names the fitted fragments and `weight` is NaN, because the quantity is a
fit. `run-experiment` writes it from the final quant of each run, after the cross-run step and
on the second pass's chromatograms, so it describes `peptide_quant`; the cross-run step's
pass-1 `fragment_quant` describes an intermediate quantity and is not a substitute. Off by
default: with the key off quant computes none of it and every artifact, report and manifest
keeps its bytes. The desktop application turns it on for its viewer.

`<peak_bounds>.parquet` (optional diagnostic, `--out-peak-bounds`, only when
`bound_peak` is on; `quant.rs:419`): `candidate_id`, `lo_rt`, `hi_rt`, `width_s`
(all f64). Not part of the quant contract; it is a view of the integration windows.
A row is emitted only for a candidate whose chosen `(lo_rt, hi_rt)` are both finite
(`quant.rs:399`), so unbounded/degenerate windows are absent.

`peptide_quant`, `protein_group_quant`, and an emitted `fragment_quant` or
`quant_fragments` receive a sidecar `<artifact>.report.json`; the peak-bounds diagnostic
does not. Recorded
params include the q filter, integration settings, config hash, and exact scored
and chromatogram inputs. Stats distinguish row counts from quantified and
nonquantifiable rows.

### quant-lfq
Consumes N per-run tables (peptide_quant for maxlfq, fragment_quant for directlfq).
Produces a long-form matrix (`quant.rs:720`): `protein_group` (str), `run` (i32,
0-based input index), `quantity` (f64), `n_features` (i32). `n_features` is the
count of feature keys for that protein group, constant across its rows (`quant.rs:717`),
not the per-run non-missing count. One row per `(protein_group, run)` is written for
every run, including runs where the protein's profile is 0. Two sibling matrices are
also written next to `<out>`: `<out>.peptide.parquet` (rolled up by stripped base
sequence) and `<out>.precursor.parquet` (by peptidoform + charge), each with columns
`group` (str), `charge` (i32; -1 for peptide level), `run`, `quantity`, `n_features`,
from the same normalized feature matrix and LFQ engine. The protein output is
unchanged. A row whose peptidoform or protein group starts with `DECOY_` is no feature
(`quant` writes none; a table from elsewhere may), and a peptidoform holding a `|`, the
separator of the feature key, is refused. Unlike `quant`,
`run_lfq_combine_grouped` writes no `<out>.report.json`: it calls `write_table` and
logs, with no `ArtifactReport` (`quant.rs:720`). `--quantity-column` names the input
intensity column (`quantity` by default; `quantity_normalised` for the tables below).
`--condition`, once per input in input order, estimates the size factors within each
condition's inputs (the `condition` scope below), and `--size-factors-out` writes them as the
`lfq_size_factors.tsv` table `run-experiment` writes, with the input index as `run`.

### quant-normalise (and `run-experiment` with `quant.normalisation` on)
Consumes one `peptide_quant.parquet` per run, in run order. Produces one
`peptide_quant_normalised.parquet` per run (schema `peptide_quant_normalised` v2),
row-aligned with its input: `peptidoform`, `charge`, `protein_group`, `quantity` (the
raw value), `quantity_normalised`, `normalisation_log2_shift` (f64; `quantity /
quantity_normalised = 2^shift`), `quant_status`, `n_fragments_used`,
`integration_apex_rt`, then the keys of the input that v1 left out, each when the input has
it: `candidate_id` and `base_peptide_id` (u32), `first_pass_id` (bool) and `q1_quant` (str),
so a normalised row joins back to the scored table by key and not by its position. An input
without any of the four is written as v1, with the nine columns alone. A row without a
positive finite quantity keeps its value in both
quantity columns. It also writes the shifts table (schema `quant_normalisation` v1):
`run`, `bin` (-1 for the run's global shift), `rt_lo`, `rt_hi`, `rt_center` (null on the
global row), `n_ions`, `n_estimation`, `log2_median` (the bin's median deviation before
smoothing; the global shift on the global row), `log2_shift`.
Every table has a `<artifact>.report.json`. In `run-experiment` the tables are
`<run>/peptide_quant_normalised.parquet` and `quant_normalisation.parquet` at the
experiment root, and the manifest records both and a `cross_run_normalisation` block.

### Run names (`run-experiment`)
`<run>` in this document is the run's name: its subdirectory of the experiment, the label of
its artifacts in the manifest (`scored[<run>]`, ...) and the suffix of its report columns
(`quantity_<run>`, `lfq_<run>`). `--run-names` sets them, one per `--mzml` in the same order.
Without it they are derived from the inputs (`default_run_names` in
`stages/run_experiment.rs`, `experiment.run_naming = "input"`, the default since 0.10): the
file name of the input as given, so a vendor file rather than the mzML converted from it,
without up to three known extensions (`.gz`, `.mzML`, `.mzXML`, `.raw`, `.d`, `.wiff`,
`.wiff2`, `.mgf`, without regard to case); ASCII letters and digits, `-`, `_` and `.` are kept
and any other run of characters, whitespace, brackets and non-ASCII letters included, becomes
one `_` (`Données.raw` is `Donn_es`, `A01vs2µl.raw` is `A01vs2_l`), because a run name is also
a column name of the TSV reports; leading and
trailing `.` and `_` go; a Windows device name gets a `_` after its first segment; a name over
64 characters is cut to 55 and given `_` plus the 32-bit FNV-1a hash of the whole name in 8 hex
characters; a name the experiment root uses itself (`first_pass`, `second_pass`,
`sidecar_work`, `library`, `rt_bootstrap`, `g<N>`) gets `_run`; nothing left is `r<i>`; and an
input whose name an earlier input already has, without regard to case, gets the first free
`_2`, `_3`, ... in input order. So `A0_1EX8741FD.raw` is `A0_1EX8741FD`,
`My Sample (rep 1).mzML.gz` is `My_Sample_rep_1`, and `A/run1.raw`, `B/run1.raw` are `run1`,
`run1_2`. `ci/run_name_cases.json` is the table both the engine and the desktop application
are tested against. The manifest records the mapping under `experiment.run_inputs` (docs/15).
`experiment.run_naming = "index"` gives `r0..rN-1`, the layout before 0.10, with every
artifact byte-identical to it; the key is not part of the configuration hash. An explicit
`--run-names` entry must be a portable directory name, distinct from the others without
regard to case, ASCII only, without `[` or `]`, and not one of the reserved names. Other ASCII
characters a directory name may hold (a space, `+`, `(`) stay allowed there: an explicit name
is the user's choice and was accepted before, while a non-ASCII one never was produced by the
derivation and is refused so that the two kinds of name cannot disagree on a report column. Every reader in the
engine (`report --experiment-dir`, `localise --experiment-dir`, `output.retain`) takes the
names from `experiment.runs`, so an experiment written under either naming reads the same.

### second pass (`run-experiment`, `mbr.strategy = second_pass`)
Of what follows, a finished directory keeps `second_pass/` under the default retention tier
(`output.retain = evidence`). `first_pass/scored_combined.parquet` (its report stays) and,
when the second pass applied, the first pass's per-run evidence tables in `<run>/` are
removed; `--retain all` keeps them (docs/01, "Output retention").

Writes, under the experiment directory: `first_pass/scored_combined.parquet` (the pooled
first pass, schema `psms_scored`, with its `.report.json`); `second_pass/library/` holding
`lib_precursors.parquet` and `lib_fragments.parquet` (library schemas, ids contiguous from
0, rows in the first library's order with `predicted_irt` replaced by the consensus),
`entries.parquet` (`candidate_id` of the first library's rows kept), under
`quant.pattern_source = predicted` (the default) or `blend` `lib_fragments_predicted.parquet` ([Pattern
source](#pattern-source-quantpattern_source)) and
`empirical_library.json` (`entries`, `targets`, `decoys`, `fragment_rows`,
`reference_source`, `runs_aligned`, `runs_unaligned`, `entries_from_winner`,
`entries_without_decoy`, `median_observations`, `q`, and on an experiment with ion
mobility `im` and `diagnostics`, docs/15); and `second_pass/<run>/` with the
run's `seed_psms`, `run_windows`, `cal.json`, `psms_extracted`, `chromatograms`,
`features` and `psms_competed` on the empirical library. The experiment's
`scored_combined.parquet` is the second pass's, and its `candidate_id` refers to the
empirical library. `experiment_manifest.json` records `experiment.second_pass` (the first
pass's scored table, the library summary, the per-run directories) and the first-pass
table and the library as artifacts.

### report
Consumes `psms_scored.parquet` and optionally the quant tables (`peptide_quant`,
`protein_group_quant`, and when `localise` ran, `localisation.parquet` -> `sites.tsv`).
The CLI takes `--out-dir` and derives `<out-dir>/peptides.tsv`, `<out-dir>/precursors.tsv`,
`<out-dir>/proteins.tsv` (and `sites.tsv` when `localisation` is present); `run` passes the run out-dir and
`q_threshold = quant.q_threshold` (`run.rs:484-491`). `peptides.tsv` header
(`report.rs:95`): `precursor`, `stripped_sequence`, `charge`, `protein`,
`q_value`, `score`, `quantity`, `is_transferred`, `transfer_q`. `proteins.tsv` header
(`report.rs:134`): `protein_group`, `q_value`, `quantity`, `is_transferred`,
`transfer_q`. The last two exported the acceptance basis of the rescuable-tier transfer,
removed in 0.15.0. They stay in the header, `false` and empty, and the report still reads
a scored table that an older engine wrote with transfers: such a row is written next to the
transfer q it was accepted at, and a tighter threshold does not revoke it (docs/29 #19). No Parquet or
`report.json` is written;
`report::run` returns `(n_precursors, n_protein_groups)`, and the `mumdia report`
handler prints a one-line summary (`main.rs:806`).

`report::run` is called by the `run` orchestrator and by `mumdia report
--psms-scored`. The experiment orchestrator calls `report::run_experiment` instead
(also reachable as `mumdia report --experiment-dir`): the same two files at the
experiment root, rows selected on the experiment-wide `peptide_q_value` /
`pg_q_value`, an `n_runs` column counting the runs whose own `run_psm_q` accepts
the precursor or group, and one quantity column per run (`quantity_<run>` from each
run's `peptide_quant.parquet`, `lfq_<run>` from `lfq_maxlfq.parquet`, empty for a run in
which the group has no feature, where the matrix holds 0). When every
run's `peptide_quant` is v3 (`mbr.first_pass_flag`), one `first_pass_<run>` column per run
follows the quantity columns: `true` or `false` from the run's `first_pass_id`, empty where
the run has no quant row for the precursor; otherwise there is no such column. No per-run
TSV is written, because the grouped q columns are assigned to each group's
experiment-wide winner only.

Both writers also write `precursors.tsv` beside the other two: one row per target
`(peptidoform, charge)` with `precursor_q` at or under the threshold (or transferred, the
same acceptance rule), best `precursor_q` first. It is the precursor-level counterpart of
`peptides.tsv`, which is selected on the base-peptide `peptide_q_value` and therefore holds
about one precursor per base peptide; under the default `compete.group_by =
peptidoform_charge` a peptide's further charge states and modforms are listed only here.
Header: `precursor`, `stripped_sequence`, `charge`, `precursor_mz` (theoretical
monoisotopic m/z from the shared mass model, five decimals, empty when the peptidoform does
not parse), `protein`, `protein_group`, `q_value` (= `precursor_q`), `peptide_q_value`,
`protein_group_q_value`, `score`, then `apex_rt` and `quantity` for a single run, or
`n_runs` (on `run_psm_q`), `quantity_<run>`, `normalised_<run>` (from
`lfq_maxlfq.parquet.precursor.parquet`, when it exists; empty where that matrix holds 0, its
value for a run without a quantity), `recipe_<run>` (`quantity_normalised` of each run's
`peptide_quant_normalised.parquet`, the value of the default quantification recipe, when the
cross-run normalisation ran) and `first_pass_<run>` (as in
`peptides.tsv`) for an experiment, and finally `is_transferred`, `transfer_q` and the
localisation columns when the `localise` stage ran. `peptide_q_value` and
`protein_group_q_value` are the q of the base peptide and protein group the row belongs to,
read from each group's winning row: the stored columns are 1.0 on every row but the
winner, so copying them would print 1.0 for every precursor that is not its peptide's best.
In the experiment table `precursor_q` is experiment-wide and written to one row per
precursor across all runs, so the table has one row per precursor. Under `compete.group_by
= base_peptide` the competition already deleted the siblings, `precursor_q` then counts base
peptides, and `precursors.tsv` has about as many rows as `peptides.tsv`. A scored table from
before `precursor_q` existed is reported without the file, with a warning.
`run-experiment` records the file and its row count in its manifest as
`experiment.report.precursors` and `experiment.report.n_precursor_rows`; the older
`experiment.report.n_precursors` keeps its meaning, the row count of `peptides.tsv`.

**Isobar columns** (`output.isobars`, default off; `stages/report/isobars.rs`). Two last
columns of `peptides.tsv` and `precursors.tsv` list the near-isobars a reported precursor has in
the searched library: target peptidoforms of the same charge, with a precursor m/z within
10 ppm, a predicted iRT within 5% of the library's 1st to 99th percentile range, and at least
70% of the row's bonds at the same prefix mass, which is where two peptides of one mass have the
same b and y fragments. That covers I/L, residues in another order, equal-mass residues (GG and
N), a modification on another residue, and a modification that equals a residue difference.
`n_isobars` counts them and `isobars` names up to ten, those that share most bonds first. Both are empty for
a row that is not in the library table. The 70% comes from the 12 library fragments of 3,000
listed precursors each of the ProteoBench Astral and AIF searches: pairs that share 50 to 70% of
their bonds keep a median of 5 to 7 fragments of their own, and the isobar is itself accepted
for 17 to 23% of them; from 70% on it is 0 to 4 fragments and 39 to 67%. At 70%, 2.0% of the accepted
precursors of both searches have a listed isobar. The columns say which other peptides the evidence
could belong to, not which of them is right, and not that the other one was observed. They are
written after the q-values and the classifier never sees them: the number of isobars describes
the library and not the signal, and a feature that differs between targets and decoys would
bias the error estimate. `mumdia report --isobar-library <library precursor table>` adds them to a
finished search.

Protein accessions, entry names and gene names come from the protein annotations
(docs/15, "protein_annotations"): each of the three files ends with `protein_ids`,
`protein_names` and `genes`, joined on the row's `protein` (on `protein_group` in
`proteins.tsv`), after every other column but the isobar columns. The `protein` and `protein_group` cells, the
grouping and every q value and quantity are the same with and without them, and the columns
are there either way: without annotations their cells are empty and the search warns, at the
start and at the report, and records `protein_annotations_missing` in its manifest (#299).
`run` and `run-experiment` take them from `--lib-annotations`, else from the library's own
`protein_ids` / `protein_names` / `genes` columns (what the importer writes), else from the
`protein_annotations.parquet` beside `--lib-precursors` (an older import; a FASTA search
writes its own), write them as a side table into the output directory and record it in the
manifest; `mumdia report` takes `--protein-annotations` (a side table or an annotated library
precursor table), else the experiment manifest's `experiment.protein_annotations`, else the
table in `--experiment-dir` or beside `--psms-scored`, and warns without one. So an experiment
from a library without annotations gains them by rewriting the report with an annotated
library, or an imported library's side table, given to `mumdia report --experiment-dir <dir>
--protein-annotations <path>`.

#### Long precursor export

Use `--long-tsv`, `--long-parquet` or both with `report --experiment-dir`. Each requested [long report](15_data_dictionary.md#long-precursor-report) contains one row per observed peptidoform ion per run. The existing wide `precursors.tsv` is always written separately.

| Options | Standard (21 columns) | With `--include-fragments` (26 columns) |
|---|---|---|
| `--long-tsv` | `precursors_long.tsv` | `precursors_long_fragments.tsv` |
| `--long-parquet` | `precursors_long.parquet` | `precursors_long_fragments.parquet` |

```sh
mumdia report --experiment-dir experiment/ --long-tsv
mumdia report --experiment-dir experiment/ --long-tsv --include-fragments
mumdia report --experiment-dir experiment/ --long-parquet --long-tsv --include-fragments
```

Both formats use the same columns and sort rows by peptidoform, charge and manifest run order. Use `--out-dir` to write elsewhere.

**Memory.** The rows go out in batches, but every observation is built and held first, because the sort that keeps one row per run and peptidoform ion needs all of them. Repeated strings (`protein`, `quant_status`, `rollup_method`, `fragment_name`) are interned and fragments live in one contiguous arena (24 bytes per fragment, no per-fragment heap allocation), so reckon on roughly 0.2 KB a row without fragments and about 0.4–0.5 KB a row with `--include-fragments` (~10 fragments/precursor): tens of megabytes for a handful of runs, around 0.5–0.6 GB for twelve runs of 100,000 precursors with fragments, and linear from there. Two transient peaks sit on top: the pooled scored table's columns are read in full before any row is built, and one run's whole fragment table is held while its rows are distributed. The sort key would allow streaming per peptidoform ion, which would remove the ceiling, but that is not what this writer does.

The experiment-wide precursor threshold or an accepted transfer admits the precursor. The long table includes the winner and run observations with a saved quant row, a passing `run_psm_q` or an accepted transfer. For repeated observations of the same key in one run, the largest measured quantity wins, then the lowest run q, then the highest score, then input order. A missing quant row has null quantities and status `no_quant_row`.

The peptidoform and charge together identify a peptidoform ion. The report copies the saved raw and normalised quantities at full precision. If a normalisation table is missing, only that run has null `quantity_normalised` and `normalisation_log2_shift` in the long report. The wide report still requires a complete set of tables for its `recipe_<run>` columns. The search, fragment selection and rollup stay unchanged.

For fragment lists, enable `"quant": {"fragment_detail": true}` when searching and request `--include-fragments` when reporting. The report reads only the final `quant_fragments[run]` artifacts recorded in the manifest. All lists share the saved order and include unselected fragments. Missing detail leaves that run’s fragment fields null and raises a warning. Older v1 tables supply all fields except apex intensities. A declared v2 table must contain `apex_intensity`, though individual samples can be null. When the manifest omits the version, the report checks for the column. Without `--include-fragments`, the report skips reading fragment tables.

For fragment and normalisation tables, the long report checks the corresponding run directory under `--experiment-dir` first before falling back to the recorded manifest path, and verifies whichever file it finds against the manifest content hash when available. That keeps copied experiments reading their own verified tables even if the original directory was later overwritten. A hash mismatch or missing table triggers a single warning and leaves the affected fields null.

### audit
Consumes `library_precursors.parquet` (the full search space) plus `psms`
(extract), `competed` (compete), `scored` (rescore). Extract writes no per-candidate
table, so every extraction loss carries one reason (see the gotchas). Writes
`candidate_audit.parquet` (16 columns) and `<out>.metrics.json`.

`candidate_audit.parquet` schema:

| column | type | meaning |
|---|---|---|
| `run_id` | str | run identifier (`--run-id`; in `run` it is the out-dir path) |
| `precursor_id` | u32 | library `candidate_id` |
| `modified_sequence` | str | peptidoform (ProForma) |
| `charge` | i32 | precursor charge |
| `target_decoy_label` | str | `target`/`decoy` from the library |
| `entrapment_label` | bool | `protein` contains `entrapment_substr` (empty substr = always false) |
| `candidate_generated` | bool | always true (in the search space by construction) |
| `traces_extracted` | bool | present in `psms` (extract produced an accepted peak) |
| `peak_generated` | bool | equals `traces_extracted` (artifact resolution) |
| `peak_selected` | bool | equals `traces_extracted` |
| `variant_selected` | bool | present in `competed` |
| `target_decoy_winner` | bool | present in `scored` (survived to rescore) |
| `passed_precursor_fdr` | bool | scored `precursor_q <= q_threshold` (the PSM `q_value` on an older table without `precursor_q`, recorded as `q_unit`) |
| `passed_peptide_fdr` | bool | the precursor gate and the peptide gate: a target's base peptide q, read from the peptide's winning row as in `precursors.tsv`; a decoy's own `peptide_q_value`; the precursor gate alone when the table has no peptide q |
| `reported` | bool | `rejection_reason == REPORTED`: a target that passed both gates |
| `rejection_reason` | str | earliest-loss `RejectionReason::code()` |

`<out>.metrics.json` records `run_id`, `q_threshold`, `q_unit`,
`search_space`, `extracted`, `competed`, `reported`, `trace_recall`
(the library's candidates present in `psms` over `max(1, search_space)`, so at most 1 whatever
else the `psms` table holds), and the per-reason `waterfall` map (as a sorted
`BTreeMap`).

## How it works

### quant (`quant.rs:259`, `run`)

1. Load `psms_scored`. The q-value column to filter on is selected by
   `cfg.q_filter`:

   | `q_filter` | column read | row unit that q is computed over | valid context |
   |---|---|---|---|
   | `PeptideQ` (default) | `peptide_q_value` | stripped/base peptide | single-run rescore |
   | `PrecursorQ` | `precursor_q` | peptidoform + charge | single-run rescore |
   | `PsmQ` | pooled `q_value` | PSM, pooled over all `source` values | any, but the gate stays experiment-wide |
   | `RunPsmQ` | `run_psm_q` | PSM within one `source` | a `source` slice of an experiment-wide rescore |

   The three grouped columns (`peptide_q_value`, `precursor_q`, `pg_q_value`) are
   sparse: `grouped_q` assigns the computed q only to each group's single
   best-scoring row and writes 1.0 to every losing sibling (`grouped_q`).
   After an experiment-wide rescore the grouping is experiment-wide too, so each
   group's winner lives in exactly one run and a per-run slice retains only about
   `1/n_runs` of the populated rows. `PeptideQ`/`PrecursorQ` are therefore
   meaningful only when rescore itself was single-run; for a slice of a pooled
   rescore use `RunPsmQ`. Quant has no source selector: before per-run
   quantification, slice a pooled scored table by `source` and pair that slice
   with the matching chromatograms. Changing `q_filter` does not select a run.
   `run-experiment` performs that split itself but forces `PsmQ`; see the
   gotchas.

   Only the filter columns (`candidate_id`, `label`, the q column, `is_transferred`)
   are read for every row. The identity columns that reach an output (`peptidoform`,
   `charge`, `protein_group`, `base_peptide_id`) are read at the accepted rows only,
   once those rows are known, and the identification apex (the first finite
   `apex_rt` of a candidate in row order) is kept only for the candidates whose
   chromatograms are loaded. The values at every row that is used are the ones a whole
   read gives, and so is the null and type policy; the report's
   `candidates_with_scored_apex` still counts every candidate of the table with a
   finite apex. On a per-run split of a large experiment most scored rows are not
   accepted, so this removes most of quant's resident set before a chromatogram is
   read.
2. Group chromatogram rows by `candidate_id` into `cand_rows` (`quant.rs:301`). Rows
   whose `frag_name` starts with `ms1_` are MS1 isotope XIC pseudo-traces, not
   fragment ions; they are excluded from both peak detection and the top-N sum.

   Only the accepted candidates' rows are kept, except under `--out-peak-bounds`, which keeps every candidate and reads
   the table as it always has. The table is read row group by row group
   (`load_chromatograms`). A row group whose `candidate_id` statistics hold no
   accepted id is not opened: its `[min, max]` is tested against the sorted accepted
   ids, which is sharper than the accepted range as a whole. An opened group is read
   in one pass. A page-selective read of the opened groups
   (`MUMDIA_QUANT_SELECTIVE_READ`) was removed in 0.15.0: on the AIF and Astral HYE
   tables every list page held an accepted row, so nothing was skipped and the read
   cost what it did (`docs/03_io_layer.md`, "Row selections and page skipping").

   Both chromatogram layouts are read (docs/15_data_dictionary.md, "Layout v2"). Every
   span quant reads is a whole file or whole row groups, and a v2 span is decoded from
   its first row by a `chromatograms::Decoder` of its own. Only kept rows are decoded. That is enough because a
   candidate is kept or dropped whole, so a kept candidate's rows in a row group include
   the row that carries its axis. MS1 rows are checked and followed but not rebuilt,
   since quant drops them. The store is the v1 table's, axis ids included, so every
   output is byte-identical.

   A run's chromatograms can be several tables (`QuantParams::chromatograms`, a list of
   `ChromTable`): a grouped run under `groups.pool_chromatograms = false` hands quant its
   bands' tables in band order, each with the overlap losers it does not contribute
   (`docs/33_window_groups.md`, section 5). They are read in order, each without its
   losers, and joined with the same `ChromStore::append` that joins row groups, so the
   store and every output are the pooled table's. A candidate with rows in two tables is
   refused, since it can only mean the losers were not given. From the command line:
   `mumdia quant --chromatograms <band tables in band order> --overlap-losers
   groups/overlap_losers.parquet`. The loser file's footer names its band tables, and a
   list that differs from them in count, order, name, row count or recorded content hash
   is refused before anything is read. The report's `chromatograms` is then the list of
   tables, and `chromatogram_dropped_candidates` the number of losers each did not
   contribute; for one table with no losers both read as before.
3. **Phase 1** (only when `cfg.bound_peak`): compute a per-candidate elution
   window `(lo_rt, hi_rt, apex_rt)` via `peak_window`. Schema-v3 scored tables
   carry the exact identification apex through compete/rescore; quant anchors the
   window at that apex. A missing, null, or non-finite apex from an older scored
   artifact falls back to the legacy robust summed-XIC apex detector. The
   summed XIC across all of a candidate's fragments is built in a `BTreeMap` keyed by
   the f32 RT bit pattern, so both the union RT axis and the f64 summation order are
   fixed (determinism, docs/18_findings_and_decisions.md contract B2; non-negative RTs make bit order equal value
   order). When the summed XIC has fewer than two distinct RT samples nothing can be
   bound: `peak_window` returns `(NEG_INFINITY, INFINITY)` with the lone RT as apex
   (or NaN when empty), an unbounded window (`quant.rs:107`). Otherwise the apex is
   chosen by a co-elution rule (`quant.rs:134`): among scans whose co-eluting
   nonzero-fragment count is at least `thresh = max(max_cnt - 1, 1)` (`quant.rs:135`,
   the `-1` for robustness, the `.max(1)` floor requiring at least one co-eluting
   fragment), take the highest summed intensity; fall back to a plain summed argmax
   only if no scan qualifies. That detector is now a compatibility fallback, not
   the normal source of the quant apex. `peak_bounds` then walks out from the apex with
   `peak_fraction` and `peak_grace`. A collapsed `lo==hi` window is widened to the
   adjacent grid scans so `trapezoid_window` never returns a raw height (units bug,
   `quant.rs:164`).
4. **Consensus mode** (`peak_window_mode = consensus`) was removed in 0.15.0. It
   replaced each walked window by the median half-widths of confident targets. Under
   the default fixed window it changed no quantity, and the walked window it refined
   measured worse than the fixed one (phase 2 below).
5. **Phase 2:** integrate each fragment trace. Three integration modes, in the order
   the code decides between them:

   - **fixed window**, when `fixed_scan_halfwidth > 0` or `fixed_window_s > 0` and a
     finite apex is available: `trapezoid_fixed_opts` integrates a window centred on
     the apex, ignoring the walked bounds entirely. This is the mode the recorded
     ProteoBench Astral submission used, and the default since 2026-10-04
     (`fixed_scan_halfwidth = 3`). Set 0 for the walked window. The measurements, each
     with its pipeline and ion filter (one NN seed each):

     | pipeline | data, ion filter | walked window | fixed window (h = 3) |
     |---|---|---|---|
     | 2026-10-04 (before the 0.7.0 second pass) | six-file Astral HYE, 63,141 precursors quantified in at least 2 runs per condition | global 0.266, species-weighted 0.322, CV 0.19 | 0.163, 0.201, CV 0.10 |
     | 0.8.0 `run-experiment` (second pass) | ProteoBench Astral, ProteoBench-scored precursors in at least 2 runs per condition (113,876) | not run | global 0.218, species-weighted 0.294, CV 0.144 |
     | 0.8.0, `quant` on fixed identifications | ProteoBench Astral, ProteoBench default view (ions in at least 3 of 6 runs, 132,079) | 0.326, 0.475, CV 0.237 | 0.238, 0.355, CV 0.151 |
     | 0.8.0, `quant` on fixed identifications | ProteoBench Q Exactive AIF, default view (99,530) | 0.308, 0.542, CV 0.340 | 0.199, 0.329, CV 0.321 |

     "Global" is the median |log2 A/B error| over all ions, "species-weighted" the mean of
     the per-species medians. The 2026-10-04 values do not describe 0.8.0; the walked
     window is worse than the fixed one in every row. The apex comes from `psms_scored`'s `apex_rt`
     (the identification apex) and, when `bound_peak` is off, is taken directly from
     it rather than from the peak walk. Two forms, and they are **not** interchangeable:
     `fixed_scan_halfwidth = h` always integrates `2h+1` samples, while
     `fixed_window_s = H` integrates `floor(2H/c)` or one more depending on where the
     apex falls on the scan grid, so the integrated span varies by one full cycle
     between otherwise identical precursors (6 versus 7 samples at 5 s on a 1.64 s
     cycle). The window is skipped entirely when no sample lies within it, and widened
     to two samples when only one does, because `trapezoid` returns a HEIGHT for a
     single sample and mixing that with areas in one run corrupts relative quantities.

     A fixed window can only integrate the samples extract recorded. In a second pass
     extract records traces only inside the narrow second-pass RT window, and the
     quantification trace pad extends them on every run ("Quantification trace pad" under
     the second pass). Up to 0.8.0 the pad was applied only to spectra with 1/K0, so on a
     3D second pass a fixed window whose apex lay near the edge of the RT window was
     clipped to fewer than `2h+1` samples, without a warning. Measured on the 0.8.0
     ProteoBench Astral run (cycle 1.64 s): 2.0%, 29.2% and 15.0% of the values of the three
     A runs and 90.0-90.9% of the values of the three B runs were integrated over fewer
     than 7 samples; on ProteoBench Q Exactive AIF (cycle 2.92 s) 0.1-0.5%. The bias this
     caused was estimated from the half-width dose-response of the `predicted` top-6 arm on
     fixed identifications (human median log2 A/B -0.019, +0.048 and +0.107 at h = 2, 3 and
     5 on Astral, against -0.050, -0.052 and -0.052 on AIF, where nothing is clipped):
     about +0.05 to +0.07 log2 toward A at h = 3, which moves the species-weighted |eps| by
     about 0.01. With the pad, no Astral value is integrated over fewer than 7 samples.
     Clipping does not explain the compression of the minor species: on a 50 ng Astral set
     the per-run E. coli compression was 0.22-0.24 log2 both in runs clipped 2% and in runs
     clipped 94%.
   - **bounded**, when `bound_peak` is on and no fixed window is configured:
     `trapezoid_window` restricts to the walked window.
   - **whole trace**, otherwise: `trapezoid` over every sample.

   Two optional transforms apply inside the fixed window: `interference_envelope`
   passes the in-window intensities through an apex-outward monotone envelope before
   integration, and `baseline_subtract` subtracts a flank baseline estimated from
   `baseline_flank_scans` samples either side at the `baseline_quantile` quantile,
   clamped at zero. Areas are accumulated per candidate in `areas` and `frag_areas`.
6. **Top-N sum:** for each accepted target (`passes_quant_filter`),
   `select_fragment_areas` retains only positive finite fragment areas and sums the
   top `top_n_fragments`. `fragment_selection` chooses the ranking:
   `observed_area` (the default before 2026-11-07) ranks by the measured area and delegates to
   `summarize_fragment_areas`, byte-identically to the legacy path;
   `predicted` ranks by the library's predicted intensity instead, so the same
   fragments are summed across runs regardless of which happened to be brightest,
   with the observed area as tie-break. A non-finite predicted intensity is excluded
   from the ranking rather than sorted to the front. `cross_run` sums every fragment
   with a weight fitted across the runs of an experiment (see
   [Cross-run fragment selection and background](#cross-run-fragment-selection-and-background));
   where no weight was fitted it ranks as `predicted`. `pattern_fit` and
   `pattern_profile` fit the window samples to the library pattern with a dispersion
   fitted across the runs (see
   [Profile-centred window and pattern fit](#profile-centred-window-and-pattern-fit)).
   Missing traces,
   all-zero/non-finite areas, or `top_n_fragments=0` produce a null quantity plus
   an explicit `quant_status`; they are not converted to biological zero. The default
   `observed_area` top-3 rule compresses the ratios of the minor species under
   interference; see
   [Fragment selection under interference](#fragment-selection-under-interference).

   `passes_quant_filter` also admits a row flagged `is_transferred` (written by the
   transfer worker removed in 0.15.0, so only in an older scored table), whatever
   `q_filter` selects. A decoy is never quantified, transferred or not.

   The applied apex and bounds are written with the row, and they describe the window
   actually integrated -- under a fixed window that is the fixed window, not the
   descent-walk bounds the fixed window replaced.
7. **Protein rollup:** within each protein group, `add_protein_base_quantity`
   (`quant.rs:220`) deduplicates charge/modification siblings by `base_peptide_id`
   using their maximum positive quantity. `rollup_protein_bases` (`quant.rs:238`)
   then sums the top `top_n_peptides` unique base peptides under `TopNSum`; `Sum` uses
   all unique bases. A group with no quantifiable base peptide has null quantity
   and `quant_status=no_quantifiable_peptide`.
8. Optional fragment export (`quant.rs:531`; v5 under the cross-run export) and
   peak-bounds diagnostic (`quant.rs:419`). `ArtifactReport` records params + stats for
   each table (`quant.rs:603`).

Trapezoid math: `trapezoid` sums `dt*(y_i+y_{i+1})/2` in f64 over consecutive RT
samples; a single sample returns its raw intensity (`quant.rs:39`). `trapezoid_window`
first filters to samples with `lo <= rt <= hi`, then calls `trapezoid` on the subset
so the single-sample rule is identical; an empty window integrates to 0.

#### Fragment selection under interference

This subsection records the measurements behind the change of default on 2026-11-07
(see "Default quantification recipe"). The default quant block before that date
(`top_n_fragments = 3`, `fragment_selection = observed_area`,
`baseline_subtract = false`) sums, in each run separately, the 3 fragments with the largest
observed area. A fragment that also carries co-eluting signal from another precursor has a
larger area, so the rule selects it preferentially. Its ratio is then pulled toward the
ratio of the background, which in a mixed-proteome design is mostly the majority species
(human, log2 A/B 0 in the HYE designs). The minor species are compressed toward 0. The
choice also changes between runs: on ProteoBench Astral 89-94% of the ions sum more than 3
distinct fragments over the 6 runs, and a fragment that wins in only one run is the inflated
one.

Measured with 0.8.0 (2026-10-25, one NN seed per dataset). The fragment ratios depend on
co-elution with the sibling fragments: on ProteoBench Astral, E. coli fragments whose median
apex correlation with their siblings is at most 0 have a median log2 A/B of -0.35, those
above 0.85 -1.85 to -1.92 (expected -2); on Q Exactive AIF -0.66 against -1.86 to -1.89. In
about a third of the ions at least one of the three summed fragments has a median apex
correlation of at most 0.3.

Changing only `fragment_selection` with `mumdia quant` on fixed identifications and
chromatograms of 0.8.0 runs, ProteoBench default view (ions in at least 3 of 6 runs,
identical ion sets in every arm: Astral 132,079 ions, 127,830 finite ratios; AIF 99,530 and
81,736). Species-weighted is the mean of the per-species median |eps|, global the median
|eps| over all ions:

| data | rule | species-weighted | global | CV median | median log2 A/B yeast (+1) / E. coli (-2) |
|---|---|---|---|---|---|
| Astral | `observed_area` top 3 (default before 2026-11-07) | 0.355 | 0.238 | 0.151 | 0.87 / -1.43 |
| Astral | `predicted` top 3 | 0.301 | 0.249 | 0.172 | 0.95 / -1.68 |
| Astral | `cross_run` | 0.291 | 0.246 | 0.161 | 0.98 / -1.71 |
| AIF | `observed_area` top 3 (default before 2026-11-07) | 0.329 | 0.199 | 0.321 | 0.86 / -1.50 |
| AIF | `predicted` top 3 | 0.251 | 0.185 | 0.321 | 0.94 / -1.75 |
| AIF | `cross_run` | 0.259 | 0.187 | 0.331 | 0.96 / -1.79 |

On ProteoBench Low Input (human and yeast only) the species-weighted |eps| is 0.605 under
that default, 0.469 under `predicted` and 0.496 under `cross_run` (41,670 ions), and the
human-yeast gap goes from 0.54 to 0.66 and 0.64 of its expected value. On ProteoBench
diaPASEF, re-quantified offline from `fragment_quant`, `observed_area` top 3 gives 0.329
(E. coli -1.43); the `configs/examples/diapasef.json` recipe as it was until 2026-11-07, with `cross_run`, gave
0.206.

The interference-aware rules remove bias in the minor species, not noise. On Astral they
make the global |eps| and the CV worse, and the per-ion SD of the human log2 A/B rises from
0.46 to 0.60 under `cross_run` (0.53 to 0.80 in the lowest-abundance human tertile): bias in
E. coli is traded for variance in the weak ions of every species. On AIF the global |eps|
improves as well and the CV is unchanged. `predicted` is better on AIF and Low Input,
`cross_run` on Astral; the differences between them (0.008-0.03) rest on one seed and are not
interpretable. `observed_area` stayed the default until 2026-11-07, when the pattern fit
replaced it (see "Default quantification recipe"); report the global |eps|, the CV and the per-species medians next to
the species-weighted score when comparing rules. `baseline_source = experiment` on top of
`cross_run` is not a remedy on Orbitrap data: it measured 0.296 against 0.291 on Astral and
0.317 against 0.259 on AIF (E. coli over-corrected to -2.14).

#### Cross-run fragment selection and background

Three keys move quantification from per-run choices to choices fitted across the runs of
one experiment. Each is off by default and benchmark-gated. Any of them switches on the
cross-run step (`QuantConfig::needs_cross_run_fit`, the step's only trigger):

| key | what the step fits | applied in pass 2 |
|---|---|---|
| `fragment_selection = cross_run` | one weight per (candidate, fragment) | quantity = `sum(weight x area)` |
| `baseline_source = experiment` | one background level per (candidate, fragment) | subtracted from every fixed-window sample, clipped at zero, in place of the per-run `baseline_quantile` |
| `fixed_scan_halfwidth_scale` > 0 | one scan halfwidth per candidate | the fixed window is `2h+1` scans in every run, in place of `fixed_scan_halfwidth` |

The step runs in `run-experiment`, after the pooled rescore and after the second pass when
it ran, on the chromatograms the reported quantities come from (the second pass's own, when
it ran). Pass 1 quantifies every run with its per-run settings and writes the run's
`fragment_quant.parquet` as the cross-run export (v5). `fit_cross_run` reads those tables in
run order. Pass 2 quantifies every run again with the one fit, and writes the reported
`peptide_quant` and `protein_group_quant`. Pass 1's peptide and protein tables are
temporary and deleted. Both passes run under the experiment's run plan
(`RunConcurrency::map_pooled`), with the results in run order; an explicit
`experiment.parallel_runs` keeps them serial. Standalone, `quant --export-cross-run
--out-fragment <table>` writes the pass-1 table, and `quant --cross-run-from <pass-1
tables...>` runs pass 2 with the fit over them.

The fit, per candidate and fragment, keyed on `candidate_id` and fragment name through
ordered maps:

- **Weight.** `dev` is the median over runs of the absolute deviation of the fragment's
  log-share ln(area / candidate total) from its cross-run median. `corr` is the median over
  runs of `apex_corr`, the population Pearson correlation of the fragment's fixed-window
  samples (after the per-run baseline, before the envelope) with the sum of the candidate's
  other fragments. The weight is `max(corr, 0) / (dev + 0.1)`. A candidate whose weights are
  all zero takes equal weights. A run with no positive weighted area keeps the `predicted`
  top-N rule for that candidate, so no ion is lost. `top_n_fragments` and the `predicted`
  ranking apply only to these fallbacks.
- **Background.** The mean over runs of `flank_mean`, the mean of the
  `baseline_flank_scans` raw samples either side of the fixed window. The zero-area rows of
  the export count here. Needs `baseline_subtract = true`. On raw diaPASEF traces the floor
  is sparse counts (half the flank samples are 0), so a flank quantile underestimates it,
  and one run's flank mean (24 samples) is too noisy to subtract. The mean over runs is not.
- **Halfwidth.** `peak_hwhm` is the half width at half maximum, in scans, of the candidate's
  summed fragment trace around the apex, each fragment less its flank mean. The candidate's
  brightest run (largest summed pass-1 area; the first run on a tie) gives
  `h = clamp(round(scale x hwhm), CROSS_RUN_HALFWIDTH_MIN, CROSS_RUN_HALFWIDTH_MAX)`, 3 to 7
  scans. The background is then the mean of `flank_mean_h<h>`, the flank beyond that window.
  Needs the scan form of the fixed window (`fixed_scan_halfwidth > 0`, `fixed_window_s = 0`)
  and `baseline_source = experiment`, because the width was never measured with a per-run
  quantile.

The weights are fitted on the pass-1 areas. Fitting them on the experiment-background areas
(a third pass) gave the same scores.

Fallback and refusals. Under `run`, or `quant` without `--cross-run-from`, nothing is fitted:
`cross_run` ranks as `predicted`, the background is the per-run quantile and the window is
`fixed_scan_halfwidth`. The log says so, and the quant reports record `"cross_run_fit":
null` and, for `cross_run`, `"fragment_selection_fallback": "Predicted"`. When the step ran,
the reports record the fit's candidate counts, `candidates_weighted` and the fragments whose
experiment background was missing and fell back to the per-run quantile. `run-experiment`
refuses the step under `groups.window_groups > 1` and `experiment.rt_library_scope =
per_run`, because the fit needs a `candidate_id` that names one precursor in every run. That
holds for one shared library and for the second pass's empirical library; it has not been
checked for grouped runs or per-run libraries. directLFQ and the MBR fragment guard skip
the zero-area rows of an export.

Without the export flag, quant writes `fragment_quant` v1 with exactly its columns and rows,
and the window correlations and flank means are not computed. A single-run `run` therefore
stays v1 whatever the keys say.

**Measured.** HYE diaPASEF, ProteoBench `quant_lfq_DIA_ion_diaPASEF` at `min_obs` 3, three
identification sets (`nn_torch` seeds 0 to 2, fixed identifications, about 92,500 ions in
every arm). The base is `fixed_scan_halfwidth 4`, `predicted` ranking,
`interference_envelope` and `baseline_subtract` at quantile 0.25; pass 1 of the step used
quantile 0.6. Median |log2 ratio error| global / species-equalised / median CV:

| arm | global | species-equalised | CV |
|---|---|---|---|
| base | 0.138 | 0.217 | 0.092 |
| `baseline_quantile 0.6` alone, no cross-run step | 0.145 | 0.195 | 0.101 |
| `cross_run` + `baseline_source = experiment` | 0.133-0.134 | 0.180-0.181 | 0.087 |
| + `fixed_scan_halfwidth_scale 2.5` | 0.129-0.130 | 0.177-0.178 | 0.083 |

The quantile 0.6 arm is a trade, not a gain: it takes the species-equalised error down and
the global error and CV up. Weights alone compress the ratios (offline prototype: E. coli
log2 A/B -1.62, expected -2), which is why they are paired with the background. With both,
E. coli moves to -1.84.

Measured and rejected on the same data: per-run robust scaling of the cross-run fragment
profile; sharper weights `(dev + d0)^-p`; trimmed flank means instead of the quantile (the
same trade curve); a 1/K0 side-band background; label-free median run normalisation; MS1
traces as extra channels (better global error and CV, worse species-equalised error); a
fixed halfwidth of 5 or 6 scans for every precursor (global and CV gain, species-equalised
loss); and the background of the width arm taken beyond a fixed +/-7 scans (the
species-equalised gain is lost).

Scope. The fit is label-blind (no condition or species label enters it) and
instrument-agnostic in its code, but it was measured only on diaPASEF. A recommendation, for
diaPASEF or any other acquisition, needs a second known-ratio set. Quantification is
deterministic on fixed identifications, so these keys need no entrapment arm.

Until 2026-11-07 the diaPASEF recipe (`configs/examples/diapasef.json`) set the measured base
(`fixed_scan_halfwidth 4`, `interference_envelope`, `baseline_subtract`) with
`fragment_selection = cross_run` and `baseline_source = experiment`. The width
(`fixed_scan_halfwidth_scale`) was left out of it as the next lever to confirm. The
recipe now has no quant block and uses the default quantification. The IM
branch's quantification and match-between-runs record on the same data is condensed in
docs/35_diapasef.md section 8.

Provenance: IM branch (PR #140) commits `7ac12e7` (weights), `1bc59a2` (background) and
`42ccfe2` (width), measured with its `quant_diag/requant_crw.sh` requant harness. The IM keys
`quant.cross_run_weights`, `cross_run_background` and `cross_run_width` are the three keys
above, and its `quant --weights-from` is `--cross-run-from`.

**Remaining limits.** A single positive fragment can still yield a quantity; the
status and `n_fragments_used` expose that evidence level but do not enforce a
minimum-clean-ion rule. Peak-window and fragment-selection policies are single-run
choices unless the opt-in cross-run step above runs. Evaluate changes on
known-ratio data rather than identification count alone.

#### Default quantification recipe

Since 2026-11-07 four quant keys default to one recipe:

| key | default | previous default |
|---|---|---|
| `window_centre` | `profile` | `apex` |
| `fragment_selection` | `pattern_fit` | `observed_area` |
| `normalisation` | `stable_set` | `off` |
| `baseline_subtract` | `"auto"` | `false` |

Since 2026-12-18 three more keys belong to it ([Trace tolerance](#trace-tolerance-quanttrace_tol_scale),
[The signal-to-noise rule](#the-signal-to-noise-rule-quanttrace_tol_min_snr), [Two-sided
Huber](#two-sided-huber-quanthuber_two_sided)):

| key | default | previous default |
|---|---|---|
| `trace_tol_min_snr` | `4` | `0` (off) |
| `trace_tol_scale` | `"auto"` (1.4 in a 3D `run-experiment`, else 1) | `1` (off) |
| `huber_two_sided` | `true` | `false` |
| `profile_centre_scaled` | `true` | `false` |
| `pattern_coelution_weight` | `true` | `false` |
| `pattern_elution_kernel` | `flat_top` | `off` |
| `pattern_edge_baseline` | `true` | `false` |
| `quant_confidence` | `true` | `false` |

`{"trace_tol_min_snr": 0, "trace_tol_scale": 1, "huber_two_sided": false, "profile_centre_scaled": false, "pattern_coelution_weight": false, "pattern_elution_kernel": "off", "pattern_edge_baseline": false, "quant_confidence": false}`
restores the quantities and the configuration hash of 0.20.1; setting only the last five keys
off restores PR #468 byte for byte. A configuration that chooses a fragment rule other than a
pattern rule and does not set `trace_tol_min_snr`, `huber_two_sided`,
`pattern_coelution_weight`, `pattern_elution_kernel`, `pattern_edge_baseline`, or
`quant_confidence` gets them off;
one that chooses a `window_centre` other than `profile` and does not set
`profile_centre_scaled` gets it off.

The pieces are described below ([Profile-centred window and pattern
fit](#profile-centred-window-and-pattern-fit), [Cross-run
normalisation](#cross-run-normalisation-quant_normrs-quantnormalisation)). What the default
does depends on how many runs are quantified together:

- **`run-experiment`, or `run` with several `--mzml`.** Every run is quantified over the
  profile-centred window. The cross-run step fits the pattern dispersion and, where the
  background applies, the experiment background. Each run's `peptide_quant.parquet`
  carries the pattern fit's `quantity`. The stable-set normalisation then writes
  `peptide_quant_normalised.parquet` beside it, whose `quantity_normalised` is the recipe's
  final value and the value the recipe was validated on. The per-run `quantity_<run>`
  columns of the reports and the cross-run MaxLFQ (`lfq_<run>`, `normalised_<run>`) read
  `quantity`, as before; `quant.normalisation_lfq = true` makes MaxLFQ read
  `quantity_normalised` instead, which is not measured on protein quantities. The
  `quantity_<run>` columns of the reports read `quantity` under either setting: the
  normalised precursor quantity is in `peptide_quant_normalised.parquet` only.
- **A single `run`, or `quant` without `--cross-run-from`.** There is no cross-run step and
  no normalisation. The window is still profile-centred, and `pattern_fit` falls back to
  `predicted` with `top_n_fragments` (the report records `"fragment_selection_fallback":
  "Predicted"`). `"auto"` subtracts nothing.
- **Fewer than 3 runs sharing a candidate.** The dispersion cannot be estimated and
  `pattern_fit` falls back to `predicted` for the whole experiment, with a warning.

**`baseline_subtract = "auto"`.** Pass 1 of the cross-run step records, per run, the share of
flank samples that are exactly zero (`flank_zero_share` in the pass-1 `fragment_quant`
report): for every fragment with a trace, the finite samples in the
`baseline_flank_scans` samples either side of its fixed window, the share of them that are
0, and the median of that share over the fragments. Centroided Orbitrap traces hold exact
zeros wherever the fragment was not detected, so an additive floor is absent; diaPASEF
traces carry one. `fit_cross_run` takes the median over the runs and applies the experiment
background (`baseline_source = experiment`: per candidate and fragment, the mean over the
runs of the raw flank mean) when it is below `baseline_auto_zero_share` (0.7). The decision
is one per experiment, because the background is an experiment quantity and a ratio between
runs needs the same treatment in both. It is recorded in every final quant report
(`baseline_auto`: `applied`, `experiment_flank_zero_share`, `threshold` and
`run_flank_zero_shares` in run order, plus the run's own `flank_zero_share`) and in the
experiment manifest (`experiment.cross_run_quant.baseline_auto`, with the run names). `"auto"` acts
only under `pattern_fit` / `pattern_profile`; under any other rule it subtracts nothing.

Under a pattern rule the background is subtracted from every sample the rule reads: the
profile that centres the window, the fitted samples and the areas the dispersion is fitted
on. `run-experiment` therefore runs a second export pass once the background is known,
writes it as `<run>/fragment_quant_background.parquet` (recorded in the manifest as
`experiment.cross_run_quant.fragment_quants_background` and `fragment_quant_background[<run>]`), and
fits the dispersion on those tables. A fragment without an experiment level is read as it
is. The same holds for an explicit `baseline_subtract = true, baseline_source = experiment`
under a pattern rule, which validation now accepts; the per-run quantile
(`baseline_source = run`) still does not combine with a pattern rule. Standalone, the same
sequence is `quant --export-cross-run` (pass 1), `quant --export-cross-run --cross-run-from
<pass-1 tables>` (the background-subtracted export), and the final `quant --cross-run-from`;
a final call fitted on pass-1 tables alone estimates the dispersion on unsubtracted areas.
The trace pad of the second pass (`TracePad::for_quant`) adds the flanks only under
`baseline_subtract = true`, as before: `"auto"` was measured on traces padded by the
half-width alone, so the second pass extracts what it extracted before and the
identifications do not move.

**Where the recipe gives way.** A configuration that sets its own fragment rule other than
`pattern_fit` / `pattern_profile` and leaves `window_centre` unset keeps the apex window, the
window that rule was chosen with: such a configuration quantifies, `peptide_quant` and
`protein_group_quant` byte for byte, as it did before (checked end to end with the diaPASEF
recipe on an 18-run experiment against the previous engine). A configuration that leaves a
recipe key unset and sets something the key cannot combine with gets the previous default for
that key, with a warning at load (`Config::resolve_quant_recipe`): `window_centre = apex` and
`fragment_selection = observed_area` under a window that is not the scan form
(`fixed_scan_halfwidth = 0`, `fixed_window_s > 0` or `fixed_scan_halfwidth_scale > 0`);
`fragment_selection = observed_area` under `interference_envelope`, the per-run
`baseline_subtract = true`, `groups.window_groups > 1` or `experiment.rt_library_scope =
per_run` (the last two are where the cross-run step is refused); `normalisation = off` under
`normalisation_scope = condition`. The same key set explicitly is refused, as before.

Each key gives way on its own. Under `normalisation_scope = condition` only the stable-set
step is left out, because its fit is estimated over every run; the profile window, the pattern
fit and the `"auto"` background do not depend on it and stay, so the per-run `peptide_quant`
and `protein_group_quant` are those of the default scope byte for byte, and the cross-run
MaxLFQ normalises within each condition (see "Normalisation scope"). Every replacement is
recorded, not only logged: `params.recipe_resolved` of each quant report and
`experiment.quant_recipe_resolved` of the experiment manifest list it as `{key, value,
default, reason}`, only when there is one, so every other report and manifest keeps its
bytes. The window a non-pattern fragment rule keeps is recorded there as well, without a
warning.

**Restoring the previous quantification.** Set the five keys (`pattern_source` since
0.20.1, when its default became `predicted`):

```json
{ "quant": { "window_centre": "apex", "fragment_selection": "observed_area",
             "baseline_subtract": false, "normalisation": "off",
             "pattern_source": "extracted" } }
```

That configuration quantifies with the previous defaults and keeps their canonical
configuration and config hash; on fixed inputs its `peptide_quant` and
`protein_group_quant` are the previous release's byte for byte
(`config::tests::the_previous_quant_defaults_are_reproduced_by_setting_them`; checked
against the previous engine on a ProteoBench Astral run). `QuantConfig::previous_defaults`
is the same set in code. Setting only `"fragment_selection": "observed_area"` restores the
previous `peptide_quant` and `protein_group_quant` as well (the window stays at the apex, and
`"auto"` acts only under a pattern rule); the normalisation then still writes its own table
beside them, and the configuration hash differs.

**Identifications do not move.** The recipe changes quantification only. The scored tables,
q values, reports' identification columns and the second pass's extraction are those of the
previous defaults, byte for byte, on every dataset below.

**Measured (2026-11-07), end to end.** Each dataset was searched twice by one engine build on
one host, with the previous quantification set explicitly and with the defaults, from the
same NN seed; ProteoBench Astral and AIF with three seeds each. The ProteoBench modules are
scored with ProteoBench 0.18.6 offline (default view: ions in at least 3 of 6 runs,
species-weighted median |eps|). The other sets are scored on their condition A against B
(expected log2 A/B human 0, yeast +1, E. coli -2; ions in at least 3 of the 12 runs and in
both conditions), with the same metric definitions. The previous arm's value is
`peptide_quant.quantity`; the default arm's is `quantity_normalised`. On the diaPASEF sets
the previous arm is the previous engine with the quantification recipe that
`configs/examples/diapasef.json` set until 2026-11-07 (`cross_run` with the experiment
background and the envelope, `fixed_scan_halfwidth` 4); that example now leaves quant at the
defaults. Every scored, competed, feature and extracted-PSM table, first and second pass, and
the identification columns of every report were byte-identical between the two arms of each
set (the diaPASEF recipe's chromatograms differ, because its `baseline_subtract = true` pads
the second pass's traces by the flanks).

Previous quantification -> default. Species-weighted and global are the median |eps|; CV is the
median per-condition CV; human SD is the standard deviation of the human log2 ratios, with the
robust one (1.4826 x MAD) in parentheses. Astral and AIF are means over three NN seeds, whose
spread was at most 0.0017 species-weighted. `auto` is the background decision and the
experiment's median share of exactly-zero flank samples.

| set (runs) | species-weighted | global | CV | human SD | `auto` |
|---|---|---|---|---|---|
| ProteoBench Astral (6), 3 seeds | 0.340 -> 0.250 | 0.227 -> 0.191 | 0.141 -> 0.135 | 0.432 (0.301) -> 0.369 (0.263) | off (0.96) |
| ProteoBench AIF (6), 3 seeds | 0.324 -> 0.205 | 0.198 -> 0.154 | 0.321 -> 0.152 | 0.840 (0.259) -> 1.030 (0.202) | off (0.87) |
| ProteoBench Low Input (6) | 0.604 -> 0.476 | 0.478 -> 0.337 | 0.179 -> 0.135 | 0.467 (0.355) -> 0.381 (0.257) | off (0.89) |
| Generation Beta Astral 15 min 50 ng, A/B (18) | 0.351 -> 0.256 | 0.202 -> 0.164 | 0.170 -> 0.161 | 0.392 (0.261) -> 0.327 (0.219) | off (0.94) |
| Generation Beta Astral 15 min 250 pg, A/B (18) | 0.516 -> 0.379 | 0.394 -> 0.235 | 0.226 -> 0.211 | 0.537 (0.401) -> 0.453 (0.322) | off (0.93) |
| Astral 5 min 50 ng, A/B (18) | 0.499 -> 0.342 | 0.225 -> 0.182 | 0.168 -> 0.164 | 0.399 (0.263) -> 0.340 (0.235) | off (1.00) |
| ProteoBench diaPASEF (6), previous = diaPASEF recipe | 0.204 -> 0.182 | 0.136 -> 0.126 | 0.086 -> 0.086 | 0.304 (0.176) -> 0.251 (0.167) | on (0.47) |
| timsTOF Ultra diaPASEF 5 min 250 pg, A/B (18), previous = recipe | 0.476 -> 0.499 | 0.338 -> 0.274 | 0.132 -> 0.113 | 0.395 (0.412) -> 0.316 (0.342) | off (1.00) |

Median log2 A/B per species and ions with a ratio (the same ions in both arms):

| set | human (0) | yeast (+1) | E. coli (-2) | ions human / yeast / E. coli |
|---|---|---|---|---|
| ProteoBench Astral | -0.028 -> -0.027 | 0.766 -> 0.881 | -1.498 -> -1.705 | 93,305 / 28,201 / 6,285 |
| ProteoBench AIF | -0.044 -> -0.009 | 0.864 -> 1.093 | -1.502 -> -1.895 | 60,461 / 18,394 / 2,878 |
| ProteoBench Low Input (human +0.263, yeast -2.322) | -0.176 -> -0.034 | -1.568 -> -1.682 | | 36,037 / 5,655 / - |
| Generation Beta 50 ng | -0.031 -> -0.030 | 0.744 -> 0.848 | -1.417 -> -1.601 | 99,350 / 29,387 / 7,199 |
| Generation Beta 250 pg | -0.298 -> -0.006 | 0.407 -> 0.808 | -1.547 -> -1.406 | 16,648 / 4,258 / 1,012 |
| Astral 5 min 50 ng | -0.063 -> -0.038 | 0.595 -> 0.765 | -1.103 -> -1.396 | 88,670 / 24,200 / 6,173 |
| ProteoBench diaPASEF | 0.028 -> -0.009 | 0.882 -> 0.861 | -1.785 -> -1.845 | 76,196 / 15,025 / 4,961 |
| Ultra diaPASEF 250 pg | 0.312 -> 0.247 | 1.156 -> 0.990 | -1.186 -> -1.001 | 4,689 / 1,165 / 281 |

The ProteoBench modules scored with the modules' own code (seed 0, default view, ions in at
least 3 of 6 runs): Astral 131,541 ions, species-weighted 0.340 -> 0.250, global 0.228 ->
0.191, CV 0.143 -> 0.137; AIF 99,572 ions, 0.324 -> 0.205, 0.198 -> 0.154, CV 0.322 -> 0.155;
Low Input 43,410 ions, 0.604 -> 0.476, 0.478 -> 0.337, CV 0.180 -> 0.137; diaPASEF 98,824
ions, 0.204 -> 0.182, 0.136 -> 0.126, CV 0.087 -> 0.087.

Where it is worse:

- **Q Exactive AIF, human SD** 0.84 -> 1.03 on every seed. The bulk of the human ratios is
  tighter (robust SD 0.259 -> 0.202), and the tail is heavier: the share of human ions more
  than 1 log2 from 0 rises from 14.5% to 16.5%. The 2026-10-26 study placed that tail in human
  ions whose MS1 isotope trace also changes 3 to 8 fold between the conditions, that is in
  identifications or assignments the previous rule happened to compress.
- **Ultra diaPASEF 250 pg, species-weighted** 0.476 -> 0.499 against the diaPASEF recipe,
  from the E. coli ratio (-1.19 -> -1.00, 281 ions); global, CV and human SD improve. At that
  load the flanks are mostly empty (share 1.00), so `auto` does not subtract the background;
  forcing it (`baseline_subtract = true`, `baseline_source = experiment`) gives 0.462 / 0.292 /
  0.122 / 0.342. Generation Beta 250 pg shows the same E. coli direction (-1.55 -> -1.41) while
  every other metric improves.


Two keys change where the fixed window sits and how its samples become a quantity. Both are
the default since 2026-11-07 ([Default quantification recipe](#default-quantification-recipe)).
The code is `stages/quant_pattern.rs`.

**`window_centre = "profile"`** (the default; previously `apex`). Per candidate and run, quant sums the raw
traces of the 6 fragments with the highest `predicted_intensity` (ties in row order; a
fragment without a trace adds nothing) sample by sample, around the sample `k` nearest the
identification apex. It then tries the shifts `0, -1, +1, -2, +2` in that order. A shift is
taken when the 3-sample block centred on `k + s` beats the best block so far by a relative
1e-9, so ties go to the smaller shift. Every fragment of the candidate is integrated over
the fixed `+-fixed_scan_halfwidth` window around that one centre, clipped to the trace and
widened to two samples as the apex window is. A row whose axis differs from the
candidate's is centred on its own nearest sample, moved by the same shift. The shift is
local to the run and reads nothing across runs, so it also applies to a single-run `run`
and under every fragment rule. `integration_apex_rt` stays the identification apex.
`integration_lo_rt` and `integration_hi_rt` report the shifted window. The key needs the
scan form of the fixed window (`fixed_scan_halfwidth > 0`, `fixed_window_s = 0`,
`fixed_scan_halfwidth_scale = 0`); validation refuses anything else.

**`fragment_selection = "pattern_fit"` / `"pattern_profile"`.** Both rules model the window
samples against the library pattern `p[f] = predicted_intensity^1.5`, the same in every run.
The fragment set `S` holds the 10 fragments with the largest `p` among those with a trace in
at least one run of the experiment, and it is the same set in every run. A fragment
without a trace in a run counts as 0 there and is not replaced. The quantity is scaled by
the sum of `p` over the 3 largest fragments of `S`, a per-candidate constant.

- Level 1, a rank-1 fragment x time model. `x[f, t] ~ p[f] g[t]` over `S` and the window
  samples, where `g` is a free elution profile per run. `g[t] = sum_f W x / sum_f W p`. The
  Huber weights `W` (threshold 1) act on the standardised excess
  `max(0, (x - mu) / sd)`, so only signal above the model is down-weighted: interference
  adds. The variance is `phi_cell mu + (0.5 mu)^2 + phi_cell^2`. The model is reweighted 6
  times and evaluated a seventh. `pattern_profile` reports the trapezoid of `g` over the
  window times the scale.
- Level 2, `pattern_fit` only. Every cell of `S` is winsorised at `mu + sd`. The winsorised
  traces are integrated, and the areas are fitted to the pattern: `c = sum w a / sum w p`,
  with Huber weights on the excess and the variance `phi mu + (0.5 mu)^2 + phi^2`, in 6
  reweightings. The rule reports `c` times the scale. Level 1 removes interference that
  fills part of the window. Level 2 removes interference that inflates one fragment
  throughout it.

`phi` is one dispersion per experiment and reads no condition or species label. Take each
candidate quantified in at least 3 runs, with at least 3 fragments whose area sum is
positive. Divide each run's fragment areas by the run's share of the candidate's total area.
Per fragment, take the variance of those normalised areas over the runs, corrected by
`F / (F - 1)` for the scale each run spent (`F` is the number of such fragments), and divide
it by their mean. `phi` is the median of that ratio over the cells whose mean lies between
the 20th and 60th percentile of the means. `phi_cell = phi / dt`, where `dt` is the median
sample spacing within twice the halfwidth of every window centre. All areas are trapezoids in
f64 over the window samples (one sample weighs 1).

These are cross-run rules. They switch on the cross-run step
(`QuantConfig::needs_cross_run_fit`). Pass 1 writes `fragment_quant` v6: the v5 export plus
`pattern_area` (each fragment's area over the window), `observed` (the fragment has a trace)
and `window_rt` (the window's retention times within twice the halfwidth of the centre, on
the candidate's first row and empty on the others). `quant_pattern::fit_pattern`, reached
through `fit_cross_run`, takes `phi`, `dt` and the observed fragments of each candidate from
those tables. Pass 2 applies them. Without the step (`run` with one `--mzml`, or `quant`
without `--cross-run-from`), and where `phi` cannot be estimated (fewer than 3 runs share a
candidate, or a `phi` of 0 from runs that do not vary), both rules rank as `predicted` with
`top_n_fragments`, with the window centre
kept. They log that, and the reports record `"fragment_selection_fallback": "Predicted"`.
When the fit ran, the reports record `pattern_fit` (`phi`, `dt_s`, the cells that estimated
`phi`) and `candidates_pattern`. A candidate whose `S` is empty is not quantified
(`no_pattern_fragments`). The rules model the window samples less the experiment
background where one applies, so validation refuses them with the per-run
`baseline_subtract` (`baseline_source = run`) and with `interference_envelope`, and they
need the scan form of the fixed window. `run-experiment` refuses them, when set
explicitly, where it refuses the other cross-run keys (grouped runs, per-run libraries); left
at the default they give way to `observed_area` there.

**Measured (2026-10-26), confirmation stage of a preregistered study.** These numbers come
from the label-free pipelines: profile window, pattern rule and `normalisation =
"stable_set"`. The identifications are fixed: the 0.8.0 second-pass identifications of one
`nn_torch` seed per set, on second-pass chromatograms whose 3D traces were padded for
quantification beyond the second-pass RT window, as the engine's second pass now records
them on every run ("Quantification trace pad" under the second pass). An
offline prototype quantified them, and this stage reproduces it (below). Scoring follows
ProteoBench 0.18.6 metrics. An ion counts when it is in at least 3 runs, and for a
Generation Beta pair in both conditions; scores are unfilled. The sets were held out from
development: ProteoBench Astral and Q Exactive AIF seeds 1 and 2 (mean of the two), Low
Input seeds 0 and 1, Generation Beta 50 ng and 250 pg seed 0, and diaPASEF seed 0. Astral
and AIF were developed on seed 0 of the same six raw files. The reference is the default
(`observed_area`, apex window). `predicted` is the top-3 rule, and on diaPASEF the
configured recipe (`configs/examples/diapasef.json`) is listed as well.

| set | species-weighted \|eps\| default / `predicted` / `pattern_fit` / `pattern_profile` | global \|eps\| | median CV | human SD |
|---|---|---|---|---|
| Astral | 0.3389 / 0.2859 / 0.2495 / 0.2588 | 0.2273 / 0.2372 / 0.1907 / 0.1867 | 0.1431 / 0.1647 / 0.1370 / 0.1312 | 0.433 / 0.478 / 0.369 / 0.362 |
| Q Exactive AIF | 0.3258 / 0.2501 / 0.2039 / 0.2075 | 0.1981 / 0.1838 / 0.1534 / 0.1480 | 0.3212 / 0.3215 / 0.1552 / 0.1484 | 0.839 / 0.903 / 1.026 / 0.981 |
| Low Input | 0.6043 / 0.4689 / 0.4757 / 0.5013 | 0.4782 / 0.4354 / 0.3357 / 0.3406 | 0.1794 / 0.1971 / 0.1355 / 0.1291 | 0.470 / 0.512 / 0.383 / 0.371 |
| Generation Beta 50 ng A/B | 0.3514 / 0.2761 / 0.2595 / 0.2733 | 0.2025 / 0.2077 / 0.1655 / 0.1638 | 0.1705 / 0.1963 / 0.1615 / 0.1552 | 0.400 / 0.433 / 0.332 / 0.330 |
| Generation Beta 250 pg A/B | 0.5176 / 0.4714 / 0.3838 / 0.3917 | 0.3955 / 0.4058 / 0.2383 / 0.2368 | 0.2276 / 0.2626 / 0.2129 / 0.2062 | 0.543 / 0.596 / 0.457 / 0.456 |
| diaPASEF | 0.3548 / 0.2779 / 0.2617 / 0.3023 | 0.1379 / 0.1363 / 0.1191 / 0.1155 | 0.0832 / 0.0875 / 0.0735 / 0.0680 | 0.230 / 0.232 / 0.205 / 0.191 |
| diaPASEF, recipe | 0.2024 | 0.1360 | 0.0873 | 0.305 |

The parts, each on its own and on the same sets. The window centre takes `predicted` from
0.286 to 0.284 species-weighted on Astral, from 0.250 to 0.227 on AIF, from 0.469 to 0.466
on Low Input and from 0.278 to 0.269 on diaPASEF, and from 0.276 to 0.278 on Generation
Beta 50 ng. On that window, `pattern_fit` takes it to 0.258 on Astral and 0.207 on AIF. On
Low Input it gives 0.481, worse than `predicted`. The stable-set normalisation then moves
the global error and the CV most (below).

What the table does not show:

- Neither pipeline met the preregistered decision rules. Both fail the AIF human SD unit,
  and against the recipe they fail the diaPASEF species-weighted unit. That was the state on
  2026-10-26; the experiment background on top of the pattern fit, chosen from the data,
  closed the diaPASEF gap, and the recipe became the default on 2026-11-07 after the
  end-to-end validation in [Default quantification recipe](#default-quantification-recipe).
- The AIF human SD rises. A later check on the same identifications placed the increase in
  the human ions whose MS1 isotope trace also changes 3 to 8 fold between the conditions:
  identification or assignment outliers, which the default compresses. On human ions with
  an MS1 ratio within 0.5 log2, the study's leading pipelines (these, with a censored
  condition mean on top) were more precise than the default.
- The pattern rules carry a bias that follows the condition-specific mismatch between the
  observed and the library pattern: 0.1 to 0.3 log2 on human ions in the outer quintiles of
  that mismatch, smaller under `pattern_profile` than under `pattern_fit`. `predicted`
  carries it too.
- The diaPASEF recipe keeps the better species-weighted error through its experiment
  background. The pattern rules then refused a baseline. A background on top of the pattern
  fit was an unregistered lead that closed the gap on diaPASEF and cost precision on Astral
  and AIF; `baseline_subtract = "auto"` now applies it where the flanks carry a floor.
- The Generation Beta 250 pg compression of transferred low-load values remains.
- A censored condition mean that the study also confirmed was not ported. It needs the
  condition labels, and in data with no true change it creates ratios of about 0.2 log2 on
  the ions with a missing run.

Port check. On the fixed identifications and padded chromatograms of Astral and AIF seed 0
(the development pair), and of Low Input seed 0 and Generation Beta 50 ng seed 0 (held
out), `quant` and `quant-normalise` built from this code gave the prototype's quantities
for every row (748,454, 533,158, 246,897 and 2,100,502 rows). The largest relative
difference was 3.9e-15, with no row quantified by one and not the other. `phi` and `dt` were
identical, and every ProteoBench score agreed to 4e-15. `window_centre = profile` with
`predicted` was identical to the bit. Unit tests repeat both on a synthetic experiment
whose reference values the prototype computed (`quant::pattern_tests`,
`quant_norm::tests::stable_set_reproduces_the_prototype`).

Cost, with 16 threads on fixed identifications: pass 1, pass 2 and the normalisation took
29 s for the six Astral runs and 192 s for the 18 Generation Beta 50 ng runs. Most of the
latter is the standalone CLI refitting the cross-run fit in each pass-2 call (9 s each),
which `run-experiment` does once.

#### Pattern source (`quant.pattern_source`)

Quantification reads one library intensity per fragment, the `predicted_intensity` column
that `extract` copies from the searched library into `chromatograms.parquet`. It is the
pattern `p[f] = predicted_intensity^1.5` of `pattern_fit` and `pattern_profile`, the ranking
key of `predicted`, and what picks the six fragments of the profile-centred window. After a
second pass the searched library is the empirical one, and under
`mbr.second_pass_empirical_spectra = shrink` (the default from 0.20.0 to 0.20.1; `off` since
0.21.0) or `replace` its intensities are
the cross-run median of what the first pass observed. A fragment that carries interference in
most runs then has the interference in its pattern, and the fit no longer down-weights it.

`quant.pattern_source` chooses the intensity quantification reads. The second pass searches
on the empirical library under every value, so identifications and q-values do not change.

| value | intensity read |
|---|---|
| `predicted` (default since 0.20.1) | the library's, before the empirical update |
| `extracted` (the default of 0.20.0) | the one in the chromatogram table |
| `blend` | the geometric mean of the two; a fragment where either is missing or not above 0 keeps the extracted one |

Under `predicted` or `blend`, when an empirical update applied, the second pass also writes
`second_pass/library/lib_fragments_predicted.parquet`: the rows of `lib_fragments.parquet` in
the same order, with the `predicted_intensity` that `second_pass_empirical_spectra = off`
would have written. The manifest records it as `empirical_library_fragments_predicted`, and
every retention tier keeps it with the rest of `second_pass/library/`. `run-experiment`
passes it to every quant pass of every run. Quant then replaces (or blends) the intensity of
each chromatogram row with the table's value for the same `candidate_id` and fragment name,
before anything reads it; a row without a match keeps its own. The result is the one a
chromatogram table carrying those intensities would give. The quant report records the
table and the number of rows matched (`params.pattern_source`).

Where no second pass applied an empirical update (a single `run`, `mbr.strategy = none`,
`second_pass_empirical_spectra = off`, a second pass that did not apply), the quantified
chromatograms already carry the library's intensities and the key reads `extracted`, with
one log line. A second pass that built its library and then did not apply leaves the table
in `second_pass/library/`, unread.

Standalone, `mumdia quant --pattern-fragments <table>` takes any library fragments table
(`candidate_id`, `name`, `predicted_intensity`) whose ids are the chromatogram table's. Give
it to both passes of the cross-run step (`--export-cross-run` and `--cross-run-from`). It is
refused under `extracted`; `predicted` or `blend` without it logs a warning and reads
`extracted`, which is the same quantity unless the chromatograms are a second pass's.

`predicted` is the default since 0.20.1. The empirical update of 0.20.0 was measured on
identifications; on known-ratio sets it raised the ratio error of the pattern fit, because
the fit can only down-weight a fragment that departs from its pattern. `extracted` restores
the quantities of 0.20.0, and it is omitted from the canonical configuration, so a
configuration that sets it keeps the hash it had in 0.20.0. The identification tables are
byte-identical under all three values. Measurement: the pull request that changed the default.

#### Trace tolerance (`quant.trace_tol_scale`)

`extract` matches a fragment within the run's learned fragment tolerance, which `search-seed`
sizes on the mass deviations of confident calibrant peaks. Those are intense peaks, and the
mass error of a peak grows as its intensity falls. A weak fragment therefore misses the
tolerance in some scans, or in a whole run, and its trace holds zeros there (or is empty)
while the same fragment has a trace in the other runs. For identification that is the right
side to err on. For a quantity it removes signal from single runs.

`quant.trace_tol_scale = s` above 1 makes quant read those samples again, and only quant.
After the chromatogram table is loaded, and before anything reads a trace:

1. the tolerance and the scalar mass offset the traces were matched with are read from the
   chromatogram table's report (`effective_frag_tol_ppm`, `frag_ppm_offset`), so `s` scales
   what the pass that wrote the table used;
2. every axis point is located in the run's `spectra_ms2.parquet`: the one scan within two
   f32 steps of its retention time (a point that is no single scan is left alone and counted);
3. a sample that is zero takes the intensity of the peak nearest the fragment's library m/z
   (shifted by the offset) within `s` times the tolerance, unless a peak lies within the
   tolerance itself: `extract` saw that one and left the sample at zero;
4. a fragment without a trace gets one on its candidate's axis when the candidate's traces
   share one (the window grid) and at least one such peak is found.

A sample `extract` matched is never changed, and nothing is written back: the chromatogram
table, the features, the scored tables and every q-value are those of the same search at 1.
Only the quantities, the quant tables and the quant reports differ; the report records the
two tolerances and the counts (`params.trace_tol`). The spectra are streamed
(`spectra::scan_ms2_peaks`): a scan's samples are looked up while the scan is decoded, in at
most eight parts of the table at a time, and only the intensities found are held, so the
step's memory does not grow with the run's peak count. `run` and `run-experiment` pass the
spectra to every quant pass; `mumdia quant` takes `--spectra-ms2` (the table as `convert`
wrote it, so before the default retention tier thins it). 1 is off and absent from the
canonical configuration.

The default is `"auto"`, resolved by `run` and `run-experiment` before the configuration is
hashed (`Config::resolve_trace_tol_scale`): 1.4 in `run-experiment` when the signal-to-noise
rule and a pattern rule are on and no input carries 1/K0, the scanning-quadrupole analysis is
off, `groups.window_groups` is at most 1 and `search_seed.mass_cal_loess` is off; 1 otherwise.
A single `run` resolves to 1: it has no cross-run step, so the rule below cannot tell weak
precursors from strong ones, and the wider tolerance alone is worse on the Astral sets. The
refusals below therefore act only on an explicit number. A standalone `mumdia quant` reads
`"auto"` as 1.

Refused, before any stage in `run` and `run-experiment`: spectra with ion mobility
(diaPASEF, where a trace sample is one of several spectra of a frame behind a 1/K0 gate),
the Q1 keys of the ZT Scan analysis, `groups.window_groups > 1`, and
`search_seed.mass_cal_loess` (the report records the scalar offset only).

Measured as a quant-only sweep on three finished known-ratio searches (one seed, the
identifications fixed; species-weighted median |eps| of precursors quantified in at least
three runs and both conditions, median CV, median E. coli log2 error, where a positive value
is ratio compression):

| set (learned tolerance) | measure | 1 | 1.2 | 1.4 | 1.6 |
|---|---|---|---|---|---|
| ProteoBench Astral, 6 runs (5.9 ppm) | error | 0.277 | 0.278 | 0.282 | 0.287 |
| | CV | 15.7% | 15.3% | 15.0% | 14.7% |
| | E. coli | +0.309 | +0.342 | +0.365 | +0.388 |
| ProteoBench AIF, 6 runs (20.2 ppm) | error | 0.275 | 0.268 | 0.262 | 0.263 |
| | CV | 15.8% | 15.4% | 15.1% | 15.0% |
| | E. coli | +0.095 | +0.132 | +0.160 | +0.192 |
| ProteoBench Astral low input, 12 runs (7.0 ppm) | error | 0.287 | 0.294 | 0.301 | 0.313 |
| | CV | 21.7% | 20.9% | 20.2% | 19.7% |
| | E. coli | +0.318 | +0.357 | +0.401 | +0.441 |

The wider tolerance lowers the replicate CV on every set and raises the ratio compression
on every set. Which effect wins depends on the set. Where compression is already the larger
part of the error (both Astral sets) the error rises, by 1.8% and 4.6% at 1.4; on the AIF
set it falls by 4.8%. **Alone the key is worse on two of these three sets**; it is on by
default only together with the signal-to-noise rule below. At 1 the sweep reproduces the tables of the full search byte for byte
on all three sets.

Why the compression rises (per-candidate counts at 1.4, over the whole stored trace). The
share of zero samples that take a peak does not follow abundance: for E. coli on the Astral
set 2.2% on the low side of the ratio and 2.6% on the high side, on the low input set 4.7%
and 5.0%. The peaks are not weak either: 15% to 25% of the fills in a fragment that has a
trace are larger than that fragment's largest matched sample. The same number of samples
then adds a larger share where less was matched: 10.7% of the matched intensity on the low
side of E. coli against 4.6% on the high side (Astral), 12.6% against 6.4% (low input),
19.5% against 13.5% (AIF). On the two Astral sets 41% to 53% of the fills lie outside the
fragment's matched span and 8% to 25% are in fragments without a trace, more of them on the
low side.

Four narrower rules were measured as experiment arms and are not in the engine: only
fragments that have a trace, only samples next to a matched one, only samples between
matched ones, and only peaks no larger than the fragment's largest matched sample. They lie
on one trade-off, each removing compression and CV gain in proportion to the fills it
drops, and at 1.4 none is non-negative on all three sets:

| rule, 1.4 | Astral | AIF | Astral low input |
|---|---|---|---|
| every zero sample (the key) | +1.8% | -4.8% | +4.6% |
| fragments with a trace | +0.8% | -3.8% | +3.2% |
| next to a matched sample | -0.1% | -2.5% | +1.3% |
| between matched samples | -0.2% | -1.7% | +1.1% |
| between matched samples, no larger than the largest | -0.2% | -1.2% | +0.8% |

Open: seeds, a rule that admits the wide peak only where it agrees with the fragment's
other runs, and 4D data.

##### The signal-to-noise rule (`quant.trace_tol_min_snr`)

The fills compress the ratio where the precursor is weak, and lower the CV where it is not.
`quant.trace_tol_min_snr = m` above 0 therefore decides per precursor:

1. the cross-run fit keeps every candidate's window areas of the export pass, and quant
   fits them to the pattern (the second level of the pattern fit, without the first level's
   winsorising) in every run the candidate was exported from;
2. `snr_med`, the median over those runs of `log2(quantity / phi)` (`phi` the experiment's
   dispersion), places the precursor: below `m` it is weak;
3. a weak precursor keeps the learned tolerance (no fills), and its pattern fit takes a
   quarter of the constant term of the noise variance, `(0.5 phi)^2` for `phi^2`, in both
   levels; the others take `quant.trace_tol_scale` as above and the fit's own variance. A
   precursor without a quantity in any run counts as strong.

Under the key the export pass reads the learned tolerance, so `phi` and `snr_med` come from
the traces `extract` wrote. It needs the cross-run step of a `pattern_fit` or
`pattern_profile` search (refused for any other `fragment_selection`); without that step (a
single `run`) no precursor is weak and the key changes nothing. With `trace_tol_scale = 1`
only the floor acts, which is the form for diaPASEF. The report records the threshold and
the number of weak candidates (`params.trace_tol_snr_rule`). The default is 4 since 2026-12-18;
0 is off and absent from the canonical configuration.

Measured as a quant-only sweep with the engine on the four finished known-ratio searches
(one seed; same metric as above; 1.4 for `trace_tol_scale`, 1 on diaPASEF, where only the
floor acts):

| set | 0.20.1 | `trace_tol_scale` 1.4 | `min_snr` 3.5 | 4 | 4.5 |
|---|---|---|---|---|---|
| ProteoBench Astral | 0.277 | 0.282 | 0.273 | 0.269 | 0.268 |
| ProteoBench AIF | 0.275 | 0.262 | 0.262 | 0.264 | 0.273 |
| ProteoBench Astral low input | 0.287 | 0.301 | 0.283 | 0.278 | 0.277 |
| ProteoBench diaPASEF (floor only) | 0.217 | refused | 0.217 | 0.216 | 0.212 |

At 4 the error falls on all four sets (-2.6%, -4.2%, -3.1%, -0.8%), and the E. coli
compression falls on both Astral sets (Astral +0.309 -> +0.289) where the wider tolerance
alone raised it; the CV changes by under 0.6 points. The threshold was chosen in an
emulation of the fit before this sweep; 4.5 is better on three
of the four public sets here and worse on AIF. Open: seeds, a second diaPASEF set, protein
level.

##### Two-sided Huber (`quant.huber_two_sided`)

Both levels of the pattern fit weigh a sample, then a fragment area, by its standardised
distance from the rank-1 model: one Huber step at one standard deviation of the noise model.
With `huber_two_sided = false` only the distance above the model counts, because interference
adds signal and does not remove it, and a sample or area below the model keeps full weight. A
fragment that lost signal in one run (a missed tolerance, a peak split by the centroider, a
fragment at the edge of its window) then pulls that run's quantity down at full weight. With
`true`, the default since 2026-12-18, the distance on either side counts, so such a fragment is
down-weighted as an interfered one is. The winsorising of the first level stays one-sided:
it caps samples above the model only. `snr_med` of the signal-to-noise rule is fitted
one-sided whatever the key, because its threshold was chosen on that fit. The report records
`params.huber_two_sided` when a pattern rule quantified with it. It acts in the pattern rules
only; a configuration on another fragment rule that does not set it gets `false`, and an
explicit `true` there is refused.

Measured with the engine as a quant-only rerun of the four finished public known-ratio
searches of the 0.20.1 validation (one seed, identifications fixed; species-weighted median
|eps| of precursors quantified in at least three runs and both conditions; E. coli log2 error,
positive is compression; median replicate CV). Every arm writes its keys explicitly; diaPASEF
takes `trace_tol_scale` 1 in every arm, as the default resolves there:

| set | measure | 0.20.1 | signal-to-noise rule | + two-sided Huber (default) |
|---|---|---|---|---|
| ProteoBench Astral, 6 runs | error | 0.2767 | 0.2694 (-2.6%) | 0.2686 (-2.9%) |
| | E. coli / CV | +0.309 / 15.7% | +0.289 / 15.8% | +0.294 / 15.8% |
| ProteoBench AIF, 6 runs | error | 0.2754 | 0.2639 (-4.2%) | 0.2671 (-3.0%) |
| | E. coli / CV | +0.095 / 15.8% | +0.132 / 15.3% | +0.146 / 15.2% |
| Astral low input, 12 runs | error | 0.2872 | 0.2782 (-3.1%) | 0.2785 (-3.0%) |
| | E. coli / CV | +0.318 / 21.7% | +0.317 / 21.7% | +0.324 / 21.5% |
| ProteoBench diaPASEF, 6 runs | error | 0.2172 | 0.2155 (-0.8%) | 0.2181 (+0.4%) |
| | E. coli / CV | +0.224 / 10.3% | +0.221 / 10.3% | +0.235 / 10.2% |

The number of precursors with a ratio (146,582; 99,115; 27,261; 115,368) and of quantified
cells is the same in every arm. On these four sets the two-sided Huber adds -0.3% on Astral and
nothing on low input, and costs +1.2% on AIF and +1.2% on diaPASEF against the rule alone; on an
unpublished Orbitrap known-ratio set (four experiments, two acquisition methods) it lowered the
error on all four, which is why it is on by default. The 0.20.1 arm writes the per-run normalised
tables of the 0.20.1 full searches byte for byte. Open: seeds, a second diaPASEF set, protein
level.

##### Scale-invariant profile window centering (`quant.profile_centre_scaled`)

Under `quant.window_centre = profile`, the 7-sample integration window shifts by at most two
samples to maximise the 3-sample block sum of the top six library fragments. Summing raw
intensities lets a single strongly interfered fragment pull the window centre onto a
neighbouring peak. With `profile_centre_scaled = true` (default since 2026-12-19), each sample
accumulates `sqrt(pred) * max(v, 0)^0.25` instead of `v`. The score is scale-invariant (needs
no cross-run dispersion, so pass 1 and pass 2 centre identically) and bounds single-fragment
hijack. `false` restores the unweighted intensity sum and is omitted from canonical JSON; a
configuration whose `window_centre` is not `profile` and that does not set the key gets `false`,
and an explicit `true` there is refused. The report records `params.profile_centre_scaled` when
applied.

Measured as a quant-only rerun on the four finished public known-ratio searches (one seed,
identifications fixed; species-weighted median |eps|, E. coli log2 error, median replicate CV):

| set | measure | #468 default | + `profile_centre_scaled` |
|---|---|---|---|
| ProteoBench Astral, 6 runs | error | 0.2686 | 0.2684 (-0.1%) |
| | E. coli / CV | +0.294 / 15.8% | +0.293 / 15.8% |
| ProteoBench AIF, 6 runs | error | 0.2671 | 0.2659 (-0.4%) |
| | E. coli / CV | +0.146 / 15.2% | +0.152 / 15.2% |
| Astral low input, 12 runs | error | 0.2785 | 0.2776 (-0.3%) |
| | E. coli / CV | +0.324 / 21.5% | +0.326 / 21.2% |
| ProteoBench diaPASEF, 6 runs | error | 0.2181 | 0.2180 (-0.0%) |
| | E. coli / CV | +0.235 / 10.2% | +0.241 / 10.2% |

Precursors with a ratio are unchanged on every set (146,582; 99,115; 27,261; 115,368), replicate
CV falls on all four public sets, and on an unpublished Orbitrap known-ratio set (four
experiments, two acquisition methods) both ratio error and CV fall on all four experiments.
Setting `profile_centre_scaled = false` reproduces the prior default tables byte for byte.

##### Cross-run co-elution fragment weights (`quant.pattern_coelution_weight`)

In the pattern fit, Level 2 weights fragments solely by library intensity `p` and area
residuals, so a fragment carrying constant background or non-co-eluting interference keeps full
weight whenever its integrated area happens to match `c * p`. With
`pattern_coelution_weight = true` (default since 2026-12-19), pass 1 runs a scale-free Level-1
fit (requiring no `phi`; relative noise floor 2% of the per-candidate peak) on its tight
traces, computes each fragment's weighted Pearson correlation against the pass-1 elution profile
`g`, and exports `elution_run_weight` and `elution_corr`. The cross-run fit pools the
correlations across runs using `sqrt(run_weight)` weights into a single fixed value `pc_bar`
per `(candidate, fragment)`. Pass 2 modulates each fragment's Level-2 weight by
`0.35 + 0.65 * clamp(pc_bar, 0, 1)`. Keeping the weights fixed across runs avoids run-to-run
weight jitter while down-weighting non-co-eluting fragments. `false` keeps unit weights, omits
the pass-1 columns, and stays out of canonical JSON; a configuration on another fragment rule
that does not set the key gets `false`, and an explicit `true` there is refused. The report
records `params.pattern_coelution_weight` when applied.

Quant-only rerun on the four finished public known-ratio searches (stacked on
`profile_centre_scaled = true`, one seed, identifications and ratio counts unchanged):

| set | measure | #468 default | + `profile_centre_scaled` | + `pattern_coelution_weight` |
|---|---|---|---|---|
| ProteoBench Astral, 6 runs | error | 0.2686 | 0.2684 (-0.1%) | 0.2635 (-1.9%) |
| | E. coli / CV | +0.294 / 15.8% | +0.293 / 15.8% | +0.245 / 16.4% |
| ProteoBench AIF, 6 runs | error | 0.2671 | 0.2659 (-0.4%) | 0.2664 (-0.3%) |
| | E. coli / CV | +0.146 / 15.2% | +0.152 / 15.2% | +0.149 / 15.1% |
| Astral low input, 12 runs | error | 0.2785 | 0.2776 (-0.3%) | 0.2754 (-1.1%) |
| | E. coli / CV | +0.324 / 21.5% | +0.326 / 21.2% | +0.269 / 22.0% |
| ProteoBench diaPASEF, 6 runs | error | 0.2181 | 0.2180 (-0.0%) | 0.2117 (-2.9%) |
| | E. coli / CV | +0.235 / 10.2% | +0.241 / 10.2% | +0.213 / 10.3% |

E. coli compression drops on all four sets, and on an unpublished Orbitrap known-ratio set
(four experiments, two acquisition methods) both ratio error and CV fall on all four
experiments. Setting `pattern_coelution_weight = false` reproduces the prior stage byte for
byte.

##### Flat-top cross-run elution kernel (`quant.pattern_elution_kernel`)

Uniform 7-sample trapezoid integration weights the outer flank samples equally with the peak
core, admitting flank interference and up to `6 * floor * phi` of background leak on narrow
peaks. On the other hand, multiplying by a sharp cross-run profile `gbar^alpha` introduces
Nyquist sampling-phase aliasing on undersampled peaks (1.5-2 scans wide), where discrete scan
phase jitter places the peak apex at any of the three central samples `{mid-1, mid, mid+1}`.

With `pattern_elution_kernel = flat_top` (default since 2026-12-19), pass 1 exports its
peak-normalised scale-free elution profile (`elution_profile`) and area (`elution_g_area`),
and `fit_pattern` pools `gbar` across runs using `sqrt(area)` weights (bounding dominance by
the higher-abundance condition). In pass 2, `gbar` is symmetrised around the window centre
(`g_sym[t] = 0.5 * (gbar[t] + gbar[nt-1-t])`, peak-normalised to 1), the 3-sample core
`{mid-1, mid, mid+1}` is clamped to `1.0` (`g_ft`) for Nyquist phase invariance, and winsorised
traces are integrated with unit-scaled `tw * (g_ft + 0.05)^0.50` weights. Narrow peaks strongly
attenuate outer flanks while keeping the core flat; wide peaks automatically retain flank
weight. `off` restores uniform trapezoid integration, omits `elution_profile` and
`elution_g_area`, and stays out of canonical JSON. A configuration on another fragment rule
that does not set the key gets `off`, and an explicit `flat_top` there is refused. The report
records `params.pattern_elution_kernel` when applied.

Quant-only rerun on the four finished public known-ratio searches (stacked on
`profile_centre_scaled` and `pattern_coelution_weight`, one seed, identifications and ratio
counts unchanged):

| set | measure | #468 default | PR 1 + PR 2 | + `pattern_elution_kernel = flat_top` |
|---|---|---|---|---|
| ProteoBench Astral, 6 runs | error | 0.2686 | 0.2635 (-1.9%) | 0.2617 (-2.6%) |
| | E. coli / CV | +0.294 / 15.8% | +0.245 / 16.4% | +0.217 / 16.8% |
| ProteoBench AIF, 6 runs | error | 0.2671 | 0.2664 (-0.3%) | 0.2621 (-1.9%) |
| | E. coli / CV | +0.146 / 15.2% | +0.149 / 15.1% | +0.155 / 15.0% |
| Astral low input, 12 runs | error | 0.2785 | 0.2754 (-1.1%) | 0.2720 (-2.3%) |
| | E. coli / CV | +0.324 / 21.5% | +0.269 / 22.0% | +0.236 / 22.5% |
| ProteoBench diaPASEF, 6 runs | error | 0.2181 | 0.2117 (-2.9%) | 0.2030 (-6.9%) |
| | E. coli / CV | +0.235 / 10.2% | +0.213 / 10.3% | +0.186 / 10.6% |

Ratio error falls on all four public sets and on all four experiments of an unpublished
Orbitrap known-ratio set (two acquisition methods, including long-cycle narrow peaks), without
losing quantified precursors. Setting `pattern_elution_kernel = "off"` reproduces the prior
stage byte for byte.

##### Two-sided edge-baseline subtraction (`quant.pattern_edge_baseline`)

Constant two-sided matrix background on a fragment trace compresses fold-changes without
tripping Level-1 Huber weights when shared across the window. Ordinary least-squares `[gbar, 1]`
subtraction inflates variance by `1 / Var(g)` on wide or noisy peaks. With
`pattern_edge_baseline = true` (default since 2026-12-19), before integrating each winsorised
pass-2 fragment trace `row`, the engine subtracts a damped two-sided edge baseline adjusted for
the symmetrised cross-run elution height at the window edges:

```text
b_hat = 0.30 * max(0, min(row[0], row[nt - 1]) - g_sym[0] * max(row))
row[t] <- max(0, row[t] - b_hat)
```

Subtracting `g_sym[0] * max(row)` prevents over-subtracting genuinely wide peaks whose tails are
still elevated at `t = 0` and `t = nt - 1`, and the `0.30` damping factor avoids dividing by
`Var(g)`. `false` disables edge-baseline subtraction and stays out of canonical JSON; a
configuration on another fragment rule that does not set the key gets `false`, and an explicit
`true` there is refused. The report records `params.pattern_edge_baseline` when applied.

Quant-only rerun across the full four-stage stack on the four finished public known-ratio
searches (one seed, identifications and ratio counts unchanged: 146,582; 99,115; 27,261;
115,368):

| set | measure | #468 default | PR 1 (`scaled`) | PR 2 (`+coel`) | PR 3 (`+flat_top`) | PR 4 (`+edge`, default) |
|---|---|---|---|---|---|---|
| ProteoBench Astral, 6 runs | error | 0.2686 | 0.2684 (-0.1%) | 0.2635 (-1.9%) | 0.2617 (-2.6%) | 0.2616 (-2.6%) |
| | E. coli / CV | +0.294 / 15.8% | +0.293 / 15.8% | +0.245 / 16.4% | +0.217 / 16.8% | +0.216 / 16.9% |
| ProteoBench AIF, 6 runs | error | 0.2671 | 0.2659 (-0.4%) | 0.2664 (-0.3%) | 0.2621 (-1.9%) | 0.2602 (-2.6%) |
| | E. coli / CV | +0.146 / 15.2% | +0.152 / 15.2% | +0.149 / 15.1% | +0.155 / 15.0% | +0.155 / 15.0% |
| Astral low input, 12 runs | error | 0.2785 | 0.2776 (-0.3%) | 0.2754 (-1.1%) | 0.2720 (-2.3%) | 0.2713 (-2.6%) |
| | E. coli / CV | +0.324 / 21.5% | +0.326 / 21.2% | +0.269 / 22.0% | +0.236 / 22.5% | +0.235 / 22.6% |
| ProteoBench diaPASEF, 6 runs | error | 0.2181 | 0.2180 (-0.0%) | 0.2117 (-2.9%) | 0.2030 (-6.9%) | 0.2032 (-6.8%) |
| | E. coli / CV | +0.235 / 10.2% | +0.241 / 10.2% | +0.213 / 10.3% | +0.186 / 10.6% | +0.183 / 10.6% |

The combined four-stage default lowers ratio error by -2.6% to -6.8% across all four public
sets and lowers both ratio error and replicate CV on all four experiments of an unpublished
Orbitrap known-ratio set (two acquisition methods), with zero loss of quantified precursors.
Setting all four keys off reproduces PR #468 byte for byte (`tables_sha` verified). Open:
seeds, a second diaPASEF set, protein level.

##### Quantification confidence (`quant.quant_confidence`)

Not every quantified precursor observation has the same measurement precision: co-eluting
interferences, edge-elevated baselines, distorted peak widths, and second-pass-only (MBR)
recoveries without a first-pass identification carry substantially higher fold-change error
than clean first-pass peaks. With `quant_confidence = true` (default since 2026-12-19), the
pattern rules compute a strictly condition-blind per-cell confidence score in `(0, 1]`
(`quant_confidence` in `peptide_quant` v5, copied into `peptide_quant_normalised` v2 and
reported in `precursors.tsv` and `precursors_long`). Enabling `quant_confidence` never alters
any quantity, q-value, or protein rollup (`quantity` is bit-identical to
`quant_confidence = false`).

For each quantified `(candidate_id, run)` cell, ten pure-quantification diagnostics computed
solely from the scored table, the pattern window traces, and pass-1 cross-run pools (no extra
pass-1 export columns, no MS1 or `features.parquet` dependency) are combined by weighted
geometric mean (`total_weight = 8.5`, each term clamped to `[1e-4, 1]` before `ln`):

| term | weight | definition |
|---|---|---|
| `c_id` | 0.7 | `1 / (1 + clamp(run_psm_q, 0, 1) / 0.001)` |
| `c_coel` | 1.0 | `clamp(q_coel_all, 0.01, 1)` (library-pattern-weighted pass-1 fragment co-elution) |
| `c_rse` | 1.5 | `1 / (1 + clamp(emp_rse, 0, 5) / scale)` from 5-iter two-sided Huber IRLS on fixed-window fragment areas against the leave-one-out empirical template `T_loo` (`scale = 0.15`; single-run fallback against predicted pattern `P` with `scale = 0.25`) |
| `c_csq` | 1.5 | `clamp(cos_sqrt(A_norm * FW, T_loo * FW), 0.01, 1)` (co-elution-weighted Hellinger affinity; falls back to predicted intensities when `!has_loo`) |
| `c_prof` | 0.8 | `clamp(cos(g_norm, gbar_loo), 0.01, 1)` (LOO elution-profile cosine; `1.0` when `!has_gbar_loo`) |
| `c_prom` | 0.7 | `clamp(1 - min(g_norm[0], g_norm[nt - 1]), 0.05, 1)` (elution peak prominence) |
| `c_flank` | 0.6 | `1 / (1 + clamp(flank_ratio, 0, 10) / 0.20)`, `flank_ratio = sum(flank_mean) / (sum(a) / dt + phi / dt)` |
| `c_coel_drop` | 0.5 | `1 / (1 + clamp(coel_xrun - q_coel_all, 0, 1) / 0.15)` (`1.0` without cross-run `pc_bar`) |
| `c_hwhm` | 0.5 | `1 / (1 + clamp(|log2(hwhm / med_hwhm)|, 0, 5) / 0.50)` (`1.0` without multi-run `med_hwhm`) |
| `c_neff` | 0.7 | `n_eff / (n_eff + 1.5)` where `n_eff = clamp((sum wp)^2 / sum(wp^2), 0.1, 10)` from the Huber weights |

In multi-run `run-experiment` searches where a second pass ran, a Bayesian first-pass/MBR
power gate adjusts second-pass-only recoveries (cells whose precursor was not accepted in the
first pass of that run) without reading condition labels:

```text
quant_confidence = c_quant          if accepted in first pass of this run (or single-pass search)
quant_confidence = c_quant ^ 1.60   otherwise (second-pass-only recovery)
```

Because `c^1.60` is concave near 1 and steep at low `c`, clean MBR recoveries keep high
confidence (`0.95^1.60 = 0.921`) while noisy MBR recoveries are strongly suppressed
(`0.40^1.60 = 0.231`). In experiment-wide `precursors.tsv`, `precursor_quant_confidence`
summarises each precursor across runs via the condition-blind worst-half geometric mean
(`botH_gmean`: geometric mean of the lowest `max(1, floor(n / 2))` finite per-run confidences),
alongside per-run `quant_confidence_<run>` columns.

Offline ProteoBench `0.19.1` accuracy/coverage trade-off across the four public HYE modules
(species-weighted median absolute log2 fold-change error `eps_spw` and quantified ion count on
`precursor_quant_confidence` filtering at 100%, 90%, 80%, and 70% precursor retention, plus
per-cell masking at 95% retention):

| ProteoBench module | unfiltered (100%) | `precursor_quant_confidence` @90% | `precursor_quant_confidence` @80% | `precursor_quant_confidence` @70% | per-cell `quant_confidence` @95% |
|---|---|---|---|---|---|
| DIA ion AIF | 0.2600 (106,525 ions) | 0.2178 (95,820) | 0.1847 (85,109) | 0.1571 (74,398) | 0.2002 (101,171) |
| DIA ion Astral 2 Th | 0.2619 (148,749 ions) | 0.2356 (133,774) | 0.2152 (118,817) | 0.1954 (103,859) | 0.2481 (141,266) |
| DIA ion diaPASEF | 0.2032 (115,130 ions) | 0.1722 (103,523) | 0.1528 (91,913) | 0.1386 (80,358) | 0.1881 (109,340) |
| DIA ion Astral low-input | 0.2675 (26,343 ions) | 0.2445 (23,666) | 0.2252 (21,001) | 0.2091 (18,331) | 0.2585 (25,001) |

`quant_confidence = false` omits the column, restores `peptide_quant` v2/v3/v4 bytes, and
omits the key from canonical JSON; a configuration on a non-pattern fragment rule that does not
set the key gets `false`, and an explicit `true` there is refused. The report records
`params.quant_confidence` and `stats.quant_confidence_median` when applied.

#### Quantification from the fragments that belong (`quant.q1_fragments`, ZT Scan DIA)

Two further readings of a ZT Scan run were measured for quantification on the K562 three-run
experiment (docs/37_ztscan.md, section 15): the traces collapsed to one value a cycle measure the
replicate CV of the 4-cycle window on the interleaved traces (0.104 both), and quantities from the
amplitudes of the separable RT x step model (`features.q1_separable`, removed in 0.15.0) times its elution profile
measured 0.165, so that option was not kept. The cycle traces of `extract.q1_traces` are written
for drawing; quant does not read them.

Opt-in, off by default (`stages/q1quant.rs`). A SCIEX ZT Scan DIA run read with
`convert.isolation_half_width` has one window per Q1 step, 663 steps a cycle 0.76 m/z apart,
and a precursor is in the windows of about five consecutive steps (1.3 ms apart) once a
second. Extract samples a fragment in every scan of those windows, so its trace interleaves
the steps: about five samples within 7 ms, then a gap of a second. Every rule above reads such
a trace as it reads any trace, and on ZT Scan that goes wrong in three places. The trapezoid
weighs a sample by its distance to its neighbours, so the samples inside a cycle count for
almost nothing and the first and last step of each cycle, where the quadrupole transmits the
least, carry the area; the fixed window of `2h + 1` samples (`fixed_scan_halfwidth` 3) spans
little more than one cycle; and the pattern fit's sample spacing `dt` is the step time (1.3
ms on the K562 runs, `dt_s` 0.00134 in the base experiment's report), which makes its
sample-level dispersion `phi / dt` about 750 times what one cycle's sample would carry.

`quant.q1_fragments` turns every trace of an accepted candidate into one value per cycle,
with the Q1 model and the decisions of `extract.q1_fragments` (docs/09_extract.md, section 12),
which it needs:

- **Collapse.** Each point of a trace is located in the run's spectra_ms2 v3 (the scan at that
  retention time whose window as read covers the precursor: its cycle and its target). The
  steps `s` of a cycle are combined as the least-squares amplitude `sum(w_s x_s) / sum(w_s^2)`
  at the mean retention time of the cycle's points, `w_s` the fragment's expected Q1 profile
  at the step's target: the calibrated trapezoid transmission summed over the precursor's
  isotopes with the fragment-conditional weights (`q1frag::CandQ1`), at the precursor's
  calibrated expected centre (the run's Q1 offset at its m/z and its isotope envelope).
  Uniform weights (`w = 1`, the mean of the steps) measured the same and were removed in
  0.15.0 with `quant.q1_step_weights`. The weights do not
  use the row's own fitted centre (`q1f_centre`): that carries its fit noise into each run's
  value (measured below). The value is the fragment's intensity at full transmission,
  the same quantity in every run whatever the precursor's position against the steps, and the
  fixed window then counts cycles (`fixed_scan_halfwidth` 3 is seven cycles, seven seconds).
- **Selection.** When at least `quant.q1_min_belonging` (3) of the candidate's fragments belong
  (`q1f_frag_class`, in library order, which is the chromatograms' row order), the others
  (interfered and absent) are masked in this run: they do not place the profile-centred
  window, are not ranked by the top-N rules and take no part in either level of the pattern
  fit. The pattern set `S` and its scale stay those of the experiment, so a fragment masked in
  one run and not in another changes which cells are fitted there, not what the quantity is
  scaled to. The cross-run export writes a masked fragment as unobserved and with a NaN
  `pattern_area`, and the dispersion leaves such a cell out of its candidate in every run. A
  candidate with fewer fragments that belong keeps every one of them, on the same cycle
  traces, so one precursor is in the same units in every run.
- **Integration.** The trapezoid rule over the window's cycles. A Gaussian elution fit per
  candidate and run (`quant.q1_integration = elution_fit`) measured a worse CV (below) and was
  removed in 0.15.0.

`peptide_quant` is then v4, with `q1_quant` per row: `belonging`, `fallback` (fewer than
`q1_min_belonging` belong), `uncollapsed` (the candidate has no decision, its decision does not
list its chromatogram rows, or a point is not a scan of the sweep; the traces are read as
extracted) or `no_traces`. The quant reports record `params.q1_fragments` (the inputs, the
settings, the model, the candidates by outcome, the masked fragments). `run`
and `run-experiment` pass the run's `psms_extracted` (the second pass's when it ran, whose
chromatograms are the ones quantified) and its spectra to every quant pass; `mumdia quant`
takes `--psms-extracted` and `--spectra-ms2`. Refused without `extract.q1_fragments`, with
`fragment_selection = cross_run` (its weights would read a masked fragment as an area of 0).
Off, quant reads nothing
more and every artifact keeps its bytes.

**Measured (2026-11-11), replicate precision only.** No ZT Scan data with known ratios could be
converted (the vendor-licence decision is open, docs/04_convert.md), so the known-ratio gate is
open and nothing here measures accuracy. The three K562 ZT Scan runs (REP01-03, ZenoTOF 8600,
100 ng, 15 min) searched as one `run-experiment` with the second pass, the phase-2 keys
(`extract.q1_fragments`, `features.q1_fragment_features`, `retrace.q1_repick`,
`rescore.shadow_q1`) and one NN seed; every quant arm repeats the quantification on that
experiment's scored tables with `mumdia quant` in the sequence `run-experiment` runs (pass 1,
the background export, the final quant with `--cross-run-pattern-from`, `quant-normalise`,
the cross-run MaxLFQ), which reproduces the experiment's own tables exactly, so every arm has
the same identifications. CV is the sample standard deviation over the mean of a precursor's
three `quantity_normalised` values, over the precursors (peptidoform and charge) quantified in
all three runs; the protein CV is that of the cross-run MaxLFQ. The base arm is the experiment
without the phase-2 keys (its own identifications).

| identifications, quant | median precursor CV | CV < 20% | median protein CV |
|---|---|---|---|
| base, default recipe | 0.319 | 25.3% | 0.133 |
| phase-2 keys, default recipe | 0.273 | 34.6% | 0.111 |
| + `quant.q1_fragments` | **0.120** | 73.4% | **0.054** |
| + `q1_fragments`, `q1_step_weights = uniform` (removed in 0.15.0) | 0.120 | 73.3% | 0.054 |
| + `q1_fragments`, weights at the row's fitted centre (first implementation) | 0.125 | 71.3% | 0.057 |
| + `q1_fragments`, `q1_integration = elution_fit` (removed in 0.15.0) | 0.133 | 68.5% | 0.061 |
| + `q1_fragments`, `q1_min_belonging` 5 | 0.115 | 77.0% | 0.051 |
| + `q1_fragments`, no restriction (`q1_min_belonging` 1000: collapse only) | 0.106 | 82.4% | 0.047 |
| + `q1_fragments`, `fixed_scan_halfwidth` 2 / 4 (cycles) | 0.125 / 0.117 | | 0.056 / 0.053 |
| + collapse only, `fixed_scan_halfwidth` 4 | 0.102 | 84.3% | 0.045 |
| + `q1_fragments`, `pattern_profile` / `predicted` top 3 | 0.117 / 0.113 | | 0.053 / 0.050 |
| no `q1_fragments`, `fixed_scan_halfwidth` 10 / 15 / 20 (samples) | 0.116 / 0.107 / 0.102 | | 0.051 / 0.047 / 0.045 |

On the 95,603 precursors quantified in all three runs in every arm, the base, phase-2,
`q1_fragments` and collapse-only arms measure 0.317, 0.269, 0.116 and 0.104 (proteins, 8,445:
0.130, 0.107, 0.052 and 0.045). Every arm on the phase-2 identifications quantifies the same
precursors in 3 of 3 runs (103,002 of 113,299, 90.9%; `q1_fragments` leaves 1 to 3 per run
unquantified, `no_belonging_pattern_fragments`).

What the table says:

- **The gain is the retention-time span, not the Q1 model.** The default window of 7
  interleaved samples spans about 1.4 cycles; anything that integrates three to four cycles
  either side halves the CV. The cycle traces do it by construction, and a wider window in
  samples on the traces as extracted does it as well: at matched span the collapse alone and
  the wide window measure the same (0.106 against 0.107 at three cycles, 0.102 and 0.102 at
  four).
- **Leaving out the fragments that do not belong costs precision** (0.106 to 0.120; 0.115 with
  `q1_min_belonging` 5, which restricts fewer candidates). That is what a rule against
  interference bias trades ([Fragment selection under
  interference](#fragment-selection-under-interference)): replicates of one sample carry the
  same interference in every run, so it adds no replicate variance, and removing it can only
  show on known ratios.
- **The transmission weights at the calibrated centre equal uniform weights** in precision;
  weights at the row's own fitted Q1 centre (the first implementation) added its fit noise.
- **The Gaussian elution fit costs precision** against the trapezoid over the cycles (0.120 to
  0.133), with 3 to 6 cycles across a peak; it gave way to the trapezoid for 6% of the
  candidates.

On the entrapment run (human + yeast + E. coli library, one run, the phase-2 keys; `quant` on
its scored table with the single-run fallback to `predicted` top 3), every accepted precursor
is quantified, human (97,115) and entrapment (331) alike, under the default and under
`q1_fragments`; 25% of the human and 71% of the entrapment precursors fall back (fewer than
three fragments belong), and the median log10 quantity of the entrapment precursors lies 0.32
below the human one under `q1_fragments` against 0.48 under the default.

Cost: the collapse adds about 1.4 s to a run's quant (2.4 s against 1.0 s per pass, 16
threads), mostly reading the spectra's sweep and the decisions. All four keys stay off: no
known-ratio measurement and no second acquisition.

Since the gain is the span, **`quant.q1_cycle_halfwidth`** (4 for a ZT Scan search
automatically, 0 for every other) states the fixed
window's half-width in Q1 cycles: on spectra that record the sweep each candidate's half-width
in samples is the key times its samples per cycle (the median count of its trace's samples in
one cycle), or the key itself on the cycle traces of `q1_fragments`; on any other run
`fixed_scan_halfwidth` applies. On the K562 runs 2 / 3 / 4 / 5 / 6 cycles measure 0.116 /
0.107 / 0.102 / 0.101 / 0.094 (median precursor CV; 4 cycles reproduce `fixed_scan_halfwidth`
20 to the last digit), the identifications unchanged. The ZT Scan recipe uses 4
(docs/37_ztscan.md, section 6, has the mechanism, the table and why not wider).

### quant-lfq (`quant_lfq.rs`, `run_lfq_combine_grouped`)

Reads each input table and builds `data: protein_group -> feature_key -> Vec<Option<f64>>`
of length N runs. The feature key is `peptidoform|charge` for MaxLFQ
and `peptidoform|charge|fragment_name` for directLFQ. Missing entries
stay `None`. `size_factors_counted` (`quant_lfq.rs`) computes one global size factor per run;
when `normalize != None` every present value is divided by its run factor before
rollup. For each protein group the feature-by-run matrix is passed to
`lfq_profile` (`quant_lfq.rs:84`) and the per-run abundances are written long-form.

`lfq_profile` is the MaxLFQ least-squares reconstruction:
- Column sums/counts per sample give the fallback and the anchoring total
  (`quant_lfq.rs:89`). Single sample returns the column sum (`quant_lfq.rs:101`).
- For each sample pair `(a,b)`, the median over shared features of `ln(va)-ln(vb)` is
  an edge weight (`quant_lfq.rs:106`). Median-of-log-ratios is robust to a minority of
  genuinely changing features.
- Connected components of the sample graph are found by union-find (`quant_lfq.rs:126`).
  A singleton component falls back to its column sum.
- Each multi-sample component solves a Laplacian normal system `L x = c` with the first
  variable fixed at 0 (`solve_fixed`, `quant_lfq.rs:28`, dense Gaussian elimination
  with partial pivoting), giving log-abundances. The exp-profile is then scaled so the
  component preserves its measured total intensity (`quant_lfq.rs:176`).

Size factor methods (`size_factors_counted`):
- `MedianRatio` (default, DESeq-style): over complete-case features (positive in every
  run that holds a quantified feature) take each run's log2 deviation from the
  per-feature mean; the run factor is `2^median` of those deviations. Robust so a
  spike-in design's real fold changes are not flattened (test
  `median_ratio_recovers_global_scale_not_real_changes`). A run with no quantified
  feature (a blank well, a failed injection) keeps factor 1 with `n_features` 0, and
  the others are estimated without it; before 2026-11-19 such a run left no complete
  feature, and every run kept factor 1.
- `Median`: align each run's median log2 intensity to the median of the per-run
  medians.
- `None`: all factors 1.0.

Determinism: medians sort in place, the matrix is iterated in `BTreeMap` key order.
With a single input, `run_lfq_combine_grouped` reduces to the per-run sum.
If no positive feature is complete across the runs that hold one, `MedianRatio` returns
identity factors (`1.0`) without estimating a scale correction. It warns, naming the
runs, when a run holds no quantified feature or when the factors rest on fewer than 20
complete features; `lfq_size_factors.tsv` gives every run's `n_features`, and 0 there
means that no factor was estimated for it.

`MedianRatio` is blind to sample composition. On a mixed-proteome design every
complete-case feature of a changed species pulls the median, so the factors shift every
species, the background included, and the gaps between species do not change.

### Normalisation scope (`quant.normalisation_scope`, `run-experiment`)

`run-experiment` always runs the cross-run MaxLFQ with `MedianRatio` factors.
`quant.normalisation_scope` chooses the runs they are estimated over:

| scope | size factors | use |
|---|---|---|
| `all` (default) | one set over every run: the complete-case features of all runs | most proteins do not change between any two runs |
| `condition` | one set per condition, over that condition's runs and their complete-case features; a condition with one run keeps 1 | conditions differ in composition (a spike-in, a mixed proteome, a strong perturbation): the replicates of a condition are aligned to each other, and what differs between conditions stays as measured |
| `none` | 1 for every run | the raw per-run quantities; for data normalised elsewhere |

Within a condition the factors are those `MedianRatio` gives on that condition's runs alone,
so their geometric mean is 1 and the condition's average level is the measured one. The
MaxLFQ profile then runs over all runs as before, from the divided features. The scope
reaches `lfq_maxlfq.parquet` and its `.precursor` / `.peptide` siblings, and so `lfq_<run>`
in `proteins.tsv` and `normalised_<run>` in `precursors.tsv`; the `quantity_<run>` columns of
`peptides.tsv` and `precursors.tsv` are each run's raw quantity under every scope. The scope
acts after quantification, so every scored and per-run quant table is the same under all
three. `condition` cannot correct a loading difference between conditions: that difference
and a composition difference look the same to an estimator that is not told which proteins
are constant.

The condition of each run comes from, in this order: `--condition` (once per `--mzml`, in the
same order; an empty value leaves the run to the next source), the `condition` column of
`--sample-sheet`, and `experiment.conditions` in the configuration (run name -> condition).
Under `condition` every run must have one, and the error names the runs without; a condition
with one run is warned about. A label must not be empty or hold a tab, a line break or another
control character. `condition` is refused together with an explicit
`quant.normalisation = stable_set`, whose fit is estimated over every run. With
`quant.normalisation` unset, `condition` turns the stable-set step off and keeps the rest of
the default quantification recipe (profile window, pattern fit, the `"auto"` background): the
per-run quantities are the default scope's, unnormalised, and the condition-scoped MaxLFQ
factors make the replicates comparable. The manifest records that under
`experiment.quant_recipe_resolved` ("Default quantification recipe", "Where the recipe gives
way"); the desktop's "Within each condition" choice says the same.

Measured (2026-11-08) on ProteoBench AIF (six runs, NN seed 0, one host), scored with
ProteoBench 0.18.6 offline (ions in at least 3 of 6 runs, 99,572 ions in every arm). The
`condition` run's scored, competed, feature, chromatogram and per-run quant tables (126
Parquet files) were byte-identical to those of the default scope; only the `lfq_maxlfq`
tables differ, and the stable-set tables are not written. "Previous recipe" is the
quantification before the current defaults (apex window, `observed_area`, no background,
`normalisation = off`), which is what a configuration falling back to the previous defaults
would quantify with; its per-run quantities do not depend on the scope. The median log2 A/B
of E. coli (expected -2) is from the same ions, at least 3 runs and both conditions.

| arm | quantity scored | species-weighted | global | CV | E. coli log2 A/B |
|---|---|---|---|---|---|
| default, scope `all` | `quantity_normalised` (stable set) | 0.205 | 0.154 | 0.155 | -1.898 |
| default, scope `condition` | `peptide_quant.quantity` (per run, not normalised) | 0.208 | 0.163 | 0.327 | -1.937 |
| default, scope `condition` | condition-scoped precursor MaxLFQ (`normalised_<run>` of `precursors.tsv`) | 0.200 | 0.158 | 0.169 | -1.947 |
| previous recipe | `peptide_quant.quantity` | 0.324 | 0.198 | 0.322 | -1.503 |
| previous recipe, scope `condition` | condition-scoped precursor MaxLFQ | 0.308 | 0.192 | 0.173 | -1.537 |

Keeping the recipe under `condition` holds the ratio accuracy of the default (0.208 against
0.324 for the previous recipe on the same per-run unit). The per-run quantities carry each
run's loading (CV 0.33): within-condition replicate scaling is what the condition-scoped
MaxLFQ factors do, and its precursor-level output is then as precise as the stable-set
quantities (CV 0.169 against 0.155) and slightly more accurate. One seed, one dataset. The run conditions are
recorded under
`experiment.conditions` of the manifest whenever any run has one, and they are part of the
configuration hash only under `condition`, where the experiment writes every run's condition
into `experiment.conditions` of the configuration before hashing it: a configuration at the
default scope hashes as before, with or without conditions.

`run-experiment` writes `lfq_size_factors.tsv` at the experiment root under every scope (docs/15):
one row per run with its condition and the factor its features were divided by, so a viewer
need not derive the factors back from the tables. The manifest records
`experiment.lfq_normalisation` (`scope`, `method`, `size_factors`). Under
`quant.normalisation_lfq` the LFQ reads the stable-set quantities without size factors, the
table then lists 1 for every run, and `method` is `pre_normalised` (it read `none`, which is
what an experiment without any normalisation records). `mumdia report --experiment-dir` reads the LFQ tables
the experiment wrote, so a rewritten report keeps the scope it ran with.

The sample sheet (`--sample-sheet FILE`, `mumdia::sample_sheet`) is tab-separated with a
header: `file` (required; a path relative to the sheet's folder, or absolute), `name` and
`condition` (optional). Header names are compared without regard to case, blank lines and
lines starting with `#` are skipped, and a byte-order mark and every line end (`\n`, `\r\n`,
a lone `\r`) are accepted;
another column is ignored with a warning, and a file listed twice is refused. Without `--mzml`
the sheet lists the inputs in its row order. With `--mzml`, each input is matched to the row
with the same path, else the same file name without regard to case (two rows of that file
name are refused as ambiguous, and so are two inputs that match one row: a row labels one
run), and the sheet supplies names and conditions only; a row no
input matches is warned about. Two paths are the same without regard to `/` against `\`, to a
trailing separator (a Bruker run given as `A01.d/`) and, on Windows, to case. `name` is all or none: it then works as `--run-names`, under
the same rules, and an explicit `--run-names` wins over it as `--condition` wins over the
`condition` column.

Measured on the ProteoBench HYE modules (six runs each, A/B expected log2 human 0, yeast 1,
E. coli -2), recomputing the cross-run LFQ of one existing experiment per module under each
scope (`quant-lfq`, which `run-experiment` calls; scope `all` reproduced each experiment's
three LFQ tables byte for byte). Precursor rows are `normalised_<run>` quantities quantified
in at least two runs of each condition; CV is the median within-condition CV of the linear
quantities; protein rows are `lfq_maxlfq.parquet` groups of one species in at least two runs
of each condition:

| module | scope | precursor median log2 A/B human / yeast / E. coli | equalised median abs. error | median CV | protein median log2 A/B human / yeast / E. coli | protein equalised error | protein median CV |
|---|---|---|---|---|---|---|---|
| Orbitrap AIF | none | -0.054 / 0.874 / -1.612 | 0.269 | 0.320 | -0.055 / 0.824 / -1.442 | 0.287 | 0.297 |
| Orbitrap AIF | all | -0.096 / 0.841 / -1.661 | 0.262 | 0.174 | -0.097 / 0.789 / -1.504 | 0.285 | 0.094 |
| Orbitrap AIF | condition | -0.044 / 0.892 / -1.612 | 0.263 | 0.172 | -0.046 / 0.841 / -1.450 | 0.279 | 0.093 |
| Astral | none | -0.025 / 0.795 / -1.632 | 0.280 | 0.139 | -0.023 / 0.734 / -1.372 | 0.330 | 0.073 |
| Astral | all | -0.072 / 0.748 / -1.679 | 0.280 | 0.138 | -0.071 / 0.687 / -1.420 | 0.336 | 0.071 |
| Astral | condition | -0.025 / 0.795 / -1.632 | 0.280 | 0.138 | -0.023 / 0.734 / -1.373 | 0.331 | 0.071 |
| timsTOF diaPASEF | none | 0.030 / 0.893 / -1.820 | 0.178 | 0.085 | 0.030 / 0.881 / -1.769 | 0.151 | 0.048 |
| timsTOF diaPASEF | all | -0.029 / 0.834 / -1.880 | 0.177 | 0.085 | -0.030 / 0.822 / -1.828 | 0.155 | 0.048 |
| timsTOF diaPASEF | condition | 0.029 / 0.892 / -1.821 | 0.178 | 0.085 | 0.029 / 0.880 / -1.770 | 0.151 | 0.048 |

On the Orbitrap AIF runs, whose replicates differ in loading by up to 0.85 log2, `none` keeps
that difference (CV 0.32 against 0.17) and `condition` removes it as well as `all` does. On
all three modules `all` moves the A/B ratio of every species by one amount, -0.04 to -0.06
log2, because the species that change pull the median of ratios (above);
`condition` leaves the between-condition ratio as measured, so the human ratio stays where the
raw quantities put it. Whether that is closer to the expected ratio then depends on the
species: the shift of `all` brings E. coli nearer -2 and yeast further from 1, so the
equalised precursor error is within 0.002 between the two on every module, and the protein
error is 0.006 lower under `condition` on AIF and Astral and 0.004 lower on diaPASEF. The
factors of `condition` equal the within-condition median-of-ratios estimate over complete
ions to 4e-15 log2, and differ by at most 0.023 log2 (AIF) from the alignment of
`bench/make_proteobench_submission.py --quantity aligned`, which also uses the ions missing in
some replicates of a condition.

### Cross-run normalisation (`quant_norm.rs`, `quant.normalisation`)

`peptide_quant.quantity` is a raw area. A run that was loaded or sprayed more carries
larger quantities for every precursor, and the deviation depends on retention time.
`quant.normalisation = "stable_set"` (the default since 2026-11-07; previously `off`)
estimates one log2 shift per run as a
function of retention time, after per-run quant in `run-experiment`, or on existing
tables with `mumdia quant-normalise --inputs ... --outputs ... --shifts-out ...`. The
estimator (`quant_stable.rs`) follows the per-run retention-time curve of a stable set of
ions, selected by their profile across the runs. An ion is one `(peptidoform, charge)`, with
log2 quantity `y` in a run; duplicate rows of one ion in a run keep the largest quantity.

1. Deviations are leave-one-out. The reference of an ion in run `j` is the median over the
   other runs of `y - s_r(rt)`, given at least `max(2, ceil(n_runs / 2)) - 1` other runs.
   The deviation is `y_j` minus that reference, so a run never enters its own reference.
2. A first pass fits every run on the deviations of all its ions (step 4).
3. Three passes then select a stable set first. The complete ions (quantified in every run
   that has at least 200 quantified ions; a blank or a failed injection, which step 4 never
   fits, does not decide which ions are complete, where it used to leave none and with them
   no shift for any run)
   give `D = (y - s)` less the ion's mean over the runs. The most abundant half by mean
   `y`, less the 5% with the largest `|D|`, gives the principal components of the run space.
   Every composition effect of a design with `G` sample groups lies in a `G - 1`
   dimensional subspace of it. The dimension `k` is the number of eigenvalues above 3
   times their median (at least 1, at most `n_runs - 2`), or `normalisation_rank`, which
   `run-experiment` checks against the same bound before it searches. In that
   subspace, a mean shift from the coordinate median finds the largest population: a
   Gaussian kernel of bandwidth `sigma` (the per-element residual SD outside the
   subspace), cut at 4 bandwidths, 200 steps at most. The stable ions are the complete ions
   within `2 sigma` of it. A pass that finds fewer than 200 stable ions can fit no run: it
   keeps the curves of the pass before it (the first pass, on every ion, when no stable set
   is ever large enough) and the shifts report records `stable_set_kept_earlier_curves`.
   Without a residual spread (`sigma` 0, runs that agree exactly) or with no ion inside
   the kernel's cut, the mean shift stays at the coordinate median.
4. Per run, on the fit ions. With fewer than 200 the run is not shifted. The global shift
   is the median deviation. The curve takes the median deviation of `min(20, n / 200)`
   equal-count retention-time bins at their median retention time, smoothed 1/4, 1/2, 1/4
   when there are 3 or more bins, and is linear between the bins and constant beyond them.
   With fewer than 2 bins the run takes the global shift, and so does a row without a
   retention time.
5. The fitted runs' global shifts are centred on their mean.

`quantity_normalised = quantity / 2^shift`. The shifts report records, for each pass after
the first, `k`, the eigenvalues, `sigma`, and the complete and stable ions. The bin count
(20) and the minimum (200) are fixed. `quant-normalise` runs `stable_set` also when
`quant.normalisation` is `off`. The estimator knows no conditions or species, so it cannot
remove an offset that every ion of one condition shares, whatever its species.

`peptide_quant` and the `quantity_<run>` columns of the experiment `peptides.tsv` are not
changed. A single-run `run` writes no normalised table and warns. Off, nothing is written
and no key enters the canonical configuration.

The automatic `k` is the rule the method was confirmed with, and it is fragile. On every Q
Exactive AIF set it chose 2 under the pattern rules, where the design has two conditions.
The stable set then shrank from about 37,500 to 7,800 ions, and part of the AIF run offsets
was taken for composition. Fixing `k` at `G - 1 = 1` (`normalisation_rank = 1`) lowered
the AIF median CV under `pattern_fit` from 0.155 to 0.142 (post hoc); the other sets moved by
at most 0.001. Setting the rank needs the number of sample groups, but not which run belongs
to which. The estimate assumes that the largest population of ions is unchanged. On Low
Input the human background changes by +0.263 log2, and the method still moved the human
median toward it (-0.13 to -0.03) and improved every score there. On Generation Beta 250 pg
it removed a -0.30 human offset of condition A, which exposed the compression of the
E. coli ratio that the offset had hidden.

Measured on the same fixed identifications as the pattern rules (table under
[Profile-centred window and pattern fit](#profile-centred-window-and-pattern-fit)). Under
`pattern_fit`, the stable set moved the global error from 0.205 to 0.191 on Astral, from
0.163 to 0.153 on AIF, from 0.413 to 0.336 on Low Input and from 0.376 to 0.238 on
Generation Beta 250 pg A/B, and the AIF median CV from 0.326 to 0.155. On the default rule
it took the AIF CV from 0.321 to 0.152.

The cross-run MaxLFQ keeps reading `quantity` with its median-ratio factors unless
`normalisation_lfq = true`, because the method was measured on precursor quantities only.
With it, MaxLFQ reads `quantity_normalised` with `NormalizeMethod::None` in place of
`quantity` with `MedianRatio`. Status: benchmark-gated. It changes reported normalised
quantities only, never an identification.

### Second pass (`mbr.strategy = second_pass`, the default since 2026-10-13)

`run-experiment` matches between runs by searching every run a second time on an
empirical library of the first pass. Nothing is transferred: every identification of the
second pass is a search hit of its own, scored against its own decoys.

1. **First pass.** The per-run chains and the pooled rescore run as before; the pooled
   scored table goes to `first_pass/scored_combined.parquet`.
2. **Empirical library** (`second_pass::build_library`, `second_pass/library/`). Entries
   are the target precursors the first pass accepts experiment-wide
   (`precursor_q <= mbr.q_anchor`, default 0.01). Each entry keeps its library row and
   fragments, and takes the library decoy paired with it (`second_pass::plan_rows`): within
   `(base_peptide_id, charge)` and, inside it, within one modification composition (the
   sorted mass deltas of the peptidoform), so a pair shares its precursor m/z, isolation
   window and modification class. Inside a composition a target takes the decoy that shares
   its `peptidoform_id` (the imported libraries' pairing: the decoy row is a copy of the
   target's); a native library's decoy has its own `peptidoform_id`, and its rows pair by
   rank, each side ordered by `(peptidoform_id, candidate_id)`: the positional isomers of one
   composition. Up to 0.16.0 the rank ran over the whole group, which assumed that a target's
   and its decoy's modforms are enumerated in the same order. With two variable
   modifications they are not, because the decoy is the reversed sequence and its candidate
   sites come in the other order: for `MSPEPTIDEK` with Oxidation (M) and Phospho (S) the
   target's forms are unmodified, oxidised, phosphorylated and the decoy `EDITPEPSMK`'s
   unmodified, phosphorylated, oxidised, so the phosphorylated target took the oxidised
   decoy, 64 Da away, and gave it its retention time. With one variable modification, and on
   an imported library, both rules give the same pairs (four imported libraries, 2M targets
   each: every target paired, every pair the shared-id pair, every pair at the same
   precursor m/z). A pair that shares a composition and still differs in precursor m/z by
   more than 0.001 is logged. Both members get the entry's consensus retention time as
   `predicted_irt`; nothing else differs from the first pass's library.
3. **Consensus retention time.** Every run's confident apexes (`run_psm_q <= q_anchor`,
   target, the row with the lowest `run_psm_q` per run and precursor) are mapped onto the
   run with the most of them by a monotone binned-median curve: the pairs a run shares with
   the reference, sorted by the run's apex, cut into 80 equal-count bins, the median of each
   side per bin, the reference side made non-decreasing, linear in between and linearly
   extrapolated past the outer bins, along the slope from the outer bin's median to the
   median of the first bin at least 20 shared pairs inward (the next bin from 1,600 shared
   pairs on). A run sharing fewer than 200 precursors with the reference keeps its own scale
   (`runs_unaligned` in `empirical_library.json`). The consensus is the median of the mapped
   apexes; an entry accepted experiment-wide but in no single run takes its winning row's
   apex, mapped by that run's curve.
4. **Second pass per run** (`second_pass/<run>/`). From the run's converted spectra (not
   converted again): a seed against the empirical library, loaded once for every run; the
   run's own retention-time calibration on that seed; extract, features and compete. The
   fragment-rarity prescreen is off: the library is already the screened set. The extract
   support gate is `mbr.second_pass_gate_support_min` when that is set (0 = no support
   gate in the second pass only). Unset, it is 0 when a run carries per-peak 1/K0 (the
   diaPASEF default: there the gate rejected second-pass precursors at their first-pass
   apex, docs/35 section 16), and `extract.gate_support_min` otherwise. Runs are
   scheduled as the first pass's are (`experiment.parallel_runs`).
5. **Pooled rescore** of the second pass into the experiment's `scored_combined.parquet`,
   with shadow demotion against the empirical library's fragments and each run's
   second-pass `psms_extracted` (the 1/K0 term, `rescore.shadow_im_tolerance`). The split,
   the per-run quantification, the cross-run LFQ and the report read it. Its rescore
   prefilter is `rescore.prefilter_keep_decoys`, or `mbr.second_pass_prefilter_keep_decoys`
   when that is set (0 = no prefilter in the second pass only; docs/35 section 16).
6. **Diagnostics** (`second_pass::diagnose`). Against the first pass, at
   `run_psm_q <= q_anchor`: per run the targets each pass accepted, the new ones, and the
   dropped ones inside and outside the library; and the accepted decoys per accepted target
   in each entry's anchor runs (where the first pass accepted it) and in the other runs.
   Logged on every experiment; on an experiment with ion mobility also written to
   `empirical_library.json` (`diagnostics`, docs/15). A second-pass identification is a
   search hit and never carries `is_transferred`.

**The library cut is also the report cut.** Nearly every false entry the library admits
comes back in the second pass: in an entrapment test on the IM branch, 113-114 of 125
reportable false library entries were reported again. Raising `mbr.q_anchor` above 0.01
therefore loosens the reported FDR, not only the library, and `Config::validate` warns.

**Quantification trace pad** (every run, 3D or 4D). The second-pass RT window is narrow
around the consensus retention time, and extract records traces only inside it, so a fixed
integration window and its baseline flanks around an apex near the edge are clipped. Extract
records the traces `pad` seconds further on each side, `pad` = (the largest integration
half-width, `quant.fixed_scan_halfwidth`, or `quant.fixed_window_s` in seconds, plus
`quant.baseline_flank_scans` under `baseline_subtract`) x the run's cycle time (the median
spacing of one isolation window's scans). Apex choice, the gate, the peak claim and
`psms_extracted` see only the window; a padded hit takes no part in a peak claim. The features
stage cuts every trace back to the window (`params.trace_pad_s` in the chromatograms' report,
`rt_lo`/`rt_hi` of `psms_extracted`), so the features are those of the unpadded table; only
quantification reads the pad. The cut-back compares retention times in f32, while extract decides
in f64 what is inside the window, so a pad point that lies just outside a bound but rounds onto
the f32 bound is stored one f32 step outside it (about 1e-4 s). Until 2026-10-25 such points were
read as inside, and 1 to 55 feature rows per run differed from the unpadded table (ProteoBench
Astral 3-11 of about 135,000, diaPASEF 28-55 of about 144,000), which changed the classifier's
training data and so the scored tables by seed-level amounts. It needs `extract.emit_rt_window` (on by default; without it the
run is not padded, with a warning) and is not applied under a two-pass co-elution peak claim.
The pad was applied on runs with 1/K0 only until 2026-10-25. Without it, on the six ProteoBench
Astral runs (0.8.0, second-pass `w_rt` 4.5-12.7 s per run against about 9.8 s that a +-3-scan
window needs), 2-29% of the condition A quantities and 90-91% of the condition B quantities
were integrated over fewer than the 7 samples the default window asks for; on the Orbitrap
AIF runs 0.2% were. The pad changes the second pass's chromatograms and quantities on 3D data,
and nothing upstream of them.

#### On runs with ion mobility (diaPASEF)

The second pass runs on diaPASEF input as on any other (the refusal of earlier releases is
lifted). Two additions apply only where the data carry 1/K0; a 3D experiment's library,
windows and summaries are those described above. The quantification trace pad above applies
to both, and retrace records the padded traces as extract does.

- **Consensus 1/K0.** Each confident apex of step 3 also has an apex 1/K0, joined from the
  run's first-pass `psms_extracted` on `(candidate_id, selected_peak_rank)` (after retrace,
  the re-picked value), through the ordered-map join the shadow demotion uses. Every run is
  moved onto the retention-time reference run by its median offset (reference minus run) over
  at least 200 shared precursors, then the entry takes the median. A run sharing fewer keeps
  its own scale. An entry with no confident run carrying a 1/K0 takes its winning row's,
  moved by that run's offset; an entry with no finite value keeps the library's
  `predicted_im`. The decoy takes its target's value, as it takes its retention time, so
  within every pair the precursor m/z, `predicted_irt` and `predicted_im` are equal. A
  library without `predicted_im` keeps its schema, with a warning: a 1/K0 window the first
  pass never had is not introduced here. The offsets go to `empirical_library.json` (`im`).
- **1/K0 window floor.** Calibrated against a consensus 1/K0, a run's `w_im` falls far below
  the first pass's (to the run-to-run alignment error, about 0.008-0.010), and the 1/K0 gate
  then rejects reproducible rows: the gate tests each fragment centroid, which scatters over
  its ion's mobility peak, against a window sized for a median over all fragments. The
  fitted width is therefore widened by the fragment half-width in quadrature,
  `hypot(w_im, 0.021)`, and capped at the run's first-pass `w_im` (from its first-pass
  `cal.json`); a fit wider than that is kept. `cal.json` records the rule, the fitted width
  and the source (`im_window_floor`). No configuration key: a run without a first-pass
  `w_im` (every 3D run) is unchanged. Through 0.16.0 the floor was the first-pass `w_im`
  itself, measured at 0.033-0.034; the decoy-corrected sizing and the 1.3 multiplier have
  since taken first-pass windows to 0.05-0.07 on low-input runs, where that floor left the
  second pass little 1/K0 specificity. The new rule is not yet measured: it needs the
  multi-run diaPASEF entrapment and the first-pass-floor arm (docs/35_diapasef.md section
  14, T9).

Retrace runs in the second pass as in the first. The second pass reuses the first pass's
run plan (`experiment.parallel_runs`). No diaPASEF measurement of the second pass is
reported here yet; the comparisons planned for it (consensus against calibrated library
1/K0, the first-pass floor against a fixed one, multi-run entrapment) are listed in
docs/35.

Fallbacks, each logged, after which the first pass is copied to the root and is the
result: the first pass accepted no target; the second pass extracted no decoy (it cannot
estimate an FDR; the synthetic smoke fixture is this case). The manifest records the
strategy as `SecondPass-not-applied`, and `experiment.second_pass` is `null`. `mbr.strategy
= none` runs the first pass only.

**Measured** (2026-10-13; the second pass as a script on the engine's own stages, the
first pass the merged-main defaults):

| pool | per-run IDs at 1% | null |
|---|---|---|
| ProteoBench Astral entrapment, 3 runs, 3 NN seeds | 79.8k -> 86.2k (+8.0%) | combined entrapment FDP 0.91-0.98% -> 0.65-0.76% per run; precursor level 91.4k at 0.95% -> 91.2k at 0.94% |
| 22 HeLa QC runs on a human + yeast + E. coli library | 350,450 -> 409,507 (+16.9%) | species FDP 1.42% -> 0.80% (I/L-ambiguous entrapment excluded; 1.80% -> 1.18% with it) |
| 216 single cells + 24 blank wells (one plate) | Cell_A +56.8%, Cell_B +53.5% | decoy fraction 0.97% -> 0.98%; CAM-modified share (no alkylation) 0.089% -> 0.035%; 0 targets and 0 decoys in the 24 blanks |
| 22-run HYE mixture | proteins in >= 2 runs per condition 4,366 -> 5,298 | see the known gap |
| 6-run Orbitrap AIF HYE | 82.2k -> 90.0k (+9.4%) | decoy fraction 1.00% in both |

The same two entrapment pools through this implementation (`run-experiment` with the
defaults of this branch, `mbr.strategy` left at its default, 2026-10-13):

| pool | per-run IDs at 1% | null | wall clock, both passes |
|---|---|---|---|
| ProteoBench Astral entrapment, 3 NN seeds | 79.7k -> 85.9k (+7.8%) | entrapment FDP 0.93-1.03% -> 0.67-0.78% per run; precursor level unchanged | 21 min (32 threads) |
| 22 HeLa QC runs, human + yeast + E. coli | 369,273 -> 422,928 (+14.5%) | species FDP 1.34% -> 0.81% (I/L-ambiguous excluded) | 30 min (48 threads) |

The engine's HeLa first pass is above the script's (350,450) because it includes the
`multihead_anchors = auto` bootstrap; the second pass's relative gain and FDP agree.

The entrapment and species nulls see the false entries the first pass carries into the
library and anything the second pass invents. The blank wells see a precursor reported
where nothing is: 28k target and 27k decoy rows searched, none at 1%. The 438 blank targets
that score above the cells' 1% threshold (against 8 decoys) sit a median 7.6 s from their
consensus retention time and are the most widespread precursors (found in a median 211 of
216 cells): carryover, not target-likeness. Blanks carry no seed anchors and run with the
fallback window, so they do not test a narrow window around an absent precursor; the
species entrapment does.

Cost: the second pass searches a library of the experiment's accepted precursors only, so
it is a fraction of the first: 3 min for the three ProteoBench runs, 2.4 min for the 22
HeLa runs (first pass 19.5 min), 24 min per file plus a 7 min pooled rescore for the 240
plate runs (first pass rescore 63 min).

**Known gap: ratio compression.** The second pass reports precursors in runs where they
are weak, and quantification integrates those weak signals with their interference, so
the ratios compress. On the HYE mixture the median CV improves (0.255 -> 0.245) but the
median absolute ratio error rises (0.238 -> 0.252) and E. coli log2 A/B moves from -1.71 to
-1.48 (expected -2); on the AIF set from -1.58 to -1.40. These are true identifications;
the limitation is in quantification. The label-blind cross-run levers
([Cross-run fragment selection and background](#cross-run-fragment-selection-and-background))
target this compression; they are measured on diaPASEF only and are not yet tested on these
pools.

**First-pass evidence flag (`mbr.first_pass_flag`, opt-in).** The compressed values are
concentrated in the conditions where no run of the condition has a first-pass
identification: there every value is a second-pass identification at the detection limit.
With the key on, each run's `peptide_quant` gets a Boolean `first_pass_id` (schema v3): true
where the row's precursor had a first-pass identification in that run (`run_psm_q <=
mbr.q_anchor`, target; the same pairs `second_pass::diagnose` calls anchor runs). The flag
is mapped through the empirical library's `entry_of`, so it is exact under any competition
key. It changes no identification, q-value or quantity; the manifest records it under
`experiment.first_pass_flag` (`run_psm_q`, flagged candidates per run). The engine has no
condition design, so the condition-level filter itself is `bench/quant_condition_gate.py`:
given a run-to-condition map it keeps a (precursor, condition) group's values only when at
least one of its rows is flagged. On fixed identifications a filter of this kind removes
12-15% of the finite A/B ratios of a ProteoBench HYE experiment and about 30% of the E. coli
ones while the ProteoBench ion count falls by 3-5%, and a cut of the same size by lowest
abundance reproduces 46-102% of its gain. It is a reporting operating point with fewer
quantified ions, to be compared with other results at a matched number of finite ratios,
not a better quantification. Not yet measured through the engine column.

### mbr (rescuable-tier transfer, removed in 0.15.0)

`mbr.strategy = rt_transfer` (`empirical_library` and `full` were read as it) ran a
transfer worker after the pooled rescore instead of the second pass. It accepted an
already extracted, sub-threshold candidate on retention-time agreement alone, against a
permuted-RT null. Measured on the same pools on 2026-10-13: ProteoBench +3.6% per run, with
the transfers themselves at 2.3-2.7% combined entrapment FDP and the per-run FDP rising
from 0.97% to 1.03%; on the single-cell plate +50% per cell with the CAM-modified share of
the transfers 4.4x that of the direct identifications. Transfers with low support (the
precursor confident in 2-5 of 240 runs) carry most of the excess, and on ProteoBench those
with an own `run_psm_q` above 0.5 (33% FDP). It was removed in 0.15.0, together with the
`mumdia mbr` command, `scripts/mbr_worker.py` and `MUMDIA_PYTHON_MBR`. A configuration
that names the strategy is refused; `mbr.min_anchor_runs`, `mbr.q_transfer`,
`mbr.consensus_corr_min` and `mbr.python` still parse and do nothing.

### report (`report.rs:49`, `run`)

Reads the scored table columns `peptidoform`, `charge`, `protein`, `label`,
`peptide_q_value`, `protein_group`, `pg_q_value`, `score`. Builds two quant lookup
maps: peptide quant keyed `(peptidoform, charge)` (`report.rs:61`), protein quant keyed
`protein_group` (`report.rs:73`). Peptides: sort rows by `peptide_q_value` ascending,
keep the first (best-q) row per unique `(peptidoform, charge)`, targets only with
`peptide_q_value <= q_threshold` (`report.rs:101`). The row unit is the precursor
(peptidoform + charge), not the stripped sequence; `strip` (`report.rs:24`) removes a
`DECOY_` prefix and bracketed/parenthesized mod blocks for the `stripped_sequence`
column only, and a separate stripped-sequence count is logged. `q_value` is printed at
6 decimals, `score` at 4, `quantity` via `qcell` (1 decimal, empty on NaN,
`report.rs:39`). Proteins: sort by `pg_q_value`, unique non-empty protein groups,
targets with `pg_q_value <= q_threshold` (`report.rs:137`). Returns `(n_precursors,
n_protein_groups)`.

Both reports read the scored table in two passes (`printable_rows`). Pass 1 reads
`label` as a bit per row, the transfer flag, and the q columns a row can be printed on
(`peptide_q_value` and `pg_q_value`, plus `run_psm_q` for the experiment report's
`n_runs`) as a fold, and keeps the targets that are transferred or at the threshold on
one of them. Pass 2 reads the printed columns for those rows only (`TableFile::str_rows`
and its siblings). The sorts and loops then run over the kept rows in file order, and a
stable sort of that subsequence gives exactly their order in the stable sort of all
rows, so both TSVs are byte-identical to the one-pass report's
(`the_two_pass_reports_write_the_one_pass_bytes`). The one-pass read held four string
columns for every row, estimated at about 55 GB and a billion allocations on the
258.75M-row pooled immunopeptidomics table, to print about 10^5 rows; pass 1 holds 3
bytes a row. A NULL in a required column is still refused wherever it is.

This is a hybrid identification report: `peptides.tsv` has precursor-shaped rows
but is filtered and labeled with peptide-level q. It is neither a stripped-peptide
table nor a `precursor_q`-controlled precursor table; that table is `precursors.tsv`,
which pass 1 reads by adding `precursor_q` to the fold. Every loop filters on its own q
before it prints or deduplicates and the sorts are stable, so the other two files keep
their bytes (the identity test writes `precursors.tsv` too). Report filtering is also
independent of `quant.q_filter`, so a report row can legitimately have a blank
quantity when quant excluded it or marked it nonquantifiable. Use
`peptide_quant.parquet`/`protein_group_quant.parquet` for numerical analysis:
Parquet retains nullable f64 precision and status/bounds, while TSV quantity is a
presentation value rounded to one decimal.

### audit (`audit.rs:64`, `run`)

The search space is every library precursor (`candidate_id`, `peptidoform`, `charge`,
`label`, and `protein` when an entrapment substring is given). Survivor sets are built as
`HashSet<u32>` of `candidate_id` from `psms` (extracted), `competed`, and `scored`; scored
also yields `q_by_cid`, read from `precursor_q` (the unit the `passed_precursor_fdr` label
names; the PSM `q_value` only on an older table without that column, recorded as `q_unit`
in the metrics JSON; docs/29 #16) and, when the table has `peptide_q_value` (a present
column of the wrong type is an error), `pepq_by_cid`. `rescore` writes the peptide q to
each base peptide's winning row only and 1.0 to its other charge states and modforms, so a
target reads the q of its base peptide's winning target row (`report::peptide_winner_q`,
the rule `precursors.tsv` uses) and a decoy keeps its own cell. A scored table with more
than one `source` is refused: the audit keys on `candidate_id`, so a pooled table would
attribute one run's fate to every run. A `run-experiment` split table is no substitute:
its grouped q columns are experiment-wide, on one winning row across all runs (the per-run
unit there is `run_psm_q`), so a precursor accepted in every run would fail the gates in
all runs but its winner's. The audit is valid on a single-file `run` output. Extract
writes no per-candidate table, so every extract-stage loss is
`DID_NOT_SURVIVE_EXTRACTION`. For each candidate the earliest rejection reason is assigned
along the ladder:
- not in `extracted` -> `DID_NOT_SURVIVE_EXTRACTION`;
- extracted but not in `competed` -> `OUTCOMPETED_BY_DECOY` (decoy) or
  `OUTCOMPETED_BY_TARGET` (target);
- competed but no row of the scored table -> `PREFILTERED_BEFORE_RESCORE`: the rescore
  prefilter (`rescore.prefilter_keep_decoys`) removed it before the classifier, so it has no
  q-value to fail (it read `FAILED_PRECURSOR_FDR` before);
- scored but `q > q_threshold` -> `FAILED_PRECURSOR_FDR`;
- passes precursor but fails peptide q -> `FAILED_PEPTIDE_FDR` (the precursor gate stands
  in when the table has no peptide q);
- else `REPORTED` for a target and `REMOVED_DURING_REPORTING` for a decoy, which the report
  never writes.

The waterfall counts per reason and is logged sorted by descending count
(`audit.rs:220`); `<out>.metrics.json` records the fields listed under
`## Inputs and outputs`. This stage never re-runs compute and never mutates a pipeline
output, so it is safe to run after any search. In the `run` orchestrator the stage is
invoked only when `extract.emit_candidate_audit` is set, with the report's
`quant.q_threshold` (so `reported` agrees with the TSVs of the same run), `run_id = out_dir`,
and no entrapment substring; standalone, `mumdia audit` takes those as CLI args (`--q`
0.01 by default). `run-experiment` runs no audit and warns when the key is set.

`RejectionReason` (`rejection.rs:22`) is a 12-variant enum with a stable
SCREAMING_SNAKE_CASE `code()` (`rejection.rs:50`). The variants are declared in pipeline
order (search space, candidate generation/pruning, extraction, ranking, competition,
FDR/reporting); `audit.rs` tests the stages in that order and keeps the first loss.

## Key types and functions

| name | file:line | what it does |
|---|---|---|
| `QuantParams` | quant.rs:21 | inputs/outputs + `&QuantConfig` for the quant stage |
| `trapezoid` | quant.rs:38 | f64 trapezoidal integral of one trace; single point = raw intensity |
| `trapezoid_window` | quant.rs:53 | trapezoid restricted to `[lo,hi]`; empty window = 0 |
| `peak_window` | quant.rs:80 | summed-XIC apex (co-elution rule) + descent-walk window |
| `passes_quant_filter` | quant.rs:177 | accept a scored row: non-decoy (`label != "decoy"`), finite q, q <= threshold |
| `summarize_fragment_areas` | quant.rs:185 | top-N positive fragment sum + quant_status; missing/zero -> null |
| `add_protein_base_quantity` | quant.rs:220 | record one base peptide's max quantity for protein rollup |
| `rollup_protein_bases` | quant.rs:238 | TopNSum/Sum over unique quantifiable base peptides |
| `quant::run` | quant.rs:259 | full quant stage |
| `run_lfq_combine_grouped` | quant_lfq.rs | build the protein-by-run matrix for `quant-lfq` |
| `size_factors` | quant.rs:753 | per-run normalization factors (MedianRatio/Median/None) |
| `lfq_profile` | quant_lfq.rs:84 | MaxLFQ least-squares per-sample profile |
| `stats::median_or` | stats.rs | the shared in-place median (a given value for an empty slice) the profile and the size factors call |
| `solve_fixed` | quant_lfq.rs:28 | dense Laplacian solve, first var fixed at 0 |
| `ReportParams` / `report::run` | report.rs:13 / 49 | TSV writer |
| `base_sequence` | quant_lfq.rs | stripped sequence of a peptidoform, for the peptide-level LFQ groups and the report |
| `qcell` | report.rs:39 | quantity cell formatting (1 decimal; empty on NaN) |
| `AuditParams` / `audit::run` | audit.rs:28 / 64 | candidate loss ladder |
| `RejectionReason` | rejection.rs:22 | earliest-loss category enum (`code`) |
| `resolve_script` | sidecar.rs:20 | locate a worker script: an absolute dir as given, else next to the binary, and the CWD last |
| `run_worker` | sidecar.rs:217 | spawn `python <script> <args>`; error on non-zero exit |

## Configuration

**`QuantConfig`** (`config.rs:793`, defaults at `config.rs:822`), read by `quant`:
- `q_threshold` (0.01): peptide q cutoff for inclusion in the quant tables.
- `top_n_fragments` (3): fragments summed per peptidoform.
- `top_n_peptides` (3): peptides summed per protein group under `TopNSum`.
- `rollup` (`TopNSum`): `TopNSum` or `Sum` (`config.rs:706`).
- `bound_peak` (true): integrate over the detected window vs the whole trace.
- `peak_fraction` (1/6): descent threshold, fraction of apex height.
- `peak_grace` (1): consecutive sub-threshold scans bridged during the walk.
- `peak_window_mode` (`PerCandidate`) and `reliable_q` (0.001): parsed and part of the
  configuration hash, but `per_candidate` is the only value since `consensus` was removed
  in 0.15.0, and nothing reads `reliable_q`.
- `q_filter` (`PeptideQ`): which q column to filter on:
  `PeptideQ`/`PrecursorQ`/`PsmQ`/`RunPsmQ`. Use `PeptideQ`/`PrecursorQ` only
  after a single-run rescore, because the grouped columns are populated on group
  winners only (`grouped_q`). For experiment-wide rescoring, slice by
  `source` and normally use `RunPsmQ`; `q_filter` alone does not select the run.
  `run-experiment` ignores this field and forces `PsmQ` (`run_experiment.rs:498`).
- `fragment_selection` (`PatternFit` since 2026-11-07, previously `ObservedArea`):
  `ObservedArea`, `Predicted`, `CrossRun`, `PatternFit` or `PatternProfile`.
- `window_centre` (`Profile` since 2026-11-07, previously `Apex`): `Apex` or `Profile`, the
  profile-centred fixed window
  ([Profile-centred window and pattern fit](#profile-centred-window-and-pattern-fit));
  omitted from the canonical configuration at `Apex`, so a configuration setting the
  previous default keeps its hash.
- `baseline_subtract` (`"auto"` since 2026-11-07, previously `false`): `true`, `false` or
  `"auto"`, with `baseline_auto_zero_share` (0.7, omitted from the canonical configuration
  at its default) ([Default quantification recipe](#default-quantification-recipe)).
- `baseline_source` (`Run`): `Run` or `Experiment` (needs `baseline_subtract = true`).
- `fixed_scan_halfwidth_scale` (0, off): the per-candidate width of the cross-run step.
  The last two are omitted from the canonical configuration at their defaults, and all
  three cross-run values are described in
  [Cross-run fragment selection and background](#cross-run-fragment-selection-and-background).
- `q1_fragments` (false) and `q1_min_belonging` (3): quantification of ZT Scan
  DIA traces collapsed to Q1 cycles from the fragments that belong
  ([Quantification from the fragments that belong](#quantification-from-the-fragments-that-belong-quantq1_fragments-zt-scan-dia));
  each omitted from the canonical configuration at its default, and the second refused
  without the first.
- `q1_cycle_halfwidth` (`"auto"`: 4 for a ZT Scan search, 0 otherwise): the fixed window's
  half-width in Q1 cycles on spectra that record the sweep (docs/37_ztscan.md, section 6);
  omitted from the canonical configuration while unset or 0, refused without the scan form of the fixed window and with
  `fixed_scan_halfwidth_scale`.
- `fixed_scan_halfwidth` (`3`): half-width in MS2 scans (`2h + 1 = 7` scans) for `window_centre = profile`.
- `normalisation` (`stable_set`): cross-run RT-dependent normalisation (`stable_set` or `off`, emitting `peptide_quant_normalised.parquet` and `recipe_<run>` in `precursors.tsv`).
- `normalisation_lfq` / `normalisation_scope` (`off` / `"all"`): whether `quant-lfq` reads normalised tables and which species/subset scope fits `stable_set`.
- `pattern_source` (`predicted`): the fragment intensities read as the library pattern after
  a second pass ([Pattern source](#pattern-source-quantpattern_source)).
- `trace_tol_scale` (`"auto"`: 1.4 in a 3D `run-experiment` under the signal-to-noise rule,
  1 otherwise): the fragment tolerance of the traces quant integrates, as a multiple of the
  one `extract` matched with; 3D spectra only, identifications unchanged
  ([Trace tolerance](#trace-tolerance-quanttrace_tol_scale)).
- `trace_tol_min_snr` (`4`; 0 is off): the signal-to-noise rule; weak precursors keep the
  learned tolerance and take a lower noise floor in the pattern fit
  ([The signal-to-noise rule](#the-signal-to-noise-rule-quanttrace_tol_min_snr)).
- `huber_two_sided` (`true`): the pattern rules down-weight a sample or an area below the
  model as one above it ([Two-sided Huber](#two-sided-huber-quanthuber_two_sided)).
- `profile_centre_scaled` (`true`): `window_centre = profile` scores candidate shifts with
  `sqrt(pred) * inten^0.25` instead of raw intensity
  ([Scale-invariant profile window centering](#scale-invariant-profile-window-centering-quantprofile_centre_scaled)).
- `pattern_coelution_weight` (`true`): modulates Level-2 fragment weights by fixed cross-run
  co-elution correlation `0.35 + 0.65 * clamp(pc_bar, 0, 1)`
  ([Cross-run co-elution fragment weights](#cross-run-co-elution-fragment-weights-quantpattern_coelution_weight)).
- `pattern_elution_kernel` (`flat_top`; `off` for uniform trapezoid): integrates winsorised
  pass-2 traces with a symmetrised Nyquist-safe flat-top 3-scan core elution kernel
  ([Flat-top cross-run elution kernel](#flat-top-cross-run-elution-kernel-quantpattern_elution_kernel)).
- `pattern_edge_baseline` (`true`): subtracts a damped two-sided edge baseline adjusted for
  `g_sym[0]` from winsorised pass-2 traces before integration
  ([Two-sided edge-baseline subtraction](#two-sided-edge-baseline-subtraction-quantpattern_edge_baseline)).
- `quant_confidence` (`true`): writes per-cell `quant_confidence` in `(0, 1]` (`peptide_quant`
  v5, `peptide_quant_normalised` v2, `precursors.tsv`, `precursors_long`) using 10
  pure-quantification diagnostics and a Bayesian first-pass/MBR power gate without altering
  quantities
  ([Quantification confidence](#quantification-confidence-quantquant_confidence)).
- `fragment_detail` (`false`) and `interference_envelope` (`false`): diagnostic `fragment_quant.parquet` export and opt-in apex-outward interference envelope.

**`quant-lfq`** takes no config struct; `--method` (maxlfq/directlfq) and `--normalize`
(median_ratio/median/none, parsed by `NormalizeMethod::from_token`, `config.rs:754`)
are CLI args. Default normalize is `median_ratio`.

**Cross-run normalisation** (`quant.normalisation`, default `stable_set` since 2026-11-07,
or `off`) and its settings `normalisation_rank` (unset, automatic) and `normalisation_lfq`
(false) are read by `run-experiment` and `quant-normalise`; `normalisation` is omitted from
the canonical configuration at `off`, the other two at their defaults. See
[Cross-run normalisation](#cross-run-normalisation-quant_normrs-quantnormalisation).

**`MbrConfig`** (`config.rs:873`, defaults at `config.rs:898`): `strategy` (`None`;
`MbrStrategy`), `q_anchor` (0.01), and `min_anchor_runs` (2), `q_transfer` (0.01),
`consensus_corr_min` (0.0) and `python` (None). The last four configured the rescuable-tier
transfer, removed in 0.15.0; they still parse, so the configuration hash does not move, and
`validate()` warns that they do nothing.

**report** takes `q_threshold` (`--q`, default 0.01) and optional quant table paths as
CLI args; no config struct.

**audit** takes `q` (0.01), `run_id` ("run"), `entrapment_substr` ("") as CLI args.

## Invariants, determinism, gotchas

- **Determinism.** quant uses `BTreeMap` for candidate iteration, the RT union axis,
  and f64 summation order; quant-lfq iterates `BTreeMap` keys and sorts medians in
  place; align iterates via `HashMap` but writes a fixed grid. The DeepLC fine-tune elsewhere
  is nondeterministic, but none of these stages depend on it.
- **quant units bug guard.** A collapsed `lo==hi` window would make `trapezoid_window`
  return a raw height (intensity, not intensity*seconds), mixing units against
  broad-peak peptides; `peak_window` widens to two grid scans to prevent this
  (`quant.rs:164`, test `peak_window_never_collapses_to_single_sample`).
- **Quant anchors at the identification apex.** Schema-v3 scored rows carry
  `apex_rt`; quant uses it and only falls back to XIC apex detection for legacy,
  missing, or non-finite values. Applied apex/bounds are emitted for QC.
- **Missing is not zero.** Nonquantifiable accepted IDs receive null `quantity`
  and an explicit `quant_status`. LFQ ignores null, non-finite, and nonpositive
  values.
- **Competition affects matrix completeness.** The default upstream
  `group_by = peptidoform_charge` keeps charge and modification siblings as separate
  precursors; `base_peptide` collapses them to one winner within each label, which
  changes the rescoring/FDR population and the matrix.
- **MS1 traces excluded.** `ms1_*` chromatogram rows are precursor channels and never
  enter peak detection or the top-N sum (`quant.rs:303`).
- **Grouped q columns are populated on group winners only.** `grouped_q`
  writes the computed q to the single best-scoring row of each
  group and 1.0 to every loser. This keeps a losing
  charge/modification sibling from inheriting the winner's q, but it means
  `peptide_q_value`, `precursor_q`, and `pg_q_value` are sparse. After an
  experiment-wide rescore each group has one winner across the whole experiment,
  so filtering or counting a single run's slice on one of those columns keeps
  roughly `1/n_runs` of the rows it should and is not a per-run number. The
  correct per-file PSM unit for a pooled rescore is `run_psm_q`.
- **`run-experiment` overrides `quant.q_filter`.** The experiment orchestrator
  splits the scored table by `source` (`run_experiment.rs:474-477`) and then sets
  `q_filter = PsmQ` for every per-run quant call (`run_experiment.rs:498`),
  because the downstream cross-run LFQ step assumes the pooled column. A
  configured value other than `psm_q` is logged as a warning
  (`run_experiment.rs:490-497`) and then ignored; no artifact records the
  substitution. Per-run quantities out of `run-experiment` are therefore gated on
  the pooled `q_value`, not on `run_psm_q` and not on the configured column.
- **How the per-run split tables are written.** A run's rows are contiguous in the
  pooled scored table (rescore appends each competed table in input order, and MBR
  keeps the order), so every row group whose `source` statistics hold one run is
  spliced into that run's `<run>/scored.parquet` as bytes, and only the boundary
  groups, at most `n_runs - 1` of them, are decoded, filtered and re-encoded
  (`split_by_source`). The per-run tables hold the same rows in the same order with
  the same values as the re-encoded split that was the only path before, so quant and
  the report are unchanged. Their bytes are not: a spliced group keeps the scored
  table's 1,048,576-row groups, so the content hashes `experiment_manifest.json`
  records for `scored[<run>]` differ from an earlier release's; they are computed
  while the tables are written. A table whose `source` column is nullable (the MBR
  worker's pyarrow output) is re-encoded as before, in 131,072-row groups.
- **`run-experiment` writes experiment-wide TSVs only.** `report::run_experiment`
  writes `peptides.tsv`, `precursors.tsv` and `proteins.tsv` at the experiment root,
  selected on the experiment-wide grouped q columns, and no per-run TSV. Take per-run
  identification counts from the split `<run>/scored.parquet` tables gated on
  `run_psm_q`, or read `n_runs`.
- **report row unit.** `peptides.tsv` rows are precursors (peptidoform + charge), not
  stripped sequences, but selection is by `peptide_q_value`, not `precursor_q`.
  `precursors.tsv` is the table selected by `precursor_q`. A separate stripped-sequence
  count is only logged. TSV quantity is rounded; use Parquet for quantitative work.
- **extract records no rejection reason.** `emit_candidate_audit` gates the `audit` stage
  of a single-file `run`; extract writes no per-candidate table, so the audit cannot split
  an extraction loss: `DID_NOT_SURVIVE_EXTRACTION` covers presence failures,
  matched-fraction failures and every gate rejection alike.
- **audit artifact resolution.** `peak_generated`, `peak_selected`, and
  `traces_extracted` are all set from the same `traces` flag (`audit.rs:170`) because
  the artifacts only record presence in `psms`; only a per-candidate table written by
  extract could split "no traces" from "traces but no accepted peak".
- **audit `reported` and `REPORTED` agree.** The `reported` bool is `rejection_reason ==
  REPORTED`: a target that passed the precursor and the peptide gate. A decoy that passes
  both is `REMOVED_DURING_REPORTING`, because the report never writes a decoy. The two
  gate columns (`passed_precursor_fdr`, `passed_peptide_fdr`) remain the diagnostics.
  Until docs/30 R7 the flag repeated the precursor gate alone, so a row could read
  `reported=true` next to `FAILED_PEPTIDE_FDR`, and a decoy could be `REPORTED`. A present
  `precursor_q` column of the wrong type is an error; only an absent column falls back to
  the PSM `q_value` (recorded as `q_unit`).
- **audit reason coverage.** `audit.rs` emits
  `DID_NOT_SURVIVE_EXTRACTION`, `OUTCOMPETED_BY_TARGET`/`OUTCOMPETED_BY_DECOY`,
  `PREFILTERED_BEFORE_RESCORE`, `FAILED_PRECURSOR_FDR`,
  `FAILED_PEPTIDE_FDR`, `REMOVED_DURING_REPORTING` (a decoy that passes every gate, which
  the report never writes), and `REPORTED`. The five finer extract codes of
  `RejectionReason` (`NO_FRAGMENT_TRACES`, `NO_VALID_FRAGMENTS`, `PEAK_NOT_SELECTED`,
  `RT_PRUNED`, `WRONG_ISOLATION_WINDOW`) have no producer.
- **report.json coverage is partial.** `quant` writes reports for
  `peptide_quant`, `protein_quant`, and emitted `fragment_quant`; the peak-bounds
  diagnostic gets none. `quant-lfq` writes no `report.json`; `audit` does
  (as `<out>.metrics.json`). Do not assume every artifact here has a sidecar
  report.
- **From the single-run `run` chain**, only `quant` (with fragment export, no peak-bounds,
  `run.rs:445`), `report` (`run.rs:484`), and the optional `audit` stage
  (`run.rs:430`) fire.
- **quant-lfq single input** reduces to the per-run sum; MaxLFQ/directLFQ have only
  synthetic-matrix unit tests, no real multi-run validation.

## How to extend / modify

- **New rollup or normalization strategy:** add a variant to `RollupMethod`
  (`config.rs:706`) or `NormalizeMethod` (`config.rs:737`) and a match arm in
  `rollup_protein_bases` (`quant.rs:248`) or `size_factors` (`quant.rs:758`). Keep
  defaults conservative and iterate `BTreeMap` in key order for determinism.
- **Quantifiability gate:** filter `summarize_fragment_areas` (`quant.rs:185`) on
  `n_fragments_used` or a minimum window width; emit the reason so `report` can surface
  low-evidence quantities.
- **Add an audit reason:** extend `RejectionReason` (`rejection.rs:22`) at its pipeline
  position, with a `code()` arm and a branch in the ladder; an extraction reason needs
  extract to record it per candidate first.
- **New quant artifact column:** add the `Col` in the relevant `write_table`
  (`quant.rs:487`/`519`/`558`), bump the schema version in
  `mumdia-core/src/schema.rs`, and update the consumer (`report.rs`, `run_lfq_combine_grouped`).
