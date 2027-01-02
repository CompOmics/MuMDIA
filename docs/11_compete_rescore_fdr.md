# compete, rescore, and FDR

> Part of the MuMDIA developer documentation (see docs/README.md).

## Purpose

This subsystem is the tail of the identification chain (Stage F). It turns the
per-PSM feature table produced by the `features` stage into a scored,
FDR-controlled result set. It has three parts:

1. **compete** (`mumdia compete`): within each competition group, resolve
   redundant candidates before target-decoy counting, so several plausible forms
   of one identification cannot each be counted as a discovery. Default behaviour
   keeps only the best-scoring candidate per group, and the default group is
   `peptidoform_charge` (true precursor level since 2026-09-06; `base_peptide`
   collapses the whole stripped peptide within one label; see "compete:
   grouping" below).
2. **rescore** (`mumdia rescore`): train a semi-supervised classifier over the
   competed PSMs of the whole experiment, produce a single discriminant `score`
   per PSM, and derive native target-decoy q-values at several aggregation
   levels (PSM, per-run PSM, precursor, peptide, protein group).
3. **fdr** (`crate::fdr`): the shared, stateless q-value kernels. Both
   `search-seed` and `rescore` call these; they are not a stage.

The design principle behind the sensitivity work is "preserve candidate evidence
until the workflow can make a well-calibrated decision". That is why every
non-default competition mode and the label rule keep decoys and redundant
variants alive so the rescorer and FDR have a valid null to work against.

## Files

| path | role |
|---|---|
| `rust/mumdia/crates/mumdia/src/stages/compete.rs` | `compete` stage: grouping, within-group competition resolution, competed table + optional audit |
| `rust/mumdia/crates/mumdia/src/stages/rescore.rs` | `rescore` stage: input concat, classifier dispatch, multi-context q-values, scored table |
| `rust/mumdia/crates/mumdia/src/rescoring.rs` | `percolator_lite`, the native semi-supervised linear rescorer (the `native_tda` path) |
| `rust/mumdia/crates/mumdia/src/fdr.rs` | q-value kernels: `target_decoy_q`, `entrapment_q`, `count_targets_at_q`, `validate_labels`, `ln_factorial` |
| `rust/mumdia/crates/mumdia-core/src/rejection.rs` | `RejectionReason` codes; compete's audit `rejection_reason` uses `code()` |
| `rust/mumdia/crates/mumdia-core/src/config.rs` | `CompeteConfig`, `CompetitionMode`, `CompeteGroupBy`, `RescoreConfig`, `RescorerKind` |
| `scripts/mokapot_worker.py` | Mokapot PIN sidecar (`RescorerKind::Mokapot`) |
| `scripts/nn_rescore_worker.py` | PyTorch MLP sidecar (`RescorerKind::NnTorch`); reads either the tab-separated PIN or the Parquet feature table |
| `scripts/entrapment_worker.py` | entrapment GBM sidecar (`RescorerKind::Entrapment`) |

## Inputs and outputs

### compete

Consumes the features artifact `psms_features` (path passed as `--features`),
plus its schema companion `<features>.schema.json` (read at compete.rs:46 via
`FeatureSchema::read`). Reads these columns (compete.rs:31-48): `candidate_id`
(u32), `label` (str), `base_peptide_id` (u32), `peptidoform` (str), `protein`
(str), `apex_rt`, `elution_lo`, `elution_hi` (f64), `precursor_mz` (f64),
`prelim_score` (f64), `peak_rank` (i32, defaulted to 0 when absent,
compete.rs:45), `charge`
(f64, only needed for `peptidoform_charge` grouping, read through the widening
getter `TableFile::f64_widening`), and every feature column named in the schema,
each Float32 or Float64.

Produces `psms_competed` (schema version 4, `artifact::PSMS_COMPETED`) at `--out`.
Column schema includes `candidate_id`
(u32), `peak_rank` (i32), `label` (str), `base_peptide_id` (u32), `peptidoform`
(str), `protein`
(str), `apex_rt`, `elution_lo`, `elution_hi` (f64), `precursor_mz` (f64),
`prelim_score` (f64), then every feature column in its storage width
(`features::feature_storage_type`): Float32, except the five
`features::F64_FEATURE_COLUMNS` (`charge`, `n_matched_fragments`,
`unique_fragment_count`, `peak_contested_frac`, `contested_frac`), which stay
Float64 because this stage or rescore reads them as f64 before any narrowing. A
features v2 table already stores them this way and its values pass through
unchanged. A v1 table stores every feature as Float64; compete then narrows the
Float32 ones with `as f32` (`conform`), the conversion rescore applied to the same
value when it read a v3 competed table, so the classifier input does not move.
When every row survives and the features file already has exactly this schema, the
competed table is the features file's bytes, published by hard link (see "compete:
how the competed table is published"). A v1 features table never has it, so it is
rewritten. It also writes
`<out>.schema.json` (compete.rs:188) so rescore recovers the exact feature list,
and `<out>.report.json`.

Optional sidecar `<out>.compete_audit.parquet` (only when
`compete.emit_competition_audit = true`, compete.rs:193-238): one row per removed
candidate with `candidate_id` (u32), `label` (str), `peptidoform` (str),
`winner_candidate_id` (u32), `loser_prelim` (f64), `winner_prelim` (f64),
`rejection_reason` (str). The reason string is `RejectionReason::code()`
(rejection.rs:50), which is `SCREAMING_SNAKE_CASE`, so the two values written here
are `OUTCOMPETED_BY_DECOY` and `OUTCOMPETED_BY_TARGET` (rejection.rs:64-65), not
lowercase. The reason is keyed on the **loser's own label** (`reason_of`,
compete.rs:194-200): a removed decoy is `OUTCOMPETED_BY_DECOY`, a removed target is
`OUTCOMPETED_BY_TARGET`. Because competition is within-label, the winner shares the
loser's label, so this equivalently describes the winner. `RejectionReason`
(rejection.rs:19-45) has 17 variants: 16 loss stages spanning the whole ladder
plus the `Reported` sentinel. compete only ever emits these two.

### rescore

Consumes one or more `psms_competed` tables (`--competed`, a `Vec<String>`).
The ordered feature schema from the first input is the expected contract, and
every later schema companion must match it exactly before tables are
concatenated. Reads `candidate_id`, `label`, `base_peptide_id`, `peptidoform`,
`protein`, `charge` (f64 read widening, cast to i32), `prelim_score`, `precursor_mz`,
`apex_rt`, `elution_lo`, `elution_hi`, `peak_rank` (i32, defaulted to 0 when
absent, `rescore::run_hashed`), and the feature columns. A feature column may be Float32
(`psms_competed` v4) or Float64 (v3, and the v4 columns that stay wide): a Float64
cell is narrowed with `as f32` and a Float32 cell, narrowed that way when it was
written, is used as stored (`FeatureCol`), so a v3 and a v4 table of the same run
give the classifier the same values and the same scored table.

Four input conditions are hard errors before any scoring (`rescore::run_hashed`):
fewer than 2 `rescore.folds`, an empty `--competed` list, zero targets or zero
decoys (`require_both_labels`), and any non-finite feature, `prelim_score`, or
`precursor_mz` (`bail_non_finite`). A non-finite classifier score is also rejected
after scoring.

Produces `psms_scored` (schema version 4, `artifact::PSMS_SCORED`, schema.rs:21)
at `--out`. Column schema is, in order (`scored_schema`): `candidate_id` (u32),
`peptidoform` (str), `charge` (i32), `label` (str), `protein` (str),
`base_peptide_id` (u32), the carried identification `apex_rt`/`elution_lo`/
`elution_hi` (f64), `score` (f64, the classifier discriminant),
`q_value` (f64, pooled PSM q), `peptide_q_value` (f64), `protein_group` (str,
the protein-accession-set string, a duplicate of `protein`), `pg_q_value` (f64),
`global_q_value` (f64, byte-identical alias of `q_value`), `prelim_score` (f64),
`source` (u32, index into `--competed` identifying the run, or the entry of
`RescoreParams::sources` for that table when a grouped run hands over its band
tables, `groups.pool_competed = false`), `run_psm_q` (f64),
`experiment_psm_q` (f64, alias of `q_value`), `precursor_q` (f64), and
`selected_peak_rank` (i32, which chromatographic peak of the candidate the
rescorer kept; `0` = the up-front apex). Plus
`<out>.report.json` whose `params` records `classifier` (the path actually taken),
`classifier_requested`, `strict`, `folds`, `num_iter`, `train_fdr`,
`feature_schema_id`, `competed_inputs`, `config_hash`,
`competed_sources` when a source map was given, and, when
`nn_torch` ran, `nn_env`: the `MUMDIA_NN_*` variables the worker inherited beyond the
ones the engine sets (`inherited_nn_env`, `docs/13_sidecars.md`),
`model_identity` (e.g. `native-percolator-lite-v1`, `mokapot-<estimator>`
(default `mokapot-logreg`), `nn-torch-semisup-sidecar-v1`,
`entrapment-gbm-sidecar-v1`, `native-percolator-lite-entrapment-v1`,
set in `rescore::run_hashed`), and `stats` records `psms`, `classifier`,
`target_psms_at_1pct`, `target_peptides_at_1pct`, `target_protein_groups_at_1pct`,
`target_precursors_at_1pct`, plus `entrapment_ratio` and
`entrapment_peptides_at_1pct` in entrapment mode.

Sidecar working files are written under `--work-dir` (created with
`create_dir_all` in `sidecar_paths` and `run_entrapment_gbm`). Filenames are per-invocation, tagged with
the output artifact's file stem plus the process id (`invocation_tag`), so two
concurrent rescores cannot clobber each other's handoff files. Two distinct file
contracts exist:

- **PIN sidecars** (`RescorerKind::Mokapot`, `RescorerKind::NnTorch`): input
  `rescore_<tag>.pin` (Percolator tab format) or, with the NnTorch worker, the
  raw handoff described below (the default) or, under `rescore.handoff = parquet`,
  `rescore_<tag>.features.parquet`; output `rescore_<tag>_out.parquet`
  (`sidecar_paths`). The PIN header is `SpecId  Label  ScanNr  ExpMass
  CalcMass  <features...>  Peptide  Proteins` (`HandoffWriter::new`); each row is
  `psm_{i}`, `Label` = `-1` for a decoy else `+1`, `ScanNr` = `i`
  (the flat row index), `ExpMass` = `CalcMass` = `precursor_mz` (5 decimals),
  the feature columns in schema order (6 decimals), `Peptide` = `-.<peptidoform>.-`,
  `Proteins` = `<protein>` (`HandoffWriter::push_row`). The Parquet form carries the same
  logical columns under the same names, written in 250k-row batches with f32
  features (`HandoffWriter`); f32 is not a precision
  loss relative to the PIN, which already wrote `{:.6}` and whose values the worker
  casts to f32 anyway. Under `rescore.handoff = raw`, the default (NnTorch only), the
  worker is given `rescore_<tag>.features.raw.json`, a description naming
  `rescore_<tag>.features.f32.npy` (the features as one row-major little-endian f32
  matrix, rows x features, `.npy` version 1.0) and `rescore_<tag>.features.meta.parquet`
  (the seven metadata columns above, as the parquet form writes them), with the feature
  names, each feature's min and max (NaN left out, as a parquet footer leaves it out)
  and `row_group_rows`, the parquet form's 131,072-row groups that the worker sums its
  float64 moments over. The engine writes each decoded batch row-major with no
  transpose and no parquet encode (`RawHandoff`), and the description last, so its
  presence says the other two are whole. Scores are byte-identical to the parquet form;
  docs/13 has the validation. The worker echoes the SpecId tail
  as a `candidate_id` column (here the row index `i`) and emits a `score` column;
  scores are mapped back by row index through `align_sidecar_scores`, which
  requires every input row to be covered exactly once with a finite score and
  hard-errors on a missing, duplicate, out-of-range, or non-finite entry
  (`align_sidecar_scores`). There is no worst-score fallback for a missing
  row.
- **Entrapment GBM** (`RescorerKind::Entrapment` with `rescore.python` set): input
  `entrapment_in.parquet`, output `entrapment_out.parquet` (`run_entrapment_gbm`).
  The input parquet columns are `row_id` (u32, the flat row index used for
  score readback), `candidate_id` (u32), `base_peptide_id` (u32), `is_entrapment`
  (i32, 0/1), `is_decoy` (i32, 0/1), then the feature columns in schema order
  (f32). The worker is invoked as
  `python entrapment_worker.py <in> <out> <folds>` (`folds`
  from `cfg.folds`); it reads back `row_id` (u32) + `score` (f64) and maps by
  `row_id` through the same `align_sidecar_scores` coverage contract, so an
  incomplete or duplicated response hard-errors.
  Both sidecars are run with `PYTHONUTF8=1` and a non-zero exit is a hard error
  (`run_entrapment_gbm`, `run_pin_sidecar`). A killed `mumdia` runs no destructor,
  so nothing in the engine can stop its worker: Ctrl-C reaches the worker through the
  terminal's process group, and the desktop stops a run's whole process tree. An
  orphaned worker no longer breaks a later rescore, because every invocation names
  its files apart (`sidecar_paths`).

The work directory is `sidecar_work` under the run's output directory inside `run`
and `run-experiment`, and `sidecar_work` in the current directory (or `--work-dir`)
for a standalone `mumdia rescore`; `MUMDIA_SIDECAR_DIR` overrides all of them
(`sidecar_work_dir`). Once a worker's scores have passed `align_sidecar_scores`,
its handoff, fold keys and output are removed (`remove_sidecar_files`), unless
`MUMDIA_KEEP_HANDOFF=1`; a worker that ran and failed leaves them in place, and one
that could not be started has them removed with the failure. Before the handoff
is written, `check_sidecar_space` refuses a work directory whose free space is below
the smallest a PIN or raw handoff can be (a parquet handoff has no such floor), and
warns below the usual size of the files, the NN worker's memmap included when it may
stream (`MUMDIA_SIDECAR_SPACE_CHECK=0` skips it). docs/13 "Where the rescore sidecar
files go" has the sizes.

## How it works

### compete: grouping

`compete::run` (compete.rs:28) builds a competition group key per PSM
(compete.rs:71-101). The key is a fixed-size tuple `(u32, u8, i64, i32)` rather
than a freshly allocated String, chosen so grouping does not allocate per PSM:

- element 0 is `base_peptide_id` for `BasePeptide`/`Apex`, or a dense
  first-appearance `pform_id` for `PeptidoformCharge` (`compete.rs`);
- element 1 is the label code `0=target, 1=decoy, 2=other` (`compete.rs`);
- element 2 is a bucket: constant `0` for `BasePeptide`; the rounded
  apex-RT bucket `(apex_rt / apex_rt_tolerance_s).round()` for `Apex`; the rounded
  charge for `PeptidoformCharge`;
- element 3 is `peak_rank` (compete.rs:41-45, 86), so the top-K peak alternatives
  of one candidate compete only within their own rank. It is `0` for every row
  when top-K promotion is off, leaving the grouping unchanged.

**The label is part of the key on purpose.** A target is never competed against
its own decoy; competition only arbitrates redundant charge/mod variants within
the target population and, separately, within the decoy population. If a target
could evict its paired decoy, the decoy population would be depleted and the
target-decoy null would collapse, badly underestimating FDR. This is stated at
compete.rs:71-78 and re-stated on `CompetitionMode` in config.rs:865-870.

#### `group_by = base_peptide` was called `precursor`, which it never was

`base_peptide` was the default until 2026-09-06 and was named `Precursor`, but element 0 of its key is
`base_peptide_id` (compete.rs:88), which is a **stripped-sequence** id in both
library paths: `pd.factorize(Stripped.Sequence)` on the imported path
(import_diann_lib.py:137), and the target peptide row id (shared by a decoy and
its target) on the native path (peptidoforms.rs:216-220). Every charge state and
every modification variant of one stripped peptide therefore falls in a single
group, and `WinnerTakeAll` keeps only the highest-`prelim_score` member and
deletes the rest (compete.rs:336-344, 349-358) before rescore and before any
target-decoy counting. The grouping is peptide-level, not precursor-level.

Two consequences follow.

1. Under this grouping at most one precursor form of a peptide survives compete
   per peak rank, so the downstream `precursor_q` column counts base peptides
   rather than precursors. A count reported from it is not a precursor count.
2. In a search with variable modifications, a modified form is deleted whenever
   its unmodified or otherwise-modified sibling scores higher, which is the
   common case. Measured on a modification-rich imported library, compete removed
   880,464 of 1,890,239 extracted candidates (46.6%). With
   `group_by = peptidoform_charge` compete removed 0 rows, the peptide count was
   unchanged, and precursors per peptide went from 1.000 to 1.174 (DIA-NN reports
   about 1.126 on comparable data).

In that single comparison the peptide count was unchanged, so the precursor-level
key cost nothing at the peptide level while recovering the sibling forms. Treat
`peptidoform_charge` as **required** for a PTM-oriented search, where the deleted
sibling is the analyte of interest. It became the default on 2026-09-06: the change
of training and FDR population it implies was validated the way CLAUDE.md asks, on
the entrapment pool (spike-in FDP 0.48-0.64%, flat) and on the HYE and AIF
benchmarks of docs/28, all of which ran under it; on HYE B01 the shipped example
configuration gave 58,974 peptides under `base_peptide` and 58,813 under
`peptidoform_charge` on the same table (one seed each, inside the pool's seed band),
with 23% of the extracted candidates removed under the former and none under the
latter.

`PeptidoformCharge` (config.rs:894-900) is the precursor-level grouping DIA-NN and
Spectronaut report at: sibling charges **and** sibling modforms of one peptide are
kept as separate groups rather than collapsed, because element 0 is the
peptidoform id and the charge sits in element 2. It requires the `charge` column
and bails if absent (compete.rs:52-55).

### compete: resolution

`resolve_competition` (compete.rs:321) is a pure, unit-tested function. It visits
group keys in **sorted order** (compete.rs:330-331) for determinism, and picks
the winner as the highest `prelim_score`, ties broken by smallest row index
(compete.rs:336-344). The per-mode behaviour (`CompetitionMode`, config.rs:873):

- `WinnerTakeAll` (default): keep only `win`; everything else is a removal pair
  `(loser, winner)` (compete.rs:349-358). This is the arm that deletes the
  charge/mod siblings described above; the deleted rows never reach rescore.
- `None`: keep all members, remove nothing (compete.rs:346-348). FDR handles the
  ambiguity downstream. The retired `features_only`, which kept the same set, is read
  as `none`.
- `UniqueEvidence`: keep the winner; keep a loser only when its unique-fragment
  evidence `>= unique_evidence_min_fragments` (compete.rs:359-372). Evidence comes
  from `unique_evidence_with_source`: `n_matched_fragments * (1 - c)` (the multiplier
  `(1 - c)` clamped to [0,1]) with the contested fraction `c` from the Extended-feature
  `peak_contested_frac` column, else the legacy `contested_frac` spelling, else raw
  `n_matched_fragments`. `peak_contested_frac` is 0 unless
  `extract.emit_contested_features` is on, so by default the evidence is the matched
  count. Each column is read through `col_f64`, which accepts an f64, an f32 (widened
  exactly) or an i32 encoding, so an integer-typed fragment count is handled without a
  schema mismatch. The features writer keeps these columns as f64
  (`F64_FEATURE_COLUMNS`), because an f32 contested fraction could move `n * (1 - c)`
  across the integer threshold. Every features set writes `n_matched_fragments`; a
  table without it (not written by `mumdia features`) makes the mode warn and fall
  back to winner-take-all.
- `MarginGated`: keep the winner; remove a loser only when
  `prelim[win] - prelim[m] >= margin`, otherwise keep it (compete.rs:373-385).
  Conservative removal for the low-FDR region.

The returned `keep` indices are sorted and deduped (compete.rs:388-389). Kept
rows are projected into the output columns (compete.rs:151-185), and the schema
is forwarded. The report records `group_by`, `mode`, `input_rows`, `kept`,
`removed` (compete.rs:241-255). `removed` is the number to read when checking
whether a grouping choice is silently discarding evidence: under
`group_by = base_peptide` on a modification-rich library it reached 46.6% of the
input rows, and under `group_by = peptidoform_charge` on the same input it was 0.

### compete: one placement per peak

Under `peptidoform_charge` every placement of a modification is a precursor of its own, so one
phosphopeptide peak would usually yield several accepted rows that differ only in the site
(docs/36 section 1). `compete.single_site_per_peak` (default `true`) keeps one. After the
grouping above, the rows that share residues, modification composition, charge and label are
visited by descending `prelim_score` (`placement_losers`), and a row is removed when its apex
lies inside the elution bounds of a row already kept, or its own bounds hold that row's apex.
Placements that elute apart both stay, the peaks of one peptidoform never remove each other, and
targets and decoys are treated alike, before any FDR estimate. The report counts the removed rows
as `removed_same_peak_sites`, and the audit lists them with their winners.

The winner is taken on `prelim_score` because the final score hardly separates placements. On
synthetic phosphopeptides with known sites (18 Lumos runs, one seed), the accepted placement
with the highest final score was right for 56.2% of the phosphopeptides, a random accepted one
for 56.0%, and the one with the highest `prelim_score` for 70.4%. The option therefore fixes the
counting, not the localisation: read a site only where `localise` (docs/36) calls it localised.

It applies to every modification, so a search with oxidised methionine only loses the second
placement of peptides with two or more methionines. It compares residues and modification names,
not masses: isobaric peptides and isobaric modifications are left to shadow demotion. Counts of
modified precursors fall by the placements that were counted more than once, so they do not
compare with a search made with `false`, which keeps every placement and the previous
configuration hash.

### compete: cost

The stage logs one `compete: phase timings` line per call, beside `compete: done`.
Its fields are wall-clock milliseconds:

| field | what it covers |
|---|---|
| `keys_ms` | footer open, the streamed key columns (`label`, `prelim_score`, `peak_rank`, the grouping columns) and the sort of the `(key, row)` array |
| `resolve_ms` | the unique-evidence estimate (that mode only) and `resolve_competition` |
| `write_ms` | writing the competed table and its `<out>.schema.json`; a rewritten table is hashed during this write (docs/03 "Hash on write") |
| `audit_ms` | the optional `<out>.compete_audit.parquet` (0 when the audit is off) |
| `hash_ms` | the blake3 content hash recorded in `<out>.report.json`: near 0 when the hash came from the write or is the features hash of a hard-linked table; a read-back of the file only for a linked or copied table without `features_hash` |
| `elapsed_ms` | the whole stage |

On a wide features table `write_ms` dominates: the keys are a few columns, the
table is every feature column, and the hash of a rewritten table is
computed while it is written. `hash_ms` is large only for a standalone compete
that links or copies the features file without being given its hash. The same line names how the table was
published (`publish`, next section).

### compete: how the competed table is published

Under the shipped grouping (`peptidoform_charge`) every group is normally a
singleton, `removed` is 0, and the competed table is the features table: the same
columns in the same order, the same rows in the same order, the same values.
Decoding and re-encoding it column by column cost about 10 s per HYE file and one
full write of an ~83 GB table per immunopeptidomics run. `publish_competed` therefore
checks whether the features file's own bytes are exactly what the rewrite would
produce (`features_bytes_reusable`), and when they are and every row is kept it
publishes them as the competed table:

1. a hard link into the `AtomicPath` temp name, then the usual rename
   (`mumdia_io::table::publish_copy_of`);
2. if the filesystem refuses the link (another volume, FAT, some network and sync
   folders), a byte copy into the same temp name;
3. if that fails too, the rows are rewritten by `copy_kept_rows_with`, as before.

The features bytes are reusable only when all of these hold, and each is necessary:
the Arrow schema is exactly the competed schema (the 11 bookkeeping columns, then the
schema companion's feature columns, same types, non-nullable, same metadata, nothing
extra); every parquet leaf is REQUIRED, so no null exists for the rewrite to turn into
NaN or `""`; every row group holds at most 131,072 rows, the competed cap (`features`
writes 65,536); the table has its own `peak_rank` column; and
`compete.emit_competition_audit` is off. Otherwise the stage logs the reason and
rewrites. A features v1 table fails the first condition, because its feature
columns are all Float64 and the competed schema declares most of them Float32, so it
is always rewritten into the v4 layout.

When some rows are removed, the table is rewritten. Under the shipped defaults no row
is removed.

The report's `stats.publish` records which path ran: `hard_link`, `byte_copy` or
`rewritten`. After a link or a copy the competed file has the features file's row
groups and bytes, so its `content_hash` IS the features hash. An orchestrator passes
the features stage's own hash as `CompeteParams::features_hash`, and compete records it
rather than reading the file again; the standalone `mumdia compete` passes none and
hashes the output. Every downstream reader decodes the same values in the same order,
so `psms_scored.parquet` and everything after it are byte-identical. Only the competed
file's bytes and hash differ from a rewritten one, and on a grouped run the pooled
competed table's as well, because the pool splices the bands' row groups as they are
(docs/33 section 5). On a table of one row group, such as the CI smoke fixture, even
those are identical.

After a hard link the two names share one file, so they cost the disk once. The
engine's parquet writers (`TableWriter` and `write_table`, `BatchWriter` and
`write_batches`, `SpliceWriter`) and `publish_copy_of` all write to an `AtomicPath`
temp name and rename it over the destination, which replaces that directory entry and
leaves the other name's file untouched: a rerun that rewrites `features.parquet` does
not change `psms_competed.parquet`, and deleting one leaves the other intact. Two text
writers do truncate their destination in place, the optional `features` PIN
(`PinWriter`, `features.emit_pin`) and rescore's tab-separated handoff for mokapot and
the entrapment sidecar. Neither ever writes to a parquet artifact path, so neither can
reach a linked file, but a new writer that opened `features.parquet` or
`psms_competed.parquet` with `File::create` would write through both names. The same
holds outside the engine: a tool that edits either file IN PLACE changes both, and
pandas `to_parquet` or pyarrow `write_table` onto an existing path truncates that file
in place. Write to a new name and rename it over the old one, or delete the old name
first. A rerun of `compete` over an output that is already a link to its input leaves
no temporary file behind (POSIX `rename` is a no-op between two names of one file, and
the stage removes the surviving temp name).

### rescore: input concat and classifier dispatch

`rescore::run` (`run_hashed`) concatenates all `--competed` tables into flat
vectors. It records a per-PSM `source` = the index of the
input table the PSM came from; for a single-run rescore
this is all-zero. `source` is why the PIN and entrapment sidecars key on a unique
flat row index rather than `candidate_id`: `candidate_id` is the library index and
repeats across runs, so an experiment-wide table would collide on it
(`run_entrapment_gbm`, `HandoffWriter::push_row`).

**Pooling costs no per-run FDR, so batch only to fit memory.** Each input table
keeps its own `source` stamp, and `run_psm_q` re-runs the whole target-decoy
analysis within each source (`per_source_q`), so a run pooled with others
still receives a genuine per-run q, exactly and by construction.

Pooling does not TIGHTEN the pooled `q_value`: the only pool-size term in
`(D+1)/T` is the pseudocount, and it makes a larger pool marginally looser. But
the pooled column is not scale-invariant either, and the earlier wording here
said it was. The floor is exactly `1/T`, so it moves with the pool: measured on
the kernel, replicating a five-row population once takes q from
`[0.5, 0.5, 0.667, 0.667, 1.0]` to `[0.25, 0.25, 0.5, 0.5, 0.833]`. So splitting
a large experiment into several `rescore --competed` batches is free in
`run_psm_q` terms and NOT free in `q_value` terms, which matters because
`run-experiment` gates per-run quant on the pooled column. Batch to fit RAM, and
compare per-run counts on `run_psm_q`.

What scales with cost: pooled rescoring measured 0.834 ms/PSM on the streaming
backend, linear in PSM count. Two matrices with two widths -- the Python worker's
is `n_psms * n_features * 4` bytes (f32), while the Rust `feats` the stage builds
is a flat f32 `FeatureMatrix`, so the same `n_psms * n_features * 4`, and
`native_tda` fits its folds on that matrix without a standardised training copy, so
it peaks at the matrix itself whatever the folds (since 0.23.0; 1.67x at 3 folds before). The stage logs the figure before allocating, and
`rescore.max_feature_matrix_gib` makes exceeding a ceiling an error at startup. Unset it is
`"auto"` (since 2026-12-06): the ceiling is the memory the process can count on, so only a
matrix that cannot fit by itself is refused, and nothing is refused without a memory
reading; `0` removes the ceiling, which was the default before. The canonical configuration
writes `"auto"` as the `0.0` it wrote before, so no configuration hash changes.

**Reading the feature columns.** The feature pass (`for_each_feature_batch`) is the
widest read of the stage: every selected feature column of every row of every
input, once. It reads with the plain reader, its parallel decode and 16,384-row
batches. `MUMDIA_WIDE_SCAN`, which chose a row-group or a coalesced reader instead, was
removed in 0.15.0: from the page cache the stream over the 879,018-row HYE competed
table took 1.54 s plain, 1.58 s `rowgroup` and 2.50 s `coalesced` (docs/03
"Sequential row-group reads"). The rows reach the handoff and the matrix in
file order whatever the batch size
(`every_read_mode_streams_the_same_feature_rows`).

The stream hands out whole decoded batches (`FeatureBatch`), and each consumer
takes a batch in the layout it needs, in parallel:

- the parquet handoff stages a block column by column: every feature's values are
  narrowed to f32 straight out of the decoded Arrow column into that feature's
  block vector (a Float32 column of a v4 table is copied as stored), and the block
  goes to the writer without a transpose. The row
  path it replaces turned the decoded columns into rows and the staged rows back
  into columns on flush. Blocks keep `HANDOFF_BATCH_ROWS` (250,000) rows and are
  flushed at the same rows, so the writer receives the same record batches and
  the file is byte-identical;
- `SpecId` and `Peptide` are formatted into one text buffer per block rather than
  one `String` per row, and `ExpMass` and `CalcMass` share one array;
- the matrix path (every native, mokapot or non-strict run) fills a reused
  row-major block per batch in parallel and appends it; a handoff written from
  the matrix transposes its staged rows in parallel tiles of 16 features;
- the first non-finite value of a batch is found per column in parallel and
  reduced to the lowest `(row, column)`, which is the row-major first the row
  scan reported, so the refusal names the same row, feature and value.

Measured on the HYE competed table (879,018 rows, 387 features, strict `nn_torch`
with an interpreter that cannot start, so the stage ends after the handoff; three
rounds): the streamed handoff took 8.4-8.7 s of process wall before and 3.0-4.1 s
after, 2.3-2.9 s of it the stream itself and 1.2-1.6 s of that the encode. The
handoff files are byte-identical.

The NnTorch worker picks its backend from the handoff file size against
`MUMDIA_NN_STREAM_GB` (default 4, `nn_rescore_worker.py:299-300`). A matrix
marginally over that threshold falls silently to the disk-backed streaming memmap,
which re-reads the matrix every iteration and is much slower than the in-memory
path. `rescore.handoff = parquet` is the cheaper lever here: it keeps the same
values in a much smaller file, so a pool that would have streamed can stay in
memory.

Immediately after the concat loop, `crate::fdr::validate_labels`
rejects
any label that is not exactly `"target"` or `"decoy"`. `is_decoy` is derived at
the same read; entrapment status is derived separately from the protein string by
`classify_entrapment`. Its exact rule: a
decoy is neither entrapment nor real; a non-decoy is `is_entrapment` when its
protein **contains** `entrapment_marker` **and** (no `entrapment_exclude` set, or
the protein does not contain it) **and** the protein matches none of
`entrapment_contaminant_markers`; every other non-decoy is a real target. When
`entrapment_marker` is `None` nothing is entrapment and every non-decoy is real.
The contaminant carve-out exists so genuine contaminants living inside the spike-in
proteome (keratins, albumin) are not mislabeled as false negatives.

The classifier is dispatched on `RescoreConfig::classifier` in `rescore::run_hashed`.
The stage tracks `classifier_used`, `model_identity`, and `qmode` so the report
reflects the path actually taken rather than the requested one.

**`RescorerKind::NativeTda`** (config.rs:104, the default): calls `native_scores`
-> `percolator_lite`. `percolator_lite`
(rescoring.rs:100) is a Percolator/Mokapot-style linear model:

- Fold assignment is `fold_key % folds` where `fold_key = base_peptide_id`
  (rescoring.rs:109), so every charge/mod variant of a peptide lands in the same
  fold and no peptide leaks between train and test. "CV folds by candidate
  hashing" is the modulo-of-the-id scheme; the id used is the base-peptide id.
- Folds are processed in parallel (`rayon`, rescoring.rs:114-115) but each fold is
  independent and scores only its disjoint test set, so the result is
  order-independent and deterministic.
- Each fold fits its **own** standardizer on its training rows only
  (`fit_standardizer`, rescoring.rs:14-40, 122), which is the leak-free choice:
  test-fold statistics never enter standardization. std < 1e-9 is clamped to 1.0.
- Semi-supervised loop (`num_iter` iterations, rescoring.rs:131-176): compute
  target-decoy q on the current train scores, take confident targets
  (`q <= train_fdr`) as positives and all decoys as negatives, fit an L2 logistic
  regression (`logreg_fit`, rescoring.rs:50-77; full-batch gradient descent,
  `l2=1e-3`, `epochs=200`, `lr=0.5`, weight[0]=bias), and re-score the train fold.
  If fewer than 10 confident targets exist, it falls back to the top-scoring half
  as positives (rescoring.rs:155-171).
- Final score for each test row is `score_row(w, std_row(...))` written back by
  original index (rescoring.rs:178-190). Weights start at zero and there is no
  RNG, so the whole path is deterministic.
- **The result vector is seeded with `init_score` (the `prelim_score`)**
  (rescoring.rs:185). Only rows a fold actually scores are overwritten, so any row
  a fold cannot cover retains its prelim score. A fold whose training or test set
  is empty produces nothing and is skipped (rescoring.rs:119-121); this happens
  when a `fold_key` bucket is empty, e.g. very few peptides or all peptides landing
  in one fold. `folds` is clamped to at least 1 (rescoring.rs:105) and `num_iter`
  to at least 1 (rescoring.rs:131). The clamp on `folds` is defensive only: the
  stage rejects `rescore.folds < 2` before it ever calls `percolator_lite`
  (`rescore::run_hashed`). `fit_standardizer` divides by `idx.len().max(1)`
  (rescoring.rs:16) so an empty index does not divide by zero.

**`RescorerKind::Mokapot`** (config.rs:106): runs `mokapot_worker.py` through
`run_pin_sidecar`. On success it uses the returned
scores; on failure it either hard-errors (if `rescore.strict`) or warns and falls
back to `native_scores` (`strict_or_warn`). Requires `rescore.python`. Mokapot
reads the PIN through `mokapot.read_pin()` and cannot consume Parquet, so
`rescore.handoff = parquet` warns and writes the tab-separated PIN instead
(`sidecar_paths`).

**`RescorerKind::NnTorch`** (config.rs:107-113): runs `nn_rescore_worker.py`
through the same `run_pin_sidecar` contract. A nonlinear
PyTorch MLP with the same CV-fold + iterative positive-reselection scheme.

The fold key genuinely is the same one now, and was not before: the worker derived
its fold from `md5` of the mod-stripped peptidoform, which leaves the `DECOY_`
marker in place, so a target and its paired decoy hashed into DIFFERENT folds while
`percolator_lite` keys on `base_peptide_id` and pairs them. Stripping the marker
would only have fixed a shift-decoy library, because a reverse decoy's peptidoform
is the reversed sequence and no string derived from it reaches its target. The
engine therefore writes `base_peptide_id` per PIN row to
`rescore_<tag>.foldkeys.parquet` and names the file in `MUMDIA_NN_FOLD_KEYS`; the
worker prefers it and falls back to the hash with a warning. The old behaviour was
conservative in direction -- the semi-supervised loop uses all decoys as negatives
but only confident targets as positives, so cross-fold memorisation depressed a
paired target more often than it inflated a decoy -- so this was a sensitivity and
reproducibility defect rather than an FDR-validity one.

The
initial feature/sign and every positive set are selected from that fold's
training rows only (`nn_rescore_worker.py:556-589`); empty, single-class, or
zero-positive folds hard-error (`:559-565`, `:602-605`), so held-out labels do not
influence OOF scoring. The
worker receives the NN hyperparameters through environment variables
`MUMDIA_NN_FOLDS`, `MUMDIA_NN_ITERS`, `MUMDIA_NN_TRAIN_FDR`, set from
`cfg.folds/num_iter/train_fdr` (`run_pin_sidecar`), so the report reflects the
values actually used. Same strict/fallback logic as Mokapot.

> **NnTorch is seeded but not bit-deterministic.** The worker seeds numpy and
> torch per ensemble seed (`nn_rescore_worker.py:707-708`, plus
> `torch.manual_seed` at `:493`) but floating-point training and numerical
> kernels mean runs are only approximately reproducible. It also has a
> **scaler leak**: standardization statistics are computed over the **full**
> feature matrix, not per training fold, on all three backends. The in-memory
> PIN backend uses global median/IQR (`nn_rescore_worker.py:406-409`); the
> in-memory Parquet backend a global mean/std (`:387-391`); the streaming memmap
> backend accumulates a global mean/std in one pass (`:455-460`). This differs
> from the leak-free native `percolator_lite`, which fits the scaler on the train
> fold only. Both facts are properties of the sidecar, not the Rust dispatch.

**No `percolator` classifier.** `RescorerKind` has no such variant, so a config
naming it fails to parse. `rescore.percolator_bin` was removed in 0.15.0 because no
stage read it.

**`RescorerKind::Entrapment`** (config.rs:116-122): a decoy-independent path for
spike-in entrapment experiments. It requires `entrapment_marker` and at least one
matching PSM, else it warns/errors and falls back to native (`strict_or_warn`).
With `rescore.python` set it runs `run_entrapment_gbm`: a
gradient-boosted sidecar trained out-of-fold by base peptide, positives = real
targets, negatives = spike-in targets. Without python it
uses the native linear rescorer but with `is_entrapment` (not `is_decoy`) as the
negative label. Any of these sets `qmode = Entrapment`, so
q-values are computed by `entrapment_q` instead of `target_decoy_q`.

### rescore: the top-K per-candidate collapse

Between scoring and q-value computation the stage keeps only the best-scoring row
per `(source, candidate_id)` (in `rescore::run_hashed`), so when top-K peak promotion is
enabled the rescorer, not the up-front apex pick, selects which chromatographic
peak represents a candidate, and the terminal q-null holds exactly one row per
candidate. Without this, promoting K peaks would inflate the decoy null K-fold.
Ties break on lower `peak_rank`, then lower row index. Decoys collapse by the same
rule, so target/decoy exchangeability is preserved. At
`extract.promote_top_peaks = 1` every candidate has one peak, `best.len() == n`,
and the block is a no-op. The surviving row's rank is written out as
`selected_peak_rank`.

The no-op is detected before the map is built (`every_candidate_is_unique`). The
rows of one input are contiguous, so each source's candidate ids are checked
against one bitset over the library's id range, cleared between sources: one bit
per library candidate and one pass, where the map took about 35 bytes per row
(~9 GB at the 258.75M-row immunopeptidomics pool) to find no repeated key. A
repeated pair, or a source that decreases along the rows, builds the map as
before.

### rescore: shadow demotion and its Q1 term

`rescore.shadow_min_shared` (default 3, `stages::shadow`): after a first-pass precursor q,
grouped per run (a precursor accepted in several runs lends in each of them), selects the
accepted targets (the possible lenders), a row of either label among the top
`shadow_region x accepted` of its run by first-pass score is demoted below every other
score when at least `shadow_min_shared` of its library fragments lie within `shadow_ppm`
of a fragment of a higher-scoring accepted target of the same run and isolation window
whose apex is within `shadow_rt_s`; its own base peptide never lends. On diaPASEF a lender
can be required to share the apex 1/K0 (`shadow_im_tolerance`, docs/35_diapasef.md).

A precursor's isolation windows are all those whose m/z range holds it (`lower <= m/z <
upper`), and a lender counts when one window holds both: where windows overlap (the edges of
adjacent windows, staggered and nested schemes) a precursor in the overlap lends and borrows
in each, as extract reads its evidence from each. Through 0.16.0 the window was the last one
starting at or below the m/z alone, which indexed a lender in an overlap in the upper window
only and found no window for a precursor in the outer part of a nested pair; on disjoint
windows the two readings are the same. Equal first-pass scores at the edge of the examined
region go by candidate and peak, and a row whose score, precursor m/z or apex is not a number
neither lends nor is examined. On diaPASEF the windows are read by m/z alone: slots that share
an m/z range are one window to this test, and the 1/K0 term above is what separates them.

On a scanning-quadrupole sweep every step is a window of its own, 0.76 m/z apart and 3.8 m/z
wide on ZT Scan, so that test pairs every two precursors closer than a window, without
reading where in Q1 the shared signal sits. **`rescore.shadow_q1`** (automatic for ZT Scan files;
needs `extract.q1_fragments` and `shadow_min_shared > 0`) replaces it on the runs whose
`psms_extracted` carries the per-fragment Q1 decisions (docs/09_extract.md, section 12):

- **co-isolation by m/z**: a lender counts when the two precursor m/z are closer than twice
  the calibrated window's reach (`h + e/2`, 4.56 m/z on ZT Scan, so 9.13 m/z), the distance
  at which some step transmits both, read with the step and the decision's offset tolerance
  from the run's extract report (`params.q1_fragments`);
- **each shared fragment by where its signal sits in Q1**, from the candidate's own decision
  (`q1f_frag_class`, `q1f_frag_offset`, joined on `(candidate_id, selected_peak_rank)`), with
  `mu` the fragment's Q1 offset from the candidate's expected centre and `d` the lender's
  precursor m/z minus the candidate's, both in steps: 0 when the candidate's patch has no
  signal for it (absent: nothing was borrowed); 0 when `mu` matches the candidate's centre
  and 1 when it matches the lender's, within the offset tolerance; otherwise the
  two-component split of its centre, `clamp(mu / d, 0, 1)`; and 1 when the two precursors
  are closer than the offset tolerance, where Q1 cannot tell them apart, or when the
  fragment has no Q1 profile (as the window test counts it). The largest over the lenders
  that share the fragment;
- the row is demoted when these add up to `shadow_min_shared`.

A run without the decisions (no lists in its `psms_extracted`, or no table passed: a
standalone `rescore` without `--psms-extracted`) keeps the window test, with a warning.

Measured on one ZT Scan run (docs/09_extract.md, section 12): the Q1 term demotes about five
times as many first-pass rows as the window test (14,880 targets and 14,168 decoys against
2,644 and 2,448), label for label, without a count change beyond the seed spread, and with
fewer entrapment precursors at 1% (339 against 357, mean of four seeds), so the reported 1%
moves closer to the measured FDP. Benchmark-gated; off by default. (The window test of that
comparison is that of 0.16.0 and earlier, which paired precursors within one step; the window
test that reads every overlapping window has not been measured on a sweep.)
The library fragments are read in the library's order, the order of the decision lists; the
window test's count does not depend on it. Deterministic: rows are examined independently
and the pools are sorted.

### rescore: the prefilter and feature families appended to the vector

The classifier reads every column of the competed table's feature list (its `.schema.json`
companion), so a family the features stage appends (`features.q1_fragment_features`,
`features.q1_precursor`, `features.q1_consistency`, ...) reaches it without a rescore change.
The rescore prefilter (`rescore.prefilter_keep_decoys`, on for pools of at least
`rescore.prefilter_min_psms` PSMs, docs/35_diapasef.md section 16) does not: its logistic
regression reads `rescore.prefilter_features`, a fixed default list of 32 columns when unset,
so an appended family acts only on the rows the prefilter keeps, and a real PSM the prefilter
removes never reaches it. With `features.q1_consistency` on, four of that family's columns
(`q1consist::PREFILTER`: `q1c_pred_share`, `q1c_entropy`, `q1c_soft_pred`, `q1c_offset_wmean`)
join the default list when the competed table carries them (`rescore::prefilter_columns`); an
explicit `rescore.prefilter_features` is taken as it is, and a table without the family keeps
the 32 columns, so every other search is unchanged. Measured on ZT Scan REP01 with four NN
seeds (docs/37_ztscan.md, section 5): on top of the family, +0.7 points of human precursors at
the base arm's measured entrapment FDP (100,394 against 99,718; seed ranges 100,122-100,681 and
99,341-99,999) and +0.6% precursors on the human library (102,077 against 101,446). The
prefilter saw no other family; the rows it removes are where a new family's evidence is lost.

### rescore: the contextual features

The contextual families (`rescore.context_cross_charge`, `context_cross_mod`,
`context_local_crowding`, `context_cross_run`; `rescore/context_features.rs`) are computed by
rescore itself, over every competed row that survives the overlap drops of a grouped run and before
the prefilter, and are appended to the disk columns for the prefilter and the classifier. The first
three compare rows of one run only, so `compute` works run by run: the rows of a run are adjacent
(sources never decrease), and a run in flight loads its own metadata, six helper columns and, for
the local crowding family, a per-scan summary of its `spectra_ms2.parquet`. At most 8 runs are in
flight, holding at most 16 million rows together (a larger run goes alone), so what the step holds
for the whole pool is the output, 4 bytes per value (25 columns, 26 with 1/K0). Row order within a
run is the pool's, so ties and floating-point sums do not depend on the split or on the thread
count. `context_cross_run` compares runs and loads the metadata of the whole pool a second time.
After the prefilter the columns are compacted in place to the kept rows. A strict streamed handoff
releases them before the worker starts, because only the native fallback would read them again.
`mem: rescore contextual features` logs their size and the process RSS once they are computed, and
the `contextual` part of `mem: rescore feature matrix` what is still held when the classifier starts.

### rescore: the multi-context q columns

The q columns are computed without per-row staging copies: the pooled PSM q reads
`score` and the label bit in place (`target_decoy_q_split`, where the pair form
built an `n * 16` byte buffer, 4.1 GB at the 258.75M-row immunopeptidomics pool);
`run_psm_q` runs the kernel on each source's rows as one slice, because the rows of
one input are contiguous (`per_source_q`; one source returns the pooled q, which is
the kernel's output on the same input, and a source column that decreases, which `run`
never builds, panics); `grouped_q` reads its picked groups through `target_decoy_q_by`.
The protein and precursor interners grow with the distinct keys and are not
presized: by rows they would take 17.7 GB at that pool for a key set that is a
small fraction of them. Every q is the kernel's output on the same input as
before (`per_source_q_reproduces_the_index_vector_form`).

After scoring, the stage computes q-values at several aggregation levels, each an
**independent** target-decoy (or entrapment) analysis run on the appropriate
best-per-group reduction. This is deliberate: q-values at different levels are not
derived from one another, they are separately calibrated nulls.

| output column | grouping | how computed | code |
|---|---|---|---|
| `q_value` | none (pooled PSM) | `target_decoy_q` / `entrapment_q` over all PSMs | `rescore::run_hashed` |
| `experiment_psm_q` | none (pooled PSM) | clone of `q_value` | `write_scored` |
| `global_q_value` | none (pooled PSM) | clone of `q_value`, backward-compat alias | `write_scored` |
| `run_psm_q` | by `source` | independent TDA within each run, scattered back by row index | `per_source_q` |
| `precursor_q` | `(peptidoform, charge)` | best PSM per precursor, TDA over that set | `grouped_q` |
| `peptide_q_value` | `base_peptide_id` | best PSM per base peptide, TDA over that set | `grouped_q` |
| `pg_q_value` | protein-accession-set string | best PSM per protein group, TDA over that set | `grouped_q` |

Two more units live outside the scored table, in the `localise` stage's
`localisation.parquet` (docs/36_ptm_localisation.md, opt-in), so the scored schema is
unchanged:

| column | grouping | how computed |
|---|---|---|
| `isomer_group_q` | `(source, base_peptide_id, modification composition)` over the rows that carry a localised modification | `grouped_q` (the same picked kernel) over those rows only, so it is also a modification-subset FDR; on the group's winning row, 1.0 on the others |
| `site_flr_model`, `site_flr_decoy` | target peaks with at least two real placements, at the peak's minimum site probability | the model's mean `1 - p`, and decoy-residue wins times the candidate-to-decoy position ratio; both monotone in `p`. False localisation rates of sites, not q-values of identifications |

Count modified peptides on `isomer_group_q` (one per positional-isomer group), not on
`precursor_q`: under `peptidoform_charge` every accepted placement of one modified peptide
is its own precursor, and on the Arabidopsis phospho set half the accepted phospho rows were
a second or later placement on the same peak (docs/36 section 1).

`precursor_q` groups on `(peptidoform, charge)` at this stage, but what reaches
this stage depends on `compete.group_by`. Under the default
`group_by = base_peptide`, compete has already collapsed every charge and
modification variant of a stripped peptide to one row, so the precursor grouping
sees roughly one form per peptide and `precursor_q` reports a base-peptide
population. It is a precursor-level unit only under
`compete.group_by = peptidoform_charge`.

The per-level reduction is `grouped_q`: for each key, keep the
best-scoring member `(score, is_decoy, is_entrapment, is_real, row)` with an exact
score tie resolved in favour of the active null (decoy or entrapment) so input row
order cannot make the accepted set anti-conservative, run the
chosen q kernel over the one-row-per-group set, then assign
the group q **only to the winning row** of each group and give every losing sibling
q = 1.0. A lower-scoring charge/mod variant (possibly itself a
false target) must not inherit the winner's low q. Group counts dedup by key on the
winner, so counts are unchanged, but per-PSM peptide/pg/precursor q no longer
propagate to losers.

`run_psm_q` takes the rows of each `source`, which are contiguous, as one slice
(`per_source_q`) and runs a full independent TDA within each run, so a per-run
report gets a genuine per-run FDR instead of the pooled value. For a single-run
rescore (`source` all-zero) it equals `q_value`. After an experiment-wide rescore
it is the only correct per-file PSM unit: the grouped columns are assigned to one
winning row per experiment-wide group, so counting a single run on
`peptide_q_value`, `precursor_q`, or `pg_q_value` undercounts it by roughly a
factor of the number of pooled runs.

**Peptide q and precursor q are not interchangeable.** Both are best-per-group
TDA, but the peptide grouping (`base_peptide_id`) is coarser than the precursor
grouping (`peptidoform+charge`), so it has fewer groups. The one part of the
relation that follows from the estimator is the floor: the best group at a level
can reach no lower than `1 / n_target_groups` (fdr.rs:38), and peptide grouping has
no more target groups than precursor grouping, so the peptide-level floor is at
least the precursor-level floor. Beyond that floor the ordering is an empirical
property of the score distribution, not a guarantee, and has not been measured
here. Reporting both lets a consumer pick the FDR granularity that matches its
claim (a peptide-level ID list vs a precursor-level one). Under the default
`compete.group_by = base_peptide` the two levels see almost the same one-row-per-
peptide population, so the distinction only becomes real under
`compete.group_by = peptidoform_charge`.

Interned dense u32 ids are used for the protein and precursor groupings
(`rescore::run_hashed`) purely as a performance optimization: interning the
accession-set string and the `(peptidoform, charge)` tuple to first-seen integers
avoids hashing and cloning hundreds of thousands of strings inside `grouped_q`.
The mapping is bijective, so grouping and the resulting q-values are unchanged.

`is_reported` (in `rescore::run_hashed`) selects which rows count toward the 1%
summaries: real targets in entrapment mode (spike-in excluded), all non-decoys
otherwise. The report records `target_psms_at_1pct`, `target_peptides_at_1pct`,
`target_protein_groups_at_1pct`, `target_precursors_at_1pct`, and in entrapment
mode the `entrapment_ratio` and the entrapment-leak count `entrapment_peptides_at_1pct`
(spike-in peptides passing the 1% gate, a running FDR-validity check,
`count_distinct`).

### fdr: the kernels

`target_decoy_q` (fdr.rs:7) is the no-pi0 estimator
`q = (n_decoys + 1) / max(1, n_targets)`, monotonized:

1. Sort record indices by descending score (fdr.rs:12-18).
2. Walk in score order, processing **tied-score blocks together** so every PSM in
   a block gets the same FDR regardless of its arbitrary within-tie order
   (fdr.rs:27-43). This is a determinism requirement
   (`docs/14_build_test_deploy_gotchas.md`): a target/decoy interleave inside one
   tie block must not change the q.
3. FDR at rank = `(td + 1) / max(1, tt)` where `td`, `tt` are cumulative decoy and
   target counts at that score (fdr.rs:38). The `+1` is the conservative
   finite-sample pseudocount; the bare `n_decoys/n_targets` is optimistic in the
   low-count regime.
4. Monotonize from worst-scoring to best so q is non-increasing with score
   (fdr.rs:45-51): `q[i] = min(fdr at all ranks worse-or-equal)`.

The best target with perfect separation gets `q = 1/n_targets`, not 0
(test at fdr.rs:149-165).

**Pool size is not an FDR lever.** `(td + 1) / max(1, tt)` is a ratio of
cumulative counts (fdr.rs:38), so replicating the population k times maps it to
`td/tt + 1/(k*tt)`: every rank's estimate is unchanged apart from the `+1`
pseudocount, whose relative weight shrinks as the pool grows. Pooling more runs
into one rescore therefore cannot make q more stringent; at most it relaxes the
estimate by that vanishing pseudocount term. Do not explain a change in per-run
identification counts by the number of runs pooled. The real causes are the
classifier being trained on a different population and, if the wrong column was
read, the q unit (see `run_psm_q` above).

`entrapment_q` (fdr.rs:64) is the empirical-null analog:
`FDR(t) = (ratio * n_entrap(>=t) + 1) / max(1, n_real(>=t))`. `ratio` =
`N_real_lib / N_entrap_lib` corrects for unequal library sizes; the `+1` is the
same pseudocount. Rows that are neither entrapment nor real (decoys) are ranked
but enter no count (fdr.rs:87-98). Same tied-block walk and worst-to-best
monotonization as `target_decoy_q`. Unlike in-silico decoys, the entrapment
population experiences the same chimeric DIA interference as real targets, so the
estimate is not optimistic (fdr.rs:54-63). Uses a stable sort so ties keep input
order (fdr.rs:75-80).

`count_targets_at_q` (fdr.rs:115): count of non-decoy records with `q <= threshold`.

`validate_labels` (fdr.rs:127): hard-error on any label other than `"target"` or
`"decoy"`. An unknown or malformed label must not silently count as a target
because the target-decoy null depends on exact labeling. Entrapment status is
derived from the protein accession, not the label, which is why only two label
values are valid here.

`ln_factorial` (fdr.rs:137): `ln(n!)` via summed logs, used where matched-fragment
counts feed a hyperscore-style term; `n` is small so the naive loop is fine.

## Key types and functions

| name | file:line | what it does |
|---|---|---|
| `compete::run` | compete.rs:28 | full compete stage: group, resolve, write competed table + optional audit |
| `compete::resolve_competition` | compete.rs:321 | pure per-mode within-group resolution; returns kept indices + removal pairs |
| `compete::unique_evidence_with_source` | compete.rs:279 | derive per-candidate unique-fragment evidence for `UniqueEvidence` mode, plus the column it came from |
| `compete::col_f64` | compete.rs:309 | read a numeric column as f64, accepting an f64 or i32 encoding |
| `CompeteParams` | compete.rs:21 | `features`, `out`, `cfg`, `features_hash` (the features stage's report hash, reused when the competed table is the features file's bytes) |
| `compete::run_hashed` | compete.rs | `run`, returning the row count and the report content hash (`mumdia_io::report::Written`) |
| `compete::publish_competed` | compete.rs | publish the kept rows: the features file's bytes when every row is kept and they are exactly the competed table, otherwise (or when the link and the copy fail) `copy_kept_rows_with` |
| `compete::features_bytes_reusable` | compete.rs | the four conditions under which the features bytes can stand in for the competed table |
| `rescore::run` | rescore.rs | full rescore stage: concat, dispatch, multi-context q, scored table |
| `rescore::validate_feature_schema` | rescore.rs | reject a concat whose feature companions differ in id or ordered columns |
| `rescore::native_scores` | rescore.rs | thin wrapper calling `percolator_lite` with the config knobs |
| `rescore::classify_entrapment` | rescore.rs | per-PSM `(is_entrapment, is_real_target)` from the protein string |
| `rescore::grouped_q` | rescore.rs | best-per-group reduction + level q, winner-only assignment |
| `rescore::run_entrapment_gbm` | rescore.rs | write parquet, run entrapment GBM worker, read scores by row_id |
| `rescore::run_pin_sidecar` | rescore.rs | write PIN, run Mokapot/NnTorch worker, read scores by row index |
| `rescore::align_sidecar_scores` | rescore.rs | validate exact/unique/finite sidecar coverage, map scores by row id |
| `QMode` | rescore.rs | which null q is computed against: `Decoy` or `Entrapment` |
| `RescoreParams` | rescore.rs | `competed`, `out`, `work_dir`, `script_dir`, `cfg`, `config_hash` |
| `percolator_lite` | rescoring.rs:100 | native semi-supervised L2 logreg rescorer with per-fold scaler |
| `RescoreInput` | rescoring.rs:87 | features, is_decoy, fold_key, init_score, folds, num_iter, train_fdr |
| `fit_standardizer` | rescoring.rs:14 | per-fold mean/std over training rows only (leak-free) |
| `logreg_fit` | rescoring.rs:50 | full-batch GD logistic regression with L2, weight[0]=bias |
| `std_row` | rescoring.rs:43 | standardize one feature row with a fold's mean/std |
| `score_row` | rescoring.rs:79 | linear discriminant `w[0] + sum(w[j+1]*r[j])` |
| `RejectionReason` | rejection.rs:19 | loss-ladder reason codes; compete emits `OUTCOMPETED_BY_{TARGET,DECOY}` |
| `target_decoy_q` | fdr.rs:7 | `(D+1)/T` monotonized tied-block q from `(score, is_decoy)` |
| `entrapment_q` | fdr.rs:64 | `(ratio*E+1)/R` monotonized tied-block entrapment q |
| `count_targets_at_q` | fdr.rs:115 | count non-decoy records at or below a q threshold |
| `validate_labels` | fdr.rs:127 | label whitelist; rejects anything but target/decoy |
| `ln_factorial` | fdr.rs:137 | `ln(n!)` via summed logs |

## Configuration

The fields below are the live ones this subsystem reads.

### `compete` (`CompeteConfig`, config.rs:825-851)

| field | default | effect |
|---|---|---|
| `group_by` | `peptidoform_charge` | keeps each peptidoform+charge separate and is required for a PTM search; `base_peptide` groups by stripped peptide: all charge **and** modification variants of one `base_peptide_id` share a group, separately within target and decoy labels; `apex` also buckets by rounded apex RT |
| `apex_rt_tolerance_s` | `5.0` | RT bucket width (s) for `group_by = apex` (compete.rs:90) |
| `mode` | `winner_take_all` | within-group resolution (`CompetitionMode`, config.rs:873): `winner_take_all`, `none` (`features_only` is read as `none`), `unique_evidence`, `margin_gated` |
| `margin` | `0.0` | score margin required to remove a loser under `margin_gated` (compete.rs:379) |
| `unique_evidence_min_fragments` | `2` | min unique-fragment evidence, `n_matched_fragments * (1 - peak_contested_frac)`, for a loser to survive under `unique_evidence` (compete.rs:361-366) |
| `emit_competition_audit` | `false` | write `<out>.compete_audit.parquet` (compete.rs:193) |
| `single_site_per_peak` | `true` | keep the best placement of a peptide's modifications per chromatographic peak; "One placement per peak" above |

All non-default `mode` values are part of the sensitivity program and are
default-off; the production chain uses `winner_take_all` and is byte-identical
unless a knob is set.

### `rescore` (`RescoreConfig`, config.rs:1131-1170)

| field | default | effect |
|---|---|---|
| `classifier` | `native_tda` | which rescorer (`RescorerKind`, config.rs:100): `native_tda`, `mokapot`, `nn_torch`, `entrapment` |
| `folds` | `3` | CV folds: native `percolator_lite`, PIN sidecars via `MUMDIA_NN_FOLDS` env (`run_pin_sidecar`), entrapment GBM via positional arg (`run_entrapment_gbm`). Values below 2 are a hard error (`rescore::run_hashed`) |
| `train_fdr` | `0.01` | q threshold for the confident-positive set in the semi-supervised loop |
| `num_iter` | `10` | semi-supervised iterations for the native rescorer |
| `python` | `None` | interpreter for the Mokapot/NnTorch/entrapment sidecars; required for those paths |
| `entrapment_marker` | `None` | protein substring marking spike-in negatives; required for `entrapment` |
| `entrapment_exclude` | `None` | substring that, if also present, keeps a PSM as a real target (shared peptides) |
| `entrapment_contaminant_markers` | `[]` | substrings marking genuine contaminants inside the spike-in proteome; matching PSMs stay real targets |
| `entrapment_ratio` | `1.0` | `N_real_lib / N_entrap_lib`, scales the entrapment FDR estimate |
| `strict` | `true` | production default: any sidecar failure / misconfiguration is a hard error; false explicitly enables compatibility fallback |
| `shadow_min_shared` | `3` | shadow demotion: demote a row with at least this many library fragments shared with a better first-pass-accepted target of its run and isolation window co-eluting within `shadow_rt_s` (see "shadow demotion and its Q1 term"); 0 is off |
| `shadow_q1` | `"auto"` | on for a ZT Scan search, off for every other (docs/37_ztscan.md, "Automatic for ZT Scan files"); the Q1 term of shadow demotion on scanning-quadrupole runs: co-isolation by precursor m/z and each shared fragment counted by where its Q1 signal sits; needs `extract.q1_fragments`. Omitted from the canonical configuration at its default |
| `handoff` | `raw` | how the feature matrix reaches a sidecar (`Handoff`): `tsv` writes the Percolator PIN, `parquet` writes an f32 Parquet feature table, `raw` (the default since 2026-09-28) a row-major f32 `.npy` matrix with a metadata parquet and a `.raw.json` description. `parquet` and `raw` apply to `nn_torch` only; a mokapot run warns and falls back to `tsv` (`sidecar_paths`) |

## Invariants, determinism, gotchas

- **`group_by = base_peptide` is peptide-level, not precursor-level** (compete.rs:88).
  Its key is `base_peptide_id`, the stripped-sequence id, so `winner_take_all`
  deletes every lower-scoring charge and modification sibling before rescore. On a
  modification-rich imported library that removed 46.6% of extracted candidates,
  and it makes the downstream `precursor_q` a base-peptide unit. Use
  `peptidoform_charge` for any search where a modified form must be reported
  independently.
- **Label stays in the competition key** (compete.rs:71-101, config.rs:865-870). A
  target never directly eliminates its own decoy in the `compete` stage.
  `rescore` still reduces target and decoy representatives by the requested
  biological unit and compares those populations when estimating q values.
  Removing the stage-level label partition would prematurely deplete the null.
- **compete is deterministic.** Groups are visited in sorted key order and the
  winner tie-breaks to the smallest row index (compete.rs:330-344). Kept indices
  are sorted+deduped (compete.rs:388-389). No floats are summed across an unordered
  map.
- **Tied-score blocks share one q** in both `target_decoy_q` and `entrapment_q`
  (fdr.rs:27-43, 86-104). Within-tie order is arbitrary and must not change the q.
- **`native_tda` is fully deterministic**: zero-initialized weights, no RNG,
  per-fold work is order-independent even under rayon (rescoring.rs:114-183).
- **A row a fold cannot score keeps its `prelim_score`.** `percolator_lite` seeds
  its output with `init_score` and only overwrites rows a fold actually scores
  (rescoring.rs:185-190); an empty train/test fold is skipped (rescoring.rs:119-121).
  So the discriminant `score` is a mix of learned scores and, for uncovered rows,
  the raw prelim. This is the intended safe fallback, not a bug.
- **`nn_torch` is seeded but not bit-deterministic** and has a **scaler leak**
  (standardization fit over the full matrix, not per fold, on all three backends;
  `nn_rescore_worker.py:387-391,406-409,455-460`). Do not treat its scores as
  reproducible; do not use it where byte-identity is required.
- **There is no `percolator` classifier.** A config naming it fails to parse.
- **Only the best peak per `(source, candidate_id)` reaches the q kernels**
  (in `rescore::run_hashed`). The collapse is a no-op at `extract.promote_top_peaks = 1`;
  with promotion on it is what stops K peaks per candidate from K-inflating the
  decoy null. The surviving rank is reported as `selected_peak_rank`.
- **Sidecars key on the flat row index, not `candidate_id`** (`run_entrapment_gbm`,
  `HandoffWriter::push_row`). `candidate_id` is the library index and repeats across
  runs; keying on it collides in an experiment-wide (multi-file) rescore. A missing
  row in the sidecar output is a hard error, not a worst-score fallback: coverage
  must be exact/unique/finite (`align_sidecar_scores`).
- **Pooling runs costs no per-run FDR; batch for RAM.** (`run_psm_q` is exactly
  per-source; the pooled `q_value` floor is `1/T` and does move with pool size, so
  batched and unbatched runs do not produce identical `q_value` columns.) `source`
  is stamped
  per input table and `run_psm_q` re-runs TDA within each source
  (`per_source_q`), so a pooled rescore still gives every run its
  own FDR, and `(D+1)/T` is scale-invariant apart from the pseudocount
  (fdr.rs:38). Cost, not statistics, sets the batch size: `n_psms * n_features * 4`
  bytes of feature matrix and a measured 0.834 ms/PSM on the streaming backend.
- **`global_q_value` and `experiment_psm_q` are exact clones of `q_value`**
  (`write_scored`). `global_q_value` is kept only for backward-compat.
- **Losing siblings get q = 1.0** at the peptide/precursor/pg levels
  (`grouped_q`); do not read a loser's level q as its FDR. After an
  experiment-wide rescore the groups are experiment-wide, so per-run counts must
  use `run_psm_q`, not a grouped column.
- **Multi-context q-values are independent per level**, each a separate TDA on its
  own best-per-group reduction. They are not derived from `q_value` by
  aggregation.
- **`validate_labels` runs before any counting** (`rescore::run_hashed`). Any label other
  than target/decoy aborts the stage.
- **Schema companion is mandatory.** compete writes `<out>.schema.json`
  (compete.rs:188); rescore reads the first input's schema (`FeatureSchema::read`) and
  validates every later companion against it for identity and ordered feature
  columns (`validate_feature_schema`). A divergent
  feature schema hard-errors rather than silently misreading columns.

## How to extend / modify

- **Add a competition mode**: extend `CompetitionMode` (config.rs:873), add a match
  arm in `resolve_competition` (compete.rs:345-386), and add a unit test alongside
  the existing ones (compete.rs:393-489). Keep the label in the key and keep group
  visitation in sorted order so determinism holds.
- **Add a grouping**: extend `CompeteGroupBy` (config.rs:894) and add a key arm in
  compete.rs:87-99. If it needs a new column, guard for its presence as
  `PeptidoformCharge` does (compete.rs:52-55). State in the doc comment which
  biological unit the key actually collapses; the `Precursor` variant name already
  misleads on that point.
- **Add a `percolator` classifier**: a `RescorerKind` variant and a dispatch arm in
  `rescore::run_hashed` that runs a PIN round-trip. The PIN writer already exists
  (`run_pin_sidecar`); percolator consumes the same PIN, so the work is invoking
  a percolator executable and parsing its output back into a per-row score
  vector aligned to input order. Honor `strict`.
- **Add a rescorer sidecar** that follows the PIN contract: reuse `run_pin_sidecar`
  (through `HandoffWriter`), which writes SpecId `psm_i` / ScanNr `i`, ExpMass=CalcMass=mz,
  the feature columns in schema order, and `-.<peptidoform>.-` / `<protein>`
  (`HandoffWriter::push_row`). The worker must echo the SpecId tail as `candidate_id` and
  emit a `score` column; scores are mapped back by that row index through
  `align_sidecar_scores`. If the new worker can read
  Parquet, gate it in `sidecar_paths` rather than assuming the PIN.
  NN hyperparameters are passed as `MUMDIA_NN_*` env vars (`run_pin_sidecar`).
- **Add a q-value context**: add a grouping vector and a `grouped_q` call
  (mirror `precursor_q` in `rescore::run_hashed`), then add the output column to
  `ScoredColumns` and `scored_schema` and a 1% count if desired. Reuse the interning pattern for
  string keys to avoid hashing large columns.
- **Change the FDR estimator**: `target_decoy_q` (fdr.rs:7) and `entrapment_q`
  (fdr.rs:64) are the only two kernels; both `search-seed` and `rescore` call them,
  so a change here is global. Preserve the tied-block walk and the worst-to-best
  monotonization or determinism breaks. The `+1` pseudocount is intentional; do not
  drop it to chase counts.
- **Fix the NnTorch scaler leak**: fit standardization per training fold in
  `nn_rescore_worker.py` (mirror `fit_standardizer` in rescoring.rs:14-40) instead
  of over the full matrix at `:387-391` (in-memory Parquet), `:406-409` (in-memory
  PIN), and `:455-460` (streaming memmap). All three backends need the change.
