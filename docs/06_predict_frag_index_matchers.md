# predict-frag, the library, the inverted fragment index, matchers

> Part of the MuMDIA developer documentation (see docs/README.md).

## Purpose

This subsystem produces the run-independent spectral library and the data
structures that make fragment matching cheap. It has three parts:

1. **predict-frag** (Stage C, `stages/predict_frag.rs`): turn concrete
   peptidoforms into a library of precursor and b/y fragment m/z with predicted
   fragment intensities and predicted iRT, keep the top-N fragments per
   candidate, and assign each candidate a `candidate_id` equal to its rank in
   precursor-m/z order. The output is two Parquet artifacts that are constant for
   the whole run (they do not depend on the mzML being searched).

2. **the library loader** (`index.rs`, `Library::load_for_stage`): read those
   two Parquet artifacts back into a Structure-of-Arrays in-memory model, group
   fragments by candidate, enforce the preconditions the matchers rely on, and
   optionally build the bucketed peak-major inverted fragment index (skipped for
   the default fragindex backend, which never reads it).

3. **the matchers** (`matchers/`): given an observed peak m/z, a ppm tolerance,
   and an isolation-window candidate range, return the predicted fragments that
   fall within tolerance. Two backends exist: the default log-bin CSR `fragindex`
   (`matchers/fragindex.rs`, specified in this document) and the fallback
   bucketed `Library::page_search`. A naive band-join (`matchers/naive.rs`) is the
   correctness oracle, not a production path.

The predictor traits (`predict.rs`) and the sidecar file contract (`sidecar.rs`)
sit under predict-frag: they are the boundary between the native (zero external
dependency) intensity/RT models and the optional Python predictors MS2PIP,
AlphaPeptDeep, DeepLC, and IM2Deep.

## Files

| path | role |
|---|---|
| `rust/mumdia/crates/mumdia/src/stages/predict_frag.rs` | Stage C: build the library (parse, fragments, intensity, iRT, top-N, sort, write Parquet) |
| `rust/mumdia/crates/mumdia/src/predict.rs` | the native fallbacks `native_irt` / `native_intensities` and their identities |
| `rust/mumdia/crates/mumdia/src/sidecar.rs` | Python sidecar clients (MS2PIP, DeepLC, DeepLC fine-tune, MBR) over the file contract |
| `rust/mumdia/crates/mumdia/src/index.rs` | `Library` (SoA model + optional bucketed inverted index), `load_for_stage` preconditions, `page_search`, `candidate_range`, `local_frag_index` |
| `rust/mumdia/crates/mumdia/src/matchers/mod.rs` | matcher module tree; `MatcherKind` selects the backend |
| `rust/mumdia/crates/mumdia/src/matchers/binning.rs` | `LogBins`: log-space bin geometry (this document) |
| `rust/mumdia/crates/mumdia/src/matchers/fragindex.rs` | `FragIndex` CSR index, `WindowNarrow` per-window narrowing cache, `SeedScratch` epoch-stamped accumulator, `probe_peak`/`probe_peak_win`, equivalence-gate scorer |
| `rust/mumdia/crates/mumdia/src/matchers/naive.rs` | band-join reference for the equivalence gate |
| `rust/mumdia/crates/mumdia-core/src/constants.rs` | `within_ppm` (min-relative predicate), `ppm_bounds` (query-relative), `PROTON` |

## Inputs and outputs

### Consumed

**peptidoforms** (Stage A2 output), read at `predict_frag.rs:52-58`:

| column | type | note |
|---|---|---|
| `id` | u32 | peptidoform id |
| `base_peptide_id` | u32 | stripped-peptide id |
| `peptidoform` | str | ProForma-lite string with UniMod names |
| `charge` | i32 | precursor charge |
| `label` | str | `"target"` or `"decoy"` |
| `protein` | str | protein accession |

### Produced (two Parquet artifacts + a `report.json` each)

**fragment_library_precursors** (schema `("fragment_library_precursors", 1)`,
`schema.rs:13`), written at `predict_frag.rs:233-247`:

| column | type |
|---|---|
| `candidate_id` | u32 (dense 0..N in precursor-m/z order) |
| `peptidoform_id` | u32 |
| `base_peptide_id` | u32 |
| `peptidoform` | str |
| `charge` | i32 |
| `precursor_mz` | f64 |
| `predicted_irt` | f32 |
| `label` | str |
| `protein` | str |
| `n_fragments` | i32 (kept fragment count after top-N) |
| `predicted_im` | f64, nullable (1/K0, V s cm^-2); version 2 only |

`predicted_im` exists only when the library has an ion-mobility source, and its
presence is what "this library has 1/K0" means. predict-frag writes it when
`predict_frag.im_predictor` resolves to `im2deep`; `import_diann_lib.py` writes it when
the source library carries at least one finite, positive 1/K0 (`IM` or `IonMobility`),
with null for every other precursor. Such a table is schema
`("fragment_library_precursors", 2)`, chosen by the selector
`artifact::fragment_library_precursors(has_im)`. Every other library is version 1, with
the exact bytes it had before the column existed. Every site that records a precursor
table in the manifest (predict-frag, the library cache, an imported or prefiltered
library, the DeepLC rewrites, a band library, the second-pass library) reads the version
from the table's own footer (`predict_frag::precursors_schema`), so the manifest names the
version that was written. Readers select columns by name, so both versions load
everywhere; rt-im-train reads `predicted_im` for the 1/K0 calibration, and only on a run
whose seed carries `observed_im` (docs/08 section 7).

**fragment_library_fragments** (schema `("fragment_library_fragments", 1)`,
`schema.rs:14`), written at `predict_frag.rs:254-266`:

| column | type |
|---|---|
| `candidate_id` | u32 (foreign key into precursors) |
| `mz` | f64 (fragment m/z at its own `frag_charge`) |
| `predicted_intensity` | f32 |
| `name` | str (e.g. `b2`, `y3`) |
| `ion_type` | str (`b` or `y`) |
| `ordinal` | i32 (residue-count ordinal of the fragment) |
| `frag_charge` | i32 (1, or 2 when enabled) |
| `cardinality` | i32 (distinct precursors sharing this fragment's 0.01 Da m/z bin) |

`cardinality` is computed once over the whole library by `fragment_cardinality`
(`predict_frag.rs:457`), matching the binning the imported-library path uses. It
is diagnostic: `Library::load_for_stage` does not read it, and no stage consumes it yet.

Each artifact also gets an `ArtifactReport` (`predict_frag.rs:277-295`) recording
row count, blake3 content hash, params (`top_n`, `ms2pip_model`, `rt_predictor`,
`fragment_predictor`, and `im_predictor` when 1/K0 was predicted), a shared `stats` map
(`candidates`, `fragments`, `parse_errors`, the drop counts, and
`without_im` when 1/K0 was predicted), and `model_identity` (the concatenated
RT + fragment model ids, with the IM2Deep id appended when 1/K0 was predicted). Both reports share the same
`stats`/`model_identity`; only `rows` differs per artifact (`predict_frag.rs:282-286`).
The schema ids are the constants `artifact::FRAGMENT_LIBRARY_PRECURSORS` /
`artifact::FRAGMENT_LIBRARY_FRAGMENTS` (`schema.rs:13-14`). `run` itself returns
`(n_prec, n_frag)` (`predict_frag.rs:50,304`).

The library-input path (`--lib-precursors`/`--lib-fragments`) skips Stage C and
feeds externally built Parquet with these exact schemas directly into the library
loader. Library load never regenerates `predicted_irt`: the imported
value is read at `index.rs:86`, stored on the `Candidate` at `index.rs:200`
without validation beyond the column type, and consumed as-is by RT calibration.
Whatever the external builder put in that column is what the RT window is centered
on (see the modform-iRT gotcha below). The only thing that replaces it is the
optional DeepLC fine-tune, which is a separate orchestrator pre-step writing a new
precursor table; with fine-tuning off the imported column is used verbatim. Note
the asymmetry: Stage C guards its own predictions, bailing on a non-finite
predicted iRT or fragment intensity (`predict_frag.rs:140-153`), while the
imported path has no equivalent check.

`predict_frag::run` is driven by `PredictFragParams` (`predict_frag.rs:24-31`):
`peptidoforms` (input path), `out_precursors` / `out_fragments` (the two output
paths), `cfg` (`&PredictFragConfig`), `work_dir` (scratch dir for sidecar
Parquet), `rt_placeholder` and `run_has_im`.

## How it works

### predict-frag (`stages/predict_frag.rs:50`)

**Phase A: parse and enumerate fragments** (`predict_frag.rs:60-129`). Each
peptidoform row is parsed with `parse_peptidoform` and fragmented independently
(`fragments_of`), only to drop a row without a fragment: the fragments are generated
again when the intensities are assigned, so the library's untruncated fragments are never
all in memory at once,
so rows are mapped in parallel with rayon (`into_par_iter`, line 72). The closure
returns `RowOut::Raw`, `RowOut::ParseErr`, or `RowOut::Empty`. Fragment charges
are chosen per row by one of two rules. The default rule is charge 1 always, plus
charge 2 when the precursor charge is at least `charge2_from_precursor_charge`
(`predict_frag.rs:91-97`). When `charge_by_basic_residues` is set it supersedes
that rule (`predict_frag.rs:79-90`): every charge up to
`min(precursor_charge, 1 + basic_residue_count)` is requested, and each fragment
is then kept only at charges its own basic sites (Arg/His/Lys inside that
fragment) plus its N-terminal amine can hold. `collect` preserves row order, and
the sequential fold at `predict_frag.rs:116-124` reproduces the exact serial
`raws` order and `n_parse_err` count. The parsed form is stored on the `Raw`
struct so intensity/iRT assignment reuses it instead of re-parsing
(`predict_frag.rs:45-47`).

**iRT assignment** (`assign_rt`, `predict_frag.rs:308`). Native path calls
`native_irt` per candidate. DeepLC path deduplicates by peptidoform
string in first-seen row order (RT is charge-independent; `first_seen`, shared with the
IM2Deep request), runs the sidecar once over the unique set, then maps results back by
each row's index. Peptidoforms DeepLC returns no
prediction for are reported to `run`, which drops them together with every candidate
sharing their pair key (base peptide, charge, modification set), so a target and its
paired decoy leave together; the counts land in the library report as
`candidates_dropped_unpredicted` and `pairs_dropped_unpredicted` and in a warning. They
used to be anchored at `irt = 0.0` with a warning, which collapsed the RT window onto
the gradient origin for those candidates (docs/29 #17). `run_deeplc` also rejects a
returned id that was not requested or that appears twice. The DeepLC branch requires `deeplc_python`
and errors otherwise (`predict_frag.rs:318-321`); its returned model id is
`deeplc-<installed version>-base`, the version read from the interpreter. It was the literal
`"deeplc-4.0-mt"` until docs/30, which named a family, not the release that predicted.

**1/K0 assignment** (`ImRequest`). Only under `predict_frag.im_predictor`. The request
deduplicates by `(peptidoform, charge)` in first-seen row order, sends each pair's
precursor m/z, and writes the returned 1/K0 on the `Raw`, where it survives the drop and
the m/z sort. A candidate IM2Deep returns no value for joins the iRT and intensity misses
in `drop_unpredicted`: it leaves with its pair, under the same 2% ceiling, and the warning
counts it as `without_im`. The worker and its contract are in docs/13.

**intensity assignment** (`assign_intensities`, `predict_frag.rs:359`). Each
candidate's fragments are generated here, not at the parse (`keep_fragments`): the
intensities are assigned over all of them, then the fragment m/z limits and the top-N
cut apply, and only the kept fragments are stored. Native path calls
`native_intensities`. MS2PIP path runs the sidecar over
all candidates; an empty whole-map result is a hard error (`bail`,
`predict_frag.rs`). Per candidate, `ms2pip_values` looks each fragment up by
`(ion_byte, ordinal, charge)` and decides the regime from what the model emitted.
With a `*ch2` model (`HCDch2`, the default since 2026-09-07; `CIDch2`) the worker
returns the doubly charged series as `frag_charge` 2, every fragment takes the
prediction for its own charge, a missing key is `0.0`, and the candidate is
normalised to one peak. With a single-charge model (`HCD2021`, `HCD2019`, ...)
charge-2 fragments fall back to the native model, and because MS2PIP's TIC
fractions (roughly 0.02-0.3) and the fallback (roughly 0.19-0.5) live on different
scales, each charge group is max-normalised to its own peak before they compete
for top-N slots. That second regime is where the FASTA path failed on a whole
proteome: on the HYE library (9.8M peptidoforms, 6 fragments, charge-2 from
precursor charge 2) 78.6% of the kept fragments were charge-2 heuristics tied at
1.0, and the seed search found 0 confident PSMs at 1% on a real run, 41.6% decoys
among the top 1,000 seed scores. `HCDch2` with 12 fragments gave 19,308 confident
seeds on the same run (DIA-NN library: 21,856; `HCD2021`, 12 fragments, charge-2
only from charge 3: 14,412). A candidate MS2PIP returns nothing for (absent from
the map, or an empty per-candidate map) is dropped with its pair, exactly like a
DeepLC miss, rather than receiving the native heuristic under an MS2PIP model identity
(docs/29 #17); a fragment at `0.0` can still be dropped by top-N. MS2PIP requires `ms2pip_python` and errors
otherwise (`predict_frag.rs:371-374`); its model id is `format!("ms2pip-{model}")`
(`predict_frag.rs:446`).

**Both sidecars at once** (`assign_predictions`, `MUMDIA_PREDICT_FRAG_CONCURRENT=1`, off by
default). When the iRT comes from DeepLC and the intensities from MS2PIP or AlphaPeptDeep,
the two workers can run at the same time: they write disjoint fields of each candidate, and
each gets exactly the request and the thread count it gets alone, so the library is
byte-identical either way (measured on the fixture library, 3,820 precursors, DeepLC 4.5.0
and MS2PIP 4.2.0: identical precursor, fragment and seed tables; the stage took 9.1 s
concurrent against 14.7 s one after the other). It is opt-in because each worker sizes
itself from the engine's whole thread count: MS2PIP starts that many processes and DeepLC
takes that many torch threads, so together they ask for twice the CPUs and hold both
workers' memory. The fixture's saving is the workers' start-up. On the 9.8M-peptidoform HYE
FASTA library the two were DeepLC 19 min and MS2PIP 35-39 min in sequence, both CPU-bound,
and the pair's wall time and process-tree peak have not been measured. Giving each worker
half the threads instead would change DeepLC's torch thread count and so the last bits of
its predictions. To validate: a large FASTA build with and without the variable, comparing
the wall time, the process-tree peak and both library tables byte for byte. A DeepLC error is
reported first; a fragment-worker error is logged as soon as it happens and returned once the
DeepLC worker has exited.

**Deferred DeepLC** (`predict_frag.defer_deeplc_to_multihead`, default `true` since
2026-09-27, previously `false`). With
`rt_predictor = deeplc` the automatic multi-head calibration rewrites the iRT of every
standard-residue row against the run's anchors before anything reads it (the seed is
iRT-independent and only passes the column through), and a FASTA digest emits only standard
residues, so the library's DeepLC pass is work whose output is overwritten: about 19 minutes
on the HYE FASTA library. Set, `run` and `run-experiment` (grouped or not) write the native
model's iRT as a placeholder (`PredictFragParams::rt_placeholder`; the library's model
identity says `(placeholder: DeepLC deferred to the multi-head calibration)`), log that they
do, and fail if a multi-head summary reports any row it kept (`retained_imported > 0`,
`sidecar::require_every_row_repredicted`), because that row would keep the placeholder.
Ignored where the multi-head calibration does not run, with a log line, and by the standalone
`predict-frag` and `build-library`. Also not applied when the library cache already holds the
library as `build-library` stores it, with DeepLC's retention times
(`library_build::defers_deeplc`, decided once before the build): the search restores that
library and runs as with the setting off, since its placeholder key would miss the entry.
The seed's retention-time prior (`search_seed.rt_prior`, `soft` by default on diaPASEF) reads
iRT before the calibration, so on a placeholder library the seed predicts DeepLC's iRT for its
own rows alone (docs/07, "Retention-time prior"); the deferral and the library stay as they
are. The same holds for a library built with `build-library` under the default and passed as
`--lib-precursors`: it carries DeepLC's iRT, which the prior reads directly.
Measured on the fixture with DeepLC 4.5.0 on CPU and the native fragment
model: every output from the multi-head library on is byte-identical to a default run's,
including `psms_scored.parquet` and `peptides.tsv`; only the library table and the seed's
pass-through iRT column differ, and the run took 11 s against 21 s. On a real FASTA (the
E. coli entries of the ProteoBench HYE FASTA against `LFQ_Orbitrap_AIF_Ecoli_01`, MS2PIP
`HCDch2`, DeepLC 4.4.0) `psms_scored.parquet`, the three quant tables and both TSVs were
byte-identical and the run went from 14:56 to 12:29, which is why it is the default. The
library table is then no longer a DeepLC library: set `false` for a build that is meant
to be reused as `--lib-precursors`.

**finite guard** (`predict_frag.rs:140-153`). Every candidate's iRT and every fragment
intensity, over all fragments as assigned (recorded per candidate before the m/z limits and
the top-N cut), is checked for finiteness after the unpredicted candidates are dropped, and
a non-finite value is a hard error. A NaN from a misbehaving sidecar would otherwise
misorder the top-N sort and corrupt every downstream spectral-similarity feature.

**Fragment m/z limits** (opt-in). With `predict_frag.fragment_mz_min` and/or
`fragment_mz_max` set (Th, inclusive), every fragment outside the range is removed after
the intensities are assigned and before the top-N selection (`retain_fragments`, in
`keep_fragments`). The order matters
both ways: filtering before prediction would change what the models see and how their
intensities are normalised, and filtering after the top-N would leave a slot to a
fragment the MS2 scan range cannot record. The kept fragments keep their predicted
intensities; nothing is renormalised. A candidate left without a fragment is dropped
together with every candidate sharing its pair key, as an unpredicted one is
(`drop_unpredicted`), so a target never stays while its decoy leaves; a range that
leaves no candidate is an error. The report records `fragments_out_of_mz_range`,
`candidates_dropped_without_fragments_in_range` and
`pairs_dropped_without_fragments_in_range` (and the two limits under `params`) only when
a limit is set; without one the code path is the one it always was. The limits change
which fragments are scored, so they stay off by default until they are measured with
seeds on two acquisitions and an entrapment pool (CLAUDE.md, acquisition-specific
fragment caps). The precursor-side counterpart, which changes no identification inside
its range, is `peptidoforms.precursor_mz_min` / `precursor_mz_max` (docs/05).

**top-N and candidate_id** (`keep_fragments`). For each candidate, as its intensities
are assigned, fragments are ranked by predicted intensity descending (a stable sort, ties in
fragment order), truncated to `top_n_fragments`, then re-sorted ascending to restore stored
order; an in-place forward-swap gather compacts the kept fragments, and the vectors are
shrunk to them. Candidates are independent here, so the pass runs under `par_iter_mut`.
Candidates left with zero fragments are dropped (`retain`, line 173). Then `raws` is sorted
by `precursor_mz` with a parallel STABLE `par_sort_by` (`predict_frag.rs:178`,
same result as the serial stable `sort_by`), and `candidate_id` is assigned by
`enumerate` over that order (`predict_frag.rs:210-211`). This is the single most
load-bearing invariant of
the whole subsystem: `candidate_id` is the dense precursor-m/z rank, which is what
lets the index recover the isolation-window candidate slice by binary search and
lets `candidate_id` directly index the dense accumulator.

### The native predictor models (`predict.rs`)

Both native fallbacks are deterministic and Python-free, so the engine runs with
zero external dependencies. `native_irt` (`predict.rs`) sums a self-derived
per-residue hydrophobicity coefficient (`rt_coeff`, `predict.rs:27-53`, clean-room,
not a borrowed vector), adds `0.01 * mod_mass` per modified residue, and adds a
`sqrt(length)` term so very long peptides do not elute infinitely late; `identity`
is `native-rt-v1`. `native_intensities` (`predict.rs`) weights y ions at 1.0 and b
ions at 0.75, scales by a mid-sequence positional factor `1 - 0.5*|ordinal-L/2|/(L/2)`
(mid-sequence fragments are more intense), halves charge-2 fragments, then
max-normalizes the whole vector to its peak; `identity` is `native-frag-v1`. The two
identities are the constants `NATIVE_RT` and `NATIVE_FRAG`; the sidecar paths emit their
own id strings, above.

**A search refuses them unless told otherwise.** The native models are a fallback, and a
fallback that runs silently is how a search ends up without retention-time calibration:
their intensities rarely give the seed a confident target, so every run is extracted over
the whole gradient, and a FASTA search on them finds a small fraction of what the same
engine finds on an MS2PIP, AlphaPeptDeep or DIA-NN-predicted library (one desktop search:
33.6k precursors against 129k). So `run`, `run-experiment`, `build-library` and
`predict-frag` refuse a FASTA library whose fragment intensities are native
(`predict_frag.predictor = native`), or whose retention times are native
(`rt_predictor = native`) with nothing that replaces them: a DeepLC fine-tune
(`rt_im_train.finetune_deeplc`) or an explicit multi-head head count
(`rt_im_train.multihead_calibration` > 0; the automatic default never runs on a native
retention time). The refusal comes before the digest, names what is native and gives the
fixes: MS2PIP or AlphaPeptDeep with DeepLC (`configs/examples/fasta-sidecars.json`,
`fasta-peptdeep.json`, `diapasef.json`, checked with `mumdia doctor --config`), or a library
predicted by DIA-NN and imported. Both predictor keys default to `native`, so a FASTA search
without `--config` is refused with the same message (`stages/rt_health.rs`,
`refuse_native_predictors`).

`predict_frag.allow_native_predictors = true` builds the library on them anyway, with the
start-of-search warning; `configs/examples/native.json`, the CI smoke test and the
Python-free tests set it. The key is never part of the canonical configuration, so a run that
sets it keeps the configuration hash and the artifacts of the same run before the refusal
existed. An imported library reads no `predict_frag` setting and is never refused.

### The sidecar file contract (`sidecar.rs`)

Sidecars follow a positional-CLI Parquet contract (no JSON request file): write an
input Parquet, invoke `python script arg...`, read an output Parquet keyed by id.
The two tables of a predictor call (`<tag>_in_<PID>.parquet`, `<tag>_out_<PID>.parquet`
in the work directory) are removed once the output has been read back, unless
`MUMDIA_KEEP_HANDOFF=1`; a failed worker leaves them in place. Every worker runs with
UTF-8 I/O (`PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`).

- `run_ms2pip` (`sidecar.rs:42-78`): input columns `id` (u32), `peptidoform`
  (str), `charge` (i32); output columns `id`, `ion_type` (str), `ordinal` (i32),
  `intensity` (f32). Returns `candidate_id -> (ion_byte, ordinal) -> intensity`;
  `ion_byte` is the first byte of `ion_type` (`b'?'` if empty, `sidecar.rs:72`).
  Argv is `[input, output, model]` (`sidecar.rs:63`).
- `run_deeplc` (`sidecar.rs:81-105`): input columns `id`, `peptidoform`; output
  columns `id`, `predicted_rt` (f32). Returns `id -> predicted_rt`. Argv is
  `[input, output]`.
- `run_deeplc_finetune` (`sidecar.rs:111-155`): fine-tunes the DeepLC RT model on
  confident seed PSMs and writes a new output precursor table with updated
  `predicted_irt`; it does not modify the input library.
  Positional contract `deeplc_finetune.py <lib_in> <seed> <lib_out> --epochs E
  --patience P --q-train Q --batch B`. Invoked by `run` between search-seed and RT
  calibration, not by predict-frag. Its output is a library artifact, not a
  per-run one, so it can be produced once and reused. Measured on one run, a
  library fine-tuned once plus the per-run LOESS in rt-im-train gave a reported
  median |RT residual| of 6.06 s against 6.14 s for a per-file fine-tune of the
  same run, while the per-file fine-tune cost 2,166 s of a 5,127 s run (the
  fine-tune itself plus whole-library iRT prediction over roughly 5M
  peptidoforms). Both residual figures are the in-sample `cal.json` fit
  diagnostic, so read them as "equal or marginally better", not as an RT error
  estimate. See `docs/08_rt_im_train.md`.
- `run_worker` (`sidecar.rs:217-233`) is the shared launcher; it bails if the
  process exits non-zero. `utf8 = true` sets `PYTHONUTF8=1` and
  `PYTHONIOENCODING=utf-8` (DeepLC/Keras/torch crash on the Windows cp1252 console);
  it is on for the DeepLC and fine-tune calls, off for MS2PIP.

### Library load and the bucketed inverted index (`index.rs`)

A stage loads its library with `Library::load_for_stage(precursors, fragments,
fragment_offset, precursor_span, bucket_size, build_bucketed)`: the whole table, a band
file, or a row span of the whole table. Callers that use the default fragindex backend
pass `build_bucketed = false`, which skips the bucketed arrays entirely: they are a full
extra copy of every library fragment plus a global sort, all of it dead when
`page_search` is never called. `page_search` early-returns on the resulting empty index,
so skipping is safe.

`load_for_stage` reads the precursor columns it needs (`load_precursors`, `index.rs:269`)
and the fragment artifact column-projected to
`candidate_id`/`mz`/`predicted_intensity`/`name` (`PASS2_COLUMNS`, `index.rs:563`;
`ion_type`, `ordinal`, `frag_charge` and `cardinality` are never read). It validates
the label column (only `"target"`/`"decoy"` allowed, via `fdr::validate_labels`,
`read_is_decoy`, `index.rs:181-213`), then regroups fragments per candidate with a
counting sort into flat contiguous arrays (`load_fragments`, `index.rs:457`), so
`cand_frags(cid)` returns three parallel slices for one candidate
(`index.rs:1549-1561`): m/z, predicted intensity, and INTERNED fragment-name ids
(indices into `frag_name_dict`, resolved with `frag_name_str`; `index::NameIds`, one byte
per fragment while the library has at most 256 names and two beyond).
Names are interned rather than stored as `String` because they come from a tiny
repeating vocabulary and a per-fragment `String` costs about 24 bytes of struct
before any text. The `name` column is read through its parquet dictionary
(`TableFile::batches_dict`, `Dictionary(Int32, Utf8)`), so a row costs a key lookup
in a per-batch memo (`StrInterner`) rather than a hash of its text; the ids are
still assigned in first-appearance order over the rows the load keeps, so a partial
load never interns a name that only a skipped row carries.
`n_candidates()` is the candidate count.

The load is parallel and its arrays are bit-identical to the serial load. The eight
precursor columns and the `candidate_id` check are read concurrently, one reader
each, and their results are taken in the serial order, so a table with several
problems is refused with the same message. The fragment table is cut into
row-contiguous parts (`TableFile::row_parts`: row groups, merged to about one part per
thread, and page-aligned ranges inside a row group that carries an offset index;
without an offset index a group is never split, because every part would decode the
pages before its own). Pass 1 counts the parts concurrently into atomic counters and
records whether the kept ids ascend. When they ascend over the whole table, which is
the layout every library writer produces, the counting sort is the identity, so each
part fills its own contiguous slice of the output (`split_at_mut`) and interns names
locally; the dictionaries are merged in part order, which is first appearance in file
order. Otherwise pass 2 is the serial scatter. Within a part the four columns are
decoded by one reader each, in parallel and one batch ahead of the placement
(`colread::for_each_zipped`, `rayon::join` only, so it cannot deadlock on a small
pool). Measured on the AIF library at 16 threads: 990 ms to 350-440 ms for the
one-row-group file pyarrow wrote, and to 175 ms for the same library in 1M-row groups
with an offset index. Every load logs `library: loaded` with its candidate and fragment
counts, the precursor-table and fragment-table phases (`precursor_ms`, `fragment_ms`) and
the total (`elapsed_ms`); every index build logs `fragindex: built` with its posting, bin
and chunk counts, whether it holds the payload, the tolerance and `elapsed_ms`. A stage's
own "loaded" line brackets the library load, the spectra decode and the index build
together, so these lines are what splits that interval.

Errors do not depend on that part layout. Pass 1 refuses `candidate_id` defects (a
NULL, or an id past the precursor count on a full load); pass 2 the others (NULLs in
the four columns, non-finite m/z or intensity). Within a pass the table is refused on
its first defective row in file order, whatever the kind of defect: every batch
reports its first bad row across all its checks rather than check by check, and the
parts' results are taken in part order, so the serial and the parted pass name the
same row. The one check that belongs to no row, more distinct fragment names than
the `u16` id holds, is met at the row that introduces the 65,536th name on the
serial pass and at the dictionary merge on the parted one.

The seed's m/z-only load (`Library::load_mz_only_for_stage`) runs the same
two passes over the same four columns with the same checks, and then stores only the
fragment m/z: `frag_int`, `frag_name_id` and the name dictionary stay empty, so
`fragment_payload_released()` is true, `cand_frags` panics and `cand_frag_mz`
(`index.rs:1566`) is the fragment accessor it serves. A library the full load would
refuse is therefore refused at the seed with the same message; what the seed saves
is the 5 or 6 bytes per fragment those two arrays hold, not their decode.

The library is structure-of-arrays, indexed by local candidate id: one column per
precursor field (`peptidoform_id`, `base_peptide_id`, `charge`, `predicted_irt`,
`is_decoy`), the peptidoform text as one arena (`peptidoform(cid)`), the protein
interned (`protein(cid)`; an empty value reads as `UNASSIGNED`), the fragment slice
bounds as one CSR array (`frag_offsets`, `frag_range(cid)`; `u32` per entry, with the few
indices where the high word steps kept apart past 2^32 - 1 fragment rows,
`mumdia::offsets`), and `prec_mz`
as an `Arc<[f64]>` that every `FragIndex` built from the library shares instead of
copying. `cand(cid)` returns the fields of one candidate as a borrowed `CandInfo`.
Extract loads through `Library::load_for_extract`: past `WRITER_COLS_RESIDENT_MAX`
(50 million) precursors, the peptidoform text, the proteins, `base_peptide_id` and
`predicted_irt` are validated as in any load and then dropped, before the fragments
are read, because extract uses them only for the rows it writes. A `WriterCursor`
reads them again from the precursor table as those rows, which ascend by candidate,
are written (`docs/09_extract.md`).
The struct-per-candidate layout it replaced held two owned `String`s, a duplicate
`precursor_mz`, its own position as `candidate_id` and two `usize` bounds, about
180 bytes per precursor against about 60 now (measured on the AIF library,
1.8M precursors: seed peak 1,226 to 1,045 MB, extract peak 1,717 to 1,517 MB, with
byte-identical outputs). `Candidate` survives as the owned input record of
`Library::from_candidates`, which tests and benchmarks use to build a library in
memory. `is_decoy` is derived from the `label` string (`label == "decoy"`); the
string label is not otherwise retained.
When `build_bucketed` is true, `load_with` then builds the bucketed inverted index
(`index.rs:1318-1348`):

1. Emit one `(frag_mz as f32, candidate_id, frag_int)` entry per fragment.
2. Globally sort entries by fragment m/z with `par_sort_by` (parallel stable
   sort, identical result to the serial stable sort, `index.rs:1331`).
3. Chunk the sorted entries into fixed buckets of `bucket_size` (floored at 1 via
   `bucket_size.max(1)`, `index.rs:1318`); record each bucket's first (== minimum)
   m/z in `bucket_min`; within each bucket sort by `candidate_id`
   (`index.rs:1334-1338`).
4. Split into the three parallel arrays `idx_mz`/`idx_cid`/`idx_int`.

`page_search` (`index.rs:1621`) probes this index for an observed neutral m/z `q`.
It early-returns on a degenerate window or empty index (`cand_hi <= cand_lo ||
idx_mz.is_empty()`, `index.rs:1629-1631`). Otherwise `ppm_bounds(q, tol_ppm)` gives
the query window `[lo, hi]` (cast to f32); the first bucket is
`partition_point(|m| m <= lo32).saturating_sub(1)` and the last is
`partition_point(|m| m <= hi32)` over `bucket_min` (`index.rs:1637-1642`); within
each bucket, because `idx_cid` is ascending, two `partition_point` calls narrow to
the `[cand_lo, cand_hi)` slice (`index.rs:1649-1650`); a linear tail applies the
exact f32 m/z bound (`index.rs:1651-1657`). `candidate_range` (`index.rs:1612`) turns
an isolation window into `[lo, hi)` over `prec_mz` by two `partition_point`s (`m <
win_lo` for `lo`, `m <= win_hi` for `hi`, so `win_hi` is inclusive and `win_lo`
exclusive).

### The fragindex CSR matcher (`matchers/fragindex.rs`)

`FragIndex::build` (`fragindex.rs:78`) produces the CSR layout, keyed by log-space
bin, of a two-pass counting sort. That serial counting sort is described first
(`build_serial`, `fragindex.rs:310-367`, kept under `cfg(test)` as the reference);
the parallel build that replaced it follows. It first derives the m/z range from the
min and max of `lib.frag_mz` (`geometry`, `fragindex.rs:260-305`); if the library is
empty (no finite bound) it falls back to `[1.0, 2.0]` (`fragindex.rs:300-303`), and it
clamps the arguments to `LogBins::new` so `mz_min >= 1.0` and `mz_max > mz_min`
(`fragindex.rs:304`). `LogBins::new` (`binning.rs:27`) asserts `mz_min > 0 &&
mz_max >= mz_min` and precomputes the geometry: `delta = tol_ppm * 1e-6`, bin
width `w = ln(1 + delta)`, `inv_w`, `ln_min`, and `n_bins = floor(span * inv_w)
+ 2` (the `+2` pads the top so `bin+1` never overflows). `LogBins::bin`
(`binning.rs:49`) maps m/z to `floor((ln(mz) - ln_min) * inv_w)`, clamped to
`[0, n_bins-1]` (m/z <= 0 or <= `mz_min` maps to bin 0). Pass 1 counts
per-bin occupancy with the `+1` counting-sort offset (`fragindex.rs:332-335`); a
prefix sum turns counts into CSR start offsets (`fragindex.rs:336-338`); pass 2
scatters postings in candidate-id order (`fragindex.rs:343-355`) so `post_cand` is
ascending within every bin.

The build runs in parallel and its arrays are bit-identical to that serial counting
sort (kept as `FragIndex::build_serial` under `cfg(test)` and compared array by
array, including m/z on bin edges and one ULP either side, zero, negative and
subnormal values, the top bin, NaN and both infinities). The m/z range is a parallel
min/max over the finite values, which is exact. The fragments are cut into chunks at
candidate boundaries; pass 1 counts one bin histogram per chunk, and chunk `j`'s
slots in bin `b` start at `bin_start[b]` plus the counts of chunks `0..j` in that
bin (the cursor holds the second term), so the chunks own disjoint slots and follow each other in candidate order within
every bin. Pass 2 scatters the chunks concurrently into atomic posting arrays with
relaxed stores (safe Rust; the workspace forbids `unsafe`), which are then converted to
plain arrays in place. The chunk count is one per thread, capped so a chunk holds at
least 65,536 postings and the histograms stay under half of one posting array.
Measured on the AIF library (20.6M postings, 180k bins, 16 threads): 560-660 ms to
159-210 ms. Postings are Structure-of-Arrays
(`post_cand`/`post_mz`/`post_int`/`post_frag`) so the verify hot loop decides on
`post_mz` alone and wants the other three only where a posting verifies.

`FragIndex::build_mz_only` (`fragindex.rs:99`) is the seed's index: the same geometry,
`bin_start`, `post_cand` and `post_mz`, bit for bit, and no `post_int` or `post_frag`
(`has_payload()` is false, `fragindex.rs:105`), 6 bytes per posting less. The seed
probes it through `probe_peak_cand` (`fragindex.rs:425`), which visits the same bins
with the same narrowing, the same exact predicate and the same posting order as
`probe_peak` and reports the candidate only. The payload probes (`probe_peak`,
`window_narrow` and the windowed probes built on it) assert `has_payload()` and panic
on an m/z-only index rather than returning zeros.

`FragIndex` shares the library's `prec_mz` (the same `Arc<[f64]>`, not a copy) and
exposes `n_cand()` (`fragindex.rs:369`) and a
`candidate_range` (`fragindex.rs:381-384`) with the same `[lo, hi)` semantics as
`Library::candidate_range`, so a caller holding only the index can still narrow to
the isolation window. `probe_peak` (`fragindex.rs:396`) early-returns on a
degenerate window (`cand_hi <= cand_lo`, `fragindex.rs:407`), then probes bins
`bin(peak)-1 ..= bin(peak)+1` (clamped, `fragindex.rs:411-412`), narrows each bin
to `[cand_lo, cand_hi)` by binary search over the ascending `post_cand`
(`narrow_bin`, `fragindex.rs:519-529`), and verifies each posting with the exact
`within_ppm` predicate in f64 (`emit_range`, `fragindex.rs:556-576`). Its callback
receives `(cid, post_mz_f64, post_int, post_frag)`, where `post_frag` is the
candidate-local fragment ordinal that extract carries through directly (the
bucketed path has to recover it via `local_frag_index`).

`probe_peak_win` (`fragindex.rs:470`) is a drop-in for `probe_peak` that takes a
`WindowNarrow` (`fragindex.rs:612`), a lazily filled per-isolation-window cache of
each bin's `[cand_lo, cand_hi)` posting sub-range built by `window_narrow`
(`fragindex.rs:579`). `cand_lo`/`cand_hi` are fixed for a whole isolation window
and every scan of that window revisits the same bins, so the two binary searches
per bin happen once per `(window, bin)` instead of once per peak. Semantics and
callback order are identical, which the test
`probe_peak_win_matches_probe_peak_callback_for_callback` (`fragindex.rs:823`)
asserts posting-for-posting.

`probe_peak_win_binned` (`fragindex.rs:489`) is the same probe again with the bin
handed in rather than computed, and `bin_of` (`fragindex.rs:461`) is what computes
it; `probe_peak_win` is now just `probe_peak_win_binned` with `bin_of` applied, so
the three cannot drift. The bin is a `ln()`, and the point of splitting it out is
NOT to cache it across calls but to let the caller compute it in a pass of its own:
extract fills a task-local per-scan scratch of `(q_mz, bin)` and then probes from
the scratch, which measures 9-15% faster than computing the bin inside the probe
even though the number of `ln()` calls is identical, because the separate pass takes
the `ln()` off the dependency chain the bin-cache load and then the posting loads
hang from (`docs/09_extract.md`, `tests/bench_fragindex.rs`).

**Task-local indexes (`LocalIndex`, 2026-09-25).** Extract's default streamed
accumulation no longer probes the global index at all. Each probing task owns one
candidate sub-range `[cand_lo, cand_hi)` of one isolation window, and builds a
`LocalIndex` over exactly that sub-range's fragments: a counting sort by bin,
scattered in candidate order and, within a candidate, in fragment order. Within a
bin that is the order the global build leaves the postings in (`post_cand`
ascending, then the ordinal), and a narrowed global bin is a contiguous run of it, so
every bin of the local index holds the narrowed global bin's postings in the same
order. The bins are the whole library's geometry (`FragIndex::geometry`, the same
`LogBins` `build` uses); a geometry fitted to the sub-range would partition m/z
differently and emit the same matches in a different order across the three probed
bins. The three probed bins are adjacent in the local CSR, so the local probe
verifies one contiguous run of postings with the same `within_ppm` predicate.
`BinnedProbe` is the common entry point: `LocalIndex` and `NarrowedProbe` (the
global index plus a `WindowNarrow`, the previous path, kept as the reference)
implement it, and `a_local_index_probes_exactly_what_the_narrowed_global_index_probes`
compares the two callback for callback over empty, single-candidate, gappy, ragged
and whole-library sub-ranges at 20 and 7.5 ppm, including clamped and non-finite
probe m/z.

A task's local index holds 14 bytes per posting of its sub-range plus 4 bytes per bin
between its first and last occupied bin, which is less than the 8 bytes per bin of
the `WindowNarrow` it replaces. Without a per-peak claim it is built without the
predicted intensities (`LocalIndex::build(.., with_intensity = false)`, 10 bytes per
posting; the probe then reports 0.0, which nothing reads), and the tasks of windows
that select the same candidate range share one index. Extract then builds the global index only when a path
needs arbitrary candidate windows (the two-pass arbitration, `emit_demix_features`),
so the default run skips the global build and its 14 bytes per library fragment
(about 1.9 GB on the HYE library, 34 GB on a monolithic 203M-precursor library).
Extract logs `extract: task-local fragment indexes` with the task count, the indexes
built (`index_builds`, fewer than the tasks where windows share a candidate range), the
postings indexed across those builds (a candidate in windows of different m/z ranges is
indexed once per range), the library's fragment count and the largest index in bytes.

Sharing one fill between several tasks is a different thing and was tried and
reverted: see `docs/09_extract.md`. `bin` is clamped into range, so a stale one
cannot index out of bounds, but it will probe the wrong bins and drop matches
silently, which is why extract keeps `q_mz` and its bin in one scratch entry and
reads both out of it rather than evaluating the m/z twice.
`a_bin_past_the_top_is_clamped_not_a_panic` pins the clamp, the third comparison
inside `probe_peak_win_matches_probe_peak_callback_for_callback` pins that the
binned entry point is a drop-in, and `bin_of_is_the_bin_the_probe_uses` pins the
`u32` cast and the clamped edges (a modest test: `bin_of` is `bins.bin(mz) as u32`,
so it can only fail on a truncation needing more than 2^32 bins).

`emit_range` slices the four posting arrays once and zips them rather than indexing
each per posting, and returns early on an empty range, which is what a narrow
candidate window mostly produces. Measured against the indexed loop it replaced, in
the same binary over the same index: -9.3 / -5.7 /
-6.3 / -6.7% at 1, 8, 64 and 512 postings in the range. That is a percentage OF THE
VERIFY LOOP, not of the probe: at the widest arm of `bench_probe` the whole verify
loop is about 11% of a probe, so the ceiling end to end is under 1% and the AIF
extract A/B cannot resolve it. It is kept for being free, not for moving the stage.
The `within_ppm` call is deliberately left alone: precomputing m/z bounds from
`peak_mz` once would round differently from the per-pair `hi - lo <= tol * 1e-6 * lo`,
and the tolerance edge decides real matches.
`emit_range_pairs_every_posting_with_its_own_columns` (`fragindex.rs:656`) pins that
every within-tolerance posting is emitted exactly once carrying its own candidate,
intensity and ordinal, over a run long enough for a mis-aligned slice to show.

`SeedScratch` (`fragindex.rs:354`) is the epoch-stamped dense accumulator:
`stamp[cc]` records the last epoch a candidate was touched; `epoch` is incremented
before each scan (`fragindex.rs:324`) and starts at 0 so 0 is never a live epoch;
on first touch the score is zeroed and the candidate pushed to `touched`
(`fragindex.rs:334-339`); after a scan only touched candidates are read. Its
arrays are indexed WINDOW-relative against a `base` of `cand_lo`, so they are
sized by the widest candidate window rather than by the library (16 bytes per
candidate per rayon worker would otherwise be allocated and almost entirely never
touched); `ensure` grows them on demand, so an undersized `new(cap)` is safe. The
seed accumulates a fused `(count, obs_sum)` semiring where `obs_sum` sums the
observed peak intensity per matched posting (predicted intensity deliberately
discarded, `fragindex.rs:341`), and exposes the touched set plus per-candidate
`count(cid)` / `obs_sum(cid)` getters (`fragindex.rs:348-363`). The state is
array-of-structs: a candidate's stamp, count and observed sum share one 16-byte
slot, so a matched posting updates one cache line instead of three. It also keeps a
QUALIFIED list (`with_min_count`, `qualified()`): a candidate is appended when its
count reaches the seed's `min_matched_peaks`, so scoring walks only the candidates it
can report. The seed then sorts them by score and candidate id, a total order, so the
scored list is the one the filter over `touched` gave. Measured against the three-array
accumulator it replaced: 5% faster on a 60,000-candidate window that fits in
cache, 2.05x on a 2M-candidate window (32 MB of slots) that does not; the probe
through `probe_peak_cand` visits the postings in `probe_peak`'s order.

The test-module function `score_scan_count_dot` (`fragindex.rs`) is a separate,
non-`SeedScratch` scorer used only by the equivalence gate: it accumulates
`(count, dot)` per candidate over one scan, where `dot` is the sum over matched
postings of `predicted_intensity * peak_intensity` (both widened to f64, distinct
from `SeedScratch`'s observed-only `obs_sum`), collects into a `HashMap`, and
returns the result sorted by candidate id. The `naive` band-join scorer (`naive.rs`,
compiled for tests only) computes the identical `(count, dot)` under the
same f32-rounded `within_ppm` predicate (`naive.rs:30-33`), which is what lets the
gate assert exact Count equality and near-exact Dot equality.

**The +/-1 probe exactness.** The correctness of probing only three bins rests on:
two m/z values within tolerance differ by at most one bin. Proof sketch: within
tolerance means `|ln(a) - ln(b)| <= w`, one bin width, so the two points span at
most two adjacent bins (`binning.rs` test
`within_tol_pairs_are_at_most_one_bin_apart`). One subtlety makes this exact in the
implementation: posting m/z is stored f32, so build bins each posting by the
**same f32-rounded value** the verify uses (`fragindex.rs:85` and
`fragindex.rs:102`), not the raw f64. Binning by raw f64 while verifying the f32
value could place a posting two bins from the peak and silently drop a
boundary-straddling within-tolerance pair. The test
`probe_finds_within_tol_across_bin_boundaries` (`fragindex.rs:597`) sweeps the m/z
range to guard this.

**The bucketed fallback vs fragindex predicate.** The two backends do not use the
same tolerance predicate. `page_search` uses `ppm_bounds` (a window symmetric
around the query `q`, `constants.rs:78`). `fragindex` uses `within_ppm` (a
min-relative predicate, `hi - lo <= tol_ppm*1e-6*lo`, `constants.rs:92`). These
differ at the tolerance edge, so a handful of edge pairs are accepted by one and
not the other. On AIF full-range-window data the predicate difference shifts
identifications enough to matter, which is why the bucketed path is retained for
A/B (`config.rs:30-35`). The fragindex `probe_peak` and its `naive` band-join both
verify under `within_ppm` on f32-rounded m/z (`naive.rs:30`), so the equivalence
gate is not contaminated by storage precision.

### Wiring into stages

Both stages build the fragindex backend only when `MatcherKind::Fragindex` is
selected and otherwise fall through to the bucketed `Library` path.
search-seed: `FragIndex::build` at `search_seed.rs:63-64`; fragindex path
`seed_fragindex_windows` parallelizes across isolation-window groups with a
per-worker `SeedScratch` sized to the widest candidate window and a deterministic
total-order merge (`search_seed.rs:367-477`); bucketed path stays serial and uses
`page_search` (`search_seed.rs:84`). extract selects inside `Prober::probe`
(`extract.rs:44-81`): fragindex carries the true generating fragment ordinal in
`post_frag` and uses the cached `probe_peak_win` when the caller supplies a
`WindowNarrow`, whereas the bucketed path recovers the ordinal by nearest stored
m/z (`Library::local_frag_index`, `index.rs:325`).

## Key types and functions

| name | file:line | what it does |
|---|---|---|
| `PredictFragParams` | `predict_frag.rs:24` | Stage C entry args: in/out paths, `cfg`, `work_dir`, `rt_placeholder`, `run_has_im` |
| `predict_frag::run` | `predict_frag.rs:50` | Stage C entry: parse, fragment, assign intensity/iRT, top-N, sort, write; returns `(n_prec, n_frag)` |
| `Raw` | `predict_frag.rs:34` | one candidate pre-assignment; caches the `ParsedPeptidoform` so RT/intensity reuse the parse |
| `assign_rt` | `predict_frag.rs:308` | native or DeepLC iRT; emits the DeepLC-miss warning; DeepLC id `deeplc-<version>-base` |
| `assign_intensities` | `predict_frag.rs:359` | native or MS2PIP intensity with per-charge-group normalization + native charge-2 fallback; MS2PIP id `ms2pip-<version>-{model}` |
| `fragment_cardinality` | `predict_frag.rs:457` | distinct precursors per 0.01 Da fragment-m/z bin, per fragment row; diagnostic column, no consumer yet |
| `native_irt` | `predict.rs` | additive retention-coefficient model + `sqrt(len)` + `0.01*mod` term (terminal groups included; 0 for a peptidoform without one, so every earlier prediction is unchanged), identity `NATIVE_RT` = `native-rt-v1` |
| `native_intensities` | `predict.rs` | heuristic b/y intensity model (y=1.0, b=0.75, mid-seq positional, charge-2 x0.5), max-normalized, identity `NATIVE_FRAG` = `native-frag-v1` |
| `resolve_script` | `sidecar.rs:20` | locate a worker script (an absolute directory as given, else exe dir/dir, exe dir/scripts, and the working directory LAST; docs/31 F3) |
| `run_ms2pip` | `sidecar.rs:42` | MS2PIP client; in `id`/`peptidoform`/`charge`, out `id`/`ion_type`/`ordinal`/`intensity`; returns `cid -> (ion_byte, ordinal) -> intensity` |
| `run_deeplc` | `sidecar.rs:81` | DeepLC client; in `id`/`peptidoform`, out `id`/`predicted_rt`; returns `id -> predicted_rt` |
| `run_deeplc_finetune` | `sidecar.rs:111` | DeepLC multitask fine-tune; `deeplc_finetune.py <lib_in> <seed> <lib_out>` + epoch/patience/q-train/batch flags (called by `run`, not predict-frag) |
| `run_worker` | `sidecar.rs:217` | shared launcher; bails on non-zero exit; `utf8` sets `PYTHONUTF8`/`PYTHONIOENCODING` |
| `Candidate` | `index.rs:43` | one candidate as an owned record; only the input of `Library::from_candidates` (tests, benchmarks). A loaded library holds the same fields as columns |
| `CandInfo` / `Library::cand` | `index.rs:59` / `index.rs:1506` | one candidate's precursor fields, borrowed from the library's columns |
| `Library` | `index.rs:81` | columnar library indexed by local candidate id: per-field precursor columns, a peptidoform arena, interned proteins, CSR `frag_offsets` (`u32`, split past 2^32 - 1 fragment rows), the fragment m/z, intensity and interned-name arrays, `prec_mz` as an `Arc<[f64]>` shared with `FragIndex`, plus the optional bucketed inverted index |
| `Library::load_for_stage` | `index.rs` | read Parquet, validate labels, group fragments, enforce preconditions; parallel (concurrent precursor columns, parted fragment passes) and bit-identical to the serial load; the whole table, a band file against the library-wide fragment table, or a row span of the whole table (isolation-window groups); can skip the bucketed index |
| `Library::load_mz_only_for_stage` | `index.rs` | the seed's library: precursor columns and fragment m/z; the payload columns are decoded and checked as the full load checks them, then discarded |
| `Library::from_candidates` | `index.rs:1405` | build a library in memory from `Candidate` records and fragment arrays (tests, benchmarks) |
| `Library::n_candidates` / `peptidoform` / `protein` / `frag_range` | `index.rs:1480` / `:1486` / `:1493` / `:1499` | candidate count; the peptidoform text (arena slice); the protein group (empty reads `UNASSIGNED`); the candidate's range of the fragment arrays |
| `Library::cand_frags` / `cand_frag_mz` / `frag_name_str` | `index.rs:1549` / `:1566` / `:1540` | per-candidate (m/z, intensity, interned name id) slices, which panic on a library without the payload; the m/z slice alone, which every library serves; name-id resolver |
| `Library::page_search` | `index.rs:1621` | bucketed probe: bucket select -> candidate slice -> f32 ppm verify |
| `Library::candidate_range` | `index.rs:1612` | isolation window -> `[lo, hi)` over `prec_mz` |
| `Library::local_frag_index` | `index.rs:1596` | nearest-stored-m/z fragment ordinal (bucketed path only) |
| `colread::for_each_zipped` / `first_err` | `colread.rs:27` / `:83` | one reader per column, the next batch of every column decoded while the caller processes the current one (`rayon::join` only); the first error of a parallel collect in part order, which is the first bad row in file order |
| `LogBins` / `LogBins::bin` | `binning.rs:11` / `binning.rs:49` | log-space bin geometry and mapping |
| `FragIndex::build` / `build_mz_only` / `has_payload` | `fragindex.rs:78` / `:99` / `:105` | CSR build at a fixed tolerance, in parallel and bit-identical to the serial counting sort; derives the m/z range from the library. `build_mz_only` omits the intensity and ordinal postings, and `has_payload` says which kind an index is |
| `FragIndex::probe_peak` / `probe_peak_cand` | `fragindex.rs:396` / `:425` | +/-1 bin probe + `within_ppm` verify, candidate-window narrowed; `probe_peak` calls back `(cid, mz, int, frag)` and needs the payload, `probe_peak_cand` calls back `(cid)` in the same order and serves an m/z-only index |
| `FragIndex::probe_peak_win` / `window_narrow` / `WindowNarrow` | `fragindex.rs:470` / `:579` / `:612` | same probe with the per-window bin-narrowing cache amortized |
| `LocalIndex` / `BinnedProbe` / `NarrowedProbe` / `FragIndex::geometry` | `fragindex.rs` | task-local compact index over one candidate sub-range, whole-library geometry; the probe trait both it and the narrowed global index implement |
| `FragIndex::probe_peak_win_binned` / `bin_of` | `fragindex.rs:489` / `:461` | same probe again with the bin handed in, for a caller that computes the per-peak setup in a pass of its own; `bin_of` is the bin it expects |
| `FragIndex::candidate_range` / `n_cand` | `fragindex.rs:381` / `:369` | index-side isolation-window narrowing + accessor |
| `SeedScratch` / `SeedScratch::with_min_count` | `fragindex.rs:632` / `:667` | epoch-stamped, window-relative `(count, obs_sum)` accumulator, one 16-byte slot per candidate; `with_min_count` sets the count at which a candidate enters `qualified` |
| `SeedScratch::accumulate` / `touched` / `qualified` | `fragindex.rs:691` / `:733` / `:741` | accumulate one scan; the touched candidates in first-touch order; those that reached the minimum count, in the order they reached it |
| `score_scan_count_dot` (fragindex tests / naive) | `fragindex.rs` / `naive.rs` | test-only equivalence-gate scorers, `dot = predicted*observed`, under an identical predicate |
| `within_ppm` / `ppm_bounds` | `constants.rs:130` / `constants.rs:109` | min-relative vs query-relative tolerance predicates |

## Configuration

`PredictFragConfig` (`config.rs:359-384`, `#[serde(default, deny_unknown_fields)]`,
so the struct holds exactly these fields and unknown keys are rejected):

| field | default | effect |
|---|---|---|
| `predictor` | `Native` (`FragPredictorKind`) | `native` heuristic, `ms2pip`, or `peptdeep` (AlphaPeptDeep) for fragment intensities |
| `rt_predictor` | `Native` (`RtPredictorKind`) | native additive model vs `Deeplc` sidecar for iRT |
| `allow_native_predictors` | `false` | opt-in allowing a FASTA search to run with native heuristic predictors (`configs/examples/native.json`); skipped from `canonical_json` |
| `charge2_from_precursor_charge` | `2` | precursor charge at/above which charge-2 fragments are added (was 3; lowered to keep the ~16% of charge-2 precursors' doubly-charged transitions) |
| `charge_by_basic_residues` | `false` | composition cap: keep a fragment at charge z only if `z <= 1 + (#R+#H+#K in that fragment)` and `z <= precursor charge`. Supersedes `charge2_from_precursor_charge`. Benchmark-gated, it changes the scored transition set. Pairs with `peptidoforms.charge_by_basic_residues` |
| `top_n_fragments` | `6` | fragments kept per candidate after intensity ranking; the FASTA + sidecar configurations set 12, the count the DIA-NN library ships and the one the HCDch2 measurement used |
| `fragment_mz_min` / `fragment_mz_max` | unset | fragment m/z limits (inclusive), applied after prediction and before the top-N selection; opt-in and benchmark-gated, see "Fragment m/z limits" |
| `ms2pip_model` | `"HCDch2"` | MS2PIP model name passed as argv; `*ch2` models predict the doubly charged series too |
| `ms2pip_python` | `None` | interpreter for the MS2PIP sidecar; required when `predictor=ms2pip`, else the stage errors |
| `peptdeep_python` / `peptdeep_model` / `peptdeep_nce` / `peptdeep_instrument` | `None` / `"generic"` / `30` / `"Lumos"` | interpreter and AlphaPeptDeep settings when `predictor = peptdeep` (`peptdeep_worker.py`) |
| `deeplc_python` | `None` | interpreter for the DeepLC sidecar; required when `rt_predictor=deeplc`, else the stage errors |
| `defer_deeplc_to_multihead` | `true` | skip the standalone whole-library DeepLC pass during `predict-frag` when multi-head calibration will re-predict all iRTs downstream |
| `im_predictor` | `None` (`ImPredictorKind`) | `none`: no 1/K0 and the version-1 table. `im2deep`: IM2Deep 1/K0 per (peptidoform, charge), requires an IM2Deep interpreter. `auto`: `im2deep` when the run's input carries 1/K0 (a diaPASEF `.d`) and an IM2Deep interpreter resolves, otherwise `none` with a log line (a standalone `predict-frag` has no run, so `none`). Library-input mode ignores it |
| `im2deep_python` | `None` | interpreter for the IM2Deep sidecar (`auto` discovers one, `MUMDIA_PYTHON_IM2DEEP`) |
| `sidecar_script_dir` | `"scripts"` | directory searched by `resolve_script` for the worker scripts |
| `library_cache` | `"auto"` | where `run` and `run-experiment` store a FASTA-built library and reuse it on a later run with the same key: `"auto"` is `libraries/` under the engine's cache root (docs/14, "The engine's caches"), a path is that directory, `null` is off (see "Reusing a FASTA-built library" below) |

**Predictor settings for diaPASEF.** No predictor default depends on the instrument. The
diaPASEF recipe (`configs/examples/diapasef.json`, docs/35 section 9) sets AlphaPeptDeep
(`predictor = peptdeep`, `peptdeep_model = generic`, `peptdeep_instrument = timsTOF`,
`peptdeep_nce = 35`, `top_n_fragments = 12`) and IM2Deep (`im_predictor = im2deep`). A
single-charge MS2PIP model, `timsTOF2024` among them, needs `charge2_from_precursor_charge`
above the highest precursor charge (99), so that no charge-2 fragment falls back to the
native heuristic described under "intensity assignment"; on the IM branch's diaPASEF
benchmark that was +2.7% peptides against `HCDch2` with charge-2 fragments (three seeds).
The AlphaPeptDeep recipe needs no such setting.

### Reusing a FASTA-built library

A FASTA-mode `run` builds its library on every invocation, and one `run` per file is
the way to search files separately, so every file paid digest, peptidoforms and
predict-frag again: about an hour of predict-frag on the 9.8M-peptidoform HYE library.
Two ways out exist.

Without any setting, a FASTA run logs, after the build, the `--lib-precursors` /
`--lib-fragments` arguments that point at the library it just wrote, together with the
`rt_im_train.library_irt` value that keeps this run's retention-time handling in
library-input mode (`library_cache::reuse_hint`). Library-input mode decides two things
differently from FASTA mode: whether the retention times count as DeepLC's (which turns
the automatic multi-head calibration on) and whether the imported iRT is re-predicted
with the base model first. `deeplc` is named when this run's multi-head calibration runs
on DeepLC retention times, `library` otherwise, and under either the head count is the
same and nothing is re-predicted. The manifest of such a run records the library as
imported. A library whose iRT is a deferred DeepLC placeholder
(`defer_deeplc_to_multihead`) is never offered this way.

With `predict_frag.library_cache` on (`"auto"`, the default since 2026-09-28, or a
directory), the run stays in FASTA mode and reuses the library by itself
(`library_cache::LibraryCache`). `"auto"` resolves to `libraries/` under the engine's cache
root (`cache::library_dir`; docs/14, "The engine's caches"). The key is a hash of the
FASTA's content, the `digest`, `peptidoforms` and `predict_frag` sections (all but the
cache directory), `rng_seed`, whether the iRT is a deferred placeholder, the installed
MS2PIP, AlphaPeptDeep and DeepLC versions the build uses, the content of the worker
scripts it runs and the content of the running executable. An entry is a directory
`<key>` holding byte copies of the two tables and their `.report.json` files, and an
`entry.json` with the key material and every file's size and blake3. It is written to a
private temporary directory `<key>.partial-<pid>-<ns>-<n>` and renamed into place, so a
reader sees a complete entry or none, and two concurrent runs that build the same key
keep the first. A hit is copied to the paths a build writes
(`fragment_library_precursors.parquet`, `fragment_library_fragments.parquet`), and each
copy is hashed against `entry.json`; the manifest records both tables with the stage
`library-cache` and the content hashes of the stored reports, and an earlier build's
`peptides.parquet` and `peptidoforms.parquet` in the output directory are removed. The
cache never shares a file with a run directory in either direction, so a tool that
rewrites a run's library in place (rather than by rename) changes neither the cache nor
another run. A stored file whose size or content changed is a miss: the run rebuilds,
and its store moves the unusable entry aside and replaces it, so the next run hits again.
A store also removes temporary directories a killed store left behind once they have
gone unwritten for an hour. When a predictor version cannot be read the run builds as
usual and stores nothing. A restore and a store write the entry's `last_used` file, which
is not one of the listed files; the cache bound (`cache::enforce_budget`, after a store
and at the end of every `run` and `run-experiment`) removes the least recently used
entries of this cache and the DeepLC projection cache until the two are within
`MUMDIA_CACHE_MAX_GB` (default 100 GiB), never one used within the last hour. The key
covers the running executable, so every engine build stores new entries and the bound is
what retires the old ones.

A hit is byte-identical to a rebuild when the build is deterministic, which the native
predictors are; the smoke test runs one FASTA search twice with a cache (store, then
reuse) and compares both TSVs with the plain run. With a sidecar predictor a hit reuses
the stored prediction.

`run` and `run-experiment` build or restore the library through one function,
`stages::library_build::build`, so both key a library identically. The key covers what
determines the library, not what a search does with it: a later search with other
prescreen-after-calibration, band or rescoring settings, or other spectra of the same
acquisition kind, finds the same entry.

### Building a library without spectra

`mumdia build-library --fasta F --out-dir D [--config C] [--profile P] [--ion-mobility
off|on]` runs the same `library_build::build` that a FASTA search runs, with no spectra.
It restores the library from `predict_frag.library_cache` or builds and stores it, and
writes into `--out-dir` the two library tables with their reports, the digest and
peptidoform tables of a build, a `manifest.json` (the FASTA's content hash, the tables'
records, the predictor identities) and a `library.json`:

| field | content |
|---|---|
| `precursors`, `fragments` | path and row count; the precursor entry also counts targets and decoys |
| `models` | `fragment`, `rt` and, when 1/K0 is predicted, `im`, each with the installed version (the cache key's model names) |
| `origin` | `built`, or `library-cache` for a restored library |
| `cache` | directory, key, entry and whether the entry is stored; `null` when no cache is configured |
| `ion_mobility`, `predicts_ion_mobility` | the `--ion-mobility` choice, and whether the precursor table carries `predicted_im` |
| `reuse` | the two ways to search with the library: `run --fasta` with the same FASTA and configuration (a cache hit), or `--lib-precursors` / `--lib-fragments` with the `rt_im_train.library_irt` value `reuse_hint` names (`library_irt`) |

The configuration is resolved as `run` resolves it, so the interpreter paths in
`predict_frag`, which are part of the key, are the ones a search on the same machine
resolves. The rescorer's and match-between-runs' interpreters are resolved best effort,
since a library build does not run them; a predictor the build needs and cannot find is
an error before the digest.

- `--ion-mobility on` passes `run_has_im = true`, which is what a search of a timsTOF
  diaPASEF `.d` passes. It changes the library, and so the key, only when
  `predict_frag.im_predictor = auto` resolves to IM2Deep; with `none` (the default) the
  library is the same either way, and the command warns that it carries no 1/K0. An
  explicit `im2deep` predicts 1/K0 whatever the flag says.
- `prescreen.tag_prefilter` and `prescreen.score_before_prediction` are refused: their
  library depends on a run's spectra, and a search with either builds its own library
  without the cache. The prescreen after calibration does not change the library.
- `predict_frag.defer_deeplc_to_multihead` does not apply (a log line says so): the library
  carries DeepLC's predictions, under the key of a build without placeholders. A FASTA search
  with the setting looks that key up before it builds (`library_build::defers_deeplc`) and,
  on a hit, restores the library and runs without the deferral, with the final tables of the
  deferred search (see "Deferred DeepLC" above).

A cache hit requires the same FASTA content, configuration sections, predictor versions,
worker scripts and engine executable as the search that later looks the library up. The
library is not converted to other formats; the two Parquet tables are the engine's
library format (docs/15).

Matcher selection (both stages default to `Fragindex`):

| field | default | effect |
|---|---|---|
| `MatcherKind` | `Fragindex` (`config.rs:36-42`) | `Fragindex` (log-bin CSR) or `Bucketed` (`Library::page_search`) |
| `search_seed.matcher` | `Fragindex` (`config.rs:417,440`) | backend for the seed search |
| `search_seed.fragment_tol_ppm` | `20.0` (`config.rs:405,436`) | tolerance the seed index is built at |
| `extract.matcher` | `Fragindex` (`config.rs:617,715`) | backend for extraction |
| `extract.bucket_size` | `8192` (`config.rs:579,706`) | fixed bucket size of the bucketed `Library` index (fragindex ignores it, and the bucketed arrays are then not built at all) |

## Invariants, determinism, gotchas

- **candidate_id contiguity.** `candidate_id` must be the dense range `0..N` in
  precursor-m/z-ascending row order. predict-frag guarantees it
  (`predict_frag.rs:178,210`); `Library::load_for_stage` re-checks it and bails with a
  clear message (`check_candidate_ids`, `index.rs:215-245`); `FragIndex::build`
  relies on it by construction (the library stores candidates as columns indexed by
  that id) and asserts that the fragment offsets tile the fragment arrays
  (`fragindex.rs:120-132`).
  An external library fed in unsorted or unindexed (for example
  `import_diann_lib.py` output not passed through `make_reverse_decoys.py`) fails
  here rather than silently misgrouping fragments.
- **precursors ascending by m/z.** `Library::load_for_stage` verifies `prec_mz` is
  non-decreasing and bails otherwise (`index.rs:1288-1299`); the `candidate_range`
  binary search assumes it.
- **fragment foreign key.** A fragment row referencing `candidate_id >= N` is a
  hard error (`FragRange::local`, `index.rs:584-596`).
- **both label classes must be present.** A library with zero targets or zero
  decoys makes target-decoy q-values meaningless, so load bails at library
  load with a clear message rather than completing a long search on an invalid
  null (`index.rs:232-243`). The label column is also validated: any value other
  than `"target"`/`"decoy"` is rejected up front by `fdr::validate_labels`
  (`index.rs:89`, `fdr.rs:127`).
- **No total fragment limit; a per-bin one.** `frag_offsets` and the index's
  `bin_start` are plain `u32` while the library has at most 2^32 - 1 fragment rows;
  beyond, the `u32`s are the low words and the indices at which the high word steps
  up, one per 2^32 rows, are kept apart (`mumdia::offsets::Offsets`), so an entry costs
  4 bytes at any size. What stays `u32` is per bin and per window: `FragIndex::build` asserts that
  no bin holds 2^32 postings, a `WindowNarrow` caches its ranges relative to the bin
  start on a wide index, and a `LocalIndex` asserts its window's postings fit `u32`.
  The candidate id stays `u32`.
- **f32 posting m/z, f64 math.** Index/posting m/z is stored f32; the ppm verify
  widens to f64 (`fragindex.rs:228-229`, `index.rs` module docs). f32 ULP is
  ~0.12 ppm, 200-400x below the 20-50 ppm regime, so storage precision is not a
  gate disagreement source; build and verify use the same f32-rounded value.
- **per-posting accumulation.** A candidate with two fragments within tolerance of
  one peak counts twice; a peak within tolerance of two candidate fragments counts
  twice (see the duplicate-fragment note below). Do not deduplicate. Tests
  `two_frags_one_peak_counts_both` (`fragindex.rs:539`) and the count assertion in
  `equivalence_gate_vs_naive` (`fragindex.rs:524-527`) guard this.
- **epoch, not value, for first touch.** First touch is `stamp[cc] != epoch`, never
  `acc[cc] == 0`; a legitimate zero score would otherwise be misclassified
  (`fragindex.rs:334`, spec Section 3.5).
- **determinism.** predict-frag maps rows in parallel but `collect` + a sequential
  fold reproduce the serial order; the precursor-m/z sort is a parallel STABLE sort
  equal to the serial one and top-N is a deterministic per-candidate ranking;
  `Library::load_for_stage` uses a parallel stable sort equal to the
  serial one; `FragIndex::build` is fully serial (candidate-order scatter, no
  hashing); `seed_fragindex_windows` merges partial results in a total order
  independent of thread/group order (`search_seed.rs:459-475`). `SeedScratch`
  sums `obs_sum` in the caller's fixed peak order and `touched()` is in
  first-touch order, so callers sort before any float reduction
  (`fragindex.rs:346-350`).
- **DeepLC nondeterminism and unpredicted peptidoforms.** The DeepLC fine-tune is
  seeded from `rng_seed` (`--seed`), but not bit-for-bit reproducible because of
  kernel nondeterminism, so fine-tuned iRT values can vary run to run. Any peptidoform DeepLC
  does not return is dropped from the library together with its pair (it used to be
  anchored at iRT 0.0); the library report's `candidates_dropped_unpredicted` counts
  them so a large miss is visible rather than silent.
- **A decoy's 1/K0 follows its iRT.** Script-built decoys (`make_reverse_decoys.py`
  and the `predict_decoys.py` merge, which replaces only the
  fragments) copy their target's precursor row, so a decoy keeps its target's library
  `predicted_im`, null included, as it keeps the target's iRT and precursor m/z, and it
  shares the target's mobility window. Native FASTA decoys are peptidoforms of their own,
  so IM2Deep predicts their 1/K0 as DeepLC predicts their iRT. Both rules keep the decoy
  in the same position relative to its target on every axis the extraction windows use;
  the Python decoy tests pin the copy (`test_decoy_keeps_the_target_precursor_mz_and_irt`,
  `test_merge_keeps_targets_and_takes_the_predicted_decoy_fragments`). Whether a copied
  1/K0 is as valid as a predicted one on diaPASEF is an open measurement.
- **An imported library can carry one iRT per stripped peptide.** The importer
  copies `predicted_irt` verbatim from the source library's RT column
  (`import_diann_lib.py:148`) and library load accepts it unchecked
  (`index.rs:86,200`), so a library that was expanded with modification variants
  can hand every modform of a peptide the unmodified form's retention time.
  Measured on one modification-expanded imported library, 79.7% of
  stripped-peptide groups had an identical raw `predicted_irt` across all of
  their modforms, and Spearman correlation against a proper per-modform
  prediction was 0.9876 for unmodified peptides but only 0.4980 for modified
  ones. Unlike the Stage C iRT-0 case above there is no warning and no load-time
  error; the only symptom is modified candidates extracted at the wrong RT. Check
  the variance of `predicted_irt` within each `base_peptide_id` before a PTM
  search, and re-predict the expanded peptidoform set through the DeepLC path if
  that variance is zero.
- **predicate mismatch between backends.** `page_search` (query-relative
  `ppm_bounds`) and `fragindex` (`within_ppm`) accept slightly different edge
  pairs; switching `MatcherKind` can move a small number of identifications. This
  is expected, not a bug (`config.rs:30-35`).
- **`naive.rs` is not production.** It is O(C x frags x peaks), used only as the
  equivalence oracle.

## How to extend / modify

- **Add a fragment or RT predictor.** Add a variant to
  `FragPredictorKind` / `RtPredictorKind` (`config.rs:90,79`) plus a branch in
  `assign_intensities` / `assign_rt`. Match the existing identity convention;
  the id flows into `model_identity` and the artifact report. Keep the native
  fallback path intact so the engine still runs with no Python (behind
  `predict_frag.allow_native_predictors`).
- **Add a sidecar.** Follow the positional-CLI file contract in `sidecar.rs`:
  write an input Parquet, invoke `run_worker(python, script, &[argv...], utf8)`,
  read an output Parquet keyed by id. Use `resolve_script` so a deployed binary
  finds the worker regardless of CWD. Set `utf8 = true` for Keras/torch workers
  (they crash on the Windows cp1252 console). Never hardcode the interpreter path;
  it comes from config (`ms2pip_python`, `deeplc_python`, or the rescore/finetune
  equivalents).
- **Change the matcher.** New backends go under `matchers/` behind a `MatcherKind`
  variant. Any new backend must pass the equivalence gate against `naive.rs` at
  `K = C` under the same `within_ppm` predicate (test pattern in
  `fragindex.rs:499-536`) before its speed is trusted. Before attempting a fragindex
  optimization, note that cache-blocking, accumulator prefetch, radix
  partitioning, bin-major inversion, and distinct-m/z dedup were all measured null
  or negative in the realistic DIA regime. The real levers are top-N reduction
  (already applied, `top_n_fragments`) and per-window parallelism (already applied
  in `seed_fragindex_windows`).
- **Change fragment charges or top-N.** `charge2_from_precursor_charge`,
  `charge_by_basic_residues` and `top_n_fragments` are the knobs; all are
  sensitivity/speed tradeoffs. Lowering top-N removes collisions roughly
  proportionally (spec Section 5.5) and shrinks the library; it does not change
  matcher correctness. `charge_by_basic_residues` changes which transitions are
  scored at all, so it stays benchmark-gated.
- **Feeding an external library.** It must satisfy the loader's preconditions
  (dense `candidate_id` in precursor-m/z order, ascending `prec_mz`, decoys
  present). The decoy-builder scripts (`make_reverse_decoys.py`) sort and reindex
  to satisfy them; do not bypass that step. `predicted_irt` is not a precondition
  but is equally load-bearing, because nothing downstream regenerates it unless
  the optional DeepLC fine-tune is enabled: it must be finite, on one consistent
  scale for targets and decoys, and genuinely modification-aware if the library
  contains modforms.
