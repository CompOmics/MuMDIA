# Config, mass model, constants, schema, manifest
> Part of the MuMDIA developer documentation (see docs/README.md).

## Purpose

This document covers the `mumdia-core` crate: the shared vocabulary that every
stage depends on but that contains no stage logic itself. Four concerns live
here.

1. **Typed configuration** (`config.rs`): one serde structure with per-stage
   sections and one strategy enum per algorithmic choice point. `Config` parses
   from JSON, rejects unknown keys, and validates on load so a misconfiguration
   fails at startup rather than producing a bogus run.
2. **Mass model** (`mass.rs` + `constants.rs`): the single source of residue
   masses, physical constants, m/z conversion, ppm predicates, ProForma-lite
   peptidoform parsing, and b/y fragment generation. No other crate defines a
   mass constant or a ppm predicate.
3. **Frozen artifact schema ids** (`schema.rs`): `(logical name, version)` pairs
   recorded in each artifact's `report.json` and in the `manifest.json`
   `ArtifactRecord`. They are provenance only: no stage reads them back, and
   `Table::read` (`table.rs:317-319`, delegating to `read_inner`,
   `table.rs:332-371`) does no version check, so a schema id is never used to
   detect a mismatch or invalidate a downstream artifact.
4. **Run manifest** (`manifest.rs`): per-artifact provenance (content hash,
   producing stage, config hash) written once by the `run` orchestrator.

The crate is declared in `lib.rs:6-13` (`config`, `constants`, `error`,
`manifest`, `mass`, `rejection`, `schema`, `types`) and exposes
`version()` from `CARGO_PKG_VERSION` (`lib.rs:15-17`).

## Files

| Path | Role |
|---|---|
| `rust/mumdia/crates/mumdia-core/src/config.rs` | All config structs + every strategy enum; `Config::from_json`, `validate`, `apply_profile`, `canonical_json` (1585 lines) |
| `rust/mumdia/crates/mumdia-core/src/constants.rs` | Physical constants (`PROTON`, `WATER`, `ISOTOPE_SPACING`), `residue_mass`, `mass_to_mz`, ppm predicates |
| `rust/mumdia/crates/mumdia-core/src/mass.rs` | `unimod_mass`, `IonType`, `Fragment`, `ParsedPeptidoform`, `parse_peptidoform`, b/y fragment generation |
| `rust/mumdia/crates/mumdia-core/src/schema.rs` | Frozen `(name, version)` ids for every artifact (`schema.rs`, summarized in `docs/15_data_dictionary.md`: `PSMS_SCORED`/`PSMS_COMPETED` v4, `FEATURES`/`PROTEIN_GROUP_QUANT`/`LOCALISATION` v2, `CHROMATOGRAMS` default v2 [v1–v6], plus conditional v2+ variants for spectra, isolation windows, peptides, library precursors, seed PSMs, run windows, extracted PSMs v4–v9, `peptide_quant` v3/v4, `fragment_quant` v5/v6, `peptide_quant_normalised` v2) |
| `rust/mumdia/crates/mumdia-core/src/manifest.rs` | `Manifest` + `ArtifactRecord` (provenance) |
| `rust/mumdia/crates/mumdia-core/src/types.rs` | `Peak`, `IsolationWindow`, `Label`, `Ms2Scan` |
| `rust/mumdia/crates/mumdia-core/src/rejection.rs` | `RejectionReason` ladder for the candidate-audit table |
| `rust/mumdia/crates/mumdia-core/src/error.rs` | `MassError`, `ConfigError` (thiserror) |
| `rust/mumdia/crates/mumdia-core/src/lib.rs` | Module wiring + `version()` |
| `rust/mumdia/crates/mumdia-io/src/lib.rs` | `record_artifact` (builds `ArtifactRecord` by hashing the file), `inspect` |
| `rust/mumdia/crates/mumdia-io/src/hash.rs` | `blake3_file`, `blake3_str` (content + config hashing) |
| `rust/mumdia/crates/mumdia-io/src/report.rs` | `ArtifactReport` written as `<artifact>.report.json` |

## Inputs and outputs

`mumdia-core` produces no artifacts of its own. It defines the types the other
crates read and write. Two things it owns appear on disk:

**`manifest.json`** (one per `run`, written at end of run). Serialized
`Manifest` (`manifest.rs:53`, 13 fields): `mumdia_version`, `git_sha`,
`commit_date`, `cli_args`, `config_json`, `config_hash`, `inputs`,
`model_identities`, `artifacts`, `retention`, `rt_calibration_missing`,
`protein_annotations_missing`, and `tdf_min_points_auto`. Core metadata fields:

| Field | Type | Meaning |
|---|---|---|
| `mumdia_version` | String | `CARGO_PKG_VERSION` at build time |
| `git_sha` / `commit_date` | String | build commit identity and date |
| `cli_args` | `Vec<String>` | CLI invocation arguments |
| `config_json` / `config_hash` | String | resolved `Config::canonical_json()` and its blake3 digest |
| `inputs` | `BTreeMap<String, InputRecord>` | path, byte size, and hash per input role |
| `model_identities` | `BTreeMap<String,String>` | `rt_predictor`, `fragment_predictor`, `rescorer`, `feature_schema_id` |
| `artifacts` | `BTreeMap<String,ArtifactRecord>` | one entry per produced artifact, keyed by logical name |
| `retention`, `rt_calibration_missing`, `protein_annotations_missing`, `tdf_min_points_auto` | structured / flags | retention tier, uncalibrated-run notices, annotation status, and auto TDF points flag |

**`ArtifactRecord`** (`manifest.rs:9-20`), one per artifact:
`logical_name`, `path`, `format` (always `"parquet"`), `schema_name`,
`schema_version`, `rows`, `content_hash` (blake3 of the file bytes),
`producing_stage`, `config_hash`. Built by `record_artifact`
(`mumdia-io/src/lib.rs:83-101`), which hashes the written Parquet file with
`blake3_file` (`hash.rs:14-26`, streamed in 64 KiB chunks), or by
`record_artifact_with_hash` (`lib.rs:107-127`) from a hash the caller already
has. The writers of the large artifacts compute the same digest while they
write (`HashingWrite`, docs/03_io_layer.md "Hash on write"), and their stages
record that digest instead of reading the file back.

**`ArtifactReport`** / `<artifact>.report.json` (`report.rs:11-24`) is written
alongside each artifact by its producing stage, not by core: `logical_name`,
`schema_name`, `schema_version`, `stage`, `rows`, `content_hash`, `params`
(resolved parameters), `stats` (key metrics), `model_identity`, `elapsed_ms`.
`write_for` appends `.report.json` to the artifact path (`report.rs:26-31`).

### Artifact schema ids (`schema.rs:7-24`)

Every id is a `(&str, u32)` constant. A stage stamps `.0` and `.1` into its
`ArtifactReport` and `ArtifactRecord`. Both are provenance records only; nothing
reads them back to validate a downstream read (`Table::read`, `table.rs:317-319`,
does no version check, and `write_table`, `table.rs:166-211`, does not stamp the
id into the Parquet file itself).

The current versions, and the conditions under which a stage writes a variant, are
listed once in docs/15_data_dictionary.md, "Schema-version registry".

`PSMS_SCORED` v3 added the identification apex/bounds so quant can integrate the
selected peak; v4 added `selected_peak_rank` for top-K peak promotion. The
`psms_extracted` and `psms_competed` bumps carry `peak_rank` through the same
chain. The scored column layout is written by the rescore stage
(`scored_schema`) and is the schema a downstream reader must expect:

| Column | Type | Meaning |
|---|---|---|
| `candidate_id` | U32 | library candidate id |
| `peptidoform` | Str | ProForma-lite string |
| `charge` | I32 | precursor charge |
| `label` | Str | `target` / `decoy` |
| `protein` | Str | protein accession |
| `base_peptide_id` | U32 | interned stripped-peptide id; the peptide-level q grouping and also the `compete.group_by = base_peptide` key (the default is `peptidoform_charge`) |
| `apex_rt` | F64 | identification apex used by downstream quant |
| `elution_lo` / `elution_hi` | F64 | identified elution bounds carried through |
| `score` | F64 | rescorer score |
| `q_value` | F64 | per-PSM q (pooled) |
| `peptide_q_value` | F64 | peptide-level q (global per base peptide) |
| `protein_group` | Str | protein-group key |
| `pg_q_value` | F64 | protein-group q |
| `global_q_value` | F64 | byte-identical clone of `q_value` (`write_scored`), kept for backward compatibility |
| `prelim_score` | F64 | pre-rescore feature-stage score |
| `source` | U32 | index of the `--competed` table the PSM came from, stamped during input concat (`rescore::run_hashed`); 0 throughout a single-run rescore |
| `run_psm_q` | F64 | per-run PSM FDR: an independent target-decoy analysis within each `source` (`per_source_q`) |
| `experiment_psm_q` | F64 | pooled PSM FDR (clone of `q_value`, `write_scored`) |
| `precursor_q` | F64 | per (peptidoform+charge) FDR over the rows that survived compete |
| `selected_peak_rank` | I32 | which enumerated chromatographic peak won: 0 = the up-front apex, >0 = a promoted alternate (`extract.promote_top_peaks`) |

The multi-context q columns, the carried peak coordinates, and
`selected_peak_rank` are the reasons for the schema bumps; an older reader that
assumes the prior column set will misread them. `quant.q_filter`
(see the `QuantConfig` section below) selects which of these q columns the
quant stage filters on.

Three properties of these columns are easy to misread.

- `source` makes pooling safe: because `run_psm_q` re-runs the whole target-decoy
  analysis within each source, a run pooled with others still receives its own
  per-run FDR. The grouped columns (`peptide_q_value`, `precursor_q`,
  `pg_q_value`) are assigned only to each group's winning row and the groups are
  experiment-wide, so a per-run count must use `run_psm_q`.
- Pooling more runs does not tighten `q_value`. The shared kernel in
  `crates/mumdia/src/fdr.rs:38` is `(n_decoys + 1) / max(1, n_targets)`, which is
  invariant under replicating the population apart from the `+1` pseudocount. That
  term is the only pool-size dependence, and its relative weight shrinks as the
  pool grows, so a larger pool is if anything marginally LOOSER, never
  statistically stronger. Batch a large experiment to fit memory; the split does
  not change the FDR each run receives, and a per-run count difference must not be
  attributed to pool size.
- `precursor_q` is a precursor-level unit under the default
  `group_by = peptidoform_charge`. Under `group_by = base_peptide` the charge and
  modification siblings were already collapsed by stripped peptide, so the column
  then counts base peptides. See docs/11_compete_rescore_fdr.md.

## How it works

### Config load path

`load_config` (`main.rs:416-424`) reads the `--config` file to a string and
calls `Config::from_json` (`config.rs:1315-1320`), which does
`serde_json::from_str` and then `validate()`. With no `--config` it returns
`Config::default()` (`config.rs:1293-1311`), which is fully populated from the
per-field defaults. `--profile <name>` then calls `apply_profile`
(`main.rs:647` for `run`, `main.rs:674` for `run-experiment`;
`config.rs:1446-1460`) on top of the loaded config.

`deny_unknown_fields` on every section (`config.rs:262`, `273`, `301`, ...) means
a typo like `{"digest":{"min_len":7,"bogus":1}}` is a parse error, verified by
`unknown_key_rejected` (`config.rs:1542-1546`). `#[serde(default)]` on every
section and field means a partial JSON overlays defaults: `{"digest":{"min_len":7}}`
keeps `max_len=50`, `charge_max=3`, `top_n_peaks=300` (`config.rs:1548-1556`).
The `t::<T>()` helper (`config.rs:254-259`) is a terse `T::default()` used inside
the per-struct `Default` impls. `shipped_configs_parse` (`config.rs:1473-1497`)
additionally parses every tracked config file, because a documentation key such
as `_comment` in a shipped config is a hard parse error under
`deny_unknown_fields`.

### `validate()` hard-error checks (`config.rs:1325-1439`)

Known invalid combinations are rejected at load so they never silently produce a
wrong result. This is targeted validation, not proof that every scientifically
poor setting is detectable. Defaults always pass.

1. `digest.decoy.strategy == DiannShift` -> `Invalid`: the engine digest
   produces zero decoys under it, giving an invalid target-decoy FDR
   (`config.rs:1327-1335`).
2. `rt_im_train.calibration_method == None` -> `Invalid`: `None` would silently
   fall through to the linear fit, so it is rejected and the user must pick
   `linear` or `loess` (`config.rs:1336-1342`).
3. `extract.retain_top_peaks == 0` -> `Invalid`: must be `>= 1` (1 = legacy
   single apex) (`config.rs:1343-1349`).
4. `extract.gate_min_score` not finite or outside `[0, 1]` -> `Invalid`
   (`config.rs:1350-1358`). 0 disables the gate. Verified by
   `explicit_uncapped_seed_and_invalid_gate_are_distinguished`
   (`config.rs:1577-1584`).
5. `rescore.folds < 2` -> `Invalid`: every PSM needs an out-of-fold score
   (`config.rs:1359-1365`).
6. `rescore.num_iter == 0` -> `Invalid`: iterative model training needs at least
   one iteration (`config.rs:1366-1370`).
7. `rescore.train_fdr` non-finite or outside `(0, 1]` -> `Invalid`
   (`config.rs:1371-1378`).
8. Mokapot or NnTorch without `rescore.python` -> `Invalid`
   (`config.rs:1379-1388`).
9. `classifier = percolator` does not parse: `RescorerKind` has no such variant.
10. Entrapment without `rescore.entrapment_marker` -> `Invalid`
    (`config.rs:1396-1404`).

`validate()` also warns, without failing, when `mbr.strategy` selects the
rescuable-tier transfer. `mbr.rt_window_s`, `mbr.decoy_transfer`, `mbr.requant_all`
and `rescore.percolator_bin` were removed in 0.15.0 because no stage read them; a file that sets
one at its old default still loads.

`canonical_json` (`config.rs:1464-1466`) serializes the fully-resolved config;
`run` hashes it with `blake3_str` into `config_hash` (`run.rs:89`) and stores the
JSON verbatim in the manifest. There is no separate pretty vs canonical form; it
is a plain `serde_json::to_string`.

### `apply_profile` (`config.rs:1446-1460`)

Only `dia` is defined. It sets `features.set = Extended`,
`extract.apex_count_window = "auto"` (5, except 1 on an Orbitrap Astral),
`extract.apex_rt_prior_s = 120.0`. Any other name
is an `Invalid` error. All other extraction defaults stay at their conservative
baselines; the profile is a convenience shortcut, not a full preset file.

### Mass model math (`mass.rs`, `constants.rs`)

**Neutral mass** (`mass.rs:84-91`): `WATER + n_term_mod + c_term_mod` plus, per
residue, `residue_mass(r) + mod_delta`. `residue_mass` (`constants.rs:26-51`) is
the 20-standard-amino-acid table; `B, J, O, U, X, Z` return `None` (ambiguous /
non-standard) and cause `MassError::AmbiguousResidue` at parse time. Leucine and
isoleucine share `113.084064015` (`constants.rs:35-36`). `is_standard_residue`
(`constants.rs:54-56`) is the boolean form (`residue_mass(aa).is_some()`), used by
the digest to reject peptides containing a non-standard residue byte.

**m/z conversion** (`constants.rs:59-62`):
`mass_to_mz(m, z) = (m + z * PROTON) / z`. `precursor_mz` (`mass.rs:94-96`) is
this over the neutral mass.

**Fragment generation** (`mass.rs:100-143`): a forward prefix scan builds b ions
(`b2..b(n-1)`, dropping `b1`) and a reverse suffix scan builds y ions
(`y3..y(n-1)`, dropping `y1` and `y2`) because b1/y1/y2 are low-information
(`mass.rs:111`, `mass.rs:129`). Each fragment m/z is
`(residue_sum_incl_terminus + z * PROTON) / z` (`mass.rs:115`, `mass.rs:133`).
`Fragment` (`mass.rs:52-57`) stores only `ion_type`, `ordinal`, `charge`, `mz`.
The stable text name (`b3`, or `y5^2` for charge 2) is derived on demand by the
`name()` method (`mass.rs:68-70`, over `frag_name` at `mass.rs:174-180`) rather
than stored, because generation runs over every theoretical ion of every
peptidoform and the top-N truncation then discards most of them; only callers
that keep a row materialize the string. `IonType` (`mass.rs:36-48`) is the
`B`/`Y` enum; `IonType::symbol()` returns the lowercase `'b'`/`'y'` used in the
fragment name. These two series are the only ones the MVP scores (see
docs/18_findings_and_decisions.md).

**Basic-residue counts** (`mass.rs:148-153`, `mass.rs:160-171`).
`basic_residue_count()` counts Arg/His/Lys over the whole peptide and
`fragment_basic_sites(ion, ordinal)` counts them within a b/y fragment's
sub-sequence (a b-ion of ordinal `k` spans the first `k` residues, a y-ion the
last `k`). These back the composition-based charge caps
`peptidoforms.charge_by_basic_residues` and
`predict_frag.charge_by_basic_residues`.

**ppm predicates.** Three exist and they differ by which mass normalizes the
difference; a maintainer must not treat them as interchangeable.

- `ppm_diff(observed, theoretical)` (`constants.rs:66-68`):
  `1e6 * (observed - theoretical) / theoretical`. **Signed**, normalized by the
  **theoretical** mass. Used for reporting a mass error.
- `ppm_bounds(mz, tol)` (`constants.rs:78-81`): returns `(mz - d, mz + d)` with
  `d = mz * tol * 1e-6`. **Symmetric window centered on the query** `mz`,
  normalized by the query itself.
- `within_ppm(a, b, tol)` (`constants.rs:92-96`): `lo = min(a,b)`, `hi = max(a,b)`,
  true iff `hi - lo <= tol * 1e-6 * lo`. **Min-relative**, symmetric in argument
  order. This is the canonical fragment-index predicate (`docs/06_predict_frag_index_matchers.md`):
  it is algebraically `hi/lo <= 1 + delta` and `ln(hi) - ln(lo) <= ln(1 + delta)`,
  the last form being what makes log-space binning exact and is proven exact
  against the log-bin +/-1 probe. `within_ppm_three_forms_agree`
  (`constants.rs:102-126`) checks the three forms round identically away from the
  edge; `within_ppm_edges` (`constants.rs:128-136`) checks edge inclusivity and
  argument-order symmetry.

The three normalize by theoretical (`ppm_diff`), by query center (`ppm_bounds`),
and by the smaller mass (`within_ppm`) respectively, so they disagree at the
tolerance edge. Index probing must use `within_ppm`; do not substitute a
`ppm_bounds` window there.

**UniMod catalogue** (`crates/mumdia-core/src/modifications.json`, read by
`mass::unimod_mass`): 36 residue modifications by UniMod PSI-MS name, accession and
monoisotopic delta, among them `Carbamidomethyl` 57.021463735, `Oxidation` 15.994914620,
`Acetyl` 42.010564684, `Phospho` 79.966331090, `Deamidated` 0.984016106, `Methyl`
14.015650064, `Dimethyl` 28.031300128, `Carbamyl` 43.005813726 and the cysteine prenylation
deltas `Farnesyl` 204.1878011, `GeranylGeranyl` 272.2504012, `Hydroxyfarnesyl` 220.1827157
(the eleven names of the earlier table, at unchanged values), plus alkylation alternatives,
oxidation products, acylations, methylations, `GlyGly`, `HexNAc`, `Hex`, `Sulfo`,
`Palmitoyl`, `Biotin` and homocysteinylation (`HCysThiolactone` 117.024835 on K,
`HCysteinyl` 133.019749 on C). An entry may carry an optional plain-language `label`,
which the desktop Search tab shows and matches in its filter; the engine ignores it. A unit test recomputes every delta from its elemental
composition. The desktop Search tab lists the same file. N-terminal modifications are offered
where the catalogue lists them (docs/05, "Terminal modifications"); C-terminal ones are
not supported. An unknown name is `MassError::UnknownModification`, never a silent zero.

**ProForma-lite parse** (`parse_peptidoform`, `mass.rs:187-249`): optional
N-terminal `[Mod]-`, residues each optionally followed by `[Mod]`, optional
trailing `-[Mod]`. A `[Mod]` is a UniMod name or a signed float such as
`[+15.9949]` (`parse_bracket`, `mass.rs:253-269`, tries `unimod_mass` first then
`f64` parse). Non-alphabetic characters and ambiguous residues are errors. A
second mod at the same residue position accumulates (`+=`, `mass.rs:235`); the
data model has one `mods[i]` slot per residue plus separate terminal deltas
(`ParsedPeptidoform`, `mass.rs:75-80`).

## Key types and functions

| Name | file:line | What it does |
|---|---|---|
| `Config` | config.rs | Top-level config (`21` fields: `rng_seed` plus stage/workflow sections `convert`, `prescan`, `prescreen`, `digest`, `peptidoforms`, `predict_frag`, `search_seed`, `rt_im_train`, `extract`, `features`, `compete`, `rescore`, `quant`, `mbr`, `experiment`, `groups`, `retrace`, `localise`, `output`) |
| `Config::from_json` | config.rs:1315-1320 | Parse (deny unknown) then `validate` |
| `Config::validate` | config.rs:1325-1439 | Ten hard-error checks + two MBR warnings |
| `Config::apply_profile` | config.rs:1446-1460 | `dia` preset only |
| `Config::canonical_json` | config.rs:1464-1466 | Serialize for manifest hashing |
| `residue_mass` | constants.rs:26-51 | 20-AA monoisotopic table; `None` for ambiguous |
| `is_standard_residue` | constants.rs:54-56 | `residue_mass(aa).is_some()` boolean form |
| `mass_to_mz` | constants.rs:59-62 | Neutral mass -> m/z |
| `ppm_diff` | constants.rs:66-68 | Theoretical-relative signed ppm |
| `ppm_bounds` | constants.rs:78-81 | Query-centered symmetric m/z window |
| `within_ppm` | constants.rs:92-96 | Min-relative canonical index predicate |
| `parse_peptidoform` | mass.rs:187-249 | ProForma-lite parser |
| `ParsedPeptidoform::fragments` | mass.rs:100-143 | b/y ions, drops b1/y1/y2 |
| `ParsedPeptidoform::basic_residue_count` | mass.rs:148-153 | Arg/His/Lys count for the charge cap |
| `ParsedPeptidoform::fragment_basic_sites` | mass.rs:160-171 | Arg/His/Lys inside a b/y fragment |
| `IonType` | mass.rs:36-48 | `B`/`Y` enum; `symbol()` -> `'b'`/`'y'` |
| `unimod_mass` | mass.rs | Looks up the 36-entry `modifications.json` UniMod catalogue |
| `Manifest` / `ArtifactRecord` | manifest.rs:9-51 | Run provenance; `new`/`record`/`get` (manifest.rs:33-51) |
| `record_artifact` | mumdia-io/src/lib.rs:20-39 | Build `ArtifactRecord`, hash file |
| `RejectionReason` | rejection.rs:20-67 | Identification-loss ladder, in pipeline order; `code()` |
| `Label` | types.rs:33-51 | Target/Decoy; `.pin()` = +1/-1, `.is_decoy()` |

### Core data types (`types.rs`)

Ion mobility is `Option`/nullable on the per-scan types so one model serves 3D and
4D (Bruker diaPASEF `.d`) runs (`types.rs`). On 3D mzML runs `im` is `None`; on 4D
diaPASEF runs `Ms2Scan::im: Option<Vec<f32>>` holds per-peak 1/K0 values for
`search-seed`, `extract`, `retrace`, `features`, and `mobilogram`, while `Peak` stays
8 bytes (`mz`, `intensity`).

| Type | file | Fields / behavior |
|---|---|---|
| `Peak` | types.rs | `mz` f32, `intensity` f32; 8 bytes, pinned by a `size_of` test. m/z is the spectra artifact's own f32 width and consumers widen with `as f64` at the comparison, which is exact. No per-peak IM: a 4D run puts `im` parallel to `peaks` on `Ms2Scan` |
| `IsolationWindow` | types.rs | `target_mz`/`lower_mz`/`upper_mz` f64, `im_lower`/`im_upper` `Option<f32>`; `covers(mz)` is inclusive m/z containment |
| `Label` | types.rs | `Target`/`Decoy` (serde snake_case); `pin()` -> +1/-1 (Percolator), `is_decoy()` |
| `Ms2Scan` | types.rs | `scan_index` u32, `rt_seconds` f64, `window`, m/z-sorted `peaks` `Vec<Peak>`, `im: Option<Vec<f32>>`. No `id`: the mzML native id stays in the artifact's `id` column and scans are addressed by `scan_index` |

### Error types (`error.rs`)

Both enums derive `thiserror::Error`; the `#[error(...)]` string is the Display
message. Misconfiguration and bad input fail loudly (see
docs/18_findings_and_decisions.md).

| Variant | file:line | Raised when |
|---|---|---|
| `MassError::Parse(String)` | error.rs:8-9 | peptidoform parse failure: stray `-`, non-alphabetic char, unclosed `[`, or no residues (mass.rs:216, 221, 241, 258) |
| `MassError::AmbiguousResidue(char)` | error.rs:10-11 | a residue with no monoisotopic mass (B/J/O/U/X/Z) at parse (mass.rs:227) |
| `MassError::UnknownModification(String)` | error.rs:12-13 | a `[...]` mod that is neither a UniMod name nor a parseable signed float (mass.rs:265) |
| `ConfigError::Parse(String)` | error.rs:18-19 | `serde_json` failure inside `Config::from_json` (config.rs:1317) |
| `ConfigError::Invalid(String)` | error.rs:20-21 | a `validate()` rejection or unknown `--profile` (config.rs:1328-1404, 1454) |

### Candidate-audit reason ladder (`rejection.rs`)

`RejectionReason` is the identification-loss ladder written to the candidate-audit
table (`emit_candidate_audit` / `mumdia audit`). The audit (`stages/audit.rs`) tests the
stages in pipeline order and records the first at which a candidate was lost, so the
aggregate answers "where was each missing precursor first lost?" without conflating later
stages; `compete` writes the two `OUTCOMPETED_*` codes to its own audit table. `code()`
(rejection.rs:50-66) is the stable `SCREAMING_SNAKE_CASE` string written to Parquet/JSON.

| Variant / `code()` | Stage lost at |
|---|---|
| `NoValidFragments` / `NO_VALID_FRAGMENTS` | search space (A) |
| `WrongIsolationWindow` / `WRONG_ISOLATION_WINDOW` | search space (A) |
| `RtPruned` / `RT_PRUNED` | candidate generation (B) |
| `NoFragmentTraces` / `NO_FRAGMENT_TRACES` | extraction (C, D) |
| `DidNotSurviveExtraction` / `DID_NOT_SURVIVE_EXTRACTION` (was `NoPeakGroup` / `NO_PEAK_GROUP` before docs/29 #16) | extraction (C, D) |
| `PeakNotSelected` / `PEAK_NOT_SELECTED` | peak/peptide ranking (E) |
| `OutcompetedByTarget` / `OUTCOMPETED_BY_TARGET` | competition (G) |
| `OutcompetedByDecoy` / `OUTCOMPETED_BY_DECOY` | competition (G) |
| `PrefilteredBeforeRescore` / `PREFILTERED_BEFORE_RESCORE` | rescore, before the classifier: removed by the prefilter (`rescore.prefilter_keep_decoys`), so no row of the scored table and no q-value |
| `FailedPrecursorFdr` / `FAILED_PRECURSOR_FDR` | FDR + reporting (H) |
| `FailedPeptideFdr` / `FAILED_PEPTIDE_FDR` | FDR + reporting (H) |
| `RemovedDuringReporting` / `REMOVED_DURING_REPORTING` | FDR + reporting (H) |
| `Reported` / `REPORTED` | sentinel: reached the final report (not a loss) |

## Configuration

Every section is `#[serde(default, deny_unknown_fields)]`. Below, each field is
listed with its default and effect. Fields marked **default-off**, **inert**, or
**behaviour-changing** are called out explicitly.

### Strategy enums (live variants)

| Enum | file:line | Variants (default in bold) | Notes |
|---|---|---|---|
| `DecoyStrategy` | config.rs:17-28 | **`reverse`**, `scramble`, `diann_shift`, `none` | `diann_shift` rejected by validate; `none` produces no decoys (invalid FDR), and a FASTA `run` / `run-experiment` refuses it before the digest |
| `MatcherKind` | config.rs:38-42 | `bucketed`, **`fragindex`** | fragment-matcher backend for search-seed + extract |
| `Enzyme` | config.rs | **`trypsin_p`**, `trypsin`, `lys_c`, `lys_n`, `arg_c`, `asp_n`, `glu_c`, `chymotrypsin`, `non_specific`, `custom` | cleavage preset or a custom rule (docs/05, "Cleavage rules") |
| `CalibrationMethod` | config.rs:56-61 | **`loess`**, `linear`, `none` | `none` rejected by validate (falls through to linear) |
| `FeatureSet` | config.rs | **`minimal`** (14), `rich` (44), `extended` (426 with the default window families) | superset battery in `stages/features/`; the `feature_sets_sized` test asserts 14, 14+30, and `14 + 30 + extended_names().len() + 6`; docs/10 has the derivation |
| `RtPredictorKind` | config.rs:79-86 | **`native`**, `deeplc` | DeepLC is a Python sidecar |
| `FragPredictorKind` | config.rs | **`native`**, `ms2pip`, `peptdeep` | MS2PIP and AlphaPeptDeep are Python sidecars |
| `RescorerKind` | config.rs:100-123 | **`native_tda`**, `mokapot`, `nn_torch`, `entrapment` | see RescoreConfig |
| `PeakClaim` | config.rs:132-182 | **`none`**, `winner_predicted_intensity`, `proportional`, `coelution_winner`, `coelution_proportional`, `coelution_winner_margin`, `coelution_multi_cue`, `coelution_demix`, `coelution_shadow` | shared-peak apportionment; the last three are the fragment-competition framework (see below) |
| `ClaimCues` (struct, not an enum) | config.rs:192-248 | `mz_close`, `rt_prior`, `ms1_support`, `reassign`, `apportion_em_iters` + their sigmas | composable per-claimant weight cues for `coelution_multi_cue`; every cue defaults off (weight 1.0) |
| `GateMode` | config.rs | **`window_mean`**, `window_entropy`, `apex_pearson`, `peak_spectral`, `spectral_entropy`, `coelution`, `combined` | which spectral score `gate_min_score` thresholds (`window_mean` default since 2026-10-08) |
| `UnknownModPolicy` | config.rs:353-357 | **`error`**, `skip` | unknown-mod behavior |
| `CompetitionMode` | config.rs:873-890 | **`winner_take_all`**, `none`, `unique_evidence`, `margin_gated` | within-group resolution |
| `CompeteGroupBy` | config.rs:894-901 | `base_peptide`, `apex`, **`peptidoform_charge`** | competition grouping key; `peptidoform_charge` (precursor-level) is the default since 2026-09-06, `base_peptide` was renamed from `precursor`, which named stripped-peptide grouping inaccurately (see below) |
| `RollupMethod` | config.rs:905-911 | **`top_n_sum`**, `sum` | protein rollup |
| `PeakWindowMode` | config.rs:916-928 | **`per_candidate`** (`consensus` removed in 0.15.0) | quant integration window |
| `NormalizeMethod` | config.rs:936-949 | `none`, **`median_ratio`**, `median` | cross-run LFQ normalization; `from_token` at 953-960 |
| `QuantQColumn` | config.rs:971-988 | **`peptide_q`**, `precursor_q`, `psm_q`, `run_psm_q` | which q column quant filters on |
| `MbrStrategy` | config.rs:1058-1068 | `none`, **`second_pass`** | `rt_transfer` (and `empirical_library`, `full`, read as it) was removed in 0.15.0 and is refused; the variant stays so the type serialises as before |
| `RtLibraryScope` | config.rs | **`first_run_only`**, `per_run` | `run-experiment` only: how many DeepLC fine-tunes an experiment pays for |
| `Handoff` | config.rs | `tsv`, `parquet`, **`raw`** | how the feature matrix crosses into a sidecar rescorer; `parquet` and `raw` are nn_torch only (mokapot falls back to `tsv` with a warning) |

#### Variant semantics (behaviorally-rich enums)

The table names every variant; the ones below carry distinct behavior a
maintainer must not confuse. Line refs are `config.rs`.

**`MatcherKind`** (36-42). `Fragindex` (default) is the log-bin CSR matcher: on
narrow-window DIA it is ~1.95x faster in search-seed and ~1.26x in extract with
essentially unchanged IDs (peptides -0.1% on one benchmark run). `Bucketed` is the previous
`Library::page_search` path, retained for A/B comparison and for the AIF
full-range-window case, where the min-relative vs query-relative predicate
difference shifts IDs more.

**`RescorerKind`** (100-123). `NativeTda` (default): native semi-supervised
linear rescorer + target-decoy q, always available. `Mokapot` (105-106): mokapot
Python sidecar over the PIN. `NnTorch` (107-113): PyTorch semi-supervised MLP
sidecar (`nn_rescore_worker.py`), a nonlinear Percolator/mokapot-style rescorer
with CV folds + iterative positive re-selection; on the E.coli benchmark it beats
linear mokapot on the same PIN and gains further when the extraction gate is
opened; requires `rescore.python` to point at a torch interpreter. `Entrapment`
(116-122): treats
foreign-proteome PSMs (marked by `entrapment_marker`) as real negatives, trains a
nonlinear GBM sidecar (out-of-fold by base peptide) or a native linear fallback,
and reports entrapment-calibrated q-values; the chimeric false matches that
in-silico decoys under-model appear as real negatives here.

**`PeakClaim`** (132-182) apportions one observed MS2 peak that matches the
fragments of several co-isolated, co-eluting candidates (near-universal in
wide-window DIA: ~98% of fragment m/z collide within tolerance), to stop a
chimeric candidate borrowing a real peptide's peak wholesale. `None` (default,
legacy): every claimant gets the full peak intensity. `WinnerPredictedIntensity`:
winner-take-all by highest predicted intensity for the matching fragment.
`Proportional`: split by predicted intensity. `CoelutionWinner` (two-pass): a
first pass builds each candidate's per-scan summed-matched-intensity elution
profile, then the peak goes to the claimant most eluting at that scan (best
corroborated by its OTHER fragments), not the one predicting the brightest ion.
`CoelutionProportional` (two-pass): split by per-scan elution-profile height.
`CoelutionWinnerMargin` (two-pass): winner-take-all only when the top eluter's
profile height dominates the runner-up by `peak_claim_margin`, else the peak
stays shared (as `None`).

The last three variants are the modular fragment-competition framework and are
all default-off and benchmark/entrapment-gated, because they change the evidence
every downstream feature sees. `CoelutionMultiCue` multiplies the elution-profile
height by the cues enabled in `ClaimCues` (`config.rs:192-248`): `mz_close`
weights by the sub-tolerance ppm offset of the observed peak from each claimant's
predicted m/z, `rt_prior` by a Gaussian on the calibrated predicted RT,
`ms1_support` by whether the claimant's own precursor envelope is present in the
nearest MS1 scan, and `apportion_em_iters` re-seeds the profiles from the
apportioned rather than full intensities. Each cue defaults to weight 1.0, so
with none enabled the variant reduces to `CoelutionWinner`; it only rewrites
intensities when `claim_cues.reassign` is set. `CoelutionDemix` (destructive)
solves a per-scan non-negative least squares over the co-isolated
candidate-by-fragment design matrix and splits each shared peak by the
deconvolution coefficients; `extract.demix_scan_stride` is the practicality lever
that lets it re-solve only every Nth scan. `CoelutionShadow` (destructive, no
solver) estimates each co-eluter's abundance from the channels it alone claims
and lets every candidate keep its intensity minus the interferers' estimated
contributions, so unlike winner-take-all several real co-eluters can both retain
signal.

**`GateMode`** selects which spectral-agreement score `gate_min_score` thresholds, all
computed at the gate from data in hand. `WindowMean` (default since 2026-10-08):
window-summed apex +-2 scan spectral score (default threshold `0.6`). `WindowEntropy`:
spectral-entropy similarity on the window-summed spectrum. `ApexPearson` (legacy):
Pearson of observed-vs-predicted fragment intensities at the single apex scan (one
chimeric scan can dominate). `PeakSpectral`: Pearson of the peak-integrated observed
spectrum vs predicted. `SpectralEntropy`: Li spectral-entropy similarity of
sqrt-transformed apex-scan intensities (`spectral_entropy_similarity_sqrt`). `Coelution`:
predicted-intensity-weighted mean co-elution correlation of each matched fragment's XIC
to the signature reference over the peak. `Combined`: require BOTH peak-integrated
Pearson >= `gate_min_score` AND co-elution >= `gate_coelution_min`.

**`CompetitionMode`** (873-890). `WinnerTakeAll` (default, legacy): keep only the
top `prelim_score` per group. `None`: keep every candidate (FDR handles
ambiguity); the retired `features_only`, which kept the same set, is read as `none`.
`UniqueEvidence`: keep a loser only when its unique-fragment evidence,
`n_matched_fragments * (1 - peak_contested_frac)`, reaches
`unique_evidence_min_fragments`, else winner-take-all.
`MarginGated`: remove a loser only when `winner_score - loser_score >= margin`,
else keep it (conservative removal for the low-FDR region). Target/decoy labels
stay in the competition key in every mode, so a target never competes against its
own decoy.

**`MbrStrategy`** (1043-1068). `SecondPass` is the default and `None` turns
match-between-runs off. `RtTransfer`, the rescuable-tier transfer, was removed in 0.15.0:
`rt_transfer` and its old spellings `empirical_library` and `full` are refused at load and
by `validate()`. The variant still parses, so the canonical configuration does not move.

**`CompeteGroupBy`**. The default is `PeptidoformCharge` (since 2026-09-06).
`BasePeptide` (renamed from `precursor`, which is no longer accepted) is the
explicit peptide-level option and does **not** group by precursor. Its full key is
`(base_peptide_id, label_code, 0, peak_rank)`, where `base_peptide_id` is the stripped-sequence id
(`pd.factorize(Stripped.Sequence)` on the imported path,
import_diann_lib.py:137; the target peptide row id on the native path,
peptidoforms.rs:216-220), so every charge state and every modification variant of
one stripped peptide shares a group and `winner_take_all` deletes all but the
best-scoring member before rescore. `Apex` replaces the constant `0` with a
rounded apex-RT bucket (`apex_rt_tolerance_s`).
`PeptidoformCharge` keys `(pform_id, label_code, charge, peak_rank)`, so each
distinct peptidoform+charge is its own group (precursor-level), recovering the sibling forms the
stripped-peptide grouping collapses. `peak_rank` is in the key in every mode, so a
promoted alternate peak competes only against other candidates at the same rank.

The difference is large in a modification-rich search. Measured on a
modification-expanded imported library, `base_peptide` removed 880,464 of
1,890,239 extracted candidates (46.6%), while `peptidoform_charge` removed 0 rows,
left the peptide count unchanged, and raised precursors per peptide from 1.000 to
1.174. Under `base_peptide`
a modified form is deleted whenever an unmodified or otherwise-modified sibling
scores higher, so `peptidoform_charge` is required for a PTM-oriented search. It
became the default once the entrapment, HYE and AIF benchmarks had run under it.

The label stays in the key in every mode: a
target never directly competes against its paired decoy in the `compete` stage.
This does not remove target-decoy comparison from FDR: `rescore` later selects
best representatives at each q-value unit and estimates the target-decoy null.

**`PeakWindowMode`**. `PerCandidate` is the only remaining value since `consensus` was
removed in `0.15.0`: when `bound_peak = true` and `window_centre = apex`, each
candidate's integration bounds are anchored at the identified apex (when `window_centre
= profile`, the default since 2026-11-07, fixed `2 * fixed_scan_halfwidth + 1` scans
around the top-6 profile center are integrated instead).

**`QuantQColumn`** selects which q column quant filters on. `PeptideQ` (default)
uses `peptide_q_value`. `PrecursorQ` uses `precursor_q` and is valid only for a
single-run rescore; after pooled rescoring that grouped q is experiment-wide. It
is also a precursor-level filter only when compete ran with
`group_by = peptidoform_charge` (the default); under `base_peptide` the sibling forms were
already removed, so it selects base peptides.
`PsmQ` uses pooled `q_value`. `RunPsmQ` uses per-source `run_psm_q` and is the
run-local choice after an experiment-wide rescore. Quant has no source selector:
slice the scored table by `source` before pairing it with each run's
chromatograms. Changing the q column does not perform that slice.

**`RollupMethod`** (903-911): `TopNSum` (default) sums the top-N most abundant
peptides per protein group (`top_n_peptides`); `Sum` sums all group peptides.
**`NormalizeMethod`** (930-960, `quant-lfq` CLI token, not a config field):
`MedianRatio` (default) is a DESeq-style median-of-ratios size factor over
complete-case features, robust to a minority of changing features (does not flatten
a spike-in design's real fold changes); `Median` aligns each run's median intensity
(simpler, less robust to composition shifts); `None` uses raw areas.

**`RtLibraryScope`**, consulted only by `run-experiment` and only when
`rt_im_train.finetune_deeplc` is set. `FirstRunOnly` (default) fine-tunes DeepLC
once on the first run's confident seeds and reuses that library everywhere; each
run still fits its own RT calibration on top. Reuse is not free: on a 6-run
benchmark set the owning run reached a median absolute RT residual of 15.2 s
while the five reusing runs reached 20.3 to 25.4 s, their calibrated RT windows
widened from 145 s to 179-227 s, and the degradation was monotonic in
acquisition order, which is chromatographic drift a single fine-tune cannot
track. Wider windows also cost compute downstream (extract roughly doubled,
features up to tripled). It is still the default because one fine-tune instead of
N dominates a large experiment. `PerRun` fine-tunes for every run and measurably
tightens RT, at one full fine-tune per run.

The cost of reuse is a drift effect, not a fixed penalty. Separately measured on a
single file, an already-once-fine-tuned library plus the per-run LOESS gave a
median absolute residual of 6.06 s (MAD 6.11 s, slope 0.9907) against 6.14 s
(MAD 6.18 s) with a fresh per-file fine-tune, that is equal or marginally better,
while removing about 36 min of wall clock (the fine-tune plus a whole-library iRT
prediction over millions of peptidoforms). So reuse is cheap where the
chromatography matches the fine-tune and expensive where it has drifted; prefer
`PerRun` on long batches, and treat periodic re-fine-tuning (not implemented) as
the better answer for very large ones.

**`Handoff`** selects how the feature matrix crosses into a sidecar rescorer.
`Raw` (default since 2026-09-28) streams a row-major `f32` `.npy` matrix directly
into `nn_rescore_worker.py`. `Parquet` writes an `f32` feature table instead and
also applies to `nn_torch` only, whereas `Tsv` writes a Percolator-format PIN (what
`mokapot.read_pin` requires; `mokapot_worker.py` and `entrapment` fall back to
`Tsv` automatically with a warning). On a measured 8,858,206-PSM experiment-wide
rescore the 30.18 GB TSV exceeded the worker's streaming threshold, whereas keeping
the compact float32 matrix in memory dropped the rescore from 671.6 min to 12 min
with identical FDR calibration.

### `DigestConfig` (config.rs:272-298)

| Field | Default | Effect |
|---|---|---|
| `enzyme` | `trypsin_p` | cleavage preset, or `custom` |
| `cleavage_rule` | unset | rule of `enzyme = "custom"`, DIA-NN `--cut` pair syntax |
| `missed_cleavages` | 2 | max missed cleavages |
| `min_len` | 5 | min peptide length |
| `max_len` | 50 | max peptide length |
| `decoy.strategy` | `reverse` | decoy scheme (`DecoyConfig`, config.rs:261-270) |
| `n_term_met_excision` | `true` (bool) | when a protein begins with `M`, also emit the initiator-Met-removed form of its N-terminal peptides, re-checked against `min_len`/`max_len` and the standard-residue rule (matches DIA-NN `--met-excision`); keyed on protein position 0, not any leading `M`. Omitting it makes the search database structurally miss these excised peptides |

### `PeptidoformsConfig` (config.rs:300-340)

| Field | Default | Effect |
|---|---|---|
| `fixed_mods` | `[{C, Carbamidomethyl}]` | applied to every matching residue |
| `variable_mods` | `[{M, Oxidation}]` | optionally applied |
| `max_variable_mods` | 1 | max simultaneous variable mods |
| `charge_min` | 2 | lowest precursor charge |
| `charge_max` | 3 | highest precursor charge |
| `charge_by_basic_residues` | `false` | when true, ignore `charge_min`/`charge_max` and emit charges `1..=1+(#R+#H+#K)` per peptide (proton capacity: N-terminus plus one per basic residue) |
| `precursor_mz_min` / `precursor_mz_max` | unset | inclusive precursor m/z limits; a charge state outside them is not emitted, decided per target/decoy pair (docs/05, "Precursor m/z limits") |
| `unknown_modification` | `error` | `error` or `skip` |

`charge_by_basic_residues` restricts the enumerated precursor charge states to
what a peptide can physically hold (one proton on the N-terminus plus one per Arg,
His, Lys). It replaces the fixed range rather than clamping within it, so a peptide
with no basic residue is emitted only at charge 1, and a peptide that cannot reach
`charge_min` is not dropped by `charge_min` but simply enumerated from 1. Pairs with
`predict_frag.charge_by_basic_residues` (fragments). It changes the search /
training / FDR population, so it is benchmark-gated and defaults off. On the
imported path, `import_diann_lib.py --charge-by-basic-residues` applies the same
rule (on the reference DIA-NN E. coli library it dropped 7.9% of precursors, almost
all charge-3 with a single basic residue).

`ResidueMod` is `{residue: char, name: String, position: ModPosition}` where `name`
is a UniMod name. `position` is `anywhere` (the default: the modification sits on
`residue` wherever it occurs), `peptide_n_term` or `protein_n_term`; a terminal rule
takes `residue: '*'`. The C-terminal spellings `peptide_c_term` and `protein_c_term`
parse only to be refused by `Config::validate`, as are a terminal rule naming a residue,
two fixed N-terminal rules, and a fixed N-terminal rule beside a variable one
(`PeptidoformsConfig::terminal_rule_problem`). `position` is skipped when serialised at
its default, so the canonical configuration and its hash are unchanged for every
configuration without a terminal rule. `deny_unknown_fields` applies but the struct has
no `#[serde(default)]` (unlike every other section), so `residue` and `name` are
required inside a `ResidueMod` entry. docs/05_digest_peptidoforms.md, "Terminal
modifications", has the behaviour.

### `PredictFragConfig` (config.rs:359-399)

| Field | Default | Effect |
|---|---|---|
| `predictor` | `native` | fragment-intensity source (native heuristic or MS2PIP) |
| `rt_predictor` | `native` | iRT source (native or DeepLC) |
| `charge2_from_precursor_charge` | 2 | add charge-2 fragments for precursor charge >= this |
| `charge_by_basic_residues` | `false` | when true, keep a b/y fragment at charge z only if `z <= 1+(basic residues within the fragment)` and `z <= precursor charge`; supersedes `charge2_from_precursor_charge` |
| `top_n_fragments` | 6 | fragments kept per candidate |
| `fragment_mz_min` / `fragment_mz_max` | unset | inclusive fragment m/z limits applied before the top-N selection; opt-in (docs/06, "Fragment m/z limits") |
| `ms2pip_model` | `"HCDch2"` | MS2PIP model name; the `*ch2` models predict doubly charged fragments too |
| `ms2pip_python` | `None` | interpreter for MS2PIP sidecar; `"auto"` discovers one (`docs/13_sidecars.md`) |
| `deeplc_python` | `None` | interpreter for DeepLC sidecar |
| `sidecar_script_dir` | `"scripts"` | directory holding worker scripts |

### `SearchSeedConfig` (config.rs:401-445)

| Field | Default | Effect |
|---|---|---|
| `fdr_seed` | 0.01 | seed FDR cutoff for calibration anchors |
| `fragment_tol_ppm` | 20.0 | fragment match tolerance |
| `report_psms` | 5 | max PSMs reported per spectrum |
| `min_matched_peaks` | 4 | min matched fragments per seed PSM |
| `top_n_peaks` | 300 | probe only the N most intense MS2 peaks (0 = all) |
| `matcher` | `fragindex` | matcher backend |
| `two_pass_mass_cal` | `true` | robust two-pass mass calibration (P3.1); default since 2026-10-11 |
| `mass_cal_loess` | `false` | **default-off** m/z-dependent fragment mass calibration: fit a LOESS of calibrant ppm deviation against fragment m/z, write a sampled grid to `<seed>.masscal.json`, and let extract interpolate a per-peak offset instead of the scalar `frag_ppm_offset` |

`search_seed.top_n_peaks` bounds only the seed stage's per-peak index probing. It
is **not** the `convert`/`run` flag `--top-peaks-ms2`, which truncates the stored
spectra artifact itself and so removes those peaks from extraction permanently.
Extract applies no peak cap of its own and simply consumes whatever `convert`
wrote, while the seed cap never touches that artifact. The two are separate
mechanisms but not fully independent, because the seed selects its peaks from what
`convert` already wrote: a conversion cap below `top_n_peaks` also shrinks the
seed's input. Above it they do not interact, which is what was measured on a
50-window Orbitrap DIA run, where changing `--top-peaks-ms2` between 300 and
uncapped left the seed output identical (80,474 PSMs, 14,877 confident) while the
cap cost about 60% of the final peptides (a 2.5x difference). Read
docs/04_convert.md before setting the destructive one.

### `RtImTrainConfig` (config.rs:447-512)

| Field | Default | Effect |
|---|---|---|
| `calibration_method` | `loess` | RT calibration (`none` rejected by validate) |
| `q_train` | 0.01 | q cutoff for calibration anchors |
| `p_rt` | 0.95 | residual percentile for the RT window, taken over the same anchors the calibration was fit on |
| `rt_window_multiplier` | 1.0 | scales the RT half-window |
| `min_seed_for_calibration` | 50 | min anchors before calibrating |
| `loess_span` | 0.3 | LOESS local-fit fraction |
| `fallback_rt_window_s` | 120.0 | fixed window when calibration cannot fit |
| `finetune_deeplc` | `false` | **default-off** DeepLC fine-tune (nondeterministic; needs `deeplc_python`); the default RT path is prediction plus per-run LOESS calibration |
| `library_irt` | `auto` | library-input mode only: `auto` re-predicts the imported iRT with the DeepLC base model when `deeplc_python` is set (else keeps it, with a warning), `deeplc` requires the interpreter, `library` keeps the imported values. Ignored under `finetune_deeplc`. `run-experiment` predicts once per experiment (docs/08 section 4c) |
| `finetune_epochs` | 25 | fine-tune epoch cap (early stopping usually halts earlier) |
| `finetune_patience` | 10 | early-stopping patience |
| `finetune_batch` | 0 | 0 = auto-scale batch to seed size |
| `adaptive_rt_window` | `false` | **default-off** per-region residual window (P3.2/P3.3) |
| `adaptive_rt_bins` | 12 | RT bins for the adaptive window |
| `rt_window_min_s` | 1.0 | lower clamp on any RT half-window |

`p_rt` and the residual statistics reported in `cal.json` are IN-SAMPLE: the
loess is fit on the confident anchors (`rt_im_train.rs:136-140`) and `w_rt` is
then the residual percentile over those same anchors
(`rt_im_train.rs:176-184`). On a
measured run the reported median absolute residual was 6.14 s while the
out-of-sample median against an independent engine's retention times was 17.6 s
(p90 146.3 s), roughly 3x worse. Treat the reported value as a fit diagnostic and
size any external RT tolerance from out-of-sample numbers. See docs/08_rt_im_train.md.

### `ExtractConfig` (config.rs:514-729)

The largest section; the core extraction stage. Cascade thresholds and apex
selection dominate.

| Field | Default | Effect |
|---|---|---|
| `fixed_scan_window` | 2 | scan-window floor around the apex (3 before 2026-10-08) |
| `frag_tol_ppm` | 20.0 | fragment tolerance |
| `prec_tol_ppm` | unset: 3.0, 10.0 on spectra with per-peak 1/K0 | precursor tolerance, centred on the learned MS1 offset when `ms1_calibrate` is on (20.0 before 2026-10-08); an explicit value applies to every run |
| `presence_min_matched` | 3 | tier-(b) min matched fragment count |
| `presence_min_fragments` | 3 | min distinct fragments for acceptance |
| `presence_min_coelution` | 2 | min simultaneously-present fragments over the run |
| `gate_min_score` | 0.6 | tier-(d) gate threshold of the active `gate_mode` (default `window_mean` since 2026-10-08; 0 disables; must be in [0,1]). Renamed from `min_frag_corr` |
| `min_matched_fraction` | 0.0 | tier-(c) min fraction of predicted fragments observed |
| `apex_top_fragments` | 0 | signature-fragment apex: sums the observed intensity of the top-K predicted fragments per scan; `0` falls back to a default of 3 (`extract.rs:1857-1861`), not all-matched |
| `apex_rt_prior_s` | 0.0 | Gaussian RT prior sigma on apex (0 = off) |
| `apex_count_tol` | 1 | fragment-count apex slack |
| `apex_count_window` | `"auto"` (0) | rolling distinct-fragment count width (1 = none); `"auto"` is 1 on an Orbitrap Astral and 5 elsewhere, from the instrument `convert` recorded |
| `apex_gaussian_sigma_scans` | 0.0 | Gaussian apex smoother sigma in scans (0 = rolling-sum unchanged; opt-in, benchmark-gated) |
| `emit_window_grid` | `true` | zero-filled window-grid chromatograms |
| `bucket_size` | 8192 | m/z bucket size (power of two) |
| `peak_claim` | `none` | shared-peak apportionment mode |
| `claim_cues` | all off | per-claimant weight cues for `peak_claim = coelution_multi_cue` (`ClaimCues`, config.rs:192-248); every cue is weight 1.0 by default, and `claim_cues.reassign` is what makes the arbitration destructive |
| `emit_demix_features` | `false` | **default-off** non-destructive NNLS demix features (`deconv_explained_frac`, `deconv_active`, `deconv_share`); changes no extracted intensity |
| `demix_lambda` | 1.0 | ridge for the demix NNLS solve (keeps it positive-definite and deterministic under wide-window collinearity) |
| `demix_max_candidates` | 64 | cap on design-matrix columns per demix solve, to bound cost on crowded windows |
| `demix_scan_stride` | 1 | scan stride for the destructive `coelution_demix` redistribution; a re-solve is forced whenever a new candidate enters the co-isolated set. Does not affect the demix features |
| `emit_contested_features` | `false` | **default-off** `contested_frac` feature (forces two-pass) |
| `peak_claim_margin` | 2.0 | dominance factor for `coelution_winner_margin` |
| `matcher` | `fragindex` | matcher backend |
| `min_coelution_run` | 0 | **default-off** min consecutive co-elution scans |
| `ms1_rescue` | `false` | **default-off** MS1-isotope rescue of gate failures |
| `retain_top_peaks` | 1 | K peak groups ENUMERATED per candidate; `K>1` only writes the diagnostic `<out-psms>.peaks.parquet` sidecar (1 = legacy; must be >= 1) |
| `promote_top_peaks` | 1 | K peak groups PROMOTED to real feature/rescore rows, each carrying `peak_rank` (selected apex stays rank 0). Must be `<= retain_top_peaks`. **Behaviour-changing and entrapment-gated**: it changes the extracted row population, so compete/rescore must collapse per candidate or the decoy null is K-inflated |
| `alt_peak_min_area_frac` | 0.10 | min integrated area of a promoted alternate as a fraction of the rank-0 peak; only used when `promote_top_peaks > 1` |
| `alt_peak_min_separation_s` | 5.0 | min apex-RT separation of a promoted alternate from the rank-0 apex; only used when `promote_top_peaks > 1` |
| `emit_candidate_audit` | `false` | **default-off**; in a single-file `run` gates the separate `audit` stage that writes `candidate_audit.parquet`; extract writes no per-candidate table; no-op for standalone `mumdia extract` and for `run-experiment`, which warns (P0.3) |
| `apex_evidence_rank` | `true` | evidence-count apex; `false` was removed in 0.15.0 and is refused: the legacy signature-intensity score is 0.0 at every qualifying scan when none of the top-K predicted fragments is observed, which silently selects the lowest-RT qualifying scan |
| `emit_gate_diagnostics` | `false` | **default-off** four gate-score columns |
| `gate_mode` | `window_mean` | which spectral score `gate_min_score` thresholds |
| `gate_coelution_min` | 0.5 | second threshold for `gate_mode = combined` |

Under `apex_pearson` the gate default was relaxed from a historical 0.5 to 0.2,
briefly set to 0.6 and measured back to 0.2 (docs/18); since 2026-10-08 the default
is `window_mean` at 0.6, a different score. Every default-off knob is explicitly documented as
requiring entrapment/target-decoy FDR validation before use.

### `FeaturesConfig` (config.rs:760-823)

| Field | Default | Effect |
|---|---|---|
| `set` | `minimal` | feature set (minimal / rich / extended) |
| `emit_pin` | `false` | write the Percolator-style `.pin` text file requested by `--out-pin`. Off by default: no MuMDIA stage consumes it (`rescore` builds its own PIN) and at 1.5M rows by 387 features it is a ~5.4 GB text write, so set it true only when an external tool needs the file |
| `coelution_corr_threshold` | 0.9 | co-elution correlation cutoff |
| `bound_features` | `true` | restrict trace features to the elution peak |
| `bound_peak_fraction` | 1/3 | peak-boundary descent fraction of apex height |
| `bound_peak_grace` | 0 | consecutive sub-threshold scans to bridge |
| `ms1_precursor_features` | `false` | **default-off** MS1 apex-isotope feature `ms1_isotope_height_corr`; it overlaps the existing `ms1_isotope_cosine_apex`, so it is opt-in. The name stays in the battery either way and returns 0.0 when off, so the vector length does not change |
| `chrom_loaders` | 3 | chromatogram decode threads in the main feature pass, capped by `--threads` and by the chunk count. Changes time and memory only, never a value or a byte of the features table. The pass holds up to `chrom_loaders + 1` decoded chunks (about 0.92 GiB of traces each at the HYE shape, docs/27 section 3.4); `1` restores the previous single loader and its two resident chunks |

### `CompeteConfig` (config.rs:825-851)

| Field | Default | Effect |
|---|---|---|
| `group_by` | `peptidoform_charge` | competition grouping key: the default keeps every peptidoform + charge as its own precursor group; `base_peptide` groups by stripped peptide (all charge and modification siblings collapse) and must not be used for a PTM search |
| `apex_rt_tolerance_s` | 5.0 | RT bucket for `apex` grouping |
| `mode` | `winner_take_all` | within-group resolution |
| `margin` | 0.0 | score margin for `margin_gated` |
| `unique_evidence_min_fragments` | 2 | min unique fragments for `unique_evidence` |
| `emit_competition_audit` | `false` | **default-off** writes `<out>.compete_audit.parquet` |
| `single_site_per_peak` | `false` | **default-off** keeps the best placement of a peptide's modifications per chromatographic peak (docs/11) |

### `QuantConfig`

See `docs/24_config_reference.md` for every field and default; core fields (including the
2026-11-07 `PatternFit + StableSet + baseline_subtract = "auto"` recipe defaults):

| Field | Default | Effect |
|---|---|---|
| `q_threshold` | `0.01` | cutoff applied to the q column selected by `q_filter` |
| `q_filter` | `peptide_q` | `peptide_q`, `precursor_q` (single-run only), `psm_q`, or `run_psm_q` |
| `fragment_selection` | `pattern_fit` | `pattern_fit` (library-weighted rank-1 one-sided Huber fit, default), `predicted`, `observed_area`, `cross_run` |
| `top_n_fragments` | `3` | fragments summed per peptidoform (or top-N limit for non-pattern selectors) |
| `window_centre` | `profile` | center fixed integration window on top-6 block peak (`profile`, default) or identified `apex` |
| `fixed_scan_halfwidth` | `3` | half-width in MS2 scans (`2h + 1 = 7` scans integrated around window center) |
| `baseline_subtract` | `"auto"` | subtract experiment-mean flank background when median flank exact-zero share < 0.7 (ON on diaPASEF, OFF on zero-padded Orbitrap/Astral) |
| `normalisation` | `stable_set` | cross-run RT-dependent normalisation (`stable_set`, `off`, etc.) emitting `peptide_quant_normalised.parquet` and `recipe_<run>` |
| `rollup` / `top_n_peptides` | `top_n_sum` / `3` | protein rollup method and base peptides summed per protein group |
| `q1_fragments` / `q1_cycle_halfwidth` | `"auto"` / `4` | ZT Scan Q1-belonging fragment mask and cycle half-width (`docs/37_ztscan.md`) |
| `fragment_detail` | `false` | emit per-fragment `fragment_quant.parquet` diagnostic table (and `peak_bounds`) |
| `interference_envelope` | `false` | apex-outward interference envelope on fragment traces before integration (opt-in) |
| `pattern_source` | `predicted` | fragment intensities read as the library pattern after a second pass: `predicted` (the library's, before the empirical update; default since 0.20.1), `extracted` (the chromatogram table's, the default of 0.20.0) or `blend` (docs/12 "Pattern source") |

### `RescoreConfig` (config.rs:1131-1188)

| Field | Default | Effect |
|---|---|---|
| `classifier` | `native_tda` | rescorer backend |
| `folds` | 3 | CV folds |
| `train_fdr` | 0.01 | positive-selection FDR |
| `num_iter` | 10 | semi-supervised iterations (native) |
| `python` | `None` | interpreter for a Python rescorer (mokapot/nn_torch/entrapment) |
| `entrapment_marker` | `None` | protein substring marking spike-in negatives (required for `entrapment`) |
| `entrapment_exclude` | `None` | substring that de-marks (own-species) |
| `entrapment_contaminant_markers` | `[]` | substrings that keep a spike-in hit as a real target |
| `entrapment_ratio` | 1.0 | N_real_lib / N_entrap_lib scaling |
| `strict` | `true` | fail on a rescorer sidecar failure or unsupported classifier; set false only for explicit compatibility fallback |
| `handoff` | `raw` | how the feature matrix reaches a sidecar rescorer (`Handoff`): a row-major f32 `.npy` matrix, byte-identical in scores to `parquet`; mokapot/entrapment fall back to TSV automatically (docs/28 section 11, docs/13) |
| `features` / `features_file` | `None` | explicit feature projection by name (inline list or one-name-per-line file); strict: a missing name is an error. Mutually exclusive, and an empty inline list is refused at load |
| `feature_preset` | `all` | named list used when no explicit list is set: `all` every column, `compact` the embedded 114-feature list of docs/28 section 12 (3.4x smaller rescore matrix; the option for pooled rescoring on small machines, -1.2% on the held-out HYE B01 pool). Preset names the table lacks are skipped with a log line |
| `train_neg_ratio` | 2.0 | cap on decoys per positive in each training fold (0 = every decoy) |
| `train_neg_select` | `hybrid` | which decoys survive the cap: `random`, `margin` (highest-scoring), `hybrid` (`train_margin_frac` from the margin, rest random) |
| `train_margin_frac` | 0.5 | margin share under `hybrid` |
| `train_subsample` | 0.0 | random fraction of training rows kept after the cap (0 = all) |
| `train_warm_epochs` | 5 | epochs per self-training iteration when reusing the previous iteration's weights (0 = cold refit, 25 epochs, every iteration) |
| `seeds` | 1 | independent self-training passes rank-averaged out of fold; 3 is the sensitivity recipe of docs/28 section 15 |

### `MbrConfig` (config.rs:1084-1129), partly inert

Read by `run-experiment` only. Fields: `strategy` (`second_pass` default), `q_anchor` 0.01,
`min_anchor_runs` 2, `q_transfer` 0.01, `consensus_corr_min` 0.0, `python` `None`,
`second_pass_prefilter_keep_decoys`, `second_pass_gate_support_min`, `first_pass_flag`. `min_anchor_runs`, `q_transfer`,
`consensus_corr_min` and `python` configured the rescuable-tier transfer, removed in 0.15.0:
they still parse, so the configuration hash does not move, and `validate()` warns that they
do nothing. `rt_window_s`, `decoy_transfer` and `requant_all` were removed in 0.15.0
because no stage read them.

### `ExperimentConfig` (config.rs:1247-1272)

Options for `mumdia run-experiment` only. `parallel_runs` (default `"auto"` since
2026-09-27, previously 1) is how many per-run search chains execute concurrently; 1 is
the historical strictly sequential behavior. Without a memory reading (macOS)
`"auto"` runs one chain at a time (`sched::resolve_for_host`). Runs are independent so raising it scales nearly linearly in
wall time, but each concurrent run holds its own extraction working set, so the
practical ceiling is memory rather than cores. Results are unaffected: chunks are
processed in index order and completion order never reaches the output.
`"auto"` (stored as `0`, so the canonical configuration of every numeric setting is
unchanged) is a second scheduler (`sched::RunConcurrency`): one run per 16 threads of
`--threads` at most, never more than the runs, each concurrent chain inside a rayon pool
of its own `threads / runs` threads, and a chain started as soon as a slot frees rather
than at a chunk boundary. On Linux each phase is bounded by memory: the first
conversion, the first seed and the first chain each run alone from a reset high-water
mark (`/proc/self/clear_refs`, `sched::PeakWindow`), and the rest of that phase run at
most `0.7 x (available + VmRSS) / VmHWM` at once, where `available` is `MemAvailable`
lowered to the headroom of the process's memory cgroup (v2 `memory.max`, v1
`memory.limit_in_bytes`, less the working set) when that is smaller, because
`/proc/meminfo` shows the host's memory inside a container or a batch job. `VmHWM` does
not include child processes, so chains that each run their own DeepLC adaptation
(`rt_library_scope = per_run`) run one at a time under `"auto"`, with a warning; an
explicit number runs them concurrently. On Windows the same three figures come from the
system's own tool (`sched::host_memory_reading`: the process's peak and current working
set and the free physical memory); the peak cannot be reset there, so it includes what ran
before the measured step and errs towards fewer chains. On macOS there is no memory reading
and `"auto"` runs one chain at a time. The reset makes a lifetime peak read from resource usage
(`/usr/bin/time -v`) cover only the time since the last measured step, so an `"auto"`
experiment's memory is measured with a sampling profiler such as `bench/mem_profile.py`.
It is opt-in because a stage in a narrower pool can lay out intermediate files
differently; the smoke test asserts that every parquet and TSV of a three-run fixture
experiment is byte-identical to the sequential one, with two chains running at once.
`rt_library_scope` (default `first_run_only`, and still accepted under its old name
`finetune_scope`) is consulted whenever the library's retention times are adapted to a
run: `rt_im_train.finetune_deeplc` or `rt_im_train.multihead_calibration`. See
`RtLibraryScope` above.

### Top-level `Config`

`rng_seed` (default `0`) plus the 20 stage and workflow sections (`convert`, `prescan`,
`prescreen`, `digest`, `peptidoforms`, `predict_frag`, `search_seed`, `rt_im_train`,
`extract`, `features`, `compete`, `rescore`, `quant`, `mbr`, `experiment`, `groups`,
`retrace`, `localise`, `output`; `21` total fields in `Config`, `config.rs`). Sections
added after the core single-run MVP carry `#[serde(default)]` (and opt-in sections like
`retrace` and `localise` skip serialization when at default), so older partial configs
still parse cleanly and produce identical config hashes when inactive.

### Removed / not present

The recent cleanup deleted several dead enums that older docs still mention
(`DecoySource`, `ToleranceRegime`, `ScanWindowMode::PeakWidthDerived`,
`FeatureSet::Custom`). They are **not** in the current `config.rs`. Do not
re-add or document them; if you see them referenced elsewhere, that reference is
stale.

## Invariants, determinism, gotchas

- **Single source of masses.** No crate outside `mumdia-core` defines a residue
  mass, `PROTON`, `WATER`, or `ISOTOPE_SPACING`
  (`constants.rs:10-22`). `ISOTOPE_SPACING = 1.003354835` is the 13C-12C mass
  difference used for MS1 envelope spacing. `PROTON = 1.007276466812` is the
  physically correct proton mass, deliberately not DIA-NN's H-atom value
  1.007825035 (`constants.rs:8-10`). All constants are own-derived from
  CODATA/AME; nothing is copied from another engine (clean-room boundary).
- **Three ppm predicates are not interchangeable.** `within_ppm` (min-relative)
  is the only one the fragment index may use; `ppm_bounds` (query-centered) and
  `ppm_diff` (theoretical-relative) disagree at the tolerance edge.
  Substituting one for another shifts which fragments match at the boundary.
- **Validation is targeted and fail-loud for known invalid states.** Invalid
  decoy/calibration settings, impossible rescorer coverage, missing required
  sidecar settings, and invalid numeric bounds are rejected. It is not a general
  scientific validator. `DecoyStrategy::None` is still accepted but produces no
  decoys and therefore no valid target-decoy FDR; treat it as diagnostic-only.
  `digest` and `build-library` write such a target-only library, and a FASTA `run`
  or `run-experiment` refuses it before the digest.
- **`deny_unknown_fields` everywhere.** A misspelled key fails the whole load, so
  a config file cannot silently ignore a setting the author intended.
- **An enum variant name must match its actual key.** Historically `CompeteGroupBy`
  had a `Precursor` variant that actually grouped by stripped peptide (`base_peptide_id`);
  it was renamed to `BasePeptide` (with old `"precursor"` spellings rejected at load)
  so only `PeptidoformCharge` means true precursor-level competition. When reading a
  grouping variant, check the key the stage builds (`compete.rs`).
- **Determinism.** `rng_seed` seeds all randomness inside the engine.
  `canonical_json` is a stable `serde_json::to_string` (field order fixed by
  struct declaration order), so the same config hashes to the same `config_hash`
  across runs. `manifest.artifacts` and `model_identities` are `BTreeMap`s
  (`manifest.rs:28-30`), so manifest key order is deterministic. Sidecars are the
  exception: `deeplc_finetune.py` is seeded from `rng_seed` (`--seed`), but
  kernel nondeterminism means `finetune_deeplc` is not reproducible byte-for-byte, and the `nn_torch` worker
  seeds numpy and torch but its training kernels are not guaranteed
  bit-deterministic either.
- **Fragment generation drops b1/y1/y2** unconditionally (`mass.rs:111`,
  `mass.rs:129`); a peptide shorter than 2 residues yields no fragments
  (`mass.rs:103-105`).
- **`ParsedPeptidoform::neutral_mass` uses `.expect`** on residue masses
  (`mass.rs:88`), safe only because `parse_peptidoform` already rejected
  ambiguous residues. Constructing a `ParsedPeptidoform` by hand with a
  non-standard residue byte would panic.
- **Second mod at the same position accumulates** (`mass.rs:235`), which is a
  behavior difference from engines that drop it; terminal mods are separate
  fields, not part of `mods[i]`.
- **Multiple schemas are v2+.** Beyond `FEATURES` (v2), `PROTEIN_GROUP_QUANT` (v2),
  `LOCALISATION` (v2), and `PSMS_COMPETED` / `PSMS_SCORED` (v4), `CHROMATOGRAMS` defaults
  to v2 (variants v1–v6), and conditional v2+ variants exist for `spectra_ms1` (v2),
  `spectra_ms2` (v2/v3), `isolation_windows` (v2), `peptides` (v2),
  `fragment_library_precursors` (v2), `seed_psms` (v2), `run_windows` (v2),
  `psms_extracted` (v4–v9), `peptide_quant` (v3/v4), `fragment_quant` (v5/v6), and
  `peptide_quant_normalised` (v2). See `docs/15_data_dictionary.md`, "Schema-version
  registry". Readers must honor the registry rather than assume one version globally.
- **`content_hash` is the file's blake3, not the logical content.** Any byte
  change (compression, column order) changes the hash; it is a change detector,
  not a canonical-content identity.

## How to extend / modify

- **Add a config field.** Add it to the section struct, give it a value in that
  struct's `Default` impl (every field must have one; `#[serde(default)]` is at
  the struct level), and document the effect inline. Do not hardcode a choice the
  config could express (project convention). If the field can be set to a value
  that would silently corrupt results, add a `validate()` check that rejects it
  with `ConfigError::Invalid`. If the field is accepted but inert, add a
  `validate()` warning.
- **Add a strategy variant.** Extend the enum, keep `#[serde(rename_all =
  "snake_case")]`, and (if it is not implementable yet) reject it in `validate`
  the way `DiannShift` and `CalibrationMethod::None` are, rather than letting it
  fall through. State default-off status in the doc comment.
- **Add a UniMod modification.** Add the entry to `modifications.json` (which backs
  `unimod_mass` in `mass.rs` and `_unimod.py`) using the PSI-MS/UniMod monoisotopic
  delta and site rule so Rust and the Python sidecar adapters stay in lockstep. No table
  is copied from another tool.
- **Add an artifact / bump a schema.** Add or bump the constant in `schema.rs`.
  Bump the version whenever the column set changes (as `PSMS_SCORED` and
  `PSMS_COMPETED` went to 4). Update the producing stage's `ArtifactReport`
  (`schema_name`, `schema_version`) and its `record_artifact` call so the manifest
  and the sidecar report agree.
- **Add a manifest field.** Extend `Manifest` or `ArtifactRecord`
  (`manifest.rs`); both are plain serde structs. Keep new maps as `BTreeMap` for
  deterministic key order.
- **Local design notes are not the contract.** The root-Markdown ignore rule
  keeps them out of the repository, so they are not the place to record current
  behavior: where they disagree with the code, the tests and this tracked `docs/`
  guide are authoritative. Keep validated numbers consistent across `README`,
  `CLAUDE.md`, and `docs/18_findings_and_decisions.md`.
