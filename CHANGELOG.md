# Changelog

All notable changes to MuMDIA are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

`0.1.0` is the first tagged release of the Rust engine. The superseded
Python implementation remains available at the tag `legacy-python-v1`.

`0.17.0` is a minor release: it promotes `rt_im_train.anchor_x_filter = true` and
`rescore.shadow_im_tolerance = 0.03` to engine defaults (with an empty-map fast path so 3D runs
keep the m/z-and-RT shadow test at zero per-row allocation), turns automatic memory ceilings on
by default (`extract.memory_budget_gib` and `rescore.max_feature_matrix_gib`), makes
`scripts/import_diann_lib.py` keep every modification in `scripts/_unimod.py` by default instead
of only five accessions, and appends per-run precursor quantities (`precursor`, `charge`,
`quantity` / `quantity_<run>`) to `sites.tsv`. It also carries the full round of engine, sidecar
and desktop fixes: lower extract memory via shared library loads and hot-path trims (up to 45%
lower process-tree peak on large library searches), Windows `experiment.parallel_runs = "auto"`,
PTM decoy pairing and site-localisation FLR fixes, diaPASEF retrace/1/K0/peak-enumeration fixes
and robust 1/K0 calibration, ZT Scan Q1 and blank-safe cross-run normalisation fixes, prescan
and NaN-safety fixes, opt-in semi-specific digestion (`digest.semi_specific`, #375), desktop
elevated-helper hardening and stability fixes, visDIA peptide-list CVs (#374), `CITATION.cff`
and `scripts/pyproject.toml`, and updates yanked `pin-project-lite` (`0.2.17` -> `0.2.19`) in
both lockfiles. In a single-seed (`s0`) screen against `0.16.0`, Thermo/Astral runs stayed
within 0.8% on identifications and 0.002 on quantification error; diaPASEF runs with the new
defaults gained +1.0% to +7.1% precursors per run (entrapment FDP 0.41% -> 0.39%; 200 pg pure
HeLa foreign-species share 0.183% -> 0.242%). Paired 3-seed single-key validation of the two
promoted defaults (arm T6) and real phosphopeptide `sites.tsv` validation follow this release.

`0.16.0` is a minor release: it changes the defaults of a timsTOF diaPASEF search read natively
from a Bruker `.d`. The native reader keeps single-ion centroids again on low-load runs and
drops them on high-load runs and in very large search spaces such as immunopeptidomics, with the
support gate kept in the first pass; a run whose seed finds no anchors is searched in windows taken from the
library instead of over the whole gradient; the second pass between runs searches without the
support gate; and MS1 is read without the noise filter, at a wider precursor tolerance. A
diaPASEF search therefore finds more precursors, most at low load, quantifies differently, and
needs more memory on bulk input than with `0.15.1`. A diaPASEF run whose seed is short of confident targets now
calibrates 1/K0 and fragment masses at the relaxed anchor cut, and a run that takes the
bootstrap search takes both calibrations from it. The rescore prefilter now also fits on a
whole single-cell plate, so the pooled rescore of such a plate no longer receives every PSM. New
opt-in keys judge the support gate at a candidate's best peaks and set the second pass's
support gate on its own. The seed search of a diaPASEF run now re-ranks its matches by their
distance from a retention-time curve it calibrates itself, which gives the later calibrations
more confident targets on low-input runs. The desktop application refuses the ZT Scan preset on files that are
not ZT Scan runs. A search without 1/K0 gives the same output as with `0.15.1`, unless its
rescore prefilter used to stand aside for lack of confident targets.

`0.15.1` is a patch release. A timsTOF diaPASEF search read natively from a Bruker `.d` is back
on the extraction settings of `0.14.0`, because the settings `0.15.0` introduced made some
searches grow past the memory of the machine; those settings remain available as a low-input
option. A diaPASEF search therefore finds and quantifies differently from `0.15.0`. A Thermo
`.raw` whose metadata names no instrument model now reads under native Thermo reading instead of
stopping at its first scan. Every other search gives the same output as with `0.15.0`.

`0.15.0` is a minor release: it removes options and changes some results. Options that measured
neutral or worse, or that nothing read, are removed. A configuration, saved desktop setup or
manifest that sets a removed key at its old default still loads; any other value is now refused
when the configuration loads, with the release and the reason. Dropping the keys that were
written at their defaults moves the configuration hash of every run once. The mokapot worker now
trains logistic regression on every install, so a mokapot rescore outside the Docker image
changes model and scores. A pooled rescore of several runs (`run` with several `--mzml`, and
`run-experiment`) now applies shadow demotion per run, so its scores and counts change; a single
run writes the same tables. A diaPASEF search read natively from a Bruker `.d` now keeps
single-ion centroids and runs without the 1/K0 support gate, so it finds and quantifies
differently, most at low load. `proteins.tsv` leaves the cell of a run without the protein group
empty instead of writing zero, and the cross-run normalisation survives a run with no quantified
precursor. The rest is two rounds of code cleanup without an output change, and fixes to the
engine, the desktop application, the library helpers and the documentation.

`0.14.0` is a minor release: the native timsTOF reader now converts time of flight to m/z with
each run's own calibration model, so a diaPASEF search read from a Bruker `.d` finds and
quantifies differently from `0.13.0`, most on instruments whose calibration departs from a
square law. A library's peptides can be mapped to the proteins of another FASTA, and an
empirical library can be merged with a predicted one; both helpers are opt-in, and the desktop
application offers them. A SCIEX ZT Scan DIA search also writes its traces on quadrupole cycles
to a table of their own, which the visDIA the desktop application installs draws, and the
Windows installer can put the analysis components in the program folder, shared by every user.
Searches of other data, and every table a ZT Scan search wrote before, are the same as with
`0.13.0`.

`0.13.0` is a minor release: it changes what the reports of a library search contain. A
library imported with `scripts/import_diann_lib.py` now carries its protein accessions, entry
names and gene names in its own precursor table, so they go wherever the library goes, and
`peptides.tsv`, `precursors.tsv` and `proteins.tsv` always end with `protein_ids`,
`protein_names` and `genes`. A search without annotations leaves those cells empty, warns when
it starts and at its report, and records `protein_annotations_missing` in its manifest instead
of leaving the columns out. Identifications, q values and quantities are the same as with
`0.12.0`. The desktop application keeps search setups under a name or in a file, and the visDIA
it installs shows SCIEX ZT Scan DIA runs.

`0.12.0` is a minor release: it reads a new kind of data. SCIEX ZT Scan DIA runs, in which the
quadrupole sweeps the precursor range instead of stepping through fixed windows, are recognised
before a search and read with the half-width of their quadrupole window, and they are searched
with a model of the sweep, the ZT Scan analysis, by default: a calibration of the quadrupole's
window, a decision per fragment on whether its signal belongs to the candidate along the sweep,
an apex re-pick in retention time and quadrupole position, a quadrupole term in shadow
demotion, feature families for the classifier and a quantification window counted in
quadrupole cycles. Only ZT Scan files get it: every key is automatic, on when every input of a
search is a ZT Scan run and off otherwise, so every other search finds and quantifies what it
found and quantified with `0.11.1`. The recipe `configs/examples/ztscan.json` writes the keys out,
and the guide, `docs/37_ztscan.md`, says what each measured, how to turn the analysis off and
which library settings were measured for these runs. The desktop application recognises ZT Scan
files when they are added, offers the analysis ticked and gives a library it builds from a FASTA
the ZT Scan search space. An mzML whose MS2 spectra name an isolation target without window
offsets in any other layout is now refused, with the key that reads it, instead of being read
as a single all-ion window; extract refuses an extraction whose estimated footprint exceeds the
machine's memory; and the instrument is read from the instrument configuration of the mzML
header.

`0.11.1` is a patch release that ships what `0.11.0` should have shipped. `0.11.0` was
tagged but produced no binaries, because a new SQLite advisory failed the release gate.
`0.11.1` patches the SQLite the engine uses to read timsTOF data and contains everything in
`0.11.0`, whose notes below describe this release as well, plus the fixes listed under it:
the desktop application's Normalisation choice now sits under "One experiment".
Identifications and quantities are the same as with `0.11.0`.

`0.11.0` is a minor rather than a patch release: every quantity changes under the default
configuration while every identification stays the same. Quantification now centres its
window on the elution profile, fits each precursor's fragments to their shared pattern,
normalises the runs of an experiment on a stable set of precursors, and decides from the
data whether to subtract the experiment background (`quant.baseline_subtract = "auto"`:
on for diaPASEF, off for centroided Orbitrap and Astral traces). The per-run and cross-run
quant tables, the `lfq_*` tables, the quantity columns of the reports and the configuration
hash of a configuration that does not set these keys change; the scored tables, their q
values and the identifications in the reports do not. `{"window_centre": "apex",
"fragment_selection": "observed_area", "baseline_subtract": false, "normalisation": "off"}`
under `quant` restores the previous quantification, and its configuration hash, byte for
byte. Under the condition normalisation scope the recipe is kept except for the stable-set
step, and every recipe default that gives way is recorded in the quant reports and the
experiment manifest. The release workflow writes the release notes once.

`0.10.0` is a minor rather than a patch release: it changes the layout and the content of what
a search writes, and it refuses a configuration that earlier releases ran. The runs of an
experiment, and of a `run` given several spectra files, are written to folders named after
their input files instead of numbered folders, and the per-run report columns carry the same
names (`experiment.run_naming = "index"` restores the previous names), so a script that builds
the old run paths has to read them from the manifest. A FASTA search whose fragment
intensities or retention times would come from the native models is refused before the digest,
with the fixes in the message (`predict_frag.allow_native_predictors` runs it anyway), so a
FASTA search without a configuration file no longer starts. Every search now writes
`precursors.tsv`, a precursor-level report, and every experiment `lfq_size_factors.tsv`;
`peptides.tsv`, `precursors.tsv` and `proteins.tsv` end with protein accessions, entry names and
gene names when the library has a protein annotation table, which a library import and a FASTA
build now write. The Parquet writer moved to a newer release whose files differ from those of
the previous release in their footers alone, so every recorded content hash changes while
every decoded value stays the same. New and opt-in are a cross-run normalisation scope
(within each condition, or none), retention tiers that prune an output directory, precursor
and fragment m/z limits for a FASTA-built library, protein N-terminal and other terminal
modifications, modification site localisation, `mumdia build-library`, `mumdia mobilogram`,
the fragments behind each quantity and movable storage locations. The desktop application
converts an externally predicted spectral library for a search, lists experiments in its
History and opens results in visDIA on any path.

`0.9.0` is a minor rather than a patch release: it changes what a search finds on some data
and the quantities of every 3D match-between-runs experiment. When the seed search finds too
few confident targets it searches once more at twice the fragment tolerance and keeps the
wider search when it finds more, so a run whose fragment m/z are offset by about the
configured tolerance is calibrated instead of extracted without retention-time and 1/K0
windows; a run that reaches the threshold is unchanged. On diaPASEF input the 1/K0 window is
sized from the whole seed, decoy-corrected, and widened 1.3x. A window-group search whose
seed gives no anchors stops with an error instead of extracting every candidate over the
whole gradient (`groups.allow_unbounded_rt` restores the previous behaviour). The second pass
of `run-experiment` now pads the chromatogram traces of 3D runs for quantification, which
changes their quantities and not their identifications, and the features of a padded
second pass equal those of the unpadded table, which moves diaPASEF second-pass
identifications by seed-level amounts. A timsTOF frame recorded without peaks no longer stops
conversion. New and opt-in are native Thermo `.raw` reading, a profile-centred quantification
window with pattern-fit fragment rules and stable-set normalisation, a per-quantity
first-pass flag, and a prefilter setting for the second-pass rescore alone.

`0.8.0` is a minor release: it adds cleavage rules to the digest and to the desktop
application's Search screen (enzyme presets, custom rules, non-specific digestion). Tryptic
libraries and existing configurations are unchanged.

`0.7.1` is a patch release: libraries of more than 2^32 - 1 fragment rows load and search,
and the desktop application's visDIA pin reads the second pass of a match-between-runs
experiment. A library that fits gives the same output as with 0.7.0.

`0.7.0` is a minor rather than a patch release: it reads a new kind of data and changes what
a search finds. Bruker diaPASEF (`.d`) is read natively with ion mobility through the library,
extraction, features, a raw-event retrace and cross-run quantification (`docs/35_diapasef.md`).
`run-experiment` now matches between runs with a second pass over an empirical library of the
pooled first pass (`mbr.strategy = "second_pass"`), the run that adapts the library refits its
multi-head RT calibration on search anchors when its seed found few (`multihead_anchors =
"auto"`), and the rescore sends only the PSMs an out-of-fold linear model scores above 35% of
the decoys to the classifier (`rescore.prefilter_keep_decoys`), which leaves `nn_torch`
identifications unchanged for about 40% of the rescore's time and half of its memory and raises
`native_tda` identifications by 9-29% at an unchanged entrapment FDP. On diaPASEF input a second
extraction gate, an MS1 noise filter and search anchors are on by default.

`0.6.0` is a minor rather than a patch release: it changes what a search finds and how far its
reported FDR can be trusted. The extraction gate is now the window-mean gate at 0.6
(`extract.gate_mode = window_mean`) instead of the apex-Pearson gate at 0.2, and eight
sensitivity options are on by default: the MS1 offset learned from the seed with a 3 ppm
precursor tolerance (was 20), MS1 isotopes read over the nearest scan +-1, a widen-only local
RT window, a composition correction of the calibrated RT, shadow demotion in rescoring, and two
new feature families (39 columns). Measured with one engine build against the 0.5.0 defaults
(single seed): a six-file Astral HYE experiment 116,683 -> 127,849 peptides at 1% in 14:41
against 20:41 for the apex-Pearson gate, a six-file Orbitrap AIF HYE experiment 85,090 ->
88,526, and the AIF entrapment run 11,282 -> 12,056 real precursors at a measured FDP of 1%,
with a measured FDP of 1.00% at the reported 1%. Two further defaults depend on the instrument
the mzML header names: on an Orbitrap Astral the apex is counted on single scans
(`extract.apex_count_window = "auto"`), and the seed's mass calibration takes two passes on
every instrument (`search_seed.two_pass_mass_cal`). Together, as the mean of three NN seeds on
Astral, they add 3.5% peptides on HYE and 2.1% precursors on the ProteoBench entrapment module
at a paired FDP of 0.89%, and cost a single cell 0.7%. Imported DIA-NN libraries now get decoys
with DIA-NN-predicted spectra (`scripts/predict_decoys.py`, and the desktop build): the decoys
`make_reverse_decoys.py` builds copy their targets' intensities, and on the ProteoBench Astral
entrapment module (FDRBench paired entrapment) that left a paired FDP of 1.68% at a reported
precursor q of 1%, against 0.85% with predicted decoys, valid at every q cut, and 89,334
precursors at 1%. A search on a library rebuilt this way reports fewer identifications at 1%
than the same library with copied decoys (HYE -2.4%, single cells -2% to -14%,
immunopeptidomics -17%) at unchanged sensitivity where an entrapment measures it: those counts
were optimistic. No artifact schema version changed; `psms_extracted` gains `rt_lo`/`rt_hi` and
`features` the `wf*` and `rtw_*` columns, so `classifier_feature_schema_id` changes. The
desktop application starts on Setup, defaults to building the library with DIA-NN, and can
install visDIA and open results in it.

`0.5.0` is a minor rather than a patch release: it changes what a run needs, what it
writes and, within seed noise, what it finds. DeepLC 4.5.0 is the floor, so every DeepLC
environment must be rebuilt before upgrading (the desktop application offers Update). The
library cache and the DeepLC projection cache are on by default and together keep up to
100 GiB under the per-user cache directory (`MUMDIA_CACHE_DIR` moves them,
`MUMDIA_CACHE_MAX_GB` bounds them, `MUMDIA_CACHE_DIR=off` turns them off). Each default
that changes results was gated on NN seeds on at least two acquisitions and moved peptides
at 1% by at most 0.35% either way; the largest losses, -0.21% and -0.22%, come from
training the NN folds in parallel, accepted for its wall time. Artifacts change bytes and
content hashes where their values do not (float32 feature columns, chromatogram layout 2,
the page and encoding layout of capped writers, byte-spliced tables), and `features` and
`psms_competed` are now schema versions 2 and 4. New are the isolation-window-group search
(`groups.window_groups`) for libraries too large to search at once, `mumdia sub-library`,
`mumdia pool` and `mumdia cache`. Measured against 0.4.0 on one host per comparison, with
one DeepLC 4.5.0 environment for both versions: a six-file Astral experiment on the HYE
library took 12:04 instead of 51:33 for the same identifications (113,907 against 113,948
peptides at 1%, the mean of 3 NN seeds), at a 23.8 against 11.4 GiB peak, because the files
are now searched in parallel within the memory Linux reports free
(`experiment.parallel_runs = 1` searches them one at a time). Single runs took 5:15 instead
of 27:48 (Astral REP1 on the HYE library, +0.28% peptides over 5 seeds, a 6.3 against
11.2 GiB peak) and 3:29 instead of 14:02 (an Orbitrap AIF entrapment run, -0.29% peptides
at an entrapment FDP of 0.989% against 1.025%), and a repeat of either on its warm
projection cache took 2:35 and 0:55 and wrote byte-identical results.

`0.4.0` is a minor rather than a patch release: it changes results. Multi-head
retention-time calibration is on by default, which on a six-file Astral experiment
moved precursors from 113,961 to 131,646 and cost 1.4x to 1.7x wall clock; the
library it produces is then adapted once per experiment rather than once per run,
which gives about 1% of that back in exchange for removing N-1 full re-predictions.
A run repeated across the upgrade will not reproduce its old counts or its old
runtime. `predict_frag.predictor = "peptdeep"` is a new fragment-intensity
predictor, and `experiment.finetune_scope` is now `experiment.rt_library_scope`
(the old name still parses). The pooled `nn_torch` rescore also changed shape:
about half the memory, and on Intel desktops about a tenth of the time (a six-run
Astral pool went from 118 to 11 minutes on an i9-13900KS), because the trained
network no longer accumulates subnormal floats; and `rescore.train_neg_ratio`
defaults to 2 instead of 3, which raised identifications on every pool measured.

`0.3.0` raises the DeepLC floor to 4.4.0, so every environment must be rebuilt
before upgrading. It also adds multi-head retention-time calibration, off by
default.

`0.2.0` is a minor rather than a patch release: it changes behaviour a user can
see. The default MS2PIP model is `HCDch2`, configurations with out-of-range
numeric values are refused at load instead of running, both TSV reports gain two
columns, the candidate-audit rejection code `NO_PEAK_GROUP` is
`DID_NOT_SURVIVE_EXTRACTION`, a candidate no predictor covered is dropped rather
than given a substitute value, and a stage refuses to write its output over one of
its own inputs.

Two things are versioned independently of this file and matter when reading old
results: the per-artifact Parquet schema versions in
`rust/mumdia/crates/mumdia-core/src/schema.rs`, and the feature-set identity
`classifier_feature_schema_id`, which is a hash of the active feature list rather
than a number. Both are recorded in every run's `manifest.json`.

## [Unreleased]

### Changed

- **One placement of a peptide's modifications is kept per chromatographic peak
  (`compete.single_site_per_peak`, new, default `true`; docs/11_compete_rescore_fdr.md).**
  Competition kept every placement of a modification as its own precursor, so one
  phosphopeptide peak was usually reported several times with different sites. Compete now keeps
  the placement with the highest `prelim_score` among the rows of one peptide, modification
  composition, charge and label that share an elution peak, targets and decoys alike;
  placements that elute apart both stay. It applies to every modification, oxidation of
  peptides with two or more methionines included, and lowers the counts of a modification
  search that counts placements. `false` restores the previous competition and configuration
  hash.
- **DeepLC 4.6.1 is pinned across all shipped environments and becomes the engine floor
  (`MIN_DEEPLC_VERSION = (4, 6, 1)`), and per-run base-model RT calibration now uses
  DeepLC 4.6.0's `LatentIRLSCalibration` (`scripts/deeplc_finetune.py`,
  `env/console-requirements.txt`, `env/docker-deeplc.yml`, `env/mumdia-deeplc.yml`).**
  `LatentIRLSCalibration` anchors on the best-correlating pretrained setup and fits an
  L1-reweighted (IRLS) ridge residual directly in the shared 64-dimensional trunk
  projection. DeepLC 4.6.0 is refused: its retrained default model had a 3 to 36 % higher
  median retention-time error than the one of 4.5.x on 17 datasets under the same
  calibration, and 4.6.1 has the 4.5.x model as its default again. Any positive
  `rt_im_train.multihead_calibration` switches the calibration on.
- **On the anchors of a bootstrap search (`rt_im_train.multihead_anchors`) the calibration
  stays `MultiHeadRidgeCalibration`,** over the number of heads
  `rt_im_train.multihead_calibration` gives. Those anchors hold few misidentifications, and
  the ridge had the lower held-out 95th percentile error on 10 of 11 datasets; on seed
  anchors `LatentIRLSCalibration` had it on 12 of 12 (docs/08 section 4d). The
  `calibration` field of the library's `.summary.json` names the one that ran.
- **Dependency updates (#515).** mimalloc 3.7.3, arrow and parquet 60.3.0, mzdata 0.72,
  thiserror, tracing and tracing-subscriber in the engine; rusqlite 0.44, windows-sys 0.101,
  tauri 2.13.1, ureq and zip in the desktop application. The licence notices and the SBOM are
  regenerated. Supersedes Dependabot #506 to #512.

### Fixed

- **The neural-network rescorer picks a useful starting feature when none reaches 1 % FDR
  (`scripts/nn_rescore_worker.py`).** The scan over the features returned the first column of
  the table (`rt_error_abs`, ranked the wrong way round) when no feature found a target at the
  training FDR in a whole fold. Loosening the cut-off on that column found nothing either, and
  the pool was ranked by the untrained `prelim_score`, usually without identifications. The
  scan is now repeated at the looser cut-offs, up to `MUMDIA_NN_INIT_FDR_MAX`. This happened in
  the bootstrap search of low-input runs, which then kept the calibration on their few seed
  anchors. Folds in which a feature reaches 1 % are scored as before.

## [0.24.0] - 2026-12-29

A minor release about speed and memory that also corrects quantification. Training the
neural-network rescorer on the CPU takes less time, and searches against very large libraries need
much less memory. With the same settings, threads and hardware, identifications are
the same as with 0.23.0, except in runs searched in overlapping window groups, whose rescoring
features are corrected. Quantities of experiments with several runs on data without ion mobility
change, because the correction of fragment intensities now uses each fragment's own m/z; the
change is a bug fix and not a gain in accuracy, so do not mix quantities from 0.23.0 and 0.24.0 in
one comparison. Quantities of single runs, diaPASEF and ZT Scan searches do not change. No
configuration key is added or removed.

### Fixed

- **The fragment calibration of the pattern fit reads each fragment's m/z again (#496).** With the
  wider-tolerance re-read of the traces on (the default on spectra without 1/K0), the final
  quantification pass had lost the fragment m/z, so `quant.pattern_frag_cal` corrected every
  fragment as if it were at 600 m/z; with an explicit `trace_tol_scale` and
  `trace_tol_min_snr = 0` it was not applied at all. Quantities of a multi-run search on spectra
  without 1/K0 change; identifications do not. The fix does not make quantities more accurate: on
  four known-ratio sets (one seed) the median absolute log2 error moved by at most 0.2% in either
  direction, and its mean over the species rose by 0.4% on all four, for a reason not yet known.
- **Contextual rescoring features of grouped runs read the right rows (#495).** With
  `groups.window_groups > 1` and overlapping windows, rescore drops the losing duplicate of a
  candidate that two bands hold. The columns the contextual feature families read (`frag_cosine`,
  `log_apex_intensity` and four more) were loaded without those drops, so every row after the first
  dropped one got its values from another row. Searches without window groups, or whose bands drop
  nothing, are unchanged.
- **Shadow demotion no longer runs out of memory on a very large library table (#493).** A Parquet
  table with an offset index was given a newly parsed footer for every span read from it, so a
  fragment table of thousands of row groups, as `mumdia sub-library` writes for a large library,
  held thousands of copies. The footer is now parsed once per file and shared, and the fragments
  are read by at most eight readers. Outputs are byte-identical.
- **The desktop application no longer depends on a withdrawn crate.** `field-offset` 0.3.6, which the
  Linux toolkit of the desktop application uses, was withdrawn by its author and is updated to 0.3.8.

### Changed

- **The in-memory library holds one byte per fragment name (#500).** A library with at most 256
  distinct fragment names stores each fragment's name id in one byte instead of two; a library
  with more keeps two. The load never needs more memory than before to find out which it is, and
  every output is byte-identical.
- **Offsets of a library past 2^32 fragment rows cost 4 bytes instead of 8 (#500).** The per-candidate
  fragment and peptidoform offsets of such a library, and the seed index's bin offsets, keep
  their low 32 bits and the few places where the high word steps up. A smaller library's
  offsets, and every output, are unchanged.
- **Extract no longer holds the text of a very large library (#500).** Past 50 million precursors, the
  peptidoforms, proteins, base peptide ids and predicted retention times are validated at load
  and then read again for the accepted rows as `psms_extracted` is written. This costs a second
  decode of those four columns per extract; the memory freed goes to the automatic hit budget.
  Smaller libraries are loaded as before, and every output is byte-identical.
- **Retrace writes no temporary files (#497).** The slots of a timsTOF frame that later isolation windows
  need were written to a `.mumdia_retrace_spill_*` directory beside the output and read back. They
  now stay in memory up to a budget (an eighth of the memory available per run chain, at most
  2 GiB), and beyond it the frame is decoded again from the `.d`, for the slot needed only. The
  chromatogram writer no longer divides its row groups in flight by the number of run chains, since
  the codec pool already bounds them over the process, and the MS1 frames are held in slabs of up to
  4 GiB instead of 1 GiB where more than 16 GiB of memory is available per chain. Outputs are
  byte-identical; retrace may hold up to 5 GiB more per chain on a large machine.
- **The `retrace: done` log line gives the milliseconds of each phase (#497)**, the readers and the memory
  budget of the parked slots.
- **Quantification no longer loads a run's MS2 peaks to re-read traces at the wider fragment
  tolerance (#498).** The step behind `quant.trace_tol_scale` (on by default in a 3D `run-experiment`)
  held every MS2 peak of every run being quantified, which on dense runs set the peak memory of
  the whole search. It now streams the spectra table and keeps only the intensities it finds.
  Quantities are bit-identical at any thread count. The step no longer logs the MS2 decode
  (`spectra: decoded MS2`, `mem: ms2 scans`).
- **Extract's fragment-peak matches stay bounded on large-memory hosts (#501).** Under the default
  `extract.memory_budget_gib = "auto"` the matches held at once were bounded by 0.7 of the
  machine's memory, which on a large host bound nothing: probing runs on every thread, the flush
  on one driver, and the finished matches of nearly a whole batch of windows waited for it. The
  automatic budget now leaves them at most 16 GiB for the process, split among the chains and
  bands in flight. The budget is also enforced on what is measured: in every batch a probing
  task starts only while the finished matches waiting for the flush and the expected matches of
  the tasks running, at the ratio the batch has shown so far, fit it. That replaces the waves of
  a batch estimated past its budget, and covers the batch whose estimate read low, which was not
  bounded. An explicit `hit_budget_gib` or `memory_budget_gib` keeps its value;
  `memory_budget_gib = 0` still turns the bound off. Every table is the same byte for byte at
  any hit budget. A search whose batches pass the automatic budget now walks some windows' peaks
  more than once. Against a library of 309 million precursors the stage's peak memory fell from
  428 to 82 GiB and its time from 17 to 9 minutes; an ordinary diaPASEF run did not change.
- **Wide isolation windows are searched in blocks of candidates (#499).** `search-seed` searches
  windows of more than 524,288 candidates in blocks on every thread, instead of one window at a
  time over one index, and
  `run-experiment` then builds no whole-library index. Non-specific searches of hundreds of
  millions of precursors need less time and memory; the output is byte-identical (docs/07).
- **Contextual rescoring features are computed run by run (#495).** The cross-charge, cross-mod and local
  crowding families only compare rows of one run, but rescore loaded the metadata, helper columns
  and MS2 summaries of every run at once and grouped them on one thread. It now computes up to
  eight runs at a time (16 million rows together, or one larger run), reads the MS2 intensities one
  row group at a time, and cuts the columns to the prefiltered rows in place. Values are identical
  bit for bit. `rescore.context_cross_run` (off by default) still needs the metadata of the whole
  pool. Under `rescore.strict` with a sidecar classifier the columns are released once the handoff
  is written instead of staying in the engine while the worker trains.
- **Faster `nn_torch` training on the CPU, with identical scores (#494).** The worker draws the
  dropout masks ahead of the training step on a helper thread (torch 2.7 and newer draw them
  on one thread, about half of a step), and limits how long idle OpenMP threads busy-wait
  (`GOMP_SPINCOUNT=2000`, unless `GOMP_SPINCOUNT` or `OMP_WAIT_POLICY` is set).
  On a 3.5-million-row pool the worker used 57% less CPU time and its training took 32% less
  time, with byte-identical scores. With every change of this release together, five whole
  searches (four diaPASEF, one Orbitrap Astral; each alone on its host, one run per version) used
  16-32% less CPU time and 9-16% less wall time than 0.23.0, with byte-identical scored tables.

## [0.23.0] - 2026-12-27

A minor release about speed and memory. The engine, the Python workers and the desktop
application were reworked to hold less in memory and to repeat less work, so most searches need
less memory and less CPU time and find the same identifications, and the desktop application stays
responsive while it probes files and follows a run. Three behaviours change: a run whose seed
search finds no retention-time anchors is now searched in windows taken from the library on every
instrument, not only on timsTOF; the timsTOF reader stores 1/K0 at 16-bit precision; and the
retention-time bootstrap search trains its rescorer on fewer rows. Eight UniMod modifications are
added to the catalogue. Outputs are not byte-identical to 0.22.0. Each entry names the key that
restores its previous behaviour where one exists.

### Changed

- **Lower memory and CPU time across the pipeline (#484, #485, #486, #487, #488).** Streaming
  Parquet reads and writes in place of whole-table loads; bounded buffers and pools shared between
  stages; a 16-byte fragment record; parallel BLAKE3 hashing; positional reads of timsTOF `.tdf`
  files in place of memory maps (the vendored `timsrust` now forbids `unsafe` code); bounded
  prefiltering and handoff in rescore without a full unfiltered matrix, so `native_tda` peaks at
  the size of the feature matrix whatever the number of folds; streaming library builders in
  `scripts/` that sort through bounded external buckets. Measured over the benchmark suite (196
  searches, each on the same host as its 0.22.0 search, one seed, on the merge of #488): median
  process-tree peak -22% (10th percentile -33%, 90th 0%), median largest process -23%, total CPU
  time -4.6% (median per search -10%), precursors per run at `run_psm_q` 1% median -0.1% over 187
  searches, median species-weighted |log2 error| +0.001 over 46 searches, entrapment FDP unchanged.
- **Library windows for a run without seed anchors on every instrument (#485).**
  `rt_im_train.fallback_windows = "auto"` now resolves to `library` on spectra without 1/K0 as well,
  so a run whose seed finds fewer than two retention-time anchors is searched in windows around the
  library's retention times instead of over the whole gradient. It was not measured on its own.
  `"unbounded"` restores the previous behaviour on such runs.
- **1/K0 at 16-bit precision in the timsTOF reader (#487).** The native diaPASEF reader stores each
  peak's 1/K0 quantised to 16 bits, within 2e-5 V·s/cm² of the full value.
- **Lighter rescore in the retention-time bootstrap search (#488).** The bootstrap search's
  `nn_torch` rescore trains on at most 32,000 rows with one seed, and on a bulk run (seed anchors at
  or above `rt_im_train.multihead_search_below`) also on the compact feature list and at most six
  iterations. The final rescore is unchanged.
- **UniMod:351 carries its PSI-MS name `Trp->Kynurenin` (#467).** The catalogue called it
  `Kynurenine`, which DeepLC and `psm_utils` resolved to a different mass. Libraries that write
  `Kynurenine` still load.
- **Desktop application (#484).** Polling stops at completion and backs off after repeated errors,
  background probes are cached, coalesced and time-limited, blocking commands run off the interface
  thread, free disk space is read natively on Windows, and ZT Scan detection probes the selected
  files in one batch.

### Added

- **`groups.window_groups = "auto"` (#485).** Opt-in; the default stays `1`. `run` and
  `run-experiment` pick a band count from the library size and the available memory, and fall back
  to `1`, with the reason, for ion-mobility or ZT Scan input and for settings that need a single
  band. A search without 1/K0 on an imported library of more than 30 million precursors at
  `window_groups = 1` logs a warning that suggests `"auto"` when it would split the library.
- **`--profile diapasef` (#485)**, next to `dia`.
- **`mumdia peak-census --isolation-only` (#487).** Reads only the isolation census and accepts
  several `--mzml`; the desktop application uses it to probe many files at once.
- **Eight UniMod modifications (#467):** Ammonia-loss (UniMod:385), Gln->pyro-Glu (28), Deoxy
  (447), Iodo (129), methylol (1875), pyrophospho (898), Ethyl (280) and BITC (978), in
  `modifications.json` and `scripts/_unimod.py`.

### Fixed

- **Multi-head shard prediction no longer overflows on extreme extrapolations (#486).**
  `scripts/mh_shard_predict.py` clamps predictions to the output range in float64 before casting
  to float32.

## [0.22.0] - 2026-12-24

A minor release that changes the second pass and the quantification of multi-run experiments.
The second pass now calibrates retention time more finely and, on timsTOF diaPASEF, calibrates
ion mobility from the first pass's identifications as well; it uses both calibrations to choose
between candidate peaks, and its rescore keeps the whole pool on small and medium experiments
and trains on a looser positive set. The pattern-fit quantification learns how the instrument
departs from the library's fragment intensities from each experiment's own data, and its fit
constants change. Neither change targets a single-run search. The configuration hash of a
multi-run search changes. Each entry names the keys that restore its previous behaviour where
one exists.

### Added

- **Global fragment transfer calibration for the pattern fit (`quant.pattern_frag_cal`,
  default `true`) (#480).** The pattern rules fitted observed fragment areas to the library's
  predicted intensities as they were, so an instrument whose response departs from the
  predictor's (a different power-law slope, an m/z trend, a y-ion or charge-2 offset) carried
  that mismatch into every pattern. The quant stage now fits one label-free transfer curve per
  experiment over the first pass's cross-run fragment tables, `ln(area) ~ gamma * ln(pred) +
  b_mz * m + b_mz2 * m^2 + b_y * is_y + b_z2 * is_z2` with `m` the fragment m/z clamped to
  200-1350, centred within candidate, outlier-trimmed and ridge-stabilised, with `gamma` bounded
  to `[0.75, 1.35]` and the other terms to `[-1, 1]`, and fits the patterns to the calibrated
  intensities. It reads no condition, species or sequence identity. With fewer than 100
  candidates or 500 fragments it stands aside and the raw predicted intensities are used. The
  learned `gamma` ranged from 0.82 (timsTOF diaPASEF) to 1.11 (Q Exactive HF). Measured against
  the 0.21.0 main on ProteoBench modules (one seed), shared-precursor mean absolute error Low
  Input 0.411 -> 0.399, Astral 0.325 -> 0.305, diaPASEF 0.207 -> 0.198, with lower human SD
  and replicate CV on each. A configuration whose fragment rule is not a pattern rule gets
  `false`; asking for `true` there is refused. `false` restores the 0.21.0 patterns.
- **Second-pass rescore settings of their own (`mbr.second_pass_prefilter_min_psms`, default
  `5_000_000`; `mbr.second_pass_train_fdr`, default `0.02`; `mbr.second_pass_seeds`, default
  unset) (#481).** The second-pass rescore inherited the first pass's prefilter threshold of
  1,000,000 PSMs, so pools of 0.5-2 M PSMs on the compact empirical library were prefiltered and
  lost real recoveries. It now prefilters only above 5,000,000 PSMs, which keeps the memory
  guard on cohorts of hundreds of runs, and selects its training positives at 2% instead of 1%;
  reported q-values are unchanged in meaning. `second_pass_seeds` sets the NN seed count of the
  second pass alone. Measured with #480 against the 0.21.0 main, mean precursors per run at
  `run_psm_q` 1% (one seed): ProteoBench Low Input 44,854 -> 44,963, Astral 133,755 -> 134,641,
  diaPASEF 112,526 -> 114,741; on a Q Exactive HF yeast-in-HeLa dilution set the foreign-species
  share went 0.70% -> 0.72% in the runs without yeast and 1.85% -> 1.87% in the pure-yeast runs. `second_pass_prefilter_min_psms: null` and
  `second_pass_train_fdr: null` restore the inherited values.

### Changed

- **Second-pass retention-time and 1/K0 calibration (#481).** Under
  `mbr.second_pass_empirical_rt` the monotone `consensus_irt -> run_rt` curve now takes its bin
  count from the anchor count (80 to 400 bins instead of a fixed 80) and the consensus
  retention times are refined in two iterations. On spectra with 1/K0 the second pass also fits
  each run's `consensus_im -> run_im` offset and a retention-time-dependent drift curve (5 to
  30 bins by anchor count) on the first pass's confident targets, and sizes the 1/K0 window
  from their residuals (`max(0.015, min(p99.5, 3.5 * p95))`). Peak enumeration with
  `extract.retain_top_peaks > 1` and `retrace.repick` in the second pass weight their
  candidates by retention-time and 1/K0 priors around those calibrations, floored at 0.25 and
  0.20 so that a distant real peak is not eliminated. The first pass and a manual
  `extract.apex_rt_prior_s` are unaffected. Process-tree peak on the ProteoBench diaPASEF
  module 94.6 -> 70.0 GiB. `mbr.second_pass_empirical_rt = false` returns to the seed-anchored
  calibration of 0.20.0, not to 0.21.0's; there is no key for the 0.21.0 curve.
- **Pattern-fit constants (#480).** The pattern fit uses the 12 fragments with the largest
  library intensity instead of 10, a Huber threshold of 1.25 SD instead of 1.0, and a flat-top
  elution kernel of 0.35 instead of 0.50. 1.25 was chosen over 1.5 because 1.5 compressed
  diluted ratios (1:4 E. coli, low-amount yeast). There are no keys for these.
- **NN multi-seed ensembling (#481).** With `rescore.seeds > 1` (or `mbr.second_pass_seeds`)
  `scripts/nn_rescore_worker.py` averages the z-scored out-of-fold logits of the seeds instead
  of their ranks. One seed scores as before.

## [0.21.0] - 2026-12-21

A minor release that changes identification in multi-run experiments and the quantification
of every multi-run search. Two second-pass and rescoring features that let a precursor
identified in other runs be accepted in a run where it is absent are off by default, and the
second pass now takes each run's retention-time calibration from the first pass's confident
identifications instead of re-fitting it on the seed. Per-run counts in multi-run experiments
fall, most where a precursor is weak or absent in some runs (blank wells, dilution series,
single cells, low input); neither identification change acts on a single-run search.
Quantification gains new pattern-fit defaults and a per-cell quantification confidence
column. The configuration hash of every search changes. Each entry names the keys that restore
its previous behaviour.

### Added

- **Empirical second-pass retention-time calibration (`mbr.second_pass_empirical_rt`, default
  `true`, with `mbr.second_pass_rt_window_min_s`, `mbr.second_pass_apex_rt_prior_sigma` and
  `mbr.second_pass_apex_count_tol`) (#477).** The second pass re-calibrated each run's
  retention times on its seed anchors, with the composition correction and the widen-only local
  window, and a few false seed anchors in one retention-time slice widened that slice's window
  to 120 s. It now fits each run's `consensus_irt -> run_rt` curve (80-bin monotone binned
  median) on the first pass's confident targets (`run_psm_q <= q_anchor`, precursors seen in at
  least two runs when 200 such exist), sets the extraction half-width to
  `max(second_pass_rt_window_min_s, min(p99.5, 3.5 * p95))` of their residuals (6 s floor), and
  gives extraction a Gaussian apex prior of `max(0.5, 2.0 * sigma_mad)` with
  `extract.apex_count_tol` 3. Targets and decoys share the windows and the prior. A run with
  fewer than 200 first-pass anchors falls back to `rt-im-train`; 1/K0 calibration is unchanged.
  Measured in the PR against #476 alone (one seed): ProteoBench Astral 131,094 -> 133,622
  precursors per run, ProteoBench low input 43,159 -> 44,854, with the blank-run false
  identification rate of a dilution series unchanged. `false` restores the seed-based
  calibration; the other three keys are omitted from the canonical configuration at their
  defaults (docs/24).
- **A wider fragment tolerance for quantification only (`quant.trace_tol_scale`, opt-in) (#466).**
  The learned fragment tolerance is sized on intense calibrant peaks, and a weak fragment
  misses it in single scans and single runs. Above 1, quant reads the run's spectra once more
  and gives every trace sample extraction left at zero the nearest peak within that multiple
  of the tolerance; samples extraction matched are kept, and no identification table is
  touched. On three known-ratio sets (quant-only sweep, one seed) the replicate CV fell and
  the ratio compression rose on every set, and the species-weighted ratio error at 1.4 moved
  0.277 -> 0.282 (ProteoBench Astral), 0.275 -> 0.262 (AIF) and 0.287 -> 0.301 (Astral low
  input): worse on two of the three, so it stays off by default and is not a candidate
  default. Four narrower fill rules were measured and none was non-negative on all three
  (docs/12). 3D spectra only: refused on diaPASEF input, with the Q1
  keys of the ZT Scan analysis, with grouped runs and with `search_seed.mass_cal_loess`.
  `mumdia quant` takes the spectra as `--spectra-ms2`. 1 (the default) is absent from the
  canonical configuration (docs/12, "Trace tolerance").
- **The signal-to-noise rule of the pattern fit (`quant.trace_tol_min_snr`, opt-in) (#466).** Per
  precursor, the median over the runs of `log2(quantity / phi)` decides: below the key the
  precursor keeps the learned tolerance and its pattern fit takes a quarter of the constant
  term of the noise variance; the others take `quant.trace_tol_scale`. The wider tolerance
  compressed the ratios of weak precursors. Quant-only sweep on four known-ratio searches (one
  seed), species-weighted ratio error at 4 with `trace_tol_scale` 1.4: ProteoBench Astral
  0.277 -> 0.269, AIF 0.275 -> 0.264, Astral low input 0.287 -> 0.278; diaPASEF with the floor
  alone 0.217 -> 0.216. Needs the cross-run step of a pattern rule; 0 (the default) is off and
  absent from the canonical configuration (docs/12, "The signal-to-noise rule").
- **Two-sided Huber in the pattern fit (`quant.huber_two_sided`) (#468).** Both levels of the
  pattern fit down-weight a sample or a fragment area below the model as one above it, so a
  fragment that lost signal in one run no longer pulls that run's quantity down at full weight;
  the winsorising stays one-sided. `false` restores the previous rule and is absent from the
  canonical configuration (docs/12, "Two-sided Huber").
- **Scale-invariant profile window centering (`quant.profile_centre_scaled`, default `true`) (#470).**
  Under `quant.window_centre = profile`, candidate shifts accumulate `sqrt(pred) * inten^0.25`
  instead of raw intensity across the top six predicted fragments, preventing a single interfered
  fragment from pulling the window centre onto a neighbouring peak while staying scale-invariant
  across passes. Quant-only rerun on four public known-ratio searches (one seed, identifications
  and ratio counts unchanged): ProteoBench Astral 0.2686 -> 0.2684, AIF 0.2671 -> 0.2659,
  Astral low input 0.2785 -> 0.2776, diaPASEF 0.2181 -> 0.2180, with lower replicate CV on all
  four sets. `false` restores the unweighted sum and stays out of canonical JSON (docs/12,
  "Scale-invariant profile window centering").
- **Fixed cross-run co-elution fragment weights (`quant.pattern_coelution_weight`, default
  `true`) (#471).** Pass 1 computes a scale-free Level-1 elution summary and pools per-fragment weighted
  Pearson correlations across runs with `sqrt(area)` weights; pass 2 modulates Level-2 fragment
  weights by `0.35 + 0.65 * clamp(pc_bar, 0, 1)`, constant across runs per candidate and
  fragment. Quant-only rerun stacked on `profile_centre_scaled` (one seed, ratio counts
  unchanged): ProteoBench Astral 0.2684 -> 0.2635, AIF 0.2659 -> 0.2664 (CV 15.2% -> 15.1%),
  Astral low input 0.2776 -> 0.2754, diaPASEF 0.2180 -> 0.2117. `false` restores unit weights
  and stays out of canonical JSON (docs/12, "Cross-run co-elution fragment weights").
- **Nyquist-safe flat-top cross-run elution kernel (`quant.pattern_elution_kernel`, default
  `flat_top`) (#472).** Pass 1 exports its scale-free elution profile and area; `fit_pattern` pools
  `gbar` across runs with `sqrt(area)` weights; pass 2 symmetrises `gbar` around the window
  centre, clamps the 3-sample core (`mid-1..=mid+1`) to `1.0` to prevent discrete sampling-phase
  aliasing on narrow peaks, and integrates winsorised traces with unit-scaled
  `(g_ft + 0.05)^0.50` weights. Quant-only rerun stacked on `profile_centre_scaled` and
  `pattern_coelution_weight` (one seed, ratio counts unchanged): ProteoBench Astral
  0.2635 -> 0.2617, AIF 0.2664 -> 0.2621, Astral low input 0.2754 -> 0.2720, diaPASEF
  0.2117 -> 0.2030. `off` restores uniform trapezoid integration and stays out of canonical JSON
  (docs/12, "Flat-top cross-run elution kernel").
- **Two-sided edge-baseline subtraction (`quant.pattern_edge_baseline`, default `true`) (#473).**
  Before integrating each winsorised pass-2 fragment trace, subtracts
  `0.30 * max(0, min(row[0], row[nt-1]) - g_sym[0] * max(row))`, removing constant two-sided
  matrix background without OLS variance blowup and without clipping wide peaks. Cumulative
  quant-only rerun across all four new defaults against PR #468 (one seed, identifications and
  ratio counts unchanged): ProteoBench Astral 0.2686 -> 0.2616 (-2.6%), AIF 0.2671 -> 0.2602
  (-2.6%), Astral low input 0.2785 -> 0.2713 (-2.6%), diaPASEF 0.2181 -> 0.2032 (-6.8%).
  Setting `{"profile_centre_scaled": false, "pattern_coelution_weight": false,
  "pattern_elution_kernel": "off", "pattern_edge_baseline": false}` restores PR #468 byte for
  byte (docs/12, "Two-sided edge-baseline subtraction").
- **Per-cell quantification confidence with Bayesian MBR gating (`quant.quant_confidence`,
  default `true`) (#475).** Computes a strictly condition-blind per-cell quantification confidence
  score in `(0, 1]` (`quant_confidence` in `peptide_quant` v5, carried through
  `peptide_quant_normalised` v2, `precursors_long`, and experiment-wide `precursors.tsv` with
  per-run `quant_confidence_<run>` and condition-blind worst-half geometric mean
  `precursor_quant_confidence`). Combines 10 pure-quantification diagnostics (identification
  q-value, fragment co-elution, leave-one-out empirical-template two-sided Huber sandwich RSE,
  co-elution-weighted square-root spectral cosine, LOO elution-profile cosine, peak prominence,
  flank contamination, co-elution drop, HWHM deviation, and effective fragment count) into a
  weighted geometric mean, then applies a Bayesian first-pass/MBR power gate (`c^1.60` for
  second-pass-only cells without a first-pass identification in that run). Requires zero extra
  pass-1 export columns, zero MS1/`features.parquet` dependency, and leaves all quantities,
  q-values, and protein rollups bit-for-bit identical. Offline ProteoBench `0.19.1` trade-off
  on `precursor_quant_confidence` at 80% precursor retention (species-weighted median absolute
  log2 ratio error): AIF 0.2600 -> 0.1847 (85,109 ions), Astral 2 Th 0.2619 -> 0.2152 (118,817
  ions), diaPASEF 0.2032 -> 0.1528 (91,913 ions), Astral low-input 0.2675 -> 0.2252 (21,001
  ions). Setting `quant.quant_confidence = false` omits the column and restores v2/v3/v4 bytes
  (docs/12, "Quantification confidence").

### Changed

- **The signal-to-noise rule and two-sided Huber are the quantification defaults (#468).**
  `quant.trace_tol_min_snr` defaults to 4, `quant.huber_two_sided` to `true`, and
  `quant.trace_tol_scale` to `"auto"`: 1.4 in a `run-experiment` on 3D spectra under the rule
  and a pattern rule, 1 for a single `run`, diaPASEF input, the ZT Scan analysis, grouped runs and
  `search_seed.mass_cal_loess`, resolved before the configuration is hashed. Quantities of every
  multi-run search change; identifications, q-values and every identification table do not, and
  no precursor loses its quantity. Quant-only rerun of four public known-ratio searches (one
  seed), species-weighted ratio error: ProteoBench Astral 0.277 -> 0.269, AIF 0.275 -> 0.267,
  Astral low input 0.287 -> 0.279, diaPASEF 0.217 -> 0.218. The configuration hash of every
  search changes; `{"trace_tol_min_snr": 0, "trace_tol_scale": 1, "huber_two_sided": false}`
  restores the quantities and the hash of 0.20.1. A configuration on a fragment rule other than
  a pattern rule gets both keys off unless it sets them (docs/12, "Default quantification
  recipe").
- **Cross-run presence features and empirical second-pass spectra are off by default
  (`rescore.context_cross_run = false`, `mbr.second_pass_empirical_spectra = off`) (#476).**
  The cross-run presence features (`xr_n_other_runs`, `xr_frac_runs`) let a target identified in
  other runs of a multi-condition or dilution cohort be accepted in a run where it is absent, and
  the empirical second-pass spectra (the cross-run median of uncleaned first-pass apex traces)
  carried persistent background peaks into the second-pass library. 0.20.0 and 0.20.1 shipped
  `context_cross_run = true` although the 0.20.0 notes described it as off. Measured in the PR
  on a public 12-run dilution series with blank conditions (one seed): the false-identification
  share in the blank condition 13.3% -> 0.67% and in the pure condition 36.0% -> 1.8%. The
  other cross-run context families (cross-charge, cross-modification, local crowding) stay on.
  `{"rescore": {"context_cross_run": true}, "mbr": {"second_pass_empirical_spectra": "shrink"}}`
  restores the previous settings; under `shrink`, `quant.pattern_source` (#464) again decides
  which intensities quantification reads (docs/24).
- **What #476 and #477 change together, against 0.20.1 (fleet campaign of 196 searches, one NN
  seed, precursors per run at `run_psm_q` 1%; identifications of 0.20.1 are those of 0.20.0).**
  Median -5.1% over 119 scored searches, higher on 11. ProteoBench Astral 140,518 -> 133,338,
  ProteoBench Astral entrapment 95,772 -> 93,101, ProteoBench low input 48,563 -> 44,828,
  ProteoBench plasma 15,658 -> 15,871. The losses are largest on single cells and the smallest
  low-input groups, where the removed precursors were weak or absent in most runs. Quantification
  against 0.20.0 on the 23 known-ratio searches: the species-weighted median absolute log2 ratio
  error fell on 22 (median -0.096), and on the (run, precursor) cells both versions quantify on
  20 (median -0.022, ProteoBench Astral 0.231 -> 0.219), where the median replicate CV rose by
  about 0.9 points. Most of the error reduction over each version's own precursors is therefore
  the weak precursors that are no longer reported. Open: the campaign scored an entrapment FDP
  on one search only, so whether the removed precursors were false is measured on blank and
  pure conditions, not on entrapment; seeds.

## [0.20.1] - 2026-12-18

A patch release for quantification accuracy. After a second pass, quantification read the
empirical fragment intensities that 0.20.0 introduced for the second-pass search as the
pattern of its pattern fit, which raised the ratio error on known-ratio mixtures. It now reads
the library's predicted intensities again. Quantities of every multi-run search with the
default second pass change; identifications, q-values and every identification table are those
of 0.20.0. A single `run`, a search without a second pass and one with
`mbr.second_pass_empirical_spectra = off` quantify as in 0.20.0. The configuration hash of
every search changes; `quant.pattern_source = extracted` restores the quantities and the hash
of 0.20.0.

### Added

- **Pattern source for quantification (`quant.pattern_source`) (#464).** After a second
  pass with `mbr.second_pass_empirical_spectra = shrink` or `replace`, the fragment
  intensities quantification reads as the library pattern (the pattern fit, the `predicted`
  ranking, the fragments of the profile-centred window) are the empirical ones, so
  interference that is present in most runs enters the pattern. `predicted` reads the
  library's intensities from before that update and `blend` the geometric mean of the two;
  `extracted` is the behaviour of 0.20.0. Under `predicted` or `blend`, the second pass
  also writes `second_pass/library/lib_fragments_predicted.parquet` (the rows of
  `lib_fragments.parquet` with the library's `predicted_intensity`; manifest artifact
  `empirical_library_fragments_predicted`) and `run-experiment` passes it to every quant
  pass. `mumdia quant` takes it as `--pattern-fragments`. The second pass searches on the
  empirical library either way, so identifications do not change (docs/12, "Pattern
  source").

### Changed

- **Quantification after a second pass reads the library's predicted intensities
  (`quant.pattern_source = predicted` is the default) (#464).** The empirical fragment intensities
  that the second pass searches on since 0.20.0 also became the pattern of the pattern fit,
  and the fit can only down-weight a fragment that departs from its pattern.
  Identification tables are byte-identical to 0.20.0. Measured against 0.20.0 on four public
  known-ratio sets (same host, one seed; species-weighted median absolute log2 ratio error
  over precursors quantified in at least three runs, the same precursors in both): ProteoBench
  Astral 0.288 -> 0.277, diaPASEF 0.230 -> 0.217, Orbitrap AIF 0.286 -> 0.275, Astral low
  input 0.320 -> 0.287. The E. coli log2 ratio bias falls on all four (Astral +0.371 ->
  +0.309). Costs: the median CV rises by 0.3 to 0.7 points (Astral 15.2% -> 15.7%), and the
  median error over all precursors, which the human majority sets, does not move on the bulk
  sets (Astral 0.211 -> 0.212). Seeds are owed. A single `run`, `mbr.strategy = none`
  and `mbr.second_pass_empirical_spectra = off` quantify as before. The configuration hash
  of every search changes, because the canonical configuration now carries the key;
  `quant.pattern_source = extracted` restores the quantities and the hash of 0.20.0.
  Restoring the quantification from before 2026-11-07 takes that key as a fifth, next to
  `window_centre`, `fragment_selection`, `baseline_subtract` and `normalisation` (docs/12,
  "Default quantification recipe").

### Fixed

- **Library helper scripts no longer abort at exit (#463).** `merge_libraries.py`,
  `remap_library.py` and `import_diann_lib.py` finished their work, wrote their tables and
  then could end with SIGABRT (exit -6) while the interpreter shut down, because a Parquet
  read had started Arrow's C++ thread pools shortly before. Every Parquet read of these
  scripts and of `_lib_io.py` is now synchronous and single-threaded
  (`read_parquet_table`, `read_parquet_df`).

## [0.20.0] - 2026-12-16

Search sensitivity improves across Orbitrap, Astral, and diaPASEF runs through five
changes that are now on by default: ion-mobility prefilter columns and second-pass
calibration/gating defaults, calibrated MS1 precursor mass-error features with dynamic
fragment mass-tolerance scaling, empirical-Bayes shrinkage for second-pass fragment
intensities, multi-peak gate rescue during extraction, and label-blind local MS2 crowding
features during rescoring. Because the default rescoring feature set and pass-2 search
defaults change, identifications, q-values, and `classifier_feature_schema_id` differ from
0.19.0. Reporting gains a long-format precursor export (`--long-tsv` / `--long-parquet`,
with optional `--include-fragments`), optional `quant_fragments` moves to schema v2 with
fragment apex intensities (and the desktop viewer pin moves with it), and two standalone
protein-grouping implementations (`mumdia-prozor` and `mumdia::pout2prot`) are added
without changing the engine's current reports.

### Added

- **Ion-mobility prefilter columns and second-pass calibration/gating defaults (#450).**
  Appends eight unsigned/availability 1/K0 columns (`im_error_abs`, `im_frag_mad`,
  `ms1_im_error_abs`, `ms1_frag_im_diff`, `has_ms1_im`, `im_elution_error_abs`,
  `im_elution_sd`, `im_elution_frag_sd`) to `rescore::prefilter_columns` when
  `features.im_features` is active (unchanged on runs without 1/K0). Adds
  `mbr.second_pass_gate_min_score` (default `0.0`, disabling `extract.gate_min_score` in
  Pass 2), `mbr.second_pass_reuse_mass_cal` (default `true`, reusing Pass 1 mass
  calibration in Pass 2), and opt-in `mbr.second_pass_presence_min_fragments` (default
  `None`).

- **Calibrated MS1 precursor mass-error features and dynamic fragment mass-tolerance
  scaling (#451).** Adds `extract.emit_ms1_mass_error` and `features.ms1_mass_error`
  (both default `true`), recording calibrated monoisotopic MS1 error (`ms1_mono_ppm`) at
  apex and exposing `precursor_mass_error_ppm_abs`, `precursor_mass_error_ppm_signed`, and
  `ms1_mass_evidence_gauss` under `features.set = extended` (falling back with a warning
  on older extracted tables lacking `ms1_mono_ppm`). Adds `features.dynamic_mass_tol`
  (default `true`), scaling mass-accuracy width and evidence features using the learned
  `effective_frag_tol_ppm` from `psms_extracted.parquet.report.json`.

- **Empirical-Bayes fragment-intensity updating for Pass 2 libraries (#452).** Adds
  `mbr.second_pass_empirical_spectra` (`off | shrink | replace`, default `shrink`) and
  `mbr.second_pass_empirical_spectra_prior` (default `1.0`), updating second-pass target
  `predicted_intensity` from first-pass apex chromatograms with empirical-Bayes shrinkage
  and assigning rank-matched empirical intensities to paired decoys.

- **Multi-peak extraction gate rescue and mass-aware `ms1_rescue` (#453).** Adds
  `extract.gate_min_score_peaks` (default `3`, range `1..=64`), evaluating up to `K`
  distinct-fragment count peaks when `gate_min_score` rejects the primary apex (`1`
  disables rescue). Updates opt-in `extract.ms1_rescue` (default `false`) to use a
  mass-dependent averagine `+1 / mono` ratio band.

- **Contextual rescoring features — local MS2 crowding on by default, sibling families
  opt-in (#457).** Adds four pre-prefilter contextual feature families computed on the
  full competed pool: `rescore.context_local_crowding` (default `true`; 12 label-blind,
  identity-blind per-run MS2 scan crowding, candidate-vs-scan SNR, `±5 s` density, and
  `30 s` window/RT-bin z-score/midrank features, improving identifications across 9/9
  benchmarked suites with zero adversarial entrapment inflation), plus three opt-in
  families defaulted to `false` with documented adversarial-FDR and blank-run caveats
  (`rescore.context_cross_charge`, `rescore.context_cross_mod`, and
  `rescore.context_cross_run`).

- **The standalone `mumdia-prozor` Rust crate infers protein groups from peptide–protein pairs (#456).**
  The search engine and its reports are unchanged.

- **`mumdia::pout2prot`: the protein grouping of Pout2Prot, with and without Occam's razor,
  as a second standalone inference beside Prozor (#461).** A port of the Python package
  (compomics/pout2prot, Apache-2.0). Proteins connected by shared peptides form a group, so
  every peptide belongs to one group. Anti-Occam keeps every protein. Occam first removes
  the proteins the others make unnecessary (a strict subset of another protein, or a protein
  whose peptides the remaining ones explain), which can split a group, and lists the removed
  proteins with the groups whose peptides they match. Each group also carries Pout2Prot's
  subgroups. The search engine and its reports are unchanged and do not call it; the example
  `pout2prot` reads peptide and protein pairs and prints the groups. The port gives the
  Python package's groups and subgroups (version 1.3.0) on all 2,000 generated graphs without
  Occam's razor and on all 1,995 of them where the Python's own Occam answer does not depend
  on the hash seed (all 5 seed-dependent cases are caused by upstream omitting duplicates of
  a removed protein in step 5; fixing that makes all 2,000 match). It removes duplicates of a
  removed protein in both branches of the filter and stops the search over protein
  combinations after 2,000,000 in one group, keeping that group's undecided proteins
  (`bench/pout2prot/make_fixture.py`).

- **A long precursor report, one row per run, peptidoform and charge (#455).**
  `mumdia report --experiment-dir DIR` takes `--long-tsv` and `--long-parquet`, either on
  its own or both together, and writes `precursors_long.tsv` and `precursors_long.parquet`
  beside the existing wide `precursors.tsv`, which is unchanged. Where the wide report
  gives one column per run, this one gives one row per run, which is the shape a
  statistical package or a quality-control script reads. Each row carries the raw and
  normalised quantity at full precision, the log2 normalisation shift, the run score, the
  run-local PSM q-value, the experiment-wide precursor q-value, the integration bounds and
  apex in seconds, the fragment count and the quantification status. `--include-fragments`
  adds the fragment names, areas, apex intensities, selection flags and the rule that made
  the quantity, as aligned lists, and writes `precursors_long_fragments.*` instead; it
  needs `quant.fragment_detail` set when searching. In the TSV a list is one field with
  semicolons between its elements, and an element that is missing is left empty so that
  the lists stay aligned. A run whose normalisation or fragment table is missing keeps the
  rest of its rows and gets a warning, rather than failing the report.

### Changed

- **`quant_fragments` is v2: each fragment also carries its intensity at the precursor
  apex (#458).** The optional account of the fragments behind every quantity
  (`quant.fragment_detail`, or `quant --out-quant-fragments`) gains one nullable column,
  `apex_intensity`, the fragment's raw trace value at the sample nearest the candidate's
  reported `integration_apex_rt`. It is the fragment's height where the precursor was
  integrated, never the fragment's own maximum, so the heights of a candidate's fragments
  are comparable with each other and with the ratios a spectral library predicts. Null for
  a fragment with an empty trace or a candidate with no finite apex. Every v1 column keeps
  its meaning and its order, and the areas still reproduce `quantity` exactly, so a reader
  that selects columns by name needs no change. A reader that refuses an unknown schema
  version does need one: the viewer the desktop application installs is pinned at a commit
  that accepts v2 (`053392b`, CompOmics/visDIA#18). Nothing changes for a search that
  leaves `quant.fragment_detail` off, which is the default, and no other artifact, report
  or manifest entry changes with it.

## [0.19.0] - 2026-12-14

A finished search now keeps less by default: the results, the evidence tables and the fragment
spectrum at the apex of each scored identification, which is what a viewer shows of an
identification. `--retain all` keeps every file, as before. A SCIEX ZT Scan DIA run whose
method sweeps in coarse steps is now recognised and searched as a ZT Scan run. A script, and a
screen of the desktop application, merge an empirical spectral library into a predicted one.
Every other search gives the same identifications, q-values and quantities as in 0.18.1; what
differs in its output directory is which files remain when it ends.

### Added

- **`scripts/merge_libraries.py`: an empirical spectral library merged into a predicted one
  (#446).** For every target precursor both libraries hold, the script replaces the predicted
  fragment intensities with the empirical library's b and y fragments (charge 1 and 2,
  normalised to their maximum). It keeps the predicted retention times, the predicted 1/K0
  where the predicted library has it, and the predicted library's paired decoys, and writes a
  `library_tier` column (0 for a precursor with empirical fragments, 1 for a predicted one).
  The empirical library is one report table (`--empirical-diann`, parquet or TSV) or a pair of
  MuMDIA library tables; the predicted library is any MuMDIA library, imported or built from a
  FASTA. Options filter the empirical entries by a report's q-value, by fragment count and
  fragment m/z and by the cosine to the prediction, keep or drop the precursors only the
  empirical library has, and map the proteins to a FASTA. The desktop application offers the
  merge on the Search screen ("Spectral library + predicted library"). Targets with measured
  spectra then compete against decoys with predicted spectra, so the reported FDR of a search
  on such a library can be optimistic: on one entrapment set a merged library gave 5.2% more
  precursors at a reported 1% at a measured FDP of 1.43%, and 0.8% fewer real precursors at a
  measured 1% (docs/13_sidecars.md). The script, the start of a search on such a library
  (`run`, `run-experiment`) and the desktop screen warn of it. A script of this name was
  removed in 0.15.0; this one keeps the predicted retention times and states the FDR caveat.

- A fourth retention tier, `evidence` (#444; `output.retain`, `--retain` on `run` and
  `run-experiment`, `scripts/prune_outputs.py --tier`): `viewer` with the converted peak tables
  reduced. `<run>/spectra/spectra_ms1.parquet` is removed, and `spectra_ms2.parquet` is thinned
  in place: every scan row and scalar column stays, and the peak lists stay only for the scans
  whose retention time is, bit for bit, the `apex_rt` of a row of the run's final scored table
  at `run_psm_q` of 5% or better (targets and decoys).
  A viewer still draws chromatograms, scores and features, shows the spectrum of each
  identification's apex scan, and shows an empty spectrum for every other scan. The thinned
  table carries `mumdia.thinned = apex_scans` in its parquet footer, and the engine's readers
  of the peaks refuse it: `localise --experiment-dir`, a standalone search stage, or any reader
  of other scans needs `mumdia convert` on the input first, which writes the full tables
  again. A `quant` re-run of a scanning-quadrupole run still works, because it reads scalar
  columns only. On an 18-run scanning-quadrupole experiment `viewer` kept 182.1 GB and
  `evidence` about 28 GB (`all`: 1,079.8 GB; `results`: 1.3 GB): 7.4 GB without the MS2 peak
  tables, and one run's table, thinned with the script, went from 10.43 GB to 1.13 GB (39,227
  of 557,260 scans keep their peaks). A single run of the same acquisition, where no second
  pass applies and the first pass's evidence tables stay, went from 31 GB to an estimated
  21 GB (its MS2 table from 10.43 GB to 0.91 GB). The engine thins up to eight tables at a time
  at the end of the run; one 10.43 GB table took about 2.4 min. It is the default tier (see Changed below), and the
  kept files are byte-identical under every tier, except the thinned table and
  its report. The manifest's `retention` block lists a thinned table under `thinned` (sizes
  before and after, scans and scans kept, the full table's content hash) and a removed peak
  table under `removed` with the new class `spectra`. `prune_outputs.py --tier evidence
  --apply` thins a finished directory the same way and needs pyarrow for it.

### Changed

- **`output.retain` defaults to `evidence`** for `run` and `run-experiment`; it was `all`
  (#444, #448).
  `--retain all`, or `"output": {"retain": "all"}`, restores the previous behaviour: the
  same files and the same manifest, byte for byte.
  - *What a finished directory no longer holds by default.* `spectra_ms1.parquet` and the
    peaks of every MS2 scan that is not the apex of a scored row at `run_psm_q` of 5% or better
    (`spectra_ms2.parquet` is thinned in
    place and marked `mumdia.thinned`); `first_pass/scored_combined.parquet` and, when the
    second pass applied, the first pass's per-run evidence tables; the library copies with
    recalibrated retention times (`_deeplc`, `_multihead`, `_ft`), the tables of
    `rt_bootstrap/`, `sidecar_work/`, `peptides.parquet`, `peptidoforms.parquet` and the other
    intermediates; and, when a second pass applied, the FASTA-built
    `fragment_library_*.parquet` at the experiment root. The results, the evidence tables
    (the second pass's when one applied), the two small tables of `<run>/spectra/` and every
    `.json` and `.tsv` file stay.
  - *What needs `--retain all` on the search from now on.* A standalone search stage
    (`search-seed`, `extract`, `prescan`, `prescreen`, `localise`) and `localise
    --experiment-dir` on a finished directory: they stop at the thinned table with an error
    that names the tier (`--retain viewer` also keeps the full peak tables, and `mumdia
    convert` on the input writes them again). Reading the first pass's tables of an
    experiment. The spectrum of a non-apex scan, or any MS1 spectrum, in a viewer. A
    once-per-library fine-tune whose `_ft` table later searches read. Searching other files
    with `--lib-precursors` / `--lib-fragments` on the FASTA-built library of an experiment's
    output directory (the library cache is outside the directory and unaffected). The PIN
    export of `features.emit_pin` and the audit table of `extract.emit_candidate_audit`,
    which the tiers below `all` remove from a run's directory: a run that asks for either below `all` now warns at its start.
    Any script that reads intermediates of a finished directory. `mumdia report --experiment-dir`, a
    `quant` re-run and `mumdia mobilogram` run on a default directory as before.
  - *What does not change.* The configuration hash (the key is never part of the canonical
    configuration) and the bytes of every kept artifact, which are those of an `all` run;
    the exceptions are the thinned MS2 table and its report. The manifest gains a `retention`
    block by default, which lists every removed and thinned file with its size and content
    hash. Thinning is work at the end of every run (one pass over each run's MS2 peak table,
    up to eight at a time), so a benchmark that times whole runs should compare arms on one
    tier.
  - *Two fixes that the default made necessary.* No tier removes a file the run was given as
    input: a library that lay in the output directory under the name of a FASTA-built one
    (`fragment_library_precursors.parquet`, searched from the directory an earlier build
    wrote it into) was removed under `results`, and under `viewer` and `evidence` once a
    second pass applied. And the `--lib-*` reuse line a FASTA search logs when no library
    cache is configured now points at the cache first and says to add `--retain all` when
    the tier removes the library it names (`results`; `viewer` and `evidence` in
    `run-experiment` when the second pass applies). Under `all` the line is unchanged.
  - The desktop application passes no tier, so its searches end at `evidence`, unless the
    Settings screen sets one: `output.retain` is among the common settings there as "Files
    kept after a search", and its description starts with what each choice keeps and the
    measured sizes. The result summary reads JSON sidecars that every tier keeps. `ci/smoke.sh` runs the default in a
    single run, in an experiment and under an applied second pass, and gives `--retain all`
    to the arms that read intermediates (docs/01_overview_and_dataflow.md, "Output
    retention").

### Fixed

- **Lockfiles: `serde`, `serde_core` and `serde_derive` 1.0.229 -> 1.0.230** in
  `rust/mumdia/Cargo.lock` and `desktop/Cargo.lock`. 1.0.229 was yanked from the registry, and
  `ci/cargo_audit.sh` denies a yanked crate. Both licence lists and `sbom.cdx.json` are
  regenerated.

- The environment of the AlphaPeptDeep sidecar (`env/mumdia-peptdeep.yml`) asks for pyarrow
  23.0.1 or newer and below 26; it asked for a version below 20. The version it resolved to
  before aborted now and then when Python ended on Linux, and the new floor is a release
  without a published vulnerability of the older ones. An environment made from the earlier
  file keeps working. (#447)

- A SCIEX ZT Scan DIA run whose sweep steps 1.5 m/z or more was not recognised as one (#443). A
  method with a 9.8 m/z window sweeps 340 positions 1.964 m/z apart, and its file states each
  position as a window of one step, which by its layout is a method of 300 abutting windows of
  2 m/z: the step limit that kept such methods out kept this run out as well, so it was
  searched as 340 narrow windows with the ZT Scan analysis off. No rule on targets, offsets,
  converter or source file separates the two, so the isolation census now measures it: on the
  first five cycles of a file whose layout is a sweep's, the number of neighbouring positions
  a strong fragment peak is seen at (`q1_profile` of `mumdia peak-census`). A stepped window
  measures 1.00 to 1.31 (578 runs of 16 sets with such a layout, every one in the benchmark
  collection it can be measured on) and a sliding one 5.2 to 6.6 (22 scanning-quadrupole runs
  of three methods), with nothing in between. A coarse sweep is a ZT Scan run when it measures at least 3 steps and at least
  2 m/z wider than it states, and is read with the five-step half-width when it measures 4 to
  8.5 steps; a sweep under 1.5 m/z is one as before, unless it measures under 2 steps (a
  method of stepped windows finer than 1.5 m/z was taken for a sweep). A coarse sweep whose
  first cycles hold too few peaks to measure is read as before, except beside a measured input
  of the same sweep in one search; with its ion counts thinned, a 250 pg run of the 9.8 m/z
  method is still measured at 3% of its ions and unmeasured from 1% down. Of 2,161 mzML files
  of the benchmark collection, the four that were ZT Scan runs before are the four that are
  now, with the same half-widths; the probe takes 0.2 s a file at the median. A file whose
  spectra state offsets is read for eight cycles instead of 10,000 spectra. The Q1 calibration
  no longer refuses a sweep stepping 1.5 m/z or more (it asked for finer steps, so the first
  search of a 9.8 m/z method stopped at `q1-calibrate`); it still refuses windows that do not
  overlap. Measured on 18 runs of a 9.8 m/z method (250 pg of a three-species mix, imported
  library, one seed), against 0.18.1 reading the same files as 340 stepped windows: 36,630 ->
  40,868 precursors per run at `run_psm_q` 1% (+11.6%) and 5,928 -> 6,407 protein groups at an
  unchanged decoy share of 1.0%, for 8.7 times the CPU time (extract), a largest process of
  425 GB against 188 GB and twice the output. On the same runs with an entrapment library
  (0.329 entrapment targets per real one, one seed) the analysis reports 40,105 real
  precursors per run against 36,669, at an entrapment FDP of 0.86% against 1.19% at a
  reported 1%, for 7.0 times the CPU time (docs/37, "The measured Q1 profile").

## [0.18.1] - 2026-12-07

A SCIEX ZT Scan DIA run converted with ProteoWizard msconvert is now recognised and searched
as a ZT Scan run. Every other search, including a ZT Scan run from the SCIEX converter, gives
the same results as in 0.18.0.

### Fixed

- A SCIEX ZT Scan DIA run converted by ProteoWizard msconvert was not recognised as one.
  That converter writes every position of the quadrupole sweep as an isolation window one
  step wide (offsets of half the step), where the SCIEX converter names the target alone, so
  the search read hundreds of windows under 1 m/z, searched each precursor in one of the
  positions that transmitted it, and left the ZT Scan analysis off. The isolation census now
  reports such a file (`offset_bins`), `run` and `run-experiment` treat it as a ZT Scan run,
  and `convert` widens a written window of at most 0.6 of `convert.isolation_half_width`
  around its target as it does a bare target. A file read without the key, and a file whose
  offsets are a real window, are converted as before. The desktop application lists such a
  file with the ZT Scan files. No search of such a file has been measured yet. (#441)

## [0.18.0] - 2026-12-07

The experiment-wide `precursors.tsv` now holds the quantity of the default quantification
recipe. Two keys for diaPASEF searches are added: class offsets on the calibrated 1/K0, on by
default, and 1/K0-matched slots for the window grid, opt-in. A search without ion mobility
gives the same identifications and q-values as in 0.17.0; a diaPASEF search can differ where a
precursor class takes an offset. The project has a new logo and application icon.

### Added

- **`precursors.tsv` of an experiment carries the quantification recipe's value as
  `recipe_<run>` columns (#436).** The default recipe's quantity is `quantity_normalised` of each
  run's `peptide_quant_normalised.parquet`; until now it was in no report table, where
  `quantity_<run>` is the unnormalised pattern fit and `normalised_<run>` the cross-run
  precursor matrix. The new columns follow `normalised_<run>`, one per run, and are written
  when the cross-run normalisation ran (`quant.normalisation`, on by default); with it off the
  table keeps its previous columns. `mumdia report --experiment-dir` writes them from the
  tables the manifest names and leaves them out, with a warning, when one is missing. No other
  output changes. A reader that takes columns by position after `normalised_<run>` must
  switch to names.

- **`rt_im_train.im_class_offset`: class offsets on the calibrated 1/K0 (#418, #437; on by
  default; docs/08_rt_im_train.md section 7b).** The per-charge 1/K0 calibration is fitted on the
  confident seed anchors, and the window around it decides what the search can find, so a class
  of precursors that lies off the line by more than the window stays out of the anchors and the
  line never learns it. Singly charged peptides with a C-terminal K or R are such a class in a
  non-specific search. With the key on, the calibrated 1/K0 of such a class takes the offset
  the class shows in the seed, which applies no 1/K0 window: per charge and C-terminal residue
  (K/R or other), the decoy-corrected median of observed minus calibrated 1/K0 over the seed
  PSMs the window sizing already reads. A class keeps the line when the line already rests on
  it (`im_min_anchors_per_charge` anchors or more), when it has fewer than 20 true hits, or when
  its seed hits are mostly false; the window is sized on the residuals after the offsets.
  `cal.json` records the offsets (`im_class_offset`). Nothing changes without 1/K0. The key is
  on by default and omitted from the canonical configuration at that default;
  `rt_im_train.im_class_offset = false` restores the per-charge line alone. A tryptic search
  has its anchors in the classes that carry it, so it is left as it was. Measured on two
  tryptic diaPASEF sets with three seeds, key off against on: no class takes an offset on a
  ProteoBench HYE run (`run_windows.parquet` byte-identical), 97,100 against 96,957 precursors
  per run at `run_psm_q` 1% over the six runs, and 17,134 against 17,068 real precursors on
  the E. coli entrapment run at an entrapment FDP of 0.50% against 0.43%. Not measured on a
  public non-specific search with entrapment, which is the case it is for.

- **`extract.grid_slots`: 1/K0-matched slots for the diaPASEF window grid (#415; opt-in,
  default `all`; docs/35_diapasef.md).** The window grid of a candidate takes every isolation
  slot whose m/z range covers the precursor, whatever its 1/K0 range. A method that acquires
  one m/z range in two 1/K0 slots of different frames then gives a precursor that only one
  slot isolates an absent point at every other grid step, and it cannot reach
  `fixed_scan_window` consecutive scans. `im_window` keeps the covering slots whose 1/K0 range
  overlaps the candidate's 1/K0 window, `im_point` those that contain its calibrated 1/K0;
  both keep the nearest slots when none matches. The default `all` is the previous behaviour
  and is omitted from the canonical configuration; the key is inert without 1/K0 and on
  methods whose slots have disjoint m/z ranges. No public set with a two-slot method has
  measured it.

### Changed

- **New logo and application icon (#438).** The desktop application's icons
  (`desktop/src-tauri/icons/`: window, taskbar and installer) are the new mark, and the README
  opens with the new logo (`docs/figures/mumdia_logo.png`). No engine output changes.

- **Dependency updates (#435).** arrow and parquet 60.2.0, mzdata 0.69, anyhow, clap and
  `pin-project-lite` in the engine; the dialog plugin, sha2, zip and tauri-build in the
  desktop application; `serde_json` 1.0.157 in both, for RUSTSEC-2026-0649 and
  RUSTSEC-2026-0650. The licence notices and the SBOM are regenerated.

### Fixed

- **Desktop: visDIA shows sequence coverage for a library search opened from History (#417).** The
  viewer takes protein sequences from the FASTA a run recorded or from `--fasta`. A search on
  a spectral library records none, and "Open in visDIA" on a History entry passed none, so
  such a result showed coverage only from the Results screen, right after a search started in
  FASTA mode. The application now keeps one FASTA per results folder and passes it on every
  "Open in visDIA" of that folder: the FASTA of a search started in FASTA mode (also when a
  library was predicted from it before the search), or the one chosen with the new
  "Choose FASTA…" button on a History card, for a library the user brought. A viewer already
  running without that FASTA is started again with it. The choice lives in the application's
  own storage, not in the results folder, so it does not travel with a copied folder. No
  engine output changes. Checked with the frontend tests and with the real viewer through
  `viewer::open` on the results of a library search (restarted with a FASTA, which the
  viewer then read); the History button was not clicked in the built application.

## [0.17.0] - 2026-12-06

### Added

- **`CITATION.cff` and `scripts/pyproject.toml`.** The citation file carries the repository
  metadata with the group as its only author; person authors, ORCIDs and a DOI are left as
  marked placeholders until they are confirmed. `scripts/pyproject.toml` carries the sidecars'
  metadata and an advisory ruff configuration; it declares no dependencies (those stay under
  `env/`) and does not make the directory installable.
- **Release hygiene.** `mumdia --help` no longer calls the engine a "Rust MVP"
  (docs/23_cli_reference.md regenerated). The documentation names internal compute hosts as
  "server A" to "server G" and a developer's home directory as `C:/Users/<user>/`. The share of
  MS2 spectra above 300 peaks on the Orbitrap AIF benchmark file is corrected from 47.8% to the
  4.7% that `mumdia peak-census` measures (docs/04, 17, 18, 20; bench/README.md). No engine
  behaviour, artifact or hash changes.
- **`digest.semi_specific`: semi-specific digestion (default off; docs/05_digest_peptidoforms.md,
  "Semi-specific digestion"; #375).** A FASTA search can add every peptide that is specific at
  one terminus only, for any cleavage rule: it starts at a cleavage site (or the protein
  N-terminus, or residue 1 after an initiator Met under `digest.n_term_met_excision`) or ends at
  one (or the protein C-terminus), with `missed_cleavages` counting the sites inside the
  peptide. Decoys are made, collision-checked and paired as for specific peptides, and a semi
  peptide that starts a protein carries `protein_n_term` for the terminal-modification rules.
  The search space grows about seventeenfold: on a human FASTA (Trypsin/P, one missed cleavage,
  7-30 residues) 1.34 M -> 22.5 M target peptides, 7.0 M -> 119 M precursors with charges 2-3
  and oxidised Met, and the digest stage 1.3 -> 18.4 GB. `convert.tdf_min_points = "auto"`
  counts such a library as a large search space and chooses 2 on diaPASEF input. Refused with
  `digest.enzyme = "non_specific"`. The desktop application's Digest card has a Specificity
  choice for libraries built with the built-in predictors, and its library-size estimate counts
  semi peptides. Off, the key is left out of the canonical configuration, so every
  configuration hash, library cache key and artifact is unchanged. No identification
  benchmark yet.

- **visDIA shows the CV of the peptides you list (#374).** The desktop application pins visDIA
  at 5dbe8d7 (CompOmics/visDIA#17), whose Quant QC page has a card "CVs of your peptides": paste or type peptides,
  peptidoforms or protein accessions, and it shows, per condition, the CV of each matched
  precursor (with the number of runs that had a value), the median CV and count of the list
  next to those of every precursor, and the entries that matched no precursor as not
  identified. The CVs are the page's own (the same quantity, conditions, keys and rule as the
  "CVs within conditions" card: sample standard deviation over mean of the linear MaxLFQ, or
  per-run quant, quantities of the runs of a condition). The viewer's conditions now start
  from the ones the search was given (`experiment.conditions` of the manifest), and a run
  without a recorded input file is suggested a condition from its run name
  (env/console-visdia-requirements.txt). No engine output changes.
- **`sites.tsv` carries a quantity per site, and a library whose modforms share one retention
  time is reported (docs/36, docs/08).** With quantities in the report, each row of `sites.tsv`
  ends with `precursor` and `charge` (the precursor the site's best placement was localised on)
  and that precursor's quantity: `quantity` in a single run, `quantity_<run>` per run in an
  experiment. It is one precursor's quantity, not a site's. A run that reads an imported
  library's retention times as they are now warns when more than half of the peptides with
  several modforms carry one `predicted_irt` on all of them. Not yet measured on real data.

### Changed

- **`import_diann_lib.py` keeps every modification in the catalogue (`scripts/_unimod.py`) by
  default.** Previously only five accessions (UniMod 4, 35, 44, 48, 376) were kept unless
  `--keep-unimod` was passed, which dropped phospho (`UniMod:21`) and N-terminal acetyl
  (`UniMod:1`) precursors whenever a caller omitted the flag. `--keep-unimod` still restricts
  the import to an explicit subset, and any accession outside the kept set (uncatalogued by
  default, or excluded by `--keep-unimod`) is dropped with a warning distinguishing catalogue
  accessions from uncatalogued ones.
- **Python sidecars: bugs, crashes and memory.** No config key, artifact schema or default
  changes; scores of the `nn_torch` rescorer are byte-identical in the contract tests
  (`tests/python`), and none of this has been run on a real search yet.
  - `nn_rescore_worker.py` standardises the raw handoff's matrix in its own file instead of
    copying it into a `.feat.mm` of the same size, when the engine says nothing reads the
    matrix again (`in_place` in the `.raw.json` description; not under
    `MUMDIA_KEEP_HANDOFF`). Training gathers each minibatch into one reused buffer instead of
    allocating one per step, and scores leave the device once per scoring call. The engine
    writes the raw matrix's blocks without a second byte buffer on little-endian hosts.
  - `mh_shard_predict.py` imports DeepLC before numpy and pyarrow in `fit` and `predict`
    (the other order aborts torch's DLL initialisation on Windows), writes its predicted
    sequences as `large_string`, and `merge` writes an empty library instead of failing on
    one without a row group.
  - `ms2pip_worker.py` writes a prediction that is not a finite float32 intensity as 0
    (absent) and counts them in its log; a NaN used to pass through.
  - `peptdeep_worker.py` leaves a peptidoform with a mass delta at a terminus unpredicted,
    as it did for one on a residue, instead of stopping the whole prediction.
  - `entrapment_worker.py` stops on a non-finite feature instead of scoring it as 0.
  - `import_diann_lib.py` names, with counts, the UniMod accessions whose precursors it drops
    for being outside the kept set, and the `--keep-unimod` value that would keep them.
    `predict_decoys.py --diann-mod` accepts a negative mass, and `make_reverse_decoys.py`
    strips only a leading `DECOY_`.
  - The predictor and rescorer workers write their output to a `.tmp-<pid>` file and rename
    it, so a killed worker leaves no partial file under the name the engine reads; the
    MS2PIP, DeepLC and IM2Deep workers no longer turn the whole request into Python lists.
  - `deeplc_finetune.py` says when `--device cpu` meets a visible GPU that the prediction
    runs on the GPU, and how to get CPU values (`CUDA_VISIBLE_DEVICES=-1`).


- **Memory ceilings are on by default, and the ZT Scan cycle traces are opt-in.**
  `extract.memory_budget_gib` and `rescore.max_feature_matrix_gib` are `"auto"` when unset. The
  extraction then plans its batches inside 0.7 of the memory the process can count on, with the
  same tables byte for byte; the rescore refuses, before allocating, a feature matrix larger than
  that memory, where it used to run until the system killed it. `0` restores the previous
  behaviour of either key, and neither does anything without a memory reading. The canonical
  configuration writes the rescore key's `"auto"` as the `0.0` it wrote before, so no
  configuration hash changes. `extract.q1_traces` is no longer part of the automatic ZT Scan
  analysis: `"auto"` resolves off, because no stage reads `chromatograms_q1.parquet` (7.7 GB and
  about 3% of the wall time on a 15 min run). `true` still writes it, for drawing the traces on
  cycles; `configs/examples/ztscan.json` and the desktop preset no longer set it. A ZT Scan
  search therefore no longer writes that table and its configuration hash changes; every other
  table is the same. Open: the wall-clock cost of the automatic extraction budget on hosts where
  it binds is not measured.
- **`experiment.parallel_runs = "auto"` runs chains concurrently on Windows.** The scheduler now
  has a memory reading there (the process's peak and current working set and the free physical
  memory), so the automatic plan is sized from the first run's peak as on Linux instead of
  running one chain at a time. The peak cannot be reset on Windows, so the plan errs towards
  fewer chains. macOS still runs one chain at a time. The rows of every table do not depend on
  the number of chains. Open: exercised on one Windows host; no multi-run experiment was timed.
- **Lower memory and less repeated reading, with the same output.** The by-source split of the
  pooled scored table keeps open only the runs in progress instead of one writer per run;
  concurrent extract chains of an experiment share one loaded library; the second pass lends the
  seed's decoded MS2 spectra to that run's extract; `mumdia-io` reads `large_utf8` string columns;
  the FASTA library build (digest, peptidoforms, predict-frag) holds fewer copies of its columns
  and hashes its tables while writing them; the sub-library of the second pass reads only the
  rows it keeps; the Q1 calibration reads the library fragments and the seed PSMs once; shadow
  demotion looks fragments up in one sorted index per window; the prescreen allocates its
  RT-window lookup only when there are windows. Every value is computed by the same arithmetic in
  the same order. Open: no library build or experiment was compared by content hash against the
  previous build, and no timing was taken.


- **Configuration values that could not work are refused at load.**
  `extract.frag_tol_ppm` and `search_seed.fragment_tol_ppm` below 0.01 ppm (the fragment index
  holds one bin per tolerance width, so 2e-5 ppm asked for hundreds of GB), a
  `search_seed.frag_tol_floor_ppm` that is not positive, a negative
  `extract.gate_rt_weight`, an `extract.ms1_ppm_offset` at or below -1e6 ppm,
  `extract.apex_gaussian_sigma_scans` above 1000, `extract.retain_top_peaks` above 255 (the
  peak rank is stored in one byte), and a `peptidoforms.fixed_mods` or `variable_mods` rule
  whose residue is not one of the 20 amino acids in upper case (`c` or `X` parsed and then
  modified no peptide). `prescreen.scope_mods` and `prescreen.tags.extra_mods` entries must
  name exactly one residue letter (`:Oxidation` was a crash, `NTerm:Acetyl` was read as
  asparagine). No shipped configuration or example sets any of these.
- **`experiment_manifest.json` names the retention-time step that ran.** It recorded
  `multihead-<N>` whenever the multi-head calibration was planned, also when no run's seed
  had the anchors for it and every run read the library's own retention times; it now
  records that source, as the single-run manifest does. A base-model re-prediction that
  failed is reported to every run instead of being started again by each.

- **Top-K peak enumeration no longer returns flank steps as peaks.** `peaks::enumerate_peaks`
  took a value as a local maximum when it exceeded its left neighbour and was at least its
  right one, so every flat step on a rising flank of an integer fragment-count profile
  (`[0, 1, 1, 6, 3, 0]`) was a peak and took one of the K slots. A flat run is now one maximum,
  at its left edge, only when the profile is strictly lower on both sides; non-finite values
  are skipped. It changes the peaks of `extract.retain_top_peaks` (5 in the diaPASEF recipe,
  so the candidates `retrace.repick` chooses among), `extract.promote_top_peaks`,
  `extract.gate_support_peaks` and `retrace.q1_repick` (automatic on ZT Scan input). With all
  four at their defaults on other input, nothing changes. Not yet measured
  (docs/09_extract.md section 7).
- **diaPASEF retrace: the patched `psms_extracted` is consistent at the re-picked apex.**
  After a re-pick, `apex_im_mad` and `ms1_apex_im` were still those of the apex and the 1/K0
  extract had chosen, and the ion-mobility features compared them with the new `apex_im`; both
  are now read from the raw events at the new apex. `ms1_isom1` stayed extract's sum over the
  whole MS1 scan beside a `ms1_mono` summed in one 1/K0 band, so the M-1 ratio compared two
  different volumes; it is now summed at the apex in the band and frames the `ms1_mono` point
  reads. The columns are patched where the table has them (docs/09_extract.md section 9).
- **diaPASEF retrace: fragments without a centroid are rebuilt, and `frag_obs_mz` follows the
  raw events.** A fragment row extract left without a trace was copied as it was, so a
  fragment whose single-ion centroids `convert.tdf_min_points` 2 had dropped never got its raw
  signal back. Such a row is now summed on the grid its candidate's other rows share and keeps
  the trace when there is signal inside the RT window. `frag_obs_mz` of a rebuilt fragment row
  is the m/z of its raw events around the apex instead of extract's centroid average over the
  whole window. The rows of one candidate are rebuilt together wherever the row groups cut the
  table. The report counts both (`recovered_fragment_rows`, `raw_obs_mz_fragment_rows`). Not
  yet measured; the recovered rows add summation time to retrace.
- **diaPASEF: an interferent in another mobility band no longer drops a fragment from
  `apex_im`.** Under `extract.im_gate`, extract took each fragment's nearest peak in m/z and
  then tested its 1/K0, so a nearer peak outside the candidate's window cost the fragment its
  own peak inside it. The nearest peak is now taken among the admitted ones
  (`spectra::nearest_peak_where`). With the gate off the values are unchanged.
- **diaPASEF conversion: a slot's 1/K0 bounds are those of its own scans.**
  `window_im_lower` / `window_im_upper` read the 1/K0 of the slot's exclusive end scan, one
  scan past its last. The spectra of a diaPASEF run change by that one scan's 1/K0 in the
  lower bound; reconvert to compare bytes.


- **diaPASEF second pass: the 1/K0 window floor follows the fragments' mobility width, not the
  first-pass window (docs/12, "Second pass"; docs/35_diapasef.md section 7).** The second pass
  floored each run's 1/K0 window at its first-pass `w_im`, measured at 0.033-0.034. The
  decoy-corrected sizing and the 1.3 multiplier have since taken first-pass windows to
  0.05-0.07 on low-input runs, so the floor left the second pass little 1/K0 specificity. The
  width the second pass fits (the run-to-run alignment error) is now widened by the fragment
  half-width in quadrature, `hypot(w_im, 0.021)`, and capped at the first-pass `w_im`;
  `cal.json` records the rule and the fitted width. No key. **Not measured:** it needs the
  multi-run diaPASEF entrapment and arm T9 before a release. 3D runs are unchanged.
- **The 1/K0 calibration is fitted robustly (docs/08_rt_im_train.md section 7).** The
  per-charge CCS map was an ordinary least-squares line over seed anchors, which
  `relax_im_mass_anchors` admits up to q 0.05, and a false anchor's 1/K0 is another ion's. It
  is now iteratively reweighted with Tukey's bisquare on a MAD scale, from the least-squares
  line; with fewer than 20 anchors it is least squares as before. Deterministic. Not yet
  measured against the previous fit. 3D runs are unchanged.
- **`rt_im_train.anchor_x_filter = true` and `rescore.shadow_im_tolerance = 0.03` are now the
  engine defaults (`configs/examples/diapasef.json`; docs/35_diapasef.md section 9).** The
  x-domain filter drops absurd predicted-iRT anchors outside `[Q1 - 3 IQR, Q3 + 3 IQR]` before
  every fit (the documented precondition of the bootstrap search that `multihead_anchors = auto`
  chooses on 1/K0 data). The shadow demotion's 1/K0 term defaults to 0.03 V s cm^-2 (twice the
  retrace band half-width; `0` disables it); on 3D runs with no `apex_im` values `shadow::apex_ims`
  returns early without allocating a per-row vector. Set `anchor_x_filter = false` and
  `shadow_im_tolerance = 0.0` to restore `0.16.0` behaviour. Screened combined with the `0.17.0`
  engine changes at one seed (`s0`); paired 3-seed single-key validation (arm T6, with entrapment)
  remains open.
- **Lockfiles: update yanked `pin-project-lite` (`0.2.17` -> `0.2.19`)** in `rust/mumdia/Cargo.lock`
  and `desktop/Cargo.lock` so `ci/cargo_audit.sh --deny yanked` passes cleanly, with
  `THIRD_PARTY_LICENSES.md`, `desktop/THIRD_PARTY_LICENSES.md` and `sbom.cdx.json` regenerated.
- **A diaPASEF search with its 1/K0 evidence keys off says so.** `run` and `run-experiment`
  log a warning that names which of `extract.im_gate`, `features.im_features` and
  `retrace.enabled` are off and points to the recipe. The defaults stay off until their
  paired entrapment arm is measured (docs/35_diapasef.md section 14, T12).

- **Quantification: a blank run no longer removes the cross-run normalisation of every run.**
  The stable-set normalisation (`quant.normalisation = stable_set`, the default) chose its
  stable set among the ions quantified in every run, so one run without quantities (a blank
  well, a failed injection) left no complete ion, no stable set, and every run of the
  experiment without a shift. An ion is now complete when it is quantified in every run that
  has at least 200 quantified ions, and a pass that finds fewer than 200 stable ions keeps the
  shifts of the pass before it (the shifts report records `stable_set_kept_earlier_curves`).
  Runs that agree exactly, and two populations further apart than the kernel's cut, no longer
  divide by a zero weight, and a zero eigenvalue that rounding left negative no longer raises
  the automatic rank to its maximum. An experiment whose runs all hold 200 ions gets the
  shifts it had (the prototype comparison is unchanged). Not measured on an experiment with
  blanks.
- **Quantification: other corrections.** `quant` refuses a scored table whose `is_transferred`
  is present and not a boolean column instead of quantifying no transfer (the rule `report`
  follows). The TSV reports take the largest quantity of several quant rows of one precursor
  or protein group, where the last row won and a trailing row without a quantity reported
  none. `quant-lfq --normalize median` leaves a run without a quantified feature out of its
  target (one real run beside a blank was divided by the square root of its median) and gives
  it factor 1; a MaxLFQ component whose log-abundances exceed the range of `exp` keeps a
  finite profile; a `DECOY_` row of a table from elsewhere is no feature, and a peptidoform
  holding a `|` is refused. `peptide_quant_normalised` is v2: it keeps `candidate_id`,
  `base_peptide_id`, `first_pass_id` and `q1_quant` of the table it normalises, appended
  last. With `quant.normalisation_lfq` the manifest records the LFQ method as
  `pre_normalised` instead of `none`. A background flank sample that is not a number is not
  the background level, the fixed seconds window reads a distance on a trace that is not
  sorted, the cross-run fit reads a candidate's fragment rows once per run, and under
  `quant.q1_fragments` `quant_fragments.parquet` marks the fitted fragments, not the next one
  after a masked fragment. Quantities of tables without duplicate rows, blanks or decoys are
  unchanged; `peptide_quant_normalised.parquet` gains the four columns.
- **Shadow demotion reads every isolation window that holds a precursor.** The window of a
  precursor was the last one starting at or below its m/z, so on overlapping windows (the
  shared edge of adjacent windows, staggered and nested schemes, a scanning-quadrupole
  sweep) a lender in an overlap was found from the upper window only, and a precursor in the
  outer part of a nested pair had no window at all. A lender now lends, and a candidate
  borrows, in every window whose m/z range holds it, as extract reads the evidence. Equal
  first-pass scores at the edge of the examined region go by candidate and peak instead of
  row order, and a row whose score, m/z or apex is not a number neither lends nor is
  examined. On disjoint windows the demotion is what it was; on overlapping ones more rows
  are demoted, which changes identifications there. Not measured: it needs an entrapment
  search on an acquisition with overlapping windows before a release.
- **ZT Scan DIA: corrections to the Q1 model.** The profile fit takes the better of its two
  boundaries when the unconstrained fit leaves the non-negative orthant (an expected profile
  that ran against the observed one was fitted as nothing instead of as a floor), and its
  `1 - R^2` no longer divides two rounding errors on a flat profile. A patch with a missing
  step or an uneven sweep is fitted at its own targets instead of an evenly spaced table. A
  row without a Q1 decision reads the two `q1c_offset_*` features at their cap of 6, the
  worst value, instead of 0, the best. A trace is split at a dip measured against the next
  maximum rather than the largest further on, so the flank of a peak that precedes a taller
  one stays with it. The cycle traces carry the f32 rounding of the chromatogram axis, so a
  long gradient with fast steps (past 136 min with steps under 1.1 ms) is still collapsed,
  and a sample two scans could have written is left uncollapsed rather than given to the
  wrong step. Recorded cycle
  ids that skip a number or start above 0 no longer read past the sweep, a scan recorded
  outside it sizes no table, the evidence of a window wider than four steps is read whole,
  and a sweep whose suggested half-width rounds to 0 is refused. These change the Q1 features
  and decisions of a ZT Scan search; every other search is unaffected. Not measured: the ZT
  Scan numbers of docs/37 are from before them.
- **Prescan: terminal anchors and decoy symmetry.** A sequence tag is a difference between
  consecutive b or y ions, which span the residues between the first and the last, so a
  modification on the first or the last residue was pruned whatever the spectra held; and a
  reverse decoy keeps its C-terminal residue, so a target anchored on its first residue was
  screened on one trimer and its decoy on two. A candidate anchored on its first, last or
  last-but-one residue is now kept unscreened (`terminal_anchor_unscreened` in the report),
  and no trimer includes the last residue, which makes a decoy's trimers its target's read
  backwards. The MS2 peaks are released once the tag index is built, a spectrum without a
  retention time is in no bin, and a bin width that is not positive is refused. The exemption
  keeps more candidates (about a quarter of the single-anchor modforms of a twelve-residue
  peptide). Not measured on a modification search.
- **Prescreen, bootstrap, MS1 calibration and audit.** The tag alphabet reads a rule on I as
  one on L (a fixed modification on one of them alone gives them separate states), the bins
  stop at 10,000 m/z whatever stray peak a spectrum holds, and the survivors of both
  prediction prefilters are written with a report and the single-label guard. A bootstrap
  pass removes its widest tables and work directory also when it fails; its recalibration
  counts anchors in base peptides, collects mass deviations out to the extreme of an
  m/z-dependent offset, never takes a scan without a retention time as an apex, and is found
  again when the output directory is written with a trailing separator. The MS1 offset
  takes one anchor per candidate and ignores peaks without a positive intensity. `mumdia
  audit` reports a candidate the rescore prefilter removed as `PREFILTERED_BEFORE_RESCORE`
  instead of `FAILED_PRECURSOR_FDR`, keeps `trace_recall` at or below 1, and writes its table
  in chunks.
- **Sample sheet.** A run given as a directory with its trailing separator (`A01.d/`) has a
  file name and matches its row; two inputs that match one row are refused instead of both
  taking its name and condition; paths differ in case only where the file system does; and
  lines ending in a lone carriage return are lines.

### Fixed

- **Modification searches: decoy pairing, site localisation and its false localisation rates
  (docs/36, docs/12).** These change the output of a search with two or more variable
  modifications under the second pass, and of every `localise` run. None is measured on real
  data yet: the synthetic phosphopeptide set and the Arabidopsis set of docs/36 are to be run
  again, and the numbers of docs/36 section 7 are those of 0.16.0.
  - *Second pass, FASTA library, two or more variable modifications:* a target was paired with
    the decoy of the same rank among its peptide's modforms, but a reversed decoy enumerates
    them in the other order, so a phosphorylated target took an oxidised decoy at another
    precursor m/z and gave it its consensus retention time. Pairs are now formed within one
    modification composition (`second_pass::plan_rows`). One variable modification and imported
    libraries pair as before.
  - *`localise`, imported library:* decoys carry `DECOY_` before their sequence, did not parse
    and were dropped, so `isomer_group_q` was one over the number of target groups whatever
    the scores. They are rows now and compete with their targets.
  - *`localise`, false localisation rates:* the decoy-residue rate scaled decoy wins by
    candidate over decoy-residue positions, which counted the right position as a wrong one
    and, for two or more sites, ignored that most placements touch the decoy residue (a factor
    of 2 and of 3.6 too high in the two smallest cases). It now uses the share of wrong
    placements off and on the decoy residue, is at most 1, and the model's rate is that of the
    whole placement. The fitted temperature moves with it.
  - *`localise`, experiment level:* one temperature served every consensus peak, flattening
    those one run observed and leaving those every run observed too sharp. Under
    `experiment_temperature = "auto"` each peak is read at the experiment temperature times the
    square root of its own number of runs; a number is used as given, as before.
  - *`localise`, evidence and peaks:* fragment ions outside the m/z range the run recorded (b1,
    y1) are no longer counted as not detected; rows that differ in where another modification
    sits are separate peaks; on diaPASEF, isomers further apart in 1/K0 than
    `localise.im_half_width` are separate peaks, in a run and across runs; `max_hypotheses`
    bounds the real placements, not those on the decoy residue; with several `localise.mods`
    each has its own `isomer_group_q`; a scan without 1/K0 no longer voids a peak's apex 1/K0;
    without `digest.n_term_met_excision` the peptide after the initiator methionine is no
    protein start.
  - *Report:* a row that writes its modification as a mass (`S[+79.9663]`) was never
    `localised`; a peptide its protein holds twice was a site at the first copy only; a site
    without a probability was written as `-inf`; of two rows of one precursor the last read
    won; tabs and line breaks in text cells split rows of every report file.
- **Retention-time composition correction on imported libraries (`rt_im_train.composition_correction`,
  on by default).** The `DECOY_` marker was counted as five residues, which moved every decoy's
  window centre by five times the length coefficient relative to its target, and a peptidoform
  written with UniMod accessions had `UniMod:351` and `UniMod:354` counted as oxidised
  methionine. Both are fixed; a FASTA library, whose decoys carry no marker, is unaffected.
  Not measured.
- **A variable modification with both a `peptide_n_term` and a `protein_n_term` rule was
  emitted twice on a peptide that starts a protein,** as two rows with the same peptidoform.
  It is one row now, so such a library has fewer rows.

- **diaPASEF: extract's memory refusals no longer suggest isolation-window groups (#350).** When
  the footprint guard or an explicit `extract.memory_budget_gib` refused an extraction, the
  message suggested searching the run in isolation-window groups (`groups.window_groups`), which
  are refused on input that carries per-peak 1/K0. On such input the messages now name only the
  extract settings (`extract.windows_in_flight`, `extract.hit_budget_gib`,
  `extract.memory_budget_gib`); on input without 1/K0 the wording is unchanged.
- **A value that is not a number no longer ranks first, passes a gate or crashes a stage.**
  Under `total_cmp` a NaN sorts above every number, so a NaN score won the candidate
  competition, took the first place of a top-N and entered the positive training set, and
  `score < threshold` is false for a NaN, so it passed the extraction gates. Every descending
  ranking in compete, rescore, the seed search, extract, the feature families, prescan,
  prescreen and localise now puts a NaN last (one comparator, `stats::cmp_desc_nan_last_*`,
  which is `total_cmp` reversed for every pair of numbers), and the extraction gates pass on
  `score >= threshold` only. A PSM whose traces hold no point (every trace empty, or clipped
  to nothing by its RT window) gets the default features instead of an out-of-range slice;
  `order_consistency` checks the apex index before it reads it; the union RT axis and the
  scan grid are deduplicated by bit pattern, so a point at +0.0 is no longer lost beside one
  at -0.0; the ion-mobility elution features skip non-finite points; and the non-negative
  least-squares solve keeps its last finite solution when a pivot is NaN or infinite. Values
  computed from finite input are unchanged, bit for bit.
- **Conversion: a zero-intensity peak is no longer counted as a damaged one.** `convert`
  warned about "peaks with a non-finite m/z or intensity" for every spectrum with baseline
  zeros, because it counted every dropped peak. It now counts only what is damaged (a value
  that is not a number, a negative m/z, an m/z the stored precision cannot hold); a
  non-finite isolation window is refused by spectrum; a target widened by
  `convert.isolation_half_width` stops at m/z 0; an empty TOF interval of the native timsTOF
  reader is empty instead of TOF index 0; and the MS1 streak filter does not count a scan
  once per zero-intensity point.
- **Rescore: handoff files that no worker reads are removed.** A handoff written for a worker
  that could not be started, or refused after it was streamed, stayed in the work directory
  (several GB, more on a pooled experiment). It is now removed with the failure; a worker
  that ran and failed still leaves its input behind, and `MUMDIA_KEEP_HANDOFF` keeps
  everything, as before. Exit code 3 means "no training signal" for the neural-network worker
  only: from the mokapot worker it is a failure like any other, with the files kept. The
  prefilter stands aside when every PSM is in one cross-validation fold or its model returns
  a score that is not finite, instead of cutting on rows it never scored.
- **`mumdia pool` refuses an unfinished search and no longer writes into the filesystem
  root.** A band without its competed or chromatogram table (or missing altogether, by the
  run's `groups/plan.json`) was skipped and the rest pooled with exit code 0; it is now an
  error that names each incomplete band. `--groups-dir groups` (a bare relative name)
  resolved its default output directory to the empty path, so the pooled tables were written
  to `/`; the default is the current directory. The pooled competed table gets its
  `.schema.json` companion, as at the end of a grouped run. The rewrite temp file of a row
  group goes beside the output and is removed on every path. `pool`, `seed-pool`,
  `quant-normalise` and the cross-run LFQ refuse an output that is one of their inputs.
- **Vendor conversion: bare relative inputs, converter output that is not UTF-8, and
  concurrent write probes.** `--mzml sample.raw` (no directory part) gave the converter an
  empty output directory and disabled the stem-collision and stale-lock checks; a converter
  line that is not UTF-8 (an accented path in the system code page) ended the output drain
  and with it the conversion; and two conversions probing one directory at once could read a
  writable folder as read-only on Windows. An Agilent `.d` rewritten inside `AcqData/` now
  invalidates the cached mzML, and two inputs are compared by name the way the platform's
  filesystem compares them. On Linux, an input that shares its stem with another vendor input
  in the same directory and has upper-case letters in its path gets a new converted name, so
  it is converted once more.
- **`run` and `run-experiment` refuse a search before converting its vendor inputs** for an
  input given twice, a library, FASTA or input that does not exist, a library given by
  halves, and an interpreter the configuration requires and does not have. These were found
  after the conversion, which takes minutes per file. A configured interpreter given as a
  bare name (`python3`) is now started once to see that the system finds it. `report
  --experiment-dir` finds the files its manifest names after the experiment directory was
  moved or renamed. `mumdia convert` honours `convert.keep_converted_mzml = false`.
- **Library build: a FASTA that starts with a byte order mark keeps its first protein, and a
  header without an accession is an error.** With the mark (which Windows editors write) the
  first protein's sequence was read under no accession and dropped. Peptide, peptidoform and
  candidate ids are checked against their column's range instead of wrapping (past 2^31
  peptide rows a decoy lost the id of its target). A modification mass in brackets is one
  finite signed number (`[NaN]`, `[inf]`, `[+++15.99]` and `[+-15.99]` are refused), and a
  C-terminal group must end the peptidoform.
- **Files and caches.** A copy of a read-only source could be published once and never again
  on Windows (the copy kept the attribute, and Windows refuses to replace or delete such a
  file); the temporary names of the engine's caches and write probes carry a per-process
  counter, because the clock alone does not separate two calls on Windows; the early
  removals of `output.retain` survive a second look at the retention plan, carry the content
  hash the manifest recorded, and a failed run's removals are not reported by the next run
  into the same directory in one process; a string column read through its dictionary
  tolerates a null or out-of-range key; and the fragment mass calibration grid is used only
  when both arrays are complete, finite and ascending.

### Security

- **The diaPASEF reader's zstd advisories (RUSTSEC-2026-0391, -0395 to -0406) are fixed by
  patching the vendored timsrust instead of being ignored (#329).** timsrust 0.4.2 required
  `zstd` 0.13, and the engine linked `zstd` 0.13.3 / `zstd-safe` 7.3.0 for it beside the
  fixed 0.14.3 / 8.2.0 that parquet uses. timsrust 0.6.8 is no way out: its `timsrust-tdf`
  still requires `zstd` ^0.13, and its `filemanager` requires a `rusqlite` whose SQLite
  carries RUSTSEC-2026-0459. The vendored copy's manifest now asks for `zstd` 0.14.3, so the
  graph holds one `zstd`; the reader calls only `zstd::decode_all`, whose signature 0.14
  keeps, and its Rust sources are unmodified. Both versions linked the same `zstd-sys`, so
  the same C library decodes the frames: `mumdia convert` writes byte-identical files from a
  timsTOF Pro and a timsTOF Ultra 2 diaPASEF run (the reports differ only in `elapsed_ms`).
  `ci/cargo_audit.sh` drops the thirteen
  ignores; `RUSTSEC-2026-0595` (parquet) is still ignored.

## [0.16.0] - 2026-11-30

### Added

- **`search_seed.rt_prior`: a retention-time prior on the seed's ranking (default `auto`:
  `soft` on diaPASEF, `off` otherwise; docs/07_search_seed.md, "Retention-time prior").** The seed ranks candidates by
  hyperscore alone, so on a hard run (immunopeptidomics, single cells, 200 pg) a few random
  matches decide whether any target reaches seed q 1%, and the mass, 1/K0 and RT calibrations
  starve together. With the key set, a robust LOESS of observed RT on the library's iRT is
  fitted over the best-scoring rows (labels unseen), then refitted on the confident targets;
  `soft` lowers each PSM's score by its distance from that curve in robust units of the decoy
  scores, `filter` takes PSMs beyond `rt_prior_k` median residuals out of the q pool. Up to
  three refits run on the targets at q 2%, and the fit with the most targets at q 1, 2 and 5%
  together is written; there is no fallback to the plain ranking, whose counts the report keeps
  beside the fit's. The prior stands down with a warning on a native or placeholder iRT or a
  degenerate fit; a grouped run is refused.
  Every reader of the seed's q, including the tolerance retry's decision, sees the result; the
  seed report's `rt_prior` block records each fit and how many of the plain ranking's
  confident targets were demoted. In an offline simulation on existing seed tables (seed q,
  not identifications) `soft` raised the targets at seed q 1% by 18-156% across eight
  diaPASEF sets and by 4.7% on an E. coli entrapment run, at an entrapment share of 0.80% ->
  0.84%, and `filter` was never below the plain ranking on nine sets without 1/K0; through the
  engine, `soft` took the seed of an HLA-I run with no confident target to 436 at seed q 1%.
  `auto` is resolved by `run` and `run-experiment` before the configuration is hashed: `soft`
  when every input is a diaPASEF `.d` and the run is not grouped, `off` otherwise; an explicit
  `off` is kept, and a standalone `search-seed` reads `auto` as `off`. Measured end to end on
  top of the rest of the diaPASEF default, precursors per run at `run_psm_q` 1%, `off` ->
  `soft`: 200 pg +7.1%, 250 pg timsTOF Ultra +3.9%, 1 ng +3.2% (three NN seeds each),
  ProteoBench diaPASEF HYE +2.1% (two seeds), 13 single cells +2.6% (one seed), the decoy
  fraction unchanged at 0.98-1.00%, 0 identifications in the blanks, the largest process lower
  or equal on every set; the foreign-species share 0.73% -> 0.76% on a pure-human 250 pg set and
  0.21% -> 0.25% at 200 pg. A 5-minute Astral run without 1/K0 measured -0.1% (one seed),
  which is why the default is diaPASEF-only. On a library whose iRT is the native model's or
  the placeholder of a deferred DeepLC pass (a FASTA search under
  `predict_frag.defer_deeplc_to_multihead`), the seed predicts DeepLC's iRT for the
  peptidoforms of its own rows (tens of thousands per run, targets and decoys alike) and the
  prior reads those; the library is not changed and the deferral stays. Without a DeepLC
  interpreter an explicit prior is an error and the default stands down with a warning; the
  seed report's `irt_source` says which ran. E. coli entrapment (FASTA library, three NN seeds, DeepLC base-model iRT in place of the deferred placeholder): 16,335 -> 16,936 real precursors (+3.7%) at an FDP of 0.37-0.40% -> 0.41-0.49% at a reported 1%, decoy fraction 0.99% in both; about 2.5% of the added precursors are false by that estimate. Off, and on
  every search without 1/K0, every artifact and the configuration hash are unchanged.
- **`extract.memory_budget_gib` and `extract.hit_budget_gib`: extract's memory bounded by a
  budget, with every table the same file (docs/09, "Memory budget" and "Bounded hit memory";
  supersedes the draft #385).** The streamed extraction probed a batch of `windows_in_flight`
  windows as one set of tasks, and the stores of the later candidate sub-ranges waited for the
  earlier ones, so it held about the whole batch: memory grew with the windows in flight times
  their candidates times the peaks inside each candidate's RT window, which single-ion
  centroids and seeds without anchors multiplied on diaPASEF. `hit_budget_gib` cuts a batch
  estimated past it into pieces of its sub-ranges, probed in waves that fit; a piece flushes
  full batches of candidates only, so the flush calls, and with them every table, are those of
  the uncut batch. `memory_budget_gib` bounds the whole stage: once the library, the spectra
  and the RT windows are loaded their bytes are known, and the rest of the budget becomes the
  hit budget, read against twice the estimated matches until a batch has measured the ratio.
  The footprint estimate missed exactly those two terms: on the 0.16.0 sweep's process-tree
  traces the measured peak was 1.4-2.9 times the estimate, the loaded bytes were 6-91 GiB per
  extraction (91 GiB for a 379-million-candidate HLA library) and the largest batch
  collected 1.67-2.07 times the estimated matches on three diaPASEF experiments. The guard now
  logs and compares the corrected estimate (loaded bytes plus twice the matches). `"auto"` is
  0.7 of the memory the process can count on (cgroup aware), and a budget, explicit or not, is
  shared among the run-experiment chains and `groups.parallel` bands in flight. Both keys are
  off by default and outside the canonical configuration; under a budget every batch logs its
  estimated and collected matches and the process's resident memory (`extract: batch probed`). Open:
  `parallel_runs = "auto"` still sizes the chains from a measured step, not from extract's
  estimate.

- **`convert.tdf_min_points = "auto"`: the diaPASEF centroid floor chosen from the MS2 load
  (#397, the default, see "Changed"; docs/35_diapasef.md, "Automatic centroid floor").** `run` and `run-experiment`
  decode 256 MS2 frames of each diaPASEF run before the configuration is hashed and keep single
  ion events (1) when the median share of MS2 intensity in them is at least 0.5, and drop them
  (2) below it, and choose 2 whatever the load for a library of more than 100 M precursors or a
  non-specific FASTA digest (immunopeptidomics, where single ion events cost the seed its
  anchors); one value for every run of an experiment, logged with the measure and recorded
  in the manifest (`tdf_min_points_auto`) and, as the resolved value, in the config hash and the
  spectra reports. Measured on two runs per set: 0.72-0.89 on 200 pg, 1 ng, 250 pg and three
  single-cell plates, 0.15-0.41 on ProteoBench HYE, 50 ng Ultra 2, the E. coli entrapment run,
  60-min A549/K562 and HLA-I runs on an Ultra and a timsTOF SCP (A375); 0.55-0.64 on HLA-I of
  HeLa (timsTOF SCP), which the 309 M-precursor library sends to 2. `mumdia peak-census` reports the load of a `.d`.
  Integer values are unchanged, and a search that resolves to 1 is the search of 1, config hash
  included.
- **`rt_im_train.fallback_windows`: bounded windows for a run whose seed found no anchors
  (#383, #393, docs/08 section 4i, docs/17 "Seed: no confident targets").** `unbounded` keeps every
  artifact byte for byte as before the key; the default is `auto` (see "Changed"). `library`
  gives a run with fewer than two RT
  anchors the library's iRT range (1st-99th percentile) mapped linearly onto the seed's
  observed RT range, with a half-width of `fallback_rt_gradient_fraction` (0.25) of that span
  (`calibration_status` `fallback_library`, `cal.json` `rt_fallback`), and a run with 1/K0 but
  no ion-mobility calibration the library's `predicted_im` plus or minus `fallback_im_window`
  (0.07; `im_method` `library_uncalibrated`). `refuse` fails a run with fewer than two RT
  anchors at `rt-im-train` instead of extracting it over the whole gradient. The cause on the
  0.15.0 sweep's single-cell diaPASEF failures: the seed's `(decoys + 1) / targets` needs 100
  targets above the first decoy for one anchor at 1%, and on plates with about half the
  peptides per cell of those that worked most cells had 0 anchors (the rest 100-450), so they
  had no 1/K0 calibration and, below two anchors, no RT window.
- **`extract.gate_support_peaks`: the support gate judges a candidate's K best peaks, not only
  its selected apex (#390, #393, docs/09 section 5, docs/35 section 16).** The support gate
  (`extract.gate_support_min`) is read at the apex extract chose, before `retrace.repick` moves
  it, and on ProteoBench diaPASEF HYE most of the precursors it rejected that an independent
  search on the same library identified sat at another apex, with that apex among extract's
  five best peaks. With K > 1 a candidate that fails at its selected apex is judged again at the
  apexes of its K best distinct-fragment count peaks, each of which must pass `gate_min_score`
  too, and is kept with its apex moved to the passing peak of highest support. The default, 1,
  is the selected apex alone and leaves every artifact and the config hash unchanged; any K
  keeps every row the gate kept before bit for bit and only adds rows. Stays opt-in: on top of
  the second pass without the support gate, K = 5 measured -0.6% to +1.6% precursors per run
  on six diaPASEF sets (three NN seeds on four) and 16,580 real entrapment precursors at an FDP
  of 0.48%, against 16,333 at 0.45% without it (docs/35 section 11, "The diaPASEF default").
- **`mbr.second_pass_gate_support_min`: the extract support gate of the second pass alone
  (#389, #393, docs/12 "Second pass", docs/35 section 16).** A value set is the second pass's support gate
  on every run (0 = none). Unset, it is 0 when a run of the experiment carries per-peak 1/K0
  (part of the diaPASEF default, see "Changed") and `extract.gate_support_min` otherwise, so a
  search without 1/K0 keeps every artifact and its config hash. The gate's default (0.845 on
  spectra that carry 1/K0) bounds the first pass's memory on a full library, but the second
  pass searches the small empirical library, and there the gate rejected precursors whose apex
  sat within 5 s of the first pass's in 97-98% of cases. First measured as standalone `run`
  searches of each set's empirical library, one NN seed, precursors per run at `run_psm_q` 1%,
  gate on against off: 200 pg HeLa 5,405 against 7,309 (+35%), 250 pg HYE 5-min Ultra 8,592
  against 10,039 (+17%), ProteoBench diaPASEF HYE 91,921 against 96,504 (+5.0%), other-species
  share at 200 pg 3.35% against 3.11%; through `run-experiment` see "Changed".

### Changed

- **The shipped environments pin DeepLC 4.5.1 (was 4.5.0; `env/console-requirements.txt`,
  `env/docker-deeplc.yml`, `env/mumdia-deeplc.yml`, so the desktop offers the update).** 4.5.1
  runs the CPU forward pass as parallel batches of 64, one torch thread each, so its predictions
  no longer depend on the thread count. Measured through the engine on one host at 32 threads:
  the multi-head calibration plus whole-library re-prediction 5:02 -> 3:38 on the ProteoBench
  diaPASEF library (14.7 M rows) and 11:35 -> 8:46 on 21 M rows of an HLA-I library, the plain
  library prediction 1:13 -> 0:57 for 1 M peptidoforms, a projection-cache hit unchanged; an
  E. coli diaPASEF entrapment search 5:18 -> 4:41 end to end, 16,051 -> 16,080 real precursors at
  a combined entrapment FDP of 1.10% -> 1.01% (one NN seed). The 80 heads selected are the same;
  library retention times move by a median 0.17 s (99th percentile 1.7 s, at most 31 s), which
  is the spread 4.5.0 already had between 8 and 32 threads (0.16 s, 1.8 s, 20 s) and which 4.5.1
  removes. The difference comes from refitting the 80-head ridge on reference predictions that
  differ in their last bits, not from the predictions themselves. 4.5.1's straight-line
  calibration for small references is not used (see Fixed). `MIN_DEEPLC_VERSION` stays 4.5.0.
- **The diaPASEF default: single-ion centroids, library windows for a run without anchors, no
  support gate in the second pass, no MS1 noise filter and a 10 ppm MS1 tolerance (#393, docs/35
  section 11, "The diaPASEF default").** Five settings change together, each only on spectra
  that carry per-peak 1/K0: `convert.tdf_min_points` `"auto"` and `rt_im_train.fallback_windows`
  `auto` (both below), `mbr.second_pass_gate_support_min` unset is 0 (see "Added"),
  `convert.tdf_ms1_denoise` false and `extract.prec_tol_ppm` unset is 10 ppm (both below). A
  search without 1/K0 keeps every artifact, report and config hash. Fleet, precursors per run
  at `run_psm_q` 1%, mean of three NN seeds (one seed where marked), 0.15.1 / the first two
  settings / with the second pass ungated / this default: 200 pg HeLa on a timsTOF Pro 1,847 /
  5,418 / 7,262 / 8,680, 1 ng HeLa/E. coli Pro 2 7,154 / 16,278 / 20,513 / 23,512, 250 pg HYE
  5-min Ultra 4,775 / 8,828 / 10,111 / 10,744, ProteoBench diaPASEF HYE 90,702 / 91,826 / 96,356
  / 98,306, 50 ng 5-min Ultra 2 (one seed) 43,301 / 43,533 / 45,575 / 45,384, 13 HeLa single
  cells (one seed) 3,194 / 6,783 / 7,902 / 8,560; E. coli Ultra 2 entrapment 16,139 real
  precursors at an FDP of 0.41% (0.15.1), 16,333 at 0.45% and 16,415 at 0.41% (this default).
  Blanks 0 identifications in every arm, decoy fraction 0.98-0.99%, foreign-species share at
  200 pg / 1 ng 0.49 / 0.37% (0.15.1) and 0.19 / 0.14% (this default). Largest process at 200
  pg / 250 pg / ProteoBench / 50 ng: 9 / 14 / 35 / 37 GB (0.15.1) against 13 / 24 / 85 / 65 GB;
  wall about x1.35 that of the first two settings (host-adjusted, about x1.2 of it fleet-load
  drift). Open: the entrapment set is one run, so it cannot test the second-pass change; bulk
  memory is about 2.4x that of 0.15.1, mostly from `tdf_min_points` 1 (+1.2% precursors on
  ProteoBench HYE); single-cell plates whose cells have no seed anchors stay slow and heavy:
  on this default, one NN seed, 52 cells 2,112 precursors per run in 8.4 h at a 158 GB
  process-tree peak (proportional set size; 74 min at 53 GB with 0.15.1's reader and the
  fallback windows) and 71 cells 3,043 (2,545 with the first two settings) in 9.3 h at 294 GB;
  a second bulk
  entrapment acquisition is owed. Quantification (three NN seeds, an older diaPASEF quant recipe
  with `cross_run` fragment selection in every arm): on the precursors every arm identified,
  ratio accuracy and CV are unchanged or slightly better than 0.15.1 on every set, but the
  added low-abundance identifications quantify worse, so accuracy over each arm's own
  identifications falls (ProteoBench HYE species-weighted median |eps| 0.196 -> 0.208, CV
  0.085 -> 0.097; 250 pg raw quantity 0.472 -> 0.639, E. coli log2 A/B -1.19 -> about -0.85
  against an expected -2; 200 pg precursor CV 0.10 -> 0.20, 0.10 on the shared precursors).
  The identification gain holds on the FDR checks; gating the quantities of weak
  identifications is open work.
- **diaPASEF: `convert.tdf_ms1_denoise` defaults to false (#393, docs/35 section 16, "MS1
  noise").**
  The native reader keeps every MS1 point again. Measured only with the 10 ppm tolerance below,
  as part of the diaPASEF default. `true` restores 0.15.1's filtered MS1; the key is read only
  by the native diaPASEF reader and is left out of the canonical configuration when false.
- **diaPASEF: `extract.prec_tol_ppm` unset is 10 ppm on spectra that carry per-peak 1/K0, 3 ppm
  otherwise (#393, docs/09 section 11, docs/35 section 11).** The key now accepts `"auto"` or `null`
  (the default) as well as a number, and an explicit number applies to every run. `run` and
  `run-experiment` resolve it to 10 before hashing when every input is a diaPASEF `.d`, so the
  manifest records it; a standalone `extract` resolves it from the reader `convert` recorded
  and writes it into its report on 1/K0 spectra. Unset is written as 3 in the canonical
  configuration, so the config hash and every artifact of a search without 1/K0 are unchanged.
- **Extract probes half its default windows in flight on a run whose RT windows are the
  library fallback (#391, #393, docs/09 "The footprint guard", docs/08 section 4i).** A run without
  anchors under `rt_im_train.fallback_windows = library` has RT windows of half the gradient,
  and extract holds the fragment-peak matches of a whole batch of isolation window groups at
  once; unset, `extract.windows_in_flight` is now halved there (4 to 2 on diaPASEF). The
  batch only bounds memory: `psms_extracted`, the chromatograms and every later table are
  the same bytes, and a calibrated run, an explicit `windows_in_flight` and a standalone
  `mumdia extract` (which reads `run_windows.parquet` and does not see the flag) are
  unchanged. Measured on four cells of a single-cell HeLa diaPASEF plate (two on the library
  fallback, two on the fixed 120 s window; `run-experiment`, 48 threads, one host): the
  fallback cells' extract matched 15.6-15.8 billion fragment peaks against 5.8-5.9 billion,
  their largest batch 6.6-6.7 billion at 4 in flight and 3.4 billion at 2, and the
  experiment's peak (one process, which is also the process-tree peak) fell from 126.0 to
  74.4 GiB, with those extracts at 161-162 s against 162-172 s and the experiment at 24:43
  against 24:12. All 75 output tables and 59 recorded content hashes are identical. These
  cells found no identification (no training signal), so the second pass did not run. On whole
  plates the halving alone does not bound the peak, which sits in the pooled rescore (see the
  prefilter under "Fixed").
- **diaPASEF: `convert.tdf_min_points` defaults to `"auto"`, with `extract.gate_support_min` kept
  at 0.845 on spectra that carry 1/K0 in the first pass (#388, #393, #397, docs/35 sections 2, 11
  "Low input" and 16).** The native Bruker reader keeps single-ion centroids again (1) on
  low-load runs and drops them (2) on high-load runs and in a search space of more than 100 M
  library precursors or a non-specific digest; the support gate stays on. `"auto"` against 1
  everywhere, fleet, precursors per run at `run_psm_q` 1%: the sets that resolve to 1 (200 pg,
  1 ng, 250 pg, 13 single cells) are the same search; means of three NN seeds, ProteoBench diaPASEF HYE
  98,462 against 95,167 (-3.3%, process-tree peak 78 against 52 GB), 50 ng 5-min Ultra 2 45,597
  against 44,936 (-1.4%, 238 against 187 GB), E. coli Ultra 2 entrapment 16,303 against 16,335
  real precursors at an FDP of 0.39-0.41% against 0.37-0.40%. On a synthetic
  HLA-I pool with a 379 M-precursor library, 1 cut one run's confident seed anchors from 203 to
  0 and was stopped at 407 GB; 0.13.0 (2) found 1,368 peptides per run at 195 GB. Under `"auto"`
  (2) that run still has 0 anchors at the seed's 1% cut: one extra high-scoring decoy moves its q
  floor from 0.0099 to 0.0139 (#398); end to end it is not yet measured. 1 and 2, each on every run: fleet, 0.15.1
  engine with configuration patches, precursors per run at `run_psm_q` 1%, mean of three NN
  seeds (spread at most 1%), process-tree peak, 0.15.1 (2) against 1 against 0.15.0 (1, gate
  off as well): 200 pg HeLa on a timsTOF Pro 1,847 / 5,418 / 7,744 (11 / 10 / 10 GB),
  250 pg HYE 5-min Ultra 4,775 / 8,828 / 10,146 (12 / 19 / 87 GB), 1 ng HeLa/E. coli Pro 2
  7,154 / 16,279 / 21,128 (12 / 18 / 70 GB), ProteoBench diaPASEF HYE 90,702 / 91,826 / 96,966
  (36 / 66 / 107 GB); E. coli Ultra 2 entrapment 16,139 / 16,333 / 16,553 real precursors at
  an FDP of 0.41-0.42% / 0.43-0.47% / 0.42-0.44% (38 GB each). Wall within about 1.0-1.3x of
  0.15.1 on the low-input sets. The gate, not the reader, carried the memory growth of 0.15.0;
  `extract.gate_support_min: 0` remains the low-input opt-in and `convert.tdf_min_points: 2`
  restores 0.15.1. No low-input set has an entrapment null yet. A search without 1/K0 is
  unaffected, and a configuration that does not set the key keeps its config hash when the search
  resolves to 1.
- **`rt_im_train.fallback_windows` defaults to `auto`: `library` on spectra that carry per-peak
  1/K0, `unbounded` otherwise (#388, #393, docs/08 section 4i).** A diaPASEF run whose seed leaves it
  without an RT or 1/K0 calibration is searched in the library's windows instead of over the
  whole gradient. Whole single-cell HeLa diaPASEF plates on the 0.15.1 defaults, one NN seed,
  precursors per run at `run_psm_q` 1% / process-tree peak / wall, `unbounded` against
  `library`: 52 cells 1,282 / 193 GB / 203 min against 1,352 / 48 GB / 74 min, 71 cells 1,454 /
  182 GB / 234 min against 1,453 / 44 GB / 88 min, 13 cells 3,194 / 10 GB against 3,219 / 10
  GB. `cal.json` `rt_fallback.fallback_windows` records the setting that resolved to the
  library window. A run without 1/K0 is byte-identical, and the key stays out of the canonical
  configuration at `auto`; the explicit `unbounded`, `library` and `refuse` behave as before.
- **Quant decodes only the chromatogram rows it keeps; the library cache hashes while it copies;
  a loaded library no longer holds `peptidoform_id`.** Every artifact, report value and the
  library cache contents are byte for byte as before. Quant read `candidate_id` together with
  every trace column, so a row group holding one accepted candidate decoded all of its traces;
  it now reads `candidate_id` first and the traces through a row selection over the offset
  index, which skips the pages without a kept row (both chromatogram layouts; the v2 axis rule
  holds, since a candidate is kept or dropped whole). Per fragment, the flank quantile is a
  selection rather than a sort, the interference envelope works in place, the bounded-peak
  window is found by binary search on a sorted axis and the cross-run export finds the apex
  sample once. Standalone quant of the E. coli Ultra 2 diaPASEF run (3.6 GB v2 chromatograms,
  118,652 of 9,525,828 rows kept), 32 threads, three runs each, one host: 16.7-17.1 s against
  2.1-2.5 s wall, largest process 367-410 MB against 306-323 MB; a 3D AIF run's second-pass
  table (50,540 rows) is too small to show a difference. A `--out-peak-bounds` quant keeps every
  candidate and is unchanged (about 20 s). The library cache hashed each stored or restored
  file by reading the copy back; it now hashes during the copy: store of a 1.7 GB native human
  library 2.5 s against 1.6 s, restore 1.32 s against 1.22-1.24 s, both from the page cache.
  `peptidoform_id` was decoded and kept for the whole run though no stage reads it from the
  loaded library (sub-library and the second pass read the file); it is still checked
  (present, u32, no NULL) without being held. On the 203 M-precursor HLA immuno library the
  loaded precursor columns are 9.90 GiB against 9.14 GiB, and the largest process of a
  `search-seed` 58.4-58.8 GiB against 57.6-57.7 GiB (two runs each).
- **`features` does less repeated work per chunk and per PSM, with a byte-identical features
  table.** The chromatogram loaders read `frag_name` through its parquet dictionary and rebuild a
  v2 trace's zero margins straight into the chunk store instead of through a second copy; the
  `psms_extracted` string columns are read interned; the interference family's remove_ifs prune
  takes both leave-one-out means from the values its rounds already computed; the f32 narrowing
  of a chunk's columns runs on the pool; and a few families drop repeated vectors. Every value,
  its order and its f64/f32 conversion point are unchanged: `features.parquet`, the competed and
  scored tables, the quantities and the three report TSVs have the same SHA-256 on a 15-min
  Astral run and a 15-min Ultra 2 diaPASEF run, and every table of the 3D smoke is the same.
  The wall time does not measurably change: interleaved arms on one shared host, median of
  three, 16 / 32 threads, Astral 4.2 / 3.9 s against 4.9 / 4.1 s, diaPASEF 20.3 / 15.1 s
  against 19.0 / 16.1 s, process CPU and peak unchanged (diaPASEF 292 s, 4.8-5.0 GiB).
- **The DeepLC multi-head step's parent process holds less (#404, `scripts/deeplc_finetune.py`,
  `scripts/_deeplc_common.py`).** The unique sequence set is one hash pass over the library
  column rather than a per-chunk pass that, on a library sorted by m/z, found nearly every row
  unique and held two more copies of the column; that step was the worker's memory peak. The
  final rewrite streams the library one row group at a time instead of reading the whole table,
  each row's position in the unique set is kept as int32 in place of the row sequences, and the
  seed PSMs and, on a sharded projection-cache miss, the parent's base model are released before
  the prediction. The written library is byte-identical (SHA-256) in every configuration
  measured. One host, `--multihead 80`, 8 processes of 8 threads, parent peak before against
  after: 10.9M-row library 2.60-2.65 against 1.95 GiB (projection-cache miss) and 2.63-2.65
  against 1.88 GiB (no cache); 4.87M rows 1.70-1.71 against 1.41 GiB. The process-tree peak,
  set by the prediction processes, moved from 9.5-9.8 to 9.1 GiB and from 8.6-9.0 to 8.4 GiB,
  and the wall time was unchanged within the host's run-to-run spread.
- **Extract builds one task-local fragment index per candidate range and leaves out what the
  default does not read (#400, docs/06 "Task-local indexes", docs/09 section 2).** Isolation
  windows that select the same candidate range (two mobility slots per m/z range on the HLA-I
  Pepyrus diaPASEF method) now share one index instead of building and holding one each; under
  the default `extract.peak_claim = none` the index carries no predicted intensities (10 instead
  of 14 bytes a posting) and a probing task pushes each match directly instead of collecting a
  peak's claimants first; a grid row that retrace rebuilds is written as zeros without reading
  its centroid values first; and the hits are grouped by rotating each permutation cycle once.
  Every output is the same bytes: on an E. coli diaPASEF run (each change alone and all four), a
  single-cell HeLa diaPASEF run and the first 15,000 frames of an HLA-I Pepyrus run (searched
  against the E. coli library, for its window layout), every
  parquet and TSV of `mumdia run` was identical, and the JSON reports differed only in timings;
  the 3D smoke wrote 2,129 identical binary artifacts. On the HLA layout the indexes built halved
  (1,088 tasks, 544 builds, 26.3 M postings indexed against 52.6 M). The memory and wall effect
  is below what one run resolves: the largest task index is 1-7 MB on these sets (2.2 to 1.8 MB
  without intensities on E. coli), and end-to-end runs on one host took 442-510 s at a 13.9-14.2
  GiB process-tree peak in every arm. On the full 379 M-precursor HLA-I library, whose largest
  task index was 83 MB beside a hit store of up to 5.6 billion matches, the saving is bounded by
  the indexes in flight, a few GB of a peak near 195 GB; it is not measured there.
- **Extract holds at most a pool width of probed sub-ranges ahead of the merge, and the
  automatic run concurrency sizes plates on a chain that retraces when room is tight (#399).**
  Extract probes each batch of isolation windows as tasks over a grid of candidate sub-ranges and
  merges their hit stores in sub-range order, and a finished store waits until every sub-range
  below it has merged. Every task of a batch started at once, so on single-cell diaPASEF the whole
  batch's stores were held together. A task now starts only once its sub-range (or, under
  `extract.memory_budget_gib`, its piece of one, within its wave) is fewer than the pool's thread
  count past the lowest one not yet merged; the tasks, the shared indexes, the merge order and the
  flushes are unchanged. Extract logs the largest hand-off backlog of the run (per batch at debug)
  and, on spectra that carry 1/K0, records it and the largest store in its reports
  (`stats.hit_backlog`); a 3D report keeps its keys. Separately, under `parallel_runs =
  "auto"` with `retrace.enabled`, when the plan sized on the RT bootstrap search (which does not
  retrace) would not fit chains of twice that search's peak, one whole chain runs alone and the
  smaller of the two plans is kept. Eight cells of a HeLa diaPASEF plate, 32 threads, one host,
  run in a 240 GB memory cgroup one arm after the other, process-tree PSS peak / wall: 151.0 GB /
  97.2 min before, 96.2 GB / 89.2 min after, and 89.9 GB / 89.0 min with every other change
  of this release's performance work (largest backlog of one extract 119, 56 and 43 GiB). Every
  per-run parquet and experiment TSV (201 files) and every parquet and TSV of the 3D smoke are
  byte-identical, and a 3D report gains no key.

- **diaPASEF: the 1/K0 anchors and the fragment mass calibrants follow the relaxed anchor cut
  (`rt_im_train.relax_im_mass_anchors`, default on; docs/08 section 4j, docs/35 section 4).**
  The seed's q is `(decoys + 1) / targets`, so one extra high-scoring decoy can move a hard
  run's q floor past 1% and leave it with no target at the seed's cut. The retention-time
  anchors already relaxed through `anchor_q_ladder`, but the ion-mobility anchors and the
  seed's mass calibrants stayed at `search_seed.fdr_seed`: on run 2 of an HLA-I diaPASEF
  experiment with a 379 M-precursor library, one decoy more than an older engine found took
  the targets at seed q 1% from 203 to 0 (204 at 2%), so the run kept no 1/K0 calibration and
  a mass calibration of 0 ppm at the 20 ppm search tolerance (the older engine had learned
  -5.75 ppm and 9.4 ppm), and extract accepted 18.0 M candidates against 10.9 M on run 1.
  Now, when the RT cut relaxes to a rung with enough anchors, rt-im-train takes its 1/K0
  anchors below the same relaxed cut, and the seed, which applies the same anchor-count rule
  to its own rows, takes every target below it as a mass calibrant (`masscal.json`
  `calibrant_q_relaxed`). A seed that reaches the cut, a seed still short at the last rung, a
  grouped band and a run without 1/K0 are unchanged; `false` restores the
  previous behaviour. Measurement pending.
- **diaPASEF: the final pass takes its 1/K0 and fragment mass calibration from the bootstrap
  search (`rt_im_train.bootstrap_im_mass_anchors`, opt-in; docs/08 section 4k, docs/35
  section 4).** The bootstrap pass finds several times the seed's confident targets (1,364 at
  1% against 179 seed anchors on run 1 of that experiment) but refitted only the multi-head
  RT library. After its rescore it now writes its PSMs at 1%, and every PSM up to the 1/K0
  window sizing's q, in the seed's column shape (`rt_bootstrap/recal_psms.parquet`, observed
  1/K0 = the extraction's `apex_im`) with a `masscal.json` fitted on the fragment deviations
  at each confident target's apex scan by the seed's rule. The final pass fits its 1/K0
  calibration and window on them (`cal.json` `im_anchor_source`), floored at the bootstrap
  pass's own calibrated window, and extract and retrace read that mass calibration. The
  per-run RT LOESS keeps the seed anchors, and `localise` reads the mass calibration extract
  used. Only the same invocation's bootstrap pass counts. Too few confident targets with a
  1/K0, an unreadable table or mass calibration, any other failure, or a record written for
  another seed keep the seed's calibrations with a warning; runs that reuse an adapted
  library take no bootstrap pass and keep them too. Off by default: the bootstrap pass runs
  on every diaPASEF run that adapts the library, so the key also recalibrates well-anchored
  bulk runs, where it cost real entrapment precursors (15,912 against 16,317 with the relaxed
  cut alone), and the 52-cell single-cell plate ran out of memory with it; it gained on the
  HLA-I experiment (1,687.5 against 1,622 precursors per run). A search without 1/K0 writes
  and reads nothing new, and both keys stay out of the canonical configuration at their
  defaults.

### Fixed

- **The multi-head retention-time calibration keeps combining heads under DeepLC 4.5.1
  (`scripts/deeplc_finetune.py`).** DeepLC 4.5.1 fits a straight line on the best head when the
  reference holds fewer than 200 distinct peptidoforms, which is every single-cell or low-input
  run with 50 to 199 anchors. Scored on held-out anchors of a bulk seed, five draws per size, the
  line's median error was 49-64 s against 14-22 s for the head combination from 15 to 199
  anchors. The worker now passes `min_distinct = 10` when the installed DeepLC accepts it, which
  reproduces the 4.5.0 fits (same head counts, error within 2.5 s); under 4.5.0, which the
  shipped environments pin, nothing changes.
- **The configuration reference keeps the documentation of a key whose `#[serde(...)]`
  attribute spans several lines (#393, `ci/gen_config_reference.py`).** `convert.isolation_half_width`,
  `quant.q1_cycle_halfwidth` and `extract.prec_tol_ppm` had an empty description in docs/24
  and `configs/config-schema.json`.
- **The rescore prefilter no longer stands aside on a whole single-cell diaPASEF plate (#392,
  #393, docs/35 section 16, "A prefilter before the classifier").** Each fold's model is fitted on a
  400,000-row stride sample of the other folds, from the targets `prelim_score` passes at q
  0.01 to 0.1. Under `convert.tdf_min_points` 1 a 52-cell plate pools about 52 M PSMs, the sample
  is 1 row in 88, and q's (decoys + 1) / targets needs 10 targets above the first decoy, so the
  sample held none; moreover neither `prelim_score` nor any prefilter column ranks confident
  targets above the decoys there (eight cells, 7.56 M PSMs: `prelim_score` 21 targets at q 0.1
  and none at 0.01 over the whole pool), while the seed score `log_seed_hyperscore` passed 234 at
  0.01. The prefilter then stood aside, and the classifier received the whole pool. A fold whose
  sample cannot be fitted now starts from whichever of `prelim_score` and `log_seed_hyperscore`
  passes more targets at q 0.1 over all the rows outside the fold, adds those targets to its
  sample, and fits the same 32-column model; on the eight cells every fold fitted and the cut
  kept 35.1% of the PSMs. The second-pass rescore (`mbr.second_pass_prefilter_keep_decoys`)
  takes the same path. A fold whose sample fits keeps exactly the model it had: a six-run
  Astral pool (4.99 M PSMs, 43.8% kept) gave a byte-identical scored table. Whole 52-cell
  plate, first-pass rescore on the same competed tables, `nn_torch`, one seed: 35.1% of 52.38 M
  PSMs kept, 750 against 794 target precursors per run at `run_psm_q` 1% (-5.5%; peptides at
  `peptide_q_value` 1% 3,303 against 3,328), rescore 24.5 against 93 min, process-tree peak 60
  against 151 GB proportional set size. Through `run-experiment` on the diaPASEF default the
  plates pool 115 M (52 cells) and 124 M PSMs (71 cells); the prefilter fitted on both, kept
  35.0% and 35.1%, and both plates finished, where two of four runs of these plates without
  the fix were stopped by the memory watchdog at 338-373 GB. Caveat: one seed per plate, so
  the -5.5% is not yet separated from seed noise; seeds and the species-entrapment null are
  owed.
- **Desktop: the "ztscan" preset on files that are not ZT Scan runs (#394).** The preset sets
  the ZT Scan keys explicitly, and the engine refuses them unless every input is a ZT Scan run,
  so such a search stopped at the start with an "invalid config" error. The search screen now
  refuses it before the search starts, names the files it does not recognise as ZT Scan runs,
  and points to another preset: the engine runs the ZT Scan analysis by itself for ZT Scan
  files under any preset.
- **`deeplc_finetune.py --device` says what it moves (#404, docs/13).** It sets the fine-tune's
  training device only: the multi-head fit and the whole-library prediction run where DeepLC puts
  the model, on the GPU whenever torch sees one. With a CUDA build of torch, `--device cpu` (the
  default, and all the engine passes) predicted on the GPU; the predictions were at most 1.2e-3
  from the CPU's, so a GPU host and a CPU host write libraries that differ in the last bits. The
  one-process shard plan on a GPU host was already right for that reason and is unchanged. The
  worker now logs `prediction device=` and records `shards.device` in `<lib_out>.summary.json`.
  A CPU build of torch, as in the desktop application's managed environment, never used the GPU.

## [0.15.1] - 2026-11-26

### Changed

- **diaPASEF: `convert.tdf_min_points` is 2 and `extract.gate_support_min` 0.845 on spectra
  that carry 1/K0 again, as in 0.14.0 (#379, docs/35 sections 11 and 16).** 0.15.0 had made them 1
  and off (commit cbc4b159). On the 0.15.0 benchmark sweep 10 of 52 timsTOF diaPASEF jobs that
  0.14.0 ran failed on memory: six single-cell HeLa runs on which the seed found no anchors and
  extract's estimated fragment-peak hit store reached 290-875 GiB over the run, and four bulk
  runs (60-min a549 and k562 runs at a 378 GB process-tree peak, a 5-min 50 ng Ultra 2 run at
  271 GB, an MCF7 single-cell-spike run, and an HLA Ultra run whose extract footprint guard
  estimated 362 GiB at once and 2.7 TB over the run on a 264 GiB node). Against 0.14.0 the
  intermediates on diaPASEF were 0.7-3.7x as large and the wall about 3.2x as long (1.1-6x).
  Which of the two keys causes the growth is not measured yet. `convert.tdf_min_points: 1` with
  `extract.gate_support_min: 0` is the low-input opt-in, with the measurements 0.15.0 recorded
  for it (200 pg HeLa 3,422 -> 7,689 precursors per run, 1 ng 12,542 -> 19,270, three NN
  seeds). The diaPASEF recipe keeps `extract.presence_min_coelution` 1, and the rescore
  prefilter's best-column fallback stays. A diaPASEF search read natively from a Bruker `.d`
  finds and quantifies differently from 0.15.0; a search without 1/K0 is unaffected.

### Fixed

- **Native Thermo reading of a `.raw` whose metadata names no instrument model (#378, docs/04,
  "Native Thermo reading").** Under `convert.thermo_native` every such file stopped at its first
  scan in mzdata's instrument lookup (seen on all five Orbitrap Astral sets of 2023 in the
  benchmark collection). A `thermo` build now sets `MZDATA_IGNORE_UNKNOWN_INSTRUMENT=silent` at
  startup unless it is set, and `convert` records the instrument from the scan filters as
  ThermoRawFileParser does (the generic Thermo model, with the Astral analyzer when a filter
  starts with `ASTMS`), so `extract.apex_count_window = "auto"` resolves the same through
  both readers. Builds without the `thermo` feature, and files that name their model, are
  unchanged.

## [0.15.0] - 2026-11-23

### Changed

- **diaPASEF: the native reader keeps single-ion centroids, and the support gate is off
  (docs/35 sections 11 and 16; commit cbc4b159, pushed to main without a PR).**
  `convert.tdf_min_points` defaults to 1 (was 2): at low load most real fragment signal is a
  single ion event, which 2 dropped, and extract then rejected the faint precursors at
  presence. `extract.gate_support_min` is off when unset (it was 0.845 on spectra that carry
  1/K0), and the diaPASEF recipe sets `extract.presence_min_coelution` 1. Measured with the
  recipe, three NN seeds, precursors per run at `run_psm_q` 1%: 200 pg HeLa 3,422 -> 7,689,
  1 ng 12,542 -> 19,270, 250 pg Ultra 6,912 -> 9,544, 50 ng 5-min Ultra 2 35,710 -> 35,346;
  E. coli entrapment FDP 0.97%; no identification in three blank runs; the other-species
  share rose on the 250 pg Ultra set (1.17% -> 1.40%) and fell elsewhere. The rescore
  prefilter also starts from the best single feature column when its initial score passes no
  target at 1%, instead of standing aside. A search of a Bruker `.d` read natively finds and
  quantifies differently; a search without 1/K0 is unaffected.
- **Release and CI hardening (#365, docs/14, "Release workflow").** A release now gets its files
  in one `publish` job after every archive and installer built, so a failed build no longer
  leaves a half-filled release; a release published by hand before the tag is held as
  pre-release until then, and a draft is filled and published. The container image is built
  and pushed by `release.yml` after the tag gate, not on the tag by itself, and is built and
  smoke-tested on pull requests that change its inputs. The tag gate waits up to an hour for
  main's `ci.yml` run on the tagged commit, checks the desktop version, and runs the advisory
  scan strictly (`ci/cargo_audit.sh`, which drops seven stale zip ignores); on pull requests
  the scan is strict only when a lockfile changes. The desktop installers carry `LICENSE`,
  both third-party notices (the new `desktop/THIRD_PARTY_LICENSES.md`, with the MPL-2.0
  source notice), the SBOM and uv's licences, are built with `tauri-cli` `=2.12.4` from a
  `--locked` lockfile, and take their version from `desktop/src-tauri/Cargo.toml` alone. CI
  resolves the desktop environments with the bundled uv version, installs the three
  `env/mumdia-*.yml` specifications, skips macOS on pushes to main, and the Dockerfile's
  compiler image matches `rust-toolchain.toml`.

- **mokapot trains logistic regression on every install (#362, docs/13).** The worker's default
  model was the sklearn MLP; only the Docker image set `MUMDIA_RESCORE_MODEL=logreg`, so one
  configuration with `rescore.classifier = mokapot` trained logistic regression in Docker and
  an MLP in the conda environment, the desktop application and the release archive.
  `logreg` is now the worker's default and the engine's model-identity fallback, and the
  image no longer sets it. A mokapot run outside Docker therefore changes model: its scores
  change, and `model_identity` reads `mokapot-logreg` instead of `mokapot-nn`.
  `MUMDIA_RESCORE_MODEL=nn` keeps the MLP.
- **The sidecar workers hold less memory and share one copy of their DeepLC helpers (#362, docs/13).**
  `ms2pip_worker.py` writes each predicted chunk as it comes instead of keeping every chunk
  and concatenating them at the end, which held the fragment table twice.
  `peptdeep_worker.py` no longer parses the whole request into a Python tuple per row before
  the first prediction: a first pass, chunk by chunk, finds the supported rows and their
  modifications (both refusals still come before any prediction), and each prediction call
  parses its own rows, the same rows as before. `deeplc_finetune.py` holds only the
  `peptidoform` and `predicted_irt` columns through the prediction and reads the whole
  precursor table again to write it. The version floor, the one-time base-model load, the
  blank-progress filter and the sequence rules that `deeplc_worker.py` and
  `deeplc_finetune.py` copied character for character (and `mh_shard_predict.py` and
  `im2deep_worker.py` in part) live in one stdlib-only module, `scripts/_deeplc_common.py`,
  which the release bundle checks now require; each worker still imports `deeplc` (or
  `im2deep`) first. The fine-tune's three shard runners share one helper. The libraries, the
  predictions and the scores are unchanged (checked on the fleet against main's workers).
- **The NN rescorer's streaming backend uses the in-memory loader (#362).** For a parquet or raw
  handoff the streaming memmap is filled by the same threaded row-group loader as the
  in-memory matrix (the per-row metadata is still read in batches), instead of a second,
  slower pandas loop with its own copies of the moment and standardisation code. Its float64
  moments are now summed over the loader's blocks, so a streamed pool can differ from an
  earlier streamed run in the last bits; it now scores as the in-memory backend does, byte
  for byte. Only pools above `MUMDIA_NN_STREAM_GB` (twice the free memory unless set) stream.
- **Worker docstrings and help match the code (#362).** The NN worker's (the raw handoff is the
  default, the in-memory backend's threshold, warm starts, the training knobs the engine
  sets), the mokapot worker's (hidden layers `128,64,64,32`, `MUMDIA_BREW_ITERS` 20), the
  DeepLC workers' floor (4.5.0) and the `--shards` help, which called the automatic count
  unmeasured.
- **Quant and report code keep one copy of each helper (#358, docs/12).** The candidate audit no
  longer looks for `<psms>.audit.parquet`, which nothing writes, so every extraction loss is
  `DID_NOT_SURVIVE_EXTRACTION` as before, and it writes the library's columns as read instead
  of copying them (the `protein` column is read only for an entrapment substring).
  `report::run` and `report::run_experiment` take the localisation argument in place of
  `run_localised` and `run_experiment_localised`; `quant_lfq::maxlfq`, `quant_lfq::directlfq`
  and `protein_annotations::publish`, which only tests called, are gone. The seven TSV
  writers share one atomic writer and one transfer-cell formatter, the report's stripped
  sequence is `quant_lfq::base_sequence`, and the stable-set fit and the shifts report
  share one minimum-runs rule. Every output is byte-identical.
- **The MS2PIP and AlphaPeptDeep readback holds 4 bytes per fragment row for the ion type (#359).**
  It built one `String` per row, about 16 GB for the roughly 500 million rows MS2PIP returns
  for a 10-million-precursor library; the column is now read interned. The library tables are
  byte-identical.
- **predict-frag removes its worker tables once read back (#359, docs/06).** The request and output
  tables of every MS2PIP, AlphaPeptDeep, DeepLC and IM2Deep call (`<tag>_in_<PID>.parquet`,
  `<tag>_out_<PID>.parquet`, several GB for a whole-proteome library) stayed in the work
  directory. They are removed as the rescore handoff is, unless `MUMDIA_KEEP_HANDOFF=1`; a
  failed worker leaves them in place.
- **The CLI, the caches and the sidecar code keep one copy of what they kept twice (#359).** The
  library cache sweeps its directory with the engine cache's leftover rule
  (`cache::remove_stale_leftovers`: an hour unwritten, which a set-aside `.broken-` directory
  whose first removal failed now waits too) and names its temporary directories with the same
  function. `quant-lfq` groups conditions with `run-experiment`'s function, `localise` and
  `report --experiment-dir` read the experiment manifest through one helper, and a role's
  interpreter field is one match (`Role::slot`). `report` and `sub-library`, which start no
  sidecar and hash no configuration, no longer probe interpreters.
- **The rescore worker loses a guard that never ran (#359, docs/11).** `ChildGuard` promised to kill
  the NN or mokapot worker when `mumdia` was killed, but it released the child before waiting
  and a killed process runs no destructor. Ctrl-C reaches the worker through the terminal's
  process group, the desktop stops a run's whole process tree, and per-invocation file names
  keep an orphan from breaking a later rescore.

- **`run-experiment`: the second pass and quant no longer inherit a one-run-at-a-time plan (#363).**
  When the per-run chains run one at a time under `parallel_runs = auto` because each adapts
  its own library in a DeepLC worker (`rt_library_scope = per_run`, or no run with seed
  anchors), the second pass, which starts no such worker, now runs its first run alone and sizes
  the rest from its measured peak, and quant takes that plan. Scheduling only; no table changes.
- **`run-experiment` internals (no output change) (#363).** The multi-head head count is resolved once
  and handed to every run's chain; the unreachable ungrouped tail of the per-run chain is gone
  (`process_grouped_run`); the second-pass result selection is one function that returns the
  scored table with the chromatograms its candidate ids index; the manifest records the first
  pass's scored table with the hash its rescore already computed instead of reading it again;
  the dead fallback after the transfer worker is removed (the worker writes its scored table on
  every return); the module documentation describes the default second pass.
- **The engine's shared crates lose code nothing used (#342, docs/02, docs/03).** `mumdia-core`
  drops `ppm_match`, the `AMMONIA` constant and the five candidate-audit reason codes nothing
  produced (`PEPTIDE_NOT_GENERATED`, `MODIFICATION_NOT_ALLOWED`, `CHARGE_OUT_OF_RANGE`,
  `PRECURSOR_MZ_OUT_OF_RANGE`, `CANDIDATE_CAP_REACHED`), with the ladder helpers only their
  tests called; the codes the audit writes keep their spelling. `mumdia-io` drops
  `init_logging`, `write_batches_hashed`, the unhashed `write_table_chunked` and its unused
  `thiserror` dependency. The file-publication code (`AtomicPath`, `publish_copy_of`,
  `publish_byte_copy`) moves from `table.rs` to `publish.rs` and stays reachable under
  `mumdia_io::table`, and the typed column getters of `Table` and `TableFile` share one decode
  loop per reader. Every artifact is byte-identical. docs/14 no longer says that zstd Parquet
  cannot be read.
- **`build-library` counts its targets without holding the library's label column (#342).** The
  count read the whole `label` column into Arrow strings first, about 2 GB on a
  203-million-row library; it now streams the column in 65,536-row batches.
- **The prescreen uses the engine's 13C-12C spacing (#342).** It defined its own `ISOTOPE_SPACING`,
  7e-11 Da from the shared constant. Only a search with `prescreen.enabled` reads it, and only
  a peak at a tolerance edge can tell the two apart.
- **The rescore stage lost its duplicated and dead code (#338, docs/11).** The target-decoy
  and entrapment q kernels share one walk (`fdr.rs`, bit-identical), the strict-or-native
  classifier fallback and the distinct counts at 1% are one helper each, `rescoring.rs`
  reuses `fdr::count_targets_at_q`, `HandoffWriter::with_block_size` folds into `new`,
  and five doc comments sit on their own items again. The developer guide cites
  `stages/rescore.rs` by item instead of by line number; most of those numbers were stale.
  Scored tables are unchanged.
- **The entrapment sidecar receives f32 feature columns (#338, docs/13).** They were widened
  f32 values already, and the worker widens every column to f64 on read, so its input and
  scores are the same (checked on a 4,000-row input written both ways), at half the
  table's size. The configuration reference says who receives what: mokapot the
  tab-separated PIN, the entrapment sidecar its own parquet table.
- **`rescore.max_feature_matrix_gib` is judged on the rows the prefilter keeps (#338)**, the
  matrix that is actually built; a pool whose uncut size was over the ceiling but whose
  kept rows are under it now runs.
- **Extract: one claimant test, one per-peak claim, and tables for the default gate and apex
  rule (#345).** The candidate test of the two-pass claims (window, Q1 decision, allowlist) was
  pasted into five closures and is now `Guard::claims`; the `none` / `winner_predicted_intensity`
  / `proportional` claim was pasted into the streamed and the serial path and is now
  `apply_claim`; the two-pass path takes the window groups the stage already builds. The
  window-mean gate (`window_summed`, `window_mean_score`) and the apex choice (`pick_apex`)
  are plain functions with table tests, which pin the f32 tie of the evidence-rank apex: past
  about 2e6 to 8e6 of signature intensity, scans of equal count tie and, without the RT prior,
  the earliest wins (docs/09 said the RT prior always decides). The MS1 rescue's fragment floor
  is gone, because `presence_min_fragments` already held where it is read; the configuration
  reference now says that `presence_min_matched` and `presence_min_fragments`, and
  `fixed_scan_window` and `min_coelution_run`, floor the same number and the larger of each pair
  applies, and documents `fixed_scan_window`. Default output is unchanged (checked byte for
  byte on a 3D, a diaPASEF and a ZT Scan run).
- **The library helpers share their peptidoform and fragment-table rules
  (`scripts/_lib_io.py`) (#333).** The stripped sequence, the `DECOY_` marker, the I/L key, the
  ProForma N-terminal group, the fragment-table schema and the 0.01 Da cardinality bins were
  copied across `import_diann_lib.py`, `make_reverse_decoys.py`, `predict_decoys.py`,
  `remap_library.py` and `merge_libraries.py`, so a change to one copy would have given
  libraries built by different helpers different cardinality values or pairings. Each
  helper's output is byte-identical (checked on a synthetic 3,000-peptide library through the
  import, the reverse decoys, a remap, the decoy TSV and a merge). The unused
  `PROTEIN_ANNOTATIONS_SCHEMA` copy of the engine's artifact name is removed.
- **`import_diann_lib.py` converts each distinct modified sequence once (#333).** The precursor key
  was converted from the input's `Modified.Sequence` to ProForma on every fragment row, in
  both passes; it is now converted once per distinct sequence in each row group, about three
  times faster for that step, with the same output.
- **`merge_libraries.py` no longer sorts its fragment table a second time (#333).** Every path
  already writes it in `candidate_id` order, so the rows are identical; the parquet row-group
  layout of the output changes (the writer's default row groups instead of one per sort
  bucket), which the engine's range reads accept.
- **A converted mzML that needs a disambiguating suffix is named with blake3 (#336).** When two
  vendor inputs in one folder share a name (`sample.raw` beside `sample.d`), each is
  converted to `<stem>.<8 hex>.mzML`, and that suffix came from the standard library's
  default hasher, which may change between Rust releases: a toolchain update would rename
  the file, so `convert.reuse_converted` missed it and the input was converted again. The
  switch renames these files once. Each such input is converted again on its first run
  after the update, and the previous mzML stays beside it until removed by hand. Inputs
  with a name of their own keep `<stem>.mzML`.
- **`convert`, `run` and `run-experiment` key the convert artifacts' provenance through one
  function (`convert::provenance_hash`) (#336).** Each built the hash of the configuration and the
  conversion caps by hand, and the copies had already disagreed once. The hashes are
  unchanged.

- **The features stage writes its optional families by name (#339).** The 37 Q1-profile,
  per-fragment Q1, MS1-envelope and Q1-consistency columns were written through
  hand-numbered positions that had to follow the order of their name lists, so reordering a
  list would have put values under the wrong names without an error; they are resolved by
  name once and written in a loop, as the other appended families already were, and the
  extended names are read off the same plan as the values. Unused or test-only entry points
  are removed (`features::run_with_bounds`, `active_features_with` / `_q1` / `_all` /
  `_q1c` / `_for` and the unread `FeaturesParams::config_hash`), and a test now checks how
  the stage feeds the default-on RT-window family. Every table, the PIN and the
  configuration hash are unchanged.
- **Retrace and `mumdia mobilogram` share their `.d` reading (#344).** The frame index, the scan to
  1/K0 axis and the lookup of the `.d` a spectra artifact was read from were written twice,
  once per stage; they now live once in `convert::tims_frames`. A missing `.d`, or spectra
  that were not read natively, is reported in the same words by both, each adding its own way
  out. Retrace's MS1 mass-residual median uses the shared median, and the unread
  `CompeteParams::config_hash` is gone. Every output is byte-identical.
- **The `quant-lfq` combine lives beside the MaxLFQ core (#346).** `run_lfq_combine_grouped`, the size
  factors, `write_size_factors_tsv` and the sibling-matrix paths moved from `stages/quant.rs` to
  `quant_lfq.rs`, and the `run_lfq_combine` wrapper, which only a test called, is gone. The
  profiles of the protein, precursor and peptide matrices are solved in parallel, in group
  order, so the matrices are byte-identical. The export passes of the cross-run step no longer
  write, hash and then delete a peptide and a protein table per run
  (`QuantParams::out_peptide` and `out_protein` are optional), and `CidSet` takes over the
  first-apex count `CidMarks` kept. Every output is the same.
- **`quant.peak_window_mode = consensus` warns under a fixed window (#346).** It sets the half-widths
  of the walked window, and under `fixed_scan_halfwidth` or `fixed_window_s` (the default is a
  fixed window) every candidate with an apex is integrated over the fixed window instead, so
  the setting changes no quantity. It is still accepted.
- **The ZT Scan analysis computes each shared rule once, with the same output (#349).** The expected
  Q1 centres of a candidate and of its fragments (four copies) and a fragment's transmission
  through the window (two) are each one function; the Q1 calibration reads its seed anchors and
  decoys, its library fragments and its peak matches with one reader each, and takes a
  fragment's charge from its name as extract does (the same charge for every library the
  engine and its helpers write); the Q1 calibration and the MS1 envelope use the nearest-peak
  rule of `spectra::nearest_peak`; `mumdia run` and `mumdia extract` set extract's ZT Scan keys
  through one function, so the two cannot drift; extract builds the sweep's Q1 grid once
  instead of twice; and `features.q1_consistency` computes the sixteen scores the classifier is
  given instead of 24. A test now runs extract with the per-fragment Q1 decision on a
  calibrated synthetic sweep. A ZT Scan search and a search of other data write the same
  tables as before.
- **`predict-frag` holds only the fragments it keeps (#348).** Every b/y fragment of every
  candidate, at both charges, stayed in memory from the parse until after the top-N cut: about
  1.5 KB per candidate for a 15-mer, of which the library keeps 6 to 12 fragments. Each
  candidate's fragments are now generated when its intensities are assigned, cut to the m/z
  limits and the top-N there, and only the kept ones are stored. The native heuristic is
  computed only for the candidates whose fragments read it, which on the default `HCDch2` model
  is none. Libraries are byte-identical.
- **A fragment model without a charge-2 series warns when charge-2 fragments take the
  heuristic (#348).** With a single-charge MS2PIP model (`HCD2021`, `TTOF5600`, ...) and charge-2
  fragments, those fragments take the native heuristic, each charge group normalised to its own
  peak, which on a whole-proteome FASTA library left the seed without a confident PSM (docs/06).
  `predict-frag` now says so once, with the count and the two remedies: a `*ch2` model, or
  `predict_frag.charge2_from_precursor_charge = 99`. The library is unchanged.
- Internal, with no output change: the native predictors are plain functions instead of
  one-implementation traits, the DeepLC request deduplicates peptidoforms with the helper the
  IM2Deep request uses, the seed computes the observed 1/K0 of its anchors and of the 1/K0
  window sizing with one function, and the unread `config_hash` field of the digest,
  peptidoform, predict-frag and search-seed parameters is gone (#348).
- **`run-experiment` searches a run whose multi-head calibration is skipped on base-model
  retention times, as `run` does (#352).** A run whose seed is short of anchors at every
  `rt_im_train.anchor_q_ladder` rung skips the multi-head calibration. `run` then re-predicted
  an imported library with the DeepLC base model, but `run-experiment` searched the imported
  iRT, because its experiment-level re-prediction is not made when a calibration is planned.
  The experiment now makes that re-prediction once, on the first run that skips, as
  `fragment_library_precursors_deeplc.parquet` at the experiment root, and every run that
  skips reads it. Under `rt_im_train.library_irt = library` both keep the imported iRT, which
  `run` replaced before when `multihead_calibration` was set explicitly. Both orchestrators
  now run one retention-time adaptation (`chain::adapt_rt_library`). Output changes only where
  a calibration is skipped. On two Q Exactive E. coli runs against an E. coli library with
  human entrapment, with the calibration skipped in both (`min_seed_for_calibration` above
  their anchors), the base-model retention times gave 7,287 and 7,242 precursors at a
  run-level q of 1% against 5,339 and 5,323, at a combined entrapment FDP of 1.34-1.35%
  against 1.56-1.68%.
- **A grouped search with `rt_im_train.finetune_deeplc` is refused when the configuration
  loads (#352).** A grouped run (`groups.window_groups > 1`) cannot fine-tune, and it said so only
  when it started, after the library build and the conversion. `Config::validate` refuses the
  combination now, beside the other grouped refusals.
- **`extract.emit_candidate_audit` no longer makes a grouped run of `run-experiment` pool its
  tables (#352).** Only a single `run` runs the candidate audit, yet under `run-experiment` the
  setting made every grouped run read and rewrite its bands' extracted rows (and, under
  `groups.pool_competed = false`, its competed rows) for no reader. `run-experiment` warns
  once that the setting has no effect there; scored and quantification tables are unchanged.
- **Contradictory configurations are refused at load, not hours into a run (#340).**
  `rt_im_train.window_holdout_frac` above 0.9 (the load accepted values up to 1, which the
  retention-time stage then refused), `window_holdout_frac` together with
  `adaptive_rt_window`, a `local_window_multiplier` that is not positive,
  `rescore.features` together with `rescore.features_file`, and an empty `rescore.features`
  list were refused only by the stage that reads them: after conversion, the seed and the
  multi-head step, or for the rescore after every run of an experiment. Each such
  configuration failed then and fails at load now, for every subcommand. A `features_file`
  that turns out to be empty is still refused by the rescore, which reads it.
- **A FASTA `run` or `run-experiment` refuses `digest.decoy.strategy = none` before the
  digest (#340).** That strategy writes targets only, and the library was refused when the seed
  loaded it, after the whole prediction. `digest` and `build-library` still accept it, for a
  target-only library.
- **`run` checks that an explicit `predict_frag.deeplc_python` exists before an
  imported-library search under `rt_im_train.library_irt = auto` (#340)**, as `run-experiment`
  already did. Such a search always starts the retention-time worker, and a wrong path
  failed there, after conversion and the seed. The interpreter checks in the preflight of
  both orchestrators that the interpreter resolution before them can no longer reach are
  removed, and the one warning they shared is one function.
- **`mumdia extract` and the orchestrated search set extract's copies of the `features` and
  `retrace` keys in one place (`ExtractConfig::set_search_keys`) (#340)**, so a key added later
  cannot reach one and not the other. The evidence written is unchanged.
- **A test pins the default canonical configuration (#340)**
  (`crates/mumdia-core/src/default_canonical.json`), the text the manifest's `config_hash`
  hashes. A new field serialized at its default, or a default changed by mistake, moved the
  hash of every run without failing a test. None of the changes above moves a canonical
  configuration: the default, every example and Docker configuration, and their diaPASEF and
  ZT Scan resolutions serialize as before.
- **The retention-time and mass calibrations share their helpers (#347).** `Loess::fit` is
  `Loess::fit_robust` with no iterations instead of a second copy of the fit; the robust-SD
  factor is one constant (`calibrate::MAD_TO_SIGMA`) instead of seven copies; the fragment mass
  offset is `calibrate::percentile(.., 0.5)` instead of its own median. The test-only
  `masscal::fit` and `DEFAULT_TOL_FLOOR_PPM`, the pass-through `rt_im_train::run_hashed` and
  `rt_im_train::apply` are removed, and the NNLS scratch API, which no caller reused, is
  private. Every artifact is byte-identical.
- **The composition RT correction reads the library's peptidoforms as one buffer (#347)** instead of
  one `String` per library row (about 0.6 GB on a 10.9M-row library), and a grouped run learns
  the MS1 offset on the MS1 scans its extraction phase decodes instead of decoding them once
  more for it. Both are byte-identical.

- **`localise` keeps one copy of its call, position-ratio, false-localisation-rate and rate
  code for the run and experiment levels, of the fragment window and slot filter for its
  evidence readers, and of the composition deltas for its two keys (#355).** It reads the FASTA once
  per experiment, keeps the apex 1/K0 of the localised rows only, and has a test of the 1/K0
  evidence path. Output unchanged.

### Removed

Options that measured neutral or worse, or that nothing read, are removed. A configuration,
saved desktop setup or manifest that sets a removed key at its old default still loads (the
key is dropped before parsing); any other value, and a removed value of a kept key, is refused
with the release and the reason. Removing the keys that were written at their defaults moves
the configuration hash of every run once (`features.bound_from_confident`,
`features.bound_confident_pct`, `features.prec_tol_ppm`, four never-read keys and the
prescreen keys below); no table of a default, diaPASEF or ZT Scan search changes.

- **The Q1 sweep model (`extract.q1_cycles`, `extract.q1_profile`,
  `extract.q1_gate_max_offset`, `features.q1_features`) (#366).** Summed cycles lost 11-14% of the
  precursors and the profile family stayed inside seed noise (docs/09 section 10).
- **`features.ms1_envelope`, `features.q1_separable` (#366).** Both feature families measured inside
  the four-seed spread on a ZT Scan run (docs/37).
- **`extract.q1_deconvolved`, `search_seed.q1_deconvolved` (#366).** Counting only Q1-consistent
  peaks lost 2.5-38% of the precursors; `features.q1_deconvolved` stays.
- **`extract.apex_evidence_rank = false` (#366).** The legacy apex, which fell back to the lowest-RT
  scan, pushed 27.6% more candidates through extract for 1.0% fewer peptides; `false` is
  refused.
- **`quant.q1_integration`, `quant.q1_step_weights` (#366).** The elution fit measured a worse
  replicate CV than the trapezoid (0.133 against 0.120) and uniform weights equalled the
  transmission; `quant.q1_fragments` stays.
- **`MUMDIA_QUANT_SELECTIVE_READ` and the page-selective chromatogram read (#366).** Every page of
  the measured tables held an accepted row, so it skipped nothing. Outputs are unchanged.
- **`quant.peak_window_mode = consensus` (#366).** It changed no quantity under the default fixed
  window; the value is refused.
- **`features.bound_from_confident`, `features.bound_confident_pct`.** One learned elution
  half-width measured 2.20% fewer peptides than per-candidate bounds (#162, docs/10).
- **`features.prec_tol_ppm` (#366).** It was never read; `extract.prec_tol_ppm` sets the tolerance.
- **`groups.calibration = per_group`, `groups.rt_adaptation = per_band` (#366).** Per-group
  calibration was kept only for comparison and stopped on bands without anchors; per-band
  adaptation was slower than `once_per_run` at the same peptides (docs/33).
- **`extract.ms1_calibrate = "surface"`, `extract.prec_tol_auto` (#366).** Inside seed noise on the
  one acquisition measured (docs/09 section 11). The default one-offset calibration stays.
- **`mumdia align` (#366).** Nothing read `alignment.parquet`.
- **`mbr.rt_window_s`, `mbr.decoy_transfer`, `mbr.requant_all`, `rescore.percolator_bin` (#366).**
  No stage read them. `mbr.strategy = empirical_library` and `full` are read as
  `rt_transfer`.
- **`retrace.apex_features`, `localise.neutral_loss` (#366).** The apex features added peptides at
  about 2.7% FDP (docs/35 section 6); neutral-loss ions localised no more peaks (docs/36).
- **`MUMDIA_WIDE_SCAN` and the coalesced span-cache reader (#366).** From the page cache: plain
  1.54 s, row groups 1.58 s, coalesced 2.50 s (docs/03). The default reader is unchanged.
- **The rescuable-tier MBR transfer: `mbr.strategy = rt_transfer` (and `empirical_library`,
  `full`), `mumdia mbr`, `scripts/mbr_worker.py`, `MUMDIA_PYTHON_MBR` (#366).** Its transfers
  measured 2.3-2.7% entrapment FDP; the default `second_pass` replaces it (docs/12). The
  strategy is refused; the other `mbr` keys still load and do nothing, and the TSV columns
  `is_transferred` and `transfer_q` stay.
- **`scripts/merge_libraries.py` and the desktop "spectral library + predicted library"
  input (#366).** The merged library reported 1% at a measured FDP of 1.43% and found no more at a
  matched FDP (docs/13).
- **The experimental prescreen components (#366, docs/34 section 5):** the evidence bonuses
  (`prescreen.complement_bonus`, `tag_bonus`, `fasta_bonus`, `flank_bonus`),
  `prescreen.mass_hypotheses.*` and `--ms1`, `prescreen.trace.*`, `prescreen.retrieval`,
  `rescue`, `delayed_modforms`, `prescreen.localization`, `prescreen.tags.gap_edges`,
  `positioned`, `positioned_residues`, `rms_sigma_da`, `prescreen.top_peaks` and
  `--top-peaks`, and `--sample-candidates`. None kept more references than the plain
  fragment-rarity score. `configs/examples/prescreen-components.json` is gone.

- **`deeplc_finetune.py --predict-limit` and `--skip-predict`, and the per-shard refit of
  `mh_shard_predict.py predict` (#362).** The two flags were hand-run smoke-test options nothing
  passes. `predict` now requires `--calibration`: a refit per shard repeated the fit and
  could select another head at rank 80.
- **The desktop application no longer offers to download DIA-NN 1.8.1 (#361).** Every DIA-NN feature
  of the application refuses that version, so the download installed something nothing could
  use. A copy an earlier version downloaded stays listed under Managed data for one release,
  so it can be removed.
- **`MUMDIA_PARQUET_PLAN` (#342, docs/03).** It turned off the float-encoding plan of capped
  writers, for a byte comparison against binaries from before 0.5.0; release checks compare
  decoded tables. A set variable is now ignored.
- **`rescore.classifier = "percolator"` (#338).** It was never wired: configuration validation
  already refused it ("rescore.classifier=percolator is not wired"), so no configuration
  that loaded could select it. A configuration naming it now fails to parse with an
  unknown-variant error instead, and the desktop application, which builds its options from
  `configs/config-schema.json`, no longer offers it. `rescore.percolator_bin` is removed
  as well (see below).
- **The index form of the per-run q for a source column that decreases (#338)**, which `rescore`
  never builds (it refuses such inputs, and its row gathers keep the order); such a column
  is now a panic rather than a second code path. Also the per-row percolator reference
  test, whose one remaining job, pinning the f32 rounding of `score_std_row`, is a direct
  test now, and the `MUMDIA_BENCH_BASELINE=per_row` arm of the fold-cost benchmark.
- **`scripts/assemble_survivors.py` and `scripts/shard_parquet.py` (#333, docs/32).**
  `assemble_survivors.py` was a deprecated copy of `mumdia sub-library --survivors`, which
  applies the same pair link on `peptidoform_id` while streaming both tables (1.6 GB against
  44 GB on the 142.7M-precursor library). `shard_parquet.py` served a retention-time sharding
  recipe that `mh_shard_predict.py` and `rt_im_train.deeplc_predict_shards` replaced. Nothing
  called either.
- **`scripts/make_shift_decoys.py` and `scripts/augment_library.py` (#332, docs/13).** Both wrote decoys whose fragment intensities are copies of their targets', which
  the decoy rule of 2026-10-09 forbids: on the ProteoBench Astral entrapment module such decoys
  gave a paired entrapment FDP of 1.68% at a reported precursor q of 1%, predicted ones 0.85%.
  A shift decoy keeps its target's sequence, so it cannot be predicted at all.
  `augment_library.py`, which added the Met-excised peptides an imported library lacked,
  rebuilt every decoy of the library that way, predicted ones included; a library predicted
  with `--met-excision`, which the desktop's build passes, closes that gap at the source.
  Decoys are built with `make_reverse_decoys.py` followed by `predict_decoys.py build`.
- **Dead code of the library index and the matchers (#341).** Six `Library` loaders that only tests
  called (`load`, `load_with`, `load_range_with`, `load_with_fragment_offset`, `load_mz_only`,
  `load_row_span_with`; stages use `load_for_stage` and `load_mz_only_for_stage`),
  `Library::release_fragment_payload`, `index::deconvolve`, `FragIndex::tol_ppm`,
  `chromatograms::Encoder::rows`, and three ignored micro-benchmarks of settled decisions
  (their numbers stay in the code comments and docs/06, docs/15). The equivalence-gate
  scorers (`matchers::naive`, `score_scan_count_dot`) are compiled for tests only. The seven
  private copies of the median in quant, the cross-run LFQ, the Q1 fragment model and two
  feature families now call one kernel, `stats::median` / `stats::median_or`; every table is
  byte-identical.
- **`compete.mode = features_only` (#344).** It kept the same candidates as `none` through the same
  code; the name only described an intent. A configuration that sets it still loads and runs
  as `none`, with the same identifications, but its config hash and the compete report's
  `params.mode` now say `none`.
- **Compete's row-group splice (#344).** When competition removed a few rows, compete copied the
  features row groups that lost none as bytes and rewrote only the others. The shipped
  grouping removes no row, and a grouping that removes many dirties every row group and was
  rewritten anyway, so the path ran only for a handful of duplicate rows. Such a table is now
  rewritten, with the same rows, order and values; its row groups and file hash can differ, and
  the compete report no longer carries `publish = spliced`, `rewritten_row_groups` or
  `row_groups`.
- **Unreachable and duplicated orchestration code (#352).** The seed pool's combination of the
  bands' scalar mass calibrations, kept for band directories without a calibrant sidecar,
  which every band now writes (a missing one is an error naming it); the grouped run's
  fine-tune branches; an unreachable log line of `run`; and output fields nothing read. The
  union-mode band libraries and the prescreen survivors are hashed only when a manifest
  records them, and a grouped run removes the pooled tables an earlier run left with the
  shared helper, a stale pooled `psms_extracted.parquet` included. Output is unchanged.

### Fixed

- **The mokapot worker uses `rescore.folds` and `rescore.train_fdr`, and the report says how
  many iterations it ran (#362).** The engine passed `folds`, `num_iter` and `train_fdr` and recorded
  them in `psms_scored.parquet.report.json`, but the worker ignored all three (3 folds, 0.01
  and `MUMDIA_BREW_ITERS` 20 whatever the configuration said). It now reads the folds and the
  training FDR, which changes its output only for non-default values; the iterations stay
  `MUMDIA_BREW_ITERS`, and the report's `num_iter` for a mokapot run now records that count
  instead of `rescore.num_iter`. The `percolator` model is built as `mokapot.brew` builds its
  default, with the configured training FDR.
- **An entrapment rescore with `MUMDIA_ENTRAPMENT_MODEL=nn` is reported as the MLP it ran (#362).**
  The engine wrote `model_identity = entrapment-gbm-sidecar-v1` whatever the worker trained;
  it now reads the variable as the worker does and writes `entrapment-nn-sidecar-v1` for
  the MLP. `classifier_used` stays `entrapment_gbm`, and the GBM default is unchanged.
- **`MUMDIA_NN_THREAD_CAP=inf` no longer stops the NN rescorer (#362).** The cap was parsed with
  `int(float(...))` catching only `ValueError`, so `inf` raised `OverflowError` and failed
  the rescore, and a value such as `eight` was ignored without a word; both now warn and
  take the automatic cap, as the DeepLC and IM2Deep caps do.
- **The fresh-interpreter import test of the DeepLC workers ran (tests/python) (#362).** It
  imported each worker with the scripts directory off `sys.path`, so the import of
  `_torch_threads` failed and the test skipped "for an unrelated reason" in every
  environment; the import order it exists to check (`import deeplc` before numpy and
  pyarrow) was never exercised. The subprocess now puts the script's directory first, as
  `python <script>` does.
- **Desktop: a Python environment whose base interpreter was deleted no longer counts as
  installed (#361).** On Windows a uv environment starts the Python named in its `pyvenv.cfg`; when
  that folder was removed, every search failed with "uv trampoline failed to spawn Python"
  while the Setup screen showed the components as installed. The Setup screen, the
  pre-flight check, the library conversion and visDIA now say the environment cannot start
  and ask for Install, which repairs it in place without downloading the packages again.
  Installations in the user's own folder now take their interpreter from uv's managed
  Pythons in `<components>/uv-python`, as the program-folder installation already did.
- **Desktop: a retried library build no longer reuses the outputs of the failed attempt (#361).**
  `scripts/predict_decoys.py` deletes its own `decoys.*` outputs before DIA-NN runs, and the
  desktop deletes a stale `lib.parquet` before the prediction. A finished library also no
  longer keeps its scratch tables, about three times its own size.
- **Desktop: a batch of separate searches without a results folder is refused (#361)** instead of
  writing each file's folder to the drive root; the engine call refuses a relative results
  folder as well. Stop works during every search of the batch, and the progress line names
  the file and its position.
- **Desktop Settings: text defaults are shown and compared as values (#361),** not as JSON text, so
  the presets no longer show `predict_frag.sidecar_script_dir` as changed, a string default
  no longer shows quotes that would then be saved, and clearing an optional setting unsets it.
- **Desktop: the window no longer waits on DIA-NN, the converters or the engine (#361).** The commands
  that start processes run off the window thread, and a working ThermoRawFileParser is probed
  once per installation instead of before every engine call. Closing the window stops a
  running library build; a second visDIA for the same folder stops the first; on Linux and
  macOS, Stop reaches DIA-NN under the library helper scripts; the free-space check no longer
  flashes a console window; "reveal" opens folders only.
- **`run-experiment` refuses a `quant.normalisation_rank` the run count cannot carry before
  it searches (#358).** The cross-run normalisation needs a rank of at most the number of runs less
  two and checked it only when it ran, after every run's search, rescore and quant, so two
  runs with `normalisation_rank: 1` lost the cross-run LFQ, the TSVs and the experiment
  manifest that `mumdia report --experiment-dir` rebuilds from. The preflight now applies the
  same rule when `quant.normalisation` is on (docs/12, "Cross-run normalisation").
- **The candidate audit gates a sibling precursor on its peptide's q (#358, docs/12, "audit").**
  `rescore` writes `peptide_q_value` to each base peptide's winning row only and 1.0 to its
  other charge states and modforms, and the audit read each row's own cell, so every accepted
  sibling of an accepted peptide read `FAILED_PEPTIDE_FDR` with `reported = false` while
  `precursors.tsv` listed it. A target now reads its base peptide's winner q, as the report
  does; a decoy keeps its own cell, and a present `peptide_q_value` of the wrong type is an
  error. In `run`, the audit also gates on `quant.q_threshold`, the report's threshold, where
  it used a fixed 0.01. Only `candidate_audit.parquet` and its metrics change.
- **The audit's refusal of a pooled scored table no longer sends the user to the
  `run-experiment` split tables (#358).** Their precursor and peptide q are experiment-wide, on one
  winning row across all runs, so an audit of one of them failed most accepted precursors of
  the run; the message names a single-file `run` output.
- **`mumdia doctor` checks the worker scripts the default library search runs (#359, docs/14).** The
  check covered required roles only, so with the default configuration it printed `[skip]`,
  and a library search with a discoverable DeepLC then stopped after the seed search on a
  missing `deeplc_finetune.py`. It now covers every role the run will use: a required one, and
  a wanted one whose interpreter resolved (DeepLC under `library_irt = auto`, IM2Deep under
  `im_predictor = auto`).
- **`mumdia doctor --temp-dir` fails an unusable directory (#359).** The flag's error stopped every
  other command but was only logged for `doctor`, which then checked the system temporary
  directory and reported the configuration runnable. `MUMDIA_TEMP_DIR` (and
  `MUMDIA_CACHE_DIR`) are now set before the directory is probed.
- **`mumdia doctor` says what IM2Deep is for (#359).** A wanted IM2Deep role printed the DeepLC
  retention-time texts, and the line of a role with a warning could print as `[note]`.
- **`mumdia extract` calibrates MS1 as `run` does (#359, docs/09).** With `extract.ms1_calibrate` on,
  the default, the standalone stage read MS1 at offset 0 inside the 3 ppm window.
  Given `--ms1` and the seed's `--mass-cal`, it now learns the offset from the seed table that
  `<seed>.masscal.json` is named after, and warns when that table is missing.
- **`mumdia pool` orders more than 100 bands by number (#359).** The band directories (`g00` ...)
  were sorted as text, so `g100` came between `g10` and `g11`; directories that are not `g`
  and digits are ignored.
- **The automatic extract footprint ceiling sees a SLURM or systemd job's memory limit
  (#359, docs/09).** It read `/sys/fs/cgroup/memory.max` only, the limit of a container but not of a
  job's cgroup or of a cgroup v1 hierarchy, and compared against the whole node's memory. It
  now takes the tightest limit on the process's cgroup path, which the planner of concurrent
  runs already read (`sched.rs`).
- **Interpreter discovery asks for what the workers import (#359).** The MS2PIP role probed pandas,
  which `ms2pip_worker.py` does not import, and not pyarrow or psm_utils, which it does; the
  entrapment classifier required mokapot, which `entrapment_worker.py` never imports.
- **Every Python worker runs with UTF-8 I/O (#359).** MS2PIP and AlphaPeptDeep ran
  without `PYTHONUTF8`, so with its output piped (the desktop) a worker on Windows could stop
  on a printed path the code page cannot encode.

- **`run-experiment`: a first run without seed anchors no longer makes every run adapt its own
  retention-time library (#363).** Under `rt_library_scope = first_run_only` the first run adapts the
  library for the rest. When its seed was short of anchors (a blank, a failed or short
  injection) the multi-head calibration was skipped, nothing was shared, and every other run ran
  its own calibration, one at a time. The first run whose seed has the anchors now adapts for
  every run, the first included, sequentially and overlapped; the experiment manifest reads that
  run's anchor choice. Outputs change only in that case.
- **CI: the applied second pass is tested (#363).** A smoke arm whose second pass applies (a noisier
  second fixture and gate 0) asserts that every quantified candidate id is an empirical-library
  row with a second-pass chromatogram; stub arms cover a near-blank first run, sequential and
  overlapped.
- **Desktop: a diaPASEF search is no longer split into bands (#351).** "Bands: Automatic" (the
  default) planned the search from the machine's memory alone, so a large search space on a timsTOF
  diaPASEF `.d` was given several bands, and the engine stopped it after Start: bands are refused on
  spectra that carry 1/K0, and the diaPASEF recipe's retrace is refused with bands (`invalid config:
  retrace.enabled is not supported with groups.window_groups > 1`). With a diaPASEF input selected,
  Automatic is now one band, written over a preset's own bands; the note under Bands says why, and
  says when the estimate exceeds the memory budget, naming `extract.windows_in_flight` 1 as the
  lever that works there (bands for diaPASEF are #350). A custom band count above one on such input is
  refused before Start, which checks every file again first. In a batch searched separately, the
  files that are not diaPASEF keep Automatic's plan. Other inputs are planned as before
  (desktop/README.md, "Prescreen, bands and modifications on the Search screen").
- **Desktop: a prescreen on diaPASEF input is refused before Start (#351).** The engine refuses
  all three prescreen modes on spectra that carry 1/K0, which the Search screen let through to
  Start; it now names the files and asks to set Prescreen to Off, and the band plan no longer
  counts a prescreen that cannot run there.
- **A build whose `git status` fails no longer claims a clean tree (#342).** The build script read
  a failed `git status` as a clean worktree, so the binary's `git_sha`, which every manifest
  records, could name a commit without `-dirty` for code that differed from it. An unknown
  state now counts as dirty; a build without git still records `unknown`.
- **The bucketed matcher reads every posting at the lower edge of its tolerance (#341).** A run of
  equal fragment m/z (a shared ion such as y1) can end one bucket of the bucketed index and
  start the next; a probe whose lower bound equalled that m/z started at the last such bucket
  and missed the postings before it. Only a configuration that sets `search_seed.matcher` or
  `extract.matcher` to `"bucketed"` reaches this; the default `fragindex` matcher is
  unchanged, and so is every default output.
- **Retrace keeps the frames of a candidate whose rows continue into the next row group (#343).**
  Retrace reads the chromatograms one row group at a time and holds only the MS2 frames of the
  isolation windows that the row group's candidates need. It counted those candidates from one
  past the previous row group's last, so a candidate whose rows straddle the boundary, which is
  routine, was left out: when no other candidate of the new row group shared its window, the
  frames were dropped and its remaining fragment points were rebuilt as zeros, with only a warning
  about grid points without a decoded frame. The windows are now wanted from the row group's first
  candidate. Only a diaPASEF search with `retrace.enabled` (the diaPASEF recipe) can change, and
  only for such a candidate; 3D searches are byte-identical. It takes a window edge between two
  adjacent library precursors at a row-group boundary: on a timsTOF Ultra 2 E. coli entrapment
  run searched with the recipe, 376 of the 405 row groups opened with a straddling candidate (6,061
  of 6,472 with `MUMDIA_CHROM_ROW_GROUP_ROWS` at 4,096) and none of them needed a window the rest
  of its row group did not hold, so every table of that search is unchanged.
- **Shadow demotion is per run in a pooled rescore (#337, docs/11, "rescore: shadow demotion and its
  Q1 term").** Its first pass grouped the precursor q on peptidoform and charge over the whole
  pool, and a grouped q goes to the group's best row only, so a precursor accepted in several
  runs was accepted, and lent its fragments, in its best run alone: every other run lost that
  lender and the share of its examined region (`shadow_region x accepted`) that it sized. The
  first pass now groups on run, peptidoform and charge, as the demotion is described. One run
  has the same groups and writes the same tables; a pooled rescore (`run` with several
  `--mzml`, `run-experiment`) demotes about three times as many shadows over three runs, so its
  scores and counts change: on the ProteoBench Astral entrapment set (three runs pooled, three
  NN seeds) +1.8% precursors at an experiment-wide 1% with the paired entrapment FDP
  0.89% -> 0.86%, and +1.5% per run at 0.67% -> 0.62%. The stage interns peptidoform and
  charge once instead of twice, and the shadow test no longer holds an apex 1/K0 and an isolation window for every pooled row (24 bytes a
  row, about 6 GB at a 259M-row pool): it keeps 1/K0 values only with `shadow_im_tolerance`
  set and finds the window of the rows it reads, and its rows drop the label it never read,
  with the same output.
- **The rescore prefilter no longer sends a pool to the untrained ranking (#338).** Its guard
  counted the decoys before the cut: a pool with 100 to 285 decoys passed it, the cut at
  0.35 kept fewer than `rescore.min_train_decoys`, and the stage then ranked the pool by
  `prelim_score`. The guard now counts the decoys the cut keeps, so such a pool goes to the
  classifier whole. Only reachable with `rescore.prefilter_min_psms` lowered from its
  default; every other pool is scored as before.
- **Two successful rescore paths no longer leave the sidecar handoff in the work
  directory (#338).** A pool with too few decoys to train on streamed a handoff it never used, and
  a worker that found no training signal left its handoff behind; neither is written or
  kept now (`MUMDIA_KEEP_HANDOFF=1` still keeps them).
- **A scored column of the wrong length is an error (#338).** `write_scored` sliced every column
  at the table's rows, so a column a row gather (the prefilter cut, the top-K collapse)
  missed would have been written misaligned; it now refuses it, and one test reaches both
  gathers.
- **Extract's opt-in peak claims do what their documentation says (#345).** No shipped
  configuration, example or desktop setting sets any of them, so default runs are unchanged.
  - `extract.peak_claim = winner_predicted_intensity` and `proportional` compared a peak's
    claimants only within a candidate sub-range of the streamed path, whose width follows the
    thread count and `windows_in_flight`: a peak went whole to several winners, its
    proportional shares added up to more than the peak, and the hits changed with the
    machine. Under these two claims each window is now probed as one task.
  - `extract.emit_contested_features` takes the two-pass path, which applies only the
    co-elution claims, so beside `winner_predicted_intensity` or `proportional` every claimant
    kept the full peak without a word. The pair is now refused.
  - `extract.apex_refine_intensity` moved the apex to the region's first scan when none of the
    signature fragments was seen in the region, the lowest-RT fallback `apex_evidence_rank`
    was made the default to remove. A scan without signature intensity no longer moves it.
  - The destructive `peak_claim = coelution_demix` solved over every co-isolated claimant of a
    scan, ignoring `extract.demix_max_candidates`; it keeps to the cap now, as the demix
    features do, and a claimant past it gets no abundance.
- **Smaller extract slips (#345).** A standalone `mumdia extract` with both `--fragment-offset` and
  `--restrict-candidates` read the allowlist's library-wide ids as band-local ones, so it
  extracted nothing or another band's candidates; the ids are rebased onto the band. A
  `chromatograms_q1.parquet` left in a reused output directory by an earlier ZT Scan run was
  recorded in the new run's manifest; it is recorded only when this run's extract writes one.
  The chromatogram tables were published before `psms_extracted` was finished, so a failure
  of that last write left new chromatograms beside the previous PSM table; they are published
  after it. The footprint refusal told a run that holds the whole run's matches at once (a
  co-elution claim, the contested features, the bucketed matcher) to lower
  `windows_in_flight`, which does not bound that path; it now names the setting that put the
  run there. It also called every band with one window an all-ion layout, which it now does
  only for a window that holds every spectrum of the run (or more than 100,000).
- **A ZT Scan run with too few confident seed PSMs for a Q1 calibration is searched on the
  nominal Q1 window (#349, docs/08, section 4h).** Below 200 seed fragment profiles (about 35
  confident PSMs: a blank, a failed injection, a wrong library) the calibration recorded
  `too_few_profiles` and extract stopped the search, and in an experiment every run with it;
  the analysis is automatic for ZT Scan files, so it could only be turned off for every run.
  Such a run now gets the nominal window (centred on each step's target, the half-width as
  read, one step of edge), the decision tolerances at their floors and the seed's
  deconvolution tolerance, with a warning, and writes every column a calibrated run writes, so
  a pooled rescore keeps one feature set. A run with a calibration is searched as before.
- **Extract accepts a ZT Scan sweep from which convert dropped a spectrum (#349).** Convert skips an
  MS2 spectrum whose scan time is not finite, with a warning, and records each spectrum's step
  as its position in the cycle, so every later step of that cycle was recorded one too low,
  and the per-fragment Q1 decision refused the run after the seed, the RT fit and the Q1
  calibration had accepted it. Extract now places each spectrum by its target's rank, as the
  Q1 calibration already did, and the dropped spectrum is an empty cell. A sweep without a
  dropped spectrum is read as before.
- **A FASTA search finds the library `build-library` stored (#348).** With
  `predict_frag.defer_deeplc_to_multihead` (the default) and DeepLC retention times, `run` and
  `run-experiment` keyed the library cache on a library with placeholder retention times, while
  `build-library` always stores the library with DeepLC's, so the search missed the entry and
  built the library again (about an hour on a 9.8M-peptidoform FASTA), although `library.json`,
  the command's summary and the desktop said it would be reused. The search now decides the
  deferral once, before the library is built: when the cache holds that entry it restores it and
  runs without the deferral. The final tables are those of the deferred search, because the
  multi-head calibration re-predicts every row either way; the run's library table and the
  seed's pass-through iRT carry DeepLC's retention times instead of the placeholder. Without
  such an entry nothing changes.
- **`mumdia sub-library` no longer pair-links a FASTA-built library into an unpaired one (#348).**
  The default `--pair-link` unions the keep decision over `peptidoform_id`, which a target and
  its decoy share only in an imported library; a FASTA-built library gives each decoy its own
  id, so a list of identified targets gave a sub-library with few or no decoys and exit 0. A
  library with both labels in which no `peptidoform_id` repeats is now refused, naming
  `--no-pair-link` with a pair-complete list and `run-experiment`'s second pass, which pairs on
  the base peptide and charge.
- **A FASTA that yields no peptide fails at the digest (#348).** A file without `>` headers, or a
  length range no peptide fits, gave an empty library and a failure much later, at a predictor
  or at the seed's library load, with a message that pointed away from the FASTA. The digest
  now stops, naming the proteins read and the length range.
- **`mumdia rt-im-train` relaxes the anchor cut through `rt_im_train.anchor_q_ladder` (#347)**, as
  `run` and `run-experiment` do. On a seed short of anchors at `q_train` the standalone stage
  wrote the fixed fallback window where a run fitted a calibration.
- **`rt_im_train.rt_window_min_s` floors every RT half-window (#347).** Only the adaptive window read
  it; the global `w_rt`, held-out or in-sample, had a literal 1 s floor. The default is 1 s, so
  only a configuration that sets it above a run's `w_rt` changes.
- **The held-out split of `rt_im_train.window_holdout_frac` rounds the same way in the worker
  and in the engine (#347)** (half away from zero). At a fraction such as 0.0125 the engine held out
  the peptides with `base_peptide_id % 1000 < 13` and the worker excluded only those below 12,
  so peptides scored as held out had entered the fine-tune reference.
- **The `search_seed.mass_cal_loess` grid is fitted on the deviations inside the offset's
  window (#347).** It was a local mean over every calibrant deviation, random matches of the 50 ppm
  collection window included, which pulled it toward 0 where the median offset did not move.
  Off by default.
- **Three messages of the decoy-corrected 1/K0 window sizing no longer contain a run of
  spaces (#347).**
- **Desktop: "Add folder…" selects several spectra folders at once (#335).** A Bruker or Agilent `.d`
  and a Waters `.raw` are directories, so they are added with "Add folder…", and that dialog took
  one folder at a time: the spectra folder picker shared the single-choice setting of the output
  and library folder pickers. It now allows a multiple selection, as "Add files…" already did;
  duplicates are still dropped, and the output and library folder pickers still take one folder.
- **Desktop: implausible m/z limits are refused before anything starts (desktop/README.md, "Precursor
  and fragment m/z limits are digest parameters too") (#327).** A highest fragment m/z of 1 on the Search
  screen reached DIA-NN as `--max-fr-mz 1`. DIA-NN generated 0 precursors, the re-export wrote an
  empty library, `import_diann_lib.py` exited with "no target b/y fragment rows survived the
  filters", and the application showed only "python.exe exited with 1". Each set limit must now be a
  plausible m/z: precursor limits from 100 to 6,000 with the upper one at least 300, fragment limits
  from 50 to 4,000 with the upper one at least 200 (DIA-NN's default lower limits), and the lower
  limit below the upper. The Search screen shows the problem under the fields and Start and Build
  library only refuse it, naming the field and its value; the backend refuses it again in the DIA-NN
  build and in the configuration of the built-in path (`mzlimits.rs`), and a setup that carries one is
  refused on loading and on saving. A field whose text the number input cannot read (`1,800` in a
  locale with a decimal point) is refused rather than read as no limit. The fields' `min` is the
  lowest plausible value instead of 1: an arrow key, the spinner or the mouse wheel on an empty field
  wrote 1 into it. The mouse wheel now leaves a focused m/z field rather than stepping it.
- **Desktop: an empty DIA-NN library stops the build with the reason (#327).** When DIA-NN reports
  "0 precursors generated", or the library it wrote has no rows (read from the Parquet footer), the
  build or import stops before the importer with a message that names the digest settings and m/z
  limits it used.
- **Desktop: a failed library step quotes its last output (#327).** A DIA-NN or Python step that exits
  non-zero now names the script it ran and quotes its last lines of output (stderr for a Python
  helper), for example "import_diann_lib.py (python.exe) exited with 1. Its last output: ...", in
  place of "python.exe exited with 1". The full log stays on the Progress screen, and the message
  says so.
- **A DIA-NN library with a modification DIA-NN does not know by itself gets predicted decoys
  (#328, docs/13, "predict_decoys").** A desktop build with methyl (UniMod:34) or trimethyl
  (UniMod:37) variable modifications predicted its targets, because that run declared them
  with `--var-mod`, but the DIA-NN runs after it did not. The re-export of the `.speclib`
  logged "unknown modifications found in the library", and the decoys' prediction printed
  "cannot generate a predicted library without knowing the modification masses", exited 0 and
  re-exported 0 precursors, so the build failed in `import_diann_lib.py` with "no target b/y
  fragment rows survived the filters". `scripts/predict_decoys.py build` now declares every
  modification the decoys carry to both of its DIA-NN runs (`--mod UniMod:<id>,<mass>`, masses
  from the modification catalogue), takes more with `--diann-mod` (repeatable), and stops
  with the accessions DIA-NN named when it refuses to predict, or when the predicted library
  is empty. Without `--keep-unimod`, the decoys' import keeps the accessions the decoys carry,
  where it kept the importer's default set and dropped every other decoy with its target. The
  desktop declares its build's modifications in the re-export too, and an import of a chosen
  `.speclib` declares the whole catalogue. `--mod` only declares a mass: on DIA-NN 2.7 the
  re-exported targets are identical with and without it.
- **`make_reverse_decoys.py` says that its output is not a library to search (#332).** Its decoys
  copy their targets' intensities and the engine cannot tell, so its docstring and a closing
  note on stderr say to run `predict_decoys.py build` on the output first. The importer's
  docstring named the retired shift builder as the next step, and the reverse builder's
  warning about an unmapped modification said to edit a table that is generated from
  `modifications.json`; both give the current step now.
- **`import_diann_lib.py` stops at an unknown or misspelled flag (#332).** It dropped every
  unrecognised `--` argument and every positional after the third, so `--keep-unimods
  4,35,21` imported the default modifications and dropped every phospho precursor without an
  error. It parses its arguments with `argparse` now, exact flag names only; the flags and the
  command lines the desktop and `predict_decoys.py` pass are unchanged.
- **`remap_library.py` writes both tables before it replaces either (#332).** A remap in place, as
  `import_diann_lib.py --remap-fasta` runs one, replaced the fragment table before it wrote
  the precursor table, so a failed write (a full disk) left renumbered fragments beside the
  old precursors and the input library was lost. The fragment-count check runs before the
  replacement as well.
- **`prune_outputs.py` treats `chromatograms_q1.parquet` as the engine's `output.retain` does,
  and records a prune that fails halfway (#332).** The script did not know the ZT Scan cycle-trace
  table, so a directory it pruned kept a table the engine's own tiers remove; a test now
  compares its file lists with `retain.rs`. A removal that failed (a file held open on
  Windows) ended the prune before `pruned.json` was written, so the files already removed had
  no record; they are recorded before the error is raised.
- **Prescreen: a search with a terminal modification rule runs with the tag prefilter
  (docs/34, #357).** The tag alphabet read every modification rule as a residue state, so a variable
  `protein_n_term` or `peptide_n_term` rule (residue `*`, as the desktop's ZT Scan library preset
  sets one) stopped the run after convert with "prescreen tag alphabet: no residue '*'". A
  terminal rule now adds no state, which loses no tag because a terminal modification already
  breaks the trimers over its end residue, and under `unknown_modification = skip` an unknown name
  is dropped as the digest drops it. With `prescreen.low_mz_weight` above 1 (the default is 0.5)
  the pruned fragment-rarity score could fall below the exact score, because the pruning bound
  left the low-m/z weight out; the bound now includes it, and scores at weights up to 1 are
  bit-identical. `prescreen.tags.max_charge` above 2, which a tag key cannot hold, and a
  `prescreen.tags.extra_mods` entry that is not one residue letter and a name (`:Oxidation`
  panicked, `n:Acetyl` meant asparagine) are refused at load. The prefilters before prediction no
  longer warn on every run that all candidates lack a retention-time window, which they lack by
  design there.
- **Prescreen: less memory, same output (#357).** Loading the spectra no longer holds a second copy of
  every MS2 peak; the per-candidate row map, repeat scores, score copy and pre-retrieval copy
  (32 bytes a candidate, about 6.5 GB on a 203M-candidate library) are allocated only when the
  evaluation sample, the repeat bonus, the scores table or tag retrieval needs them; and window
  membership scans only the windows that can hold the precursor. `prescreen::run` returns
  nothing: no caller read its summary, and the report holds the same cutoff and bypass reason.
- **The second pass's consensus retention times stay on the reference run's scale (#354, docs/12,
  "Second pass").** Each run's apexes are mapped onto a reference run by a binned-median curve,
  which extrapolated past its outer bins along the line through the two outer bin medians
  only. On a run sharing a few hundred precursors with the reference a bin holds 2 or 3 of
  them, so that slope can be noise: two near-tied outer bins give a slope of 9.5 and put an
  apex 100 s before the first bin at -653 s, where an entry seen in that run alone would then
  be searched in every run. Each extrapolation slope now runs to the first bin at least 20
  shared pairs inward; from 1,600 shared precursors on that is the next bin, as before. An
  entry accepted experiment-wide but in no single run took its winning row's apex and 1/K0 on
  that run's own scale; both are now moved onto the reference by that run's curve and 1/K0
  offset, as every other entry's are. The empirical library changes only where a run shares
  fewer than 1,600 precursors with the reference or a winning row comes from another aligned
  run: on the three-run ProteoBench Astral entrapment set (66,862 to 67,494 shared, no
  winner-only entry) every table is byte-identical; on eight wells of a single-cell plate (five
  sharing 388 to 1,289, 17 winner-only entries) 53 of 7,808 entries moved, by at most 6.8 s.
  `localise.combine_runs` aligns its runs with the same curves.
- **The native Thermo read ends with its error instead of hanging (`convert.thermo_native`) (#336).**
  When the spectra could not be written part-way through a file (a full disk), the reader
  thread blocked for ever on its full queue, and the conversion neither ended nor reported
  the error. Only an engine built with the opt-in `thermo` feature reads a `.raw` this way;
  a test now drives the same decode into an error.
- **`convert` finds the spectrum count of an mzML whose header runs past 1 MiB (#336).** The count on
  `<spectrumList>` was looked for in the first mebibyte only, and a SCIEX method with more
  than about 1,250 experiments writes it later. The conversion then skipped its truncation
  check and its parallel decode without a word, so a truncated copy of such a file converted
  at exit 0. The header is now read once, up to 16 MiB, for the count and the instrument.
  Converted spectra are unchanged.
- **Smaller convert slips (#336).** The `spectra: decoded MS2` log line gave the size of a memory
  report (2 or 3) as its part count; the configuration reference (docs/24) and the `raw.rs`
  module doc said that the engine reads mzML only, though it reads a diaPASEF `.d` natively
  and, in a `thermo` build, a Thermo `.raw`; and the log line of
  `convert.keep_converted_mzml = false` carried 14 stray spaces. The unused
  `raw::is_thermo_raw` and the test-only copies of the serial spectra decoders are removed,
  and the vendor converter run has its first test: a stand-in converter that fills both
  output pipes, and one that exits 0 without writing a file.

- **`features` refuses a chromatogram read that ends early (#339).** With more than one thread
  each chunk loader decodes its batches one ahead on a helper thread. A panic there (a
  corrupt page, a decoder bug) closed the channel exactly as the end of the table does, so
  the chunk came back short without an error: the missing candidates' PSMs got default
  fragment features and zero extended values, and the stage published the table. A chunk
  with fewer rows than its plan counted is now an error, as it already was for the
  confident-bounds reader.
- **A banded run no longer warns that `bound_from_confident` is set when it is off (#339).** The
  pooled elution bounds were fitted whatever the key, and with it off (the default) every
  run with window groups, the desktop's memory bands included, logged that the key was set
  but had fewer than 20 anchors. The fit now returns at once with the key off; the result
  was already no global bounds.
- **A shadow test that cannot demote is refused (#344).** With the test on (`rescore.shadow_min_shared`
  above 0, the default), a zero or negative `rescore.shadow_ppm` or `rescore.shadow_rt_s`, or
  `rescore.shadow_region = 0`, demoted nothing while the run still reported the test as on. The
  configuration is now refused, and the message names `shadow_min_shared = 0` as the off
  switch.
- **The help of `compete.group_by` and `compete.unique_evidence_min_fragments`, which the
  desktop application's settings show (#344).** The first named `precursor`, a value the parser has
  refused since it became `base_peptide`; the second promised a `unique_fragment_count` feature
  that no build writes, and a fallback that cannot happen. Both now say what the code does:
  the unique evidence is `n_matched_fragments` x (1 - `peak_contested_frac`).
- **Cross-run size factors survive a run with no quantified precursor (#346).** The median-ratio
  factors of the cross-run LFQ were fitted on the features quantified in every run, so one
  blank well or failed injection left none, and every run kept factor 1 with only an info
  line to show it. Such a run now keeps factor 1 with `n_features` 0, the other runs are
  normalised over the features they share, and `quant-lfq` warns, naming the runs, and when
  the factors rest on fewer than 20 features. This changes `lfq_maxlfq.parquet` and its
  precursor and peptide siblings, `lfq_size_factors.tsv`, the `lfq_<run>` columns of
  `proteins.tsv` and the `normalised_<run>` columns of `precursors.tsv` of an experiment with
  such a run; an experiment in which every run quantified a precursor is byte-identical.
- **`proteins.tsv` leaves the `lfq_<run>` cell of a run without the protein group empty (#346).** The
  cross-run matrix holds 0 for a run in which the group has no feature, which is a missing
  value; `precursors.tsv` already printed it empty, and `proteins.tsv` printed `0.0`. The
  Parquet matrix is unchanged.
- **`quant.fixed_scan_halfwidth_scale` no longer subtracts a background measured inside the
  window (#346).** Where a candidate's chosen window covered its whole trace in every run, no flank
  beyond it was measured, and the fragment kept the background measured beyond the narrower
  `fixed_scan_halfwidth` window, inside the wider window it was subtracted from. Such a
  fragment now takes no experiment background (the per-run fallback). Only experiments that
  set the opt-in key change.
- **`quant` refuses `--out-peak-bounds` over one of its inputs (#346)**, as it refuses the other
  outputs (docs/31 F6): given the `--psms-scored` path, it replaced the scored table with the
  peak-window diagnostic. `--psms-extracted` and `--spectra-ms2`, read under the Q1 keys, are
  guarded too.
- **The manifest records `peptide_quant` v4 under `quant.q1_fragments` (#346).** `run` and
  `run-experiment` recorded v2 or v3 for the v4 table quant wrote, with its `q1_quant` column.
- **`quant.window_centre = profile` is refused on a chromatogram table without
  `predicted_intensity` (#346)**, as the rules that rank by prediction are: every prediction read 0,
  and the window was placed on the first fragments in table order. Only an explicit profile
  centre with a rule that does not rank by prediction reached it.
- **The run manifest names the retention-time model that ran (#352).** A run whose multi-head
  calibration was skipped for want of anchors recorded `multihead-80` as its
  `model_identities.rt_predictor`, and a grouped FASTA run without a DeepLC step recorded
  `imported-library`. They now record the base-model re-prediction (`deeplc-<version>-base`),
  or the library's own model (`imported-library` for an imported library, the configured
  `rt_predictor` for a FASTA one). No table changes. docs/33 no longer describes a per-band
  view of the pooled seed that no code writes.
- **Configuration help that contradicted the code (#340, docs/24 and the desktop's settings help
  are generated from it).** `extract.gate_min_score` named `apex_pearson` as the default gate
  mode (it is `window_mean`, one of seven); `extract.emit_candidate_audit` promised a
  `<psms>.audit.parquet` that extraction never writes (the flag gates the audit stage);
  `extract.ms1_rescue` named only the single-scan Pearson gate (it applies under every
  `gate_mode`); `rt_im_train.multihead_calibration` said it cannot be shared across an
  experiment (`experiment.rt_library_scope = first_run_only` shares it);
  `rt_im_train.local_window_anchors` called itself mutually exclusive with
  `adaptive_rt_window` (the adaptive window takes its place); `quant.q_filter = run_psm_q`
  cited a script that does not exist; the diaPASEF support gate went off on 2026-11-19, not
  2026-11-17. docs/02 listed `apex_pearson` and a `train_neg_ratio` of 3.0 as defaults, and
  configs/README.md listed the support gate as on for diaPASEF input.
- **The refusal of `search_seed.q1_deconvolved` together with `count_fragments_once` printed
  runs of spaces in the middle of its message (#340).**
- **A search whose interpreter was found on PATH no longer stops at the start (#340).** Discovery
  stores such an interpreter as its bare name (`python3`), and the second, strict resolution
  in `run` and `run-experiment`, as well as `run-experiment`'s check that every configured
  interpreter exists, tested that name as a file in the working directory: a required role
  (`nn_torch`, `mokapot`, the FASTA predictors) or, in `run-experiment`, a DeepLC found only
  on PATH refused the run with "points at python3, which does not exist". A bare program
  name now counts as found, and a path must name a file (`python::interpreter_missing`,
  used by every such check).

- **`localise`: the experiment temperature can rise past a prior above 8 (#355, docs/36 section
  3b).** The fit's grid of temperatures stopped at 7.95 whatever its prior, and the experiment
  level centres the prior on the run temperature times the square root of the mean number of
  runs summed, which passes 7.95 at roughly 32 to 99 runs. When the decoy residue then showed
  the model over-confident, the fit sharpened the posterior to 7.95 instead of flattening it.
  The grid now reaches eight times a prior above 1; every existing grid point keeps its value,
  so the run level and every experiment fit that stayed below the old top are unchanged.
- **`localise`: an identified site outside the configured rules stays a placement (#355, docs/36
  section 2).** With rules narrower than the library's (an imported library, or `mumdia
  localise --config` with another configuration), the representative's own site was no
  hypothesis, so a peak with one configured residue left was `unambiguous` at 1.0 on a residue
  no row identified (`AGYS[Phospho]PEK` for an accepted `AGY[Phospho]SPEK` with Phospho on S and
  T). The site is now added to its peak's candidate slots, with a warning per modification.
- **`localise`: a modification written as a mass is localised (#355).** A bracket within 1e-3 Da of
  the catalogue mass was taken as the modification and then dropped when more than 1e-6 Da
  remained, so a library writing Phospho as `+79.9663` left every phospho row out of
  `localisation.parquet` and `sites.tsv`, without a warning.
- **`localise.prior_strength` must be above 0 (#355).** At 0 a class with all of its ions present, or
  none, gave a rate of exactly 1 or 0, every hypothesis minus infinity, NaN site probabilities
  and a `localised` call. Such a configuration is now refused.
- **`mumdia localise --experiment-dir --sources` requires `--out-dir` (#355).** In place, a subset
  overwrote those runs' tables and the experiment-level table with a fit on the subset, while
  the manifest still presented them as the whole experiment's.

### Documentation

- **The developer guide states the current defaults (#364).** It said that the library recipe
  fine-tunes DeepLC per run and gates at `apex_pearson` 0.2, that `compete.group_by`
  defaults to `base_peptide` (`precursor`), that match-between-runs is off and a stub, that
  `quant.fragment_selection` defaults to `observed_area`, that the DeepLC fine-tune sets no
  seed, that worker scripts are found in the working directory first, and that
  `DID_NOT_SURVIVE_EXTRACTION` proves a `presence_min_fragments` failure. It now gives the
  shipped recipe (`configs/examples/diann-library.json`), the `peptidoform_charge` and
  `second_pass` defaults, the pattern-fit quantification, the `rng_seed` seeding, the
  config-directory, executable, working-directory order, and the catch-all meaning of that
  audit label. The docs also no longer tell users to export `MUMDIA_NN_SEEDS`,
  `MUMDIA_NN_FOLDS` or `MUMDIA_NN_ITERS`, which the engine overwrites from `rescore.seeds`,
  `rescore.folds` and `rescore.num_iter`. The schema-version tables are merged into one
  registry in docs/15; the rescore sidecar contract, the environment specifications, the
  example configuration list, the Extended feature count and the importer's kept
  modifications match the code. No output changes.

### Security

- **RUSTSEC-2026-0595 (parquet 60.1.0) is audited and ignored, with its reason.** It concerns
  Bloom filters written as plaintext when writing encrypted Parquet. MuMDIA builds parquet without
  its `encryption` feature and never writes an encrypted file, so no MuMDIA output is affected.
- **RUSTSEC-2026-0545, -0547 and -0548 (zip 6.0.0) are audited and ignored, with their reason
  (#329).** They reach the engine on the path of the four zip advisories the audit already
  ignores: a build dependency of `nethost-sys` under the opt-in `thermo` feature, whose build
  script reads the nethost package fetched over TLS with `ZipArchive::by_index`. It reads no
  AES-encrypted entry (-0545), the `legacy-zip` decoders are not compiled (-0547), and it does
  not use `ZipStreamReader` (-0548). Release builds do not enable the feature, and no release
  in the chain reaches the fixed zip 9.0.5. RUSTSEC-2026-0543 (chrono unmaintained) has no
  patched release, 0.4.45 being the latest, and stays a warning that does not fail the audit.
  Neither lockfile changes, so no output changes.
- **RUSTSEC-2026-0594 (cookie 0.18.2, private cookie nonces can repeat in processes that
  fork) is fixed by cookie 0.18.3 in both lockfiles.** The audit on main failed on it.

### Dependencies

- clap 4.6.7 -> 4.6.9 in the engine; rusqlite 0.41.1 -> 0.43.0 (libsqlite3-sys 0.40.0),
  ureq 3.5.0 -> 3.5.2 and zip 9.1.3 -> 9.8.1 in the desktop; docker/login-action 4.7.0 ->
  4.8.0. `THIRD_PARTY_LICENSES.md`, `desktop/THIRD_PARTY_LICENSES.md` and `sbom.cdx.json`
  are regenerated. Supersedes Dependabot #368, #369, #370 and #371.

## [0.14.0] - 2026-11-16

### Added

- **The Windows installer can put the desktop application's analysis components in the
  program folder, shared by every user (#323).** The administrator who runs the installer chooses,
  on a new "Analysis components" page or with `COMPONENTS_SCOPE=user|machine` for a silent
  installation, where the Python environments and ThermoRawFileParser go: each user's own
  folder (`%LOCALAPPDATA%\MuMDIA`, the default and what every earlier release did) or
  `<installation folder>\components` (`C:\Program Files\MuMDIA\components`). In the program
  folder an administrator installs them once and every user runs them without being able to
  change them; the installer can open MuMDIA at Finish to install the required environment at
  once. The choice is recorded in `HKLM\Software\CompOmics\MuMDIA` (`ComponentsScope`), read
  back by the next installation so an upgrade keeps it, and read by the application when it
  starts. The Setup screen says which folder holds the components; there, Install, Update,
  Reinstall and Remove run as administrator through an elevated copy of the application, and
  Windows asks for permission (a declined prompt is explained, with the command an
  administrator can run). `mumdia-console.exe --install-components primary,thermo` (or `all`)
  and `--remove-components` do the same from an elevated prompt or a deployment tool, for a
  scripted installation and after each upgrade. Changes as administrator run one at a time. An
  installation into the program folder keeps uv's interpreter there, copies packages rather
  than hard-linking them, compiles them and the interpreter's standard library, and resets the
  permissions of that environment and the interpreter to the folder's, so every user can read
  them. Libraries, settings,
  setups, caches, temporary files, results, run logs and the DIA-NN path and licence answer
  stay per-user in both modes. The MSI places no components and deletes none, so an upgrade
  leaves them as they are and an uninstall leaves them in place; the Managed data card removes
  them. The user scope is unchanged, and so are the engine, its outputs and configuration
  hashes. `ci/check_msi_scope.ps1` checks the package's tables, and the Windows CI job
  installs it with each choice (desktop/README.md, "Where the components are installed").

- **SCIEX ZT Scan DIA: the traces on Q1 cycles, written for every ZT Scan run, and a separable
  model of each candidate's RT x step patch, opt-in (#318; docs/37_ztscan.md, section 15).** A ZT Scan
  chromatogram interleaves about five Q1 steps a cycle, a sawtooth when drawn. `extract.q1_traces` writes every accepted
  candidate's traces once more with one point per cycle, each fragment's covering steps
  collapsed to their least-squares amplitude under its calibrated Q1 profile at the expected
  centre, into `chromatograms_q1.parquet` beside the chromatograms, with each fragment's Q1
  decision as a `q1_class` column (chromatograms schema 5 in layout 1, 6 in layout 2), for drawing
  and analysis; no stage reads it. `features.q1_separable` fits each row's decision patch as one
  elution profile shared by the fragments times each fragment's calibrated transmission, with an
  amplitude and a floor per fragment, and writes ten `q1s_*` features and per-row lists of the
  profile, its cycles' retention times and each fragment's amplitude, R^2 and interference share
  (psms_extracted v9). `extract.q1_traces` is part of the automatic ZT Scan analysis (`"auto"`: on
  for ZT Scan files, off for every other search, `false` turns it off, as the desktop
  application's cleared "ZT Scan analysis" box does); it changes no other table and costs about 3%
  of a run's wall time and 7.7 GB on a 15 min run, and a ZT Scan search's configuration hash now
  includes it. `features.q1_separable` is opt-in. Both are refused when asked for on any input that
  is not a ZT Scan run, so every other search is unchanged byte for byte. Measured on the K562 ZT Scan run with four NN
  seeds on two libraries: reading elution on cycles instead of the interleaved steps (the
  features, and the apex, the gate and the re-pick) lost 1.2-4.7% of the identifications, which is
  why the cycle traces are a separate table; the separable features are inside the seed spread
  (+0.34% human precursors at a matched entrapment FDP, -0.17% precursors on the human library)
  and quantifying from its amplitudes raised the replicate CV from 0.104 to 0.165, so it is not
  part of the automatic ZT Scan analysis.

- **A library's peptides can be mapped to the proteins of another FASTA (#324, issue #319).**
  `scripts/remap_library.py` replaces the `protein` column of any MuMDIA library, imported or
  FASTA-built, with or without decoys, by the proteins of a FASTA that contain each peptide: I
  and L read as one residue, only at occurrences the digest can produce under a cleavage rule
  (`--enzyme`, default `trypsin_p`, or `--cleavage-rule`; `any` for a non-specific library),
  N-terminal methionine excision and protein N-terminal groups (`[Acetyl]-`) as the digest
  treats them, the proteins `;`-joined in FASTA order. Decoys take their target's proteins;
  peptides the FASTA lacks are dropped with their decoys (`--unmapped keep` writes
  `UNASSIGNED`), and the protein annotations come from the FASTA's headers. A library predicted
  from one database is so searched against another, such as the proteome with contaminants or
  entrapment proteins added or a newer release. `import_diann_lib.py --remap-fasta` does the
  same during an import, and the desktop application's DIA-NN library conversion offers it
  ("Re-map to a FASTA…", under the Search screen's cleavage choice). Without the option nothing
  changes (docs/13, "remap_library").
- **A spectral library and a predicted library can be searched as one (#325, issue #320).**
  `scripts/merge_libraries.py` merges an empirical library (such as one a DIA-NN search wrote,
  imported) with a predicted one: every predicted entry, with the empirical spectrum,
  retention time and 1/K0 where the empirical library has the entry (`--precedence`), the
  entries only the empirical library has added, the empirical retention times mapped onto the
  predicted scale by a monotone curve through the shared entries (`--rt calibrate`), ids,
  counts and fragment cardinality recomputed, and the decoys of the merged targets rebuilt as
  reversed sequences whose spectra DIA-NN predicts, each trimmed to its target's fragment
  count. The desktop application offers it as a third spectral-library input, "Spectral
  library + predicted library". It is opt-in and its reported FDR is optimistic when the
  empirical library carries false identifications: on the E. coli + human entrapment run the
  merged library reported 5.2% more precursors at q 1% at a measured FDP of 1.43% (the
  predicted library alone: 1.00%), and 0.8% fewer at a measured FDP of 1% (docs/13,
  "merge_libraries").

### Changed

- **The desktop application pins visDIA at 0ce3224, which reads the ZT Scan cycle traces from
  `chromatograms_q1.parquet`** (#321, CompOmics/visDIA#16). Under `extract.q1_traces` the engine
  writes a ZT Scan run's traces on Q1 cycles to `chromatograms_q1.parquet` beside
  `chromatograms.parquet` (`second_pass/<run>/` for a second pass), and `chromatograms.parquet`
  keeps the per-step traces. The precursor page draws the engine's cycle values from that
  table, with the per-step samples behind them on request and each fragment's `q1_class`. A
  candidate the table does not hold, and every run without it, keeps the viewer's own
  collapse of the steps.

### Fixed

- **timsTOF: m/z from the run's `MzCalibration` model (docs/35_diapasef.md, "The native reader"; #322).**
  The native diaPASEF reader converted TOF to m/z with a square law fitted to the acquisition range
  bounds, which ignores the quadratic term and the m/z offset of Bruker's calibration. Where these are
  not zero the error depends on m/z: -98 ppm at m/z 300 to -11 ppm at 1,200 on the 2020 timsTOF Pro
  single-cell runs of the benchmark collection, +30 to +8 ppm on a 2021 timsTOF Pro HYE set, -31 to
  -6 ppm on a 2022 DIA-ME set, -22 to -25 ppm on a 2024 timsTOF SCP immunopeptidomics set; 0-4 ppm
  on Ultra and Ultra 2 files. The reader now solves the calibration model per run.

- **The desktop application no longer stops responding on the Setup screen (#323).** Its status
  commands ran on the thread that draws the window: the components' status starts Python up
  to nine times, the managed-data card walks every file of the environments, and the Thermo
  and DIA-NN checks run those programs. The screen polls the first every 900 ms while
  anything installs or is tested, and a new call started before the last had finished, so
  calls piled up and Windows reported the window as not responding, for minutes after three
  environments had been installed; clicking between tabs quickly did the same. These four
  commands now run off that thread, and the screen runs each refresh one at a time: a
  request made while one runs gives one more run after it.

## [0.13.0] - 2026-11-12

### Added

- **Setups in the desktop application: a search setup saved under a name, or to a file
  (#314, issue #297).** The Setups card on the Settings screen keeps the current setup in My setups
  (load, rename, save to a file, delete) or saves it to a file of the user's choice, and
  loads one from a file, so a setup for phospho and one for label-free data can be kept side
  by side, moved to another computer or sent to a colleague. A setup holds the Search
  screen's choices (search space and library source, digest, modifications, experiment mode
  and normalisation, prescreen, bands, the ZT Scan analysis and a typed Q1 half-width) and the
  Settings screen's engine settings as the preset they start from plus the changes to it. It
  leaves out what belongs to a dataset or a computer: files, folders, conditions, thread
  counts, and the engine settings that name programs and caches or limit the computer's
  processors and memory, which loading keeps as the receiving computer's own; an interpreter
  path is carried as `"auto"`, because a search that needs an interpreter cannot do without
  one. The
  file is JSON with a format id and a format version (`mumdia-desktop-settings`, version 1)
  and a migration step per later version, so a file saved now keeps loading. Loading checks
  the setup first and lists what it would change before Apply: a value this version cannot
  use refuses it, naming the field, and a setting it does not know, or from a newer version,
  is listed and left out. Loaded on a fresh profile, a setup gives a search the same
  configuration as on the computer that saved it (desktop/README.md, "Setups"). "Save and
  use" with nothing changed from the preset now uses the preset itself.

### Changed

- **The desktop application pins visDIA at 36eef08, which shows SCIEX ZT Scan DIA runs**
  (#316, CompOmics/visDIA#15). The pinned viewer refused a ZT Scan run's `spectra_ms2` v3 and
  `psms_extracted` v6 and v8, so its precursor page had no spectra and drew each XIC through
  every Q1 step, a sawtooth. The precursor page of a ZT Scan run now draws each XIC as one
  value per Q1 cycle, the transmission-weighted collapse of the cycle's steps that
  `quant.q1_fragments` uses, with the steps faint behind it or alone on request; it marks
  each fragment with the engine's Q1 decision (`q1f_frag_class`) and adds a Q1 sweep card:
  each fragment's retention time x Q1-step patch around the apex with its expected, fitted
  and own Q1 centres, the Q1 profile of the shown cycle against the calibrated transmission
  with the precursor's own isotopes in MS2, and the engine's `q1f_*` columns. Every other run
  is shown as before. An existing visDIA environment is reported outdated and the Setup
  screen offers the update (env/console-visdia-requirements.txt).
- **`peptides.tsv`, `precursors.tsv` and `proteins.tsv` end with `protein_ids`,
  `protein_names` and `genes` with or without annotations (#315, issue #299).** Without annotations
  their cells are empty, with a warning, where from 0.10.0 to 0.12.0 the columns were left
  out: the files have one layout whatever the library, and a search without annotations is
  never silent. A FASTA search, which always has them, writes the same bytes; a library
  search without them gains three empty columns.
- **The library importer and the decoy builders write no `protein_annotations.parquet`
  beside the library they write (#315)**; the annotations are in its precursor table. A side table
  found beside the output, which belongs to another library, is removed, as before. The
  engine still reads a side table beside a library imported from 0.10.0 to 0.12.0, and a
  FASTA search and a FASTA-built library still write theirs. `--annotations <path>` on the
  importer still writes the side table, now in addition to the columns.
- The manifest records a search's annotation table with the producer `library-columns`
  when it was read from the library's columns (`library-input` remains a copied side
  table, `digest` a FASTA search's own) (#315).

### Fixed

- **A search from a spectral library has its protein accessions, entry names and gene names
  wherever the library goes (#315, issue #299).** The annotations lived only in
  `protein_annotations.parquet`, found beside the library's precursor table, so a library
  whose two tables were copied without it, or one imported before 0.10.0 (a library the
  desktop application had cached among them), gave TSVs without the `protein_ids`,
  `protein_names` and `genes` columns, and nothing said so. An imported library now carries
  them in three optional columns of its own precursor table, `protein_ids`,
  `protein_names` and `genes`, which give every precursor the annotation of its `protein`:
  `scripts/import_diann_lib.py` writes them from DIA-NN's `Protein.Ids`, `Protein.Names` and
  `Genes`, as it wrote the side table; the decoy builders (`make_reverse_decoys.py`,
  `make_shift_decoys.py`, `predict_decoys.py`) keep them on every target and copy them onto
  its decoy, and write them from the side table beside an input imported before; and
  `augment_library.py` names the peptides it adds from the FASTA. `run`, `run-experiment` and
  `mumdia report` take the annotations from `--lib-annotations` / `--protein-annotations`
  (which now also accept an annotated library precursor table), else the library's columns,
  else the side table beside it; without any, the search warns when it starts and again at
  its report and records `protein_annotations_missing` (the library and the warning) in its
  manifest. The columns are read from the target rows when the report is written and never
  by a search stage, so every identification, q value and quantity is the same: a smoke arm
  searches one library with and without them and finds byte-identical scored and quant
  tables. A FASTA search, and its library, are unchanged byte for byte (docs/15,
  "protein_annotations").
- **`import_diann_lib.py --fasta <path>` fills what a DIA-NN library leaves empty (#315)** (a gene
  DIA-NN did not parse, a library without `Genes`) from the FASTA headers, matching each
  protein's members and accessions to a header's first word, accession or entry name, and
  keeps every value the library gives. The desktop application's library build passes the
  FASTA it predicted from; an import of an existing library has none and needs none.

## [0.12.0] - 2026-11-11

### Added

- **`convert.isolation_half_width` reads SCIEX ZT Scan DIA (#304).** The SCIEX MS Data Converter
  writes every Q1 bin of a ZT Scan DIA (scanning-quadrupole) run as an MS2 spectrum that names
  its target m/z and no window offsets. With the key set to half the method's Q1 window (1.9
  m/z for 3.8), each such spectrum is read as `[target - h, target + h]`, in the f32
  arithmetic the mzML reader applies to explicit offsets, so the spectra are the ones a rewrite
  of the file that only adds the offsets gives. On a ZenoTOF 8600 K562 run that is 663
  overlapping windows and 97,401 precursors at 1% (97,171 from such a rewrite). Unset by
  default, which since #313 reads a ZT Scan file with the half-width its isolation census
  suggests (Changed, below), and then omitted from the canonical configuration; recorded in the
  spectra reports when set (docs/04_convert.md, "SCIEX ZT Scan DIA").
- **A footprint guard in extract (`extract.max_footprint_gib`, #304).** Before anything is probed,
  extract estimates the fragment-peak matches its hit store will hold at once, from a counted
  sample of peaks against fragments for every window, and refuses an extraction that passes
  the ceiling, naming an all-ion layout when one window holds the run. Unset is `auto`, the
  machine's physical memory (looked up once the estimate passes 4 GiB); `0` turns it off. The
  estimate is logged on every run and was 0.48 to 0.99 of the matches collected on Orbitrap,
  Astral, diaPASEF, banded immunopeptidomics and ZT Scan layouts, at most 4.1 GiB on them, and
  7,226 GiB for a ZT Scan run read as one all-ion window (docs/09_extract.md, "The footprint
  guard"). Not part of the canonical configuration.

- **A model of the quadrupole sweep for scanning-quadrupole spectra, opt-in (#305).** For SCIEX ZT
  Scan DIA read with `convert.isolation_half_width`, where every Q1 bin is a window of its own:
  `extract.q1_cycles` sums a candidate's bins of one cycle into one chromatogram point at the bin
  nearest its precursor; `extract.q1_profile` writes the Q1-profile evidence of every accepted
  row (psms_extracted v5: `q1_corr`, `q1_offset`, `q1_frag_sd`, `q1_bin_frac`, the matched
  intensity across the covering bins of the apex cycles against the trapezoid a window swept
  over one step transmits); `extract.q1_gate_max_offset` gates on the profile centroid; and
  `features.q1_features` gives the four columns to the classifier. Refused on any other
  isolation layout and on spectra with 1/K0; every key is off by default and omitted from the
  canonical configuration, so every other search is byte-identical. On one ZenoTOF 8600 run
  the profile features gained 0.4% precursors (four NN seeds), and 0.1% human precursors on an
  entrapment library at a combined FDP of 1.32% against 1.39%, while summing the bins lost
  about 14%, so all of them stay off (docs/09_extract.md, section 10).
- **spectra_ms2 v3: the Q1 sweep of a scanning-quadrupole run (#306).** When
  `convert.isolation_half_width` widens the spectra of a SCIEX ZT Scan DIA run, convert records
  each MS2 spectrum's cycle and its step in the cycle (`q1_cycle`, `q1_step`, appended last);
  the window columns stay as read. Every other source, and a file that carries its offsets
  whatever the key, is written byte for byte as before (v1 or v2). On a ZenoTOF 8600 K562 run:
  3,238 cycles of 663 steps, every step with one target in every cycle. Readers select columns
  by name; `spectra::load_q1_sweep` reads the two (docs/04_convert.md, `spectra_ms2.parquet`).
- **`rt_im_train.q1_calibrate`: the Q1 calibration of scanning-quadrupole spectra (#306; automatic
  for ZT Scan files, #313).**
  From the confident seed PSMs, each strong fragment's Q1 centre over the steps around its
  elution apex against the centre of the quadrupole's transmission summed over the precursor's
  isotopes (Poisson-averagine abundance times the chance the fragment stays monoisotopic); the
  window-centre offset fitted as a smooth function of precursor m/z (and of fragment m/z and
  retention time when they narrow the residuals), with the effective half-width and edge
  width, written to `cal.json` (`q1_calibration`, version 1) with the residual distribution in
  steps. Nothing reads it yet, so every other artifact is unchanged. On the ZenoTOF run the
  target is the window's centre (not an edge), the residual median moved from -0.108 to +0.003
  steps and the MAD from 0.188 to 0.158 steps, the offset falls from +0.24 m/z at 395 m/z to
  -0.06 m/z at 900 m/z, and the window is wider and softer than its nominal 3.8 m/z: whole
  within 0.57 m/z of its centre and nothing beyond 4.56 m/z (docs/08_rt_im_train.md, section
  4h). Omitted from the canonical configuration unless on.
- **Per-fragment Q1 decisions for scanning-quadrupole spectra (`extract.q1_fragments`, #307;
  automatic for ZT Scan files, #313).** For every library fragment of every accepted row of a SCIEX ZT
  Scan DIA run, extract reads an RT x step patch (the seven cycles around the apex, the steps
  the calibrated Q1 window reaches plus two either side, every step kept apart), fits one Q1
  centre and width shared by the fragments, and calls each fragment `belongs`, `interfered`
  or `absent` by its own centre, residual and 2D correlation against tolerances that
  `rt_im_train.q1_calibrate` learns from the confident seed PSMs (`cal.json`
  `q1_calibration.fragment_decision`), iterating the consensus once. psms_extracted v6 carries
  a summary (`q1f_*`) and the per-fragment classes, offsets, residuals and 2D correlations
  (`q1f_frag_*` lists in library order). Needs `rt_im_train.q1_calibrate` and spectra_ms2 v3;
  `mumdia extract` takes the calibration as `--q1-cal` (docs/09_extract.md, section 12).
- **`features.q1_fragment_features` (#307; automatic for ZT Scan files, #313)**: eight features from the decision (fragments
  that belong and their predicted-intensity share, the interfered intensity share, the
  median and spread of the fragments' Q1 offsets, the 2D correlation of the fragments that
  belong, the shared fit's residual and centre), appended last under `extended`; the
  feature schema id changes only with it on (docs/10_features.md).
- **`retrace.q1_repick` (#307; automatic for ZT Scan files, #313)**: the ZT Scan analogue of `retrace.repick`, run inside
  extract: the apex moves to the 2D apex (cycle, and the step nearest the fitted Q1 centre) of
  the peak whose fragments that belong agree best with the library, among extract's apex and
  the next peaks of its count profile, when at least three belong there.
- **`rescore.shadow_q1` (#307; automatic for ZT Scan files, #313)**: the shadow test on a sweep co-isolates by precursor m/z
  (closer than twice the calibrated window's reach) and counts each shared fragment by where
  its Q1 signal sits: nothing when absent or centred on the candidate, all of it when centred
  on the lender or when Q1 cannot separate the two, the two-component split in between
  (docs/11_compete_rescore_fdr.md). On a ZenoTOF 8600 K562 run the four keys together gave
  +3.0% precursors (four NN seeds) and +3.2% human precursors on an entrapment library at the
  base arm's measured FDP, whose value at a reported 1% fell from 1.39% to 1.22%, and +2.3%
  in a three-run experiment; the decision with its features +1.5%, the re-pick +1.5 points on
  top, the shadow term nothing beyond the seed spread. Every key is off for every search but a
  ZT Scan search (#313) and then omitted from the canonical configuration, so every other search
  is byte-identical.
- **`extract.ms1_calibrate = "surface"` and `extract.prec_tol_auto`, opt-in (#306).** The
  surface fits the seed anchors' MS1 error as an additive smooth function of precursor m/z and
  retention time and centres every MS1 read on the offset at its own m/z and retention time;
  `prec_tol_auto` sets `extract.prec_tol_ppm` to three robust standard deviations of the
  calibrated residuals (1-15 ppm). `true` and `false` keep their meaning and the configuration
  hash. On the ZenoTOF run the MS1 error was +2.84 ppm with a robust SD of 2.67 ppm, drifting by
  about 1 ppm over the gradient and 0.8 ppm over m/z; the surface removed the drift (2.61 ppm)
  and the tolerance came out at 7.2 ppm, against the 3 ppm default that holds two thirds of the
  anchors' MS1 peaks there (an Orbitrap AIF run: 0.93 -> 0.80 ppm, 2.2 ppm). Together with the
  Q1 calibration they gave +0.46% precursors (mean of four NN seeds, 97,317 -> 97,765) and
  +0.19% human precursors on an entrapment library at a combined FDP of 1.40% against 1.39%
  (docs/09_extract.md, section 11). Recorded in the extract report when set.
- **Quantification of ZT Scan DIA traces by Q1 cycle, from the fragments that belong, opt-in
  (`quant.q1_fragments`, #308).** A ZT Scan trace interleaves about five Q1 steps per cycle, 1.3 ms
  apart, so the trapezoid weighed the edge steps and the fixed window of seven samples spanned
  about 1.4 cycles. Under the key, quant collapses every fragment trace of an accepted
  candidate to one value per cycle (the least-squares amplitude of the cycle's steps under the
  calibrated isotope-envelope transmission, `quant.q1_step_weights`, or their mean), and leaves
  the fragments that do not belong (`extract.q1_fragments`, which it needs) out of the window
  centre, the top-N ranking and the pattern fit when at least `quant.q1_min_belonging` (3)
  belong; `quant.q1_integration = elution_fit` integrates under a fitted Gaussian elution
  profile instead of the trapezoid. peptide_quant v4 records each row's outcome (`q1_quant`).
  `run` and `run-experiment` pass the run's psms_extracted and spectra; `mumdia quant` takes
  `--psms-extracted` and `--spectra-ms2`. On three K562 replicates (second pass, the phase-2
  keys, the same identifications in every arm) the median replicate CV of the normalised
  precursor quantity fell from 0.273 to 0.120 and that of the MaxLFQ proteins from 0.111 to
  0.054, at unchanged completeness; collapsing without leaving fragments out gave 0.106, a
  window of 15 interleaved samples without the key 0.107, and the elution fit 0.133. The gain
  is the retention-time span; whether leaving out interfered fragments removes ratio bias needs
  known-ratio ZT Scan data, which could not be converted, so every key stays off
  (docs/12_quant_lfq_align_mbr_report_audit.md, "Quantification from the fragments that
  belong").
- **The MS1 isotope-envelope feature family, opt-in (`features.ms1_envelope`, #308).** Extract reads
  the precursor's isotopes M-1 to M+4 and the half-spacing positions in the five MS1 scans
  around the apex at the calibrated MS1 m/z (psms_extracted v7), and the features stage derives
  nine `ms1e_*` features: the envelope's agreement with averagine, the isotopes found in a row,
  the M-1 and half-spacing shares, the isotope spacing error, the monoisotopic m/z error after
  calibration, the mean isotope index against averagine and, under `extract.q1_fragments`, the
  fitted Q1 centre against the centre the observed envelope predicts; appended last under
  `extended`, the schema id changing only with it on. Refused on 1/K0 spectra and grouped runs.
  On the ZenoTOF 8600 K562 run, with the phase-2 keys, it changed nothing beyond the seed
  spread (four NN seeds: +0.01% human precursors at a matched entrapment FDP, +0.05% precursors
  on the human library), so it stays off (docs/10_features.md, "ms1_envelope").
- **`mumdia quant --cross-run-pattern-from` (#308).** Refits the pattern dispersion on the given
  tables (the background-subtracted exports), which is what `run-experiment` does, so a
  quantification repeated with `mumdia quant` on an experiment's scored tables reproduces the
  experiment's.
- **The quantification window in Q1 cycles (`quant.q1_cycle_halfwidth`, #309; 4 for ZT Scan
  files automatically, #313).** On spectra
  that record a scanning quadrupole's sweep (spectra_ms2 v3), the fixed window's half-width is
  the key's cycles times each candidate's samples per cycle (the median count of its trace's
  samples in one cycle, located in the sweep by retention time), or the key itself on the cycle
  traces of `quant.q1_fragments`; every rule that reads the window reads it. On any other run
  `fixed_scan_halfwidth` applies, and the quant report records which (`q1_cycle_window`). On
  three ZenoTOF 8600 K562 replicates (the same identifications in every arm) the median replicate
  CV of the normalised precursor quantity is 0.273 at the default window and 0.116 / 0.107 /
  0.102 / 0.101 / 0.094 at 2 / 3 / 4 / 5 / 6 cycles; 4 cycles reproduce a 20-sample window to
  the last digit. Omitted from the canonical configuration while off, refused without the
  scan form of the fixed window and with `fixed_scan_halfwidth_scale`; `run` and
  `run-experiment` pass the spectra, `mumdia quant` takes `--spectra-ms2`. Whether the wider
  span adds interference bias needs known-ratio ZT Scan data (docs/37_ztscan.md, section 6).
- **`retrace.q1_repick_peaks`, a bound on the peaks the ZT Scan re-pick compares, opt-in (#309).**
  `retrace.q1_repick` decides every count-profile peak it compares in full, which is most of
  the extraction time it adds. The key (default 5, the setting it was measured with) bounds
  them, strongest first; 0 only moves the apex to its own peak's 2D apex. Measured on the
  ZenoTOF 8600 K562 run with four NN seeds per arm: at 2, extract takes 28% less time for 0.16%
  fewer human precursors at a matched entrapment FDP and 0.50% fewer on the human library; at
  0, 37% less for 1.2% and 1.1% fewer. Omitted from the canonical configuration at its default
  (docs/37_ztscan.md, section 8).
- **`mumdia peak-census` says how convert reads each MS2 isolation window (#309).** For an mzML the
  census now carries an `isolation` block: spectra with offsets, without isolation and with a
  target and no offsets; whether `convert` refuses the file without
  `convert.isolation_half_width`, the targets' layout (count, range, step, cycle time) and, for
  a scanning quadrupole such as SCIEX ZT Scan DIA, a half-width to start from (five steps: 1.9
  m/z for the 0.7614 m/z steps of the measured method), by the rule `convert` refuses with
  (docs/37_ztscan.md, section 2).
- **The desktop application recognises SCIEX ZT Scan DIA files (#309).** Every selected mzML is
  checked with the engine's isolation census when it is added. A file `convert` would refuse for
  want of a Q1 half-width gets a card on the Search screen that says what the file is and why,
  fills in the suggested half-width (a typed value is kept) and offers the ZT Scan recipe on top
  of the chosen preset when every selected file is a ZT Scan run; a search with such a file and
  no half-width is not started, and the recipe is refused with bands.
- **The desktop application runs the ZT Scan analysis for ZT Scan files and gives their library
  the ZT Scan search space (#313).** The SCIEX ZT Scan DIA card's checkbox, "ZT Scan analysis
  (recommended)", is ticked whenever every selected file is a ZT Scan run, until the user ticks or
  clears it; the card, and so the checkbox, never appears for any other file. The engine runs the
  analysis for these files by itself (Changed, below), so the console writes none of its keys
  while the box is ticked, and writes every one of them off when it is cleared; it writes the
  half-width only when the user typed one. While the analysis is on, the Search space card holds the library
  settings measured for these runs (docs/37_ztscan.md, section 11): charges 1 to 4, lengths 6
  to 40, methionine oxidation and protein N-terminal acetylation as variable modifications, at
  most two a peptide, and precursors inside the range the files sweep (the lowest target minus
  the half-width to the highest plus it, rounded outward, following the half-width), so a
  library built from a FASTA, whichever predictor builds it, the size estimate and the
  library cache key follow them, and a note under the checkbox says what was set. When the
  analysis goes off they are taken back, except a value the user edited since; the two
  modifications are added to the user's choice and never saved as their preference. The
  library build passes `--keep-unimod 1,4,35` to both the import and the decoy prediction for
  that selection, so no N-terminally acetylated precursor is dropped. When deamidation of N or
  Q is selected for a ZT Scan run, the card says why to leave it out (docs/37_ztscan.md,
  section 13).
- **A ZT Scan recipe and guide (`configs/examples/ztscan.json`, docs/37_ztscan.md, #309).** The
  imported-library recipe plus the keys that measured positive on the K562 runs:
  `convert.isolation_half_width` 1.9, `rt_im_train.q1_calibrate`, `extract.q1_fragments`,
  `features.q1_fragment_features`, `retrace.q1_repick`, `rescore.shadow_q1` and
  `quant.q1_cycle_halfwidth` 4. Measured on REP01 with four NN seeds: +3.0% precursors and +3.2%
  human precursors at a matched entrapment FDP, whose value at a reported 1% falls from 1.39% to
  1.22%; replicate CV 0.102 against 0.273. The guide routes every layer to its mechanism,
  records what each measured, the gate on the fragments that belong that was measured and not
  added (it removes 11-26% of the accepted precursors, mostly real ones), where time and memory
  go, the refusals and what is open: a second acquisition, which needs a vendor-licence
  decision, and known-ratio data. As released, the recipe's keys are automatic for ZT Scan files
  (Changed, below), and the recipe writes them out explicitly. It also sets the
  feature families of #311 and #312, and the guide gains the library settings for these runs
  (section 11: charges 1-4 and lengths 6-40 with protein N-terminal acetylation and two variable
  modifications gave +3.5% precursors and +4.1% human precursors at a matched entrapment FDP;
  charge 5 added 158 precursors at an entrapment FDP of 11.5%, two missed cleavages -1.0%, a
  tighter fragment tolerance -1.4% to -2.6%, and shadow demotion off raised the measured FDP
  from 1.22% to 1.44%), why N/Q deamidation must be left out on ZT Scan (section 13: its +0.984
  Da aliases the 13C isotope the Q1 window passes, so a deamidation search reported 179,509
  precursors, half of them aliases of co-eluting unmodified peptides, at a decoy and entrapment
  FDP that read as valid, with 11% fewer peptides and 7% fewer protein groups) and the recipe as
  released, measured (section 12): with that library, four NN seeds, 105,788 precursors on the
  human library and 103,327 human precursors at a combined entrapment FDP of 1.22% (100,971 at
  1.0%, 1.15-1.18% at a reported 1%); the three runs as one experiment 119,932 precursors,
  115,986 per run on average, replicate CV 0.104. The sensitivity rescore (`rescore.folds` 5,
  `rescore.train_margin_frac` 0.75, `rescore.seeds` 3) adds 0.8% on top, beyond the seed spread,
  for two to six times the rescore time, and is documented as an option for a final pass rather
  than set.
- **Three scanning-quadrupole feature families (`features.q1_precursor`,
  `features.q1_multiscale`, `features.q1_deconvolved`, #311; automatic for ZT Scan files,
  #313).** On a ZT Scan run under
  `extract.q1_fragments` (psms_extracted v8, appended last): the unfragmented precursor's
  isotopes read in the MS2 steps of the decision's patch, each at its own Q1 position (eight
  `q1p_*` features: presence, intensity share, the isotopes' Q1 shift and residual, the
  fragments' correlation with the precursor's Q1 profile, the belonging count referenced to it
  and its distance from the fragments' centre); the fragments' Q1 profile similarity to the most
  intense fragment's, their consensus shape against the transmission and the strongest
  fragment's centroid over 3, 7 and 11 steps (nine `q1m*` features, twelve with the precursor);
  and every MS2 peak's Q1 centroid along the sweep against the expected Q1 centre of the
  fragment it matches, at the apex (five `q1d_*` features). Measured on the ZenoTOF 8600 K562
  run with four NN seeds per arm: the three together +0.76% precursors (100,664 against 99,902)
  and +1.38% human precursors at a matched entrapment FDP (98,841 against 97,493), beyond the
  seed spread on both libraries, the measured FDP at a reported 1% 1.21-1.30% against
  1.25-1.31%. The deconvolved evidence carries most of it; the three are added to
  `configs/examples/ztscan.json` (docs/37_ztscan.md, section 10).
- **Q1-deconvolved evidence in the seed and in extract, opt-in (`search_seed.q1_deconvolved`,
  `extract.q1_deconvolved`, #311).** Every MS2 peak of a ZT Scan run is given the Q1 centroid of its
  trace along the sweep (`stages::q1dec`: mutual-nearest peaks of adjacent steps of one cycle,
  split at valleys; about 6 s and one byte a peak, never written), and the seed or extract counts
  a peak for a candidate only near the candidate's expected Q1 centre (the seed within two steps
  of the nominal one, extract within the tolerance the Q1 calibration learns from the confident
  seed PSMs against the decoy seeds, `q1_calibration.deconvolution`). Measured to lose
  identifications in every form: -2.5% (seed), -25.6% (extract, learned 1.0-step tolerance),
  -8.4% at 2 steps, -38% (both); a real fragment's trace merges with other ions of its m/z, so a
  hard count removes real evidence with the interference. Kept off and out of the recipe
  (docs/09_extract.md, section 14).
- **A Q1-consistency feature family for ZT Scan DIA (`features.q1_consistency`, #312; automatic
  for ZT Scan files, #313).**
  The per-fragment Q1 decisions of `extract.q1_fragments` read against each fragment's
  expected Q1 centre rather than the centre the candidate's fragments share, which an
  interferer can pull away so that none belongs: sixteen `q1c_*` columns appended last under
  `extended` (consistent fragments, with and without the 2D-correlation floor; their predicted
  and observed shares; entropy and cosine similarity of their elution-peak sums to the
  prediction; graded and soft variants of the cut; their mean 2D correlation; the weighted and
  top-3 offsets), with the run's learned decision tolerances (`mumdia features --q1-cal` for a
  standalone run). When the competed table carries them, four of the columns join the rescore
  prefilter's default list. Found by an information-gap analysis at a matched classifier score
  and screened against fifteen other candidate families; measured on REP01 with four NN seeds:
  +2.28% human precursors at a matched entrapment FDP (+2.97% with the prefilter columns),
  +1.85% precursors on the human library (+2.48%), the measured FDP at a reported 1% falling
  from 1.28% to 1.20%. In `configs/examples/ztscan.json`; omitted from the canonical
  configuration unless on (docs/10_features.md, docs/37_ztscan.md section 5).

### Changed

- **The ZT Scan analysis is automatic for ZT Scan files (#313).** By the user's decision for
  this release, a search of SCIEX ZT Scan DIA files runs the analysis by default, whatever
  configuration it starts from, and no other search does. `run` and `run-experiment` read the
  head of every input once, before the configuration is hashed (spectrum metadata of the first
  10,000 spectra, streamed without the file's index), and an input is a ZT Scan run when the
  isolation census `convert` refuses by calls its MS2 spectra a scanning quadrupole that names
  its targets alone. The keys of the analysis (`rt_im_train.q1_calibrate`,
  `extract.q1_fragments`, `features.q1_fragment_features`, `q1_precursor`, `q1_multiscale`,
  `q1_deconvolved` and `q1_consistency`, `retrace.q1_repick`, `rescore.shadow_q1`) take `"auto"`,
  `true` or `false`, and `quant.q1_cycle_halfwidth` and `convert.isolation_half_width` a value,
  `"auto"` or `null`; automatic is the default. They resolve on (4 cycles; the census's
  half-width, five steps of the sweep) when every input is a ZT Scan run, unless the
  configuration rules a key out (window groups, `extract.q1_cycles`, a feature set other than
  `extended`, the re-pick's and the shadow test's exclusions, a key it needs set to `false`; a
  warning names each), and off for every other search, which then leaves them out of the
  canonical configuration and is byte-identical to `0.11.1` (every table of seven standard sets).
  The imported-library recipe resolved on a ZT Scan run has exactly the configuration of
  `configs/examples/ztscan.json` and writes its tables byte for byte. An explicit `true` on a
  search without ZT Scan input, or in an experiment that mixes ZT Scan and other runs, is
  refused before any work, naming the keys; a mixed experiment resolves every key off, with a
  warning that recommends separate searches, and still reads its ZT Scan files with the
  half-width. A file that names its targets alone in another layout is refused up front unless
  `convert.isolation_half_width` is set. `mumdia convert` reads a ZT Scan file with the census's
  half-width; every other standalone stage reads `"auto"` as off. A library built from the FASTA
  keeps the search space its configuration states, and `run` names each library setting
  measured for ZT Scan that differs. Measured on one acquisition with entrapment; a second
  acquisition and known ratios are still owed (docs/37_ztscan.md, "Automatic for ZT Scan files",
  sections 12 and 14).

### Fixed

- **An MS2 spectrum with an isolation target and no offsets is no longer read as all-ion (#304).**
  convert used to give such a spectrum the window 0 to 1e6 m/z, so a ZT Scan DIA run became one
  isolation window holding every spectrum, and extract grew past 521 GB before it was killed. A
  file whose target-only spectra name more than one target is now refused without a half-width,
  once 10,000 of them have been read or at the end of the file, with the layout described (a
  scanning quadrupole: many distinct targets repeating every cycle in steps finer than any
  window) and the key that reads it; since #313 a scanning quadrupole is read with the half-width
  its census suggests. A file in which they all name one target keeps the all-ion reading, with
  a warning.
  Every file with offsets converts byte-identically (checked on an Orbitrap DIA mzML).
- **The instrument is read from the instrument configuration (#304).** The header parser took the
  first parameter of the whole parameter group list, which on a SCIEX MS Data Converter file is
  one of 1,328 spectrum groups, so a ZenoTOF 8600 read as "MS1 spectrum (MS:1000579)". The model
  now comes from the configurations and the groups they refer to, spectrum-level terms are
  skipped, a model in a group no configuration names is still found, and the header is read
  up to `<run>` (at most 16 MiB). The 17 other mzML layouts of the benchmark collection read as
  before.

### Security

- **rustix 1.1.6 (#311, #312)** (RUSTSEC-2026-0486: rustix 1.1.4's xattr functions mark
  unwritten bytes as initialised when given a zero-length buffer). Lockfile only; rustix is not
  in the engine's default build graph.

## [0.11.1] - 2026-11-10

### Changed

- **CI takes less time per push (#302).** The `build + test` jobs only test: the shipped
  profile is still built by the smoke job on Linux and Windows and, for every target, by the
  release workflow before it publishes. Each job keeps its own dependency cache, keyed on the
  toolchain as well as the lockfile, and `ci/ci_scope.sh` lets a job skip its steps when a
  change touches nothing it checks while it still reports under its name, so the required
  checks are unchanged. `cargo audit` and the desktop bundler are pinned and cached, the MSI
  build is retried when only the bundler's download failed, and pushes to `main` no longer
  cancel one another. Nothing that is built or shipped changes.

### Fixed

- **The desktop's Normalisation choice sits under "One experiment" (#298).** With several
  spectra files selected, the Normalisation selector, its note and the Conditions button came
  after both run-mode options, under the text of "Search each separately", and read as part of
  it. They are now inside the One experiment option, directly under it and above Search each
  separately, indented as that option's settings, and shown and enabled only while One
  experiment is selected for several files. No normalisation setting is sent for separate
  searches, as before.

### Security

- **RUSTSEC-2026-0459 (`libsqlite3-sys` 0.30.1, SQLite CVE-2026-119375) is fixed by patching
  the diaPASEF reader (#301).** The engine linked SQLite 3.46.0, bundled by `libsqlite3-sys`
  0.30.1, which reads uninitialised page-cache memory when a database is opened alongside a
  crafted `-wal` file of another page size; it now links SQLite 3.54.1 through
  `libsqlite3-sys` 0.39.1 and `rusqlite` 0.41.1. The old SQLite came in through timsrust
  0.4.2, which requires `rusqlite` 0.32, and no timsrust release MuMDIA can take requires a
  fixed one, so timsrust 0.4.2 is vendored in `rust/mumdia/vendor/timsrust` and wired in
  through `[patch.crates-io]`, with one change to its manifest: `rusqlite` 0.41 with
  `fallible_uint`, the feature behind which 0.41 keeps the `u64` and `usize` conversions 0.32
  had built in. Its Rust sources are unmodified, and the engine's own `rusqlite` moves to 0.41
  with it (only one `libsqlite3-sys` can be linked). `THIRD_PARTY_LICENSES.md` lists the copy
  under "Patched crates" and `sbom.cdx.json` records it with a CycloneDX `pedigree`.
  Converted diaPASEF spectra and search results are byte-identical. No advisory is ignored
  for it.

## [0.11.0] - 2026-11-09

### Changed

- **Quantification defaults to the profile window, the pattern fit and the stable-set
  normalisation, with the background chosen from the data (#294).** `quant.window_centre = profile`,
  `quant.fragment_selection = pattern_fit` and `quant.normalisation = stable_set` (opt-in since
  0.9.0) are the defaults, and `quant.baseline_subtract` takes `"auto"` (the new default) besides
  `true` and `false`: under a pattern rule it subtracts the experiment background, before the
  profile centre, the fit and its dispersion, when the experiment's median share of
  exactly-zero flank samples is below `quant.baseline_auto_zero_share` (0.7). It is on for
  diaPASEF and off for centroided Orbitrap and Astral traces; the decision and every run's
  share are recorded in the final quant reports (`baseline_auto`) and in the experiment
  manifest (`experiment.cross_run_quant.baseline_auto`). The pattern rules now accept the
  experiment background (`baseline_subtract = true`, `baseline_source = experiment`), and
  `run-experiment` then fits the pattern dispersion on a background-subtracted export
  (`<run>/fragment_quant_background.parquet`). Identifications do not change: on eight
  known-ratio sets every scored, competed and feature table was byte-identical between the
  two quantifications. Species-weighted median |eps| (ProteoBench rules, previous -> new):
  ProteoBench Astral 0.340 -> 0.250 (three seeds), Q Exactive AIF 0.324 -> 0.205, Low Input
  0.604 -> 0.476, Generation Beta 50 ng 0.351 -> 0.256 and 250 pg 0.516 -> 0.379, Astral 5 min
  0.499 -> 0.342, ProteoBench diaPASEF against its previous recipe 0.204 -> 0.182. The AIF
  human ratio SD rises (0.84 -> 1.03) and a 250 pg timsTOF Ultra set is worse species-weighted
  against the diaPASEF recipe (0.476 -> 0.499). In an experiment the recipe's value is
  `quantity_normalised` of `peptide_quant_normalised.parquet`; `peptide_quant.quantity`, the
  report quantity columns and MaxLFQ read the unnormalised pattern-fit quantity. A single
  `run` quantifies with the profile window and the `predicted` top-N rule. A configuration
  that leaves a recipe key unset and sets something it cannot combine with (another window
  form, the envelope, the per-run baseline, window groups, per-run libraries, the condition
  normalisation scope) gets that key's previous default with a warning, and one that sets a
  non-pattern fragment rule keeps the apex window. `{"window_centre": "apex",
  "fragment_selection": "observed_area", "baseline_subtract": false, "normalisation": "off"}`
  restores the previous quantification and configuration hash byte for byte.
  `configs/examples/diapasef.json` no longer sets quant keys. The quant tables, `lfq_*`
  tables, report quantity columns and the configuration hash of a configuration that does
  not set these keys change.
- **The condition normalisation scope keeps the quantification recipe, and every recipe
  default that gives way is recorded (#295).** Under `quant.normalisation_scope = condition` (the
  desktop's "Within each condition") with the recipe keys unset, only the stable-set step is
  left out, because its fit is estimated over every run; the profile window, the pattern fit
  and the `"auto"` background stay, and the cross-run MaxLFQ normalises within each
  condition. On ProteoBench AIF (seed 0) the scope's per-run tables were byte-identical to
  the default scope's; species-weighted median |eps| 0.208 per run and 0.200 from the
  condition-scoped precursor MaxLFQ (CV 0.169), against 0.324 and 0.308 for the previous
  recipe. Each default that `Config::resolve_quant_recipe` replaces is now written to
  `params.recipe_resolved` of the quant reports and `experiment.quant_recipe_resolved` of the
  experiment manifest (`{key, value, default, reason}`), only when there is one, so a desktop
  run whose log nobody read says what it quantified with; nothing else changes for the
  default and `none` scopes, configuration hash included. The desktop's note for "Within each
  condition" says so, and the refusal of an explicit `stable_set` with `condition` says how to
  keep the rest of the recipe. Three refusal messages whose line breaks had become runs of
  spaces read normally again.

### Fixed

- **Release notes are written once (#293).** Each of the release workflow's upload jobs asked for
  generated notes and appended another copy, so a release page listed its changes several
  times. The uploads no longer write notes; a final `release-notes` job replaces the body with
  one generated copy after every upload has finished.

## [0.10.0] - 2026-11-07

### Added

- **Normalisation per condition (#275).** `quant.normalisation_scope` chooses the runs the
  median-ratio size factors of `run-experiment`'s cross-run MaxLFQ are estimated over: `all`
  (the default, unchanged: one set over every run), `condition` (one set within each
  condition's runs, so replicates are aligned and the difference between conditions stays as
  measured; a condition of one run keeps factor 1) or `none` (no size factor). It governs
  `lfq_maxlfq.parquet` and its precursor and peptide siblings, so `lfq_<run>` in
  `proteins.tsv` and `normalised_<run>` in `precursors.tsv`; the raw `quantity_<run>` columns
  and every scored and per-run quant table are the same under every scope. The run
  conditions come from `--condition` (once per `--mzml`, also on a multi-file `run`), from a
  tab-separated sample sheet (`run-experiment --sample-sheet`, columns `file`, `name`,
  `condition`, which can also list the inputs and name the runs), or from
  `experiment.conditions` in the configuration (run name -> condition), in that order; under
  `condition` every run needs one. The conditions are recorded in the manifest
  (`experiment.conditions`) and are part of the configuration hash under `condition` only.
  `condition` is refused with `quant.normalisation = stable_set`. Every experiment now writes
  `lfq_size_factors.tsv` at its root (run, condition, size factor, features), and the
  manifest records `experiment.lfq_normalisation`; at the default scope every other artifact
  keeps its bytes. `quant-lfq` takes `--condition` and `--size-factors-out`. The desktop
  application's file list has a Condition column, pre-filled from the file names with the
  rule visDIA's Quant QC page uses, and a Normalisation choice (None, All samples, Within
  each condition) for an experiment (docs/12, "Normalisation scope"; docs/15,
  "lfq_size_factors.tsv").
- **Protein accessions, entry names and gene names in the TSVs (#285).** `peptides.tsv`,
  `precursors.tsv` and `proteins.tsv` end with three more columns, `protein_ids`,
  `protein_names` and `genes` (`;`-separated for a shared peptide or a protein group), from a
  protein annotation side table, `protein_annotations.parquet` (artifact
  `protein_annotations` v1), beside the library's precursor table.
  `scripts/import_diann_lib.py` writes it from DIA-NN's `Protein.Ids`, `Protein.Names` and
  `Genes`, which the import used to drop, keyed by the library's `protein` string; `digest`
  writes it from the FASTA headers (`sp|P02768|ALBU_HUMAN ... GN=ALB`; any other header: its
  first word as the accession). The decoy builders and `augment_library.py` carry it to
  their output library, so the desktop application's library builder and import leave it
  beside `lib_precursors.parquet`. `run` and `run-experiment` take it from beside
  `--lib-precursors` or from `--lib-annotations`, copy it into the output directory and
  record it in the manifest; `mumdia report` (`--protein-annotations`) finds it there. The
  `protein` key, protein groups, every identification, q value and quantity are unchanged,
  and without the table the TSVs keep their bytes; a FASTA search now always has one. A
  library imported before this release has none; importing its DIA-NN library again (into
  a scratch folder) writes one, which can be placed beside the existing library or in a
  finished experiment's directory before `mumdia report --experiment-dir` (docs/15,
  "protein_annotations"; docs/12, "report").
- **Precursor and fragment m/z limits for a library built from a FASTA (#276).**
  `peptidoforms.precursor_mz_min` / `precursor_mz_max` (inclusive) stop the peptidoform
  stage from emitting a charge state whose precursor m/z lies outside them, so a library can
  hold only what the acquisition isolates and every later step (prediction, writing,
  loading, the multi-head re-prediction) handles fewer rows. The decision is made per
  target/decoy pair, on the target's composition and the form's modifications, so a pair is
  kept or dropped together; a range that excludes everything is an error. The limits apply
  in `peptidoforms`, `build-library`, the FASTA branch of `run` and `run-experiment`, and
  `scripts/augment_library.py`; with spectra the engine warns when the run's isolation windows
  extend past the range, and in library-input mode it says the keys have no effect.
  `predict_frag.fragment_mz_min` / `fragment_mz_max` (opt-in, benchmark-gated) remove the
  predicted fragments outside a range before the top-N selection and drop a candidate left
  without one together with its pair. Unset, which is the default, none of the four keys is
  part of the canonical configuration, so the configuration hash, the library cache key and
  every artifact are unchanged (docs/05, "Precursor m/z limits"; docs/06, "Fragment m/z
  limits"). The desktop application's Digest card has the four fields; with DIA-NN as the
  builder they become `--min-pr-mz` / `--max-pr-mz` / `--min-fr-mz` / `--max-fr-mz`, passed
  and added to the library cache key only when set, and the fragment limits also reach the
  decoys' prediction. The search-space estimate counts only the charge states inside the
  precursor range.
- **`precursors.tsv`: the precursor-level report.** `run`, `run-experiment` and `mumdia
  report` (also with `--experiment-dir`, which rewrites it at another `--q`) write it beside
  `peptides.tsv` and `proteins.tsv`: one row per target `(peptidoform, charge)` accepted on
  `precursor_q`, so every accepted charge state and modform of a peptide is listed, where
  `peptides.tsv` is selected on the base-peptide q and holds about one precursor per peptide.
  Each row carries the theoretical `precursor_mz`, its `precursor_q` as `q_value`, and the q
  of its base peptide and protein group read from their winning rows; a single run adds
  `apex_rt` and `quantity`, an experiment `n_runs` (on `run_psm_q`), `quantity_<run>`,
  `normalised_<run>` from the cross-run precursor matrix and the `first_pass_<run>` columns
  when present. The experiment manifest records it as `report.precursors` and
  `report.n_precursor_rows`; `report.n_precursors` keeps counting the rows of
  `peptides.tsv`. The desktop application lists the file in its results. Every other output
  and the configuration hash are unchanged (docs/15_data_dictionary.md, "TSV reports").
- **Desktop application: a DIA-NN library as the search's library.** The spectral-library
  tab of the Search screen takes a DIA-NN library (a fragment-level `.parquet`, or a
  `.speclib`, which the user's DIA-NN re-exports as Parquet first) and an output folder, and
  converts it into the two engine tables with the library builder's own steps after its
  prediction: `import_diann_lib.py`, `make_reverse_decoys.py` and `predict_decoys.py`, so
  the decoys' spectra are DIA-NN predictions. The two tables are then selected for the
  search. The file is checked before anything runs (the importer's required columns, read
  from the Parquet footer; a search report, a MuMDIA table and a `.tsv` are refused with
  what they are). The import is refused, with the reason and the fix, when no working and
  licence-acknowledged DIA-NN 2.x is available: there is no fallback to decoys that copy
  their targets' intensities, which made the reported FDR optimistic. Every modification of
  the catalogue is kept; no FASTA is needed, because the proteins come from the library. The
  builder and the import share one conversion function (`desktop/README.md`, "Importing a
  DIA-NN library").
- **Lower peak disk below `output.retain = all`, and two opt-in footprint keys.** Under
  `viewer` or `results` the engine removes, while the run is still going, the tables it would
  remove at the end once nothing later reads them: `run_windows` after extract (`results`),
  the first pass's features, competed rows and seeds after the first rescore (`results`), the
  recalibrated library copies after the chains, the bootstrap pass's tables after its refit,
  and the first pass's remaining evidence once the second pass applied; each removal is in the
  manifest's `retention` block. `convert.keep_converted_mzml = false` deletes the mzML
  converted from a vendor input once its spectra are written (docs/04_convert.md, "Where the
  mzML goes"). `rt_im_train.run_windows_f32` writes `run_windows` version 2 with Float32
  window columns, which every reader widens (docs/15_data_dictionary.md). All three are off
  by default, and neither key enters the canonical configuration at its default.
- **`output.retain` and `--retain`: the engine prunes its own output directory.** `run` and
  `run-experiment` take `all` (the default, which removes nothing), `viewer` or `results`, with
  the rules of `scripts/prune_outputs.py`. After a successful run the manifest lists every
  removed file with its size and content hash under `retention`, then the files go. The key is
  not part of the canonical configuration, so the configuration hash and every kept artifact
  are the same under every tier (docs/01_overview_and_dataflow.md, "Output retention").
- **`scripts/prune_outputs.py`: reduce a finished output directory to a retention tier.**
  `results` keeps the manifest, the scored tables, the quantities, the LFQ matrices, the TSV
  reports, the second pass's empirical library and every JSON sidecar; `viewer` adds the
  evidence tables a viewer and the `quant`, `localise` and `mobilogram` re-runs read and the
  converted spectra; `all` is everything. Under a second pass the first pass's per-run tables
  are not evidence any more and go; without one they are kept under `viewer`. It is a dry run
  unless given `--apply`, refuses a directory without its manifest, never removes a file its
  rules do not know, counts hard links once, records each removed path, size and manifest
  content hash in `pruned.json`, and with `--converted-mzml` also removes the mzML converted
  beside each vendor input (docs/01_overview_and_dataflow.md, "Output retention").
- **Protein N-terminal acetylation, and N-terminal modifications in general, as an opt-in
  search option.** A modification rule takes a `position`: `anywhere` (the default and the
  previous behaviour), `peptide_n_term` or `protein_n_term`, with residue `*`, for example
  `{"residue": "*", "name": "Acetyl", "position": "protein_n_term"}` in
  `peptidoforms.variable_mods`. With a protein N-terminal rule the digest records which
  peptides start a protein, at position 0 or after the initiator methionine, in any protein
  they occur in (`protein_n_term`, `peptides` schema version 2), and a decoy takes its
  target's value; the peptidoform stage adds the N-terminal group as one more variable site,
  counted in `max_variable_mods`, written `[Acetyl]-SEQ`. C-terminal positions, terminal rules
  restricted to one residue, two fixed N-terminal groups and a fixed beside a variable
  N-terminal group are refused at load. A configuration without a terminal rule produces the
  same tables, configuration hash and library-cache key as before. The catalogue lists the
  termini a modification is offered at, the desktop Search screen has a protein N-terminal
  chip and a "Protein N-terminal acetylation" set, a DIA-NN library build passes the site as
  `*n`, and the planned library size counts it (docs/05_digest_peptidoforms.md, "Terminal
  modifications").
- **Modification site localisation, experimental and opt-in (`localise.enabled`).** A new
  stage after the final rescore, also available as `mumdia localise`, groups the accepted
  positional isomers of each modified peptide into peaks, scores every placement of the
  modification on its candidate residues and on a decoy residue (A, never searched) by the
  presence of site-determining fragment ions read back from the MS2 spectra at the apex, and
  writes site probabilities, a model-based and a decoy-residue false localisation rate, and
  `isomer_group_q`, a picked target-decoy q over positional-isomer groups, to
  `localisation.parquet`. The report adds `site_probability`, `localised` and
  `best_site_peptidoform` to `peptides.tsv` and writes `sites.tsv`, numbered on the proteins
  when a FASTA is given (`mumdia report --localisation`, `--fasta`). Reporting only: with the
  stage on or off, identifications, q-values and quantities are the same, and a configuration
  without the section keeps its config hash. On 166 synthetic phosphopeptides with known sites
  (Orbitrap DIA) 59.0% of the peaks with a choice of site were localised at 0.75 with 10.0% of
  them wrong, against a decoy-residue estimate of 10.9%; on a twelve-run Arabidopsis phospho
  diaPASEF experiment 32.8% were localised at a decoy-residue estimate of 6.7%
  (docs/36_ptm_localisation.md).
- **Site localisation: a probability per experiment, a fitted temperature, peaks by elution
  bounds, neutral-loss ions.** In `run-experiment`, and in the new `mumdia localise
  --experiment-dir`, every run is read before any is localised, one temperature serves all of
  them, and the runs are combined (`localise.combine_runs`, default true): the peaks of a
  precursor are matched across runs on the second pass's aligned retention-time scale and
  their log-likelihoods summed, at an experiment temperature fitted the same way
  (`localise.experiment_temperature`), into `localisation_experiment.parquet`, three
  `experiment_*` columns of `peptides.tsv` and five of `sites.tsv`; the per-run tables do not
  change with it. `localise.temperature` now defaults to `"auto"`: the temperature at which the
  model's expected wrong calls match the decoy residue's estimate at 0.75, over the quarter of
  the peaks with the largest share of site-determining ions present, moved from 1 only when the
  two disagree by more than two standard errors. `localise.peak_rule` defaults to
  `elution_bounds` (isomers inside each other's elution bounds share a peak unless the profile of
  their shared fragments has a valley, `localise.peak_valley_ratio`; `apex_tolerance` keeps the
  5 s rule), and `localise.threshold` to 0.9. `localise.neutral_loss` (off) scores the loss of
  phosphoric acid from fragments with a phosphoserine or -threonine. The per-run table is schema
  version 2: common-ion counts, the peak's elution bounds and each placement's log-likelihood.
  Chosen on the synthetic phosphopeptides' pure pool, confirmed on its dilutions and on the
  Arabidopsis experiment: the elution-bounds rule cut single-isomer sequences into two peaks 63%
  to 92% less often while keeping the pairs localised to different sites, the fitted temperature
  (1.29) brought the model's rate at 0.75 to 7.6% against a true 7.2%, and at 0.9 3.6% to 7.4% of
  the synthetic calls and 3.3% of the Arabidopsis ones by the decoy residue were wrong; the
  neutral-loss ions localised no more peaks at a given true rate (docs/36_ptm_localisation.md,
  section 7).
- **Every place MuMDIA writes can be moved, and an unwritable one is named before a search
  starts.** The global flags `--cache-dir` and `--temp-dir` (over `MUMDIA_CACHE_DIR` and the
  new `MUMDIA_TEMP_DIR`) move the caches and the temporary files of the engine and every
  worker it starts (`TMP`, `TEMP`, `TMPDIR`, and `MPLCONFIGDIR` unless set); the new
  `MUMDIA_MODEL_DIR` moves the MS2PIP and AlphaPeptDeep model downloads from the home
  directory. Relative paths are made absolute once at startup. `run`, `run-experiment` and
  `build-library` check that the output directory and an explicit `MUMDIA_SIDECAR_DIR` take
  a write and a rename before any stage and stop with the directory and the fix otherwise;
  an unwritable cache root turns the default caches off for the run with one warning, with
  output byte-identical to a run without caches. `mumdia doctor` gains a `storage` section
  (and `--out-dir`) that checks every location without creating anything. The engine has one
  free-space function, which also answers for network shares. The desktop application's
  Setup screen gains a Storage folder setting that moves its libraries, settings, caches,
  temporary files, model downloads and `uv` cache, and optionally the Python environments;
  its preflight blocks an unwritable results or storage folder and warns about OneDrive,
  network shares and low space. No configuration key changes, so configuration hashes and
  outputs are unchanged (docs/14, "Where MuMDIA writes"; desktop/README.md, "Storage
  folder").
- **`quant.fragment_detail` records which fragments made each precursor quantity.** Off by
  default. Set, the final quant of `run` and of `run-experiment` (after the cross-run step and
  the second pass) also writes `quant_fragments.parquet` beside each run's
  `peptide_quant.parquet` (`quant_fragments` v1, recorded in the manifest): per fragment of
  every quantified candidate its integrated area, whether the rule selected it, its weight,
  its rank in the rule and the background subtracted from it, and the rule that applied. Under
  the top-N rules and `cross_run` the selected areas times their weights add up to the
  reported quantity; under the pattern rules the table names the fitted fragments. The
  standalone `quant` writes it with `--out-quant-fragments`. With the key off no artifact,
  report, manifest entry or configuration hash changes. The desktop application sets it for
  every search, for the viewer (docs/12, docs/15).
- **The desktop installer provides the Microsoft Visual C++ x64 runtime that PyTorch
  needs on Windows.** The MSI merges Microsoft's runtime merge module from the build
  runner's Visual Studio, so a fresh installation can load `torch\lib\c10.dll`. It needs
  no network at install time, never replaces a newer runtime, and leaves the shared runtime
  in place on uninstall. The release workflow and a new Windows CI job check the built MSI
  for the module and its DLLs (`ci/check_msi_runtime.ps1`), and the CI job installs and
  uninstalls it on a runner with a newer runtime. The runtime is redistributed under the
  Visual Studio license terms (desktop/README.md, "The Visual C++ runtime").
- **Install Visual C++ runtime, on the Components screen.** On Windows, when the real
  import fails on a torch DLL, the screen offers to install the runtime. On that click only,
  the application downloads Microsoft's redistributable, refuses it unless its Authenticode
  signature is valid and from Microsoft Corporation, runs it elevated after Windows'
  permission prompt, reports its exit code (installed, already installed, restart
  required, or the failure with the manual link) and tests the packages again.
- **`mumdia build-library` builds the spectral library of a FASTA search without
  spectra** (issue #233). It runs the library build of `run` and `run-experiment`, now one
  function (`stages/library_build.rs`), so it restores the library from or stores it into
  `predict_frag.library_cache` under the key a later `run --fasta` with the same FASTA and
  configuration computes, and that search skips digest, peptidoforms and predict-frag.
  `--out-dir` receives the two library tables, `manifest.json` and `library.json` (row
  counts, predictor models, cache key, and the `--lib-precursors` / `--lib-fragments`
  invocation with the `rt_im_train.library_irt` value that reproduces the FASTA search).
  `--ion-mobility on` builds for timsTOF diaPASEF spectra, which matters under
  `predict_frag.im_predictor = auto`. A prefilter before prediction is refused, since its
  library depends on spectra. The outputs of `run` and `run-experiment` are unchanged
  (docs/06, "Building a library without spectra").
- **Desktop application: Build library only.** In FASTA mode the Search screen builds the
  library without searching and without spectra, with DIA-NN or with the built-in
  predictors, for timsTOF diaPASEF or for other instruments (set from the selected spectra
  when there are any). The result card shows the counts, models and paths, and offers
  Search with this library, Copy to folder and Reveal. A library-mode search of a library
  built this way uses the `rt_im_train.library_irt` its `library.json` names.
- **Homocysteinylation in the modification catalogue.** `HCysThiolactone` (UniMod 1270,
  N-homocysteinylation of K, +117.024835) and `HCysteinyl` (UniMod 1271,
  S-homocysteinylation of C, +133.019749) can be searched by name, and the Search screen
  gains the quick set "Homocysteinylation (K)". A catalogue entry may carry an optional
  plain-language `label`, which the Search screen shows under the name and matches in its
  filter, so typing "homocysteine" finds both. The carbamidomethylated form of the free
  thiol, cleavage blocked at a modified lysine and the N-terminal adduct are not modelled.
- **`mumdia mobilogram`: the 1/K0 profile of a diaPASEF candidate's ions, from the raw
  events of the `.d`.** For the given candidates it bins, in 1/K0, the raw events of every
  predicted fragment and MS1 isotope in the frames nearest the apex (or `--rt`) and
  `--frames` either side, over the quad slots that isolate the precursor, at the run's
  fragment mass offset and tolerance and `extract.prec_tol_ppm`, with convert's 1/K0
  calibration. Inputs are found from `--run-dir`, each with an override; output is JSON on
  stdout or a long parquet table. Read-only, and no search output changes. visDIA uses it
  for the mobilogram of its precursor page, and the desktop application passes its engine
  to the viewer it starts as `MUMDIA_BIN` (docs/35_diapasef.md section 17).
- **A search without a retention-time calibration is reported as degraded.** When a run's
  seed leaves fewer target anchors than `rt_im_train.min_seed_for_calibration`, its
  retention-time windows are unbounded or the broad fixed fallback, and the search finishes
  slowly with far fewer identifications than the data hold. Such a run now logs a prominent
  warning right after `rt-im-train` that names the consequence and the likely causes (native
  fragment or retention-time predictions, read from the library's own report; a fragment m/z
  offset beyond the seed tolerance; a library that does not fit the sample; a blank run).
  `run` and `run-experiment` end with one summary line (for example "12 of 12 run(s) in the
  first pass had no retention-time calibration") and record each such run under
  `rt_calibration_missing` in `manifest.json`, or in the `experiment` block of
  `experiment_manifest.json` with its pass. The field is written only when a run had no
  calibration, so every calibrated search keeps its artifacts, reports and manifest
  byte-identical. The search is not stopped: a blank well has no anchors by construction, and
  the second pass searches such runs again on the consensus retention times of the others; a
  window-group search still stops, as before (docs/17, "Seed: no confident targets").
- **A FASTA search on native fragment intensities warns at its start.** `run` and
  `run-experiment` log one warning before the first stage when `predict_frag.predictor` is
  `native` in FASTA mode, naming native retention times and, on spectra with ion mobility, a
  missing 1/K0 predictor as well, and pointing to the predictor sidecars and the recipes
  (`configs/examples/fasta-sidecars.json`, `configs/examples/diapasef.json`). No artifact
  changes.
- **Desktop application: the built-in library path chooses its predictors.** A FASTA search
  on the built-in predictors derived its configuration from the selected preset, and the
  preset selected by default, the one for an imported library, names no fragment predictor,
  so such searches ran on the native models. A preset that names no fragment predictor is
  now replaced by the first recipe whose interpreters `mumdia doctor` finds: the diaPASEF
  recipe (AlphaPeptDeep, DeepLC, IM2Deep) for a timsTOF diaPASEF `.d`, then MS2PIP with
  DeepLC, then AlphaPeptDeep with DeepLC. A preset or saved settings file that names a
  predictor is kept. The Search screen says which predictors will be used, and a search that
  would still run on native predictions, or on a diaPASEF `.d` without predicted 1/K0, shows
  what that costs and starts only after the user confirms. The results screen leads with the
  engine's `rt_calibration_missing` record when a search had runs without a retention-time
  calibration. The diaPASEF and AlphaPeptDeep recipes are now offered as presets.

### Changed

- **A FASTA search on the native predictors is refused.** `run`, `run-experiment`,
  `build-library` and `predict-frag` stop before the digest when the library's fragment
  intensities would come from the native model (`predict_frag.predictor = native`), or its
  retention times from the native model (`rt_predictor = native`) with no DeepLC fine-tune or
  explicit `rt_im_train.multihead_calibration` head count to replace them. Both keys default
  to `native`, so a FASTA search without `--config` is refused with the same message, which
  names the fixes: MS2PIP or AlphaPeptDeep with DeepLC (`configs/examples/fasta-sidecars.json`,
  `fasta-peptdeep.json`, `diapasef.json`, checked by `mumdia doctor`), or a DIA-NN-predicted
  library imported with `import_diann_lib.py`. The native models usually leave the seed
  without confident anchors: a desktop FASTA search on them found 33.6k precursors where a
  DIA-NN-predicted library gave 129k with the same engine, and only a warning said so.
  `predict_frag.allow_native_predictors = true` runs them anyway; it is never part of the
  canonical configuration, so the configuration hash and every artifact of an allowed run are
  unchanged. `configs/examples/native.json` sets it (the CI smoke test uses it, and its
  expectations are unchanged), as does `augment_library.py` for its internal predict-frag.
  Imported-library searches are unaffected. In the desktop application a built-in FASTA
  search that resolves to the native models is blocked, with Start and Build library only
  disabled and a banner offering the fixes (the analysis components on the Setup screen, a
  DIA-NN build, or converting a DIA-NN library); the application has no override, never offers
  the key in Settings and never writes it into a configuration.
- **`run-experiment` names each run's output folder and report columns after its input file
  (breaking output layout).** Without `--run-names`, the runs of an experiment (and of a `run`
  given several `--mzml`) were `r0`, `r1`, ...; they are now the input's file name without its
  extensions (`exp/A0_1EX8741FD/`, `quantity_A0_1EX8741FD` in `peptides.tsv`, `lfq_A0_1EX8741FD`
  in `proteins.tsv`), taken from the vendor file rather than the mzML converted from it. ASCII
  letters and digits, `-`, `_` and `.` are kept and any other run of characters, non-ASCII
  letters included, becomes one `_` (`Données.raw` gives `Donn_es`); names over 64 characters
  are cut and hashed; a name the experiment root uses itself (`first_pass`, `second_pass`,
  `sidecar_work`, `library`, `rt_bootstrap`, `g<N>`) gets `_run`; inputs that give the same
  name, without regard to case, get `_2`, `_3`, ... in input order. The manifest maps each name
  to its input under `experiment.run_inputs`. `experiment.run_naming = "index"` restores
  `r0..rN-1`, with every table and report as the previous release wrote it (the Parquet footers
  aside, see the dependency entry), and `--run-names` still wins; it now also refuses those
  reserved names, `[` / `]` and characters outside ASCII. The key is not part of the
  configuration hash. Readers that take the run names from the manifest (`report
  --experiment-dir`, `localise --experiment-dir`, retention, visDIA) are unaffected; the desktop
  application orders its per-file progress by the derived names; a script that builds `r<i>`
  paths has to read `experiment.runs` or `experiment.peptide_quants` instead
  (CompOmics/MuMDIA#274).
- **The desktop application pins visDIA at cb8b5bc.** Over c674f9f it adds the ion-mobility
  views (CompOmics/visDIA#8), a mobilogram card on the precursor page of diaPASEF runs (#9)
  and the fragments behind each quantity, read from `quant_fragments.parquet` (#10), sizes
  DuckDB's memory limit to the machine (#11), notes an output pruned to a retention tier
  (#12), orders run folders named after their inputs (#13) and keeps the Quant QC
  conditions a user set when the page is built again (#14, #283), and caps duckdb below 2
  and dash-mantine-components below 3. An existing visDIA environment is
  reported outdated (`mumdia-viewer c674f9f -> cb8b5bc`) and the Setup screen offers the
  update. Checked with a fresh install on a 12-run diaPASEF second-pass experiment and on
  the smoke fixture with `quant.fragment_detail` (env/console-visdia-requirements.txt).
- **Dependency updates: `arrow` / `parquet` 60.1.0, `mzdata` 0.68; desktop application:
  `tauri` 2.12.2, `rusqlite` 0.41 (#261).** Every decoded value, row and data page of every
  Parquet table is unchanged, but the footers are not: `created_by` names `parquet-rs` 60.1.0,
  and the column-chunk encoding statistics list the dictionary page first. Every Parquet file
  therefore differs in its bytes from the same table written by 0.9.0, and so does every
  `content_hash` the manifests and footers record; a comparison across this version has to
  compare decoded tables. The TSV reports and converted mzML are byte-identical. The desktop
  application's `rusqlite` reads only the timsTOF routing probe, which uses none of the APIs the
  intervening releases changed; the engine's own `rusqlite` stays on 0.32. Also updated: the
  `rust` Docker base image digest, `serde_json`, `actions/setup-python` and
  `docker/login-action`.

### Fixed

- **Desktop: Install on the MS2PIP and visDIA cards shows the installation.** The Setup
  screen read the optional environments' status before declaring it, so every refresh
  threw (`Cannot access 'm' before initialization`) once it reached the banner: the MS2PIP
  and visDIA cards never left their first state, the log pane never showed their output,
  and the poll that follows an installation never started. Clicking Install looked like
  nothing happened while the installation ran to the end in the background. The cards now
  show "installing…" from the click, the log pane streams that installation, the screen
  polls until it and the load check after it finish, and the card ends on "installed",
  "failed" or "cannot load" with Reinstall, or "update needed" with Update for an
  environment behind its pins. An error from the install command, and a failed optional
  installation, are shown in the banner. A rendering fault on this screen is now reported
  in the banner rather than freezing it. `ci/test_desktop_ui.mjs` drives the Setup screen
  in Node and runs in CI.
- **Desktop: History lists every completed search, and says why a remembered folder is not
  one (#282).** History recognised only the files a single `run` writes (`manifest.json`,
  `psms_scored.parquet.report.json`), so every search run in "One experiment" mode, the
  default for several files, was left out; and any folder it could not read was dropped
  without a message. It now also reads an experiment folder (`experiment_manifest.json`,
  `scored_combined.parquet.report.json`), including one pruned with `output.retain` and one
  whose runs are named after their inputs. Every remembered folder is returned with a
  status: completed searches first, newest first, then, greyed with the reason and a Remove
  button, folders that are running, did not finish (no manifest), are not a search (a
  library build, one run inside an experiment, no search output), or no longer exist. A
  `build-library` folder, which writes a `manifest.json` too, is no longer listed as a
  search. "Add an existing output folder…" adds a completed search from any folder and says
  why when it refuses one. The remembered list keeps the 500 most recent folders instead of
  50, and History says how many older ones the cap dropped.
- **Desktop: "Open in visDIA" works on a results folder whose path has a non-ASCII
  character in it (Windows, #281).** The application read visDIA's piped output with
  `BufRead::lines`, which fails on the first line that is not UTF-8; Python on Windows writes
  a pipe in the ANSI code page, so a folder such as `Données_µ` printed a cp1252 byte, the
  reader stopped and closed the pipe, the address was never read, and visDIA died on its next
  write with `OSError: [Errno 22] Invalid argument`. visDIA is now started with
  `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8`, and every piped child (visDIA, engine runs,
  the uv installs, DIA-NN and the library helpers) is read as bytes, decoded lossily and
  drained to the end of its stream. Engine runs also pass `PYTHONIOENCODING=utf-8` to the
  Python workers that inherit their output, unless it is already set, since the same closed
  pipe could stop a worker. Reproduced on Windows with the managed visDIA environment on a
  folder `Données_µ` before the change; served after it, by either half of the fix alone.
- **`import_diann_lib.py` keeps proteins apart whose FASTA headers DIA-NN does not parse as
  UniProt.** It read `Protein.Names` whenever the column existed, and for such headers
  (`CON_sp|...` contaminants, the `REAL_sp|` / `ENTRAP_sp|` proteins of an entrapment FASTA)
  DIA-NN writes the first word of the description or nothing: distinct contaminants merged
  into groups named `Keratin,` or `Uncharacterized`, and mapped entrapment precursors became
  `UNASSIGNED`. A precursor now takes `Protein.Names` only when every name is an entry name
  (one word with an underscore) and `Protein.Ids` otherwise; `UNASSIGNED` remains for a
  precursor with neither. On a DIA-NN library from a FASTA with contaminants, 18,891 of
  5,895,802 target precursors moved off 155 description-word groups; on one from the
  entrapment FASTA, 1,036,189 `UNASSIGNED` precursors and 1,365 description-word groups went
  to 0, and the `_HUMAN` / `_ECOLI` flags the entrapment and species metrics read are now
  present. Rows whose names are entry names are unchanged.
- **The documentation no longer says the engine cannot read zstd parquet.** The workspace has
  built `parquet` with the `zstd` feature for some time, so a zstd table written outside the
  engine reads; `large_utf8` string columns remain the one Polars default it refuses. The
  measured footprint of `MUMDIA_PARQUET_COMPRESSION=zstd` on two experiments is in
  docs/03_io_layer.md.
- **visDIA no longer runs out of memory on large results.** The viewer's DuckDB limit was a
  fixed 512 MB, and the visDIA that 0.9.0 installs accepts DuckDB 2, which reads whole
  parquet row groups ahead: the precursor, peptide and protein-group tables of a result of
  8.5M rows or more failed with "Out of Memory Error: could not allocate block". The pinned
  viewer (CompOmics/visDIA#11) sizes the limit to the machine, a quarter of physical memory
  between 1 and 16 GiB (`MUMDIA_VIEWER_MEMORY_LIMIT` or `--memory-limit` overrides it),
  turns off parquet prefetching, makes the grouped tables cheaper and names the setting in
  an out-of-memory message. Users of 0.9.0 get it through the Setup screen's update offer;
  until then `pip install "duckdb<2"` in the viewer's environment avoids the failure.
- **Site localisation treats an N-terminal rule as a placement on the N-terminus.** For a
  modification in `localise.mods` with an N-terminal rule (`position`
  `peptide_n_term` or `protein_n_term`, residue `*`), the stage counted `*` among the candidate
  residues and placed the modification on residues only: the N-terminally modified rows were
  left out of `localisation.parquet`, and their residue isomers were localised as if the
  N-terminus were no option. The N-terminus is now a placement of its own, on every peptide
  for `peptide_n_term` and, for `protein_n_term`, on a peptide whose N-terminal form is among
  the scored rows or that starts a protein of the search's FASTA (`run` and `run-experiment`
  pass theirs, `mumdia localise --fasta`), so Acetyl with a protein N-terminal and a K rule is
  localised between the two. While the N-terminus is open the decoy residue in first
  position, whose fragments equal those of the N-terminal placement, is not scored.
  `site_probabilities` names the slot `N-term` and `sites.tsv` lists it as residue `N-term`
  at the peptide's first residue. Without a terminal rule for a localised modification the
  localisation table is unchanged (docs/36_ptm_localisation.md).
- **The library helpers read an N-terminal group as a terminal group.** Each misread
  `[Acetyl]-PEPK` silently: `make_reverse_decoys.py` took the "A" of "Acetyl" for an alanine,
  so the decoy gained a residue and lost the acetyl; `deeplc_finetune.py` and
  `mh_shard_predict.py` left the dash after stripping the bracket, so acetylated rows were
  not re-predicted and kept a retention time on another scale; `augment_library.py`,
  `predict_decoys.py` and the fallback fold key of `nn_rescore_worker.py` produced `-PEPK` as
  the stripped sequence; the prescan dropped such candidates; and `import_diann_lib.py`
  dropped every precursor with a modification before its first residue. The importer now
  keeps a leading `(UniMod:N)` as `[Name]-` when accession N is kept (`--keep-unimod`) and
  reports how many such precursors it kept and dropped; by default accession 1 is not kept,
  so a default import is unchanged. `predict-frag` tags a terminal group in the signature
  that pairs a target with its decoy, so an N-terminal and a lysine acetyl of one peptide
  are separate precursors.
- **A Python environment whose torch cannot load is reported before a search, not two
  minutes into one.** `mumdia doctor` and the desktop application checked the sidecar
  packages with `importlib.util.find_spec`, which locates a package without loading its
  native libraries, so a torch that could not initialise its DLLs on Windows passed every
  check and the first DeepLC worker stopped with `OSError: [WinError 1114] ... c10.dll`.
  `doctor` now imports each used role's modules for real by default (`deeplc` first, then
  one torch operation, 120 s per role) and fails a role whose import fails, with the end
  of the traceback and, for a torch DLL failure, the fix: install the Microsoft Visual
  C++ 2015-2022 x64 runtime and reboot, or remove an older `msvcp140.dll` earlier on
  `PATH`. `--no-import-check` or `MUMDIA_DOCTOR_IMPORT_CHECK=0` skips it; the JSON
  report gains `import_check` and, per role, `import_checked`, `unloadable`,
  `import_error` and `hint`, and no field changed. The desktop application runs the same
  import when an installation finishes and the first time a session finds an installed
  environment, marks an environment that fails it as unusable, shows the traceback in the
  installation log and offers Re-check. A torch-backed worker that fails during a run is
  followed by one real import in the same interpreter, whose result and hint are appended
  to the engine's error. Search outputs are unchanged (docs/17_troubleshooting.md, "The
  torch DLL crash: two causes").

### Security

- **RUSTSEC-2026-0429 (zip 6.0.0) is audited and ignored, with its reason (#263).** `zip`
  6.0.0 reaches the engine only as a build dependency of `nethost-sys` under the opt-in `thermo`
  feature, the path of the three advisories the audit already ignores: its build script unpacks
  the nethost package fetched over TLS, nothing extracts an archive at run time, and release
  builds do not enable the feature. The fixed `zip` is not reachable in that chain. No output
  changes.

## [0.9.0] - 2026-10-29

### Added

- **Profile-centred window, pattern-fit fragment rules and stable-set normalisation,
  opt-in** (`quant.window_centre = "profile"`, `quant.fragment_selection = "pattern_fit"` /
  `"pattern_profile"`, `quant.normalisation = "stable_set"` with `quant.normalisation_rank`
  and `quant.normalisation_lfq`, `mumdia quant-normalise`). The profile window moves the
  fixed window by up to 2 samples onto the largest 3-sample block of the summed traces of
  the 6 strongest library fragments; it is per run. The pattern rules fit the window samples
  of the 10 strongest library fragments seen in any run to the library pattern, as a robust
  rank-1 fragment x time model (`pattern_profile`) or with a second robust fit of the
  winsorised areas (`pattern_fit`), with one label-free dispersion that the cross-run step
  of `run-experiment` fits over all runs (fragment_quant v6 in its first pass). Without the
  step, or with fewer than 3 runs per candidate, they fall back to `predicted`.
  `stable_set` fits one log2 shift per run and retention-time bin after per-run quant: the
  median leave-one-out deviation of the ions whose cross-run profile belongs to the largest
  population of a principal-component subspace. It writes
  `<run>/peptide_quant_normalised.parquet` (`quantity_normalised`) next to an unchanged
  `peptide_quant.parquet`, and the shifts to `quant_normalisation.parquet`; the cross-run
  MaxLFQ reads the normalised quantity only with `normalisation_lfq = true`. `quant-lfq` and
  `bench/make_proteobench_submission.py` take `--quantity-column`. Measured 2026-10-26 on
  fixed 0.8.0 identifications of held-out sets (ProteoBench metrics, ions in at least 3
  runs), profile window + `pattern_fit` + `stable_set` against the default: species-weighted
  |eps| Astral 0.339 -> 0.250, Q Exactive AIF 0.326 -> 0.204, Low Input 0.604 -> 0.476,
  Generation Beta 250 pg A/B 0.518 -> 0.384; median CV lower on every set; the AIF human SD
  higher (0.839 -> 1.026) and the diaPASEF recipe still better on the species-weighted
  error (0.202 against 0.262). The engine reproduces the prototype these numbers come from
  to 4e-15 per row. Every new key stays out of the canonical configuration at its default,
  so outputs and config hashes are unchanged (docs/12, "Profile-centred window and pattern
  fit", "Cross-run normalisation").

- **Native Thermo `.raw` reading, opt-in** (`convert.thermo_native`, in a build with the
  `thermo` Cargo feature). A `.raw` is read directly through mzdata and Thermo's
  RawFileReader on a .NET 8 runtime, with the vendor centroiding ThermoRawFileParser uses,
  and no mzML is written. On a 15 min Astral file the spectra are the same as
  ThermoRawFileParser 1.4.5's (every peak's m/z; intensities except 2 tied peaks of 250 M),
  in 81 s against 787 s of conversion plus a 3.6 GB mzML; on a six-file HYE experiment
  159,740 against 159,525 peptides at 1%. Release builds do not enable the feature
  (docs/04_convert.md, "Native Thermo reading").
- **`mbr.second_pass_prefilter_keep_decoys`: the rescore prefilter of the second pass alone.**
  The first-pass pool of a match-between-runs experiment holds every candidate of every run
  and needs the prefilter for memory; the second-pass pool holds the empirical library's
  candidates and is an order of magnitude smaller, and on 216 single cells the prefilter there
  cost 4.2-4.8% of the precursors at an unchanged decoy fraction. Set, the key replaces
  `rescore.prefilter_keep_decoys` in the second-pass rescore only (0 turns the prefilter off
  there); unset, nothing changes and the key stays out of the canonical configuration, so
  config hashes are unchanged (docs/35 section 16, docs/12 "Second pass").
- **`mbr.first_pass_flag`: first-pass evidence per quantity, opt-in.** After a second pass,
  `run-experiment` writes a Boolean `first_pass_id` into every run's `peptide_quant`
  (schema v3): whether the row's precursor had a first-pass identification in that run at
  `run_psm_q <= mbr.q_anchor`. The experiment-wide `peptides.tsv` gets one `first_pass_<run>`
  column per run. Identifications, q-values and quantities do not change. Off by default,
  and then every table, report and configuration hash keeps its bytes.
  `bench/quant_condition_gate.py` applies the condition-level filter the flag is for, given
  a run-to-condition map (docs/12, "Second pass").

### Changed

- **The seed search retries at a wider fragment tolerance when it finds too few confident
  targets.** A run whose fragment m/z are off by about `search_seed.fragment_tol_ppm` (20 ppm)
  found no confident seed target, so nothing calibrated the offset, retention-time and 1/K0
  windows were unbounded, and the extraction ran over every candidate until memory ran out:
  the timsTOF Pro HYE runs of PXD028735 are off by about +20 ppm and found 0 confident targets
  at 20 ppm, 3,937 at 40 ppm, and reached 332-404 GB in extraction. When fewer than
  `search_seed.widen_tol_below` (50) targets pass `fdr_seed`, the seed now searches once more at
  `fragment_tol_ppm x search_seed.widen_tol_factor` (2) on the same library and keeps that
  search when it finds more; the mass calibration, the observed 1/K0 and the report follow its
  tolerance, the report records both searches (`widen_tol`), and the stage warns. A run that
  reaches 50 at the configured tolerance is unchanged, byte for byte. The bands of a grouped
  run do not retry. Both keys are omitted from the canonical configuration at their defaults,
  so no config hash changes (docs/07, "Tolerance retry"; docs/17).
- **diaPASEF: the 1/K0 window is sized from the whole seed, decoy-corrected, and widened
  1.3x.** `rt_im_train.im_window_sizing` defaults to `seed_decoy_corrected`. search-seed
  records the observed 1/K0 of every PSM up to a seed q of 0.1 (`im_window_sizing_q`),
  targets and decoys. rt-im-train takes the 95th percentile of the true hits' residuals (at
  each residual, the targets minus the decoys at or below it), multiplies it by
  `rt_im_train.im_window_multiplier` and uses the result as `w_im` where it is wider than the
  anchors' window. The multiplier defaults to 1.3 (was 1.0) and applies to both windows;
  `anchors` with 1.0 restores the previous windows. The IM anchors, and so the calibration,
  are unchanged: the weaker rows enter only the estimate. The window acts through the 1/K0
  gate and retrace, which the diaPASEF recipe turns on. On a synthetic HLA-I peptide pool
  (one seed) the exact pool sequences found rose from 499 to 663 at 1.0x and 708 at 1.3x,
  with the hits from other pools at 5 in both. Against the
  previous window, x1.3 measured +0.6% peptides on an E. coli run (three seeds), +3.0% real
  peptides on its entrapment library at an FDP of 0.39-0.43% against 0.34-0.39%, -0.25% per
  run on six 5 min HYE runs (two seeds) and -1.0% per run on the six ProteoBench HYE
  diaPASEF runs (one seed), with the experiment-wide counts +0.2% on both (docs/08 section
  7). `cal.json` gains an `im_window_sizing` block on runs with 1/K0. Spectra without 1/K0
  are unaffected: every 3D artifact, report and config hash is unchanged.
- **A grouped search stops instead of extracting without retention-time windows.** When the
  retention-time fit of a window-group search (`groups.window_groups > 1`) has fewer than two
  target anchors, `rt-im-train` falls back to unbounded windows, and every band extracts
  every candidate over the whole gradient, usually at the configured fragment tolerance
  because such a seed has no calibrants either. The run now stops with an error before a
  band extracts with such a fit. The seeds are counted right after `seed-pool` (the pooled
  seed under `groups.calibration = global`, each band's own under `per_group`, every short
  band named in one error), before the MS1 offset, the band slices, the DeepLC sidecars and
  the extraction decode; the fit itself is checked again before its windows are written,
  for anchors lost to a non-finite iRT or `rt_im_train.anchor_x_filter`. The message names
  the run's output directory, gives the anchor count, the number of bands and the fragment
  tolerance, and says what to check. The new key `groups.allow_unbounded_rt = true`
  restores the previous behaviour with a warning; at its default `false` it is omitted from
  the canonical configuration, so no config hash changes. The decision uses the same
  function as `rt-im-train` (`rt_im_train::windows_unbounded`). Measured on one Astral
  immunopeptidomics run (63 bands, `groups.parallel` 8, a 203M-precursor 8-12-mer library)
  whose seed gave no anchors: a 150 GB watchdog stopped the extraction at 153 GB on 0.8.0
  and at 156 GB on an earlier engine, and a sweep job reached 507.6 GB before the host's
  out-of-memory guard stopped it. On a file whose seed gave anchors the same configuration
  peaked at 34-35 GB on 0.8.0 and 49 GB on the earlier engine. Ungrouped searches are
  unchanged and keep the unbounded fallback (docs/33 section 4c, docs/17).

### Fixed

- **diaPASEF: a frame recorded without peaks no longer stops conversion.** A timsTOF frame
  with `Frames.NumPeaks` 0 stores no compressed payload, and convert and retrace failed on
  it with `frame 0: Decompression fails`; the first frame of some timsTOF Pro runs is one.
  Such a frame is now read as its scans with no peaks, which gives an empty MS1 spectrum or
  one empty spectrum per slot. A frame that declares peaks and cannot be decoded is still an
  error. Runs without such frames convert as before.
- **The second pass of match-between-runs pads the chromatogram traces of 3D runs for
  quantification too.** The quantification trace pad (docs/12, "Second pass") was applied
  only to runs whose spectra carry 1/K0, and the warning about a missing pad was printed only
  there. On 3D data the narrow second-pass RT window clipped quant's fixed integration window
  around an apex near its edge: on the six ProteoBench Astral runs with 0.8.0, 2-29% of the
  condition A quantities and 90-91% of the condition B quantities were integrated over fewer
  than the 7 samples the default window asks for. Every second-pass run is now padded by the
  quant integration window, with the warning when `extract.emit_rt_window` is off. This
  changes the second-pass chromatograms (wider traces, `params.trace_pad_s` in their report)
  and the quantities of every 3D `run-experiment` on purpose; the second pass's
  `psms_extracted`, features and scored tables are those of the unpadded table, so
  identifications do not change.
- **The features of a padded second pass are now exactly those of the unpadded table.** The
  features stage cuts padded traces back to the RT window in f32, and extract decides in f64
  which points are inside it, so a pad point just outside the window whose retention time
  rounds onto the f32 bound was read as inside. A few feature rows per run differed (diaPASEF
  second pass: 28-55 of about 144,000 per run), which changed the classifier's training data.
  Such a point is now stored one f32 step outside the bound. Measured on ProteoBench Astral and
  AIF: with the 3D pad above, the second pass's features, competed and scored tables are
  byte-identical to an unpadded run. On diaPASEF this changes the second-pass features, scores
  and identifications by seed-level amounts.
- **Documentation: quantification numbers carry their pipeline and ion filter.** The
  `quant.fixed_scan_halfwidth` and `quant.fragment_selection` reference text and docs/12
  quoted measurements of earlier pipelines as current. Each is now dated, with its ion filter,
  next to what 0.8.0 measures. docs/12 documents how much a 3D second pass clipped fixed
  windows near the RT window's edge before the trace pad above, and how the default
  `observed_area` top-3 rule compresses the ratios of the minor species under interference
  ("Fragment selection under interference"). No output changes.

### Security

- **zstd 0.14.3 for Parquet; desktop application: tokio 1.54.1.** The `parquet` crate's
  zstd dependency moves to `zstd` 0.14.3 / `zstd-safe` 8.2.0 (the same libzstd 1.5.7), which
  closes the zstd advisories on that path. The remaining zstd advisories concern `zstd`
  0.13.3, which only the timsTOF reader (`timsrust` 0.4.2) pulls in; it calls only
  `zstd::decode_all`, a fresh one-shot decoder per frame, so none of the affected functions
  is reached, and the audit ignores them with that reason until the reader moves to a newer
  `timsrust`. The desktop lockfile moves `tokio` to 1.54.1 for RUSTSEC-2026-0386 (I/O
  safety of `AsyncFd::new` and related constructors). Lock-only; no output changes.

## [0.8.0] - 2026-10-22

### Added

- **Cleavage rules: presets, custom rules and non-specific digestion.** `digest.enzyme`
  gains `lys_c`, `lys_n`, `arg_c`, `asp_n`, `glu_c`, `chymotrypsin`, `non_specific` and
  `custom` with `digest.cleavage_rule`, written in the residue-pair syntax of DIA-NN
  `--cut` (`K*,R*,!*P` is trypsin, `**` every bond). Under a rule that cuts every bond the
  digest enumerates every peptide of `min_len..=max_len` residues, for immunopeptidomics
  and peptidomics, with `missed_cleavages` and Met excision not applied. The desktop
  application's Search screen has a Cleavage choice that reaches the DIA-NN library build
  (`--cut`), the built-in engine path and the search-space estimate. Tryptic digests are
  byte-identical to before, and existing configuration hashes and cached libraries are
  unchanged (docs/05_digest_peptidoforms.md, "Cleavage rules").

## [0.7.1] - 2026-10-21

### Changed

- **Libraries of more than 2^32 - 1 fragment rows load and search.** The per-candidate
  fragment offsets and the fragment index's per-bin posting offsets were 32-bit, so such a
  library was refused ("fragment library has N rows; per-candidate fragment offsets are
  u32"); an imported library for an unspecific (HLA) digest of the human proteome had 4.7
  billion. Both are now held as 32-bit while the rows fit and as 64-bit beyond
  (`offsets::Offsets`), so a library that fits keeps its layout, its memory and its output
  byte for byte (one Astral run end to end: every stage output identical, wall and peak
  memory unchanged). A window's cached posting ranges stay 32-bit either way, relative to
  their bin on a 64-bit index. Tests force the 64-bit form on small libraries and compare
  whole and range loads, the index build and the probes with the 32-bit form. A two-run diaPASEF
  immunopeptidomics search on a library of 379 million candidates and 4.5 billion fragment
  rows ran end to end (2:03 wall, 241 GB peak, 96 threads).

### Fixed

- **visDIA shows the second pass of a match-between-runs experiment.** Since 0.7.0
  `run-experiment` matches between runs with a second pass by default, and the scores and
  quantities it reports are the second pass's. visDIA read each run's chromatograms,
  features and library from the first pass, whose candidate ids differ, so every candidate
  showed "No chromatogram rows for this candidate". The desktop application now pins visDIA
  at c674f9f (CompOmics/visDIA#7), which reads them from `second_pass/`. The application
  also compares a URL pin (`name @ url`) with the source the installed package records, so
  an existing visDIA environment is reported outdated (`mumdia-viewer 13b3a9c -> c674f9f`)
  and the Setup screen offers the update.

### Security

- **Desktop application: `rustls-webpki` 0.103.16 and `webpki-roots` 1.0.10.** The desktop
  lockfile carried `rustls-webpki` 0.103.15 (RUSTSEC-2026-0382, certificate verification may
  accept distrusted intermediates) and `webpki-roots` 1.0.9 (RUSTSEC-2026-0381, bundled roots
  trust distrusted emSign intermediates); both are patch updates. The engine does not use
  either crate.

## [0.7.0] - 2026-10-18

### Changed

- **diaPASEF memory and speed (docs/35_diapasef.md section 16).** `extract.windows_in_flight`
  defaults to 4 on spectra that carry 1/K0 (16 otherwise): extract held 45.1 GiB per HYE
  diaPASEF run at 16 in flight and 21.4 at 4, with identical output, and the six-run
  experiment peaked at 94 instead of 181 GiB at bit-identical identifications. Retrace sums
  each MS1 frame of a row once instead of once per grid point that reaches it (three times at
  the default `ms1_scan_halfwidth`), gives up to four concurrent calls eight chromatogram
  readers each instead of letting the first take the whole budget, and reads a skeleton
  centroid table: extract writes the rows retrace rebuilds from raw events as zeros on their
  axis (`retrace_skeleton` in the table's report), since decoding those centroid values was
  most of retrace's read. Retrace also holds only the MS2 frames of the isolation windows its
  current rows need instead of every MS2 frame of the run: the phase of five concurrent
  retraces fell from 96-98 to 49-66 GB. Every retrace output is bit-identical. Under
  `retrace.enabled` the centroid table's bytes and hash change; it is deleted after retrace.
- **A faster features pass on large chromatogram tables.** Each main-pass loader decodes the
  next batch of its chunk while it copies the current one, and a chunk's value columns are
  assembled in parallel row blocks: on a HYE diaPASEF run the pass took 76.2 instead of 97.4 s
  at 20 threads and 59.1 instead of 76.0 s at 120, the features table byte-identical
  (docs/35_diapasef.md section 16).
- **`run-experiment` matches between runs by default with a second pass**
  (`mbr.strategy = "second_pass"`, the new default; it was `"none"`). The pooled first pass
  is kept as `first_pass/scored_combined.parquet`. Every target it accepts experiment-wide
  (`precursor_q <= mbr.q_anchor`) enters an empirical library with its paired library decoy,
  both at the precursor's cross-run consensus retention time (`second_pass/library/`), every
  run is searched again on that library from its converted spectra (`second_pass/<run>/`),
  and the pooled second pass is the experiment's `scored_combined.parquet`, which the split,
  quantification and report read. Per-run identifications at 1%: ProteoBench Astral
  entrapment +8.0% at an entrapment FDP of 0.95% -> 0.70% (three NN seeds); 22 HeLa runs
  on a human + yeast + E. coli library +16.9% at a species FDP of 1.42% -> 0.80%; 216 single
  cells +54-57% at an unchanged decoy fraction with no identification in 24 blank wells;
  6-run Orbitrap AIF +9.4%. The known gap is ratio compression (HYE mixture E. coli log2 A/B
  -1.71 -> -1.48): the quantities of precursors the second pass adds in runs where they are
  weak. Falls back to the first pass, with a warning, when it accepts nothing or the second
  pass extracts no decoy. `"none"` restores the previous behaviour; the config hash of
  every configuration changes, because the default is serialised. The rescuable-tier
  transfer (`empirical_library` / `rt_transfer` / `full`) stays opt-in, now warns with its
  measured 2.3-2.7% transfer FDP, and is the only strategy that needs `mbr.python`
  (docs/12, "Second pass").
- **`rt_im_train.multihead_anchors` defaults to `"auto"`**, with the new threshold
  `rt_im_train.multihead_search_below` (default 2,500). The run that adapts the library is
  searched once to refit its multi-head calibration on search anchors when its seed search
  found fewer than that many anchors (distinct target base peptides at `q_train`), or enough
  only after relaxing `q_train`; otherwise it keeps the seed anchors, as before. `auto` is
  `seed` wherever an explicit `search` would be refused or inert, keeps
  `experiment.overlap_front_threads` (the bootstrap then runs on the adaptation's thread
  share), and records its choice in the library's `.summary.json` (`anchors_auto`) and one
  INFO line. Measured through the engine, three NN seeds per arm: single-cell HeLa (1,249 seed
  anchors) +5.1% real precursors at entrapment FDP 0.84-1.04% -> 0.73-0.74%; Orbitrap AIF
  entrapment (5,025) +0.9% at an unchanged FDP; ProteoBench Astral entrapment (13,786) +0.46%
  at a paired FDP of 0.84-0.91% -> 0.85-0.88%, for +51% wall clock on that three-run bulk
  experiment, which the threshold avoids. A configuration that sets neither field keeps its
  config hash and, on a run with at least 2,500 seed anchors, its output; on a run with fewer
  the output changes. `"seed"` restores the previous behaviour (`docs/08_rt_im_train.md`
  section 4f).
- **A native MS1 noise filter for diaPASEF, on by default** (`convert.tdf_ms1_denoise`): the
  native reader keeps only MS1 points that form a run of at least 5 occupied mobility scans,
  drops MS1 features no diaPASEF window reaches and the weak m/z halo of bright ions, with the
  method and default MS1 settings of dnoise (Garrett, Diedrich and Yates, bioRxiv 2026, MIT);
  retrace filters its raw MS1 frames the same way. MS/MS spectra are untouched. Six HYE
  diaPASEF runs: identical identifications with 8.7% of the MS1 points; 15 min E. coli run
  (three NN seeds): 14,121 against 14,044 peptides at 1%, entrapment FDP 0.30-0.38% against
  0.39-0.46%. `false` restores the unfiltered MS1; only diaPASEF input reads it.
- **`multihead_anchors = "auto"` also chooses search anchors on diaPASEF**: every adapting
  run whose converted spectra carry 1/K0 is searched once to refit its multi-head
  calibration, whatever its seed anchor count. On diaPASEF the gain does not fall with the
  count: the six 60 min HYE runs of the ProteoBench diaPASEF module (11,144 seed anchors)
  +5.7% peptides and +6.5% ProteoBench ions at k = 3, `w_rt` 40-45 s -> 24-27 s, one seed;
  the 15 min E. coli run (4,639) +0.6% over three seeds at an entrapment FDP of 0.42-0.51% ->
  0.39-0.46%. The cost is one bootstrap pass on the first run (about 6 min on the 60 min set).
  `anchors_auto` records `ion_mobility`. 3D runs are unchanged; `"seed"` restores the
  previous behaviour on diaPASEF (`docs/08_rt_im_train.md` section 4f).
- **The NN worker releases the raw handoff as it copies it.** Each copied 131,072-row group of
  the memory-mapped handoff leaves the worker's resident set (`MADV_DONTNEED`), so the
  handoff and the worker's matrix are no longer resident at once: the pooled rescore of six
  HYE diaPASEF runs (28.5 million PSMs) peaked at 51.0 instead of 98.3 GB with the same
  98,524 peptides at 1%. No effect on Windows or on a parquet or PIN handoff.
- One version-floor check for interpreter discovery, `doctor` and the sidecar launch
  (`Role::version_floor`, `sidecar::require_version`) (#185).
- **`run-experiment` runs the first run's finish among the other chains** when its library
  adaptation searched it (the RT bootstrap), and the feature-loader and retrace-reader pools
  grow by the chains in flight under `parallel_runs = "auto"`. Six HYE diaPASEF runs, with the
  other speed changes of this release: 41.6 instead of 49.9 min, every output bit-identical
  (docs/35_diapasef.md section 16).
- One extract-to-compete chain for `run` and `run-experiment` (`stages::chain`), with the
  manifest records and the lent MS2 decode of single-run `run` (#186).
- **Extract skips the MS1 traces a retrace skeleton zeroes.** About half of extract's busy time
  on a HYE diaPASEF run was the MS1 reads of the three isotope traces per candidate, which the
  skeleton then zeroed because retrace rebuilds those rows; the chromatogram table is
  unchanged.
- `CLAUDE.md` corrected: `retain_top_peaks` writes an unscored sidecar and
  `promote_top_peaks` writes scored rows (#187).

### Added

- **A diaPASEF extraction gate, on by default on spectra that carry 1/K0**
  (`extract.gate_support_min`; unset is 0.845 on 1/K0 spectra and off otherwise, 0 turns it
  off): a second threshold on the window-mean score plus apex intensity, MS1 and three 1/K0
  terms, fitted on targets only. It is a speed default that costs identifications. Six 60-min
  HYE diaPASEF runs: 41% of the candidates of the window-mean gate at 0.6, 26.8 instead of
  41.6 min, 96,955 instead of 98,524 peptides at 1% (-1.6%) and 86,877 instead of 89,973
  ProteoBench ions, at unchanged or slightly better quantification; a window-mean threshold
  of 0.75 keeps 45% for 96,154 and 84,912. Six 5-min HYE runs (two NN seeds): 38,478 instead
  of 39,164 peptides in 22.5-23.5 instead of 42-46 min. The E. coli entrapment run (three
  seeds): 13,892 instead of 14,121 peptides at an entrapment FDP of 0.32-0.35% against
  0.30-0.38%; 0.82 loses 0.8% there for less of the speed. The gate diagnostics carry the
  window-mean score (`gate_window_mean`). (docs/35_diapasef.md section 16.)
- **A prefilter before the classifier** (`rescore.prefilter_keep_decoys`, default 0.35; 0
  restores the previous behaviour): a cross-validated logistic regression on 32 feature
  columns (`rescore.prefilter_features`) scores every competed PSM out of fold, and only the PSMs above the decoy that completes the
  given fraction of the decoys go to the classifier. The share of rows kept follows the pool.
  At 0.35, pooled rescores of stored competed tables (NN seeds 0-2 unless stated): six HYE
  diaPASEF runs (seed 0) 98,412 against 98,524 peptides at 1% in 8:39 instead of 14:56 at
  20.6 instead of 51.0 GB; six Astral HYE runs 116,660 against 116,571; one HYE Orbitrap run
  63,053 against 62,960; 22 HeLa runs on a human + yeast + E. coli library 352,838 against
  352,096 human precursors per run at a species-entrapment FDP of 1.81% against 1.79%, in
  6:04 instead of 10:35 at 13.8 instead of 33.6 GB; 24 single cells pooled 169,007 against
  168,249 precursors with 379 against 374 carbamidomethylated targets (the cells were not
  alkylated). Under `native_tda` it also raises sensitivity: six Astral runs 96,840 -> 105,400
  peptides, and the 22 HeLa runs 197,636 -> 254,382 human precursors per run at a
  species-entrapment FDP of 2.01% against 2.08%, in 14:36 instead of 39:02. A pool with fewer
  decoys than `rescore.min_train_decoys` (100 at least) is not cut, and neither is one below
  `rescore.prefilter_min_psms` (default 1,000,000 PSMs): on the 27,376-PSM Orbitrap AIF
  entrapment run the cut saved 2 s of a 10 s rescore and cost 1.3% of the real precursors at an
  unchanged FDP, so single runs of that size are scored as before.
  (docs/35_diapasef.md section 16.)
- **Search-anchored multi-head calibration** (`rt_im_train.multihead_anchors = "search"`;
  `"auto"`, the default, chooses it on runs short of seed anchors, see Changed). The run that
  adapts the library (a single `run`, the first run of `run-experiment` under `rt_library_scope = first_run_only`, or every run under
  `per_run`) is searched once on the seed-anchored library, in `<run>/rt_bootstrap/`
  (rt-im-train, extract, features, compete and a single-run rescore). Its targets at
  `precursor_q <= q_train`, with observed RT = `apex_rt`, are written as
  `rt_bootstrap/search_anchors.parquet` (new artifact `rt_bootstrap_anchors`, v1), the
  multi-head calibration is refitted on them, and the run continues on the refitted library
  under the usual file names. Too few search anchors (`min_seed_for_calibration` distinct
  base peptides) or a failure in the bootstrap pass keeps the seed-anchored library with a
  warning. The library's `.summary.json` records `anchor_source`, and a single run's manifest
  names the RT model `...-multihead-<N>-search-anchors`. Refused with `finetune_deeplc`,
  `multihead_calibration = 0` and `groups.window_groups > 1`; it turns off
  `experiment.overlap_front_threads` for the first run. Measured outside the engine on 24
  single-cell Astral runs: held-out RT error p95 5.35 s -> 3.5 s in 24 of 24 runs, and +7.3%
  / +4.0% precursors at an unchanged decoy fraction. Entrapment with three seeds per arm
  (bootstrap emulated outside the engine, engine path checked against it on six runs):
  ProteoBench Astral entrapment +0.6% at paired FDP 0.88% in both arms, Orbitrap AIF E. coli
  entrapment +0.9% at an unchanged FDP, single-cell HeLa on a human/yeast/E. coli library
  +6.3% with FDP 0.96% -> 0.77%; a 22-run single-cell HYE mixture quantified 7.2% more
  proteins at an unchanged ratio error; the 216-cell plate on one bootstrapped library gave
  +7.8% / +5.5% precursors at decoy fraction 0.0097 in both arms. It costs one extra
  extract-to-rescore pass and one extra library prediction per adapting run, once per
  experiment under `first_run_only`: +63 s on one single-cell run with the DeepLC projection
  cache on, about 2x that run with it off (`docs/08_rt_im_train.md` section 4f).
- **diaPASEF (timsTOF) support.** Native diaPASEF input with ion mobility, ported in a
  series of pull requests from the IM branch (PR #140, rodvrees) onto main's mechanisms;
  `docs/35_diapasef.md` is the guide. A 3D (mzML) run writes the same artifacts, reports and
  manifest entries as without it; every 4D column and artifact version is written only when
  the spectra carry 1/K0. The TIMS options were added off by default; within this release the
  MS1 noise filter, the diaPASEF gate, search anchors and four windows in flight became the
  defaults on diaPASEF input (entries above). `configs/examples/diapasef.json` is the measured
  recipe.
  Measured on one E. coli diaPASEF run (timsTOF Ultra 2, 15 min, 50 ng, FASTA library, strict
  `nn_torch`, one seed, decoy fraction 0.98% in every arm): 8,735 peptides at 1% with the
  native reader alone, 12,624 with every step below through the re-pick.
- **Native diaPASEF reader and window identity on (m/z, 1/K0)** (#188). A Bruker `.d` with
  diaPASEF frames (`MsMsType` 9, no 8, TDF compression 2) is read natively through timsrust
  0.4.2 and keeps the 1/K0 of every peak; every other Bruker `.d` keeps msconvert, and only
  those are warned about discarded ion mobility. Spectra and isolation windows are v2 on such
  input (`im` per peak, the slot's 1/K0 bounds), reports record `params.reader = "timsrust"`,
  the `convert.tdf_*` centroiding keys are new (valley fractions 0), and scans are grouped by
  `IsolationWindow::key()`, m/z and 1/K0 bounds. Grouped runs and the prescreen are refused on
  diaPASEF input. `peak-census` and the desktop application read a `.d` without msconvert.
  On the E. coli run the IM branch measured 8:45 end to end natively against 45:30 for the
  msconvert route; on main the native run takes 7:55.
- **Library and calibration 1/K0** (#189). `predict_frag.im_predictor` (`none` | `im2deep` |
  `auto`) with `scripts/im2deep_worker.py` (IM2Deep >= 2.0.0, `MUMDIA_PYTHON_IM2DEEP`,
  `Role::version_floor`), a nullable `predicted_im` (`fragment_library_precursors` v2 only
  when a library has 1/K0; the importer maps `IM`/`IonMobility`), the seed's `observed_im`
  (`seed_psms` v2), `search_seed.count_fragments_once`, and a per-charge linear 1/K0
  calibration in CCS space with a held-out `w_im` in `run_windows` and `cal.json`.
  `scripts/_torch_threads.py` is the one torch thread policy. With the valley splits at 0.5:
  10,544 peptides (+20.7%).
- **Extraction and features with 1/K0** (#190). `extract.im_gate` (`off` | `fragments` |
  `auto`), `psms_extracted` v4 evidence (`apex_im`, `apex_im_mad`, `ms1_apex_im`,
  `im_pred_cal`), chromatograms v3/v4 with per-point 1/K0, the `ion_mobility` feature family
  behind `features.im_features` (`off` | `on` | `auto`), `search_seed.frag_tol_mad_k`,
  `rescore.shadow_im_tolerance`, and row groups encoded in flight on the codec pool. Gate and
  family: 11,072 peptides (+5.0%).
- **Retrace** (#191). `retrace.enabled` rebuilds every fragment and MS1 trace point from the
  raw timsTOF events after extract, and `retrace.repick` chooses the apex again in retention
  time and 1/K0 among the `retain_top_peaks` peaks; one in-place `psms_extracted` patch,
  `retrace.apex_features` (`imc_ref_w`), `mumdia retrace`, one shared leave-one-out
  reference-correlation kernel and one `masscal.json` reader. Retrace 11,688 (+5.6%), re-pick
  12,624 (+8.0%) at an 18.7-18.8 GB peak.
- **RT anchor guards and the second pass on diaPASEF** (#192). `rt_im_train.anchor_x_filter`
  (Q1/Q3 +/- 3 IQR on the anchors' predicted iRT, off) and a multi-head output-range guard in
  `deeplc_finetune.py` (a no-op when nothing is out of range). The second pass gains a
  consensus 1/K0, a 1/K0 window floor from each run's first-pass `w_im`, a quantification
  trace pad and diagnostics on runs with 1/K0, and is no longer refused on diaPASEF input.
- **Cross-run quantification** (#193). `quant.fragment_selection = cross_run`,
  `quant.baseline_source` (`run` | `experiment`) and `quant.fixed_scan_halfwidth_scale` switch
  on a two-pass cross-run step in `run-experiment` (`fragment_quant` v5 only under the export,
  `quant --export-cross-run`, `quant --cross-run-from`). Instrument-agnostic code, measured on
  HYE diaPASEF only (docs/12).
- **Documentation, recipe and bench** (#194). `configs/examples/diapasef.json` (also
  checked by `shipped_configs_parse`, which now finds the repository's configs; it had
  resolved one directory short and checked none), `docs/35_diapasef.md` completed (data
  model, measured ladder, closed levers, loss diagnosis, open arms, limits), and
  `bench/tims/` (`tims_loss.py`, `tims_compare.py`, `tims_im_check.py`,
  `tims_centroid_pairs.py`, against a neutral `--reference` table),
  `bench/feature_selection/fs_univariate.py` and `fs_loss_evidence.py` (`rank_auc` in
  `fs_lib.py`, no scikit-learn), and `bench/make_entrapment_fasta.py`.
  `env/mumdia-peptdeep.yml` pins `pyarrow<20`: peptdeep 1.5.1 requires NumPy 1.x, which
  pyarrow 26 refuses at import.

### Fixed

- **Cross-validation folds are filled when every fold key shares a factor with the fold
  count.** Rescoring assigns a PSM to fold `base_peptide_id % folds`, and the six-run HYE
  diaPASEF pool carries only even `base_peptide_id` values, so `rescore.folds = 2` put every
  PSM in fold 0 and the `nn_torch` worker stopped ("fold 0 is empty in training or
  holdout"). When the plain modulo would leave a fold below half its share, the engine
  (`rescoring::fold_assignment`) and the worker (`fold_keys_for`) now fold on a splitmix64
  mix of the key and say so; any other key set keeps its folds, so results at the default 3
  folds do not change. Measured on that pool at 2 folds (three NN seeds): 97,731 peptides at
  1% against 98,414 at 3 folds, for 8% less rescore wall time, because the folds train in
  parallel.

## [0.6.0] - 2026-10-11

### Added

- **The instrument is read from the mzML header** (`instrument.rs`). `convert` records the
  model (`MS:1003378` "Orbitrap Astral", `MS:1002877` "Q Exactive HF-X", ...) and whether an
  Astral analyzer is listed in every spectra report (`params.instrument`) and in the log.
- **Decoys with DIA-NN-predicted spectra for imported libraries** (`scripts/predict_decoys.py`,
  #168, #169). `build` takes `make_reverse_decoys.py` output, has DIA-NN predict the decoy
  sequences, re-exports and imports the prediction, and merges it: each decoy keeps its
  sequence, pairing, precursor m/z and iRT, and its fragments become the prediction. Shift
  decoys are refused (they carry the target's sequence); a decoy DIA-NN does not predict is
  dropped with its target; the merge streams by row group (a 203M-precursor library merged in
  49 min at 52 GB). The README recipe and the desktop DIA-NN build run it. ProteoBench Astral
  entrapment: paired FDP 1.68% -> 0.85% at a reported precursor q of 1%.
- **Window-mean extraction gate** (`extract.gate_mode = window_mean`, `extract.gate_rt_weight`)
  and the window-entropy gate it was compared with. The window-mean score is the mean of the
  square-root entropy similarity, the predicted-weighted fragment coverage and the square-root
  cosine of the spectrum summed over the apex +-2 scans, minus 0.2 times the RT error over the
  window half-width on its side.
- **Sensitivity options from the single-cell study** (#166): `extract.ms1_calibrate` and
  `extract.ms1_ppm_offset` (the MS1 offset from the seed; also in the banded path since #167),
  `extract.ms1_scan_halfwidth`, `extract.emit_rt_window` with the `rtw_*` feature family, the
  fixed-window `wf*` feature family, `rt_im_train.local_window_anchors` /
  `local_window_multiplier` (widen-only local RT window), `rt_im_train.composition_correction`
  (Huber regression of the anchors' residuals on charge, length, internal K/R, His and Met-ox,
  sparse terms ignored and the shift bounded), `rescore.shadow_min_shared` / `shadow_ppm` /
  `shadow_rt_s` (shadow demotion), and, opt-in, `rt_im_train.loess_robust_iters` and
  `search_seed.frag_tol_floor_ppm` (default 5, the previous fixed floor).
- **`rescore.min_train_decoys`** (default 100): with fewer decoys in the training population
  the classifier is not trained and candidates are ranked by `prelim_score` with plain
  target-decoy competition (`prelim_score_few_decoys` in the report). Very small or very clean
  runs previously over-fitted or failed.
- **`extract.apex_refine_intensity`** (opt-in, #161): picks the brightest signature scan inside
  the count-qualified region. On a tailing peak the rolling distinct-fragment count puts the
  apex a scan late (41% of accepted precursors on Astral REP1); this put 85% on the intensity
  maximum.
- **Desktop: visDIA** (#170). An optional third environment installs visDIA (`mumdia-viewer`,
  pinned to commit 13b3a9c), and "Open in visDIA" on the Results and History screens starts it
  on a results folder and opens it in the browser; viewers stop when the application closes.

- **Fragment-rarity candidate prescreen** (`mumdia prescreen`, `prescreen.enabled`, off by
  default; docs/34). A port of the tagbench prototype: each candidate is scored on the spectra
  of its own isolation window inside its calibrated RT bounds (unique matched peaks weighted by
  their per-window spectrum rarity, half weight below m/z 300, divided by sqrt(length), maximum
  over spectra and both orientations), and kept above a label-blind calibration quantile
  (presets 0.52 / 0.54 / 0.75 / 0.90). Equal to the prototype rule on 1,500 sampled candidates.
  Uncapped by default; 300 peaks is a comparison setting. Modification scope with any/all
  semantics and a recorded bypass below 100 calibration candidates. Selectable, off-by-default
  components: database-free tag discovery and retrieval with a rescue route, delayed
  modification enumeration, complementary-ion and blind mass-hypothesis evidence with optional
  MS1, whole-path RMS weights with gap edges, fragment-trace pooling, backbone/position index
  evidence, and family support for localization siblings. Measured on Astral REP1 (HYE library)
  the balanced preset removes 54.0% of the candidates, keeps 99.39% of the precursors accepted
  without it and costs 0.62% of the peptides at 1% (3 NN seeds); on the AIF entrapment run it
  removes 56.5% with identical extraction output and entrapment FDP. It does not shorten
  extract, whose cost follows the spectra rather than the candidate count, so it stays off.
- **Prefilters before prediction, without retention times** (`prescreen.tag_prefilter`,
  `prescreen.score_before_prediction`, off by default; docs/34 sections 5b and 6). Both run on
  the peptidoform table (FASTA mode) or the imported library before MS2PIP, DeepLC and the seed
  search, so predictions are made only for the survivors; every later stage uses predicted
  retention times as usual. The tag prefilter keeps a candidate when one of its trimers was
  observed in its isolation window: 56-58% removed with 100% kept on Orbitrap AIF data (E. coli
  FASTA run 11.1 -> 4.5 min, 25.4 -> 14.7 GB), 16.5% on Astral, nothing on immunopeptidomics.
  The score before prediction is the fragment-rarity score over the whole gradient with the new
  `crowding_exponent` (0.25): on the 203M-candidate immunopeptidomics library it removed 54%,
  kept 97.0% of the accepted precursors end to end and cost 3.5% of the peptides for 25% less
  wall time and half the memory (3 NN seeds); on a FASTA search with Phospho STY, Acetyl K and
  Deamidated NQ it removed 63% of the peptidoforms for -0.4% peptides, 3.2x less wall and 3.4x
  less memory. Single-file `run` only. Also `prescreen.repeat_bonus` and positioned tags
  (`tags.positioned`, `tags.positioned_residues`), both measured and off.
- **Prescreen speed-ups with bit-identical scores**: a per-spectrum bin-occupancy bitmap and
  upper-bound pruning over a per-window inverted bin index. Astral without retention times 4:40
  -> 1:11, immunopeptidomics with retention times 18:53 -> 6:42, scores identical over the whole
  10.9M and 203M libraries.

- **Desktop Search screen: prescreen, bands and modifications.** The prescreen (off, before
  prediction without retention times, after the RT calibration, or the tag prefilter, with a
  strength), the window-group bands (automatic for this machine, off or custom) and the
  modifications are set on the Search screen and merged onto the preset through
  `derive_config`. The automatic band plan comes from the machine's physical memory and the
  size of the search space (read from the library footer, or estimated from the FASTA: 1,925,388
  against the engine's 1,922,388 precursors on E. coli) through a memory model fitted to the
  docs/33 peaks, and bands only when the unbanded search would not fit. Combinations the engine
  refuses are refused before anything is built or started.
- **Modification catalogue** (`mumdia-core/src/modifications.json`): 34 residue modifications by
  UniMod name, accession and monoisotopic delta, read by the engine's mass table and listed by
  the desktop, so a name the Search screen offers is always one the engine accepts. The eleven
  names of the previous table keep their masses exactly; the additions include alkylation
  alternatives, oxidation products, acylations, methylations, `GlyGly`, `HexNAc`, `Hex`,
  `Sulfo`, `Palmitoyl` and `Biotin`, each checked against its elemental composition by a test.

### Changed

- **`extract.apex_count_window` defaults to `"auto"`**: 1 on an Orbitrap Astral, 5 on every
  other instrument and on spectra converted before the instrument record existed. A number
  is used as given. The example and Docker configurations no longer set 5. Window 1 against 5
  with the other 0.6.0 defaults, mean of three NN seeds: Astral HYE +1.3% peptides (125,561 ->
  127,197), the ProteoBench Astral entrapment module +1.0% precursors (paired FDP 0.86% ->
  0.84%), an Astral single cell +2.4% precursors, an Astral HeLa entrapment run +3.6% human
  precursors at a measured FDP of 1% (FDP at the reported 1%: 0.89% -> 0.71%). On the
  Orbitrap (one seed) AIF HYE -0.9% and the AIF entrapment run -0.8%, hence per instrument.
  On every benchmark above, the new engine resolving "auto" was byte-identical to the
  previous engine given the window explicitly.
- **`search_seed.two_pass_mass_cal` defaults to `true`.** Mean of three NN seeds against the
  other 0.6.0 defaults: Astral HYE +1.8% peptides, ProteoBench Astral entrapment +1.1% precursors,
  Astral HeLa entrapment +2.0% human precursors at a measured FDP of 1%, Orbitrap AIF HYE
  +0.5%. Two costs come with it. An Astral single cell loses 2.9% of its precursors, and the
  measured FDP at a reported 1% rises a little in every entrapment test: AIF entrapment
  0.99% -> 1.02% (real precursors at a measured 1%: -0.2%), ProteoBench paired 0.86% -> 0.88%,
  HeLa 0.89% -> 0.97%. Set it to `false` for single-cell input or where that margin matters.
  With both changes on Astral: HYE +3.5% peptides (130,000), ProteoBench +2.1% precursors at
  a paired FDP of 0.89%, HeLa +3.4% at a measured FDP of 1%, the single cell -0.7%.
- Of the other single-cell settings, `extract.presence_min_coelution = 1` raised the AIF
  entrapment FDP at a reported 1% to 1.06%, `extract.apex_refine_intensity` cost 2.9% on the
  Astral HeLa entrapment run and `rt_im_train.p_rt = 0.9` lost on both entrapment searches
  (one seed each), so they keep their defaults.
- **Dependencies**: arrow and parquet 59 -> 60, mzdata and mzdata-bindata 0.66 -> 0.67.4
  (together; Dependabot proposed them separately, which left two mzdata-bindata versions in
  the lockfile), bytes 1.12.1, clap 4.6.7, serde 1.0.229. parquet 60 serves the page index
  per row group (`ParquetMetaData::page_index_for_row_group`) instead of as nested vectors;
  the band splice and the partial-read planner use it. Smoke outputs are byte-identical to
  those before the update.
- **The CI check of `THIRD_PARTY_LICENSES.md` and `sbom.cdx.json` tolerates crate versions**
  (`ci/_lockfile_versions.py`). Dependabot does not run the generators, so every one of its
  pull requests failed CI on a version string. The check still fails when a crate, a second
  version of a crate, a licence or a notice changes; `--check --strict`, which the release
  gate runs, compares exactly.
- **Build**: the Docker image builds on `rust:1.99-bookworm`; desktop crates and CI actions
  take their minor and patch updates.
- **The extraction gate is the window-mean gate at 0.6** (#166). At near-single-ion intensity
  a fragment is present in one scan and absent in the next, so any single-scan score is noise;
  summed over five scans it is not. Against the apex-Pearson gate at 0.2 and the ungated
  search (single seed, the other options on): Astral HYE 124,623 / 127,861 / 127,849 peptides
  at 20:41 / 33:25 / 14:41 and 18.0 / 50.0 / 15.5 GB; Orbitrap AIF HYE 87,559 / 88,524 / 88,526;
  AIF entrapment 11,629 / 12,010 / 12,056 real precursors at a measured FDP of 1%. It keeps
  every identification of the ungated search with a fifth to an eighth of its candidates.
- **The sensitivity options above are on by default** (#167): `extract.ms1_calibrate`,
  `extract.prec_tol_ppm = 3` (was 20), `extract.ms1_scan_halfwidth = 1`,
  `extract.emit_rt_window`, `extract.fixed_scan_window = 2` (was 3),
  `rt_im_train.local_window_anchors = 100`, `rt_im_train.composition_correction`,
  `rescore.shadow_min_shared = 3`, and the `wf*` and `rtw_*` feature families
  (`MUMDIA_WINDOW_FEATURES=0` / `MUMDIA_RTW_FEATURES=0` leave them out). So that none of them
  can fail a run: a standalone `rescore` without library fragments skips shadow demotion with
  a warning, an explicit `adaptive_rt_window` takes precedence over the local window, and a
  seed without peptidoform or charge skips the composition correction. A 3 ppm precursor
  tolerance is not measured on timsTOF data.
- **A seed short of RT anchors relaxes its cut, then skips multi-head calibration**
  (`rt_im_train.anchor_q_ladder`, default 0.02 then 0.05) instead of failing; seen on a single
  cell whose seed had no anchor at 1%.
- **Desktop** (#170): opens on Setup; a DIA-NN that is installed and runs counts as
  licence-acknowledged until the user answers (an untick is stored; the 1.8.1 download still
  needs an explicit tick); FASTA libraries default to "Predict it with DIA-NN" whenever it can
  be used, with all cores but two; the preset defaults to `diann-library`; Settings shows twelve
  common settings first and the rest under "In-depth settings"; the Progress tab stays
  reachable during a library build and lists every command the build runs; the prescreen
  explains that a removed candidate can never be identified. The library cache recipe is
  version 3, so libraries cached with copied-intensity decoys are rebuilt.
- **Per-candidate elution bounds are the default** (#162) (`features.bound_from_confident = false`,
  was true). The shared left/right half-width learned from the confident seed set cut every
  peptide whose peak is wider than the median short (visDIA showed identifications missing
  their last scan). Measured 2026-10-03 on server A, 5 NN seeds per arm: Astral REP1 on the HYE
  library +2.20% peptides at 1% (Welch t +15.7), the Orbitrap AIF entrapment run +0.17%
  (t +0.9) at an unchanged entrapment FDP (0.989% -> 1.000%, 2 SE 0.039); the share of IDs
  whose above-half-maximum peak extends past their bounds fell from 20% / 26% (left / right) to
  2% / 6% on Astral. `true` restores the shared width.
- **Quantification integrates a fixed +/-3-sample window around the identification apex**
  (`quant.fixed_scan_halfwidth = 3`, was 0, the walked window). On the six-file Astral HYE
  experiment (one seed, 63,141 precursors quantified in at least two runs per condition) the
  median |log2 ratio error| went from 0.266 to 0.163, the species-equal error from 0.322 to
  0.201 and the median CV from 0.19 to 0.10, with the same identifications. The window is in
  samples of the precursor's isolation window, so it scales with the cycle time. `0` restores
  the walked window.

### Fixed

- **A search with no training signal finishes instead of failing.** When `nn_torch` cannot
  select a single training positive (no feature separates targets from decoys at the training
  FDR, even on the loosened first selection), the worker exits with code 3 and the engine
  ranks by the untrained `prelim_score` with plain target-decoy competition, also under
  `rescore.strict`, with a warning and `classifier = "prelim_score_no_training_signal"` in the
  scored table's report. Found on a 2 uL single-cell Astral run searched with the desktop
  defaults, which stopped in rescoring with no results; DIA-NN 2.7 found 2,901 precursors in
  it, and MuMDIA with the single-cell settings 1,440.
- **The desktop application writes each search's log to `mumdia-console.log`** in its results
  folder. The interface kept the log only in memory, so a failed run could not be diagnosed
  once the window closed.
- **The Docker image's rescore environment pins `pyarrow<26`.** pyarrow 26.0.0 needs
  numpy 2 at import without declaring it, and the environment keeps numpy below 2 for
  mokapot 0.10.0, so the image built but its sidecars failed to import pyarrow.
- **Decoy collisions up to I/L** (#160): the engine digest, `make_reverse_decoys.py` and
  `augment_library.py` compared exact sequences, so a decoy that differs from a target only by
  I/L (the reversal of IEVNVELR is LEVNVEIR) passed, and collected that target's signal. 1,722
  decoy sequences of the imported HYE library and 6,198 of the AIF entrapment library were such
  collisions; all three checks now compare with I and L as one residue.
- **`extract.ms1_calibrate` in the banded path** (#167): `groups.window_groups > 1` passed the
  configured extract settings straight through, so the MS1 offset was never applied there; it
  is now learned once from the pooled seed.
- **Desktop**: leaving the Progress screen during a DIA-NN library build left no way back to
  it, and its command panel stayed empty during the build (#170).

## [0.5.0] - 2026-09-29

### Added

- **`groups.window_groups` searches a run one isolation-window group at a time.** The
  run's windows are cut, in ascending m/z, into contiguous groups whose library bands hold
  about the same number of precursors (planned from the precursor table's row-group
  statistics, no table read). Each group's band is written as a precursor table of its own
  and searched as a library of its own: seed, RT calibration windows, extract, features and
  compete see one band's precursors, fragments (by id range from the shared fragment table)
  and accepted rows, so the search's memory is one band's worth rather than the library's.
  A `seed-pool` stage then puts the bands' seeds on one q scale with library-wide ids and
  combines their mass calibrations by calibrant count; under `groups.calibration = global`
  (the default) every band's RT model and windows are fitted on the pooled anchors, under
  `per_group` on its own. A `pool` stage rewrites the band tables with library-wide ids,
  keeps one row per candidate where overlapping windows searched it twice (the higher
  `prelim_score`), and writes the standard `psms_extracted`, `chromatograms`, `features`
  and `psms_competed`, so rescore, quant and report run unchanged and the manifest, the
  run-level `cal.json` and the per-artifact reports keep their shape (band artifacts are
  recorded as `name[gNN]`, under `groups/gNN/`). Measured on the CI fixture with three and
  five groups against the ungrouped run: 151 against 150 stripped peptides, 149 shared,
  every smoke assertion passing and the grouped run byte-identical on repetition.
  At real scale (AT10234AUH against the 142.7M-precursor 8-12-mer immunopeptidomics
  library, eight groups, measured with a zero-code harness) the grouped extraction with the
  run-wide calibration reproduced the monolithic extraction row for row (22,850,003
  candidates, identical apex retention times) at 22-96 GB per group against 173 GB, and the
  pooled rescore gave the same 11,271 precursors at 1% (10,346 peptides against 10,213,
  within seed spread) in 107 min against 329 min for the same stages. Per-group calibration
  failed on the same file: three of seven groups had no confident seed on their own q scale
  and ran unbounded, one aborting at 664 GB.
  `docs/33_window_groups.md` has the layout, the semantics of the two calibration modes,
  and what a band cannot see. Groups run one after another in one process; child-process
  parallelism and `run-experiment` support are the next steps. A grouped run refuses
  `rt_im_train.finetune_deeplc`, which would train a different model per group. A sweep of
  the group count on the same file (48, 64, 96 and 192 asked for, one per host) accepted
  22,850,003 PSMs in every arm, the monolithic count exactly; it also showed that a band
  cannot be smaller than one isolation window (114 here, so 192 became 94 bands), that the
  largest band falls only from 44 to 23 GB as bands shrink, because each pays a fixed cost,
  and that CPU roughly doubles past about 64 bands.
- **`mumdia pool` pools a grouped run's band artifacts from the command line.** `run` does
  this itself at the end of a grouped search; standalone it is for the case where the
  search finished and the run did not, which now costs a pool rather than a re-search.
- **`Library::load_range_with` loads one precursor m/z band of a library.** The precursor
  table is m/z-sorted with row-aligned ids, so a band is a row span: it is found from the
  parquet row-group statistics plus one decode of `precursor_mz` over the boundary groups,
  and `TableFile::open_rows` then reads only the row groups that cover it, trimmed by a row
  selection. Fragments come the same way when their table is sorted by `candidate_id` at
  row-group granularity; an unsorted table still loads through a filtered scan, with a
  warning. The slice carries local ids `0..n` and `Library::global_offset`, the file row of
  local id 0. This is the load an isolation-window-group search needs: a group of windows
  can only select precursors in its band, so a run searched group by group never holds the
  rest of the library. `TableFile::row_group_stats` exposes the footer statistics for
  planning such reads.
- **`mumdia sub-library` subsets a library to a set of candidates.** A second pass searches
  the survivors of a first pass (or of `prescan`) as a library of their own, which means
  keeping those precursors, renumbering them to the contiguous `0..n` the fragment index
  requires, and remapping their fragment rows. `scripts/assemble_survivors.py` did that by
  holding the whole precursor table plus a Python string per label: 44 GB and several
  minutes per call on the 142.7M-precursor 8-12-mer immunopeptidomics library. The engine
  streams both tables one batch at a time and keeps two `u32` per library precursor, about
  1.6 GB on that library. The keep decision is unioned over `peptidoform_id`
  (`--no-pair-link` opts out), so a target and its decoy are kept or dropped together and
  exchangeability is what it was in the full library, which is the semantics the script had.
  Not to be confused with an m/z band of a library, which is a row range the engine reads
  directly with no fragment table of its own. The script stays for existing recipes, with a
  note pointing at the command.
- **Helpers for very large predicted libraries** and `docs/32_large_libraries.md`, from the
  immunopeptidomics case study (59M and 203M precursors on one Astral run):
  `scripts/mz_range_survivors.py` (candidates inside the run's isolation range),
  `scripts/assemble_survivors.py` (survivors -> renumbered library, target/decoy pair kept
  together on `peptidoform_id`), `scripts/shard_parquet.py` (row-group-aligned split and
  concatenate) and `scripts/mh_shard_predict.py` (deduplicated, sharded multi-head DeepLC
  calibration: 125.9M unique sequences in 42 minutes over 12 CPU shards instead of 6 hours in
  one process). Measured yields and costs are in the document, including the seven-file
  orchestrated first pass and the second pass from the union of first-pass identifications
  (17,829 peptides pooled at 1%, 94-100% of DIA-NN's empirical-library second pass per file)
  and a measurement of what the sequence-tag screen can and cannot prune on DIA
  immunopeptidomics data, including the negative result for predicted-intensity-weighted
  tags.
- **`prescan.anchor_all` screens every candidate on every trimer.** The sequence-tag
  prescan (docs/21) screened a modification-bearing candidate on the trimers that cover
  its modified residue, which makes it a modform pruner (41.4M -> 4.9M candidates on a
  prenylation library, target:decoy survival 1.0000). With `anchor_all: true` every
  candidate is screened on every trimer of its sequence, so the prescan also prunes, per
  run, a library that is large on its own, such as a predicted immunopeptidomics library.
  It stays label-blind: both orientations of every trimer are emitted, a reverse decoy's
  tags are its target's, and both labels pass the same screen, so it reduces compute and
  never discriminates. `anchor_mods` may be empty under the switch. Default off;
  `docs/32_large_libraries.md` has what the screen can and cannot prune on DIA
  immunopeptidomics data.
- **`predict_frag.library_cache` reuses a FASTA-built library across runs.** `run` and
  `run-experiment` look the library up under a key of the FASTA's content hash, the
  `digest`, `peptidoforms` and `predict_frag` settings, `rng_seed`, the installed
  predictor versions, the worker scripts and the engine binary, copy a hit to the paths a
  build writes and skip digest, peptidoforms and predict-frag; a miss is built and stored.
  Entries are byte copies with a blake3 per file, checked on every hit, so the cache never
  shares a file with a run directory; a changed entry is rebuilt and replaced, and a killed
  store's temporary directory is removed after an hour. The run stays in FASTA mode. On by
  default (`"auto"`, see Changed). With the cache off, a FASTA run whose library can be
  searched as a library logs the `--lib-precursors` / `--lib-fragments` arguments, with the
  `rt_im_train.library_irt` value that keeps its retention-time handling, that would reuse
  it. A hit is byte-identical to a rebuild for the native
  predictors (checked in `ci/smoke.sh`); validate a sidecar configuration by searching
  one file twice with the same cache and comparing `peptides.tsv` and `proteins.tsv`.
- **`mumdia cache` shows, trims and clears the engine's caches.** `mumdia cache` prints
  the root, the bound and each cache's directory, entries and size (`--json` for a
  program); `prune` applies `MUMDIA_CACHE_MAX_GB` now; `clear` removes every entry. The
  desktop application lists the caches on its Setup screen as "Search caches" and clears
  them through it.
- **`experiment.parallel_runs = "auto"` sizes the per-run concurrency from the thread
  budget.** One run per 16 threads of `--threads` at most, never more than the runs, and
  each concurrent chain runs in a rayon pool of its own `threads / runs` threads, so
  extract's fan-out and the feature loaders see that run's share instead of each the
  whole pool. Chains are pulled from a queue, so a slow run no longer holds its
  chunk-mates' slots idle. On Linux the first conversion, the first seed and the first
  chain each run alone from a reset high-water mark and bound how many of the rest run
  at once (`VmHWM` against `MemAvailable`, lowered to the memory cgroup's headroom inside
  a container or a batch job); any other platform has no memory reading to bound them, so
  `"auto"` runs one chain at a time there. `VmHWM` does not count child processes, so
  chains that each run their own DeepLC adaptation (`rt_library_scope = per_run`) run one
  at a time under `"auto"`. The reset means `/usr/bin/time -v` no longer reports the
  lifetime peak of an `"auto"` experiment; use a sampling profiler. `0` means the same as
  `"auto"`, and an explicit number keeps the chunked scheduler on the engine's one pool.
  The smoke test checks that every parquet and TSV of a three-run fixture experiment is
  byte-identical to the sequential run with two chains at once. `"auto"` is the default
  (see Changed, which has the check at scale); `1` is the sequential experiment.
- **`extract.chromatogram_schema = 2`, a chromatogram layout (schema version 2) with
  identical downstream tables.** Each candidate's retention-time axis is stored once
  per parquet row group instead of on every row, each intensity trace from its first to
  its last nonzero value, and two `u32` columns (`trace_offset`, `trace_len`) rebuild the
  full trace. The two list columns are named `rt_axis` and `intensity_trimmed` in v2, so a
  reader that knows only v1 (an older engine binary, a script reading `rt`) stops at the
  missing column instead of misreading the table. The rule restarts at every row group, so
  each group decodes on its own, and features, quant and the pool rebuild the v1 rows bit
  for bit: `features.parquet`,
  `psms_competed.parquet`, `psms_scored.parquet` and the quant tables are byte-identical to
  a v1 run, checked in the Rust suite at every row-group size from one row to the whole
  table, by `ci/smoke.sh` (ungrouped, grouped pooled and per band, and with a seam at every
  row through the test knob `MUMDIA_CHROM_ROW_GROUP_ROWS`), and on three real runs. The
  table was 28.7% smaller on an AIF run, 50.3% on an AIF entrapment run and 15.5% on an
  Astral run (docs/15, "Layout v2"). It is the default (see Changed). Readers outside the
  engine and older engine binaries read only v1, so set `chromatogram_schema = 1` for
  them; `mumdia::chromatograms::rewrite` converts between the layouts.
- **`rescore.handoff = raw`, a handoff with no parquet codec on either side.** The
  `nn_torch` worker is given a `.raw.json` description naming a row-major little-endian
  f32 `.npy` matrix and a small parquet of the metadata columns. The engine writes each
  decoded batch straight into the matrix, and the worker copies it into its own with no
  decode and no column-to-row transpose, summing the float64 moments over the parquet
  handoff's 131,072-row groups, so the scores are byte-identical to `parquet` (checked on
  a fixture for both worker backends and on a 41,910-PSM and a 522,237-PSM competed
  table). The file is 4 bytes a value, so it pays where the codec, not the disk, is the
  limit. It is the default (see Changed); validate a new host by rescoring one pool with
  each handoff and comparing `psms_scored.parquet` byte for byte.
- **Concurrent fold training for `nn_torch` (`MUMDIA_NN_PARALLEL=K`).** The (seed, fold)
  tasks train in K spawned processes at a fixed per-process thread count
  (`MUMDIA_NN_PARALLEL_THREADS`), sharing the matrix through a read-only memmap. The
  epoch shuffle is then keyed per (seed, fold, iteration, epoch), which changes the scores
  once, like a seed change; they do not depend on K. `auto` is the default (see Changed),
  and `0` is the serial loop with its scores.
- **`groups.pool_chromatograms = false` has quant read a grouped run's band chromatogram
  tables directly.** The pool writes the overlap losers it finds anyway to
  `groups/overlap_losers.parquet` (`band`, `candidate_id`), and quant reads the bands'
  tables in band order, dropping each band's losers, so the pooled `chromatograms.parquet`
  (about 68 GB a run on the immunopeptidomics experiment) is neither written, hashed nor
  read. It holds for overlapping bands too. Default `false` since 2026-09-26 (see
  Changed). The quant tables are
  byte-identical either way (tests with two overlapping bands, including overlap
  candidates compete deleted in one band, and with a band whose row groups are all pruned;
  a smoke arm compares the quant tables and TSVs of the three-band fixture). What changes
  is the artifact set: no pooled chromatogram record, an `overlap_losers` record (schema
  `overlap_losers` 1, whose footer names the band tables it belongs to), and the quant
  report lists the band tables with `chromatogram_dropped_candidates`. The band
  directories are then the run's only chromatograms. `mumdia quant` takes several
  `--chromatograms` and `--overlap-losers` for the same read by hand, and refuses band
  tables that are not the ones the loser file names, in its order.
- **`groups.pool_competed = false` has rescore read a grouped run's band tables directly.**
  Rescore takes a table-to-source map (`competed_sources` in the scored report), so the
  bands' competed tables in band order give exactly the rows the pooled
  `psms_competed.parquet` holds, and that copy (about 83 GB a run on the
  immunopeptidomics experiment) is not written. It applies only when the bands' library
  row spans are disjoint and neither the candidate audit nor match-between-runs is on;
  otherwise the table is pooled and the log says why. Default `false` since 2026-09-26
  (see Changed). `psms_scored.parquet`
  is byte-identical either way (a smoke arm compares it); the manifest then has no pooled
  competed record, and `mumdia pool --groups-dir` rebuilds the table from the bands.
- **`psms_scored.parquet.report.json` records the NN worker's inherited environment.**
  When `nn_torch` ran, `params.nn_env` lists every `MUMDIA_NN_*` variable the worker
  inherited beyond the ones the engine sets. `MUMDIA_NN_SEED`, `MUMDIA_NN_THREADS` and
  `MUMDIA_NN_PARALLEL` change the scores and reach the worker only this way, so two runs
  of one configuration that differ in them are now told apart by the report.

### Changed

- **DeepLC 4.5.0 is the floor** (was 4.4.0): `mumdia doctor` fails below it, the engine
  refuses to launch a DeepLC worker with an older one, and both workers repeat the check
  (they still checked 4.1.1). Every environment pins `deeplc==4.5.0` (`env/docker-deeplc.yml`,
  `env/mumdia-deeplc.yml`, the desktop application's `env/console-requirements.txt`), which
  makes the projection cache, on by default, work everywhere. Measured before the floor
  moved (docs/08 section 4e; one host, environments identical but for DeepLC, 10 NN seeds
  per arm): an Orbitrap AIF entrapment run -0.062% peptides at 1% (Welch t -0.54, FDP
  0.984% -> 0.994%, +0.009 pp against 2 SE of 0.025) and an Astral run +0.099% (t +0.91),
  the same 80 heads selected on both. Rebuild an environment that has DeepLC 4.4.x; the
  desktop application shows its analysis environment as "update needed" and upgrades it
  in place.
- **The library cache and the DeepLC projection cache are on by default, in one bounded
  cache root.** `predict_frag.library_cache` and `rt_im_train.deeplc_projection_cache`
  default to `"auto"`: `libraries/` and `deeplc_projections/` under `MUMDIA_CACHE_DIR`, or,
  when that is unset, under the per-user cache directory (`$XDG_CACHE_HOME/mumdia` or
  `~/.cache/mumdia` on Linux, `~/Library/Caches/mumdia` on macOS,
  `%LOCALAPPDATA%\mumdia\cache` on Windows). A path in the configuration is used as given,
  and `null` (or `"off"`) turns a cache off; `MUMDIA_CACHE_DIR=off` turns both `"auto"`
  caches off. Together they are bounded by `MUMDIA_CACHE_MAX_GB` (default 100, GiB): after a
  library store and at the end of every `run` and `run-experiment` the least recently used
  entries are removed, never one used within the last hour, and a run that leaves the caches
  over the bound says so. A library hit is byte-identical to a rebuild (an E. coli FASTA
  search 14:56 -> 3:24 on a hit). The projection cache is float-equivalent to a plain
  prediction and reads the factored prediction matrix DeepLC 4.5.0 added, which is why
  4.5.0 is the floor (above). It was gated on 10 NN seeds a run before becoming the default
  (DeepLC 4.5.0, multi-head calibration): an Orbitrap AIF entrapment run gave the same
  peptides at 1% seed for seed (FDP 0.984% either way) and an Astral run -0.016% (Welch t
  -0.18). A miss computes the projection, and every call evaluates the heads, in the
  prediction's own shard plan, so a miss costs what a plain prediction costs: whole runs on
  128 threads took 3:15 without the cache, 3:16 on a miss and 0:56 on a hit (the
  entrapment run), and 5:14, 5:42 and 2:33 (the Astral run).
  `mumdia doctor` reports the root, the bound and each cache's size. The Docker image sets
  `MUMDIA_CACHE_DIR=/cache` (mount a named volume to keep it). A projection cache that
  cannot be written, lacks room or holds a damaged entry now falls back to a plain
  prediction instead of failing the run.
- **A library-cache store no longer fills the disk:** it is skipped with a warning when it
  would leave less than `MUMDIA_CACHE_MIN_FREE_GB` (default 10 GiB) free on the cache's
  disk, measured with `df -Pk` on Unix and macOS and .NET `DriveInfo` on Windows (no
  measurement, no check).
- **`rescore.handoff` defaults to `raw`** (was `parquet`). The `nn_torch` worker is given
  a row-major f32 `.npy` matrix, a metadata parquet and a `.raw.json` description, so
  neither side runs the parquet codec. The scores are byte-identical to `parquet`: the
  scored tables matched on a six-run Astral pool (4,987,557 PSMs) and a five-run Orbitrap
  AIF pool (9,218,534 PSMs), and the worker's load phase took 4.1 s with either handoff
  on the first and went from 30.0 to 5.2 s on the second. The stage walls moved with the
  NN training time rather than with the handoff. The matrix is exactly 4 bytes a value on disk, so the sidecar space check
  now refuses a work directory that cannot hold it, where the parquet handoff was only
  warned about; `rescore.handoff = "parquet"` restores the previous default, for a work
  directory short of room. mokapot and entrapment runs still receive the tab-separated PIN.
- **The NN rescorer trains its folds in parallel by default** (`MUMDIA_NN_PARALLEL=auto`;
  `0` restores the serial loop and its scores). The (seed, fold) tasks run in child
  processes, as many as the tasks and cores allow at the worker's torch thread count (the
  performance cores on a hybrid CPU, one process on a GPU), bounded so that each child's
  training rows fit in the available memory beside the shared matrix. The epoch shuffle is
  then keyed per (seed, fold, iteration, epoch), so the scores do not depend on the
  process count and move once, as a seed change would. Measured before the default changed
  (EPYC 9354, one rescore at a time): a six-run Astral pool 11:51 -> 6:15 and a five-run
  Orbitrap AIF pool 10:20 -> 7:31. Over 10 seeds a pool the peptides at 1% moved +0.02% on
  the Astral pool (t +0.17), -0.21% on the Orbitrap pool (t -2.23) and -0.22% on the
  entrapment pool (t -1.99, FDP 0.988 -> 0.963%): a small, consistent loss on two of three
  pools, accepted for the wall time. The engine's disk-space check before a rescore now
  counts the worker's matrix memmap unless `MUMDIA_NN_PARALLEL=0`.
- **Sharded DeepLC prediction and one retention-time adaptation per banded run are
  defaults:** `rt_im_train.deeplc_predict_shards = 0` (one process per 8 threads of the
  prediction budget) and `groups.rt_adaptation = "once_per_run"`. Both are
  float-equivalent rather than bit-identical, so they were gated on seeds before the
  default moved (EPYC 9354, 128 threads). Sharded prediction, 8 processes of 8 threads
  against one: a six-run Astral experiment 26:00 -> 18:02, a five-run Orbitrap AIF
  experiment 29:47 -> 21:04, an entrapment run 6:27 -> 3:32; the adapted library moved in
  at most 414 of 10,881,402 rows (at most 0.42 s) with the same 80 heads, and the peptides
  at 1% moved -0.09%, -0.04% and -0.05% over 10 NN seeds each, every one inside the seed
  spread, at an unchanged entrapment FDP (0.988 -> 0.984%). A budget of 8 or fewer threads
  (a desktop under the DeepLC thread cap) is still one process. One adaptation per banded
  run: a six-run Astral experiment at 16 bands 36:06 -> 25:39 and an eight-band entrapment
  run 5:44 -> 3:45, with 0.8% of the band rows moving by at most 0.07 s and the peptides
  at 1% +0.35% (3 seeds) and +0.24% (10 seeds; entrapment FDP +0.022 pp against two
  standard errors of 0.027). `deeplc_predict_shards = 1` and `rt_adaptation = "per_band"`
  restore the previous behaviour.
- **Five opt-ins that change no result are defaults:** `extract.chromatogram_schema = 2`,
  `experiment.parallel_runs = "auto"`, `experiment.overlap_front_threads = "auto"`,
  `predict_frag.defer_deeplc_to_multihead = true` and `groups.delete_band_intermediates =
  true`. Each changes the artifact set or the schedule, and each was checked byte for byte
  at scale before the default moved (EPYC 9354, 128 threads). The chromatogram layout,
  parallel runs and the overlap together, on a six-run Astral experiment and a five-run
  Orbitrap AIF experiment (imported HYE library, multi-head calibration, `nn_torch`): 24
  and 21 final tables identical to the sequential v1 run's, the experiments 32:49 -> 26:00
  and 44:37 -> 29:47, the chromatogram tables 4.75 -> 3.95 GB and 21.7 -> 15.4 GB. The
  deferred library DeepLC pass, on a FASTA search of the E. coli AIF file: the scored
  table, the three quant tables and both TSVs identical, 14:56 -> 12:29. Deleting the band
  intermediates, on an eight-band entrapment run: the same six tables identical. What to
  set for the old behaviour: `chromatogram_schema = 1` for a reader outside the engine
  that reads the `rt`/`intensity` lists of `chromatograms.parquet`;
  `defer_deeplc_to_multihead = false` for a FASTA build meant to be reused as
  `--lib-precursors` (its iRT is otherwise the native placeholder, and its model identity
  says so); `delete_band_intermediates = false` to re-feature a band later; `parallel_runs
  = 1` and `overlap_front_threads = 0` for the strictly sequential experiment. `"auto"`
  for `parallel_runs` now runs one chain at a time where there is no memory reading to
  bound it (any platform but Linux) instead of sizing from the threads alone, and
  `overlap_front_threads` takes `"auto"` (or `null`) beside a count: the threads beyond
  the physical cores, which the DeepLC thread cap leaves idle, so run 1's DeepLC keeps its
  thread count and the adapted library its bits (`0` where the cores cannot be read, on
  anything but Linux, or when `MUMDIA_DEEPLC_THREAD_CAP` is set).
- **`groups.pool_competed` and `groups.pool_chromatograms` default to `false`.** A grouped
  run no longer writes the pooled `psms_competed.parquet` and `chromatograms.parquet`:
  rescore reads the bands' competed tables and quant reads the bands' chromatogram tables
  with the overlap losers, as both did under `false` before. The results do not change. On
  one immunopeptidomics run (63 bands, 15,650,949 competed candidates)
  `psms_scored.parquet`, the three quant tables and both TSVs were byte-identical to the
  pooled run's, the run directory went from 152 to 80 GB, and the pool stage, a 77 GB
  splice, went from 66 s (30 minutes on a disk that sustained 22 MB/s) to nothing. On a
  six-run HYE Astral experiment (16 bands a run) all 36 outputs the two arms share were
  byte-identical, including the experiment-wide scored table, both TSVs and the MaxLFQ
  tables, and the experiment directory went from 31 to 22 GB at the same wall time. The
  artifact set changes: the band directories hold the run's only chromatograms and
  competed rows, so they are no longer disposable once the run is accepted; a later
  standalone `mumdia quant` takes the band tables with `--overlap-losers`, and a
  standalone `mumdia rescore` or `audit` needs `mumdia pool --groups-dir` first. `true`
  writes the pooled tables as before. The competed table is still pooled wherever it must
  be (overlapping bands, the candidate audit, match-between-runs). Ungrouped runs
  (`window_groups = 1`) are unaffected.
- **`features.parquet` and `psms_competed.parquet` store the feature columns as float32.**
  Every classifier narrows every feature to f32 before it sees it, so the features stage
  now stores `v as f32` and the classifier inputs, the scores and every scored output are
  unchanged (byte-identical `psms_scored.parquet` on the smoke fixture, and in a test that
  runs both layouts through compete and rescore, `unique_evidence` included). Five columns
  that compete or rescore read as f64 before narrowing stay float64 (`charge`,
  `n_matched_fragments`, `unique_fragment_count`, `peak_contested_frac`,
  `contested_frac`), as do the bookkeeping columns. The two tables are about half the
  bytes, which is the widest write, copy and read of a run (about 83 GB a run of
  `psms_competed` on the immunopeptidomics experiment). The schema versions are now
  `features` 2 and `psms_competed` 4. Compete and rescore still read the previous
  versions: a v1 features table is rewritten into the v4 layout, and a v3 competed table
  scores exactly as its v4 counterpart. An external reader of these files sees float32
  columns. Band tables from before and after the change cannot be pooled into one table;
  re-run the bands with one binary. The PIN (`features.emit_pin`) is written from the f64
  values and does not change.
- **`mumdia doctor` and the interpreter resolver say what a missing DeepLC costs.** The
  multi-head retention-time calibration is the default whenever a DeepLC interpreter is
  configured or discovered (`predict_frag.deeplc_python` absent or `"auto"`: `MUMDIA_PYTHON_DEEPLC`,
  `CONDA_PREFIX`, `VIRTUAL_ENV`, then `python3`/`python` on `PATH`), and a machine without one
  runs on the imported iRT. The note printed in that case now names the calibration and its
  measured value (+4.8% peptides on AIF, +14.3% on Astral) instead of only "keeps the imported
  iRT", so the loss is visible where the decision is made.
- **Quant reads less of its two inputs.** The scored table's identity columns
  (`peptidoform`, `protein_group`, `charge`, `base_peptide_id`) are read at the accepted
  rows only, and the identification-apex map holds only the candidates whose
  chromatograms are loaded; the report's `candidates_with_scored_apex` still counts the
  whole table. The chromatogram table is opened with its offset index: a row group whose
  `candidate_id` statistics hold no accepted id is not opened, and in an opened group each
  column skips, unread, every data page that holds no kept row. Rows are never skipped
  inside a page, because parquet-rs steps over a long list row slower than it decodes it.
  Every quant table and report is byte-identical (checked against the previous binary on
  a per-run split of the six-file Astral experiment and on the AIF benchmark, in both the
  old single-row-group and the current chromatogram layouts). On those tables every list
  page holds an accepted row, so no page is skipped and the read time does not move; the
  gain is on tables whose accepted candidates cluster more coarsely than their pages,
  which `selective_read_on_a_real_artifact` measures from a real footer.
  `MUMDIA_QUANT_SELECTIVE_READ=0` turns the page selection off for an A/B.
- **Rescore removes its sidecar files once the scores are read back.** The handoff, the
  fold keys and the worker's output were named after the output and the PID and never
  removed, so they piled up: 7.7 GB per HYE rescore, 359 GB per immunopeptidomics pool.
  They are now removed after `align_sidecar_scores` accepts the scores (a failed worker
  still leaves its input), unless `MUMDIA_KEEP_HANDOFF=1`. `MUMDIA_SIDECAR_DIR` moves the
  work directory for `run`, `run-experiment` and `rescore`, and `mumdia rescore --work-dir`
  names it for one call. The file names carry a nonce beside the PID, so runs that share
  one `MUMDIA_SIDECAR_DIR` (two containers with the same PID) cannot touch each other's
  files, and a handoff or fold-keys write that fails removes what it wrote. Before the
  handoff is written the engine asks the sidecar interpreter for the directory's free
  space. It refuses a run only below what the files cannot be smaller than, which a PIN
  or raw handoff has and a parquet handoff does not, and it warns below their usual size,
  the NN worker's streaming memmap included when the worker may stream; the messages name
  the directory and the way out (`MUMDIA_SIDECAR_SPACE_CHECK=0` skips it). The scores are
  unchanged.
- **`run-experiment` splices the per-run scored tables.** A run's rows are contiguous in the
  pooled scored table, so the by-source split copies every single-source row group as
  bytes and re-encodes only the boundary groups. The per-run `<run>/scored.parquet` tables
  hold the same rows, order and values, so quant and the reports are unchanged, but their
  bytes and the `scored[<run>]` hashes in `experiment_manifest.json` change: a spliced
  group keeps the scored table's 1,048,576-row layout. A nullable `source` (the MBR
  worker's output) is re-encoded as before.
- **The engine holds far fewer heap blocks, because that, not memory, is what a banded
  search runs out of.** A grouped search of a 203M-precursor library died at about 290 GB
  resident with 1.7 TB free, reporting a failed 3 KB allocation. Sampled on the live
  process at 180 GB it held 129,393 memory mappings of the kernel's 1,048,576 per-process
  limit, 92,030 of them 64-256 KB and 36,368 of them 256 KB-1 MB: one heap block per item,
  which mimalloc maps individually. Six subsystems now use flat buffers where they used a
  block per row: the library's `label` column is read as one bit per row rather than one
  `String` (203M blocks), compete groups PSMs through one sorted vector rather than a
  `Vec` per competition group, features holds one buffer rather than a `Vec<f64>` per PSM
  and dense ids rather than a `HashSet` per peptidoform, quant reads chromatograms into
  flat buffers with an axis store rather than three blocks per row, and rescoring's
  per-fold training matrix is one buffer rather than one per training row. Rescore also
  stops materialising the engine's own feature matrix when a sidecar classifier will read
  the handoff parquet instead, which at experiment scale is about 250 GB that need not
  exist. Artifacts are unchanged except where noted below.
- **Pooling a grouped run's bands is a byte copy.** The rows are already in the pooled
  table's order and already encoded, so `pool` splices the bands' parquet column chunks
  into the output and decodes only the row groups whose `candidate_id` statistics say they
  hold a candidate the overlap dedup drops. Measured on one run of the production
  experiment, 63 bands and 136 GB: 3 minutes 12 seconds at 2.6 GB resident, against
  3.5 MB/s at 110% CPU before, which had reached 42.7 GB in 2 hours 50 minutes when it was
  stopped, on a disk that reads 221 MB/s. The pooled tables hold the same rows in the same
  order with the same values; their row groups are the bands' own, so their content hashes
  differ from a re-encoded pool's.
- **A grouped run no longer pools `psms_extracted`.** Its only reader is the candidate
  audit, so it is pooled when `extract.emit_candidate_audit` is set and left per band
  otherwise. The band tables are written either way.
- **`groups.parallel` is clamped to one less than the thread count.** A band in flight
  parks a rayon worker on its extraction's accumulation channel, so as many bands as
  threads leaves no worker to feed them and the run deadlocks with no error and no output
  (reproduced on the fixture at `parallel = 2, --threads 2`). A larger value now warns and
  uses `threads - 1`.
- **`psms_extracted.parquet` and `run_windows.parquet` change content hash.** `write_table`
  now encodes in 65,536-row chunks instead of building one Arrow copy of the whole table,
  and on a column that is entirely NULL -- `apex_im` and the three ion-mobility columns
  always are -- the definition levels are run-encoded, which moves the writer's internal
  mini-batch size and so the page framing. Measured at 196,615 rows: 16 bytes, with every
  row, value and row-group boundary unchanged.
- **`psms_competed.parquet` is published as the features file's own bytes when compete
  removes no row, which is the shipped default.** Under `group_by = peptidoform_charge` the
  competed table has the features table's columns, rows, order and values, and it was
  decoded and re-encoded column by column for nothing (estimated at about 10 s per HYE
  file). When the features file is exactly what that rewrite would write, compete now
  hard-links it to the competed name, falls back to a byte copy where the filesystem refuses
  a link, and rewrites only if both fail. The competed file then has the features file's
  65,536-row groups instead of 131,072-row ones, and its `content_hash` IS the features
  hash, so it differs from an earlier run's whenever the table holds more than one row
  group. On a grouped run the pooled `psms_competed.parquet` inherits the bands' row groups,
  and its hash differs for the same reason. When compete does remove rows and the untouched
  row groups hold at least half of the table's rows, those groups are spliced as bytes and
  only the others are rewritten; a splice that fails falls back to the full rewrite. The
  report records the path in `stats.publish` (`hard_link`, `byte_copy`, `spliced` with
  `rewritten_row_groups` and `row_groups`, or `rewritten`). `psms_scored.parquet` and every
  artifact after it are byte-identical. After a hard link the two names share one file:
  rewriting either through the engine leaves the other alone, but a tool that edits either
  file in place, including pandas `to_parquet` or pyarrow `write_table` onto the existing
  path, changes both.
- **Each artifact is hashed once.** The orchestrators record a stage's outputs in
  `manifest.json` with the hash the stage already computed for its own report instead of
  reading and hashing every file again, and a grouped run under `run-experiment` no longer
  builds the band records it then dropped. Reusing the stage hashes changes no recorded
  hash value.
- **The large artifacts are hashed while they are written.** A writer opened with
  `WriteOptions::content_hash` feeds its bytes to blake3 on the way to the file and returns
  the digest when it closes, so convert, predict-frag, search-seed, rt-im-train, extract,
  features, compete, the pool and rescore no longer read their outputs back to hash them.
  The digest is the same blake3 over the same bytes, so hashing while writing changes no
  artifact byte and no recorded hash by itself (docs/03 "Hash on write"). The capped-writer
  layout changes below (page cut, float plan, PLAIN chromatogram `rt`) do change the bytes
  and content hashes of the files they write.
- **`TableFile::scan` can read each row group's projection in one sequential read.**
  `ScanOptions::coalesced()` gives the parquet reader a span cache that reads every selected
  row group's projected column chunks as one byte span (split where unprojected columns
  leave a gap over 1 MB), serves the page reads from memory, prefetches the next span on a
  helper thread and releases a span once its column chunks are read. The batches are
  identical to the plain reader's. Nothing uses it by default; it is for wide full scans on
  spinning storage, where the page-at-a-time reader is seek-bound (docs/03 "Sequential
  row-group reads").
- **Capped writers cut data pages by size, not every 20,000 rows.** A scalar column of a
  65,536-row group is one page instead of four, so the plain reader, which seeks once per
  page, reads a wide table with a quarter of the seeks: on the AIF artifacts features went
  from 2,003 to 1,039 data pages and psms_competed from 1,592 to 399, at +0.5% bytes, and
  the writer's in-progress buffer of one 131,072-row competed group from 552 to 620 MB.
  Values are unchanged; the bytes and content hashes of files from capped writers change,
  and uncapped writers are byte-identical to before (docs/03 "Page layout of capped
  writers").
- **Capped writers plan their float encodings from their first rows.** A writer with a
  row-group cap holds its first quarter row group, writes every float leaf whose sampled
  values are more than 80% distinct PLAIN from the first page (instead of paying for a
  dictionary prefix until the dictionary limit fills), and sizes the dictionary limit of the
  other float leaves from their values per row group rather than their rows, which gives the
  chromatogram traces back the dictionary the row-sized limit cut at 128 KB. Against the
  unplanned layout on the AIF artifacts: features -8.6%, psms_competed -14.9%,
  chromatograms -6.3%, spectra -0.2%, and the competed rewrite encodes in 0.54 s against
  1.31 s with half the writer buffer. Values are unchanged; bytes and content hashes of
  capped writers change; `MUMDIA_PARQUET_PLAN=0` restores the unplanned layout (docs/03
  "Float encodings planned from the first rows").
- **The chromatogram `rt` axis is written PLAIN.** Each fragment row of a candidate repeats
  the candidate's axis, which snappy shortens in PLAIN form and cannot find in bit-packed
  dictionary indices, so the AIF chromatograms are 12.0% smaller than with the planned
  dictionary (160.9 against 182.8 MB) with identical values. Writers can name such columns
  with `WriteOptions::plain_column` (docs/09 "Output: chromatograms").
- **Parquet columns are encoded in parallel.** Every writer encodes a row group's columns
  concurrently on a dedicated codec pool (at most 8 threads, `--threads` when it is lower,
  serial at `--threads 1` or `MUMDIA_PARQUET_THREADS=1`) and appends them in schema order,
  which writes the serial writer's file byte for byte. The codec pool is a second pool
  beside the global one: `--threads N` now bounds the global pool at N and the codec pool
  at min(N, 8), and the two can be busy at once, so a run can keep up to N + min(N, 8)
  threads busy; `MUMDIA_PARQUET_THREADS=1` restores the previous bound. Encoding the AIF features table took
  0.14 s on 8 threads against 0.45 s, the competed table 0.16 against 0.42 s, the
  chromatograms 4.4 against 8.1 s. Writers called from inside a rayon pool keep encoding on
  their own thread, and so does a writer that finds as many callers already waiting on the
  pool as it has threads, so concurrent band writers under `groups.parallel` never have less
  than a thread each (docs/03 "Parallel column codec").
- **Multi-column scans decode their columns in parallel.** `TableFile::scan` and
  `TableFile::batches` split the projection into contiguous column groups, one reader each,
  decode the groups of every batch on the codec pool and join them column-wise; the batches
  are the single reader's exactly. Automatic by default (up to 8 groups, at least 4 MB of
  data each, the single reader from inside a rayon pool and for a coalesced scan, which
  keeps its one forward read per row group); `ScanOptions::decode_threads` sets it, and
  `MUMDIA_PARQUET_DECODE_THREADS=1` keeps every scan of a process on one reader. A full scan of the AIF features table went from 1.18 to 0.51 s, the competed
  table from 1.22 to 0.45 s, the chromatograms from 5.1 to 3.3 s (docs/03 "Parallel
  decode").
- **Library writers emit fragment tables sorted by `candidate_id`.** `import_diann_lib.py`,
  `make_reverse_decoys.py` and `make_shift_decoys.py` finish with a streaming bucket sort
  (`_lib_io.sort_fragments_by_candidate`: partition by candidate-id range into temporary
  files, sort each bucket in memory, append), so the parquet row-group statistics of
  `candidate_id` are monotonic and the engine's range load can read one candidate range of
  the table without scanning it (`Library::load_range_with`, the isolation-window-group
  search). Stable, so each candidate's fragments keep their stored order; the engine never
  depended on the previous order. `scripts/sort_fragments.py` applies the same rewrite to a
  table written before this change; the engine still loads an unsorted table through a
  filtered scan, with a warning.
- **The generated config reference cites functions, not line numbers.**
  `ci/gen_config_reference.py` cited every environment read as `path:line` and every
  config struct and enum by its line, and `configs/config-schema.json` carried a
  `source_line` per setting. Any merge that moved lines in `rescore.rs`, `config.rs`,
  `main.rs` or a sidecar script therefore made both files stale on every other open pull
  request, although no variable, field or default had changed. A read is now cited as
  `path::function` (`Type::method`, `Trait::method`, `module::function` and
  `outer::inner` in Rust, `Class.method` in Python, `<module>` outside any function), a
  struct or enum by its name, and the schema field
  `source_line` is replaced by `source_struct`, the declaring struct (the desktop editor
  never read either). `--check` also regenerates from copies of every input with blank
  lines inserted and fails if either artifact differs;
  `tests/python/test_gen_config_reference.py` pins the same property on synthetic
  sources. Two reads in one function now share one citation, so the `Read at` column
  has fewer entries. In the list of reads whose name is not a literal, such reads share
  one entry that gives their number, and the header still counts reads. The variables,
  their defaults, the fields and the settings are unchanged.
  The generator also skips a `#[cfg(test)]` element by the element's own extent
  (`cfg_test_item_end`), not by counting braces to the next balanced `}`. The old count
  ran past an attribute on something without a body: on an enum variant it took the
  enum's closing brace and the next item's header, so a source with a test-only variant
  was rejected as unbalanced, and on a statement (`inject(Fault::Publish)?;`) it silently
  blanked real code up to the end of the next block. The reference generated from main is
  unchanged by this.

### Performance

- **`run` and `run-experiment` hash their inputs off the critical path, and convert
  vendor files concurrently.** The blake3 hash of every input file for the manifest was
  taken serially before the first stage, and it is the first, cold read of each input:
  minutes on a large library. It now runs on a background thread in the order the stages
  read the files and is joined when the manifest is written, which records the same
  roles, paths, sizes and hashes. The single-run library-input records reuse that hash
  instead of reading the library again. Vendor inputs convert up to
  `convert.parallel_conversions` at once (default 4, `1` is the old serial loop); each
  conversion keeps its own destination and lock, so the mzML files are unchanged. Each
  orchestrator logs one `pre-stage time` line when its first stage starts, splitting the
  time since its entry into interpreter discovery, preflight, provenance and setup, and
  giving the time since process start.
- **`convert` decodes the mzML in parallel.** The file's offset index cuts it into about
  1 MiB chunks that several readers decode, and one thread folds the spectra in index
  order, so every artifact is byte-identical to the sequential path (two 1.5 GB AIF files,
  unit tests and `ci/smoke.sh`): one 1.54 GB, 236,042-spectrum AIF file went from 14.5 to
  1.4 s at 8 threads. It runs only when the file agrees with its own index and is
  sequential otherwise; `MUMDIA_CONVERT_THREADS` sets the readers, `0` or `1` the
  sequential path. The zlib backend is now zlib-rs, and `msconvert` is asked for
  `--mz64 --inten32` instead of `--64`.
- **Extract and features keep every thread busy when a batch is small.** Extract
  parallelised across the windows in flight, so `extract.windows_in_flight: 4` held it to
  four working threads, and an isolation-window group has few windows. Each window is now
  also split across its candidate range; a candidate belongs to one sub-range, so the hits
  and their per-candidate order are unchanged and `windows_in_flight` only bounds memory.
  Features decodes the next chromatogram chunk on its own thread while it computes on the
  current one, with at most two chunks resident. `psms_extracted`, `chromatograms` and
  `features` are byte-identical (the fixture, and one 16.5M-precursor band of an
  immunopeptidomics run: 12.8 against 39.6 minutes on a host whose load differed between
  the two runs, so indicative). The two-pass co-elution path of the `peak_claim` modes
  still parallelises across windows only.
- **A grouped run decodes its spectra once per phase instead of once per band.** For m
  bands that is 2 MS2 and 1 MS1 decodes instead of 2m and m, lent to every band as a
  read-only buffer. On the six-file HYE Astral benchmark banded into 100 groups the
  per-band decodes had cost 215 CPU-minutes of seeding against 1.8 unbanded, and a
  182 GB peak against 11.8. Every non-JSON artifact is byte-identical, grouped under
  `calibration = global` and `per_group` and ungrouped.
- **Rescore's feature stream and its post-classifier tail do less.** The feature stream
  and compete's pass-through copy can read each row group's projected column chunks in
  one sequential read (the span cache, `MUMDIA_WIDE_SCAN=coalesced`), and the feature
  stream can decode one row group a batch (`MUMDIA_WIDE_SCAN=rowgroup`). Both are opt-in
  for seek-bound storage, where neither is measured yet: the plain reader stays the
  default, the faster one from the page cache (1.54 s against 2.50 s coalesced on the HYE
  competed table). The parquet handoff is staged column by column
  from the decoded batches, with no row-major round trip: the streamed handoff of the HYE
  competed table (879,018 x 387) went from 8.4-8.7 s to 3.0-4.1 s of process wall, to the
  same bytes. The top-K collapse map is skipped when no candidate repeats (a 9.1 GB
  transient on the immunopeptidomics pool), the q columns are computed in place and per
  source by slice, and a grouped run whose bands' library row spans are disjoint skips
  the overlap dedup. Each run logs `rescore: phase timings` (the metadata pass, the
  feature stream and its encode, the classifier, the tail) and `rescore: sidecar
  timings`. `psms_scored.parquet` is byte-identical.
- **Both TSV reports read the scored table in two passes.** The rows that can be printed
  come from `label`, the transfer flag and the q columns, 3 bytes a row; the printed
  columns are then read for those rows only. The one-pass read held four string columns
  for every row, an estimated 55 GB on the 258.75M-row pooled table, to print about 10^5
  rows. Both TSVs are byte-identical (compared against the one-pass code in the tests).
- **The MBR worker keeps only the confident candidates.** Its apex maps, metadata and
  selected-peak lookup hold only candidates that are a confident target somewhere, and the
  transfers are flagged by one sorted-key lookup instead of a Python loop over every scored
  row: an estimated 100 GB of worker memory and 4-6 minutes on the pooled
  immunopeptidomics experiment with MBR on. Every output is byte-identical to the worker
  before the change, which the tests run from git history.
- **The `nn_torch` worker spends less time outside training, with byte-identical
  scores.** The parquet load decodes the next row group on a reader thread
  (`pre_buffer=True`) while up to 8 threads write the current one straight into the
  matrix, keeping the float64 moment partition and order (1,000,000 x 387: 11.8 s to
  2.4 s); the init feature scan counts its columns on a thread pool (400,000 x 120:
  24.9 s to 4.3 s), with at most 1 GiB of sort transients in flight
  (`MUMDIA_NN_SCAN_MEM_GB`) when the init sample escalates toward the whole fold;
  scoring batches are gathered with `torch.index_select` into one reused
  numpy-allocated buffer (4.7x on the gather; identity checked on Windows x86-64 with
  torch 2.6, CPU and CUDA, not yet on the Linux fleet); each round's positives come from a certified top window instead of a
  full stable sort (10M scores: 1.69 s to 0.08 s), and the decoy order of the hybrid cap
  from one uint64 key sort; the training pool is no longer scored after the last round,
  whose scores fed only a log line. Every change keeps a switch back to the code it
  replaced (`docs/13_sidecars.md`). Tests assert equal score bytes with all of them set
  back and against the worker before the change (extracted from git history), for the
  in-memory, streaming and TSV paths. The worker also prints read, fill, standardise
  and selection sub-timers, and removes its memmap after a failed run as well.
- **`scripts/import_diann_lib.py` streams the DIA-NN library** instead of reading the
  whole fragment-level parquet into pandas. Two passes over the row groups: the first
  collects the precursor table, the fragment counts and the fragment m/z cardinality, the
  second writes the fragment table one row group at a time. Output contract unchanged
  (same candidate ids, same columns, same types; the 11 contract tests pass), fragments are
  no longer globally sorted by `candidate_id`, which the engine never required. Measured on
  a 29.5M-precursor, 354M-row immunopeptidomics library: 19:54 at a 15.0 GB peak against
  21:18 at 202.6 GB before, output identical column for column (cardinality included); the 142.7M-precursor, 1.69-billion-row 8-12-mer library of the
  same set could not be imported at all before (about a terabyte in pandas).
- **`scripts/make_reverse_decoys.py` streams the fragment table** and computes the decoy
  fragment m/z from per-decoy cumulative residue masses with array lookups instead of a
  Python loop over every fragment row. Same decoys (same reversal, same seeded scramble, same
  collision rules, same mass model; the 18 decoy-builder tests pass). Measured on the same 29.5M-precursor library: 18:20 at a 59.6 GB peak against 59:00 at 321.4 GB before, identical decoy statistics (26,438 collisions, 22,242 resolved by scramble, 4,196 pairs dropped, 58,996,242 precursors, 707,582,432 fragment rows).

### Fixed

- **A grouped run fits `features.bound_from_confident` on the pooled anchors.** The
  20-anchor floor applies to the run, but a band holds a slice of its anchors (0 or 1 per
  band against 735 in the pooled seed on one immunopeptidomics run), so every band fell
  back to per-candidate boundary detection where the same run unbanded fits one elution
  window. The bands' per-anchor half-widths are now pooled and fitted once, as the mass
  calibration already was. The defect cost 11.5% of peptides, 10.0% of precursors and
  6.1% of protein groups on one banded run against the unbanded search, rescored with the
  same recipe. Ungrouped runs do not change.
- **Runs that reuse run 1's bands search run 1's band plan.** Under
  `experiment.rt_library_scope = first_run_only`, runs 2..N of a grouped `run-experiment`
  reuse the band libraries run 1 adapted but planned their own bands, and under
  `groups.balance = cost` two runs can cut differently: on six HYE Astral files at 16 bands
  the experiment extracted 10,180,553 candidates instead of 4,986,153 and quant failed
  (`candidate_id ... has chromatogram rows in ... and in ...`). Runs 2..N now read run 1's
  `plan.json`, and a plan that does not fit their isolation windows is refused. The same
  experiment then gave 114,018 peptides at 1% instead of 96,505.
- **A grouped run no longer quantifies an overlap candidate from two bands.** The pool
  found its overlap duplicates in the bands' competed tables only, but a band's
  chromatogram (and extracted) table holds every candidate extract accepted, including
  ones compete then deleted there. Under `compete.group_by = base_peptide` or `apex`, with
  overlapping bands, a candidate deleted in one band and kept in the other was therefore
  in one competed table and two chromatogram tables, and the pooled `chromatograms.parquet`
  held both bands' rows of it, which quant summed into one quantity. The losers of the
  chromatogram and extracted tables are now found in those tables: such a candidate is
  kept from the band whose competed row won it, or from the first band that holds it when
  no band kept it. The default `peptidoform_charge` gives each candidate a competition
  group of its own and deletes none, so default runs do not change.
- **`extract --restrict-candidates` now runs on the streaming path.** A candidate allowlist
  routed extract to the serial path, whose whole-run hit accumulator ignores
  `extract.windows_in_flight`, so a prescan-restricted extract had the memory profile of
  the pre-streaming engine: measured on an immunopeptidomics library, 35M allowed
  candidates took 2:08 h at a 325 GB peak, and 83M candidates aborted with
  `memory allocation of 12288 bytes failed` at 471 GB on a host with a 1 TB commit limit.
  The allowlist is now applied inside the streaming probe at the point the serial path
  applies it, before the peak claim, so a listed candidate collects the same hits and an
  unlisted one neither collects hits nor competes for a shared peak; the serial path is
  unchanged and still serves the two-pass peak-claim strategies.
- **`nn_torch` rescoring no longer aborts on a pool that is overwhelmingly false.** The
  worker picks its initial ranking feature on a 300k-row sample of the training fold and
  then requires at least one target at the training FDR. On an 8.07M-PSM immunopeptidomics
  pool (34.9M candidates screened, a few thousand true) a 300k sample was 3.7% of the rows
  and held too few true PSMs for any of 347 features to reach 1%, so the scan returned an
  arbitrary feature with 0 targets and every fold aborted with `selected no positive
  targets at training FDR 0.01`, while the same features gave 150-217 targets at 1% on a
  2M-PSM pool of the same run. Two changes: when no feature passes on the sample the scan
  is repeated on 4x the rows up to the whole fold, and when the chosen feature still
  selects no positive over the whole fold the first (and only the first) selection is
  loosened in steps to `MUMDIA_NN_INIT_FDR_MAX` (default 0.05; 0 restores the hard error).
  Later iterations re-select at the training FDR on the model's own scores as before, so a
  pool where the init already works is unchanged.
- **Rescore no longer panics with `offset overflow` while it writes a very large scored
  table.** `psms_scored.parquet` was built as one arrow batch, and a `Utf8` column holds at
  most 2 GiB of text, which `peptidoform` and `protein` pass at a few hundred million
  PSMs: a seven-run immunopeptidomics rescore of 258,753,296 PSMs failed at its last step,
  after 6.7 hours. The table is written in 65,536-row batches; the file is unchanged.
- **`convert` no longer refuses a valid mzML whose last spectrum has a non-finite
  retention time.** That spectrum was not counted, so the count came out one short of the
  header's and the file was rejected as truncated or corrupt.
- **`scripts/_lib_io.py` writes precursor tables of any size.** `Table.from_pandas` converts
  a column as one arrow array, and a `string` array holds at most 2 GiB of characters, so on
  a 285M-row precursor table (the 8-12-mer immunopeptidomics library with reverse decoys;
  `peptidoform` alone is 4.5 GB) pandas 3 / pyarrow 25 produced a `large_string` array that
  the engine-encoding cast refused (`Failed casting from large_string to string: input array
  too large`), and `make_reverse_decoys.py` failed at its final write after 70 minutes. The
  frame is now converted in 4M-row slices into a chunked table; parquet writes the chunks as
  row groups, which is how the engine reads them.
- **`scripts/import_diann_lib.py` fragment m/z cardinality is bit-identical to the
  whole-table importer.** The streaming importer binned `Product.Mz` in float64 where the
  original rounded the float32 column, and it counted a bin twice when one precursor's
  fragments straddled a parquet row-group boundary. Bins are computed in float32 and the last
  precursor's bins are carried into the next row group; measured identical `cardinality` on
  the 29.5M-precursor 9-mer library.

## [0.4.0] - 2026-09-17

### Added

- `predict_frag.predictor = "peptdeep"`: AlphaPeptDeep fragment intensities, a third
  option beside `native` and `ms2pip`. With `rt_predictor = "deeplc"` this is a
  library built end to end from a FASTA with open predictors and no DIA-NN anywhere,
  which also means nothing re-predicts or replaces its retention times later:
  `rt_im_train.library_irt` applies to imported libraries only, and a library you
  built already is the DeepLC prediction. The per-run LOESS calibration,
  `finetune_deeplc` and `multihead_calibration` all still apply.

  New settings: `peptdeep_python`, `peptdeep_model` (default `generic`),
  `peptdeep_nce` (default 30.0) and `peptdeep_instrument` (default `Lumos`).
  Collision energy and instrument change the predicted spectrum, so both are part of
  the artifact's `model_identity` (`peptdeep-1.5.1-generic-nce30-Lumos`): two
  libraries built at different NCE are not the same library. The device comes from
  `MUMDIA_PEPTDEEP_DEVICE` (auto|cuda|cpu), as the rescorer takes `MUMDIA_NN_DEVICE`.

  Opt-in and benchmark-gated. No entrapment or second-acquisition measurement exists
  for it yet, and a seed-PSM count alone does not promote a default.

- The desktop Setup screen has a **Managed data** card. Everything the application
  downloads or builds is written at runtime under `%LOCALAPPDATA%\MuMDIA` (or
  `~/.local/share/MuMDIA`), and an installer removes only what it placed under the
  program folder, so an uninstall left all of it behind: 8.9 GB on one development
  machine, with nothing in the interface that could remove it. The card lists each
  item with its size and removes it in two clicks, naming the exact paths first.
  Removal is refused while a search, an installation or a library build is running.

  Deliberately not done as an uninstaller action: an upgrade reuses the same data
  directory, and an MSI uninstall also runs during some upgrade paths, so a silent
  delete would throw away a spectral library that costs hours to predict as a side
  effect of a version change.

### Changed

- **`rescore.train_neg_ratio` defaults to 2 instead of 3.** Measured with three seeds per
  pool against 3: Astral six-run pool 116,711 against 116,309 peptides (+0.35%), HYE B01
  63,096 against 63,004 (+0.15%), AIF entrapment library +0.56% real peptides at an
  empirical FDP of 1.025% against 1.044% with the decoy fraction unchanged, at 16% less
  rescore wall. 1.5 and 1 were measured too: 1 buys its count with a looser null (FDP
  1.099%). A config that sets the ratio explicitly is unaffected.
- Measured and recorded rather than changed (CLAUDE.md "Rescore cost"): `folds: 2` is
  -45% rescore wall at -0.06% peptides on the large pool but -1.1% on HYE B01;
  `train_subsample: 0.5` -33% at -0.3% / -0.9%; batch 16384 -20% at +0.07% / -0.6%;
  `folds: 5` +0.09% at twice the wall; `folds: 1` (in-sample scoring) is refuted by
  entrapment, +2.8% real peptides at an FDP of 1.42% against 1.00%. A single seed's count
  moves by up to 0.4% under any change of arithmetic (thread count, CPU generation, column
  set), so these are means over seeds on two pools.
- **`experiment.finetune_scope` is now `experiment.rt_library_scope`, and it governs
  multi-head calibration as well as the DeepLC fine-tune.** The old name still parses.

  Multi-head re-predicted the whole library once per run, unconditionally. On a six-file
  Astral experiment that is six 362 MB re-predictions of the same 9.4M-row library, and
  it is where the measured 1.4x-1.7x wall clock goes. The reasoning was that the
  calibration is fitted against THIS run's chromatography -- true, and equally true of
  the fine-tune, which has been shareable all along. What a shared library fixes is
  elution ORDER, which replicate injections on one LC method share; each run still fits
  its own LOESS on top, and that per-run fit is what absorbs drift.

  Under the default `first_run_only` the first run adapts the library and the rest reuse
  it. Set `per_run` for a batch that genuinely reorders -- different gradients or
  columns, a method change part-way -- or a long batch where drift accumulates; the
  Measured on the six-file Astral experiment: sharing costs 0.97% of precursors and
  1.05% of peptides (128,006 -> 126,762 and 115,924 -> 114,704), gains 0.70% of protein
  groups, and leaves the empirical decoy fraction at 0.0100, so the 1% is lost
  identifications rather than a moved threshold. It gives back 55% of the window
  narrowing multi-head's gain came from -- the five reusing runs go from a mean `w_rt`
  of 22.0 s to 34.1 s -- and in exchange removes five full re-predictions of a 9.4M-row
  library, finishing those files' chains in 1.9-3.4 minutes each.

  `first_run_only` stays the default on that trade. Set `per_run` when the last percent
  matters more than the hours, when the runs do not share an elution order, or on a long
  batch where drift accumulates.

- **`rt_im_train.multihead_calibration` is now the default.** Left unset it calibrates the
  DeepLC base model over 80 of its best-correlating LC-setup heads against each run's own
  confident seed PSMs, in place of the single head `deeplc.predict` returns. Measured on
  two acquisitions, six pooled runs each, at an unchanged empirical decoy fraction of
  0.0100 in all four arms: AIF 80,842 -> 84,725 peptides (+4.8%), Astral 102,942 ->
  117,652 (+14.3%), protein groups +2.4% and +7.1%, precursors +4.8% and +15.5%. Fewer
  candidates reach rescore and more of them are real. An entrapment arm supplies the
  empirical null: +4.28% real peptides at an FDP of 0.995% against the baseline's 0.995%,
  identical to three decimal places on 138 and 144 accepted spike-in peptides.

  It costs **1.4x to 1.7x wall clock**, because the calibration is fitted against each
  run's own anchors and so cannot be shared across an experiment. Set
  `multihead_calibration: 0` to restore the previous behaviour exactly.

  The default is scoped rather than unconditional, and the field is now nullable to
  express that. It applies only where an interpreter is available AND the run's retention
  times are DeepLC's already: an imported library under `library_irt = auto` or `deeplc`,
  or FASTA with `rt_predictor = deeplc`. A native, Python-free run is unaffected and still
  starts; a configuration asking for the native retention-time model keeps it. An explicit
  count is a hard requirement, so `multihead_calibration: 80` without an interpreter
  still fails rather than doing without. `finetune_deeplc` keeps its own slot instead of
  colliding with the default, so a configuration that enables the fine-tune is no longer
  refused for a conflict it never wrote; asking for both explicitly is still an error.

  Two consequences worth knowing: the separate `library_irt` base-model re-prediction no
  longer runs under the defaults, because multi-head re-predicts the library itself (about
  27 minutes saved on a 10.9M-row library, whose only output it would overwrite); and
  `model_identities.rt_predictor` now reads `multihead-80` rather than
  `deeplc-4.4.0-base`, which is how to tell which one a given run used.

### Performance

- **The pooled `nn_torch` rescore holds about half the memory it did.** Under
  `rescore.strict` with a sidecar classifier the engine releases its own feature matrix
  as soon as the handoff table is written (strict has no native fallback that could still
  read it); the handoff parquet is written in 131,072-row groups; and the worker reads it
  one row group at a time, because pyarrow's read-ahead had buffered a second copy of the
  matrix. Six-run Astral pool (3,133,636 PSMs x 387 features): process-tree peak 17.9 ->
  9.3 GB; HYE B01 (1,838,344 PSMs): 12.0 -> 5.05 GB; identical identifications and
  unchanged wall on the fleet. The disk-backed memmap stays the last resort.
- **Intel desktops rescore at fleet speed.** The same six-run pool took 118 minutes on an
  i9-13900KS against 19 on an EPYC 9354, with identical single-threaded epoch speed. Two
  causes, both removed. The worker ran one OpenMP thread per logical CPU, and on a hybrid
  (P + E core) CPU every parallel op waits for its slowest thread; torch threads are now
  capped at the performance-core count on Windows or 16 elsewhere, the engine's
  `--threads` being an upper bound (`MUMDIA_NN_THREAD_CAP`). And the trained network
  accumulated subnormal float32 values, which Intel cores handle through microcode assists
  at about a hundred times the cost of a normal multiply-add: Adam with L2 decay shrinks
  every parameter that receives no data gradient geometrically until it crosses 1.2e-38
  (the constant features' weights, dead units, their BatchNorm buffers, and Adam's own
  moments). The worker now drops constant feature columns from the parquet footer's
  statistics (`MUMDIA_NN_DROP_CONSTANT`), zeroes every parameter, buffer and optimizer
  moment below 1e-20 once per epoch (`MUMDIA_NN_CLAMP_TINY`), and flushes subnormals to
  zero as a second layer (`MUMDIA_NN_FLUSH_DENORMAL`). Desktop, six-run pool: 118 -> 74
  minutes from the thread cap alone, 11.4 with everything, 11.9 with flush-to-zero off and
  the clamps alone; 4.6 minutes on an RTX 4090 with `MUMDIA_NN_DEVICE=cuda`. Paired on one
  host, the clamps and the flush move a single seed's count by less than the seed-to-seed
  spread and are bit-identical on HYE B01. `MUMDIA_NN_DEBUG_DENORMALS=1` prints a per-round
  census.

### Fixed

- Under multi-head calibration both orchestrators warned that no
  `predict_frag.deeplc_python` was configured when the base-model re-prediction of the
  library iRT was skipped; the real reason was that the calibration re-predicts the library
  itself on the first run. The warning is now reserved for a missing interpreter and the
  multi-head case is logged as what it is.
- The `nn_torch` rescorer fell to its disk-backed memmap far too eagerly.
  `MUMDIA_NN_STREAM_GB` was a fixed 4 GB, so a 4.52 GiB feature matrix on a 96 GiB
  machine crossed it by 13% and took a path measured at about 9x slower: **166 minutes
  against roughly 20**. Unset, the threshold is now twice free physical memory, never
  below the historical 4 GB, so the memmap is a last resort rather than a safety margin
  and a matrix that merely overflows RAM is paged by the operating system instead --
  much cheaper for this access pattern. Setting `MUMDIA_NN_STREAM_GB` still overrides it
  exactly as before, which is what a machine with no page file wants.

  The worker already logged which backend it chose; it now also says where the threshold
  came from, and warns explicitly when the slow path is taken for want of memory.
- The desktop progress ladder stopped moving after the first file of a multi-file
  experiment. Stages were aggregated by NAME across the whole output tree, so once file
  1 had reached the last stage, file 2's `convert` could not pull "the furthest stage
  seen" backwards, and the remaining files ran with the display frozen on the first
  file's finish. The row and time figures were a sum across files as well, describing no
  file in particular: on a six-file Astral experiment `extract` read 87.8M rows from 12
  artifacts. The run snapshot now carries per-file progress (`runs`) and the pooled tail
  (`root_stages`) separately, and the display follows the file that is actually running
  and says "file k of n".
- The desktop application's run log, the terminal and any redirected log file were
  almost entirely blank lines whenever retention times were predicted. DeepLC's
  progress writer emits a bare carriage return per update, which renders as nothing
  when stdout is not a terminal, and the engine inherits a worker's stdout rather than
  capturing it (deliberately, so long-running progress reaches the user live). Measured:
  5,697 blank lines from one 2.9M-peptide prediction, and 98-99% of two real run logs.
  Both DeepLC workers now filter their own stdout, dropping only what is empty once
  carriage returns and whitespace are stripped; everything DeepLC actually says still
  comes through, in order, and stderr is untouched. `MUMDIA_DEEPLC_RAW_OUTPUT=1`
  restores the unfiltered output for debugging.

  This affected every run that predicts retention times, which since multi-head
  calibration became the default is every run with a DeepLC interpreter.

### Security

- `rustls` 0.23.43 -> 0.23.45 in the desktop application, closing RUSTSEC-2026-0285
  (TLS 1.3 handshake messages incorrectly accepted across encryption level boundaries,
  medium, 5.3). It reaches the application through `ureq`, which is what downloads
  DIA-NN 1.8.1 and ThermoRawFileParser, so it is on a path that fetches executables.
  Lock-only; no manifest constraint changed.

## [0.3.1] - 2026-09-10

Fixes a v0.3.0 desktop installer that could not create its Python environment at all.

### Fixed

- The desktop application's "installing the analysis packages" step failed on every
  machine with `Because only setuptools<=78.1.0 is available and you require
  setuptools>=83, we can conclude that your requirements are unsatisfiable`.
  `env/console-requirements.txt` adds the PyTorch CPU index for `torch==2.14.0+cpu`, uv
  gives an `--extra-index-url` priority over PyPI, and that index also carries an old
  vendored `setuptools`, so under uv's default `first-index` strategy the resolver never
  reached PyPI's setuptools 84 and the `setuptools>=83` pin that closes PYSEC-2026-3447
  made the environment unresolvable. The installer passes
  `--index-strategy unsafe-best-match`, which is what uv's own PyTorch documentation
  prescribes and which both first-party indexes already justify; the environment resolves
  to setuptools 84.0.0 from PyPI and torch 2.14.0+cpu from the PyTorch index. Verified by
  building the environment end to end, not only by resolving it.
- `ci/check_console_envs.py` resolves both `env/console-*.txt` files with uv and asserts
  the installer still passes that flag. Nothing in CI read those files before, which is
  how a broken installer shipped: the conda specifications beside them are exercised by
  the sidecar-import jobs, but the desktop application installs neither of those.

## [0.3.0] - 2026-09-09

Multi-head retention-time calibration and the DeepLC 4.4.0 floor it needs, plus
the sha2 0.11 bump. `rt_im_train.multihead_calibration` is off by default;
turning it on measured +4.8% stripped peptides on the HYE AIF benchmark and
+14.3% on HYE Astral, at an unchanged empirical decoy fraction.

### Added

- `rt_im_train.multihead_calibration` (default 0, off): calibrate the DeepLC base model
  against this run's confident seed PSMs across its N best-correlating LC-setup heads,
  instead of fine-tuning. `deeplc.predict` returns one of the model's 6,543 heads, the
  setup its `DEFAULT_TASK_NAME` names, on that setup's gradient; the per-run LOESS then
  maps that column onto observed retention time, and a smooth increasing curve can stretch
  and bend the axis but cannot reorder two peptides, so that one setup's elution order
  survives into the calibrated result. Different chromatography reorders peptides.
  `MultiHeadRidgeCalibration` ranks every head against the run's own anchors,
  spline-calibrates the best ones and ridge-combines them, and never fits more head
  weights than half the reference. It occupies the fine-tune's slot in the chain, needs
  the same anchors, and validation refuses both at once. Off by default: no entrapment or
  second-acquisition measurement exists for it in this repository yet. Measured on HYE
  B01's own anchors, split in half: the default head with the best possible monotone map
  scores 79.5 s median error, the multi-head combination 28.6 s. The monotone oracle,
  fitted on the scoring half itself, also scores 79.5 s, so on that run the LOESS is
  already doing everything a monotone map can and the whole gap is ordering rather than
  fit quality (`docs/08_rt_im_train.md` section 4d). The best head there is 1229, not the
  default 938. Measured end to end on both HYE acquisitions, four pooled six-file
  experiments from one binary differing only in this field: AIF 80,842 to 84,725 stripped
  peptides at 1% (+4.8%), Astral 102,942 to 117,652 (+14.3%), protein groups +2.4% and
  +7.1%, at an empirical decoy fraction of 0.0100 in all four arms. On Astral the window
  narrows from 84 s to about 20 s and half as many candidates reach the rescore, so the
  gain is interference removed rather than a loosened threshold. It costs 1.4x to 1.7x
  wall clock, because the calibration re-predicts the library per run rather than once per
  experiment. Still off by default: entrapment has not been run, and CLAUDE.md requires an
  empirical null as well as two acquisitions.

### Changed

- The DeepLC floor is 4.4.0, raised from 4.1.1, for
  `deeplc.calibration.MultiHeadRidgeCalibration` and the lazy head source that
  `predict_and_calibrate` uses to avoid materialising all 6,543 head columns. 4.1.1 has
  neither: its `calibrate` picks a single best-correlating head. `mumdia doctor`, the
  interpreter discovery, `sidecar::require_deeplc_version` and both worker scripts enforce
  it from the one constant, and every shipped environment pins `deeplc==4.4.0`.
- The desktop application builds against `sha2` 0.11. Its `finalize()` returns
  `hybrid_array::Array` rather than the old `GenericArray`, which does not implement
  `LowerHex`, so the four `format!("{:x}", ..)` sites move to a `components::hex`
  helper. The strings are unchanged, and a test pins them against the canonical
  SHA-256 vectors, because they are compared with published checksums and used as
  cache directory names.

### Fixed

- Nine desktop test fixtures used a fixed temporary directory and deleted it on entry, so
  two `cargo test` runs on one machine raced and one lost its files mid-test. They are
  unique per process, like every other temporary fixture in the workspace (`docs/14`). Hit
  twice while preparing releases; two concurrent runs now both pass.

## [0.2.0] - 2026-09-08

Three code reviews and their fixes (`docs/29_code_review_2026-09-07.md`,
`docs/30_code_review_2026-09-08.md`, `docs/31_code_review_2026-09-08_full.md`),
the MS2PIP charge-2 library path, and the desktop settings work. Validated on the
six-file HYE benchmark end to end: 80,803 experiment-wide stripped peptides at 1%
at a 1.00% decoy fraction.

### Added

- MS2PIP charge-2 fragment predictions reach the library. The worker emits a
  `frag_charge` column from the `b2`/`y2` series that the `*ch2` models (`HCDch2`,
  `CIDch2`) predict, and `predict-frag` keys its lookup on `(ion, ordinal, charge)`.
  When the model emitted charge-2 series, every fragment carries a model intensity on
  one scale; single-charge models keep the previous behaviour (native heuristic for
  charge-2 fragments, each charge group normalised to its own peak), so existing
  `HCD2021` libraries are unchanged. Why: on the HYE FASTA library built with `HCD2021`,
  78.6% of the top-6 fragments were charge-2 heuristics and the seed search separated
  targets from decoys no better than chance (41.6% decoys among the top 1,000 seed
  scores, against 0% with the DIA-NN library on the same spectra), so retention-time
  calibration found no anchors and the run proceeded with an unbounded RT window.
  Measured on that run with 12 fragments: `HCDch2` 19,308 confident seeds (0% decoys
  in the top 5,000; fragment charges 79% / 21%), `HCD2021` with charge-2 fragments
  only from precursor charge 3 14,412, the DIA-NN library 21,856.

- `peptides.tsv` and `proteins.tsv` (single-run and experiment-wide) carry
  `is_transferred` and `transfer_q`, the acceptance basis of a match-between-runs row:
  a transferred row keeps its grouped q next to the transfer q it was accepted at, a
  tighter report threshold does not revoke a transfer that passed `mbr.q_transfer`, and a
  protein group admitted through a transferred row carries the flag. The MBR worker's
  augmented scored table gains `transfer_q` for it (docs/29 #19).
- `experiment_manifest.json` records the resolved `config_json` next to its hash, the
  `model_identities` that produced the artifacts (RT source, fragment predictor, the
  classifier that actually ran, feature schema, MBR strategy), the configured and
  effective `quant.q_filter`, and input hashes taken at the start of the run rather than
  at its end (docs/29 #15).
- Dependabot covers the desktop application's Cargo dependencies (`/desktop`), and CI
  audits `desktop/Cargo.lock` with `cargo audit` next to the engine's lockfile, with one
  documented ignore (RUSTSEC-2024-0429: glib 0.18 through Tauri 2's gtk 0.18).

### Changed

- Model identities carry the installed predictor versions: `deeplc-4.1.1-base`,
  `deeplc-4.1.1-finetuned`, `ms2pip-4.2.0-HCDch2` in the library report and the manifests,
  in place of the family labels `deeplc-4.0-mt` and `ms2pip-<model>` (docs/30).
- With nothing to transfer, the MBR worker writes a transfer table with its ten columns and
  zero rows, and the requested augmented scored table with every row unflagged, instead of
  a one-column placeholder and no scored table (docs/30).
- The candidate-audit rejection code `NO_PEAK_GROUP` is `DID_NOT_SURVIVE_EXTRACTION`
  (`RejectionReason::DidNotSurviveExtraction`). The audit assigns it to every candidate
  with no extracted row, and `extract` does not write the per-candidate table that would
  separate presence, matched-fraction and gate failures, so the old name claimed a cause
  the audit cannot see (docs/29 #16). The audit table has no versioned schema; the
  metrics JSON gains `q_unit`.
- MS2PIP 4.2.0 in every shipped environment (`env/docker-rescore.yml`,
  `env/console-ms2pip-requirements.txt`), and `env/mumdia-deeplc.yml` now carries
  `ms2pip==4.2.0` too, so one host environment serves DeepLC, MS2PIP and the `nn_torch`
  rescorer and `configs/examples/fasta-sidecars.json` runs from the shipped
  specifications with its interpreters at `auto`. Before this no host specification
  provided MS2PIP at all. 4.0.0 needed `sqlalchemy<2` and could not share an
  environment with DeepLC; 4.2.0 is the version behind the FASTA-mode measurements in
  `docs/28` section 22. The image's smoke test imports `ms2pip` in the rescore
  environment.
- `predict_frag.ms2pip_model` defaults to `HCDch2` (was `HCD`), for the reason above.
  `configs/examples/fasta-sidecars.json` and the image's `config.dia.json` set
  `top_n_fragments: 12` explicitly, the count the DIA-NN library ships and the one the
  measurement used; the engine default stays 6, because the native predictor was not
  re-measured.
- FASTA mode measured end to end on both HYE acquisitions with that library
  (`docs/28_feature_selection_analysis.md` section 22): six pooled AIF runs 69,091
  experiment-wide peptides at 1% in 45 min of search (imported DIA-NN library: 72,344),
  six pooled Astral runs 85,644 in 34 min; library prediction 54 min once per FASTA
  (DeepLC 19, MS2PIP 35 at 32 processes). DIA-NN 2.2.0 library-free on the same files:
  61 and 67 min including its library.

- The MS2PIP worker uses the engine's thread count for its process pool (passed as a
  fourth argument by `run_ms2pip`) instead of capping itself at eight processes, and
  assembles its output from numpy arrays per chunk instead of four per-fragment Python
  lists. Measured on the 9.8M-peptidoform HYE library (one missed cleavage, 7-30, charges
  2-3, one oxidation), the old worker ran on six to eight cores of the 32 requested and
  held 13 GB of Python objects before writing. Predictions are unchanged: the same
  rows in the same order, the same float64 arithmetic stored as float32.

### Fixed

- Code review A, data integrity (`docs/29_code_review_2026-09-07.md`, findings 1, 2, 4,
  9, 11, 17, 18, 21):
  - quant's refusal of a pooled scored table read `source` as i32 while rescore writes
    it as u32, treated the type error as "no such column", and so never ran on the
    engine's own output; a pooled table quantified against one run's chromatograms
    produced one identical row per run. The column is now read in its declared type and
    a present column of another type is an error (#1).
  - The streamed library loader checked fragment `mz` and `predicted_intensity` for
    finiteness on the physical Arrow buffers, which ignore the validity bitmap, and then
    turned NULL cells into NaN, NULL names into `""` and a NULL `candidate_id` into
    candidate 0. Every required fragment column now rejects NULLs before its values are
    read, through the same contract the typed getters enforce, with a fixture per
    column (#2).
  - `AtomicPath` removed the destination before renaming, so a failed publication had
    already destroyed the previous artifact and readers saw a window with no file; two
    writers for one destination in one process shared a temporary name. The rename
    replaces in place on every platform, the temporary name carries a counter, and the
    failure case is tested (#4).
  - N-terminal methionine excision was skipped whenever the Met-retained peptide fell
    outside the length window, so an N-terminal peptide of `max_len + 1` residues yielded
    nothing although its excised form was in range. Both forms are judged on their own
    length (#9).
  - `rescore.max_feature_matrix_gib` was checked after the matrix had been filled,
    against an estimate of the old `Vec<Vec<f64>>` layout, so it could neither prevent the
    allocation nor describe it; it is now checked from the parquet footers and the
    selected feature count before allocation, on the flat f32 layout, with checked
    arithmetic (#11).
  - A candidate DeepLC or MS2PIP returned nothing for received a substitute (iRT 0.0, or
    the native intensities under an MS2PIP model identity). It is now dropped together
    with its paired decoy or target, the counts are in the library report and a warning,
    and a worker id that was not requested or appears twice is an error (#17).
  - Numeric configuration domains are validated at load: thresholds and fractions within
    their unit interval, positive multipliers and widths, ordered `min_len <= max_len` and
    `charge_min <= charge_max`, counts at least one, with documented zero meanings kept
    (#18). `quant.q_threshold = -0.1`, `rt_im_train.rt_window_multiplier = -1.0` and
    `rescore.train_margin_frac = 2.0` were accepted before.
  - `ci/gen_config_reference.py` and `ci/check_workflows.py` scan the files git tracks
    rather than everything on disk, so scratch copies beside the sources no longer enter
    the generated reference or the workflow check (#21).
- Code review B, workers (`docs/29`, findings 3, 6, 7, 8, 12, 20):
  - The entrapment worker skipped a training fold whose training side held one class
    and then scored that fold's held-out rows with the final model, trained on those
    very rows, so in-sample scores entered the entrapment FDR. A single-class training
    fold is now an error that names the condition; the final model scores the decoys
    only (#3).
  - The MBR worker printed an "empirical decoy fraction" over accepted transfers, a
    population that cannot contain a decoy, and computed the transfer q as
    `null / targets`, which is exactly 0 for any pool no permuted residual undercuts, so
    a three-candidate pool was accepted whole at 1%. The q uses the engine's `+1`
    pseudocount and the summary names the permuted-null draws inside the accepted window
    instead (#6, #7).
  - With `extract.retain_top_peaks` above 1 the MBR worker measured the transfer on the
    last competed peak of a candidate, not the one rescore selected and quant integrates;
    it now joins `selected_peak_rank` and falls back to the highest `prelim_score` peak
    (#8).
  - `augment_library.py` gave every added precursor a fresh `base_peptide_id`, so an
    added charge state or modform of an existing peptide left its peptide's competition
    group and fold; added forms of existing sequences keep the imported id (#12).
  - `bench/feature_selection/fs_lib.py` hashed the peptide with its `DECOY_` prefix for
    fold assignment, splitting pairs; it hashes the base sequence, and every benchmark
    row records the code revision, fold rule, feature count, seed and training recipe
    (#20).
- Code review C, desktop and output ownership (`docs/29`, findings 5, 13, 14):
  - A repeated Start in the desktop application could launch a second engine into the
    same results folder: the start flow had several awaits and no in-progress guard, and
    the backend launched every request. A Start is now refused while one is in progress
    or while the run the interface follows is still running, and the backend reserves a
    run's results folder (by canonical path) before spawning the engine and releases it
    when the run's end is published, so a request for an active folder is refused with
    the owning run named (#5).
  - `run-experiment --run-names` compared names case-sensitively, so `RunA` and `runa`
    passed and addressed one directory on Windows, macOS and most network shares. Names
    that differ only in case are rejected on every platform (#5).
  - Desktop preflight asked the engine about converters without the request's
    configuration, so a converter named in `convert.thermo_raw_parser` or
    `convert.msconvert` was reported missing and the search refused, and it required
    ThermoRawFileParser for Thermo `.raw` even when msconvert, the engine's own fallback
    for a parser left at `auto`, was present. The probe now carries the configuration and
    the verdict follows the engine's rule: only msconvert present runs, with a note; an
    explicitly configured parser that is missing blocks, as it errors in the engine (#13).
  - A cancelled desktop run could be published as failed. `cancel` and the process
    waiter both wrote the terminal status and whichever ran second won, while the
    cancellation flag was written and never read. The waiter is now the only writer: it
    reads the intent after reaping the engine and publishes `cancelled`, `done` when the
    engine had already finished, or `failed`; until then the run shows "Stopping" (#14).
- The committed CycloneDX SBOM, which ships in every release archive, referenced
  `pkg:cargo/mumdia-core` and `pkg:cargo/mumdia-io` in its dependency graph while
  excluding them from its component list, so it failed validation and `--check`
  regenerated the same broken document. Only the application crate is excluded now,
  because `metadata.component` describes it (`docs/31` F11).
- The desktop DIA-NN cache-key test used a fixed temporary directory and deleted it on
  entry, so two `cargo test` runs on one machine raced and one lost its fixture
  mid-test. It is unique per process, like every other temporary fixture in the
  workspace (`docs/14`).
- Code review F, whole-repository review (`docs/31_code_review_2026-09-08_full.md`,
  F1 to F10):
  - `prescan` read the infinite-bounds sentinel that `rt-im-train` writes for "calibration
    unavailable, search the whole gradient" as "cannot be screened" and dropped the
    candidate, so a run with no confident seeds discarded the entire library and exited 0
    with a zero-row survivors table. An unbounded window now screens over the whole
    gradient, a candidate with no window row is treated the same, both are counted, and
    screening every candidate away is an error (F1).
  - A present-but-wrong-typed `is_transferred` was swallowed as "no transfers", silently
    removing every match-between-runs identification from `peptides.tsv` and
    `proteins.tsv` while the parquet still carried them. Present columns are read in their
    declared type and a mismatch is an error; only an absent column falls back (F2).
  - `sidecar::resolve_script` tried the working directory before the directory beside the
    binary, the ordering `python::resolve_script_dir` was hardened against, so a `scripts/`
    directory inside an untrusted dataset could have its worker executed. An absolute
    directory is taken as given, then the executable's directory, then `<exe>/scripts`, and
    the working directory last (F3).
  - `Loess::predict` indexed before the start of its grid for a non-finite query, so one
    library row with a null `predicted_irt` could abort or misread memory at rt-im-train.
    It returns NaN, and rt-im-train treats a non-finite library iRT as "no calibrated RT"
    and counts those rows (F4).
  - The rescorer's in-memory TSV backend standardised with median/IQR while the parquet and
    streaming backends used mean/std, so the same pool scored differently depending on
    `rescore.handoff` and on the 4 GB streaming threshold. All three use mean/std, which
    leaves the shipped parquet default and every published benchmark unchanged. The
    `MUMDIA_NN_FOLD_KEYS` companion is length-checked instead of being sliced short, which
    used to leave the tail rows unscored at a fabricated mid-rank score, and the estimate
    that picks the backend counts feature columns by name (F5).
  - `refuse_output_over_input` was wired into two of eighteen stages, so
    `compete --features f.parquet --out f.parquet` replaced the widest artifact of the run
    with the competed subset at exit 0. It now guards every output of `search-seed`,
    `rt-im-train`, `extract`, `features`, `compete`, `rescore`, `quant` and `audit` (F6).
  - The LOESS boundary extrapolation slope introduced in the previous package was the
    pointwise local slope at the sparsest, most one-sided point of the fit: unbounded, free
    to be negative, and multiplying an unbounded distance. It is the secant of the fitted
    curve over its end decile, clamped non-negative and to at most four times the global
    slope, and the test uses noisy anchors rather than a noiseless quadratic (F7).
    Measured on HYE B01 against the previous behaviour, same library and settings: 48,533
    stripped peptides at 1%, 53,127 PSM-q 1% targets, 6,519 protein groups and 1,961,800
    extracted rows in both arms, identical to the row. The two extrapolations agree
    wherever the anchors are dense and differ only outside the anchor range.
  - A desktop stop arriving between the reap and the end of `publish_exit` could pass a
    recycled process id to the tree kill. The waiter retires the id the instant `wait`
    returns, before it reads the output directory (F8).
  - The conversion lock added in the previous package spun without pause on an undeletable
    stale lock, mistook clock skew and a peer's partial file for evidence about its own
    holder, could be held by two processes at once, and left every interrupted conversion's
    partial mzML behind for ever. Take-overs are bounded and paced, the holder is
    identified by a token it reads back, a future modification time counts as fresh, the
    partial-file probe matches this destination only, and abandoned partials are swept
    under the lock (F9).
  - Dropping an unpredicted candidate with everything sharing its pair key also removed
    positional isomers that predicted correctly, bounded only by the library being emptied.
    The direct misses and the collateral are counted separately and exceeding 2% of the
    library is an error naming the sidecar. The key stays position-free deliberately: a
    positional key would stop matching a reverse decoy to its target, trading a sensitivity
    defect for an FDR one (F10).
- Code review E, follow-up (`docs/30_code_review_2026-09-08.md`, R1 to R9):
  - Enabling DeepLC fine-tuning with its own defaults was rejected at load, because the
    documented automatic batch size is `finetune_batch = 0` and the new validation demanded
    a positive batch. Only the epoch count has a lower bound now (R1; a regression from
    review A).
  - `run-experiment --run-names` accepted `a` and `a.`, one directory on Windows, and the
    second run overwrote the first with exit 0. Names ending in a dot or a space, containing
    `<>:"|?*` or a control character, or naming a Windows reserved device are rejected on
    every platform before anything is written (R2).
  - A desktop stop could sweep temporary files that belonged to the next run in the same
    folder: cancellation swept after the reservation had been released, and a stop on a
    finished run swept as well. Cancellation is now intent and kill only and inert once the
    run is terminal; the sweep happens in the waiter, after the reap and before the release,
    and a stop still killing finishes before the folder changes hands (R3).
  - Two searches converting the same vendor file concurrently shared one temporary output
    and one could publish the other's bytes. Each conversion writes a unique partial file
    under a lock beside the destination; a concurrent converter waits and reuses the
    result (R4).
  - Domain checks for the numeric settings review A left unchecked: `mbr.q_anchor`,
    `min_anchor_runs`, `extract.min_matched_fraction`, `features.bound_peak_fraction`,
    `quant.reliable_q` and the remaining fractions, correlations, tolerances and counts (R5).
  - The DeepLC fine-tune and re-prediction worker zipped predictions with peptidoforms
    without checking the count and silently kept the imported iRT for anything missing. A
    count mismatch is an error; rows that keep their imported value are counted in
    `<lib_out>.summary.json` and the engine warns when there are any (R6).
  - The audit's `reported` flag repeated the precursor gate, so it could read `true` next to
    `FAILED_PEPTIDE_FDR`, and a decoy could be `REPORTED`; the flag now follows the reason,
    a decoy past both gates is `REMOVED_DURING_REPORTING`, and a present `precursor_q` of the
    wrong type is an error rather than a fallback (R7).
  - The desktop results-folder reservation compared exact folders only, so a search into a
    child of an active experiment's folder was allowed; ancestors and descendants are
    refused, siblings are not (R8).
  - The Windows debug binary overflowed its 1 MiB main-thread stack on `--version`; the CLI
    runs on a thread with a 256 MiB reservation and an integration test runs the built
    binary (R9).
- Code review D, calibration, provenance, reporting (`docs/29`, findings 10, 15, 16, 19):
  - LOESS retention-time calibration switched to the global least-squares line the
    moment a query left the anchor range, while the grid just inside used the local fit,
    and the two need not agree: on `y = 200 + 10x^2` (span 0.3) the prediction jumped
    from 193.4 at `x = 1e-6` to 38.3 at `x = 0`, and from 1173.5 to 1018.4 at the top,
    about 155 s discontinuities that misplaced gradient-edge peptides relative to their
    extraction window. The map now continues the boundary local fit (its value and
    slope) outside the range, and is continuous at both ends; the global line remains
    only the degenerate fallback (#10). Measured on HYE B01 with the imported DIA-NN iRT
    as the RT source and `native_tda`: 45,946 stripped peptides at `peptide_q_value` 1%
    before, 45,957 after, at an unchanged 1.0% PSM-level decoy fraction and 6,410 protein
    groups in both arms. 208,130 of 10.88 M candidates (1.9%) received a different window,
    194,698 of them with iRT above the anchor range, which the global line had placed
    past the end of the 9,000 s run; the local fit places them at 8,578 to 9,100 s, and
    extract accepted 454 more rows from them. A second pair on the DeepLC 4.1.1
    re-predicted precursor table (`w_rt` 414 s against 691 s): 48,533 stripped peptides in
    both arms, PSM-q 1% targets 53,124 against 53,127 at the same decoy fraction, 6,519
    protein groups in both, 0.2% of candidates with a different window. Neutral on both RT
    sources, which is what a boundary correction should be.
  - The candidate audit's `passed_precursor_fdr` gate and `FAILED_PRECURSOR_FDR` reason
    read the PSM `q_value`; they read `precursor_q`, the unit the label names, with the
    PSM q as a recorded fallback on tables without it. A pooled scored table (several
    `source` values) is refused, because the audit keys on `candidate_id` and would
    attribute the last run's fate to every run (#16).
- Desktop: the digest fields on the Search screen (missed cleavages, peptide length,
  charge range, carbamidomethyl, oxidation) now reach the engine on the built-in
  library path. They were read only by the DIA-NN library build, so with the built-in
  predictors the engine digested with the preset's values; the block also showed the
  two modification checkboxes twice under the same ids. The run's configuration is now
  the selected preset with the fields merged on top (`derive_config`), validated by
  the engine before the search starts.
- Desktop: the settings editor starts from the preset selected on the Search screen
  instead of from the engine defaults, so "Save and use" writes the preset plus the
  edits rather than silently dropping the preset's predictor, rescorer and interpreter
  choices. Engine fields the schema marks `not yet wired` (the match-between-runs
  tiers) are labelled as such and cannot be edited; list-valued settings display and
  accept JSON.

## [0.1.1] - 2026-09-07

### Fixed

- The 0.1.0 desktop installers (`.msi`, `.AppImage`) shipped without the Python
  workers: `binaries/scripts/` held its README alone, because the release workflow
  staged the engine and `uv` but never copied `scripts/*.py`, and the Tauri resource
  glob was satisfied by the README. The engine accepts a script directory only when it
  holds a worker file, so the installed application had no sidecars and DeepLC, the
  neural rescorer, mokapot and the DIA-NN import failed at the point of use. The
  workflow now stages the workers and, before uploading, unpacks every bundle it built
  (`msiexec /a`, `--appimage-extract`) to assert the console, the engine, `uv` and each
  worker are inside and the bundled engine runs. Found by unpacking the published
  installers; the Setup page installs the Python environment, not these files.
- A SCIEX `.wiff` without its `.wiff.scan` companion fails in msconvert with
  `Could not open data stream. Is a required 'scan' file missing?`, which names no
  file. The engine now appends the missing companion's path to that error. Measured on
  PRIDE-archived `.wiff` files that had been downloaded without their companions.

## [0.1.0] - 2026-09-06

### Pre-release audit (2026-08-28)

A six-way audit of the tree ([`docs/25_release_readiness_review.md`](docs/25_release_readiness_review.md))
found three release blockers and about thirty further defects. All three blockers
and most of the rest are fixed; that document's status section records what is
deliberately still open. The entries below fold into the sections that follow.

**Second audit (2026-08-28, external).** A second review of the same tree raised
four further blockers, two of which were defects in the first audit's own output: a
generated document quoting a value from a test as though the engine set it
(`ci/gen_config_reference.py` did not skip `#[cfg(test)]`), and a `build.rs` that
guessed at the git directory and stamped a stale commit into every manifest. Both
fixed, the second verified across a commit. The other two were release mechanics and
are covered under Added below: a release archive that could not run the verification
its own documentation prescribes, and a `v*` tag that could publish any commit with
no CI behind it.

**Two changes require re-measurement rather than only review.**

- Three defaults changed on correctness grounds, not from a count:
  `extract.apex_evidence_rank` to `true` (the legacy apex silently selected the
  lowest-RT qualifying scan when none of the top-K predicted fragments was
  observed anywhere) and `features.emit_pin` to `false` (no stage reads the file;
  it is a ~5.4 GB write per run). `extract.gate_min_score` was also briefly changed
  to `0.6` and then measured back to `0.2`: 0.6 costs 4.4% of peptides for
  `native_tda` and 4.7% for `nn_torch` at an unchanged decoy fraction, because the
  gate sweep that motivated it predates the current defaults and its optimum has
  moved to the loose end for both rescorers.
- The `nn_torch` CV fold is keyed on `base_peptide_id` supplied by the engine
  rather than on a hash of the peptidoform, so a target and its paired decoy now
  share a fold as `percolator_lite` always did and as `docs/11` always claimed.

Both move `nn_torch` counts, and the entrapment fixes below invalidate any
entrapment measurement previously taken through the native rescorer.

**Breaking: interface renames with no compatibility aliases.** A tag freezes
these, so they are free now and a major bump later. CLI:
`--library-precursors`/`--library-fragments` to `--lib-`, `--out-chrom` to
`--out-chromatograms`, `--scored` to `--psms-scored`, `--out-scored` to
`--out-psms-scored`, `--psms` to `--psms-extracted`, and `--seed`/`--seeds` to
`--seed-psms`. Config: `extract.min_frag_corr` to `extract.gate_min_score` (it is
not a correlation under any `gate_mode`), and `compete.group_by = "precursor"` to
`"base_peptide"` (it keys on the stripped sequence). An old name now fails with
the offending key and the valid alternatives listed. Local configs need:

```bash
sed -i 's/"min_frag_corr"/"gate_min_score"/; s/"group_by": *"precursor"/"group_by": "base_peptide"/' config.*.json
```

### Added

- **Several files pool by default.** `run` given more than one `--mzml` dispatches to
  `run-experiment`: files provided together are rescored together (one pooled FDR),
  quantified per run and aligned across runs (MaxLFQ). Searching files separately is
  the opt-in, one `run` per file.
- **Experiment-wide report.** `run-experiment` writes `peptides.tsv` and `proteins.tsv`
  at the experiment root, selected on the experiment-wide `peptide_q_value` and
  `pg_q_value`, with an `n_runs` column (per-run acceptances on `run_psm_q`) and one
  `quantity_<run>` and `lfq_<run>` column per run. `mumdia report --experiment-dir`
  rewrites the pair at another threshold. No per-run TSVs are written, because the
  grouped q columns go to each group's experiment-wide winner only.
- **Vendor formats.** A vendor file given as `--mzml` is converted to mzML first
  (`convert`, `run`, `run-experiment`, `peak-census`): Thermo `.raw` through
  ThermoRawFileParser (or msconvert), Bruker and Agilent `.d`, SCIEX `.wiff` and
  Waters `.raw` through ProteoWizard `msconvert`. Converters are located
  (`convert.thermo_raw_parser`, `convert.msconvert`, both `auto`, or
  `MUMDIA_THERMO_PARSER` / `MUMDIA_MSCONVERT`), never shipped. The mzML is written
  beside the input (or into the output directory when that is not writable) through
  a `<name>.partial.mzML` temporary and reused on later runs when newer than its
  source (`convert.reuse_converted`). `mumdia doctor` reports both converters and does
  not fail for their absence. Only Thermo is exercised end to end (a 3.7 GB Astral
  run, 6:40 through ThermoRawFileParser 2.0.0); the four msconvert formats are wired
  and unverified, and ion mobility is discarded.
- **Library retention time from the DeepLC base model.** `rt_im_train.library_irt`
  (`auto`, `library`, `deeplc`) re-predicts an imported library's iRT with the DeepLC
  base model once per experiment when a DeepLC interpreter is configured, because the
  imported DIA-NN iRT is the worst RT source measured: AIF 10,416 peptides against
  10,015 raw; HYE B01 58,842 against 56,556 raw over three NN seeds. The optional
  fine-tune (`finetune_deeplc`) remains available and is still +2.4% on HYE.
- **DeepLC 4.1.1 is a floor.** `mumdia doctor`, the sidecar launch
  (`sidecar::require_deeplc_version`) and both worker scripts refuse an older DeepLC
  (`mumdia_core::constants::MIN_DEEPLC_VERSION`), because the default
  prediction-plus-calibration workflow is only sound on a base model that does not
  memorise its anchors.
- **Rescore handoff and training recipe.** `rescore.handoff = parquet` replaces the
  TSV handoff to the Python worker (rescore peak 29.96 to 8.95 GB, wall 8:35 to 6:33
  on the HYE competed table, identical identifications; mokapot still receives a PIN).
  The worker trains on the targets at 1% plus a capped, hybrid-selected decoy sample
  with warm refits (`train_neg_ratio 3`, `train_neg_select hybrid`,
  `train_warm_epochs 5`): HYE A01 +1.0%, HYE B01 +2.2%, AIF -0.1%, entrapment +3.3% at
  an unchanged spike-in FDP, at 9 to 19x less training time. `rescore.features` /
  `features_file` project the classifier's input columns; `feature_preset = compact`
  (114 features) is an opt-in memory lever, not a sensitivity one;
  `max_feature_matrix_gib` turns an oversized matrix into an error at startup;
  `MUMDIA_NN_SEED` sets the worker's base seed.
- **Memory footprint.** Streaming Parquet readers, incremental extract output flushed
  as isolation windows close (`extract.windows_in_flight`, auto, capped at 16), f32
  bulk arrays and a chunked features stage. HYE B01 single run: 231 GiB and 1:07:30
  before, 16.5 GiB and 17:52 after (compact preset; about 20:40 with every feature).
  Six pooled HYE runs rescored in 18 minutes at 15.9 GB against 4:34:42 at 40 GB.
- **N-terminal methionine excision** in the native digest
  (`digest.n_term_met_excision`, default on, matching DIA-NN `--met-excision`); old
  configurations still parse. `scripts/augment_library.py` uses the same digest to add
  the tryptic peptides an imported library is missing.
- **Imported libraries with empty protein cells load.** An empty `protein` (DIA-NN
  writes the iRT-kit standards that way) is grouped as `UNASSIGNED` with a warning
  that counts the rows; `scripts/import_diann_lib.py` writes the same group. An empty
  `peptidoform` is still an error.
- **Desktop application** (`desktop/`, "MuMDIA Console"): a Windows `.msi` and a Linux
  `.AppImage` built by the release workflow, bundling the engine and `uv`. It creates
  its own Python environment (no conda), installs ThermoRawFileParser on request,
  locates msconvert and DIA-NN, and rescores all files provided together by default.
  Its backend is unit-tested and both bundles were built and inspected; nobody has yet
  clicked through the interface end to end.

- The release archive verifies itself. It now carries `ci/smoke.sh`, its two helper
  scripts and `test_data/fixture.fasta`, and `release.yml` unpacks every archive it
  builds into a clean directory and runs that archive's own smoke test, on every
  target. `docs/19` told the reader to run exactly this while the archive shipped
  neither `ci/` nor `test_data/`; testing the artifact rather than the tree it came
  from is also the only check that can catch a packaging mistake, and it gives macOS
  its first end-to-end coverage.
- `validate-tag`, a release job every build depends on: the tag must equal the
  workspace version, the tagged commit must be an ancestor of `main`, and `ci.yml`
  must have a successful run for that exact SHA. A tag push does not trigger
  `ci.yml`, so the only checks behind a release were previously `--version`,
  `--help` and `doctor`.
- `run-experiment` coverage: `ci/smoke.sh` now runs the multi-run orchestrator over
  two copies of the fixture and asserts the pooled rescore, the by-source split, the
  per-run quantification and the cross-run LFQ. The multi-run path had no test of
  any kind, and its split had a silent data-loss case (see Fixed).
- The experiment manifest records one artifact per output it writes, each with a
  content hash, row count and schema version. It previously listed output paths and
  nothing else, so two experiment results could not be compared. New artifact
  identity `lfq_maxlfq` for the cross-run table.
- `sbom.cdx.json`: a CycloneDX 1.5 software bill of materials generated from
  `cargo metadata --locked` by `ci/gen_sbom.py`, covering all 173 components with
  purls and the full dependency graph. Shipped in the release archive and at
  `/opt/mumdia/sbom.cdx.json` in the image, and checked for staleness in CI.
  `THIRD_PARTY_LICENSES.md` is a notice document for a human reader; this is the
  machine inventory a vulnerability scanner or a software inventory consumes.
- `pip-audit` over both resolved sidecar environments, strict on the weekly
  scheduled run and advisory on pull requests, plus `pip freeze --all` uploaded per
  environment as a 90-day artifact. This is what covers the Python dependency
  surface, which has no Dependabot support: the pins live in the `pip:` sections of
  the `env/` conda specifications, which Dependabot cannot parse, and a mirror
  requirements file would be a second list that nothing installs. Reasoning in
  `docs/14`.
- Release platforms are now Linux (musl), Windows and Apple silicon. The Intel Mac
  target was removed: it required GitHub's `macos-13` label, which no longer receives
  a runner (measured 2026-08-28: queued over two hours with none assigned, in two
  separate rehearsals, while every other target finished in about three minutes), so
  a real tag would have hung until GitHub's 24-hour queue timeout and then failed (a
  rehearsal job was observed reporting exactly `24h0m0s`; that is the limit on waiting
  for a runner, not the six-hour limit on a running job). Cross-compiling it on
  the Apple silicon runner was rejected because the result cannot be executed there,
  and publishing the one archive nobody ran is what the verification step above exists
  to prevent. Intel Mac users build from source or use the container image.
- Docker base images pinned by digest, with a Dependabot `docker` entry to keep the
  pins current. A tag is mutable, so a rebuild of the same commit could previously
  produce a different image.
- `--min-assertions` on `ci/check_smoke.py`: the smoke run fails if fewer assertions
  execute than the count quoted in the documentation. The documented count was 112
  while 117 ran, and a guard block that stops executing fails no assertion, so it
  reads as a pass.
- `quant.fragment_selection = predicted` ranks a precursor's fragments for the
  top-N sum by their library intensity instead of by their own integrated area.
  Ranking by observed area preferentially selects interfered fragments, because
  interference inflates the very quantity the ranking rewards, and the selected
  set then varies between runs.
- `quant.fixed_scan_halfwidth` and `quant.fixed_window_s` integrate a fixed
  window centred on the identification apex instead of the descent-walk bounds.
  The seconds form is instrument-independent and overrides the scan form. On the
  ProteoBench Astral HYE set these two options together moved median absolute
  epsilon from 0.273 to 0.195 and CV from 0.175 to 0.107.
- `quant.baseline_subtract`, with `baseline_flank_scans` and
  `baseline_quantile`, subtracts a flank-quantile background inside the fixed
  window.
- `prescan` stage: a native per-run sequence-tag prescan that prunes
  modification-bearing candidate hypotheses with no anchored tag support, 11.6
  times faster than the previous Python screen. Only modform hypotheses are ever
  pruned.
- `rt_im_train.window_holdout_frac` sizes the RT window from held-out anchors
  rather than from the anchors the calibration was fitted on. Benchmark-gated and
  off by default: it gained 1.1% of peptides with DeepLC 4.1.0 but lost 1.5% with
  the overfitting 4.0.0a2 model, so it interacts with RT-model quality.
- `env/mumdia-deeplc.yml`: a portable conda spec for the DeepLC sidecars. They
  previously had no committed local environment, so running them meant
  reconstructing a developer machine by hand.
- Sidecar interpreter discovery. A `python` field may be `"auto"` or absent, and
  the engine finds an interpreter from `MUMDIA_PYTHON_<ROLE>`, `MUMDIA_PYTHON`,
  `CONDA_PREFIX`, `VIRTUAL_ENV`, or `PATH`, accepting a candidate only after it
  imports what that role's workers import. A role is resolved only if the
  configuration uses it, so a default native run still needs no Python at all.
  Explicit paths behave exactly as before.
- Global CLI flags, accepted before or after the subcommand: `--threads N`
  bounds the engine's rayon pool and is forwarded to the sidecars as
  `MUMDIA_NN_THREADS` and `OMP_NUM_THREADS` when those are unset;
  `--log-level`, `-v`/`-vv` and `-q` set verbosity. Previously the only control
  was `RUST_LOG`, which is not discoverable from `--help`, and thread count could
  not be bounded at all: the engine never read `RAYON_NUM_THREADS`, so a run took
  every core on a shared machine.
- `configs/examples/{native,fasta-sidecars,diann-library}.json`, portable
  starting points that use `"auto"`, with `configs/README.md` explaining the
  resolution order and the environment specs. These replace the only tracked
  config, which named one developer's interpreters and OneDrive path and was the
  config the documentation told everyone to run.
- End-to-end smoke test, run in CI on Linux and Windows: `ci/smoke.sh` builds a
  synthetic library from `test_data/fixture.fasta`, generates a matching mzML from
  the engine's own library so the planted peaks cannot disagree with the mass
  model, runs the single-run pipeline twice, runs `run-experiment` over two copies
  of the fixture, and asserts 136 things. It covers mzML parsing, the library
  build, the `run` orchestrator and its manifest, retention-time calibration, the
  report writers, and the multi-run path (pooled rescore, by-source split, per-run
  quant, cross-run LFQ), none of which had any test. `--min-assertions` fails the
  run if fewer assertions execute than the count quoted here, so a guard block
  that stops running cannot pass silently.
- A further CI job asserts the two platforms produced byte-identical
  `peptides.tsv` and `proteins.tsv`. The native pipeline turns out to be
  byte-reproducible across operating systems, not only across runs.
- `tests/python`: 71 tests over the Python worker contracts, run in CI. Tests
  needing torch, mokapot, deeplc or ms2pip skip rather than fail.
- `docs/23_cli_reference.md` and `docs/24_config_reference.md`, generated from
  `--help` and from `config.rs` by `ci/gen_*_reference.py` and checked for
  freshness in CI, so a new flag or field lands with its documentation. The second
  includes the environment-variable table that existed nowhere: 47 variables read
  across engine and sidecars, plus the 11 the code sets.
- `bench/`: the portable part of the ProteoBench scoring path, the two recorded
  results with their row units and q columns, and the measured resource profile of
  a reference run (85 minutes and 13.1 GB of artifacts from a 1.94 GB mzML,
  rescoring 80% of it).
- `ci/check_doc_refs.py`, run in CI: fails when a tracked file cites a Markdown
  document the repository does not ship.
- `CONTRIBUTING.md`, `SECURITY.md`, this changelog, and
  `docs/22_release_plan.md`.

All new quantification options default to off, so an existing configuration
produces bit-identical results.

### Changed

- **Competition key: `compete.group_by = peptidoform_charge`** (keys
  `(pform_id, label, charge, peak_rank)`). Sibling charge states and modforms of one
  peptide are separate precursors that compete only against their own alternative
  peaks, the unit DIA-NN reports at and the key every benchmark in
  `docs/28_feature_selection_analysis.md` ran under (entrapment FDP flat at
  0.48-0.64%). The previous default `base_peptide` (renamed from `precursor`, which it
  was not) deleted every charge and modification variant of a peptide but the highest
  `prelim_score` before rescore: 23% of the extracted candidates on HYE B01, 46.6% on a
  modification-rich library, at an unchanged peptide count. It stays available as an
  explicit peptide-level population and must not be used for a PTM search.

- CPU PyTorch in the three DeepLC-bearing environment sets (`env/docker-deeplc.yml`,
  `env/mumdia-deeplc.yml`, `env/console-requirements.txt`) moves from `2.12.1+cpu` to
  `2.14.0+cpu`, the first version whose metadata allows a `setuptools` without
  PYSEC-2026-3447 (`>=77.0.3` instead of `<82`). Resolved on 2026-09-06 with
  `deeplc==4.1.1`: numpy 2.4.6, pandas 2.3.3, psm-utils 1.5.5, scikit-learn 1.9.0,
  setuptools 84.0.0, i.e. the same scientific stack as before with only torch
  changed. DeepLC 4.1.1 declares `torch<3,>=2.6.0`. Neural-network training is not
  bit-deterministic across torch versions, so expect seed-level, not result-level,
  differences in `nn_torch` rescoring.
- CI now enforces the full stated gate: `cargo fmt --check` and
  `cargo clippy --workspace --all-targets -- -D warnings` in addition to the
  build and tests, plus `python -m compileall` over the sidecars, a JSON parse of
  every tracked configuration, a YAML parse of the environment specs, and the
  documentation-reference check. Formatting and clippy were previously a local
  responsibility, so `main` could carry a tree that failed them.
- The Docker DeepLC environment pins `deeplc==4.1.1` from PyPI instead of a git
  commit on the 4.0 multitask branch, and no longer caps `numpy<2`, which 4.1.1
  does not require. 4.1.1 is a floor, not merely the current release: the 4.0.0a2
  multitask preview overfits per-run fine-tuning badly enough to invert RT-model
  rankings. Verified by building the image and importing the workers' graph in
  the worker's own order: DeepLC 4.1.1, torch 2.12.1+cpu, numpy 2.4.6 in the
  `deeplc` environment and mokapot 0.10.0 in `rescore`, with `mumdia doctor`
  passing on both baked configurations.
- The image no longer runs as root after setup. It needs
  `--user "$(id -u):$(id -g)"` to write into a bind mount, which the documented
  invocation now passes and the Docker workflow now asserts.
- Under a fixed integration window, the reported `integration_lo_rt` and
  `integration_hi_rt` are now the retention-time extent actually integrated
  rather than the walked bounds that were ignored. Measured on the AIF benchmark
  run behind the ProteoBench submission: 72,168 quantified precursors, every
  `quantity`, `n_fragments_used`, `quant_status` and `integration_apex_rt`
  bit-identical, and the reported window corrected from a 29.1 s median (the
  descent walk) to 34.9 s (the fixed window that produced the numbers).
- `mumdia doctor` reports whether the configuration can actually run: the
  interpreter each role resolves to and how it was found, the versions of the
  packages whose version changes results, whether the worker scripts are where
  the engine will look, and a warning when DeepLC is older than 4.1.1. It now
  covers `mbr.python` and the script directory, neither of which it checked
  before, and it no longer fails a native configuration over a worker directory
  that configuration never opens.
- `predict_frag.sidecar_script_dir` is resolved against the config file's own
  directory and against the executable's directory, not only the current working
  directory. The same config invoked from elsewhere used to silently change which
  worker scripts ran.
- `run-experiment` warns when it overrides the configured `quant.q_filter` to
  gate per-run quantification on the pooled q value, instead of doing it
  silently.
- Dependabot keeps Cargo and GitHub Actions dependencies current, with
  `arrow`/`parquet` grouped separately because they carry the on-disk contract.

### Fixed

- The sidecar environment specifications pin `setuptools>=83`. The CI audit of the
  resolved DeepLC environment found `setuptools 81.0.0` (PYSEC-2026-3447,
  CVE-2026-59890, fixed in 83.0.0) and failed the main branch after the merge of #54.
  The conda-level pin alone did not hold: `torch 2.12.1` declares `setuptools<82`, so
  pip downgraded the conda-installed 84.0.0 to 81.0.0 underneath it. torch is now
  2.14.0 (see Changed) and the floor is repeated in the pip sections and in the
  desktop requirement set. The audit step is advisory on pushes to main as well as
  on pull requests, as its comment already intended; the weekly scheduled run and a
  manual dispatch stay strict.
- A single malformed retention time in an mzML aborted the whole run. `convert`
  validated peak m/z and intensity but not the scan start time, so one `NaN` value
  passed unchecked into the spectra artifact and then panicked inside extract with
  `called `Option::unwrap()` on a `None` value`, naming neither the file, nor the
  scan, nor the value. Reproduced by editing one value in the fixture mzML. Such
  spectra are now dropped with a count and the first offending scan id, which loses
  nothing (a spectrum with no retention time cannot be placed in a chromatogram) and
  leaves identifications unchanged; `ci/smoke.sh` asserts all three.
- Every float ordering in the workspace now uses `total_cmp` rather than
  `partial_cmp(..).unwrap()` (25 sites) or `partial_cmp(..).unwrap_or(Equal)` (36
  sites). The first panics on NaN; the second is worse, because `Equal`-on-NaN is an
  intransitive comparator and `sort_by` has detected that and panicked since Rust
  1.81, so it converted a deterministic failure into an intermittent one. `total_cmp`
  agrees with both on every finite value: the fixture's `peptides.tsv` and
  `proteins.tsv` hashes are byte-identical across the change. One of the rewritten
  comparators picks the competition winner, where treating every NaN as equal made
  the surviving row depend on iteration order.
- `compete` panicked instead of erroring when a `.schema.json` companion named a
  feature column the parquet does not have, which a stale companion beside a
  rewritten table produces. It now names the column and the file and says to delete
  the companion.
- `scripts/make_reverse_decoys.py` silently assigned 0 Da to any modification outside
  its eight-name table, so those decoys got fragment m/z for the wrong molecule and
  could never match. A decoy that cannot match does not compete, which makes the
  target-decoy null optimistic for exactly the peptides carrying that modification,
  and nothing in the output distinguished such a decoy from a good one. The sampled
  calculator check could not catch it: it compares 500 precursors at the 99th
  percentile. Unknown modifications now raise, `valid()` rejects the peptidoform so
  no decoy is written for it, and the script reports the names and counts. This
  matches the engine's own parser, which has always returned
  `MassError::UnknownModification`.
- `run-experiment` dropped PSMs silently when splitting the pooled scored table by
  run. `split_by_source` filtered on `source == i` for each output table and returned
  `Ok` regardless, so any row whose `source` had no output table went nowhere: every
  per-run quantity and the cross-run LFQ were then computed from a smaller population
  with no error and no warning. It now counts the rows it placed and refuses if that
  is not all of them.
- The library helpers write parquet the engine can read on any pandas.
  `DataFrame.to_parquet` chooses the arrow string width itself, and pandas 3
  writes `large_string`, which the engine rejects at load with
  `column 'peptidoform' is not utf8`. Every library built by
  `import_diann_lib.py`, `make_shift_decoys.py`, `make_reverse_decoys.py` or
  `augment_library.py` on a current pandas was therefore unreadable, breaking the
  imported-library path. They now write through `scripts/_lib_io.py`. Found by the
  new sidecar contract tests.
- MBR transfers are now quantified. The augmented scored table lowered only
  `q_value`, while quantification gates on `quant.q_filter`, which the experiment
  path sets to `run_psm_q`. An accepted transfer therefore kept a sub-threshold
  `run_psm_q` and was dropped: 34,280 of 34,664 transfers on a six-run HYE
  experiment, so match-between-runs appeared to run and changed almost nothing.
- `quant` reads `predicted_intensity` as an optional chromatogram column.
  Requiring it made every chromatogram artifact written before that column
  existed unquantifiable; the `predicted` ranking, its only consumer, now fails
  with an actionable message instead.
- `scripts/deeplc_worker.py` imports `deeplc` before `numpy` and `pyarrow`. The
  wrong order aborts torch DLL initialization on Windows with
  `OSError: [WinError 1114] ... c10.dll`. The failure was latent because
  imported-library mode skips the stage that reaches it.
- `.gitignore` covers `rust/mumdia/target` (the root-anchored `/target` never
  matched it), the experiment configurations that carry machine-specific
  interpreter paths, and the local benchmark data directories. It no longer
  matches `docs/22_release_plan.md`, which an unanchored `*_plan.md` rule had
  silently excluded from version control.
- Source comments no longer cite untracked local design notes. About 130
  references pointed at documents a clone does not receive; they now point at the
  tracked `docs/` guide.

### Known limitations

- The sidecar contract tests cover the workers' file contracts, not the science:
  the tests that need torch, mokapot, DeepLC or MS2PIP skip on a runner without
  them, so CI does not validate rescoring or retention-time prediction behaviour.
- The end-to-end smoke test runs on Linux and Windows, not macOS, and uses the
  native predictors only. A separate job imports DeepLC, mokapot and MS2PIP in
  real conda environments on any pull request touching `scripts/`, `env/`,
  `tests/python/` or the Dockerfile, but no CI job runs the sidecar path end to
  end on data.
- Under an experiment-wide rescore no per-run TSV report is written; per-run counts
  come from the split scored tables on `run_psm_q`, and the experiment-wide
  `peptides.tsv` / `proteins.tsv` are the reports.
- `mbr.strategy` distinguishes only none from not-none; `rt_window_s`,
  `decoy_transfer` and `requant_all` are accepted but not wired.
- `extract.retain_top_peaks > 1` writes diagnostic peak alternatives that do not
  reach features or rescoring.
- No ion mobility support: a Bruker diaPASEF `.d` is converted to 3D spectra and
  searched with more interference than a 4D engine would see. Vendor formats other
  than Thermo `.raw` are converted through msconvert but have not been exercised on
  real files. No wildcard or terminal variable modifications.
- The desktop application has not been clicked through end to end; its backend is
  unit-tested and both bundles were built and inspected.
