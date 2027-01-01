# 35. diaPASEF: timsTOF input with ion mobility
> Part of the MuMDIA developer documentation (see docs/README.md).

This document describes how MuMDIA reads, searches and quantifies diaPASEF data from a Bruker
timsTOF. Sections 1 to 8 describe the mechanisms, section 9 how to run them, section 10 the
artifacts that carry 1/K0, sections 11 to 13 what was measured and how the losses were
diagnosed, sections 14 and 15 what is open and what is not supported, section 16 memory
and speed, and section 17 the mobilogram command. Every TIMS key
is off by default; `configs/examples/diapasef.json` is the recipe that turns them on. The
exceptions act only on spectra with 1/K0: the second extraction gate (section 16), the sizing
of the 1/K0 window (section 4), which takes effect through the recipe's 1/K0 gate, and the
diaPASEF default of section 11 ("The diaPASEF default"): single-ion centroids kept, the
library's windows for a run without anchors, no support gate in the second pass, the MS1
noise filter off, a 10 ppm MS1 tolerance, and the soft seed RT prior
(`search_seed.rt_prior = auto -> soft`).

## 1. What diaPASEF support consists of

A diaPASEF run adds one separation to DIA: the trapped ion mobility (TIMS) dimension, reported as
the reduced ion mobility 1/K0 (V s cm^-2). The quadrupole steps through its isolation windows as
the TIMS scans, so each window ("slot") covers an m/z range and a 1/K0 range, and every fragment
peak carries a 1/K0. Using that dimension takes seven layers:

1. read the `.d` natively and keep the 1/K0 of every peak (section 2, in the tree);
2. tell apart the windows that share an m/z range and differ in 1/K0 (section 3, in the tree);
3. predict and calibrate the 1/K0 of each precursor (section 4, in the tree);
4. gate and score candidates with 1/K0 (section 5, in the tree);
5. rebuild traces from the raw TIMS events and choose the apex jointly in retention time and
   1/K0 (section 6, in the tree);
6. extend retention-time recalibration and match-between-runs with a 1/K0 window (section 7, in
   the tree);
7. quantify with cross-run fragment consistency (section 8, in the tree).

A run on a diaPASEF `.d` with the default configuration uses layers 1 and 2 and records the
1/K0 evidence of layer 4: the seed search, extraction and features use the m/z, intensity and
retention time, and the 1/K0 columns are written for the keys that read them. The 1/K0 gate,
the feature family, retrace, the re-pick and the cross-run quant selectors are each behind a
key that defaults to off.

The one predicate for 4D behaviour is "the spectra carry per-peak 1/K0" (`Reader::has_im` in
`crate::instrument`). After conversion it is read from the record `convert` writes
(`params.reader = "timsrust"`, `instrument::spectra_has_im`), never from the instrument model:
a timsTOF mzML converted by msconvert has no 1/K0 and is a 3D run. Before conversion, the
orchestrators use the input routing (`instrument::input_has_im`, from `raw::Vendor::BrukerTdf`).
`convert` chooses its reader through the same function (`instrument::reader_for_input`), so the
two answers cannot disagree. The settings that depend on it resolve from one of the two:
library-build keys from the input, before anything is converted, and a stage that reads
converted spectra from the record.

## 2. Conversion

### Routing

`raw::detect` reads a Bruker `.d` natively only when it holds diaPASEF frames that timsrust
decodes (`raw::is_native_diapasef`):

- `analysis.tdf` and `analysis.tdf_bin` both exist;
- the `Frames` table has diaPASEF frames (`MsMsType` 9) and no ddaPASEF frames (8), which is
  the rule timsrust classifies by;
- `GlobalMetadata.TimsCompressionType` is 2.

The check is a read-only SQLite query of the metadata and never touches the frame data. Such a
`.d` is `Vendor::BrukerTdf`, which needs no conversion: `raw::ensure_mzml` returns the path
unchanged and `convert` decodes it. Every other Bruker `.d` (BAF, ddaPASEF, PRM, an older
compression, anything unrecognised) keeps the msconvert route with
`--combineIonMobilitySpectra`, and only those files get the warning that ion mobility is
discarded. There is no automatic msconvert retry after a native decode failure: the error names
the file, and converting it to mzML by hand is the way around it. The desktop application applies
the same rule, so it neither asks for msconvert nor reserves disk space for an mzML that is never
written.

msconvert is not used for diaPASEF because it collapses the mobility dimension, and because it
failed in practice on this data: on the six-run HYE diaPASEF set the msconvert route found no seed
anchors and then ran out of memory, and on the E. coli run it took 45:30 against 8:45 for the
native reader.

### The native reader

`stages::convert::tdf` reads frames with timsrust 0.4.2 (`tdf` feature only):

- **Calibration.** TOF index to m/z uses the run's `MzCalibration` row (`TofMzCalibration`): the
  TOF time solves a cubic in the square root of m/z with the row's constant, linear (with the
  frame-temperature factor of `dC1`, `dC2`, at the median `T1`, `T2` of the run's frames), quadratic
  and cubic terms, and `C4` is subtracted from m/z; the row most frames reference is used. Before
  2026-11-15 the reader used timsrust's square-law interpolation between the acquisition range
  bounds, which is exact only without a quadratic term or m/z offset: on a 2020 timsTOF Pro
  (`C2` = -0.005, `C4` = 0.094) it put fragments -98 ppm off at m/z 300 and -21 ppm at 1,000, and
  its runs gave no seed PSM; on Ultra and Ultra 2 files the two forms differ by 0-4 ppm. Without a
  usable row the square-law form is used, with a warning. TIMS scan to 1/K0 uses Bruker's
  `TimsCalibration` model 2 when present (`ScanImCalibration`), because timsrust's linear
  interpolation between the acquisition range bounds is off by up to 0.030 1/K0 at the
  high-mobility end of the Ultra 2 benchmark run, the width of a calibrated 1/K0 window. Without a
  model 2 row the linear interpolation is used, with a warning. Only the first calibration row is
  used; a file with several logs a warning.
- **Spectra.** An MS1 frame is one spectrum over all of its scans. An MS2 frame becomes one
  spectrum per diaPASEF slot, with the slot's m/z bounds (isolation m/z plus or minus half the
  isolation width) and its 1/K0 bounds (the calibrated 1/K0 of its first and last scan). The
  spectrum id is `frame=<i> slot=<k>`.
- **Centroiding.** Within a spectrum the raw (TOF, scan, intensity) points are centroided in
  m/z x mobility: points join one m/z trace while each neighbour is within `convert.tdf_mz_ppm`
  (10) of the previous one; a trace splits where two consecutive points are more than
  `convert.tdf_im_gap_scans` (30) scans apart; a cluster of fewer than `convert.tdf_min_points`
  (1) raw points is dropped, so by default every cluster is kept. A peak is the cluster's summed intensity at its intensity-weighted
  m/z and 1/K0. The result does not depend on the input order.
- **Valley splits.** With `convert.tdf_mz_valley` above 0 a cluster is also cut at the valleys
  of its m/z profile, and with `convert.tdf_im_valley` above 0 each piece at the valleys of its
  mobility profile. One function (`valley_cuts`) serves both axes: the profile is smoothed with a
  triangular kernel of half-width `tdf_mz_smooth_ppm` or `tdf_im_smooth_scans` (8 each), and a
  local minimum below the given fraction of the smaller neighbouring hump starts a new piece.
  Both fractions default to 0, which leaves the centroids unchanged.
- **Intensities** are raw detector counts. `intensity_correction_factor` is ignored, which is
  exact while frames share one ramp time.
- **Frames without peaks.** A frame recorded without peaks (`Frames.NumPeaks` 0) stores only
  the 8-byte blob header in `analysis.tdf_bin`, which timsrust 0.4.2 fails to decompress
  ("Decompression fails"). The reader lists such frames when it opens the run and returns
  each with its `Frames.NumScans` scans and no peaks, so it becomes an empty MS1 spectrum or
  one empty spectrum per slot, and the cycle keeps its frames. Retrace reads frames through
  the same function. A frame that declares peaks and cannot be decoded is still an error. The
  first frame of the timsTOF Pro runs of PXD028735 and PXD041421 is such a frame.
- **Determinism.** Frames are decoded in parallel batches and handed to the writer in frame
  order, so the output does not depend on the thread count.
- **Peak caps.** `--top-peaks-ms1/ms2` select the kept peaks with the same step as the mzML path
  (intensity descending, the lower index on ties); the kept peaks stay in m/z order.
- **`--max-spectra` counts frames**, not spectra, on this path: N frames yield N spectra for MS1
  frames and one spectrum per slot for MS2 frames.

The reader settings are provisional. `tdf_im_gap_scans` 30 rests on a peak census of one run and
the seed plateau. `tdf_min_points` defaults to `"auto"`, which chooses 1 or 2 per search (below).
1 keeps every centroid, including those of a single ion event, which at low load is most of the
real fragment signal; with `extract.gate_support_min` 0 as well it is the low-input opt-in
(section 11, "Low input"). 2 was the default in 0.14.0 and 0.15.1. The valley
fractions stay at 0 until they are measured
as one package with the seed's count-once matching on the six-run HYE set with three `nn_torch`
seeds: on its own, the mobility split cut the seed anchors from 5,200 to 3,331. The smoothing
half-width of 8 replaced 4, the value measured to over-split on both axes; it is inert while
the fractions are 0.

Reader scope: timsrust 0.4.2 classifies frames by `MsMsType` only. Synchro-PASEF, midiaPASEF and
slice-PASEF, and older TDF compression, are untested. Only Ultra 2 E. coli and HYE runs have been
searched end to end; a timsTOF Pro run has only been converted.

### Automatic centroid floor

`convert.tdf_min_points = "auto"` (also written `0`) is the default since 0.16.0. It chooses the
floor per search: 1, which keeps single ion events, on low-load runs, where they are most of the fragment
signal, and 2, which drops them, on high-load runs, where they mostly cost memory and wall. `run`
and `run-experiment` decide before the configuration is hashed. They decode 256 MS2 frames of
each diaPASEF run, spread evenly over the run and centroided with the run's settings
(`tdf::load`, a few seconds per run), and take the share of the MS2 intensity that lies in
single ion events (centroids of one raw point). When the median of that share over the runs is
below 0.5, the floor is 2 for every run of the search; otherwise it is 1. An experiment gets one
floor, because the median run decides rather than any single one, so a blank or a failed
injection does not decide for the rest. The search space decides as well: an imported library of
more than 100 M precursors (read from its parquet footer), or a library built from the FASTA with
`digest.enzyme = "non_specific"` or `digest.semi_specific`, gets 2 whatever the load. A
semi-specific human digest at common settings holds 119 M precursors (docs/05, "Semi-specific
digestion"), past the threshold the imported-library rule uses, and the FASTA rule is decided
before the library exists. The immunopeptidomics case is the measured one:
non-specific libraries hold 309-379 M precursors against 14.7 M for the tryptic HYE library, and
HLA-I runs can sit on the low-load side of the intensity share. On the synthetic HLA-I pool with a
379 M-precursor library, 2 (0.13.0) gave 1,368 peptides per run at a 195 GB peak, while 1
(0.16.0) raised the seed PSMs from 496k to 772k, cut the confident seed anchors of one run from
203 to 0, and was stopped at 407 GB: in such a search space single ion events add noise faster
than signal. The resolved value is what the configuration hashes and
the spectra reports record, so a search that resolves to 1 is the default search byte for byte.
The log names the measure, the threshold, the search-space reason when there is one, and the
choice, and the manifest records them with every run's load under `tdf_min_points_auto`. A
standalone `mumdia convert` decides on its one run's load alone, since it does not see the
library. `mumdia peak-census` reports the load (`tdf_load`) and what `"auto"` would choose for the
file (`tdf_min_points_auto`). Without 1/K0 the key resolves to 1, which nothing reads.

The measure, on two runs per set (one for the entrapment run):

| set | single-ion share of MS2 intensity | single-ion share of centroids | `"auto"` |
|---|---:|---:|---:|
| 200 pg HeLa, timsTOF Pro | 0.83-0.89 | 0.97-0.98 | 1 |
| its blanks | 0.84-0.85 | 0.98 | 1 |
| 1 ng HeLa/E. coli, timsTOF Pro 2 | 0.81-0.85 | 0.95 | 1 |
| 250 pg HYE, 5-min Ultra | 0.80-0.81 | 0.92 | 1 |
| single-cell HeLa, three plates (13, 52 and 71 cells) | 0.72-0.81 | 0.92-0.95 | 1 |
| ProteoBench HYE | 0.39-0.41 | 0.82 | 2 |
| 60-min A549/K562, timsTOF Pro | 0.31-0.32 | 0.79-0.81 | 2 |
| E. coli entrapment, 15-min Ultra 2 | 0.35 | 0.79 | 2 |
| 50 ng HYE, 5-min Ultra 2 | 0.24 | 0.73-0.74 | 2 |
| synthetic HLA-I pool, 90-min Ultra (379 M-precursor library) | 0.15-0.16 | 0.73 | 2 |
| HLA-I of A375, timsTOF SCP | 0.40 | 0.83 | 2 |
| HLA-I of HeLa with and without Listeria, timsTOF SCP (309 M-precursor library) | 0.55-0.64 | 0.83-0.88 | 2, by the library |

The intensity share separates the two groups more widely than the share of centroids, the MS2
centroids per spectrum or the summed intensity per spectrum; the last two overlap between the
250 pg Ultra runs and the HLA-I pool. The threshold sits closer to the bulk side because the
two errors do not cost the same: 2 on a low-input run lost 18-74% of the precursors per run
(section 11, "Low input"), 1 on a bulk run costs memory and wall. The single-cell plates resolve
to 1, so `"auto"` does not address their memory.

Measured against 1 everywhere (the 0.16.0 release candidates), fleet, precursors per run at
`run_psm_q` 1%: the sets that resolve to 1 (200 pg, 1 ng, 250 pg, 13 single cells) are the same
search, byte for byte where the two arms ran on the same CPU model. On the sets that resolve to 2:
means of three NN seeds, ProteoBench HYE 98,462 against 95,167 (-3.3%, process-tree peak 78
against 52 GB), 50 ng Ultra 2 45,597 against 44,936 (-1.4%, 238 against 187 GB), E. coli
entrapment 16,303 against 16,335 real precursors at an FDP of 0.39-0.41% against 0.37-0.40%.
Open: the HLA-I sets end to end, and a second entrapment acquisition.

### Artifacts and provenance

The spectra and isolation-window artifacts of a diaPASEF run are v2 (`artifact::spectra_ms1`,
`spectra_ms2` and `isolation_windows` selectors in `schema.rs`); an mzML run keeps v1 and its
exact bytes.

| artifact | v2 adds |
|---|---|
| `spectra_ms1` | `im`: per-peak 1/K0 list, parallel to `mz` |
| `spectra_ms2` | `window_im_lower`, `window_im_upper` (nullable f32, the slot's 1/K0 bounds); `im` per-peak list |
| `isolation_windows` | `im_lower`, `im_upper`: one row per slot, so slots that share an m/z range are separate rows. Provenance only; no stage reads them. |

The spectra reports of a diaPASEF run add `params.reader = "timsrust"` and the seven
`convert.tdf_*` settings; `params.instrument` is the `GlobalMetadata.InstrumentName` of
`analysis.tdf`, with no PSI-MS accession. An mzML report has no `reader` field, and an absent
field reads as mzML. `run` records the version each artifact was written with, and a later pass
over existing spectra reads it back from the reports.

`mumdia peak-census --mzml <run>.d` counts peaks per MS2 spectrum after the native centroiding,
uncapped, which is what `convert` writes; the census JSON then carries `"reader": "timsrust"`, and
`--max-spectra` counts frames.

The manifest hashes a `.d` input as one value over the files directly inside it (name and blake3
of each, in name order).

## 3. Window identity

Several stages group scans by isolation window: extraction's per-window scan groups, its
zero-filled chromatogram grid, the seed search's window groups, and convert's window ids. Each
keys the group on `IsolationWindow::key()`: the bits of the m/z bounds and of the 1/K0 bounds,
with an absent 1/K0 bound sorting last. A key on the m/z pair alone would merge the scans of two
slots that share an m/z range into one chromatogram cadence. On 3D data the key orders exactly as
the m/z pair did, so 3D output is unchanged.

The chromatogram grid (`extract.emit_window_grid`) is an ordered map on the key, ascending by
lower then upper m/z, so slots that share an m/z range keep a fixed order. Its coverage test is
on m/z only: every slot whose m/z range holds a precursor contributes its scan times to that
precursor's grid, whatever its 1/K0 range. That is exact while the slots of a scheme have
disjoint m/z ranges, as in both benchmark schemes. A scheme that tiles one m/z range over
several 1/K0 slots gains the scan times of slots that cannot hold the candidate: a timsTOF SCP
HLA-I method that acquires every 25-m/z range twice, in two 1/K0 slots of different frames, is
one, and on it a precursor that only one slot isolates is absent at every other grid
point and never reaches `fixed_scan_window` consecutive scans.

`extract.grid_slots` puts the slots' 1/K0 bounds in the coverage test: `im_window` keeps the
covering slots whose 1/K0 range overlaps the candidate's 1/K0 window, `im_point` those that
contain its calibrated 1/K0, and both keep the nearest slots when none does; `all` is the test on
m/z alone. The default, `auto`, decides per run from the isolation windows: `im_point` when at
least half of the m/z range they cover lies in two or more of them, `all` otherwise. The public
methods measured lie far from that threshold, at 1.0 with two slots per m/z range and at most 0.06 with
one, so a one-slot method keeps the grid it had. The key is inert on 3D data and for a candidate
without a 1/K0 window, and extract's report carries `grid_slots` when matched slots were used.

Measured on two public two-slot timsTOF acquisitions, four runs each, one seed, `all` against
`im_point`, precursors per run at `run_psm_q` 1%: human cell lines 72,788 -> 118,316, mouse and
yeast 53,947 -> 87,848, at a decoy fraction of 1.00% in every arm and the same wall time and
memory. With `all`, 28-34% of the precursors the first pass accepted were not scored in the
second pass; with `im_point`, 2-3%. The human runs searched against a human, yeast and E. coli
library gave 282,508 -> 461,318 human precursors over the four runs at a combined entrapment FDP
of 0.99% -> 0.90%. Owed: more seeds, and entrapment on a second two-slot acquisition.

Isolation-window groups (`groups.rs`, `run_groups.rs`) keep their costs on the m/z pair, because
bands are cut in m/z.

Refused on diaPASEF input until they carry the 1/K0 slots, each with a message naming the setting
to change:

- grouped runs (`groups.window_groups > 1`): the window list, the seed pool, the per-band
  calibration and chromatogram schema all key on m/z only. They come back together with a
  measured grouped diaPASEF run;
- the prescreen (`prescreen.enabled`, `tag_prefilter`, `score_before_prediction`): its window
  groups are keyed on the m/z pair.

The experiment second pass (`mbr.strategy = second_pass`, the default of `run-experiment`) was
refused here until it had a 1/K0 window for the precursors it searches again; section 7 adds it
and lifts the refusal.

Shadow demotion (`rescore.shadow_min_shared`) keys on m/z isolation windows; on diaPASEF it may
demote a precursor that shares fragment m/z with a co-isolated ion in another mobility band. Its
1/K0 term (`rescore.shadow_im_tolerance`, default 0.03 since 0.17.0; 0 disables) is described in section 5.

## 4. Library and calibration 1/K0

Library 1/K0. A precursor library carries `predicted_im` (nullable Float64, 1/K0 in V s cm^-2,
`fragment_library_precursors` v2) only when it has an ion-mobility source: predict-frag with
`predict_frag.im_predictor = im2deep` (or `auto` with an IM2Deep interpreter), or an imported
library with at least one finite positive `IM`/`IonMobility`. Otherwise the table is v1, byte
for byte. IM2Deep (>= 2.0.0, `scripts/im2deep_worker.py`) predicts one single-conformer CCS per
(peptidoform, charge), converted to 1/K0 at the precursor m/z with IM2Deep's Mason-Schamp
constants (`mumdia_core::constants::im_to_ccs` inverts it). A candidate without a prediction is
dropped with its pair under the 2% ceiling. A decoy's 1/K0 follows its iRT: script-built decoys
copy the target's value, native FASTA decoys get their own prediction. Re-predicting an imported library's 1/K0 is deferred (IM D3 H1: +2.3%,
three seeds, one acquisition, no entrapment).

`im_predictor = auto` resolves per run on the predicate of section 1: it is `im2deep` only when
the run's input carries 1/K0 (`instrument::input_has_im`, decided before conversion) and an
IM2Deep interpreter resolves (`PredictFragConfig::im_predictor_for`). A 3D run, and a standalone
`predict-frag`, which has no run, predict no 1/K0 under `auto`, with a log line; an explicit
`im2deep` is a hard requirement everywhere. The library cache keys the resolved choice. The
desktop application points `MUMDIA_PYTHON_IM2DEEP` at its primary environment, where IM2Deep is
installed.

Seed 1/K0. When the searched spectra carry per-peak 1/K0, the seed writes `observed_im` and
`seed_psms` v2 (docs/07 step 6): for each confident target, the intensity-weighted median 1/K0
of its matched fragment peaks at its best scan, each peak being the calibrant's own nearest peak
(`spectra::nearest_peak`) and counted only within `fragment_tol_ppm`. Under the default
`rt_im_train.im_window_sizing = seed_decoy_corrected` every other PSM up to a seed q of 0.1,
targets and decoys, carries one too, for the window sizing below. A 3D seed is v1, byte for
byte, and its calibrants are unchanged. The seed is ungated in 1/K0: it runs before any
calibration exists. `search_seed.count_fragments_once` (default false, `matcher = fragindex`
only) counts each predicted fragment once per spectrum at its most intense peak, so the mobility
pieces of one fragment ion at one m/z do not count as several matched fragments; it is
benchmark-gated together with the reader's valley fractions (section 14, arm T13).

Calibration 1/K0. rt-im-train fits, on the same confident targets, a per-charge linear map of
the library's CCS onto the observed CCS, and sizes the half-window `w_im` on held-out anchors
(30% of the base peptides, `IM_HOLDOUT_FRAC`) at `p_im` times `im_window_multiplier`, floored at
`im_window_min` (docs/08 section 7). By default since 2026-10-22 (`im_window_sizing =
seed_decoy_corrected`, `im_window_multiplier` 1.3, was 1.0) it then widens that window to the
`p_im` percentile of the true hits' residuals among every seed PSM up to a seed q of 0.1,
decoy-corrected, times the multiplier. The anchors and the calibration do not change. The
choice was made for a synthetic HLA-I pool, where the exact pool sequences found rose from 499
to 663 at 1.0x and 708 at 1.3x (one seed). Against the previous window, x1.3 measured +0.6% peptides on
E. coli, +3.0% real peptides on its entrapment library at an FDP of 0.39-0.43% (against
0.34-0.39%), -0.25% per run on six 5 min HYE runs and -1.0% per run on ProteoBench HYE (one
seed); the table is in docs/08 section 7. `anchors` with 1.0 restores the previous window.
rt-im-train fills the existing `im_pred_cal`, `im_lo` and `im_hi` columns of `run_windows`
(still v1) and writes the `im_*` block and `w_im_sizing` of `cal.json`, both only on a run
whose seed carries `observed_im`. Extraction reads the IM windows for its
1/K0 gate and its `im_pred_cal` column (section 5).

Relaxed and recalibrated anchors (0.16.0, both default on, measurement pending). The seed's q
is `(decoys + 1) / targets`, so one extra high-scoring decoy can leave a hard run with no
target at the seed's cut: on an HLA-I run with a 379 M-precursor library the targets at seed
q 1% went from 203 to 0 for one decoy, with 204 at 2%. The RT anchors relax through
`anchor_q_ladder`; under `rt_im_train.relax_im_mass_anchors` the IM anchors and the seed's
fragment mass calibrants now follow that relaxed cut instead of staying at
`search_seed.fdr_seed`, where that run had kept no 1/K0 window and an uncalibrated 0 ppm,
20 ppm mass calibration (docs/08 section 4j). On a run that took the bootstrap pass,
`rt_im_train.bootstrap_im_mass_anchors` (opt-in) refits the final pass's ion-mobility calibration and
window, and the fragment mass calibration extract and retrace use, on the bootstrap search's
PSMs at 1% (`rt_bootstrap/recal_psms.parquet` with its `masscal.json`; observed 1/K0 = the
extraction's `apex_im`), with the 1/K0 window floored at the bootstrap pass's own (docs/08
section 4k). The per-run RT LOESS keeps the seed anchors. A seed that reaches its cut, and a
run that takes no bootstrap pass, keep the seed's calibrations; without 1/K0 both keys do
nothing.

## 5. Extraction and features

Everything in this section applies only when the spectra carry per-peak 1/K0. A 3D run writes
the artifacts, reports and manifest entries it wrote before, and every new key is omitted from
the canonical configuration at its default, so 3D config hashes do not change.

### One window type and one reader

The run's windows are one type, `rt_im_train::RtWindows`: the RT arrays plus the 1/K0 window
(`im_lo`, `im_hi`, `-inf`/`+inf` for a candidate without one) and the calibrated 1/K0
(`im_cal`), the 1/K0 fields `None` when no row has a 1/K0 window. Extract's
`read_run_windows` is the one reader of `run_windows`, and rt-im-train fills the same fields
when it hands the windows over in memory (`run`, `run-experiment` reuse, the RT bootstrap), so
the handover equals the file, 1/K0 included. Every window test of extract is
`RtWindows::admits(c, rt, im)`, which with no 1/K0 to test is the RT test it replaced
(docs/09 section 8).

### The 1/K0 gate

`extract.im_gate = off | fragments | auto`, default `off`. Under `fragments` a fragment peak
outside the candidate's 1/K0 window is not matched to it; `auto` is `fragments` when the spectra
and the windows carry 1/K0. The MS1 reads are not gated (the IM branch's `fragments_ms1`
variant measured -0.6%, within noise, and is not ported); `claim_cues.ms1_support` and
`ms1_rescue` stay ungated on 4D data. Evidence: +5.7% on E. coli (P4, three seeds), the
isolated gate effect on that acquisition only, and entrapment only for the whole P6
configuration. The optimum follows the `w_im` calibration: a window multiplier of 0.5 lost
11%. The default moves to `auto` only with a paired gate-on/gate-off entrapment arm (T12) and
HYE diaPASEF seeds. The extraction gate (`gate_min_score` under `window_mean`) was never measured
on sparse diaPASEF input; arm T4 sweeps it with the 1/K0 gate on.

### Evidence and chromatograms

`psms_extracted` is v4 on a 4D run (`artifact::psms_extracted(has_im)`): `apex_im` (the
intensity-weighted median 1/K0 of the matched fragment peaks in the apex scan, the seed's
`observed_im` rule), `apex_im_mad`, `ms1_apex_im` (the MS1 precursor peak nearest `apex_im`,
not the most intense, read at the learned MS1 offset; not gated) and `im_pred_cal`. Under the
1/K0 gate each fragment takes its nearest peak among those inside the candidate's window, so
an interferent nearer in m/z in another mobility band no longer drops the fragment from
`apex_im` and `apex_im_mad` (`spectra::nearest_peak_where`). Each row
carries the values of its own apex, a promoted alternative peak included. The MS1 mass
calibration takes, on 4D data, the in-tolerance peak nearest the seed's `observed_im` instead
of the most intense one (`ms1cal::estimate`), by the same `spectra::ms1_peak_near` rule.

Chromatograms carry the per-point 1/K0 only while a consumer is on (the feature family below;
retrace, section 6): version 3 is version 1 plus `im`, version 4 is version 2 plus
`im_trimmed`, the IM branch's numbering, so `extract.chromatogram_schema = 1` keeps working. The
list adds about 38% to the table. Every recording site reads the version back from the table
(`chromatograms::recorded_schema`). The 4D chromatogram writer encodes whole row groups as jobs
on the codec pool while the next one fills (`with_row_groups_in_flight`, bounded by the pool and
off at `--threads 1`; docs/03 "Parallel column codec"); a 3D table is written as before. The
extract reports of a 4D run carry `params.reader = "timsrust"` and the resolved `im_gate`, so a
stage reading only these artifacts resolves the TIMS predicate from them.

The chromatogram grid's coverage test stays on m/z (section 3).

### The ion-mobility feature family

`features.im_features = off | on | auto`, default `off`; `auto` is `on` when the spectra carry
1/K0. `run` resolves it once from the input routing and `run-experiment` once for the whole
experiment (any run with 1/K0), before the configuration is hashed
(`Config::resolve_im_features`), and every stage sees `on` or `off`: the schema id the manifest
records, the chromatograms extract writes, the features stage and the rescore projection read
one list. A standalone `mumdia features` resolves `auto` from the chromatograms report. The
family is `extended`-only, appended after `window` and `rt_window` and before the six
psms-derived columns, so its column position differs from the IM branch, which appended it after
those columns for every set. Nine names (docs/10, `ion_mobility`): the apex 1/K0 error against
the prediction, the fragment 1/K0 dispersion, the MS1 precursor's 1/K0 agreement, and three
over the elution peak from the per-point 1/K0. A run without 1/K0 gets constant zero columns.
The compact rescore preset has none of them. A pool that mixes runs with and without the
family fails the rescore schema check, whose message names the family. Evidence: +1.8% on
E. coli (P5, three seeds), entrapment only with the block on, one unpaired HYE seed; the default
moves to `auto` with arm T12 and seeds on a second acquisition. The IM branch's 1/K0 peak-shape
block (P7, `im_shape_features`: -0.9%, re-test -0.1%) is not ported. `imc_ref_w`, the retrace
apex co-elution in 1/K0, was the family's tenth feature under `retrace.apex_features`
(removed in 0.15.0, section 6). An open question is a pooled
`|im_error| / w_im` feature, by analogy with `rtw_*`: the IM branch dropped it as constant
within one run, but `run-experiment` pools runs by default.

Memory: on a 4D run with the family on, the per-point 1/K0 roughly doubles the resident trace
memory of a features chunk (to be recorded under G5).

### Fragment tolerance

`search_seed.frag_tol_mad_k` (default 0): the learned fragment tolerance as
`mad_k x 1.4826 x MAD` instead of `1.5 x p95`, floored at `frag_tol_floor_ppm`; under
`two_pass_mass_cal` its second pass refits the offset only (docs/07). At 0 it is bit-identical.
Every IM number for it is single-pass: +5.7% over the p95 arm on E. coli (three seeds), HYE not
isolated. Arm T3 decides between the estimators on E. coli and HYE diaPASEF and on the 3D
benchmarks; if one ties or wins everywhere, the other is retired. Sizing the tolerance from
accepted identifications was measured negative (variant C, 7.99 ppm: -2.7%; a fixed 8 ppm:
-3.7%).

### Shadow demotion 1/K0 term

`rescore.shadow_im_tolerance` (default 0.03 since 0.17.0; 0 disables): two rows count as sharing fragments only when
their apex 1/K0 lie within the tolerance. The apex 1/K0 is joined from each run's
`psms_extracted` on `(candidate_id, selected_peak_rank)` through one ordered-map helper
(`extract::apex_im_by_peak`, which the second pass's consensus 1/K0 is meant to reuse). A row
without an apex 1/K0, every row of a 3D run, and a rescore given no `psms_extracted`
(`--psms-extracted` for a standalone `mumdia rescore`) keep the m/z-and-RT test, so with the
term off (and on every 3D run) the demotion is bit-identical. Arm T6 compares the demotion off,
on without the term, and on with it. Both the engine default (since 0.17.0) and the recipe set 0.03, twice
`retrace.im_half_width`: two candidates whose apex 1/K0 differ by more than that have raw
summation bands that do not overlap, so a fragment m/z they share is not one signal read
twice. That value is a derivation, not a measurement; T6 with entrapment is still owed, and
without the term the demotion on diaPASEF demotes rows for sharing fragments they cannot
share. The second-pass rescore reads each run's second-pass `psms_extracted`, whose
candidate ids are the empirical library's (section 7).

## 6. Retrace

An extract trace point on a diaPASEF run is the intensity of one convert centroid, and the
centroiding loses weak signal. Retrace rebuilds the traces from the raw TIMS events of the
`.d`, after extract and before features, and can choose the apex again, jointly in retention
time and 1/K0, on the same events. docs/09 section 9 describes the stage; this section gives
its place in the diaPASEF work and its measurements.

### What it does

- Every fragment trace point becomes the sum of the raw events in the grid point's frame, in
  the quad slots whose isolation window holds the precursor, within the learned fragment
  tolerance of the calibrated fragment m/z and inside `apex_im +/- retrace.im_half_width`
  (0.015). The MS1 isotope traces are rebuilt the same way from the MS1 frames extract
  samples (`ms1_neighbours`, `extract.ms1_scan_halfwidth`), within `extract.prec_tol_ppm` of
  the MS1 row's m/z, which already carries the learned MS1 offset.
- `retrace.repick` (default off) chooses, among extract's apex and the
  `extract.retain_top_peaks` sidecar peaks, the peak whose best 1/K0 band agrees best with
  the library, and moves `apex_rt` and `apex_im` there before the traces are rebuilt.
- `psms_extracted` is patched once, in place (v4 kept): the re-picked apex, the apex scalars
  read from the rebuilt traces, `ms1_isom1` summed at the apex in the band the `ms1_mono`
  point reads, and for a re-picked candidate `apex_im_mad` and `ms1_apex_im` read again at
  the new apex.
- A fragment row extract left without a trace is summed on the grid its candidate's other
  rows share and keeps the trace when the raw events have signal inside the RT window. On
  bulk runs `convert.tdf_min_points = "auto"` resolves to 2, which drops the single-ion
  centroids such a fragment consists of, so extract never saw it.
- `frag_obs_mz` of a rebuilt fragment row is the m/z of its raw events around the apex.

Keys: `retrace.enabled` (false), `retrace.repick` (false), `retrace.im_half_width` (0.015,
fragments and MS1), and `retrace.ms1` (true), all omitted
from the canonical configuration at their defaults. `Config::validate` refuses `repick`
without `extract.retain_top_peaks >= 2`, with `extract.apex_refine_intensity`, and
`repick` without `enabled`; and `enabled` with `groups.window_groups > 1` or with
`extract.promote_top_peaks > 1`. A run whose spectra were not read natively from a `.d`
is refused when the chain reaches retrace, with the reason.

### How it differs from the IM branch

- It reads and writes the v2 chromatogram layout through `crate::chromatograms` and records
  the version through `chromatograms(layout, has_im)`; the IM branch forced
  `chromatogram_schema = 1` under retrace. The rows are read by the table's actual row
  groups, and the writer is the chromatogram writer with whole row groups encoded on the
  codec pool (`with_row_groups_in_flight`); `ParallelTableWriter` is not ported. Retrace's
  bytes therefore differ from the IM branch's through encoding only, and a comparison with an
  IM-branch retrace artifact is a content comparison.
- One `psms_extracted` patch replaces the IM branch's `psms_extracted.repick.parquet` and
  `<chromatograms>.apex.parquet`; the apex scalars are refreshed whenever retrace rewrites
  traces, with no key, and `features.retrace_apex` became `retrace.apex_features`.
  `ms1_isom1` has no trace to rebuild from; since 2026-12 it is summed once at the apex in
  the `ms1_mono` point's frames and 1/K0 band (docs/09 section 9), where it used to stay
  extract's IM-blind value beside a single-band `ms1_mono`.
- Retrace runs inside the extract-to-compete core. The RT bootstrap pass does not retrace;
  `run`, `run-experiment` and the second pass do. The centroid table is deleted after
  retrace succeeds, through the helper that also deletes a grouped run's band tables; there
  is no `MUMDIA_KEEP_INTERMEDIATE`.
- The mass calibration is read through the one reader of `masscal.json`
  (`masscal::read_mass_cal`), and the MS1 frames through the selection extract's MS1 read
  uses. A half-width of 0 there is the IM branch's nearest-frame rule; the default of 1 takes
  the largest sum over the nearest frame and its two neighbours.
- A fragment grid point whose raw sum is empty gets the 1/K0 `+0.0` (the IM branch kept the
  centroid value), so the trace keeps the invariant both chromatogram layouts rely on. The
  1/K0 at a zero-intensity point is read by no feature.
- `min_events` (a no-op at its default of 1) and `ms1_im_half_width` are not ported.
- `imc_ref_w` goes through the one leave-one-out reference-correlation kernel
  (`stats::loo_ref_corr`), which the co-elution and interference families now share; the 3D
  feature values are bit-identical (`the_loo_kernel_is_bit_identical_to_the_copies_it_replaced`).
- The chromatogram readers beyond the first are leased from a process-wide pool
  (`sched::DecoderLease`, the features stage's lease, lifted to the crate) instead of a fixed
  eight.

### Measured on the IM branch

All counts are stripped peptides at `peptide_q_value` 1% with `nn_torch`, on the base the IM
branch had at the time (the L1d configuration with its RT refit); the integrated pipeline is
re-measured under gates G1 to G5 and arms T3b and T10 (section 14).

| arm | E. coli peptides (seeds 0 / 1 / 2, mean) | entrapment | HYE diaPASEF, six runs, seed 0 |
|---|---|---|---|
| retrace off | 12,927 / 12,950 / 12,874 (12,917) | | 77,734 peptides |
| `retrace.enabled` | 13,619 / 13,679 / 13,735 (13,678, +5.9%) | real peptides at the prototype's level, FDP 0.40-0.44% | 89,424 peptides (+15.0%); ProteoBench ions 69,856 -> 77,627, median abs epsilon 0.185 -> 0.171, CV 0.118 -> 0.108 |
| + `retrace.repick` | 14,869 / 14,911 / 14,953 (14,911, +7.4%) | 13,975 real peptides (+5.4% over the control's 13,258) at an FDP of 0.37-0.47% | 100,790 peptides (+8.4% over the same pipeline without the re-pick); ProteoBench ions +15.2% |

Decoy fraction 0.99% in every E. coli arm. Precursors on E. coli rose from 15,679 to 16,737
with retrace and to 18,544 with the re-pick.

Levers measured on the retrace base:

- The apex scalars refreshed from the raw traces alone: +0.6%. Main refreshes them with every
  retrace, so a table never holds raw traces beside centroid scalars.
- `imc_ref_w` alone: +1.3%, both together +1.8% (13,920); entrapment for both +2.2% real
  peptides at an FDP of 0.43-0.51% against 0.40-0.44%. The added peptides carried about 2.7%
  FDP, so `retrace.apex_features` was removed in 0.15.0.
- The raw MS1 band: +1.6% (three seeds, entrapment-clean) at 20 ppm and the nearest frame.
  `retrace.ms1` stays a switch until an engine ablation confirms it (arm T10, which also
  compares `ms1_scan_halfwidth` 0 with 1 and 3 ppm with the diaPASEF value).
- Narrowing the summation tolerance to 7 or 5 ppm lost 1.0% or 2.3%; retrace sums within the
  learned tolerance. A band half-width from 0.012 to 0.020 was flat. Event floors of 2 or 3
  lost identifications.
- An RT prior on the re-pick (sigma = the RT-window half-width) moved 3,064 candidates of one
  HYE run onto the reference peak, but identifications stayed within seed noise: E. coli
  +0.25%, entrapment -0.6% real peptides at an FDP of 0.41-0.42%, HYE target rows +0.5%. Not
  kept. `MUMDIA_REPICK_DUMP` writes every scored peak, which is what this counterfactual was
  computed from.
- K = 3 or 8 sidecar peaks instead of 5, and aligning the seed rows to the chosen apex, were
  within noise.

### Cost

Retrace holds every frame inside the candidates' RT windows: 21 GB on the E. coli file and
36-39 GB per HYE diaPASEF run, on top of extract's own peak, which is why it stays a stage
after extract rather than folding into it. On the IM branch it took 12 s on E. coli and 160 s
per HYE run (7.4e9 trace points) before the TOF bucket table, with the re-pick 15 s and
6-7.5 min. Profiles showed 70-80% of the busy time in the whole-frame binary search for the
first event of each TOF window; the per-frame bucket table (`TofFrame::first_at`) took one
HYE retrace call from 2:37 to 1:44 at 0.9 GB more memory. The integrated stage is re-measured
under G5 (one retrace and three concurrent ones), because the v2 layout, the codec-pool
writer and the leased readers all change its wall time.

## 7. Retention-time guards and match-between-runs

### Retention time from identifications

`rt_bootstrap` (`rt_im_train.multihead_anchors`, docs/08 section 4f) is the one mechanism that
refits retention time on identifications. The IM branch's `rt_im_train.refit` (a full first
pass, a pooled rescore, a cross-fitted 80-head refit, a LOESS and 1/K0 recentre, and a second
extraction per run) is not ported: cross-fitting measured equal to in-sample fitting (12,916
against 12,871), and its gain cannot be split onto the bootstrap's design without an arm on
TIMS data (arm T1 below).

What the refit taught is kept as two guards (docs/08 section 4g). With many anchors the
multi-head calibration returned absurd iRTs for about 2% of library rows (up to 3.8e5 s) and an
erratic ridge alpha; on HYE diaPASEF the first pass accepted 63-64k target PSMs per run, well
past the 29,419 anchors at which the spline failed, so both guards are preconditions of
`multihead_anchors = search` on TIMS data.

- **1/K0 class offsets** (`rt_im_train.im_class_offset`, default on since 0.18.0): per charge and
  C-terminal residue class (K/R or other), the calibrated 1/K0 takes the decoy-corrected median
  residual the class shows among the seed PSMs, for classes the per-charge line misses by more
  than the window (singly charged peptides with a C-terminal K or R in a non-specific search).
  Neutral on two tryptic sets, where no class the search rests on takes an offset; not measured
  on a public non-specific search (docs/08 section 7b). `false` restores the per-charge line.
- **Anchor x-domain filter** (`rt_im_train.anchor_x_filter`, default on since 0.17.0): the anchors outside
  `[Q1 - 3 IQR, Q3 + 3 IQR]` of their predicted iRT are dropped before any fit, so a few absurd
  anchors no longer stretch the LOESS grid. It replaces the IM branch's `robust_calibration`,
  whose p0.5 / p99.5 x fences break down at 0.5% contamination per side; the branch's y-outlier
  cut is not ported. On one HYE diaPASEF run the IM filter took the global slope from 0.03-0.13
  to about 1.00 and the in-sample residual to 3.7-4.0 s, removing 362-489 anchors. It becomes
  always on only if it removes 0 anchors on the 3D benchmark anchors (G0). The recipe sets it
  (2026-12): `auto` chooses `search` on every run with 1/K0, and the recipe had left that
  precondition off.
- **Multi-head output-range guard** (`deeplc_finetune.py`, no key): calibrated iRTs more than
  one anchor RT span beyond the anchors are clamped before the library is written, on every
  prediction path, with the count, fraction and ridge alpha in the library's `summary.json`. It
  is a no-op when nothing is out of range, which is expected on 3D data (to be verified under
  G0 on Astral and AIF).

No anchor cap is added (`--max-ref` takes the first rows in m/z order, and a cap did not
prevent the failure).

Arm **T2**, `multihead_anchors = search` against the anchor-count `auto` on TIMS after both
guards, is measured (2026-10-14, section 11, "ProteoBench HYE diaPASEF"): +5.7% peptides on the
six 60 min HYE runs (11,144 seed anchors, one seed) and +0.6% on the E. coli run (4,639, three
seeds) at an entrapment FDP of 0.39-0.46% against 0.42-0.51%. `auto` therefore chooses `search`
on every run whose spectra carry 1/K0 (docs/08 section 4f, "the 1/K0 rule"). The IM branch's
per-run refit still leads by 2.0% peptides on the HYE runs (100,392 against 98,373, same library
and raw files); `experiment.rt_library_scope = per_run` and a 1/K0 recentre are the next arms.
Planned: **T1**, the RT
recentre increment, the bootstrap with and without a second LOESS on the search anchors, three
seeds, E. coli entrapment and quantification ions. A recentre that gains becomes one default-off
sub-option of `rt_bootstrap`, not a refit path, and widths are never sized from the refit (IM
arm A1, refit widths: -4.0%). Runs without a DeepLC interpreter get no bootstrap, so they would
not get a recentre either.

### Match-between-runs: the second pass on 4D data

Main's second pass (docs/12, "Second pass") is the one mechanism; the IM branch's
`mbr.second_pass` keys, `scripts/mbr_second_pass.py`, its separate decoys and its re-extraction
tier are not ported (its arms B to D showed that the split library and report cut and the new
decoys add nothing worth a second mechanism: eq -0.004 at 300 fewer ions, and -0.003 at about
750 fewer ions). Main's second pass gains three things on data with 1/K0, each a no-op on 3D
data:

- **Consensus 1/K0.** The median of the runs' re-picked apex 1/K0 among the confident apexes,
  joined from each run's `psms_extracted` on `(candidate_id, selected_peak_rank)` through the
  ordered-map join the shadow term uses (`extract::apex_im_where`), each run moved onto the
  retention-time reference by its median offset over at least `MIN_SHARED` shared precursors
  (IM measured offsets of -0.002 to +0.0002). Fallbacks: the winning row's apex 1/K0, then the
  library's `predicted_im`. One override per library row carries the retention time and the
  1/K0 (`sub_library::LibOverride`), and `plan_rows` gives it to both members of each pair, so
  the decoy shares its target's values (section 4 rule). Offsets and counts go to
  `empirical_library.json` (`im`).
- **1/K0 window floor.** With an observed consensus the second-pass `w_im` falls to about
  0.008-0.010, and the IM branch lost 8% of the reproducible rows to the 1/K0 gate (37,326
  first-pass accepted library rows not reproduced, 33,755 not extracted; 99,711 ions against
  105,801 with a 0.04 floor). The cause is the gate's unit: `w_im` is sized from the
  residual of a median over a precursor's fragments, and the gate tests each fragment
  centroid, which scatters over its ion's mobility peak. Since 2026-12 the fitted width is
  widened by that scatter in quadrature, `hypot(w_im, 0.021)`, and capped at the run's
  first-pass `w_im` (`rt_im_train::fragment_width_w_im`; about 0.023 at an alignment width
  of 0.009); `cal.json` records the rule, the fitted width and its source. It has no key.
  The 0.021 rests on first-pass arms (a window of `apex_im +/- 0.020` lost nothing and
  `+/- 0.012` lost 1.4%, section 12; the raw band is flat from 0.012 to 0.020, section 6),
  not on a second-pass measurement. Through 0.16.0 the floor was the first-pass `w_im`
  itself, measured at 0.033-0.034 (section 11); the decoy-corrected sizing and the 1.3
  multiplier (section 4) have since taken first-pass windows to 0.05-0.07 on low-input
  runs, where that floor left the second pass little 1/K0 specificity. **Open:** the
  multi-run entrapment (G2) and arm T9 on the new rule; a second-pass binary from before
  the change is the control, because there is no key.
- **Quantification trace pad.** Extract and retrace record traces `(fixed integration
  half-width + baseline flanks) x cycle time` beyond the narrow second-pass RT window (IM's
  held-out p99 of the consensus residual: +/-7.6-8.8 s, against about +/-15 s that a 4-scan
  half-width plus flanks needs at 0.97 s per scan), while the apex, the gate and every feature
  stay inside it. It replaces the IM branch's separate quantification traces. The second
  pass now pads 3D runs the same way (docs/12, "Second pass").

Retrace runs in the second pass (the chain hook of section 6, on there), and the second pass
reuses the first pass's run plan. Two things remain to be checked on one diaPASEF experiment:
that the second-pass chain's peak with retrace stays at or below the first pass's, and how often
quantification windows and flanks were clipped before the pad (G4).

**Diagnostics** (IM test 4): after the pooled second-pass rescore, per run the targets accepted
by each pass, the new ones and the dropped ones, and the accepted decoys per accepted target in
anchor and non-anchor runs, logged and written to `empirical_library.json` (`diagnostics`). On
the IM branch this decoy fraction was 0.77-0.79% in anchor runs against 1.84-1.89% in non-anchor
runs, about twice the nominal 1% where most new rows are; it is the open FDR point of the second
pass on TIMS data, and the multi-run entrapment (G2) is its gate.

**The library cut is the report cut.** In IM entrapment test 3, 113-114 of 125 reportable false
library entries came back in pass 2. `Config::validate` warns when `mbr.q_anchor > 0.01`.

Planned arms: **T8**, consensus 1/K0 against the calibrated library 1/K0 in the second pass,
both under the floor (G2 multi-run entrapment, G3, G4); the override's 1/K0 stays only if T8
shows a gain. **T9**, the first-pass `w_im` floor against IM's fixed 0.04, with the first-pass
`w_im` values and the 1/K0-gate losses on second-pass rows.

Main's second pass on the six 5 min HYE diaPASEF runs (section 11, seed 0): +18.7% peptides per
run at an unchanged pooled decoy fraction of 1.07%, with the decoy fraction at 0.82% in anchor
runs and 1.63% in non-anchor runs, the same pattern as on the IM branch.

## 8. Quantification

The cross-run quant levers (`quant.fragment_selection = cross_run`, `quant.baseline_source =
experiment`, `quant.fixed_scan_halfwidth_scale`) are described, with their diaPASEF
measurements, in docs/12_quant_lfq_align_mbr_report_audit.md, "Cross-run fragment selection
and background". The record below used predicted fragment selection and the interference
envelope, which are not defaults. Main's default quantification and the cross-run levers were
measured on main only on the six 5 min HYE runs (section 11), with the median-ratio metrics of
that section rather than ProteoBench.

### The quantification record, condensed

HYE diaPASEF, ProteoBench `quant_lfq_DIA_ion_diaPASEF` at `min_obs` 3, measured on the IM
branch with identifications fixed at its re-pick configuration (seed 0: 92,540 ions; seeds 1
and 2: 92,141 and 92,475). Global is the median |log2 ratio error|, eq the mean of the
per-species medians (species-equalised), CV the median of the per-condition CVs.

| step | global / eq / CV | commit |
|---|---|---|
| default quant, earlier identification base | 0.222 / 0.549 / 0.122 | `c5d41bb` |
| `fragment_selection = predicted` + `interference_envelope` | 0.182 / 0.307 / 0.114 | `c5d41bb` |
| the same on the re-pick identifications (the IM branch's shipped quant) | 0.172 / 0.358 / 0.107 | `7ac12e7` |
| fixed window of 4 scans | 0.136 / 0.230 / 0.089 | `7ac12e7` |
| + `baseline_subtract` (12 flank scans, quantile 0.25): the base of docs/12 | 0.138 / 0.217 / 0.092 | `7ac12e7` |
| + cross-run weights and experiment background (three ID sets) | 0.133-0.134 / 0.180-0.181 / 0.087 | `7ac12e7`, `1bc59a2` |
| + cross-run width, scale 2.5 (three ID sets) | 0.129-0.130 / 0.177-0.178 / 0.083 | `42ccfe2` |

The recipe (section 9) sets the measured base and the first two cross-run selectors. The
width (`quant.fixed_scan_halfwidth_scale`) is the next lever: it gained on all three ID sets
but rests on one known-ratio dataset, like the rest of the record (G4).

Match-between-runs on the IM branch, same data (its mechanisms are not ported; main's second
pass is the one mechanism, section 7):

- **Transfer** (`42ccfe2`): 98.5-99.5% of transferred values sit within 5 s of the
  reference retention time, so the transfers take the right peak, but their signal is 2.4
  log2 units fainter. Cosine and 1/K0 guards did not separate the error. Lowering
  `min_anchor_runs` to 1 added 4,752 ions and worsened eq from 0.220 to 0.229.
- **Integration at the predicted retention time with a cross-fitted null** (`3f8516c`, three
  seeds): the second anchor tier added 928 to 1,083 ions at eq +0.002 to +0.004; the
  first tier was rejected on quant (eq +0.012).
- **Re-extraction at the anchors' 1/K0 band** (`3f8516c`, three seeds): 2.7 times the
  accepted rows of the integration arm and 2,300 to 2,516 more ions; re-extraction alone gave
  the best eq of any MBR arm (100,799 ions, global 0.135, eq 0.204, seed 0), and re-extraction
  followed by the rescuable tier 102,772 ions at eq 0.216.
- **Second search on an empirical library** (`0fd81bc`, `940ee33`): with the empirical
  library's own intensities at q 0.01, 105,801 ions but eq 0.235; with predicted intensities
  and new decoys (arm D), 105,078 ions, global 0.137, eq 0.209 (seed 0), which is 2,154 to
  2,306 more ions than the transfer union at eq -0.007 to -0.008. Single-run E. coli
  entrapment of arm D: FDP 0.487-0.492% against 0.367-0.473% for pass 1. The library cut is
  the report cut: 534-536 of 656 entrapment library entries were accepted in pass 2.

MBR of any kind compresses ratios, on diaPASEF as elsewhere (docs/12). The IM branch's arm D
is the reference for main's second pass on TIMS data. On main, with the cross-run levers, the
second pass raised the 5 min HYE species-equalised error from 0.301 to 0.363 and quantified 40%
more precursors (section 11); ProteoBench on the 60 min set (G4) is still open.

## 9. How to run diaPASEF

The recipe is `configs/examples/diapasef.json`. It derives from
`configs/examples/fasta-peptdeep.json` and sets:

| section | values | why |
|---|---|---|
| `convert` | `tdf_mz_valley 0.5`, `tdf_im_valley 0.5` | valley splits of the native centroids (section 2) |
| `predict_frag` | `predictor peptdeep`, `peptdeep_model generic`, `peptdeep_instrument timsTOF`, `peptdeep_nce 35`, `top_n_fragments 12`; `im_predictor im2deep`; every interpreter `auto` | AlphaPeptDeep at timsTOF settings (no `charge2_from_precursor_charge` change: it predicts charge-2 fragments), IM2Deep 1/K0 |
| `search_seed` | `count_fragments_once true` | one count per predicted fragment and spectrum (section 4) |
| `rt_im_train` | `rt_window_multiplier 1.0`, `anchor_x_filter true` | see below; the x-domain filter is a precondition of the bootstrap search that `multihead_anchors = auto` chooses on 1/K0 data (section 7) |
| `extract` | `im_gate fragments`, `retain_top_peaks 5`; `gate_min_score 0.6` and `apex_rt_prior_s 120` as in the FASTA example | the 1/K0 gate (section 5) and the sidecar peaks the re-pick chooses among |
| `features` | `set extended`, `im_features on` | the ion-mobility family (section 5) |
| `retrace` | `enabled true`, `repick true` | section 6 |
| `rescore` | `nn_torch`, `strict true`, `shadow_im_tolerance 0.03` | the shadow demotion's 1/K0 term at twice the retrace band half-width (section 5); not yet measured (arm T6) |
| `mbr` | `strategy second_pass` | the default of `run-experiment`, written out; supported on 4D since section 7 |
| `quant` | none: the defaults since 2026-11-07 (profile-centred window, `pattern_fit`, `stable_set`, `baseline_subtract = "auto"`, which subtracts the experiment background on diaPASEF) | ProteoBench diaPASEF species-weighted \|eps\| 0.204 -> 0.182 against the previous recipe (docs/12, "Default quantification recipe"). The previous recipe was `fixed_scan_halfwidth 4`, `interference_envelope true`, `baseline_subtract true`, `fragment_selection cross_run`, `baseline_source experiment` (section 8); set those keys to keep it, which also keeps the apex window |

`rt_window_multiplier` stays at 1.0, the engine default. The 1.5 of the Orbitrap and Astral
examples (`diann-library.json`, the prescreen examples) must not be carried over: on
diaPASEF 1.5 lost 1.8% and 2.0 lost 2.9% of peptides (section 12).

Other TIMS-specific keys the recipe sets (`im_gate`, `im_features`, `retrace.*`,
`count_fragments_once`, `tdf_*_valley`) are off by default (`anchor_x_filter = true` and
`shadow_im_tolerance = 0.03` became defaults in 0.17.0); the recipe is how a diaPASEF run gets them. Check the environment first, then
search:

```text
mumdia doctor --config configs/examples/diapasef.json

mumdia run --fasta proteome.fasta --mzml run01.d \
  --out-dir out_run01 --config configs/examples/diapasef.json

mumdia run --fasta proteome.fasta --mzml run01.d --mzml run02.d --mzml run03.d \
  --out-dir out_exp --config configs/examples/diapasef.json
```

`doctor` resolves the AlphaPeptDeep, DeepLC, IM2Deep and rescore interpreters as the run will
(`MUMDIA_PYTHON_PEPTDEEP`, `MUMDIA_PYTHON_DEEPLC`, `MUMDIA_PYTHON_IM2DEEP`,
`MUMDIA_PYTHON_RESCORE`, or an activated environment) and checks the DeepLC and IM2Deep
floors. The environments are `env/mumdia-peptdeep.yml` (AlphaPeptDeep) and
`env/mumdia-deeplc.yml` (DeepLC, IM2Deep and the NN rescorer). A single `.d` searches as one
run; several are one experiment with a pooled rescore, the second pass and the cross-run
quant (a single run falls back to the per-run quant settings, with a log line). The `.d`
must be a diaPASEF acquisition that timsrust reads (section 2); any other Bruker `.d` goes
to msconvert as a 3D run, and the recipe is then refused before the search, because retrace
needs the raw events.

The recipe has no MS2PIP arm. The engine ladder of section 11 used MS2PIP `timsTOF2024`; with
a single-charge MS2PIP model set `charge2_from_precursor_charge` to 99 (docs/06).

## 10. Data model

Which artifact carries which 1/K0 column. Each 4D version is chosen by a selector in
`mumdia_core::schema::artifact` and written only when the run carries 1/K0; a 3D run writes
the 3D version and its exact bytes. docs/15 has the column definitions.

| artifact | 3D | 4D | 1/K0 content |
|---|---|---|---|
| `spectra_ms1` | v1 | v2 | `im`: per-peak 1/K0 list |
| `spectra_ms2` | v1 | v2 | `im` per-peak list; `window_im_lower`, `window_im_upper` (the slot's bounds) |
| `isolation_windows` | v1 | v2 | `im_lower`, `im_upper`, one row per slot (provenance only) |
| spectra reports | | | `params.reader = "timsrust"`, the `convert.tdf_*` settings |
| `fragment_library_precursors` | v1 | v2 when a 1/K0 source exists | `predicted_im` (nullable) |
| `seed_psms` | v1 | v2 | `observed_im` |
| `run_windows` | v1 | v1 | `im_pred_cal`, `im_lo`, `im_hi` filled |
| `cal.json` | | | `im_*` block, `w_im_sizing`; `im_window_floor` in the second pass |
| `psms_extracted` | v2 | v4 | `apex_im`, `apex_im_mad`, `ms1_apex_im`, `im_pred_cal`; retrace patches values in place |
| `chromatograms` | v1, v2 | v3 (v1 + `im`), v4 (v2 + `im_trimmed`) | per-point 1/K0, written only while a consumer is on |
| `chromatograms.centroid.parquet` | | | extract's table before retrace; deleted after retrace succeeds |
| `features` | | | the `ion_mobility` family (nine columns) |
| `fragment_quant` | v1 | v1 | v5 under the cross-run export, v6 under a pattern rule, on any acquisition (section 8) |
| `empirical_library.json` | | | `im` (consensus offsets and counts) and `diagnostics`, on experiments with 1/K0 |

`ms2_to_ms1`, `psms_competed`, `psms_scored` and the quant tables carry no 1/K0 column; the
second pass and the shadow term join `apex_im` from `psms_extracted` on
`(candidate_id, selected_peak_rank)`.

## 11. Measured results

### On main

E. coli, timsTOF Ultra 2, 15 min gradient, 50 ng, one run. FASTA library with MS2PIP
`timsTOF2024`, DeepLC 4.5.0 and IM2Deep 2.0.2; strict `nn_torch`; one seed per arm. Counts are
stripped peptides at `peptide_q_value` 1%, precursors at `precursor_q` 1% and protein groups at
`pg_q_value` 1%. The decoy fraction was 0.98% in every arm. Each row adds to the one above.

| step (PR of the series) | peptides | precursors | protein groups | wall | change |
|---|---|---|---|---|---|
| native reader, 1/K0 unused (PR 1) | 8,735 | 10,227 | 1,571 | 7:55 | |
| + valley splits 0.5 / 0.5, count-once seed, IM2Deep, 1/K0 calibration not yet used by extract (PR 2) | 10,544 | 12,478 | 1,722 | 10:54 | +20.7% |
| + `im_gate fragments`, `im_features on` (PR 3) | 11,072 | 13,032 | 1,774 | 12:40 | +5.0% |
| + `retrace.enabled` (PR 4) | 11,688 | 13,920 | 1,833 | 12:42 | +5.6% |
| + `retrace.repick`, `retain_top_peaks 5` (PR 4) | 12,624 | 15,093 | 1,899 | 12:56 | +8.0% |

The 1/K0 calibration of the PR 2 arm used 4,024 training and 1,166 held-out anchors, with a
held-out median |residual| of 0.0097 and `w_im` 0.033. The retrace arms peaked at 18.8 and
18.7 GB. `search_seed.frag_tol_mad_k 4` on the PR 3 arm gave 11,037 (-0.3%): with two-pass
mass calibration it learned 10.0 ppm against 11.7 ppm for the default estimator, and no
gain. The converted spectra (`spectra_ms1`, `spectra_ms2`, `isolation_windows`,
`ms2_to_ms1`) are identical, column for column, to the IM branch's, and conversion takes 50 s.

Single seeds: a difference under about 1% between two of these arms is not a measurement
(docs/28). The arms that are still to be run on this base are in section 14.

**The recipe.** `configs/examples/diapasef.json` (section 9: AlphaPeptDeep `generic`,
`timsTOF`, NCE 35, and the PR 2 to PR 6 keys) on the same run, three `nn_torch` seeds:

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| peptides | 14,004 | 13,934 | 13,948 |
| precursors | 17,086 | 17,046 | 16,898 |
| protein groups | 1,977 | 1,963 | 1,973 |

The decoy fraction was 0.98% in every seed, the process peak 19.9 GB, and the wall 19:40 to
23:04 with two searches sharing the host at 32 threads each. A single-seed PR 4 arm with
AlphaPeptDeep and without the recipe's extraction and RT keys gave 14,139 peptides in 9:46.

Entrapment, the same three seeds against the E. coli FASTA plus a 1:1 human entrapment
proteome (`bench/make_entrapment_fasta.py`; the built library's ratio is 0.574592, 988,128 real
against 1,719,704 entrapment target candidates): 13,293 / 13,392 / 13,331 real and 96 / 116 /
106 entrapment peptides at `peptide_q_value` 1%. The engine's estimator
(`fdr::entrapment_q`, ratio x entrapment + 1 over real) gives an FDP of 0.42 / 0.51 / 0.46%,
in the range of the IM branch's re-pick arm (0.37-0.47%). The combined upper bound,
entrapment x (1 + ratio) over all accepted peptides, is 1.13 / 1.35 / 1.24%.

**Six-run HYE diaPASEF experiment.** PXD070049, timsTOF Ultra 2, 5 min gradient, 50 ng,
conditions A and B in triplicate (expected log2 B/A: human 0, yeast -1, E. coli +2). One
`run-experiment` per arm with an imported FASTA library built once (missed cleavages 1, length
7-30, charges 2-4, MS2PIP `timsTOF2024`, DeepLC, IM2Deep; 14.7M precursors with decoys,
`library_irt = library`), the PR 4 settings of the table above, strict `nn_torch`, seed 0.
`library_irt = library` on an imported library also switches the automatic multi-head
calibration off, so these arms and the recipe arm below ran without it; the recipe itself builds
its library from FASTA with DeepLC and runs it (the E. coli recipe runs above did). On the
60 min set the omission cost 12% of the peptides (next subsection), so these numbers are a lower
bound for the recipe. Peptides per run are stripped peptides at `run_psm_q` 1%, the mean of the six runs; the
quantified precursors are `peptides.tsv` rows with a quantity in at least two runs of each
condition, and the ratios are their medians.

| arm | peptides per run | decoy fraction | precursors / protein groups (experiment) | quantified precursors | human | yeast | E. coli | species-equalised error | CV |
|---|---|---|---|---|---|---|---|---|---|
| no MBR | 27,951 | 1.07% | 36,698 / 8,345 | 22,619 | +0.121 | -0.434 | +1.419 | 0.450 | 0.061 |
| no MBR, cross-run quant | 27,951 | 1.07% | 36,698 / 8,345 | 22,618 | +0.164 | -0.633 | +1.808 | 0.301 | 0.067 |
| second pass | 33,190 (+18.7%) | 1.07% | 36,664 / 9,073 | 31,673 | +0.113 | -0.318 | +1.009 | 0.616 | 0.063 |
| second pass, cross-run quant | 33,190 | 1.07% | 36,664 / 9,073 | 31,673 | +0.171 | -0.560 | +1.657 | 0.363 | 0.076 |

Cross-run quant is `fragment_selection = cross_run`, `baseline_subtract` and
`baseline_source = experiment`. It changed no identification. On the cross-run MaxLFQ protein
groups the species-equalised error fell from 0.465 to 0.255 without the second pass (6,620
groups) and from 0.642 to 0.345 with it (8,169 groups).

The second pass built 40,017 empirical library entries, aligned all six runs (1/K0 offsets at
most 0.0014 against the reference run), took every entry's 1/K0 from the runs, and set each
run's 1/K0 window floor to its first-pass `w_im` (0.033-0.034). Per run it added 7,395-7,817
accepted rows and dropped 1,578-2,564 against the first pass. The decoy fraction was 0.82%
among rows accepted in a run that anchored the entry and 1.63% among rows accepted in the other
runs: the pooled level is unchanged, but the transferred subset carries twice the decoy rate.
Without cross-run quant the extra rows compress the ratios (E. coli +1.009 against +1.419);
with it the compression mostly goes (+1.657).

The no-MBR arm ran alone on a 128-core host at 64 threads and took 44 min; the other three ran
concurrently at 40 threads each and took 1:53 each, so wall times are not comparable between
the rows. The largest process peaked at 107 GB in every arm; the pooled rescore scored 31.2M
PSMs.

The IM branch's HYE column below is the ProteoBench HYE diaPASEF set, a different acquisition
(about a 60 min gradient), and its counts are not comparable with these.

**The recipe on the six runs.** The same data with `configs/examples/diapasef.json`: the
library rebuilt with AlphaPeptDeep (`generic`, `timsTOF`, NCE 35) on the same digest, DeepLC
and IM2Deep (1:45 for 14.7M precursors at 48 threads), and the recipe's extraction, second-pass
and quant keys; seed 0, 64 threads, alone on the host.

| | recipe | second pass, cross-run quant (PR 4 settings, table above) |
|---|---|---|
| peptides per run | 39,507 | 33,190 |
| decoy fraction | 1.12% | 1.07% |
| precursors / protein groups (experiment) | 43,518 / 9,984 | 36,664 / 9,073 |
| quantified precursors | 37,887 | 31,673 |
| human / yeast / E. coli | +0.149 / -0.612 / +1.661 | +0.171 / -0.560 / +1.657 |
| species-equalised error / CV | 0.349 / 0.080 | 0.363 / 0.076 |
| protein groups, cross-run MaxLFQ: n / species-equalised error | 9,027 / 0.335 | 8,169 / 0.345 |
| wall / peak | 39:13 / 121 GB | 1:53 (shared host) / 107 GB |

Per run the second pass added 9,119-9,879 accepted rows and dropped 1,818-2,487. The decoy
fraction was 0.84% in anchor runs and 1.56% in non-anchor runs, the same split as with the PR 4
settings.

**ProteoBench HYE diaPASEF.** The six public runs of the ProteoBench module
`quant_lfq_DIA_ion_diaPASEF` (timsTOF SCP, about 60 min, `ttSCP_diaPASEF_Condition_{A,B}`),
the module's FASTA, the AlphaPeptDeep library of the recipe (14.7M precursors with decoys,
identical row for row to the IM branch's l1d library in a sample of 18,477 precursors and
221,724 fragments), the recipe's extraction and quant keys, seed 0, 120 threads, scored offline
with ProteoBench 0.18.6 (`bench/pb_eval.py`, Custom format, k = 3); nothing uploaded. Peptides
are stripped peptides at the experiment-wide `peptide_q_value` 1%.

| arm | ions (k = 3) | global / eq / CV | E. coli log2 A/B | peptides | `w_rt` | wall / peak |
|---|---|---|---|---|---|---|
| no MBR, no multi-head calibration (`library_irt = library`) | 72,051 | 0.119 / 0.158 / 0.076 | -1.86 | 82,148 | 155 s | 1:41 / 480 GB |
| no MBR, multi-head 80 | 84,841 | 0.127 / 0.168 / 0.083 | -1.86 | 93,061 | 40-45 s | 0:48 / 258 GB |
| no MBR, multi-head 80, search anchors | 90,363 | 0.130 / 0.175 / 0.085 | -1.86 | 98,373 | 24-27 s | 1:03 / 199 GB |
| second pass, multi-head 80, search anchors | 103,185 | 0.139 / 0.208 / 0.092 | -1.78 | 97,979 | 25-33 s | 1:03 / 196 GB |
| IM branch binary and configuration, no MBR | 94,099 | 0.131 / 0.178 / 0.084 | -1.84 | 100,392 | 27.6 s | 1:15 / 172 GB |

Global is the median |log2 ratio error|, eq the mean of the per-species medians, CV the median
per-condition CV. The IM branch arm reproduces its own server G result (92,540 ions, 100,790
peptides) on these raw files with this library, so the remaining gap is in the engine path: its
per-run RT refit with a 1/K0 recentre (arm T1, sections 7 and 14). The wide RT windows without a multi-head
calibration are also why that arm needed 120-136 GB per run in extract. The second pass added
14.2% ions; its decoy fraction was 0.87% in anchor runs and 1.70% in non-anchor runs, and the
ions it adds carry most of the ratio compression (E. coli log2 -0.86 for ions accepted in one
first-pass run, -1.87 for ions accepted in all six).


### On the IM branch

The prototype ladder of the IM branch (PR #140). Same E. coli run, three `nn_torch` seeds
unless marked, decoy fraction 0.98-0.99% in every arm. Each row was measured on the base the
branch had at the time: the extraction gate `apex_pearson` at 0.2 (gate 0 from P6c on),
single-pass mass calibration, and none of the defaults main gained since (among them the
`window_mean` gate, two-pass mass calibration, `rt_bootstrap` and the second pass).
The HYE column is the six-run HYE diaPASEF experiment, pooled, seed 0, no entrapment.
Entrapment is E. coli plus a 1:1 human entrapment proteome (section 14), FDP at the peptide
level.

| step | commit | peptides (mean) | change | entrapment | HYE peptides |
|---|---|---|---|---|---|
| P0: msconvert route (one seed) | `7f9aa3f` | 7,662 | | | no result: 0 seed anchors, then out of memory |
| P1: native reader, 1/K0 unused (one seed) | `29575e1`, `76d57b6` | 7,231 | -5.6%, 5.2x faster (45:30 to 8:45) | | |
| P2: IM2Deep and 1/K0 calibration, unused | `c5d41bb` | identical to P1 | | | |
| P4: + fragment 1/K0 gate | `c5d41bb` | 7,615 | +5.7% | | |
| P5: + ion-mobility features | `c5d41bb` | 7,753 | +1.8% | | |
| P6: + MS2PIP `timsTOF2024` (charge-1 fragments), `frag_tol_mad_k 4`, gate 0, `apex_count_window 3` | `c5d41bb` | 9,507 | +22.6% | FDP 0.355-0.378% | 54,895 |
| L1c: + AlphaPeptDeep `generic`, `timsTOF`, NCE 35 | `31cba11` | 10,899 | +14.6% | FDP 0.438-0.483% | 60,547 (+10.3%) |
| + m/z valley split 0.5 | `ba1b3bf`, `31cba11` | 11,990 | +10.0% | FDP 0.445-0.456% | 67,768 (+11.9%) |
| + mobility valley split 0.5 and count-once seed | `ba1b3bf`, `1b186c6`, `31cba11` | 12,451 | +3.8% | FDP 0.403-0.408% | 73,169 (+8.0%) |
| L1d: + RT refit on identifications (not ported, section 7) | `029ac82`, `db6d434` | 12,919 | +3.8% | FDP 0.413-0.438% | 77,734 (+6.2%) |
| + retrace | `907652f` | 13,678 | +5.9% | 12,922 real, FDP 0.40-0.44% | 89,424 (+15.0%) |
| + raw apex scalars and `imc_ref_w` | `2739f88` | 13,920 | +1.8% | +2.2% real, FDP 0.43-0.51% | 92,951 (+3.9%) |
| + re-pick (`retain_top_peaks 5`) | `f544cd7` | 14,911 | +7.4% | 13,975 real (+5.4%), FDP 0.37-0.47% | 100,790 (+8.4%) |

Components of P6, each over P5 (three seeds): `timsTOF2024` with charge-1 fragments +2.7%;
with `frag_tol_mad_k 4` (12.54 ppm) +8.5%; with gate 0 +21.2%; with `apex_count_window 3`
+22.6%. On HYE, k = 4 learned 18.4-18.5 ppm. AlphaPeptDeep NCE: 25 gave 10,728, 30 gave 10,797,
35 gave 10,899 and 40 gave 10,631.

What separates the two ladders is not one switch. Main's base has the `window_mean` gate at
0.6 (the IM branch ran gate 0 from P6), the p95 tolerance with two-pass mass calibration (the
IM branch: MAD k = 4, single pass), `apex_count_window` 5 (the IM branch: 3), no RT refit
(the IM branch's L1d, +3.8%), and MS2PIP rather than AlphaPeptDeep in the measured arms (the
IM branch's L1c, +14.6%). Arms T3, T4, T5 and T1 of section 14 and the recipe arm measure
them one at a time; a shortfall is bisected with them before any IM mechanism is restored.

### Low input (2026-11)

Five low-input diaPASEF sets, each searched with a predicted spectral library of the same species
and compared with a reference search engine on the same library and runs: 200 pg HeLa and 200 pg yeast on a timsTOF Pro
(six runs each, the other species of the HYE mix as a foreign-species check), 1 ng HeLa with E.
coli entrapment on a timsTOF Pro 2 (six runs), 250 pg HYE human on an Ultra (three runs) and 13
HeLa single cells on a Pro; with 50 ng 5-min HYE on an Ultra 2 (three runs), the E. coli
entrapment run and three blank injections as controls. Precursors per run at `run_psm_q` 1%,
mean of three NN seeds where a range is given, one seed otherwise.

The loss breakdown on main put most of the gap in extract's presence rule: faint precursors
whose fragments are single ion events never assembled a peak group, because the reader
dropped every centroid of fewer than `convert.tdf_min_points` (2) points. Three changes made
the default together in 0.15.0: `tdf_min_points` 1, the support gate off (`gate_support_min`
unset), and in `configs/examples/diapasef.json` `extract.presence_min_coelution` 1 (default
2), keeping `gate_min_score` 0.6. 0.15.1 reverted the first two to their 0.14.0 defaults for
memory (below). The default since then is `tdf_min_points` 1 with the support gate kept
(0.845 on spectra with 1/K0), and the gate off as well is the low-input opt-in, set on top of
the recipe:

```json
{"extract": {"gate_support_min": 0}}
```

The recipe keeps `presence_min_coelution` 1. The "new" column below is the opt-in, measured
before the reader default changed; the current default is compared with both at the end of this
section.

| set | main | new (seed range) | new vs main | % of reference engine, main -> new | wall, main -> new |
|---|---:|---:|---:|---|---|
| 200 pg HeLa | 1,884 | 7,689 (7,656-7,711) | +308% | 22% -> 88% | 8:09 -> 12:14 |
| 200 pg yeast | 1,704 | 5,004 | +194% | 28% -> 83% | 8:07 -> 11:30 |
| 1 ng | 7,394 | 19,270 (19,079-19,424) | +161% | 31% -> 81% | 8:07 -> 13:30 |
| 250 pg Ultra | 4,496 | 9,544 (9,410-9,792) | +112% | 51% -> 109% | 8:59 -> 15:05 |
| 13 single cells | 3,383 | 8,616 | +155% | 33% -> 83% | 72:31 -> 110:25 |
| 50 ng Ultra 2 | 33,303 | 35,346 (35,252-35,458) | +6.1% | 84% -> 90% | 19:30 -> 25:35 |
| E. coli entrapment | 15,972 | 16,451 (16,445-16,463) | +3.0% | 85% -> 88% | 4:37 -> 7:22 |
| blanks | 0 | 0 | | | 0:18 -> 2:43 |

Empirical nulls, main -> new: entrapment FDP about 1.1% -> 0.97% (0.83-1.12%); E. coli share
at 1 ng 0.2% -> 0.15%; foreign-species share at 200 pg HeLa about 1.0% -> 0.75%, 200 pg yeast
2.05% -> 1.83%, 50 ng 0.66% -> 0.65%, and at 250 pg Ultra 1.08% -> 1.40% (1.34-1.44%, every
seed above the 1.17% of the intermediate arm). The 250 pg rise is the open caveat: about 2% of
the precursors the change adds there are foreign, on that acquisition only.

The intermediate arm (support gate off, presence 1, `gate_min_score` 0.3, `tdf_min_points` 2)
gave 3,422 / 12,542 / 6,912 / 35,710 / 16,573 on the five three-seed sets, so the reader is
most of the low-input gain and the gate change a little of the bulk one (-1.0% and -0.7% on 50
ng and entrapment against that arm). `tdf_min_points` 1 with the gate at 0.3 found the same
counts within seed noise but at 2.3x the wall: the candidate pool grew up to 14x, a blank took
50 min, and the pooled single-cell rescore handoff reached 103 GB. At 0.6 the pool is 4-22x
smaller and the blanks take under 3 minutes. Co-elution 2 or a gate of 0.45 kept less of the
gain at more of the cost. The prefilter still stands aside on noise-heavy pools when neither
`prelim_score` nor the seed score passes 10 targets at q 0.1 outside a fold (section 16, "A
prefilter before the classifier").

Memory. The 0.15.0 benchmark sweep ran 52 timsTOF diaPASEF jobs with `tdf_min_points` 1 and the
support gate off, and 10 that 0.14.0 ran failed on memory: six single-cell HeLa runs on which
the seed found no anchors and extract's estimated fragment-peak hit store reached 290-875 GiB
over the run, and four bulk runs (60-min a549 and k562 runs at a 378 GB process-tree peak, a
5-min 50 ng Ultra 2 run at 271 GB, an MCF7 single-cell-spike run, and an HLA Ultra run whose
extract footprint guard estimated 362 GiB at once and 2.7 TB over the run on a 264 GiB node).
Against 0.14.0 the intermediates on diaPASEF were 0.7-3.7x as large and the wall about 3.2x as
long (1.1-6x). 0.15.1 put both keys back at their 0.14.0 defaults.

Which key carries the memory was then measured on the fleet (0.15.1 engine with configuration
patches; precursors per run at `run_psm_q` 1%, mean of three NN seeds, seed spread at most 1% on
every set; process-tree peak). B0 is 0.15.1 (`tdf_min_points` 2, support gate 0.845), B2 is
`tdf_min_points` 1 with the gate kept, the current default, and B1 is 0.15.0 (`tdf_min_points` 1,
gate off), the low-input opt-in:

| set | B0 | B2 | B1 | peak GB, B0 / B2 / B1 |
|---|---:|---:|---:|---|
| 200 pg HeLa, timsTOF Pro (6 runs) | 1,847 | 5,418 | 7,744 | 11 / 10 / 10 |
| 250 pg HYE, Ultra 5-min (18 runs) | 4,775 | 8,828 | 10,146 | 12 / 19 / 87 |
| 1 ng HeLa/E. coli, Pro 2 (27 runs) | 7,154 | 16,279 | 21,128 | 12 / 18 / 70 |
| ProteoBench HYE (6 runs) | 90,702 | 91,826 | 96,966 | 36 / 66 / 107 |
| E. coli Ultra 2 entrapment, real precursors | 16,139 | 16,333 | 16,553 | 38 / 38 / 38 |

The entrapment FDP was 0.41-0.42% (B0), 0.43-0.47% (B2) and 0.42-0.44% (B1). B2 ran within about
1.0-1.3x the wall of B0 on the low-input sets (17-31 min). The reader brings most of the
low-input gain at a modest peak; turning the gate off adds the rest at four to five times the
peak, so the gate, not the reader, carries the memory growth of 0.15.0. B0 and B1 gave 0
identifications on the three blank runs of the 200 pg set. Open: the entrapment set is bulk, so
no low-input set has an empirical null for B2; B2 on the single-cell plates, the 50 ng Ultra 2
set and the blanks is being measured.

The six single-cell failures were experiments of 25 to 71 cells, and what made their extract
explode was the seed, not the reader alone. The seed's `(decoys + 1) / targets` needs 100
targets above the first decoy for one anchor at 1%; on those plates, which a reference search
of the same library put at about half the precursors per cell of the plates that worked, the
seed's anchors at 1% were 0 on most cells and 100 to 450 on the others. With fewer than
`min_seed_for_calibration` anchors at the seed's cut there is no 1/K0 calibration, so a cell
left on the fixed 120 s RT window had no 1/K0 window either (one such cell: 163 GiB of hits
estimated), and a cell with fewer than two anchors had neither. `rt_im_train.fallback_windows`
(docs/08 section 4i) defaults to `auto`, which on spectra with 1/K0 is `library`: those cells
get the library's iRT range mapped onto the gradient and the library's 1/K0 plus or minus 0.07.
On whole single-cell plates on the 0.15.1 defaults (one NN seed) it held the precursors per run
(52 cells 1,282 -> 1,352, 71 cells 1,454 -> 1,453, 13 cells 3,194 -> 3,219) and cut the
process-tree peak from 193 to 48 GB and from 182 to 44 GB, and the wall from 203 to 74 and from
234 to 88 minutes, on the two plates whose cells had no anchors. `"unbounded"` restores the
whole-gradient search; `"refuse"` stops a cell without RT anchors at `rt-im-train`.

### The diaPASEF default

On spectra that carry per-peak 1/K0 the default is six settings together. A search without
1/K0 does not read them or resolves them as before, so every 3D artifact, report and config
hash is unchanged:

- `convert.tdf_min_points` 1 with the support gate kept in the first pass (above);
- `rt_im_train.fallback_windows` `auto`, which is `library` here (above, and docs/08 section
  4i), with half of extract's default windows in flight on such a run (section 16);
- `mbr.second_pass_gate_support_min` unset is 0: no support gate in the second pass, which
  searches the small empirical library, where the gate rejected precursors at their first-pass
  apex (section 16, "A diaPASEF gate");
- `convert.tdf_ms1_denoise` false: the reader keeps every MS1 point (section 16, "MS1 noise");
- `extract.prec_tol_ppm` unset is 10 ppm (3 without 1/K0). `run` and `run-experiment` resolve
  it before hashing when every input is a diaPASEF `.d`, so the manifest records 10; an
  explicit value always wins;
- `search_seed.rt_prior` unset (`auto`) is `soft`: the seed re-ranks its PSMs by their distance
  from a self-calibrated iRT-to-RT curve before anything reads its q (docs/07, "Retention-time
  prior"). Resolved before hashing on the same predicate as `extract.prec_tol_ppm`, and `off`
  (absent from the canonical configuration) for every other search; an explicit `off` is kept.
  On a FASTA library whose iRT is the deferred placeholder, the seed predicts DeepLC's iRT for
  its own rows (tens of thousands of peptidoforms) rather than the library.

The sixth was measured on top of the other five, `off` against `soft`, precursors per run at
`run_psm_q` 1%: 200 pg +7.1%, 250 pg Ultra +3.9%, 1 ng +3.2% (three NN seeds each),
ProteoBench HYE +2.1% (two seeds), 13 single cells +2.6% (one seed), the decoy fraction at
0.98-1.00%, 0 identifications in the blanks, the largest process lower or equal on every set,
and the foreign-species share 0.21% -> 0.25% at 200 pg. A 5-minute Astral run without 1/K0
was neutral (-0.1%, one seed), so it stays off there. These arms predate the seed-row
prediction. E. coli entrapment (FASTA library, three NN seeds, DeepLC base-model iRT in place of the deferred placeholder): 16,335 -> 16,936 real precursors (+3.7%) at an FDP of 0.37-0.40% -> 0.41-0.49% at a reported 1%, decoy fraction 0.99% in both; about 2.5% of the added precursors are false by that estimate.

The last two were measured together, not apart. Arms: B0 is 0.15.1, B2 the first two settings,
SPG0 B2 with the second pass ungated, SDM SPG0 with the noise filter off and 10 ppm (the
default), and TK SPG0 with `extract.gate_support_peaks` 5, which stays opt-in. Precursors per
run at `run_psm_q` 1%, mean of three NN seeds except where marked ¹ (one seed); entrapment is
real precursors at the measured FDP on the single-run E. coli set:

| arm | 200 pg HeLa | 1 ng | 250 pg Ultra | ProteoBench HYE | entrapment | 50 ng Ultra 2¹ | 13 single cells¹ | 52 single cells¹ |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| B0 | 1,847 | 7,154 | 4,775 | 90,702 | 16,139 @ 0.41% | 43,301 | 3,194 | 1,282 |
| B2 | 5,418 | 16,278 | 8,828 | 91,826 | 16,333 @ 0.45% | 43,533 | 6,783 | |
| SPG0 | 7,262 | 20,513 | 10,111 | 96,356 | | 45,575 | 7,902 | 2,078 |
| SDM (default) | 8,680 | 23,512 | 10,744 | 98,306 | 16,415 @ 0.41% | 45,384 | 8,560 | pending |
| TK (opt-in) | 7,331 | 20,839 | 10,081 | 97,277 | 16,580 @ 0.48% | 45,285 | 7,969 | |

Memory is the largest single process; the wall is against B2, host-adjusted:

| arm | GB: 200 pg / 250 pg / ProteoBench / 50 ng | wall |
|---|---|---|
| B0 | 9 / 14 / 35 / 37 | |
| B2 | 12 / 21 / 72 / 48 | 1 |
| SPG0 | 11 / 21 / 66 / 47 | x1.33 |
| SDM | 13 / 24 / 85 / 65 | x1.35 |
| TK | 11 / 20 / 71 / 67 | x1.45 |

About x1.2 of each wall ratio is fleet-load drift (a control arm measured x1.23). The three
blank runs gave 0 identifications in every arm, the decoy fraction stayed at 0.98-0.99%, and
the foreign-species share at 200 pg / 1 ng was 0.49 / 0.37% (B0), 0.21 / 0.17% (B2) and
0.19 / 0.14% (SDM). The 52-cell plate, whose cells mostly had no seed anchors, took 74 min at
53 GB with 0.15.1's reader and the fallback windows, and 278 min at 258 GB in SPG0 (210 GB for
B0).

Open: the entrapment set is one run, so it has no second pass and cannot test the second-pass
gate; bulk memory is about 2.4x that of 0.15.1 (35 -> 85 GB on ProteoBench HYE), mostly from
`tdf_min_points` 1, which gained 1.2% there; single-cell plates with cells without anchors stay
slow and heavy; a second bulk entrapment acquisition is not yet measured, and an arm with `tdf_min_points` 2 and the noise filter on, with the second pass
ungated and 10 ppm, is being measured and may change the bulk default.

Quantification (three NN seeds, the campaign's older diaPASEF quant recipe with `cross_run`
fragment selection rather than the shipped `pattern_fit`, the same in every arm; scored on
`quantity_normalised` and on the raw quantity). On the precursors every arm identified, ratio
accuracy and CV are unchanged or slightly better than 0.15.1 on every set. The identifications
the default adds are low-abundance and quantify worse, so accuracy over each arm's own
identifications falls: ProteoBench HYE species-weighted median |eps| 0.196 (B0) / 0.199 (B2) /
0.208 (SDM) and CV 0.085 -> 0.097; 250 pg Ultra raw quantity 0.472 -> 0.639 (SDM), with the E.
coli log2 A/B compressed from -1.19 to about -0.85 (expected -2); 200 pg HeLa precursor CV 0.10
-> 0.20 (0.10 on the shared precursors). The identification gain holds on the FDR checks above;
gating the quantities of weak identifications is open work.

## 12. Closed levers

Measured and not kept. Commits are on the IM branch; seeds are `nn_torch` seeds on the E. coli
run unless marked.

| lever | result | commit |
|---|---|---|
| 1/K0 width and peak-shape features (P7, `im_shape_features`, `tdf_im_width`) | -0.9% (three seeds; seed 2 -2.8%); re-test on valley-split spectra -0.1% | `c5d41bb`, `907652f` |
| seed 1/K0 gate (`search_seed.im_gate`, `im_window`) | no more anchors (4,313 off, 3,865 at a fixed 0.06, 4,358 two-pass 0.10); a narrow gate biased the 1/K0 calibration (`w_im` 0.0247, window recall 84.2% against 97.6%); end to end -0.05% | `c5d41bb` |
| MS1 reads in the 1/K0 gate (`im_gate = fragments_ms1`) | -0.6% (one seed) | `c5d41bb` |
| `top_n_fragments` other than 12 | 8, 10, 16, 20, 24 and a 200 m/z floor lose or tie against 12; with retrace on, 16 -3.3% and 24 -8.0% | `907652f`, `2739f88` |
| fragment-model fine-tune, cross-fitted (E. coli) | held-out PCC 0.887 to 0.902, but -1.5% peptides and -5% seed anchors; open on HYE (section 14) | `907652f` |
| shared-Gaussian co-elution fit | univariate AUC 0.57-0.59 against 0.594 for `xcorr_shape`; +0.010 cross-validated AUC; not taken to a rescore | `907652f` |
| `extract.apex_rt_prior_s 8` | +1.6% on the `retrace_apex` base, but entrapment real +0.7% at an FDP of 0.49-0.50% against 0.45-0.47%: about 6% of the added peptides were false | `907652f`, `2739f88` |
| RT prior on the re-pick | +0.25%; entrapment -0.6% real at FDP 0.41-0.42%; HYE rows +0.5% | `caeede4`, `63d104f` |
| `extract.promote_top_peaks` (scored alternatives) | K = 2 -5.7%, K = 3 -5.9% (P6 base, seed 0): about 40 features are copied from rank 0 onto every alternative, and a wrong alternative beat the right rank-0 peak 40% of the time; a top-3 model trained on rank 0 only, +1.3%, was dropped | `31cba11`, `907652f` |
| retrace summation tolerance 7 or 5 ppm | -1.0%, -2.3% | `f544cd7` |
| `rt_im_train.rt_window_multiplier` 1.5 or 2.0 with retrace on | -1.8% (13,429), -2.9% (13,282), decoy fraction 0.99%; at 1.5 about 100 precursors came back inside the window and 373 more lost to a wrong peak inside it | `1c5b9a1` |
| 1/K0 window narrowed to `apex_im` +/- delta | delta 0.008 -8.0%, 0.012 -1.4%, 0.020 +1.4% (seed 0); not recommended | `31cba11` |
| `convert.tdf_mz_ppm 5` | +3.6%, but the seed fell to 615 anchors; superseded by the valley split | `31cba11` |
| `tdf_min_points 1` | -17% (P1); for MS1 only +0.25% / -0.2%. Reopened on 2026-11-19: with the recipe's presence rule and no support gate it is +54% to +125% at low load, the default in 0.15.0, reverted for memory in 0.15.1, and the default again with the support gate kept (section 11, "Low input") | `76d57b6`, `31cba11` |
| valley fraction and smoothing | m/z 0.3 -6.1%; smoothing 12 ppm -4.4%; m/z 0.7 +1.6%, nothing once the mobility split and count-once are on | `31cba11` |
| refit widths as fitted, and fragment mass recalibration on identifications | -4.0%; 7.99 ppm -2.7%, 10.11 ppm -0.3% | `31cba11` |
| `peak_claim = coelution_shadow`, contested-evidence features | -8.7%, -0.4% (seed 0) | `31cba11` |

## 13. How losses were diagnosed

The IM branch's levers were chosen from a precursor-level loss classifier
(`bench/tims/tims_loss.py`, from `31cba11`), not from count sweeps. It takes a reference set of
precursors identified at 1% by an independent search of the same run (17,591 on E. coli),
keyed on the stripped sequence with I and L merged plus the charge, pairs each with
MuMDIA's best-scoring target row, and puts it in exactly one class:

- not in the library;
- not extracted: retention time outside the window, 1/K0 outside the window, or both inside
  (the extraction gate or the presence rules);
- accepted at pooled PSM `q_value` 1%;
- right peak, low score: the apex within 5 s of the reference retention time, not accepted;
- wrong peak inside the RT window;
- wrong peak outside the RT window.

On the P6 base: 0 not in the library; 194, 173 and 395 not extracted (RT, 1/K0, gate or
presence; 270 of the 395 in the faintest quintile); 10,138 accepted (57.6%); 4,327 right peak
with a low score (24.6%, q quartiles 0.049 / 0.209 / 0.758); 1,384 wrong peak inside the
window (7.9%); 980 wrong peak outside it (5.6%, of which 436 were modform confusions, 431 of
them in the Met-oxidation count). The losses were faint precursors, not borderline ones:
acceptance by abundance quintile, faintest first, was 19.6 / 38.7 / 59.2 / 77.8 / 92.9%, and
only 6.9% of the rejects had q between 1% and 2%. With retrace on (`1c5b9a1`) the accepted
share rose from 77.6% to 80.8% and the right-peak rejects fell from 2,484 to 1,882; the
wrong-peak classes did not move (829 to 847 inside, 415 to 433 outside), which is what the
re-pick then addressed.

Follow-up diagnostics, each from the classifier's classes (`31cba11` unless marked):

- Right-peak rejects carry evidence at decoy level in every family (library intensity
  agreement and fragment co-elution: AUC 0.48-0.52 against score-matched decoys); fragment
  count, mass error, 1/K0 and retention time are not what they lack. On HYE (`0bb0984`) the
  same class had 30% less fragment signal than accepted precursors of the same reference
  abundance, and a perfect apex recovered about a quarter of that gap.
- An apex oracle: the reference apex was among the top 1 / 2 / 3 / 5 extracted peaks for
  31.3 / 67.6 / 86.6 / 98.7% of the wrong-peak-in-window class, the evidence behind
  `retain_top_peaks 5` and the re-pick.
- A retention-time oracle gave +2.0% (seed 0, diagnostic only).
- An imported spectral library on the same keys gave +8.3%, and the gain was its charge-2
  fragments; on the retrace base the same imported fragments lost 3.5% (`f544cd7`).

**D5, corrected.** The first MS1 diagnostic (D5) found the MS1 monoisotopic peak missing for
3,384 of 10,138 accepted precursors (33%), the nearest centroid a median -34.2 ppm from the
monoisotopic m/z, and attributed it to single-linkage chaining across scans at
`tdf_mz_ppm` 10. A 5 ppm follow-up seemed to rule chaining out; it had not tested a clean
split, because one TOF index is about 4.4-7 ppm wide below m/z 500 and 5 ppm linkage cuts
single ions. The m/z valley split settled it: MS1 found for 97.3% of accepted precursors
(from 66.5%), missing-MS1 precursors 3,837 to 346, median |ppm| of the found peak 3.3 (from
5.0). So D5's loss was chaining, and the valley split is its correction. Its effect is part
of the valley-split row of section 11, not a separate gain: MS1 presence is not a
discriminant by itself (targets 76.2%, decoys 75.0%).

**The raw-MS1 gain is a separate item.** Rebuilding `ms1_mono`, `ms1_iso1` and `ms1_iso2`
from the raw MS1 frame nearest each grid point, at 20 ppm and within `apex_im +/- 0.015`, gave
+1.6% (three seeds; +/- 0.025: +1.5%) with entrapment real peptides +1.85% at an FDP of
0.44-0.46% against 0.42-0.46% (`907652f`). It is the origin of `retrace.ms1`, which stays a
switch until arm T10 repeats the ablation on main.

On HYE run 0 (`caeede4`, `0bb0984`), against the reference search's precursors: the re-pick
fixed 9,014 and broke 2,464; the reference peak was outside the top 5 for 4,257, 905 of them
outside the RT window. Of the remaining per-run gap, 97.4% is charge 2 and 47.7% is peptides
of length 7 to 9. Retention-time error (median 3.8 s), 1/K0 error (0.0099), decoy shadowing
and picked competition were ruled out as causes.

## 14. Open levers and open measurements

**Fragment-model fine-tuning.** On HYE diaPASEF, AlphaPeptDeep `generic` fine-tuned for 10
epochs (learning rate 1e-4) on 79,937 precursors at pooled q 0.001 raised held-out cosine from
0.9720 to 0.9834 and target rows per run by 3.4% (90,514 to 93,604), with peptides +2.5%,
ProteoBench ions +3.5% and global / eq / CV 0.132 / 0.181 / 0.085 against 0.130 / 0.177 / 0.083
(`0bb0984`, with the `bench/ms2_finetune` scripts that stay on the IM branch). It was not
cross-fitted: the model was trained on the runs it then scored. The earlier E. coli fine-tune,
cross-fitted, lost 1.5% (section 12; recalled in `f90809c`). A cross-fitted HYE run and an E.
coli entrapment run decide between a real gain and train/score overlap. It is not ported; it
can return as its own measured proposal.

**Second-pass and quant measurements on TIMS data.** Main's second pass and the cross-run
quant have run on one diaPASEF pool, the six 5 min HYE runs of section 11, with one seed and
no multi-run entrapment. The second pass held the pooled decoy fraction, but its transferred
rows carried twice the decoy rate of the anchored rows (1.63% against 0.82%). A multi-run
entrapment on HYE and a second known-ratio diaPASEF set decide whether the second pass and
the cross-run quant become TIMS defaults.

Planned arms, each against main's integrated base with the recipe. The gates are named G0 to
G5: G0 byte identity of every 3D artifact, report, manifest entry and config hash, G1 the E. coli run with three paired seeds on one host, G2 E. coli entrapment (ratio
0.574592 for the recipe's library) and, for the second pass, a multi-run entrapment on HYE, G3 the six-run HYE
diaPASEF set, G4 ProteoBench HYE at `min_obs` 3, G5 wall time and process-tree peak against a
64 GB budget.

| arm | question |
|---|---|
| T1 | does an RT recentre on identifications add to `rt_bootstrap`? |
| T2 | `multihead_anchors = search` against `auto` on TIMS, after the guards: measured, `auto` now chooses `search` on 1/K0 data (section 7) |
| T3 | fragment tolerance estimator: p95 two-pass, MAD k = 4 two-pass and single-pass, p95 single-pass; also on the 3D benchmarks, to retire one |
| T3b | T3 with retrace and the re-pick on |
| T4 | `gate_min_score` 0, 0.3, 0.45, 0.6 under `window_mean` with the 1/K0 gate on |
| T5 | `apex_count_window` 5 against 3 |
| T6 | shadow demotion off, on, and on with `rescore.shadow_im_tolerance`; both the recipe and the engine default (0.17.0) set 0.03 before this single-key arm was measured |
| T7 | decoy 1/K0: copied against predicted, entrapment |
| T8 | second-pass 1/K0: consensus against calibrated library 1/K0 |
| T9 | second-pass 1/K0 floor: the fragment-width rule `hypot(w_im, 0.021)` capped at the first-pass `w_im` (the behaviour since 2026-12) against the first-pass `w_im` itself and a fixed 0.04, with G2 |
| T10 | retrace MS1: `retrace.ms1` on and off, `ms1_scan_halfwidth` 0 against 1, `prec_tol_ppm` 3 against a TIMS value |
| T11 | `rt_window_multiplier` 1.0 against 1.5 on main |
| T12 | `im_gate` and `im_features` paired on and off, with entrapment and HYE seeds. Until it is measured the defaults stay off, and a search of diaPASEF input with `im_gate`, `im_features` or `retrace.enabled` off logs a warning that names the keys and the recipe |
| T13 | the valley fractions (m/z 0.5 to 0.7) and count-once as one package on HYE, three seeds |

**Corrections awaiting measurement (2026-12).** One change corrected defects found by
reading the code, none of them promoted from a count, and all of them change what a
retraced diaPASEF search computes: the retrace patch of `apex_im_mad`, `ms1_apex_im` and
`ms1_isom1`, the recovered fragment rows and the raw `frag_obs_mz` (section 6); the
admitted-peak rule of `apex_im` (section 5); the robust 1/K0 map (docs/08 section 7); the
top-K peak enumeration, which no longer returns a flat step on a flank of the count profile
as a peak (docs/09 section 7), so the five sidecar peaks the re-pick chooses among are
five peaks; the slot 1/K0 bounds, which read the slot's last scan instead of the one after
it; and the second-pass floor (section 7). They are measured together under G1 to G5
before the next release: three seeds on E. coli with entrapment, ProteoBench HYE, and a
low-input set. The recovered rows also add raw summation to retrace (G5).

Each TIMS-only key moves to `auto` (or, for the valley fractions, to a TIMS default) only in
its own change, with entrapment and a second acquisition. The entrapment FASTA is made with
`bench/make_entrapment_fasta.py`; its ratio is a property of the library (0.563430 for the
IM branch's E. coli diaPASEF library, 0.574592 for the recipe's), so it is computed for each library (`bench/README.md`).

## 15. Limits

- **Reader scope.** timsrust 0.4.2 classifies frames by `MsMsType` only, and MuMDIA reads a
  `.d` natively only when it holds diaPASEF frames (type 9) and no ddaPASEF frames.
  Synchro-PASEF, midiaPASEF, slice-PASEF and older TDF compression are untested. End-to-end
  searches have been run on Ultra 2 E. coli/HYE/single-cell datasets and timsTOF Pro HYE
  (PXD028735).
- **Calibration.** Only the first `TimsCalibration` row is used; a file with several logs a
  warning. Without a model 2 row the scan-to-1/K0 conversion is linear, with a warning.
- **Intensities.** `intensity_correction_factor` is ignored, which is exact only while the
  frames share one ramp time.
- **Refused on 4D input:** grouped runs (`groups.window_groups > 1`) and the prescreen, both
  keyed on m/z windows (section 3); retrace on a run not read natively from a `.d`; the
  cross-run quant step under grouped runs or `rt_library_scope = per_run`.
- **Window coverage.** The chromatogram grid's coverage test is on m/z only, exact while the
  slots of a scheme have disjoint m/z ranges (section 3).
- **Memory.** Retrace holds every frame inside the candidates' RT windows (21 GB on the
  E. coli run on the IM branch; the E. coli runs with retrace on main peaked at 18.7-18.8 GB;
  36-39 GB per HYE run on the IM branch). The pooled HYE rescore needed an f16 feature store on a 64 GB node on the
  IM branch; main has no such switch (`MUMDIA_NN_STORE` is not read).
- **Evidence.** Most HYE numbers are one seed, no multi-run diaPASEF entrapment exists, and
  the quantification record rests on one known-ratio dataset.

## 16. Memory and speed

Measured on server B (128 cores, 755 GB) on the six ProteoBench HYE diaPASEF runs (60 min
gradient, timsTOF SCP) at 120 threads, NN seed 0, with `MUMDIA_CACHE_DIR=off`, so both DeepLC
calibrations of the first run start cold. Peaks are GNU `time` maximum RSS of the engine
process unless named otherwise.

### Where it goes

| phase | wall | what takes it |
|---|---|---|
| first run alone | 18.8 min | conversion and seeds of all runs (1.6 min), the multi-head calibration (3.2), the RT bootstrap search (5.4), the refit and the first run's own chain (8.6) |
| five runs in parallel | 14.3 min | per run: retrace about 5.5 min, extract about 3, features 1.5-4 |
| pooled rescore | 14.9 min | `nn_torch` over 28.5 million PSMs |
| quantification and report | 1.9 min | |

The same engine and settings on six Astral runs (15 min gradients) took 12:07 at 23.3 GiB, and
on six Orbitrap AIF runs 13:33 at 30.1 GiB. A diaPASEF run costs more for three reasons that
the measurements below separate:

- **Extraction rejects little.** 4.9 million of the 14.7 million library candidates pass per
  run, against about 5% on Astral. On dense diaPASEF spectra almost every candidate matches
  its fragments: the identified ones match 11.3 of 12 on average, the rest 10.9. Retrace,
  features, the chromatogram tables and the pooled rescore all scale with that count.
- **Retrace holds the run's raw events** (section 6), 2.86 billion of them in a 60 min HYE
  run, two thirds of them MS1.
- **The fragment-peak matches of extract** are held for every window group in flight.

### Extract: windows in flight

`extract.windows_in_flight` defaults to 4 on spectra that carry 1/K0 (16 otherwise), and to 2
on a run whose RT windows are the library fallback of a run without anchors (docs/08 section
4i). Measured
standalone on run A_02 at 20 threads, the accepted candidates (4,907,155) and chromatogram rows
(73,607,325) identical at every setting:

| windows in flight | peak (anonymous heap) | wall |
|---|---|---|
| 16 (the previous default) | 45.1 GiB | 410 s (contended) |
| 8 | 31.9 GiB | 194 s |
| 4 | 21.4 GiB | 154 s |

None of the peak is file-backed. Threads change little: 16 in flight took 51.5 GiB at 60
threads and 51.9 at 120. On the six-run experiment the peak fell from 181 to 94 GiB, with every
identification, quantity and loss class bit-identical, in 50 against 51 minutes. The memory
record of the accumulator (`mem: extract hit accumulator`) reads its size after each batch,
not inside it, so it reported 0.0 throughout.

### Extract: MS1 traces under a skeleton

gdb samples of a standalone extract of run A_02 at 20 threads put about half of its busy time
in the MS1 reads of the three isotope traces it writes per candidate (`ms1_near`, the maximum
over the nearest MS1 scan and its neighbours at every grid point). When retrace follows, the
skeleton then zeroed every one of those rows. The skeleton decision reads only a row's
identity, so it is taken first now and a zeroed row is written without being read; the table
is the one the reading-then-zeroing wrote. The bootstrap pass, which does not retrace, still
reads them.

### Run order and decode pools

Under `experiment.parallel_runs = "auto"` the first run's chain ran alone so that its peak
could size the others. When the first run adapts the library with a search of itself (the RT
bootstrap of `rt_im_train.multihead_anchors`), that search already measures a chain's peak
in this process, so only the adaptation runs alone now and the first run's finish is the first
item of the parallel queue. Before, the finish took about 4 min alone while one of six per-run
pools sat idle in the phase after it.

The feature loaders and retrace readers come from process-wide pools sized for a few
concurrent calls. With five concurrent chains, three feature passes decoded on one loader
(270-295 s against 59-104 s with three), and those passes were the last four minutes of the
parallel phase. The pools now grow by the chains in flight while the chains run.

The six runs on the build with these two changes, the features read-ahead and parallel
assembly, the handoff release and the extract MS1 skip below: 41.6 against 49.9 min with every
identification, quantity and ProteoBench metric bit-identical. The parallel phase starts at
15.5 instead of 20.6 min and takes 10.0 instead of 12.9 with six chains instead of five;
per run, features 74 instead of 170 s, retrace 289 instead of 234 s and extract 176 instead
of 141 s, six chains contending for memory bandwidth instead of five. The peak, 88.9 GB, is
now the phase of six concurrent extracts.

### Retrace

- **Readers.** The chromatogram readers come from a process-wide budget. With one call's
  worth (7 extra readers), the first of five concurrent retraces took all of them and the
  others read on one thread: the slowest spent 390 s of its 489 s reading. The budget is now
  four calls' worth (about 0.1 GB per reader).
- **MS1 sums once per row.** An MS1 grid point takes the largest sum over its nearest MS1
  frame and `extract.ms1_scan_halfwidth` neighbours either side, and consecutive points of a
  row share all of those frames but one, so every MS1 frame of a row was summed three times
  at the default. Each is now summed once per row, with every value bit-identical.
- **Skeleton centroid table.** Retrace rebuilds about 90% of the rows from raw events and
  reads only their axis and keys, but it decoded every centroid trace: the intensity and
  1/K0 lists are 86% of the centroid table's 11.8 GiB, and a read benchmark of one run's table
  took 13.9 s at 8 threads with them and 0.7 s without. Extract now writes the rows retrace
  rebuilds as zeros on their axis (`retrace::Skeleton`, recorded in the table's report), with
  the rule retrace classifies by, and retrace refuses a skeleton it would not rebuild in full.
- **MS2 frames per window group.** Retrace decoded every MS2 frame of the run at its start and
  held them beside the MS1 frames. It now holds the MS2 frames of the isolation windows its
  current span of rows needs, and drops them when the span moves on: the library is sorted by
  precursor m/z, so consecutive candidates fall in the same few windows. On run A_02
  standalone at 20 threads the peak fell from 20.5 to 12.5 GB with every output byte
  identical. A frame whose slots isolate several windows is decoded once per run of spans that
  needs one of them (86,078 decodes of 30,988 frames, 38 s at 20 threads). On the six runs the
  phase of five concurrent retraces fell from 96-98 to 49-66 GB at an unchanged wall time,
  every identification and quantity bit-identical, which leaves the load of the pooled
  rescore (95 GB) as the experiment's highest point.
- **Parked slots and MS1 slabs.** A frame decoded for one window keeps its other slots in
  memory for the windows still to come that a candidate needs, up to an eighth of the memory
  available per run chain and at most 2 GiB. Where the free memory cannot be read (macOS), half
  of the installed memory counts as available. A slot that does not fit is dropped and its frame decoded again, for that
  slot alone, when its window is reached; retrace writes no temporary files. The MS1 frames
  are held one TOF slab at a time: a quarter of the memory per chain, from 256 MiB to 1 GiB,
  and above 16 GiB per chain a sixteenth of it, up to 4 GiB. Neither budget reaches the
  output. The `retrace: done` log line gives the park budget, the frames decoded, the slabs
  loaded and the milliseconds of each phase.
- **Writer.** The 16 row groups a retrace writer may have in flight are not divided by the
  number of chains: the codec pool admits at most its thread count of them, and 1 GiB, over the
  whole process (docs/03, "Row groups in flight").

Three changes to the summing kernel were measured on one run (standalone, 20 threads, 3:46
and 162 s of summing as the baseline) and left out, every output byte-identical: events
grouped by mobility scan instead of by TOF (22:12; a fragment's TOF window covers only a few
TOF indices, so one bucket lookup beats about 28 per-scan searches), candidates visited in
retention-time order (3:46), and every lookup of a row group sorted by frame before summing
(10:48: building and sorting the requests cost more than the cache misses they saved).
Smaller TOF buckets (16 or 4 indices) and huge pages changed nothing. A micro-benchmark on the
run's real frames puts one lookup at about 110 ns in retrace's order and 54 ns frame by frame.

### Features

The main pass decodes the chromatogram table in chunks on loader threads
(`features.chrom_loaders`, default 3) while it computes the features of the chunk before.
gdb samples of a standalone pass on run A_02 put the loaders at 73% waiting for their own
batch to decode on the codec pool and 27% copying it into the chunk, with the codec pool 64%
idle: the pass was bound by the loaders. Each loader now decodes its chunk's next batch on a
thread of its own while it copies the current one, and a chunk's value columns are assembled
in parallel row blocks instead of on one thread. Standalone on A_02, every features table
byte-identical:

| | 20 threads | 120 threads |
|---|---|---|
| before | 97.4 s | 76.0 s |
| the next batch decoded ahead | 75.7 s | 59.6 s |
| and the columns assembled in parallel | 76.2 s (assembly 22.0 -> 9.1 s) | 59.1 s |

The pass is still bound by its loaders. Five of them (`chrom_loaders` 6, of which a pool of
four extras grants five standalone) took it to 38.4 s at 20 threads, then bound by the
computation, for 2.6 GB more, but to 62.4 s at 120 threads, where the decode competed with the
computation's threads for cores; the default stays 3.

### Rescore

With the retrace frames held per window group, the experiment's highest point was the load of
the pooled rescore: the NN worker memory-maps the raw handoff (28.5 million PSMs x 424
features, 48 GB) and copies it into its own matrix, and every page it had read stayed in its
resident set until the copy was done, so both were resident at once. The worker now drops each
copied 131,072-row group of the mapping from its resident set (`MADV_DONTNEED`; the pages stay
in the page cache, so a released row only faults back in with the same bytes). The pooled
rescore of the six runs, three folds, NN seed 0: 98,524 peptides at 1% either way, maximum
RSS 98.3 -> 51.0 GB, 13:35 -> 13:28.

Two folds instead of three (`rescore.folds`, three NN seeds) gave 97,731 against 98,414
peptides at 1% for 8% less wall time: the folds train in parallel, three processes of 16
torch threads, so a smaller training split per fold saves little.

### A diaPASEF gate

The window-mean gate (`extract.gate_mode = window_mean`) was tuned on Astral and Q Exactive
runs, where 0.6 keeps about 5% of the library and the top 10% of the candidates by the score
hold 99.4-99.6% of the identifications. On these runs 0.6 keeps 33% of the library: the
spectra of a diaPASEF frame are summed over the candidate's 1/K0 band, so nearly every
candidate matches its fragments and the agreement scores sit high for most. A higher
threshold buys time with identifications.

`extract.gate_support_min` (default 0.845 on spectra that carry 1/K0 since 2026-10-18, off
otherwise; 0 turns it off) is a second threshold on the window-mean score plus the
apex intensity and the MS1 monoisotopic intensity and, on spectra that carry 1/K0, three 1/K0
terms: the apex 1/K0 error against the calibrated prediction, the 1/K0 spread of the matched
fragments at the apex and the MS1-to-fragment 1/K0 difference. The weights come from a
logistic regression on the gate-time quantities of runs A_02 and B_01 (a standalone extract
with `emit_gate_diagnostics`, which carries the window-mean score), on targets only:
identified at a run PSM q of 1% against not identified. A gate fitted on decoys could learn to
tell them from targets and bias the FDR estimate; at every cut decoys pass at the rate of
unidentified targets (40.7% against 40.9% at 0.845). Fitted on one run and applied to the
other, the share of the gate-0.6 identifications kept at 45% of the candidates was 92.4-92.7%
for the window-mean score, 94.0-94.1% with the intensity and MS1 terms and 94.5-94.8% with the
1/K0 terms. The same score on the features after retrace kept 99.4% at 50%: retrace's raw-event
traces separate the candidates far better than extract's centroids.

Six runs, NN seed 0 (the 0.7, 0.75 and 0.8 arms on the build before the speed changes):

| gate | candidates of gate 0.6 | wall | peptides at 1% | ions at k = 3 | eq. species abs epsilon | CV |
|---|---|---|---|---|---|---|
| window mean 0.6 | 100% | 41.6 min | 98,524 | 89,973 | 0.173 | 0.085 |
| window mean 0.7 | 65% | 37.8 | 97,565 | 87,980 | 0.172 | 0.083 |
| support 1.17, no 1/K0 terms | 55% | 30.4 | 97,527 | 88,220 | 0.173 | 0.084 |
| window mean 0.75 | 45% | 30.5 | 96,154 | 84,912 | 0.171 | 0.082 |
| support 1.215, no 1/K0 terms | 42% | 31.2 | 96,624 | 86,323 | 0.172 | 0.083 |
| support 0.845, with 1/K0 | 41% | 26.8 | 96,955 | 86,877 | 0.171 | 0.083 |
| window mean 0.8 | 27% | 25.7 | 92,709 | 79,575 | 0.166 | 0.079 |

At the same share of candidates the diaPASEF gate loses about a third of what a higher
window-mean threshold loses (-1.6% against -2.4% peptides, -3.4% against -5.6% ions), and the
quantification is as good or slightly better, because what is lost is weak.

The second diaPASEF acquisition (six 5-min HYE runs, two NN seeds) agrees: at 0.845, 38,209 and
38,747 against 39,297 and 39,030 peptides at 1% (-1.75%), in 22.5-23.5 against 42-46 min. On
the E. coli entrapment run (three NN seeds) the gate gave 13,908, 13,879 and 13,889 against
14,251, 13,980 and 14,133 peptides, at an entrapment FDP of 0.35, 0.33 and 0.32% against 0.30,
0.38 and 0.33%. A threshold of 0.82 kept more candidates: on the 5-min HYE runs (seed 0) it
took 29 min for 38,406 peptides, and on the E. coli run (three seeds) it gave 14,007, 14,001 and
14,008 peptides at an entrapment FDP of 0.37, 0.37 and 0.32%, a smaller loss (-0.8%) for less
of the speed.

The gate is the default on spectra that carry 1/K0 since 2026-10-18, at 0.845: it trades about
1.6% of the peptides for a third to a half of the wall time, at an unchanged entrapment FDP and
an unchanged or slightly better quantification. Set `extract.gate_support_min` to 0 for the
previous behaviour, or to 0.82 for a smaller loss at less of the speed. It was off in 0.15.0,
because the low-input sets of section 11 ("Low input") lost far more than these bulk sets: +26%
precursors per run at 200 pg and +19% at 1 ng with it off, +6.1% at 50 ng on Ultra 2, one NN
seed, other-species shares unchanged. It was restored because 10 of the 52 diaPASEF jobs of the
0.15.0 benchmark sweep failed on memory with it off and `convert.tdf_min_points` 1; with
`tdf_min_points` 1 kept, turning it off took the process-tree peak from 18-19 GB to 70-87 GB
on the 250 pg and 1 ng sets (section 11, "Low input"), so it stays on with the default reader,
and 0 is the low-input opt-in. It applies only under
`extract.gate_mode = window_mean` (the default), and on spectra without 1/K0 it stays off: the
weights without the 1/K0 terms were fitted on the same diaPASEF runs and were not validated on
an Orbitrap or Astral acquisition.

The gate's purpose is memory on a full library. The second pass of `run-experiment` (docs/12,
"Second pass") searches the small empirical library instead, and there the gate removes
precursors that the first pass already placed: of the second-pass candidates it rejected,
97-98% sat within 5 s of their first-pass apex. `mbr.second_pass_gate_support_min` sets the
gate of the second pass alone; unset it is 0 on spectra that carry 1/K0 (the diaPASEF default,
section 11) and `extract.gate_support_min` otherwise, and a value set applies to every run.
First measured as standalone `run` searches of each set's
empirical library, whose gate-on control reproduced the experiment's own second pass, one NN
seed, precursors per run at `run_psm_q` 1%, gate on against off: 200 pg HeLa 5,405 against
7,309 (+35%), 250 pg HYE 5-min Ultra 8,592 against 10,039 (+17%), ProteoBench diaPASEF HYE
91,921 against 96,504 (+5.0%), at an unchanged decoy fraction and peak memory; the share of
other-species precursors at 200 pg fell from 3.35% to 3.11%. Through `run-experiment` with
three NN seeds (section 11, "The diaPASEF default", B2 against SPG0): 200 pg 5,418 -> 7,262,
1 ng 16,278 -> 20,513, 250 pg 8,828 -> 10,111, ProteoBench HYE 91,826 -> 96,356 precursors per
run, blanks at 0. The single-run entrapment set has no second pass, so the change has no
empirical null of its own.

The gate is read at the apex extract chose, before retrace re-picks it. A comparison of the
first pass on ProteoBench diaPASEF HYE with an independent search on the same library found the
gate rejecting about 13,900 precursors per run that the other search identified; 81% of them sat
at a different apex in extract, and 79% had the other search's apex among extract's five best
peaks. In the second pass (about 5,400 per run) 30% sat at the same apex and 95% had it among
the five. `extract.gate_support_peaks = K` (default 1) judges a candidate that fails at its
selected apex again at the apexes of its K best count-profile peaks, and keeps it, with the apex
moved to the passing peak, when one passes the support and the window-mean thresholds there
(docs/09 section 5). It only adds rows, so the pool grows by the candidates it rescues and not
otherwise. With the second pass ungated, K = 5 (arm TK of section 11, "The diaPASEF default")
measured -0.6% to +1.6% precursors per run against SPG0 on the bulk and low-input sets, and
16,580 real entrapment precursors at an FDP of 0.48% against 16,333 at 0.45% for B2, so it
stays opt-in.

### A prefilter before the classifier

On a large pool the classifier is the rescore's cost, and most of what it scores is never
identified. `rescore.prefilter_keep_decoys` (default 0.35 since 2026-10-17; 0 turns it off)
removes that part first. A logistic
regression on 32 feature columns (agreement, co-elution, intensity, matched counts, retention
time, MS1 and peak shape; `rescore.prefilter_features` replaces the list) is fitted per fold on
a sample of at most 400,000 rows of the other folds, the targets at `train_fdr` against the
decoys, refitted three times on its own scores, and every PSM is scored by the model of the
fold it is held out of. The PSMs above the decoy that completes the given fraction of the
decoys go to the classifier, targets and decoys alike; the rest are dropped before the full
feature set is read.

The cut is set by decoys, not by rows, because a fixed share of rows does not carry across
acquisitions. Keeping the top 35% of the rows lost 0.27% of the peptides on the six-run
diaPASEF pool, where that kept 34% of the decoys, but 0.75% on a six-run Astral pool, where
most targets rank above most decoys and the same 35% kept only 19% of the decoys. On every pool
the loss followed the share of decoys kept, not of rows.

Pooled rescores of stored competed tables, NN seeds 0-2 except where stated, at 0.35:

| pool | PSMs | rows kept | peptides at 1% (keep all) | with the prefilter | wall | peak RSS |
|---|---|---|---|---|---|---|
| six HYE diaPASEF runs (seed 0) | 28.5 M | 36.4% | 98,524 | 98,412 | 14:56 -> 8:39 | 51.0 -> 20.6 GB |
| six Astral HYE runs | 3.13 M | 48.7% | 116,571 | 116,660 | 5:49 -> 3:33 | 7.2 -> 4.1 GB |
| one HYE Orbitrap run | 1.84 M | 39.0% | 62,960 | 63,053 | | 3.9 -> 2.2 GB |

At 0.45 the three pools gave 98,546, 116,882 and 62,816: the same within seed noise, for less
of the saving.

The model is fitted on the target and decoy labels, so the cut was checked against nulls the
labels do not see. 22 HeLa runs searched against a human + yeast + E. coli library (accepted
yeast and E. coli targets are false): 352,838 against 352,096 human precursors per run at a run
PSM q of 1%, entrapment FDP 1.81% against 1.79%, and 23,734 against 23,781 precursors at a
precursor q of 1% at 1.75% either way; the rescore took 6:04 instead of 10:35 at 13.8 instead of
33.6 GB. 24 single cells, which were not alkylated, on a library with free and
carbamidomethylated cysteine (accepted carbamidomethylated targets are false): pooled, 169,007
against 168,249 precursors per run with 379 against 374 carbamidomethylated targets over three
seeds, 2:59 instead of 5:06 at 7.1 instead of 15.6 GB; per file, 161,055 against 161,371 with
144 against 147. On three of the 24 single-cell files a fold had fewer than 10 confident targets
to fit on, and the prefilter stood aside with a warning.

A fold whose sample cannot be fitted is now started again before the prefilter stands aside.
Two things left a whole single-cell diaPASEF plate under `convert.tdf_min_points` 1 without a
model. The (decoys + 1) / targets of q needs 10 targets above the first decoy for 10 targets at
q 0.1, and the 400,000-row sample of a 52-cell pool is 1 row in 88, so a sample holds a tenth
of the confident targets the whole pool has. And none of the 32 columns, nor `prelim_score`,
ranks confident targets above the decoys there: on eight cells of the plate (7.56 M PSMs)
`prelim_score` passed 21 targets at q 0.1 and none at 0.01 over the whole pool, and none at
any level in the sample. The seed score `log_seed_hyperscore`, which is not a prefilter column,
passed 234 targets at 0.01 over the whole pool and none in the sample. Such a fold now starts
from whichever of `prelim_score` and `log_seed_hyperscore` passes more targets at q 0.1 over
all the rows outside the fold, those targets join the sample, and the model is fitted on the
32 columns as before. A fold whose sample fits keeps exactly the model it had, so every pool
that the prefilter cut before is cut the same way. On the eight cells every fold started from
the seed score (265-403 targets at q 0.1 outside the fold) and the cut kept 35.1% of the PSMs.
On the whole 52-cell plate (52.38 M PSMs, first-pass rescore, `nn_torch`, one seed, the same
competed tables) every fold started from the seed score (1,412-2,322 targets at q 0.1 outside
the fold) and the cut kept 35.1% of the PSMs: 750 against 794 target precursors per run at
`run_psm_q` 1% (-5.5%; 3,303 against 3,328 peptides at `peptide_q_value` 1%), in 24.5 instead
of 93 minutes, at a process-tree peak of 60 instead of 151 GB proportional set size (150 instead
of 401 GB resident, which counts the workers' shared mapping of the feature matrix once per
process). Whether the per-run loss is seed noise is not measured yet.
The prefilter still stands aside when neither score passes 10 targets at q 0.1 outside a fold,
as on the single-cell search of `rt_bootstrap/`, where the classifier found no training signal
either.

Every number above used `nn_torch`. Under `native_tda` the prefilter is also a sensitivity
gain, because the linear model fits the boundary far better without the weak bulk: one HYE
Orbitrap run 51,118 -> 55,461 peptides at 1% (2:04 instead of 5:33), the six Astral runs
96,840 -> 105,400 (4:19 instead of 8:06), and the 22 HeLa runs 197,636 -> 254,382 human
precursors per run at a species-entrapment FDP of 2.01% against 2.08% (precursor level
9,955 -> 14,887 at 2.17% against 2.38%), the precursors new with the prefilter at 2.26%, in
14:36 instead of 39:02 at 20.8 instead of 55.8 GB. One seed each; `native_tda` is
deterministic.

A pool below `rescore.prefilter_min_psms` (default 1,000,000 PSMs) is not cut either. The
prefilter is a speed and memory lever for large pools, and on a small one it can cost
identifications for no measurable saving: on the Orbitrap AIF E. coli entrapment run (27,376
PSMs, 7,280 decoys), rescored three times per arm, it gave 11,644 against 11,798 real
precursors at an entrapment FDP of 1% (-1.3%) at an unchanged FDP at q 1% (1.05-1.12% against
1.07-1.11%), for 7.9 instead of 9.8 s. Every pool measured from 1.8 million PSMs up was within
seed noise or better.

A pool with fewer decoys than `rescore.min_train_decoys` (100 at least) is not cut: on the
smoke fixture, one decoy in 316 PSMs put the cut at that decoy, kept 96 targets and raised the
q floor (decoys + 1) / targets to 1.04%, so nothing passed 1%.

End to end, the prefilter at 0.35 against none (server B, one NN seed per arm unless
stated): six 5-min HYE diaPASEF runs 39,214 and 38,965 against 39,297 and 39,030 peptides at 1%
(two seeds) in 40:02 and 39:15 against 42:08 and 46:08; 22 HeLa runs (`run`, second-pass MBR,
64 threads) 24,588 against 24,673 peptides in 15:36 against 21:04 at a peak of 18.6 against
31.5 GB; one single cell (32 threads) 6,924 against 6,852 peptides in 4:31 against 4:34 from a
cold DeepLC projection cache and 1:37 against 1:40 from a warm one. The same HeLa experiment
before the diaPASEF speed changes and the prefilter took 22:02 at 59.4 GB (24,309 peptides),
and the single cell 5:21 cold and 1:41 warm.

The two pooled rescores of a second-pass experiment differ in size by an order of magnitude,
and `mbr.second_pass_prefilter_keep_decoys` sets the prefilter of the second one alone (unset:
`rescore.prefilter_keep_decoys`, as before). The first-pass pool holds every candidate of every
run and needs the cut: with the prefilter off in both passes, an 18-run Astral experiment
pooled 59.0 million PSMs (a 93.7 GiB feature matrix) and its rescore passed 382 GB before the
memory watchdog of the benchmark worker stopped it, against a 48 GB peak with the prefilter;
a 27-run Astral experiment pooled 106.1 million. The second-pass pool holds only the
empirical library's candidates (6.6 and 4.1 million PSMs on those two experiments), and there the cut
measured as a loss: on 216 single cells (Astral, 0.8.0, one seed) the second-pass prefilter
kept 78% of 2.52 million PSMs, and turning it off in the second pass alone raised the
precursors summed over the cells from 807,067 to 848,023 (Cell_A) and from 881,570 to 920,681
(Cell_B), +5.1% and +4.4% (the prefilter cost 4.8% and 4.2% of what the pass finds without
it), at an unchanged decoy fraction of 0.0098. With the prefilter off in
both passes, an 18-run Astral HYE experiment (15 min, 50 ng; one seed) gained 7.7% precursors
per run (125,045 against 116,081 at `run_psm_q` 1%) at a per-run decoy fraction of 0.0100 in
both arms and +1.0% experiment-wide, with the A/B species-equalised median |log2 error| 0.33
against 0.30. Whether the second-pass value should default to 0 is not yet measured on its own
on bulk experiments; the key exists so that it can be.

### MS1 noise

The dnoise tool (P. T. Garrett, J. K. Diedrich and J. R. Yates III, bioRxiv 2026,
doi:10.64898/2026.08.27.747603, MIT licence) removes MS1 points that do not form a run of at
least 5 occupied mobility scans, points in the halo of a stronger ion, and MS1 points outside
every diaPASEF window. On these runs its default (MS1 only) kept 8.7% of the MS1 points and
40% of all points, cut the MS1 centroids from 254 million to 8.6 million per run, and left the
identifications unchanged (89,973 against 90,363 ions at k = 3, precursors 109,962 against
109,965) at 51 against 63 minutes. Its MS/MS mode kept 17% of all points and lost 9.2% of the
ions, as `convert.tdf_min_points` 3 to 6 did (-5.9% to -20.1%): no MS/MS peak filter tried
here is free.

The native reader applies the same MS1 filter itself under `convert.tdf_ms1_denoise` (on by
default from 2026-10-17 to 0.15.1, off since; section 11, "The diaPASEF default"), and retrace
applies it to the raw MS1 frames it holds, so no pre-processing step is needed. On the six runs it gives exactly the identifications of the
tool's own output (98,524 peptides at 1%, 89,973 ions at k = 3), at about 33 s more conversion
per run than reading files the tool had cleaned. On the 15 min E. coli run, three NN seeds per
arm: 14,121 against 14,044 peptides at 1%, and on the entrapment library 13,384 against 13,375
real peptides at an entrapment FDP of 0.30-0.38% against 0.39-0.46%. Those measurements read
MS1 at 3 ppm. With the filter off and MS1 at 10 ppm, the diaPASEF default (the two changed
together), 200 pg HeLa went from 7,262 to 8,680 and ProteoBench HYE from 96,356 to 98,306
precursors per run, at an entrapment FDP of 0.41%, for a larger peak (66 -> 85 GB on
ProteoBench HYE).

## 17. Mobilograms

No artifact holds a 1/K0 profile: convert keeps one intensity-weighted 1/K0 per centroid,
extract and retrace one per trace point. `mumdia mobilogram` reads the profile of a few candidates from the raw
events of the `.d`. It is read-only and meant for inspection; visDIA calls it for the
precursor page of a diaPASEF run (`mumdia-viewer --engine`, or `MUMDIA_BIN`, which the
desktop application sets to its own engine).

```text
mumdia mobilogram --run-dir <run> --candidate 1468 [1470 ...] [--frames 2] [--bin 0.002]
                  [--rt <s>] [--peak-rank 0] [--json | --out profiles.parquet]
```

### What it reads

- Per candidate, the `psms_extracted` row at `--peak-rank` (0, extract's apex, by default):
  the precursor m/z, `apex_rt`, `apex_im` and `ms1_apex_im`; its chromatogram rows, the
  fragments with a positive prediction and the MS1 isotope rows, for their m/z; and the 1/K0
  window and calibrated prediction of `run_windows`. Only the row groups whose
  `candidate_id` statistics can hold a requested candidate are read.
- The fragment mass offset and tolerance of the seed's `masscal.json`, as retrace takes
  them, and `extract.prec_tol_ppm` from the configuration the run recorded (`manifest.json`,
  or the `experiment_manifest.json` above a run of an experiment), or from `--config`.
- The `.d` the spectra report names (`params.mzml`, native reader only; a second-pass run
  directory takes the spectra of its first pass). `--raw` gives the `.d` where it is now, and
  every other input has an override flag.

### What it computes

- The MS2 frames with a quad slot whose isolation window holds the precursor: the one
  nearest the apex RT (or `--rt`) and `--frames` such frames either side. The MS1 frames: the
  nearest MS1 frame and `--frames` either side.
- Per ion and frame, the raw intensity binned in 1/K0 (`--bin`, default 0.002, about two
  scans). A fragment counts the events within the fragment tolerance of its offset-corrected
  m/z in the scans of the slots that hold the precursor, with overlapping slots merged so no
  event is counted twice; an MS1 isotope the events within `extract.prec_tol_ppm` of its
  row's m/z in the same 1/K0 range. The bins span the 1/K0 range of those slots and start on
  a multiple of the bin width.
- The scan to 1/K0 and m/z to TOF conversions are convert's (`TimsCalibration` model 2 when
  the `.d` has one), shared with retrace (`tims_frames::scan_mobilities`,
  `tims_frames::tof_window`). The MS1 events are not passed through the MS1 noise filter.

The JSON on stdout (`format` `mumdia-mobilogram`, `format_version` 1) gives per candidate the
bin centres, the frames read (reader index, `Frames.Id`, RT, offset from the centre frame)
and per ion the intensities summed over the frames and per frame; a candidate that cannot be
profiled is listed under `errors` with the reason. `--out x.parquet` writes a long table, one
row per candidate, ion, frame and non-zero bin; `--out x.json` writes the JSON.

### Measured

Run r0 of a twelve-run Arabidopsis phospho experiment (MuMDIA 0.9.0, 3.8 GB `.d`): 0.27 s for
one candidate and 1.7 s for 50, each call opening the `.d`; 2.7 s for one call on a
7.2 GB HYE `.d`. For 50 accepted targets, the intensity-weighted 1/K0 of the summed fragment
profile within 0.03 of its maximum lay within 0.01 of `apex_im` for 88% of them (median
absolute difference 0.0029), and the maximum itself for 76% (median 0.0055).
`MUMDIA_BENCH_TDF=<run.d> cargo test -p mumdia -- --ignored tdf_real` checks on a real `.d`
that the binned profile of a slot holds exactly the intensity retrace sums for the same
window, centred within half a bin of its weighted 1/K0.

No per-run artifact is written. An opt-in artifact for sharing profiles without the `.d`
(about 200 MB a run) is left for later.
