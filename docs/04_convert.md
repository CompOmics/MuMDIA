# convert (Stage 0): mzML to normalized spectra
> Part of the MuMDIA developer documentation (see docs/README.md).

## Purpose

`convert` is Stage 0 of the pipeline. It is the single point in the engine that
touches the vendor mass-spectrometry format. It reads one mzML run through the
`mzdata` crate and writes a normalized, self-describing spectra artifact set (four
Parquet files) that every downstream stage consumes instead of the raw file.
Everything after this stage (`search-seed`, `rt-im-train`, `extract`, `features`,
`quant`) reads spectra only through
`crates/mumdia/src/spectra.rs`, never through `mzdata`. Consequences: the
vendor-format dependency is isolated here, and any format quirk (profile vs
centroid, AIF/all-ion windows, missing precursor) must be resolved at this stage
because later stages assume the normalized shape.

An mzML run is 3D: convert writes no ion-mobility column, records schema v1 for
every artifact, and the in-memory `IsolationWindow` carries `None` 1/K0 bounds. The
one exception is a Bruker timsTOF `.d` with diaPASEF frames, which convert reads
natively (`stages/convert/tdf.rs`, section "Vendor formats" below) and writes as v2
artifacts that add the per-peak 1/K0 and the window 1/K0 bounds. The read side fills
`IsolationWindow::im_lower/im_upper` from the v2 window columns, so diaPASEF slots
that share an m/z range stay separate windows; `Ms2Scan::im: Option<Vec<f32>>`
decodes per-peak 1/K0 for `search-seed`, `extract`, `retrace`, `features`, and
`mobilogram`. docs/35_diapasef.md is the canonical treatment of the 4D path.

`Peak` carries no IM field (`mz` and `intensity` only, 8 bytes); 4D scans store a
parallel `im: Option<Vec<f32>>` on `Ms2Scan` so 3D runs pay no per-peak memory cost.

## Files

| Path | Role |
|---|---|
| `rust/mumdia/crates/mumdia/src/stages/convert.rs` | The whole stage: mzML reading, centroiding, peak capping, window synthesis, artifact writing. |
| `rust/mumdia/crates/mumdia/src/stages/convert/tdf.rs` | The native diaPASEF reader: timsrust frames, scan-to-1/K0 calibration, m/z x mobility centroiding, valley splits (docs/35_diapasef.md). |
| `rust/mumdia/crates/mumdia/src/main.rs` (`Cmd::Convert` flags at lines 28-47, dispatch at 430-454) | CLI subcommand; builds the provenance `config_hash` and calls `convert::run`. |
| `rust/mumdia/crates/mumdia/src/stages/run.rs` (lines 201-215) | The `run` orchestrator's call into convert (top_peaks_ms1 hardcoded to 0). |
| `rust/mumdia/crates/mumdia/src/spectra.rs` | The read-back side: `load_ms1` / `load_ms2` turn the artifacts back into in-memory scans for downstream stages. |
| `rust/mumdia/crates/mumdia-core/src/schema.rs` (lines 7-10) | Frozen `(logical name, version)` identifiers for the four output artifacts. |
| `rust/mumdia/crates/mumdia-io/src/table.rs` | `Col` / `write_table` typed Parquet writer used to emit the artifacts. |
| `rust/mumdia/crates/mumdia-io/src/report.rs` | `ArtifactReport`, the `<artifact>.report.json` sidecar written per output. |
| `rust/mumdia/crates/mumdia-core/src/types.rs` | `Peak`, `Ms2Scan`, `IsolationWindow` (used on the read-back side). |

## Inputs and outputs

Input: one mzML file or native vendor input (`--mzml`). `mzdata` is pinned at version
`0.69` with `default-features = false, features = ["mzml", "miniz_oxide"]`
(`rust/mumdia/Cargo.toml`), so `miniz_oxide` gives pure-Rust gzip for compressed
mzML while vendor inputs route natively (`.d` diaPASEF via `timsrust`, opt-in
Thermo `.raw` via `thermo`) or through `raw::ensure_mzml`. `Cmd::Convert` accepts
`--config` and reads `cfg.convert` (`isolation_half_width`, `tdf_ms1_denoise`,
`tdf_min_points`, `thermo_raw_parser`, `msconvert`, `reuse_converted`, etc.).

Outputs: four Parquet artifacts written to `--out-dir`, each with a sibling
`<file>.report.json`. All are written with SNAPPY compression via
`write_table` (`table.rs:166`; the compression is set at `table.rs:205`). List
columns (`mz`, `intensity`) are Arrow
`List<Float32>` (the `Col::ListF32` variant); both the outer list column and its
inner `item` element are marked nullable in the Arrow schema (`table.rs:84`
builds the nullable inner `item` field, `table.rs:98` the nullable list column),
but convert writes neither as null. An empty scan is a non-null empty list
(`ListBuilder::append(true)` at `table.rs:131`).

In the output directory of a finished `run` or `run-experiment` the two peak tables are
what `convert` wrote only under `--retain viewer` or `--retain all`. The default tier,
`evidence`, removes `spectra_ms1.parquet` and thins `spectra_ms2.parquet` in place to the
apex scans of the run's scored rows at `run_psm_q` of 5% or better, marked with the footer key
`mumdia.thinned`; the
engine's readers of the peaks refuse such a table, and `mumdia convert` on the input writes
the full tables again (docs/01, "Output retention").

### `spectra_ms1.parquet` (`SPECTRA_MS1`, schema v1; written at `convert.rs:171`)

| Column | Type | Meaning |
|---|---|---|
| `scan_index` | `u32` | Global monotonic index over all spectra in the run. |
| `rt_seconds` | `f64` | Retention time in seconds (mzdata minutes x 60). |
| `mz` | `List<f32>` | Centroided, m/z-ascending peak m/z (widened to f64 on read). |
| `intensity` | `List<f32>` | Peak intensities, aligned to `mz`. |

v2 (`SPECTRA_MS1_V2`, native diaPASEF only) adds `im`, a per-peak 1/K0 list aligned
to `mz`.

### `spectra_ms2.parquet` (`SPECTRA_MS2`, schema v1; written at `convert.rs:198`)

| Column | Type | Meaning |
|---|---|---|
| `scan_index` | `u32` | Global monotonic index (shares the same counter as MS1). |
| `id` | `Utf8` | Native mzML spectrum id string (`spec.id()`), kept for traceability/USI. |
| `rt_seconds` | `f64` | Retention time in seconds. |
| `window_id` | `u32` | Index into `isolation_windows.parquet`, dedup by (lower, upper). |
| `window_target` | `f64` | Isolation window center m/z (0.0 for AIF/all-ion). |
| `window_lower` | `f64` | Isolation window lower bound m/z. |
| `window_upper` | `f64` | Isolation window upper bound m/z (1.0e6 for AIF/all-ion). |
| `precursor_mz` | `f64?` (nullable) | Selected precursor m/z, or null when absent. |
| `precursor_charge` | `i32?` (nullable) | Precursor charge, or null when absent. |
| `mz` | `List<f32>` | Centroided, m/z-ascending fragment m/z. |
| `intensity` | `List<f32>` | Fragment intensities, aligned to `mz`. |

v2 (`SPECTRA_MS2_V2`, native diaPASEF only) adds `window_im_lower` and
`window_im_upper` (nullable `f32`, before `mz`) and a per-peak `im` list (last). The
window id then deduplicates on the m/z and the 1/K0 bounds (`IsolationWindow::key`).

v3 (`SPECTRA_MS2_V3`, `artifact::spectra_ms2_q1`) is written only when
`convert.isolation_half_width` widened the first MS2 spectrum of the file, that is for a
scanning-quadrupole acquisition whose spectra name a target and no offsets (section "SCIEX
ZT Scan DIA"; the half-width is automatic for such a file since 0.12.0). It is v1 plus two
`u32` columns, appended last:

| Column | Type | Meaning |
|---|---|---|
| `q1_cycle` | `u32` | The sweep the spectrum belongs to, from 0. A cycle starts at the first MS2 spectrum and at every MS2 spectrum whose target is not above the target of the MS2 spectrum before it: the quadrupole sweeps the precursor range upward once a cycle. MS1 spectra are not counted. |
| `q1_step` | `u32` | The spectrum's position in its sweep, in acquisition order, from 0. On a regular sweep it is the rank of the window target, the same in every cycle (step `k` of REP01 has target 394.256 + 0.7614 k in all 3,238 cycles); a cycle cut short at the end of the run keeps the steps it has. |

The window columns stay as read: the target the file names and `target +- h`. The
decision is taken on the first MS2 spectrum (`Q1Sweep::decide`), so every row group has
the same columns, and a file that carries its offsets is written byte for byte as without
the key, v1 (`the_half_width_reproduces_explicit_offsets`). The report's params record
`q1_sweep` (`cycles`, `max_steps`); readers select columns by name, so `load_ms2` reads
every version, and `spectra::load_q1_sweep` returns the two columns of a v3 table (`None`
for v1 and v2). The Q1 calibration (`rt_im_train.q1_calibrate`, docs/08_rt_im_train.md,
section 4h) reads them; on a v1 table it derives the cycles from the targets by the same
rule.

### `isolation_windows.parquet` (`ISOLATION_WINDOWS`, schema v1; written at `convert.rs:215`)

| Column | Type | Meaning |
|---|---|---|
| `window_id` | `u32` | First-seen id (0-based) of a distinct (lower, upper) window. |
| `target` | `f64` | Window center m/z. |
| `lower` | `f64` | Window lower bound m/z. |
| `upper` | `f64` | Window upper bound m/z. |

v2 (`ISOLATION_WINDOWS_V2`, native diaPASEF only) adds `im_lower` and `im_upper`
(nullable `f32`), one row per diaPASEF slot. Provenance only: no stage reads them.

### `ms2_to_ms1.parquet` (`MS2_TO_MS1`, schema v1; written at `convert.rs:228`)

| Column | Type | Meaning |
|---|---|---|
| `ms2_scan_index` | `u32` | MS2 scan_index. |
| `ms1_scan_index` | `i32` | scan_index of the most recent preceding MS1, or `-1` if none seen yet. |

The `-1` sentinel (not null) is the "no preceding MS1" marker; it occurs for MS2
scans acquired before the first MS1 in the run (`convert.rs:160`).

## How it works

Control flow is `run` (`convert.rs:103-267`), a single linear pass over the mzML
reader plus four table writes.

1. **Open the run.** `mzdata::MZReader::open_path(p.mzml)` (`convert.rs:107`)
   returns an iterator over spectra in acquisition order. The out directory is
   created first (`convert.rs:105`).

2. **Iterate spectra.** The loop zips the reader with an infinite `(0_u32..)`
   range and `.enumerate()` (`convert.rs:120`), so `scan_index` (the range value)
   and `count` (the enumerate index) advance together for every spectrum the
   reader yields, before the MS-level dispatch. If `max_spectra > 0` and `count`
   reached it, break (`convert.rs:121-123`). Because `scan_index` is drawn from the
   range regardless of MS level, it is a run-global monotonic counter. Retention
   time is `spec.start_time() * 60.0` because mzdata returns start time in minutes
   and the artifact stores seconds (`convert.rs:124`).

3. **Dispatch on MS level** (`convert.rs:125`):
   - **MS1** (`convert.rs:126-133`): centroid+cap peaks with `top_peaks_ms1`,
     push into the MS1 accumulators, and record `last_ms1_index = scan_index` so
     subsequent MS2 scans can point back to it.
   - **MS2** (`convert.rs:134-161`): centroid+cap peaks with `top_peaks_ms2`, then
     resolve the isolation window and precursor (details below), and append the
     `(ms2_scan_index, ms1_scan_index)` mapping row.
   - **Any other level** (MS3, etc.): ignored by the `_ => {}` arm
     (`convert.rs:162`), but it still consumed a `scan_index`, so the per-level
     tables have globally unique but non-contiguous indices.

4. **Centroiding** happens inside `peaks_of` (`convert.rs:56`, generic over
   `SpectrumLike`). It first pulls the raw arrays via `spec.raw_arrays()` ->
   `mzs()` (f64) and `intensities()` (f32) (`convert.rs:57-64`). Each access is
   `.map(|c| c.to_vec()).unwrap_or_default()`, so a spectrum whose `raw_arrays()`
   is `None`, or that is missing either the m/z or intensity array, degrades to
   empty vectors and therefore an empty peak list rather than an error. If
   `spec.signal_continuity() == SignalContinuity::Profile`
   (`convert.rs:65`) it calls `centroid` (`convert.rs:19`); already-centroided
   spectra pass through unchanged. `centroid` does simple local-maxima detection
   with 3-point parabolic m/z refinement:
   - If fewer than 3 samples, return the input as-is (`convert.rs:21-23`).
   - Compute a relative noise floor `floor = max_intensity * 1e-4`
     (`convert.rs:24-25`), i.e. 0.01% of the base peak. This threshold is
     hardcoded, not a config field.
   - For each interior sample `i` in `1..n-1` with neighbors `y0, y1, y2`
     (`convert.rs:28-34`): keep it only if `y1 > floor` and it is a local maximum
     under the asymmetric test `y1 >= y0 && y1 > y2` (left inclusive, right
     strict, so a flat-topped pair keeps the left sample once). Otherwise skip.
   - Parabolic apex refinement on m/z (`convert.rs:35-43`): with
     `denom = y0 - 2*y1 + y2`, the sub-sample offset is
     `delta = 0.5 * (y0 - y2) / denom` when `|denom| > 1e-12`, else 0. The local
     m/z spacing is `spacing = (mz[i+1] - mz[i-1]) * 0.5`, and the refined center
     is `cm = mz[i] + delta * spacing`. Only the m/z is refined; the emitted
     intensity is the raw apex sample `y1`, not a parabola-interpolated height
     (`convert.rs:44-45`).
   - If no local maximum survived, `centroid` returns the original profile arrays
     as a fallback (`convert.rs:47-51`). This is a safety net; a pathological
     profile scan can therefore leak raw profile samples downstream.

5. **Filter, cap, sort** (still in `peaks_of`, `convert.rs:70-83`): the m/z and
   intensity vectors are joined with `mz.into_iter().zip(inten)`
   (`convert.rs:71-73`), which stops at the shorter of the two, so a length
   mismatch silently drops the tail of the longer array rather than erroring.
   Drop peaks with intensity `<= 0`. If `top_n > 0` and there are more than
   `top_n` peaks,
   sort descending by intensity and truncate to `top_n` (`convert.rs:76-79`).
   The truncation is baked into `spectra_ms2.parquet` and no later stage can undo
   it: `extract` applies no peak cap of its own and consumes whatever convert
   wrote. Sizing this cap is therefore a per-acquisition decision, not a portable
   default (see "Choosing `--top-peaks-ms2`").
   Then always sort ascending by m/z (`convert.rs:80`). Finally, cast m/z to
   `f32` for output (`*m as f32`, `convert.rs:81`) while intensity stays `f32`.
   Storing observed m/z as f32 halves peak storage; the read side widens back to
   f64 (`spectra.rs:72`, `spectra.rs:137`). At the ppm tolerances used in DIA
   matching, f32 m/z (~7 significant digits) is adequate for observed peaks;
   library/theoretical m/z stay f64.

6. **Isolation window and precursor resolution** (`isolation_bounds`): read
   `spec.precursor()` and its `isolation_window`. mzdata resolves the offsets against
   the target in f32 (`lower = target - lower offset`) and exposes the three fields as
   `f32`; each is widened with `as f64` before storage, so the stored window columns
   are f64 even though the source precision is f32. Four cases:
   - **Offsets present** (not both bounds zero): `(target, lower_bound, upper_bound)`.
   - **No isolation**: no precursor, no target, or "no isolation" (`MS:1003159`). The
     all-ion path synthesizes the full-range window `(target=0.0, lower=0.0,
     upper=1.0e6)` (`ALL_ION_WINDOW`), so the spectrum covers the entire m/z range and
     the downstream `IsolationWindow::covers` (inclusive on both bounds) returns true
     for every fragment (`types.rs:27`).
   - **A target and no offsets, with `convert.isolation_half_width = h`**: the window
     `[target - h, target + h]`, computed in the same f32 arithmetic mzdata applies to
     explicit offsets, so a file with offsets of `h` and the same file without them read
     with `h` give the same windows bit for bit (`the_half_width_reproduces_explicit_offsets`).
     Offsets a spectrum carries win over the key.
   - **A target and no offsets, without the key** (since 0.12.0 `run`, `run-experiment`
     and `mumdia convert` set it to the census's suggestion for a scanning quadrupole
     before convert runs, so this is a file of any other layout, or `convert::run` called
     without it): written as the all-ion window, as
     every such spectrum was until 2026-11-10, and counted by `Fold` (`TargetOnly`). A
     file whose target-only spectra name more than one target is refused, once 10,000
     of them have been seen (`TARGET_ONLY_SAMPLE`) or at the end of the file, and the
     refusal says whether the targets look like a scanning quadrupole (section "SCIEX ZT
     Scan DIA" below). A file in which they all name the same target keeps the all-ion
     reading, with a warning: that is what an all-ion acquisition recording a nominal
     target looks like, and it is the one case the previous reading cannot be told
     apart from.

   The precursor m/z and charge come from the first precursor ion or are `None`. Window synthesis and precursor extraction
   are independent code paths: a scan that reports a zero-width window but still
   carries a precursor ion gets the synthesized full-range window
   (`window_target = 0.0`) together with a non-null `precursor_mz`/
   `precursor_charge`, so `window_target = 0.0` does not imply a null precursor.

7. **Distinct isolation windows** (`convert.rs:181-196`): a `HashMap` keyed by the
   raw bit patterns of `(window_lower, window_upper)` via `f64::to_bits`
   (`convert.rs:188`) assigns a first-seen `window_id`. The key uses bits, not
   float equality, so identical window bounds always collapse to the same id and
   the id order is the acquisition order of first appearance. Each MS2 row records
   its `window_id` in `win_id_col`.

8. **Write the four tables** (`convert.rs:171-234`) with `write_table`, then
   `write_reports` (`convert.rs:269-290`) emits one `ArtifactReport` per file:
   `logical_name` and `schema_name` both set to the artifact's `schema.0` name
   (`convert.rs:276-277`), `schema_version` = `schema.1`, `stage = "convert"`, row
   count, a blake3 content hash of the written file (`convert.rs:281`), the same
   resolved params for all four (`mzml`, `max_spectra`, `top_peaks_ms2`,
   `top_peaks_ms1`, `config_hash`), and `elapsed_ms` (shared across the four
   reports, measured once for the whole stage). convert leaves the report's `stats`
   empty (`Default::default()`, an empty `BTreeMap`) and `model_identity` `None`
   (`convert.rs:283-284`), since it applies no model and computes no summary
   distributions. The report is written next to the artifact as
   `<artifact>.report.json` (`report.rs:28-31`). The function returns
   `ConvertOutputs` with the four paths for chaining (`convert.rs:261-266`).

Note the artifacts are written in acquisition order. RT-sorting is deferred to the
read side: `spectra::load_ms2` / `load_ms1` sort by `rt_seconds` after loading
(`spectra.rs:95`, `spectra.rs:158`).

### The two decode paths

Steps 2 to 7 above describe the FOLD, which is still one thread in file order. The
mzML PARSE that feeds it runs on several threads when the file's own offset index
makes that safe.

`decode_one` computes everything one spectrum contributes from that spectrum alone:
retention time, MS level, peaks, isolation window, precursor. `Fold::absorb` owns
everything that depends on what came before: `scan_index`, `last_ms1_index`, the
window-id map, the two drop counters, the first offending scan id, and the parquet
row order. Both decode paths call the same `decode_one` and the same
`Fold::absorb`, in index order, so they cannot diverge.

`drive_sequential` is what the stage always did: iterate `MZReader`, fold each
spectrum as it arrives.

`drive_parallel` takes the byte offset of every spectrum from the offset index that
`MZReader::open_path` has ALREADY built or read (`new_indexed`; the cost is sunk
either way and was previously discarded), cuts the file into chunks of about 1 MiB
each, and gives worker `w` chunks `w, w + workers, ...`. Each worker opens its own
reader with a 256 KiB buffer (mzdata's own default is 10,000 bytes), seeks to its
chunk's first offset and decodes forwards. One bounded queue per worker, consumed
strictly in chunk order, so the fold needs no reorder buffer and the in-flight
memory is bounded by `workers x 3` chunks rather than by the file.

It is taken only when all of these hold; otherwise the run is sequential, silently
and with no loss beyond speed:

- more than one decode thread (`MUMDIA_CONVERT_THREADS` overrides; `0` or `1`
  forces sequential, and concurrent conversions under `experiment.parallel_runs`
  share the rayon pool rather than each taking all of it);
- the input is mzML (not, say, a future mzMLb);
- `<spectrumList count=...>` is present and the offset index is initialised and
  exactly that long;
- a two-spectrum probe of the last and middle spectra seeks to the index's offset
  and finds a spectrum that calls itself that index. This catches a stale index, a
  short file, and a file whose `<spectrum>` elements omit the `index` attribute the
  schema requires (mzdata then reports `0` for all of them, and a seek-driven
  decode would mislabel every scan).

A parse error part-way through the file behaves as it always did: a worker whose
`read_next` gives up reports the index, the fold stops at the FIRST such index and
discards everything after it, so `read` is still the length of the contiguous
prefix and the completeness check still refuses a truncated file.

**Equality.** Byte-identical artifacts, asserted rather than argued. Every float in
`decode_one` is confined to one spectrum, so no reduction is reordered, and the fold
is unchanged. Three unit tests diff all four parquet files and their content hashes
between the two paths (uncapped, under `--max-spectra`, and with a wrong `index`
attribute), and it was checked on two real 1.5 GB runs
(`LFQ_Orbitrap_AIF_Ecoli_02/_03.mzML`): all four artifacts identical, and
`ci/smoke.sh` produces the same `peptides.tsv` and `proteins.tsv` hashes either way.

**Measured** on `LFQ_Orbitrap_AIF_Ecoli_02.mzML` (1.544 GB, 236,042 spectra, 32
cores, warm page cache, medians of 3-4 runs per arm, the stage's own `elapsed_ms`):

| decode threads | ms |
|---|---|
| sequential (the old path) | 14,490 |
| 1 worker | 9,900 |
| 2 | 3,319 |
| 4 | 1,859 |
| 8 | 1,414 |
| 32 | 1,479 |

About 10x end to end. `LFQ_Orbitrap_AIF_Ecoli_03.mzML`: 12,701 -> 1,544 ms. Note
that no IO was removed: the same bytes are read from the same file. What moved is
CPU and read syscalls. The 1-worker arm isolates the 256 KiB buffer and the chunked
reads from the fan-out, and it is about a third of the total on its own; the rest is
the parse spread over cores. The curve is flat past 8 because what remains is the
serial tail -- the index read, the parquet encode and write, and the blake3 of the
four artifacts -- which is roughly 1.4 s on this file.

Peak process working set is unchanged: 9.8 MB sequential against 9.4 MB at 8 and at
32 workers. Chunks are sized in FILE bytes, not in spectra, so a peak-dense
acquisition does not inflate them.

## Key types and functions

| Name | file:line | What it does |
|---|---|---|
| `centroid` | `convert.rs:19` | Local-maxima centroiding with parabolic m/z refinement and a relative noise floor. |
| `peaks_of` | `convert.rs:56` | Profile-detect + centroid, drop non-positive intensity, top-N cap, m/z sort, cast m/z to f32. |
| `ConvertParams` | `convert.rs:86` | Inputs: `mzml`, `out_dir`, `max_spectra`, `top_peaks_ms2`, `top_peaks_ms1`, `config_hash`. |
| `ConvertOutputs` | `convert.rs:96` | Returned paths: `ms1`, `ms2`, `isolation_windows`, `ms2_to_ms1`. |
| `run` | `convert.rs:103` | The stage entry point; single pass over mzML, then four table writes. |
| `write_reports` | `convert.rs:269` | Writes the per-artifact `report.json` sidecars. |
| `artifact::SPECTRA_MS1/_MS2/ISOLATION_WINDOWS/MS2_TO_MS1` | `schema.rs:7-10` | Frozen `(name, version)` schema identifiers, all v1. |
| `Col` / `write_table` | `table.rs:23` / `table.rs:166` | Typed columns and the SNAPPY Parquet writer; rejects duplicate names (`table.rs:172-180`) and unequal column lengths (`table.rs:181-191`). |
| `ArtifactReport` | `report.rs:11` | The report struct written next to each artifact. |
| `load_ms2` / `load_ms1` | `spectra.rs` | Read-back into `Ms2Scan` / `Ms1Scan`, RT-sorted; m/z is kept at the artifact's f32 width in both and widened by the consumers at the comparison. Per-scan peak count is `mf.len().min(iff.len())`, tolerant of an m/z vs intensity length mismatch, and a null list is an empty scan. Neither loader reads the `id` column. Decoded in parallel: the table is cut into row-contiguous parts (`TableFile::row_parts`, which splits even the one row group `convert` writes, because `convert` writes an offset index and a part's reader then skips the pages before its range), at most 8 of them (`DECODE_PARTS_MAX`: each concurrent decoder costs about 14 MB of working set), and the parts are concatenated in file order before the stable RT sort, so the scans are the serial decode's bit for bit. The peak lists are read through the borrowed `ListF32` view instead of one `ArrayRef` per row. AIF MS2 (465,806 scans, 39.6M peaks) at 16 threads: 600-690 ms to 156-179 ms. Each decode logs `spectra: decoded MS2` or `spectra: decoded MS1` with its scan, peak and part counts and `elapsed_ms`. |
| `Ms1Scan` / `Ms2Scan` | `spectra.rs:23` / `types.rs:78` | Read-back structs. `Ms1Scan` (scan_index, rt_seconds, mz, intensity) is defined in `spectra.rs`, not `types.rs`; `Ms2Scan` (adds `window`, `peaks`) is in `types.rs`. |

## Configuration

For an mzML, convert reads one `Config` field, `convert.isolation_half_width` (step 6 above
and "SCIEX ZT Scan DIA" below). Unset (`null` or `"auto"`, the default) it is automatic: `run`,
`run-experiment` and `mumdia convert` read the head of the input before the configuration is
hashed (`mumdia::ztscan`) and set it to the isolation census's suggestion when the file is a
scanning quadrupole that names its targets alone (SCIEX ZT Scan DIA), and leave it unset for
every other file. It is omitted from the canonical configuration while unset, and recorded in
the spectra reports as `params.isolation_half_width` when set. The `config_hash` convert receives is recorded
for provenance, `config_hash = blake3(cfg.canonical_json() + separators + caps)`, so the
config's canonical JSON is embedded in the hash. The native diaPASEF reader reads the seven `convert.tdf_*` keys
(`TdfParams::from_config`): the centroiding tolerance, gap and floor, and the two valley
splits with their smoothing (docs/35_diapasef.md, section 2). Each is omitted from the
canonical configuration at its default, so the config hash of a configuration that
does not set them is unchanged.

| CLI flag | Default | Effect |
|---|---|---|
| `--mzml` | (required) | Input mzML path. |
| `--out-dir` | (required) | Output directory for the four artifacts. |
| `--max-spectra` | `0` (all) | Read at most N spectra, for fast iteration. Counts all MS levels. On the native diaPASEF path it counts frames: an MS2 frame yields one spectrum per slot. |
| `--top-peaks-ms2` | `0` (uncapped) | Keep at most N most-intense MS2 peaks per scan. Irreversible conversion-time cap; acquisition-specific, see below. |
| `--top-peaks-ms1` | `0` (uncapped) | Keep at most N most-intense MS1 peaks per scan. Irreversible. |

Defaults are asserted by `conversion_caps_default_to_uncapped` (`main.rs:823`) and
the explicit-cap case by `explicit_conversion_cap_is_preserved` (`main.rs:863`).
The `run` orchestrator exposes `--max-spectra` and `--top-peaks-ms2` but not
`--top-peaks-ms1`; it hardcodes `top_peaks_ms1: 0` when calling convert
(`run.rs:213`). The MS2 cap is documented as "irreversible" because it discards
peaks before they reach extraction, features, and quantification
(`main.rs:37-41`).

`--top-peaks-ms2` and `search_seed.top_n_peaks` (`config.rs:410-415`, default
300) are different quantities. The seed limit bounds only how many peaks per
scan the seed probes against the fragment index (`select_peaks`,
`search_seed.rs:342`); it is non-destructive and never touches the spectra
artifact. It is not fully independent of the conversion cap, because the seed
selects its peaks from whatever convert already wrote, so a conversion cap below
`top_n_peaks` also shrinks the seed's input. Above it the two do not interact:
on a 50-window Orbitrap DIA run, changing `--top-peaks-ms2` from 300 to uncapped
left the seed output identical (80,474 seed PSMs, 14,877 confident) because both
arms funnel to the same 300 most intense peaks per scan, while the end-to-end
result changed substantially.

Provenance handling of the caps: because the caps change the spectra output but
are not part of the `Config`, `main.rs:442-445` folds them into the blake3
`config_hash` with a unit-separator (`\u{1f}`) so two different caps do not
collapse to an identical hash. `run` does the same for its own convert call
(`run.rs:201-207`). The same values are recorded in the convert report
`params` (`convert.rs:245-251`).

The mzML centroid noise floor (`1e-4` relative) and the full-range AIF window value
(`1.0e6`) are hardcoded constants, not config fields, and there is no centroiding
strategy enum. Any change to mzML centroiding or window synthesis is a code change
here, not a config toggle. The `convert.tdf_*` keys apply to the native diaPASEF reader
only.

### The instrument record

`convert` reads the instrument model from the mzML header (`instrument.rs`, read up to
`<run>`, at most 16 MiB): the first cvParam of an `instrumentConfiguration`, from its own
cvParams outside its `componentList` and the `referenceableParamGroup`s it refers to, in
document order, other than the serial number, a `customization` text and any
spectrum-level term (MS1/MSn spectrum, ms level, centroid/profile, polarity, scan window
limits); when no configuration names one, the first such term of the group list (where
tdf2mzml writes a timsTOF model without referring to it); and whether any configuration
lists the Astral analyzer (`MS:1003379`). Until 2026-11-10 the first cvParam of the whole
group list was taken first. That list also holds the groups spectra refer to, and the
SCIEX MS Data Converter writes 1,328 of them ahead of the configuration, so a ZenoTOF 8600
run read as "MS1 spectrum (MS:1000579)". One header of each of the 17 mzML layouts of the
benchmark collection reads the same as before; only that one changed. Every spectra report carries it as `params.instrument`
(`{accession, name, astral_analyzer}`, or `null` when the header names no model), and the
log says what was found. Settings left to the engine are resolved from this record, so a
standalone `extract` on converted spectra and every orchestrator agree. One setting uses it
today: `extract.apex_count_window = "auto"`, 1 on an Orbitrap Astral (`MS:1003378`, a model
name containing "Astral", or the Astral analyzer) and 5 elsewhere. Spectra converted
before the record existed resolve as "not an Astral". Measured headers: ThermoRawFileParser
1.4.5 writes `MS:1003378` "Orbitrap Astral" and `MS:1002877` "Q Exactive HF-X"; Bruker
timsTOF mzML names only `MS:1000122` "Bruker Daltonics instrument model"; msconvert writes
`MS:1002533` "TripleTOF 6600" and `MS:1003293` "ZenoTOF 7600", the SCIEX MS Data Converter
`MS:1003443` "ZenoTOF 8600".

### Choosing `--top-peaks-ms2`

The default (`0`, uncapped) is the only portable setting. Any non-zero value
depends on how many peaks the acquisition actually produces per MS2 spectrum, so
it must be measured per acquisition scheme rather than carried over from another
run.

Uncapped peak census on one 50-window Orbitrap DIA run (32,950 MS2 spectra, 660
MS1, 43.4M MS2 peaks in total):

| statistic | peaks per MS2 spectrum |
|---|---|
| p25 | 572 |
| p50 | 1320 |
| p95 | 2756 |
| max | 3596 |

At `--top-peaks-ms2 300` on that run, 9.3M of the 43.4M peaks survive: 78.6% of
all MS2 peaks are discarded and 85.5% of spectra are truncated, since even the
p25 spectrum exceeds the cap. On the chimeric AIF benchmark run where 300 was
originally chosen, only 4.7% of spectra exceed the cap (p25 15, p50 44, p75 135 peaks;
`mumdia peak-census`, 2026-12-06; an earlier 47.8% was not reproducible). The same value therefore
behaves very differently on the two acquisitions.

End-to-end effect on the 50-window run, with only this flag changed, so both
arms are counted on the same row and q-value unit:

| setting | peptides.tsv rows at `peptide_q_value` <= 0.01 | protein groups | empirical decoy fraction |
|---|---|---|---|
| `--top-peaks-ms2 300` | 25,425 | 4,554 | 0.99% |
| uncapped | 63,237 | 7,336 | 0.99% |

The empirical decoy fraction is the same in both arms, so the difference is
sensitivity and not a loosened threshold. For scale, the two counts are 32.3%
and 80.3% of what a library-free DIA-NN 2.2.0 search reports on the same file.
The mechanism is downstream: with most peaks gone, candidates cannot assemble
enough distinct matched fragments to satisfy `extract.presence_min_fragments`
(default 3), so they fail peak-group formation. That reading rests on the cap
dose-response, not on the audit label. The rejection code
`DID_NOT_SURVIVE_EXTRACTION` is a catch-all for "did not survive extract": nothing
writes the per-candidate reason table `mumdia audit` reads, so presence failures,
matched-fraction failures and gate rejections all get this label (docs/09). The
audit on the capped arm,
restricted to the peptides that same DIA-NN search reports as present (78,782
distinct `Stripped.Sequence` at DIA-NN `Q.Value` <= 0.01): 49,105 of 78,782 (62.3%) stopped at `candidate_generated` with `DID_NOT_SURVIVE_EXTRACTION`, against only
5,380 lost to FDR and 355 to competition, and a counterfactual replay on the
uncapped artifact recovered 41,948 (85.4%) of them. The loss is therefore
extraction-side, not a scoring or competition effect; the audit does not say which
extraction step lost it. See docs/09_extract.md for
that side of the interaction.

Dose-response on the same run, expressed as the fraction of the peptides lost at
cap 300 that a larger cap recovers:

| `--top-peaks-ms2` | lost peptides recovered |
|---|---|
| 300 | 0% |
| 400 | 17.8% |
| 600 | 44.3% |
| 900 | 69.0% |
| 1400 | 83.1% |
| 2000 | 86.8% |
| uncapped | 87.2% |

The curve saturates well below the uncapped peak volume. A cap of 1400 buys 83
of the 87 achievable points at about 77% of the peak volume, which is the
cheaper setting when storage or memory is the binding constraint. Uncapping is
not free at extraction time: on that run accepted candidates went from 188,027
to 2,286,840 (12.2x) and extract wall clock from 57.9 s to 91.9 s.

## Invariants, determinism, gotchas

- **Every externally supplied float is checked here, retention time included.**
  `peaks_of` drops peaks whose m/z or intensity is not finite (and any intensity
  <= 0), and the spectrum loop drops spectra whose scan start time is not finite.
  Both report a count, and the retention-time drop names the first offending scan.

  Retention time was the gap, and it was reproduced rather than reasoned about:
  editing one `scan start time` value in the fixture mzML to `NaN` passed convert
  with no warning, was written into `spectra_ms2.parquet` as `nan`, and then
  aborted `mumdia run` inside extract with `called `Option::unwrap()` on a `None`
  value`, naming neither the file, nor the scan, nor the value. A spectrum with no
  retention time cannot be placed in a chromatogram, so dropping it loses nothing;
  leaving it in propagated NaN into every retention-time window. `ci/smoke.sh`
  step 4b is the regression test, and it also asserts that dropping the scan does
  not change which peptides are identified.

  The backstop for a file whose retention times are ALL unusable is the existing
  "yielded no MS2 spectra" bail, which turns an empty result into an error rather
  than a silent zero-identification run.
- **Determinism.** The output is a deterministic function of the input file and
  the CLI caps. `scan_index` is assigned in reader order; `window_id` is assigned
  in first-appearance order via a bit-keyed map, not float equality. The
  intensity-descending truncation sort (`convert.rs:77`) uses Rust's stable
  `sort_by`, so ties preserve the incoming (m/z-ascending) order; the final
  m/z-ascending sort (`convert.rs:80`) fixes output order regardless.
- **`scan_index` is run-global, not per-level.** MS3 and other unhandled levels
  still advance the range-derived counter (`convert.rs:120`), so the MS1 and MS2 tables
  have unique but non-contiguous indices. Do not assume contiguity; use
  `ms2_to_ms1.parquet` to relate MS2 to its parent MS1.
- **AIF and no-precursor collapse to the same full-range window.** No precursor, no
  target and "no isolation" all give the full-range window. A format that reports no
  window at all is therefore treated as full-range: ProteoWizard msconvert 3.0.25036
  writes a ZenoTOF 7600 ZT Scan DIA `.wiff2` with no `precursorList`, and convert reads
  it as one all-ion window, which only extract's footprint guard then stops
  (docs/09_extract.md, "The footprint guard"). `window_target = 0.0` is the marker for a
  synthesized window. A target without offsets is no longer collapsed silently: see
  step 6.
- **`--top-peaks-ms2` is destructive and acquisition-specific.** The truncation
  at `convert.rs:76-79` is written into `spectra_ms2.parquet`, and `extract`
  applies no peak cap of its own, so this flag sets the MS2 peak budget for the
  whole chain. A value tuned on one acquisition scheme can discard the majority
  of another run's peaks (78.6% of MS2 peaks on a 50-window Orbitrap DIA run at
  cap 300) and cost more than half the identifications at an unchanged decoy
  fraction. Measure the per-spectrum peak census before setting it; see
  "Choosing `--top-peaks-ms2`".
- **Observed m/z is f32 on disk.** `convert.rs:81` casts to f32; `spectra.rs`
  widens back to f64. This is intentional (storage) and fine at DIA ppm
  tolerances, but do not round-trip observed m/z through convert expecting f64
  precision.
- **Intensity is the raw apex sample.** Parabolic refinement adjusts m/z only; the
  reported intensity is `y1` (`convert.rs:45`), not an interpolated peak height.
- **Centroid fallback can leak profile samples.** If no local maximum clears the
  floor, `centroid` returns the original profile arrays (`convert.rs:47-51`).
  Rare, but a downstream stage could then see profile-shaped data for that scan.
- **List columns are nullable in the Arrow schema but never null in practice.**
  An empty scan is written as a non-null empty list; the read side treats null and
  empty identically (`spectra.rs:55`, `table.rs:557-559` and `table.rs:565-567`).
- **`partial_cmp().unwrap()` on sorts** (`convert.rs:77`, `:80`,
  `spectra.rs` sorts) would panic on NaN. Convert filters intensity `<= 0` before
  sorting and does not sort on m/z NaN in practice, so this is safe for real mzML
  but is a latent trap if malformed data ever reaches it.
- **Out-dir creation errors are swallowed.** `std::fs::create_dir_all(p.out_dir)
  .ok()` (`convert.rs:105`) discards a creation failure; `write_table` retries the
  parent-directory creation and also discards the result (`table.rs:199-201`), so a
  genuinely unwritable out-dir does not fail at either point and surfaces only as
  the `File::create` error (`table.rs:203`).
- **Observability.** The stage is otherwise side-effect-free apart from its file
  writes; it emits two `tracing::info!` records, one on open
  (`convert.rs:106`) and one on completion carrying the MS1/MS2/window counts and
  `elapsed_ms` (`convert.rs:254-260`).
- **`elapsed_ms` is shared, not per-artifact.** A single `Instant` started at
  `convert.rs:104` times the whole stage; the same value is written into all four
  `report.json` sidecars, so per-artifact timing cannot be read from them.
- **Test coverage.** Only the two CLI-parsing tests above exercise this area.
  `convert.rs` has no `#[cfg(test)]` module at all, so the centroiding math,
  window synthesis, and artifact writing have no stage-level unit test. MS1
  extraction and mass-calibration paths that depend on convert output are
  exercised only in full runs.

## Vendor formats

The engine reads mzML, and one vendor format natively: a Bruker timsTOF `.d` with
diaPASEF frames. Any other vendor file passed to `--mzml` is converted to mzML first
by an external converter, and every subcommand that takes a spectra path does this:
`convert`, `run`, `run-experiment` and `peak-census`. `raw.rs` makes the decision
(`raw::detect`) and runs the converters; nothing downstream of `convert` knows a
vendor file was involved.

| Input | Converter | State |
|---|---|---|
| mzML | none | supported |
| Bruker timsTOF `.d` (dir) with diaPASEF frames | none: native reader (timsrust), ion mobility kept | supported; the 1/K0 calibration, gate, features and retrace are opt-in (`configs/examples/diapasef.json`, docs/35_diapasef.md) |
| Thermo `.raw` (file) | ThermoRawFileParser, or msconvert; or none under `convert.thermo_native` in a build with the `thermo` feature (opt-in, below) | **exercised end to end** (server A, 2026-09-06: a 3.7 GB Astral `.raw` through `mumdia convert --mzml x.raw`, ThermoRawFileParser 2.0.0 found by `auto`, 6:40 and 4.4 GB for the converter, 3.4 GB mzML renamed into place beside the input, reused by the next run in 1.3 s; `peak-census` on the same `.raw` likewise) |
| Bruker `.d` (dir), any other | msconvert | wired, unverified; **ion mobility is discarded** |
| SCIEX `.wiff` / `.wiff2` | msconvert | wired, unverified; a `.wiff` needs its `.wiff.scan` companion beside it, and the engine names that file when msconvert fails without it. ZT Scan DIA (scanning quadrupole): see "SCIEX ZT Scan DIA" below; an mzML from the SCIEX MS Data Converter needs `convert.isolation_half_width` |
| Agilent `.d` (dir) | msconvert | wired, unverified |
| Waters `.raw` (dir) | msconvert | wired, unverified |

"Wired, unverified" is literal: the dispatch, argument construction, converter
discovery and reuse rules are unit-tested, and the msconvert code path has been run
end to end, but only on a Thermo `.raw`. No Bruker, SCIEX, Agilent or Waters file
has been converted by this code. Treat those four as untested plumbing rather than
as supported formats. The SCIEX route has been exercised as far as the converter's
exit: the only `.wiff` files at hand (a PRIDE archive) had no `.wiff.scan` companion,
msconvert itself refused them (`Could not open data stream. Is a required 'scan'
file missing?`), and the engine surfaced that failure with the missing file named,
left no partial mzML behind and reused nothing on the rerun.

### Why conversion is a child process and not a linked reader

`mzdata` can read several of these directly, and that was rejected on build grounds
rather than capability. Those readers need the vendors' own libraries and, for
Thermo and SCIEX, a .NET runtime, while the workspace pins `mzdata` to
`default-features = false, features = ["mzml", "miniz_oxide"]` so that building
MuMDIA needs no vendor SDK, C++ or .NET toolchain. Linking a vendor reader imposes
that on every build on every platform, including the ones that never see a vendor
file. The Thermo reader is now available behind an opt-in build feature
("Native Thermo reading" below), which keeps the default build exactly as free of
those toolchains as before.

The native diaPASEF reader is the exception, because it needs none of those: a TDF is
an SQLite index plus zstd-compressed frames. timsrust 0.4.2 (with only its `tdf`
feature) brings a bundled SQLite, which is C, like the `zstd-sys` that parquet already
compiles, so no new toolchain is required. The graph keeps one `zstd-sys` and one
`libsqlite3-sys` (both are `links` crates); `rusqlite` is pinned to timsrust's minor
version for that reason. The timsrust that builds is a vendored copy,
`rust/mumdia/vendor/timsrust`, wired in through `[patch.crates-io]`: the published 0.4.2
requires `rusqlite` 0.32, whose bundled SQLite carries RUSTSEC-2026-0459, and `zstd`
0.13, which carries RUSTSEC-2026-0391 and -0395 to -0406. The copy differs from it only in
its manifest, which asks for `rusqlite` 0.41 and `zstd` 0.14.3. The header of that manifest
lists every change.

### The native diaPASEF reader

A `.d` is read natively only when `raw::is_native_diapasef` holds: `analysis.tdf` and
`analysis.tdf_bin` exist, the `Frames` table has diaPASEF frames (`MsMsType` 9) and no
ddaPASEF frames (8), and `GlobalMetadata.TimsCompressionType` is 2. The probe is a
read-only SQLite query of the metadata. Such a `.d` is `Vendor::BrukerTdf`, which needs
no conversion, so `ensure_mzml` hands the path through and `convert` decodes it
(`stages/convert/tdf.rs`). Each diaPASEF slot of an MS2 frame becomes one spectrum
with its m/z and 1/K0 bounds; peaks are centroided in m/z x mobility and carry their
1/K0. The artifacts are v2, the spectra reports record `params.reader = "timsrust"`
and the `convert.tdf_*` settings, and `params.instrument` comes from
`GlobalMetadata.InstrumentName`. There is no automatic msconvert retry after a native
decode failure. `peak-census` on such a `.d` counts after the native centroiding.
docs/35_diapasef.md, section 2, has the reader in full, its settings, its measured
motivation and its scope.

### Native Thermo reading

A build with the `thermo` Cargo feature (`cargo build --release --features thermo`) can
read a Thermo `.raw` directly, through mzdata and Thermo's own RawFileReader hosted on a
.NET 8 runtime, when `convert.thermo_native` is set. `raw::ensure_mzml` then passes the
`.raw` through unconverted and `convert` reads it (`Source::Thermo`): no mzML is written
and no ThermoRawFileParser is needed. The spectra are the vendor centroids, the same peak
picking ThermoRawFileParser applies by default, so the two routes give the same spectra.
One thread reads the file, which RawFileReader does serially, and the thread pool
decodes the spectra in batches that are folded back in file order, byte-identical to a
one-thread decode. The instrument comes from the file's metadata (the model is the first
instrument-configuration parameter that is neither the serial number nor the instrument
method text, which mzdata stores as `customization`), and the spectra reports record
`params.reader = "thermorawfilereader"` and `params.centroiding = "vendor"`.

Some files name no model: the Orbitrap Astral files of 2023 from serial OLEP08 in the
benchmark collection do not, and ThermoRawFileParser writes the generic "Thermo Fisher
Scientific instrument model" (`MS:1000483`) for them. mzdata then builds no instrument
configuration and panics on the first scan unless `MZDATA_IGNORE_UNKNOWN_INSTRUMENT` is set,
so a `thermo` build sets it to `silent` at startup (a value already in the environment is
kept). `convert` then reads the scans up to the first MS2 and records the generic model with
the Astral analyzer when a scan filter starts with `ASTMS`, which is what
ThermoRawFileParser records for the same file, so `extract.apex_count_window = "auto"`
resolves to 1 through either reader.

Measured against ThermoRawFileParser 1.4.5 (`-f 2 -m 2`, peak picking on, the arguments
`raw.rs` uses) on PXD071205 Astral files, 2026-10-19:

| | native | via ThermoRawFileParser |
|---|---|---|
| one 15 min file, spectra | 2,022 MS1 / 188,011 MS2, 250 windows | identical counts, windows and MS2-to-MS1 map |
| peaks | 249,976,110 MS2 | identical m/z everywhere; intensities identical except 2 tied peaks at one m/z stored in swapped order |
| time and disk for that file | convert 81 s, no mzML | conversion 787 s (mono) and a 3.6 GB mzML, then convert 20 s |
| six-file HYE experiment, peptides at 1% | 159,740 | 159,525 (NN seed noise) |

Requirements and limits:

- A .NET 8 runtime on the machine that runs the search (`DOTNET_ROOT` when it is not in the
  default location). The build downloads the .NET host library (`nethost`): the build script
  of `nethost-sys` 0.7.3 fetches Microsoft's NuGet package and unpacks it with zip 6.0.0,
  which carries four extraction advisories (RUSTSEC-2026-0367, -0368, -0369, -0429) and three
  reading advisories (RUSTSEC-2026-0545, -0547, -0548: AES entries, the legacy decoders,
  `ZipStreamReader`) whose code the build script does not reach. They concern
  unpacking an untrusted archive, which happens only at build time and only for that
  package, and no release in the chain reaches the fixed zip 9.0.5, so CI's `cargo audit`
  ignores them until one does (`.github/workflows/ci.yml`, issue #329).
- Windows: the host library is built against the static C runtime, so the build needs
  `RUSTFLAGS="-C target-feature=+crt-static"`. Linux: a glibc build; the fully static musl
  release target cannot host the runtime.
- Using RawFileReader means accepting Thermo's RawFileReader licence. The release
  archives, the Docker image and the desktop application are built without the feature,
  so nothing MuMDIA ships includes it.
- Off by default and benchmark-gated: a build without the feature refuses
  `convert.thermo_native` with a message rather than falling back to a converter.

### Two converters, and the licence difference between them

ThermoRawFileParser is Apache-2.0 and from CompOmics, so the desktop application
simply installs it. ProteoWizard `msconvert` is located, never installed: its
vendor readers bundle each instrument maker's own libraries under those makers'
licence terms, which the user accepts when they obtain ProteoWizard, and automating
that acceptance is not MuMDIA's to do.

For a Thermo `.raw`, ThermoRawFileParser is preferred and msconvert is the fallback,
but only when `convert.thermo_raw_parser` is left at `"auto"` and nothing was found.
An explicitly configured path that does not exist is an error, never a fallback:
converting with a program the configuration did not name would change the spectra a
search sees, and vendor conversion is not reproducible across converters or across
converter versions.

### Bruker and ion mobility

A Bruker `.d` on the msconvert route loses its ion mobility. For a mobility-separated
acquisition this removes the separation that makes it selective, so it searches with
more interference and fewer identifications. The engine warns about this for every
Bruker input that goes to msconvert (not for a diaPASEF `.d`, which the native reader
takes), and the desktop application says it under the file picker.

It is a warning and not a refusal, for a specific reason: the loss is sensitivity,
not FDR validity. Targets and decoys see the same added interference, so the
threshold stays calibrated while fewer things pass it. A user with non-PASEF Bruker
DIA is also well served. But a user who is not told this will read a low count as a
MuMDIA result rather than as the cost of discarding the dimension the acquisition
exists to produce.

msconvert is invoked with `--combineIonMobilitySpectra` for Bruker, which is what
turns a mobility-resolved frame into the 3D spectra this pipeline reads. Without it
the output is one spectrum per mobility scan, which is both enormous and not what
any downstream stage expects.

### SCIEX ZT Scan DIA

ZT Scan DIA (ZenoTOF 7600 and 8600) does not step a quadrupole through fixed windows:
Q1 sweeps the precursor range continuously and the TOF records a spectrum every few
milliseconds. On the K562 runs this was written against (ZenoTOF 8600, 100 ng, 15 min
gradient) a cycle is 1 MS1 and 663 Q1 bins with targets from 394.256 to 898.271 m/z in
steps of 0.7614 m/z, 1.345 ms a bin and 1.00 s a cycle; the method's 3.8 m/z Q1 window
transmits a precursor through about 5 consecutive bins of every cycle; a run is 54 min,
2.15 million spectra and 3.34 billion MS2 centroids.

How converters write it, as measured:

| converter | what an MS2 spectrum carries | what convert does |
|---|---|---|
| SCIEX MS Data Converter 2.0.1.0 (SCIEX OS 5.0) | `isolation window target m/z` = `selected ion m/z` of its bin, no offsets | reads each bin as `[target - h, target + h]`, `h` the census's suggestion (automatic since 0.12.0) or `convert.isolation_half_width`; refused without a half-width before 0.12.0 |
| ProteoWizard msconvert 3.0.25036 (ABI reader), ZenoTOF 7600 `.wiff2` | no `precursorList` at all | one all-ion window; extract's footprint guard refuses it (docs/09_extract.md, "The footprint guard"). Not searchable: the bin of each spectrum is not recorded |
| ProteoWizard msconvert 3.0.23339, TripleTOF 6600 Scanning SWATH | target and offsets of +-0.513 m/z: the bin, not the Q1 window | by `convert` alone, 505 windows of 1.03 m/z; a search recognises the sweep (`offset_bins`) and reads each bin with the suggested half-width, as for a file without offsets (docs/37_ztscan.md, "Automatic for ZT Scan files"). Not measured |
| ProteoWizard msconvert 3.0.26056, ZenoTOF 8600 ZT Scan DIA `.wiff` | target and offsets of +-0.46 m/z: the bin (0.9215 m/z steps), not the 4.6 m/z Q1 window | as the row above: 712 bins, suggested half-width 2.3 m/z. Census checked on one run, search not measured |
| SCIEX MS Data Converter 2.0.1.0, ZenoTOF 8600 ZT Scan DIA `.wiff2`, 9.8 m/z method | target and offsets of +-0.98 m/z: the bin (1.964 m/z steps), not the 9.8 m/z Q1 window | by `convert` alone, 340 windows of 1.96 m/z. The steps are as coarse as a method of stepped windows, so a search recognises the sweep from its spectra (the measured Q1 profile, docs/37_ztscan.md) and reads each bin with the suggested half-width 4.9 m/z. Census checked on 18 runs, search not measured |

Until 2026-11-10 a target without offsets was read as an all-ion spectrum: the whole run
became one isolation window from 0 to 1e6 m/z. Convert took 1:46 and the seed 33 min, and
then extract, which holds every candidate's evidence until no later window can add to it,
held the whole run at once and grew past 521 GB in 3.5 minutes before it was killed.
Nothing was written.

The refusal names the layout: many distinct targets (at least 50), repeating cycle after
cycle (at least twice in the sample), in steps under 1.5 m/z, far finer than any
fixed-window method (the narrowest step 2 m/z), is called a scanning quadrupole. A sweep in
coarser steps is one when its spectra show a window several steps wide, which the census
measures on the first cycles (docs/37_ztscan.md, "The measured Q1 profile").
`mumdia peak-census` applies the same rule to the spectra it counts and reports it in its
`isolation` block before a run, with a half-width to start from (five steps; the file does
not record the window), and the desktop application shows it for every selected mzML
(docs/37_ztscan.md, section 2). What reads such a file is the method's Q1 half-width. Since
0.12.0 `run`, `run-experiment` and `mumdia convert` take the census's suggestion themselves when
the layout is a scanning quadrupole (docs/37_ztscan.md, "Automatic for ZT Scan files"), so a ZT
Scan file needs no key; set it when the method's window is not five steps wide, and for a
target-only file of another layout, which is refused without it:

```json
{"convert": {"isolation_half_width": 1.9}}
```

With it every bin is a window of its own (663 windows of 3.8 m/z here), adjacent windows
overlap, and extract pools a candidate's fragment evidence over every window that covers
its precursor, so the about five bins that transmit it each contribute. Measured on
REP01 (imported library restricted to the scanned 392-900 m/z, predicted decoys, the
shipped `nn_torch` recipe, one seed), each value precursors / peptides / protein groups
at 1%:

| reading | precursors | peptides | protein groups |
|---|---|---|---|
| a rewrite of the mzML that adds +-1.9 m/z offsets to every bin | 97,171 | 78,503 | 7,670 |
| the same rewrite at +-1.5 / +-2.3 m/z | 97,875 / 96,114 | 78,986 / 77,759 | 7,733 / 7,696 |
| the original mzML with `convert.isolation_half_width = 1.9` | 97,401 | 78,612 | 7,742 |
| bins summed in groups of 3 / 5 / 10 into wider windows | 91,848 / 80,972 / 66,643 | 74,524 / 65,784 / 54,683 | 7,488 / 7,068 / 6,500 |

The native reading and the rewrite differ only where the rewrite rounded: 5 of the 663
window bounds by one f32 step (6.1e-5 m/z, from targets written to six decimals), every
retention time by at most 3e-7 s and the precursor m/z by at most 5e-7; all 3.34 billion
peaks are the same. Given the same RT windows, extract accepts the same 4,166,551
candidates from both. The native run is reproducible bit for bit (a second run wrote the
same scored table); the 0.2% between it and the rewrite enters through the retention-time
calibration, whose anchors moved by the rewrite's rounding: the multi-head calibration's
predictions differ by a median 0.06 s, the local RT windows at their edges by up to a
minute, and the extracted candidates by 0.36%.

Summing neighbouring bins into wider windows only loses: each summed spectrum carries
more co-isolated interference, the seed finds fewer confident anchors (21,934 against
25,305 for groups of 5) and the RT windows widen (22.6 against 13.5 s). The half-widths
1.5 to 2.3 are within one-seed noise of each other; take half the method's Q1 window. On
an entrapment library (human with yeast and E. coli entries, r = 0.397) the +-1.9 m/z
rewrite measured a combined entrapment FDP of 1.31% at a reported precursor q of 1%, a
measured FDP above the reported q as on the Astral HeLa entrapment pool, so compare at a
measured FDP; read natively, the entrapment run measured 95,050 human against 365
entrapment precursors, 1.35%. The three runs searched as one experiment (`run --mzml`
three times) with the key gave 110,433 precursors, 88,958 peptides and 8,981 protein
groups at 1%, about 106,500 precursors per run on `run_psm_q`, in 40 min at an 89.4 GB
peak on 64 threads (the rewritten files: 110,581 / 89,032 / 8,958), the peak from three
concurrent second-pass extracts; a single run takes about 36-40 GB.

Read with the half-width alone (every key of the ZT Scan analysis off), the engine does not
model the quadrupole sweep: each bin is an independent fixed window, and a candidate's
chromatogram interleaves the bins that cover its precursor. Since 0.12.0 a ZT Scan search runs
the analysis below by default (docs/37_ztscan.md, "Automatic for ZT Scan files").
Search the precursor range the method scanned with a library restricted to it. Three
opt-in keys that modelled the sweep (`extract.q1_cycles`, `extract.q1_profile`,
`features.q1_features`; docs/09_extract.md, section 10) were removed in 0.15.0: summing the
bins of a cycle lost about 14%, and the Q1-profile features gained 0.4%, inside seed noise.

With the key, convert also records the sweep itself (spectra_ms2 v3, `q1_cycle` and
`q1_step`, section "`spectra_ms2.parquet`" above): on REP01 3,238 cycles of 663 steps, every
step with one target in every cycle, the step the rank of its target. Three further opt-in
keys calibrate what the sweep and the MS1 scans measure, before anything decides on them:

- `rt_im_train.q1_calibrate` (docs/08_rt_im_train.md, section 4h): the recorded target is
  the centre of the Q1 window, not an edge; the seed fragments' Q1 centres fit the
  isotope-envelope model to a median of 0.003 steps (MAD 0.16 steps; 0.11 steps early
  before the calibration); the window is wider and softer than 3.8 m/z, whole within 0.57
  m/z of its centre and nothing beyond 4.56 m/z. Written to `cal.json` only.
- `extract.ms1_calibrate = "surface"` and `extract.prec_tol_auto` (removed in 0.15.0;
  docs/09_extract.md, section 11): the ZenoTOF's MS1 error is +2.84 ppm with a robust SD of 2.67 ppm and drifts by about
  1 ppm over the gradient; the 3 ppm default tolerance holds two thirds of the anchors' MS1
  peaks, and the rule of three robust SD sets 7.2 ppm.

Measured on REP01 (the recipe above; seeds 1-3 rescore the run's competed table with
`MUMDIA_NN_SEED`; the human-library arms on one host, the entrapment arms on another, each
compared on its own host):

| arm | precursors, seed 0 | precursors, mean of seeds 0-3 (range) | entrapment library: human / entrapment precursors, combined FDP, seed 0 | the same, mean of seeds 0-3 |
|---|---|---|---|---|
| none of the three | 97,401 | 97,317 (96,873-97,541) | 95,050 / 365, 1.35% | 95,115 / 375.8, 1.39% (1.35-1.44%) |
| `q1_calibrate` | 97,401 (scored table byte-identical) | | 95,050 / 365, 1.35% (identical) | |
| `ms1_calibrate = "surface"` | 97,599 | | 95,246 / 377, 1.39% | |
| `prec_tol_auto` (7.4 / 7.1 ppm) | 97,841 | | 94,941 / 371, 1.37% | |
| all three (7.2 / 7.0 ppm) | 97,824 | 97,765 (97,509-97,951) | 95,120 / 369, 1.36% | 95,295 / 380.5, 1.40% (1.36-1.43%) |

The calibration changes the count by little: +0.46% precursors over four seeds on the human
library, +0.19% human precursors on the entrapment library at the same combined FDP. Each
single key moves seed 0 by -0.1% to +0.5%, inside the seed spread. The two MS1 keys were
removed in 0.15.0; `q1_calibrate` is automatic for ZT Scan searches since
0.12.0, because the per-fragment decisions below decide with it.

The per-fragment Q1 decisions read the recorded sweep (spectra_ms2 v3 is required:
`extract.q1_fragments`, docs/09_extract.md, section 12): for every library fragment of every
accepted row, whether its signal is centred in the sweep where the calibrated window puts the
candidate's precursor, with three consumers (`features.q1_fragment_features`,
`retrace.q1_repick`, `rescore.shadow_q1`). On REP01 the four keys together gave +3.0%
precursors over four seeds and +3.2% human precursors on the entrapment library at the base
arm's measured FDP, whose value at a reported 1% fell from 1.39% to 1.22%; three runs as one
experiment +2.3% (113,013 against 110,433). The four, with the feature families and the
quantification window of docs/37_ztscan.md, are automatic for ZT Scan searches since 0.12.0 by
the user's decision (one acquisition, measured with entrapment; docs/37_ztscan.md, "Automatic
for ZT Scan files" and section 14).

### The two extension collisions

Both are real and both are handled in `raw::detect`:

- **`.raw` is Thermo or Waters.** Thermo's is a single file; Waters' is a directory
  of `_FUNC*.DAT` files. They route to different converters, and the discriminator
  is whether the path is a file or a directory, which is what every other tool uses.
  A path that does not exist is treated as Thermo, so the error names the missing
  file rather than the format.
- **`.d` is Bruker or Agilent**, both directories. Bruker's holds `analysis.tdf`
  (timsTOF) or `analysis.baf`; Agilent's holds `AcqData/`. A timsTOF `.d` with
  diaPASEF frames is read natively (above). Every other Bruker `.d` and every Agilent
  `.d` goes to msconvert, so the Bruker/Agilent distinction there exists only so the
  ion-mobility warning fires for Bruker and not for Agilent. Unrecognised contents
  fall to Bruker, which is the commoner `.d` here and the safer warning to emit.

The desktop application needs a folder picker as well as a file picker for exactly
this reason: three of the five vendor formats are directories.

### Locating the converters

`convert.thermo_raw_parser` and `convert.msconvert` both default to `"auto"`.

`"auto"` searches the role's environment variable (`MUMDIA_THERMO_PARSER`,
`MUMDIA_MSCONVERT`), then beside the engine binary, then `PATH`. For msconvert on
Windows the version-stamped ProteoWizard directories under Program Files are also
searched, newest first. Neither ever searches the working directory, for the reason
`python::resolve_script_dir` documents at length: an untrusted input directory
holding a file with the right name would otherwise be executed.

`mumdia doctor` reports both converters, and never fails for their absence: an mzML
run needs neither, and failing `doctor` for programs most configurations never call
would train people to ignore the command.

### Where the mzML goes, and when it is reused

Beside the input when that directory is writable, which makes it reusable and
findable; into the output directory otherwise, with a warning that the next run will
convert again. `convert.reuse_converted` (default on) uses an mzML that already sits
beside the input and is **newer** than it. The newer test matters: an mzML older
than its input is either from a different acquisition of the same name or from
before the input was re-acquired, and searching it would search the wrong data. An
unreadable timestamp counts as not reusable.

The converter writes to `<name>.partial-<pid>-<n>.mzML`, a name unique to this
conversion, under a `<name>.mzML.converting` lock beside the destination; a second
process converting the same input waits for the lock and reuses the finished mzML
instead of converting into the same destination (docs/30 R4: two concurrent
conversions used to share one partial file, and one of them published the other's
bytes). A lock whose holder stopped writing for fifteen minutes is broken. The engine
then renames the partial file to
`<name>.mzML` only after a zero exit and a file at that path, so a killed run or a
converter crash leaves nothing the reuse rule can mistake for a finished conversion;
a stale `.partial.mzML` is removed at the next attempt. The marker sits in the stem
because both converters treat the extension as theirs: ThermoRawFileParser appends
`.mzML` to an output path that lacks it, so the earlier `<name>.mzML.partial` came
back as `<name>.mzML.partial.mzML` and a 6:48 conversion of a 3.7 GB Astral run was
discarded as "exited successfully but wrote no file" (server A, 2026-09-06).

The converted mzML is read by nothing once `convert` has written the run's spectra
(`<run>/spectra/`), and on a six-run Astral experiment the six mzML (20.6 GB) were larger
than the whole output directory (19.5 GB). `convert.keep_converted_mzml = false` deletes
each one as soon as its spectra are written and the background input hash has read it, so
the manifest still records its hash; an mzML given as the input is never deleted. A later
search of the same vendor file then converts it again instead of reusing it. The key is
not part of the canonical configuration. On Thermo input `convert.thermo_native` (below,
"Native Thermo reading") is the route that writes no mzML at all, and saves the conversion
time as well.

For a directory input the newest mtime *inside* the directory is used, one level
deep, because a `.d` directory's own mtime does not necessarily change when a
contained acquisition file is rewritten.

`run` and `run-experiment` convert every vendor input before the first run starts.
They used to do so one file after another, so an experiment of N `.raw` files paid N
converter runs of several minutes each before any search began. `raw::ensure_mzml_all`
now converts up to `convert.parallel_conversions` files at once (default 4; `1` is the
old serial loop). Each conversion is its own child process writing its own
destination under its own lock, so the returned paths and the files behind them are
the ones the serial loop produced; only the wall time changes. The paths keep the
input order, a failure is reported for the first failing input in that order, and no
conversion starts after one has failed. The bound exists because a converter reads a
multi-GB file and writes a larger one, and more concurrent conversions than the disk
can feed are slower, not faster. A reused mzML costs no slot worth mentioning, so the
setting only matters on the first conversion of an input. Not measured at scale: to
size it on a new host, time the conversion phase of one experiment at `1` and at the
default.

### Peak picking

ThermoRawFileParser is invoked with `-f 2` (indexed mzML, which is what msconvert
produces by default and therefore what the engine has always read) and `-m 2` (no
metadata sidecar). Peak picking is left at its default, which is **on**.

msconvert is invoked with `--mzML --mz64 --inten32 --zlib --simAsSpectra`, plus
`--filter "peakPicking vendor msLevel=1-"` for every vendor except Bruker, whose TDF
data is already centroided and where msconvert rejects the filter. Vendor
centroiding is better than the local-maxima fallback in `stages::convert`, which
then sees centroided input and does nothing. `convert.msconvert_args` appends extra
arguments verbatim; it is an escape hatch, not a tuning surface.

The two width flags replaced a single `--64` (msconvert's own default, and it set
both arrays). `stages::convert` stores intensity as f32 whatever it reads, so a
64-bit intensity array was inflated at double width, base64'd, deflated, inflated
again by mzdata and then halved on the first read; `--inten32` asks msconvert to do
that one rounding at write time instead. Both regimes round once, to nearest, from
the same source value, so the spectra artifacts and their content hashes are
unchanged. m/z keeps 64 bits: convert reads that at full width. The saving is on
the vendor path only, which is why it carries no benchmark number here.

## How to extend / modify

- **Add a vendor format** (Thermo `.raw`, Bruker `.d`/TDF): this stage is the only
  place to touch. Either extend `mzdata` features or add a reader that yields the
  same per-spectrum interface, and keep the four output schemas byte-compatible so
  no downstream stage changes. Convert must stay the sole vendor-format touch
  point.
- **Ion mobility / 4D (diaPASEF).** The v2 spectra artifacts already carry the
  per-peak 1/K0 and the window 1/K0 bounds (docs/35_diapasef.md). A stage that needs
  the per-peak 1/K0 adds a per-scan array on the read side: give `Ms2Scan` a
  `Vec<f32>` parallel to `peaks`, as `Ms1Scan` does for its own arrays. Do not put
  it back on `Peak`: one `Option<f32>` per MS2 point is 8 bytes on the engine's
  largest resident array, 1.28 GiB on a HYE Astral run, and the previous version of
  that field was written `None` and never read. A new 4D column goes through a
  selector in `schema.rs` (`artifact::X(has_im)`), so 3D artifacts keep their version
  and bytes.
- **Change centroiding.** Edit `centroid` (`convert.rs:19`). If the choice should
  be user-selectable, add a config field and strategy enum in `mumdia-core`
  (per the project convention that every algorithmic choice is a typed config
  field) rather than a second hardcoded branch, and thread it through
  `ConvertParams`. Remember the noise floor and parabolic step are currently
  hardcoded.
- **Change the AIF window sentinel.** The full-range bound `1.0e6`
  (`convert.rs:143`) and `window_target = 0.0` marker are relied on by extraction's
  `IsolationWindow::covers`. Changing either requires auditing the extract stage.
- **Add an artifact column.** Add the column to the relevant `write_table` call,
  add a matching getter/reader in `spectra.rs`, and bump the schema version in
  `schema.rs`. `write_table` rejects duplicate names and mismatched lengths, so
  every new column vector must match the row count.
- **Preserve provenance semantics.** Any new conversion-time parameter that
  changes the output but is not part of `Config` must be folded into the
  `config_hash` key in `main.rs` (as the caps are), or two different settings will
  produce artifacts with an identical hash.
