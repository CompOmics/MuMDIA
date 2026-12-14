<p align="center"><img src="docs/figures/mumdia_logo.png" alt="MuMDIA" width="520"></p>

# MuMDIA

[![CI](https://img.shields.io/github/actions/workflow/status/CompOmics/MuMDIA/ci.yml?branch=main&label=CI)](https://github.com/CompOmics/MuMDIA/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Container](https://img.shields.io/badge/ghcr.io-compomics%2Fmumdia-1f6feb?logo=docker&logoColor=white)](https://github.com/CompOmics/MuMDIA/pkgs/container/mumdia)

MuMDIA is a search engine for data-independent acquisition (DIA) proteomics, written in
Rust. It reads Orbitrap and Astral `mzML`, Bruker diaPASEF `.d` files (natively, with
ion mobility), and SCIEX ZT Scan DIA runs (auto-detected, including ProteoWizard
`msconvert` `offset_bins` since v0.18.1), searches them against an in-silico FASTA digest
or an imported predicted spectral library, and reports peptides, protein groups, and
optional PTM site localisation (`localise` / `sites.tsv`) under target-decoy FDR control
with label-free quantities. Optional Python sidecars add machine-learning components:
DeepLC retention time, MS2PIP, AlphaPeptDeep and IM2Deep predictions, and a PyTorch or
mokapot rescorer. A desktop application wraps the engine for users who prefer not to use a
terminal.

The engine is validated on public DIA data with entrapment experiments. The command line,
configuration and artifact formats can still change between minor versions.

### Key features

- **Acquisitions:** Orbitrap and Astral `mzML`, Thermo `.raw` (auto-converted or opt-in
  native reader), Bruker timsTOF diaPASEF `.d` (read natively via `timsrust` with `1/K0`
  calibration and gating), and SCIEX ZT Scan DIA (auto-detected from SCIEX MS Data
  Converter or ProteoWizard `msconvert` `offset_bins`).
- **Search & scale:** In-silico FASTA digest (`10` enzyme presets + custom regex rules,
  N-terminal Met excision, variable and N-terminal modifications, collision-free paired
  decoys) or imported predicted spectral libraries; optional `prescan`/`prescreen`
  pruning, `groups.window_groups` banded extraction for 100M+ precursor libraries,
  automatic host memory budgets (`memory_budget_gib`, `max_feature_matrix_gib`), and
  content-addressed FASTA library and DeepLC projection caches.
- **Identification & PTM localisation:** Peak-major log-binned `FragIndex`, multi-head
  DeepLC RT and IM2Deep `1/K0` calibration, Extended chromatographic/spectral/MS1
  features (`426+`), `nn_torch` / mokapot / native TDA rescoring, pooled multi-run
  second-pass MBR (`run-experiment`), and opt-in PTM site localisation (`localise` ->
  `sites.tsv`, `isomer_group_q`, model and decoy-residue FLR).
- **Quantification:** `PatternFit` (library-weighted rank-1 chromatogram fit with
  one-sided Huber downweighting of interference), fixed profile-centred windows (`h = 3`),
  automatic flank baseline subtraction (`baseline_subtract = "auto"`), `StableSet`
  RT-dependent cross-run normalisation (`recipe_<run>`), Top-3 base-peptide protein
  rollup, and cross-run MaxLFQ.
- **Desktop app:** Windows `.msi` and Linux `.AppImage` installers with `uv`-managed
  Python environments (no conda required), schema-driven settings, saved setups/presets,
  searchable run history, and integrated **visDIA** visualization.

## What it does

One binary with one subcommand per stage. Each stage also runs standalone on the outputs
of the previous one.

```text
FASTA -> digest -> peptidoforms -> predict-frag --+
imported spectral library ------------------------+-> (prescan/prescreen) -> search-seed -> rt-im-train
mzML / diaPASEF .d / vendor file -> convert ------+                          (multi-head DeepLC / IM cal)
                                                                                       |
  extract -> (retrace, mobilogram) -> features -> compete -> rescore -> (localise) -> quant / quant-normalise / quant-lfq -> report
```

`mumdia run` runs the whole chain. Given several files it searches them as one experiment
(`run-experiment`): a pooled rescore, a second pass that matches between runs,
`PatternFit` quantification with `StableSet` RT-dependent normalisation (`quant-normalise`),
cross-run MaxLFQ, and optional pooled PTM localisation (`localise`). Every primary artifact
is Parquet with a `report.json` recording its schema version, row count, content hash,
resolved parameters, and model identity, and every run writes `manifest.json` (or
`experiment_manifest.json`).

Development is measured on three separate objectives: identification sensitivity, FDR
validity under entrapment, and quantification accuracy on known-ratio data. A higher
identification count is not evidence for the other two
([`docs/20`](docs/20_sensitivity_and_quantification_playbook.md)).

## Install

- **Desktop application.** Each [release](https://github.com/CompOmics/MuMDIA/releases)
  has a Windows installer (`.msi`) and a Linux `.AppImage`. It installs and verifies its
  Python environments with `uv` (no conda needed), configures searches, builds libraries,
  and inspects results in visDIA ([`desktop/README.md`](desktop/README.md)).
- **Docker**, the reference environment with the sidecars installed:

  ```bash
  docker run --rm -v "$PWD:/data" --user "$(id -u):$(id -g)" ghcr.io/compomics/mumdia \
      run --fasta /data/proteome.fasta --mzml /data/sample.mzML \
          --out-dir /data/results --config /opt/mumdia/config.dia.json
  ```

  `--user` is required when writing into a bind mount (on Windows PowerShell, drop it and
  use `-v "${PWD}:/data"`). The image carries two configurations:
  `/opt/mumdia/config.dia.json` (FASTA digest, MS2PIP, DeepLC, mokapot) and
  `/opt/mumdia/config.diann-lib.json` (imported library, multi-head DeepLC calibration,
  `nn_torch`).
- **Release archive**, one per platform (`x86_64-unknown-linux-musl`,
  `x86_64-pc-windows-msvc`, `aarch64-apple-darwin`), with the binary, the sidecar
  `scripts/`, the conda specifications in `env/`, example configurations and the docs.
- **From source:**

  ```bash
  git clone https://github.com/CompOmics/MuMDIA.git
  cd MuMDIA/rust/mumdia && cargo build --release --locked
  ```

  The toolchain is pinned in `rust-toolchain.toml`; a C compiler is needed. On a synced
  drive (OneDrive, Dropbox), move the Cargo target directory off it first
  (`rust/mumdia/.cargo/config.toml.example`).

Outside Docker, the sidecars need a conda environment, then a check:

```bash
conda env create -f env/mumdia-deeplc.yml     # DeepLC (>= 4.5.0), IM2Deep, MS2PIP, and nn_torch
conda env create -f env/mumdia-peptdeep.yml   # AlphaPeptDeep (recommended for diaPASEF)
conda env create -f env/mumdia-rescore.yml    # optional: mokapot rescorer
mumdia doctor --config configs/examples/diann-library.json
```

`doctor` resolves every interpreter as a run would, reports the versions it found and exits
non-zero if the configuration cannot run. DeepLC 4.5.0 or newer is required.

## Quickstart

```bash
# no Python at all: proves the installation and the input files (native.json allows the
# native predictors, which a FASTA search otherwise refuses; not for real searches)
mumdia run --fasta proteome.fasta --mzml sample.mzML --out-dir results \
           --config configs/examples/native.json

# FASTA digest + MS2PIP, DeepLC and nn_torch rescoring
mumdia run --fasta proteome.fasta --mzml sample.mzML --out-dir results \
           --config configs/examples/fasta-sidecars.json

# pre-build (or restore) a cached FASTA library without spectra
mumdia build-library --fasta proteome.fasta --out-dir lib_out \
                     --config configs/examples/fasta-sidecars.json

# imported spectral library with multi-head DeepLC calibration and nn_torch (highest sensitivity)
mumdia run --lib-precursors lib_precursors.parquet --lib-fragments lib_fragments.parquet \
           --mzml sample.mzML --out-dir results --config configs/examples/diann-library.json

# several runs as one experiment; repeat --mzml
mumdia run --lib-precursors lib_precursors.parquet --lib-fragments lib_fragments.parquet \
           --mzml a.mzML --mzml b.mzML --mzml c.mzML --out-dir exp \
           --config configs/examples/diann-library.json

# Bruker diaPASEF, read natively with ion mobility (AlphaPeptDeep + IM2Deep + DeepLC)
mumdia run --fasta proteome.fasta --mzml sample.d --out-dir results \
           --config configs/examples/diapasef.json

# SCIEX ZT Scan DIA (auto-detected on ZT Scan mzML; explicit config shown)
mumdia run --lib-precursors lib_precursors.parquet --lib-fragments lib_fragments.parquet \
           --mzml sample_ztscan.mzML --out-dir results --config configs/examples/ztscan.json
```

Use a fresh output directory: `run` always recomputes its outputs (`predict_frag.library_cache`
and `rt_im_train.deeplc_projection_cache` default to `"auto"` to reuse FASTA libraries and
DeepLC base projections across runs). A finished directory keeps the results and the
evidence tables (`output.retain = evidence`, the default): the intermediates, the first
pass's tables of an experiment and the MS1 peak table are removed, and the MS2 peak table
keeps its peaks only for the apex scans of the scored rows at `run_psm_q` of 5% or better. `--retain all` keeps everything,
which re-running a search stage on the directory needs; `viewer` and `results` are the other
tiers ([`docs/01_overview_and_dataflow.md`](docs/01_overview_and_dataflow.md), "Output
retention"). Building an imported library (predicted library,
import, paired decoys with predicted spectra) is described in
[`docs/13_sidecars.md`](docs/13_sidecars.md#dia-nn-recipe-offline-license-clean), and
[`configs/README.md`](configs/README.md) explains every example configuration.
[`docs/19_getting_started.md`](docs/19_getting_started.md) has complete worked runs.

## Output

| file | contents |
|---|---|
| `peptides.tsv`, `precursors.tsv`, `proteins.tsv` | identified peptides, precursors and protein groups, for reading; their last columns `protein_ids`, `protein_names` and `genes` give the accessions, entry names and gene names: from the FASTA, or from the library itself, which an import writes them into (a library without them leaves the cells empty, with a warning) |
| `sites.tsv` | site-localised PTM groups when `localise` runs ([`docs/36_ptm_localisation.md`](docs/36_ptm_localisation.md)) |
| `psms_scored.parquet` | every scored PSM with all q columns; the unit for analysis |
| `peptide_quant.parquet`, `peptide_quant_normalised.parquet`, `protein_group_quant.parquet` | raw and `StableSet`-normalised precursor quantities (`quantity_normalised`) and protein group quantities for analysis |
| `quant_normalisation.parquet` | per-run, per-RT-bin `StableSet` log2 shifts |
| `lfq_maxlfq.parquet`, `lfq_size_factors.tsv` | cross-run protein matrix and DESeq-style `MedianRatio` size factors (experiments) |
| `localisation.parquet`, `localisation_experiment.parquet` | PTM site-localisation posteriors and FLR estimates when `localise` runs |
| `manifest.json`, `experiment_manifest.json`, `*.report.json` | provenance, hashes, resolved parameters, model identities |

Use the Parquet tables for analysis; the TSVs are rounded for reading. Each q column
controls its own row unit (`run_psm_q` per run, `precursor_q` per precursor,
`peptide_q_value` per peptide, `pg_q_value` per protein group), so name the column with
any count. `peptides.tsv` lists precursors but is filtered on the peptide-level q, so it
holds about one precursor per peptide; `precursors.tsv` lists every precursor accepted on
`precursor_q`. In an experiment the TSVs are experiment-wide, and `precursors.tsv` carries
per-run `quantity_<run>` plus `normalised_<run>` and `recipe_<run>` columns when
`quant.normalisation` is active. Details in
[`docs/11_compete_rescore_fdr.md`](docs/11_compete_rescore_fdr.md) and
[`docs/15_data_dictionary.md`](docs/15_data_dictionary.md).

## Limits

- Input is mzML or a Bruker diaPASEF `.d`. Thermo `.raw` is converted with
  ThermoRawFileParser, or read directly by a build with the opt-in `thermo` feature;
  SCIEX ZT Scan DIA runs converted with SCIEX MS Data Converter or ProteoWizard
  `msconvert` (`offset_bins`, auto-detected since v0.18.1) are supported end to end
  ([`docs/37_ztscan.md`](docs/37_ztscan.md)); other vendor formats go through
  ProteoWizard `msconvert` and are not verified end to end
  ([`docs/04_convert.md`](docs/04_convert.md)).
- C-terminal modifications, N-terminal modifications restricted to one residue, and a `*`
  residue outside an N-terminal rule are not supported
  ([`docs/05`](docs/05_digest_peptidoforms.md), "Terminal modifications").
- CI builds and tests the engine on three platforms and runs an end-to-end smoke test, but
  does not run the Python sidecars on data. The PyTorch rescorer and the DeepLC fine-tune
  are not bit-reproducible, so counts vary slightly between runs.
- A peak cap at conversion (`--top-peaks-ms2`) deletes fragment evidence. The default is
  uncapped; set a cap only from a sweep on your own acquisition.

## Documentation

- [`docs/README.md`](docs/README.md): the developer guide, one document per subsystem.
- [`desktop/README.md`](desktop/README.md): Tauri desktop application, bundled `uv` runtime, setups, and visDIA viewer.
- [`docs/19_getting_started.md`](docs/19_getting_started.md) and
  [`docs/17_troubleshooting.md`](docs/17_troubleshooting.md): worked runs and common
  failure modes.
- [`docs/32_large_libraries.md`](docs/32_large_libraries.md),
  [`docs/33_window_groups.md`](docs/33_window_groups.md),
  [`docs/34_prescreen.md`](docs/34_prescreen.md),
  [`docs/35_diapasef.md`](docs/35_diapasef.md),
  [`docs/36_ptm_localisation.md`](docs/36_ptm_localisation.md), and
  [`docs/37_ztscan.md`](docs/37_ztscan.md): feature guides and measurements.
- [`docs/23_cli_reference.md`](docs/23_cli_reference.md) and
  [`docs/24_config_reference.md`](docs/24_config_reference.md): every subcommand and
  configuration field, generated from the code.
- [`bench/README.md`](bench/README.md): benchmarks and how to reproduce them.
- [`CHANGELOG.md`](CHANGELOG.md), [`CONTRIBUTING.md`](CONTRIBUTING.md),
  [`SECURITY.md`](SECURITY.md).

## Citation

[`CITATION.cff`](CITATION.cff) carries the citation metadata (GitHub shows it under "Cite
this repository"). There is no DOI or publication yet: cite the repository URL with the
release tag you used.

## License and attribution

Apache-2.0, see [LICENSE](LICENSE). The notices of the statically linked Rust crates are in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md), and `sbom.cdx.json` lists them in
CycloneDX form.

Developed at [CompOmics](https://www.compomics.com), VIB-UGent Center for Medical
Biotechnology, Ghent University. This is a ground-up reimplementation of the earlier
MuMDIA, which is archived on the `legacy-python` branch (tag `legacy-python-v1`). MuMDIA
keeps a clean-room boundary against closed implementations. It does not ship or invoke
DIA-NN; users build imported libraries under their own DIA-NN licence.
