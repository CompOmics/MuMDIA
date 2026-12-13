# MuMDIA Rust workspace

This directory is the Cargo workspace for MuMDIA, a clean-room DIA proteomics
search engine. It supports in-silico FASTA digest and imported-library search,
native Bruker diaPASEF `.d` reading with ion mobility, auto-detected SCIEX ZT Scan
DIA, Extended features, optional DeepLC/MS2PIP/AlphaPeptDeep/IM2Deep prediction
and mokapot/PyTorch rescoring sidecars, PTM site localisation (`localise`),
`prescan`/`prescreen` filtering, `window_groups` banded search, PatternFit +
StableSet quantification with cross-run MaxLFQ, and pooled second-pass MBR
(`run-experiment`). A Tauri desktop wrapper lives in [`../../desktop/README.md`](../../desktop/README.md).

The authoritative user overview is [`../../README.md`](../../README.md). The
code-grounded developer guide starts at
[`../../docs/README.md`](../../docs/README.md); use
[`../../docs/19_getting_started.md`](../../docs/19_getting_started.md) for
commands and
[`../../docs/20_sensitivity_and_quantification_playbook.md`](../../docs/20_sensitivity_and_quantification_playbook.md)
for scientific tuning and validation policy.

## Build and test

```text
cargo test --workspace
cargo build --release --locked
```

On the repository's Windows development machine, `.cargo/config.toml` redirects
the target directory away from OneDrive. Copy `.cargo/config.toml.example` and
choose another local path if needed.

## Execution model

`mumdia run` resolves a FASTA-built or imported spectral library and converted
mzML / native vendor spectra (dispatching to `run-experiment` when given multiple
`--mzml` files), then runs optional `prescan`/`prescreen`, seed search, RT/IM
calibration (and optional DeepLC fine-tuning), extraction (`retrace` on diaPASEF),
features, competition, rescoring, optional PTM `localise`, quantification
(`quant`, cross-run `quant-normalise` / `quant-lfq`), and report generation. It
records `manifest.json` for provenance and only reuses FASTA library builds when
opt-in `predict_frag.library_cache` is enabled; use a fresh output directory for
each orchestrated run.

Every major stage is also a standalone subcommand over path-addressable Parquet
artifacts. Run `mumdia --help`, `mumdia <stage> --help`, or
`mumdia inspect <artifact.parquet>` for the live CLI and schema.

Converted MS2 spectra are uncapped by default (`--top-peaks-ms2 0`).
`search_seed.top_n_peaks = 300` is a separate calibration-search cap. The
validated Orbitrap AIF sensitivity recipe explicitly converts the top 300 peaks,
but that choice must be retuned for other acquisition geometries.

External rescorers should run with `rescore.strict = true`; confirm the backend
actually used in `psms_scored.parquet.report.json`. Target-decoy FDR requires a
library containing both valid target and decoy candidates.
